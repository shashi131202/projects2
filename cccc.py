import streamlit as st
import torch
import torchvision.transforms as transforms
import numpy as np
import cv2
import open3d as o3d
import os
from PIL import Image
import plotly.graph_objects as go

# -----------------------------
# Streamlit setup
# -----------------------------
st.set_page_config(page_title="2D to 3D Converter", layout="wide")
st.title("🖼️ Convert 2D Image to 3D Depth and Mesh")

# -----------------------------
# Load MiDaS Model
# -----------------------------
@st.cache_resource
def load_midas_model():
    model_type = "DPT_Large"
    midas = torch.hub.load("intel-isl/MiDaS", model_type)
    midas.eval()
    transform = torch.hub.load("intel-isl/MiDaS", "transforms").dpt_transform
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    midas.to(device)
    return midas, transform, device

midas, transform, device = load_midas_model()

# -----------------------------
# Estimate Depth
# -----------------------------
def estimate_depth(img_path):
    img = Image.open(img_path).convert("RGB")
    input_batch = transform(img).to(device)

    with torch.no_grad():
        prediction = midas(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=img.size[::-1],
            mode="bicubic",
            align_corners=False
        ).squeeze()

    depth = prediction.cpu().numpy()
    depth = (depth - depth.min()) / (depth.max() - depth.min())
    depth = cv2.GaussianBlur(depth, (5, 5), 0)
    return np.array(img), depth

# -----------------------------
# Convert Depth to 3D Mesh
# -----------------------------
def depth_to_mesh(img, depth):
    h, w = depth.shape
    fx = fy = 1.0
    cx, cy = w / 2, h / 2

    # Create 3D coordinates
    i, j = np.meshgrid(np.arange(w), np.arange(h))
    z = depth
    x = (i - cx) * z / fx
    y = (j - cy) * z / fy

    # Create point cloud
    points = np.stack((x, -y, -z), axis=2).reshape(-1, 3)
    colors = img.reshape(-1, 3) / 255.0

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # 🧩 Compute normals before Poisson reconstruction
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))
    pcd.orient_normals_consistent_tangent_plane(30)

    # 🧩 Poisson reconstruction
    st.info("🧩 Reconstructing 3D mesh...")
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=9)

    # Clean up mesh (optional)
    bbox = pcd.get_axis_aligned_bounding_box()
    mesh = mesh.crop(bbox)
    return mesh

# -----------------------------
# Plotly Visualization
# -----------------------------
def plot_3d(mesh):
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    fig = go.Figure(data=[
        go.Mesh3d(
            x=vertices[:, 0],
            y=vertices[:, 1],
            z=vertices[:, 2],
            i=triangles[:, 0],
            j=triangles[:, 1],
            k=triangles[:, 2],
            color='lightblue',
            opacity=0.6
        )
    ])

    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False)
        ),
        width=800,
        height=700
    )
    st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# File Upload
# -----------------------------
uploaded = st.file_uploader("📤 Upload a 2D image", type=["jpg", "jpeg", "png"])

if uploaded:
    save_path = os.path.join("uploads", uploaded.name)
    os.makedirs("uploads", exist_ok=True)
    with open(save_path, "wb") as f:
        f.write(uploaded.read())

    st.image(save_path, caption="Uploaded Image", use_container_width=True)

    if st.button("🚀 Generate 3D Model"):
        img, depth = estimate_depth(save_path)

        st.subheader("🧠 Depth Map")
        st.image(depth, caption="Estimated Depth", use_container_width=True)

        mesh = depth_to_mesh(img, depth)

        st.subheader("🌍 3D Reconstruction")
        plot_3d(mesh)

        # Save 3D mesh as PLY file
        output_path = os.path.join("models", uploaded.name.split('.')[0] + "_3d.ply")
        os.makedirs("models", exist_ok=True)
        o3d.io.write_triangle_mesh(output_path, mesh)
        st.success(f"✅ 3D mesh saved at: {output_path}")
