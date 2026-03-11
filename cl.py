import streamlit as st
import trimesh
import numpy as np
import os
import torch
import cv2
import open3d as o3d
import plotly.graph_objects as go
from torchvision.transforms import Compose, Resize, ToTensor

# -------------------------------------
# 📁 Setup folders
# -------------------------------------
os.makedirs("models", exist_ok=True)
os.makedirs("uploads", exist_ok=True)

# -------------------------------------
# 🧠 Load MiDaS depth estimation model
# -------------------------------------
@st.cache_resource
def load_midas():
    midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    transform = midas_transforms.small_transform
    midas.eval()
    return midas, transform

midas, transform = load_midas()

# -------------------------------------
# 🧩 Generate simple default human model
# -------------------------------------
def generate_human_like_mesh(save_path):
    parts = []
    torso = trimesh.creation.cylinder(radius=0.4, height=1.2)
    torso.apply_translation([0, 0, 1.0])
    parts.append(torso)

    head = trimesh.creation.icosphere(subdivisions=3, radius=0.3)
    head.apply_translation([0, 0, 1.9])
    parts.append(head)

    left_arm = trimesh.creation.cylinder(radius=0.1, height=0.9)
    left_arm.apply_translation([-0.65, 0, 1.3])
    left_arm.apply_transform(trimesh.transformations.rotation_matrix(np.radians(90), [0, 1, 0]))
    right_arm = left_arm.copy()
    right_arm.apply_translation([1.3, 0, 0])
    parts += [left_arm, right_arm]

    left_leg = trimesh.creation.cylinder(radius=0.15, height=1.0)
    left_leg.apply_translation([-0.2, 0, -0.3])
    right_leg = left_leg.copy()
    right_leg.apply_translation([0.4, 0, 0])
    parts += [left_leg, right_leg]

    human = trimesh.util.concatenate(parts)
    human.export(save_path)
    return human

# Create default model if missing
default_model_path = os.path.join("models", "human.obj")
if not os.path.exists(default_model_path):
    generate_human_like_mesh(default_model_path)

# -------------------------------------
# 🧱 Convert 2D image to 3D OBJ using MiDaS
# -------------------------------------
def convert_image_to_obj(image_path, save_path="models/generated_human.obj"):
    # Load and preprocess image
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Apply MiDaS transform — only one unsqueeze to make it [1, 3, H, W]
    input_batch = transform(img_rgb).unsqueeze(0)

    # Estimate depth
    with torch.no_grad():
        depth = midas(input_batch)
        depth = torch.nn.functional.interpolate(
            depth.unsqueeze(1),
            size=img_rgb.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    # Normalize depth map
    depth_np = depth.cpu().numpy()
    depth_np = (depth_np - depth_np.min()) / (depth_np.max() - depth_np.min())

    # Create 3D point cloud
    h, w = depth_np.shape
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    points = np.stack((xx, yy, depth_np * 255), axis=-1).reshape(-1, 3)
    colors = img_rgb.reshape(-1, 3) / 255.0

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # Downsample & create mesh
    pcd = pcd.voxel_down_sample(voxel_size=3.0)
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=8)
    o3d.io.write_triangle_mesh(save_path, mesh)

    return save_path

# -------------------------------------
# 🎨 Streamlit UI
# -------------------------------------
st.title("🧍‍♂️ 360° Human Mesh Viewer & Image-to-3D Converter")

st.sidebar.header("📤 Upload Section")

# Upload 2D image to convert
uploaded_image = st.sidebar.file_uploader(
    "Upload a 2D human image (PNG/JPG)",
    type=["png", "jpg", "jpeg"],
    help="Converts image → 3D OBJ"
)

if uploaded_image:
    img_path = os.path.join("uploads", uploaded_image.name)
    with open(img_path, "wb") as f:
        f.write(uploaded_image.read())

    # ✅ fixed for compatibility
    st.sidebar.image(img_path, caption="Uploaded Image", use_column_width=True)

    if st.sidebar.button("🪄 Convert to 3D"):
        with st.spinner("Converting image to 3D mesh... This might take a minute ⏳"):
            obj_path = convert_image_to_obj(img_path)
        st.sidebar.success("✅ 3D Model Generated!")
        st.session_state["generated_model"] = obj_path

# Upload or view existing models
st.sidebar.header("📦 3D Models")
uploaded_model = st.sidebar.file_uploader(
    "Upload a 3D model",
    type=["obj", "glb", "gltf", "ply"],
    help="Upload your .obj/.glb/.gltf/.ply file"
)

if uploaded_model:
    save_path = os.path.join("models", uploaded_model.name)
    with open(save_path, "wb") as f:
        f.write(uploaded_model.read())
    st.sidebar.success(f"✅ Uploaded: {uploaded_model.name}")

# Choose model to display
model_files = [f for f in os.listdir("models") if f.lower().endswith(('.obj', '.glb', '.gltf', '.ply'))]
model_choice = st.sidebar.selectbox("Choose 3D model to view", model_files)

model_path = os.path.join("models", model_choice)
st.write(f"🎨 Displaying model: **{model_choice}**")

# -------------------------------------
# 🧊 Load and visualize selected model
# -------------------------------------
try:
    mesh = trimesh.load(model_path, force='mesh')
except Exception as e:
    st.error(f"❌ Error loading model: {e}")
    st.stop()

vertices = np.array(mesh.vertices)
faces = np.array(mesh.faces)

fig = go.Figure(
    data=[
        go.Mesh3d(
            x=vertices[:, 0],
            y=vertices[:, 1],
            z=vertices[:, 2],
            i=faces[:, 0],
            j=faces[:, 1],
            k=faces[:, 2],
            color='lightgray',
            opacity=1.0,
            flatshading=True,
        )
    ]
)

fig.update_layout(
    scene=dict(
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        zaxis=dict(visible=False),
        aspectmode='data'
    ),
    margin=dict(l=0, r=0, t=30, b=0),
    height=700,
    title="Interactive 3D Mesh Viewer"
)

st.plotly_chart(fig, use_container_width=True)

st.info("💡 Tip: Upload a PNG/JPG of a human body → click 'Convert to 3D' to auto-generate a realistic OBJ mesh.")
