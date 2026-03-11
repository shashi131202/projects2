import streamlit as st
import torch
import trimesh
import numpy as np
import plotly.graph_objects as go
from PIL import Image
import tempfile
import os
from triposr import TripoSR

# -----------------------------------
# ⚙️ App config
# -----------------------------------
st.set_page_config(page_title="2D → 3D Generator (TripoSR)", layout="wide")

st.title("⭐ 2D → 3D Model Generator using TripoSR")
st.markdown("Convert any 2D image into a 3D mesh using **Stability AI's TripoSR** model — runs locally, no COLMAP required.")

# -----------------------------------
# 📁 Upload image
# -----------------------------------
uploaded_image = st.file_uploader("📸 Upload an image (PNG / JPG)", type=["png", "jpg", "jpeg"])
if uploaded_image is not None:
    image = Image.open(uploaded_image).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

# -----------------------------------
# 🧠 Load TripoSR model
# -----------------------------------
@st.cache_resource
def load_triposr_model():
    st.info("🔄 Loading TripoSR model (first time may take 1–2 minutes)...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TripoSR.from_pretrained("stabilityai/TripoSR", torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
    model.to(device)
    return model, device

model, device = load_triposr_model()

# -----------------------------------
# ▶️ Generate 3D Model
# -----------------------------------
if uploaded_image and st.button("🚀 Generate 3D Model"):
    with st.spinner("Generating 3D model... please wait 20–40 seconds"):
        try:
            # Convert to tensor and process
            mesh = model(image)
            st.success("✅ 3D model generated successfully!")

            # Save to temporary files
            tmp_dir = tempfile.mkdtemp()
            obj_path = os.path.join(tmp_dir, "output.obj")
            ply_path = os.path.join(tmp_dir, "output.ply")
            mesh.export(obj_path)
            mesh.export(ply_path)

            # Display download buttons
            with open(obj_path, "rb") as f:
                st.download_button("⬇️ Download OBJ", f, file_name="generated_model.obj")

            with open(ply_path, "rb") as f:
                st.download_button("⬇️ Download PLY", f, file_name="generated_model.ply")

            # -----------------------------------
            # 🧊 Interactive 3D Viewer
            # -----------------------------------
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
                title="🌀 Interactive 3D Mesh Viewer"
            )
            st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error(f"⚠️ Error: {e}")
