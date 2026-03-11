import streamlit as st
import trimesh
import numpy as np
import os
import plotly.graph_objects as go
import requests
import time
from PIL import Image
from io import BytesIO
import base64
from dotenv import load_dotenv

# -------------------------------------------
# 🔑 CONFIG
# -------------------------------------------
st.set_page_config(page_title="2D → 3D Mesh Viewer", layout="wide")

load_dotenv()
MESHY_API_KEY = os.getenv("MESHY_API_KEY")
if not MESHY_API_KEY:
    st.error("⚠️ Please set your MESHY_API_KEY in a .env file or environment variable.")
    st.stop()

HEADERS = {
    "Authorization": f"Bearer {MESHY_API_KEY}",
    "Content-Type": "application/json"
}
model_folder = "models"
os.makedirs(model_folder, exist_ok=True)
cache_folder = "cache"
os.makedirs(cache_folder, exist_ok=True)

# -------------------------------------------
# 👤 Generate fallback human mesh
# -------------------------------------------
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

default_model_path = os.path.join(model_folder, "human.obj")
if not os.path.exists(default_model_path):
    generate_human_like_mesh(default_model_path)

# -------------------------------------------
# 🧠 Meshy.ai API integration (v1)
# -------------------------------------------
def encode_image_to_base64(image_path):
    with open(image_path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()

def call_meshy_api(image_path):
    """Submit image to Meshy.ai Image→3D API."""
    image_b64 = encode_image_to_base64(image_path)
    payload = {
        "image_url": image_b64,
        "enable_pbr": True,
        "should_remesh": True,
        "should_texture": True
    }
    resp = requests.post(
        "https://api.meshy.ai/openapi/v1/image-to-3d",
        headers=HEADERS,
        json=payload
    )
    resp.raise_for_status()
    return resp.json()["result"]

def poll_status(task_id, progress_bar, status_text):
    """Poll the Meshy API until job completes."""
    while True:
        time.sleep(5)
        resp = requests.get(f"https://api.meshy.ai/openapi/v1/image-to-3d/{task_id}", headers=HEADERS)
        resp.raise_for_status()
        j = resp.json()
        status = j["status"]
        progress = j.get("progress", 0)
        progress_bar.progress(min(progress / 100, 1.0))
        status_text.text(f"Status: {status} ({progress}%)")

        if status == "SUCCEEDED":
            return j
        elif status in ("FAILED", "CANCELLED"):
            st.error("❌ 3D generation failed.")
            return None

# -------------------------------------------
# 🧊 3D Viewer
# -------------------------------------------
def display_mesh(model_path):
    """Render 3D mesh interactively."""
    try:
        mesh = trimesh.load(model_path, force='mesh')
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return

    vertices = np.array(mesh.vertices)
    faces = np.array(mesh.faces)

    fig = go.Figure(
        data=[go.Mesh3d(
            x=vertices[:, 0],
            y=vertices[:, 1],
            z=vertices[:, 2],
            i=faces[:, 0],
            j=faces[:, 1],
            k=faces[:, 2],
            color='lightgray',
            opacity=1.0,
            flatshading=True,
        )]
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

# -------------------------------------------
# 🎨 UI
# -------------------------------------------
st.title("🧍‍♂️ 2D → 3D Model Viewer using Meshy.ai (v1 API)")

col1, col2 = st.columns([0.5, 1.5])

with col1:
    uploaded_image = st.file_uploader(
        "Upload a 2D image to convert to 3D",
        type=["png", "jpg", "jpeg"],
        help="Supported formats: PNG, JPG, JPEG"
    )

    if uploaded_image:
        image_bytes = uploaded_image.read()
        img = Image.open(BytesIO(image_bytes))
        st.image(img, caption="Uploaded Image Preview", use_container_width=True)

        # cache filename
        cache_file = os.path.join(cache_folder, uploaded_image.name + ".glb")

        if os.path.exists(cache_file):
            st.success("✅ Found cached 3D model — skipping regeneration.")
            model_path = cache_file
        else:
            st.info("🚀 Sending image to Meshy.ai for 3D reconstruction...")
            tmp_path = os.path.join(model_folder, uploaded_image.name)
            with open(tmp_path, "wb") as f:
                f.write(image_bytes)

            try:
                task_id = call_meshy_api(tmp_path)
                st.success(f"Task submitted! Task ID: {task_id}")
                progress_bar = st.progress(0)
                status_text = st.empty()

                result = poll_status(task_id, progress_bar, status_text)
                if result and "model_urls" in result:
                    model_url = result["model_urls"]["glb"]
                    st.info("📥 Downloading generated 3D model...")
                    dl = requests.get(model_url)
                    dl.raise_for_status()
                    with open(cache_file, "wb") as f:
                        f.write(dl.content)
                    st.success("✅ Model downloaded successfully!")
                    model_path = cache_file
                else:
                    st.error("❌ Failed to fetch model URL.")
                    model_path = default_model_path
            except Exception as e:
                st.error(f"⚠️ Error during 3D generation: {e}")
                model_path = default_model_path
    else:
        model_path = None

with col2:
    model_files = [f for f in os.listdir(model_folder) if f.lower().endswith(('.obj', '.glb', '.gltf', '.ply'))]
    if os.path.exists(cache_folder):
        model_files += [f for f in os.listdir(cache_folder) if f.lower().endswith(('.obj', '.glb', '.gltf', '.ply'))]

    model_choice = st.selectbox("📦 Choose model to view", sorted(model_files))
    chosen_path = (
        os.path.join(model_folder, model_choice)
        if os.path.exists(os.path.join(model_folder, model_choice))
        else os.path.join(cache_folder, model_choice)
    )

    st.write(f"🎨 Displaying model: **{model_choice}**")
    display_mesh(chosen_path)

# -------------------------------------------
# 💡 Footer
# -------------------------------------------
st.markdown(
    """
    ---
    **Tips:**
    - Upload a clear, front-facing 2D image.
    - The generation process takes ~30–90 seconds.
    - Generated `.glb` models are cached for reuse.
    - You can upload or view multiple models anytime.
    """
)
