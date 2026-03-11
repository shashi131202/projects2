import streamlit as st
import os
import requests
import time
from PIL import Image
from io import BytesIO
import google.generativeai as genai

# --- Configuration ---
# 1. API Key Setup
try:
    # Use st.secrets for secure deployment
    GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"] 
    MESHY_API_KEY = st.secrets["MESHY_API_KEY"]
except (KeyError, AttributeError):
    # Fallback for local testing (ensure keys are in your environment)
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") 
    MESHY_API_KEY = os.getenv("MESHY_API_KEY")

if not GEMINI_API_KEY or not MESHY_API_KEY:
    st.error("🚨 API Keys not found. Please set GEMINI_API_KEY and MESHY_API_KEY in your environment or Streamlit secrets.")
    st.stop()

# Configure Gemini
genai.configure(api_key=GEMINI_API_KEY)

# Meshy API Setup
MESHY_API_BASE = "https://api.meshy.ai/openapi/v2"
MESHY_HEADERS = {
    'Authorization': f'Bearer {MESHY_API_KEY}',
    'Content-Type': 'application/json'
}
POLL_INTERVAL_SECONDS = 5

# --- Gemini Function (Image to Text) ---
def generate_3d_prompt(image):
    """Generates a detailed prompt/description of the image using Gemini."""
    try:
        model = genai.GenerativeModel('gemini-2.5-flash')
        prompt = (
            "Analyze this 2D image. Provide a **highly detailed, single-paragraph text** "
            "description suitable for use as a prompt in a text-to-3D model generator. "
            "Focus on the main object's shape, color, material, texture, and perspective. "
            "The output must be only the prompt text, without any conversational or introductory phrases."
        )
        response = model.generate_content([prompt, image])
        return response.text.strip()
    except Exception as e:
        st.error(f"An error occurred with the Gemini API: {e}")
        return None

# --- Meshy Function (Text to 3D) ---
def start_meshy_task(prompt):
    """Starts the Text-to-3D task on Meshy AI."""
    st.info("Starting Meshy Text-to-3D generation task (Preview Mode)... This may take a few minutes.")
    
    # Text-to-3D API Request for a 'preview' mesh
    payload = {
        "mode": "preview",
        "prompt": prompt,
        "art_style": "realistic",
        "should_remesh": True,
        # Using a newer model for better results
        "ai_model": "meshy-6" 
    }
    
    try:
        response = requests.post(f"{MESHY_API_BASE}/text-to-3d", headers=MESHY_HEADERS, json=payload)
        response.raise_for_status()  # Raise HTTPError for bad responses (4xx or 5xx)
        
        task_id = response.json().get("result")
        if task_id:
            st.success(f"Meshy task created successfully! Task ID: `{task_id}`")
            return task_id
        else:
            st.error(f"Meshy task creation failed. Response: {response.json()}")
            return None
    except requests.exceptions.RequestException as e:
        st.error(f"Error starting Meshy task: {e}")
        return None

def poll_meshy_task(task_id):
    """Polls the Meshy API for task completion."""
    url = f"{MESHY_API_BASE}/text-to-3d/{task_id}"
    
    status_placeholder = st.empty()
    
    while True:
        try:
            response = requests.get(url, headers=MESHY_HEADERS)
            response.raise_for_status()
            task_data = response.json()
            status = task_data.get("status")
            progress = task_data.get("progress", 0)

            if status == "SUCCEEDED":
                status_placeholder.success("✅ **3D Model Generation SUCCEEDED!**")
                return task_data
            elif status == "FAILED" or status == "CANCELED":
                error_message = task_data.get("task_error", {}).get("message", "Unknown error")
                status_placeholder.error(f"❌ **3D Model Generation {status}.** Error: {error_message}")
                return None
            
            # Update progress
            status_placeholder.warning(f"⏳ **Task Status:** {status} | **Progress:** {progress}% | Retrying in {POLL_INTERVAL_SECONDS} seconds...")
            time.sleep(POLL_INTERVAL_SECONDS)

        except requests.exceptions.RequestException as e:
            status_placeholder.error(f"Error polling Meshy task status: {e}. Stopping.")
            return None

# --- Streamlit App Layout ---
st.set_page_config(page_title="2D Image to 3D Model Generator", layout="wide")
st.title("📸 2D Image to 📦 3D Model AI")
st.markdown(
    """
    This application uses **Gemini AI** to analyze an uploaded 2D image and generate a detailed
    text prompt, which is then fed into the **Meshy AI Text-to-3D API** to create a 3D model.
    """
)
st.divider()

uploaded_file = st.file_uploader(
    "1. Upload a 2D image (JPG, JPEG, PNG) of an object", 
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # Display the uploaded image
    st.subheader("🖼️ Uploaded Image")
    st.image(uploaded_file, caption='Source Image', width=300)
    
    # Convert uploaded file to PIL Image object
    image_data = uploaded_file.read()
    image = Image.open(BytesIO(image_data))
    
    st.divider()

    if st.button("2. Convert Image to 3D Model"):
        
        # Step 1: Generate Prompt with Gemini
        with st.spinner('1/2: Analyzing image and generating 3D prompt with Gemini...'):
            prompt_text = generate_3d_prompt(image)
        
        if prompt_text:
            st.subheader("📝 Generated Gemini Prompt:")
            st.code(prompt_text, language='text')

            # Step 2: Start Meshy Text-to-3D Task
            task_id = start_meshy_task(prompt_text)
            
            if task_id:
                # Step 3: Poll Meshy for Results
                with st.spinner(f"2/2: Generating 3D model with Meshy (Task ID: {task_id})... Please wait."):
                    final_task_data = poll_meshy_task(task_id)
                
                if final_task_data and final_task_data.get("status") == "SUCCEEDED":
                    model_urls = final_task_data.get("model_urls", {})
                    glb_url = model_urls.get("glb")
                    video_url = final_task_data.get("video_url")
                    
                    st.header("📦 Final 3D Model Result")
                    
                    if glb_url:
                        st.download_button(
                            label="⬇️ Download GLB 3D Model",
                            data=requests.get(glb_url).content,
                            file_name=f"gemini_meshy_model_{task_id}.glb",
                            mime="model/gltf-binary"
                        )
                        st.markdown(f"**GLB Download URL:** `[Link]`({glb_url})")
                        
                    if video_url:
                        st.markdown("---")
                        st.subheader("🎥 Preview Video")
                        # Display the video (Meshy provides an MP4 link)
                        st.video(video_url)
                        st.markdown(f"**Preview Video URL:** `[Link]`({video_url})")
                    
                    st.success("You can now download the GLB file and view the preview video!")
                else:
                    st.error("3D model generation failed or was canceled. Please check the Meshy console for details.")