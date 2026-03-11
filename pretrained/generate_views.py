"""
generate_views.py
Generates multiple novel views from a single input image using a Zero123-style model.
This script assumes you have a Zero123 inference function available (from a repo like
cvlab-columbia/zero123 or SUDO-AI-3D/zero123plus). Adjust import path to your chosen repo.

Outputs images to: ./output_views/

Usage:
    python generate_views.py --input input.jpg --n_views 36 --out_dir output_views
"""

import os
import argparse
from PIL import Image
import numpy as np
import torch

# ---- EDIT: replace with the Zero123 inference import you prefer ----
# Example: from zero123_inference import generate_views_from_image
# The generate_views_from_image function should accept: (pil_image, angles_list) -> list[PIL.Image]
# -------------------------------------------------------------------

def ensure_dir(p):
    if not os.path.exists(p):
        os.makedirs(p, exist_ok=True)

def example_zero123_inference_stub(pil_img, yaw, pitch, device='cuda'):
    """
    STUB: replace with real model inference.
    Example behavior: returns the input image (this is only placeholder).
    Real implementation should call the Zero123 inference model to produce a view with given yaw/pitch.
    """
    # Placeholder: just return a slightly transformed copy
    return pil_img.rotate(yaw, expand=False)

def generate_views_local(input_path, out_dir, n_views=36, device='cuda'):
    pil = Image.open(input_path).convert('RGB')
    ensure_dir(out_dir)

    # Create a list of yaw angles (360 degrees) and optional pitch offset
    yaws = np.linspace(0, 360, n_views, endpoint=False)
    pitch = 0.0

    for i, yaw in enumerate(yaws):
        # Replace this call with actual Zero123 inference call
        out_img = example_zero123_inference_stub(pil, yaw, pitch, device=device)
        out_path = os.path.join(out_dir, f"view_{i:03d}.png")
        out_img.save(out_path)
        print("Saved", out_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="input image path")
    parser.add_argument("--out_dir", default="output_views", help="where to save generated views")
    parser.add_argument("--n_views", type=int, default=36, help="number of novel views to generate")
    parser.add_argument("--device", default="cuda", help="torch device")
    args = parser.parse_args()

    # NOTE: Here you must replace the stub with actual zero123 model inference
    # See README notes below showing commands to run Zero123++ inference.
    generate_views_local(args.input, args.out_dir, args.n_views, device=args.device)
