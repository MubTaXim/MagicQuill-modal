"""
MagicQuill Modal Deployment
Deploy MagicQuill V1 on Modal with GPU support.

Usage:
    1. Download models (one-time): modal run modal_app.py::download_models
    2. Development mode: modal serve modal_app.py
    3. Production deploy: modal deploy modal_app.py
"""

import modal
import os

# Create Modal app
app = modal.App("magicquill")

# Persistent volume for model storage (~25GB)
volume = modal.Volume.from_name("magicquill-models", create_if_missing=True)
MODELS_PATH = "/app/models"

# Docker image with all dependencies
image = (
    modal.Image.from_registry(
        "nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04",
        add_python="3.10"
    )
    .apt_install(
        "libgl1",
        "libglib2.0-0",
        "wget",
        "git",
    )
    # Install PyTorch with CUDA 11.8
    .pip_install(
        "torch==2.1.2",
        "torchvision==0.16.2",
        index_url="https://download.pytorch.org/whl/cu118",
    )
    # Install Gradio and related
    .pip_install(
        "gradio==5.4.0",
        "gradio_client==1.4.2",
        "fastapi",
        "uvicorn",
    )
    # Install ML dependencies
    .pip_install(
        "transformers==4.37.2",
        "accelerate==0.33.0",
        "bitsandbytes==0.42.0",
        "peft==0.13.2",
        "diffusers==0.31.0",
        "safetensors",
        "sentencepiece",
        "tokenizers",
        "einops",
        "timm",
        "scipy",
        "opencv-python",
        "Pillow",
        "numpy",
    )
    # Set working directory and env vars first
    .workdir("/app")
    .env({"PYTHONPATH": "/app:/app/MagicQuill"})
    # Install LLaVA (Clone from GitHub since local submodule is empty)
    .run_commands("git clone https://github.com/haotian-liu/LLaVA.git /app/LLaVA")
    # Copy local pyproject.toml to LLaVA (overwriting repo version as per install-all.sh)
    .add_local_file("pyproject.toml", "/app/LLaVA/pyproject.toml", copy=True)
    # Install LLaVA package
    .run_commands("pip install -e /app/LLaVA")
    # Install project-specific requirements
    .pip_install(
        "webcolors",
        "torchsde",
        "protobuf",
        "huggingface_hub",
    )
    # Add the custom Gradio wheel (must use copy=True to pip install it)
    .add_local_file("gradio_magicquill-0.0.1-py3-none-any.whl", "/app/gradio_magicquill-0.0.1-py3-none-any.whl", copy=True)
    # Install the custom Gradio component
    .pip_install("/app/gradio_magicquill-0.0.1-py3-none-any.whl")
    # Copy essential project files (add last for fast iteration)
    .add_local_file("gradio_run.py", "/app/gradio_run.py")
    .add_local_file("pyproject.toml", "/app/pyproject.toml")
    .add_local_file("requirements.txt", "/app/requirements.txt")
    .add_local_dir("MagicQuill", "/app/MagicQuill")
)


@app.function(
    image=image,
    volumes={MODELS_PATH: volume},
    timeout=3600,
)
def download_models():
    """Download all required models from HuggingFace to the Modal Volume."""
    from huggingface_hub import snapshot_download
    import shutil
    
    print("Starting model download from HuggingFace...")
    
    # Download the entire MagicQuill-models repository
    local_dir = snapshot_download(
        repo_id="LiuZichen/MagicQuill-models",
        local_dir="/tmp/magicquill-models",
        resume_download=True,
    )
    
    print(f"Downloaded to: {local_dir}")
    
    # Copy to the volume
    for item in os.listdir(local_dir):
        src = os.path.join(local_dir, item)
        dst = os.path.join(MODELS_PATH, item)
        
        if os.path.isdir(src):
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            print(f"Copied directory: {item}")
        elif item not in [".gitattributes", "README.md"]:
            shutil.copy2(src, dst)
            print(f"Copied file: {item}")
    
    # Commit the volume changes
    volume.commit()
    
    print("Model download complete!")
    print(f"\nContents of {MODELS_PATH}:")
    for item in os.listdir(MODELS_PATH):
        item_path = os.path.join(MODELS_PATH, item)
        if os.path.isdir(item_path):
            print(f"  📁 {item}/")
        else:
            size = os.path.getsize(item_path) / (1024 * 1024)
            print(f"  📄 {item} ({size:.1f} MB)")


@app.function(
    image=image,
    volumes={MODELS_PATH: volume},
    timeout=3600,  # 1 hour for large downloads
)
def download_checkpoint(
    url: str,
    filename: str = "",
    model_type: str = "checkpoints/SD1.5",
):
    """
    Download a custom checkpoint from HuggingFace to the Modal Volume.
    
    Args:
        url: Direct URL to the .safetensors file (HuggingFace raw file link)
        filename: Name to save as (optional, will extract from URL if not provided)
        model_type: Subfolder in models directory (default: checkpoints/SD1.5)
    
    Usage:
        modal run modal_app.py::download_checkpoint --url "https://huggingface.co/..." --filename "model.safetensors"
    """
    import requests
    from urllib.parse import urlparse, unquote
    
    # Extract filename from URL if not provided
    if not filename:
        parsed = urlparse(url)
        filename = unquote(parsed.path.split("/")[-1])
        if not filename.endswith((".safetensors", ".ckpt")):
            filename = "downloaded_model.safetensors"
    
    # Ensure directory exists
    dest_dir = os.path.join(MODELS_PATH, model_type)
    os.makedirs(dest_dir, exist_ok=True)
    dest_path = os.path.join(dest_dir, filename)
    
    print(f"📥 Downloading: {filename}")
    print(f"   From: {url[:80]}...")
    print(f"   To: {dest_path}")
    
    # Download with progress
    response = requests.get(url, stream=True)
    response.raise_for_status()
    
    total_size = int(response.headers.get('content-length', 0))
    downloaded = 0
    
    with open(dest_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192 * 16):  # 128KB chunks
            f.write(chunk)
            downloaded += len(chunk)
            if total_size > 0:
                pct = (downloaded / total_size) * 100
                print(f"\r   Progress: {pct:.1f}% ({downloaded / 1024 / 1024:.1f} MB)", end="", flush=True)
    
    print()  # newline after progress
    
    # Commit to volume
    volume.commit()
    
    final_size = os.path.getsize(dest_path) / (1024 * 1024)
    print(f"✅ Downloaded: {filename} ({final_size:.1f} MB)")
    print(f"\n📋 To use this model, select it in the Gradio dropdown:")
    print(f"   {model_type}/{filename}")
    
    # List all checkpoints
    print(f"\n📁 All checkpoints in {dest_dir}:")
    for f in os.listdir(dest_dir):
        size = os.path.getsize(os.path.join(dest_dir, f)) / (1024 * 1024)
        print(f"   • {f} ({size:.1f} MB)")


@app.function(
    image=image,
    gpu="A10G",  # 24GB VRAM - can change to "T4" for budget option
    volumes={MODELS_PATH: volume},
    timeout=600,
    scaledown_window=300,  # 5 minutes idle before scaling down
    max_containers=1,  # IMPORTANT: Gradio sessions are in-memory, must use single container
)
@modal.web_server(port=7860, startup_timeout=300)
def run_magicquill():
    """Run the MagicQuill Gradio application."""
    import subprocess
    import sys
    
    # Create symlink so the app can find models at expected path
    app_models = "/app/models"
    if not os.path.exists(app_models):
        os.symlink(MODELS_PATH, app_models)
        print(f"Created symlink: {app_models} -> {MODELS_PATH}")
    
    # Verify models exist
    print(f"Checking models in {MODELS_PATH}...")
    if os.path.exists(MODELS_PATH):
        for item in os.listdir(MODELS_PATH):
            print(f"  Found: {item}")
    else:
        print("WARNING: Models directory not found! Run download_models first.")
    
    # Start the Gradio app
    print("Starting MagicQuill Gradio app...")
    subprocess.Popen(
        [sys.executable, "-c", """
import sys
sys.path.insert(0, '/app')
sys.path.insert(0, '/app/MagicQuill')

# Patch the host binding for Modal
import gradio_run
# The app is already mounted, just run uvicorn
import uvicorn
uvicorn.run(gradio_run.app, host="0.0.0.0", port=7860, timeout_keep_alive=30, proxy_headers=True)
"""],
        cwd="/app",
    )


# For local testing
if __name__ == "__main__":
    print("Use 'modal serve modal_app.py' or 'modal deploy modal_app.py'")
