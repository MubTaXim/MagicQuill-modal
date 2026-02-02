# MagicQuill Modal Deployment

Deploy MagicQuill on Modal's serverless GPU infrastructure.

## Prerequisites

1. **Modal Account**: Sign up at [modal.com](https://modal.com)
2. **Modal CLI**: Already installed (`modal --version` shows 1.0.1)
3. **Authentication**: Run `modal token new` if not already authenticated

## Quick Start

### Step 1: Download Models (One-time, ~25GB)

```bash
cd c:\Users\User\Documents\MagicQuillV1\V1
modal run modal_app.py::download_models
```

This downloads all models from HuggingFace to a Modal Volume. Takes ~10-15 minutes.

### Step 1.5: Download Custom Checkpoints (Optional)

You can download any `.safetensors` model (e.g., epiCRealism) directly from a URL:

```bash
# Example: Download epiCRealism Natural Sin
modal run modal_app.py::download_checkpoint --url "https://huggingface.co/philz1337x/epicrealism/resolve/main/epicrealism_naturalSinRC1VAE.safetensors"
```

**Tip**: Always redeploy after downloading new models to see them in the UI:
```bash
modal deploy modal_app.py
```

### Step 2: Test Locally (Development Mode)

```bash
modal serve modal_app.py
```

Opens a temporary URL for testing. Press Ctrl+C to stop.

### Step 3: Deploy to Production

```bash
modal deploy modal_app.py
```

Creates a permanent URL at `https://<your-workspace>--magicquill-run-magicquill.modal.run`

## GPU & Cost

| GPU | VRAM | Cost/hr | Notes |
|-----|------|---------|-------|
| **A10G** (default) | 24GB | ~$1.10 | Best performance |
| T4 | 16GB | ~$0.59 | Budget option |

To change GPU, edit `modal_app.py` line 129:
```python
gpu="T4",  # Change from "A10G" to "T4"
```

## Performance

- **Cold Start**: 2-4 minutes (model loading)
- **Warm Request**: 10-30 seconds
- **Idle Timeout**: 5 minutes (scales to zero)

Modal only charges when the app is actively processing requests.

## Troubleshooting

### Models not found
Run `modal run modal_app.py::download_models` first.

### Container timeout
Increase `startup_timeout` in `modal_app.py` if cold starts fail.

### Out of memory
Switch to A10G GPU (24GB) if using T4 (16GB).
