# simple_top3_app.py — FULLY OFFLINE (no internet calls)
# Upload image → Predict (Top-3 only) → Reset
# Requirements: gradio, pillow, torch, transformers

import argparse
from pathlib import Path

import gradio as gr
from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F
from transformers import (
    AutoConfig,
    AutoImageProcessor,
    AutoModelForImageClassification,
)

# ==== CLI (single parameter) ====
parser = argparse.ArgumentParser(description="Plant Disease Classifier — OFFLINE")
parser.add_argument(
    "--local-model-dir",
    required=True,
    help="Path to a local directory with model.safetensors + config.json (optional: preprocessor_config.json)",
)
parser.add_argument("--img-size", type=int, default=224, help="Fallback resize if no processor/image_size in config")
parser.add_argument("--host", default="localhost")
parser.add_argument("--port", type=int, default=7860)
args = parser.parse_args()

LOCAL_MODEL_DIR = Path(args.local_model_dir)
IMSZ_FALLBACK = int(args.img_size)

# ==== Validations ====
if not LOCAL_MODEL_DIR.exists():
    raise FileNotFoundError(f"Local model dir not found: {LOCAL_MODEL_DIR}")
if not (LOCAL_MODEL_DIR / "model.safetensors").exists():
    raise FileNotFoundError("model.safetensors not found in the local model directory")
if not (LOCAL_MODEL_DIR / "config.json").exists():
    raise FileNotFoundError("config.json not found in the local model directory (required for offline inference)")

# ==== Load config/model/processor strictly from disk ====
config = AutoConfig.from_pretrained(str(LOCAL_MODEL_DIR), local_files_only=True)
model = AutoModelForImageClassification.from_pretrained(
    str(LOCAL_MODEL_DIR),
    config=config,
    local_files_only=True,
)

# Try loading processor
_processor = None
try:
    _processor = AutoImageProcessor.from_pretrained(str(LOCAL_MODEL_DIR), local_files_only=True)
    print("Preprocessor loaded:", type(_processor).__name__)
except Exception as e:
    _processor = None
    print("No preprocessor found; using manual preprocessing.", e)

# ==== Device ====
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# ==== Labels mapping ====
if hasattr(config, "id2label") and config.id2label:
    try:
        id2label = [config.id2label[i] for i in sorted(config.id2label.keys())]
    except Exception:
        keyed = {int(k): v for k, v in config.id2label.items()}
        id2label = [keyed[i] for i in sorted(keyed.keys())]
else:
    id2label = [f"class_{i}" for i in range(getattr(config, "num_labels", 2))]

# ==== Preprocessing ====
IMSIZE = getattr(config, "image_size", None) or IMSZ_FALLBACK
IM_MEAN = [0.485, 0.456, 0.406]
IM_STD = [0.229, 0.224, 0.225]


def _ensure_pil(x):
    if x is None:
        return None
    if isinstance(x, Image.Image):
        return x
    if isinstance(x, np.ndarray):
        return Image.fromarray(x)
    return Image.open(x)


def _preprocess(img: Image.Image) -> torch.Tensor:
    # Use processor if available, otherwise manual preprocessing
    if _processor is not None:
        inputs = _processor(images=img, return_tensors="pt")
        if "pixel_values" in inputs:
            return inputs["pixel_values"]

    img = img.convert("RGB").resize((IMSIZE, IMSIZE), Image.Resampling.BICUBIC)
    arr = np.asarray(img).astype("float32") / 255.0
    arr = (arr - np.array(IM_MEAN, dtype="float32")) / np.array(IM_STD, dtype="float32")
    arr = np.transpose(arr, (2, 0, 1))  # HWC -> CHW
    tensor = torch.from_numpy(arr).unsqueeze(0)  # (1, C, H, W)
    return tensor


def _extract_health_status(label: str) -> str:
    """
    Extract health status from a label and format it nicely:
    - If label is "Tomato___Late_blight" → "Late blight"
    - If no separator, just clean the label
    - Replace underscores by spaces
    """
    if "___" in label:
        _, status = label.split("___", 1)
    elif " - " in label:
        # e.g. "Tomato - Late blight"
        parts = label.split(" - ", 1)
        status = parts[1]
    else:
        status = label

    status = status.replace("_", " ").strip()
    return status


# ==== INFERENCE (TOP-3) ====
@torch.inference_mode()
def predict_top3(img):
    img = _ensure_pil(img)
    if img is None:
        return {}

    x = _preprocess(img).to(device)
    logits = model(x).logits
    probs = F.softmax(logits, dim=-1)[0]

    topk = min(3, probs.shape[-1])
    scores, idxs = torch.topk(probs, k=topk)

    health_dict = {}

    for s, i in zip(scores.tolist(), idxs.tolist()):
        raw_label = id2label[i] if i < len(id2label) else f"class_{i}"
        status = _extract_health_status(raw_label)
        health_dict[status] = float(s)

    return health_dict


def reset_all():
    # Reset image and health status predictions
    return None, {}


# ==== UI ====
with gr.Blocks(title="Plant Disease Classifier — OFFLINE") as demo:
    gr.Markdown(
        f"""
        ## Plant Disease Classifier (Offline)
        Running **offline** from: `{LOCAL_MODEL_DIR}`

        **Model**: `{getattr(config, 'architectures', ['Unknown'])[0]}`  
        **Num labels**: {getattr(config, 'num_labels', len(id2label))}  
        **Image size**: {IMSIZE}px
        """
    )

    inp = gr.Image(type="pil", label="Upload image")

    btn_predict = gr.Button("Predict", variant="primary")
    btn_reset = gr.Button("Reset")

    # Only keep the Top-3 health statuses block
    out_top3 = gr.Label(num_top_classes=3, label="Plant and health status probabilties(Top-3)")

    btn_predict.click(predict_top3, inputs=inp, outputs=out_top3)
    btn_reset.click(reset_all, outputs=[inp, out_top3])


if __name__ == "__main__":
    demo.launch(server_name=args.host, server_port=args.port)
