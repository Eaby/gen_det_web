from __future__ import annotations
from models.registry import get_model
from models.text_model import infer_text

# controllers/text_controller.py

from models.registry import get_model
from models.text_model import infer_text_report

def run_text_detection(text: str, ckpt: str, threshold: float, device: str):
    model = get_model("text", ckpt, device)
    return infer_text_report(model, text, threshold)
