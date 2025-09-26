# from __future__ import annotations
# from typing import Dict, Optional
# from pydantic import BaseModel
# from .image_model import load_image_model
# from .mixed_model import load_mixed_model
# from .text_model import load_text_model
# from __future__ import annotations
# from functools import lru_cache

# class ModelKey(BaseModel):
#     kind: str  # "image" | "mixed" | "text"
#     ckpt: str
#     config: Optional[str] = None

# _CACHE: Dict[str, object] = {}

# def _key(k: ModelKey) -> str:
#     return f"{k.kind}::{k.ckpt}::{k.config or ''}"

# def get_model(kind: str, ckpt: str, device: str = "auto", config: Optional[str] = None):
#     mk = ModelKey(kind=kind, ckpt=ckpt, config=config)
#     key = _key(mk)
#     if key in _CACHE:
#         return _CACHE[key]
#     if kind == "image":
#         model = load_image_model(ckpt_path=ckpt, device=device)
#     elif kind == "mixed":
#         if not config:
#             raise FileNotFoundError("Mixed model requires a YAML config.")
#         model = load_mixed_model(ckpt_path=ckpt, config_path=config, device=device)
#     elif kind == "text":
#         model = load_text_model(ckpt_path=ckpt, device=device)
#     else:
#         raise ValueError(f"Unknown model kind: {kind}")
#     _CACHE[key] = model
#     return model

# models/registry.py
from __future__ import annotations
from typing import Dict, Optional
from pydantic import BaseModel

# Your existing loaders
from .image_model import load_image_model
from .mixed_model import load_mixed_model

# For text: either import a loader or construct the judge here.
# If you already implemented DeepseekTextJudge in models/text_model.py,
# expose a simple loader to keep a uniform API:
from .text_model import DeepseekTextJudge  # or: from .text_model import load_text_model

DEFAULT_TEXT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"

class ModelKey(BaseModel):
    kind: str                # "image" | "mixed" | "text"
    ckpt: str = ""           # HF id or local dir; optional for text
    device: str = "auto"     # <-- include device in the key
    config: Optional[str] = None

# In-process cache (1 model instance per unique key)
_CACHE: Dict[str, object] = {}

def _key(k: ModelKey) -> str:
    # Normalize to avoid duplicate loads from trivial differences
    kind = (k.kind or "").strip().lower()
    ckpt = (k.ckpt or "").strip()
    dev  = (k.device or "auto").strip().lower()
    cfg  = (k.config or "").strip()
    return f"{kind}::{ckpt}::{dev}::{cfg}"

def _norm_device(device: Optional[str]) -> str:
    if not device:
        return "auto"
    d = device.strip().lower()
    return d if d in {"auto", "cpu", "cuda"} else "auto"

def _load_text_model(ckpt_path: str, device: str):
    """
    Uniform loader for text so registry code mirrors image/mixed.
    Accepts either HF repo id or a local directory with save_pretrained() files.
    """
    model_name_or_path = ckpt_path.strip() or DEFAULT_TEXT_MODEL
    return DeepseekTextJudge(model_name_or_path=model_name_or_path, device=device)

def get_model(kind: str,
              ckpt: str = "",
              device: str = "auto",
              config: Optional[str] = None):
    """
    Factory + cache for all models.
    - kind: "image" | "mixed" | "text"
    - ckpt: model path or HF repo id
    - device: "auto" | "cpu" | "cuda"
    - config: (mixed models) YAML config path
    """
    dev = _norm_device(device)
    mk = ModelKey(kind=kind, ckpt=ckpt or "", device=dev, config=config)
    key = _key(mk)

    if key in _CACHE:
        return _CACHE[key]

    kind_l = (kind or "").strip().lower()
    if kind_l == "image":
        model = load_image_model(ckpt_path=ckpt, device=dev)
    elif kind_l == "mixed":
        if not config:
            raise FileNotFoundError("Mixed model requires a YAML config.")
        model = load_mixed_model(ckpt_path=ckpt, config_path=config, device=dev)
    elif kind_l == "text":
        model = _load_text_model(ckpt_path=ckpt, device=dev)
        # If you already have load_text_model(...), use that instead:
        # model = load_text_model(ckpt_path=ckpt, device=dev)
    else:
        raise ValueError(f"Unknown model kind: {kind}")

    _CACHE[key] = model
    return model
