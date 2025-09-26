from __future__ import annotations
from PIL import Image
from models.registry import get_model
from models.image_model import infer_image

# image_controller.py
from PIL import Image
from models.image_uq import run_single_image_with_fisher  # <-- NEW

# Keep the same signature your app expects:
# controllers/image_controller.py

from PIL import Image
from models.image_uq import run_single_image_with_fisher

def run_single_image(
    image: Image.Image,
    resnet_ckpt: str,          # i_ckpt_path
    dkl_ckpt_path: str,        # i_dkl_ckpt_path
    inducing_path: str,        # i_inducing_path
    threshold: float,
    device: str,
    uq_thr_total: float = 0.5,
    uq_thr_frob: float = 0.5,
    uq_thr_entropy: float = 0.5,
    gp_thr_var: float = 0.10,
    mc_samples: int = 20,
    mc_temp: float = 5.0,
    mc_thr_entropy: float = 0.10,
    mc_thr_knowledge: float = 0.10,
    scaler_path: str = "",
    combined_thr: float = 0.1000,
):
    return run_single_image_with_fisher(
        image=image,
        resnet_ckpt=resnet_ckpt,
        dkl_ckpt=dkl_ckpt_path,
        inducing_path=inducing_path,
        threshold=threshold,
        device=device,
        uq_thr_total=float(uq_thr_total),
        uq_thr_frob=float(uq_thr_frob),
        uq_thr_entropy=float(uq_thr_entropy),
        gp_thr_var=float(gp_thr_var),
        mc_samples=int(mc_samples) if mc_samples else 20,
        mc_temp=float(mc_temp) if mc_temp else 5.0,
        mc_thr_entropy=float(mc_thr_entropy),
        mc_thr_knowledge=float(mc_thr_knowledge),
        scaler_path=scaler_path,
        combined_thr=float(combined_thr),
    )


