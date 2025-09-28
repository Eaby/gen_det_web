# models/image_uq.py
from __future__ import annotations
from typing import Dict
import os
import numpy as np
import joblib

import torch
import torch.nn as nn
from PIL import Image
import traceback

from models.registry import get_model
from models.image_model import infer_image
from models.dkl_train_multiple import DKLModel

import sys as _sys
import numpy as _np
import gpytorch
import html

# -----------------------------
# Defaults for combined uncertainty
# -----------------------------
_OPT_WEIGHTS = np.array([9.98481455, 9.99999462,1,3.92038116,6.40387324,1], dtype=np.float64)
_OPT_THRESHOLD = 10.0  # optional default

# -----------------------------
# Plain-language explanations for each metric (shown as tooltips)
# -----------------------------
_EXPLANATIONS = {
    "1 / Total Fisher": (
        "Inverse of overall parameter responsiveness to this image. "
        "Lower = the network’s parameters respond strongly and consistently (more confident). "
        "Higher = weak/uncertain response (less confident)."
    ),
    "1 / Frobenius": (
        "Inverse of the combined sensitivity strength across parameters. "
        "Lower = stable, consistent processing of the image. "
        "Higher = parameters fluctuate more, indicating uncertainty."
    ),
    "1 / Fisher Entropy": (  
        "Inverse of how evenly the model spreads importance across parameters. "
        "Lower = focused, clear importance on a subset of parameters (more reliable). "
        "Higher = importance is scattered (less certain)."
    ),
    "GP Variance": (
        "Uncertainty from the Gaussian Process head. "
        "Lower = the image looks familiar to the model. "
        "Higher = the image seems unusual or out-of-distribution."
    ),
    "MC Entropy of Expected": (
        "Uncertainty of the average prediction across many dropout runs. "
        "Lower = the average prediction is confident and consistent. "
        "Higher = even the average stays uncertain."
    ),
    "MC Knowledge Uncertainty": (
        "Disagreement between predictions across dropout runs. "
        "Lower = the model’s knowledge is stable for this image. "
        "Higher = predictions swing across runs (less certain knowledge)."
    ),
    "Combined (scaled · weights)": (
        "Overall uncertainty score combining Fisher (parameter sensitivity), "
        "GP (statistical uncertainty), and MC Dropout (prediction stability). "
        "Lower = confident across checks. Higher = multiple signals of uncertainty."
    ),
}


# -----------------------------
# Preprocessing (val-style)
# -----------------------------
def _val_transform(image: Image.Image) -> torch.Tensor:
    import torchvision.transforms as T
    tfm = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])
    return tfm(image)

# -----------------------------
# DKL loader + GP variance
# -----------------------------



def stratified_inducing(features, labels, M=1000, device="cpu", seed=42):
    """
    Pick M inducing points in a balanced way between class 0 and class 1.
    Assumes both classes have enough samples.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)

    idx0 = (labels == 0).nonzero(as_tuple=True)[0]
    idx1 = (labels == 1).nonzero(as_tuple=True)[0]

    m0 = M // 2
    m1 = M - m0

    sel0 = idx0[torch.randperm(idx0.numel(), generator=g)[:m0]]
    sel1 = idx1[torch.randperm(idx1.numel(), generator=g)[:m1]]

    sel = torch.cat([sel0, sel1], dim=0)
    sel = sel[torch.randperm(sel.numel(), generator=g)]

    return features[sel].contiguous().to(device).float()

def _load_dkl_model_fixed_inducing(dkl_ckpt_path: str, inducing_path: str, device: str):
    """
    New inference-time loader: ignores 'inducing_path' and reconstructs the DKL
    from the checkpoint alone by matching shapes for inducing points and feat stats.
    """
    from models.dkl_train_multiple import DKLModel
    if not (dkl_ckpt_path and os.path.exists(dkl_ckpt_path)):
        raise FileNotFoundError(f"DKL checkpoint not found: {dkl_ckpt_path}")

    # 1) Peek into the checkpoint to discover shapes
    ckpt = torch.load(dkl_ckpt_path, map_location="cpu")
    sd = ckpt.get("state_dict", {})
    # known possible keys for inducing points
    ip_keys = [
        "gp_model.variational_strategy.inducing_points",
        "mll.model.variational_strategy.inducing_points",
    ]
    ip_key = next((k for k in ip_keys if k in sd), None)
    if ip_key is None:
        raise KeyError("Couldn't find 'inducing_points' in checkpoint state_dict.")
    M, D = sd[ip_key].shape

    mu_key, std_key = "feat_mu", "feat_std"
    has_mu  = mu_key  in sd
    has_std = std_key in sd
    if has_mu and has_std:
        if sd[mu_key].numel() != D or sd[std_key].numel() != D:
            raise ValueError(f"Feature stats dim mismatch: D={D}, "
                             f"mu={sd[mu_key].numel()}, std={sd[std_key].numel()}")

    # 2) Create placeholders with EXACT shapes; values will be overwritten by load_from_checkpoint
    inducing_ph = torch.zeros(M, D)
    feat_mu_ph  = torch.zeros(D)  if has_mu  else None
    feat_std_ph = torch.ones(D)   if has_std else None

    # 3) Load the Lightning module strictly so shapes must match
    kwargs = dict(
        checkpoint_path=dkl_ckpt_path,
        num_classes=1,
        inducing_points=inducing_ph,
        resnet_checkpoint_path=None,
        strict=True,
    )
    if has_mu:  kwargs["feat_mu"]  = feat_mu_ph
    if has_std: kwargs["feat_std"] = feat_std_ph

    model = DKLModel.load_from_checkpoint(**kwargs)
    model.to(device)
    model.eval()
    model.likelihood.eval()
    print(f"[UQ][DKL] loaded from ckpt with M={M}, D={D}, feat_stats={has_mu and has_std}")
    return model

@torch.no_grad()
def _gp_variance_single_image(dkl_model, image: Image.Image, device: str) -> float:
    x = _val_transform(image).unsqueeze(0).to(device)
    with gpytorch.settings.fast_pred_var(True):
        fdist = dkl_model(x)
        ydist = dkl_model.likelihood(fdist)
    return float(ydist.variance.mean().item())


# -----------------------------
# MC Dropout (Entropy of Expected + Knowledge Uncertainty)
# -----------------------------
def _enable_dropout(m: torch.nn.Module):
    for module in m.modules():
        if isinstance(module, nn.Dropout) or module.__class__.__name__.lower().startswith("dropout"):
            module.train()

@torch.no_grad()
def _mc_dropout_single_image(
    model: torch.nn.Module,
    image: Image.Image,
    device: str,
    num_samples: int = 20,
    temperature: float = 5.0,
):
    model.eval()
    _enable_dropout(model)

    x = _val_transform(image).unsqueeze(0).to(device)
    preds = []
    for _ in range(max(1, num_samples)):
        logits = model(x)
        prob = torch.sigmoid(logits / temperature).squeeze().detach().cpu().item()
        preds.append(prob)
    preds = np.asarray(preds, dtype=np.float64)

    def _H(p):
        p = np.clip(p, 1e-12, 1.0 - 1e-12)
        return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))

    p_mean = float(np.mean(preds))
    ent_of_expected = float(_H(p_mean))           # H(E[p])
    expected_entropy = float(np.mean(_H(preds)))  # E[H(p])
    knowledge_uncertainty = float(ent_of_expected - expected_entropy)
    return ent_of_expected, knowledge_uncertainty

# -----------------------------
# Fisher: layerwise (keep only 3 metrics), then aggregate to 3 scalars
# -----------------------------
def _fisher_layerwise_single(
    model: torch.nn.Module,
    x: torch.Tensor,
    layers_keep=("classifier.1", "classifier.4", "classifier.7"),
    epsilon: float = 1e-12,
) -> Dict[str, Dict[str, float]]:
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    logits = model(x).squeeze(-1)  # [1]

    p0 = p1 = 0.5
    grads = {}
    for y in (0, 1):
        model.zero_grad()
        target = torch.tensor([float(y)], dtype=torch.float32, device=x.device)
        loss = criterion(logits, target)
        loss.backward(retain_graph=True)
        gdict = {}
        for name, p in model.named_parameters():
            if p.grad is not None and p.requires_grad and any(k in name for k in layers_keep):
                gdict[name] = p.grad.detach().clone()
        grads[y] = gdict

    fisher_info = {}
    for name in grads[0].keys():
        g0, g1 = grads[0][name], grads[1][name]
        fisher_info[name] = p0 * (g0 ** 2) + p1 * (g1 ** 2)

    out: Dict[str, Dict[str, float]] = {}
    for name, ft in fisher_info.items():
        diag = ft.flatten().detach().cpu()
        total_fisher = float(diag.sum().item())
        frob = float(torch.sqrt((diag ** 2).sum()).item())
        if total_fisher > 0:
            p_i = diag / (total_fisher + epsilon)
            ent = float((-(p_i * torch.log(p_i + epsilon))).sum().item())
        else:
            ent = 0.0
        out[name] = {
            "Total Fisher Information (Trace)": total_fisher,
            "Frobenius Norm": frob,
            "Entropy-based Measure": ent,
        }
    return out

def _aggregate_fisher_across_layers(layerwise: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    total_sum = 0.0
    frob_sum = 0.0
    ent_sum = 0.0
    n = max(1, len(layerwise))
    for m in layerwise.values():
        total_sum += m["Total Fisher Information (Trace)"]
        frob_sum  += m["Frobenius Norm"]
        ent_sum   += m["Entropy-based Measure"]
    return {
        "Total Fisher Information (Trace)": total_sum,
        "Frobenius Norm": frob_sum,
        "Entropy-based Measure": ent_sum / n,
    }

def _collect_fisher_metrics(model: torch.nn.Module, image: Image.Image, device: str) -> Dict[str, float]:
    x = _val_transform(image).unsqueeze(0).to(device)
    per_layer = _fisher_layerwise_single(model, x)
    agg = _aggregate_fisher_across_layers(per_layer)
    return {
        "fisher_total":   agg["Total Fisher Information (Trace)"],
        "fisher_frob":    agg["Frobenius Norm"],
        "fisher_entropy": agg["Entropy-based Measure"],
    }

def _meaning_cell(name: str) -> str:
    """Small tooltip icon with plain-language meaning."""
    text = _EXPLANATIONS.get(name, "")
    # Using title= for a native tooltip; keep the cell narrow.
    return (
        f"<td style='text-align:center;width:24px'>"
        f"<span title=\"{text}\">?</span>"
        f"</td>"
    )


# -----------------------------
# Public API used by controller/UI
# -----------------------------
def run_single_image_with_fisher(
    image: Image.Image,
    resnet_ckpt: str,
    dkl_ckpt: str,
    inducing_path: str="",
    threshold: float=0.5,
    device: str="auto",
    # Fisher thresholds (inverse)
    uq_thr_total: float = 0.5,
    uq_thr_frob: float = 0.5,
    uq_thr_entropy: float = 0.5,
    # GP/DKL threshold
    gp_thr_var: float = 0.10,
    # MC Dropout config + thresholds
    mc_samples: int = 20,
    mc_temp: float = 5.0,
    mc_thr_entropy: float = 0.10,
    mc_thr_knowledge: float = 0.10,
    # Combined uncertainty
    scaler_path: str = "",
    combined_thr: float = 0.1000,
):
    if image is None:
        return [], "<h4>Image Inference</h4><p style='color:#d93025'>Please upload an image.</p>"

    dev = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")

    # Load base CNN (ResNet) for label + Fisher + MC
    if not resnet_ckpt or os.path.isdir(resnet_ckpt) or not os.path.exists(resnet_ckpt):
        msg = (f"<h4>Image Inference</h4>"
               f"<p style='color:#d93025'>Invalid ResNet checkpoint: <code>{resnet_ckpt if resnet_ckpt else '(empty)'}</code></p>")
        return [(image, "Invalid checkpoint")], msg
    try:
        model = get_model("image", resnet_ckpt, dev)
    except Exception as e:
        return ([(image, "Load error")],
                f"<h4>Image Inference</h4><p style='color:#d93025'>Failed to load ResNet ckpt: "
                f"<code>{resnet_ckpt}</code><br>{type(e).__name__}: {e}</p>")

    # Base prediction
    label, pnat = infer_image(model, image, threshold)

    # Fisher (3 scalars) -> inverse uncertainties
    fisher = _collect_fisher_metrics(model, image, dev)
    eps = 1e-12
    fisher_total_unc   = 1.0 / (float(fisher["fisher_total"])   + eps)
    fisher_frob_unc    = 1.0 / (float(fisher["fisher_frob"])    + eps)
    fisher_entropy_unc = 1.0 / (float(fisher["fisher_entropy"]) + eps)

    # GP variance (optional)
    print("[UQ] Checking GP block:", dkl_ckpt, "exists:", os.path.exists(dkl_ckpt))
    gp_var = None
    if dkl_ckpt and os.path.exists(dkl_ckpt):

        try:
            dkl_model = _load_dkl_model_fixed_inducing(dkl_ckpt, inducing_path, dev)
            gp_var = _gp_variance_single_image(dkl_model, image, dev)
            print("[UQ] GP variance computed:", gp_var)
        except Exception as e:
            print("[UQ] GP variance failed:", repr(e))
            traceback.print_exc()
            gp_var = None 
    else:
        print("[UQ] GP block skipped (bad path or missing file)")  

    # MC Dropout
    try:
        mc_ent_of_expected, mc_knowledge = _mc_dropout_single_image(
            model, image, dev, num_samples=int(mc_samples), temperature=float(mc_temp)
        )
    except Exception:
        mc_ent_of_expected, mc_knowledge = float("nan"), float("nan")

    # Decisions (accept if uncertainty < threshold)
    def badge(ok: bool) -> str:
        return ('<span style="background:#18a999;color:white;padding:2px 6px;border-radius:6px;font-weight:700">ACCEPT</span>'
                if ok else
                '<span style="background:#d93025;color:white;padding:2px 6px;border-radius:6px;font-weight:700">REJECT</span>')

    dec_total   = badge(fisher_total_unc   < float(uq_thr_total))
    dec_frob    = badge(fisher_frob_unc    < float(uq_thr_frob))
    dec_entropy = badge(fisher_entropy_unc < float(uq_thr_entropy))
    dec_gp      = badge(gp_var < float(gp_thr_var)) if gp_var is not None else "<em>—</em>"
    dec_mc_ent  = badge(mc_ent_of_expected < float(mc_thr_entropy)) if not np.isnan(mc_ent_of_expected) else "<em>—</em>"
    dec_mc_ku   = badge(mc_knowledge       < float(mc_thr_knowledge)) if not np.isnan(mc_knowledge)       else "<em>—</em>"

    # Combined uncertainty (StandardScaler + weights)
    combined_val = None
    combined_badge = "<em>—</em>"
    try:
        print("[UQ][Combined] scaler_path:", scaler_path, "exists:", os.path.exists(scaler_path) if scaler_path else False)

        # Assemble raw feature vector
        feats = np.array([
            fisher_total_unc,
            fisher_frob_unc,
            fisher_entropy_unc,
            (gp_var if gp_var is not None else 0.0),
            (mc_ent_of_expected if not np.isnan(mc_ent_of_expected) else 0.0),
            (mc_knowledge       if not np.isnan(mc_knowledge)       else 0.0),
        ], dtype=np.float64).reshape(1, -1)

        # Replace non-finite just in case
        if not np.all(np.isfinite(feats)):
            print("[UQ][Combined] non-finite feats detected, sanitizing:", feats)
            feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

        if scaler_path and os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
            # Basic sanity checks
            n_in = getattr(scaler, "n_features_in_", None)
            print("[UQ][Combined] loaded scaler:", type(scaler).__name__, "n_features_in_:", n_in)
            if hasattr(scaler, "transform") and (n_in in (None, 6)):
                feats_norm = scaler.transform(feats)  # shape (1, 6)
                if feats_norm.shape[1] != 6:
                    raise ValueError(f"Scaler transformed to {feats_norm.shape[1]} features (expected 6).")
                combined_val = float(np.dot(feats_norm[0], _OPT_WEIGHTS))
                combined_badge = badge(combined_val < float(combined_thr))
                print("[UQ][Combined] value:", combined_val)
            else:
                raise ValueError(f"Scaler expects {n_in} features (expected 6) or lacks transform().")
        else:
            print("[UQ][Combined] No scaler provided; skipping combined.")
    except Exception as e:
        print("[UQ][Combined] failed:", repr(e))
        traceback.print_exc()
        combined_val = None
        combined_badge = "<em>—</em>"

    # # Overall decision = all available checks must accept
    # checks = [
    #     (fisher_total_unc   < float(uq_thr_total)),
    #     (fisher_frob_unc    < float(uq_thr_frob)),
    #     (fisher_entropy_unc < float(uq_thr_entropy)),
    # ]
    # if gp_var is not None:
    #     checks.append(gp_var < float(gp_thr_var))
    # if not np.isnan(mc_ent_of_expected):
    #     checks.append(mc_ent_of_expected < float(mc_thr_entropy))
    # if not np.isnan(mc_knowledge):
    #     checks.append(mc_knowledge < float(mc_thr_knowledge))
    # if combined_val is not None:
    #     checks.append(combined_val < float(combined_thr))
    # overall_badge = badge(all(checks))
        # Overall decision = only Combined Uncertainty
    if combined_val is not None:
        overall_badge = badge(combined_val < float(combined_thr))
    else:
        overall_badge = "<em>—</em>"


    # Summary table
    # Summary table (4 columns only)
    rows = [
        f"<tr><td>1 / Total Fisher</td><td>{fisher_total_unc:.6f}</td><td>{float(uq_thr_total):.6f}</td><td>{dec_total}</td></tr>",
        f"<tr><td>1 / Frobenius</td><td>{fisher_frob_unc:.6f}</td><td>{float(uq_thr_frob):.6f}</td><td>{dec_frob}</td></tr>",
        f"<tr><td>1 / Fisher Entropy</td><td>{fisher_entropy_unc:.6f}</td><td>{float(uq_thr_entropy):.6f}</td><td>{dec_entropy}</td></tr>",  # <- rename here if you changed the key
        f"<tr><td>GP Variance</td><td>{(gp_var if gp_var is not None else float('nan')):.6f}</td><td>{float(gp_thr_var):.6f}</td><td>{dec_gp}</td></tr>",
        f"<tr><td>MC Entropy of Expected</td><td>{mc_ent_of_expected:.6f}</td><td>{float(mc_thr_entropy):.6f}</td><td>{dec_mc_ent}</td></tr>",
        f"<tr><td>MC Knowledge Uncertainty</td><td>{mc_knowledge:.6f}</td><td>{float(mc_thr_knowledge):.6f}</td><td>{dec_mc_ku}</td></tr>",
        f"<tr><td><b>Combined (scaled · weights)</b></td><td>{(combined_val if combined_val is not None else float('nan')):.6f}</td><td>{float(combined_thr):.6f}</td><td>{combined_badge}</td></tr>",
    ]

    # Slightly nicer table styling
    # Build tbody without f-strings (avoids backslash-in-expression issue)
    tbody_html = ''.join([r.replace('<td', '<td style="padding:8px 10px;"') for r in rows])

    table = (
        "<table style='font-size:13px;border-collapse:separate;border-spacing:0;min-width:360px;"
        "border:1px solid #e5e7eb;border-radius:8px;overflow:hidden'>"
        "<thead style='background:#f3f4f6'>"
        "<tr>"
        "<th style='text-align:left;padding:8px 10px;border-bottom:1px solid #e5e7eb'>Uncertainty</th>"
        "<th style='padding:8px 10px;border-bottom:1px solid #e5e7eb'>Value</th>"
        "<th style='padding:8px 10px;border-bottom:1px solid #e5e7eb'>Threshold</th>"
        "<th style='padding:8px 10px;border-bottom:1px solid #e5e7eb'>Decision</th>"
        "</tr></thead>"
        "<tbody>" + tbody_html + "</tbody></table>"
    )




    # Explanations box shown on the side (escape text for safety)
    _expl_items = []
    # keep display order similar to table:
    order = [
        "1 / Total Fisher",
        "1 / Frobenius",
        "1 / Fisher Entropy",  # match the rename above
        "GP Variance",
        "MC Entropy of Expected",
        "MC Knowledge Uncertainty",
        "Combined (scaled · weights)",
    ]
    for key in order:
        if key not in _EXPLANATIONS:  # handle case where you didn't rename
            continue
        _expl_items.append(
            f"<li style='margin:6px 0'><b>{html.escape(key)}:</b> {html.escape(_EXPLANATIONS[key])}</li>"
        )

    explanations_html = (
        "<div style='padding:12px 14px;background:#f9fafb;border:1px solid #e5e7eb;"
        "border-radius:10px;font-size:13px;line-height:1.45;min-width:280px'>"
        "<div style='font-weight:600;margin-bottom:6px'>What these uncertainties mean</div>"
        "<ul style='margin:0 0 0 18px;padding:0'>"
        + "".join(_expl_items) +
        "</ul>"
        "<div style='margin-top:10px;font-size:12px;color:#6b7280'>"
        "Lower values generally indicate higher confidence."
        "</div>"
        "</div>"
    )

    # Place table (left) and explanations (right) side-by-side responsively
    two_col = (
        "<div style='display:flex;gap:16px;align-items:flex-start;flex-wrap:wrap'>"
        f"  <div style='flex:1 1 420px'>{table}</div>"
        f"  <aside style='flex:1 1 320px'>{explanations_html}</aside>"
        "</div>"
    )

    html_out = (
        "<h4>Image Inference</h4>"
        f"<p>Prediction: <b>{label}</b> (pNatural={pnat:.2f}) · Overall (Combined): {overall_badge}</p>"
        "<div style='margin-top:8px;margin-bottom:6px'><b>Uncertainty (higher is worse):</b></div>"
        + two_col
    )


    caption = f"{label} (pNatural={pnat:.2f}) · {overall_badge}"
    return [(image, caption)], html_out

# Backward-compatible alias (now runs full UQ stack)
def run_single_image_fisher_only(image: Image.Image, ckpt: str, threshold: float, device: str):
    return run_single_image_with_fisher(
        image=image,
        resnet_ckpt=ckpt,
        dkl_ckpt="",
        inducing_path="",
        threshold=threshold,
        device=device,
    )
