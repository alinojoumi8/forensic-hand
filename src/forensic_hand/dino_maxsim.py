"""Frozen Multi-Layer DINOv2 Ink-Patch MaxSim signature scorer (optional ML research module).

Supports two locked, versioned profiles using frozen Apache 2.0 Meta DINOv2-with-registers
backbones (zero backbone fine-tuning; generalization evaluated on the recorded benchmark sets):

  - "light"    (default): dinov2_vitl14_reg (304M) @ 280x560, layers (14, 16, 17, 19)
  - "flagship" (local GPU): dinov2_vitg14_reg (1.1B) @ 280x560, layers (25, 27, 29, 31)

Method
1. Preprocess with speck-resistant Otsu [0.5, 99.5] percentile cropping onto a pure-white
   1:2 canvas resized to 280x560 (20x40 = 800 patches of 14x14 px), preserving original
   greyscale ink darkness.
2. Extract normalized intermediate ViT patch tokens at the profile's mid-upper layers and
   keep only the top-128 ink-bearing patches (ignoring white background padding).
3. Compute bidirectional Ink-Patch MaxSim distance between signatures:
       d(A, B) = 1 - 0.5 * (mean_{a in A} max_{b in B} cos(a, b)
                          + mean_{b in B} max_{a in A} cos(b, a))
4. Score each layer L with the same writer-normalized forensic log-ratio as writer.py:
       log_ratio_L = clip(ln((d_L + floor) / (s_L + floor)), -2.5, 2.5)
       nn_score    = -sum(w_L * log_ratio_L)
5. Optionally blend 70% DINOv2 MaxSim (mix3: mean + closest-2 + bidirectional union-bank)
   + 20% native-resolution forensic line-quality (line_quality.py, 12 micro-kinematics)
   + 10% handcrafted 12-group writer score (writer.py).

Core forensic-hand stays dependency-light: PyTorch and torchvision are imported lazily only
when DinoScorer is instantiated (`pip install "forensic-hand[ml]"`).

Status: Standalone `fhand dino-score` and the Workbench AI screen produce raw research scores
(not likelihood ratios and not calibrated for casework). To calibrate and release a DINOv2 v2
profile for casework LRs, run the full pre-registered Stage 4 workflow
(`fhand calibrate --dino-profile ...` / `prereg` / `stamp-file` / `validate` / `release` / `score`).
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import math
import os
import shutil
import stat
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from . import line_quality, writer
from .config import DEFAULTS
from .imaging import on_white

DINO_FEATURE_VERSION = 1
RAW_SCORE_STATUS = "Raw research score. Not a likelihood ratio. Not validated for casework verdicts."

AGGREGATIONS: tuple[str, ...] = ("mix3", "mean", "union_bi", "min2")
DEFAULT_AGGREGATION = "mix3"

PATCH_SIZE = 14
FLOOR = 0.01
LOG_RATIO_LIMIT = 2.5
MAX_INK_PATCHES = 128
INK_PATCH_THRESHOLD = 0.012
MAX_DECODED_BYTES = 512 * 1024 * 1024  # 512 MiB retained + decode/copy headroom

# Verified SHA-256 tree digest over all 157 .py files in upstream facebookresearch/dinov2 (main).
EXPECTED_DINOV2_REPO_TREE_SHA256 = "7b3c63adc5bebd6a10fd7b8a98585adc07fd9fe0c498655d1d598b8d29ef1a7c"

# Pillow stores 3-channel and LA modes as 4-byte padded INT32 pixels in libImaging/Storage.c.
_MODE_BYTES_PER_PIXEL: dict[str, int] = {
    "1": 1,
    "L": 1,
    "P": 1,
    "I;16": 2,
    "I;16L": 2,
    "I;16B": 2,
    "I;16N": 2,
    "LA": 4,
    "La": 4,
    "PA": 4,
    "RGB": 4,
    "YCbCr": 4,
    "LAB": 4,
    "HSV": 4,
    "RGBA": 4,
    "RGBX": 4,
    "RGBa": 4,
    "CMYK": 4,
    "I": 4,
    "F": 4,
}


def estimate_decoded_bytes(width: int, height: int, mode: str | None = "RGB") -> int:
    """Upper-bound uncompressed pixel buffer bytes for an image of (width, height, mode)."""
    bpp = _MODE_BYTES_PER_PIXEL.get(mode or "", 4)
    return max(0, int(width)) * max(0, int(height)) * bpp

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class DinoError(Exception):
    """The DINOv2 scorer could not run. The message is plain language."""


@dataclass(frozen=True)
class DinoProfile:
    name: str
    backbone: str
    height: int
    width: int
    layers: tuple[int, ...]
    layer_weights_equal: tuple[float, ...]
    layer_weights_simplex4: tuple[float, ...]
    checkpoint_filename: str = ""
    checkpoint_sha256: str = ""
    hybrid_layer_weights: str = "equal"
    hybrid_nn_weight: float = 0.70
    hybrid_hand_weight: float = 0.10
    hybrid_lq_weight: float = 0.20
    params_millions: int = 0
    description: str = ""


# Locked profiles verified across 11 signature datasets (4 train-weight + 7 strictly unseen).
PROFILES: dict[str, DinoProfile] = {
    "light": DinoProfile(
        name="light",
        backbone="dinov2_vitl14_reg",
        height=280,
        width=560,
        layers=(14, 16, 17, 19),
        layer_weights_equal=(0.25, 0.25, 0.25, 0.25),
        layer_weights_simplex4=(0.49118, 0.25947, 0.16532, 0.08403),
        checkpoint_filename="dinov2_vitl14_reg4_pretrain.pth",
        checkpoint_sha256="36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51",
        hybrid_layer_weights="equal",
        hybrid_nn_weight=0.70,
        hybrid_hand_weight=0.10,
        hybrid_lq_weight=0.20,
        params_millions=304,
        description="Practical DINOv2-Large (304M) @ 280x560 — ~3x faster, runs well on CPU or mid-range GPU.",
    ),
    "flagship": DinoProfile(
        name="flagship",
        backbone="dinov2_vitg14_reg",
        height=280,
        width=560,
        layers=(25, 27, 29, 31),
        layer_weights_equal=(0.25, 0.25, 0.25, 0.25),
        layer_weights_simplex4=(0.65400, 0.29117, 0.05483, 0.00000),
        checkpoint_filename="dinov2_vitg14_reg4_pretrain.pth",
        checkpoint_sha256="746ecb8c6301c645c5c855be91687d274587d6e48fdaec4a729753160b34a283",
        hybrid_layer_weights="simplex4",
        hybrid_nn_weight=0.70,
        hybrid_hand_weight=0.10,
        hybrid_lq_weight=0.20,
        params_millions=1100,
        description="Flagship DINOv2-Giant (1.1B) @ 280x560 — strongest cross-script & smartphone accuracy (GPU recommended).",
    ),
}

DEFAULT_PROFILE = "light"

# Locked TRAIN_4 handcrafted weights used in the 85/15 hybrid benchmarks (CEDAR/Bengali/Hindi/Dutch).
# Users may override with any valid 12-group weights dict from `fhand weights`.
DEFAULT_HAND_WEIGHTS: dict[str, float] | None = None


def get_profile(name: str = DEFAULT_PROFILE) -> DinoProfile:
    if name not in PROFILES:
        valid = ", ".join(sorted(PROFILES))
        raise DinoError(f"unknown DINOv2 profile '{name}'; choose one of: {valid}")
    return PROFILES[name]


def resolve_blend_weights(
    profile: DinoProfile,
    mode: str = "hybrid",
    nn_weight: float | None = None,
    hand_weight: float | None = None,
    lq_weight: float | None = None,
) -> tuple[float, float, float]:
    """Resolve and validate (neural, handcrafted, line_quality) blend weights for a profile & mode."""
    if mode not in ("hybrid", "neural"):
        raise DinoError(f"unknown mode '{mode}'; choose 'hybrid' or 'neural'")
    for w_name, raw_val in (("nn_weight", nn_weight), ("hand_weight", hand_weight), ("lq_weight", lq_weight)):
        if isinstance(raw_val, bool):
            raise DinoError(f"{w_name} must be a number between 0 and 1 (got {raw_val!r})")
    if mode == "neural":
        if nn_weight is not None and (not math.isfinite(float(nn_weight)) or abs(float(nn_weight) - 1.0) > 1e-6):
            raise DinoError("mode 'neural' requires neural weight 1.0 (omit --dino-nn-weight or use mode 'hybrid')")
        if hand_weight is not None and (not math.isfinite(float(hand_weight)) or abs(float(hand_weight)) > 1e-6):
            raise DinoError("mode 'neural' cannot use a positive handcrafted weight")
        if lq_weight is not None and (not math.isfinite(float(lq_weight)) or abs(float(lq_weight)) > 1e-6):
            raise DinoError("mode 'neural' cannot use a positive line-quality weight")
        return 1.0, 0.0, 0.0

    if nn_weight is None and hand_weight is None and lq_weight is None:
        w_nn, w_h, w_lq = profile.hybrid_nn_weight, profile.hybrid_hand_weight, profile.hybrid_lq_weight
    elif hand_weight is None and lq_weight is None:
        w_nn = float(nn_weight)
        rem = max(0.0, 1.0 - w_nn)
        base_rem = profile.hybrid_hand_weight + profile.hybrid_lq_weight
        h_share = (profile.hybrid_hand_weight / base_rem) if base_rem > 0 else 0.5
        w_h, w_lq = rem * h_share, rem * (1.0 - h_share)
    else:
        w_nn = profile.hybrid_nn_weight if nn_weight is None else float(nn_weight)
        w_h = profile.hybrid_hand_weight if hand_weight is None else float(hand_weight)
        w_lq = profile.hybrid_lq_weight if lq_weight is None else float(lq_weight)

    for w_name, w_val in (("nn_weight", w_nn), ("hand_weight", w_h), ("lq_weight", w_lq)):
        if not math.isfinite(w_val) or not (0.0 <= w_val <= 1.0):
            raise DinoError(f"{w_name} must be between 0 and 1 (got {w_val})")
    if abs((w_nn + w_h + w_lq) - 1.0) > 1e-4:
        raise DinoError(f"hybrid blend weights must sum to 1.0 (got {w_nn + w_h + w_lq:.6f})")
    return round(w_nn, 6), round(w_h, 6), round(w_lq, 6)


def stage4_settings(
    profile: str = DEFAULT_PROFILE,
    mode: str = "hybrid",
    aggregation: str = DEFAULT_AGGREGATION,
    nn_weight: float | None = None,
    hand_weight: float | None = None,
    lq_weight: float | None = None,
    layer_weights: str | None = None,
) -> dict:
    """Canonical hash-pinned DINOv2 configuration recorded in Stage 4 calibrations, dossiers, and releases."""
    prof = get_profile(profile)
    if aggregation not in AGGREGATIONS:
        valid = ", ".join(AGGREGATIONS)
        raise DinoError(f"unknown MaxSim aggregation '{aggregation}'; choose one of: {valid}")
    w_nn, w_h, w_lq = resolve_blend_weights(
        prof, mode=mode, nn_weight=nn_weight, hand_weight=hand_weight, lq_weight=lq_weight
    )
    lw = layer_weights if layer_weights is not None else (prof.hybrid_layer_weights if mode == "hybrid" else "simplex4")
    if lw not in ("equal", "simplex4"):
        raise DinoError(f"Stage 4 layer_weights must be 'equal' or 'simplex4' (got {lw!r})")
    return {
        "engine": "dino_maxsim",
        "profile": prof.name,
        "backbone": prof.backbone,
        "resolution": [prof.height, prof.width],
        "layers": list(prof.layers),
        "mode": mode,
        "aggregation": aggregation,
        "layer_weights": lw,
        "blend_weights": {"neural": w_nn, "handcrafted": w_h, "line_quality": w_lq},
        "dino_feature_version": DINO_FEATURE_VERSION,
        "line_quality_version": line_quality.LINE_QUALITY_VERSION if w_lq > 0.0 else None,
        "checkpoint_filename": prof.checkpoint_filename,
        "checkpoint_sha256": prof.checkpoint_sha256,
        "repo_py_tree_sha256": EXPECTED_DINOV2_REPO_TREE_SHA256,
    }


def validate_stage4_settings(spec) -> dict:
    """Verify a Stage 4 DINOv2 settings record against the current locked profile and pinned SHA-256 digests."""
    if not isinstance(spec, dict) or spec.get("engine") != "dino_maxsim":
        raise DinoError("invalid Stage 4 DINOv2 settings: engine must be 'dino_maxsim'")
    try:
        profile_name = spec["profile"]
        mode = spec["mode"]
        aggregation = spec["aggregation"]
        lw = spec["layer_weights"]
        bw = spec["blend_weights"]
        if not isinstance(bw, dict):
            raise TypeError("blend_weights must be an object")
        expected = stage4_settings(
            profile=profile_name,
            mode=mode,
            aggregation=aggregation,
            nn_weight=bw["neural"],
            hand_weight=bw["handcrafted"],
            lq_weight=bw["line_quality"],
            layer_weights=lw,
        )
    except DinoError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise DinoError(f"Stage 4 DINOv2 settings are not complete: {exc}") from exc
    if spec != expected:
        raise DinoError(
            "Stage 4 DINOv2 settings do not match the current locked profile, feature version, "
            "or pinned model SHA-256 digests; recalibrate with the present version"
        )
    return expected


def verify_artifact_matches_settings(artifact: dict | None, spec: dict) -> None:
    """Confirm a loaded DinoScorer's cryptographic artifact digests match the locked Stage 4 spec."""
    if not isinstance(artifact, dict):
        raise DinoError("loaded DINOv2 scorer did not report verified local model/code digests")
    if artifact.get("checkpoint") != spec.get("checkpoint_filename") or artifact.get("checkpoint_sha256") != spec.get("checkpoint_sha256"):
        raise DinoError(
            f"loaded checkpoint '{artifact.get('checkpoint')}' does not match the Stage 4 calibration's "
            f"pinned checkpoint '{spec.get('checkpoint_filename')}'"
        )
    if artifact.get("repo_py_tree_sha256") != spec.get("repo_py_tree_sha256"):
        raise DinoError(
            "loaded DINOv2 model code digest does not match the Stage 4 calibration's pinned repo SHA-256"
        )


# ---------------------------------------------------------------- preprocessing (pure numpy + Pillow)

def otsu_threshold(gray: np.ndarray) -> float:
    """Otsu binarization threshold on an 8-bit [0..255] greyscale image array."""
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    hist = hist.astype(np.float64)
    levels = np.arange(256, dtype=np.float64)
    w0 = np.cumsum(hist)
    m0 = np.cumsum(hist * levels)
    total, mt = w0[-1], m0[-1]
    if total <= 0:
        return 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mt * w0 / total - m0) ** 2 / (w0 * (total - w0) / total)
    between[~np.isfinite(between)] = 0.0
    return float(np.argmax(between))


def prep_otsu(img: Image.Image, height: int = 280, width: int = 560) -> np.ndarray:
    """Grey ink on pure white paper, speck-resistant [0.5, 99.5] crop, 1:2 canvas, bicubic resize."""
    if height % PATCH_SIZE != 0 or width % PATCH_SIZE != 0:
        raise DinoError(f"height ({height}) and width ({width}) must be multiples of {PATCH_SIZE}")
    # Avoid a 4x RGB intermediate buffer when input is already 8-bit grayscale without transparency.
    if img.mode == "L" and "transparency" not in img.info:
        if max(img.size) > 1400:
            g = img.copy()
            g.thumbnail((1400, 1400), Image.Resampling.BILINEAR)
        else:
            g = img
    else:
        g = on_white(img).convert("L")
        if max(g.size) > 1400:
            g.thumbnail((1400, 1400), Image.Resampling.BILINEAR)
    a = np.asarray(g, dtype=np.float32)

    t = otsu_threshold(a)
    # Inclusive Otsu dark class (matches histogram cumulative class 0 and handles 0/255 binary scans).
    ink = a <= t
    if float(a.min()) == float(a.max()):
        # Flat constant image (e.g. pure white paper) contains no ink stroke contrast.
        ink = np.zeros_like(a, dtype=bool)
    ys, xs = np.nonzero(ink)
    if xs.size >= 20:
        x0, x1 = np.percentile(xs, [0.5, 99.5]).astype(int)
        y0, y1 = np.percentile(ys, [0.5, 99.5]).astype(int)
        margin = max(4, int(0.03 * max(int(x1 - x0), int(y1 - y0))))
        x0 = max(0, int(x0) - margin)
        y0 = max(0, int(y0) - margin)
        x1 = min(a.shape[1], int(x1) + margin + 1)
        y1 = min(a.shape[0], int(y1) + margin + 1)
    else:
        x0, y0, x1, y1 = 0, 0, a.shape[1], a.shape[0]

    cropped = np.where(ink, a, 255.0)[y0:y1, x0:x1]
    ch, cw = cropped.shape
    if cw >= 2 * ch:
        nh, nw = math.ceil(cw / 2), cw
    else:
        nh, nw = ch, 2 * ch
    canvas = np.full((nh, nw), 255.0, dtype=np.float32)
    oy, ox = (nh - ch) // 2, (nw - cw) // 2
    canvas[oy:oy + ch, ox:ox + cw] = cropped
    small = Image.fromarray(canvas.astype(np.uint8), mode="L").resize(
        (width, height), Image.Resampling.BICUBIC, reducing_gap=2.0
    )
    return np.asarray(small, dtype=np.uint8)


def patch_ink_density(arr_u8: np.ndarray, patch_size: int = PATCH_SIZE) -> np.ndarray:
    """Mean ink darkness (1 - gray/255) per non-overlapping patch -> flat [n_patches] float32."""
    h, w = arr_u8.shape
    if h % patch_size != 0 or w % patch_size != 0:
        raise DinoError(f"array shape {arr_u8.shape} is not divisible by patch size {patch_size}")
    ink = np.clip(1.0 - arr_u8.astype(np.float32) / 255.0, 0.0, 1.0)
    gh, gw = h // patch_size, w // patch_size
    return ink.reshape(gh, patch_size, gw, patch_size).mean(axis=(1, 3)).reshape(-1)


# ---------------------------------------------------------------- MaxSim distance & comparison (pure numpy)

def symmetric_maxsim_distance(
    patches_a: np.ndarray,
    mask_a: np.ndarray,
    patches_b: np.ndarray,
    mask_b: np.ndarray,
) -> float:
    """Bidirectional Ink-Patch MaxSim distance in [0, 2] between two normalized patch sets.

    patches_*: [K, D] L2-normalized patch embeddings (float16/float32).
    mask_*:    [K] boolean mask marking valid ink-bearing patches.
    """
    va = patches_a[np.asarray(mask_a, dtype=bool)].astype(np.float32, copy=False)
    vb = patches_b[np.asarray(mask_b, dtype=bool)].astype(np.float32, copy=False)
    if va.shape[0] == 0 or vb.shape[0] == 0:
        raise DinoError("cannot compare signatures with zero ink-bearing patches")
    sim = va @ vb.T  # [Na, Nb]
    a2b = float(sim.max(axis=1).mean())
    b2a = float(sim.max(axis=0).mean())
    return max(0.0, 1.0 - 0.5 * (a2b + b2a))


def _resolve_layer_weights(profile: DinoProfile, layer_weights: str | dict[int, float] | None) -> dict[int, float]:
    layers = profile.layers
    if layer_weights is None or layer_weights == "equal":
        return dict(zip(layers, profile.layer_weights_equal, strict=True))
    if layer_weights == "simplex4":
        return dict(zip(layers, profile.layer_weights_simplex4, strict=True))
    if isinstance(layer_weights, dict):
        if set(layer_weights) != set(layers):
            raise DinoError(f"layer_weights keys must match profile layers {list(layers)}")
        vals = [float(layer_weights[L]) for L in layers]
        if any(not math.isfinite(v) or v < 0 for v in vals):
            raise DinoError("layer weights must be finite numbers >= 0")
        total = sum(vals)
        if abs(total - 1.0) > 1e-4:
            raise DinoError(f"layer weights must sum to 1.0 (got {total:.6f})")
        return {L: float(layer_weights[L]) for L in layers}
    raise DinoError(f"invalid layer_weights {layer_weights!r}; use 'equal', 'simplex4', or a layer dict")


def _valid_patches(patches: np.ndarray, mask: np.ndarray) -> np.ndarray:
    v = patches[np.asarray(mask, dtype=bool)].astype(np.float32, copy=False)
    if v.shape[0] == 0:
        raise DinoError("cannot compare signatures with zero ink-bearing patches")
    return v


def _layer_aggregation_stats(
    q_p: np.ndarray,
    q_mask: np.ndarray,
    k_ps: list[np.ndarray],
    k_masks: list[np.ndarray],
    floor: float,
) -> dict[str, dict[str, float]]:
    """Compute order-invariant mean, min2, union_bi, and mix3 log-ratio stats for one ViT layer."""
    qv = _valid_patches(q_p, q_mask)
    kvs = [_valid_patches(kp, km) for kp, km in zip(k_ps, k_masks, strict=True)]
    k_cnt = len(kvs)

    # Questioned <-> each known
    q2k_dists = np.empty(k_cnt, dtype=np.float64)
    k2q_dists = np.empty(k_cnt, dtype=np.float64)
    q_best_over_u = np.full(qv.shape[0], -np.inf, dtype=np.float32)
    for i, kv in enumerate(kvs):
        sim = qv @ kv.T  # [Nq, Nk_i]
        row_max = sim.max(axis=1)
        col_max = sim.max(axis=0)
        q2k_dists[i] = max(0.0, 1.0 - float(row_max.mean()))
        k2q_dists[i] = max(0.0, 1.0 - float(col_max.mean()))
        q_best_over_u = np.maximum(q_best_over_u, row_max)
    bi_qk = 0.5 * (q2k_dists + k2q_dists)

    # Known <-> known pairwise (order-invariant across known permutation)
    kk_bi = np.zeros((k_cnt, k_cnt), dtype=np.float64)
    k_best_over_other = [np.full(kv.shape[0], -np.inf, dtype=np.float32) for kv in kvs]
    pair_bi: list[float] = []
    for i in range(k_cnt):
        for j in range(i + 1, k_cnt):
            sim = kvs[i] @ kvs[j].T  # [Nk_i, Nk_j]
            row_max = sim.max(axis=1)
            col_max = sim.max(axis=0)
            dij = max(0.0, 1.0 - float(row_max.mean()))
            dji = max(0.0, 1.0 - float(col_max.mean()))
            dbi = 0.5 * (dij + dji)
            kk_bi[i, j] = dbi
            kk_bi[j, i] = dbi
            pair_bi.append(dbi)
            k_best_over_other[i] = np.maximum(k_best_over_other[i], row_max)
            k_best_over_other[j] = np.maximum(k_best_over_other[j], col_max)

    def _lr_entry(d_val: float, s_val: float) -> dict[str, float]:
        ratio = (d_val + floor) / (s_val + floor)
        lr = max(-LOG_RATIO_LIMIT, min(LOG_RATIO_LIMIT, math.log(ratio)))
        return {"distance": d_val, "spread": s_val, "ratio": ratio, "log_ratio": lr}

    # 1. Pairwise mean bidirectional MaxSim (v1 baseline)
    s_mean = float(np.mean(pair_bi))
    e_mean = _lr_entry(float(np.mean(bi_qk)), s_mean)

    # 2. Closest-2 knowns (LOO calibrated against each known's closest-2 other knowns)
    m2 = min(2, k_cnt - 1)
    d_min2 = float(np.mean(np.sort(bi_qk)[:m2]))
    s_min2_rows = []
    for i in range(k_cnt):
        others = [kk_bi[i, j] for j in range(k_cnt) if j != i]
        s_min2_rows.append(float(np.mean(sorted(others)[:m2])))
    e_min2 = _lr_entry(d_min2, float(np.mean(s_min2_rows)))

    # 3. Bidirectional Union-Bank MaxSim: 0.5 * d(Q -> union(K)) + 0.5 * mean_i d(k_i -> Q)
    d_q_to_u = max(0.0, 1.0 - float(q_best_over_u.mean()))
    d_union_bi = 0.5 * (d_q_to_u + float(np.mean(k2q_dists)))
    s_k_to_other = float(np.mean([max(0.0, 1.0 - float(v.mean())) for v in k_best_over_other]))
    s_union_bi = 0.5 * (s_k_to_other + s_mean)
    e_union_bi = _lr_entry(d_union_bi, s_union_bi)

    # 4. mix3: equal average of mean, min2, and union_bi log-ratios
    lr_mix3 = (e_mean["log_ratio"] + e_min2["log_ratio"] + e_union_bi["log_ratio"]) / 3.0
    e_mix3 = {
        "distance": (e_mean["distance"] + e_min2["distance"] + e_union_bi["distance"]) / 3.0,
        "spread": (e_mean["spread"] + e_min2["spread"] + e_union_bi["spread"]) / 3.0,
        "ratio": math.exp(lr_mix3),
        "log_ratio": lr_mix3,
    }
    return {"mean": e_mean, "min2": e_min2, "union_bi": e_union_bi, "mix3": e_mix3}


def compare(
    questioned: dict,
    knowns: list[dict],
    min_known: int = DEFAULTS["score_min_known"],
    layer_weights: str | dict[int, float] | None = "equal",
    floor: float = FLOOR,
    aggregation: str = DEFAULT_AGGREGATION,
) -> dict:
    """Compare a questioned signature's DINOv2 patch record against known signature records.

    Returns the same explainable per-layer log-ratio structure as writer.compare():
    0 means as close to the knowns as the knowns are to each other; below 0 means farther away.
    """
    if min_known < 2:
        raise DinoError(f"min_known must be 2 or more; spread needs at least two known signatures (got {min_known})")
    if len(knowns) < min_known:
        raise DinoError(f"the score needs {min_known} or more known signatures; it has {len(knowns)}")
    if isinstance(floor, bool) or not isinstance(floor, int | float) or not math.isfinite(floor) or floor <= 0.0:
        raise DinoError(f"floor must be a positive finite number (got {floor})")
    if aggregation not in AGGREGATIONS:
        valid = ", ".join(AGGREGATIONS)
        raise DinoError(f"unknown MaxSim aggregation '{aggregation}'; choose one of: {valid}")

    profile_name = questioned.get("profile")
    profile = get_profile(str(profile_name))
    for rec in (questioned, *knowns):
        if rec.get("version") != DINO_FEATURE_VERSION:
            raise DinoError(
                f"patch features have version {rec.get('version')}; expected {DINO_FEATURE_VERSION}"
            )
        if rec.get("profile") != profile.name:
            raise DinoError(
                f"profile mismatch: questioned uses '{profile.name}' but a known uses '{rec.get('profile')}'"
            )

    w_map = _resolve_layer_weights(profile, layer_weights)
    q_mask = questioned["mask"]
    k_masks = [k["mask"] for k in knowns]

    layer_details: dict[str, dict] = {}
    weighted_log_sum = 0.0
    for L in profile.layers:
        q_p = questioned["layers"][L]
        k_ps = [k["layers"][L] for k in knowns]
        aggs = _layer_aggregation_stats(q_p, q_mask, k_ps, k_masks, floor=floor)
        chosen = aggs[aggregation]
        w = w_map[L]
        weighted_log_sum += w * chosen["log_ratio"]
        layer_details[f"L{L}"] = {
            "distance": round(chosen["distance"], 6),
            "spread": round(chosen["spread"], 6),
            "ratio": round(chosen["ratio"], 4),
            "log_ratio": round(chosen["log_ratio"], 4),
            "weight": round(w, 5),
            "aggregations": {
                k: round(-aggs[k]["log_ratio"], 4) for k in ("mean", "min2", "union_bi")
            },
        }

    score = -weighted_log_sum
    return {
        "score": round(score, 6),
        "profile": profile.name,
        "backbone": profile.backbone,
        "resolution": [profile.height, profile.width],
        "aggregation": aggregation,
        "layers": layer_details,
        "known_count": len(knowns),
        "feature_version": DINO_FEATURE_VERSION,
        "status": RAW_SCORE_STATUS,
    }


def blend_scores(nn_score: float, hand_score: float | None, nn_weight: float = 0.85) -> tuple[float, str]:
    """Blend neural MaxSim score with handcrafted writer score (falls back cleanly if hand_score is None)."""
    if not (0.0 <= nn_weight <= 1.0):
        raise DinoError(f"nn_weight must be between 0 and 1 (got {nn_weight})")
    if hand_score is None:
        return round(float(nn_score), 6), "neural-only-fallback"
    return round(float(nn_weight * nn_score + (1.0 - nn_weight) * hand_score), 6), "hybrid"


def blend_v2_scores(
    nn_score: float,
    hand_score: float | None,
    lq_score: float | None,
    nn_weight: float = 0.70,
    hand_weight: float = 0.10,
    lq_weight: float = 0.20,
) -> tuple[float, str, dict[str, float]]:
    """Blend neural MaxSim + handcrafted 12-group + native 12-feature line-quality scores.

    Gracefully renormalizes over whichever non-neural modules succeeded if either is None.
    """
    for name, val in (("nn_weight", nn_weight), ("hand_weight", hand_weight), ("lq_weight", lq_weight)):
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise DinoError(f"{name} must be between 0 and 1 (got {val})")
    total_req = nn_weight + hand_weight + lq_weight
    if abs(total_req - 1.0) > 1e-4:
        raise DinoError(f"hybrid blend weights must sum to 1.0 (got {total_req:.6f})")

    w_nn = nn_weight
    w_h = hand_weight if hand_score is not None else 0.0
    w_lq = lq_weight if lq_score is not None else 0.0
    if hand_weight == 0.0 and lq_weight == 0.0:
        eff = {"neural": 1.0, "handcrafted": 0.0, "line_quality": 0.0}
        return round(float(nn_score), 6), "hybrid-neural", eff
    if w_h == 0.0 and w_lq == 0.0:
        eff = {"neural": 1.0, "handcrafted": 0.0, "line_quality": 0.0}
        return round(float(nn_score), 6), "neural-only-fallback", eff

    # Keep neural weight fixed when at least one non-neural module succeeded,
    # redistributing any missing non-neural share onto the available non-neural module.
    non_nn_budget = 1.0 - w_nn
    non_nn_avail = w_h + w_lq
    if non_nn_avail > 0.0:
        w_h = non_nn_budget * (w_h / non_nn_avail)
        w_lq = non_nn_budget * (w_lq / non_nn_avail)
    eff = {
        "neural": round(w_nn, 6),
        "handcrafted": round(w_h, 6),
        "line_quality": round(w_lq, 6),
    }
    score = w_nn * float(nn_score) + (w_h * float(hand_score) if hand_score is not None else 0.0) + (
        w_lq * float(lq_score) if lq_score is not None else 0.0
    )
    return round(score, 6), "hybrid", eff


# ---------------------------------------------------------------- PyTorch extractor (lazy import)

def _import_torch():
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise DinoError(
            "the DINOv2 scorer requires PyTorch; install the optional ML extra with: "
            "pip install 'forensic-hand[ml]' (or uv sync --extra ml)"
        ) from exc
    return torch, F


def _pick_device(torch_mod, requested: str) -> str:
    req = str(requested).strip()
    req_low = req.lower()
    if req_low == "auto":
        if torch_mod.cuda.is_available():
            return "cuda"
        if getattr(torch_mod.backends, "mps", None) and torch_mod.backends.mps.is_available():
            return "mps"
        return "cpu"
    if req_low.startswith("cuda") and not torch_mod.cuda.is_available():
        raise DinoError("CUDA device was requested, but no CUDA GPU is available on this machine")
    if req_low == "mps" and not (getattr(torch_mod.backends, "mps", None) and torch_mod.backends.mps.is_available()):
        raise DinoError("MPS device was requested, but Apple MPS is not available on this machine")
    try:
        parsed = torch_mod.device(req)
    except Exception as exc:
        raise DinoError(f"invalid compute device '{requested}': {exc}") from exc
    if parsed.type == "cuda" and parsed.index is not None and parsed.index >= torch_mod.cuda.device_count():
        raise DinoError(
            f"CUDA device '{requested}' is out of range (found {torch_mod.cuda.device_count()} CUDA device(s))"
        )
    return req


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_HUB_LOAD_LOCK = threading.Lock()


def _has_complete_hub_layout(candidate: Path, checkpoint_filename: str | None = None) -> bool:
    """Return True if candidate holds a local DINOv2 hub repo AND checkpoints (or requested checkpoint)."""
    if not candidate.is_dir():
        return False
    has_repo = any(d.is_dir() for d in candidate.glob("facebookresearch_dinov2_*"))
    if not has_repo:
        return False
    ckpt_dir = candidate / "checkpoints"
    if checkpoint_filename:
        return (ckpt_dir / checkpoint_filename).is_file()
    return ckpt_dir.is_dir()


def _has_hub_artifacts(candidate: Path) -> bool:
    """Return True if candidate holds any local DINOv2 hub repo or checkpoints directory."""
    if not candidate.is_dir():
        return False
    if (candidate / "checkpoints").is_dir():
        return True
    return any(d.is_dir() for d in candidate.glob("facebookresearch_dinov2_*"))


def _resolve_hub_dir(
    torch_mod,
    weights_dir: Path | None,
    checkpoint_filename: str | None = None,
) -> Path:
    """Resolve the Torch Hub directory without reading/mutating process-global TORCH_HOME.

    Prefers a complete layout (repo + requested checkpoint) nested under ``weights_dir/hub``
    first, falling back to a complete direct layout under ``weights_dir`` so neither an empty
    ``hub/`` nor a partial nested directory hides provisioned artifacts.
    """
    if weights_dir is not None:
        wd = Path(weights_dir)
        hub_sub = wd / "hub"
        if _has_complete_hub_layout(hub_sub, checkpoint_filename):
            return hub_sub
        if _has_complete_hub_layout(wd, checkpoint_filename):
            return wd
        if _has_hub_artifacts(hub_sub):
            return hub_sub
        if _has_hub_artifacts(wd):
            return wd
        return hub_sub
    return Path(torch_mod.hub.get_dir())


def _hash_python_tree(repo_dir: Path) -> tuple[str, int]:
    """Compute a deterministic SHA-256 digest over all .py files in a local hub repository."""
    root = repo_dir.resolve()
    py_files = sorted(f for f in repo_dir.rglob("*.py") if f.is_file() or f.is_symlink())
    if not py_files:
        raise DinoError(f"offline DINOv2 model repo '{repo_dir}' contains no Python source files")
    h = hashlib.sha256()
    for path in py_files:
        if path.is_symlink():
            raise DinoError(f"offline DINOv2 model repo contains disallowed symlink: {path.name}")
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise DinoError(f"offline DINOv2 model repo path escapes root: {path.name}")
        rel = path.relative_to(repo_dir).as_posix()
        h.update(rel.encode("utf-8") + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest(), len(py_files)


@contextlib.contextmanager
def _verified_source_snapshot(repo_dir: Path, expected_sha: str):
    """Read every .py file once, verify its SHA-256 tree digest, and stage a read-only source-only snapshot.

    The isolated temporary directory contains zero .pyc/__pycache__ files, sys.dont_write_bytecode
    is enabled during import, and any previously cached dinov2/hubconf modules are purged so Python's
    import loader executes strictly the verified .py source files.
    """
    root = repo_dir.resolve()
    py_files = sorted(f for f in repo_dir.rglob("*.py") if f.is_file() or f.is_symlink())
    if not py_files:
        raise DinoError(f"offline DINOv2 model repo '{repo_dir}' contains no Python source files")
    h = hashlib.sha256()
    staged: list[tuple[str, bytes]] = []
    hubconf_sha = "unknown"
    for path in py_files:
        if path.is_symlink():
            raise DinoError(f"offline DINOv2 model repo contains disallowed symlink: {path.name}")
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise DinoError(f"offline DINOv2 model repo path escapes root: {path.name}")
        rel = path.relative_to(repo_dir).as_posix()
        data = path.read_bytes()
        f_hash = hashlib.sha256(data)
        h.update(rel.encode("utf-8") + b"\0" + f_hash.digest())
        if rel == "hubconf.py":
            hubconf_sha = f_hash.hexdigest()[:16]
        staged.append((rel, data))
    tree_sha = h.hexdigest()
    if expected_sha and tree_sha != expected_sha:
        raise DinoError(
            f"offline DINOv2 model code integrity mismatch in '{repo_dir.name}': "
            f"expected tree SHA-256 {expected_sha[:16]}…, got {tree_sha[:16]}…"
        )

    tmp_dir = Path(tempfile.mkdtemp(prefix="fhand-dinov2-"))
    prev_dont_write = sys.dont_write_bytecode
    try:
        for rel, data in staged:
            dst = tmp_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            os.chmod(dst, stat.S_IREAD)
        sys.dont_write_bytecode = True
        importlib.invalidate_caches()
        for mod_name in [m for m in list(sys.modules) if m == "hubconf" or m == "dinov2" or m.startswith("dinov2.")]:
            sys.modules.pop(mod_name, None)
        yield tmp_dir, tree_sha, len(staged), hubconf_sha
    finally:
        sys.dont_write_bytecode = prev_dont_write
        for p in tmp_dir.rglob("*"):
            try:
                os.chmod(p, stat.S_IREAD | stat.S_IWRITE)
            except OSError:
                pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


class DinoScorer:
    """Lazy-loading offline frozen DINOv2 ink-patch extractor supporting 'light' and 'flagship' profiles.

    Never performs network downloads during scoring: requires pre-provisioned local DINOv2 hub code
    matching EXPECTED_DINOV2_REPO_TREE_SHA256 and the verified canonical checkpoint matching
    profile.checkpoint_sha256.
    """

    def __init__(
        self,
        profile: str = DEFAULT_PROFILE,
        device: str = "auto",
        weights_dir: str | Path | None = None,
        local_only: bool = True,
    ) -> None:
        if not isinstance(local_only, bool) or not local_only:
            raise DinoError("DINOv2 scoring is strictly offline; local_only=False is not supported")
        self.profile = get_profile(profile)
        self._requested_device = device
        self._weights_dir = Path(weights_dir) if weights_dir else None
        self._local_only = True
        self._backbone = None
        self._device: str | None = None
        self._artifact_info: dict[str, str] | None = None

    @property
    def device(self) -> str:
        if self._device is None:
            torch, _ = _import_torch()
            self._device = _pick_device(torch, self._requested_device)
        return self._device

    @property
    def artifact_info(self) -> dict[str, str] | None:
        return dict(self._artifact_info) if self._artifact_info else None

    def _locate_local_artifacts(self, torch_mod) -> tuple[Path, Path, str, int, str]:
        """Locate and verify local DINOv2 Python source tree and canonical checkpoint presence."""
        hub_dir = _resolve_hub_dir(torch_mod, self._weights_dir, self.profile.checkpoint_filename)
        cands = sorted(d for d in hub_dir.glob("facebookresearch_dinov2_*") if d.is_dir())
        local_repo = next((d for d in cands if d.name == "facebookresearch_dinov2_main"), cands[0] if cands else None)
        if local_repo is None:
            raise DinoError(
                f"offline DINOv2 model repo not found in {hub_dir}. "
                "Scoring never downloads over the network; pre-provision facebookresearch/dinov2 locally first."
            )

        repo_tree_sha, py_count = _hash_python_tree(local_repo)
        if EXPECTED_DINOV2_REPO_TREE_SHA256 and repo_tree_sha != EXPECTED_DINOV2_REPO_TREE_SHA256:
            raise DinoError(
                f"offline DINOv2 model code integrity mismatch in '{local_repo.name}': "
                f"expected tree SHA-256 {EXPECTED_DINOV2_REPO_TREE_SHA256[:16]}…, got {repo_tree_sha[:16]}…"
            )

        hubconf = local_repo / "hubconf.py"
        hubconf_sha = _sha256_file(hubconf)[:16] if hubconf.is_file() else "unknown"

        ckpt_path = hub_dir / "checkpoints" / self.profile.checkpoint_filename
        if not ckpt_path.is_file():
            raise DinoError(
                f"canonical checkpoint '{self.profile.checkpoint_filename}' not found in {ckpt_path.parent}. "
                "Scoring never downloads over the network; place the verified weights file there first."
            )
        return local_repo, ckpt_path, repo_tree_sha, py_count, hubconf_sha

    def verify_local_artifacts(self) -> dict[str, str]:
        """Validate device, local DINOv2 code tree, and canonical checkpoint before model load/eviction."""
        torch, _ = _import_torch()
        _pick_device(torch, self._requested_device)
        local_repo, ckpt_path, repo_tree_sha, py_count, hubconf_sha = self._locate_local_artifacts(torch)
        actual_sha = _sha256_file(ckpt_path)
        if self.profile.checkpoint_sha256 and actual_sha != self.profile.checkpoint_sha256:
            raise DinoError(
                f"checkpoint integrity mismatch for '{ckpt_path.name}': "
                f"expected SHA-256 {self.profile.checkpoint_sha256[:16]}…, got {actual_sha[:16]}…"
            )
        return {
            "repo": local_repo.name,
            "repo_py_tree_sha256": repo_tree_sha,
            "repo_py_files": str(py_count),
            "hubconf_sha256_16": hubconf_sha,
            "checkpoint": ckpt_path.name,
            "checkpoint_sha256": actual_sha,
        }

    def _load_backbone(self):
        if self._backbone is not None:
            return self._backbone
        torch, _ = _import_torch()
        target_device = _pick_device(torch, self._requested_device)

        try:
            local_repo, ckpt_path, _, _, _ = self._locate_local_artifacts(torch)

            # Verify and load the canonical checkpoint from one open file handle AND stage
            # an isolated read-only .py-only source snapshot under a process-wide lock so
            # concurrent loads cannot collide on sys.stdout / sys.dont_write_bytecode and
            # in-place modifications during load are detected via fstat.
            with ckpt_path.open("rb") as fh:
                st_before = os.fstat(fh.fileno())
                h = hashlib.sha256()
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
                actual_sha = h.hexdigest()
                if self.profile.checkpoint_sha256 and actual_sha != self.profile.checkpoint_sha256:
                    raise DinoError(
                        f"checkpoint integrity mismatch for '{ckpt_path.name}': "
                        f"expected SHA-256 {self.profile.checkpoint_sha256[:16]}…, got {actual_sha[:16]}…"
                    )

                with _HUB_LOAD_LOCK:
                    with _verified_source_snapshot(local_repo, EXPECTED_DINOV2_REPO_TREE_SHA256) as (
                        snap_dir,
                        repo_tree_sha,
                        py_count,
                        hubconf_sha,
                    ):
                        # Keep Torch Hub messages off stdout (protects --json output) and strictly disable pretrained downloads.
                        with contextlib.redirect_stdout(sys.stderr):
                            model = torch.hub.load(
                                str(snap_dir),
                                self.profile.backbone,
                                source="local",
                                pretrained=False,
                                verbose=False,
                            )
                fh.seek(0)
                state = torch.load(fh, map_location="cpu", weights_only=True)
                st_after = os.fstat(fh.fileno())
                if (st_after.st_size, st_after.st_mtime_ns) != (st_before.st_size, st_before.st_mtime_ns):
                    raise DinoError(
                        f"checkpoint file '{ckpt_path.name}' was modified while loading; refusing unverified weights"
                    )

            model.load_state_dict(state, strict=True)
            for param in model.parameters():
                param.requires_grad = False
            model = model.to(target_device).eval()

            self._device = target_device
            self._backbone = model
            self._artifact_info = {
                "repo": local_repo.name,
                "repo_py_tree_sha256": repo_tree_sha,
                "repo_py_files": str(py_count),
                "hubconf_sha256_16": hubconf_sha,
                "checkpoint": ckpt_path.name,
                "checkpoint_sha256": actual_sha,
            }
        except DinoError:
            raise
        except Exception as exc:
            raise DinoError(f"failed to load local DINOv2 backbone '{self.profile.backbone}': {exc}") from exc

        return self._backbone

    def features(self, img: Image.Image) -> dict:
        """Extract normalized top-K ink patch embeddings for one signature image."""
        return self.features_batch([img])[0]

    def features_batch(
        self,
        imgs: list[Image.Image],
        batch_size: int = 16,
        labels: list[str] | None = None,
    ) -> list[dict]:
        """Extract normalized top-K ink patch embeddings for a list of signature images."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise DinoError(f"batch_size must be a positive integer (got {batch_size})")
        if not imgs:
            return []
        torch, F = _import_torch()
        model = self._load_backbone()
        dev = self.device
        p = self.profile

        arrs = [prep_otsu(im, height=p.height, width=p.width) for im in imgs]
        inks = [patch_ink_density(a, patch_size=PATCH_SIZE) for a in arrs]
        for idx, dens in enumerate(inks):
            if float(dens.max()) <= 0.0:
                tag = labels[idx] if (labels and idx < len(labels)) else f"image #{idx + 1}"
                raise DinoError(f"{tag} has no detectable ink; crop a visible signature before scoring")

        mean = torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        use_bf16 = False
        if dev.startswith("cuda"):
            with torch.cuda.device(dev):
                use_bf16 = bool(torch.cuda.is_bf16_supported())
        eff_batch = min(batch_size, 4) if (p.params_millions >= 1000 and not use_bf16) else batch_size

        results: list[dict] = []
        with torch.no_grad():
            for start in range(0, len(arrs), eff_batch):
                batch_arrs = arrs[start:start + eff_batch]
                batch_inks = inks[start:start + eff_batch]

                x = torch.from_numpy(np.stack(batch_arrs, axis=0)).float().div_(255.0)  # [B, H, W]
                x = x.unsqueeze(1).repeat(1, 3, 1, 1)
                x = ((x - mean) / std).to(dev)

                pink = torch.from_numpy(np.stack(batch_inks, axis=0)).to(dev)  # [B, P]
                k_sel = min(MAX_INK_PATCHES, pink.shape[1])
                top_vals, top_idx = torch.topk(pink, k=k_sel, dim=1)
                top_mask = top_vals > INK_PATCH_THRESHOLD
                # Sparse-ink fallback ONLY when nonzero ink exists (zero-ink crops were rejected above).
                empty = ~top_mask.any(dim=1)
                if empty.any():
                    top_mask[empty, 0] = True
                mask_np = top_mask.cpu().numpy()

                if use_bf16:
                    with torch.cuda.device(dev), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        outs = model.get_intermediate_layers(x, n=p.layers, return_class_token=False, norm=True)
                else:
                    outs = model.get_intermediate_layers(x, n=p.layers, return_class_token=False, norm=True)

                dim = outs[0].shape[-1]
                gather_idx = top_idx.unsqueeze(-1).expand(-1, -1, dim)
                per_layer_np: dict[int, np.ndarray] = {}
                for L, pt in zip(p.layers, outs, strict=True):
                    pt_n = F.normalize(pt.float(), p=2, dim=-1)
                    sel = torch.gather(pt_n, dim=1, index=gather_idx).to(torch.float16).cpu().numpy()
                    per_layer_np[L] = sel

                for bi in range(len(batch_arrs)):
                    n_ink = int(mask_np[bi].sum())
                    results.append({
                        "version": DINO_FEATURE_VERSION,
                        "profile": p.name,
                        "backbone": p.backbone,
                        "resolution": [p.height, p.width],
                        "ink_patch_count": n_ink,
                        "mask": mask_np[bi],
                        "layers": {L: per_layer_np[L][bi] for L in p.layers},
                    })
        return results


def compare_images(
    questioned_img: Image.Image,
    known_imgs: list[Image.Image],
    scorer: DinoScorer,
    mode: str = "hybrid",
    cfg: dict | None = None,
    min_known: int | None = None,
    nn_weight: float | None = None,
    hand_weight: float | None = None,
    lq_weight: float | None = None,
    layer_weights: str | dict[int, float] | None = None,
    hand_weights: dict[str, float] | None = None,
    aggregation: str = DEFAULT_AGGREGATION,
) -> dict:
    """High-level helper: compare a questioned signature image against known signature images.

    mode:
      - "hybrid" (default): 70% DINOv2 Ink-Patch MaxSim (mix3; Light defaults to equal layer weights,
                            Flagship defaults to locked simplex4 layer weights)
                            + 20% native-resolution line-quality (12 micro-kinematics)
                            + 10% handcrafted 12-group writer score.
      - "neural":           100% DINOv2 Ink-Patch MaxSim (defaults to locked simplex4 layer weights).
    """
    if mode not in ("hybrid", "neural"):
        raise DinoError(f"unknown mode '{mode}'; choose 'hybrid' or 'neural'")
    cfg_use = dict(cfg or DEFAULTS)
    k_min = cfg_use["score_min_known"] if min_known is None else min_known
    if k_min < 2:
        raise DinoError(f"min_known must be 2 or more; spread needs at least two known signatures (got {k_min})")
    if len(known_imgs) < k_min:
        raise DinoError(f"the score needs {k_min} or more known signatures; it has {len(known_imgs)}")

    lw = layer_weights if layer_weights is not None else (
        scorer.profile.hybrid_layer_weights if mode == "hybrid" else "simplex4"
    )
    all_recs = scorer.features_batch([questioned_img, *known_imgs])
    nn_res = compare(all_recs[0], all_recs[1:], min_known=k_min, layer_weights=lw, aggregation=aggregation)
    artifact = getattr(scorer, "artifact_info", None)

    if mode == "neural":
        return {
            "score": nn_res["score"],
            "mode": "neural",
            "aggregation": aggregation,
            "weights": {"neural": 1.0, "handcrafted": 0.0, "line_quality": 0.0},
            "profile": scorer.profile.name,
            "backbone": scorer.profile.backbone,
            "artifact": artifact,
            "device": scorer.device,
            "neural": nn_res,
            "handcrafted": None,
            "line_quality": None,
            "status": RAW_SCORE_STATUS,
        }

    # Resolve & validate hybrid blend weights BEFORE extracting optional non-neural components
    # so zero-weight components (e.g. --mode hybrid --nn-weight 1.0) are skipped cleanly.
    w_nn, w_h, w_lq = resolve_blend_weights(
        scorer.profile,
        mode="hybrid",
        nn_weight=nn_weight,
        hand_weight=hand_weight,
        lq_weight=lq_weight,
    )

    hand_res = None
    hand_score = None
    if w_h > 0.0:
        q_hand = writer.features(questioned_img, cfg_use)
        k_hands = [writer.features(im, cfg_use) for im in known_imgs]
        valid_k_hands = [h for h in k_hands if h is not None]
        if q_hand is not None and len(valid_k_hands) >= k_min:
            try:
                hand_res = writer.compare(q_hand, valid_k_hands, min_known=k_min, weights=hand_weights)
                hand_score = hand_res["score"]
            except writer.ScoreError:
                hand_res = None

    lq_res = None
    lq_score = None
    if w_lq > 0.0:
        q_lq = line_quality.features(questioned_img)
        k_lqs = [line_quality.features(im) for im in known_imgs]
        valid_k_lqs = [x for x in k_lqs if x is not None]
        if q_lq is not None and len(valid_k_lqs) >= k_min:
            try:
                lq_res = line_quality.compare(q_lq, valid_k_lqs, min_known=k_min)
                lq_score = lq_res["score"]
            except line_quality.LineQualityError:
                lq_res = None

    final_score, effective_mode, eff_weights = blend_v2_scores(
        nn_res["score"], hand_score, lq_score, nn_weight=w_nn, hand_weight=w_h, lq_weight=w_lq
    )
    return {
        "score": final_score,
        "mode": effective_mode,
        "aggregation": aggregation,
        "nn_weight": eff_weights["neural"],
        "weights": eff_weights,
        "profile": scorer.profile.name,
        "backbone": scorer.profile.backbone,
        "artifact": artifact,
        "device": scorer.device,
        "neural": nn_res,
        "handcrafted": hand_res,
        "line_quality": lq_res,
        "status": RAW_SCORE_STATUS,
    }
