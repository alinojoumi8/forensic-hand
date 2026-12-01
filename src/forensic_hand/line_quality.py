"""Native-resolution forensic line-quality and micro-kinematics features (pure NumPy + Pillow).

Measures 12 explainable physical stroke properties BEFORE Otsu binarization or heavy downsampling,
providing orthogonal signal that fixed-resolution neural patch models cannot directly observe:

  1. feather_share     — faint-ink ballistic pen-lift feathering share vs dark core ink
  2. end_taper_dark    — terminal stroke-end ink darkness taper relative to stroke interior
  3. end_taper_width   — terminal stroke-end width taper relative to stroke interior
  4. tremor_hf         — fine-vs-medium (sigma 0.7 vs 2.2) high-frequency edge orientation tremor
  5. tremor_p90        — 90th-percentile localized fine tremor (catches single hesitant strokes)
  6. curve_smooth      — medium-vs-coarse (sigma 2.2 vs 5.0) macro-curve fluidity
  7. ink_profile       — normalized 5-quantile soft-ink pressure rhythm along the stroke ridge
  8. ridge_hesitation  — local ridge darkness fluctuation and ink-pooling blob contrast
  9. width_profile     — normalized 5-quantile stroke-width modulation along the ridge
 10. edge_softness     — cross-stroke ink-boundary gradient steepness (fast feather vs heavy press)
 11. loop_area         — enclosed interior closed-loop area share (exact O(runs) run-length CCL)
 12. loop_elong        — interior closed-loop isoperimetric non-circularity (narrow vs bulbous)

Zero PyTorch or SciPy dependencies; works identically in core CPU and GPU environments.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageFilter

from . import clones, writer
from .config import DEFAULTS
from .imaging import on_white

LINE_QUALITY_VERSION = 1
LOG_RATIO_LIMIT = 2.5

# Feature-wise distance floors matching the physical scale of each descriptor.
FLOORS: dict[str, float] = {
    "feather_share": 0.03,
    "end_taper_dark": 0.04,
    "end_taper_width": 0.05,
    "tremor_hf": 0.02,
    "tremor_p90": 0.04,
    "curve_smooth": 0.03,
    "ink_profile": 0.04,
    "ridge_hesitation": 0.03,
    "width_profile": 0.04,
    "edge_softness": 0.03,
    "loop_area": 0.15,
    "loop_elong": 0.10,
}

FEATURES: tuple[str, ...] = tuple(FLOORS.keys())

FEATURE_LABELS: dict[str, str] = {
    "feather_share": "Ballistic feather share",
    "end_taper_dark": "Stroke-end darkness taper",
    "end_taper_width": "Stroke-end width taper",
    "tremor_hf": "High-freq stroke tremor",
    "tremor_p90": "Localized peak tremor (p90)",
    "curve_smooth": "Macro-curve fluidity",
    "ink_profile": "Ridge ink pressure rhythm",
    "ridge_hesitation": "Ridge hesitation / ink pooling",
    "width_profile": "Stroke width modulation",
    "edge_softness": "Stroke edge sharpness",
    "loop_area": "Closed-loop area share",
    "loop_elong": "Closed-loop elongation",
}


class LineQualityError(Exception):
    """Line-quality comparison could not run."""


def _otsu_threshold(gray: np.ndarray) -> float:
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


def soft_ink_field(img: Image.Image) -> tuple[np.ndarray, np.ndarray, bool]:
    """Estimate smooth local paper background and return (soft_ink in [0, 1], core_mask, is_binary).

    Preserves faint feathered stroke-end ink on smartphone photos and greyscale scans while
    flattening uneven paper shadows. Handles pure 0/255 binary scans cleanly.
    """
    g = on_white(img).convert("L")
    a = np.asarray(g, dtype=np.float32)
    h, w = a.shape
    if h < 4 or w < 4:
        empty = np.zeros_like(a, dtype=np.float32)
        return empty, np.zeros((h, w), dtype=np.bool_), False

    # Pure or near-binary scans (e.g., BHSig260) whose unique tones all sit strictly in
    # the dark-ink (<= 50) or light-paper (>= 200) bands need no background subtraction.
    # Intermediate gray shadows (e.g., level 190) go through background estimation below.
    # Light-paper pixels (>= 200, e.g. level 230) are explicitly zeroed so they never
    # enter the soft-ink mask (> 0.08) or erase enclosed loops.
    uniq_vals = np.unique(a)
    if (
        uniq_vals.size <= 4
        and float(a.max()) >= 200.0
        and float(a.min()) <= 50.0
        and bool(np.all((uniq_vals <= 50.0) | (uniq_vals >= 200.0)))
    ):
        soft = np.where(a >= 200.0, 0.0, np.clip((255.0 - a) / 255.0, 0.0, 1.0)).astype(np.float32)
        return soft, (soft > 0.2), True

    # Smooth local paper upper envelope: downsample -> max filter -> Gaussian blur -> upsample.
    scale = max(1, min(h, w) // 80)
    sw, sh = max(8, w // scale), max(8, h // scale)
    small = g.resize((sw, sh), Image.Resampling.BILINEAR)
    k = 9 if min(sw, sh) >= 24 else (5 if min(sw, sh) >= 12 else 3)
    bg_small = small.filter(ImageFilter.MaxFilter(size=k)).filter(ImageFilter.GaussianBlur(radius=3.0))
    bg = np.asarray(bg_small.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)

    delta = np.clip(bg - a, 0.0, 255.0)

    # Robust paper noise floor from the lightest 60% of pixels.
    p60 = float(np.percentile(delta, 60))
    bg_noise = delta[delta <= max(p60, 1.0)]
    med_n = float(np.median(bg_noise)) if bg_noise.size else 0.0
    mad = float(np.median(np.abs(bg_noise - med_n))) if bg_noise.size else 1.0
    noise_sigma = max(1.5, 1.4826 * mad)

    inv = np.clip(255.0 - delta, 0.0, 255.0)
    t_otsu = _otsu_threshold(inv)
    otsu_delta = 255.0 - t_otsu
    noise_gate = med_n + 4.0 * noise_sigma
    core = (delta >= otsu_delta) & (delta > noise_gate)
    if int(core.sum()) < 15:
        core = delta > (med_n + 2.5 * noise_sigma)

    soft_floor = med_n + 2.2 * noise_sigma
    p95 = float(np.percentile(delta[core], 95)) if int(core.sum()) >= 10 else max(float(delta.max()), 1.0)
    denom = max(p95 - soft_floor, 10.0)
    soft = np.clip((delta - soft_floor) / denom, 0.0, 1.0)
    return soft, core, False


def _loop_geometry(mask: np.ndarray, width_px: float) -> tuple[float, float]:
    """Compute (ln(0.01 + loop_area_share), mean_loop_noncircularity) over interior closed loops.

    Uses exact 4-connected run-length union-find (O(runs), ~0.5 ms/image, zero SciPy dependency).
    """
    h, w = mask.shape
    ys_ink, xs_ink = np.nonzero(mask)
    if xs_ink.size < 20:
        return math.log(0.01), 0.0
    bbox_area = float(
        max(1, (int(xs_ink.max()) - int(xs_ink.min()) + 1) * (int(ys_ink.max()) - int(ys_ink.min()) + 1))
    )
    min_loop = max(6.0, 2.0 * width_px ** 2)

    inv = ~mask
    padded = np.pad(inv.astype(np.int8), ((0, 0), (1, 1)))
    d = np.diff(padded, axis=1)
    rows, starts = np.nonzero(d == 1)
    _, ends = np.nonzero(d == -1)
    n = int(rows.size)
    if n == 0:
        return math.log(0.01), 0.0

    rows_l = rows.tolist()
    starts_l = starts.tolist()
    ends_l = ends.tolist()
    parent = list(range(n))
    v_overlap = [0] * n

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = np.searchsorted(rows, np.arange(h + 1)).tolist()
    for y in range(1, h):
        i, i_end = first[y - 1], first[y]
        j, j_end = first[y], first[y + 1]
        while i < i_end and j < j_end:
            if ends_l[i] <= starts_l[j]:
                i += 1
            elif ends_l[j] <= starts_l[i]:
                j += 1
            else:
                ov = min(ends_l[i], ends_l[j]) - max(starts_l[i], starts_l[j])
                a_root, b_root = find(i), find(j)
                if a_root != b_root:
                    parent[b_root] = a_root
                v_overlap[j] += ov
                if ends_l[i] < ends_l[j]:
                    i += 1
                else:
                    j += 1

    area: dict[int, int] = {}
    perim: dict[int, int] = {}
    edge: dict[int, bool] = {}
    for k in range(n):
        root = find(k)
        run_len = ends_l[k] - starts_l[k]
        area[root] = area.get(root, 0) + run_len
        perim[root] = perim.get(root, 0) + 2 + 2 * run_len - 2 * v_overlap[k]
        touches = rows_l[k] == 0 or rows_l[k] == h - 1 or starts_l[k] == 0 or ends_l[k] == w
        edge[root] = edge.get(root, False) or touches

    total_area = 0.0
    noncircs: list[float] = []
    for r, a_val in area.items():
        if edge[r] or a_val < min_loop:
            continue
        p_val = max(4, perim[r])
        total_area += a_val
        iso = max(1.0, (p_val * p_val) / (4.0 * math.pi * a_val))
        noncircs.append(math.log(iso))

    area_share = math.log(0.01 + total_area / bbox_area)
    mean_noncirc = float(np.mean(noncircs)) if noncircs else 0.0
    return area_share, mean_noncirc


MAX_MEASURE_DIM = 900


def features(img: Image.Image) -> dict | None:
    """Extract 12 line-quality & micro-kinematics features from one signature crop (capped at <=900 px).

    Discloses source and measured dimensions when downsampling occurs. Returns None when fewer than
    40 ink pixels are detected.
    """
    g = on_white(img).convert("L")
    source_size = [int(g.width), int(g.height)]
    resampled = max(g.size) > MAX_MEASURE_DIM
    if resampled:
        g.thumbnail((MAX_MEASURE_DIM, MAX_MEASURE_DIM), Image.Resampling.BILINEAR)
    measured_size = [int(g.width), int(g.height)]
    soft, core, is_binary = soft_ink_field(g)
    full_mask = core | (soft > 0.08)
    ink_pixels = int(full_mask.sum())
    if ink_pixels < 40:
        return None

    ys, xs = np.nonzero(full_mask)
    y0, y1 = max(0, int(ys.min()) - 3), min(soft.shape[0], int(ys.max()) + 4)
    x0, x1 = max(0, int(xs.min()) - 3), min(soft.shape[1], int(xs.max()) + 4)
    soft = soft[y0:y1, x0:x1]
    full_mask = full_mask[y0:y1, x0:x1]
    if full_mask.shape[0] < 3 or full_mask.shape[1] < 3:
        return None

    depth = writer._depth(full_mask)
    ridge = writer._ridge(depth)
    widths = (2 * depth[ridge] - 1).astype(np.float64)
    width_px = max(1.0, float(widths.mean())) if widths.size else 1.0

    # 1. Faint-ink ballistic feathering share
    faint_zone = (soft > 0.08) & (soft < 0.45)
    feather_share = float(faint_zone.sum() / max(ink_pixels, 1))

    # 2 & 3. Stroke-end darkness & width taper on ridge tips (<= 1 ridge neighbor in 3x3)
    rp = np.pad(ridge.astype(np.int32), 1)
    nb_count = (
        rp[:-2, :-2] + rp[:-2, 1:-1] + rp[:-2, 2:]
        + rp[1:-1, :-2] + rp[1:-1, 2:]
        + rp[2:, :-2] + rp[2:, 1:-1] + rp[2:, 2:]
    )
    tips = ridge & (nb_count <= 1)
    if int(tips.sum()) >= 2:
        tp = np.pad(tips, 2)
        tip_zone = full_mask & (
            tp[2:-2, 2:-2] | tp[1:-3, 2:-2] | tp[3:-1, 2:-2] | tp[2:-2, 1:-3] | tp[2:-2, 3:-1]
            | tp[0:-4, 2:-2] | tp[4:, 2:-2] | tp[2:-2, 0:-4] | tp[2:-2, 4:]
        )
        body_zone = ridge & ~tip_zone
        if int(tip_zone.sum()) >= 3 and int(body_zone.sum()) >= 10:
            end_taper_dark = float(soft[tip_zone].mean() / max(float(soft[body_zone].mean()), 1e-4))
            end_taper_width = float(depth[tip_zone].mean() / max(float(depth[body_zone].mean()), 1e-4))
        else:
            end_taper_dark, end_taper_width = 1.0, 1.0
    else:
        end_taper_dark, end_taper_width = 1.0, 1.0

    # 4, 5 & 6. Multi-scale orientation tremor (fine 0.7 vs med 2.2) & macro-curve fluidity (2.2 vs 5.0)
    soft64 = soft.astype(np.float64)
    s_fine = clones._blur(soft64, 0.7)
    s_med = clones._blur(soft64, 2.2)
    s_coarse = clones._blur(soft64, 5.0)
    gyf, gxf = np.gradient(s_fine)
    gym, gxm = np.gradient(s_med)
    gyc, gxc = np.gradient(s_coarse)
    mf = np.hypot(gxf, gyf)
    mm = np.hypot(gxm, gym)
    mc = np.hypot(gxc, gyc)
    edge = (mf > 0.08 * max(float(mf.max()), 1e-6)) & (mm > 0.05 * max(float(mm.max()), 1e-6))
    if int(edge.sum()) >= 20:
        tf = np.arctan2(gyf[edge], gxf[edge])
        tm = np.arctan2(gym[edge], gxm[edge])
        jitter = 0.5 * (1.0 - np.cos(2.0 * (tf - tm)))
        tremor_hf = float(np.average(jitter, weights=mf[edge]))
        tremor_p90 = float(np.percentile(jitter, 90))
    else:
        tremor_hf, tremor_p90 = 0.0, 0.0

    edge_mc = (mm > 0.08 * max(float(mm.max()), 1e-6)) & (mc > 0.05 * max(float(mc.max()), 1e-6))
    if int(edge_mc.sum()) >= 20:
        tm2 = np.arctan2(gym[edge_mc], gxm[edge_mc])
        tc2 = np.arctan2(gyc[edge_mc], gxc[edge_mc])
        curve_smooth = float(np.average(0.5 * (1.0 - np.cos(2.0 * (tm2 - tc2))), weights=mm[edge_mc]))
    else:
        curve_smooth = 0.0

    # 7. Normalized 5-quantile soft-ink ridge pressure rhythm
    r_ink = soft[ridge]
    if r_ink.size >= 10:
        qs = np.percentile(r_ink, [10, 25, 50, 75, 90])
        ink_q_norm = (qs / max(float(qs[-1]), 1e-4)).tolist()
    else:
        ink_q_norm = [0.2, 0.4, 0.6, 0.8, 1.0]

    # 8. Ridge hesitation / ink pooling contrast
    if r_ink.size >= 10:
        ridge_diff = np.abs(soft64 - s_med)[ridge]
        hes_var = float(np.mean(ridge_diff))
        hes_peak = float(np.percentile(r_ink, 95) - np.percentile(r_ink, 50))
        ridge_hesitation = [hes_var, hes_peak]
    else:
        ridge_hesitation = [0.0, 0.0]

    # 9. Normalized 5-quantile soft-ink stroke-width modulation
    if widths.size >= 10:
        wqs = np.percentile(widths, [10, 25, 50, 75, 90])
        width_profile = (wqs / max(float(wqs[-1]), 1.0)).tolist()
    else:
        width_profile = [0.5, 0.7, 0.85, 0.95, 1.0]

    # 10. Cross-stroke edge sharpness / softness
    ink_grad = mf[full_mask]
    ink_val = soft[full_mask]
    if ink_grad.size >= 20:
        edge_sharp = float(np.percentile(ink_grad, 85) / max(float(np.percentile(ink_val, 90)), 1e-4))
        edge_softness = math.log(0.1 + max(0.0, edge_sharp))
    else:
        edge_softness = 0.0

    # 11 & 12. Interior closed-loop enclosed area & elongation
    loop_area, loop_elong = _loop_geometry(full_mask, width_px)

    return {
        "version": LINE_QUALITY_VERSION,
        "ink_pixels": ink_pixels,
        "is_binary": is_binary,
        "source_size": source_size,
        "measured_size": measured_size,
        "resampled": resampled,
        "values": {
            "feather_share": feather_share,
            "end_taper_dark": end_taper_dark,
            "end_taper_width": end_taper_width,
            "tremor_hf": tremor_hf,
            "tremor_p90": tremor_p90,
            "curve_smooth": curve_smooth,
            "ink_profile": ink_q_norm,
            "ridge_hesitation": ridge_hesitation,
            "width_profile": width_profile,
            "edge_softness": edge_softness,
            "loop_area": loop_area,
            "loop_elong": loop_elong,
        },
    }


def compare(
    questioned: dict,
    knowns: list[dict],
    min_known: int = DEFAULTS["score_min_known"],
) -> dict:
    """Compare native line-quality features of a questioned signature against knowns.

    Uses the same writer-normalized log-ratio convention as writer.compare():
    0 means as close to the knowns as the knowns are to each other; negative means farther away.
    """
    if min_known < 2:
        raise LineQualityError(f"line quality needs min_known >= 2 to compute spread (got {min_known})")
    if len(knowns) < min_known:
        raise LineQualityError(f"line quality needs {min_known} or more known signatures; it has {len(knowns)}")

    for rec in (questioned, *knowns):
        if rec.get("version") != LINE_QUALITY_VERSION:
            raise LineQualityError(
                f"line quality features have version {rec.get('version')}; expected {LINE_QUALITY_VERSION}"
            )

    q_vals = questioned["values"]
    k_vals = [k["values"] for k in knowns]
    w = 1.0 / len(FEATURES)

    details: dict[str, dict] = {}
    lr_sum = 0.0
    for name in FEATURES:
        fl = FLOORS[name]
        tv = q_vals[name]
        kv = [k[name] for k in k_vals]
        if isinstance(tv, list):
            ka = np.asarray(kv, dtype=np.float64)
            ta = np.asarray(tv, dtype=np.float64)
            d = float(np.mean(np.linalg.norm(ka - ta, axis=1)))
            kk = [float(np.linalg.norm(ka[i] - ka[j])) for i in range(len(ka)) for j in range(i + 1, len(ka))]
        else:
            ka = np.asarray(kv, dtype=np.float64)
            d = float(np.mean(np.abs(ka - float(tv))))
            kk = [abs(float(ka[i]) - float(ka[j])) for i in range(len(ka)) for j in range(i + 1, len(ka))]
        s = float(np.mean(kk)) if kk else fl
        ratio = (d + fl) / (s + fl)
        log_ratio = max(-LOG_RATIO_LIMIT, min(LOG_RATIO_LIMIT, math.log(ratio)))
        lr_sum += w * log_ratio
        details[name] = {
            "label": FEATURE_LABELS[name],
            "distance": round(d, 6),
            "spread": round(s, 6),
            "ratio": round(ratio, 4),
            "log_ratio": round(log_ratio, 4),
            "score": round(-log_ratio, 4),
            "weight": round(w, 5),
        }

    resampled_count = sum(1 for rec in (questioned, *knowns) if rec.get("resampled"))
    return {
        "score": round(-lr_sum, 6),
        "features": details,
        "known_count": len(knowns),
        "max_dim_px": MAX_MEASURE_DIM,
        "questioned_size": questioned.get("measured_size"),
        "resampled_count": resampled_count,
        "version": LINE_QUALITY_VERSION,
    }
