"""Validation harness: run the tool's own screens on labelled data and report measured error rates.

Tasks
- copy-check: does the copy check flag digital copies, and how often does it raise a false
  alarm on genuine signatures of the same writer, on skilled forgeries and on other writers?
- blur-screen: how the blur screen responds to a known amount of blur.
- jpeg-estimate: how close the JPEG quality estimate is to the true setting.
- writer-score: how well the raw writer score (writer.py) separates genuine signatures from skilled
  forgeries and from other writers. A raw score only: not a likelihood ratio, not used in cases.

The harness calls the same functions that the workbench calls, with the same settings. The
results are deterministic: the same data and settings give the same results hash.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from html import escape
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from . import TOOL_NAME, __version__, clones, dino_maxsim, line_quality, metrics, writer
from .checks import environment
from .config import DEFAULTS
from .datasets import DatasetError, load_manifest, require_use, usable_items, verify
from .imaging import to_8bit
from .ledger import utc_now
from .quality import analyse_image

BLUR_SIGMAS = (0.0, 0.75, 1.5, 2.25, 3.0, 4.5)
JPEG_QUALITIES = (30, 50, 70, 90)
NEGATIVE_TYPES = ("same-writer", "skilled-forgery", "other-writer")

LIMITS = [
    "Synthetic signatures show how a method behaves. They do not show its error rates on real documents.",
    ("The copy check compares whole crops. A copy that was edited after pasting, or traced by hand, is a "
     "different problem and is not measured here."),
    ("The results hold for the data and settings listed in this file only. Other scanners, pens, papers "
     "and crop habits can give other numbers."),
    ("A stamp over the signature is removed only when its colour differs in hue from the pen (or one of them "
     "is black). A stamp in the pen's own colour, or a near hue such as violet over blue, still defeats the "
     "copy check. The hue rule (15 degrees) comes from synthetic inks; real scanners may need another value."),
    ("The writer score is a raw research score. It is not a likelihood ratio, it does not say who wrote a "
     "signature, and a case cannot use it. Its known signatures here are clean scans."),
]
SCORE_NEGATIVES = ("skilled-forgery", "other-writer")


def _r(value):
    return None if value is None else round(float(value), 4)


def _rate(scores, threshold) -> dict:
    out = metrics.rate(scores, threshold)
    return {**out, "rate": _r(out["rate"]), "ci95": [_r(v) for v in out["ci95"]]}


def _open(manifest, item) -> Image.Image:
    """The picture of a dataset item; a 16-bit grey scan comes back as 8-bit grey, so its ink stays."""
    with Image.open(manifest.folder / item["file"]) as img:
        img.load()
        return to_8bit(img.copy())


def origins(items: list[dict]) -> dict[str, str]:
    """For each item id: the id of the clean original it was made from.

    A clean item is its own original. A degraded item names its original in `sample`: by the original's
    item id (see datasets.build_from_csv), or by the original's own sample name. An id wins over a name.
    """
    clean = {i["item_id"] for i in items if i["stratum"] == "clean"}
    names: dict[str, str] = {}
    for i in items:
        if i["stratum"] == "clean" and i.get("sample") and i["sample"] not in clean:
            names.setdefault(i["sample"], i["item_id"])
    out = {}
    for i in items:
        if i["stratum"] == "clean":
            out[i["item_id"]] = i["item_id"]
        else:
            name = i.get("sample") or i["item_id"]
            out[i["item_id"]] = name if name in clean else names.get(name, name)
    return out


# ---------------------------------------------------------------- copy check

def _copy_pairs(items: list[dict]) -> dict[str, dict[str, list[tuple[str, str]]]]:
    """Pairs per stratum: positives (original, copy) and three kinds of negatives."""
    originals = sorted((i for i in items if i["stratum"] == "clean" and i["kind"] in ("genuine", "forgery-skilled")),
                       key=lambda i: i["item_id"])
    origin = origins(items)
    questioned = {(origin[i["item_id"]], i["stratum"]): i["item_id"]
                  for i in items if i["kind"] in ("genuine", "forgery-skilled")}
    by_id = {i["item_id"]: i for i in items}
    writers = sorted({i["writer_id"] for i in originals})
    genuine = {w: [i["item_id"] for i in originals if i["writer_id"] == w and i["kind"] == "genuine"] for w in writers}
    forged = {w: [i["item_id"] for i in originals if i["writer_id"] == w and i["kind"] == "forgery-skilled"]
              for w in writers}
    strata = sorted({i["stratum"] for i in items})
    out = {}
    for s in strata:
        pairs = {"positives": [], **{t: [] for t in NEGATIVE_TYPES}}
        for copy in sorted((i for i in items if i["kind"] == "copy" and i["stratum"] == s), key=lambda i: i["item_id"]):
            if copy.get("source_item") in by_id:
                pairs["positives"].append((copy["source_item"], copy["item_id"]))
        for wi, w in enumerate(writers):
            for a in genuine[w]:
                for b in genuine[w]:
                    if a != b and (b, s) in questioned:
                        pairs["same-writer"].append((a, questioned[(b, s)]))
                for f in forged[w]:
                    if (f, s) in questioned:
                        pairs["skilled-forgery"].append((a, questioned[(f, s)]))
            if len(writers) > 1:
                other = genuine[writers[(wi + 1) % len(writers)]]
                for n, a in enumerate(genuine[w]):
                    if other and (other[n % len(other)], s) in questioned:
                        pairs["other-writer"].append((a, questioned[(other[n % len(other)], s)]))
        if pairs["positives"] or any(pairs[t] for t in NEGATIVE_TYPES):
            out[s] = pairs
    return out


def _copy_rows(scores: dict, cfg: dict) -> dict:
    pos = scores["positives"]
    neg_all = [x for t in NEGATIVE_TYPES for x in scores[t]]
    row = {
        "positives": {"n": len(pos), "warning": _rate(pos, cfg["clone_warning_at"]),
                      "notice": _rate(pos, cfg["clone_notice_at"]),
                      "not_compared": sum(1 for x in pos if x is None)},
        "negatives": {t: {"n": len(scores[t]), "warning": _rate(scores[t], cfg["clone_warning_at"]),
                          "notice": _rate(scores[t], cfg["clone_notice_at"]),
                          "max_score": _r(max((x for x in scores[t] if x is not None), default=None))}
                      for t in NEGATIVE_TYPES},
        "auc": _r(metrics.auc(pos, neg_all)),
    }
    e = metrics.eer(pos, neg_all)
    row["eer"] = {"eer": _r(e["eer"]), "threshold": _r(e["threshold"])}
    return row


def copy_check_task(sets, cfg: dict) -> dict:
    features: dict[str, dict | None] = {}

    def feature(manifest, item):
        key = item["sha256"]
        if key not in features:
            features[key] = clones.prepare(_open(manifest, item), cfg["clone_radius_px"],
                                           cfg["clone_min_ink_fraction"], cfg["clone_blur_px"],
                                           separate=cfg["clone_ink_separation"], hue_deg=cfg["clone_ink_hue_deg"])
        return features[key]

    per_stratum: dict[str, dict] = {}
    for manifest, items in sets:
        by_id = {i["item_id"]: i for i in items}
        for stratum, pairs in _copy_pairs(items).items():
            bucket = per_stratum.setdefault(stratum, {"positives": [], **{t: [] for t in NEGATIVE_TYPES}})
            for kind, plist in pairs.items():
                for a, b in plist:
                    fa, fb = feature(manifest, by_id[a]), feature(manifest, by_id[b])
                    score = None if fa is None or fb is None else clones.compare(
                        fa, fb, cfg["clone_rotations_deg"], cfg["clone_max_aspect_diff"])["score"]
                    bucket[kind].append(score)
    pooled = {k: [x for s in per_stratum.values() for x in s[k]] for k in ("positives", *NEGATIVE_TYPES)}
    return {
        "settings": {k: cfg[k] for k in sorted(cfg) if k.startswith("clone_")},
        "pairs": {"positives": "an original genuine signature and a digital copy of it (resized, JPEG, turned, "
                               "pasted), with the stratum's degradation on the copy",
                  "same-writer": "two different genuine signatures of one writer; the second one degraded",
                  "skilled-forgery": "a genuine signature and a skilled forgery of it; the forgery degraded",
                  "other-writer": "genuine signatures of two different writers; the second one degraded"},
        "strata": {s: _copy_rows(per_stratum[s], cfg) for s in sorted(per_stratum)},
        "all": _copy_rows(pooled, cfg),
    }


# ---------------------------------------------------------------- writer score

def _summary(values: list) -> dict:
    valid = [v for v in values if v is not None]
    return {"n": len(values), "not_scored": len(values) - len(valid),
            "median": _r(np.median(valid)) if valid else None,
            "min": _r(min(valid)) if valid else None, "max": _r(max(valid)) if valid else None}


def _score_rows(scores: dict) -> dict:
    pos = [x for x in scores["positives"] if x is not None]
    row = {"positives": _summary(scores["positives"]), "negatives": {}}
    for t in SCORE_NEGATIVES:
        neg = [x for x in scores[t] if x is not None]
        row["negatives"][t] = {**_summary(scores[t]), "auc": _r(metrics.auc(pos, neg)),
                               "eer": _r(metrics.eer(pos, neg)["eer"])}
    return row


def _comparison_plans(
    sets, k: int
) -> list[tuple[int, object, list[tuple[str, list[tuple[str, str, dict, list[dict], str]]]]]]:
    """Deterministic per-dataset, per-writer comparison plans shared by writer.py and Stage 4 DINOv2.

    Each entry is ``(mi, manifest, writer_plans)``, where ``writer_plans`` holds ``(writer_id, comps)``
    and each comparison is ``(stratum, kind, q_item, known_items, source_id)``. Sharing this plan
    guarantees both scoring engines evaluate identical writers, reference sets, and source IDs.
    """
    plans = []
    for mi, (manifest, items) in enumerate(sets):
        clean = sorted((i for i in items if i["stratum"] == "clean"), key=lambda i: i["item_id"])
        genuine: dict[str, list[dict]] = {}
        forged: dict[str, list[dict]] = {}
        for item in clean:
            if item["kind"] == "genuine":
                genuine.setdefault(item["writer_id"], []).append(item)
            elif item["kind"] == "forgery-skilled":
                forged.setdefault(item["writer_id"], []).append(item)
        origin = origins(items)
        questioned = {(origin[i["item_id"]], i["stratum"]): i for i in items
                      if i["kind"] in ("genuine", "forgery-skilled")}
        strata = sorted({i["stratum"] for i in items})
        writers = sorted(w for w, g in genuine.items() if len(g) >= k + 1)
        if not writers:
            continue
        writer_plans = []
        for wi, w in enumerate(writers):
            gen = genuine[w]
            base = gen[:k]
            comps: list[tuple[str, str, dict, list[dict], str]] = []

            def add(kind: str, source: dict, known_items: list[dict], _comps=comps, _mi=mi,
                    _strata=strata, _questioned=questioned) -> None:
                src_id = f"{_mi}:{source['item_id']}"
                for s in _strata:
                    q = _questioned.get((source["item_id"], s))
                    if q is not None:
                        _comps.append((s, kind, q, known_items, src_id))

            for g in gen:
                add("positives", g, [x for x in gen if x is not g][:k])
            for f in forged.get(w, []):
                add("skilled-forgery", f, base)
            if len(writers) > 1:
                for g in genuine[writers[(wi + 1) % len(writers)]]:
                    add("other-writer", g, base)
            if comps:
                writer_plans.append((w, comps))
        if writer_plans:
            plans.append((mi, manifest, writer_plans))
    return plans


def _score_comparisons_dino(sets, cfg: dict) -> dict[str, dict[str, list]]:
    """Batched strictly-offline DINOv2 MaxSim (+ optional line-quality + handcrafted) comparisons per stratum.

    Features are extracted in bounded 16-image batches and evicted as soon as each item's final
    writer comparison finishes, keeping host memory bounded to a sliding window of writers even on
    large corpora while extracting each unique image at most once per dataset.
    """
    dino_spec = dino_maxsim.validate_stage4_settings(cfg["dino"])
    k = int(cfg["score_min_known"])
    if k < 2:
        raise dino_maxsim.DinoError(f"min_known must be 2 or more (got {k})")
    learned = cfg.get("writer_weights")
    hand_weights = learned["weights"] if learned is not None else None
    bw = dino_spec["blend_weights"]
    w_nn, w_h, w_lq = float(bw["neural"]), float(bw["handcrafted"]), float(bw["line_quality"])
    mode = dino_spec["mode"]
    agg = dino_spec["aggregation"]
    lw = dino_spec["layer_weights"]
    prof = dino_maxsim.get_profile(dino_spec["profile"])

    plans = _comparison_plans(sets, k)
    if not plans:
        return {}

    scorer = cfg.get("dino_scorer")
    if scorer is None:
        scorer = dino_maxsim.DinoScorer(
            profile=dino_spec["profile"],
            device=cfg.get("dino_device", "auto"),
            weights_dir=cfg.get("dino_weights_dir"),
            local_only=True,
        )
    elif scorer.profile.name != dino_spec["profile"]:
        raise dino_maxsim.DinoError(
            f"scorer profile mismatch: expected '{dino_spec['profile']}' but got '{scorer.profile.name}'"
        )

    def score_pair(
        q_sha: str,
        k_shas: list[str],
        nn_cache: dict[str, dict | None],
        hand_cache: dict[str, dict | None],
        lq_cache: dict[str, dict | None],
    ) -> float | None:
        q_nn = nn_cache.get(q_sha)
        k_nns = [nn_cache.get(s) for s in k_shas if nn_cache.get(s) is not None]
        if q_nn is None or len(k_nns) < k:
            return None
        nn_res = dino_maxsim.compare(q_nn, k_nns, min_known=k, layer_weights=lw, aggregation=agg)
        if mode == "neural":
            return nn_res["score"]
        hand_score = None
        if w_h > 0.0:
            q_h = hand_cache.get(q_sha)
            k_hs = [hand_cache.get(s) for s in k_shas if hand_cache.get(s) is not None]
            if q_h is not None and len(k_hs) >= k:
                try:
                    hand_score = writer.compare(q_h, k_hs, k, hand_weights)["score"]
                except writer.ScoreError:
                    hand_score = None
        lq_score = None
        if w_lq > 0.0:
            q_lq = lq_cache.get(q_sha)
            k_lqs = [lq_cache.get(s) for s in k_shas if lq_cache.get(s) is not None]
            if q_lq is not None and len(k_lqs) >= k:
                try:
                    lq_score = line_quality.compare(q_lq, k_lqs, min_known=k)["score"]
                except line_quality.LineQualityError:
                    lq_score = None
        if (w_h > 0.0 and hand_score is None) or (w_lq > 0.0 and lq_score is None):
            return None
        blended, _, _ = dino_maxsim.blend_v2_scores(
            nn_res["score"], hand_score, lq_score, nn_weight=w_nn, hand_weight=w_h, lq_weight=w_lq
        )
        return blended

    out: dict[str, dict[str, list]] = {}
    verified_artifact = False
    chunk_size = 16
    for _mi, manifest, writer_plans in plans:
        last_use: dict[str, int] = {}
        for wi, (_w, comps) in enumerate(writer_plans):
            for _s, _kind, q_item, known_items, _src_id in comps:
                last_use[q_item["sha256"]] = wi
                for ki in known_items:
                    last_use[ki["sha256"]] = wi

        nn_cache: dict[str, dict | None] = {}
        lq_cache: dict[str, dict | None] = {}
        hand_cache: dict[str, dict | None] = {}

        for wi, (w, comps) in enumerate(writer_plans):
            needed: dict[str, dict] = {}
            for _s, _kind, q_item, known_items, _src_id in comps:
                for item in (q_item, *known_items):
                    sha = item["sha256"]
                    if sha not in nn_cache and sha not in needed:
                        needed[sha] = item

            ordered_shas = list(needed.keys())
            for start in range(0, len(ordered_shas), chunk_size):
                batch_shas: list[str] = []
                batch_imgs: list[Image.Image] = []
                for sha in ordered_shas[start:start + chunk_size]:
                    im = _open(manifest, needed[sha])
                    if w_h > 0.0:
                        hand_cache[sha] = writer.features(im, cfg)
                    if w_lq > 0.0:
                        lq_cache[sha] = line_quality.features(im)
                    # Pre-check ink presence so a blank dataset item maps cleanly to None.
                    arr = dino_maxsim.prep_otsu(im, height=prof.height, width=prof.width)
                    if float(dino_maxsim.patch_ink_density(arr).max()) > 0.0:
                        batch_shas.append(sha)
                        batch_imgs.append(im)
                    else:
                        nn_cache[sha] = None
                if batch_imgs:
                    recs = scorer.features_batch(batch_imgs, batch_size=chunk_size)
                    if not verified_artifact:
                        dino_maxsim.verify_artifact_matches_settings(getattr(scorer, "artifact_info", None), dino_spec)
                        verified_artifact = True
                    for sha, rec in zip(batch_shas, recs, strict=True):
                        nn_cache[sha] = rec

            for s, kind, q_item, known_items, src_id in comps:
                bucket = out.setdefault(s, {"positives": [], **{t: [] for t in SCORE_NEGATIVES}})
                bucket[kind].append((
                    score_pair(q_item["sha256"], [ki["sha256"] for ki in known_items], nn_cache, hand_cache, lq_cache),
                    w,
                    src_id,
                ))

            for sha in [sha for sha in nn_cache if last_use.get(sha, -1) <= wi]:
                nn_cache.pop(sha, None)
                hand_cache.pop(sha, None)
                lq_cache.pop(sha, None)
    return out


def score_comparisons(sets, cfg: dict, pick=None) -> dict[str, dict[str, list]]:
    """Raw writer or Stage 4 DINOv2 scores per stratum: genuine (positives), skilled forgeries and other writers.

    Each writer with min_known + 1 or more clean genuine signatures takes part. Known set: min_known
    clean genuine signatures of the writer. A genuine signature is scored against min_known of the
    writer's other genuine signatures; forgeries and the next writer's genuine signatures are scored
    against the first min_known. The questioned item carries the stratum's degradation; the knowns are clean.
    Each comparison is (score, writer_id, source): the writer lets later steps resample by writer, and
    source ("<set number>:<item id>") names the clean original of the questioned item, so that scans of one
    signature in several conditions count as one signature. The score uses the learned weights of the config
    (writer_weights), if any. pick, if given, takes another value than the score from each writer.compare result.
    """
    if cfg.get("dino") is not None:
        if pick is not None:
            raise dino_maxsim.DinoError("group-ratio picking (weights training) is only supported for handcrafted writer.py")
        return _score_comparisons_dino(sets, cfg)

    k = int(cfg["score_min_known"])
    learned = cfg.get("writer_weights")
    weights = learned["weights"] if learned is not None else None
    cache: dict[str, dict | None] = {}

    def feat(manifest, item):
        if item["sha256"] not in cache:
            cache[item["sha256"]] = writer.features(_open(manifest, item), cfg)
        return cache[item["sha256"]]

    def score(q, knowns) -> float | None:
        valid = [f for f in knowns if f is not None]
        if q is None or len(valid) < k:
            return None
        result = writer.compare(q, valid, k, weights)
        return result["score"] if pick is None else pick(result)

    out: dict[str, dict[str, list]] = {}
    for _mi, manifest, writer_plans in _comparison_plans(sets, k):
        for w, comps in writer_plans:
            for s, kind, q_item, known_items, src_id in comps:
                bucket = out.setdefault(s, {"positives": [], **{t: [] for t in SCORE_NEGATIVES}})
                bucket[kind].append((score(feat(manifest, q_item), [feat(manifest, x) for x in known_items]), w, src_id))
    return out


def writer_score_task(sets, cfg: dict) -> dict:
    k = int(cfg["score_min_known"])
    head = {"feature_version": writer.FEATURE_VERSION, "min_known": k,
            "groups": {name: text for name, (_, text) in writer.GROUPS.items()}}
    dino_cfg = cfg.get("dino")
    if dino_cfg is not None:
        head["dino"] = dino_maxsim.validate_stage4_settings(dino_cfg)
    learned = cfg.get("writer_weights")
    if learned is not None:
        head["weights"] = {"results_sha256": learned["results_sha256"], "status": learned["status"],
                           "weights": learned["weights"]}
    per_stratum = score_comparisons(sets, cfg)
    if not per_stratum:
        return {**head, "skipped": f"needs {k + 1} or more genuine signatures per writer (clean scans): "
                                   f"{k} as known signatures and 1 as the questioned one"}
    plain = {s: {kind: [c[0] for c in v] for kind, v in b.items()} for s, b in per_stratum.items()}
    pooled = {kind: [x for b in plain.values() for x in b[kind]] for kind in ("positives", *SCORE_NEGATIVES)}
    if dino_cfg is not None:
        d = head["dino"]
        bw = d["blend_weights"]
        method = (f"frozen DINOv2 MaxSim ({d['profile']} / {d['backbone']}, mode={d['mode']}, "
                  f"agg={d['aggregation']}, layers={d['layer_weights']}, "
                  f"blend={bw['neural']:.0%}/{bw['line_quality']:.0%}/{bw['handcrafted']:.0%})")
    else:
        method = (("minus the weighted sum (learned weights)" if learned is not None else "minus the mean")
                  + " over the measures of ln((distance to the knowns + floor) / (distance between the knowns "
                  "+ floor)); 0 = as close as the knowns are to each other")
    return {
        **head,
        "method": method,
        "pairs": {"positives": "a genuine signature against other genuine signatures of the same writer",
                  "skilled-forgery": "a skilled forgery against the genuine signatures it imitates",
                  "other-writer": "a genuine signature of another writer against the known writer"},
        "strata": {s: _score_rows(plain[s]) for s in sorted(plain)},
        "all": _score_rows(pooled),
    }


# ---------------------------------------------------------------- likelihood ratio

def _forgers(sets, sources) -> int | None:
    """Different people who made the forgeries that were scored. None when any of them has no forger id."""
    forger = {f"{mi}:{i['item_id']}": i.get("forger_id") for mi, (_, items) in enumerate(sets) for i in items}
    ids = {forger.get(s) for s in sources}
    if not ids or None in ids or "" in ids:
        return None
    return len(ids)


def lr_task(sets, cfg: dict, calibration: dict) -> dict:
    """Apply a calibration to new data and measure how good its LRs are."""
    from . import calibrate as cal

    cal.check(calibration)
    cal.check_settings(calibration, cfg)
    prop = calibration["propositions"]["id"]
    k = int(calibration["conditions"]["known_count"])
    scores = cal.labelled_scores(sets, {**cfg, "score_min_known": k}, prop, calibration["conditions"]["strata"])
    head = {"calibration_sha256": calibration["results_sha256"], "status": calibration["status"],
            "propositions": prop, "hp": calibration["propositions"]["hp"], "hd": calibration["propositions"]["hd"],
            "model": calibration["model"], "strata": scores["strata"], "outside_conditions": scores["outside"]}
    if calibration["score_settings"].get("dino") is not None:
        head["dino"] = calibration["score_settings"]["dino"]
    if not scores["same"] or not scores["diff"]:
        return {**head, "skipped": "no comparisons of both kinds inside the conditions of the calibration"}
    # Rows: (writer, 1 for the same writer or 0 for Hd, log10 LR, raw score, clean original of the questioned item).
    rows = ([(w, 1, cal.apply(calibration, x, cfg)["log10_lr"], x, src) for x, w, src in scores["same"]]
            + [(w, 0, cal.apply(calibration, x, cfg)["log10_lr"], x, src) for x, w, src in scores["diff"]])
    same = [r[2] for r in rows if r[1] == 1]
    diff = [r[2] for r in rows if r[1] == 0]

    def both(rs):
        s = [r[2] for r in rs if r[1] == 1]
        d = [r[2] for r in rs if r[1] == 0]
        return (s, d) if s and d else None

    def boot_cllr(rs):
        pair = both(rs)
        return None if pair is None else metrics.cllr(*pair)

    def boot_rate(side):
        def stat(rs):
            pair = both(rs)
            return None if pair is None else metrics.misleading(*pair)[side]["rate"]
        return stat

    mis = metrics.misleading(same, diff)
    misleading = {}
    for side in ("hp", "hd"):
        m = mis[side]
        misleading[side] = {"k": m["k"], "n": m["n"], "rate": _r(m["rate"]), "ci95": [_r(v) for v in m["ci95"]],
                            "ci95_writers": [_r(v) for v in metrics.bootstrap(rows, boot_rate(side))]}
    value = metrics.cllr(same, diff)
    minimum = metrics.cllr_min([r[3] for r in rows if r[1] == 1], [r[3] for r in rows if r[1] == 0])
    writers = sorted({r[0] for r in rows})
    # Everyone whose signature took part: the known writers and the writers of the questioned signatures (in
    # other-writer pairs these are other people). An overlap with the calibration or the weights is checked on
    # them all (CodeRabbit review 23).
    item_writer = {f"{mi}:{i['item_id']}": i["writer_id"] for mi, (_, items) in enumerate(sets) for i in items}
    people = set(writers) | {item_writer[r[4]] for r in rows}
    used_strata = set(scores["strata"])
    scored_sources = {r[4] for r in rows}
    participating = cal._scored_items(sets, scored_sources, set(writers), used_strata, prop)
    lr_captures = sorted({str(item.get("capture")) for _, item in participating if item.get("capture")})
    # Distinct signatures, not scans: one forgery scanned in three conditions counts once.
    hd_per_writer = {w: len({r[4] for r in rows if r[0] == w and r[1] == 0}) for w in writers}
    return {
        **head,
        "captures": lr_captures,
        "pairs": {"same": len(same), "different": len(diff)},
        "writers": len(writers),
        "hd_pairs_min_per_writer": min(hd_per_writer.values()),
        "forgers": _forgers(sets, {r[4] for r in rows if r[1] == 0}) if prop == "skilled-forgery" else None,
        "writers_overlap": sorted(people & set(calibration["data"]["writers"])),
        "weights_writers_overlap": sorted(people & set((cfg.get("writer_weights") or {}).get("writers", []))),
        "cllr": _r(value), "cllr_min": _r(minimum), "cllr_cal": _r(value - minimum),
        "cllr_ci95": [_r(v) for v in metrics.bootstrap(rows, boot_cllr)],
        "misleading": misleading,
        "bounded_share": _r(sum(1 for r in rows if r[2] in (calibration["model"]["lower"],
                                                                    calibration["model"]["upper"])) / len(rows)),
        "tippett": {"same": sorted(round(v, 4) for v in same), "different": sorted(round(v, 4) for v in diff)},
    }


def pass_marks_record(criteria, calibration: dict, dossier: dict) -> dict:
    """How each pre-registered pass mark went. The release (release.py) checks the same again."""
    from .prereg import evaluate

    if criteria["calibration_sha256"] != calibration["results_sha256"]:
        raise DatasetError("the pass marks are for another calibration")
    lr = dossier["tasks"]["lr"]
    results = [] if lr.get("skipped") else evaluate(criteria["marks"], lr)
    return {"criteria_sha256": criteria.sha256, "marks": criteria["marks"], "results": results,
            "passed": bool(results) and all(r["pass"] for r in results)}


# ---------------------------------------------------------------- quality screens

def _originals(sets, limit: int):
    picked = []
    for manifest, items in sets:
        for item in sorted(items, key=lambda i: i["item_id"]):
            if item["kind"] == "genuine" and item["stratum"] == "clean" and len(picked) < limit:
                picked.append((manifest, item))
    return picked


def blur_task(sets, cfg: dict, samples: int) -> dict:
    rows = []
    picked = _originals(sets, samples)
    for sigma in BLUR_SIGMAS:
        warn, soft, scores = [], [], []
        for manifest, item in picked:
            img = _open(manifest, item).convert("L")
            if sigma:
                img = img.filter(ImageFilter.GaussianBlur(sigma))
            dpi = (item.get("dpi") or [300, 300])
            img.info["dpi"] = tuple(dpi)
            result = analyse_image(img, cfg)
            codes = {f["code"] for f in result["findings"]}
            warn.append(1.0 if "IMG-BLUR" in codes else 0.0)
            soft.append(1.0 if codes & {"IMG-BLUR", "IMG-SOFT"} else 0.0)
            scores.append(result["metrics"].get("sharpness"))
        valid = [s for s in scores if s is not None]
        rows.append({"sigma_px": sigma, "n": len(picked), "warning": _rate(warn, 0.5),
                     "note_or_warning": _rate(soft, 0.5),
                     "mean_sharpness": _r(sum(valid) / len(valid)) if valid else None})
    return {"samples": len(picked), "rows": rows,
            "method": "Gaussian blur of the given size (pixels) added to clean genuine signatures"}


def jpeg_task(sets, cfg: dict, samples: int) -> dict:
    rows = []
    picked = _originals(sets, samples)
    for quality in JPEG_QUALITIES:
        errors, agree = [], []
        expected = ("warning" if quality < cfg["jpeg_quality_warning_below"]
                    else "notice" if quality < cfg["jpeg_quality_notice_below"] else "none")
        for manifest, item in picked:
            buf = io.BytesIO()
            _open(manifest, item).convert("L").save(buf, "JPEG", quality=quality)
            buf.seek(0)
            with Image.open(buf) as img:
                img.load()
                result = analyse_image(img, cfg)
            estimate = result["metrics"].get("jpeg_quality_estimate")
            errors.append(abs(estimate - quality) if estimate is not None else None)
            found = next((f["level"] for f in result["findings"] if f["code"] == "IMG-JPEG-QUALITY"), "none")
            agree.append(1.0 if found == expected else 0.0)
        valid = [e for e in errors if e is not None]
        rows.append({"quality": quality, "n": len(picked), "expected_level": expected,
                     "mean_abs_error": _r(sum(valid) / len(valid)) if valid else None,
                     "max_abs_error": _r(max(valid)) if valid else None,
                     "level_agrees": _rate(agree, 0.5)})
    return {"samples": len(picked), "rows": rows}


# ---------------------------------------------------------------- the run

def _results_hash(dossier: dict) -> str:
    core = {k: v for k, v in dossier.items() if k not in ("generated_claimed", "results_sha256")}
    return hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


TASKS = ("copy-check", "blur-screen", "jpeg-estimate", "writer-score")


def _run_task(name: str, sets, cfg: dict, blur_samples: int, jpeg_samples: int) -> dict:
    if name == "copy-check":
        return copy_check_task(sets, cfg)
    if name == "blur-screen":
        return blur_task(sets, cfg, blur_samples)
    if name == "jpeg-estimate":
        return jpeg_task(sets, cfg, jpeg_samples)
    return writer_score_task(sets, cfg)


def run_validation(manifest_paths, purpose: str = "benchmark", config: dict | None = None,
                   blur_samples: int = 12, jpeg_samples: int = 12, calibration: dict | None = None,
                   criteria=None, tasks=None) -> dict:
    """Run the chosen tasks (default: all of TASKS) on labelled data. A calibration adds the LR task."""
    chosen = list(TASKS) if tasks is None else [t for t in TASKS if t in set(tasks)]
    unknown = sorted(set(tasks or []) - set(TASKS))
    if unknown or not chosen:
        raise DatasetError(f"unknown or no task(s): {', '.join(unknown) or 'none'}; the tasks are: {', '.join(TASKS)}")
    cfg = dict(config or DEFAULTS)
    if cfg.get("dino") is not None:
        dino_spec = dino_maxsim.validate_stage4_settings(cfg["dino"])
        cfg["dino"] = dino_spec
        if cfg.get("dino_scorer") is None and "writer-score" in chosen and calibration is not None:
            cfg["dino_scorer"] = dino_maxsim.DinoScorer(
                profile=dino_spec["profile"],
                device=cfg.get("dino_device", "auto"),
                weights_dir=cfg.get("dino_weights_dir"),
                local_only=True,
            )
    sets, described = [], []
    for path in manifest_paths:
        manifest = load_manifest(path)
        require_use(manifest, purpose)
        problems = verify(manifest)
        if problems:
            more = f" (and {len(problems) - 3} more)" if len(problems) > 3 else ""
            raise DatasetError(f"'{manifest.data['title']}' does not match its manifest: "
                               + "; ".join(problems[:3]) + more)
        items, excluded = usable_items(manifest, purpose)
        sets.append((manifest, items))
        described.append({"title": manifest.data["title"], "manifest_sha256": manifest.manifest_sha256,
                          "license": manifest.data["license"], "synthetic": manifest.data["synthetic"],
                          "generator": manifest.data.get("generator"), "items_total": len(manifest.items),
                          "items_used": len(items), "items_excluded": excluded,
                          "writers": len({i["writer_id"] for i in items})})
    dossier = {
        "kind": "forensic-hand validation dossier", "format": 1,
        "tool": {"name": TOOL_NAME, "version": __version__},
        "purpose": purpose,
        "environment": environment(cfg),
        "datasets": described,
        "tasks_run": chosen,
        "tasks": {name: _run_task(name, sets, cfg, blur_samples, jpeg_samples) for name in chosen},
        "limits": LIMITS,
        "generated_claimed": utc_now(),
    }
    if criteria is not None and calibration is None:
        raise DatasetError("pass marks need a calibration to test (--calibration)")
    if calibration is not None:
        dossier["tasks"]["lr"] = lr_task(sets, cfg, calibration)
    if criteria is not None:
        dossier["pass_marks"] = pass_marks_record(criteria, calibration, dossier)
    dossier["results_sha256"] = _results_hash(dossier)
    return dossier


# ---------------------------------------------------------------- the dossier file

_CSS = """body{margin:0;background:#fbfbfa;color:#1c1c1a;font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1000px;margin:0 auto;padding:32px 20px 64px}h1{font-size:26px;margin:0 0 4px}
h2{font-size:18px;margin:34px 0 10px;padding-top:14px;border-top:1px solid #d9d8d2}h3{font-size:15px;margin:20px 0 6px}
.muted{color:#5d5d58}.mono{font-family:ui-monospace,Consolas,monospace;font-size:12.5px;overflow-wrap:anywhere}
.banner{border:1px solid #d9d8d2;border-left:5px solid #b3541e;background:#fff;padding:12px 16px;margin:18px 0;border-radius:4px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;background:#fff;margin:6px 0}
th,td{text-align:left;vertical-align:top;padding:6px 9px;border:1px solid #d9d8d2}th{font-weight:600}
td.n{font-variant-numeric:tabular-nums;white-space:nowrap}ul{padding-left:22px}
@media (prefers-color-scheme:dark){body{background:#161615;color:#ecebe6}.muted{color:#a3a29b}
table,.banner{background:#1f1f1d}th,td,.banner{border-color:#3a3a36}}"""


def _e(value) -> str:
    return escape("" if value is None else str(value), quote=True)


def _pct(r: dict) -> str:
    if r.get("rate") is None:
        return "-"
    lo, hi = r["ci95"]
    return f"{r['rate'] * 100:.1f}% ({r['k']}/{r['n']}; 95% CI {lo * 100:.1f} to {hi * 100:.1f})"


def _copy_html(copy: dict) -> str:
    parts = []
    add = parts.append
    s = copy["settings"]
    add("<h2>Copy check (digital cut and paste)</h2>")
    add(f"<p class='muted'>Warning at a score of {_e(s['clone_warning_at'])}, note at {_e(s['clone_notice_at'])}. "
        "A good result: copies flagged near 100%, false alarms near 0%.</p><ul>")
    for name, text in copy["pairs"].items():
        add(f"<li><strong>{_e(name)}</strong>: {_e(text)}</li>")
    add("</ul><div class='scroll'><table><tr><th>Stratum</th><th>Copies flagged (warning)</th>"
        "<th>False alarms: same writer</th><th>False alarms: skilled forgery</th><th>False alarms: other writer</th>"
        "<th>AUC</th><th>EER</th></tr>")
    for name, row in [*copy["strata"].items(), ("all strata", copy["all"])]:
        neg = row["negatives"]
        add(f"<tr><td>{_e(name)}</td><td class='n'>{_e(_pct(row['positives']['warning']))}</td>"
            + "".join(f"<td class='n'>{_e(_pct(neg[t]['warning']))}</td>" for t in NEGATIVE_TYPES)
            + f"<td class='n'>{_e(row['auc'])}</td><td class='n'>{_e(row['eer']['eer'])}</td></tr>")
    add("</table></div><h3>At the note level</h3><div class='scroll'><table><tr><th>Stratum</th>"
        "<th>Copies flagged (note)</th><th>False alarms: same writer</th><th>Highest same-writer score</th></tr>")
    for name, row in [*copy["strata"].items(), ("all strata", copy["all"])]:
        sw = row["negatives"]["same-writer"]
        add(f"<tr><td>{_e(name)}</td><td class='n'>{_e(_pct(row['positives']['notice']))}</td>"
            f"<td class='n'>{_e(_pct(sw['notice']))}</td><td class='n'>{_e(sw['max_score'])}</td></tr>")
    add("</table></div>")
    return "".join(parts)


def _blur_html(blur: dict) -> str:
    rows = "".join(f"<tr><td class='n'>{_e(row['sigma_px'])}</td><td class='n'>{_e(_pct(row['warning']))}</td>"
                   f"<td class='n'>{_e(_pct(row['note_or_warning']))}</td>"
                   f"<td class='n'>{_e(row['mean_sharpness'])}</td></tr>" for row in blur["rows"])
    return (f"<h2>Blur screen</h2><p class='muted'>{_e(blur['method'])}; {_e(blur['samples'])} signature(s).</p>"
            "<div class='scroll'><table><tr><th>Blur added (px)</th><th>Warning given</th>"
            f"<th>Note or warning given</th><th>Mean sharpness score</th></tr>{rows}</table></div>")


def _jpeg_html(jpg: dict) -> str:
    rows = "".join(f"<tr><td class='n'>{_e(row['quality'])}</td><td class='n'>{_e(row['mean_abs_error'])}</td>"
                   f"<td class='n'>{_e(row['max_abs_error'])}</td><td>{_e(row['expected_level'])}</td>"
                   f"<td class='n'>{_e(_pct(row['level_agrees']))}</td></tr>" for row in jpg["rows"])
    return (f"<h2>JPEG quality estimate</h2><p class='muted'>{_e(jpg['samples'])} signature(s).</p>"
            "<div class='scroll'><table><tr><th>True quality</th><th>Mean error</th><th>Largest error</th>"
            f"<th>Expected level</th><th>Level given as expected</th></tr>{rows}</table></div>")


def _writer_html(task: dict) -> str:
    parts = [("<h2>Writer score (raw)</h2><p class='muted'>A raw research score: it is <strong>not a likelihood "
              "ratio</strong> and a case cannot use it. 0 means: as close to the known signatures as they are to "
              f"each other; below 0: farther away. Feature version {_e(task['feature_version'])}, "
              f"{_e(task['min_known'])} known signatures per comparison.</p>")]
    if task.get("skipped"):
        parts.append(f"<p>Not measured: {_e(task['skipped'])}.</p>")
        return "".join(parts)
    parts.append("<ul>" + "".join(f"<li><strong>{_e(k)}</strong>: {_e(v)}</li>" for k, v in task["pairs"].items())
                 + "</ul><div class='scroll'><table><tr><th>Stratum</th><th>Genuine (n, median)</th>"
                   "<th>Skilled forgery (n, median)</th><th>AUC</th><th>EER</th>"
                   "<th>Other writer (n, median)</th><th>AUC</th><th>EER</th></tr>")
    for name, row in [*task["strata"].items(), ("all strata", task["all"])]:
        pos, neg = row["positives"], row["negatives"]
        cells = "".join(f"<td class='n'>{_e(neg[t]['n'])}, {_e(neg[t]['median'])}</td><td class='n'>"
                        f"{_e(neg[t]['auc'])}</td><td class='n'>{_e(neg[t]['eer'])}</td>" for t in SCORE_NEGATIVES)
        parts.append(f"<tr><td>{_e(name)}</td><td class='n'>{_e(pos['n'])}, {_e(pos['median'])}</td>{cells}</tr>")
    parts.append("</table></div><h3>The measures</h3><ul>"
                 + "".join(f"<li><strong>{_e(k)}</strong>: {_e(v)}</li>" for k, v in task["groups"].items()) + "</ul>")
    return "".join(parts)


def tippett_svg(same: list, different: list, width: int = 640, height: int = 300) -> str:
    """Tippett plot: the share of LRs at or above each value, for each kind of pair. Plain SVG, no script."""
    lo = min(-1.0, *same, *different)
    hi = max(1.0, *same, *different)
    left, right, top, bottom = 52, 16, 14, 40
    w, h = width - left - right, height - top - bottom

    def x(v):
        return left + (v - lo) / (hi - lo) * w

    def y(share):
        return top + (1 - share) * h

    def line(values, colour, dash):
        values = sorted(values)
        n = len(values)
        points = [(x(lo), y(1.0))]
        for i, v in enumerate(values):
            above = (n - i) / n
            points += [(x(v), y(above)), (x(v), y((n - i - 1) / n))]
        points.append((x(hi), y(0.0)))
        path = " ".join(f"{px:.1f},{py:.1f}" for px, py in points)
        return (f"<polyline fill='none' stroke='{colour}' stroke-width='2' stroke-dasharray='{dash}' "
                f"points='{path}'/>")

    ticks = "".join(f"<line x1='{x(t):.1f}' y1='{top}' x2='{x(t):.1f}' y2='{top + h}' stroke='#8884'/>"
                    f"<text x='{x(t):.1f}' y='{top + h + 16}' text-anchor='middle' font-size='11'>{t:g}</text>"
                    for t in range(math.ceil(lo), math.floor(hi) + 1))
    shares = "".join(f"<text x='{left - 6}' y='{y(s) + 4:.1f}' text-anchor='end' font-size='11'>{s:.0%}</text>"
                     for s in (0, 0.5, 1))
    return (f"<svg role='img' aria-label='Tippett plot' viewBox='0 0 {width} {height}' width='100%' "
            f"style='max-width:{width}px' font-family='system-ui,sans-serif' fill='currentColor'>"
            f"<rect x='{left}' y='{top}' width='{w}' height='{h}' fill='none' stroke='#8888'/>{ticks}{shares}"
            f"{line(same, '#1f7a4d', '0')}{line(different, '#b3541e', '6 4')}"
            f"<text x='{left + w / 2:.0f}' y='{height - 4}' text-anchor='middle' font-size='12'>log10 LR "
            "(0 is LR 1; 2 is LR 100; -2 is LR 1/100)</text></svg>")


def _lr_html(task: dict) -> str:
    parts = ["<h2>Likelihood ratio</h2>"]
    if task["status"] == "demo":
        parts.append("<div class='banner'><strong>This is a demo calibration.</strong> It was fitted on synthetic "
                     "data. These numbers show how the method behaves. A case can never use a demo calibration.</div>")
    elif task["status"] != "released":
        parts.append("<div class='banner'><strong>This calibration is not released.</strong> A case cannot use it "
                     "until a release checks it against pass marks that were time stamped before the test.</div>")
    parts.append(f"<p><strong>Hp</strong>: {_e(task['hp'])}<br><strong>Hd</strong>: {_e(task['hd'])}</p>"
                 f"<p class='muted'>Calibration SHA-256 <span class='mono'>{_e(task['calibration_sha256'])}</span>. "
                 f"Strata: {_e(', '.join(task['strata']) or 'none')}"
                 + (f"; outside the calibration, not measured: {_e(', '.join(task['outside_conditions']))}"
                    if task["outside_conditions"] else "") + ".</p>")
    if task.get("dino"):
        d = task["dino"]
        bw = d["blend_weights"]
        parts.append(
            f"<p class='muted'>Scoring engine: Frozen DINOv2 MaxSim ({_e(d['profile'])} / "
            f"<span class='mono'>{_e(d['backbone'])}</span>, mode={_e(d['mode'])}, agg={_e(d['aggregation'])}, "
            f"blend={bw['neural']:.0%}/{bw['line_quality']:.0%}/{bw['handcrafted']:.0%}). "
            f"Checkpoint SHA-256 <span class='mono'>{_e(d['checkpoint_sha256'])}</span>; "
            f"repo tree SHA-256 <span class='mono'>{_e(d['repo_py_tree_sha256'])}</span>.</p>"
        )
    if task.get("skipped"):
        parts.append(f"<p>Not measured: {_e(task['skipped'])}.</p>")
        return "".join(parts)
    if task["writers_overlap"]:
        parts.append("<div class='banner'><strong>Writers were used to calibrate and are tested again:</strong> "
                     f"{_e(', '.join(task['writers_overlap']))}. This is not a fair test. A release refuses it.</div>")
    if task.get("weights_writers_overlap"):
        parts.append("<div class='banner'><strong>Writers were used to train the weights and are tested again:"
                     f"</strong> {_e(', '.join(task['weights_writers_overlap']))}. This is not a fair test. "
                     "A release refuses it.</div>")
    mis = task["misleading"]

    def rate(m):
        lo, hi = m["ci95_writers"]
        by_writers = f"; by writers {lo * 100:.1f} to {hi * 100:.1f}" if lo is not None else ""
        return f"{_pct(m)}{by_writers}"

    lo, hi = task["cllr_ci95"]
    parts.append(
        "<div class='scroll'><table><tr><th>Measure</th><th>Value</th><th>Meaning</th></tr>"
        f"<tr><td>Pairs</td><td class='n'>{_e(task['pairs']['same'])} same writer, "
        f"{_e(task['pairs']['different'])} for Hd, {_e(task['writers'])} writer(s)</td><td></td></tr>"
        f"<tr><td>Cllr</td><td class='n'>{_e(task['cllr'])} (95% by writers {_e(lo)} to {_e(hi)})</td>"
        "<td>Cost of the LRs. 0 is perfect; 1 is no better than always saying LR 1.</td></tr>"
        f"<tr><td>Cllr-min</td><td class='n'>{_e(task['cllr_min'])}</td><td>The best cost these scores allow "
        "(discrimination).</td></tr>"
        f"<tr><td>Cllr-cal</td><td class='n'>{_e(task['cllr_cal'])}</td><td>Cost of the calibration "
        "(Cllr minus Cllr-min).</td></tr>"
        f"<tr><td>Misleading for Hp</td><td class='n'>{_e(rate(mis['hp']))}</td><td>Same-writer pairs with an LR "
        "below 1.</td></tr>"
        f"<tr><td>Misleading for Hd</td><td class='n'>{_e(rate(mis['hd']))}</td><td>Pairs for Hd with an LR above 1."
        "</td></tr>"
        f"<tr><td>At a bound</td><td class='n'>{_e(round(task['bounded_share'] * 100, 1))}%</td><td>LRs held at the "
        f"lower ({_e(task['model']['lower'])}) or upper ({_e(task['model']['upper'])}) log10 bound.</td></tr>"
        "</table></div>")
    parts.append("<h3>Tippett plot</h3><p class='muted'>Share of LRs at or above each value. Solid green: same-writer "
                 "pairs (should lie to the right). Dashed orange: pairs for Hd (should lie to the left).</p>"
                 + tippett_svg(task["tippett"]["same"], task["tippett"]["different"]))
    return "".join(parts)


def _marks_html(record: dict) -> str:
    verdict = "All pass marks passed." if record["passed"] else "Not every pass mark passed."
    rows = "".join(
        f"<tr><td>{_e(r['text'])}</td><td class='n'>{_e(r['limit'])}</td>"
        f"<td class='n'>{_e(r['value'] if r['value'] is not None else r.get('note'))}</td>"
        f"<td>{'pass' if r['pass'] else '<strong>fail</strong>'}</td></tr>" for r in record["results"])
    return ("<h2>Pass marks</h2><p class='muted'>Pass marks SHA-256 <span class='mono'>"
            f"{_e(record['criteria_sha256'])}</span>. A release also checks that these marks were time stamped "
            f"before this dossier.</p><p><strong>{_e(verdict)}</strong></p><div class='scroll'><table><tr>"
            f"<th>Mark</th><th>Limit</th><th>Value</th><th>Result</th></tr>{rows}</table></div>")


def dossier_html(d: dict) -> str:
    parts = []
    add = parts.append
    add(f"<h1>Validation dossier</h1><p class='muted'>{_e(d['tool']['name'])} {_e(d['tool']['version'])} &middot; "
        f"purpose: {_e(d['purpose'])} &middot; made {_e(d['generated_claimed'])} (clock of this computer)</p>")
    flags = [ds["synthetic"] for ds in d["datasets"]]
    if flags and all(flags):
        add("<div class='banner'><strong>Synthetic data only.</strong> These numbers show how the method behaves on "
            "generated signatures. They are not error rates on real casework, and they must not be quoted as such.</div>")
    elif any(flags):
        add("<div class='banner'><strong>This report mixes real and synthetic data.</strong> The pooled numbers are "
            "not error rates on real casework. Run the real datasets alone to report real error rates.</div>")
    add(f"<p>Results hash (SHA-256): <span class='mono'>{_e(d['results_sha256'])}</span>. The same data and "
        "settings give the same hash.</p>")

    add("<h2>Data</h2><div class='scroll'><table><tr><th>Dataset</th><th>Licence</th><th>Items used</th>"
        "<th>Left out</th><th>Writers</th><th>Manifest SHA-256</th></tr>")
    for ds in d["datasets"]:
        left = ", ".join(f"{k}: {v}" for k, v in ds["items_excluded"].items()) or "none"
        add(f"<tr><td>{_e(ds['title'])}{' (synthetic)' if ds['synthetic'] else ''}</td>"
            f"<td>{_e(ds['license']['class'])}: {_e(ds['license']['name'])}</td><td class='n'>{_e(ds['items_used'])} of "
            f"{_e(ds['items_total'])}</td><td>{_e(left)}</td><td class='n'>{_e(ds['writers'])}</td>"
            f"<td class='mono'>{_e(ds['manifest_sha256'])}</td></tr>")
    add("</table></div>")

    tasks = d["tasks"]                  # a run can choose its tasks (validate --tasks)
    if "copy-check" in tasks:
        add(_copy_html(tasks["copy-check"]))
    if "writer-score" in d["tasks"]:     # dossiers made before Stage 4 have no writer score
        add(_writer_html(d["tasks"]["writer-score"]))
    if "lr" in d["tasks"]:
        add(_lr_html(d["tasks"]["lr"]))
    if d.get("pass_marks"):
        add(_marks_html(d["pass_marks"]))

    if "blur-screen" in tasks:
        add(_blur_html(tasks["blur-screen"]))
    if "jpeg-estimate" in tasks:
        add(_jpeg_html(tasks["jpeg-estimate"]))
    skipped = [t for t in TASKS if t not in tasks]
    if skipped:
        add(f"<p class='muted'>Not run in this dossier: {_e(', '.join(skipped))}.</p>")

    add("<h2>What this does not show</h2><ul>" + "".join(f"<li>{_e(x)}</li>" for x in d["limits"]) + "</ul>")
    env = d["environment"]
    packages = ", ".join(f"{k} {v}" for k, v in sorted(env["packages"].items()))
    add(f"<h2>Method and settings</h2><p>Python {_e(env['python'])} on {_e(env['platform'])}; {_e(packages)}.</p>"
        f"<p>Settings SHA-256: <span class='mono'>{_e(env['config_sha256'])}</span>. Every setting is in "
        "dossier.json.</p>")
    return ("<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
            "content='width=device-width, initial-scale=1'><title>Validation dossier</title>"
            f"<style>{_CSS}</style></head><body><main>{''.join(parts)}</main></body></html>\n")


def write_dossier(dossier: dict, out_dir) -> Path:
    out = Path(out_dir)
    if (out / "dossier.json").exists():
        raise DatasetError(f"a dossier exists already in {out}; choose a new folder")
    out.mkdir(parents=True, exist_ok=True)
    (out / "dossier.json").write_text(json.dumps(dossier, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                                      encoding="utf-8")
    path = out / "dossier.html"
    path.write_text(dossier_html(dossier), encoding="utf-8")
    return path
