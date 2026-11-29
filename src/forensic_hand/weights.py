"""Learned weights for the measure groups of the writer score (training, step 3).

The plain score gives each measure group the same weight: minus the mean of ln(ratio). Training finds one
weight for each group from labelled pairs, so that the groups that tell the known writer from the other
proposition count more. The score stays explainable: each group shows its ln(ratio) and its weight, the
weights are 0 or more, and they add up to 1.

Method
1. Pairs: the same pairs as the calibration (validation.score_comparisons): genuine signatures against
   other genuine signatures of the writer, and the pairs for Hd (skilled forgeries, or other writers).
2. For each pair: the ln(ratio) of each group (writer.compare, with no weights).
3. Fit: P(same writer) = 1 / (1 + exp(-(v . x + c))), with x = minus the ln(ratio) of each group, by
   logistic regression with each class weighted to half (as in the calibration) and a small penalty
   (RIDGE) on v. Each v must be 0 or more: a group may only add support for the known writer when the
   questioned signature is close to the knowns on that measure. The steps are accelerated projected
   gradient steps (FISTA) from v = 0, so the same data always gives the same weights.
4. Weights = v / sum(v), rounded to 6 decimals. Their scale does not matter: the calibration that comes
   after fits the LR to the score.

Train on writers who are not in the fit group or the test group (dataset split --train-share). A test
on writers who trained the weights is reported, and a release refuses it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import TOOL_NAME, __version__, metrics, writer
from . import calibrate as cal
from .config import DEFAULTS
from .ledger import utc_now

FORMAT = 1
KIND = "forensic-hand writer weights"
RIDGE = 1e-3
MAX_STEPS = 20000
STEP_TOLERANCE = 1e-12
MIN_TOTAL = 1e-6          # below this, no group adds support: the fit found nothing to weight
METHOD = ("weights = v / sum(v), where P(same writer) = 1 / (1 + exp(-(v . x + c))) is fitted by class-weighted "
          "logistic regression with ridge on v and v >= 0; x = minus ln(ratio) of each measure group; "
          "score = minus the weighted sum of ln(ratio)")


class WeightsError(Exception):
    """The weights cannot be learned or used. The message is plain language."""


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def fit(same_ratios, diff_ratios, ridge: float = RIDGE) -> dict[str, float]:
    """One weight for each group, from the ln(ratio) of each group in same-writer pairs and in Hd pairs."""
    names = list(writer.GROUPS)
    s = np.asarray(same_ratios, dtype=np.float64)
    d = np.asarray(diff_ratios, dtype=np.float64)
    if s.ndim != 2 or d.ndim != 2 or s.shape[1] != len(names) or d.shape[1] != len(names):
        raise WeightsError(f"the fit needs one ln(ratio) for each of the {len(names)} groups in each pair")
    if not s.shape[0] or not d.shape[0]:
        raise WeightsError("the fit needs same-writer pairs and pairs for Hd")
    if not (np.isfinite(s).all() and np.isfinite(d).all()):
        raise WeightsError("the fit needs finite values")
    x = -np.concatenate([s, d])
    a = np.hstack([x, np.ones((x.shape[0], 1))])
    y = np.concatenate([np.ones(s.shape[0]), np.zeros(d.shape[0])])
    w = np.concatenate([np.full(s.shape[0], 0.5 / s.shape[0]), np.full(d.shape[0], 0.5 / d.shape[0])])
    penalty = np.full(a.shape[1], float(ridge))
    penalty[-1] = 0.0                                   # no penalty on the constant
    lipschitz = 0.25 * float(np.linalg.eigvalsh((a * w[:, None]).T @ a).max()) + float(ridge)
    step = 1.0 / lipschitz

    def gradient(theta: np.ndarray) -> np.ndarray:
        return a.T @ (w * (_sigmoid(a @ theta) - y)) + penalty * theta

    theta = np.zeros(a.shape[1])
    previous = theta.copy()
    t = 1.0
    for _ in range(MAX_STEPS):
        t_next = (1.0 + math.sqrt(1.0 + 4.0 * t * t)) / 2.0
        point = theta + ((t - 1.0) / t_next) * (theta - previous)
        new = point - step * gradient(point)
        new[:-1] = np.maximum(new[:-1], 0.0)            # v >= 0
        previous, theta, t = theta, new, t_next
        if float(np.abs(theta - previous).max()) < STEP_TOLERANCE:
            break
    v = theta[:-1]
    total = float(v.sum())
    if not total > MIN_TOTAL:
        raise WeightsError("no measure group separates the two kinds of pairs in this data: a closer questioned "
                           "signature must mean more support for the known writer")
    shares = v / total
    rounded = [round(float(value), 6) for value in shares]
    largest = int(np.argmax(shares))
    # The rounding rest goes to the largest weight, so that the weights as written add up to 1.
    rounded[largest] = round(1.0 - sum(r for i, r in enumerate(rounded) if i != largest), 6)
    return dict(zip(names, rounded, strict=True))


def _ratios(result: dict) -> list[float]:
    return [result["groups"][name]["log_ratio"] for name in writer.GROUPS]


def train(manifest_paths, propositions: str, config: dict | None = None, strata=None) -> dict:
    """Learn the weights on labelled data whose licence and consent allow the use "train"."""
    from .validation import score_comparisons

    cfg = {k: v for k, v in dict(config or DEFAULTS).items() if k != "writer_weights"}
    if propositions not in cal.PROPOSITIONS:
        raise WeightsError(f"the propositions must be one of: {', '.join(cal.PROPOSITIONS)}")
    try:
        sets, described, excluded = cal._load_sets(manifest_paths, "train")
    except cal.CalibrationError as exc:
        raise WeightsError(str(exc)) from exc
    comparisons = score_comparisons(sets, cfg, pick=_ratios)
    chosen = sorted(comparisons) if strata is None else sorted(s for s in comparisons if s in set(strata))
    same = [c for s in chosen for c in comparisons[s]["positives"] if c[0] is not None]
    diff = [c for s in chosen for c in comparisons[s][propositions] if c[0] is not None]
    known_writers = {c[1] for c in same} | {c[1] for c in diff}
    # Every writer whose own signature took part: the known writers, and the writers of the questioned
    # signatures (in other-writer pairs these are other people). A later test on any of them is not fair.
    # (CodeRabbit review 22.)
    item_writer = {f"{mi}:{i['item_id']}": i["writer_id"] for mi, (_, items) in enumerate(sets) for i in items}
    writers = sorted(known_writers | {item_writer[c[2]] for c in same + diff})
    if len(same) < cal.MIN_PAIRS or len(diff) < cal.MIN_PAIRS or len(known_writers) < cal.MIN_WRITERS:
        left = "; ".join(f"{k}: {v}" for k, v in sorted(excluded.items())) or "none"
        raise WeightsError(
            f"too few comparisons to train: {len(same)} same-writer and {len(diff)} {propositions} pairs from "
            f"{len(known_writers)} known writer(s); at least {cal.MIN_PAIRS} of each and {cal.MIN_WRITERS} known "
            "writers are needed "
            f"(items left out: {left})")
    same_x = np.array([c[0] for c in same], dtype=np.float64)
    diff_x = np.array([c[0] for c in diff], dtype=np.float64)
    weights = fit(same_x, diff_x)
    vector = np.array([weights[name] for name in writer.GROUPS])
    body = {
        "kind": KIND, "format": FORMAT,
        "status": "demo" if any(d["synthetic"] for d in described) else "candidate",
        "tool": {"name": TOOL_NAME, "version": __version__},
        "propositions": propositions,
        "feature_version": writer.FEATURE_VERSION,
        "score_settings": cal.score_settings(cfg),
        "weights": weights,
        "method": METHOD, "ridge": RIDGE,
        "conditions": {"strata": chosen, "known_count": int(cfg["score_min_known"])},
        "data": {"datasets": described, "writers": writers, "pairs": {"same": len(same), "different": len(diff)}},
        "fit": {"note": "measured on the training data itself; only a test on other writers says how well the "
                        "weights work",
                "auc_equal": round(float(metrics.auc(-same_x.mean(axis=1), -diff_x.mean(axis=1))), 6),
                "auc_learned": round(float(metrics.auc(-same_x @ vector, -diff_x @ vector)), 6)},
        "created_claimed": utc_now(),
    }
    body["results_sha256"] = cal._hash(body)
    return body


def check(body) -> None:
    """The weights file must be complete, unchanged since it was made, and of this feature version."""
    if not isinstance(body, dict) or body.get("kind") != KIND or body.get("format") != FORMAT:
        raise WeightsError("this is not a forensic-hand weights file (format 1)")
    try:
        if cal._hash(body) != body["results_sha256"]:
            raise WeightsError("the weights file was changed after it was made (its hash does not match)")
        writer.check_weights(body["weights"])
        if body["feature_version"] != writer.FEATURE_VERSION:
            raise WeightsError(f"the weights were learned on feature version {body['feature_version']}; this tool "
                               f"uses version {writer.FEATURE_VERSION}: train them again")
        if not isinstance(body["data"]["writers"], list) or body["status"] not in ("demo", "candidate"):
            raise WeightsError("the weights file is not complete")
    except writer.ScoreError as exc:
        raise WeightsError(str(exc)) from exc
    except (KeyError, TypeError) as exc:
        raise WeightsError(f"the weights file is not complete: {exc}") from exc


def setting(body: dict) -> dict:
    """What the score settings record about the weights: the weights, their file hash, status and writers."""
    check(body)
    return {"weights": dict(body["weights"]), "results_sha256": body["results_sha256"], "status": body["status"],
            "writers": list(body["data"]["writers"])}


def save_weights(body: dict, path) -> None:
    data = (json.dumps(body, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("ascii")
    cal.write_new(path, data, WeightsError)


def load_weights(path) -> dict:
    try:
        body = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise WeightsError(f"the weights file cannot be read: {exc}") from exc
    check(body)
    return body
