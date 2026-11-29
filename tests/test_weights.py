"""Learned weights for the measure groups of the writer score (training, step 3).

The data here is synthetic. It proves the logic. Weights learned on synthetic data are always a demo, and
nothing here says how well learned weights work on real signatures.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from test_release import EASY, T1, T2, _as_real, _stamp

from forensic_hand import calibrate as cal
from forensic_hand import prereg, release, synth, work, writer
from forensic_hand import weights as wt
from forensic_hand.cli import main
from forensic_hand.config import DEFAULTS
from forensic_hand.datasets import DatasetError
from forensic_hand.validation import run_validation, write_dossier

CFG = {**DEFAULTS, "score_min_known": 3}
NAMES = list(writer.GROUPS)


@pytest.fixture(autouse=True)
def _signatures_pass(monkeypatch):
    monkeypatch.setattr(release, "_check_signature", lambda *a, **k: ("ok", "test token"))
    monkeypatch.setattr(prereg, "_check_signature", lambda *a, **k: ("ok", "test token"))


def _record(x: float) -> dict:
    groups = {name: ([0.5 + x, 0.5 - x] if kind == "histogram" else x) for name, (kind, _) in writer.GROUPS.items()}
    return {"version": writer.FEATURE_VERSION, "groups": groups}


KNOWNS = [_record(v) for v in (0.0, 0.01, 0.02, 0.03)]
QUESTIONED = _record(0.2)


def _only(name: str) -> dict:
    return {n: (1.0 if n == name else 0.0) for n in NAMES}


# ---------------------------------------------------------------- the weighted score

def test_without_weights_the_score_is_as_before():
    result = writer.compare(QUESTIONED, KNOWNS, 3)
    logs = [result["groups"][n]["log_ratio"] for n in NAMES]
    assert result["score"] == pytest.approx(-sum(logs) / len(logs), abs=1e-4)
    assert all("weight" not in g for g in result["groups"].values()) and "weights" not in result


def test_equal_weights_give_the_plain_score():
    equal = {n: 1 / len(NAMES) for n in NAMES}
    assert writer.compare(QUESTIONED, KNOWNS, 3, weights=equal)["score"] == pytest.approx(
        writer.compare(QUESTIONED, KNOWNS, 3)["score"], abs=1e-6)


def test_all_the_weight_on_one_group_gives_that_group_alone():
    result = writer.compare(QUESTIONED, KNOWNS, 3, weights=_only("slant"))
    assert result["score"] == pytest.approx(-result["groups"]["slant"]["log_ratio"], abs=1e-4)
    assert result["groups"]["slant"]["weight"] == 1.0 and result["groups"]["loops"]["weight"] == 0.0


@pytest.mark.parametrize("change", [
    lambda w: w.pop("slant"),
    lambda w: w.update(extra=0.0),
    lambda w: w.update(slant=-0.1, loops=w["loops"] + 0.1),
    lambda w: w.update(slant=float("nan")),
    lambda w: w.update(slant=w["slant"] - 0.05),
    lambda w: w.update(slant="0.1"),
])
def test_bad_weights_are_refused(change):
    weights = {n: 1 / len(NAMES) for n in NAMES}
    change(weights)
    with pytest.raises(writer.ScoreError, match="weights"):
        writer.compare(QUESTIONED, KNOWNS, 3, weights=weights)


# ---------------------------------------------------------------- the fit

def _ratios(seed=1, n=300, push=None):
    rng = np.random.default_rng(seed)
    same = rng.normal(0.0, 0.3, (n, len(NAMES)))
    diff = rng.normal(0.0, 0.3, (n, len(NAMES)))
    for name, shift in (push or {}).items():
        diff[:, NAMES.index(name)] += shift
    return same, diff


def test_the_fit_puts_the_weight_on_the_group_that_separates():
    same, diff = _ratios(push={"slant": 1.0})
    weights = wt.fit(same, diff)
    assert set(weights) == set(NAMES) and all(v >= 0 for v in weights.values())
    assert math.isclose(sum(weights.values()), 1.0, abs_tol=1e-6) and weights["slant"] > 0.5
    assert wt.fit(same, diff) == weights                                  # the same data gives the same weights


def test_a_group_that_points_the_wrong_way_gets_no_weight():
    # A forgery that is closer than the writer's own signatures on one measure must not raise the score.
    same, diff = _ratios(push={"slant": 1.0, "loops": -1.0})
    assert wt.fit(same, diff)["loops"] == 0.0


def test_data_where_no_group_separates_is_refused():
    same, _ = _ratios()
    with pytest.raises(wt.WeightsError, match="separate"):
        wt.fit(same, same.copy())


def test_the_fit_needs_one_value_for_each_group():
    same, diff = _ratios()
    with pytest.raises(wt.WeightsError, match="12"):
        wt.fit(same[:, :5], diff[:, :5])


# ---------------------------------------------------------------- the weights file

@pytest.fixture(scope="module")
def sets(tmp_path_factory):
    root = tmp_path_factory.mktemp("weights")
    for name, seed, prefix in (("train", 71, "a"), ("fit", 72, "b"), ("test", 73, "c")):
        synth.generate_dataset(root / name, writers=4, genuine=4, forgeries=2, seed=seed, strata=("clean",),
                               writer_prefix=prefix)
    return {name: root / name / "manifest.json" for name in ("train", "fit", "test")}


@pytest.fixture(scope="module")
def body(sets):
    return wt.train([sets["train"]], "skilled-forgery", config=CFG)


def test_weights_on_synthetic_data_are_a_demo_and_record_what_they_learned_from(body):
    assert body["kind"] == "forensic-hand writer weights" and body["format"] == 1 and body["status"] == "demo"
    assert body["propositions"] == "skilled-forgery" and body["feature_version"] == writer.FEATURE_VERSION
    assert set(body["weights"]) == set(NAMES) and math.isclose(sum(body["weights"].values()), 1.0, abs_tol=1e-6)
    assert body["data"]["writers"] == ["a001", "a002", "a003", "a004"]
    assert body["data"]["pairs"]["same"] > 0 and body["data"]["pairs"]["different"] > 0
    assert 0 <= body["fit"]["auc_equal"] <= 1 and 0 <= body["fit"]["auc_learned"] <= 1
    assert "training data itself" in body["fit"]["note"]
    wt.check(body)


def test_the_same_data_gives_the_same_weights_file(sets, body):
    again = wt.train([sets["train"]], "skilled-forgery", config=CFG)
    assert again["weights"] == body["weights"] and again["results_sha256"] == body["results_sha256"]


def test_research_only_data_cannot_train(tmp_path):
    synth.generate_dataset(tmp_path, writers=2, genuine=4, forgeries=1, seed=74, strata=("clean",))
    path = tmp_path / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["license"]["class"] = "research-only"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(DatasetError, match="train"):
        wt.train([path], "skilled-forgery", config=CFG)


def test_a_weights_file_is_never_replaced_and_a_changed_one_is_refused(tmp_path, body):
    path = tmp_path / "w.json"
    wt.save_weights(body, path)
    assert wt.load_weights(path)["results_sha256"] == body["results_sha256"]
    with pytest.raises(wt.WeightsError, match="exists"):
        wt.save_weights(body, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    # CodeRabbit review 22: a swap of two equal weights changes nothing; move weight from the largest instead.
    largest = max(data["weights"], key=data["weights"].get)
    smallest = min(data["weights"], key=data["weights"].get)
    data["weights"][largest] -= 0.01
    data["weights"][smallest] += 0.01
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(wt.WeightsError, match="changed"):
        wt.load_weights(path)


def _one_clear_signature(folder, seed, writers=4, last="w004"):
    """A synthetic set in which the last writer keeps one clear signature: too few to be a known writer, but in
    other-writer pairs that signature is still the questioned one against the writer before."""
    from PIL import Image

    from forensic_hand.datasets import new_manifest, save_manifest

    synth.generate_dataset(folder, writers=writers, genuine=4, forgeries=1, seed=seed, strata=("clean",))
    path = folder / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    blank = Image.new("L", (200, 100), 255)
    for n in (2, 3, 4):                                       # the last writer keeps <last>-g1
        blank.save(folder / f"images/{last}-g{n}.png")
    items = [{k: v for k, v in i.items() if k not in ("sha256", "size")} for i in data["items"]]
    save_manifest(new_manifest(data["title"], "own", data["license"]["name"], items, folder, synthetic=True), path)
    return path


def test_a_writer_whose_signature_was_only_a_questioned_one_is_recorded(tmp_path):
    # CodeRabbit review 22: in other-writer pairs the questioned signature is of another writer. A writer with
    # too few clear signatures to be a known writer can still give such a questioned signature, and a later test
    # on that writer must then be reported as a test on a writer who trained the weights.
    body = wt.train([_one_clear_signature(tmp_path, 76)], "other-writer", config=CFG)
    assert "w004" in body["data"]["writers"] and "w004" in wt.setting(body)["writers"]


def test_too_few_known_writers_are_counted_as_known_writers(tmp_path):
    # CodeRabbit review 23: the refusal counts the known writers, not the writers of questioned signatures too.
    with pytest.raises(wt.WeightsError, match="from 1 known writer"):
        wt.train([_one_clear_signature(tmp_path, 77, writers=2, last="w002")], "other-writer", config=CFG)


# ---------------------------------------------------------------- weights in a calibration and a test

def test_a_calibration_records_its_weights_and_refuses_a_score_without_them(sets, body):
    cfg = {**CFG, "writer_weights": wt.setting(body)}
    calibration = cal.calibrate([sets["fit"]], "skilled-forgery", config=cfg)
    used = calibration["score_settings"]["writer_weights"]
    assert used["results_sha256"] == body["results_sha256"] and used["weights"] == body["weights"]
    cal.apply(calibration, 0.0, cfg)
    with pytest.raises(cal.CalibrationError, match="score settings"):
        cal.apply(calibration, 0.0, CFG)
    plain = cal.calibrate([sets["fit"]], "skilled-forgery", config=CFG)
    with pytest.raises(cal.CalibrationError, match="score settings"):
        cal.check_settings(plain, cfg)


def test_demo_weights_make_a_demo_calibration_even_on_real_data(tmp_path, sets, body):
    synth.generate_dataset(tmp_path, writers=4, genuine=4, forgeries=2, seed=75, strata=("clean",))
    calibration = cal.calibrate([_as_real(tmp_path / "manifest.json")], "skilled-forgery",
                                config={**CFG, "writer_weights": wt.setting(body)})
    assert calibration["status"] == "demo"


def test_a_test_writer_who_gave_only_a_questioned_signature_is_reported(tmp_path, sets):
    # CodeRabbit review 23: in an other-writer test, the writer of a questioned signature takes part too.
    learned = {"weights": {n: 1 / len(NAMES) for n in NAMES}, "results_sha256": "0" * 64, "status": "demo",
               "writers": ["w004"]}
    cfg = {**CFG, "writer_weights": learned}
    calibration = cal.calibrate([sets["fit"]], "other-writer", config=cfg)
    test = _one_clear_signature(tmp_path, 78)
    lr = run_validation([test], config=cfg, calibration=calibration, tasks=["writer-score"])["tasks"]["lr"]
    assert lr["weights_writers_overlap"] == ["w004"]


def test_the_test_reports_writers_who_also_trained_the_weights(sets, body):
    cfg = {**CFG, "writer_weights": wt.setting(body)}
    calibration = cal.calibrate([sets["fit"]], "skilled-forgery", config=cfg)
    fair = run_validation([sets["test"]], config=cfg, calibration=calibration, tasks=["writer-score"])["tasks"]
    assert fair["lr"]["weights_writers_overlap"] == []
    assert fair["writer-score"]["weights"]["results_sha256"] == body["results_sha256"]
    unfair = run_validation([sets["train"]], config=cfg, calibration=calibration, tasks=["writer-score"])["tasks"]
    assert unfair["lr"]["weights_writers_overlap"] == ["a001", "a002", "a003", "a004"]


# ---------------------------------------------------------------- weights in a release and in a case

def _release(root, real_sets, test_manifest, weights_body):
    """A release (fake stamps) of a calibration that uses learned weights."""
    cfg = {**CFG, "writer_weights": wt.setting(weights_body)}
    calibration = cal.calibrate([real_sets["fit"]], "skilled-forgery", config=cfg)
    cal.save_calibration(calibration, root / "cal.json")
    prereg.save_criteria(prereg.write_criteria(calibration, [test_manifest], EASY), root / "criteria.json")
    _stamp(root / "criteria.json", T1)
    dossier = run_validation([test_manifest], purpose="publish", config=cfg, blur_samples=1, jpeg_samples=1,
                             calibration=calibration, criteria=prereg.load_criteria(root / "criteria.json"))
    write_dossier(dossier, root / "run")
    _stamp(root / "run" / "dossier.json", T2)
    return release.make_release(root / "cal.json", root / "criteria.json", root / "run" / "dossier.json")


@pytest.fixture(scope="module")
def real_sets(tmp_path_factory):
    """Synthetic sets marked as real (test only), so that a release can be made."""
    root = tmp_path_factory.mktemp("real")
    for name, seed, prefix in (("train", 81, "r"), ("fit", 82, "s"), ("test", 83, "t")):
        synth.generate_dataset(root / name, writers=4, genuine=4, forgeries=2, seed=seed, strata=("clean",),
                               writer_prefix=prefix)
    return {name: _as_real(root / name / "manifest.json") for name in ("train", "fit", "test")}


@pytest.fixture(scope="module")
def real_body(real_sets):
    return wt.train([real_sets["train"]], "skilled-forgery", config=CFG)


def test_a_release_refuses_a_test_on_writers_who_trained_the_weights(tmp_path, real_sets, real_body):
    with pytest.raises(release.ReleaseError, match="train the weights"):
        _release(tmp_path, real_sets, real_sets["train"], real_body)


def test_a_case_scores_with_the_weights_of_its_release(tmp_path, real_sets, real_body):
    from test_score import _case

    bundle = _release(tmp_path, real_sets, real_sets["test"], real_body)
    release.save_release(bundle, tmp_path / "release.json")
    case = _case(tmp_path)
    rel = work.add_release(case, (tmp_path / "release.json").read_bytes())
    result = work.run_score(case, "C1", ["C2", "C3", "C4"], rel["release_id"])
    feats = result["features"]
    expected = writer.compare(feats["C1"], [feats[c] for c in ("C2", "C3", "C4")], 3, weights=real_body["weights"])
    assert result["score"] == expected["score"]
    assert result["score_settings"]["writer_weights"]["results_sha256"] == real_body["results_sha256"]
    assert result["groups"]["slant"]["weight"] == real_body["weights"]["slant"]


# ---------------------------------------------------------------- the commands

def test_the_weights_calibrate_and_validate_commands(tmp_path, capsys, sets):
    w, c = tmp_path / "w.json", tmp_path / "c.json"
    assert main(["weights", str(sets["train"]), "--propositions", "skilled-forgery", "--out", str(w),
                 "--min-known", "3"]) == 0
    out = capsys.readouterr().out
    assert "Weights:" in out and "slant" in out and "demo" in out and w.is_file()
    assert main(["calibrate", str(sets["fit"]), "--propositions", "skilled-forgery", "--out", str(c),
                 "--min-known", "3", "--weights", str(w)]) == 0
    capsys.readouterr()
    args = ["validate", str(sets["test"]), "--calibration", str(c), "--tasks", "writer-score", "--min-known", "3"]
    assert main([*args, "--out", str(tmp_path / "run1"), "--weights", str(w)]) == 0
    assert "LR (demo calibration)" in capsys.readouterr().out
    assert main([*args, "--out", str(tmp_path / "run2")]) == 2                # the calibration needs its weights
    assert "score settings" in capsys.readouterr().err
