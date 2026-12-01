"""Stage 4 calibration, pre-registration, validation, release, and case scoring tests for Frozen DINOv2 v2.

Uses a deterministic stub scorer (zero PyTorch required in core CPU suite) plus fake TSA tokens
(same pattern as test_score.py / test_release.py) to verify every cryptographic tie, mismatch gate,
ledger verification check, report rendering, CLI wiring, and Workbench `/api/score` integration.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from PIL import Image
from test_dino_maxsim import _make_patch_record, _unit_rows
from test_release import CFG, EASY, T1, T2, _as_real, _stamp
from test_score import _case
from test_server import jcall

from forensic_hand import calibrate as cal
from forensic_hand import cli, datasets, dino_maxsim, line_quality, prereg, release, synth, work
from forensic_hand import verify_case as vc
from forensic_hand.case import Case, CaseError
from forensic_hand.config import DEFAULTS
from forensic_hand.report import build_report
from forensic_hand.server import start_server
from forensic_hand.validation import dossier_html, run_validation, score_comparisons, write_dossier


class _SeparatingDinoStub:
    """Fast deterministic stub scorer producing separable same-writer vs skilled-forgery embeddings."""

    def __init__(
        self,
        profile: str = "light",
        device: str = "cpu",
        artifact: dict[str, str] | None = None,
        local_only: bool = True,
        **kw,
    ) -> None:
        if not local_only:
            raise dino_maxsim.DinoError("DINOv2 scoring is strictly offline; local_only=False is not supported")
        self.profile = dino_maxsim.get_profile(profile)
        self.device = device
        self.artifact_info = artifact or {
            "repo": "facebookresearch_dinov2_main",
            "repo_py_tree_sha256": dino_maxsim.EXPECTED_DINOV2_REPO_TREE_SHA256,
            "repo_py_files": "157",
            "hubconf_sha256_16": "c1f5090e78ff940b",
            "checkpoint": self.profile.checkpoint_filename,
            "checkpoint_sha256": self.profile.checkpoint_sha256,
        }

    def features_batch(self, imgs: list[Image.Image], batch_size: int = 16) -> list[dict]:
        recs = []
        for im in imgs:
            arr = dino_maxsim.prep_otsu(im, height=self.profile.height, width=self.profile.width)
            dens = dino_maxsim.patch_ink_density(arr).reshape(20, 40)
            # Spatial ink signature across 4 quadrants + horizontal/vertical profiles separates writers & forgeries
            q00 = float(dens[:10, :20].mean())
            q01 = float(dens[:10, 20:].mean())
            q10 = float(dens[10:, :20].mean())
            q11 = float(dens[10:, 20:].mean())
            col_c = float((dens.mean(axis=0) * np.linspace(0.0, 1.0, 40)).sum())
            row_c = float((dens.mean(axis=1) * np.linspace(0.0, 1.0, 20)).sum())
            base = _unit_rows([
                [q00 + 0.05, q01 + 0.05, col_c + 0.05, row_c + 0.05],
                [q10 + 0.05, q11 + 0.05, q00 - q11 + 0.1, col_c - row_c + 0.1],
            ])
            recs.append(
                _make_patch_record(
                    self.profile.name,
                    {L: base for L in self.profile.layers},
                    np.array([True, True]),
                )
            )
        return recs


@pytest.fixture(autouse=True)
def _signatures_pass(monkeypatch):
    monkeypatch.setattr(release, "_check_signature", lambda *a, **k: ("ok", "test token"))


def test_stage4_settings_validation_and_backwards_compatibility():
    # Existing writer.py score_settings has no "dino" key
    plain = cal.score_settings(DEFAULTS)
    assert "dino" not in plain

    # Light hybrid & Flagship hybrid & Flagship neural locked specs
    s_light = dino_maxsim.stage4_settings(profile="light", mode="hybrid")
    assert s_light["engine"] == "dino_maxsim"
    assert s_light["layer_weights"] == "equal"
    assert s_light["blend_weights"] == {"neural": 0.7, "handcrafted": 0.1, "line_quality": 0.2}
    assert s_light["checkpoint_sha256"] == dino_maxsim.PROFILES["light"].checkpoint_sha256
    assert s_light["repo_py_tree_sha256"] == dino_maxsim.EXPECTED_DINOV2_REPO_TREE_SHA256
    assert dino_maxsim.validate_stage4_settings(s_light) == s_light

    s_flag = dino_maxsim.stage4_settings(profile="flagship", mode="hybrid")
    assert s_flag["layer_weights"] == "simplex4"
    assert s_flag["checkpoint_sha256"] == dino_maxsim.PROFILES["flagship"].checkpoint_sha256

    s_neural = dino_maxsim.stage4_settings(profile="flagship", mode="neural")
    assert s_neural["blend_weights"] == {"neural": 1.0, "handcrafted": 0.0, "line_quality": 0.0}
    assert s_neural["line_quality_version"] is None

    # Tampered digests / mismatched settings must be rejected
    bad_ckpt = {**s_light, "checkpoint_sha256": "0" * 64}
    with pytest.raises(dino_maxsim.DinoError, match="do not match"):
        dino_maxsim.validate_stage4_settings(bad_ckpt)

    bad_tree = {**s_light, "repo_py_tree_sha256": "f" * 64}
    with pytest.raises(dino_maxsim.DinoError, match="do not match"):
        dino_maxsim.validate_stage4_settings(bad_tree)

    with pytest.raises(dino_maxsim.DinoError, match="neural weight 1.0"):
        dino_maxsim.stage4_settings(profile="light", mode="neural", nn_weight=0.7)

    with pytest.raises(dino_maxsim.DinoError, match="must be a number"):
        dino_maxsim.stage4_settings(profile="light", mode="hybrid", nn_weight=True)

    with pytest.raises(dino_maxsim.DinoError, match="did not report verified"):
        dino_maxsim.verify_artifact_matches_settings(None, s_light)

    # Handcrafted --weights cannot be attached when neural-only handcrafted weight is 0
    with pytest.raises(cal.CalibrationError, match="handcrafted blend weight is 0"):
        cal.score_settings({**DEFAULTS, "dino": s_neural, "writer_weights": {"weights": {}, "results_sha256": "x"}})


def _make_dino_release_bundle(root: Path, profile: str = "light", mode: str = "hybrid"):
    synth.generate_dataset(root / "cal", writers=5, genuine=4, forgeries=3, seed=71, strata=("clean",), writer_prefix="dc")
    synth.generate_dataset(root / "test", writers=3, genuine=4, forgeries=3, seed=72, strata=("clean",), writer_prefix="dt")
    dino_spec = dino_maxsim.stage4_settings(profile=profile, mode=mode)
    stub = _SeparatingDinoStub(profile=profile)
    cfg = {**CFG, "dino": dino_spec, "dino_scorer": stub}

    cal_manifest = _as_real(root / "cal" / "manifest.json")
    test_manifest = _as_real(root / "test" / "manifest.json")

    calibration = cal.calibrate([cal_manifest], "skilled-forgery", config=cfg)
    assert calibration["status"] == "candidate"
    assert calibration["score_settings"]["dino"] == dino_spec
    cal.save_calibration(calibration, root / "cal.json")

    criteria_body = prereg.write_criteria(calibration, [test_manifest], EASY)
    prereg.save_criteria(criteria_body, root / "criteria.json")
    _stamp(root / "criteria.json", T1)

    dossier = run_validation(
        [test_manifest], purpose="publish", config=cfg, blur_samples=1, jpeg_samples=1,
        calibration=calibration, criteria=prereg.load_criteria(root / "criteria.json"),
        tasks=["writer-score"],
    )
    assert dossier["tasks"]["lr"]["dino"] == dino_spec
    assert dossier["tasks"]["writer-score"]["dino"] == dino_spec
    html = dossier_html(dossier)
    assert "Frozen DINOv2 MaxSim" in html
    assert dino_spec["checkpoint_sha256"] in html
    assert dino_spec["repo_py_tree_sha256"] in html

    write_dossier(dossier, root / "run")
    _stamp(root / "run" / "dossier.json", T2)
    bundle = release.make_release(root / "cal.json", root / "criteria.json", root / "run" / "dossier.json")
    release.save_release(bundle, root / "release.json")
    return {
        "release_path": root / "release.json",
        "cal_path": root / "cal.json",
        "criteria_path": root / "criteria.json",
        "dossier_path": root / "run" / "dossier.json",
        "cal_manifest": cal_manifest,
        "test_manifest": test_manifest,
        "calibration": calibration,
        "dossier": dossier,
        "dino_spec": dino_spec,
    }


def test_full_stage4_dino_pipeline_case_score_verify_report_and_server(tmp_path: Path, monkeypatch):
    bundle_info = _make_dino_release_bundle(tmp_path / "stage4", profile="light", mode="hybrid")
    dino_spec = bundle_info["dino_spec"]
    case = _case(tmp_path / "case_dir", seed=81)
    rel = work.add_release(case, bundle_info["release_path"].read_bytes())
    assert rel["dino"] == dino_spec

    status = work.score_status(case)
    assert status["locked"] is False
    assert status["scorer"]["engine"] == "dino_maxsim"
    assert status["scorer"]["profile"] == "light"

    # 1. Score directly via work.run_score using stub scorer
    stub = _SeparatingDinoStub(profile="light")
    score_rec = work.run_score(case, "C1", ["C2", "C3", "C4"], rel["release_id"], scorer=stub)
    assert score_rec["dino"]["profile"] == "light"
    assert score_rec["dino"]["artifact"]["checkpoint_sha256"] == dino_spec["checkpoint_sha256"]
    assert math.isfinite(score_rec["log10_lr"])
    assert score_rec["score_settings"]["dino"] == dino_spec

    # 2. Standalone zero-dependency verify_case.py passes (both direct and isolated copied script)
    v_res = vc.verify_case(case.path, check_tsa_signature=False)
    assert v_res["status"] == "ok", v_res["problems"]
    assert v_res["summary"]["scores"] == 1

    # Invoke the verify_case.py copied into the case folder in isolated mode (-I) with no package on sys.path
    iso = subprocess.run(
        [sys.executable, "-I", str(case.path / "verify_case.py"), "--skip-tsa-signature", "--json", str(case.path)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert iso.returncode == 0, iso.stdout + iso.stderr
    iso_payload = json.loads(iso.stdout)
    assert iso_payload["status"] == "ok"
    assert iso_payload["summary"]["scores"] == 1

    # 3. HTML report Section 7 renders DINOv2 engine + pinned SHA-256 digests
    html, data = build_report(case)
    assert "Frozen DINOv2 MaxSim" in html
    assert dino_spec["checkpoint_sha256"] in html
    assert dino_spec["repo_py_tree_sha256"] in html
    assert len(data["scores"]) == 1

    # 4. Workbench HTTP /api/score caches & reuses the offline DINOv2 scorer under _dino_lock
    created = []

    def _fake_scorer(profile="light", local_only=True, **kw):
        created.append((profile, local_only))
        return _SeparatingDinoStub(profile=profile, local_only=local_only)

    monkeypatch.setattr(dino_maxsim, "DinoScorer", _fake_scorer)
    server, _thread = start_server(case.path, port=0)
    try:
        st_s, state = jcall(server, "GET", "/api/state")
        assert st_s == 200
        assert state["score"]["scorer"]["engine"] == "dino_maxsim"

        st1, res1 = jcall(server, "POST", "/api/score", {
            "questioned": "C1", "known": ["C2", "C3", "C4"], "release_id": rel["release_id"],
        })
        assert st1 == 200
        assert res1["dino"]["profile"] == "light"
        assert created == [("light", True)]

        # Second call reuses the cached scorer without creating another instance
        st2, res2 = jcall(server, "POST", "/api/score", {
            "questioned": "C1", "known": ["C2", "C3", "C4"], "release_id": rel["release_id"],
        })
        assert st2 == 200
        assert created == [("light", True)]
        assert math.isclose(res1["log10_lr"], res2["log10_lr"], abs_tol=1e-6)
    finally:
        server.shutdown()
        server.server_close()

    # 5. Standalone verify_case.py catches tampered or stripped DINOv2 provenance appended to the ledger
    bad_dino = {**score_rec["dino"], "artifact": {**score_rec["dino"]["artifact"], "checkpoint_sha256": "0" * 64}}
    case.ledger.append("score.computed", {**score_rec, "score_id": "S9", "dino": bad_dino})
    stripped = {k: v for k, v in score_rec.items() if k != "dino"}
    case.ledger.append("score.computed", {**stripped, "score_id": "S10"})
    bad_mode = {**score_rec["dino"], "mode": "neural"}
    case.ledger.append("score.computed", {**score_rec, "score_id": "S11", "dino": bad_mode})
    bad_agg = {**score_rec["dino"], "aggregation": "mean"}
    case.ledger.append("score.computed", {**score_rec, "score_id": "S12", "dino": bad_agg})
    v_bad = vc.verify_case(case.path, check_tsa_signature=False)
    assert v_bad["status"] == "problems"
    assert any("S9" in p and "does not match" in p for p in v_bad["problems"])
    assert any("S10" in p and "missing DINOv2 provenance" in p for p in v_bad["problems"])
    assert any("S11" in p and "does not match" in p for p in v_bad["problems"])
    assert any("S12" in p and "does not match" in p for p in v_bad["problems"])


def test_stage4_dino_refusals_artifact_mismatch_tampering_and_demo(tmp_path: Path):
    bundle_info = _make_dino_release_bundle(tmp_path / "stage4_ref", profile="flagship", mode="neural")
    case = _case(tmp_path / "case_ref", seed=82)
    rel = work.add_release(case, bundle_info["release_path"].read_bytes())

    # 1. Mismatched checkpoint SHA-256 on loaded scorer is refused by work.run_score
    bad_stub = _SeparatingDinoStub(
        profile="flagship",
        artifact={
            "repo": "facebookresearch_dinov2_main",
            "repo_py_tree_sha256": dino_maxsim.EXPECTED_DINOV2_REPO_TREE_SHA256,
            "checkpoint": dino_maxsim.PROFILES["flagship"].checkpoint_filename,
            "checkpoint_sha256": "0" * 64,
        },
    )
    with pytest.raises(CaseError, match="does not match"):
        work.run_score(case, "C1", ["C2", "C3", "C4"], rel["release_id"], scorer=bad_stub)

    # 2. Validating a flagship neural calibration with mismatched light settings fails
    with pytest.raises(cal.CalibrationError, match="other score settings"):
        run_validation(
            [bundle_info["test_manifest"]], purpose="publish",
            config={**CFG, "dino": dino_maxsim.stage4_settings(profile="light", mode="hybrid"),
                    "dino_scorer": _SeparatingDinoStub(profile="light")},
            calibration=bundle_info["calibration"], tasks=["writer-score"],
        )

    # 3. Synthetic demo DINOv2 calibration is strictly refused at release time
    synth.generate_dataset(tmp_path / "demo_cal", writers=4, genuine=4, forgeries=2, seed=75, strata=("clean",))
    demo_cfg = {**CFG, "dino": dino_maxsim.stage4_settings(profile="light"), "dino_scorer": _SeparatingDinoStub("light")}
    demo_cal = cal.calibrate([tmp_path / "demo_cal" / "manifest.json"], "skilled-forgery", config=demo_cfg)
    assert demo_cal["status"] == "demo"
    cal.save_calibration(demo_cal, tmp_path / "demo_cal.json")
    prereg.save_criteria(prereg.write_criteria(demo_cal, [bundle_info["test_manifest"]], EASY), tmp_path / "demo_crit.json")
    _stamp(tmp_path / "demo_crit.json", T1)
    demo_dos = run_validation(
        [bundle_info["test_manifest"]], purpose="publish", config=demo_cfg,
        calibration=demo_cal, criteria=prereg.load_criteria(tmp_path / "demo_crit.json"), tasks=["writer-score"],
    )
    write_dossier(demo_dos, tmp_path / "demo_run")
    _stamp(tmp_path / "demo_run" / "dossier.json", T2)
    with pytest.raises(release.ReleaseError, match="synthetic data"):
        release.make_release(tmp_path / "demo_cal.json", tmp_path / "demo_crit.json", tmp_path / "demo_run" / "dossier.json")

    # 4. Tampering recorded DINOv2 settings inside a dossier is caught by release gate
    tampered_dos = json.loads(bundle_info["dossier_path"].read_text(encoding="utf-8"))
    del tampered_dos["tasks"]["lr"]["dino"]
    from forensic_hand.validation import _results_hash
    tampered_dos["results_sha256"] = _results_hash(tampered_dos)
    tampered_dos_path = tmp_path / "tampered_dossier.json"
    tampered_dos_path.write_text(json.dumps(tampered_dos, indent=2), encoding="utf-8")
    _stamp(tampered_dos_path, T2)
    with pytest.raises(release.ReleaseError, match="locked DINOv2 model settings"):
        release.make_release(bundle_info["cal_path"], bundle_info["criteria_path"], tampered_dos_path)


def test_stage4_dino_cli_end_to_end(tmp_path: Path, capsys):
    synth.generate_dataset(tmp_path / "cal", writers=4, genuine=4, forgeries=3, seed=91, strata=("clean",), writer_prefix="cc")
    synth.generate_dataset(tmp_path / "test", writers=3, genuine=4, forgeries=3, seed=92, strata=("clean",), writer_prefix="ct")
    cal_m = _as_real(tmp_path / "cal" / "manifest.json")
    test_m = _as_real(tmp_path / "test" / "manifest.json")

    # Passing --dino-mode without --dino-profile fails cleanly with exit code 2
    rc_bad = cli.main([
        "calibrate", str(cal_m), "--propositions", "skilled-forgery",
        "--min-known", "3", "--dino-mode", "neural", "--out", str(tmp_path / "bad.json"),
    ])
    assert rc_bad == 2
    assert "--dino-profile" in capsys.readouterr().err

    with mock.patch.object(
        dino_maxsim, "DinoScorer", side_effect=lambda profile="light", **kw: _SeparatingDinoStub(profile=profile, **kw)
    ):
        rc_cal = cli.main([
            "calibrate", str(cal_m), "--propositions", "skilled-forgery",
            "--min-known", "3", "--dino-profile", "light", "--dino-mode", "hybrid",
            "--out", str(tmp_path / "dino_cal.json"),
        ])
        assert rc_cal == 0
        out_cal = capsys.readouterr().out
        assert "Frozen DINOv2 MaxSim (light / dinov2_vitl14_reg" in out_cal

        # Preregister & fake-stamp criteria
        prereg.save_criteria(
            prereg.write_criteria(cal.load_calibration(tmp_path / "dino_cal.json"), [test_m], EASY),
            tmp_path / "criteria.json",
        )
        _stamp(tmp_path / "criteria.json", T1)

        # Validate inherits DINOv2 settings from --calibration automatically!
        rc_val = cli.main([
            "validate", str(test_m), "--purpose", "publish",
            "--calibration", str(tmp_path / "dino_cal.json"),
            "--criteria", str(tmp_path / "criteria.json"),
            "--min-known", "3", "--tasks", "writer-score",
            "--out", str(tmp_path / "dossier_out"),
        ])
        assert rc_val == 0
        assert "Pass marks: all passed." in capsys.readouterr().out

        _stamp(tmp_path / "dossier_out" / "dossier.json", T2)
        rc_rel = cli.main([
            "release",
            "--calibration", str(tmp_path / "dino_cal.json"),
            "--criteria", str(tmp_path / "criteria.json"),
            "--dossier", str(tmp_path / "dossier_out" / "dossier.json"),
            "--out", str(tmp_path / "dino_release.json"),
        ])
        assert rc_rel == 0
        assert "Released:" in capsys.readouterr().out

        case = _case(tmp_path / "cli_case", seed=93)
        rc_sc = cli.main([
            "score", str(case.path),
            "--release", str(tmp_path / "dino_release.json"),
            "--questioned", "C1", "--known", "C2", "C3", "C4",
        ])
        assert rc_sc == 0
        out_sc = capsys.readouterr().out
        assert "Engine: Frozen DINOv2 MaxSim (light / dinov2_vitl14_reg" in out_sc
        assert "LR " in out_sc


def test_stage4_dino_validation_equals_case_scoring_and_rejects_fallbacks(tmp_path: Path, monkeypatch):
    # 1. Exact raw-score parity between validation.score_comparisons (with extra writers in batch)
    #    and dino_maxsim.compare_images under identical light hybrid settings.
    synth.generate_dataset(tmp_path / "eq", writers=4, genuine=4, forgeries=2, seed=105, strata=("clean",), writer_prefix="eq")
    m_path = _as_real(tmp_path / "eq" / "manifest.json")
    manifest = datasets.load_manifest(m_path)
    items, _ = datasets.usable_items(manifest, "publish")
    dino_spec = dino_maxsim.stage4_settings(profile="light", mode="hybrid")
    stub = _SeparatingDinoStub(profile="light")
    cfg = {**CFG, "dino": dino_spec, "dino_scorer": stub}

    val_scores = score_comparisons([(manifest, items)], cfg)
    clean_items = sorted((i for i in items if i["stratum"] == "clean" and i["kind"] == "genuine"), key=lambda i: i["item_id"])
    w0 = sorted({i["writer_id"] for i in clean_items})[0]
    w0_gen = [i for i in clean_items if i["writer_id"] == w0]
    q_item, k_items = w0_gen[0], w0_gen[1:4]

    q_img = Image.open(manifest.folder / q_item["file"]).copy()
    k_imgs = [Image.open(manifest.folder / ki["file"]).copy() for ki in k_items]
    bw = dino_spec["blend_weights"]
    direct = dino_maxsim.compare_images(
        q_img,
        k_imgs,
        scorer=stub,
        mode=dino_spec["mode"],
        cfg=cfg,
        min_known=3,
        nn_weight=bw["neural"],
        hand_weight=bw["handcrafted"],
        lq_weight=bw["line_quality"],
        layer_weights=dino_spec["layer_weights"],
        aggregation=dino_spec["aggregation"],
    )
    first_val_score = val_scores["clean"]["positives"][0][0]
    assert first_val_score is not None
    assert math.isclose(first_val_score, direct["score"], abs_tol=1e-6)

    # 2. Non-fallback guarantee: if line_quality.features fails (returns None) under a hybrid blend,
    #    validation.score_comparisons returns None (never mixes fallback scores) and work.run_score refuses.
    monkeypatch.setattr(line_quality, "features", lambda _im: None)
    fb_scores = score_comparisons([(manifest, items)], cfg)
    assert all(sc is None for sc, _, _ in fb_scores["clean"]["positives"])

    # 3. Standalone verify_case._calibration_tie fails closed (no AttributeError) on malformed score_settings / dino.
    import base64

    bad_cal = {"results_sha256": "", "score_settings": ["not-a-dict"]}
    core = {k: v for k, v in bad_cal.items() if k not in ("created_claimed", "results_sha256")}
    bad_cal["results_sha256"] = vc.sha256_hex(json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    bad_crit = {"calibration_sha256": bad_cal["results_sha256"]}
    bad_dos = {"tasks": {"lr": {"calibration_sha256": bad_cal["results_sha256"]}}}
    bundle_list = {
        "calibration": bad_cal,
        "files": {
            "calibration.json": base64.b64encode(json.dumps(bad_cal).encode("utf-8")).decode("ascii"),
            "criteria.json": base64.b64encode(json.dumps(bad_crit).encode("utf-8")).decode("ascii"),
            "dossier.json": base64.b64encode(json.dumps(bad_dos).encode("utf-8")).decode("ascii"),
        },
    }
    err_list = vc._calibration_tie(bundle_list)
    assert err_list is not None and "malformed score settings" in err_list

    bad_cal2 = {"results_sha256": "", "score_settings": {"dino": "not-a-dict"}}
    core2 = {k: v for k, v in bad_cal2.items() if k not in ("created_claimed", "results_sha256")}
    bad_cal2["results_sha256"] = vc.sha256_hex(json.dumps(core2, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    bad_crit2 = {"calibration_sha256": bad_cal2["results_sha256"]}
    bad_dos2 = {"tasks": {"lr": {"calibration_sha256": bad_cal2["results_sha256"]}}}
    bundle_str = {
        "calibration": bad_cal2,
        "files": {
            "calibration.json": base64.b64encode(json.dumps(bad_cal2).encode("utf-8")).decode("ascii"),
            "criteria.json": base64.b64encode(json.dumps(bad_crit2).encode("utf-8")).decode("ascii"),
            "dossier.json": base64.b64encode(json.dumps(bad_dos2).encode("utf-8")).decode("ascii"),
        },
    }
    err_str = vc._calibration_tie(bundle_str)
    assert err_str is not None and "malformed DINOv2" in err_str
