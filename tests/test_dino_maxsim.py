"""Unit tests for the optional frozen multi-layer DINOv2 Ink-Patch MaxSim module and CLI.

These tests verify the pure-numpy preprocessing, bidirectional MaxSim math, profile locking,
hybrid score blending, error handling, and CLI wiring without requiring PyTorch or network access.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from PIL import Image, ImageDraw

from forensic_hand import cli, dino_maxsim, line_quality


def _make_signature_image(seed: int = 0, binary: bool = False, speck: bool = False) -> Image.Image:
    """Create a synthetic signature-like greyscale image with curved strokes on a white background."""
    rng = np.random.default_rng(seed)
    img = Image.new("L", (420, 180), color=255)
    draw = ImageDraw.Draw(img)
    pts = []
    for i in range(18):
        x = 60 + i * 16 + int(rng.integers(-4, 5))
        y = 90 + int(32 * math.sin(i * 0.7 + seed * 0.3)) + int(rng.integers(-5, 6))
        pts.append((x, y))
    ink_val = 0 if binary else 45
    draw.line(pts, fill=ink_val, width=4)
    if not binary:
        # Second lighter stroke to test greyscale preservation
        draw.line([(70, 115), (320, 75)], fill=115, width=2)
    if speck:
        # Single stray dust pixel in top-left corner far from the signature
        img.putpixel((2, 2), 0)
    return img


def _make_patch_record(
    profile_name: str,
    vectors_by_layer: dict[int, np.ndarray],
    mask: np.ndarray,
    version: int = dino_maxsim.DINO_FEATURE_VERSION,
) -> dict:
    prof = dino_maxsim.get_profile(profile_name)
    return {
        "version": version,
        "profile": profile_name,
        "backbone": prof.backbone,
        "resolution": [prof.height, prof.width],
        "ink_patch_count": int(np.asarray(mask, dtype=bool).sum()),
        "mask": np.asarray(mask, dtype=bool),
        "layers": {L: np.asarray(v, dtype=np.float16) for L, v in vectors_by_layer.items()},
    }


def _unit_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


# ---------------------------------------------------------------- profiles & preprocessing


def test_profiles_contain_light_default_and_flagship():
    assert dino_maxsim.DEFAULT_PROFILE == "light"
    assert set(dino_maxsim.PROFILES) == {"light", "flagship"}

    light = dino_maxsim.get_profile("light")
    assert light.backbone == "dinov2_vitl14_reg"
    assert (light.height, light.width) == (280, 560)
    assert light.layers == (14, 16, 17, 19)
    assert math.isclose(sum(light.layer_weights_equal), 1.0, abs_tol=1e-6)
    assert math.isclose(sum(light.layer_weights_simplex4), 1.0, abs_tol=1e-6)

    flagship = dino_maxsim.get_profile("flagship")
    assert flagship.backbone == "dinov2_vitg14_reg"
    assert (flagship.height, flagship.width) == (280, 560)
    assert flagship.layers == (25, 27, 29, 31)
    assert math.isclose(sum(flagship.layer_weights_equal), 1.0, abs_tol=1e-6)
    assert math.isclose(sum(flagship.layer_weights_simplex4), 1.0, abs_tol=1e-6)

    with pytest.raises(dino_maxsim.DinoError, match="unknown DINOv2 profile"):
        dino_maxsim.get_profile("nonexistent")


def test_otsu_threshold_separates_bimodal_image():
    arr = np.full((64, 64), 240, dtype=np.uint8)
    arr[10:30, 10:30] = 30
    t = dino_maxsim.otsu_threshold(arr)
    assert 30 <= t < 240


def test_prep_otsu_greyscale_binary_and_speck_resistance():
    grey_img = _make_signature_image(seed=1, binary=False, speck=False)
    out = dino_maxsim.prep_otsu(grey_img)
    assert out.shape == (280, 560)
    assert out.dtype == np.uint8
    # Pure white background preserved, greyscale ink preserved
    assert out.max() == 255
    assert out.min() < 100
    assert (out == 255).mean() > 0.5

    # Pure 0/255 binary scan (BHSig260 style) must still detect ink cleanly
    bin_img = _make_signature_image(seed=2, binary=True, speck=False)
    out_bin = dino_maxsim.prep_otsu(bin_img)
    assert out_bin.shape == (280, 560)
    assert (out_bin < 200).sum() > 200

    # Inclusive Otsu (a <= t) preserves lighter greyscale strokes at the threshold level (fill=115)
    assert ((out > 80) & (out < 180)).sum() > 100

    # Stray corner dust speck should be ignored by [0.5, 99.5] percentile crop (tiny mean diff, not shrunk)
    speck_img = _make_signature_image(seed=1, binary=False, speck=True)
    out_speck = dino_maxsim.prep_otsu(speck_img)
    assert float(np.abs(out.astype(np.float32) - out_speck.astype(np.float32)).mean()) < 3.0
    assert abs(int((out < 200).sum()) - int((out_speck < 200).sum())) / max(int((out < 200).sum()), 1) < 0.02

    # Non-multiple of 14 rejected
    with pytest.raises(dino_maxsim.DinoError, match="multiples of 14"):
        dino_maxsim.prep_otsu(grey_img, height=281, width=560)


def test_patch_ink_density_values_and_validation():
    white = np.full((280, 560), 255, dtype=np.uint8)
    dens_white = dino_maxsim.patch_ink_density(white)
    assert dens_white.shape == (20 * 40,)
    assert float(dens_white.max()) == 0.0

    block = white.copy()
    block[0:14, 0:14] = 0
    dens_block = dino_maxsim.patch_ink_density(block)
    assert math.isclose(float(dens_block[0]), 1.0, abs_tol=1e-6)
    assert float(dens_block[1:].max()) == 0.0

    with pytest.raises(dino_maxsim.DinoError, match="not divisible"):
        dino_maxsim.patch_ink_density(np.zeros((15, 28), dtype=np.uint8))


# ---------------------------------------------------------------- MaxSim & comparison math


def test_symmetric_maxsim_distance_properties():
    p_a = _unit_rows(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    mask_all = np.array([True, True, True])
    assert math.isclose(
        dino_maxsim.symmetric_maxsim_distance(p_a, mask_all, p_a, mask_all), 0.0, abs_tol=1e-6
    )

    # Orthogonal valid patches -> cosine 0 -> distance 1.0
    p_b = _unit_rows(np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    mask_a = np.array([True, False, False])  # selects [1, 0, 0]
    mask_b = np.array([True, False, False])  # selects [0, 0, 1]
    assert math.isclose(
        dino_maxsim.symmetric_maxsim_distance(p_a, mask_a, p_b, mask_b), 1.0, abs_tol=1e-6
    )

    # Masked-out padding patch containing garbage must be ignored completely
    p_a_pad = np.vstack([p_a[:1], np.array([[999.0, -999.0, 999.0]], dtype=np.float32)])
    mask_pad = np.array([True, False])
    assert math.isclose(
        dino_maxsim.symmetric_maxsim_distance(p_a_pad, mask_pad, p_a_pad, mask_pad), 0.0, abs_tol=1e-6
    )

    with pytest.raises(dino_maxsim.DinoError, match="zero ink-bearing patches"):
        dino_maxsim.symmetric_maxsim_distance(p_a, np.array([False, False, False]), p_a, mask_all)


@pytest.mark.parametrize("profile_name", ["light", "flagship"])
def test_compare_math_and_profiles(profile_name: str):
    prof = dino_maxsim.get_profile(profile_name)
    mask = np.array([True, True, False])

    # Three knowns clustered tightly around e0/e1, questioned either very close or orthogonal (forgery)
    k_vecs = [
        _unit_rows([[1.0, 0.05, 0.0], [0.05, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        _unit_rows([[1.0, 0.00, 0.05], [0.0, 1.0, 0.05], [0.0, 0.0, 1.0]]),
        _unit_rows([[0.99, 0.08, 0.0], [0.08, 0.99, 0.0], [0.0, 0.0, 1.0]]),
    ]
    q_genuine_vec = _unit_rows([[1.0, 0.03, 0.02], [0.03, 1.0, 0.02], [0.0, 0.0, 1.0]])
    q_forgery_vec = _unit_rows([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])

    knowns = [
        _make_patch_record(profile_name, {L: kv for L in prof.layers}, mask)
        for kv in k_vecs
    ]
    q_gen = _make_patch_record(profile_name, {L: q_genuine_vec for L in prof.layers}, mask)
    q_frg = _make_patch_record(profile_name, {L: q_forgery_vec for L in prof.layers}, mask)

    res_gen = dino_maxsim.compare(q_gen, knowns, min_known=3, layer_weights="equal")
    res_frg = dino_maxsim.compare(q_frg, knowns, min_known=3, layer_weights="equal")

    assert res_gen["profile"] == profile_name
    assert res_gen["backbone"] == prof.backbone
    assert res_gen["known_count"] == 3
    assert set(res_gen["layers"]) == {f"L{L}" for L in prof.layers}
    assert res_gen["score"] > res_frg["score"]
    # Forgery is far orthogonal -> clamped to -LOG_RATIO_LIMIT
    assert math.isclose(res_frg["score"], -dino_maxsim.LOG_RATIO_LIMIT, abs_tol=1e-5)

    # simplex4 and custom dict weights work and produce finite scores
    res_s4 = dino_maxsim.compare(q_gen, knowns, min_known=3, layer_weights="simplex4")
    assert math.isfinite(res_s4["score"])
    custom = {prof.layers[0]: 1.0, **{L: 0.0 for L in prof.layers[1:]}}
    res_custom = dino_maxsim.compare(q_gen, knowns, min_known=3, layer_weights=custom)
    assert math.isclose(
        res_custom["score"], -res_custom["layers"][f"L{prof.layers[0]}"]["log_ratio"], abs_tol=1e-4
    )


def test_compare_validation_errors():
    prof = dino_maxsim.get_profile("light")
    mask = np.array([True, True])
    vec = _unit_rows([[1.0, 0.0], [0.0, 1.0]])
    rec = _make_patch_record("light", {L: vec for L in prof.layers}, mask)

    with pytest.raises(dino_maxsim.DinoError, match="needs 3 or more"):
        dino_maxsim.compare(rec, [rec, rec], min_known=3)

    bad_ver = _make_patch_record("light", {L: vec for L in prof.layers}, mask, version=99)
    with pytest.raises(dino_maxsim.DinoError, match="version 99"):
        dino_maxsim.compare(bad_ver, [rec, rec, rec], min_known=3)

    flag_prof = dino_maxsim.get_profile("flagship")
    flag_rec = _make_patch_record("flagship", {L: vec for L in flag_prof.layers}, mask)
    with pytest.raises(dino_maxsim.DinoError, match="profile mismatch"):
        dino_maxsim.compare(rec, [rec, rec, flag_rec], min_known=3)

    with pytest.raises(dino_maxsim.DinoError, match="sum to 1.0"):
        dino_maxsim.compare(rec, [rec, rec, rec], min_known=3, layer_weights={L: 0.5 for L in prof.layers})


def test_blend_scores_and_fallback():
    score, mode = dino_maxsim.blend_scores(0.20, -0.40, nn_weight=0.85)
    assert mode == "hybrid"
    assert math.isclose(score, 0.85 * 0.20 + 0.15 * (-0.40), abs_tol=1e-6)

    fb_score, fb_mode = dino_maxsim.blend_scores(0.20, None, nn_weight=0.85)
    assert fb_mode == "neural-only-fallback"
    assert math.isclose(fb_score, 0.20, abs_tol=1e-6)

    with pytest.raises(dino_maxsim.DinoError, match="between 0 and 1"):
        dino_maxsim.blend_scores(0.2, 0.1, nn_weight=1.5)


# ---------------------------------------------------------------- high-level compare_images & CLI (mocked scorer)


class _StubScorer:
    """Fast deterministic stub mimicking DinoScorer without PyTorch."""

    def __init__(self, profile: str = "light", device: str = "cpu") -> None:
        self.profile = dino_maxsim.get_profile(profile)
        self.device = device

    def features_batch(self, imgs: list[Image.Image], batch_size: int = 16) -> list[dict]:
        recs = []
        for idx, im in enumerate(imgs):
            arr = dino_maxsim.prep_otsu(im, height=self.profile.height, width=self.profile.width)
            dens = dino_maxsim.patch_ink_density(arr)
            # Construct deterministic normalized 4-D patch embeddings derived from image ink stats
            mean_d = float(dens.mean())
            std_d = float(dens.std())
            base = _unit_rows([
                [1.0, mean_d * 4.0 + 0.01 * idx, std_d * 2.0, 0.1],
                [0.1, 1.0, mean_d * 3.0, std_d * 2.0 + 0.01 * idx],
            ])
            recs.append(
                _make_patch_record(
                    self.profile.name,
                    {L: base for L in self.profile.layers},
                    np.array([True, True]),
                )
            )
        return recs


def test_compare_images_hybrid_neural_and_blank_fallback():
    q_img = _make_signature_image(seed=10)
    k_imgs = [_make_signature_image(seed=11 + i) for i in range(3)]
    scorer = _StubScorer(profile="light")

    res_hybrid = dino_maxsim.compare_images(q_img, k_imgs, scorer=scorer, mode="hybrid", min_known=3)
    assert res_hybrid["mode"] == "hybrid"
    assert res_hybrid["aggregation"] == "mix3"
    assert res_hybrid["profile"] == "light"
    assert res_hybrid["backbone"] == "dinov2_vitl14_reg"
    assert res_hybrid["handcrafted"] is not None
    assert res_hybrid["line_quality"] is not None
    assert math.isclose(res_hybrid["nn_weight"], 0.70)
    assert res_hybrid["weights"] == {"neural": 0.7, "handcrafted": 0.1, "line_quality": 0.2}
    assert math.isclose(res_hybrid["neural"]["layers"]["L14"]["weight"], 0.25, abs_tol=1e-5)
    expected = (
        0.70 * res_hybrid["neural"]["score"]
        + 0.10 * res_hybrid["handcrafted"]["score"]
        + 0.20 * res_hybrid["line_quality"]["score"]
    )
    assert math.isclose(res_hybrid["score"], expected, abs_tol=1e-5)

    # Flagship hybrid defaults to locked simplex4 layer weights
    flag_res = dino_maxsim.compare_images(q_img, k_imgs, scorer=_StubScorer(profile="flagship"), mode="hybrid", min_known=3)
    assert math.isclose(flag_res["neural"]["layers"]["L25"]["weight"], 0.654, abs_tol=1e-5)
    assert math.isclose(flag_res["neural"]["layers"]["L31"]["weight"], 0.0, abs_tol=1e-5)

    # Custom nn_weight splits remaining share 1:2 (handcrafted:line_quality)
    res_custom_w = dino_maxsim.compare_images(q_img, k_imgs, scorer=scorer, mode="hybrid", min_known=3, nn_weight=0.85)
    assert math.isclose(res_custom_w["weights"]["neural"], 0.85, abs_tol=1e-6)
    assert math.isclose(res_custom_w["weights"]["handcrafted"], 0.05, abs_tol=1e-6)
    assert math.isclose(res_custom_w["weights"]["line_quality"], 0.10, abs_tol=1e-6)

    res_neural = dino_maxsim.compare_images(q_img, k_imgs, scorer=scorer, mode="neural", min_known=3)
    assert res_neural["mode"] == "neural"
    assert res_neural["handcrafted"] is None
    assert res_neural["line_quality"] is None
    assert res_neural["score"] == res_neural["neural"]["score"]

    # Very tiny/sparse ink -> writer & line_quality return None, stub neural succeeds -> graceful neural-only-fallback
    tiny = Image.new("L", (300, 120), color=255)
    ImageDraw.Draw(tiny).line([(100, 60), (112, 60)], fill=20, width=1)
    res_fb = dino_maxsim.compare_images(tiny, k_imgs, scorer=scorer, mode="hybrid", min_known=3)
    assert res_fb["mode"] == "neural-only-fallback"
    assert res_fb["handcrafted"] is None
    assert res_fb["line_quality"] is None
    assert res_fb["nn_weight"] == 1.0

    # Pure-white blank crop has zero ink density -> prep_otsu stays pure white
    blank_arr = dino_maxsim.prep_otsu(Image.new("L", (300, 120), color=255))
    assert float(dino_maxsim.patch_ink_density(blank_arr).max()) == 0.0

    # min_known < 2 must be rejected cleanly before spread calculation
    with pytest.raises(dino_maxsim.DinoError, match="2 or more"):
        dino_maxsim.compare_images(q_img, k_imgs[:1], scorer=scorer, min_known=1)

    # Unreadable image file in CLI returns clean exit code 2 (no traceback)
    bad_img = tmp_path / "corrupt.png" if "tmp_path" in locals() else None
    assert bad_img is None  # tested with tmp_path in CLI test below


def test_maxsim_aggregations_and_order_invariance():
    prof = dino_maxsim.get_profile("light")
    rng = np.random.default_rng(7)
    mask = np.array([True, True, True, False])
    k_recs = [
        _make_patch_record("light", {L: _unit_rows(rng.normal(size=(4, 8))) for L in prof.layers}, mask)
        for _ in range(4)
    ]
    q_rec = _make_patch_record("light", {L: _unit_rows(rng.normal(size=(4, 8))) for L in prof.layers}, mask)

    # Reordering knowns must yield identical scores for every aggregation
    perm = [k_recs[2], k_recs[0], k_recs[3], k_recs[1]]
    for agg in dino_maxsim.AGGREGATIONS:
        r1 = dino_maxsim.compare(q_rec, k_recs, min_known=2, aggregation=agg)
        r2 = dino_maxsim.compare(q_rec, perm, min_known=2, aggregation=agg)
        assert r1["aggregation"] == agg
        assert math.isclose(r1["score"], r2["score"], abs_tol=1e-5)

    # Edge case: K=2 knowns works cleanly for mix3, min2, and union_bi
    r_k2 = dino_maxsim.compare(q_rec, k_recs[:2], min_known=2, aggregation="mix3")
    assert math.isfinite(r_k2["score"])

    with pytest.raises(dino_maxsim.DinoError, match="unknown MaxSim aggregation"):
        dino_maxsim.compare(q_rec, k_recs, min_known=2, aggregation="bad_agg")


def test_blend_v2_scores_fallbacks_and_validation():
    sc, mode, w = dino_maxsim.blend_v2_scores(0.20, -0.40, 0.10)
    assert mode == "hybrid"
    assert w == {"neural": 0.7, "handcrafted": 0.1, "line_quality": 0.2}
    assert math.isclose(sc, 0.70 * 0.20 + 0.10 * (-0.40) + 0.20 * 0.10, abs_tol=1e-6)

    # Handcrafted missing -> full 0.30 non-neural share goes to line_quality
    sc_no_h, mode_no_h, w_no_h = dino_maxsim.blend_v2_scores(0.20, None, 0.10)
    assert mode_no_h == "hybrid"
    assert w_no_h == {"neural": 0.7, "handcrafted": 0.0, "line_quality": 0.3}
    assert math.isclose(sc_no_h, 0.70 * 0.20 + 0.30 * 0.10, abs_tol=1e-6)

    # Both missing -> neural-only-fallback
    sc_none, mode_none, w_none = dino_maxsim.blend_v2_scores(0.20, None, None)
    assert mode_none == "neural-only-fallback"
    assert w_none == {"neural": 1.0, "handcrafted": 0.0, "line_quality": 0.0}
    assert math.isclose(sc_none, 0.20, abs_tol=1e-6)

    with pytest.raises(dino_maxsim.DinoError, match="sum to 1.0"):
        dino_maxsim.blend_v2_scores(0.1, 0.1, 0.1, nn_weight=0.5, hand_weight=0.1, lq_weight=0.1)


def test_line_quality_loop_geometry_and_features():
    # Synthetic square hole vs elongated slit hole: exact O(runs) run-length CCL check
    sq = np.zeros((60, 60), dtype=np.bool_)
    sq[10:50, 10:50] = True
    sq[18:42, 18:42] = False  # 24x24 square hole -> area=576, perim=96
    area_sq, elong_sq = line_quality._loop_geometry(sq, width_px=2.0)

    slit = np.zeros((60, 60), dtype=np.bool_)
    slit[10:50, 10:50] = True
    slit[26:34, 14:46] = False  # 8x32 narrow slit -> much higher non-circularity
    area_slit, elong_slit = line_quality._loop_geometry(slit, width_px=2.0)
    assert area_sq > math.log(0.01)
    assert elong_slit > elong_sq

    # Full 12-feature extraction & comparison on greyscale + binary + blank images
    k_imgs = [_make_signature_image(seed=30 + i) for i in range(4)]
    q_same = _make_signature_image(seed=34)
    k_feats = [line_quality.features(im) for im in k_imgs]
    q_feat = line_quality.features(q_same)
    assert all(f is not None for f in k_feats) and q_feat is not None
    assert set(q_feat["values"]) == set(line_quality.FEATURES)

    res = line_quality.compare(q_feat, k_feats, min_known=3)
    res_perm = line_quality.compare(q_feat, [k_feats[2], k_feats[0], k_feats[3], k_feats[1]], min_known=3)
    assert math.isclose(res["score"], res_perm["score"], abs_tol=1e-6)
    assert set(res["features"]) == set(line_quality.FEATURES)

    # Pure 0/255 binary scan works cleanly
    bin_feat = line_quality.features(_make_signature_image(seed=40, binary=True))
    assert bin_feat is not None and bin_feat["is_binary"] is True

    # Blank image returns None
    assert line_quality.features(Image.new("L", (200, 100), color=255)) is None

    with pytest.raises(line_quality.LineQualityError, match="needs 3 or more"):
        line_quality.compare(q_feat, k_feats[:2], min_known=3)


def test_cli_list_profiles_and_validation(capsys):
    rc = cli.main(["dino-score", "--list-profiles"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "light (default): dinov2_vitl14_reg" in out
    assert "flagship: dinov2_vitg14_reg" in out

    rc_missing = cli.main(["dino-score"])
    err = capsys.readouterr().err
    assert rc_missing == 2
    assert "--questioned" in err


def test_cli_dino_score_json_and_missing_torch_message(tmp_path: Path, capsys):
    q_path = tmp_path / "q.png"
    k_paths = [tmp_path / f"k{i}.png" for i in range(3)]
    _make_signature_image(seed=20).save(q_path)
    for i, p in enumerate(k_paths):
        _make_signature_image(seed=21 + i).save(p)

    with mock.patch.object(
        dino_maxsim, "DinoScorer", side_effect=lambda profile, **kw: _StubScorer(profile=profile)
    ):
        rc = cli.main([
            "dino-score",
            "--questioned", str(q_path),
            "--known", *[str(p) for p in k_paths],
            "--min-known", "3",
            "--profile", "flagship",
            "--json",
        ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["profile"] == "flagship"
    assert payload["backbone"] == "dinov2_vitg14_reg"
    assert payload["mode"] == "hybrid"
    assert "Not a likelihood ratio" in payload["status"]

    # Missing PyTorch yields a clean plain-English DinoError (exit code 2)
    with mock.patch.dict(sys.modules, {"torch": None}):
        rc_no_torch = cli.main([
            "dino-score",
            "--questioned", str(q_path),
            "--known", *[str(p) for p in k_paths],
            "--min-known", "3",
        ])
    err = capsys.readouterr().err
    assert rc_no_torch == 2
    assert "forensic-hand[ml]" in err

    # Unreadable/corrupt signature image yields clean exit code 2 (no unhandled traceback)
    bad_path = tmp_path / "not_an_image.png"
    bad_path.write_text("plain text, not png", encoding="utf-8")
    rc_bad = cli.main(["dino-score", "--questioned", str(bad_path), "--known", *[str(p) for p in k_paths], "--min-known", "3"])
    err_bad = capsys.readouterr().err
    assert rc_bad == 2
    assert "cannot read signature image" in err_bad

    # --min-known 1 rejected cleanly with exit code 2
    rc_min1 = cli.main(["dino-score", "--questioned", str(q_path), "--known", str(k_paths[0]), "--min-known", "1"])
    assert rc_min1 == 2
    assert "2 or more" in capsys.readouterr().err

    # Too few references rejected BEFORE decoding unreadable images
    rc_few = cli.main([
        "dino-score", "--questioned", str(bad_path),
        "--known", str(k_paths[0]), str(k_paths[1]), "--min-known", "3",
    ])
    assert rc_few == 2
    assert "3 or more" in capsys.readouterr().err

    # Valid `fhand weights` JSON loads via weights.load_weights
    from forensic_hand import calibrate as cal, weights as wt, writer as wr

    grp_names = list(wr.GROUPS)
    n_grp = len(grp_names)
    w_map = {g: round(1.0 / n_grp, 6) for g in grp_names}
    w_map[grp_names[0]] = round(1.0 - sum(v for k, v in w_map.items() if k != grp_names[0]), 6)
    w_body = {
        "kind": wt.KIND,
        "format": wt.FORMAT,
        "status": "candidate",
        "feature_version": wr.FEATURE_VERSION,
        "weights": w_map,
        "data": {"writers": ["W1", "W2"]},
    }
    w_body["results_sha256"] = cal._hash(w_body)
    w_path = tmp_path / "weights.json"
    wt.save_weights(w_body, w_path)
    with mock.patch.object(
        dino_maxsim, "DinoScorer", side_effect=lambda profile, **kw: _StubScorer(profile=profile)
    ):
        rc_w = cli.main([
            "dino-score", "--questioned", str(q_path),
            "--known", *[str(p) for p in k_paths],
            "--min-known", "3", "--weights", str(w_path), "--json",
        ])
    assert rc_w == 0
    assert json.loads(capsys.readouterr().out)["handcrafted"] is not None

    # Mode-aware decoded byte budget rejects images exceeding memory cap
    with mock.patch.object(dino_maxsim, "MAX_DECODED_BYTES", 1024):
        rc_mem = cli.main([
            "dino-score", "--questioned", str(q_path),
            "--known", *[str(p) for p in k_paths], "--min-known", "3",
        ])
    assert rc_mem == 2
    assert "decoded image memory" in capsys.readouterr().err


def test_floor_batch_size_and_min_known_validation():
    prof = dino_maxsim.get_profile("light")
    mask = np.array([True, True])
    vec = _unit_rows([[1.0, 0.0], [0.0, 1.0]])
    rec = _make_patch_record("light", {L: vec for L in prof.layers}, mask)

    # Identical records with default positive floor return 0.0 (no division by zero)
    res_id = dino_maxsim.compare(rec, [rec, rec, rec], min_known=2)
    assert math.isclose(res_id["score"], 0.0, abs_tol=1e-6)

    for bad_floor in (0, 0.0, -0.01, float("nan"), float("inf"), True):
        with pytest.raises(dino_maxsim.DinoError, match="positive finite"):
            dino_maxsim.compare(rec, [rec, rec, rec], min_known=2, floor=bad_floor)

    # line_quality.compare must reject min_known < 2 even on direct calls
    q_feat = line_quality.features(_make_signature_image(seed=50))
    assert q_feat is not None
    with pytest.raises(line_quality.LineQualityError, match="min_known >= 2"):
        line_quality.compare(q_feat, [], min_known=0)

    # DinoScorer rejects local_only=False and nonpositive batch sizes before loading PyTorch
    with pytest.raises(dino_maxsim.DinoError, match="strictly offline"):
        dino_maxsim.DinoScorer(profile="light", local_only=False)

    scorer = dino_maxsim.DinoScorer(profile="light", local_only=True)
    im = _make_signature_image(seed=51)
    with mock.patch.object(scorer, "_load_backbone", side_effect=AssertionError("must not load")):
        for bad_bs in (0, -1, True):
            with pytest.raises(dino_maxsim.DinoError, match="positive integer"):
                scorer.features_batch([im], batch_size=bad_bs)


def test_line_quality_excludes_mid_gray_from_binary_shortcut():
    # Pure 0/255 scan takes the binary shortcut
    pure_bin = _make_signature_image(seed=60, binary=True)
    _, _, is_bin = line_quality.soft_ink_field(pure_bin)
    assert is_bin is True

    # 3-tone image with black ink (0), white paper (255), and broad gray shadow (190) must NOT take shortcut
    arr = np.full((120, 300), 255, dtype=np.uint8)
    arr[:, :120] = 190
    arr[50:55, 40:260] = 0
    soft, core, is_bin_shadow = line_quality.soft_ink_field(Image.fromarray(arr, mode="L"))
    assert is_bin_shadow is False
    # Gray shadow must not be classified as ink
    assert float(core[:30, :100].mean()) < 0.05
    assert float(soft[:30, :100].mean()) < 0.15


def test_offline_loader_integrity_weights_dir_and_device_errors(tmp_path: Path, monkeypatch):
    import hashlib
    import os
    import types

    # Build a minimal fake hub directory under explicit weights_dir (B) while fake torch.hub.get_dir() returns (A)
    hub_a = tmp_path / "global_override_A" / "hub"
    hub_a.mkdir(parents=True)
    weights_b = tmp_path / "explicit_B"
    repo_b = weights_b / "hub" / "facebookresearch_dinov2_main"
    (repo_b / "dinov2").mkdir(parents=True)
    (repo_b / "hubconf.py").write_text("def dinov2_vitl14_reg(pretrained=False): pass\n", encoding="utf-8")
    (repo_b / "dinov2" / "model.py").write_text("X = 1\n", encoding="utf-8")
    ckpt_dir = weights_b / "hub" / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    ckpt_bytes = b"verified-checkpoint-bytes-v1"
    ckpt_sha = hashlib.sha256(ckpt_bytes).hexdigest()
    ckpt_path = ckpt_dir / "dinov2_vitl14_reg4_pretrain.pth"
    ckpt_path.write_bytes(ckpt_bytes)
    tree_sha, _ = dino_maxsim._hash_python_tree(repo_b)

    class _FakeModel:
        def __init__(self, fail_to: bool = False):
            self.fail_to = fail_to
            self.loaded_state = None
            self.moved_to = None

        def load_state_dict(self, state, strict=True):
            self.loaded_state = state

        def parameters(self):
            return []

        def to(self, dev):
            if self.fail_to:
                raise RuntimeError("CUDA out of memory")
            self.moved_to = dev
            return self

        def eval(self):
            return self

    loaded_fh_bytes: list[bytes] = []
    hub_called: list[str] = []
    model_holder = {"model": _FakeModel()}

    def _fake_hub_load(repo, name, source=None, pretrained=None, verbose=None):
        hub_called.append(repo)
        assert source == "local" and pretrained is False
        return model_holder["model"]

    def _fake_torch_load(obj, map_location=None, weights_only=None):
        assert weights_only is True
        # Must receive an open file handle (not a reopened string/Path) holding the exact verified bytes
        assert hasattr(obj, "read") and not isinstance(obj, (str, Path))
        loaded_fh_bytes.append(obj.read())
        return {"w": 1}

    def _fake_device(spec):
        if spec not in ("cpu", "cuda", "cuda:0"):
            raise RuntimeError(f"Expected one of cpu, cuda; got {spec}")
        return types.SimpleNamespace(type=spec.split(":")[0], index=None)

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0, is_bf16_supported=lambda: False),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
        hub=types.SimpleNamespace(get_dir=lambda: str(hub_a), load=_fake_hub_load),
        load=_fake_torch_load,
        device=_fake_device,
    )

    monkeypatch.setattr(dino_maxsim, "_import_torch", lambda: (fake_torch, None))
    monkeypatch.setattr(dino_maxsim, "EXPECTED_DINOV2_REPO_TREE_SHA256", tree_sha)
    orig_prof = dino_maxsim.PROFILES["light"]
    monkeypatch.setitem(
        dino_maxsim.PROFILES,
        "light",
        dino_maxsim.DinoProfile(**{**orig_prof.__dict__, "checkpoint_sha256": ckpt_sha}),
    )

    # 1. Explicit weights_dir beats global torch.hub.get_dir() without mutating TORCH_HOME,
    #    and loads from an isolated read-only .py-only snapshot (never stale .pyc bytecode).
    prev_env = os.environ.get("TORCH_HOME")
    seen_snapshot_flags: list[tuple[bool, bool]] = []

    def _checking_hub_load(repo, name, source=None, pretrained=None, verbose=None):
        hub_called.append(repo)
        assert source == "local" and pretrained is False
        snap = Path(repo)
        assert snap != repo_b
        assert list(snap.rglob("*.pyc")) == []
        seen_snapshot_flags.append((sys.dont_write_bytecode, (snap / "hubconf.py").is_file()))
        return model_holder["model"]

    fake_torch.hub.load = _checking_hub_load
    # Even if a bogus __pycache__ .pyc exists in repo_b, snapshot excludes it completely
    (repo_b / "__pycache__").mkdir()
    (repo_b / "__pycache__" / "hubconf.cpython-311.pyc").write_bytes(b"corrupt-bytecode")

    scorer = dino_maxsim.DinoScorer(profile="light", device="cpu", weights_dir=weights_b, local_only=True)
    scorer._load_backbone()
    assert os.environ.get("TORCH_HOME") == prev_env
    assert len(hub_called) == 1
    assert seen_snapshot_flags == [(True, True)]
    assert loaded_fh_bytes == [ckpt_bytes]
    assert scorer.artifact_info["checkpoint_sha256"] == ckpt_sha
    assert scorer.artifact_info["repo_py_tree_sha256"] == tree_sha

    # Empty hub/ subdirectory must not hide provisioned artifacts directly under weights_dir
    direct_dir = tmp_path / "direct_layout"
    (direct_dir / "hub").mkdir(parents=True)  # empty!
    (direct_dir / "checkpoints").mkdir(parents=True)
    assert dino_maxsim._resolve_hub_dir(fake_torch, direct_dir) == direct_dir

    # 2. Invalid explicit device raises DinoError before checkpoint/hub load
    hub_called.clear()
    bad_dev = dino_maxsim.DinoScorer(profile="light", device="not_a_device", weights_dir=weights_b, local_only=True)
    with pytest.raises(dino_maxsim.DinoError, match="invalid compute device"):
        bad_dev._load_backbone()
    assert hub_called == []

    # 3. model.to() failure translates to DinoError and leaves backbone/artifact unpublished
    model_holder["model"] = _FakeModel(fail_to=True)
    fail_to_scorer = dino_maxsim.DinoScorer(profile="light", device="cpu", weights_dir=weights_b, local_only=True)
    with pytest.raises(dino_maxsim.DinoError, match="CUDA out of memory"):
        fail_to_scorer._load_backbone()
    assert fail_to_scorer._backbone is None
    assert fail_to_scorer.artifact_info is None

    # 4. Tampered Python module in local repo is rejected BEFORE torch.hub.load executes
    hub_called.clear()
    model_holder["model"] = _FakeModel(fail_to=False)
    (repo_b / "dinov2" / "model.py").write_text("X = 999  # tampered\n", encoding="utf-8")
    tampered = dino_maxsim.DinoScorer(profile="light", device="cpu", weights_dir=weights_b, local_only=True)
    with pytest.raises(dino_maxsim.DinoError, match="model code integrity mismatch"):
        tampered._load_backbone()
    assert hub_called == []


def test_pass3_light_paper_transparent_rgba_pillow_bytes_and_cli_guards(tmp_path: Path, capsys):
    # 1. Near-binary scan with black ink (0) on level-230 light paper must keep paper soft-ink at 0.0
    #    and preserve enclosed closed-loop detection!
    arr = np.full((100, 120), 230, dtype=np.uint8)
    arr[20:80, 20:100] = 0
    arr[32:68, 32:88] = 230  # clear interior loop on level-230 paper
    soft, core, is_bin = line_quality.soft_ink_field(Image.fromarray(arr, mode="L"))
    assert is_bin is True
    assert float(soft[arr == 230].max()) == 0.0
    assert not bool(core[arr == 230].any())
    feat_230 = line_quality.features(Image.fromarray(arr, mode="L"))
    assert feat_230 is not None and feat_230["values"]["loop_area"] > math.log(0.05)

    # 2. Transparent RGBA PNG with hidden black (0, 0, 0, 0) background must not contribute ink
    rgba = Image.new("RGBA", (240, 120), (0, 0, 0, 0))
    ImageDraw.Draw(rgba).line([(30, 60), (210, 60)], fill=(15, 15, 15, 255), width=4)
    white_bg = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba).convert("RGB")
    assert np.array_equal(dino_maxsim.prep_otsu(rgba), dino_maxsim.prep_otsu(white_bg))
    s_rgba, c_rgba, _ = line_quality.soft_ink_field(rgba)
    s_white, c_white, _ = line_quality.soft_ink_field(white_bg)
    assert np.allclose(s_rgba, s_white, atol=1e-5)
    assert np.array_equal(c_rgba, c_white)

    # 3. Pillow padded storage byte estimate uses 4 bpp for RGB and LA
    assert dino_maxsim.estimate_decoded_bytes(100, 100, "RGB") == 40_000
    assert dino_maxsim.estimate_decoded_bytes(100, 100, "LA") == 40_000
    assert dino_maxsim.estimate_decoded_bytes(100, 100, "L") == 10_000

    # 4. CLI rejects invalid --nn-weight (nan / out of range) and duplicate known file identities before decode
    q_path = tmp_path / "q.png"
    k0_path = tmp_path / "k0.png"
    _make_signature_image(seed=70).save(q_path)
    _make_signature_image(seed=71).save(k0_path)

    rc_nan = cli.main([
        "dino-score", "--questioned", str(q_path),
        "--known", str(k0_path), str(k0_path), "--min-known", "2", "--nn-weight", "nan",
    ])
    assert rc_nan == 2 and "--nn-weight" in capsys.readouterr().err

    rc_dup = cli.main([
        "dino-score", "--questioned", str(q_path),
        "--known", str(k0_path), str(k0_path), "--min-known", "2",
    ])
    assert rc_dup == 2 and "duplicate" in capsys.readouterr().err

    # 5. Explicit 100% neural blend in hybrid mode skips optional feature extractors & reports 'hybrid-neural'
    q_im = _make_signature_image(seed=72)
    k_ims = [_make_signature_image(seed=73 + i) for i in range(3)]
    with mock.patch.object(line_quality, "features", side_effect=AssertionError("must skip line_quality")):
        res_100 = dino_maxsim.compare_images(
            q_im, k_ims, scorer=_StubScorer(profile="light"), mode="hybrid", min_known=3, nn_weight=1.0
        )
    assert res_100["mode"] == "hybrid-neural"
    assert res_100["weights"] == {"neural": 1.0, "handcrafted": 0.0, "line_quality": 0.0}
    assert res_100["handcrafted"] is None and res_100["line_quality"] is None

    # 6. Partial nested hub/checkpoints must not hide a complete direct layout under weights_dir
    partial_dir = tmp_path / "partial_nested"
    (partial_dir / "hub" / "checkpoints").mkdir(parents=True)  # partial nested (no repo, no ckpt)
    (partial_dir / "facebookresearch_dinov2_main").mkdir(parents=True)
    (partial_dir / "checkpoints").mkdir(parents=True)
    (partial_dir / "checkpoints" / "dinov2_vitl14_reg4_pretrain.pth").write_bytes(b"ok")
    assert dino_maxsim._resolve_hub_dir(None, partial_dir, "dinov2_vitl14_reg4_pretrain.pth") == partial_dir
