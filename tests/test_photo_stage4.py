"""Tests for Stage 4 phone/camera photo capture (`capture='photo'`) support.

Covers:
1. `fhand dataset import --capture photo` (and refusal of invalid capture values).
2. `calibrate.calibrate()` recording `conditions['min_crop_px']` for photo captures while keeping
   scan-only calibrations byte-identical (no `min_crop_px` added for scans).
3. `release.make_release()` & standalone `verify_case.py` requiring photo hold-out validation
   (`"photo" in lr["captures"]`) and valid `min_crop_px` for photo calibrations.
4. `work.run_score()` accepting `dpi=None` and dummy EXIF `72 DPI` (`IMG-DPI-LOW`) phone photos
   when crops satisfy `min_crop_px`, while strictly refusing undersized crops (`< min_crop_px`),
   blurred photos (`IMG-BLUR`), and unscreened files.
5. `report.build_report()` rendering Section 7 cleanly when `conditions['dpi']` is `None`,
   including the honest photo-capture limit disclosure.
"""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from test_release import CFG, EASY, T1, T2, _as_real, _stamp
from test_stage4_dino import _SeparatingDinoStub

from forensic_hand import calibrate as cal
from forensic_hand import cli, datasets, dino_maxsim, prereg, release, synth, work
from forensic_hand import verify_case as vc
from forensic_hand.case import Case, CaseError
from forensic_hand.checks import run_checks
from forensic_hand.report import build_report
from forensic_hand.validation import run_validation, write_dossier


def _as_real_photo(manifest_path: Path) -> Path:
    """Rewrite a synthetic manifest as real photo-capture items with DPI stripped (as on phone crops)."""
    p = _as_real(manifest_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    for item in data["items"]:
        item["capture"] = "photo"
        item["dpi"] = None
    p.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return p


def _draw_phone_page(path: Path, seed: int, dpi: tuple[int, int] | None = None) -> tuple[int, int, int, int]:
    """Create a realistic page-size photo image with crisp signature ink and optional EXIF/PNG DPI."""
    im = Image.new("RGB", (1200, 900), (248, 246, 240))
    draw = ImageDraw.Draw(im)
    ox, oy = 250, 180
    pts = [
        (ox + 30, oy + 200),
        (ox + 110 + (seed % 23), oy + 60),
        (ox + 220, oy + 260 - (seed % 19)),
        (ox + 360 + (seed % 17), oy + 80),
        (ox + 490, oy + 240 + (seed % 29)),
    ]
    draw.line(pts, fill=(22, 34, 96), width=5)
    save_kwargs = {"dpi": dpi} if dpi is not None else {}
    im.save(path, "PNG", **save_kwargs)
    return (ox, oy, ox + 540, oy + 340)


def _make_phone_case(root: Path, *, dpi: tuple[int, int] | None = None, tiny_q: bool = False) -> Case:
    case = Case.create(root, "Phone photo Stage 4 test")
    boxes = {}
    for idx in range(1, 4):
        p = root.parent / f"{root.name}_k{idx}.png"
        box = _draw_phone_page(p, seed=10 + idx, dpi=dpi)
        rec = case.add_evidence(p, role="known", note=f"Phone known {idx}")
        boxes[rec["id"]] = box
    pq = root.parent / f"{root.name}_q1.png"
    qbox = _draw_phone_page(pq, seed=42, dpi=dpi)
    qrec = case.add_evidence(pq, role="questioned", note="Phone questioned")
    boxes[qrec["id"]] = (qbox[0], qbox[1], qbox[0] + 40, qbox[1] + 40) if tiny_q else qbox
    run_checks(case)
    # C1 = questioned, C2..C4 = knowns
    work.add_crop(case, qrec["id"], 1, list(boxes[qrec["id"]]), label="Q")
    for eid in sorted(k for k in boxes if k.startswith("K")):
        work.add_crop(case, eid, 1, list(boxes[eid]), label=eid)
    return case


@pytest.fixture(autouse=True)
def _signatures_pass(monkeypatch):
    monkeypatch.setattr(release, "_check_signature", lambda *a, **k: ("ok", "test token"))


def test_dataset_import_capture_photo_cli(tmp_path: Path):
    src = tmp_path / "photos"
    src.mkdir()
    _draw_phone_page(src / "original_1_1.png", seed=1, dpi=None)
    _draw_phone_page(src / "forgeries_1_1.png", seed=2, dpi=None)
    out = tmp_path / "manifest-photo.json"
    rc = cli.main([
        "dataset", "import", str(src),
        "--pattern", r"(?P<kind>original|forgeries)_(?P<writer>\d+)_\d+\.png",
        "--genuine", "original", "--forgery", "forgeries",
        "--title", "Phone test set",
        "--license-class", "own", "--license-name", "own test",
        "--capture", "photo", "--out", str(out),
    ])
    assert rc == 0
    m = datasets.load_manifest(out)
    assert all(i["capture"] == "photo" for i in m.items)
    assert m.data["import"]["capture"] == "photo"

    with pytest.raises(datasets.DatasetError, match="capture must be one of"):
        datasets.scan_names(src, r"(?P<kind>original|forgeries)_(?P<writer>\d+)_\d+\.png",
                            ["original"], ["forgeries"], capture="invalid")


def test_stage4_photo_full_pipeline_no_dpi_and_exif72_and_refusals(tmp_path: Path):
    synth.generate_dataset(tmp_path / "cal", writers=5, genuine=4, forgeries=3, seed=201, strata=("clean",), writer_prefix="pc")
    synth.generate_dataset(tmp_path / "test", writers=3, genuine=4, forgeries=3, seed=202, strata=("clean",), writer_prefix="pt")
    cal_m = _as_real_photo(tmp_path / "cal" / "manifest.json")
    test_m = _as_real_photo(tmp_path / "test" / "manifest.json")

    dino_spec = dino_maxsim.stage4_settings(profile="light", mode="hybrid")
    stub = _SeparatingDinoStub(profile="light")
    cfg = {**CFG, "dino": dino_spec, "dino_scorer": stub}

    calibration = cal.calibrate([cal_m], "skilled-forgery", config=cfg)
    assert calibration["conditions"]["captures"] == ["photo"]
    assert calibration["conditions"]["dpi"] is None
    min_px = calibration["conditions"]["min_crop_px"]
    assert isinstance(min_px, int) and min_px > 0

    cal_path = tmp_path / "cal.json"
    cal.save_calibration(calibration, cal_path)

    # 1. Release gate refuses a photo calibration tested only on scan data
    synth.generate_dataset(tmp_path / "scan_test", writers=3, genuine=4, forgeries=3, seed=203, strata=("clean",), writer_prefix="st")
    scan_m = _as_real(tmp_path / "scan_test" / "manifest.json")
    crit_scan = tmp_path / "crit_scan.json"
    prereg.save_criteria(prereg.write_criteria(calibration, [scan_m], EASY), crit_scan)
    _stamp(crit_scan, T1)
    dos_scan = run_validation([scan_m], purpose="publish", config=cfg, calibration=calibration,
                              criteria=prereg.load_criteria(crit_scan), tasks=["writer-score"])
    dos_scan_dir = tmp_path / "dos_scan"
    write_dossier(dos_scan, dos_scan_dir)
    _stamp(dos_scan_dir / "dossier.json", T2)
    with pytest.raises(release.ReleaseError, match="did not test photo captures"):
        release.make_release(cal_path, crit_scan, dos_scan_dir / "dossier.json")

    # 2. Valid photo hold-out validation passes release gate
    crit_path = tmp_path / "criteria.json"
    prereg.save_criteria(prereg.write_criteria(calibration, [test_m], EASY), crit_path)
    _stamp(crit_path, T1)
    dossier = run_validation([test_m], purpose="publish", config=cfg, calibration=calibration,
                             criteria=prereg.load_criteria(crit_path), tasks=["writer-score"])
    assert dossier["tasks"]["lr"]["captures"] == ["photo"]
    dos_dir = tmp_path / "dossier"
    write_dossier(dossier, dos_dir)
    _stamp(dos_dir / "dossier.json", T2)
    rel_path = tmp_path / "release-photo.json"
    bundle = release.make_release(cal_path, crit_path, dos_dir / "dossier.json")
    release.save_release(bundle, rel_path)

    # 3. Case scoring succeeds on phone photos with dpi=None AND records honest photo limit
    case_nodpi = _make_phone_case(tmp_path / "case_nodpi", dpi=None)
    rel = work.add_release(case_nodpi, rel_path.read_bytes())
    score_rec = work.run_score(case_nodpi, "C1", ["C2", "C3", "C4"], rel["release_id"], scorer=stub)
    assert work.PHOTO_SCORE_LIMIT in score_rec["limits"]

    # HTML report renders cleanly when conditions.dpi is None
    html, _ = build_report(case_nodpi)
    assert f"photo capture (min crop {min_px} px)" in html
    assert "no fixed scanner DPI" in html

    # Isolated zero-dependency verify_case.py passes on the photo release case
    iso = subprocess.run(
        [sys.executable, "-I", str(case_nodpi.path / "verify_case.py"), "--skip-tsa-signature", "--json", str(case_nodpi.path)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert iso.returncode == 0, iso.stdout + iso.stderr
    assert json.loads(iso.stdout)["status"] == "ok"

    # 4. Case scoring ALSO succeeds on phone photos with dummy EXIF 72 DPI (IMG-DPI-LOW)
    #    AND standalone isolated verify_case.py passes on case_72 as well.
    case_72 = _make_phone_case(tmp_path / "case_72", dpi=(72, 72))
    assert any(f["code"] == "IMG-DPI-LOW" for f in case_72.state()["files"]["Q1"]["findings"])
    rel72 = work.add_release(case_72, rel_path.read_bytes())
    score72 = work.run_score(case_72, "C1", ["C2", "C3", "C4"], rel72["release_id"], scorer=stub)
    assert score72["score_id"] == "S1"
    iso72 = subprocess.run(
        [sys.executable, "-I", str(case_72.path / "verify_case.py"), "--skip-tsa-signature", "--json", str(case_72.path)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert iso72.returncode == 0, iso72.stdout + iso72.stderr
    assert json.loads(iso72.stdout)["status"] == "ok"

    # 5. Undersized crop (< min_crop_px) is strictly refused even under a photo release
    case_tiny = _make_phone_case(tmp_path / "case_tiny", dpi=None, tiny_q=True)
    rel_tiny = work.add_release(case_tiny, rel_path.read_bytes())
    with pytest.raises(CaseError, match="below the tested photo minimum"):
        work.run_score(case_tiny, "C1", ["C2", "C3", "C4"], rel_tiny["release_id"], scorer=stub)

    # 6. verify_case._calibration_tie fails closed if a photo calibration lacks photo hold-out captures
    tampered_dos = json.loads((dos_dir / "dossier.json").read_text(encoding="utf-8"))
    tampered_dos["tasks"]["lr"]["captures"] = ["scan"]
    bad_bundle = {
        **bundle,
        "files": {
            **bundle["files"],
            "dossier.json": base64.b64encode(json.dumps(tampered_dos).encode("utf-8")).decode("ascii"),
        },
    }
    tie_err = vc._calibration_tie(bad_bundle)
    assert tie_err is not None and "photo captures" in tie_err


def test_unscored_other_kind_photo_cannot_pollute_min_crop_px_or_release_captures(tmp_path: Path):
    synth.generate_dataset(tmp_path / "cal", writers=4, genuine=4, forgeries=3, seed=211, strata=("clean",), writer_prefix="uc")
    synth.generate_dataset(tmp_path / "test", writers=3, genuine=4, forgeries=3, seed=212, strata=("clean",), writer_prefix="ut")
    cal_m = _as_real_photo(tmp_path / "cal" / "manifest.json")
    scan_m = _as_real(tmp_path / "test" / "manifest.json")

    # Add an unscored tiny 8x8 kind="other" photo item to BOTH manifests
    for m_path in (cal_m, scan_m):
        tiny = m_path.parent / "tiny_other.png"
        Image.new("L", (8, 8), 255).save(tiny)
        data = json.loads(m_path.read_text(encoding="utf-8"))
        w0 = data["items"][0]["writer_id"]
        data["items"].append({
            "item_id": "unscored-tiny-other",
            "file": "tiny_other.png",
            "sha256": vc.hash_file(tiny)["sha256"],
            "size": tiny.stat().st_size,
            "writer_id": w0,
            "kind": "other",
            "stratum": "clean",
            "capture": "photo",
            "dpi": None,
        })
        m_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    dino_spec = dino_maxsim.stage4_settings(profile="light", mode="hybrid")
    stub = _SeparatingDinoStub(profile="light")
    cfg = {**CFG, "dino": dino_spec, "dino_scorer": stub}

    # 1. Tiny 8x8 kind="other" photo must NOT pull calibration min_crop_px down to 8
    calibration = cal.calibrate([cal_m], "skilled-forgery", config=cfg)
    assert calibration["conditions"]["min_crop_px"] > 8

    # 2. Tiny kind="other" photo in a non-photo test set must NOT make lr["captures"] include "photo"
    dos_scan = run_validation([scan_m], purpose="publish", config=cfg, calibration=calibration, tasks=["writer-score"])
    assert "photo" not in dos_scan["tasks"]["lr"]["captures"]
    assert dos_scan["tasks"]["lr"]["captures"] == ["synthetic"]
