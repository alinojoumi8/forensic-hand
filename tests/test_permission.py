"""A written permission from the rights holder adds uses to a licence (training, step 1).

Most public signature sets are research-only: they may benchmark, but never calibrate, train or publish. A
rights holder can give written permission for more. The manifest then records that permission: the uses it
adds, who gave it, its date, and where it is kept. The data here is synthetic. It proves the logic only.
"""

from __future__ import annotations

import json

import pytest
from test_datasets import _manifest

from forensic_hand import calibrate as cal
from forensic_hand import datasets as ds
from forensic_hand import synth
from forensic_hand import weights as wt
from forensic_hand.cli import main
from forensic_hand.config import DEFAULTS
from forensic_hand.datasets import DatasetError

CFG = {**DEFAULTS, "score_min_known": 3}
PERMISSION = {"uses": ["train"], "granted_by": "The rights holder of the test set", "date": "2026-11-20",
              "reference": "approval email of 2026-11-20, kept by the validator"}


def _with(path, permission, license_class=None):
    data = json.loads(path.read_text(encoding="utf-8"))
    if license_class:
        data["license"]["class"] = license_class
    data["license"]["permission"] = permission
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _synthetic(folder, seed, writers=4, permission=PERMISSION):
    synth.generate_dataset(folder, writers=writers, genuine=4, forgeries=1, seed=seed, strata=("clean",))
    return _with(folder / "manifest.json", permission, license_class="research-only")


# ---------------------------------------------------------------- the gate

def test_a_permission_adds_only_the_uses_it_names(tmp_path):
    manifest = ds.load_manifest(_with(_manifest(tmp_path, license_class="research-only"), PERMISSION))
    ds.require_use(manifest, "benchmark")
    ds.require_use(manifest, "train")
    for purpose in ("calibrate", "publish"):
        with pytest.raises(DatasetError, match=purpose):
            ds.require_use(manifest, purpose)
    assert ds.license_uses(manifest.data) == {"benchmark", "train"}


def test_without_a_permission_research_only_data_still_cannot_train(tmp_path):
    manifest = ds.load_manifest(_manifest(tmp_path, license_class="research-only"))
    assert ds.license_uses(manifest.data) == {"benchmark"}
    with pytest.raises(DatasetError, match="permission"):      # the refusal says how a use can be added
        ds.require_use(manifest, "train")


@pytest.mark.parametrize("bad", [
    None, "yes", [], {**PERMISSION, "uses": []}, {**PERMISSION, "uses": ["sell"]}, {**PERMISSION, "uses": "train"},
    {**PERMISSION, "uses": ["train", "train"]}, {**PERMISSION, "granted_by": ""}, {**PERMISSION, "granted_by": "  "},
    {**PERMISSION, "granted_by": 7}, {**PERMISSION, "reference": ""}, {**PERMISSION, "date": "2026-13-01"},
    {**PERMISSION, "date": "20 Nov 2026"}, {**PERMISSION, "date": 20261120},
    {k: v for k, v in PERMISSION.items() if k != "reference"}, {**PERMISSION, "note": "extra"},
])
def test_a_permission_must_be_complete(tmp_path, bad):
    with pytest.raises(DatasetError, match="permission"):
        ds.load_manifest(_with(_manifest(tmp_path, license_class="research-only"), bad))


# ---------------------------------------------------------------- the permission in use

def test_permitted_data_can_train_and_the_weights_record_the_permission(tmp_path):
    body = wt.train([_synthetic(tmp_path, 79)], "other-writer", config=CFG)
    assert body["data"]["datasets"][0]["license"]["permission"] == PERMISSION


def test_a_permission_for_train_does_not_allow_calibrate(tmp_path):
    with pytest.raises(DatasetError, match="calibrate"):
        cal.calibrate([_synthetic(tmp_path, 80)], "other-writer", config=CFG)


def test_a_split_keeps_the_permission_in_each_group(tmp_path):
    done = ds.split_manifest(_synthetic(tmp_path, 81, writers=8), seed=7, test_share=0.5, train_share=0.25)
    assert done["license_allows"] == {"train": True, "calibrate": False, "publish": False}
    for group in ("train", "fit", "test"):
        assert ds.load_manifest(done[group]["path"]).data["license"]["permission"] == PERMISSION


# ---------------------------------------------------------------- the permit command

def _permit_args(path, out, uses=("train",)):
    return ["dataset", "permit", str(path), "--uses", *uses, "--granted-by", PERMISSION["granted_by"],
            "--date", PERMISSION["date"], "--reference", PERMISSION["reference"], "--out", str(out)]


def test_the_permit_command_writes_a_new_manifest_with_the_permission(tmp_path, capsys):
    path = _manifest(tmp_path, license_class="research-only")
    before = path.read_bytes()
    out = path.parent / "manifest-permitted.json"
    assert main(_permit_args(path, out)) == 0
    new = ds.load_manifest(out)
    assert new.data["license"]["permission"] == PERMISSION and ds.verify(new) == []
    old = json.loads(before.decode("utf-8"))
    assert {k: v for k, v in new.data.items() if k != "license"} == {k: v for k, v in old.items() if k != "license"}
    assert {k: v for k, v in new.data["license"].items() if k != "permission"} == old["license"]
    assert path.read_bytes() == before                        # the old manifest is not changed
    said = capsys.readouterr().out
    assert "train" in said and str(out) in said


def test_the_permit_command_never_replaces_a_file(tmp_path):
    path = _manifest(tmp_path, license_class="research-only")
    out = path.parent / "taken.json"
    out.write_text("keep me", encoding="utf-8")
    assert main(_permit_args(path, out)) != 0
    assert out.read_text(encoding="utf-8") == "keep me"
    assert main(_permit_args(path, path)) != 0                # not even the manifest itself


def test_the_new_manifest_must_be_beside_the_old_one(tmp_path):
    # The file paths in a manifest start from its own folder: in another folder it cannot find the pictures.
    path = _manifest(tmp_path, license_class="research-only")
    other = tmp_path / "elsewhere"
    other.mkdir()
    with pytest.raises(DatasetError, match="same folder"):
        ds.add_permission(path, ["train"], PERMISSION["granted_by"], PERMISSION["date"], PERMISSION["reference"],
                          out=other / "m.json")
    assert not (other / "m.json").exists()


def test_a_manifest_that_has_a_permission_is_not_given_a_second_one(tmp_path):
    path = _with(_manifest(tmp_path, license_class="research-only"), PERMISSION)
    with pytest.raises(DatasetError, match="already"):
        ds.add_permission(path, ["calibrate"], "someone", "2026-11-21", "another email", out=path.parent / "m2.json")
    assert not (path.parent / "m2.json").exists()


def test_a_bad_permission_writes_nothing(tmp_path):
    path = _manifest(tmp_path, license_class="research-only")
    out = path.parent / "m.json"
    with pytest.raises(DatasetError, match="permission"):
        ds.add_permission(path, ["train"], "someone", "next week", "an email", out=out)
    assert not out.exists()


def test_dataset_verify_shows_the_permission(tmp_path, capsys):
    path = _with(_manifest(tmp_path, license_class="research-only"), PERMISSION)
    assert main(["dataset", "verify", str(path)]) == 0
    said = capsys.readouterr().out
    assert "Permission: train" in said and PERMISSION["granted_by"] in said and PERMISSION["date"] in said
