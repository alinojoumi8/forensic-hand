"""Command line for forensic-hand. Run `fhand` with no arguments to see the commands."""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

from . import __version__, tsa, verify_case
from .calibrate import PROPOSITIONS, CalibrationError
from .case import Case, CaseError
from .checks import run_checks
from .config import DEFAULTS
from .datasets import CAPTURES, PRESETS, USES, DatasetError
from .dino_maxsim import AGGREGATIONS as DINO_AGGREGATIONS
from .dino_maxsim import DEFAULT_AGGREGATION as DINO_DEFAULT_AGGREGATION
from .dino_maxsim import DEFAULT_PROFILE as DINO_DEFAULT_PROFILE
from .dino_maxsim import PROFILES as DINO_PROFILES
from .dino_maxsim import DinoError
from .export import ExportError, export_case
from .findings import count_levels
from .ledger import LedgerError
from .prereg import DEFAULT_MARKS as PASS_MARKS
from .prereg import PreregError
from .release import ReleaseError
from .report import write_report
from .seal import SealError, create_seal, timestamp_seal
from .validation import TASKS
from .weights import WeightsError


def _say(text: str, stream=None) -> None:
    stream = stream or sys.stdout
    try:
        print(text, file=stream)
    except UnicodeEncodeError:
        print(text.encode("ascii", "backslashreplace").decode("ascii"), file=stream)


def _error(text: str) -> None:
    _say(f"error: {text}", sys.stderr)


def _add_files(case: Case, paths, role: str, signer=None, doc_date=None, note=None) -> None:
    for path in paths or []:
        record = case.add_evidence(path, role=role, signer=signer, doc_date=doc_date, note=note)
        _say(f"Added {record['id']:<4} {record['name']}  sha256 {record['sha256']}")


def _check(case: Case) -> None:
    result = run_checks(case)
    findings = list(result["case_findings"])
    for item in result["files"].values():
        findings.extend(item["findings"])
    counts = count_levels(findings)
    _say(f"Checks: {counts['warning']} warning(s), {counts['notice']} note(s), {counts['info']} info item(s)")


def _seal(case: Case, timestamp: bool, url: str) -> int:
    """Make a seal. Return 0, or 1 when the time stamp was asked for and failed."""
    seal = create_seal(case)
    _say(f"Seal {seal['seal_no']}: sha256 {seal['sha256']}")
    if not timestamp:
        _say("Time stamp: none. Nothing left this computer.")
        return 0
    try:
        stamp = timestamp_seal(case, url=url)
    except SealError as exc:
        _error(str(exc))
        _say("Time stamp: FAILED. The seal is kept. Try again later with: fhand stamp <case>")
        return 1
    _say_stamp(stamp)
    return 0


def _say_stamp(stamp: dict) -> None:
    _say(f"Time stamp: {stamp['gen_time']} from {stamp['tsa_url']} (only the seal hash was sent)")
    if stamp["signature_check"] == "ok":
        _say(f"Signature:  checked ({stamp['signature_detail']})")
    else:
        _say(f"Signature:  NOT checked: {stamp['signature_detail']}")


# ---------------------------------------------------------------- commands

def cmd_new(args) -> int:
    case = Case.create(args.case, title=args.title)
    _say(f"Case folder: {case.path}")
    return 0


def cmd_add(args) -> int:
    _add_files(Case.open(args.case), args.files, args.role, args.signer, args.date, args.note)
    return 0


def cmd_date(args) -> int:
    Case.open(args.case).annotate(args.id, doc_date=args.date)
    _say(f"{args.id}: document date is now {args.date}")
    return 0


def cmd_check(args) -> int:
    _check(Case.open(args.case))
    return 0


def cmd_seal(args) -> int:
    return _seal(Case.open(args.case), args.timestamp, args.tsa_url)


def cmd_stamp(args) -> int:
    _say_stamp(timestamp_seal(Case.open(args.case), url=args.tsa_url))
    return 0


def cmd_report(args) -> int:
    _say(f"Report: {write_report(Case.open(args.case))}")
    return 0


def cmd_verify(args) -> int:
    argv = [str(args.case)]
    if args.ca_file:
        argv += ["--ca-file", args.ca_file]
    if args.openssl:
        argv += ["--openssl", args.openssl]
    if args.skip_tsa_signature:
        argv.append("--skip-tsa-signature")
    if args.json:
        argv.append("--json")
    return verify_case.main(argv)


def cmd_export(args) -> int:
    done = export_case(Case.open(args.case), args.out)
    _say(f"Bundle: {done['path']}")
    _say(f"Files:  {done['files']}")
    _say(f"sha256: {done['sha256']}")
    return 0


def cmd_synth(args) -> int:
    from .synth import STRATA, generate_dataset

    manifest = generate_dataset(args.out, writers=args.writers, genuine=args.genuine, forgeries=args.forgeries,
                                seed=args.seed, dpi=args.dpi, strata=STRATA, writer_prefix=args.writer_prefix)
    _say(f"Synthetic dataset: {args.out}")
    _say(f"Items: {len(manifest['items'])} from {args.writers} writer(s), seed {args.seed}")
    _say("These are generated signatures. They show how a method behaves, not real error rates.")
    return 0


def cmd_dataset_verify(args) -> int:
    from .datasets import load_manifest, verify

    manifest = load_manifest(args.manifest)
    problems = verify(manifest)
    data = manifest.data
    _say(f"Dataset: {data['title']}{' (synthetic)' if data['synthetic'] else ''}")
    _say(f"Licence: {data['license']['class']}: {data['license']['name']}")
    perm = data["license"].get("permission")
    if perm:
        _say(f"Permission: {', '.join(perm['uses'])} (written permission from {perm['granted_by']}, "
             f"dated {perm['date']}; kept: {perm['reference']})")
    _say(f"Items:   {len(manifest.items)} from {len({i['writer_id'] for i in manifest.items})} writer(s)")
    _say(f"Consent: {'required, ' + str(len(data['consent']['records'])) + ' record(s)' if data['consent']['required'] else 'not required'}")
    for problem in problems:
        _say(f"PROBLEM: {problem}")
    _say("RESULT: OK" if not problems else "RESULT: PROBLEMS FOUND")
    return 0 if not problems else 1


def cmd_dataset_build(args) -> int:
    from .datasets import build_from_csv

    out = args.out or str(Path(args.folder) / "manifest.json")
    if Path(out).exists():
        raise DatasetError(f"the file exists already; choose a new name: {out}")
    manifest = build_from_csv(args.folder, args.csv, title=args.title, license_class=args.license_class,
                              license_name=args.license_name, consent_csv=args.consent, out=out,
                              license_url=args.license_url)
    _say(f"Manifest: {out}")
    _say(f"Items:    {len(manifest['items'])}")
    return 0


def cmd_dataset_import(args) -> int:
    from .datasets import build_from_names

    out = args.out or str(Path(args.folder) / "manifest.json")
    if Path(out).exists() and not args.dry_run:
        raise DatasetError(f"the file exists already; choose a new name: {out}")
    done = build_from_names(args.folder, title=args.title, license_class=args.license_class,
                            license_name=args.license_name, preset=args.preset, pattern=args.pattern,
                            genuine=args.genuine, forgery=args.forgery, out=out,   # a dry run writes nothing
                            license_url=args.license_url, dry_run=args.dry_run, capture=args.capture)
    facts = done["import"]
    _say(f"{facts['matched']} picture(s) match: {facts['writers']} writer(s), {facts['genuine_items']} genuine, "
         f"{facts['forgery_items']} skilled forgeries")
    if facts["skipped"]:
        _say(f"Left out (no match, or another kind): {facts['skipped']}, for example: "
             + ", ".join(facts["skipped_examples"]))
    if args.license_class == "research-only":
        _say("Research-only data: internal benchmarks only (validate --purpose benchmark). It can never calibrate "
             "a score or be published.")
    if args.dry_run:
        _say("Dry run: nothing was written.")
    else:
        _say(f"Manifest: {out}")
    return 0


def cmd_dataset_permit(args) -> int:
    from .datasets import add_permission, license_uses

    data = add_permission(args.manifest, args.uses, granted_by=args.granted_by, date=args.date,
                          reference=args.reference, out=args.out)
    _say(f"Permission recorded: {', '.join(data['license']['permission']['uses'])} "
         f"(from {args.granted_by}, dated {args.date})")
    _say(f"The licence now allows: {', '.join(u for u in USES if u in license_uses(data))}")
    _say(f"New manifest: {args.out}")
    _say("The old manifest is not changed. Use the new one, and keep the written permission where the record "
         "says.")
    return 0


def cmd_dataset_split(args) -> int:
    from .datasets import split_manifest

    done = split_manifest(args.manifest, seed=args.seed, test_share=args.test_share, fit_out=args.fit_out,
                          test_out=args.test_out, dry_run=args.dry_run, train_share=args.train_share,
                          train_out=args.train_out)
    train = "train" in done
    _say(f"Split with seed {done['seed']}, test share {done['test_share']}"
         + (f", train share {done['train_share']}" if train else "")
         + ". Order: the SHA-256 of '<seed>:<writer id>'" + (" ('<seed>:train:<writer id>' for train)" if train else "")
         + ", so anyone can repeat it.")
    labels = ([("train", "Train group (to train)")] if train else []) + [
        ("fit", "Fit group (to calibrate)"), ("test", "Test group (to publish)")]
    for group, label in labels:
        part = done[group]
        _say(f"{label}: {len(part['writers'])} writer(s), {part['items']} item(s) -> {part['path']}")
    if done["forced"]["fit"] or done["forced"]["test"]:
        _say(f"Placed by consent: {len(done['forced']['fit'])} writer(s) may only calibrate, "
             f"{len(done['forced']['test'])} may only publish.")
    if train and done["forced"]["train"]:
        _say(f"Placed by consent: {len(done['forced']['train'])} writer(s) may only train.")
    if done["share_note"]:
        _say(done["share_note"])
    if done["left_out"]:
        _say(f"Left out: {len(done['left_out'])} writer(s) with no genuine signature that may be used to calibrate "
             "or to publish: " + ", ".join(done["left_out"][:10]) + (" ..." if len(done["left_out"]) > 10 else ""))
    if done["people_in_both_groups"]:
        _say(f"Caution: {len(done['people_in_both_groups'])} person(s) have handwriting in both groups (for example "
             "a forger who imitated writers of both groups): " + ", ".join(done["people_in_both_groups"][:10])
             + ". The test is then not fully apart from the calibration.")
    if not all(done["license_allows"].values()):
        refused = ", ".join(p for p, ok in done["license_allows"].items() if not ok)
        _say(f"The licence ({done['license_class']}) does not allow: {refused}. "
             "Use these groups only for what it allows.")
    if args.dry_run:
        _say("Dry run: nothing was written.")
    else:
        _say(("Next: train on the train group, then calibrate on the fit group. " if train else
              "Next: calibrate on the fit group. ")
             + "Write and stamp the pass marks (prereg, stamp-file) before you open the test group.")
    return 0


def _score_config(args, calibration: dict | None = None) -> dict:
    """The config of a writer or Stage 4 DINOv2 score: known count, optional weights, and optional DINOv2 spec."""
    cfg = {**DEFAULTS, "score_min_known": args.min_known}
    if getattr(args, "weights", None):
        from .weights import load_weights, setting

        cfg["writer_weights"] = setting(load_weights(args.weights))

    dino_profile = getattr(args, "dino_profile", None)
    dino_mode = getattr(args, "dino_mode", None)
    dino_agg = getattr(args, "dino_aggregation", None)
    dino_nn_w = getattr(args, "dino_nn_weight", None)
    any_dino_opt = any(v is not None for v in (dino_mode, dino_agg, dino_nn_w))

    if dino_profile is not None:
        from . import dino_maxsim

        cfg["dino"] = dino_maxsim.stage4_settings(
            profile=dino_profile,
            mode=dino_mode or "hybrid",
            aggregation=dino_agg or DINO_DEFAULT_AGGREGATION,
            nn_weight=dino_nn_w,
        )
    elif any_dino_opt:
        raise DinoError("give --dino-profile (light or flagship) when setting --dino-mode, --dino-aggregation, or --dino-nn-weight")
    elif calibration is not None and (calibration.get("score_settings") or {}).get("dino") is not None:
        cfg["dino"] = calibration["score_settings"]["dino"]

    if cfg.get("dino") is not None:
        cfg["dino_device"] = getattr(args, "device", "auto") or "auto"
        cfg["dino_weights_dir"] = getattr(args, "weights_dir", None)
    return cfg


def cmd_weights(args) -> int:
    from .weights import save_weights, train

    if Path(args.out).exists():
        raise WeightsError(f"the file exists already; choose a new name: {args.out}")
    if args.min_known < 2:
        raise WeightsError("--min-known must be 2 or more")
    body = train(args.manifests, args.propositions, config={**DEFAULTS, "score_min_known": args.min_known},
                 strata=args.strata)
    save_weights(body, args.out)
    pairs, fit = body["data"]["pairs"], body["fit"]
    _say(f"Weights: {args.out}")
    _say(f"Propositions: {args.propositions}. Pairs: {pairs['same']} same writer, {pairs['different']} for Hd, "
         f"{len(body['data']['writers'])} writer(s). Strata: {', '.join(body['conditions']['strata'])}")
    for name, value in sorted(body["weights"].items(), key=lambda kv: (-kv[1], kv[0])):
        _say(f"  {name:<13} {value:.4f}  (equal weights: {1 / len(body['weights']):.4f})")
    _say(f"AUC on the training data itself: {fit['auc_learned']} with these weights, {fit['auc_equal']} with "
         "equal weights. Only a test on other writers says how well they work.")
    if body["status"] == "demo":
        _say("Status: demo (synthetic data). A calibration that uses these weights is a demo too.")
    _say(f"Weights hash: {body['results_sha256']}")
    _say("Next: calibrate on the fit group with --weights, then test on the test group with --weights.")
    return 0


def cmd_calibrate(args) -> int:
    from .calibrate import calibrate, save_calibration

    if Path(args.out).exists():
        raise CalibrationError(f"the file exists already; choose a new name: {args.out}")
    if args.min_known < 2:
        raise CalibrationError("--min-known must be 2 or more")
    body = calibrate(args.manifests, args.propositions, config=_score_config(args), strata=args.strata)
    save_calibration(body, args.out)
    model, pairs = body["model"], body["data"]["pairs"]
    _say(f"Calibration: {args.out}")
    _say(f"Propositions: {args.propositions}. Pairs: {pairs['same']} same writer, {pairs['different']} for Hd, "
         f"{len(body['data']['writers'])} writer(s). Strata: {', '.join(body['conditions']['strata'])}")
    _say(f"Model: log10 LR = {model['a']} x score + {model['b']}, kept between {model['lower']} and {model['upper']}")
    learned = body["score_settings"].get("writer_weights")
    if learned:
        _say(f"Score: learned weights {learned['results_sha256'][:16]}... ({learned['status']}). "
             "Test it with the same --weights.")
        if body["data"]["weights_writers_overlap"]:
            _say(f"Caution: {len(body['data']['weights_writers_overlap'])} writer(s) also trained the weights.")
    dino_ss = body["score_settings"].get("dino")
    if dino_ss:
        bw = dino_ss["blend_weights"]
        _say(f"Engine: Frozen DINOv2 MaxSim ({dino_ss['profile']} / {dino_ss['backbone']}, "
             f"mode={dino_ss['mode']}, agg={dino_ss['aggregation']}, "
             f"blend={bw['neural']:.0%}/{bw['line_quality']:.0%}/{bw['handcrafted']:.0%})")
        _say(f"Pinned digests: checkpoint {dino_ss['checkpoint_sha256'][:16]}..., "
             f"repo tree {dino_ss['repo_py_tree_sha256'][:16]}...")
    if body["status"] == "demo":
        _say("Status: demo (synthetic data). A case can never use it.")
    else:
        _say("Status: candidate. A case cannot use it until a release checks it against time stamped pass marks.")
    _say(f"Calibration hash: {body['results_sha256']}")
    return 0


def cmd_validate(args) -> int:
    from .calibrate import load_calibration
    from .prereg import load_criteria
    from .validation import run_validation, write_dossier

    if (Path(args.out) / "dossier.json").exists():
        raise DatasetError(f"a dossier exists already in {args.out}; choose a new folder")
    calibration = load_calibration(args.calibration) if args.calibration else None
    criteria = load_criteria(args.criteria) if args.criteria else None
    dossier = run_validation(args.manifests, purpose=args.purpose, blur_samples=args.blur_samples,
                             jpeg_samples=args.jpeg_samples, calibration=calibration, criteria=criteria,
                             config=_score_config(args, calibration=calibration), tasks=args.tasks)
    path = write_dossier(dossier, args.out)
    tasks = dossier["tasks"]
    if "copy-check" in tasks:
        copy = tasks["copy-check"]["all"]
        same = copy["negatives"]["same-writer"]["warning"]
        _say(f"Copy check, all strata: copies flagged {copy['positives']['warning']['rate']}, "
             f"same-writer false alarms {same['rate']} ({same['k']}/{same['n']})")
    score = tasks.get("writer-score")
    if score is None:
        pass
    elif score.get("skipped"):
        _say(f"Writer score: not measured: {score['skipped']}")
    else:
        neg = score["all"]["negatives"]
        _say(f"Writer score (raw, all strata): AUC against skilled forgeries {neg['skilled-forgery']['auc']}, "
             f"against other writers {neg['other-writer']['auc']}")
    lr = dossier["tasks"].get("lr")
    if lr and lr.get("skipped"):
        _say(f"LR: not measured: {lr['skipped']}")
    elif lr:
        mis = lr["misleading"]
        _say(f"LR ({lr['status']} calibration): Cllr {lr['cllr']} (95% by writers {lr['cllr_ci95'][0]} to "
             f"{lr['cllr_ci95'][1]}); misleading for Hp {mis['hp']['rate']}, for Hd {mis['hd']['rate']}")
        if lr["writers_overlap"]:
            _say(f"Warning: {len(lr['writers_overlap'])} writer(s) were also used to calibrate: not a fair test.")
        if lr.get("weights_writers_overlap"):
            _say(f"Warning: {len(lr['weights_writers_overlap'])} writer(s) were also used to train the weights: "
                 "not a fair test.")
    marks = dossier.get("pass_marks")
    if marks:
        failed = [r["mark"] for r in marks["results"] if not r["pass"]]
        _say("Pass marks: all passed." if marks["passed"] else f"Pass marks: FAILED: {', '.join(failed) or 'no test'}")
    _say(f"Results hash: {dossier['results_sha256']}")
    _say(f"Dossier: {path}")
    flags = [d["synthetic"] for d in dossier["datasets"]]
    if all(flags):
        _say("Synthetic data only: not error rates on real casework.")
    elif any(flags):
        _say("Real and synthetic data are mixed: the pooled numbers are not real error rates.")
    return 0


def cmd_prereg(args) -> int:
    from .calibrate import load_calibration
    from .prereg import DEFAULT_MARKS, save_criteria, write_criteria

    marks = {name: getattr(args, name) for name in DEFAULT_MARKS}
    body = write_criteria(load_calibration(args.calibration), args.test, marks, note=args.note)
    save_criteria(body, args.out)
    _say(f"Pass marks: {args.out}")
    for name, value in marks.items():
        _say(f"  {name}: {value}")
    _say("Next: time stamp this file now, before you run the test:")
    _say(f"  fhand stamp-file {args.out}")
    return 0


def cmd_stamp_file(args) -> int:
    from .prereg import stamp_file

    done = stamp_file(args.file, url=args.tsa_url)
    _say(f"Time stamp: {done['gen_time']} from {done['tsa_url']} (only the file hash was sent)")
    _say(f"Saved: {done['file']}")
    if done["signature_check"] == "ok":
        _say(f"Signature: checked ({done['signature_detail']})")
    else:
        _say(f"Signature: NOT checked: {done['signature_detail']}. A release needs a checked signature.")
    return 0


def cmd_release(args) -> int:
    from .release import make_release, save_release

    if Path(args.out).exists():
        raise ReleaseError(f"the file exists already; choose a new name: {args.out}")
    bundle = make_release(args.calibration, args.criteria, args.dossier)
    save_release(bundle, args.out)
    facts = bundle["facts"]
    _say(f"Pass marks stamped {facts['criteria_stamp']['gen_time']}; test stamped {facts['dossier_stamp']['gen_time']}")
    for r in facts["marks"]:
        _say(f"  pass  {r['text']} {r['limit']}: {r['value'] if r['value'] is not None else r.get('note')}")
    _say(f"Released: {args.out}")
    _say("A case can use this file with: fhand score <case> --release " + str(args.out))
    return 0


def cmd_score(args) -> int:
    from .work import add_release, run_score

    case = Case.open(args.case)
    try:
        raw = Path(args.release).read_bytes()
    except OSError as exc:
        raise CaseError(f"the release file cannot be read: {exc}") from exc
    rel = add_release(case, raw)
    s = run_score(case, args.questioned, args.known, rel["release_id"],
                  device=args.device, weights_dir=args.weights_dir)
    _say(f"Score {s['score_id']}: {s['questioned']} against {', '.join(s['known'])} (release {rel['release_id']})")
    if s.get("dino"):
        d = s["dino"]
        _say(f"Engine: Frozen DINOv2 MaxSim ({d['profile']} / {d['backbone']}, mode={d['mode']}, device={d['device']})")
    _say(f"Hp: {s['propositions']['hp']}")
    _say(f"Hd: {s['propositions']['hd']}")
    bound = " (held at a bound of the test data)" if s["bounded"] else ""
    _say(f"LR {s['lr_text']} (log10 {s['log10_lr']:+.2f}){bound}: {s['verbal']}")
    _say(f"Raw score {s['score']}. Pass marks stamped {rel['criteria_stamp']}; test stamped {rel['dossier_stamp']}.")
    _say("The examiner decides. The LR is one input, not a verdict. The report (section 7) lists its limits.")
    return 0


def cmd_serve(args) -> int:
    import webbrowser

    from .server import address, create_server

    try:
        server = create_server(args.case, port=args.port, host=args.host)
    except (OSError, ValueError) as exc:
        raise CaseError(f"the workbench could not start on {args.host}:{args.port}: {exc}") from exc
    url = address(server)
    if args.host == "127.0.0.1":
        _say("Workbench running on this computer only. Keep this window open; press Ctrl+C to stop.")
    else:
        _say("Workbench listening on 0.0.0.0 (for container port forwarding). Keep the host port bound to 127.0.0.1 only.")
    _say(f"Open: {url}")
    _say("The address holds a one-time key. Do not share it.")
    sys.stdout.flush()   # show the address at once, also when the output is not a terminal
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        _say("Workbench stopped.")
    finally:
        server.server_close()
    return 0


def cmd_dino_score(args) -> int:
    import json
    from PIL import Image
    from . import dino_maxsim, weights as wt

    if args.list_profiles:
        for name, prof in dino_maxsim.PROFILES.items():
            tag = " (default)" if name == dino_maxsim.DEFAULT_PROFILE else ""
            _say(f"{name}{tag}: {prof.backbone} ({prof.params_millions}M) @ {prof.height}x{prof.width}, "
                 f"layers={list(prof.layers)} — {prof.description}")
        return 0

    if not args.questioned or not args.known:
        raise DinoError("give --questioned FILE and --known FILE... (or use --list-profiles)")

    if args.min_known < 2:
        raise DinoError(f"--min-known must be 2 or more (got {args.min_known})")
    if args.nn_weight is not None and (
        not math.isfinite(args.nn_weight) or not 0.0 <= args.nn_weight <= 1.0
    ):
        raise DinoError(f"--nn-weight must be a finite number between 0 and 1 (got {args.nn_weight})")
    if len(args.known) < args.min_known:
        raise DinoError(f"the score needs {args.min_known} or more distinct known signatures; it has {len(args.known)}")
    max_knowns = 50
    if len(args.known) > max_knowns:
        raise DinoError(f"too many known signatures ({len(args.known)}); maximum is {max_knowns}")

    # Reject repeated file identities (including symlinks/hardlinks) before decoding images.
    seen_files: list[Path] = []
    q_path = Path(args.questioned)
    try:
        if not q_path.is_file():
            raise DinoError(f"signature image not found: {q_path}")
        seen_files.append(q_path.resolve())
        for k_str in args.known:
            kp = Path(k_str)
            if not kp.is_file():
                raise DinoError(f"signature image not found: {kp}")
            k_res = kp.resolve()
            if any(os.path.samefile(k_res, prev) for prev in seen_files):
                raise DinoError(f"duplicate signature image path supplied: {kp}; each reference must be a distinct file")
            seen_files.append(k_res)
    except DinoError:
        raise
    except OSError as exc:
        raise DinoError(f"cannot access signature image during input check: {exc}") from exc

    hand_weights = None
    if args.weights:
        loaded = wt.load_weights(args.weights)
        hand_weights = loaded["weights"]

    max_total_bytes = dino_maxsim.MAX_DECODED_BYTES
    retained_bytes = 0

    def _load_img(path_str: str) -> Image.Image:
        nonlocal retained_bytes
        path = Path(path_str)
        if not path.is_file():
            raise DinoError(f"signature image not found: {path}")
        try:
            with Image.open(path) as im:
                w_px, h_px = im.size
                img_bytes = dino_maxsim.estimate_decoded_bytes(w_px, h_px, im.mode)
                # Account for temporary decode + copy peak alongside already-retained images.
                if retained_bytes + 2 * img_bytes > max_total_bytes:
                    limit_mb = max_total_bytes // (1024 * 1024)
                    raise DinoError(
                        f"cumulative decoded image memory exceeds {limit_mb} MiB budget at {path}; "
                        "crop signatures tightly or compare fewer references at once"
                    )
                im.load()
                copied = im.copy()
                retained_bytes += dino_maxsim.estimate_decoded_bytes(copied.width, copied.height, copied.mode)
                return copied
        except DinoError:
            raise
        except Exception as exc:
            raise DinoError(f"cannot read signature image {path}: {exc}") from exc

    q_img = _load_img(args.questioned)
    k_imgs = [_load_img(p) for p in args.known]
    scorer = dino_maxsim.DinoScorer(
        profile=args.profile,
        device=args.device,
        weights_dir=args.weights_dir,
        local_only=True,
    )
    res = dino_maxsim.compare_images(
        q_img,
        k_imgs,
        scorer=scorer,
        mode=args.mode,
        min_known=args.min_known,
        nn_weight=args.nn_weight,
        hand_weights=hand_weights,
        aggregation=args.aggregation,
    )
    if args.json:
        _say(json.dumps(res, indent=2))
        return 0

    w = res.get("weights") or {}
    _say(f"DINOv2 MaxSim raw score: {res['score']:+.4f}  (mode: {res['mode']}, agg: {res.get('aggregation', 'mix3')}, "
         f"profile: {res['profile']} / {res['backbone']} on {res['device']})")
    _say(f"  Neural MaxSim score:   {res['neural']['score']:+.4f}  (knowns: {res['neural']['known_count']}, weight: {w.get('neural', 1.0):.0%})")
    if res.get("line_quality") is not None:
        lq = res["line_quality"]
        res_note = f"<= {lq.get('max_dim_px', 900)} px, {lq.get('resampled_count', 0)} resampled"
        _say(f"  Line-Quality (12):     {lq['score']:+.4f}  ({res_note}, weight: {w.get('line_quality', 0.0):.0%})")
        worst = sorted(lq["features"].items(), key=lambda kv: kv[1]["score"])[:3]
        cues = ", ".join(f"{k}={v['score']:+.2f}" for k, v in worst)
        _say(f"    most divergent cues: {cues}")
    if res["handcrafted"] is not None:
        _say(f"  Handcrafted 12-group:  {res['handcrafted']['score']:+.4f}  (weight: {w.get('handcrafted', 0.0):.0%})")
    for lname, info in res["neural"]["layers"].items():
        _say(f"    {lname}: dist={info['distance']:.4f}  spread={info['spread']:.4f}  log_ratio={info['log_ratio']:+.4f}  weight={info['weight']:.4f}")
    _say(f"Notice: {res['status']}")
    return 0


def cmd_intake(args) -> int:
    case = Case.create(args.case, title=args.title)
    _say(f"Case folder: {case.path}")
    _add_files(case, args.questioned, "questioned")
    _add_files(case, args.known, "known")
    _add_files(case, args.other, "other")
    _check(case)
    code = _seal(case, args.timestamp, args.tsa_url)
    _say(f"Report: {write_report(case)}")
    return code


# ---------------------------------------------------------------- parser

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fhand",
        description="Sealed intake for forensic document examination. Decision support. Not a verdict tool.",
    )
    parser.add_argument("--version", action="version", version=f"forensic-hand {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="command")

    def with_tsa(p):
        p.add_argument("--tsa-url", default=tsa.DEFAULT_TSA_URL, help="time stamp server (default: %(default)s)")

    p = sub.add_parser("intake", help="do it all: new case, add files, check, seal, report")
    p.add_argument("case", help="new, empty folder for the case")
    p.add_argument("--title", required=True)
    p.add_argument("--questioned", nargs="+", default=[], metavar="FILE", help="the item(s) in dispute")
    p.add_argument("--known", nargs="+", default=[], metavar="FILE", help="known samples of the writer")
    p.add_argument("--other", nargs="+", default=[], metavar="FILE", help="other files to keep with the case")
    p.add_argument("--timestamp", action="store_true", help="get a trusted time stamp (sends one hash out)")
    with_tsa(p)
    p.set_defaults(func=cmd_intake)

    p = sub.add_parser("new", help="make an empty case")
    p.add_argument("case")
    p.add_argument("--title", required=True)
    p.set_defaults(func=cmd_new)

    p = sub.add_parser("add", help="add file(s) to a case")
    p.add_argument("case")
    p.add_argument("files", nargs="+", metavar="FILE")
    p.add_argument("--role", required=True, choices=["questioned", "known", "other"])
    p.add_argument("--date", help="date of the document, as 2021-05-03")
    p.add_argument("--signer", help="name of the person who is said to have signed")
    p.add_argument("--note")
    p.set_defaults(func=cmd_add)

    p = sub.add_parser("date", help="set or correct the document date of an item")
    p.add_argument("case")
    p.add_argument("id", help="item id, for example K1")
    p.add_argument("date", help="as 2021-05-03")
    p.set_defaults(func=cmd_date)

    p = sub.add_parser("check", help="run the quality and PDF screens")
    p.add_argument("case")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("seal", help="seal the present state of the case")
    p.add_argument("case")
    p.add_argument("--timestamp", action="store_true", help="get a trusted time stamp (sends one hash out)")
    with_tsa(p)
    p.set_defaults(func=cmd_seal)

    p = sub.add_parser("stamp", help="get a trusted time stamp for the last seal (sends one hash out)")
    p.add_argument("case")
    with_tsa(p)
    p.set_defaults(func=cmd_stamp)

    p = sub.add_parser("report", help="write reports/report.html")
    p.add_argument("case")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("verify", help="check that nothing in the case changed")
    p.add_argument("case")
    p.add_argument("--ca-file")
    p.add_argument("--openssl")
    p.add_argument("--skip-tsa-signature", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("export", help="pack the case into one zip file for another party")
    p.add_argument("case")
    p.add_argument("out", help="name of the new zip file")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("serve", help="open the workbench in your browser (this computer only)")
    p.add_argument("case")
    p.add_argument("--host", choices=["127.0.0.1", "0.0.0.0"], default="127.0.0.1",
                   help="listen address (default: 127.0.0.1; use 0.0.0.0 only inside a container with a 127.0.0.1 port map)")
    p.add_argument("--port", type=int, default=0, help="port number (default: a free port)")
    p.add_argument("--no-browser", action="store_true", help="print the address but do not open a browser")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("synth", help="make a labelled synthetic signature dataset for validation")
    p.add_argument("out", help="new, empty folder")
    p.add_argument("--writers", type=int, default=12)
    p.add_argument("--genuine", type=int, default=4, help="genuine signatures per writer")
    p.add_argument("--forgeries", type=int, default=2, help="skilled forgeries per writer")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--writer-prefix", default="w", help="start of each writer id (default: %(default)s)")
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("dataset", help="check or build a dataset manifest")
    dsub = p.add_subparsers(dest="dataset_command", metavar="command")
    q = dsub.add_parser("verify", help="check every file of a dataset against its manifest")
    q.add_argument("manifest")
    q.set_defaults(func=cmd_dataset_verify)
    q = dsub.add_parser("build", help="make a manifest for a real collection from a CSV file")
    q.add_argument("folder", help="the folder that holds the scans")
    q.add_argument("--csv", required=True,
                   help="items CSV: file, writer_id, kind, stratum, consent_id, capture, source_item, sample")
    q.add_argument("--title", required=True)
    q.add_argument("--license-class", required=True, choices=["own", "commercial", "research-only", "unknown"])
    q.add_argument("--license-name", required=True)
    q.add_argument("--license-url")
    q.add_argument("--consent", help="consent CSV: consent_id, scopes (a;b), date, withdrawn")
    q.add_argument("--out", help="manifest file, in the folder or in a folder above it "
                                 "(default: manifest.json in the folder)")
    q.set_defaults(func=cmd_dataset_build)
    q = dsub.add_parser("import", help="make a manifest for a set whose file names say the writer and the kind")
    q.add_argument("folder", help="the folder of the set (sub-folders are read too)")
    q.add_argument("--preset", choices=list(PRESETS), help="a known layout: " + "; ".join(
        f"{k}: {v['note']}" for k, v in PRESETS.items()))
    q.add_argument("--pattern", help="regular expression for the path inside the folder (/ between folders), "
                                     "with the named groups writer and kind, and optionally set and forger")
    q.add_argument("--genuine", nargs="+", metavar="WORD", help="kind words for genuine signatures")
    q.add_argument("--forgery", nargs="+", metavar="WORD", help="kind words for skilled forgeries")
    q.add_argument("--title", required=True)
    q.add_argument("--license-class", required=True, choices=["own", "commercial", "research-only", "unknown"],
                   help="most public signature sets are research-only")
    q.add_argument("--license-name", required=True)
    q.add_argument("--license-url")
    q.add_argument("--out", help="manifest file, in the folder or in a folder above it "
                                 "(default: manifest.json in the folder)")
    q.add_argument("--capture", choices=list(CAPTURES), default="scan",
                   help="capture source of the pictures: scan or photo (default: %(default)s)")
    q.add_argument("--dry-run", action="store_true", help="show what matches; write nothing")
    q.set_defaults(func=cmd_dataset_import)
    q = dsub.add_parser("permit", help="record a written permission from the rights holder for more uses")
    q.add_argument("manifest")
    q.add_argument("--uses", nargs="+", required=True, choices=list(USES), help="the uses the permission adds")
    q.add_argument("--granted-by", required=True, help="who gave the permission (the rights holder)")
    q.add_argument("--date", required=True, help="the date of the permission, YYYY-MM-DD")
    q.add_argument("--reference", required=True,
                   help="where the written permission is kept (for example: the email, its date and sender)")
    q.add_argument("--out", required=True, help="the new manifest, in the same folder (an old file is never "
                                                "replaced)")
    q.set_defaults(func=cmd_dataset_permit)
    q = dsub.add_parser("split", help="split a collection into a fit group and a test group of writers (Stage 4)")
    q.add_argument("manifest")
    q.add_argument("--seed", type=int, required=True,
                   help="a whole number; choose it and write it down before you look at any result")
    q.add_argument("--test-share", type=float, default=0.5,
                   help="share of the writers in the test group (default: %(default)s)")
    q.add_argument("--fit-out", help="fit manifest, beside the source (default: <name>-fit.json)")
    q.add_argument("--test-out", help="test manifest, beside the source (default: <name>-test.json)")
    q.add_argument("--train-share", type=float, default=0.0,
                   help="share of the writers in a third group, to train, taken from the fit side; the test "
                        "group stays the same (default: %(default)s, no train group)")
    q.add_argument("--train-out", help="train manifest, beside the source (default: <name>-train.json)")
    q.add_argument("--dry-run", action="store_true", help="show the groups; write nothing")
    q.set_defaults(func=cmd_dataset_split)

    p = sub.add_parser("validate", help="measure the screens on labelled data and write a dossier")
    p.add_argument("manifests", nargs="+", metavar="MANIFEST")
    p.add_argument("--out", required=True, help="new folder for dossier.html and dossier.json")
    p.add_argument("--purpose", default="benchmark", choices=list(USES))
    p.add_argument("--blur-samples", type=int, default=12)
    p.add_argument("--jpeg-samples", type=int, default=12)
    p.add_argument("--calibration", help="also measure the LRs of this calibration file on the data")
    p.add_argument("--criteria", help="pass marks file (fhand prereg) to record and check in the dossier")
    p.add_argument("--min-known", type=int, default=DEFAULTS["score_min_known"],
                   help="known signatures per comparison for the raw writer score (default: %(default)s)")
    p.add_argument("--tasks", nargs="+", choices=list(TASKS), metavar="TASK",
                   help=f"run only these tasks: {', '.join(TASKS)} (default: all)")
    p.add_argument("--weights", help="score with these learned weights (the same as the calibration)")
    p.add_argument("--dino-profile", choices=sorted(DINO_PROFILES),
                   help="evaluate a Stage 4 Frozen DINOv2 profile (light or flagship)")
    p.add_argument("--dino-mode", choices=["hybrid", "neural"],
                   help="DINOv2 scoring mode for Stage 4 validation (default: hybrid)")
    p.add_argument("--dino-aggregation", choices=list(DINO_AGGREGATIONS),
                   help="DINOv2 MaxSim aggregation for Stage 4 validation (default: mix3)")
    p.add_argument("--dino-nn-weight", type=float, default=None,
                   help="override DINOv2 hybrid neural blend weight in [0, 1]")
    p.add_argument("--device", default="auto", help="compute device for DINOv2: auto, cuda, mps, or cpu")
    p.add_argument("--weights-dir", help="folder holding local DINOv2 hub repo and checkpoints")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("calibrate", help="fit the writer or DINOv2 score to a likelihood ratio (Stage 4)")
    p.add_argument("manifests", nargs="+", metavar="MANIFEST")
    p.add_argument("--propositions", required=True, choices=list(PROPOSITIONS),
                   help="what Hd is: a skilled forger, or a random other writer")
    p.add_argument("--out", required=True, help="new calibration file (JSON)")
    p.add_argument("--strata", nargs="+", help="only these conditions (default: all in the data)")
    p.add_argument("--min-known", type=int, default=DEFAULTS["score_min_known"],
                   help="known signatures per comparison (default: %(default)s)")
    p.add_argument("--weights", help="score with these learned weights (fhand weights)")
    p.add_argument("--dino-profile", choices=sorted(DINO_PROFILES),
                   help="calibrate a Stage 4 Frozen DINOv2 profile (light or flagship)")
    p.add_argument("--dino-mode", choices=["hybrid", "neural"],
                   help="DINOv2 scoring mode for calibration (default: hybrid)")
    p.add_argument("--dino-aggregation", choices=list(DINO_AGGREGATIONS),
                   help="DINOv2 MaxSim aggregation for calibration (default: mix3)")
    p.add_argument("--dino-nn-weight", type=float, default=None,
                   help="override DINOv2 hybrid neural blend weight in [0, 1]")
    p.add_argument("--device", default="auto", help="compute device for DINOv2: auto, cuda, mps, or cpu")
    p.add_argument("--weights-dir", help="folder holding local DINOv2 hub repo and checkpoints")
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("weights", help="learn one weight for each measure group of the writer score (training)")
    p.add_argument("manifests", nargs="+", metavar="MANIFEST",
                   help="the train group (dataset split --train-share); its licence and consent must allow train")
    p.add_argument("--propositions", default="skilled-forgery", choices=list(PROPOSITIONS),
                   help="the pairs for Hd to learn from (default: %(default)s)")
    p.add_argument("--out", required=True, help="new weights file (JSON)")
    p.add_argument("--strata", nargs="+", help="only these conditions (default: all in the data)")
    p.add_argument("--min-known", type=int, default=DEFAULTS["score_min_known"],
                   help="known signatures per comparison (default: %(default)s)")
    p.set_defaults(func=cmd_weights)

    p = sub.add_parser("prereg", help="write the pass marks for a calibration before its test (Stage 4)")
    p.add_argument("calibration", help="the calibration file to test")
    p.add_argument("--test", nargs="+", required=True, metavar="MANIFEST", help="the test data (not yet opened)")
    p.add_argument("--out", required=True, help="new pass marks file (JSON)")
    p.add_argument("--note", help="free text, for example who agreed the marks")
    for name, value in PASS_MARKS.items():
        p.add_argument(f"--{name.replace('_', '-')}", dest=name, type=type(value), default=value,
                       help=f"(default: {value})")
    p.set_defaults(func=cmd_prereg)

    p = sub.add_parser("stamp-file", help="get a trusted time stamp for a file (sends one hash out)")
    p.add_argument("file")
    with_tsa(p)
    p.set_defaults(func=cmd_stamp_file)

    p = sub.add_parser("release", help="check a calibration against its stamped pass marks and test (Stage 4)")
    p.add_argument("--calibration", required=True)
    p.add_argument("--criteria", required=True, help="the pass marks file; its stamp is <file>.tsr")
    p.add_argument("--dossier", required=True, help="the test dossier.json; its stamp is dossier.json.tsr")
    p.add_argument("--out", required=True, help="new release file (JSON)")
    p.set_defaults(func=cmd_release)

    p = sub.add_parser("score", help="likelihood ratio for a questioned crop (needs a released calibration)")
    p.add_argument("case")
    p.add_argument("--release", required=True, help="the release file (fhand release); it is checked again")
    p.add_argument("--questioned", required=True, metavar="CROP", help="crop of the questioned signature, e.g. C1")
    p.add_argument("--known", nargs="+", required=True, metavar="CROP", help="crops of known signatures")
    p.add_argument("--device", default="auto", help="compute device for a DINOv2 release: auto, cuda, mps, or cpu")
    p.add_argument("--weights-dir", help="folder holding local DINOv2 hub repo and checkpoints")
    p.set_defaults(func=cmd_score)

    p = sub.add_parser(
        "dino-score",
        help="raw research score using frozen multi-layer DINOv2 Ink-Patch MaxSim (optional [ml] extra)",
    )
    p.add_argument("--questioned", metavar="FILE", help="image file of the questioned signature crop")
    p.add_argument("--known", nargs="+", metavar="FILE", help="image files of known signature crops")
    p.add_argument("--profile", default=DINO_DEFAULT_PROFILE, choices=sorted(DINO_PROFILES),
                   help="model profile: light (DINOv2-Large 304M, default) or flagship (DINOv2-Giant 1.1B)")
    p.add_argument("--mode", default="hybrid", choices=["hybrid", "neural"],
                   help="hybrid (70%% DINOv2 + 20%% line-quality + 10%% handcrafted, default) or neural (100%% DINOv2)")
    p.add_argument("--aggregation", default=DINO_DEFAULT_AGGREGATION, choices=list(DINO_AGGREGATIONS),
                   help="MaxSim known aggregation: mix3 (default), mean, union_bi, or min2")
    p.add_argument("--nn-weight", type=float, default=None,
                   help="override hybrid neural blend weight in [0, 1] (default: 0.70)")
    p.add_argument("--weights", help="optional handcrafted weights JSON (fhand weights) for hybrid mode")
    p.add_argument("--min-known", type=int, default=DEFAULTS["score_min_known"],
                   help="minimum known signatures required (default: %(default)s)")
    p.add_argument("--device", default="auto", help="compute device: auto, cuda, mps, or cpu (default: %(default)s)")
    p.add_argument("--weights-dir", help="folder holding local DINOv2 hub repo and checkpoints")
    p.add_argument("--local-only", action="store_true",
                   help="strictly offline mode (always enabled; kept for CLI compatibility)")
    p.add_argument("--list-profiles", action="store_true", help="show available DINOv2 profiles and exit")
    p.add_argument("--json", action="store_true", help="print full JSON output")
    p.set_defaults(func=cmd_dino_score)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    try:
        return args.func(args)
    except (CaseError, ExportError, LedgerError, DatasetError, CalibrationError, PreregError, ReleaseError,
            WeightsError, DinoError) as exc:
        _error(str(exc))
        return 2
    except SealError as exc:
        _error(str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
