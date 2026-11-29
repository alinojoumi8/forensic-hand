# Test record: training, step 1 (a written permission for more uses)

Plan: step 1 of the training plan agreed in the session of 2026-11-28 (no plan file). It was first left out;
the user asked for it on 2026-11-29, after steps 2 and 3. Tool version 0.1.0. Python 3.14 on Windows 11.
Branch `feat/permission-record`. The tests use synthetic data: they prove the logic only.

## User journeys

1. As a validator, I want to record a written permission from the rights holder of a research-only set, so
   that the tool lets me use the set for the uses that the permission names (for example, to train), and for
   no other use.
2. As a validator, I want the record to say who gave the permission, its date and where it is kept, so that a
   reviewer can check it.
3. As a reviewer, I want every result made with the set (calibration, weights) to carry the permission, and
   the old manifest to stay as it was, so that earlier results still match the hash they name.

## Task report

| Step | Commit | Command | Result |
|---|---|---|---|
| RED | d8eeff1 | `pytest tests/test_permission.py` | 25 of 27 fail: no `license_uses` or `add_permission`, a bad permission loads, no `dataset permit` |
| GREEN | 4bd7db8 | `pytest tests/test_permission.py tests/test_datasets.py tests/test_split.py tests/test_import.py` | 108 passed |
| Docs | 1da3c07 | | README: `dataset permit` |
| Whole suite | 1da3c07 | `pytest -m "not network"` | 530 passed, 2 deselected |
| Lint | 1da3c07 | `ruff check --line-length 110 src tests` | all checks passed |
| CodeRabbit review 25 | 1da3c07 | `coderabbit review --base main --committed` | 0 findings |

## Test specification

| # | What is guaranteed | Test |
|---|---|---|
| 1 | A permission adds only the uses it names; calibrate and publish stay refused | `test_a_permission_adds_only_the_uses_it_names` |
| 2 | Without a permission, research-only data still cannot train; the refusal says how a use can be added | `test_without_a_permission_research_only_data_still_cannot_train` |
| 3 | A permission that is not a record, has missing or extra fields, no uses, unknown or repeated uses, an empty giver or reference, or a date that is not a real YYYY-MM-DD date, is refused | `test_a_permission_must_be_complete` (16 cases) |
| 4 | Permitted data can train, and the weights file records the permission | `test_permitted_data_can_train_and_the_weights_record_the_permission` |
| 5 | A permission for train does not allow calibrate | `test_a_permission_for_train_does_not_allow_calibrate` |
| 6 | A split keeps the permission in each group and reports what the licence allows | `test_a_split_keeps_the_permission_in_each_group` |
| 7 | `dataset permit` writes a new manifest with the permission; nothing else changes; the old manifest is not changed | `test_the_permit_command_writes_a_new_manifest_with_the_permission` |
| 8 | `dataset permit` never replaces a file, not even the manifest itself | `test_the_permit_command_never_replaces_a_file` |
| 9 | The new manifest must be in the same folder as the old one | `test_the_new_manifest_must_be_beside_the_old_one` |
| 10 | A manifest with a permission is not given a second one | `test_a_manifest_that_has_a_permission_is_not_given_a_second_one` |
| 11 | A bad permission writes nothing | `test_a_bad_permission_writes_nothing` |
| 12 | `dataset verify` shows the permission | `test_dataset_verify_shows_the_permission` |

## Known gaps

- The tool records where the written permission is kept. It cannot check the permission itself. The
  validator must keep it.
- The validation dossier (HTML) shows the licence class and name, not the permission. The dossier JSON, the
  calibration and the weights file record the whole licence, with the permission.
