# Test record: training, steps 2 and 3 (a train group and learned weights)

Plan: steps 2 and 3 of the training plan agreed in the session of 2026-11-28 (no plan file). Step 1 (a
permission record for research-only sets) was left out at the user's request, so the licence gate still
refuses `train` for research-only sets. Tool version 0.1.0. Python 3.14 on Windows 11. Branch
`feat/train-weights`. The unit tests use synthetic data: they prove the logic, not anything about real
signatures.

## User journeys

1. As a validator, I want a third group of writers to train on, made from the fit side, so that the test
   group that was made before any training stays the test group.
2. As a validator, I want to learn one weight for each measure group of the writer score, so that the
   measures that separate the propositions count more, while each measure and its weight stay visible.
3. As a validator, I want a calibration and its test to use exactly the weights that were learned, and to be
   warned (and a release to refuse) when a test writer also trained the weights, so that the test is fair.
4. As an examiner, I want a case to score with the weights that its released calibration names, so that the
   LR in my case comes from the same score that was tested.

## Task report

| Step | Commit | Command | Result |
|---|---|---|---|
| RED: train group | f98dacd | `pytest tests/test_split.py` | 11 new tests fail: `split_manifest` has no `train_share`, the command has no `--train-share` |
| GREEN: train group | 164c68c | `pytest tests/test_split.py`; whole suite | 32 passed; 477 passed |
| RED: weights | ebb79f7 | `pytest tests/test_weights.py` | `ImportError: cannot import name 'weights'` |
| GREEN: weights | 969c489 | `pytest tests/test_weights.py`; whole suite | 23 passed; 500 passed |
| RED: CodeRabbit review 22 | b5358d1 | `pytest tests/test_weights.py -k questioned_one` | fails: `'w004' in ['w001', 'w002', 'w003']` |
| GREEN: CodeRabbit review 22 | 144f704 | `pytest tests/test_weights.py tests/test_split.py tests/test_calibrate.py` | 88 passed |
| RED: CodeRabbit review 23 | ba05a1e | `pytest tests/test_weights.py -k "questioned or known_writers"` | 2 fail: the refusal says "from 2 writer(s)" with 1 known writer; the overlap is `[]`, not `['w004']` |
| GREEN: CodeRabbit review 23 | 4faa867 | `pytest tests/test_weights.py tests/test_calibrate.py tests/test_split.py tests/test_release.py`; whole suite | 114 passed; 503 passed |
| Coverage | 144f704 | `pytest --cov=forensic_hand` (whole suite) | 501 passed; `weights.py` 89%, `writer.py` 98%, `datasets.py` 92%, `calibrate.py` 96%, `validation.py` 99%, total 91% |
| Lint | | `ruff check --line-length 110 src tests` | all checks passed |

## Test specification

| # | What is guaranteed | Test |
|---|---|---|
| 1 | A train share makes a third group; no writer is in two groups; each item goes with its writer | `test_a_train_share_makes_a_third_group_with_no_writer_in_two_groups` |
| 2 | Adding a train group does not change the test group (3 seeds) | `test_the_test_group_stays_the_same_when_a_train_group_is_added` |
| 3 | The train group comes from the fit side, in the order of SHA-256 of `<seed>:train:<writer id>` | `test_the_train_group_comes_from_the_fit_side_in_a_seeded_order` |
| 4 | Consent decides first: train-only writers join the train group; writers without train consent never do | `test_consent_decides_who_may_train` |
| 5 | People in two of the three groups (forgers) are reported | `test_people_in_two_of_the_three_groups_are_reported` |
| 6 | Shares that leave no fit group, or a bad train share, are refused | `test_shares_that_leave_no_fit_group_are_refused` |
| 7 | Without a train share the split is as before | `test_without_a_train_share_there_is_no_train_group` and the 21 earlier split tests |
| 8 | The split command makes the train group and says so | `test_the_split_command_makes_a_train_group` |
| 9 | Without weights the score is as before; equal weights give the plain score; one weight gives that group alone | `test_without_weights_the_score_is_as_before`, `test_equal_weights_give_the_plain_score`, `test_all_the_weight_on_one_group_gives_that_group_alone` |
| 10 | Missing, extra, negative, NaN, text weights, or weights that do not add up to 1, are refused | `test_bad_weights_are_refused` |
| 11 | The fit puts the weight on the group that separates, and gives the same weights each time | `test_the_fit_puts_the_weight_on_the_group_that_separates` |
| 12 | A group that points the wrong way gets weight 0 | `test_a_group_that_points_the_wrong_way_gets_no_weight` |
| 13 | Data where no group separates is refused; the fit needs one value for each group | `test_data_where_no_group_separates_is_refused`, `test_the_fit_needs_one_value_for_each_group` |
| 14 | Weights on synthetic data are a demo; the file records the data, writers, pairs and fit | `test_weights_on_synthetic_data_are_a_demo_and_record_what_they_learned_from` |
| 15 | The same data gives the same weights file (hash) | `test_the_same_data_gives_the_same_weights_file` |
| 16 | Research-only data cannot train | `test_research_only_data_cannot_train` |
| 17 | A weights file is never replaced, and a changed one is refused | `test_a_weights_file_is_never_replaced_and_a_changed_one_is_refused` |
| 18 | The writer of a questioned signature in other-writer pairs counts as a writer who trained | `test_a_writer_whose_signature_was_only_a_questioned_one_is_recorded` |
| 18a | The refusal to train counts known writers | `test_too_few_known_writers_are_counted_as_known_writers` |
| 18b | A test writer who gave only a questioned signature and also trained the weights is reported | `test_a_test_writer_who_gave_only_a_questioned_signature_is_reported` |
| 19 | A calibration records its weights and refuses a score made without them, and the other way round | `test_a_calibration_records_its_weights_and_refuses_a_score_without_them` |
| 20 | Demo weights make a demo calibration, even on real data | `test_demo_weights_make_a_demo_calibration_even_on_real_data` |
| 21 | The test reports writers who also trained the weights | `test_the_test_reports_writers_who_also_trained_the_weights` |
| 22 | A release refuses a test on writers who trained the weights | `test_a_release_refuses_a_test_on_writers_who_trained_the_weights` |
| 23 | A case scores with the weights of its release, and each group shows its weight | `test_a_case_scores_with_the_weights_of_its_release` |
| 24 | The weights, calibrate and validate commands work together; a test without the weights is refused | `test_the_weights_calibrate_and_validate_commands` |

## Real-data check (SOHI, CC BY 4.0, Mendeley Data DOI 10.17632/mvdb8by7yv.1)

This is a benchmark, not a release: no pass marks were stamped first, and the SOHI test group was used before
(the earlier LR test). It was not used to train or to calibrate here.

- `fhand dataset split manifest-sohi.json --seed 20261127 --test-share 0.5 --train-share 0.25`: train 30
  writers, fit 32, test 61. The test group is the same as the earlier SOHI test group: the same writers and
  the same picture hashes.
- `fhand weights manifest-sohi-3-train.json --propositions skilled-forgery`: 480 same-writer and 480
  skilled-forgery pairs. Largest weights: directions 0.42, columns 0.18, layout 0.14. Four groups got 0
  (parts, roughness, rows, stroke_width). On the training writers: AUC 0.934, against 0.866 with equal weights.
- On the 61 test writers, both scores calibrated on the same 32 fit writers:

| | Equal weights | Learned weights |
|---|---|---|
| AUC, skilled forgery | 0.865 | 0.904 |
| AUC, other writer | 0.966 | 0.985 |
| Cllr (95% by writers) | 0.681 (0.619 to 0.747) | 0.575 (0.510 to 0.645) |
| Cllr min | 0.646 | 0.546 |
| Misleading for Hp | 17.6% | 15.2% |
| Misleading for Hd | 24.5% | 20.4% |

Neither passes the proposed pass marks (Cllr 0.5, misleading for Hd 5%). Tests on other collections were run
as internal benchmarks only; their results stay local (research-only licences).

## CodeRabbit review 22

| # | Finding | Outcome |
|---|---|---|
| 1 | Does `verify_case.py` recompute the score with the weights? | No change: the checker recomputes only the LR from the recorded score (arithmetic); it never measures crops |
| 2 | A writer whose signature was only a questioned one (other-writer pairs) is missing from the weights file | Fixed (144f704): the file records the writers of the questioned signatures too |
| 3 | The tamper test swaps two weights that may be equal | Fixed (b5358d1): the test moves weight from the largest to the smallest |
| 4 | Forgers in the consent test have no train consent | No change: forger consent is checked when the items are used (`usable_items`), as for the fit and test groups |

## CodeRabbit review 23 (the fix and the docs above)

| # | Finding | Outcome |
|---|---|---|
| 1 | The refusal to train reports all writers but counts known writers | Fixed (4faa867): it says "known writer(s)" |
| 2 | The test checks only known test writers for an overlap with the weights | Fixed (4faa867): the LR test checks the writers of questioned signatures too, for the calibration and for the weights |

## Known gaps

- The calibration records only the known writers (`data.writers`), as before. In other-writer pairs the
  writers of the questioned signatures are not in that list. This was already so before this branch. The test
  side now checks all its writers against that list.
- Weights learned on one collection may learn that collection (its forgers, pens and scans). A test on a
  collection that was left out of training is needed before weights are used for a new collection.
- Research-only sets cannot train until a permission record exists (step 1, left out).
