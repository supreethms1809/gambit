# Progress

This file tracks the decomposition paper from 2026-10-14 on. The method is `FORMULATION_DECOMPOSITION.md`. The evaluation is `EVAL_PLAN.md`, headed by section 13. The shift game is a separate paper (`SHIFT_EVAL_PLAN.md`). Its runs are tracked under "Shift paper" below.

History before 2026-10-14 is not carried forward. That covers the contrast-game route, gate G1, the D2 fix and the fractional-mask test. It is in git: `git show 62aecf6:docs/paper/PROGRESS.md`. The earlier method is on tag `framing-v1`.

**How to use this file.** At the end of every session:
- update "Next session";
- list every running job with its PID, command and log;
- tick the plan;
- add a dated line to the log, newest first.

Results are not typed here. Name the command and the records it read.

## Next session

The shift plan is frozen on 2026-12-26, tag `shift-eval-plan-frozen`. Stanford Dogs is left out of this test read. The test queue is 40 cells: Waterbirds, ImageNet-9, planted-patch, and ColoredMNIST, both backbones, seeds 0–4, two large cells at once.

- Test command: `PYTHONPATH=. /home/sureshm/anaconda3/envs/gambitEnv/bin/python -u scripts/launch_runs.py --phases shift-test --datasets waterbirds,imagenet9,planted_patch,colored_mnist --final --config-hash 291bd2d48c5502e4 --keep-going`
- Launcher PID 2466298. Log: `results/paper/logs/launch_shift_test_9e577f3d.log`. Cell logs: `results/paper/logs/runs/`.
- First cells: planted-patch ViT-B/16 seed 0 PID 2466370, planted-patch ResNet-50 seed 0 PID 2466373, Waterbirds ViT-B/16 seed 0 PID 2466376, Waterbirds ResNet-50 seed 0 PID 2466379.
- Records: `results/paper/cells/test/shift/`. Stamp `9e577f3d` / `38f5d7c0`. The seven cells at `7594e1bc` are archived in `results/archive/2026-12-28-shift-test-7594e1bc/` and do not count.
- Do not edit `SHIFT_EVAL_PLAN.md` after the freeze tag.
- 2026-12-28: ImageNet-9 test loader committed at `2bce40a`. `split=test` reads `bg_challenge`. Method hash is `9e577f3d`. The 40-cell test queue was restarted.
- Writing notes: `docs/paper/SHIFT_PAPER_NOTES.md`. Those notes are the confirmatory **val** read at `7594e1bc`. They are not the test read. Do not type result numbers.

**Where the shift paper reads records.** Count a cell only when `summary.json` carries the hash named here. A path alone is not enough: the live test directory still holds leftover `7594e1bc` files until the new queue overwrites each cell.

| Use | Path | Hash that counts | Do not use |
|---|---|---|---|
| Paper test read | `results/paper/cells/test/shift/<dataset>/<backbone>/seed<k>/` | `9e577f3d` / `38f5d7c0`, `--final`, config `291bd2d48c5502e4` | Any `7594e1bc` file in that directory; `results/archive/2026-12-28-shift-test-7594e1bc/` |
| Confirmatory val | `results/paper/cells/val/shift/` | `7594e1bc` / `38f5d7c0`, seeds 1–3 | Seed 0 (development), seed 4 (stopped), Stanford Dogs |
| Gate | `results/paper/gate_shift/` | `7594e1bc` | |
| Old incomplete test read | `results/archive/2026-12-28-shift-test-7594e1bc/` | none | Paper tables |
| Test queue log | `results/paper/logs/launch_shift_test_9e577f3d.log` | | `results/paper/logs/launch_shift_test.log` (the stopped `7594e1bc` queue) |
| Done markers | `results/paper/cells/_markers/test/shift-test__*.done` | second line starts with `9e577f3d` | |

Datasets on the test read: Waterbirds, ImageNet-9, planted-patch, ColoredMNIST. Stanford Dogs is out.
- The decomposition plan stays frozen (`EVAL_PLAN.md` 13.10, tag `eval-plan-frozen`).

The decomposition test read, as launched on 2026-10-27:
- **The plan is frozen** (2026-10-27, `EVAL_PLAN.md` 13.10, tag `eval-plan-frozen`). The user signed off 13.9.
- **The test read finished** 2026-10-28: `scripts/launch_partition_test.py`, 150 cells, config hash `291bd2d48c5502e4`, method `f9a6e7ed`.
  - Log: `results/paper/logs/launch_test.log`. Per-cell logs: `results/paper/logs/test/`.
  - Records: `results/paper/cells/test/partition/` and `results/paper/csci/vit_grid7/test/partition/`.
- **The read-out has been run** (`EVAL_PLAN.md` 13.13): `results/paper/analysis/tests_test/`. The val run is in `results/paper/analysis/tests_val/`.
- **The search tests S1–S3** were declared in `EVAL_PLAN.md` 13.11 on 2026-10-27, before any test record was read. The user also confirmed the pooled reading of the ceiling check.
- **The paper's CDEA row is `cdea@lr0.05_t50`** (13.10 selection). The best rule row is `subtract`. The ablations are compared with the default `cdea` from the same cell (13.12).
- **Test record layout differs from val.** On test, `occlusion_onesided` and the ViT-B/16 adjacent cells at 14×14 sit inside `results/paper/cells/test/partition/`, not in `csci/fair` or `csci/vit_adjacent`. The 7×7 cells are in `results/paper/csci/vit_grid7/test/partition/`. Point `tools/paper_numbers.py --split test` at these roots.
- **Re-check after the test read:**
  - the D1″a lower bound (val −0.0186 against −0.02);
  - "right on exactly the same squares" (adjacent: CDEA and `occlusion_onesided` labels identical on val);
  - the ViT-B/16 7×7 sentences;
  - S1–S3 (13.11);
  - the ρ sentence, which stays a val result, since ρ is not run on test.

## Current state, 2026-10-14

- **Code.** Method hash `eea2f74d`, knobs hash `38f5d7c0` (2026-10-21, `main` at `ee8d70c`, the one-sided cell penalty). Before that it was `4a716ca7` (the partition merge and the ROAD polish), then `d69b1ac6`, then `11bdeb54`. On 2026-10-14 it moved from `a5deb9fe` to `8486647c` (the shift-game commits), then to `11bdeb54` (the built-in input convention). See the log.
  - The 2026-10-20 fixes change scores: ROAD's fill, the shift random floor and `extremal_shift`. Rows written at `11bdeb54` are not comparable.
  - The decomposition game did not change. A CPU smoke cell at all three hashes gives identical rows, every column except the hash (7 core methods, 28 rows).
  - The input convention is built in (`models.wrapper.INPUT_CONVENTION = "imagenet"`). No file is read, and every paper checkpoint name is unchanged.
  - On `main`: the decomposition method, its runner (`paper_run.py --game decomposition`) and the planted-pair dataset with `verify_roles`.
  - Also on `main`: `scripts/decomp_readout.py` (RR, val-only selection, the candidate ranking and family D-T statistics) and D2/D8/D9 in `scripts/check_degenerate.py`.
- **Tags.** `framing-v1` and `decomp-declared` (on `80caf2a`) exist. `eval-plan-frozen`, `g0-baselines` and `final-runs` do not.
- **Formulation.** `FORMULATION_DECOMPOSITION.md` is version 2, a DRAFT written on 2026-10-20 and not signed off. It is implemented on branch `paper/decomp-partition` (not merged; method hash there `251951b4`), with two changes made after the first dev read: the polish (section 4.4) and the ∅ rule (section 6.4). `main` implements version 1 (tag `decomp-declared`). See plan R and open decision 9.
- **Plan.** `EVAL_PLAN.md` is not frozen, and the test split is locked. Section 13.4 reads "signed off" and is tagged, but the user asked to keep it a draft (open decision 1).
- **Checkpoints** (on the GH200).

  | Set | State |
  |---|---|
  | Natural datasets, seed 0 | 7 contrastive probes on both backbones; ImageNet uses torchvision weights |
  | Natural datasets, seed 1 | 7 contrastive probes on both backbones, from the seed-1 chain pinned at `cf07ac2` |
  | Natural datasets, seeds 2–4 | not trained; the launcher trains each one before the first cell that needs it |
  | Planted pairs, ResNet-50, seeds 0–4 | trained 2026-10-14; best val balanced accuracy 0.986–0.987 |
  | Planted pairs, ViT-B/16, seeds 0–4 | training started 2026-10-14 01:13 UTC |

- **Records.** A record counts only when its hashes match the tree.

  | Where | What | Counts on `main` |
  |---|---|---|
  | `results/paper/cells/val/decomposition/`, `.../shift/` | Written by `scripts/launch_runs.py` from now on | yes, when the hash matches |
  | `results/paper/gate_shift/` | The shift gate cells, written by the `shift-gate` phase | yes, when the hash matches |
  | `results/paper/decomp_dev/` | The first dev and planted ResNet-50 val cells | no. Written at `a5deb9fe` and rerun at the current hash by user decision (2026-10-14); kept, not scored |
  | `results/paper/cells/val/contrastive/` | The contrast-game seed-0 chain, stopped at 10 of 24 units | no, `9d84e7f2` |
  | `results/paper/runs/`, `results/paper/superseded/`, `results/paper/cdea_*` | Earlier objectives and diagnostics | no, never scored |

## Running

Last recorded on 2026-12-28. Method hash at the tree is `9e577f3d`. Knobs hash `38f5d7c0`. `8425b129` is accepted as equivalent for the decomposition readouts (`scripts/equivalent_hashes.json`). **Every result path, with its state, is in `results/paper/RESULTS_MANIFEST.md`.**
- **Shift test read, Dogs left out.** Launcher PID 2466298, started 2026-12-28. Two large cells at once; small cells may fill idle slots. `--final`. Config hash `291bd2d48c5502e4`. Stamp `9e577f3d` / `38f5d7c0`.
  - Command: `PYTHONPATH=. /home/sureshm/anaconda3/envs/gambitEnv/bin/python -u scripts/launch_runs.py --phases shift-test --datasets waterbirds,imagenet9,planted_patch,colored_mnist --final --config-hash 291bd2d48c5502e4 --keep-going`
  - Log: `results/paper/logs/launch_shift_test_9e577f3d.log`. Cell logs: `results/paper/logs/runs/`.
  - First cells: planted-patch ViT-B/16 seed 0 PID 2466370, planted-patch ResNet-50 seed 0 PID 2466373, Waterbirds ViT-B/16 seed 0 PID 2466376, Waterbirds ResNet-50 seed 0 PID 2466379.
  - The seven cells at `7594e1bc` are archived at `results/archive/2026-12-28-shift-test-7594e1bc/` and do not count.
  - Paper test records are only `results/paper/cells/test/shift/` at `9e577f3d`. Until a cell is overwritten, that directory can still hold a leftover `7594e1bc` summary. Check the hash.
- The Dogs seed-0 val cells at n = 200 and n = 64 were stopped on 2026-12-26 and wrote no records.
- The seed-4 val queue was stopped on 2026-12-25. Seeds 1–3 are the confirmatory val read.
- The 2026-12-09 queue finished 13 cells at the same stamp. Stanford Dogs ResNet-50 seed 0 was skipped and is not in this queue.
  - Command (resumes; skips a cell whose marker matches this stamp): `PYTHONPATH=. /home/sureshm/anaconda3/envs/gambitEnv/bin/python -u scripts/launch_runs.py --phases shift-gate,shift-val --keep-going --skip shift-val__val_shift_stanford_dogs_resnet50_seed0`
  - Log: `results/paper/logs/launch_shift.log`. Cell logs: `results/paper/logs/runs/`.
  - First four cells: planted-patch ViT-B/16 seed 0 (pid 3431701), planted-patch gate ResNet-50 seed 0 (pid 3431704), planted-patch ResNet-50 seed 0 (pid 3431707), Waterbirds ResNet-50 seed 0 (pid 3431710).
- The decomposition queues in the entries below have finished. See the manifest. Do not resume them.

(Earlier entries of this section follow.)

- **31-cell partition val rerun, chained after the 7×7 queue.** PID 2854449 (`results/paper/logs/launch_rerun_after_grid7.sh`). When `launch_vit_grid7.py` exits, it checks that the tree is still at `8425b129` and then runs `launch_partition_queue.py`, rewriting `results/paper/cells/val/partition/` cell by cell. Log: `results/paper/logs/launch_partition.log`. The `a2e2066b` cells were copied first to `results/archive/2026-10-24-partition-a2e2066b/` (verified identical).
- **Every result path is listed in `results/paper/RESULTS_MANIFEST.md`.** Update it with each launch; the export zip is built from it.
- **ViT-B/16 on a 7×7 grid (option 3), waiting on the two queues below.** PID 2841992. 13 val cells: planted_pair seeds 0–4 (n = 200) and the 8 natural datasets, seed 0 (n = 64). Core rows, `occlusion_onesided`, DA16; ROAD and blur; no candidates. Two cells at a time. Records: `results/paper/csci/vit_grid7/`. The `grid` record column reads `7x7`.
  - Command: `PYTHONPATH=. /home/sureshm/anaconda3/envs/gambitEnv/bin/python -u results/paper/logs/launch_vit_grid7.py`
  - Log: `results/paper/logs/launch_vit_grid7.log`. Cell logs: `results/paper/logs/vit_grid7/`.
  - `--grid 7` makes each unit 2×2 tokens (32 px), the unit side of ResNet-50, so a planted patch is one unit. Blur's sigma follows the unit side, and the null is exact (it uses the size grid only above 49 units).
- **CSCI val queue, waiting on the training below.** PID 2666886. It starts when `launch_paper_training.py` exits. 40 val cells, then the model table and one adjacent example image. No `--final`. Test split not read. Records under `results/paper/csci/` (`fair/`, `vit_da16/`, `rho0.3/`, `rho0.7/`).
  - Command: `PYTHONPATH=. python -u results/paper/logs/launch_csci_val.py`
  - Log: `results/paper/logs/launch_csci_val.log`. Cell logs: `results/paper/logs/csci/`.
  - Two ViT and two ResNet cells at a time. `gambitEnv`.
- **Checkpoint training, seeds 1–4.** Launcher PID 2568743, 6 cells at a time, `gambitEnv`. Trains every missing paper checkpoint for seeds 1–4: the 7 contrastive probes × 2 backbones for seeds 2–4 (42) and the shift fine-tunes still missing for seeds 1–4 (30). Existing checkpoints are reused, not retrained. Planted pairs are complete for seeds 0–4.
  - Command: `PYTHONPATH=. /home/sureshm/anaconda3/envs/gambitEnv/bin/python -u scripts/launch_paper_training.py --seeds 1,2,3,4 --jobs 6`
  - Log: `results/paper/logs/train_seeds1-4.log`. Cell logs and done markers: `results/paper/logs/train/`. Checkpoints: `results/paper/checkpoints/` (a link to `results/paper/run_8486647c/checkpoints/`).
  - The training code at HEAD matches the seed-1 chain at `cf07ac2` in what it trains: the same backbone builder, ImageNet input convention and dataset arguments (the changes since are module moves).
- **Partition val queue: finished** 2026-10-23 12:32, 31 of 31 cells, 0 failed.
- (Was) **Partition val queue, rerun at the shared-rule hash.** Launcher PID 1737802 (relaunched 2026-10-22 23:45 in `gambitEnv`). 31 cells: the 26 of the last queue plus `adjacent-val` (`planted_pair_adjacent`, ResNet-50, seeds 0–4, n = 200). The ResNet dev, planted and adjacent cells run DA3, DA8, DA10–DA16. Val only. No `--final`.
  - Command: `PYTHONPATH=. /home/sureshm/anaconda3/envs/gambitEnv/bin/python -u results/paper/logs/launch_partition_queue.py`. Use `gambitEnv` (torch 2.9.1): the `cdea` env has no `captum` or `pytorch_grad_cam`, and a queue launched there on 2026-10-22 failed its first cell on `ig_minsplit`, `occlusion_minsplit` and `margin_gradcam_ref`.
  - Log: `results/paper/logs/launch_partition.log`. Cell logs: `results/paper/logs/runs/`.
  - Records: `results/paper/cells/val/partition/`. It holds only this queue's cells: on 2026-10-23 the `eea2f74d` records and the `cdea`-env adjacent dev cells were deleted there, after a byte-for-byte check against their copies (archive and `dev_adjacent`). A cell with no `records.csv.gz` has not finished.
  - Stamp: method `a2e2066b`, knobs `38f5d7c0` (`main` at `c6413fd`).
  - The same command resumes and skips done cells whose stamp matches.

**Which records are which (2026-10-22).** Every readout counts a row only when both its method and knobs hashes match the tree, and names each cell it skips (`partition_readout.current_rows`, used by `planted_metric_audit.py` too). `--any-hash` turns that off; do not use it for a result. Cells whose `summary.json` reports method errors are skipped too, and a warning prints when the counted cells ran on more than one torch: the hash does not cover the environment. The `dev_*` roots below ran in the `cdea` env (torch 2.11); the queue runs in `gambitEnv` (torch 2.9.1).

| Where | What | Hash | Read as |
|---|---|---|---|
| `results/paper/cells/val/partition/` | The queue above, and nothing else | `a2e2066b`, `gambitEnv` | The val result |
| `results/archive/2026-10-22-partition-eea2f74d/` | Copy of the 26 cells read on 2026-10-22, before the shared rule | `eea2f74d` | Archive. Does not count |
| `results/paper/dev_shared_rule/` | planted_pair ResNet-50 seeds 0–4: CDEA, DA16, `subtract`, `occlusion_partition`; default candidate | `a2e2066b` | Dev read of the shared rule. Not the selection |
| `results/paper/dev_adjacent/` | planted_pair_adjacent seeds 0–4: CDEA, `subtract`, `occlusion_partition`; default candidate. The only copy since 2026-10-23 | `a2e2066b`, `cdea` env | Dev read of D1″b's condition. Superseded by the queue's `adjacent-val` cells |
| `results/paper/dev_adjacent_da16/` | As `dev_adjacent`, plus DA16 | `a2e2066b` | Dev read of the shared rule on D1″b's condition |

## Plan

**A. Dev selection on val (GH200)**
- [ ] A1. Run the `dev` and `planted-val` phases of `scripts/launch_runs.py` at the current hash (Next session, step 3). A cell that finishes with a method error is marked failed.
- [ ] A2. Read them:
  ```bash
  PYTHONPATH=. python scripts/decomp_readout.py --records results/paper/cells --split val
  ```
  Record the chosen `cdea_decomp@lr…_t…` setting and the best min-split row per dataset and backbone (13.3).
- [ ] A3. Run the degenerate checks on each dev cell, for the chosen setting:
  ```bash
  PYTHONPATH=. python scripts/check_degenerate.py --records results/paper/cells/val/decomposition/<dataset>/resnet50/seed0 --method <chosen label>
  ```
  - D2 is gated. D8, D9 and the outside-prior share are reported.
  - If D9 (`same_as_init`) is high, CDEA stayed on its min-split start. Stop and decide before going on.
- [ ] A4. Planted ViT-B/16 val cells are in `planted-val`. Choose their min-split row by RR (13.3) with the same read-out.

**B. Wiring**
- [x] B1. `scripts/launch_runs.py` (2026-10-14) schedules both games by phase, two large and two small cells at once, and trains missing checkpoints. `--dry-run` lists every cell as done or pending.
- [ ] B2. Give `scripts/completion_check.py` the decomposition manifest. `FINAL_RUNS.md` and `tests/test_completion_check.py` pin today's contrastive manifest, so they change in the same commit. Until then, `launch_runs.py --dry-run` is the completion check.
- [ ] B3. Give `analysis/build_results.py` the D-T and D-C tables. `AUDIT.md` and `tests/test_audit_results.py` pin today's dataset list, so they change with it.
- [ ] B4. Add the decomposition units to `scripts/smoke_e2e.py`, and run the smoke on the GH200 (section 12, item 6).
- [ ] B5. Save the scored masks for figures and for G2's eye-check. No runner writes them today, so G2 cannot look at a mask without rerunning a cell.

**C. Natural-image val (family D-C selection)**
- [ ] C1. The `natural-val` phase runs the other 6 natural datasets on ResNet-50 and all 8 on ViT-B/16, seed 0, n = 64. Choose the best min-split row per dataset and backbone (13.3).
- [ ] C2. Time a cell, then set n per seed and the test-sample seeds (2.4).

**D. Checkpoints**
- [ ] D1. Natural seeds 2–4: the launcher trains each checkpoint before the first cell that needs it (user decision, 2026-10-14).

**E. Freeze**
- [ ] E1. Rewrite section 12 for the decomposition paper (open decision 4).
- [ ] E2. Record the selections, hashes and n in `EVAL_PLAN.md`. Add `frozen: true` and tag `eval-plan-frozen`.
- [ ] E3. Make DA1–DA9 start from the chosen setting. Today `_decomp_maps` applies them to `DecompConfig()` (lr 0.1 and the knobs' steps), which is not a candidate. That is fine for dev, but the test ablations must vary the chosen setting.

**F. Confirmatory runs (test, `--final`, after E2 only)**
- F1–F3 are one launch, with the n set at the freeze:
  ```bash
  PYTHONPATH=. python scripts/launch_runs.py --phases test --cdea <chosen> --final --config-hash <frozen hash> --n-test resnet50:<n>,vit_b_16:<n>
  ```
- [ ] F1. Family D-T: planted pairs, ResNet-50, seeds 0–4, n = 200 kept images per seed. ViT-B/16 is the robustness row.
- [ ] F2. Family D-C: the 8 natural datasets, ResNet-50, seeds 0–4.
- [ ] F3. Robustness and ablations: blur, the other areas, ViT-B/16, every image. DA1–DA9 run on section 8's units and seeds (CIFAR-100, CUB-200, brain tumor and ImageNet; seeds 0–2; ResNet-50).
- [ ] F4. Read out and apply 13.4.

**G. Results and paper**
- [ ] G1. Generate `results/paper/RESULTS.md` with `analysis/build_results.py`, and check it with `analysis/audit_results.py`.
- [ ] G2. A fresh session, one that did not write the results, audits them and eye-checks a sample of masks on every dataset.
- [ ] G3. Write the paper from `FRAMING.md`. Use `PAPER_LESSONS_AND_WRITING_GUIDE.md` as the checklist.

**R. Re-scope to version 2 (2026-10-20, `FORMULATION_DECOMPOSITION.md` version 2, `EVAL_PLAN.md` 13.5–13.8)**
- [ ] R1. The user signs off version 2 and 13.5–13.8, or amends them. Settle the formulation's open decisions (section 12) first.
- [x] R2. Descriptive measurements on dev val, before the version 2 implementation (formulation open decision 10). Both need only forward passes on existing checkpoints:
  - the co-location share at ResNet-50's last layer;
  - the pairwise interaction on the top Ω cells.

  Done on the Mac on 2026-10-20 with the local linear probes, not the paper checkpoints (log). Repeat on the GH200 with the paper checkpoints.
- [x] R3. Implement version 2 (branch `paper/decomp-partition`; the files differ from the list below: `cdea/region.py`, `evaluation/run_partition.py`, `scripts/partition_readout.py`):
  - Ω and the size-matched null (`cdea/null.py`);
  - the four-role per-cell plan (`cdea/decompose.py`);
  - the rule partitions, `occlusion_partition`, `gradient_partition` and `random_partition` (`baselines/decomposition.py`);
  - whole-cell scoring with the k, l and m columns, the cell-level scores, MIX and the confirmations (`evaluation/scores.py`, `evaluation/run_cell.py`);
  - VR, the resolution shares, RA and the tertiles (`scripts/decomp_readout.py`);
  - D8, D9 and the trapped roles (`scripts/check_degenerate.py`).
- [x] R4. Tests: formulation section 9, including the mixing and co-location toys (`tests/test_partition.py`).
- [ ] R5. Rerun the dev and planted val cells at the version 2 hash. Make the version 2 selection (13.7).
  - A local dev read (CIFAR-10 and HAM10000, local probes) is in the log. It is not R5: the hash, the checkpoints and the planted pairs are the GH200's.
  - Commands: `paper_run.py --game partition` with `--methods core --candidates all --ablations DA3_gradient_partition,DA8_no_null,DA10_fixed_budgets,DA11_no_polish,DA12_polish_only,DA13_road_polish`. Planted pairs: `--dataset planted_pair`. DA13 costs about 19 s per image on the Mac, against about 4 s for the default CDEA.
- [ ] R6. Bring `PAPER_NOTES.md`, the guide (`docs/guide/`) and the project's CVPR outline in line with version 2. Done after R1, so that they follow the signed-off text.
- [ ] R7. Route (a): the user signs off `EVAL_PLAN.md` 13.9, or amends it. Nothing is scored with the drafted payoff before then. Formulation open decision 12 was settled on 2026-10-22: φ is one-sided.
- [ ] R7a. On the GH200, run `PYTHONPATH=. python scripts/planted_metric_audit.py --root results/paper/cells --backbone resnet50` (and `--backbone vit_b_16`) on the version 2 planted val records. Then decide how RA, ρ and Ω coverage enter D1″ (formulation section 13, audit).
- [ ] R8. Specify D1″b's harder planted condition in a dated `EVAL_PLAN.md` entry, then implement it. Its val split may be read for `subtract` and `occlusion_partition` alone, to confirm the rule falls below ceiling.
- [ ] R9. Rerun the planted val cells at the new hash, ResNet-50 seeds 0–4. Choose steps and lr by RA in Ω (13.9).
- [ ] R10. Check the after-metric gate of 13.9 on planted val, on the `subtract` and `occlusion_partition` rows, before any natural-image read.
- [ ] R11. Freeze, then read the planted test split and D1″b's test split once.

## Shift paper

A separate paper: `SHIFT_FORMULATION.md` and `SHIFT_EVAL_PLAN.md`. Implemented on 2026-10-14. The seed-0 queue finished: thirteen cells at `7594e1bc`, without Stanford Dogs ResNet-50. On 2026-12-14 the claim split replaced the ΔD stop rule, and the confirmatory queue (seeds 1–4, 40 cells) started. On 2026-12-25 the plan was rewritten for the paper question, the intervention readout, Family S, and the freeze. Later that day the seed-4 val queue was stopped, and seeds 1–3 became the confirmatory val read. The test split stays locked. The plan is not frozen.
- **Checkpoints** (on the GH200): seeds 0–4 of `colored_mnist`, `planted_patch`, `imagenet9` and `waterbirds` on both backbones, from the training that finished 2026-10-24. Stanford Dogs uses the breed probes from the same training. The background-style file is `results/paper/shift_pairs/dogs_styles_train.pt`.
- **Known errors.** `cdea_shift:S6_precomputed` errors without a maps directory, like A8. The rerun leaves S6 out. Every other core method and ablation ran on a fast smoke cell (`planted_patch`, n = 2).
- **Previous cells.** Nine val cells at method `11bdeb54`, knobs `4d561871`, were copied to `results/archive/2026-12-06-shift-11bdeb54/` and are not scored. The thirteen cells that finished at method `f9a6e7ed` were copied to `results/archive/2026-12-09-shift-f9a6e7ed/` before this solver rerun. They are the comparison. Stanford Dogs ResNet-50 was stopped and is not in that archive.

**Plan**
- [x] SH1. The gate cells finished: Waterbirds and `planted_patch` val, ResNet-50, seeds 0 and 1, n = 64, area 5%, stamp `7594e1bc`. Records: `results/paper/gate_shift/`. The `f9a6e7ed` cells stay in the archive and are not the paper comparison.
- [x] SH2. Read the gate under the 2026-12-14 claims and check the degenerate routes:
  ```bash
  PYTHONPATH=. python scripts/gate_shift.py --records results/paper/gate_shift --split val
  PYTHONPATH=. python scripts/check_degenerate.py --records results/paper/gate_shift/val/shift/<dataset>/resnet50/seed<s>
  ```
  - D2 and D4 are gates. D3 and D9 are reported.
  - The claims are in `SHIFT_EVAL_PLAN.md` (2026-12-14, rewritten 2026-12-25). The readout is `scripts/gate_shift.py`.
- [x] SH3. Per-dataset val cells: seed 0 finished except Stanford Dogs ResNet-50. Seeds 1–3 finished on all five datasets and both backbones. Seed 4 val was stopped on 2026-12-25 and is not the confirmation. Stamp `7594e1bc`.
- [x] SH4. Regenerated `SHIFT_PAPER_NOTES.md` from seeds 1–3, including Family S. Dogs ResNet-50 seed 0 is still absent.
- [x] SH5. User signed off `SHIFT_EVAL_PLAN.md` on 2026-12-25 and asked to include Stanford Dogs.
- [x] SH6. Freeze `SHIFT_EVAL_PLAN.md` and tag `shift-eval-plan-frozen`. Dogs seed-0 val was stopped and left out.
- [ ] SH7. Shift test queue without Stanford Dogs is running. 40 cells. Launcher PID 226349.

## Open decisions

1. **Section 13.4: draft or signed off.** PR #34 recorded a sign-off and tagged `decomp-declared`. On 2026-10-14 the user asked to keep it a draft, because the plan and metrics may change after the dev results. If it stays a draft, remove the tag and restore the DRAFT heading. If it is signed off, a later change is a dated entry.
2. ~~Seeds 2–4~~ Resolved 2026-10-14: the launcher trains a missing checkpoint before the first cell that needs it.
3. **Contrast-game rows.** C1–C5 are descriptive (section 1). Either DA2 inside the decomposition cells is enough, or the contrast-game chain is rerun at the current hash.
   - The K×K specificity, contrast SV, DPC and TCS scorers (`EVAL_PLAN.md` sections 5.3–5.5) do not exist. They are descoped with this decision (user, 2026-10-20). If the contrast-game chain is rerun, they are implemented or dropped from the plan before the freeze.
4. **Section 12's freeze list** was written for the contrast-game paper: G0 tag, CVE reproduction, CUB part scorer, two-cue classifiers. Decide which items apply, and add the decomposition ones: the CDEA selection, the D2 and D9 checks, and the planted ViT.

5. ~~Records written at `a5deb9fe`~~ Resolved 2026-10-14: the dev and planted ResNet-50 val cells are rerun at the current hash (`dev`, `planted-val`). `results/paper/decomp_dev/` is kept and not scored.
6. **Shift gate and plan.**
   - The 2026-10-14 edit of `SHIFT_EVAL_PLAN.md` dropped:
     - the robustness list (blur, the other areas, ViT, leave-one-dataset-out);
     - the "After the gate" order;
     - the worst-group-accuracy use case;
     - the family S power line;
     - the "No shift number has been read" disclosure.
   - The `SHIFT_FORMULATION.md` edit replaced S7 (steps matched to per-environment Extremal Perturbations) with `S7_fixed_boundary`.
   - Confirm these drops were intended. Restore the disclosure if it is still true.
7. **RISE mask count.** The harness runs 4000 masks with the val grid {2000, 4000}. That is the RISE paper's VGG-16 count; its ResNet-50 setting is 8000 (`BASELINES.md`). Either add 8000 to the grid or keep 4000 and say so in the paper.
8. **The adapter floor is scattered pixels.** `baselines.adapter.random_floor`, used for failed rows and constant maps, ranks a map of ones, so every pixel ties and the tie-break picks scattered pixels, not cells. ROAD fills scattered pixels far better than a cell (mean fill error 0.032 against 0.104 at 5%), so a floored row likely drops less than the cell-shaped null and scores below chance. Either draw it from seeded cell scores, as the floor methods and the null do, or keep it and report the floored share (both read-outs print it).

9. **Version 2 re-scope (2026-10-20).** The decomposition's question was re-scoped (`FORMULATION_DECOMPOSITION.md` version 2):
   - divide the evidence region Ω with free role sizes;
   - measure the overlap before and the verified separation after;
   - keep K = 2, and score the third class.

   Both documents are drafts. Decide:
   - the formulation's open decisions (section 12);
   - whether to sign off 13.5–13.8;
   - whether the CVPR timeline (paper deadline Nov 16) allows R3–R5 before the freeze, or the venue changes.

   Until then, version 1 (13.1–13.4) stands.

   **2026-10-22, after the GH200 dev-val read (log).** On the planted pairs, the welfare's maximum is not the true partition (formulation section 13), and VR does not follow role accuracy. The choice is between:
   - (a) a payoff that cancellation cannot pay, such as a cell-level cross-class penalty with a set-level gain. It would be re-declared, and tested on the planted test split after the freeze. It needs a harder benchmark: the planted ResNet-50 one is saturated.
   - (b) the framing rule of 13.8: the question, the benchmark and the measurement are the contribution, and the rule is the method. This also needs a harder benchmark and a valid "after" metric.

   Either way, VR must be replaced, or validated against planted ground truth. Any such change is post hoc and needs a dated `EVAL_PLAN.md` entry first.

   **2026-10-22: the user chose (a).** The drafted payoff and `EVAL_PLAN.md` 13.9 are on `paper/decomp-cell-penalty` (plan R7–R11). To decide at sign-off:
   - formulation open decision 12: settled on 2026-10-22. φ is one-sided, which drops D3's penalty on raising the other class;
   - 13.9's claims, margins, gate and order;
   - whether the CVPR timeline (paper deadline Nov 16) allows R8–R11.

   On 2026-10-20 and 21 the user asked for version 2 to be built and read locally before the sign-off (log). The sign-off now covers the two changes that read led to: the polish and the ∅ rule. Two questions are open:
   - Should CDEA polish under ROAD as well as blur? Its VR gains under its own blur are two to three times those under ROAD. Answered on 2026-10-22: DA13 (the polish under ROAD) lowers planted role accuracy more than the blur polish does, so the operator is not the cause.
   - Should the ∅ absence test stay at the 5th percentile? Under ROAD almost no ∅ passes it, so VR now counts the unique and shared roles alone.

## Parked

Not part of this plan unless reopened:
- the fractional-mask test (held 2026-10-14);
- ablation A8's map export from `framing-v1`, and S6's from the same tag.
- `results/paper/shift_pairs/preview.png` (2026-10-03) shows the `planted_patch` patch moved, from before the in-place counterfactual. No script regenerates it. Do not use it in a figure.

## Log

- **2026-12-28, shift paper record paths named.** Paper test read: `results/paper/cells/test/shift/` at `9e577f3d` only. Archive `results/archive/2026-12-28-shift-test-7594e1bc/` does not count. Confirmatory val stays `results/paper/cells/val/shift/` at `7594e1bc`. `SHIFT_PAPER_NOTES.md` is that val read, not the test read.
- **2026-12-28, shift test queue restarted at `9e577f3d`.** Launcher PID 2466298, log `results/paper/logs/launch_shift_test_9e577f3d.log`. 40 cells, Dogs left out. `--final`. Config hash `291bd2d48c5502e4`. First cells: planted-patch ViT-B/16 seed 0 PID 2466370, planted-patch ResNet-50 seed 0 PID 2466373, Waterbirds ViT-B/16 seed 0 PID 2466376, Waterbirds ResNet-50 seed 0 PID 2466379. The seven cells at `7594e1bc` are archived and do not count.
- **2026-12-28, ImageNet-9 test loader committed; test queue to restart.** `2bce40a`. `split=test` reads `bg_challenge`. Method hash `9e577f3d`. The seven cells at `7594e1bc` are archived and do not count.
- **2026-12-27, ImageNet-9 test loader fixed.** `split=test` had fallen back to `original/`, which holds both train and val, and pairing raised on a repeated foreground id. Test now reads the extracted `bg_challenge` release. Method hash moved from `7594e1bc`. Launcher PID 226349 was stopped. The two in-flight cells were left running.
- **2026-12-26, shift plan frozen; Dogs left out of the test read.** User decision. Stopped Dogs n=64 PID 182707. Dated and froze `SHIFT_EVAL_PLAN.md`. Tag `shift-eval-plan-frozen`. Test queue is 40 cells, no Stanford Dogs.
- **2026-12-26, Dogs n=200 seed 0 stopped; n=64 confirmation started.** User decision. Killed PIDs 3377230 and 3377317. The n=200 cell wrote no records. Dated `SHIFT_EVAL_PLAN.md`. No `--final`. No test split.
- **2026-12-25, shift plan signed off; Dogs seed 0 val started.** User sign-off. Stanford Dogs ResNet-50 seed 0 val launched, PID 3377230, cell PID 3377317. `shift-test` phase added to `scripts/launch_runs.py`. Dry-run lists 50 test cells, including Stanford Dogs. Freeze waits for Dogs seed 0. No `--final`. No test split.
- **2026-12-25, seed-4 val stopped; seeds 1–3 are the confirmatory read.** User decision. Killed launcher PID 913205 and the running seed-4 cells. Dated `SHIFT_EVAL_PLAN.md`. Regenerated `SHIFT_PAPER_NOTES.md` with `PYTHONPATH=. python scripts/shift_paper_notes.py`. No `--final`. No test split. Dogs ResNet-50 seed 0 still absent. The plan is not frozen.
- **2026-12-25, shift plan rewritten; confirmatory queue still running.** `SHIFT_EVAL_PLAN.md` keeps the 2026-12-14 method, payoffs, scorer, and claims F, T, D, and P. It adds the paper question, claims I and R, Family S, the figure list, the freeze, and the one held-out test read. No method change. No test split. Launcher PID 913205 still running. Cells running: `imagenet9` ResNet-50 seed 4 PID 2951853, `colored_mnist` ViT-B/16 seed 4 PID 3063141. Seeds 1–3 complete. Seed 4 has five cells left. Dogs ResNet-50 seed 0 still absent. The plan is not frozen.
- **2026-12-23, shift writing notes and queue still running.** `docs/paper/SHIFT_PAPER_NOTES.md` is generated by `scripts/shift_paper_notes.py` from the finished val records at `7594e1bc`. Confirmatory launcher PID 913205 is still running. Dogs ResNet-50 seed 3 pid 721646. Planted-patch ViT-B/16 seed 4 pid 821837. No test split. The plan is not frozen.
- **2026-12-14, confirmatory shift seeds 1–4 launched.** `scripts/launch_runs.py --phases shift-val --seeds 1,2,3,4 --keep-going`, PID 913205, log `results/paper/logs/launch_shift_seeds.log`. 40 cells, stamp `7594e1bc` / `38f5d7c0`. No test split. Dogs ResNet-50 seed 0 stays out.
- **2026-12-14, shift claims rewritten and read on the finished cells.** `SHIFT_EVAL_PLAN.md` now takes the assignment as the method and the search as the headline only when it is ahead on both TC and ΔD. `scripts/gate_shift.py` prints that read. Logs: `results/paper/logs/claim_gate.txt`, `results/paper/logs/claim_val.txt`. No new cells. No test split. Dogs ResNet-50 still absent. Seeds 1–4 not started.
- **2026-12-09, fixed solver launched, dogs ResNet-50 left out.** Stopped the `f9a6e7ed` queue (launcher 22075, dogs cell 2259395). Archived the thirteen finished cells at `results/archive/2026-12-09-shift-f9a6e7ed/`. Launched `scripts/launch_runs.py --phases shift-gate,shift-val --keep-going --skip shift-val__val_shift_stanford_dogs_resnet50_seed0`, PID 3431595, log `results/paper/logs/launch_shift.log`. Stamp `7594e1bc` / `38f5d7c0`. No test split.

- **2026-12-06, shift rerun launched.** `scripts/launch_runs.py --phases shift-gate,shift-val --keep-going`, PID 22075, log `results/paper/logs/launch_shift.log`. Fourteen val cells, stamp `f9a6e7ed` / `38f5d7c0`. The `11bdeb54` cells were archived first at `results/archive/2026-12-06-shift-11bdeb54/`. No test split.

- **2026-10-27, read-out wired.** `scripts/partition_tests.py` computes D1″a, D1″b, the framing comparison and S1–S3 (`EVAL_PLAN.md` 13.13). It is tested on synthetic records and reproduces the val numbers. No test record was read.

- **2026-10-27, CDEA setting.** `EVAL_PLAN.md` 13.12: the code default stays (changing it would void the frozen hashes and the written test cells). `cdea@lr0.05_t50` is the paper row in every test cell. The ablations are compared with the default `cdea` from the same cell.

- **2026-10-27, search tests declared.** `EVAL_PLAN.md` 13.11 declares S1–S3, each CDEA − `occlusion_onesided`, from the val search analysis (`results/paper/analysis/search_benefit_val/`), and records the pooled ceiling-check reading the user confirmed. No test record had been read.

- **2026-10-27, signed off, frozen, test read launched.** The user signed off `EVAL_PLAN.md` 13.9 and asked for the freeze and the test read.
  - The plan is frozen in 13.10, with the post-hoc additions, the ceiling check, the selection, the 150 test cells and the hashes. Tag `eval-plan-frozen`.
  - Launcher: `scripts/launch_partition_test.py`.
  - Earlier, 2026-10-24 to 26: the complete val set ran (206 cells). 270 current val cells are exported as `results/paper/exports/decomposition_val_2026-10-26.zip`.

- **2026-10-23, CSCI val queue armed.** It waits for the seed 1–4 checkpoint training, then runs the one-sided per-cell row (`occlusion_onesided`), ViT planted cells with DA16, and ρ = 0.3 and 0.7. Val only. The 13.9 selection on `results/paper/cells/val/partition`, planted ResNet-50 seeds 0–4, role-confirmed RA all, chose `cdea@lr0.05_t50`.

- **2026-10-22, high-overlap read of the same records.** Images were split per dataset × backbone by O: the top tertile (section 6.8) and the top decile. The scratch scripts are named in the session; read with the `cdea` env.
  - **Readout fix.** `scripts/partition_readout.py` keyed images on `image_index` alone. The planted cells pool five seeds, so images of different seeds were merged: "882 images", the top tertile and the paired intervals were wrong. Per-method means were not affected. It now keys on seed and `image_index` (`with_image_key`), with a test. The planted rows now read 1000 images and a top tertile of 333.
  - **Natural cells, ROAD.** CDEA minus `subtract` in VR is +0.15 on all images (11 cells ahead, 0 behind) and +0.04 [−0.00, +0.08] on the top tertile (3 ahead, 3 behind). The share of overlap confirmed shared falls by 0.12 against `subtract` on the top tertile (0 ahead, 4 behind). The leads over `occlusion_minsplit` and `occlusion_partition` hold on the top tertile.
  - **Planted pairs.** On the top tertile, CDEA labels C as S 92% of the time (ResNet), against 82% on all images; `subtract` stays at 1.00. On ViT the RA pick (`lr0.05_t50`) labels confirmed C as S 87%, the VR pick (`lr0.2_t100`) 72%.
  - **The definition of S.** Section 3.5 defines S as "lowers both", but the payoff does not enforce it: section 4.1 sends a cell that lowers both to U_k when one drop exceeds twice the other. The scorer's S check (6.4) uses "both drops count". Open decision 12 changed the unique side only.
  - The user agreed (2026-10-22) to report C's accuracy as the planted headline, with RA over all patch cells, and to drop RA in Ω as a summary. No dated `EVAL_PLAN.md` entry yet.

- **2026-10-22, read of the cell-penalty partition queue (`eea2f74d`, all 26 val cells).** Commands: `scripts/partition_readout.py --operator {road,blur}` and `scripts/planted_metric_audit.py --backbone {resnet50,vit_b_16}`, run with the `cdea` env's python, on `results/paper/cells/val/partition/`. Every row matched the hash. Open decision 9 is still unsigned, so this is a dev read.
  - **Subtract's planted RA was recomputed independently.** A scratch script used its own Grad-CAM on `layer4`, its own Ω and rule in numpy, and the patch masks of seed 0. It agrees with the records: RA in Ω 0.9967 in both. The number is real. It is high because RA in Ω scores only the C patch: A_k and A_l are right for every method, and a rule with no S scores 0.79. C enters Ω mostly when Grad-CAM is balanced on it.
  - **CDEA's planted loss is the polish moving C out of S.** DA11 (no polish) keeps C in S; the default does not on 17% of the images where C is in Ω on ResNet, and on 49% on ViT. On ResNet the moved C cells have blur drops of about 6.6 on one class and 2.6 on the other, above the payoff's 2:1 line. Adding C to U_k also raises d̃_k(U_k) by more than C's own drop. The one-sided cell penalty fixed DA14's C → S share (0.002 → 0.82).
  - **On ViT, `verify_roles` confirms C as shared on only 27% of planted images**, so RA on C is mostly scored against a label the model does not follow.
  - VR under ROAD: CDEA is first on 8 of 16 natural cells. On planted pairs `margin_gradcam_ref`, which has no S, leads VR (0.90 on ResNet). Under blur, CDEA is first on every natural cell.

- **2026-10-21, partition queue restarted after the cell penalty.** The queue at method `4a716ca7` was stopped and moved to `results/archive/2026-10-21-partition-4a716ca7/` (19 summaries, 19 markers). `main` was pulled to `ee8d70c`. The same 26 val cells were started again (PID 604874, log `results/paper/logs/launch_partition.log`). Default CDEA is the one-sided cell penalty. ResNet dev and planted cells also run DA14 and DA15. Shift cells, the shift gate, checkpoints, and `shift_pairs` were left in place. `tests/test_partition.py`: 44 passed; the two readout tests need pandas, which `gambitEnv` does not have.

- **2026-10-22, RA audit.** The user doubted that `subtract` reaches RA 0.998 on planted pairs, since version 1 never scored near that. RA is computed as section 6.7 defines it, but "RA, in Ω" leaves out patch cells outside Ω.
  - At ρ = 0.5 each class's stronger cue alone enters Ω. On clean planted-like maps Ω holds one or two of the three patches, RA in Ω reads 1.0 for the rule, and RA over all patch cells reads 0.33–0.67.
  - Version 1's RR measured whether each role's top 2.5% lands on its patch over the whole image.
  - Toys and constructed maps only; no planted record is on the Mac. The finding is in formulation section 13, the caveat on D1″a in 13.9, the audit in `scripts/planted_metric_audit.py`, and plan R7a.

- **2026-10-22, open decision 12 settled.** The user declared the one-sided cell penalty, φ(t) = max(0, t), and dropped D3's charge for raising the other class. It is recorded in formulation sections 3.5, 4.1, 9, 11 and 12, and in `EVAL_PLAN.md`'s dated entry and 13.9. No image has been scored with either form.

- **2026-10-22, route (a) drafted.** Branch `paper/decomp-cell-penalty`, which contains the GH200-read commit of PR #44.
  - **The payoff.** Formulation section 4.1 charges each unique role's cross-class effect per cell, φ(t) = max(0, t). DA14 is version 2's payoff, and DA15 the two-sided cell penalty.
  - **Toy 6 (planted suppression).** The set payoff and the two-sided penalty fail it in different ways; the one-sided payoff keeps the planted roles at every suppression strength.
  - **The plan.** `EVAL_PLAN.md` gains a dated entry and the draft section 13.9, which re-declares the claims (D1″a and D1″b), withdraws VR as primary, gates any after-metric on planted val, and selects by RA.
  - No image was scored with the new payoff.

- **2026-10-22, GH200 dev-val read of version 2, before the sign-off.** The user ran 13 val cells under ROAD and blur: planted pairs on ResNet-50 (seeds 0–4) and ViT-B/16 (seeds 0–1), and six natural cells at seed 0. The readout tables are `cells.tsv`, `comparisons.tsv` and `methods.tsv`, under `/tmp/partition_full_numbers/` on the GH200. The user's written analysis was read in this session.
  - `EVAL_PLAN.md` discloses the read.
  - Formulation section 13 records the welfare's flaw.
  - `tests/test_partition.py` reproduces it on a toy, as a strict xfail.
  - Open decision 9 now holds the choice the read leaves.
  - Two checks are still open:
    - per planted image, C's final role (`conf_c_*` in the records);
    - the sign of d_l(A_k) under ROAD. Patch drops are not recorded, so this one needs a forward pass on the planted checkpoint.

- **2026-10-21, version 2 merged; DA13 added.** `paper/decomp-partition` was merged into `main` as PR #42 (`daed9c2`). The polish under ROAD is ablation DA13, on `paper/decomp-road-polish`.
  - It was smoke-run on two CIFAR-10 val images (local probe, `results/paper/smoke/partition_da13_check`). It runs without errors at about 19 s per image on the Mac.
  - DA13 has not been read on a full cell.

- **2026-10-21, version 2 fixed and read again (local).** After the CIFAR-10 read (below), the user asked for two fixes, made on `paper/decomp-partition` (hash `251951b4`):
  - **The ∅ rule.** ∅ is now confirmed by an absence test. The old rule is kept as `vr_lenient`.
  - **The polish.** CDEA's search is now followed by a discrete polish. DA11 is the search alone; DA12 is the polish alone.
  - The original-spec HAM10000 cell was stopped before it wrote records. So no HAM10000 method row was read before the fixes.
  - Records: `results/paper/smoke/partition_local/cells_fixed/val/partition/{cifar10,ham10000}/resnet50/seed0`, in the branch's worktree under `.claude/worktrees/`, not under `main`. Same command as below, plus DA11 and DA12.
  - Read with `PYTHONPATH=. python scripts/partition_readout.py --root results/paper/smoke/partition_local/cells_fixed`, with `--operator road` and `--operator blur`.
  - The read is summarised in the session that ran it. Its open questions are open decision 9.
- **2026-10-20, version 2 implemented and read locally.** Branch `paper/decomp-partition`, in its own worktree under `.claude/worktrees/`. The user asked for a local dev read before the sign-off; `EVAL_PLAN.md` discloses it.
  - Checkpoints: the local linear probes, `results/paper/smoke_checkpoints/{cifar10,ham10000}_resnet50_pt_lp_ep15_lr0.001_imagenet_seed0.pt`, via `--model-source checkpoint`. `--model-source smoke` is an ImageNet backbone with a random head. A first descriptive read used it by mistake, and was discarded.
  - Descriptive (R2): `PYTHONPATH=. python scripts/decomp_descriptive.py --dataset {cifar10,ham10000} --n 64 --model-source checkpoint --checkpoint <probe> --out results/paper/smoke/partition_local/descriptive`.
  - Cells: `PYTHONPATH=. python scripts/paper_run.py --game partition --dataset {cifar10,ham10000} --backbone resnet50 --seed 0 --split val --n 64 --methods core --candidates all --ablations DA3_gradient_partition,DA8_no_null,DA10_fixed_budgets --model-source checkpoint --checkpoint <probe> --out results/paper/smoke/partition_local/cells --image-batch 8`. Only CIFAR-10 finished and was read; it led to the fixes above.
  - Formulation section 13 lists the implementation's choices and its disagreements with the text. That includes the straight-through drift below step 0 that led to the polish.
  - Version tokens are banned in code and `docs/paper` (`tests/test_scope.py`). The game is therefore `--game partition`, and the draft documents say "version 1" and "version 2".

- **2026-10-20, version 2 re-scope (docs only).** `FORMULATION_DECOMPOSITION.md` was rewritten as version 2, a DRAFT; version 1 is at tag `decomp-declared`. `EVAL_PLAN.md` gained a dated re-scope entry with disclosures, and the draft sections 13.5–13.8; 13.1–13.4 are unchanged. Plan R and open decision 9 were added. No code changed, and no cell was run.
- **2026-10-20, B7 review of PR #40.** A fresh session reviewed the baseline changes. `extremal_shift` as deletion, Chefer's `start_layer` and the converged ROAD fill are sound, and count as reviewed. Fixed on branch `paper/review-pr40-fixes`; the method hash moved from `e910f251` to `d69b1ac6`.
  - **CVE `edit_share`.** The fill past the edits is the bilinear halo around them, then scattered tie-break pixels, not seeded untouched cells. `edit_share` is now the scored mask's share on edited cells (two edits at 5%: 0.74, where the old count gave 0.82), and the dossier and plan say what the fill is.
  - **Floor seed.** At seed 0 the shift floor, `random_decomp` and `random_pair` drew the null's own scores. They now draw from `floor_generator` (stream `1000 · seed + 7`).
  - **ROAD.** The neighbour sum is shifted float32 adds, so TF32 cannot reach the solve. The accuracy comment gives the measured range, and the direct-solve test covers 95%, 98% and 99.5% imputed.
  - **Not done.** The review's suggested deletion-variant tests in `tests/test_extremal.py` (not blocking), the ROAD clamp disclosure, and open decision 8 (the adapter floor).
- **2026-10-20, review fixes.** A verified review of `c3dee9b` was worked through on branch `paper/review-fixes`, one commit per item. The method hash moved from `11bdeb54` to `e910f251`, and the knobs hash to `38f5d7c0`.
  - **ROAD.** The fill was 24 Jacobi sweeps from black: a 32 px cell of a flat 0.5 image filled to 0.17, and a 25% block to 0.04. It now solves ROAD's own system (`road_evaluation` `e6b9987`) to convergence by conjugate gradient, within 1e-3 of scipy's direct solve in a test. `verify_roles` uses it too (user decision: converge).
  - **Shift.** The random floor drew one map for R and S and repeated it per chunk; now independent and whole-sample. `extremal_shift` runs deletion masks (user decision; needs the B7 review). The gate's "ahead" is defined: pooled paired ΔD@5% with its 95% bootstrap interval above 0 (user decision), and `gate_shift.py` prints the verdict.
  - **Records.** Fast-knob cells write to `results/paper/smoke/fast_knobs` and refuse other paths under `results/paper`. The gate and every degenerate check drop fast rows.
  - **Scores.** A missing S is NaN, not 0, so `margin_gradcam_ref`'s RR is over U_k and U_l. Constant maps are flagged (`constant_row`), and both read-outs print the failed and constant shares.
  - **Contrast game.** Chefer's `start_layer` reaches the rollout, so its two candidates differ. CVE keeps matched area, and rows record `edit_share` (user decision). K×K, contrast SV, DPC and TCS are descoped under open decision 3.
  - **Labels and docs.** CIFAR-10 and MNIST record their real val carve seed, 42; the indices are unchanged. The dossier, plans, `PAPER_NOTES` (section 10 rewritten) and the guide match the code.
  - **Checks.** Tests on the Mac in `marl`; the full-suite result is in the PR. No cell was run.
- **2026-10-14, launcher.** `scripts/launch_runs.py` runs the paper's phases for both games in one queue.
  - Phases: `dev`, `planted-val`, `natural-val`, `test`, `shift-gate` and `shift-val`.
  - It keeps two large cells (shift, and ViT decomposition) and two small cells (ResNet decomposition) running. When no large cell waits, small cells use the idle large slots.
  - It reuses a checkpoint or trains it under a lock, marks a cell failed on any method error except S6 and A8, and resumes from its markers.
  - ViT decomposition was added to the large class in `parallel_cells.MEM_SEED_HIGH`.
  - Checked on the Mac with unit tests, a `--dry-run` of every phase (40 val cells, 90 test cells), and one two-cell smoke launch. Real launches run on the GH200 only.
- **2026-10-14, input convention.** It is built in as `models.wrapper.INPUT_CONVENTION = "imagenet"`. `results/paper/input_convention.txt` and its reader were removed.
  - The old reader silently fell back to `raw` when the file was missing, which would have renamed every paper checkpoint.
  - `probe_input_convention.py` now reports its winner against the constant and writes nothing.
  - The checkpoint names for all 150 dataset × backbone × seed cells are unchanged.
  - The hash moved from `8486647c` to `11bdeb54`, and the decomposition rows are identical.
- **2026-10-14, later.** The shift-game changes were reviewed and committed, which moved the method hash from `a5deb9fe` to `8486647c`.
  - **Changes:**
    - binary draws, boundary offsets and the shared plan helpers in `cdea/shift.py`;
    - the `shift_assign` baseline;
    - the null-subtracted 2×2 shift scores (`delta_d`, `rn`, `pur_r`, `pur_s`, `role_sep`);
    - the soft/hard, overshoot and same-as-init stage payoffs;
    - the in-place `planted_patch` counterfactual;
    - shift D2/D4/D3/D9 in `check_degenerate.py`, and the `gate_shift.py --records` read-out.
  - **Review fixes:**
    - a junk line in `allocate_shift` that turned the device check into a `TypeError`;
    - `shift_assign`'s argmax now runs in eval mode;
    - `assign()` moves scores to the CPU before float64, so it runs on MPS.
  - **Checks:**
    - the tests pass, except `test_plan_refactor`'s Mac platform reference;
    - a fast smoke shift cell ran every core method and ablation except S6;
    - the decomposition rows are identical at both hashes.
- **2026-10-14.** Fresh start. PROGRESS.md was rewritten around the decomposition paper. The old file is at `62aecf6`. `SPARK_RUNBOOK.md` was removed, because it described the contrast-game launcher and the `results/paper/runs/` records.
