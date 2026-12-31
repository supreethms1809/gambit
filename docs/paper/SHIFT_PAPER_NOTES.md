# Shift paper notes

These notes are the working source for a 6-page IEEE paper on the shift game. They are not the paper. Result tables in this file are written by `scripts/shift_paper_notes.py` from `shift.csv.gz`. Do not copy a number into the paper by hand. Regenerate the file, then read the number from the regenerated table.

Generated at `2026-12-31 23:16` UTC. Test records counted here carry method hash `9e577f3d07feacd626fed95ead219e3a564c7fe1da785e4a4591481fae6e9879` and knobs hash `38f5d7c0666d2bdda12b4de05d4b9fd64d4a5bc00732b3c0ad6896bb85d95521`, model source `paper`.

The evaluation plan is `docs/paper/SHIFT_EVAL_PLAN.md`. It was frozen on 2026-12-26, tag `shift-eval-plan-frozen`. That file is not edited after the freeze. The writing tables in this file are the held-out test cells. Confirmatory val seeds 1–3 selected the method row. Those val result tables are left out of this writing source so they are not mixed with the test read. Stanford Dogs stays in that val selection and is left out of this test read.

Paper test records are `results/paper/cells/test/shift/` at stamp `9e577f3d` only. The ImageNet-9 test loader now reads `bg_challenge`. The seven cells at `7594e1bc` are archived and do not count. Finished test seeds are enough to write from. Remaining seeds are for the final statistics. Until all 40 cells finish, these tables are the finished test cells, not the complete paper test table. On the test read the method row is the row that framing selected on the confirmatory val cells of that dataset and backbone. The test read does not re-select the method row. Ablations stay on the val cells.

## 1. Question

A classifier is shown the same image in more than one environment. On Waterbirds the bird is fixed and the background changes. The paper asks two questions of that prediction.

- Robust evidence: which units does the prediction still need in every environment?
- Shortcut evidence: which units explain why the prediction changes between environments?

The output is two masks, `R` and `S`, on the cell grid. A unit is given to at most one of them. Each mask has area `a`. The primary area is 5 percent. Areas 10 and 25 percent are reported beside it.

The method explains the model's log-odds. The scores are interventions on that model. Agreement with a dataset label is a separate quantity. Planted-patch mass is reported as a construction check.

## 2. Method

The score is the log-odds of the class predicted on the in-distribution image, `m(x) = z_y(x) - logsumexp_{j ≠ y} z_j(x)`. `E` is every environment. `E'` is every environment other than the in-distribution one. `g_e = m(x_id) - m(x_e)`.

The robust payoff is a deletion, worst case over environments:

`u_R(A_R) = min_{e ∈ E} [ m(x_e) - m(x_e with A_R deleted) ]`.

The shortcut payoff is a transplant. Units of `A_S` are copied from `x_e` into `x_id`, and the payoff is the mean over `e` in `E'` of the gap that copy closes:

`x_id` with `A_S` copied from `x_e` is `(1 - T_δ Ã_S) ⊙ x_id + T_δ Ã_S ⊙ x_e`, and

`u_S(A_S) = mean_{e ∈ E'} [ |g_e| - |m(x_id with A_S copied from x_e) - m(x_e)| ]`.

Both payoffs are in nats. There are no weights. The objective is `u_R + u_S`. Deletion uses the blur baseline: a Gaussian blur whose sigma is half a unit side. The boundary offset `T_δ` shifts the mask by at most half a unit side, floored, from one generator seeded by `draw_seed = 0`. Sinkhorn uses 20 unrolled iterations after a detached catch-up. Units that are identical across environments earn a transplant payoff of 0, so `S` cannot win by deleting the object. Background that supports `y` in id and opposes it in `e` cannot be robust, because the min over environments rejects it.

The paper row is the additive assignment, `shift_assign`. Each cell is scored alone: `g_R` is the worst-environment blur deletion of that cell, and `g_S` is the mean transplant closure of that cell. HiGHS solves the exact assignment under the two area budgets and the rule that a cell goes to at most one player.

The joint search, `cdea_shift`, is the add-on. It starts from that assignment. Each Adam step trains the deterministic hard top-`a` mask, with a straight-through gradient back to the soft plan. The default is 100 steps and learning rate 0.1. After the search, an image keeps the assignment unless the search raises `u_R + u_S`. Uniform initialisation is ablation S4. Grad-CAM and integrated gradients are not the search start. They are the maps of attribution difference.

Gap attribution is the path-integrated first-order solution of the shortcut gap: integrated gradients from `x_e` to `x_id`, pooled to units and signed by `g_e`. Its robust companion is the min over environments of the blur-baseline path integral, with 16 steps.

The assignment and the search train the transplant. The deletion reading `ΔD` is scored afterwards. A method that copies a shortcut can close the transplant gap and still lose a deletion comparison to a method that was built to find units whose removal changes the score.

## 3. Code

| Piece | File | What it does |
|---|---|---|
| Payoffs and search | `cdea/shift.py` | `robust_payoff`, `transplant_payoff`, `shift_cell_drops`, `allocate_shift` |
| Assignment start | `evaluation/run_methods.py` `cdea_shift_maps` | Builds the per-cell scores and the HiGHS plan, then calls `allocate_shift` with that start |
| Assignment baseline | `baselines/shift_maps.py` `shift_assign` | The same single-cell scores and the same linear programme, reported as its own row |
| Gap attribution | `baselines/gap_attribution.py` | Path integral of the gap |
| Attribution difference | `baselines/shift_maps.py` `environment_maps` | Elementwise min, and the largest absolute gap from the in-distribution map |
| SpRAy | `baselines/spray.py`, `evaluation/run_methods.py` `spray_maps` | Zennit `EpsilonPlus` LRP plus CoRelAy clustering, then the same min and max-gap reduction |
| Extremal | `baselines/shift_maps.py` `per_environment_extremal` | TorchRay deletion class mask on each environment, then the same reduction |
| Scorer | `evaluation/run_cell.py` `_score_shift` | One path for every method: top-`a` cut, ROAD deletion, random-mask null, transplant closure |
| Scores | `evaluation/scores.py` | `shift_drop_matrix`, `null_shift_drops`, `shift_scores`, `transplant_closure` |
| Data | `evaluation/run_data.py` `shift_sample` | The five shift loaders. ImageNet-9 test reads `data/imagenet9/bg_challenge/*/val` |
| Claims | `scripts/gate_shift.py` | Paired bootstrap, framing, method row |
| These notes | `scripts/shift_paper_notes.py` | Writes this file |

`cdea/shift.py` imports torch, `core`, and the plan helpers only. The assignment start is built in `evaluation/run_methods.py`, which may call the baseline linear programme. The search does not import the baselines.

### 3.1 Search, step by step

`allocate_shift` in `cdea/shift.py` does the following for one area.

1. Predict `y` on `x_id` and store the log-odds of every environment.
2. If a start is supplied, set the plan parameters from those two masks. Otherwise start from the evidence prior, or from a uniform prior when `init` is `uniform`.
3. Run Adam for 100 steps at learning rate 0.1. Each step projects the plan with Sinkhorn, takes the hard exclusive top-`a` masks, and minimises `-(u_R + u_S).sum()`. Boundary offsets are drawn from one generator seeded by `draw_seed`.
4. After the last step, harden the plan again.
5. If a start was supplied and the masks are binary and joint, score the searched masks and the start masks on the same payoffs. Keep the search only when `u_R + u_S` is strictly greater. Otherwise return the start.
6. When the search is kept, rank the selected cells by the soft plan so a later top-`a` cut recovers that mask. When the assignment is kept, return the assignment as scored.

`cdea_shift_maps` builds the start only when the kind is `allocate`, the init is `evidence`, and the players are joint. Ablations S2 (independent) and S4 (uniform) keep their own start. S5 is the first-order path and does not run this search. S8 stays continuous (`binary_masks=False`) and does not take the hard floor.

The loss is the per-image sum. The solve is per area. Area must lie in `(0, 1/2]`.

### 3.2 Assignment and comparators

`shift_assign` calls `shift_cell_drops`, then `baselines.decomposition.assign` with budget `a · R`. The two maps are the two player rows of that plan.

`environment_maps` takes one attribution map per environment. Robust is the elementwise minimum. Shortcut is the largest absolute gap between the in-distribution map and any other environment.

Attribution difference uses Grad-CAM on ResNet-50 and integrated gradients on ViT-B/16, with 16 steps and a blur baseline.

Gap attribution integrates the log-odds along `x_e → x_id`, pools to units, averages over the other environments, and signs by the mean gap. On a linear model the sum over units equals the mean gap.

SpRAy and Extremal keep the vendor algorithms. The paper adds the same min and max-gap reduction used by attribution difference. Extremal uses the deletion class mask, because the shift scores include deletion drops. `r2r` is out of this plan.

Gap attribution and attribution difference were written for this study. They are the study's comparators. They are not unmodified reprints of an external paper.

### 3.3 Shared scorer

`_score_shift` hardens every method the same way. A cell map is upsampled and cut to the top area by `budget_or_floor`. Shortcut ties use `spec.seed`. Robust ties use `spec.seed + 1`. The offset is the chunk start. The default chunk is 4 images. SpRAy and the random floor run on the whole sample.

A failed or non-finite row becomes the random floor. The row is kept. The records store `failed_row` and `constant_row`.

The null is 8 random masks, seed 0, ROAD fill (converged linear fill, noise 0.01). `TC` is the transplant payoff of the hardened shortcut mask, using the cell indicator. `ΔD` is the ROAD deletion of that mask, minus the random-mask null. `RN` is the worst-environment ROAD deletion of the robust mask, minus its null.

The scorer does not read which method produced the map.

## 4. Experiment

### 4.1 Datasets and models

| Dataset | Environments | What changes | Notes |
|---|---|---|---|
| Waterbirds | id, ood | Background land or water; the bird stays | In-distribution is the background the training correlation pairs with the label |
| ImageNet-9 | original, mixed-same, mixed-rand | Background mixed | No foreground mask |
| Stanford Dogs | id plus 3 restyled views | Background restyled outside the box | Confirmatory val only. Left out of this test read |
| Planted-patch CIFAR-10 | present, moved, removed | Class-tied hue patch A and neutral checker B | Patch is 32 px. SPC is mass on A minus mass on B. The classifier trains on `present` only |
| ColoredMNIST | id, ood1, ood2 | Digit recoloured to hues `label+1` and `label+2` | Non-spatial. Train correlation is 0.9. `R` and `S` compete for the same pixels |

Models: ResNet-50 and ViT-B/16, paper checkpoints, ImageNet initialisation, 15 epochs, checkpoint selected on val balanced accuracy. Waterbirds, ImageNet-9, planted-patch, and ColoredMNIST are full fine-tunes at learning rate `1e-4`. Stanford Dogs is an ImageNet linear probe at learning rate `1e-3`. Waterbirds training is class-balanced. A test cell is 200 images on ResNet-50 and 64 on ViT-B/16, the same counts as val. The grid is 7×7 on ResNet-50 and 14×14 on ViT-B/16. Images are 224. The runs used the GH200.

| Knob | Value |
|---|---|
| Search steps | 100 |
| Search learning rate | 0.1 |
| Search start | assignment, except S2 and S4 |
| Integrated-gradients steps | 16 |
| Extremal iterations | 800 |
| Extremal smooth | 0 |
| ROAD fill | converged linear fill, noise 0.01 |
| Null masks | 8, seed 0 |
| Primary area | 5 percent |
| Reported areas | 10 and 25 percent |
| Bootstrap | 4000 resamples, seed 0, 95 percent percentile interval |
| Image chunk | 4, except SpRAy and the random floor |

COCO-on-Places, `r2r`, RISE, worst-group accuracy, the decomposition game, the contrast game, and the earlier archived method are outside this paper.

### 4.2 Rows

Core rows: `shift_assign`, `cdea_shift`, `gap_attribution`, `attribution_difference`, `spray`, `extremal_shift`, `random_floor`.

The val cells also contain a Grad-CAM and integrated-gradients learning-rate grid: `cdea_shift@gradcam_lr0.05_t100`, `cdea_shift@gradcam_lr0.2_t100`, `cdea_shift@ig_lr0.05_t100`, `cdea_shift@ig_lr0.2_t100`. Those rows are not paper rows. The test cells ran the core methods only. The default search uses the assignment start, `T = 100`, and learning rate 0.1. There is no configuration search.

Ablations S1–S5, S7, and S8 run on Waterbirds and planted-patch ResNet-50 val cells. The test read did not rerun them.

| Ablation | Change |
|---|---|
| S1 deletion | Shortcut payoff becomes deletion of the same units in every environment |
| S2 independent | Column constraint dropped. Each player has its own empty row. No assignment start |
| S3 mean | Robust reduction is the mean over environments |
| S4 uniform | Search starts from a uniform prior |
| S5 first order | Unit gradients of the two payoffs at the empty mask, filled under the two budgets |
| S7 fixed boundary | Boundary offsets off |
| S8 fractional | Payoffs evaluated on the continuous Sinkhorn plan |

S6 is out. It needs maps from the earlier archived method.

### 4.3 Metrics

| Angle | Metric | Definition | Role |
|---|---|---|---|
| Transplant | `TC@a` (`tc`) | Shortcut transplant payoff of the binary `M_S` | Claim T. This is what the shortcut player and the assignment optimise |
| Deletion reading | `ΔD@a` (`delta_d`) | ROAD deletion of `M_S` on the cross-environment gap, minus the random-mask null | Claim D. Reported |
| Robust necessity | `RN@a` (`rn`) | Worst-environment ROAD deletion of `M_R`, minus the null | Reported |
| Robust purity | `PUR_R@a` | `RN` of `M_R` minus the absolute gap drop of `M_R` | Reported |
| Shortcut purity | `PUR_S@a` | Gap drop of `M_S` minus the positive robust drop of `M_S` | Reported |
| Planted mass | `SPC@a` | On planted-patch: mass of `M_S` on A minus mass on B | Claim P. Reported |
| Construction | background and foreground masses | Shortcut mass on background, robust mass on foreground | Descriptive |

### 4.4 Splits, seeds, and the method row

The writing tables are the held-out test cells: Waterbirds, ImageNet-9, planted-patch, and ColoredMNIST, both backbones, seeds 0–4, stamp `9e577f3d` / `38f5d7c0`. A test cell is 200 images on ResNet-50 and 64 on ViT-B/16. Stanford Dogs is left out of this test read.

The method row of a dataset and backbone is the row that confirmatory val framing selected on seeds 1–3, stamp `7594e1bc`. The test read does not re-select it. Test framing is reported beside that row.

Ahead means the paired difference has its 95 percent bootstrap interval above 0, with 4000 resamples and seed 0. Behind means the interval is below 0. Level means the interval covers 0. A missing method or a missing seed leaves that comparison incomplete. Fast knobs never count.

| Claim | Comparison | Holds when |
|---|---|---|
| F, framing | Search minus assignment, on TC and on ΔD, at 5 percent | Both ahead: the search is the headline. Both level: the assignment is the method. Both behind: the search loses. Anything else is mixed, and the assignment stays the method row |
| T, transplant | Method row minus attribution difference, on TC at 5 percent | The interval is above 0. The same difference against gap attribution is reported |
| D, deletion | Method row minus each comparator, on ΔD at 5 percent | Reported. A loss to gap attribution does not fail F or T |
| P, planted mass | SPC of the method row | Reported on planted-patch |

The method row is the search only when confirmatory val F is "search ahead". Otherwise it is the assignment.

On a test cell the resample unit is the images of that cell. Family S on this test read is the Wilcoxon over the four ResNet-50 datasets. It is a consistency check. With four datasets it cannot reject at 0.05.

### 4.5 Commands

```bash
source /home/sureshm/anaconda3/etc/profile.d/conda.sh && conda activate gambitEnv

# One val smoke cell, fast knobs. Fast knobs never satisfy a gate cell.
PYTHONPATH=. python scripts/paper_run.py --game shift --dataset waterbirds --backbone resnet50 --seed 0 --split val --n 1 --methods core --fast --model-source smoke

# Test readout, finished cells only. That script picks the method row from the test cell's own framing.
# These notes use the confirmatory val row, as the frozen plan requires.
PYTHONPATH=. python scripts/gate_shift.py --records results/paper/cells --split test --expect-hash 9e577f3d

# These notes
PYTHONPATH=. python scripts/shift_paper_notes.py
```

The test queue is `scripts/launch_runs.py --phases shift-test --datasets waterbirds,imagenet9,planted_patch,colored_mnist --final --config-hash 291bd2d48c5502e4`. Count a test cell only at `9e577f3d`.

## 5. What is finished


Held-out test cells at `9e577f3d`. Stanford Dogs is left out. A missing seed has not finished. Finished seeds are the writing read. Remaining seeds are for the final statistics.

| Dataset | Backbone | Seeds finished | n |
|---|---|---|---|
| waterbirds | resnet50 | 0, 1 | 200 |
| waterbirds | vit_b_16 | 0, 1 | 64 |
| imagenet9 | resnet50 | 0, 1 | 200 |
| imagenet9 | vit_b_16 | 0, 1 | 64 |
| planted_patch | resnet50 | 0, 1 | 200 |
| planted_patch | vit_b_16 | 0, 1, 2 | 64 |
| colored_mnist | resnet50 | 0, 1 | 200 |
| colored_mnist | vit_b_16 | 0, 1 | 64 |

Missing test cells at `9e577f3d`:

- waterbirds resnet50 seed 2
- waterbirds resnet50 seed 3
- waterbirds resnet50 seed 4
- waterbirds vit_b_16 seed 2
- waterbirds vit_b_16 seed 3
- waterbirds vit_b_16 seed 4
- imagenet9 resnet50 seed 2
- imagenet9 resnet50 seed 3
- imagenet9 resnet50 seed 4
- imagenet9 vit_b_16 seed 2
- imagenet9 vit_b_16 seed 3
- imagenet9 vit_b_16 seed 4
- planted_patch resnet50 seed 2
- planted_patch resnet50 seed 3
- planted_patch resnet50 seed 4
- planted_patch vit_b_16 seed 3
- planted_patch vit_b_16 seed 4
- colored_mnist resnet50 seed 2
- colored_mnist resnet50 seed 3
- colored_mnist resnet50 seed 4
- colored_mnist vit_b_16 seed 2
- colored_mnist vit_b_16 seed 3
- colored_mnist vit_b_16 seed 4

Method row selected on confirmatory val seeds 1–3. The test tables do not re-select it.

| Dataset | Backbone | Val method row |
|---|---|---|
| waterbirds | resnet50 | shift_assign |
| waterbirds | vit_b_16 | shift_assign |
| imagenet9 | resnet50 | shift_assign |
| imagenet9 | vit_b_16 | shift_assign |
| planted_patch | resnet50 | shift_assign |
| planted_patch | vit_b_16 | cdea_shift |
| colored_mnist | resnet50 | shift_assign |
| colored_mnist | vit_b_16 | shift_assign |

## 6. Test claims, one cell at a time

This is the writing claim unit. A cell whose seed is missing is omitted. The method row is the confirmatory val row.

### Finished test cells, area 5 percent

The writing claim unit is one finished test cell: one dataset, one backbone, one seed. The method row is the confirmatory val row for that dataset and backbone. Test framing is reported and does not change that row. Images are paired by index. Ahead, behind, and level are the plan's interval rule.

| Dataset | Backbone | Seed | Framing | Method row | Search − assign, TC | Search − assign, ΔD | Method-row TC − attribution difference | Method-row TC − gap attribution | Method-row ΔD − gap attribution |
|---|---|---|---|---|---|---|---|---|---|
| waterbirds | resnet50 | 0 | mixed | shift_assign | -0.03 [-0.11, +0.05] n=200  level | -0.16 [-0.28, -0.03] n=200  behind | +1.81 [+1.60, +2.03] n=200  ahead | +1.00 [+0.83, +1.16] n=200  ahead | -0.03 [-0.28, +0.22] n=200  level |
| waterbirds | resnet50 | 1 | assignment | shift_assign | +0.05 [-0.01, +0.12] n=200  level | -0.01 [-0.12, +0.11] n=200  level | +1.56 [+1.39, +1.74] n=200  ahead | +1.00 [+0.82, +1.19] n=200  ahead | +0.12 [-0.08, +0.31] n=200  level |
| waterbirds | vit_b_16 | 0 | mixed | shift_assign | +0.26 [+0.10, +0.47] n=64  ahead | -0.16 [-0.34, -0.02] n=64  behind | +2.39 [+1.60, +3.18] n=64  ahead | +0.61 [+0.18, +1.07] n=64  ahead | -0.16 [-0.55, +0.22] n=64  level |
| waterbirds | vit_b_16 | 1 | mixed | shift_assign | +0.45 [+0.17, +0.78] n=64  ahead | -0.03 [-0.24, +0.15] n=64  level | +2.29 [+1.48, +3.07] n=64  ahead | +0.85 [+0.30, +1.43] n=64  ahead | +0.13 [-0.39, +0.66] n=64  level |
| imagenet9 | resnet50 | 0 | assignment | shift_assign | +0.05 [-0.03, +0.12] n=200  level | -0.09 [-0.20, +0.02] n=200  level | +1.79 [+1.54, +2.04] n=200  ahead | +1.05 [+0.86, +1.25] n=200  ahead | -0.02 [-0.27, +0.23] n=200  level |
| imagenet9 | resnet50 | 1 | assignment | shift_assign | +0.02 [-0.05, +0.10] n=200  level | -0.05 [-0.17, +0.06] n=200  level | +1.55 [+1.33, +1.77] n=200  ahead | +1.07 [+0.88, +1.26] n=200  ahead | +0.33 [+0.06, +0.59] n=200  ahead |
| imagenet9 | vit_b_16 | 0 | mixed | shift_assign | +0.00 [-0.10, +0.11] n=64  level | -0.09 [-0.19, -0.00] n=64  behind | +1.32 [+0.87, +1.84] n=64  ahead | +0.52 [+0.25, +0.80] n=64  ahead | +0.33 [-0.16, +0.84] n=64  level |
| imagenet9 | vit_b_16 | 1 | mixed | shift_assign | +0.25 [+0.07, +0.47] n=64  ahead | -0.00 [-0.07, +0.06] n=64  level | +1.57 [+0.98, +2.28] n=64  ahead | +0.73 [+0.37, +1.17] n=64  ahead | -0.17 [-0.69, +0.35] n=64  level |
| planted_patch | resnet50 | 0 | mixed | shift_assign | +0.34 [-0.05, +0.76] n=200  level | +1.13 [+0.70, +1.61] n=200  ahead | +4.93 [+3.79, +6.09] n=200  ahead | +0.27 [-0.26, +0.79] n=200  level | -2.32 [-3.00, -1.68] n=200  behind |
| planted_patch | resnet50 | 1 | mixed | shift_assign | +0.04 [-0.10, +0.16] n=200  level | +0.17 [+0.07, +0.30] n=200  ahead | +6.23 [+5.36, +7.07] n=200  ahead | +0.77 [+0.46, +1.13] n=200  ahead | -0.56 [-0.84, -0.29] n=200  behind |
| planted_patch | vit_b_16 | 0 | search ahead | cdea_shift | +1.51 [+0.83, +2.34] n=64  ahead | +6.90 [+5.06, +8.72] n=64  ahead | +2.37 [+1.35, +3.52] n=64  ahead | +7.32 [+6.20, +8.42] n=64  ahead | +6.45 [+4.52, +8.37] n=64  ahead |
| planted_patch | vit_b_16 | 1 | search ahead | cdea_shift | +1.90 [+0.91, +3.08] n=64  ahead | +6.48 [+4.49, +8.55] n=64  ahead | +5.12 [+3.67, +6.69] n=64  ahead | +7.31 [+5.93, +8.66] n=64  ahead | +6.55 [+4.26, +8.77] n=64  ahead |
| planted_patch | vit_b_16 | 2 | search ahead | cdea_shift | +2.69 [+1.64, +3.81] n=64  ahead | +7.50 [+5.57, +9.55] n=64  ahead | +3.31 [+2.18, +4.56] n=64  ahead | +5.21 [+4.13, +6.30] n=64  ahead | +0.78 [-0.89, +2.37] n=64  level |
| colored_mnist | resnet50 | 0 | assignment | shift_assign | +0.05 [-0.00, +0.11] n=200  level | +0.00 [-0.07, +0.07] n=200  level | +0.72 [+0.59, +0.88] n=200  ahead | +0.11 [-0.02, +0.30] n=200  level | -0.01 [-0.13, +0.12] n=200  level |
| colored_mnist | resnet50 | 1 | mixed | shift_assign | +0.10 [+0.03, +0.18] n=200  ahead | +0.01 [-0.09, +0.10] n=200  level | +0.74 [+0.57, +0.94] n=200  ahead | +0.02 [-0.09, +0.14] n=200  level | -0.04 [-0.18, +0.10] n=200  level |
| colored_mnist | vit_b_16 | 0 | mixed | shift_assign | +0.10 [+0.03, +0.19] n=64  ahead | -0.01 [-0.10, +0.07] n=64  level | +0.78 [+0.50, +1.12] n=64  ahead | -0.12 [-0.29, +0.03] n=64  level | +0.17 [-0.09, +0.49] n=64  level |
| colored_mnist | vit_b_16 | 1 | mixed | shift_assign | +0.08 [+0.03, +0.14] n=64  ahead | -0.00 [-0.09, +0.08] n=64  level | +0.29 [+0.17, +0.41] n=64  ahead | -0.10 [-0.19, -0.02] n=64  behind | +0.19 [-0.08, +0.53] n=64  level |

## 7. Test claims, finished seeds pooled

This pool is the writing summary of the finished test seeds. Remaining seeds complete the statistics.

### Finished test seeds pooled, area 5 percent

Images are paired by index and concatenated across the finished test seeds named in the row. This pool is a writing summary of the finished seeds. Remaining seeds are for the final statistics. The method row is the confirmatory val row. Test framing is reported and does not change that row.

| Dataset | Backbone | Seeds | Framing | Method row | Search − assign, TC | Search − assign, ΔD |
|---|---|---|---|---|---|---|
| waterbirds | resnet50 | 0,1 | assignment | shift_assign | +0.01 [-0.04, +0.06] n=400  level | -0.08 [-0.17, +0.00] n=400  level |
| waterbirds | vit_b_16 | 0,1 | mixed | shift_assign | +0.36 [+0.19, +0.56] n=128  ahead | -0.09 [-0.22, +0.02] n=128  level |
| imagenet9 | resnet50 | 0,1 | assignment | shift_assign | +0.03 [-0.02, +0.08] n=400  level | -0.07 [-0.15, +0.01] n=400  level |
| imagenet9 | vit_b_16 | 0,1 | mixed | shift_assign | +0.12 [+0.02, +0.25] n=128  ahead | -0.04 [-0.11, +0.01] n=128  level |
| planted_patch | resnet50 | 0,1 | mixed | shift_assign | +0.19 [-0.03, +0.39] n=400  level | +0.65 [+0.42, +0.91] n=400  ahead |
| planted_patch | vit_b_16 | 0,1,2 | search ahead | cdea_shift | +2.03 [+1.48, +2.64] n=192  ahead | +6.96 [+5.87, +8.09] n=192  ahead |
| colored_mnist | resnet50 | 0,1 | mixed | shift_assign | +0.07 [+0.03, +0.13] n=400  ahead | +0.01 [-0.06, +0.06] n=400  level |
| colored_mnist | vit_b_16 | 0,1 | mixed | shift_assign | +0.09 [+0.04, +0.14] n=128  ahead | -0.01 [-0.07, +0.05] n=128  level |

| Dataset | Backbone | Method row | TC − attribution difference | TC − gap attribution | ΔD − attribution difference | ΔD − gap attribution | RN − attribution difference | RN − gap attribution |
|---|---|---|---|---|---|---|---|---|
| waterbirds | resnet50 | shift_assign | +1.69 [+1.55, +1.82] n=400  ahead | +1.00 [+0.87, +1.12] n=400  ahead | +0.89 [+0.68, +1.10] n=400  ahead | +0.04 [-0.12, +0.20] n=400  level | +0.90 [+0.71, +1.09] n=400  ahead | +0.20 [+0.02, +0.38] n=400  ahead |
| waterbirds | vit_b_16 | shift_assign | +2.34 [+1.80, +2.88] n=128  ahead | +0.73 [+0.37, +1.11] n=128  ahead | +2.28 [+1.79, +2.78] n=128  ahead | -0.02 [-0.34, +0.33] n=128  level | +1.53 [+1.24, +1.83] n=128  ahead | +0.52 [+0.30, +0.73] n=128  ahead |
| imagenet9 | resnet50 | shift_assign | +1.67 [+1.50, +1.84] n=400  ahead | +1.06 [+0.93, +1.20] n=400  ahead | +0.41 [+0.20, +0.60] n=400  ahead | +0.16 [-0.03, +0.35] n=400  level | +1.65 [+1.37, +1.94] n=400  ahead | +0.72 [+0.43, +1.02] n=400  ahead |
| imagenet9 | vit_b_16 | shift_assign | +1.44 [+1.06, +1.86] n=128  ahead | +0.62 [+0.39, +0.87] n=128  ahead | +2.14 [+1.62, +2.66] n=128  ahead | +0.08 [-0.29, +0.46] n=128  level | +1.50 [+1.09, +1.95] n=128  ahead | +0.83 [+0.53, +1.13] n=128  ahead |
| planted_patch | resnet50 | shift_assign | +5.58 [+4.86, +6.34] n=400  ahead | +0.52 [+0.22, +0.85] n=400  ahead | +0.02 [-0.53, +0.58] n=400  level | -1.44 [-1.82, -1.08] n=400  behind | -0.04 [-0.07, -0.01] n=400  behind | -0.05 [-0.08, -0.02] n=400  behind |
| planted_patch | vit_b_16 | cdea_shift | +3.60 [+2.87, +4.35] n=192  ahead | +6.61 [+5.91, +7.32] n=192  ahead | +7.22 [+5.93, +8.46] n=192  ahead | +4.60 [+3.43, +5.78] n=192  ahead | +0.40 [+0.27, +0.56] n=192  ahead | +0.06 [+0.01, +0.12] n=192  ahead |
| colored_mnist | resnet50 | shift_assign | +0.73 [+0.62, +0.85] n=400  ahead | +0.07 [-0.02, +0.17] n=400  level | +0.26 [+0.13, +0.39] n=400  ahead | -0.02 [-0.12, +0.07] n=400  level | +1.56 [+1.34, +1.80] n=400  ahead | +0.51 [+0.27, +0.74] n=400  ahead |
| colored_mnist | vit_b_16 | shift_assign | +0.53 [+0.37, +0.72] n=128  ahead | -0.11 [-0.20, -0.02] n=128  behind | +0.98 [+0.63, +1.32] n=128  ahead | +0.18 [-0.01, +0.40] n=128  level | +0.01 [-0.32, +0.32] n=128  level | -0.16 [-0.41, +0.05] n=128  level |

Planted-patch mass of the method row. The interval is SPC against 0.

- resnet50, seeds 0,1, shift_assign: +0.36 [+0.35, +0.37] n=400  ahead
- vit_b_16, seeds 0,1,2, cdea_shift: +0.20 [+0.18, +0.22] n=192  ahead

## 7b. Family S, ResNet-50, test read

Family S on the test read is incomplete. A ResNet-50 test seed is missing. The finished seeds are for writing. The remaining seeds complete this check.

## 8. Method means, finished test seeds, area 5 percent

Means at area 0.05. Each entry is the mean over the pooled images of the finished seeds.

| Dataset | Backbone | Method | TC | ΔD | RN | PUR_R | PUR_S | RoleSep | SPC |
|---|---|---|---|---|---|---|---|---|---|
| waterbirds | resnet50 | shift_assign | 2.71 | 1.21 | 2.69 | 0.92 | 0.88 | n/a | 4.91 |
| waterbirds | resnet50 | cdea_shift | 2.73 | 1.12 | 2.83 | 1.10 | 0.74 | n/a | 4.93 |
| waterbirds | resnet50 | gap_attribution | 1.72 | 1.16 | 2.49 | 0.61 | 0.79 | n/a | 4.78 |
| waterbirds | resnet50 | attribution_difference | 1.03 | 0.32 | 1.79 | -0.06 | -0.45 | n/a | 2.89 |
| waterbirds | resnet50 | spray | 0.08 | -0.14 | 0.02 | -1.24 | -0.35 | n/a | 0.86 |
| waterbirds | resnet50 | extremal_shift | 0.52 | -0.20 | 0.18 | -0.66 | -0.52 | n/a | 0.05 |
| waterbirds | resnet50 | random_floor | 0.84 | 0.20 | -0.02 | -0.76 | -0.03 | n/a | 0.05 |
| waterbirds | vit_b_16 | shift_assign | 2.75 | 1.17 | 2.11 | 0.35 | 1.06 | n/a | 5.03 |
| waterbirds | vit_b_16 | cdea_shift | 3.11 | 1.07 | 2.24 | 0.51 | 0.95 | n/a | 4.96 |
| waterbirds | vit_b_16 | gap_attribution | 2.02 | 1.18 | 1.59 | -0.58 | 1.01 | n/a | 4.79 |
| waterbirds | vit_b_16 | attribution_difference | 0.41 | -1.12 | 0.57 | -1.59 | -1.84 | n/a | -0.13 |
| waterbirds | vit_b_16 | spray | 0.61 | -0.20 | 0.11 | -0.28 | -0.39 | n/a | -0.16 |
| waterbirds | vit_b_16 | extremal_shift | 0.62 | -0.14 | 0.36 | -0.77 | -0.39 | n/a | 0.43 |
| waterbirds | vit_b_16 | random_floor | 0.80 | -0.05 | -0.01 | -0.62 | -0.23 | n/a | -0.06 |
| imagenet9 | resnet50 | shift_assign | 2.20 | 1.04 | 3.05 | 1.55 | 0.59 | n/a | 4.92 |
| imagenet9 | resnet50 | cdea_shift | 2.23 | 0.97 | 3.15 | 1.61 | 0.50 | n/a | 4.93 |
| imagenet9 | resnet50 | gap_attribution | 1.14 | 0.89 | 2.33 | 0.45 | 0.34 | n/a | 4.32 |
| imagenet9 | resnet50 | attribution_difference | 0.53 | 0.64 | 1.40 | -0.32 | -0.04 | n/a | 2.91 |
| imagenet9 | resnet50 | spray | -0.02 | -0.04 | 0.11 | -1.00 | -0.53 | n/a | 0.20 |
| imagenet9 | resnet50 | extremal_shift | 0.09 | -0.23 | 1.36 | -0.25 | -0.82 | n/a | 1.46 |
| imagenet9 | resnet50 | random_floor | 0.22 | -0.01 | -0.00 | -0.80 | -0.40 | n/a | -0.06 |
| imagenet9 | vit_b_16 | shift_assign | 1.49 | 0.96 | 2.17 | -0.30 | 0.72 | n/a | 5.41 |
| imagenet9 | vit_b_16 | cdea_shift | 1.61 | 0.92 | 2.43 | 0.04 | 0.67 | n/a | 5.54 |
| imagenet9 | vit_b_16 | gap_attribution | 0.86 | 0.88 | 1.34 | -1.36 | 0.68 | n/a | 5.07 |
| imagenet9 | vit_b_16 | attribution_difference | 0.04 | -1.18 | 0.67 | -2.04 | -2.08 | n/a | 0.51 |
| imagenet9 | vit_b_16 | spray | 0.04 | -0.03 | 0.25 | -0.26 | -0.35 | n/a | 0.02 |
| imagenet9 | vit_b_16 | extremal_shift | 0.02 | 0.05 | 0.37 | -1.51 | -0.14 | n/a | 1.74 |
| imagenet9 | vit_b_16 | random_floor | 0.09 | 0.07 | -0.05 | -0.64 | -0.23 | n/a | -0.04 |
| planted_patch | resnet50 | shift_assign | 20.68 | 19.50 | 0.30 | -0.22 | 19.50 | 0.36 | 30.33 |
| planted_patch | resnet50 | cdea_shift | 20.87 | 20.16 | 0.30 | -0.30 | 20.16 | 0.38 | 31.03 |
| planted_patch | resnet50 | gap_attribution | 20.16 | 20.94 | 0.34 | -0.19 | 20.94 | 0.40 | 32.02 |
| planted_patch | resnet50 | attribution_difference | 15.10 | 19.48 | 0.34 | -0.09 | 19.48 | 0.37 | 29.83 |
| planted_patch | resnet50 | spray | 1.91 | 0.84 | -0.05 | -0.64 | 0.61 | 0.02 | 1.18 |
| planted_patch | resnet50 | extremal_shift | 5.50 | 5.21 | -0.45 | -2.03 | 5.09 | 0.08 | 6.54 |
| planted_patch | resnet50 | random_floor | 0.73 | -0.15 | 0.12 | -0.37 | -0.39 | -0.00 | 0.08 |
| planted_patch | vit_b_16 | shift_assign | 16.11 | 7.64 | 0.01 | -0.06 | 7.64 | 0.08 | 11.81 |
| planted_patch | vit_b_16 | cdea_shift | 18.14 | 14.61 | 0.02 | -0.09 | 14.60 | 0.20 | 20.82 |
| planted_patch | vit_b_16 | gap_attribution | 11.53 | 10.01 | -0.03 | -0.19 | 10.01 | 0.25 | 14.70 |
| planted_patch | vit_b_16 | attribution_difference | 14.54 | 7.39 | -0.38 | -1.11 | 7.35 | -0.00 | 9.67 |
| planted_patch | vit_b_16 | spray | 0.43 | -0.01 | 0.01 | -0.01 | -0.03 | -0.00 | -0.01 |
| planted_patch | vit_b_16 | extremal_shift | 12.29 | 4.89 | -0.19 | -0.81 | 4.88 | 0.22 | 6.63 |
| planted_patch | vit_b_16 | random_floor | 0.38 | -0.01 | -0.00 | -0.04 | -0.03 | 0.00 | -0.02 |
| colored_mnist | resnet50 | shift_assign | 1.59 | 0.10 | 2.45 | 1.35 | -0.67 | n/a | 2.86 |
| colored_mnist | resnet50 | cdea_shift | 1.66 | 0.11 | 2.58 | 1.46 | -0.58 | n/a | 3.10 |
| colored_mnist | resnet50 | gap_attribution | 1.52 | 0.12 | 1.94 | 0.76 | -0.66 | n/a | 2.45 |
| colored_mnist | resnet50 | attribution_difference | 0.86 | -0.16 | 0.89 | 0.17 | -0.78 | n/a | 0.89 |
| colored_mnist | resnet50 | spray | 0.18 | 0.04 | -0.05 | -0.20 | -0.03 | n/a | -0.04 |
| colored_mnist | resnet50 | extremal_shift | 0.33 | -0.21 | 1.04 | 0.09 | -0.53 | n/a | 1.22 |
| colored_mnist | resnet50 | random_floor | 0.23 | 0.02 | -0.02 | -0.17 | -0.09 | n/a | -0.03 |
| colored_mnist | vit_b_16 | shift_assign | 0.86 | 0.11 | 0.64 | -0.17 | -0.13 | n/a | 1.61 |
| colored_mnist | vit_b_16 | cdea_shift | 0.95 | 0.11 | 0.74 | -0.13 | -0.10 | n/a | 1.81 |
| colored_mnist | vit_b_16 | gap_attribution | 0.97 | -0.07 | 0.79 | -0.18 | -0.42 | n/a | 1.45 |
| colored_mnist | vit_b_16 | attribution_difference | 0.33 | -0.86 | 0.62 | -0.20 | -1.67 | n/a | -0.28 |
| colored_mnist | vit_b_16 | spray | 0.07 | 0.00 | 0.05 | 0.01 | -0.03 | n/a | 0.04 |
| colored_mnist | vit_b_16 | extremal_shift | 0.09 | -0.48 | 0.61 | -0.75 | -0.85 | n/a | 1.06 |
| colored_mnist | vit_b_16 | random_floor | 0.03 | 0.00 | 0.02 | -0.05 | -0.05 | n/a | -0.01 |

## 9. Other areas, finished test seeds

Areas 10 and 25 percent are reported. They are not a repair of the 5 percent comparison. A search-ahead label at 25 percent does not change the 5 percent method row.

### Area 10 percent

| Dataset | Backbone | Seeds | Framing | Method row | Search − assign, TC | Search − assign, ΔD | Method-row TC − attribution difference | Method-row ΔD − gap attribution |
|---|---|---|---|---|---|---|---|---|
| waterbirds | resnet50 | 0,1 | mixed | shift_assign | +0.23 [+0.16, +0.31] n=400  ahead | -0.03 [-0.11, +0.05] n=400  level | +1.75 [+1.56, +1.95] n=400  ahead | -0.10 [-0.29, +0.10] n=400  level |
| waterbirds | vit_b_16 | 0,1 | mixed | shift_assign | +0.66 [+0.42, +0.92] n=128  ahead | -0.11 [-0.32, +0.09] n=128  level | +2.03 [+1.43, +2.68] n=128  ahead | -0.08 [-0.47, +0.34] n=128  level |
| imagenet9 | resnet50 | 0,1 | mixed | shift_assign | +0.25 [+0.17, +0.34] n=400  ahead | -0.09 [-0.20, +0.03] n=400  level | +1.42 [+1.23, +1.62] n=400  ahead | +0.26 [+0.03, +0.49] n=400  ahead |
| imagenet9 | vit_b_16 | 0,1 | mixed | shift_assign | +0.28 [+0.15, +0.42] n=128  ahead | -0.07 [-0.19, +0.03] n=128  level | +1.42 [+0.98, +1.86] n=128  ahead | -0.18 [-0.58, +0.21] n=128  level |
| planted_patch | resnet50 | 0,1 | mixed | shift_assign | +0.04 [+0.01, +0.09] n=400  ahead | -0.08 [-0.27, +0.10] n=400  level | +1.10 [+0.79, +1.42] n=400  ahead | +0.78 [+0.57, +0.99] n=400  ahead |
| planted_patch | vit_b_16 | 0,1,2 | search ahead | cdea_shift | +2.02 [+1.45, +2.62] n=192  ahead | +6.83 [+5.74, +7.97] n=192  ahead | +0.99 [+0.54, +1.49] n=192  ahead | +6.67 [+5.65, +7.68] n=192  ahead |
| colored_mnist | resnet50 | 0,1 | mixed | shift_assign | +0.15 [+0.04, +0.26] n=400  ahead | -0.07 [-0.16, +0.02] n=400  level | +0.60 [+0.47, +0.74] n=400  ahead | -0.21 [-0.36, -0.07] n=400  behind |
| colored_mnist | vit_b_16 | 0,1 | mixed | shift_assign | +0.16 [+0.09, +0.24] n=128  ahead | +0.14 [-0.00, +0.31] n=128  level | +0.47 [+0.28, +0.69] n=128  ahead | +0.47 [+0.11, +0.86] n=128  ahead |

### Area 25 percent

| Dataset | Backbone | Seeds | Framing | Method row | Search − assign, TC | Search − assign, ΔD | Method-row TC − attribution difference | Method-row ΔD − gap attribution |
|---|---|---|---|---|---|---|---|---|
| waterbirds | resnet50 | 0,1 | mixed | shift_assign | +0.55 [+0.44, +0.67] n=400  ahead | +0.04 [-0.08, +0.16] n=400  level | +0.87 [+0.64, +1.10] n=400  ahead | -0.35 [-0.55, -0.16] n=400  behind |
| waterbirds | vit_b_16 | 0,1 | mixed | shift_assign | +0.85 [+0.55, +1.18] n=128  ahead | -0.06 [-0.34, +0.21] n=128  level | +1.05 [+0.34, +1.80] n=128  ahead | +0.56 [+0.02, +1.10] n=128  ahead |
| imagenet9 | resnet50 | 0,1 | mixed | shift_assign | +0.50 [+0.39, +0.63] n=400  ahead | -0.13 [-0.28, +0.01] n=400  level | +0.71 [+0.50, +0.92] n=400  ahead | +0.55 [+0.28, +0.81] n=400  ahead |
| imagenet9 | vit_b_16 | 0,1 | mixed | shift_assign | +0.70 [+0.45, +0.98] n=128  ahead | +0.06 [-0.18, +0.31] n=128  level | +0.62 [+0.12, +1.14] n=128  ahead | +0.02 [-0.49, +0.51] n=128  level |
| planted_patch | resnet50 | 0,1 | mixed | shift_assign | +0.24 [+0.14, +0.36] n=400  ahead | +0.08 [-0.07, +0.22] n=400  level | -0.24 [-0.48, -0.01] n=400  behind | +0.08 [-0.17, +0.33] n=400  level |
| planted_patch | vit_b_16 | 0,1,2 | search ahead | cdea_shift | +2.05 [+1.49, +2.67] n=192  ahead | +7.37 [+6.26, +8.53] n=192  ahead | +0.14 [-0.08, +0.44] n=192  level | +6.64 [+5.61, +7.67] n=192  ahead |
| colored_mnist | resnet50 | 0,1 | assignment | shift_assign | +0.07 [-0.03, +0.18] n=400  level | -0.02 [-0.18, +0.14] n=400  level | -0.14 [-0.26, -0.02] n=400  behind | -1.31 [-1.55, -1.04] n=400  behind |
| colored_mnist | vit_b_16 | 0,1 | mixed | shift_assign | +0.21 [+0.13, +0.30] n=128  ahead | -0.69 [-1.12, -0.30] n=128  behind | -0.40 [-0.59, -0.25] n=128  behind | +1.53 [+0.99, +2.12] n=128  ahead |

## 10. Ablations

Ablations stay on the val cells. The test read ran core methods only. These rows are not test results. Confirmatory val seeds, then seed 0.

Ablations on Waterbirds and planted-patch ResNet-50, area 5%. The difference is the ablation minus the default `cdea_shift` of the same images.

| Dataset | Seeds | Ablation | TC, ablation − search | ΔD, ablation − search |
|---|---|---|---|---|
| waterbirds | 1,2,3 | cdea_shift:S1_deletion | -1.13 [-1.22, -1.03] n=600  behind | +0.80 [+0.68, +0.93] n=600  ahead |
| waterbirds | 1,2,3 | cdea_shift:S2_independent | -0.92 [-1.01, -0.83] n=600  behind | -0.12 [-0.23, -0.01] n=600  behind |
| waterbirds | 1,2,3 | cdea_shift:S3_mean | -0.00 [-0.03, +0.03] n=600  level | -0.00 [-0.06, +0.06] n=600  level |
| waterbirds | 1,2,3 | cdea_shift:S4_uniform | -1.27 [-1.37, -1.17] n=600  behind | -0.61 [-0.74, -0.47] n=600  behind |
| waterbirds | 1,2,3 | cdea_shift:S5_first_order | -1.83 [-1.93, -1.72] n=600  behind | -0.85 [-0.99, -0.71] n=600  behind |
| waterbirds | 1,2,3 | cdea_shift:S7_fixed_boundary | -0.09 [-0.14, -0.05] n=600  behind | -0.05 [-0.12, +0.01] n=600  level |
| waterbirds | 1,2,3 | cdea_shift:S8_fractional | -0.02 [-0.07, +0.02] n=600  level | -0.01 [-0.08, +0.06] n=600  level |
| planted_patch | 1,2,3 | cdea_shift:S1_deletion | -0.59 [-0.77, -0.41] n=600  behind | -0.48 [-0.68, -0.29] n=600  behind |
| planted_patch | 1,2,3 | cdea_shift:S2_independent | -0.70 [-0.97, -0.46] n=600  behind | +0.30 [+0.16, +0.45] n=600  ahead |
| planted_patch | 1,2,3 | cdea_shift:S3_mean | +0.05 [-0.02, +0.12] n=600  level | +0.01 [-0.04, +0.06] n=600  level |
| planted_patch | 1,2,3 | cdea_shift:S4_uniform | -1.08 [-1.37, -0.81] n=600  behind | -0.07 [-0.15, +0.01] n=600  level |
| planted_patch | 1,2,3 | cdea_shift:S5_first_order | -1.09 [-1.35, -0.86] n=600  behind | -0.67 [-0.84, -0.51] n=600  behind |
| planted_patch | 1,2,3 | cdea_shift:S7_fixed_boundary | +0.07 [+0.00, +0.15] n=600  ahead | -0.15 [-0.27, -0.05] n=600  behind |
| planted_patch | 1,2,3 | cdea_shift:S8_fractional | -0.38 [-0.59, -0.19] n=600  behind | +0.15 [+0.08, +0.22] n=600  ahead |

Ablations on Waterbirds and planted-patch ResNet-50, area 5%. The difference is the ablation minus the default `cdea_shift` of the same images.

| Dataset | Seeds | Ablation | TC, ablation − search | ΔD, ablation − search |
|---|---|---|---|---|
| waterbirds | 0 | cdea_shift:S1_deletion | -1.07 [-1.23, -0.92] n=200  behind | +0.78 [+0.59, +0.98] n=200  ahead |
| waterbirds | 0 | cdea_shift:S2_independent | -0.96 [-1.11, -0.82] n=200  behind | -0.07 [-0.28, +0.14] n=200  level |
| waterbirds | 0 | cdea_shift:S3_mean | -0.03 [-0.11, +0.04] n=200  level | -0.04 [-0.15, +0.06] n=200  level |
| waterbirds | 0 | cdea_shift:S4_uniform | -1.25 [-1.44, -1.07] n=200  behind | -0.45 [-0.65, -0.25] n=200  behind |
| waterbirds | 0 | cdea_shift:S5_first_order | -1.75 [-1.92, -1.58] n=200  behind | -0.82 [-1.05, -0.60] n=200  behind |
| waterbirds | 0 | cdea_shift:S7_fixed_boundary | -0.08 [-0.17, -0.00] n=200  behind | -0.11 [-0.22, -0.00] n=200  behind |
| waterbirds | 0 | cdea_shift:S8_fractional | -0.00 [-0.10, +0.10] n=200  level | +0.12 [+0.01, +0.23] n=200  ahead |
| planted_patch | 0 | cdea_shift:S1_deletion | -1.27 [-1.93, -0.67] n=200  behind | -1.32 [-2.01, -0.71] n=200  behind |
| planted_patch | 0 | cdea_shift:S2_independent | -0.98 [-1.61, -0.42] n=200  behind | +0.90 [+0.47, +1.33] n=200  ahead |
| planted_patch | 0 | cdea_shift:S3_mean | -0.06 [-0.26, +0.17] n=200  level | -0.06 [-0.24, +0.12] n=200  level |
| planted_patch | 0 | cdea_shift:S4_uniform | -1.29 [-1.87, -0.76] n=200  behind | -0.46 [-0.85, -0.13] n=200  behind |
| planted_patch | 0 | cdea_shift:S5_first_order | -1.65 [-2.37, -1.00] n=200  behind | -1.24 [-1.79, -0.73] n=200  behind |
| planted_patch | 0 | cdea_shift:S7_fixed_boundary | -0.31 [-0.64, -0.02] n=200  behind | -0.74 [-1.22, -0.31] n=200  behind |
| planted_patch | 0 | cdea_shift:S8_fractional | -0.55 [-0.96, -0.19] n=200  behind | +0.26 [+0.03, +0.51] n=200  ahead |

## 11. Search diagnostics, finished test seeds

`same_as_init` is the share of images whose final top cells equal the step-0 plan's top cells. That is D9. It is not the same bit as the keep-assignment test, which compares payoffs. `overshoot_share` is the share of the transplant payoff that comes from crossing past the other environment's score. That is D3. Both are defined for `cdea_shift` only.

| Dataset | Backbone | Seeds | Mean same_as_init | Mean overshoot |
|---|---|---|---|---|
| waterbirds | resnet50 | 0,1 | 0.51 | 0.06 |
| waterbirds | vit_b_16 | 0,1 | 0.76 | 0.35 |
| imagenet9 | resnet50 | 0,1 | 0.63 | 0.63 |
| imagenet9 | vit_b_16 | 0,1 | 0.73 | 0.34 |
| planted_patch | resnet50 | 0,1 | 0.61 | 0.02 |
| planted_patch | vit_b_16 | 0,1,2 | 0.36 | 0.01 |
| colored_mnist | resnet50 | 0,1 | 0.47 | 0.04 |
| colored_mnist | vit_b_16 | 0,1 | 0.56 | 0.32 |

## 12. Construction masses, finished test seeds

Construction masses of the method row at area 5%. A transplant that copies the background can put shortcut mass on the background; the plan says the text states that.

| Dataset | Backbone | Seeds | Method row | Shortcut mass on background | Robust mass on foreground | Random-mask background mass |
|---|---|---|---|---|---|---|
| waterbirds | resnet50 | 0,1 | shift_assign | 0.92 | 0.57 | 0.87 |
| waterbirds | vit_b_16 | 0,1 | shift_assign | 0.91 | 0.45 | 0.86 |
| planted_patch | resnet50 | 0,1 | shift_assign | 0.41 | 0.98 | 0.04 |
| planted_patch | vit_b_16 | 0,1,2 | cdea_shift | 0.58 | 0.97 | 0.04 |

## 13. Runtime and failed rows, finished test seeds

Mean seconds per image at area 5%, pooled over the finished seeds. The cell records one time per method row.

| Dataset | Backbone | Method | Seconds per image | Failed share | Constant share |
|---|---|---|---|---|---|
| waterbirds | resnet50 | shift_assign | 1.90 | 0.00 | 0.00 |
| waterbirds | resnet50 | cdea_shift | 6.41 | 0.00 | 0.00 |
| waterbirds | resnet50 | gap_attribution | 5.56 | 0.00 | 0.00 |
| waterbirds | resnet50 | attribution_difference | 5.31 | 0.00 | 0.03 |
| waterbirds | resnet50 | spray | 0.40 | 0.00 | 0.00 |
| waterbirds | resnet50 | extremal_shift | 48.40 | 0.00 | 0.00 |
| waterbirds | resnet50 | random_floor | 0.45 | 0.00 | 0.00 |
| waterbirds | vit_b_16 | shift_assign | 2.71 | 0.00 | 0.00 |
| waterbirds | vit_b_16 | cdea_shift | 11.09 | 0.00 | 0.00 |
| waterbirds | vit_b_16 | gap_attribution | 3.26 | 0.00 | 0.00 |
| waterbirds | vit_b_16 | attribution_difference | 3.21 | 0.00 | 0.00 |
| waterbirds | vit_b_16 | spray | 0.39 | 0.00 | 0.00 |
| waterbirds | vit_b_16 | extremal_shift | 63.33 | 0.00 | 0.00 |
| waterbirds | vit_b_16 | random_floor | 0.52 | 0.00 | 0.00 |
| imagenet9 | resnet50 | shift_assign | 2.36 | 0.00 | 0.00 |
| imagenet9 | resnet50 | cdea_shift | 6.14 | 0.00 | 0.00 |
| imagenet9 | resnet50 | gap_attribution | 6.74 | 0.00 | 0.00 |
| imagenet9 | resnet50 | attribution_difference | 6.34 | 0.00 | 0.01 |
| imagenet9 | resnet50 | spray | 0.43 | 0.00 | 0.00 |
| imagenet9 | resnet50 | extremal_shift | 71.35 | 0.00 | 0.00 |
| imagenet9 | resnet50 | random_floor | 0.47 | 0.00 | 0.00 |
| imagenet9 | vit_b_16 | shift_assign | 4.34 | 0.00 | 0.00 |
| imagenet9 | vit_b_16 | cdea_shift | 17.05 | 0.00 | 0.00 |
| imagenet9 | vit_b_16 | gap_attribution | 4.61 | 0.00 | 0.00 |
| imagenet9 | vit_b_16 | attribution_difference | 4.40 | 0.00 | 0.00 |
| imagenet9 | vit_b_16 | spray | 0.59 | 0.00 | 0.00 |
| imagenet9 | vit_b_16 | extremal_shift | 94.01 | 0.00 | 0.00 |
| imagenet9 | vit_b_16 | random_floor | 0.50 | 0.00 | 0.00 |
| planted_patch | resnet50 | shift_assign | 2.78 | 0.00 | 0.00 |
| planted_patch | resnet50 | cdea_shift | 8.65 | 0.00 | 0.00 |
| planted_patch | resnet50 | gap_attribution | 9.23 | 0.00 | 0.01 |
| planted_patch | resnet50 | attribution_difference | 8.69 | 0.00 | 0.14 |
| planted_patch | resnet50 | spray | 0.66 | 0.00 | 0.00 |
| planted_patch | resnet50 | extremal_shift | 74.52 | 0.00 | 0.00 |
| planted_patch | resnet50 | random_floor | 0.48 | 0.00 | 0.00 |
| planted_patch | vit_b_16 | shift_assign | 5.21 | 0.00 | 0.00 |
| planted_patch | vit_b_16 | cdea_shift | 19.70 | 0.00 | 0.00 |
| planted_patch | vit_b_16 | gap_attribution | 5.72 | 0.00 | 0.00 |
| planted_patch | vit_b_16 | attribution_difference | 5.57 | 0.00 | 0.00 |
| planted_patch | vit_b_16 | spray | 0.74 | 0.00 | 0.00 |
| planted_patch | vit_b_16 | extremal_shift | 95.86 | 0.00 | 0.00 |
| planted_patch | vit_b_16 | random_floor | 0.75 | 0.00 | 0.00 |
| colored_mnist | resnet50 | shift_assign | 2.26 | 0.00 | 0.00 |
| colored_mnist | resnet50 | cdea_shift | 6.02 | 0.00 | 0.00 |
| colored_mnist | resnet50 | gap_attribution | 6.46 | 0.00 | 0.00 |
| colored_mnist | resnet50 | attribution_difference | 5.97 | 0.00 | 0.00 |
| colored_mnist | resnet50 | spray | 0.43 | 0.00 | 0.00 |
| colored_mnist | resnet50 | extremal_shift | 72.46 | 0.00 | 0.00 |
| colored_mnist | resnet50 | random_floor | 0.43 | 0.00 | 0.00 |
| colored_mnist | vit_b_16 | shift_assign | 5.08 | 0.00 | 0.00 |
| colored_mnist | vit_b_16 | cdea_shift | 17.78 | 0.00 | 0.00 |
| colored_mnist | vit_b_16 | gap_attribution | 5.10 | 0.00 | 0.01 |
| colored_mnist | vit_b_16 | attribution_difference | 4.94 | 0.00 | 0.01 |
| colored_mnist | vit_b_16 | spray | 0.67 | 0.00 | 0.00 |
| colored_mnist | vit_b_16 | extremal_shift | 98.01 | 0.00 | 0.00 |
| colored_mnist | vit_b_16 | random_floor | 0.67 | 0.00 | 0.00 |

## 14. Model accuracy on the scored test images

### Finished test seeds

Accuracy is the share of scored test images whose predicted class matches the label. It is a property of the checkpoint and the drawn images, not of the explanation.

| Dataset | Backbone | Seeds | Accuracy | n |
|---|---|---|---|---|
| waterbirds | resnet50 | 0,1 | 0.970 | 400 |
| waterbirds | vit_b_16 | 0,1 | 0.930 | 128 |
| imagenet9 | resnet50 | 0,1 | 0.905 | 400 |
| imagenet9 | vit_b_16 | 0,1 | 0.930 | 128 |
| planted_patch | resnet50 | 0,1 | 0.998 | 400 |
| planted_patch | vit_b_16 | 0,1,2 | 1.000 | 192 |
| colored_mnist | resnet50 | 0,1 | 0.998 | 400 |
| colored_mnist | vit_b_16 | 0,1 | 0.984 | 128 |

## 15. Degenerate checks D2 and D4, finished test seeds

These checks are computed from the stored records. D1 and D5 are asserted inside Sinkhorn and are not stored per image.

### Finished test cells

D2 and D4 are gates on `cdea_shift`. D2 passes when the mean soft-minus-hard payoff is at most 0.5 nats for both players. D4 passes when mean `ΔD` of `S` is above mean `ΔD` of the same mask rolled one cell. The assignment has no soft plan in the records, so D2 is not defined for `shift_assign`.

| Dataset | Backbone | Seed | Soft−hard R | Soft−hard S | D2 | ΔD − translated | D4 |
|---|---|---|---|---|---|---|---|
| waterbirds | resnet50 | 0 | -0.000 | -0.001 | pass | +0.738 | pass |
| waterbirds | resnet50 | 1 | -0.002 | +0.001 | pass | +0.834 | pass |
| waterbirds | vit_b_16 | 0 | -0.001 | +0.001 | pass | +0.539 | pass |
| waterbirds | vit_b_16 | 1 | +0.002 | +0.000 | pass | +1.243 | pass |
| imagenet9 | resnet50 | 0 | +0.003 | +0.001 | pass | +0.415 | pass |
| imagenet9 | resnet50 | 1 | +0.005 | +0.001 | pass | +0.767 | pass |
| imagenet9 | vit_b_16 | 0 | -0.007 | +0.001 | pass | +0.862 | pass |
| imagenet9 | vit_b_16 | 1 | +0.000 | -0.001 | pass | +0.470 | pass |
| planted_patch | resnet50 | 0 | +0.000 | -0.000 | pass | +20.372 | pass |
| planted_patch | resnet50 | 1 | -0.001 | -0.000 | pass | +12.690 | pass |
| planted_patch | vit_b_16 | 0 | +0.000 | +0.000 | pass | +10.977 | pass |
| planted_patch | vit_b_16 | 1 | +0.000 | +0.000 | pass | +13.427 | pass |
| planted_patch | vit_b_16 | 2 | +0.000 | +0.000 | pass | +11.503 | pass |
| colored_mnist | resnet50 | 0 | +0.002 | +0.002 | pass | +0.445 | pass |
| colored_mnist | resnet50 | 1 | +0.003 | +0.001 | pass | +0.150 | pass |
| colored_mnist | vit_b_16 | 0 | +0.000 | +0.001 | pass | +0.288 | pass |
| colored_mnist | vit_b_16 | 1 | -0.000 | +0.002 | pass | -0.058 | fail |

## 16. Random-floor sanity check, finished test seeds

Method row minus `random_floor` at area 5 percent, finished test seeds pooled. This is a sanity check. It is not a claim in the plan.

| Dataset | Backbone | Seeds | Method row | TC − random floor | ΔD − random floor |
|---|---|---|---|---|---|
| waterbirds | resnet50 | 0,1 | shift_assign | +1.87 [+1.73, +2.01] n=400  ahead | +1.00 [+0.84, +1.17] n=400  ahead |
| waterbirds | vit_b_16 | 0,1 | shift_assign | +1.95 [+1.46, +2.47] n=128  ahead | +1.21 [+0.86, +1.56] n=128  ahead |
| imagenet9 | resnet50 | 0,1 | shift_assign | +1.98 [+1.80, +2.16] n=400  ahead | +1.05 [+0.86, +1.25] n=400  ahead |
| imagenet9 | vit_b_16 | 0,1 | shift_assign | +1.40 [+1.04, +1.80] n=128  ahead | +0.89 [+0.58, +1.23] n=128  ahead |
| planted_patch | resnet50 | 0,1 | shift_assign | +19.95 [+19.20, +20.75] n=400  ahead | +19.65 [+19.00, +20.30] n=400  ahead |
| planted_patch | vit_b_16 | 0,1,2 | cdea_shift | +17.77 [+17.33, +18.17] n=192  ahead | +14.61 [+13.82, +15.35] n=192  ahead |
| colored_mnist | resnet50 | 0,1 | shift_assign | +1.36 [+1.24, +1.49] n=400  ahead | +0.08 [-0.03, +0.18] n=400  level |
| colored_mnist | vit_b_16 | 0,1 | shift_assign | +0.83 [+0.59, +1.13] n=128  ahead | +0.11 [-0.12, +0.39] n=128  level |

## 17. Planted-patch SPC of every core method, finished test seeds

Planted-patch `SPC@5%` of every core method. The claim reports the method row. The other rows show whether a higher mass score belongs to a comparator.

| Backbone | Seeds | Method | Mean SPC |
|---|---|---|---|
| resnet50 | 0,1 | shift_assign | 0.36 |
| resnet50 | 0,1 | cdea_shift | 0.38 |
| resnet50 | 0,1 | gap_attribution | 0.40 |
| resnet50 | 0,1 | attribution_difference | 0.37 |
| resnet50 | 0,1 | spray | 0.02 |
| resnet50 | 0,1 | extremal_shift | 0.08 |
| resnet50 | 0,1 | random_floor | -0.00 |
| vit_b_16 | 0,1,2 | shift_assign | 0.08 |
| vit_b_16 | 0,1,2 | cdea_shift | 0.20 |
| vit_b_16 | 0,1,2 | gap_attribution | 0.25 |
| vit_b_16 | 0,1,2 | attribution_difference | -0.00 |
| vit_b_16 | 0,1,2 | spray | -0.00 |
| vit_b_16 | 0,1,2 | extremal_shift | 0.22 |
| vit_b_16 | 0,1,2 | random_floor | 0.00 |

## 18. What the finished test cells say

Finished test cells: 17 of 40. Test framing is search ahead on 3 of those cells: planted_patch vit_b_16 seed 0, planted_patch vit_b_16 seed 1, planted_patch vit_b_16 seed 2.
The method row is the confirmatory val row. The search is that row on: planted_patch vit_b_16. The assignment is that row on: waterbirds resnet50, waterbirds vit_b_16, imagenet9 resnet50, imagenet9 vit_b_16, planted_patch resnet50, colored_mnist resnet50, colored_mnist vit_b_16.
Pooled over the finished test seeds of each group, test framing is search ahead on 1 of 8 dataset-backbone groups: planted_patch vit_b_16 (seeds 0,1,2). That test framing does not re-select the method row.
The transplant claim, method-row TC minus attribution difference ahead of 0, holds on 17 of 17 finished test cells.
The deletion reading against gap attribution is behind on: planted_patch resnet50 seed 0, planted_patch resnet50 seed 1. The plan reports that comparison. A loss there leaves F and T unchanged.
Against the random floor on TC, the method row is ahead on every finished test group.
Against the random floor on ΔD, the method row is not ahead on: colored_mnist resnet50 (level), colored_mnist vit_b_16 (level).
These test cells are still missing, so the tables are a writing read of the finished seeds: waterbirds resnet50 seed 2; waterbirds resnet50 seed 3; waterbirds resnet50 seed 4; waterbirds vit_b_16 seed 2; waterbirds vit_b_16 seed 3; waterbirds vit_b_16 seed 4; imagenet9 resnet50 seed 2; imagenet9 resnet50 seed 3; imagenet9 resnet50 seed 4; imagenet9 vit_b_16 seed 2; imagenet9 vit_b_16 seed 3; imagenet9 vit_b_16 seed 4; planted_patch resnet50 seed 2; planted_patch resnet50 seed 3; planted_patch resnet50 seed 4; planted_patch vit_b_16 seed 3; planted_patch vit_b_16 seed 4; colored_mnist resnet50 seed 2; colored_mnist resnet50 seed 3; colored_mnist resnet50 seed 4; colored_mnist vit_b_16 seed 2; colored_mnist vit_b_16 seed 3; colored_mnist vit_b_16 seed 4.
Stanford Dogs is left out of this test read.

## 19. How to use this in the 6-page paper

Write the paper from the formulation and the plan, and take every number from a regenerated table in this file.

A 6-page IEEE shape that fits the claims:

1. Introduction. The two questions, robust and shortcut, and why a saliency difference is a different intervention from a transplant or a deletion.
2. Method. The two payoffs, the assignment, and the search as the add-on that keeps the assignment unless the payoff rises.
3. Comparators and scoring. Gap attribution, attribution difference, SpRAy, Extremal, and the shared ROAD scorer. State that the method trains the transplant and that ΔD is the deletion reading.
4. Experiments. Four test datasets, two backbones, the finished test seeds, area 5 percent primary. Dogs is left out of this test read.
5. Results. Framing table, transplant table, deletion table, planted-patch mass, then the val ablations in brief.
6. Limitations. ColoredMNIST is non-spatial. ΔD and TC answer different interventions. Dogs is left out of this test read. Remaining test seeds complete the statistics.

Claim only what the finished test cells support. The search is the method on a group only when that group's confirmatory val framing is "search ahead". ΔD against gap attribution is the deletion reading. Remaining seeds stay out of the complete paper table until they finish. The candidate grid is a recorded extra, not a selected configuration.

Suggested tables for the paper, all taken from this file after a final regeneration:

- Table I. Framing: search minus assignment on TC and ΔD, from the finished test cells.
- Table II. Transplant: method row minus attribution difference and gap attribution on TC.
- Table III. Deletion reading: method row minus the same comparators on ΔD.
- Table IV. Planted-patch SPC of the method row, with the other methods beside it, and the two val ablations that change the payoff (S1) and the start (S4).
- Setup text. Accuracy, grids, areas, seeds, and the checkpoint recipe from sections 4 and 14.

## 20. Claims to make, and claims not to make

Make, once the finished test tables still support them:

- The paper row is the assignment, except on a group whose confirmatory val 5 percent framing is search ahead.
- The method row beats attribution difference on TC at 5 percent, on the finished test cells where that interval is above 0.
- ΔD against gap attribution is the deletion reading. Report the wins, the ties, and the losses.
- SPC on planted-patch is reported. A positive method-row SPC is not a claim that the method has the highest SPC.
- S1 and S4 are the val ablations that change the payoff and the start.

Do not make:

- A win on ΔD against gap attribution as a paper claim.
- The search as the method on natural images, unless confirmatory val framing on that group is search ahead.
- A confirmatory val number as a paper test result.
- A result from the archived `7594e1bc` test cells.
- A selected configuration from the candidate grid.
- Areas 10 or 25 percent as a repair of the 5 percent comparison.
- Family S as a rejection test. On this test read it is four ResNet-50 datasets, and the smallest two-sided p is 0.125.
- A complete paper test table while section 5 still lists missing cells.

## 21. Still needed for the paper text

The notes now hold the method, the protocol, and the finished test tables. The draft still needs material that is not a result number:

- Citations for Waterbirds, ImageNet-9, ROAD, Grad-CAM, integrated gradients, SpRAy, Extremal Perturbations, Sinkhorn, and HiGHS.
- A related-work paragraph that places transplant and deletion against saliency difference, without treating gap attribution or attribution difference as unmodified external papers.
- One figure: a Waterbirds pair with the two masks. The notebook `notebooks/cdea_shift_example.ipynb` is a working example, not a paper figure.
- Captions that define columns only.

## 22. Still open

- The writing tables are the finished test cells at `9e577f3d`. The inventory in section 5 is the record at the time this file was written.
- Remaining test seeds complete the statistics. Regenerate this file after they finish.
- Stanford Dogs is left out of this test read.
- Ablations remain the val tables in section 10.
- The plan is frozen. Do not edit `SHIFT_EVAL_PLAN.md`.
- Do not use `results/archive/2026-12-28-shift-test-7594e1bc/`.

Regenerate:

```bash
PYTHONPATH=. python scripts/shift_paper_notes.py
```

