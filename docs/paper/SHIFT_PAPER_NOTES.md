# Shift paper notes

These notes are the working source for a 6-page IEEE paper on the shift game. They are not the paper. Result tables in this file are written by `scripts/shift_paper_notes.py` from `shift.csv.gz`. Do not copy a number into the paper by hand. Regenerate the file, then read the number from the regenerated table.

Generated at `2026-12-31 21:54` UTC. Records counted here carry method hash `7594e1bcb2fd4ce0ace5dedcb0cee88fd3e6d8627f7eaf83875548029b115499` and knobs hash `38f5d7c0666d2bdda12b4de05d4b9fd64d4a5bc00732b3c0ad6896bb85d95521`, model source `paper`.

The evaluation plan is `docs/paper/SHIFT_EVAL_PLAN.md`. It was frozen on 2026-12-26, tag `shift-eval-plan-frozen`. That file is not edited after the freeze. Seed 0 is the development read that motivated the claim split. Seeds 1–3 are the confirmatory val read, stamp `7594e1bc`. Seed 4 val was stopped on 2026-12-25 and is not the confirmation. Stanford Dogs stays in the confirmatory val read and is left out of this test read.

The held-out test read is in progress. Paper test records are `results/paper/cells/test/shift/` at stamp `9e577f3d` only. The ImageNet-9 test loader now reads `bg_challenge`. The seven cells at `7594e1bc` are archived and do not count. A finished test cell below is a partial read. It is not the paper test table until all 40 cells finish. On the test read the method row is the row that framing selected on the confirmatory val cells of that dataset and backbone. The test read does not re-select the method row.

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
| Stanford Dogs | id plus 3 restyled views | Background restyled outside the box | Styles are k-means over train images only. The dog inside the box is untouched |
| Planted-patch CIFAR-10 | present, moved, removed | Class-tied hue patch A and neutral checker B | Patch is 32 px. SPC is mass on A minus mass on B. The classifier trains on `present` only |
| ColoredMNIST | id, ood1, ood2 | Digit recoloured to hues `label+1` and `label+2` | Non-spatial. Train correlation is 0.9. `R` and `S` compete for the same pixels |

Models: ResNet-50 and ViT-B/16, paper checkpoints, ImageNet initialisation, 15 epochs, checkpoint selected on val balanced accuracy. Waterbirds, ImageNet-9, planted-patch, and ColoredMNIST are full fine-tunes at learning rate `1e-4`. Stanford Dogs is an ImageNet linear probe at learning rate `1e-3`. Waterbirds training is class-balanced. A val cell is 200 images on ResNet-50 and 64 on ViT-B/16. The grid is 7×7 on ResNet-50 and 14×14 on ViT-B/16. Images are 224. The runs used the GH200.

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

The finished cells also contain a Grad-CAM and integrated-gradients learning-rate grid: `cdea_shift@gradcam_lr0.05_t100`, `cdea_shift@gradcam_lr0.2_t100`, `cdea_shift@ig_lr0.05_t100`, `cdea_shift@ig_lr0.2_t100`. Those rows are not paper rows. They still start from the assignment, because their init stays `evidence`. The default search uses the assignment start, `T = 100`, and learning rate 0.1. There is no configuration search.

Ablations S1–S5, S7, and S8 run on Waterbirds and planted-patch ResNet-50.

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

### 4.4 Splits, seeds, and the gate

The development cells are seed 0, plus the gate cells: Waterbirds and planted-patch, ResNet-50, seeds 0 and 1, 64 images, area 5 percent, the four claim methods. The confirmatory val read is seeds 1–3, stamp `7594e1bc` / `38f5d7c0`. The seed-4 val queue was stopped on 2026-12-25. Stanford Dogs ResNet-50 seed 0 was not run. The test read uses `n = 200` on ResNet-50 and `n = 64` on ViT-B/16, the same counts as val. The Dogs `n = 64` val confirmation was stopped and is not a test setting.

Ahead means the paired difference has its 95 percent bootstrap interval above 0, with 4000 resamples and seed 0. Behind means the interval is below 0. Level means the interval covers 0. A missing method or a missing seed leaves that comparison incomplete. Fast knobs never count.

| Claim | Comparison | Holds when |
|---|---|---|
| F, framing | Search minus assignment, on TC and on ΔD, at 5 percent | Both ahead: the search is the headline. Both level: the assignment is the method. Both behind: the search loses. Anything else is mixed, and the assignment stays the method row |
| T, transplant | Method row minus attribution difference, on TC at 5 percent | The interval is above 0. The same difference against gap attribution is reported |
| D, deletion | Method row minus each comparator, on ΔD at 5 percent | Reported. A loss to gap attribution does not fail F or T |
| P, planted mass | SPC of the method row | Reported on planted-patch |

The method row is the search only when F is "search ahead". Otherwise it is the assignment.

On a val cell the resample unit is the images of that cell. On the gate cells the two seeds are pooled. Family S is the Wilcoxon over the five ResNet-50 datasets, using the confirmatory seeds. It is a consistency check. With five datasets it cannot reject at 0.05.

### 4.5 Commands

```bash
source /home/sureshm/anaconda3/etc/profile.d/conda.sh && conda activate gambitEnv

# One val smoke cell, fast knobs. Fast knobs never satisfy a gate cell.
PYTHONPATH=. python scripts/paper_run.py --game shift --dataset waterbirds --backbone resnet50 --seed 0 --split val --n 1 --methods core --fast --model-source smoke

# Development readout
PYTHONPATH=. python scripts/gate_shift.py --records results/paper/cells --split val --expect-hash 7594e1bc

# Gate readout
PYTHONPATH=. python scripts/gate_shift.py --records results/paper/gate_shift --split val --expect-hash 7594e1bc

# Partial test readout, finished cells only
PYTHONPATH=. python scripts/gate_shift.py --records results/paper/cells --split test --expect-hash 9e577f3d

# These notes
PYTHONPATH=. python scripts/shift_paper_notes.py
```

The confirmatory val read is seeds 1–3. Do not relaunch seed 4. The test queue is `scripts/launch_runs.py --phases shift-test --datasets waterbirds,imagenet9,planted_patch,colored_mnist --final --config-hash 291bd2d48c5502e4`. Count a test cell only at `9e577f3d`.

## 5. What is finished


Development val cells, seed 0. Stanford Dogs ResNet-50 seed 0 is absent.

| Dataset | Backbone | Seeds finished | n |
|---|---|---|---|
| waterbirds | resnet50 | 0 | 200 |
| waterbirds | vit_b_16 | 0 | 64 |
| imagenet9 | resnet50 | 0 | 200 |
| imagenet9 | vit_b_16 | 0 | 64 |
| stanford_dogs | resnet50 | none | 200 |
| stanford_dogs | vit_b_16 | 0 | 64 |
| planted_patch | resnet50 | 0 | 200 |
| planted_patch | vit_b_16 | 0 | 64 |
| colored_mnist | resnet50 | 0 | 200 |
| colored_mnist | vit_b_16 | 0 | 64 |

Confirmatory val cells, seeds 1–3. A missing seed is a cell that has not finished.

| Dataset | Backbone | Seeds finished | n |
|---|---|---|---|
| waterbirds | resnet50 | 1, 2, 3 | 200 |
| waterbirds | vit_b_16 | 1, 2, 3 | 64 |
| imagenet9 | resnet50 | 1, 2, 3 | 200 |
| imagenet9 | vit_b_16 | 1, 2, 3 | 64 |
| stanford_dogs | resnet50 | 1, 2, 3 | 200 |
| stanford_dogs | vit_b_16 | 1, 2, 3 | 64 |
| planted_patch | resnet50 | 1, 2, 3 | 200 |
| planted_patch | vit_b_16 | 1, 2, 3 | 64 |
| colored_mnist | resnet50 | 1, 2, 3 | 200 |
| colored_mnist | vit_b_16 | 1, 2, 3 | 64 |

Missing development or confirmatory val cells at this stamp:

- stanford_dogs resnet50 seed 0

Seed 4 val, stopped 2026-12-25:

- waterbirds resnet50 seed 4 finished and is not the confirmation
- waterbirds vit_b_16 seed 4 finished and is not the confirmation
- imagenet9 resnet50 seed 4 left out
- imagenet9 vit_b_16 seed 4 finished and is not the confirmation
- stanford_dogs resnet50 seed 4 left out
- stanford_dogs vit_b_16 seed 4 left out
- planted_patch resnet50 seed 4 finished and is not the confirmation
- planted_patch vit_b_16 seed 4 finished and is not the confirmation
- colored_mnist resnet50 seed 4 left out
- colored_mnist vit_b_16 seed 4 finished and is not the confirmation

Held-out test cells at `9e577f3d`. Stanford Dogs is left out. A missing seed has not finished.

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

## 6. Confirmatory claims, one cell at a time

This is the claim unit in the plan. A cell whose seed is missing is omitted.

### Finished confirmatory cells, area 5 percent

The plan's val claim unit is one cell: one dataset, one backbone, one seed. Images are paired by index. Ahead, behind, and level are the plan's interval rule.

| Dataset | Backbone | Seed | Framing | Method row | Search − assign, TC | Search − assign, ΔD | Method-row TC − attribution difference | Method-row TC − gap attribution | Method-row ΔD − gap attribution |
|---|---|---|---|---|---|---|---|---|---|
| waterbirds | resnet50 | 1 | mixed | shift_assign | +0.10 [+0.03, +0.18] n=200  ahead | -0.00 [-0.11, +0.10] n=200  level | +1.72 [+1.54, +1.90] n=200  ahead | +1.05 [+0.88, +1.23] n=200  ahead | +0.04 [-0.21, +0.29] n=200  level |
| waterbirds | resnet50 | 2 | mixed | shift_assign | +0.12 [+0.04, +0.21] n=200  ahead | +0.02 [-0.06, +0.10] n=200  level | +1.74 [+1.55, +1.93] n=200  ahead | +1.01 [+0.86, +1.17] n=200  ahead | -0.33 [-0.51, -0.15] n=200  behind |
| waterbirds | resnet50 | 3 | mixed | shift_assign | +0.09 [+0.03, +0.16] n=200  ahead | +0.03 [-0.07, +0.13] n=200  level | +2.07 [+1.89, +2.25] n=200  ahead | +0.96 [+0.78, +1.13] n=200  ahead | +0.08 [-0.13, +0.29] n=200  level |
| waterbirds | vit_b_16 | 1 | mixed | shift_assign | +0.26 [+0.05, +0.52] n=64  ahead | +0.07 [-0.05, +0.24] n=64  level | +2.48 [+1.79, +3.18] n=64  ahead | +0.76 [+0.37, +1.17] n=64  ahead | +0.10 [-0.44, +0.67] n=64  level |
| waterbirds | vit_b_16 | 2 | mixed | shift_assign | +0.16 [+0.08, +0.27] n=64  ahead | +0.04 [-0.05, +0.13] n=64  level | +1.86 [+1.46, +2.27] n=64  ahead | +0.70 [+0.42, +0.99] n=64  ahead | -0.09 [-0.36, +0.19] n=64  level |
| waterbirds | vit_b_16 | 3 | mixed | shift_assign | +0.13 [+0.05, +0.22] n=64  ahead | -0.05 [-0.17, +0.07] n=64  level | +1.78 [+1.40, +2.15] n=64  ahead | +0.65 [+0.41, +0.89] n=64  ahead | +0.00 [-0.18, +0.19] n=64  level |
| imagenet9 | resnet50 | 1 | mixed | shift_assign | +0.16 [+0.03, +0.29] n=200  ahead | -0.09 [-0.26, +0.09] n=200  level | +2.04 [+1.75, +2.33] n=200  ahead | +1.33 [+1.07, +1.59] n=200  ahead | +0.10 [-0.22, +0.44] n=200  level |
| imagenet9 | resnet50 | 2 | assignment | shift_assign | +0.07 [-0.02, +0.18] n=200  level | -0.02 [-0.21, +0.16] n=200  level | +1.79 [+1.52, +2.06] n=200  ahead | +1.30 [+1.05, +1.58] n=200  ahead | +0.00 [-0.38, +0.38] n=200  level |
| imagenet9 | resnet50 | 3 | mixed | shift_assign | +0.12 [+0.03, +0.22] n=200  ahead | -0.21 [-0.36, -0.06] n=200  behind | +1.90 [+1.58, +2.24] n=200  ahead | +1.37 [+1.11, +1.63] n=200  ahead | +0.40 [+0.08, +0.72] n=200  ahead |
| imagenet9 | vit_b_16 | 1 | mixed | shift_assign | +0.37 [+0.12, +0.67] n=64  ahead | -0.12 [-0.29, +0.04] n=64  level | +1.27 [+0.56, +2.04] n=64  ahead | +0.66 [+0.13, +1.20] n=64  ahead | +0.30 [-0.35, +0.96] n=64  level |
| imagenet9 | vit_b_16 | 2 | assignment | shift_assign | +0.26 [-0.05, +0.62] n=64  level | +0.07 [-0.06, +0.21] n=64  level | +1.23 [+0.62, +1.86] n=64  ahead | +0.57 [+0.06, +1.07] n=64  ahead | +0.06 [-0.52, +0.65] n=64  level |
| imagenet9 | vit_b_16 | 3 | mixed | shift_assign | +0.37 [+0.07, +0.81] n=64  ahead | +0.14 [-0.12, +0.52] n=64  level | +1.57 [+0.82, +2.35] n=64  ahead | +0.95 [+0.38, +1.54] n=64  ahead | -0.31 [-1.00, +0.32] n=64  level |
| stanford_dogs | resnet50 | 1 | assignment | shift_assign | +0.02 [-0.00, +0.04] n=200  level | -0.03 [-0.07, +0.00] n=200  level | +0.44 [+0.38, +0.49] n=200  ahead | +0.30 [+0.25, +0.35] n=200  ahead | +0.06 [+0.00, +0.12] n=200  ahead |
| stanford_dogs | resnet50 | 2 | assignment | shift_assign | -0.01 [-0.03, +0.01] n=200  level | -0.01 [-0.04, +0.01] n=200  level | +0.44 [+0.38, +0.50] n=200  ahead | +0.26 [+0.21, +0.32] n=200  ahead | +0.05 [-0.01, +0.12] n=200  level |
| stanford_dogs | resnet50 | 3 | assignment | shift_assign | -0.01 [-0.03, +0.02] n=200  level | -0.00 [-0.03, +0.03] n=200  level | +0.45 [+0.39, +0.53] n=200  ahead | +0.31 [+0.25, +0.37] n=200  ahead | +0.04 [-0.02, +0.11] n=200  level |
| stanford_dogs | vit_b_16 | 1 | assignment | shift_assign | -0.01 [-0.04, +0.02] n=64  level | -0.01 [-0.03, +0.02] n=64  level | +0.32 [+0.22, +0.44] n=64  ahead | -0.05 [-0.17, +0.05] n=64  level | -0.15 [-0.30, -0.02] n=64  behind |
| stanford_dogs | vit_b_16 | 2 | assignment | shift_assign | -0.01 [-0.08, +0.05] n=64  level | -0.03 [-0.10, +0.03] n=64  level | +0.55 [+0.36, +0.74] n=64  ahead | +0.07 [-0.04, +0.20] n=64  level | -0.14 [-0.36, +0.07] n=64  level |
| stanford_dogs | vit_b_16 | 3 | assignment | shift_assign | -0.02 [-0.05, +0.02] n=64  level | -0.04 [-0.09, +0.00] n=64  level | +0.34 [+0.24, +0.47] n=64  ahead | +0.12 [+0.04, +0.19] n=64  ahead | -0.10 [-0.21, +0.00] n=64  level |
| planted_patch | resnet50 | 1 | mixed | shift_assign | -0.02 [-0.18, +0.14] n=200  level | +0.19 [+0.06, +0.35] n=200  ahead | +5.35 [+4.59, +6.14] n=200  ahead | +0.57 [+0.26, +0.91] n=200  ahead | -0.47 [-0.79, -0.15] n=200  behind |
| planted_patch | resnet50 | 2 | assignment | shift_assign | +0.02 [-0.12, +0.12] n=200  level | -0.04 [-0.11, +0.01] n=200  level | +2.93 [+2.26, +3.62] n=200  ahead | +0.41 [+0.22, +0.63] n=200  ahead | -0.25 [-0.38, -0.13] n=200  behind |
| planted_patch | resnet50 | 3 | mixed | shift_assign | +0.20 [+0.07, +0.33] n=200  ahead | +0.07 [-0.01, +0.18] n=200  level | +3.84 [+3.04, +4.65] n=200  ahead | +0.24 [-0.08, +0.57] n=200  level | -0.36 [-0.58, -0.18] n=200  behind |
| planted_patch | vit_b_16 | 1 | search ahead | cdea_shift | +2.08 [+0.98, +3.36] n=64  ahead | +4.48 [+2.72, +6.35] n=64  ahead | +5.21 [+3.80, +6.72] n=64  ahead | +8.54 [+7.17, +9.85] n=64  ahead | +5.35 [+3.17, +7.49] n=64  ahead |
| planted_patch | vit_b_16 | 2 | search ahead | cdea_shift | +1.92 [+1.19, +2.73] n=64  ahead | +7.29 [+5.41, +9.15] n=64  ahead | +3.54 [+2.36, +4.89] n=64  ahead | +3.88 [+2.84, +4.98] n=64  ahead | -0.25 [-2.07, +1.51] n=64  level |
| planted_patch | vit_b_16 | 3 | search ahead | cdea_shift | +2.16 [+1.24, +3.21] n=64  ahead | +2.63 [+1.44, +4.00] n=64  ahead | +2.59 [+1.48, +3.65] n=64  ahead | +2.10 [+1.03, +3.15] n=64  ahead | -0.89 [-2.64, +0.98] n=64  level |
| colored_mnist | resnet50 | 1 | assignment | shift_assign | +0.02 [-0.02, +0.06] n=200  level | +0.03 [-0.02, +0.08] n=200  level | +0.75 [+0.61, +0.94] n=200  ahead | +0.14 [-0.01, +0.35] n=200  level | -0.16 [-0.29, -0.04] n=200  behind |
| colored_mnist | resnet50 | 2 | mixed | shift_assign | +0.05 [+0.01, +0.10] n=200  ahead | -0.06 [-0.15, +0.02] n=200  level | +0.78 [+0.62, +0.97] n=200  ahead | +0.10 [+0.00, +0.22] n=200  ahead | +0.01 [-0.14, +0.14] n=200  level |
| colored_mnist | resnet50 | 3 | mixed | shift_assign | +0.09 [+0.01, +0.20] n=200  ahead | +0.02 [-0.06, +0.10] n=200  level | +0.76 [+0.61, +0.93] n=200  ahead | +0.12 [-0.03, +0.29] n=200  level | -0.04 [-0.19, +0.11] n=200  level |
| colored_mnist | vit_b_16 | 1 | mixed | shift_assign | +0.06 [+0.02, +0.10] n=64  ahead | -0.02 [-0.08, +0.05] n=64  level | +0.48 [+0.27, +0.77] n=64  ahead | +0.02 [-0.09, +0.15] n=64  level | +0.01 [-0.17, +0.22] n=64  level |
| colored_mnist | vit_b_16 | 2 | mixed | shift_assign | +0.04 [+0.01, +0.08] n=64  ahead | -0.06 [-0.16, +0.01] n=64  level | +0.48 [+0.21, +0.87] n=64  ahead | -0.13 [-0.24, -0.01] n=64  behind | +0.35 [-0.01, +0.71] n=64  level |
| colored_mnist | vit_b_16 | 3 | mixed | shift_assign | +0.11 [+0.06, +0.18] n=64  ahead | -0.07 [-0.15, +0.01] n=64  level | +0.75 [+0.48, +1.09] n=64  ahead | -0.08 [-0.37, +0.26] n=64  level | +0.01 [-0.25, +0.24] n=64  level |

## 7. Confirmatory claims, seeds 1–3 pooled

This pool is the confirmatory val summary. Seeds 1–3 are complete on every dataset and backbone.

### Seeds 1–3 pooled, area 5 percent

Images are paired by index and concatenated across the seeds named in the row. This pool is a summary of the finished seeds. The plan's val claim unit remains the single cell.

| Dataset | Backbone | Seeds | Framing | Method row | Search − assign, TC | Search − assign, ΔD |
|---|---|---|---|---|---|---|
| waterbirds | resnet50 | 1,2,3 | mixed | shift_assign | +0.11 [+0.06, +0.15] n=600  ahead | +0.02 [-0.04, +0.07] n=600  level |
| waterbirds | vit_b_16 | 1,2,3 | mixed | shift_assign | +0.18 [+0.10, +0.28] n=192  ahead | +0.02 [-0.05, +0.09] n=192  level |
| imagenet9 | resnet50 | 1,2,3 | mixed | shift_assign | +0.12 [+0.05, +0.18] n=600  ahead | -0.11 [-0.20, -0.01] n=600  behind |
| imagenet9 | vit_b_16 | 1,2,3 | mixed | shift_assign | +0.33 [+0.15, +0.54] n=192  ahead | +0.03 [-0.08, +0.17] n=192  level |
| stanford_dogs | resnet50 | 1,2,3 | assignment | shift_assign | -0.00 [-0.01, +0.01] n=600  level | -0.02 [-0.03, +0.00] n=600  level |
| stanford_dogs | vit_b_16 | 1,2,3 | assignment | shift_assign | -0.01 [-0.04, +0.01] n=192  level | -0.03 [-0.06, +0.00] n=192  level |
| planted_patch | resnet50 | 1,2,3 | mixed | shift_assign | +0.07 [-0.02, +0.15] n=600  level | +0.08 [+0.01, +0.14] n=600  ahead |
| planted_patch | vit_b_16 | 1,2,3 | search ahead | cdea_shift | +2.06 [+1.49, +2.63] n=192  ahead | +4.80 [+3.77, +5.75] n=192  ahead |
| colored_mnist | resnet50 | 1,2,3 | mixed | shift_assign | +0.05 [+0.02, +0.09] n=600  ahead | -0.01 [-0.05, +0.04] n=600  level |
| colored_mnist | vit_b_16 | 1,2,3 | mixed | shift_assign | +0.07 [+0.05, +0.10] n=192  ahead | -0.05 [-0.09, -0.00] n=192  behind |

| Dataset | Backbone | Method row | TC − attribution difference | TC − gap attribution | ΔD − attribution difference | ΔD − gap attribution | RN − attribution difference | RN − gap attribution |
|---|---|---|---|---|---|---|---|---|
| waterbirds | resnet50 | shift_assign | +1.84 [+1.73, +1.96] n=600  ahead | +1.01 [+0.91, +1.10] n=600  ahead | +0.97 [+0.80, +1.14] n=600  ahead | -0.07 [-0.20, +0.05] n=600  level | +0.95 [+0.81, +1.10] n=600  ahead | +0.03 [-0.12, +0.17] n=600  level |
| waterbirds | vit_b_16 | shift_assign | +2.04 [+1.74, +2.34] n=192  ahead | +0.70 [+0.52, +0.89] n=192  ahead | +1.11 [+0.78, +1.44] n=192  ahead | +0.01 [-0.21, +0.23] n=192  level | +1.18 [+0.97, +1.40] n=192  ahead | +0.33 [+0.18, +0.48] n=192  ahead |
| imagenet9 | resnet50 | shift_assign | +1.91 [+1.74, +2.09] n=600  ahead | +1.33 [+1.18, +1.48] n=600  ahead | +0.45 [+0.24, +0.66] n=600  ahead | +0.17 [-0.03, +0.37] n=600  level | +1.07 [+0.85, +1.28] n=600  ahead | +0.69 [+0.48, +0.91] n=600  ahead |
| imagenet9 | vit_b_16 | shift_assign | +1.36 [+0.94, +1.77] n=192  ahead | +0.73 [+0.41, +1.04] n=192  ahead | +1.63 [+1.18, +2.10] n=192  ahead | +0.02 [-0.36, +0.36] n=192  level | +1.41 [+0.99, +1.86] n=192  ahead | +0.66 [+0.39, +0.92] n=192  ahead |
| stanford_dogs | resnet50 | shift_assign | +0.44 [+0.41, +0.48] n=600  ahead | +0.29 [+0.26, +0.32] n=600  ahead | +0.17 [+0.11, +0.23] n=600  ahead | +0.05 [+0.02, +0.09] n=600  ahead | +1.05 [+0.83, +1.27] n=600  ahead | +0.53 [+0.34, +0.72] n=600  ahead |
| stanford_dogs | vit_b_16 | shift_assign | +0.40 [+0.32, +0.49] n=192  ahead | +0.05 [-0.01, +0.10] n=192  level | +0.22 [+0.07, +0.38] n=192  ahead | -0.13 [-0.23, -0.04] n=192  behind | +1.19 [+0.82, +1.57] n=192  ahead | +0.72 [+0.45, +1.02] n=192  ahead |
| planted_patch | resnet50 | shift_assign | +4.04 [+3.61, +4.50] n=600  ahead | +0.41 [+0.25, +0.58] n=600  ahead | +0.78 [+0.52, +1.05] n=600  ahead | -0.36 [-0.49, -0.23] n=600  behind | +0.03 [+0.02, +0.05] n=600  ahead | +0.00 [-0.01, +0.02] n=600  level |
| planted_patch | vit_b_16 | cdea_shift | +3.78 [+3.03, +4.55] n=192  ahead | +4.84 [+4.07, +5.59] n=192  ahead | +5.27 [+3.93, +6.62] n=192  ahead | +1.40 [+0.23, +2.56] n=192  ahead | +0.45 [+0.28, +0.66] n=192  ahead | +0.07 [+0.02, +0.12] n=192  ahead |
| colored_mnist | resnet50 | shift_assign | +0.77 [+0.67, +0.87] n=600  ahead | +0.12 [+0.04, +0.21] n=600  ahead | +0.18 [+0.07, +0.29] n=600  ahead | -0.06 [-0.14, +0.01] n=600  level | +1.21 [+1.07, +1.35] n=600  ahead | +0.36 [+0.21, +0.51] n=600  ahead |
| colored_mnist | vit_b_16 | shift_assign | +0.57 [+0.41, +0.75] n=192  ahead | -0.06 [-0.18, +0.06] n=192  level | +0.68 [+0.46, +0.91] n=192  ahead | +0.12 [-0.03, +0.28] n=192  level | +0.11 [-0.15, +0.36] n=192  level | -0.40 [-0.65, -0.15] n=192  behind |

Planted-patch mass of the method row. The interval is SPC against 0.

- resnet50, seeds 1,2,3, shift_assign: +0.39 [+0.38, +0.39] n=600  ahead
- vit_b_16, seeds 1,2,3, cdea_shift: +0.15 [+0.13, +0.17] n=192  ahead

## 7b. Family S, ResNet-50, seeds 1–3

Family S averages the paired transplant difference over seeds 1–3 inside each ResNet-50 dataset, then applies the two-sided Wilcoxon signed-rank test across the five datasets. With five datasets the smallest two-sided p is 0.0625, so this check cannot reject at 0.05. It does not gate claim T.

| Comparison | Wins | Median difference | Wilcoxon p | n |
|---|---|---|---|---|
| method row TC − attribution_difference | 5/5 | 1.84 | 0.0625 | 5 |
| method row TC − gap_attribution | 5/5 | 0.41 | 0.0625 | 5 |

Dataset means against attribution_difference: waterbirds 1.84, imagenet9 1.91, stanford_dogs 0.44, planted_patch 4.04, colored_mnist 0.77.
Dataset means against gap_attribution: waterbirds 1.01, imagenet9 1.33, stanford_dogs 0.29, planted_patch 0.41, colored_mnist 0.12.

## 8. Development claims

Seed 0 motivated the claim split. These rows are not a confirmation.

### Seed 0 cells, area 5 percent

The plan's val claim unit is one cell: one dataset, one backbone, one seed. Images are paired by index. Ahead, behind, and level are the plan's interval rule.

| Dataset | Backbone | Seed | Framing | Method row | Search − assign, TC | Search − assign, ΔD | Method-row TC − attribution difference | Method-row TC − gap attribution | Method-row ΔD − gap attribution |
|---|---|---|---|---|---|---|---|---|---|
| waterbirds | resnet50 | 0 | assignment | shift_assign | +0.04 [-0.03, +0.12] n=200  level | -0.04 [-0.13, +0.06] n=200  level | +2.15 [+1.96, +2.35] n=200  ahead | +1.04 [+0.89, +1.20] n=200  ahead | -0.25 [-0.51, -0.02] n=200  behind |
| waterbirds | vit_b_16 | 0 | assignment | shift_assign | +0.16 [-0.03, +0.39] n=64  level | -0.08 [-0.23, +0.07] n=64  level | +2.67 [+1.97, +3.41] n=64  ahead | +0.63 [+0.24, +1.04] n=64  ahead | -0.43 [-0.89, +0.02] n=64  level |
| imagenet9 | resnet50 | 0 | assignment | shift_assign | +0.01 [-0.11, +0.12] n=200  level | +0.04 [-0.11, +0.18] n=200  level | +1.80 [+1.53, +2.09] n=200  ahead | +1.30 [+1.08, +1.54] n=200  ahead | +0.07 [-0.25, +0.40] n=200  level |
| imagenet9 | vit_b_16 | 0 | mixed | shift_assign | +0.30 [+0.04, +0.62] n=64  ahead | -0.11 [-0.37, +0.20] n=64  level | +1.31 [+0.57, +2.07] n=64  ahead | +0.69 [+0.16, +1.23] n=64  ahead | -0.02 [-0.57, +0.57] n=64  level |
| stanford_dogs | vit_b_16 | 0 | assignment | shift_assign | -0.02 [-0.06, +0.01] n=64  level | +0.03 [-0.01, +0.08] n=64  level | +0.34 [+0.25, +0.43] n=64  ahead | +0.03 [-0.10, +0.13] n=64  level | -0.09 [-0.23, +0.05] n=64  level |
| planted_patch | resnet50 | 0 | search ahead | cdea_shift | +0.44 [+0.13, +0.74] n=200  ahead | +1.11 [+0.57, +1.69] n=200  ahead | +4.47 [+3.43, +5.53] n=200  ahead | +0.77 [+0.38, +1.20] n=200  ahead | -0.96 [-1.37, -0.56] n=200  behind |
| planted_patch | vit_b_16 | 0 | search ahead | cdea_shift | +0.83 [+0.42, +1.31] n=64  ahead | +6.00 [+4.14, +7.88] n=64  ahead | +2.82 [+1.73, +4.11] n=64  ahead | +7.54 [+6.27, +8.81] n=64  ahead | +5.45 [+3.15, +7.62] n=64  ahead |
| colored_mnist | resnet50 | 0 | assignment | shift_assign | +0.00 [-0.03, +0.04] n=200  level | +0.02 [-0.06, +0.10] n=200  level | +0.72 [+0.58, +0.88] n=200  ahead | +0.06 [-0.06, +0.19] n=200  level | +0.08 [-0.04, +0.20] n=200  level |
| colored_mnist | vit_b_16 | 0 | mixed | shift_assign | +0.03 [+0.01, +0.05] n=64  ahead | -0.14 [-0.34, +0.02] n=64  level | +0.78 [+0.43, +1.27] n=64  ahead | +0.05 [-0.18, +0.42] n=64  level | +0.25 [-0.14, +0.67] n=64  level |

### Seed 0, area 5 percent

Images are paired by index and concatenated across the seeds named in the row. This pool is a summary of the finished seeds. The plan's val claim unit remains the single cell.

| Dataset | Backbone | Seeds | Framing | Method row | Search − assign, TC | Search − assign, ΔD |
|---|---|---|---|---|---|---|
| waterbirds | resnet50 | 0 | assignment | shift_assign | +0.04 [-0.03, +0.12] n=200  level | -0.04 [-0.13, +0.06] n=200  level |
| waterbirds | vit_b_16 | 0 | assignment | shift_assign | +0.16 [-0.03, +0.39] n=64  level | -0.08 [-0.23, +0.07] n=64  level |
| imagenet9 | resnet50 | 0 | assignment | shift_assign | +0.01 [-0.11, +0.12] n=200  level | +0.04 [-0.11, +0.18] n=200  level |
| imagenet9 | vit_b_16 | 0 | mixed | shift_assign | +0.30 [+0.04, +0.62] n=64  ahead | -0.11 [-0.37, +0.20] n=64  level |
| stanford_dogs | vit_b_16 | 0 | assignment | shift_assign | -0.02 [-0.06, +0.01] n=64  level | +0.03 [-0.01, +0.08] n=64  level |
| planted_patch | resnet50 | 0 | search ahead | cdea_shift | +0.44 [+0.13, +0.74] n=200  ahead | +1.11 [+0.57, +1.69] n=200  ahead |
| planted_patch | vit_b_16 | 0 | search ahead | cdea_shift | +0.83 [+0.42, +1.31] n=64  ahead | +6.00 [+4.14, +7.88] n=64  ahead |
| colored_mnist | resnet50 | 0 | assignment | shift_assign | +0.00 [-0.03, +0.04] n=200  level | +0.02 [-0.06, +0.10] n=200  level |
| colored_mnist | vit_b_16 | 0 | mixed | shift_assign | +0.03 [+0.01, +0.05] n=64  ahead | -0.14 [-0.34, +0.02] n=64  level |

| Dataset | Backbone | Method row | TC − attribution difference | TC − gap attribution | ΔD − attribution difference | ΔD − gap attribution | RN − attribution difference | RN − gap attribution |
|---|---|---|---|---|---|---|---|---|
| waterbirds | resnet50 | shift_assign | +2.15 [+1.96, +2.35] n=200  ahead | +1.04 [+0.89, +1.20] n=200  ahead | +0.92 [+0.62, +1.21] n=200  ahead | -0.25 [-0.51, -0.02] n=200  behind | +1.27 [+0.98, +1.56] n=200  ahead | +0.38 [+0.12, +0.64] n=200  ahead |
| waterbirds | vit_b_16 | shift_assign | +2.67 [+1.97, +3.41] n=64  ahead | +0.63 [+0.24, +1.04] n=64  ahead | +2.56 [+1.84, +3.31] n=64  ahead | -0.43 [-0.89, +0.02] n=64  level | +1.23 [+0.72, +1.73] n=64  ahead | +0.16 [-0.16, +0.47] n=64  level |
| imagenet9 | resnet50 | shift_assign | +1.80 [+1.53, +2.09] n=200  ahead | +1.30 [+1.08, +1.54] n=200  ahead | +0.61 [+0.26, +0.98] n=200  ahead | +0.07 [-0.25, +0.40] n=200  level | +1.07 [+0.63, +1.51] n=200  ahead | +0.40 [+0.02, +0.79] n=200  ahead |
| imagenet9 | vit_b_16 | shift_assign | +1.31 [+0.57, +2.07] n=64  ahead | +0.69 [+0.16, +1.23] n=64  ahead | +1.46 [+0.70, +2.27] n=64  ahead | -0.02 [-0.57, +0.57] n=64  level | +1.24 [+0.64, +1.84] n=64  ahead | +0.66 [+0.13, +1.19] n=64  ahead |
| stanford_dogs | vit_b_16 | shift_assign | +0.34 [+0.25, +0.43] n=64  ahead | +0.03 [-0.10, +0.13] n=64  level | +0.26 [+0.03, +0.49] n=64  ahead | -0.09 [-0.23, +0.05] n=64  level | +0.73 [+0.25, +1.23] n=64  ahead | +0.42 [+0.06, +0.76] n=64  ahead |
| planted_patch | resnet50 | cdea_shift | +4.47 [+3.43, +5.53] n=200  ahead | +0.77 [+0.38, +1.20] n=200  ahead | +0.17 [-0.48, +0.82] n=200  level | -0.96 [-1.37, -0.56] n=200  behind | -0.01 [-0.05, +0.02] n=200  level | -0.06 [-0.09, -0.03] n=200  behind |
| planted_patch | vit_b_16 | cdea_shift | +2.82 [+1.73, +4.11] n=64  ahead | +7.54 [+6.27, +8.81] n=64  ahead | +5.09 [+2.68, +7.37] n=64  ahead | +5.45 [+3.15, +7.62] n=64  ahead | +0.28 [+0.08, +0.62] n=64  ahead | +0.03 [+0.01, +0.05] n=64  ahead |
| colored_mnist | resnet50 | shift_assign | +0.72 [+0.58, +0.88] n=200  ahead | +0.06 [-0.06, +0.19] n=200  level | +0.19 [+0.06, +0.32] n=200  ahead | +0.08 [-0.04, +0.20] n=200  level | +1.82 [+1.51, +2.13] n=200  ahead | +0.46 [+0.14, +0.80] n=200  ahead |
| colored_mnist | vit_b_16 | shift_assign | +0.78 [+0.43, +1.27] n=64  ahead | +0.05 [-0.18, +0.42] n=64  level | +0.95 [+0.56, +1.37] n=64  ahead | +0.25 [-0.14, +0.67] n=64  level | +0.23 [-0.07, +0.53] n=64  level | -0.16 [-0.36, +0.05] n=64  level |

Planted-patch mass of the method row. The interval is SPC against 0.

- resnet50, seeds 0, cdea_shift: +0.38 [+0.38, +0.39] n=200  ahead
- vit_b_16, seeds 0, cdea_shift: +0.17 [+0.13, +0.21] n=64  ahead

## 9. Gate cells

Waterbirds and planted-patch, ResNet-50, seeds 0 and 1, 64 images, area 5 percent. These cells are the development gate, not the confirmatory val read. The plan pools the two gate seeds.

### Gate, seeds 0 and 1 pooled, area 5 percent

Images are paired by index and concatenated across the two gate seeds. The plan pools seeds 0 and 1 on the gate cells.

| Dataset | Backbone | Seeds | Framing | Method row | Search − assign, TC | Search − assign, ΔD |
|---|---|---|---|---|---|---|
| waterbirds | resnet50 | 0,1 | mixed | shift_assign | +0.07 [-0.01, +0.15] n=128  level | -0.12 [-0.22, -0.02] n=128  behind |
| planted_patch | resnet50 | 0,1 | assignment | shift_assign | +0.05 [-0.34, +0.37] n=128  level | +0.54 [-0.07, +1.19] n=128  level |

| Dataset | Backbone | Method row | TC − attribution difference | TC − gap attribution | ΔD − attribution difference | ΔD − gap attribution | RN − attribution difference | RN − gap attribution |
|---|---|---|---|---|---|---|---|---|
| waterbirds | resnet50 | shift_assign | +2.03 [+1.81, +2.25] n=128  ahead | +1.17 [+0.98, +1.36] n=128  ahead | +1.14 [+0.81, +1.47] n=128  ahead | +0.04 [-0.25, +0.31] n=128  level | +0.93 [+0.56, +1.29] n=128  ahead | -0.08 [-0.41, +0.23] n=128  level |
| planted_patch | resnet50 | shift_assign | +4.68 [+3.54, +5.92] n=128  ahead | +0.27 [-0.11, +0.72] n=128  level | +0.20 [-0.72, +1.12] n=128  level | -1.08 [-1.83, -0.36] n=128  behind | -0.03 [-0.06, -0.00] n=128  behind | -0.03 [-0.07, +0.00] n=128  level |

Planted-patch mass of the method row. The interval is SPC against 0.

- resnet50, seeds 0,1, shift_assign: +0.36 [+0.34, +0.38] n=128  ahead

## 10. Method means, confirmatory seeds, area 5 percent

Means at area 0.05. Each entry is the mean over the pooled images of the finished seeds.

| Dataset | Backbone | Method | TC | ΔD | RN | PUR_R | PUR_S | RoleSep | SPC |
|---|---|---|---|---|---|---|---|---|---|
| waterbirds | resnet50 | shift_assign | 2.82 | 1.00 | 2.73 | 0.88 | 0.70 | n/a | 5.06 |
| waterbirds | resnet50 | cdea_shift | 2.92 | 1.02 | 2.84 | 0.97 | 0.68 | n/a | 5.18 |
| waterbirds | resnet50 | gap_attribution | 1.81 | 1.07 | 2.71 | 0.73 | 0.76 | n/a | 5.25 |
| waterbirds | resnet50 | attribution_difference | 0.97 | 0.04 | 1.78 | 0.09 | -0.84 | n/a | 2.49 |
| waterbirds | resnet50 | spray | 0.47 | -0.14 | 0.07 | -1.09 | -0.43 | n/a | 0.70 |
| waterbirds | resnet50 | extremal_shift | 0.65 | -0.25 | 0.14 | -0.59 | -0.60 | n/a | -0.06 |
| waterbirds | resnet50 | random_floor | 0.91 | 0.10 | -0.01 | -0.74 | -0.19 | n/a | -0.02 |
| waterbirds | vit_b_16 | shift_assign | 2.49 | 0.97 | 1.72 | 0.41 | 0.88 | n/a | 3.89 |
| waterbirds | vit_b_16 | cdea_shift | 2.68 | 0.99 | 1.80 | 0.57 | 0.89 | n/a | 3.95 |
| waterbirds | vit_b_16 | gap_attribution | 1.79 | 0.96 | 1.39 | 0.02 | 0.82 | n/a | 3.41 |
| waterbirds | vit_b_16 | attribution_difference | 0.45 | -0.15 | 0.54 | -1.04 | -0.79 | n/a | 0.59 |
| waterbirds | vit_b_16 | spray | 0.38 | -0.07 | 0.05 | -0.25 | -0.21 | n/a | -0.01 |
| waterbirds | vit_b_16 | extremal_shift | 0.42 | 0.13 | 0.27 | -0.64 | -0.08 | n/a | 0.15 |
| waterbirds | vit_b_16 | random_floor | 0.49 | -0.08 | 0.05 | -0.36 | -0.22 | n/a | 0.13 |
| imagenet9 | resnet50 | shift_assign | 2.80 | 1.24 | 2.54 | 0.87 | 0.62 | n/a | 4.43 |
| imagenet9 | resnet50 | cdea_shift | 2.91 | 1.13 | 2.65 | 0.97 | 0.53 | n/a | 4.44 |
| imagenet9 | resnet50 | gap_attribution | 1.46 | 1.07 | 1.84 | -0.08 | 0.35 | n/a | 3.54 |
| imagenet9 | resnet50 | attribution_difference | 0.88 | 0.78 | 1.47 | -0.34 | 0.20 | n/a | 3.18 |
| imagenet9 | resnet50 | spray | 0.01 | -0.11 | 0.21 | -1.27 | -0.58 | n/a | -0.08 |
| imagenet9 | resnet50 | extremal_shift | 0.27 | -0.24 | 1.21 | -0.78 | -0.76 | n/a | 1.35 |
| imagenet9 | resnet50 | random_floor | 0.43 | -0.00 | -0.00 | -0.92 | -0.42 | n/a | -0.09 |
| imagenet9 | vit_b_16 | shift_assign | 1.79 | 0.89 | 1.97 | -0.82 | 0.65 | n/a | 5.49 |
| imagenet9 | vit_b_16 | cdea_shift | 2.12 | 0.92 | 2.13 | -0.63 | 0.69 | n/a | 5.55 |
| imagenet9 | vit_b_16 | gap_attribution | 1.06 | 0.87 | 1.32 | -1.37 | 0.57 | n/a | 5.05 |
| imagenet9 | vit_b_16 | attribution_difference | 0.43 | -0.75 | 0.56 | -2.26 | -1.76 | n/a | 0.47 |
| imagenet9 | vit_b_16 | spray | 0.07 | -0.00 | 0.29 | -0.15 | -0.36 | n/a | 0.09 |
| imagenet9 | vit_b_16 | extremal_shift | 0.22 | -0.03 | 0.73 | -1.45 | -0.32 | n/a | 2.05 |
| imagenet9 | vit_b_16 | random_floor | 0.16 | 0.02 | 0.10 | -0.51 | -0.27 | n/a | 0.15 |
| stanford_dogs | resnet50 | shift_assign | 0.50 | 0.19 | 3.71 | 3.25 | -0.05 | n/a | 4.24 |
| stanford_dogs | resnet50 | cdea_shift | 0.50 | 0.18 | 3.84 | 3.38 | -0.08 | n/a | 4.32 |
| stanford_dogs | resnet50 | gap_attribution | 0.21 | 0.14 | 3.18 | 2.70 | -0.18 | n/a | 3.56 |
| stanford_dogs | resnet50 | attribution_difference | 0.06 | 0.02 | 2.67 | 2.21 | -1.33 | n/a | 1.87 |
| stanford_dogs | resnet50 | spray | 0.01 | -0.04 | 0.13 | -0.15 | -0.57 | n/a | -0.07 |
| stanford_dogs | resnet50 | extremal_shift | 0.01 | -0.02 | 2.10 | 1.63 | -0.73 | n/a | 1.94 |
| stanford_dogs | resnet50 | random_floor | 0.06 | -0.01 | -0.04 | -0.31 | -0.34 | n/a | -0.02 |
| stanford_dogs | vit_b_16 | shift_assign | 0.52 | 0.23 | 2.99 | 2.30 | 0.09 | n/a | 3.52 |
| stanford_dogs | vit_b_16 | cdea_shift | 0.50 | 0.21 | 3.18 | 2.49 | 0.06 | n/a | 3.69 |
| stanford_dogs | vit_b_16 | gap_attribution | 0.47 | 0.37 | 2.27 | 1.67 | 0.24 | n/a | 3.25 |
| stanford_dogs | vit_b_16 | attribution_difference | 0.11 | 0.01 | 1.80 | 1.17 | -0.93 | n/a | 1.14 |
| stanford_dogs | vit_b_16 | spray | 0.04 | -0.03 | 0.08 | -0.10 | -0.21 | n/a | 0.00 |
| stanford_dogs | vit_b_16 | extremal_shift | 0.02 | -0.03 | 1.01 | 0.49 | -0.40 | n/a | 0.86 |
| stanford_dogs | vit_b_16 | random_floor | 0.03 | -0.01 | -0.03 | -0.30 | -0.20 | n/a | -0.01 |
| planted_patch | resnet50 | shift_assign | 21.97 | 21.85 | 0.54 | -0.11 | 21.84 | 0.39 | 34.56 |
| planted_patch | resnet50 | cdea_shift | 22.04 | 21.92 | 0.54 | -0.13 | 21.92 | 0.39 | 34.64 |
| planted_patch | resnet50 | gap_attribution | 21.57 | 22.21 | 0.54 | -0.12 | 22.20 | 0.40 | 34.87 |
| planted_patch | resnet50 | attribution_difference | 17.93 | 21.07 | 0.51 | -0.10 | 21.06 | 0.38 | 33.39 |
| planted_patch | resnet50 | spray | 0.59 | -0.14 | -0.35 | -1.70 | -0.50 | 0.01 | -1.24 |
| planted_patch | resnet50 | extremal_shift | 6.11 | 6.75 | -0.65 | -2.73 | 6.57 | 0.10 | 8.90 |
| planted_patch | resnet50 | random_floor | 1.12 | -0.08 | 0.01 | -0.91 | -0.43 | 0.00 | -0.04 |
| planted_patch | vit_b_16 | shift_assign | 15.42 | 7.24 | 0.03 | -0.07 | 7.23 | 0.07 | 10.64 |
| planted_patch | vit_b_16 | cdea_shift | 17.47 | 12.04 | 0.03 | -0.07 | 12.03 | 0.15 | 16.76 |
| planted_patch | vit_b_16 | gap_attribution | 12.63 | 10.64 | -0.04 | -0.25 | 10.63 | 0.26 | 14.32 |
| planted_patch | vit_b_16 | attribution_difference | 13.69 | 6.77 | -0.42 | -1.57 | 6.75 | -0.03 | 7.92 |
| planted_patch | vit_b_16 | spray | 0.60 | 0.00 | 0.02 | -0.03 | -0.04 | -0.00 | 0.01 |
| planted_patch | vit_b_16 | extremal_shift | 10.94 | 3.51 | -0.30 | -1.02 | 3.50 | 0.26 | 4.65 |
| planted_patch | vit_b_16 | random_floor | 0.77 | -0.01 | -0.01 | -0.07 | -0.04 | -0.00 | -0.03 |
| colored_mnist | resnet50 | shift_assign | 1.60 | 0.01 | 2.05 | 1.00 | -0.75 | n/a | 2.17 |
| colored_mnist | resnet50 | cdea_shift | 1.65 | 0.00 | 2.11 | 1.04 | -0.71 | n/a | 2.27 |
| colored_mnist | resnet50 | gap_attribution | 1.48 | 0.07 | 1.69 | 0.73 | -0.74 | n/a | 1.77 |
| colored_mnist | resnet50 | attribution_difference | 0.83 | -0.17 | 0.84 | 0.02 | -0.85 | n/a | 0.74 |
| colored_mnist | resnet50 | spray | 0.40 | 0.05 | -0.04 | -0.16 | -0.02 | n/a | -0.01 |
| colored_mnist | resnet50 | extremal_shift | 0.29 | -0.19 | 0.64 | -0.04 | -0.49 | n/a | 0.61 |
| colored_mnist | resnet50 | random_floor | 0.19 | 0.02 | 0.00 | -0.15 | -0.07 | n/a | 0.04 |
| colored_mnist | vit_b_16 | shift_assign | 0.99 | 0.16 | 0.64 | -0.14 | -0.04 | n/a | 1.64 |
| colored_mnist | vit_b_16 | cdea_shift | 1.06 | 0.11 | 0.76 | -0.13 | -0.10 | n/a | 1.80 |
| colored_mnist | vit_b_16 | gap_attribution | 1.06 | 0.04 | 1.04 | -0.07 | -0.19 | n/a | 2.15 |
| colored_mnist | vit_b_16 | attribution_difference | 0.42 | -0.52 | 0.53 | -0.53 | -1.12 | n/a | 0.34 |
| colored_mnist | vit_b_16 | spray | 0.07 | 0.01 | 0.04 | 0.01 | -0.03 | n/a | 0.02 |
| colored_mnist | vit_b_16 | extremal_shift | 0.12 | -0.40 | 0.53 | -0.76 | -0.60 | n/a | 1.15 |
| colored_mnist | vit_b_16 | random_floor | 0.04 | -0.01 | -0.00 | -0.06 | -0.05 | n/a | -0.02 |

## 11. Method means, seed 0, area 5 percent

Means at area 0.05. Each entry is the mean over the pooled images of the finished seeds.

| Dataset | Backbone | Method | TC | ΔD | RN | PUR_R | PUR_S | RoleSep | SPC |
|---|---|---|---|---|---|---|---|---|---|
| waterbirds | resnet50 | shift_assign | 2.86 | 1.06 | 2.98 | 0.73 | 0.72 | n/a | 5.80 |
| waterbirds | resnet50 | cdea_shift | 2.90 | 1.02 | 3.16 | 0.80 | 0.61 | n/a | 5.90 |
| waterbirds | resnet50 | gap_attribution | 1.82 | 1.32 | 2.60 | 0.28 | 1.01 | n/a | 6.09 |
| waterbirds | resnet50 | attribution_difference | 0.71 | 0.14 | 1.71 | -0.75 | -0.68 | n/a | 3.48 |
| waterbirds | resnet50 | spray | 0.04 | -0.77 | -0.12 | -1.91 | -1.00 | n/a | 0.94 |
| waterbirds | resnet50 | extremal_shift | 0.51 | -0.19 | 0.09 | -0.73 | -0.59 | n/a | -0.06 |
| waterbirds | resnet50 | random_floor | 0.80 | 0.13 | -0.11 | -0.97 | -0.21 | n/a | -0.17 |
| waterbirds | vit_b_16 | shift_assign | 3.29 | 1.28 | 1.90 | 0.24 | 1.04 | n/a | 4.37 |
| waterbirds | vit_b_16 | cdea_shift | 3.45 | 1.20 | 1.98 | 0.23 | 0.95 | n/a | 4.56 |
| waterbirds | vit_b_16 | gap_attribution | 2.66 | 1.71 | 1.74 | -0.39 | 1.52 | n/a | 5.60 |
| waterbirds | vit_b_16 | attribution_difference | 0.62 | -1.28 | 0.67 | -1.49 | -1.93 | n/a | 0.31 |
| waterbirds | vit_b_16 | spray | 0.68 | -0.01 | 0.04 | -0.43 | -0.14 | n/a | 0.11 |
| waterbirds | vit_b_16 | extremal_shift | 0.75 | -0.12 | -0.01 | -1.70 | -0.47 | n/a | -0.40 |
| waterbirds | vit_b_16 | random_floor | 1.28 | 0.12 | -0.05 | -0.67 | -0.01 | n/a | 0.13 |
| imagenet9 | resnet50 | shift_assign | 2.51 | 1.17 | 2.85 | 1.18 | 0.62 | n/a | 5.06 |
| imagenet9 | resnet50 | cdea_shift | 2.52 | 1.20 | 2.95 | 1.23 | 0.67 | n/a | 5.11 |
| imagenet9 | resnet50 | gap_attribution | 1.21 | 1.09 | 2.45 | 0.41 | 0.49 | n/a | 4.52 |
| imagenet9 | resnet50 | attribution_difference | 0.71 | 0.56 | 1.79 | -0.35 | -0.05 | n/a | 3.29 |
| imagenet9 | resnet50 | spray | 0.08 | 0.05 | 0.20 | -1.09 | -0.53 | n/a | 0.16 |
| imagenet9 | resnet50 | extremal_shift | 0.25 | -0.24 | 0.96 | -0.86 | -0.76 | n/a | 0.95 |
| imagenet9 | resnet50 | random_floor | 0.25 | -0.01 | 0.02 | -0.98 | -0.37 | n/a | 0.23 |
| imagenet9 | vit_b_16 | shift_assign | 2.08 | 1.20 | 1.36 | -1.24 | 0.99 | n/a | 4.84 |
| imagenet9 | vit_b_16 | cdea_shift | 2.38 | 1.08 | 1.62 | -0.73 | 0.74 | n/a | 4.73 |
| imagenet9 | vit_b_16 | gap_attribution | 1.39 | 1.22 | 0.70 | -1.24 | 1.08 | n/a | 4.19 |
| imagenet9 | vit_b_16 | attribution_difference | 0.77 | -0.26 | 0.12 | -1.90 | -0.89 | n/a | 0.13 |
| imagenet9 | vit_b_16 | spray | 0.09 | -0.14 | 0.35 | -0.14 | -0.41 | n/a | 0.19 |
| imagenet9 | vit_b_16 | extremal_shift | 0.06 | -0.06 | 0.40 | -1.19 | -0.27 | n/a | 0.89 |
| imagenet9 | vit_b_16 | random_floor | 0.28 | -0.28 | 0.14 | -0.42 | -0.56 | n/a | -0.03 |
| stanford_dogs | vit_b_16 | shift_assign | 0.50 | 0.24 | 2.66 | 1.97 | 0.18 | n/a | 3.29 |
| stanford_dogs | vit_b_16 | cdea_shift | 0.48 | 0.27 | 2.76 | 2.00 | 0.22 | n/a | 3.38 |
| stanford_dogs | vit_b_16 | gap_attribution | 0.47 | 0.33 | 2.24 | 1.46 | 0.31 | n/a | 3.42 |
| stanford_dogs | vit_b_16 | attribution_difference | 0.16 | -0.02 | 1.93 | 1.08 | -0.65 | n/a | 1.74 |
| stanford_dogs | vit_b_16 | spray | 0.04 | 0.02 | 0.15 | -0.05 | -0.16 | n/a | 0.16 |
| stanford_dogs | vit_b_16 | extremal_shift | 0.03 | -0.12 | 0.83 | 0.25 | -0.46 | n/a | 0.79 |
| stanford_dogs | vit_b_16 | random_floor | 0.05 | -0.01 | 0.05 | -0.14 | -0.24 | n/a | -0.06 |
| planted_patch | resnet50 | shift_assign | 27.02 | 24.08 | 0.30 | -0.22 | 24.07 | 0.34 | 36.48 |
| planted_patch | resnet50 | cdea_shift | 27.45 | 25.18 | 0.31 | -0.34 | 25.18 | 0.38 | 37.33 |
| planted_patch | resnet50 | gap_attribution | 26.68 | 26.14 | 0.37 | -0.09 | 26.13 | 0.40 | 38.28 |
| planted_patch | resnet50 | attribution_difference | 22.99 | 25.01 | 0.32 | -0.08 | 25.00 | 0.40 | 36.80 |
| planted_patch | resnet50 | spray | -0.01 | -0.08 | 0.05 | -0.48 | -0.35 | 0.01 | -0.07 |
| planted_patch | resnet50 | extremal_shift | 8.99 | 7.68 | -0.63 | -2.47 | 7.59 | 0.12 | 10.06 |
| planted_patch | resnet50 | random_floor | 0.94 | -0.08 | 0.18 | -0.33 | -0.33 | -0.00 | 0.15 |
| planted_patch | vit_b_16 | shift_assign | 16.82 | 7.50 | 0.02 | -0.02 | 7.49 | 0.06 | 10.53 |
| planted_patch | vit_b_16 | cdea_shift | 17.65 | 13.50 | 0.02 | -0.01 | 13.50 | 0.17 | 18.77 |
| planted_patch | vit_b_16 | gap_attribution | 10.11 | 8.05 | -0.00 | -0.07 | 8.05 | 0.24 | 11.95 |
| planted_patch | vit_b_16 | attribution_difference | 14.83 | 8.41 | -0.25 | -0.84 | 8.40 | 0.03 | 11.38 |
| planted_patch | vit_b_16 | spray | 0.19 | -0.01 | 0.02 | 0.01 | -0.03 | 0.00 | -0.00 |
| planted_patch | vit_b_16 | extremal_shift | 11.60 | 4.54 | -0.15 | -0.61 | 4.54 | 0.26 | 5.78 |
| planted_patch | vit_b_16 | random_floor | 0.85 | -0.01 | 0.01 | -0.00 | -0.02 | 0.00 | 0.01 |
| colored_mnist | resnet50 | shift_assign | 1.73 | 0.09 | 2.56 | 1.53 | -0.66 | n/a | 2.68 |
| colored_mnist | resnet50 | cdea_shift | 1.74 | 0.11 | 2.71 | 1.62 | -0.62 | n/a | 2.96 |
| colored_mnist | resnet50 | gap_attribution | 1.68 | 0.01 | 2.10 | 0.82 | -0.86 | n/a | 2.33 |
| colored_mnist | resnet50 | attribution_difference | 1.02 | -0.11 | 0.74 | 0.06 | -0.86 | n/a | 0.42 |
| colored_mnist | resnet50 | spray | 0.19 | 0.04 | -0.11 | -0.23 | -0.01 | n/a | -0.08 |
| colored_mnist | resnet50 | extremal_shift | 0.30 | -0.20 | 1.23 | 0.31 | -0.60 | n/a | 1.28 |
| colored_mnist | resnet50 | random_floor | 0.24 | -0.00 | -0.03 | -0.17 | -0.10 | n/a | -0.04 |
| colored_mnist | vit_b_16 | shift_assign | 1.02 | 0.40 | 0.43 | -0.15 | 0.31 | n/a | 1.66 |
| colored_mnist | vit_b_16 | cdea_shift | 1.05 | 0.26 | 0.47 | -0.11 | 0.18 | n/a | 1.58 |
| colored_mnist | vit_b_16 | gap_attribution | 0.97 | 0.14 | 0.59 | -0.41 | -0.04 | n/a | 1.72 |
| colored_mnist | vit_b_16 | attribution_difference | 0.24 | -0.55 | 0.19 | -0.59 | -0.83 | n/a | -0.39 |
| colored_mnist | vit_b_16 | spray | 0.01 | 0.01 | 0.03 | 0.01 | -0.02 | n/a | 0.02 |
| colored_mnist | vit_b_16 | extremal_shift | -0.01 | -0.26 | 0.07 | -0.88 | -0.39 | n/a | 0.33 |
| colored_mnist | vit_b_16 | random_floor | -0.10 | -0.02 | -0.01 | -0.07 | -0.05 | n/a | -0.06 |

## 12. Other areas, confirmatory seeds

Areas 10 and 25 percent are reported. They are not a repair of the 5 percent comparison. A search-ahead label at 25 percent does not change the 5 percent method row.

### Area 10 percent

| Dataset | Backbone | Seeds | Framing | Method row | Search − assign, TC | Search − assign, ΔD | Method-row TC − attribution difference | Method-row ΔD − gap attribution |
|---|---|---|---|---|---|---|---|---|
| waterbirds | resnet50 | 1,2,3 | mixed | shift_assign | +0.31 [+0.24, +0.37] n=600  ahead | -0.13 [-0.20, -0.06] n=600  behind | +1.96 [+1.80, +2.12] n=600  ahead | -0.08 [-0.23, +0.06] n=600  level |
| waterbirds | vit_b_16 | 1,2,3 | mixed | shift_assign | +0.28 [+0.19, +0.39] n=192  ahead | -0.05 [-0.16, +0.06] n=192  level | +1.98 [+1.60, +2.35] n=192  ahead | +0.04 [-0.23, +0.30] n=192  level |
| imagenet9 | resnet50 | 1,2,3 | mixed | shift_assign | +0.41 [+0.31, +0.52] n=600  ahead | -0.03 [-0.14, +0.09] n=600  level | +1.37 [+1.15, +1.59] n=600  ahead | +0.05 [-0.16, +0.29] n=600  level |
| imagenet9 | vit_b_16 | 1,2,3 | mixed | shift_assign | +0.51 [+0.30, +0.73] n=192  ahead | +0.02 [-0.20, +0.24] n=192  level | +1.24 [+0.81, +1.70] n=192  ahead | +0.05 [-0.39, +0.47] n=192  level |
| stanford_dogs | resnet50 | 1,2,3 | mixed | shift_assign | +0.06 [+0.04, +0.08] n=600  ahead | -0.01 [-0.04, +0.01] n=600  level | +0.37 [+0.32, +0.41] n=600  ahead | +0.07 [+0.02, +0.12] n=600  ahead |
| stanford_dogs | vit_b_16 | 1,2,3 | assignment | shift_assign | +0.04 [-0.01, +0.09] n=192  level | -0.02 [-0.06, +0.01] n=192  level | +0.32 [+0.21, +0.42] n=192  ahead | -0.16 [-0.25, -0.06] n=192  behind |
| planted_patch | resnet50 | 1,2,3 | mixed | shift_assign | +0.08 [+0.04, +0.12] n=600  ahead | -0.02 [-0.10, +0.06] n=600  level | +0.61 [+0.45, +0.79] n=600  ahead | +0.80 [+0.67, +0.94] n=600  ahead |
| planted_patch | vit_b_16 | 1,2,3 | search ahead | cdea_shift | +2.13 [+1.54, +2.74] n=192  ahead | +5.64 [+4.57, +6.66] n=192  ahead | +0.66 [+0.22, +1.14] n=192  ahead | +4.49 [+3.43, +5.49] n=192  ahead |
| colored_mnist | resnet50 | 1,2,3 | mixed | shift_assign | +0.08 [+0.03, +0.13] n=600  ahead | -0.05 [-0.13, +0.02] n=600  level | +0.64 [+0.54, +0.74] n=600  ahead | -0.21 [-0.34, -0.09] n=600  behind |
| colored_mnist | vit_b_16 | 1,2,3 | mixed | shift_assign | +0.22 [+0.14, +0.31] n=192  ahead | -0.11 [-0.24, +0.02] n=192  level | +0.48 [+0.31, +0.67] n=192  ahead | +0.51 [+0.20, +0.85] n=192  ahead |

### Area 25 percent

| Dataset | Backbone | Seeds | Framing | Method row | Search − assign, TC | Search − assign, ΔD | Method-row TC − attribution difference | Method-row ΔD − gap attribution |
|---|---|---|---|---|---|---|---|---|
| waterbirds | resnet50 | 1,2,3 | mixed | shift_assign | +0.53 [+0.44, +0.62] n=600  ahead | -0.12 [-0.22, -0.02] n=600  behind | +1.17 [+0.99, +1.35] n=600  ahead | -0.09 [-0.24, +0.07] n=600  level |
| waterbirds | vit_b_16 | 1,2,3 | mixed | shift_assign | +0.40 [+0.27, +0.55] n=192  ahead | -0.03 [-0.20, +0.14] n=192  level | +1.13 [+0.74, +1.54] n=192  ahead | -0.02 [-0.30, +0.27] n=192  level |
| imagenet9 | resnet50 | 1,2,3 | search ahead | cdea_shift | +0.79 [+0.65, +0.93] n=600  ahead | +0.15 [+0.01, +0.28] n=600  ahead | +1.17 [+0.98, +1.36] n=600  ahead | +0.45 [+0.19, +0.69] n=600  ahead |
| imagenet9 | vit_b_16 | 1,2,3 | search ahead | cdea_shift | +0.77 [+0.52, +1.03] n=192  ahead | +0.42 [+0.13, +0.72] n=192  ahead | +1.26 [+0.85, +1.70] n=192  ahead | +0.57 [-0.02, +1.15] n=192  level |
| stanford_dogs | resnet50 | 1,2,3 | mixed | shift_assign | +0.09 [+0.07, +0.12] n=600  ahead | -0.02 [-0.05, +0.02] n=600  level | +0.23 [+0.18, +0.28] n=600  ahead | +0.10 [+0.04, +0.16] n=600  ahead |
| stanford_dogs | vit_b_16 | 1,2,3 | mixed | shift_assign | +0.11 [+0.05, +0.19] n=192  ahead | -0.04 [-0.11, +0.02] n=192  level | -0.05 [-0.18, +0.06] n=192  level | -0.23 [-0.37, -0.09] n=192  behind |
| planted_patch | resnet50 | 1,2,3 | mixed | shift_assign | +0.12 [+0.06, +0.18] n=600  ahead | +0.05 [-0.05, +0.13] n=600  level | -0.04 [-0.13, +0.07] n=600  level | +0.04 [-0.09, +0.17] n=600  level |
| planted_patch | vit_b_16 | 1,2,3 | search ahead | cdea_shift | +2.14 [+1.55, +2.75] n=192  ahead | +5.86 [+4.75, +6.93] n=192  ahead | -0.20 [-0.49, +0.09] n=192  level | +3.92 [+2.87, +4.97] n=192  ahead |
| colored_mnist | resnet50 | 1,2,3 | assignment | shift_assign | +0.05 [-0.02, +0.14] n=600  level | -0.02 [-0.15, +0.11] n=600  level | -0.17 [-0.27, -0.08] n=600  behind | -1.23 [-1.44, -1.01] n=600  behind |
| colored_mnist | vit_b_16 | 1,2,3 | mixed | shift_assign | +0.30 [+0.23, +0.38] n=192  ahead | -0.67 [-1.00, -0.36] n=192  behind | -0.63 [-0.84, -0.47] n=192  behind | +1.40 [+0.90, +1.89] n=192  ahead |

## 13. Ablations

Confirmatory seeds that have finished, then seed 0.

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

## 14. Search diagnostics

`same_as_init` is the share of images whose final top cells equal the step-0 plan's top cells. That is D9. It is not the same bit as the keep-assignment test, which compares payoffs. `overshoot_share` is the share of the transplant payoff that comes from crossing past the other environment's score. That is D3. Both are defined for `cdea_shift` only.

Confirmatory seeds:

| Dataset | Backbone | Seeds | Mean same_as_init | Mean overshoot |
|---|---|---|---|---|
| waterbirds | resnet50 | 1,2,3 | 0.57 | 0.05 |
| waterbirds | vit_b_16 | 1,2,3 | 0.75 | 0.21 |
| imagenet9 | resnet50 | 1,2,3 | 0.61 | 0.38 |
| imagenet9 | vit_b_16 | 1,2,3 | 0.64 | 0.54 |
| stanford_dogs | resnet50 | 1,2,3 | 0.57 | 0.63 |
| stanford_dogs | vit_b_16 | 1,2,3 | 0.75 | 0.26 |
| planted_patch | resnet50 | 1,2,3 | 0.66 | 0.01 |
| planted_patch | vit_b_16 | 1,2,3 | 0.45 | 0.05 |
| colored_mnist | resnet50 | 1,2,3 | 0.48 | 0.03 |
| colored_mnist | vit_b_16 | 1,2,3 | 0.60 | 0.09 |

Seed 0:

| Dataset | Backbone | Seeds | Mean same_as_init | Mean overshoot |
|---|---|---|---|---|
| waterbirds | resnet50 | 0 | 0.58 | 0.07 |
| waterbirds | vit_b_16 | 0 | 0.66 | 0.08 |
| imagenet9 | resnet50 | 0 | 0.58 | 0.31 |
| imagenet9 | vit_b_16 | 0 | 0.69 | 0.31 |
| stanford_dogs | vit_b_16 | 0 | 0.77 | 0.34 |
| planted_patch | resnet50 | 0 | 0.56 | 0.03 |
| planted_patch | vit_b_16 | 0 | 0.48 | 0.00 |
| colored_mnist | resnet50 | 0 | 0.43 | 0.05 |
| colored_mnist | vit_b_16 | 0 | 0.69 | 0.06 |

## 15. Construction masses, confirmatory seeds

Construction masses of the method row at area 5%. A transplant that copies the background can put shortcut mass on the background; the plan says the text states that.

| Dataset | Backbone | Seeds | Method row | Shortcut mass on background | Robust mass on foreground | Random-mask background mass |
|---|---|---|---|---|---|---|
| waterbirds | resnet50 | 1,2,3 | shift_assign | 0.93 | 0.56 | 0.87 |
| waterbirds | vit_b_16 | 1,2,3 | shift_assign | 0.90 | 0.47 | 0.87 |
| stanford_dogs | resnet50 | 1,2,3 | shift_assign | 0.68 | 0.91 | 0.45 |
| stanford_dogs | vit_b_16 | 1,2,3 | shift_assign | 0.72 | 0.86 | 0.42 |
| planted_patch | resnet50 | 1,2,3 | shift_assign | 0.40 | 0.99 | 0.04 |
| planted_patch | vit_b_16 | 1,2,3 | cdea_shift | 0.62 | 0.97 | 0.04 |

## 16. Runtime and failed rows, confirmatory seeds

Mean seconds per image at area 5%, pooled over the finished seeds. The cell records one time per method row.

| Dataset | Backbone | Method | Seconds per image | Failed share | Constant share |
|---|---|---|---|---|---|
| waterbirds | resnet50 | shift_assign | 1.56 | 0.00 | 0.00 |
| waterbirds | resnet50 | cdea_shift | 4.28 | 0.00 | 0.00 |
| waterbirds | resnet50 | gap_attribution | 4.45 | 0.00 | 0.00 |
| waterbirds | resnet50 | attribution_difference | 4.20 | 0.00 | 0.02 |
| waterbirds | resnet50 | spray | 0.30 | 0.00 | 0.00 |
| waterbirds | resnet50 | extremal_shift | 46.04 | 0.00 | 0.00 |
| waterbirds | resnet50 | random_floor | 0.32 | 0.00 | 0.00 |
| waterbirds | vit_b_16 | shift_assign | 2.47 | 0.00 | 0.00 |
| waterbirds | vit_b_16 | cdea_shift | 7.72 | 0.00 | 0.00 |
| waterbirds | vit_b_16 | gap_attribution | 2.82 | 0.00 | 0.00 |
| waterbirds | vit_b_16 | attribution_difference | 2.77 | 0.00 | 0.00 |
| waterbirds | vit_b_16 | spray | 0.34 | 0.00 | 0.00 |
| waterbirds | vit_b_16 | extremal_shift | 64.50 | 0.00 | 0.00 |
| waterbirds | vit_b_16 | random_floor | 0.34 | 0.00 | 0.00 |
| imagenet9 | resnet50 | shift_assign | 2.38 | 0.00 | 0.00 |
| imagenet9 | resnet50 | cdea_shift | 6.06 | 0.00 | 0.00 |
| imagenet9 | resnet50 | gap_attribution | 6.71 | 0.00 | 0.00 |
| imagenet9 | resnet50 | attribution_difference | 6.26 | 0.00 | 0.03 |
| imagenet9 | resnet50 | spray | 0.43 | 0.00 | 0.00 |
| imagenet9 | resnet50 | extremal_shift | 72.24 | 0.00 | 0.00 |
| imagenet9 | resnet50 | random_floor | 0.43 | 0.00 | 0.00 |
| imagenet9 | vit_b_16 | shift_assign | 3.96 | 0.00 | 0.00 |
| imagenet9 | vit_b_16 | cdea_shift | 11.02 | 0.00 | 0.00 |
| imagenet9 | vit_b_16 | gap_attribution | 4.18 | 0.00 | 0.00 |
| imagenet9 | vit_b_16 | attribution_difference | 3.96 | 0.00 | 0.00 |
| imagenet9 | vit_b_16 | spray | 0.49 | 0.00 | 0.00 |
| imagenet9 | vit_b_16 | extremal_shift | 96.91 | 0.00 | 0.00 |
| imagenet9 | vit_b_16 | random_floor | 0.49 | 0.00 | 0.00 |
| stanford_dogs | resnet50 | shift_assign | 3.27 | 0.00 | 0.00 |
| stanford_dogs | resnet50 | cdea_shift | 7.89 | 0.00 | 0.00 |
| stanford_dogs | resnet50 | gap_attribution | 9.41 | 0.00 | 0.00 |
| stanford_dogs | resnet50 | attribution_difference | 8.39 | 0.00 | 0.03 |
| stanford_dogs | resnet50 | spray | 0.57 | 0.00 | 0.00 |
| stanford_dogs | resnet50 | extremal_shift | 97.34 | 0.00 | 0.00 |
| stanford_dogs | resnet50 | random_floor | 0.63 | 0.00 | 0.00 |
| stanford_dogs | vit_b_16 | shift_assign | 5.57 | 0.00 | 0.00 |
| stanford_dogs | vit_b_16 | cdea_shift | 15.02 | 0.00 | 0.00 |
| stanford_dogs | vit_b_16 | gap_attribution | 5.83 | 0.00 | 0.00 |
| stanford_dogs | vit_b_16 | attribution_difference | 5.39 | 0.00 | 0.00 |
| stanford_dogs | vit_b_16 | spray | 0.67 | 0.00 | 0.00 |
| stanford_dogs | vit_b_16 | extremal_shift | 132.03 | 0.00 | 0.00 |
| stanford_dogs | vit_b_16 | random_floor | 0.66 | 0.00 | 0.00 |
| planted_patch | resnet50 | shift_assign | 2.38 | 0.00 | 0.00 |
| planted_patch | resnet50 | cdea_shift | 6.92 | 0.00 | 0.00 |
| planted_patch | resnet50 | gap_attribution | 6.78 | 0.00 | 0.00 |
| planted_patch | resnet50 | attribution_difference | 6.38 | 0.00 | 0.07 |
| planted_patch | resnet50 | spray | 0.47 | 0.00 | 0.00 |
| planted_patch | resnet50 | extremal_shift | 72.71 | 0.00 | 0.00 |
| planted_patch | resnet50 | random_floor | 0.49 | 0.00 | 0.00 |
| planted_patch | vit_b_16 | shift_assign | 3.88 | 0.00 | 0.00 |
| planted_patch | vit_b_16 | cdea_shift | 11.51 | 0.00 | 0.00 |
| planted_patch | vit_b_16 | gap_attribution | 4.08 | 0.00 | 0.00 |
| planted_patch | vit_b_16 | attribution_difference | 3.84 | 0.00 | 0.00 |
| planted_patch | vit_b_16 | spray | 0.48 | 0.00 | 0.00 |
| planted_patch | vit_b_16 | extremal_shift | 94.57 | 0.00 | 0.00 |
| planted_patch | vit_b_16 | random_floor | 0.52 | 0.00 | 0.00 |
| colored_mnist | resnet50 | shift_assign | 2.26 | 0.00 | 0.00 |
| colored_mnist | resnet50 | cdea_shift | 6.35 | 0.00 | 0.00 |
| colored_mnist | resnet50 | gap_attribution | 6.48 | 0.00 | 0.00 |
| colored_mnist | resnet50 | attribution_difference | 6.02 | 0.00 | 0.00 |
| colored_mnist | resnet50 | spray | 0.42 | 0.00 | 0.00 |
| colored_mnist | resnet50 | extremal_shift | 70.15 | 0.00 | 0.00 |
| colored_mnist | resnet50 | random_floor | 0.44 | 0.00 | 0.00 |
| colored_mnist | vit_b_16 | shift_assign | 3.92 | 0.00 | 0.00 |
| colored_mnist | vit_b_16 | cdea_shift | 11.74 | 0.00 | 0.00 |
| colored_mnist | vit_b_16 | gap_attribution | 3.92 | 0.00 | 0.01 |
| colored_mnist | vit_b_16 | attribution_difference | 3.69 | 0.00 | 0.01 |
| colored_mnist | vit_b_16 | spray | 0.48 | 0.00 | 0.00 |
| colored_mnist | vit_b_16 | extremal_shift | 99.01 | 0.00 | 0.00 |
| colored_mnist | vit_b_16 | random_floor | 0.48 | 0.00 | 0.00 |

## 17. Model accuracy on the scored val images

### Confirmatory seeds

Accuracy is the share of scored val images whose predicted class matches the label. It is a property of the checkpoint and the drawn images, not of the explanation.

| Dataset | Backbone | Seeds | Accuracy | n |
|---|---|---|---|---|
| waterbirds | resnet50 | 1,2,3 | 0.972 | 600 |
| waterbirds | vit_b_16 | 1,2,3 | 0.922 | 192 |
| imagenet9 | resnet50 | 1,2,3 | 0.943 | 600 |
| imagenet9 | vit_b_16 | 1,2,3 | 0.953 | 192 |
| stanford_dogs | resnet50 | 1,2,3 | 0.863 | 600 |
| stanford_dogs | vit_b_16 | 1,2,3 | 0.885 | 192 |
| planted_patch | resnet50 | 1,2,3 | 1.000 | 600 |
| planted_patch | vit_b_16 | 1,2,3 | 1.000 | 192 |
| colored_mnist | resnet50 | 1,2,3 | 1.000 | 600 |
| colored_mnist | vit_b_16 | 1,2,3 | 1.000 | 192 |

### Seed 0

Accuracy is the share of scored val images whose predicted class matches the label. It is a property of the checkpoint and the drawn images, not of the explanation.

| Dataset | Backbone | Seeds | Accuracy | n |
|---|---|---|---|---|
| waterbirds | resnet50 | 0 | 0.980 | 200 |
| waterbirds | vit_b_16 | 0 | 0.984 | 64 |
| imagenet9 | resnet50 | 0 | 0.930 | 200 |
| imagenet9 | vit_b_16 | 0 | 0.875 | 64 |
| stanford_dogs | vit_b_16 | 0 | 0.938 | 64 |
| planted_patch | resnet50 | 0 | 1.000 | 200 |
| planted_patch | vit_b_16 | 0 | 1.000 | 64 |
| colored_mnist | resnet50 | 0 | 1.000 | 200 |
| colored_mnist | vit_b_16 | 0 | 1.000 | 64 |

## 18. Degenerate checks D2 and D4

These checks are computed from the stored records. D1 and D5 are asserted inside Sinkhorn and are not stored per image.

### Confirmatory val cells

D2 and D4 are gates on `cdea_shift`. D2 passes when the mean soft-minus-hard payoff is at most 0.5 nats for both players. D4 passes when mean `ΔD` of `S` is above mean `ΔD` of the same mask rolled one cell. The assignment has no soft plan in the records, so D2 is not defined for `shift_assign`.

| Dataset | Backbone | Seed | Soft−hard R | Soft−hard S | D2 | ΔD − translated | D4 |
|---|---|---|---|---|---|---|---|
| waterbirds | resnet50 | 1 | -0.000 | +0.000 | pass | +0.845 | pass |
| waterbirds | resnet50 | 2 | +0.000 | +0.004 | pass | +0.515 | pass |
| waterbirds | resnet50 | 3 | +0.005 | -0.001 | pass | +1.084 | pass |
| waterbirds | vit_b_16 | 1 | +0.001 | +0.018 | pass | +1.809 | pass |
| waterbirds | vit_b_16 | 2 | -0.004 | -0.001 | pass | +0.512 | pass |
| waterbirds | vit_b_16 | 3 | +0.000 | -0.009 | pass | +0.200 | pass |
| imagenet9 | resnet50 | 1 | -0.001 | +0.013 | pass | +0.791 | pass |
| imagenet9 | resnet50 | 2 | -0.003 | -0.008 | pass | +0.869 | pass |
| imagenet9 | resnet50 | 3 | +0.002 | +0.004 | pass | +0.962 | pass |
| imagenet9 | vit_b_16 | 1 | -0.000 | -0.004 | pass | +0.574 | pass |
| imagenet9 | vit_b_16 | 2 | +0.000 | +0.002 | pass | +0.855 | pass |
| imagenet9 | vit_b_16 | 3 | -0.000 | +0.025 | pass | +0.795 | pass |
| stanford_dogs | resnet50 | 1 | +0.003 | +0.000 | pass | +0.137 | pass |
| stanford_dogs | resnet50 | 2 | -0.002 | -0.001 | pass | +0.111 | pass |
| stanford_dogs | resnet50 | 3 | -0.000 | +0.000 | pass | +0.102 | pass |
| stanford_dogs | vit_b_16 | 1 | -0.000 | +0.000 | pass | +0.056 | pass |
| stanford_dogs | vit_b_16 | 2 | +0.000 | -0.000 | pass | +0.122 | pass |
| stanford_dogs | vit_b_16 | 3 | +0.000 | +0.000 | pass | +0.175 | pass |
| planted_patch | resnet50 | 1 | +0.000 | -0.000 | pass | +12.545 | pass |
| planted_patch | resnet50 | 2 | -0.000 | -0.000 | pass | +20.425 | pass |
| planted_patch | resnet50 | 3 | -0.000 | +0.000 | pass | +15.319 | pass |
| planted_patch | vit_b_16 | 1 | +0.000 | +0.000 | pass | +11.749 | pass |
| planted_patch | vit_b_16 | 2 | +0.000 | +0.000 | pass | +11.459 | pass |
| planted_patch | vit_b_16 | 3 | +0.000 | +0.002 | pass | +7.370 | pass |
| colored_mnist | resnet50 | 1 | +0.003 | +0.002 | pass | +0.197 | pass |
| colored_mnist | resnet50 | 2 | +0.002 | -0.001 | pass | +0.302 | pass |
| colored_mnist | resnet50 | 3 | -0.001 | +0.001 | pass | +0.434 | pass |
| colored_mnist | vit_b_16 | 1 | +0.000 | -0.004 | pass | +0.194 | pass |
| colored_mnist | vit_b_16 | 2 | -0.001 | +0.000 | pass | +0.260 | pass |
| colored_mnist | vit_b_16 | 3 | +0.000 | +0.004 | pass | +0.073 | pass |

### Seed 0 val cells

D2 and D4 are gates on `cdea_shift`. D2 passes when the mean soft-minus-hard payoff is at most 0.5 nats for both players. D4 passes when mean `ΔD` of `S` is above mean `ΔD` of the same mask rolled one cell. The assignment has no soft plan in the records, so D2 is not defined for `shift_assign`.

| Dataset | Backbone | Seed | Soft−hard R | Soft−hard S | D2 | ΔD − translated | D4 |
|---|---|---|---|---|---|---|---|
| waterbirds | resnet50 | 0 | +0.002 | +0.006 | pass | +0.620 | pass |
| waterbirds | vit_b_16 | 0 | -0.000 | -0.004 | pass | +0.636 | pass |
| imagenet9 | resnet50 | 0 | +0.001 | -0.001 | pass | +0.830 | pass |
| imagenet9 | vit_b_16 | 0 | +0.001 | +0.002 | pass | +1.383 | pass |
| stanford_dogs | vit_b_16 | 0 | -0.000 | +0.000 | pass | +0.231 | pass |
| planted_patch | resnet50 | 0 | -0.000 | -0.000 | pass | +20.846 | pass |
| planted_patch | vit_b_16 | 0 | +0.000 | -0.000 | pass | +11.611 | pass |
| colored_mnist | resnet50 | 0 | +0.000 | +0.001 | pass | +0.429 | pass |
| colored_mnist | vit_b_16 | 0 | +0.000 | +0.001 | pass | +0.201 | pass |

### Gate cells

D2 and D4 are gates on `cdea_shift`. D2 passes when the mean soft-minus-hard payoff is at most 0.5 nats for both players. D4 passes when mean `ΔD` of `S` is above mean `ΔD` of the same mask rolled one cell. The assignment has no soft plan in the records, so D2 is not defined for `shift_assign`.

| Dataset | Backbone | Seed | Soft−hard R | Soft−hard S | D2 | ΔD − translated | D4 |
|---|---|---|---|---|---|---|---|
| waterbirds | resnet50 | 0 | +0.000 | -0.000 | pass | +0.559 | pass |
| waterbirds | resnet50 | 1 | +0.000 | +0.000 | pass | +0.705 | pass |
| planted_patch | resnet50 | 0 | -0.000 | -0.000 | pass | +19.999 | pass |
| planted_patch | resnet50 | 1 | +0.004 | -0.000 | pass | +12.124 | pass |

## 19. Random-floor sanity check, confirmatory seeds

Method row minus `random_floor` at area 5 percent, finished confirmatory seeds pooled. This is a sanity check. It is not a claim in the plan.

| Dataset | Backbone | Seeds | Method row | TC − random floor | ΔD − random floor |
|---|---|---|---|---|---|
| waterbirds | resnet50 | 1,2,3 | shift_assign | +1.90 [+1.78, +2.01] n=600  ahead | +0.90 [+0.77, +1.03] n=600  ahead |
| waterbirds | vit_b_16 | 1,2,3 | shift_assign | +2.00 [+1.67, +2.33] n=192  ahead | +1.05 [+0.81, +1.31] n=192  ahead |
| imagenet9 | resnet50 | 1,2,3 | shift_assign | +2.36 [+2.18, +2.56] n=600  ahead | +1.24 [+1.03, +1.47] n=600  ahead |
| imagenet9 | vit_b_16 | 1,2,3 | shift_assign | +1.63 [+1.19, +2.07] n=192  ahead | +0.87 [+0.56, +1.19] n=192  ahead |
| stanford_dogs | resnet50 | 1,2,3 | shift_assign | +0.44 [+0.40, +0.48] n=600  ahead | +0.21 [+0.16, +0.25] n=600  ahead |
| stanford_dogs | vit_b_16 | 1,2,3 | shift_assign | +0.48 [+0.39, +0.58] n=192  ahead | +0.24 [+0.14, +0.35] n=192  ahead |
| planted_patch | resnet50 | 1,2,3 | shift_assign | +20.85 [+20.19, +21.55] n=600  ahead | +21.92 [+21.30, +22.55] n=600  ahead |
| planted_patch | vit_b_16 | 1,2,3 | cdea_shift | +16.70 [+16.05, +17.30] n=192  ahead | +12.05 [+11.11, +12.91] n=192  ahead |
| colored_mnist | resnet50 | 1,2,3 | shift_assign | +1.41 [+1.27, +1.55] n=600  ahead | -0.01 [-0.09, +0.08] n=600  level |
| colored_mnist | vit_b_16 | 1,2,3 | shift_assign | +0.95 [+0.73, +1.21] n=192  ahead | +0.17 [+0.02, +0.33] n=192  ahead |

## 20. Planted-patch SPC of every core method

Planted-patch `SPC@5%` of every core method. The claim reports the method row. The other rows show whether a higher mass score belongs to a comparator.

| Backbone | Seeds | Method | Mean SPC |
|---|---|---|---|
| resnet50 | 1,2,3 | shift_assign | 0.39 |
| resnet50 | 1,2,3 | cdea_shift | 0.39 |
| resnet50 | 1,2,3 | gap_attribution | 0.40 |
| resnet50 | 1,2,3 | attribution_difference | 0.38 |
| resnet50 | 1,2,3 | spray | 0.01 |
| resnet50 | 1,2,3 | extremal_shift | 0.10 |
| resnet50 | 1,2,3 | random_floor | 0.00 |
| vit_b_16 | 1,2,3 | shift_assign | 0.07 |
| vit_b_16 | 1,2,3 | cdea_shift | 0.15 |
| vit_b_16 | 1,2,3 | gap_attribution | 0.26 |
| vit_b_16 | 1,2,3 | attribution_difference | -0.03 |
| vit_b_16 | 1,2,3 | spray | -0.00 |
| vit_b_16 | 1,2,3 | extremal_shift | 0.26 |
| vit_b_16 | 1,2,3 | random_floor | -0.00 |

Seed 0:

Planted-patch `SPC@5%` of every core method. The claim reports the method row. The other rows show whether a higher mass score belongs to a comparator.

| Backbone | Seeds | Method | Mean SPC |
|---|---|---|---|
| resnet50 | 0 | shift_assign | 0.34 |
| resnet50 | 0 | cdea_shift | 0.38 |
| resnet50 | 0 | gap_attribution | 0.40 |
| resnet50 | 0 | attribution_difference | 0.40 |
| resnet50 | 0 | spray | 0.01 |
| resnet50 | 0 | extremal_shift | 0.12 |
| resnet50 | 0 | random_floor | -0.00 |
| vit_b_16 | 0 | shift_assign | 0.06 |
| vit_b_16 | 0 | cdea_shift | 0.17 |
| vit_b_16 | 0 | gap_attribution | 0.24 |
| vit_b_16 | 0 | attribution_difference | 0.03 |
| vit_b_16 | 0 | spray | 0.00 |
| vit_b_16 | 0 | extremal_shift | 0.26 |
| vit_b_16 | 0 | random_floor | 0.00 |

## 21. What the finished confirmatory cells say

Finished confirmatory cells: 30. The search is the headline on 3 of those cells: planted_patch vit_b_16 seed 1, planted_patch vit_b_16 seed 2, planted_patch vit_b_16 seed 3.
Pooled over the finished confirmatory seeds of each group, the search is the headline on 1 of 10 dataset-backbone groups: planted_patch vit_b_16 (seeds 1,2,3).
On the pooled confirmatory groups the assignment stays the method row on: waterbirds resnet50, waterbirds vit_b_16, imagenet9 resnet50, imagenet9 vit_b_16, stanford_dogs resnet50, stanford_dogs vit_b_16, planted_patch resnet50, colored_mnist resnet50, colored_mnist vit_b_16.
The transplant claim, method-row TC minus attribution difference ahead of 0, holds on 30 of 30 finished confirmatory cells.
The deletion reading against gap attribution is behind on: waterbirds resnet50 seed 2, stanford_dogs vit_b_16 seed 1, planted_patch resnet50 seed 1, planted_patch resnet50 seed 2, planted_patch resnet50 seed 3, colored_mnist resnet50 seed 1. The plan reports that comparison. A loss there leaves F and T unchanged.
Against the random floor on TC, the method row is ahead on every finished confirmatory group.
Against the random floor on ΔD, the method row is not ahead on: colored_mnist resnet50 (level).
Confirmatory seeds 1–3 are complete on every dataset and backbone.
Stanford Dogs ResNet-50 seed 0 is absent from the development read.

## 21b. Partial held-out test read

Finished test cells only. The queue is still running. Do not take a paper test number from this section until the missing-cell list in section 5 is empty.

### Finished test cells, area 5 percent

This table is a partial held-out read. It is not the paper test table until all 40 cells finish. The method row is the confirmatory val row for that dataset and backbone. Test framing is reported and does not change that row.

| Dataset | Backbone | Seed | Val method row | Test framing | Search − assign, TC | Search − assign, ΔD | Method-row TC − attribution difference | Method-row TC − gap attribution | Method-row ΔD − gap attribution |
|---|---|---|---|---|---|---|---|---|---|
| waterbirds | resnet50 | 0 | shift_assign | mixed | -0.03 [-0.11, +0.05] n=200  level | -0.16 [-0.28, -0.03] n=200  behind | +1.81 [+1.60, +2.03] n=200  ahead | +1.00 [+0.83, +1.16] n=200  ahead | -0.03 [-0.28, +0.22] n=200  level |
| waterbirds | resnet50 | 1 | shift_assign | assignment | +0.05 [-0.01, +0.12] n=200  level | -0.01 [-0.12, +0.11] n=200  level | +1.56 [+1.39, +1.74] n=200  ahead | +1.00 [+0.82, +1.19] n=200  ahead | +0.12 [-0.08, +0.31] n=200  level |
| waterbirds | vit_b_16 | 0 | shift_assign | mixed | +0.26 [+0.10, +0.47] n=64  ahead | -0.16 [-0.34, -0.02] n=64  behind | +2.39 [+1.60, +3.18] n=64  ahead | +0.61 [+0.18, +1.07] n=64  ahead | -0.16 [-0.55, +0.22] n=64  level |
| waterbirds | vit_b_16 | 1 | shift_assign | mixed | +0.45 [+0.17, +0.78] n=64  ahead | -0.03 [-0.24, +0.15] n=64  level | +2.29 [+1.48, +3.07] n=64  ahead | +0.85 [+0.30, +1.43] n=64  ahead | +0.13 [-0.39, +0.66] n=64  level |
| imagenet9 | resnet50 | 0 | shift_assign | assignment | +0.05 [-0.03, +0.12] n=200  level | -0.09 [-0.20, +0.02] n=200  level | +1.79 [+1.54, +2.04] n=200  ahead | +1.05 [+0.86, +1.25] n=200  ahead | -0.02 [-0.27, +0.23] n=200  level |
| imagenet9 | resnet50 | 1 | shift_assign | assignment | +0.02 [-0.05, +0.10] n=200  level | -0.05 [-0.17, +0.06] n=200  level | +1.55 [+1.33, +1.77] n=200  ahead | +1.07 [+0.88, +1.26] n=200  ahead | +0.33 [+0.06, +0.59] n=200  ahead |
| imagenet9 | vit_b_16 | 0 | shift_assign | mixed | +0.00 [-0.10, +0.11] n=64  level | -0.09 [-0.19, -0.00] n=64  behind | +1.32 [+0.87, +1.84] n=64  ahead | +0.52 [+0.25, +0.80] n=64  ahead | +0.33 [-0.16, +0.84] n=64  level |
| imagenet9 | vit_b_16 | 1 | shift_assign | mixed | +0.25 [+0.07, +0.47] n=64  ahead | -0.00 [-0.07, +0.06] n=64  level | +1.57 [+0.98, +2.28] n=64  ahead | +0.73 [+0.37, +1.17] n=64  ahead | -0.17 [-0.69, +0.35] n=64  level |
| planted_patch | resnet50 | 0 | shift_assign | mixed | +0.34 [-0.05, +0.76] n=200  level | +1.13 [+0.70, +1.61] n=200  ahead | +4.93 [+3.79, +6.09] n=200  ahead | +0.27 [-0.26, +0.79] n=200  level | -2.32 [-3.00, -1.68] n=200  behind |
| planted_patch | resnet50 | 1 | shift_assign | mixed | +0.04 [-0.10, +0.16] n=200  level | +0.17 [+0.07, +0.30] n=200  ahead | +6.23 [+5.36, +7.07] n=200  ahead | +0.77 [+0.46, +1.13] n=200  ahead | -0.56 [-0.84, -0.29] n=200  behind |
| planted_patch | vit_b_16 | 0 | cdea_shift | search ahead | +1.51 [+0.83, +2.34] n=64  ahead | +6.90 [+5.06, +8.72] n=64  ahead | +2.37 [+1.35, +3.52] n=64  ahead | +7.32 [+6.20, +8.42] n=64  ahead | +6.45 [+4.52, +8.37] n=64  ahead |
| planted_patch | vit_b_16 | 1 | cdea_shift | search ahead | +1.90 [+0.91, +3.08] n=64  ahead | +6.48 [+4.49, +8.55] n=64  ahead | +5.12 [+3.67, +6.69] n=64  ahead | +7.31 [+5.93, +8.66] n=64  ahead | +6.55 [+4.26, +8.77] n=64  ahead |
| planted_patch | vit_b_16 | 2 | cdea_shift | search ahead | +2.69 [+1.64, +3.81] n=64  ahead | +7.50 [+5.57, +9.55] n=64  ahead | +3.31 [+2.18, +4.56] n=64  ahead | +5.21 [+4.13, +6.30] n=64  ahead | +0.78 [-0.89, +2.37] n=64  level |
| colored_mnist | resnet50 | 0 | shift_assign | assignment | +0.05 [-0.00, +0.11] n=200  level | +0.00 [-0.07, +0.07] n=200  level | +0.72 [+0.59, +0.88] n=200  ahead | +0.11 [-0.02, +0.30] n=200  level | -0.01 [-0.13, +0.12] n=200  level |
| colored_mnist | resnet50 | 1 | shift_assign | mixed | +0.10 [+0.03, +0.18] n=200  ahead | +0.01 [-0.09, +0.10] n=200  level | +0.74 [+0.57, +0.94] n=200  ahead | +0.02 [-0.09, +0.14] n=200  level | -0.04 [-0.18, +0.10] n=200  level |
| colored_mnist | vit_b_16 | 0 | shift_assign | mixed | +0.10 [+0.03, +0.19] n=64  ahead | -0.01 [-0.10, +0.07] n=64  level | +0.78 [+0.50, +1.12] n=64  ahead | -0.12 [-0.29, +0.03] n=64  level | +0.17 [-0.09, +0.49] n=64  level |
| colored_mnist | vit_b_16 | 1 | shift_assign | mixed | +0.08 [+0.03, +0.14] n=64  ahead | -0.00 [-0.09, +0.08] n=64  level | +0.29 [+0.17, +0.41] n=64  ahead | -0.10 [-0.19, -0.02] n=64  behind | +0.19 [-0.08, +0.53] n=64  level |

## 22. How to use this in the 6-page paper

Write the paper from the formulation and the plan, and take every number from a regenerated table in this file.

A 6-page IEEE shape that fits the claims:

1. Introduction. The two questions, robust and shortcut, and why a saliency difference is a different intervention from a transplant or a deletion.
2. Method. The two payoffs, the assignment, and the search as the add-on that keeps the assignment unless the payoff rises.
3. Comparators and scoring. Gap attribution, attribution difference, SpRAy, Extremal, and the shared ROAD scorer. State that the method trains the transplant and that ΔD is the deletion reading.
4. Experiments. Five datasets, two backbones, the finished seeds, area 5 percent primary.
5. Results. Framing table, transplant table, deletion table, planted-patch mass, then the ablations in brief.
6. Limitations. ColoredMNIST is non-spatial. ΔD and TC answer different interventions. Dogs ResNet-50 seed 0 was not run. Seed 4 val was stopped. Dogs is left out of this test read. The test read is incomplete until all 40 cells finish.

Claim only what the finished cells support. The search is the method on a group only when that group's confirmatory val framing is "search ahead". ΔD against gap attribution is the deletion reading. A partial test cell is not a paper test result. Seeds that are still missing stay out of the confirmation. The candidate grid is a recorded extra, not a selected configuration.

Suggested tables for the paper, all taken from this file after a final regeneration:

- Table I. Framing: search minus assignment on TC and ΔD.
- Table II. Transplant: method row minus attribution difference and gap attribution on TC.
- Table III. Deletion reading: method row minus the same comparators on ΔD.
- Table IV. Planted-patch SPC of the method row, with the other methods beside it, and the two ablations that change the payoff (S1) and the start (S4).
- Setup text. Accuracy, grids, areas, seeds, and the checkpoint recipe from sections 4 and 17.

## 23. Claims to make, and claims not to make

Make, once the confirmatory seeds are complete and the tables still support them:

- The paper row is the assignment, except on a group whose 5 percent framing is search ahead.
- The method row beats attribution difference on TC at 5 percent, on the cells where that interval is above 0.
- ΔD against gap attribution is the deletion reading. Report the wins, the ties, and the losses.
- SPC on planted-patch is reported. A positive method-row SPC is not a claim that the method has the highest SPC.
- S1 and S4 are the ablations that change the payoff and the start.

Do not make:

- A win on ΔD against gap attribution as a paper claim.
- The search as the method on natural images, unless a finished group's 5 percent framing is search ahead.
- The seed-0 planted-patch ResNet-50 search headline as a confirmation.
- A result from seed 4 val, or from Dogs ResNet-50 seed 0.
- A test-split result from an unfinished queue, or from the archived `7594e1bc` cells.
- A selected configuration from the candidate grid.
- Areas 10 or 25 percent as a repair of the 5 percent comparison.
- Family S as a rejection test. With five val datasets it cannot reject at 0.05. On this test read it is four ResNet-50 datasets, and the smallest two-sided p is 0.125.

## 24. Still needed for the paper text

The notes now hold the method, the protocol, and the result tables. The draft still needs material that is not a result number:

- Citations for Waterbirds, ImageNet-9, Stanford Dogs, ROAD, Grad-CAM, integrated gradients, SpRAy, Extremal Perturbations, Sinkhorn, and HiGHS.
- A related-work paragraph that places transplant and deletion against saliency difference, without treating gap attribution or attribution difference as unmodified external papers.
- One figure: a Waterbirds pair with the two masks. The notebook `notebooks/cdea_shift_example.ipynb` is a working example, not a paper figure.
- Captions that define columns only.

## 25. Still open

- Seeds 1–3 are the confirmatory val read. The inventory in section 5 is the record at the time this file was written.
- Stanford Dogs ResNet-50 seed 0 is absent.
- Seed 4 val was stopped and is not the confirmation.
- The plan is frozen. Do not edit `SHIFT_EVAL_PLAN.md`.
- The test read is incomplete. Paper test records are `results/paper/cells/test/shift/` at `9e577f3d`.
- Do not use `results/archive/2026-12-28-shift-test-7594e1bc/`.

Regenerate:

```bash
PYTHONPATH=. python scripts/shift_paper_notes.py
```

