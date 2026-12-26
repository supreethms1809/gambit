# Shift evaluation plan

frozen: true

Status: frozen on 2026-12-26, tag `shift-eval-plan-frozen`. The user signed off on 2026-12-25 and on 2026-12-26 asked to start the test read without Stanford Dogs. The test split is read once, by the cells listed below.

**2026-12-14.** The claim split was written after the seed-0 val read and the gate read of the assignment-start solver. Those cells motivated the split, so they are a development read. They are not a confirmation. The confirmatory read is seeds 1–4 of the same val cells. This rewrite is not a reason to read the test split.

**2026-12-25.** This dated rewrite keeps the 2026-12-14 method, payoffs, scorer, comparators, and claims F, T, D, and P. It does not change a number in those claims. It adds the paper question, the intervention readout, Family S, the freeze, and the one held-out test read. Seed 0, the gate, and the confirmatory val cells that have already finished are a development read of this rewrite. They are not a test of it. The test split stays locked until the freeze.

**2026-12-25, later.** The user stopped the seed-4 val queue. Seeds 1–3 are complete on all five datasets and both backbones. Those three seeds are the confirmatory val read. Seed 4 val cells that finished are kept and are not the confirmation. Unfinished seed-4 val cells are left out. This change is not a reason to read the test split.

**2026-12-25, sign-off.** The user signed off this file and asked to include Stanford Dogs. Stanford Dogs is already in the confirmatory val read for seeds 1–3. Stanford Dogs ResNet-50 seed 0 is running on val. The freeze waits for that cell. The test read includes Stanford Dogs.

**2026-12-26.** The n = 200 Stanford Dogs ResNet-50 seed 0 val cell ran for 19 hours and wrote no records. The user stopped it. That cell is left out. The development confirmation for Stanford Dogs ResNet-50 seed 0 is n = 64, the gate size, core methods, areas 5, 10, and 25 percent. It is not a confirmatory cell. The test cells stay at n = 200 on ResNet-50 and n = 64 on ViT-B/16. This change is not a reason to read the test split before the freeze.

**2026-12-26, later.** The user stopped the n = 64 Dogs confirmation and left Stanford Dogs out of this test read. Dogs remains in the confirmatory val read for seeds 1–3. The test read is Waterbirds, ImageNet-9, planted-patch, and ColoredMNIST, both backbones, seeds 0–4. Family S on this test read is over those four ResNet-50 datasets. With four datasets the smallest two-sided p is 0.125, so that check cannot reject at 0.05.

## Question

The paper asks which evidence a prediction needs in every environment, and which evidence explains the change between environments. The method answers that with two payoffs and an additive assignment. The search is the add-on.

The transplant payoff is the shortcut intervention. Worst-environment deletion is the robust intervention. `ΔD` is the deletion reading of the shortcut mask. It is reported. It is not the trained objective, and a loss on it does not fail the transplant claim.

The paper does not claim that the search beats every comparator on every dataset. The assignment is the method row unless the search is ahead of the assignment on both `TC@5%` and `ΔD@5%` on that cell.

## Scope

This file is the shift paper only. The method is the two shift payoffs and their additive assignment, specified by `SHIFT_FORMULATION.md` and scored as `shift_assign`. The joint search `cdea_shift` (`cdea/shift.py`) starts from that assignment and keeps it unless the sum of the two payoffs rises.

The development read is the finished cells of that solver. Stanford Dogs ResNet-50 seed 0 was not run. The previous solver's cells are an archive (`results/archive/2026-12-09-shift-f9a6e7ed/`). They are not the paper comparison.

These are other papers or unfinished extras. They are not rows in this plan:

- the decomposition paper (`EVAL_PLAN.md`, `FORMULATION_DECOMPOSITION.md`)
- the contrast game (`FORMULATION.md`)
- the earlier method on tag `framing-v1`, including ablation `S6_precomputed`
- `r2r`
- COCO-on-Places
- worst-group accuracy
- RISE and the other contrastive baselines

These stay. They are the shift rows and the reported ablations: `shift_assign`, `cdea_shift`, `gap_attribution`, `attribution_difference`, `spray`, `extremal_shift`, `random_floor`, ablations S1–S5 and S7–S8, and areas 5, 10, and 25 percent.

The Grad-CAM and integrated-gradients initialisation grid is not a paper row. Finished cells may still contain those rows. The readout does not use them.

The method, the payoffs, the area budget, and the baseline algorithms stay as they are. A later change to any of those is a new dated section, and the cells already finished are then a development read of that change.

## Datasets

Waterbirds, ImageNet-9, Stanford Dogs restyled outside the box, planted-patch CIFAR-10 (`planted_patch`), and ColoredMNIST (non-spatial). They run through `evaluation/run_data.py:shift_sample`.

On `planted_patch` (`evaluation/planted_cues.py:PlantedPatchCIFAR`), `present` (`x_id`) stamps the class-tied hue patch `A` at `a` and the class-neutral checker `B` at `b`. The counterfactual view `moved` changes both patches in-place at `(a, b)` (`A` to foil hue `(label + 5) % 10`, `B` to the inverted checker `1 - B`), and `removed` removes both patches. Because `PlantedPatchClassifier` trains on `present` only, existing `planted_patch` checkpoints are unchanged, and fixed-mask transplant and fixed-mask ROAD deletion act at the exact coordinates `(a, b)` across all views.

Until this plan is frozen, a shift val cell uses 200 images on ResNet-50 and 64 on ViT-B/16. The gate cells use `n = 64`. The primary area is 5 percent. Areas 10 and 25 percent are reported beside it and are not selected on.

The held-out test cell uses the same `n` as the val cell of that backbone: 200 on ResNet-50 and 64 on ViT-B/16. That `n` is set here, from the val protocol, and is not chosen on test images.

## Scorer

Every method, the assignment and the search included, is cut to the same area and scored by the same function (`evaluation/run_cell.py:_score_shift`). The scorer does not read which method produced the map.

For each image and area `a`, the scorer forms `N = 8` seeded cell-structured random masks through the shared adapter (`null_pixel_masks`, seed 0). Under ROAD removal (the converged linear fill, noise 0.01; `EVAL_PLAN.md` section 5), each mask `M ∈ {M_R, M_S}` is evaluated on two raw intervention drops (`shift_drop_matrix`):

- **Worst-environment robust drop:** `d_rob(M) = min_{e ∈ E} [ m(x_e) - m(x_e ⊖ M) ]`
- **Cross-environment disagreement drop:** `d_gap(M) = D(x) - D(x ⊖ M)`, where `D(x) = mean_{e ∈ E'} |m(x_id) - m(x_e)|`

Subtracting the `N = 8` random-mask mean null `(ν_rob(a), ν_gap(a))` (`null_shift_drops`) yields the excess drops `d̃_rob(M)` and `d̃_gap(M)`.

## Metrics (`shift_scores`)

| Angle | Metric | Definition | Role in the claim |
|---|---|---|---|
| Transplant, the trained shortcut payoff | `TC@a` (`tc`) | The shortcut transplant payoff of the binary `M_S` | The transplant claim. This is what the shortcut player and the assignment optimise |
| Deletion reading | `ΔD@a` (`delta_d`) | `d̃_gap(M_S) = d_gap(M_S) - ν_gap(a)` under ROAD deletion, with probability companion `delta_d_prob` | Reported. The assignment and the search do not train it. A loss to gap attribution on this number is the copy-versus-delete dissociation |
| Robust necessity | `RN@a` (`rn`) | `d̃_rob(M_R) = d_rob(M_R) - ν_rob(a)` under ROAD deletion | Reported. The robust player trains the blur form of this drop |
| Robust purity | `PUR_R@a` (`pur_r`) | `d̃_rob(M_R) - \|d̃_gap(M_R)\|` | Reported alongside `RN@a` |
| Shortcut purity | `PUR_S@a` (`pur_s`) | `d̃_gap(M_S) - max(0, d̃_rob(M_S))` | Reported alongside `ΔD@a` |
| 2×2 role separation | `RoleSep@a` (`role_sep`) | `(d̃_rob(M_R) - d̃_rob(M_S)) + (d̃_gap(M_S) - d̃_gap(M_R))` | Reported. This is the role-separation readout |
| Ground truth | `SPC@a` (`spc`) | On `planted_patch`: `mass(M_S on A) - mass(M_S on B)` | Reported |
| Construction masses | Foreground / background | `mass_shortcut_background`, `mass_robust_foreground`, `mass_random_background` | Descriptive. `M_S` on the background is near-tautological for a transplant, and the text says so |

## Methods

The paper row is `shift_assign`: the exact HiGHS assignment of single-cell worst-environment blur deletion `g_{R, r}` and single-cell transplant closure `g_{S, r}` (`baselines/shift_maps.py`).

`cdea_shift` is the search variant. It starts from that assignment, trains the hard top-a mask, and keeps the assignment when its full payoff is at least as high (`cdea/shift.py`).

Comparators, unchanged:

- `gap_attribution`: path-integrated gradient of `g_e` along `x_e → x_id` for `S`, and the min over environments of blur-baseline integrated gradients for `R` (`baselines/gap_attribution.py`)
- `attribution_difference`: elementwise min and max-gap of per-environment Grad-CAM on ResNet-50 and integrated gradients on ViT-B/16 (`baselines/shift_maps.py`)
- `spray`: Zennit `EpsilonPlus` LRP plus CoRelAy clustering, then the same min and max-gap reduction (`baselines/spray.py`)
- `extremal_shift`: per-environment TorchRay `extremal_perturbation`, deletion variant, then the same reduction (`baselines/shift_maps.py`)
- `random_floor`: seeded random cell masks, drawn independently for R and S over the whole sample

`gap_attribution` and `attribution_difference` were written for this study. They are not unmodified external papers. `spray` and `extremal_shift` keep the vendor algorithms and add the paper's min and max-gap reduction.

`r2r` stays out. It is unlicensed, fetched by `scripts/fetch_r2r.sh`, and never vendored.

There is no configuration search. The search uses the assignment start, `T = 100`, and the default learning rate. Ablations S1–S5 and S7–S8 are reported on Waterbirds and planted-patch ResNet-50. They are not chosen by `ΔD`.

## Claims

Ahead means the paired difference, images paired by index, has its 95% percentile bootstrap interval above 0 (4000 resamples, seed 0). Behind means the interval is below 0. Level means the interval covers 0. A tie is level. A missing method or a missing seed leaves that comparison incomplete. Fast knobs never count.

On the gate cells the two seeds are pooled. On a val cell the images of that cell are the resample unit.

| # | Claim | Comparison | Holds when |
|---|---|---|---|
| F | Framing | `cdea_shift` minus `shift_assign`, on `TC@5%` and on `ΔD@5%` | Both level: the assignment is the method on that cell. Both ahead: the search is the headline on that cell. Both behind: the search loses to the assignment. Anything else is mixed, and the assignment stays the method row |
| T | Transplant | The method row minus `attribution_difference`, on `TC@5%` | The interval is above 0. The same difference against `gap_attribution` is reported beside it |
| D | Deletion reading | The method row minus `gap_attribution` and minus `attribution_difference`, on `ΔD@5%` | Reported. A loss to `gap_attribution` does not fail F or T |
| P | Planted mass | `SPC@5%` of the method row, and of the search when F says the search is ahead | Reported on `planted_patch` |
| I | Intervention | On the same binary masks, transplant `M_S` and delete `M_R`, for the method row and for each comparator | Reported. The table shows `TC@5%` of `M_S` and `RN@5%` of `M_R`. It is the use of the two roles. It is not a new win claim |
| R | Role separation | `RoleSep@5%` and `RN@5%` of the method row, beside the same numbers for each comparator | Reported |

The method row is `cdea_shift` only when F is "search ahead" on that cell. Otherwise it is `shift_assign`.

On the confirmatory val read, F is decided per cell from seeds 1–3. On the test read, the method row of a dataset and backbone is the row that F selected on the confirmatory val cells of that dataset and backbone. The test read does not re-select the method row.

## Family S

Family S is the dataset-level consistency check. It is applied when seeds 1–3 are complete on all five datasets and both backbones. Stanford Dogs ResNet-50 seed 0 is a development cell. It does not enter Family S.

- **Unit:** the dataset. Inside each dataset, average the per-image paired difference over the confirmatory seeds, then compare methods across datasets.
- **Backbone:** ResNet-50 is the family. ViT-B/16 is descriptive.
- **Test:** two-sided exact Wilcoxon signed-rank (`analysis/stats.py:wilcoxon_signed_rank`). Exact zeros are dropped.
- **Comparisons:**
  1. The method row minus `attribution_difference`, on `TC@5%`.
  2. The method row minus `gap_attribution`, on `TC@5%`.
- **Reported:** wins out of 5, the median dataset difference, and the Wilcoxon p.
- **Reported, not in the family:** F, D, P, I, R, areas 10 and 25 percent, and the ablations.

Power, stated in advance. With five datasets the smallest two-sided p is 0.0625, for 5/5 wins. That p is above 0.05, so Family S cannot reject at 0.05. It is a consistency check. It does not gate claim T. Claim T stays the per-cell interval already declared above.

On this test read Stanford Dogs is left out, so Family S is over four ResNet-50 datasets. The smallest two-sided p is then 0.125.

Family S is not applied to the development read.

## Read-out (`scripts/gate_shift.py`)

```bash
# Gate cells: Waterbirds and planted-patch, ResNet-50, seeds 0 and 1, n = 64, area 5%
PYTHONPATH=. python scripts/gate_shift.py --records results/paper/gate_shift --split val --expect-hash 7594e1bc

# Development val cells: five datasets, both backbones, seed 0. Dogs ResNet-50 is absent.
PYTHONPATH=. python scripts/gate_shift.py --records results/paper/cells --split val --expect-hash 7594e1bc
```

The readout prints, at area 5%, the framing and the transplant and deletion comparisons for every cell, then the same comparisons with seeds 0 and 1 pooled on the two gate datasets. It does not stop the paper because `ΔD` loses to gap attribution.

Writing notes are generated, never typed:

```bash
PYTHONPATH=. python scripts/shift_paper_notes.py
```

Degenerate checks stay as they were. D2 and D4 gate a cell. D3 and D9 are reported.

```bash
PYTHONPATH=. python scripts/check_degenerate.py --records results/paper/gate_shift/val/shift/waterbirds/resnet50/seed0
```

## Figures and tables the paper needs

These are generated from records after the confirmatory val cells finish. They are not a reason to change the method.

- One Waterbirds image, or a small fixed set chosen by index before any test read: the identity view, the shifted view, `M_R`, and `M_S` of the method row.
- One planted-patch image: `M_S` on patch `A` and patch `B`.
- The intervention table of claim I, at area 5%, ResNet-50 and ViT-B/16.
- The role-separation numbers of claim R, at area 5%.
- The transplant table of claim T, with the per-cell interval and, after Family S, the wins out of 5.
- The deletion table of claim D, labelled as the deletion reading.
- Ablations S1–S5 and S7–S8 on Waterbirds and planted-patch ResNet-50.

## Freeze and the test read

The plan is frozen only after all of the following:

1. Seeds 1–3 have finished on the current method hash. Seed 4 val is left out by the dated note above.
2. Stanford Dogs is left out of this freeze by the 2026-12-26 later note. The n = 200 and n = 64 seed-0 val cells were stopped and wrote no records.
3. Family S has been computed on the confirmatory val cells as the consistency check, or the note says why it was not.
4. The user signs off this file.

The freeze is a tag `shift-eval-plan-frozen`. After that tag, this file is not edited. A later change is a new dated section on a new tag, and the test split is not re-read to choose that change.

The test split is read once, after the freeze, with `--final` and the frozen config hash. The test cells are Waterbirds, ImageNet-9, planted-patch, and ColoredMNIST, both backbones, seeds 0–4, the core methods, and areas 5, 10, and 25 percent. Stanford Dogs is left out of this test read. Ablations stay on the val cells. The launcher is `scripts/launch_runs.py --phases shift-test --datasets waterbirds,imagenet9,planted_patch,colored_mnist`. The runtime lock still reads the frozen `EVAL_PLAN.md`, so the test cells pass the config hash that file already lists. The test read reports F, T, D, P, I, and R, and the Family S consistency check on ResNet-50 over the four datasets. Nothing is chosen on test images.

Until that freeze, do not pass `--final` and do not read the shift test split.

## Not claimed from this read

- A win on `ΔD` against gap attribution. That comparison is the deletion reading.
- That the search is the method on a natural-image cell, unless F on that cell is "search ahead".
- Seeds 1–3 as a confirmation of the 2026-12-25 morning rewrite. Those cells finished before that rewrite. They are the confirmatory val read of the unchanged claims F, T, D, and P.
- Seed 4 val, including the six cells that finished before the queue was stopped.
- The test split.
- Stanford Dogs on this test read. The dataset is left out for now.
- Stanford Dogs ResNet-50 seed 0 on val. Both the n = 200 and n = 64 cells were stopped and wrote no records.
- The candidate grid.
- Areas 10 and 25 percent as a repair of the 5 percent comparison. They are reported only.
- Worst-group accuracy, RISE, `r2r`, and the decomposition claims.
