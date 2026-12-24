# Shift evaluation plan

Status: not frozen. The test split stays locked. This file has no version name.

**2026-12-14.** The claim split below was written after the seed-0 val read and the gate read of the assignment-start solver. Those cells motivated the split, so they are a development read. They are not a confirmation. The confirmatory read is seeds 1–4 of the same val cells. This rewrite is not a reason to read the test split.

## Scope

This file is the shift paper only. The method is the two shift payoffs and their additive assignment, specified by `SHIFT_FORMULATION.md` and scored as `shift_assign`. The joint search `cdea_shift` (`cdea/shift.py`) is the add-on: it starts from that assignment and keeps it unless the sum of the two payoffs rises.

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

## Datasets

Waterbirds, ImageNet-9, Stanford Dogs restyled outside the box, planted-patch CIFAR-10 (`planted_patch`), and ColoredMNIST (non-spatial). They run through `evaluation/run_data.py:shift_sample`.

On `planted_patch` (`evaluation/planted_cues.py:PlantedPatchCIFAR`), `present` (`x_id`) stamps the class-tied hue patch `A` at `a` and the class-neutral checker `B` at `b`. The counterfactual view `moved` changes both patches in-place at `(a, b)` (`A` to foil hue `(label + 5) % 10`, `B` to the inverted checker `1 - B`), and `removed` removes both patches. Because `PlantedPatchClassifier` trains on `present` only, existing `planted_patch` checkpoints are unchanged, and fixed-mask transplant and fixed-mask ROAD deletion act at the exact coordinates `(a, b)` across all views.

Until this plan is frozen, a shift val cell uses 200 images on ResNet-50 and 64 on ViT-B/16. The gate cells use `n = 64`. The primary area is 5 percent. Areas 10 and 25 percent are reported beside it and are not selected on.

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
| 2×2 role separation | `RoleSep@a` (`role_sep`) | `(d̃_rob(M_R) - d̃_rob(M_S)) + (d̃_gap(M_S) - d̃_gap(M_R))` | Descriptive |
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

The method row is `cdea_shift` only when F is "search ahead" on that cell. Otherwise it is `shift_assign`.

Family S, the Wilcoxon over datasets, is not applied to this development read. Stanford Dogs ResNet-50 is missing, and the read has one seed. The confirmatory read is what that test is for.

## Read-out (`scripts/gate_shift.py`)

```bash
# Gate cells: Waterbirds and planted-patch, ResNet-50, seeds 0 and 1, n = 64, area 5%
PYTHONPATH=. python scripts/gate_shift.py --records results/paper/gate_shift --split val --expect-hash 7594e1bc

# Development val cells: five datasets, both backbones, seed 0. Dogs ResNet-50 is absent.
PYTHONPATH=. python scripts/gate_shift.py --records results/paper/cells --split val --expect-hash 7594e1bc
```

The readout prints, at area 5%, the framing and the transplant and deletion comparisons for every cell, then the same comparisons with seeds 0 and 1 pooled on the two gate datasets. It does not stop the paper because `ΔD` loses to gap attribution.

Degenerate checks stay as they were. D2 and D4 gate a cell. D3 and D9 are reported.

```bash
PYTHONPATH=. python scripts/check_degenerate.py --records results/paper/gate_shift/val/shift/waterbirds/resnet50/seed0
```

## Not claimed from this read

- A win on `ΔD` against gap attribution. That comparison is the deletion reading.
- Seeds 1–4, and the test split.
- Stanford Dogs ResNet-50.
- The candidate grid.
- Areas 10 and 25 percent as a repair of the 5 percent comparison. They are reported only.
