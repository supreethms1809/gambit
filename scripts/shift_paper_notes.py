"""Write the shift-paper notes from the finished val records.

Every result number in ``docs/paper/SHIFT_PAPER_NOTES.md`` is printed by this
script from ``shift.csv.gz``. Do not edit those numbers by hand. Rerun after
more cells finish:

    PYTHONPATH=. python scripts/shift_paper_notes.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from analysis.stats import wilcoxon_signed_rank  # noqa: E402
from scripts.gate_shift import (  # noqa: E402
    _fmt_status,
    _paired,
    _status,
    _value,
    framing_of,
    load_shift_records,
    paper_method,
)

HASH = "7594e1bc"
TEST_HASH = "9e577f3d"
KNOBS = "38f5d7c0"
TEST_DATASETS = ("waterbirds", "imagenet9", "planted_patch", "colored_mnist")
TEST_SEEDS = range(0, 5)
AREA = 0.05
OUT = REPO / "docs" / "paper" / "SHIFT_PAPER_NOTES.md"
VAL = REPO / "results" / "paper" / "cells"
GATE = REPO / "results" / "paper" / "gate_shift"
DATASETS = ("waterbirds", "imagenet9", "stanford_dogs", "planted_patch", "colored_mnist")
BACKBONES = ("resnet50", "vit_b_16")
CORE = (
    "shift_assign",
    "cdea_shift",
    "gap_attribution",
    "attribution_difference",
    "spray",
    "extremal_shift",
    "random_floor",
)
CONFIRM_SEEDS = range(1, 4)
ABLATIONS = (
    "cdea_shift:S1_deletion",
    "cdea_shift:S2_independent",
    "cdea_shift:S3_mean",
    "cdea_shift:S4_uniform",
    "cdea_shift:S5_first_order",
    "cdea_shift:S7_fixed_boundary",
    "cdea_shift:S8_fractional",
)
SCORES = ("tc", "delta_d", "rn", "pur_r", "pur_s", "spc")


def summary_of(
    root: Path,
    dataset: str,
    backbone: str,
    seed: int,
    split: str = "val",
    expect_hash: str = HASH,
) -> dict | None:
    path = root / split / "shift" / dataset / backbone / f"seed{seed}" / "summary.json"
    if not path.is_file():
        return None
    meta = json.loads(path.read_text())
    if not str(meta.get("method_code_hash", "")).startswith(expect_hash):
        return None
    if not str(meta.get("knobs_hash", "")).startswith(KNOBS):
        return None
    if meta.get("errors"):
        return None
    if meta.get("fast"):
        return None
    return meta


def finished_seeds(
    root: Path,
    dataset: str,
    backbone: str,
    seeds: range,
    split: str = "val",
    expect_hash: str = HASH,
) -> list[int]:
    return [
        seed for seed in seeds
        if summary_of(root, dataset, backbone, seed, split, expect_hash) is not None
    ]


def pool_pair(loaded, dataset, backbone, seeds, left, right, metric, area=AREA) -> dict:
    parts = []
    for seed in seeds:
        methods = loaded.get((dataset, backbone, seed, area), {})
        if left not in methods or right not in methods:
            return {"missing": True, "relation": "missing", "ahead": False}
        diff = _paired(methods[left], methods[right], metric)
        if diff.size == 0:
            return {"missing": True, "relation": "missing", "ahead": False}
        parts.append(diff)
    if not parts:
        return {"missing": True, "relation": "missing", "ahead": False}
    return _status(np.concatenate(parts))


def pool_mean(loaded, dataset, backbone, seeds, method, metric, area=AREA) -> str:
    values = []
    for seed in seeds:
        rows = loaded.get((dataset, backbone, seed, area), {}).get(method, {})
        for row in rows.values():
            value = _value(row, metric)
            if np.isfinite(value):
                values.append(value)
    if not values:
        return "n/a"
    return f"{float(np.mean(values)):.2f}"


def pool_column(loaded, dataset, backbone, seeds, method, column, area=AREA) -> str:
    values = []
    for seed in seeds:
        rows = loaded.get((dataset, backbone, seed, area), {}).get(method, {})
        for row in rows.values():
            raw = row.get(column)
            if raw in ("", None):
                continue
            values.append(float(raw))
    if not values:
        return "n/a"
    return f"{float(np.mean(values)):.2f}"


def share_flag(loaded, dataset, backbone, seeds, method, column, area=AREA) -> str:
    flags = []
    for seed in seeds:
        rows = loaded.get((dataset, backbone, seed, area), {}).get(method, {})
        for row in rows.values():
            raw = row.get(column)
            if raw in ("", None):
                continue
            flags.append(raw == "1")
    if not flags:
        return "n/a"
    return f"{float(np.mean(flags)):.2f}"


def claim_block(loaded, dataset, backbone, seeds, area=AREA) -> dict:
    tc = pool_pair(loaded, dataset, backbone, seeds, "cdea_shift", "shift_assign", "tc", area)
    delta_d = pool_pair(loaded, dataset, backbone, seeds, "cdea_shift", "shift_assign", "delta_d", area)
    framing = framing_of(tc, delta_d)
    method = paper_method(framing)
    external = {}
    if method is not None:
        for metric in ("tc", "delta_d", "rn"):
            for other in ("attribution_difference", "gap_attribution"):
                external[(metric, other)] = pool_pair(
                    loaded, dataset, backbone, seeds, method, other, metric, area,
                )
    return {"seeds": list(seeds), "tc": tc, "delta_d": delta_d, "framing": framing,
            "method": method, "external": external}


def line(status: dict) -> str:
    return _fmt_status(status)


def inventory(root: Path, seeds: range) -> list[str]:
    lines = ["| Dataset | Backbone | Seeds finished | n |", "|---|---|---|---|"]
    for dataset in DATASETS:
        for backbone in BACKBONES:
            done = finished_seeds(root, dataset, backbone, seeds)
            n = 200 if backbone == "resnet50" else 64
            if done:
                meta = summary_of(root, dataset, backbone, done[0])
                if meta is not None and meta.get("n") is not None:
                    n = int(meta["n"])
            label = ", ".join(str(s) for s in done) if done else "none"
            lines.append(f"| {dataset} | {backbone} | {label} | {n} |")
    return lines


def missing_cells(root: Path, seeds: range) -> list[str]:
    missing = []
    for dataset in DATASETS:
        for backbone in BACKBONES:
            for seed in seeds:
                if summary_of(root, dataset, backbone, seed) is None:
                    missing.append(f"{dataset} {backbone} seed {seed}")
    return missing


def per_seed_table(loaded, root: Path, seeds: range, title: str) -> list[str]:
    lines = [
        f"### {title}",
        "",
        "The plan's val claim unit is one cell: one dataset, one backbone, one seed. "
        "Images are paired by index. Ahead, behind, and level are the plan's interval rule.",
        "",
        "| Dataset | Backbone | Seed | Framing | Method row | Search − assign, TC | Search − assign, ΔD | "
        "Method-row TC − attribution difference | Method-row TC − gap attribution | Method-row ΔD − gap attribution |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for dataset in DATASETS:
        for backbone in BACKBONES:
            for seed in finished_seeds(root, dataset, backbone, seeds):
                block = claim_block(loaded, dataset, backbone, [seed])
                ext = block["external"]
                t = line(ext[("tc", "attribution_difference")]) if ext else "missing"
                g = line(ext[("tc", "gap_attribution")]) if ext else "missing"
                d = line(ext[("delta_d", "gap_attribution")]) if ext else "missing"
                lines.append(
                    f"| {dataset} | {backbone} | {seed} | {block['framing']} | {block['method']} | "
                    f"{line(block['tc'])} | {line(block['delta_d'])} | {t} | {g} | {d} |"
                )
    return lines


def claim_table(loaded, root: Path, seeds: range, title: str, area: float = AREA,
                unit: str = "val") -> list[str]:
    if unit == "gate":
        caption = (
            "Images are paired by index and concatenated across the two gate seeds. "
            "The plan pools seeds 0 and 1 on the gate cells."
        )
    else:
        caption = (
            "Images are paired by index and concatenated across the seeds named in the row. "
            "This pool is a summary of the finished seeds. The plan's val claim unit remains the single cell."
        )
    lines = [
        f"### {title}",
        "",
        caption,
        "",
        "| Dataset | Backbone | Seeds | Framing | Method row | Search − assign, TC | Search − assign, ΔD |",
        "|---|---|---|---|---|---|---|",
    ]
    blocks = []
    for dataset in DATASETS:
        for backbone in BACKBONES:
            done = finished_seeds(root, dataset, backbone, seeds)
            if not done:
                continue
            block = claim_block(loaded, dataset, backbone, done, area)
            blocks.append((dataset, backbone, block))
            seed_label = ",".join(str(s) for s in done)
            lines.append(
                f"| {dataset} | {backbone} | {seed_label} | {block['framing']} | {block['method']} | "
                f"{line(block['tc'])} | {line(block['delta_d'])} |"
            )
    lines += [
        "",
        "| Dataset | Backbone | Method row | TC − attribution difference | TC − gap attribution | "
        "ΔD − attribution difference | ΔD − gap attribution | RN − attribution difference | RN − gap attribution |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for dataset, backbone, block in blocks:
        method = block["method"]
        ext = block["external"]
        lines.append(
            f"| {dataset} | {backbone} | {method} | {line(ext[('tc', 'attribution_difference')])} | "
            f"{line(ext[('tc', 'gap_attribution')])} | {line(ext[('delta_d', 'attribution_difference')])} | "
            f"{line(ext[('delta_d', 'gap_attribution')])} | {line(ext[('rn', 'attribution_difference')])} | "
            f"{line(ext[('rn', 'gap_attribution')])} |"
        )
    planted = [item for item in blocks if item[0] == "planted_patch"]
    if planted:
        lines += ["", "Planted-patch mass of the method row. The interval is SPC against 0.", ""]
        for dataset, backbone, block in planted:
            values = []
            for seed in block["seeds"]:
                rows = loaded[(dataset, backbone, seed, area)][block["method"]]
                values.extend(_value(row, "spc") for row in rows.values())
            arr = np.array([v for v in values if np.isfinite(v)], dtype=float)
            lines.append(
                f"- {backbone}, seeds {','.join(map(str, block['seeds']))}, {block['method']}: {line(_status(arr))}"
            )
    return lines


def means_table(loaded, root: Path, seeds: range, area: float) -> list[str]:
    lines = [
        f"Means at area {area:g}. Each entry is the mean over the pooled images of the finished seeds.",
        "",
        "| Dataset | Backbone | Method | TC | ΔD | RN | PUR_R | PUR_S | RoleSep | SPC |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    scores = SCORES + ("role_sep",)
    for dataset in DATASETS:
        for backbone in BACKBONES:
            done = finished_seeds(root, dataset, backbone, seeds)
            if not done:
                continue
            for method in CORE:
                cells = [pool_mean(loaded, dataset, backbone, done, method, score, area) for score in scores]
                if all(cell == "n/a" for cell in cells):
                    continue
                lines.append(
                    f"| {dataset} | {backbone} | {method} | " + " | ".join(cells) + " |"
                )
    return lines


def ablation_table(loaded, root: Path, seeds: range) -> list[str]:
    lines = [
        "Ablations on Waterbirds and planted-patch ResNet-50, area 5%. "
        "The difference is the ablation minus the default `cdea_shift` of the same images.",
        "",
        "| Dataset | Seeds | Ablation | TC, ablation − search | ΔD, ablation − search |",
        "|---|---|---|---|---|",
    ]
    for dataset in ("waterbirds", "planted_patch"):
        done = finished_seeds(root, dataset, "resnet50", seeds)
        if not done:
            continue
        seed_label = ",".join(str(s) for s in done)
        for ablation in ABLATIONS:
            tc = pool_pair(loaded, dataset, "resnet50", done, ablation, "cdea_shift", "tc")
            dd = pool_pair(loaded, dataset, "resnet50", done, ablation, "cdea_shift", "delta_d")
            lines.append(f"| {dataset} | {seed_label} | {ablation} | {line(tc)} | {line(dd)} |")
    return lines


def diagnostic_lines(loaded, root: Path, seeds: range) -> list[str]:
    lines = ["| Dataset | Backbone | Seeds | Mean same_as_init | Mean overshoot |",
             "|---|---|---|---|---|"]
    for dataset in DATASETS:
        for backbone in BACKBONES:
            done = finished_seeds(root, dataset, backbone, seeds)
            if not done:
                continue
            stay = pool_column(loaded, dataset, backbone, done, "cdea_shift", "same_as_init")
            over = pool_column(loaded, dataset, backbone, done, "cdea_shift", "overshoot_share")
            lines.append(
                f"| {dataset} | {backbone} | {','.join(map(str, done))} | {stay} | {over} |"
            )
    return lines


def mass_table(loaded, root: Path, seeds: range) -> list[str]:
    lines = [
        "Construction masses of the method row at area 5%. "
        "A transplant that copies the background can put shortcut mass on the background; the plan says the text states that.",
        "",
        "| Dataset | Backbone | Seeds | Method row | Shortcut mass on background | Robust mass on foreground | Random-mask background mass |",
        "|---|---|---|---|---|---|---|",
    ]
    for dataset in DATASETS:
        for backbone in BACKBONES:
            done = finished_seeds(root, dataset, backbone, seeds)
            if not done:
                continue
            block = claim_block(loaded, dataset, backbone, done)
            method = block["method"]
            if method is None:
                continue
            bg = pool_column(loaded, dataset, backbone, done, method, "mass_shortcut_background")
            fg = pool_column(loaded, dataset, backbone, done, method, "mass_robust_foreground")
            rnd = pool_column(loaded, dataset, backbone, done, method, "mass_random_background")
            if bg == "n/a" and fg == "n/a":
                continue
            lines.append(
                f"| {dataset} | {backbone} | {','.join(map(str, done))} | {method} | {bg} | {fg} | {rnd} |"
            )
    return lines


def runtime_table(loaded, root: Path, seeds: range) -> list[str]:
    lines = [
        "Mean seconds per image at area 5%, pooled over the finished seeds. "
        "The cell records one time per method row.",
        "",
        "| Dataset | Backbone | Method | Seconds per image | Failed share | Constant share |",
        "|---|---|---|---|---|---|",
    ]
    for dataset in DATASETS:
        for backbone in BACKBONES:
            done = finished_seeds(root, dataset, backbone, seeds)
            if not done:
                continue
            for method in CORE:
                seconds = pool_column(loaded, dataset, backbone, done, method, "seconds_per_image")
                if seconds == "n/a":
                    continue
                failed = share_flag(loaded, dataset, backbone, done, method, "failed_row")
                constant = share_flag(loaded, dataset, backbone, done, method, "constant_row")
                lines.append(
                    f"| {dataset} | {backbone} | {method} | {seconds} | {failed} | {constant} |"
                )
    return lines


def area_table(loaded, root: Path, seeds: range, area: float, label: str) -> list[str]:
    lines = [
        f"### Area {label} percent",
        "",
        "| Dataset | Backbone | Seeds | Framing | Method row | Search − assign, TC | Search − assign, ΔD | "
        "Method-row TC − attribution difference | Method-row ΔD − gap attribution |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for dataset in DATASETS:
        for backbone in BACKBONES:
            done = finished_seeds(root, dataset, backbone, seeds)
            if not done:
                continue
            block = claim_block(loaded, dataset, backbone, done, area)
            ext = block["external"]
            t = line(ext[("tc", "attribution_difference")]) if ext else "missing"
            d = line(ext[("delta_d", "gap_attribution")]) if ext else "missing"
            lines.append(
                f"| {dataset} | {backbone} | {','.join(map(str, done))} | {block['framing']} | {block['method']} | "
                f"{line(block['tc'])} | {line(block['delta_d'])} | {t} | {d} |"
            )
    return lines


def accuracy_table(loaded, root: Path, seeds: range, title: str) -> list[str]:
    lines = [
        f"### {title}",
        "",
        "Accuracy is the share of scored val images whose predicted class matches the label. "
        "It is a property of the checkpoint and the drawn images, not of the explanation.",
        "",
        "| Dataset | Backbone | Seeds | Accuracy | n |",
        "|---|---|---|---|---|",
    ]
    for dataset in DATASETS:
        for backbone in BACKBONES:
            done = finished_seeds(root, dataset, backbone, seeds)
            if not done:
                continue
            flags = []
            for seed in done:
                rows = loaded.get((dataset, backbone, seed, AREA), {}).get("shift_assign", {})
                for row in rows.values():
                    if row.get("correct") not in ("", None):
                        flags.append(float(row["correct"]))
            if not flags:
                continue
            lines.append(
                f"| {dataset} | {backbone} | {','.join(map(str, done))} | {float(np.mean(flags)):.3f} | {len(flags)} |"
            )
    return lines


def d2_d4_table(loaded, root: Path, seeds: range, title: str) -> list[str]:
    lines = [
        f"### {title}",
        "",
        "D2 and D4 are gates on `cdea_shift`. D2 passes when the mean soft-minus-hard payoff is at most 0.5 nats for both players. "
        "D4 passes when mean `ΔD` of `S` is above mean `ΔD` of the same mask rolled one cell. "
        "The assignment has no soft plan in the records, so D2 is not defined for `shift_assign`.",
        "",
        "| Dataset | Backbone | Seed | Soft−hard R | Soft−hard S | D2 | ΔD − translated | D4 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for dataset in DATASETS:
        for backbone in BACKBONES:
            for seed in finished_seeds(root, dataset, backbone, seeds):
                rows = loaded.get((dataset, backbone, seed, AREA), {}).get("cdea_shift", {})
                shr, shs, d4 = [], [], []
                for row in rows.values():
                    if row.get("payoff_soft_r") not in ("", None) and row.get("payoff_hard_r") not in ("", None):
                        shr.append(float(row["payoff_soft_r"]) - float(row["payoff_hard_r"]))
                        shs.append(float(row["payoff_soft_s"]) - float(row["payoff_hard_s"]))
                    if row.get("delta_d") not in ("", None) and row.get("delta_d_translated") not in ("", None):
                        d4.append(float(row["delta_d"]) - float(row["delta_d_translated"]))
                if not shr:
                    lines.append(f"| {dataset} | {backbone} | {seed} | n/a | n/a | n/a | n/a | n/a |")
                    continue
                r_mean, s_mean = float(np.mean(shr)), float(np.mean(shs))
                d2 = "pass" if r_mean <= 0.5 and s_mean <= 0.5 else "fail"
                if d4:
                    d4_mean = float(np.mean(d4))
                    d4_label = "pass" if d4_mean > 0 else "fail"
                    d4_text = f"{d4_mean:+.3f}"
                else:
                    d4_label, d4_text = "n/a", "n/a"
                lines.append(
                    f"| {dataset} | {backbone} | {seed} | {r_mean:+.3f} | {s_mean:+.3f} | {d2} | {d4_text} | {d4_label} |"
                )
    return lines


def floor_table(loaded, root: Path, seeds: range) -> list[str]:
    lines = [
        "Method row minus `random_floor` at area 5 percent, finished confirmatory seeds pooled. "
        "This is a sanity check. It is not a claim in the plan.",
        "",
        "| Dataset | Backbone | Seeds | Method row | TC − random floor | ΔD − random floor |",
        "|---|---|---|---|---|---|",
    ]
    for dataset in DATASETS:
        for backbone in BACKBONES:
            done = finished_seeds(root, dataset, backbone, seeds)
            if not done:
                continue
            block = claim_block(loaded, dataset, backbone, done)
            method = block["method"]
            if method is None:
                continue
            tc = pool_pair(loaded, dataset, backbone, done, method, "random_floor", "tc")
            dd = pool_pair(loaded, dataset, backbone, done, method, "random_floor", "delta_d")
            lines.append(
                f"| {dataset} | {backbone} | {','.join(map(str, done))} | {method} | {line(tc)} | {line(dd)} |"
            )
    return lines


def spc_methods_table(loaded, root: Path, seeds: range) -> list[str]:
    lines = [
        "Planted-patch `SPC@5%` of every core method. The claim reports the method row. "
        "The other rows show whether a higher mass score belongs to a comparator.",
        "",
        "| Backbone | Seeds | Method | Mean SPC |",
        "|---|---|---|---|",
    ]
    for backbone in BACKBONES:
        done = finished_seeds(root, "planted_patch", backbone, seeds)
        if not done:
            continue
        for method in CORE:
            mean = pool_mean(loaded, "planted_patch", backbone, done, method, "spc")
            lines.append(f"| {backbone} | {','.join(map(str, done))} | {method} | {mean} |")
    return lines


def reading(loaded, root: Path) -> list[str]:
    """Qualitative reading. Counts come from the same claim function as the tables."""
    lines = []
    per_seed = []
    for dataset in DATASETS:
        for backbone in BACKBONES:
            for seed in finished_seeds(root, dataset, backbone, CONFIRM_SEEDS):
                per_seed.append((dataset, backbone, seed, claim_block(loaded, dataset, backbone, [seed])))
    search_cells = [f"{d} {b} seed {s}" for d, b, s, block in per_seed if block["framing"] == "search ahead"]
    t_hold = []
    t_fail = []
    d_behind = []
    for dataset, backbone, seed, block in per_seed:
        label = f"{dataset} {backbone} seed {seed}"
        status = block["external"].get(("tc", "attribution_difference"), {})
        if status.get("relation") == "ahead":
            t_hold.append(label)
        else:
            t_fail.append(label)
        deletion = block["external"].get(("delta_d", "gap_attribution"), {})
        if deletion.get("relation") == "behind":
            d_behind.append(label)

    groups = []
    for dataset in DATASETS:
        for backbone in BACKBONES:
            done = finished_seeds(root, dataset, backbone, CONFIRM_SEEDS)
            if done:
                groups.append((dataset, backbone, done, claim_block(loaded, dataset, backbone, done)))
    search_groups = [f"{d} {b} (seeds {','.join(map(str, done))})"
                     for d, b, done, block in groups if block["framing"] == "search ahead"]
    assign_kept = [f"{d} {b}" for d, b, done, block in groups if block["framing"] != "search ahead"]

    lines.append(
        f"Finished confirmatory cells: {len(per_seed)}. "
        f"The search is the headline on {len(search_cells)} of those cells: "
        + (", ".join(search_cells) if search_cells else "none")
        + "."
    )
    lines.append(
        f"Pooled over the finished confirmatory seeds of each group, the search is the headline on "
        f"{len(search_groups)} of {len(groups)} dataset-backbone groups: "
        + (", ".join(search_groups) if search_groups else "none")
        + "."
    )
    lines.append(
        "On the pooled confirmatory groups the assignment stays the method row on: "
        + (", ".join(assign_kept) if assign_kept else "none")
        + "."
    )
    lines.append(
        f"The transplant claim, method-row TC minus attribution difference ahead of 0, holds on "
        f"{len(t_hold)} of {len(per_seed)} finished confirmatory cells."
        + ("" if not t_fail else " It does not hold on: " + ", ".join(t_fail) + ".")
    )
    lines.append(
        "The deletion reading against gap attribution is behind on: "
        + (", ".join(d_behind) if d_behind else "none of the finished confirmatory cells")
        + ". The plan reports that comparison. A loss there leaves F and T unchanged."
    )
    floor_tc_fail = []
    floor_dd_fail = []
    for dataset, backbone, done, block in groups:
        method = block["method"]
        if method is None:
            continue
        tc = pool_pair(loaded, dataset, backbone, done, method, "random_floor", "tc")
        dd = pool_pair(loaded, dataset, backbone, done, method, "random_floor", "delta_d")
        label = f"{dataset} {backbone}"
        if tc.get("relation") != "ahead":
            floor_tc_fail.append(label)
        if dd.get("relation") != "ahead":
            floor_dd_fail.append(f"{label} ({dd.get('relation')})")
    lines.append(
        "Against the random floor on TC, the method row is ahead on every finished confirmatory group."
        if not floor_tc_fail
        else "Against the random floor on TC, the method row is not ahead on: " + ", ".join(floor_tc_fail) + "."
    )
    lines.append(
        "Against the random floor on ΔD, the method row is not ahead on: "
        + (", ".join(floor_dd_fail) if floor_dd_fail else "none of the finished confirmatory groups")
        + "."
    )
    missing = missing_cells(root, CONFIRM_SEEDS)
    if missing:
        lines.append(
            "These confirmatory cells are absent from the tables: " + "; ".join(missing) + "."
        )
    else:
        lines.append("Confirmatory seeds 1–3 are complete on every dataset and backbone.")
    if summary_of(root, "stanford_dogs", "resnet50", 0) is None:
        lines.append("Stanford Dogs ResNet-50 seed 0 is absent from the development read.")
    return lines


def stamp_line() -> str:
    sample = None
    for dataset in DATASETS:
        for backbone in BACKBONES:
            for seed in range(0, 5):
                sample = summary_of(VAL, dataset, backbone, seed)
                if sample is not None:
                    break
            if sample is not None:
                break
        if sample is not None:
            break
    if sample is None:
        return "No finished val summary at the current stamp."
    return (
        f"Records counted here carry method hash `{sample['method_code_hash']}` "
        f"and knobs hash `{sample['knobs_hash']}`, model source `{sample.get('model_source')}`."
    )


def prose(generated: str) -> str:
    return f"""# Shift paper notes

These notes are the working source for a 6-page IEEE paper on the shift game. They are not the paper. Result tables in this file are written by `scripts/shift_paper_notes.py` from `shift.csv.gz`. Do not copy a number into the paper by hand. Regenerate the file, then read the number from the regenerated table.

Generated at `{generated}` UTC. {stamp_line()}

The evaluation plan is `docs/paper/SHIFT_EVAL_PLAN.md`. It was frozen on 2026-12-26, tag `shift-eval-plan-frozen`. That file is not edited after the freeze. Seed 0 is the development read that motivated the claim split. Seeds 1–3 are the confirmatory val read, stamp `7594e1bc`. Seed 4 val was stopped on 2026-12-25 and is not the confirmation. Stanford Dogs stays in the confirmatory val read and is left out of this test read.

The held-out test read is in progress. Paper test records are `results/paper/cells/test/shift/` at stamp `9e577f3d` only. The ImageNet-9 test loader now reads `bg_challenge`. The seven cells at `7594e1bc` are archived and do not count. A finished test cell below is a partial read. It is not the paper test table until all 40 cells finish. On the test read the method row is the row that framing selected on the confirmatory val cells of that dataset and backbone. The test read does not re-select the method row.

## 1. Question

A classifier is shown the same image in more than one environment. On Waterbirds the bird is fixed and the background changes. The paper asks two questions of that prediction.

- Robust evidence: which units does the prediction still need in every environment?
- Shortcut evidence: which units explain why the prediction changes between environments?

The output is two masks, `R` and `S`, on the cell grid. A unit is given to at most one of them. Each mask has area `a`. The primary area is 5 percent. Areas 10 and 25 percent are reported beside it.

The method explains the model's log-odds. The scores are interventions on that model. Agreement with a dataset label is a separate quantity. Planted-patch mass is reported as a construction check.

## 2. Method

The score is the log-odds of the class predicted on the in-distribution image, `m(x) = z_y(x) - logsumexp_{{j ≠ y}} z_j(x)`. `E` is every environment. `E'` is every environment other than the in-distribution one. `g_e = m(x_id) - m(x_e)`.

The robust payoff is a deletion, worst case over environments:

`u_R(A_R) = min_{{e ∈ E}} [ m(x_e) - m(x_e with A_R deleted) ]`.

The shortcut payoff is a transplant. Units of `A_S` are copied from `x_e` into `x_id`, and the payoff is the mean over `e` in `E'` of the gap that copy closes:

`x_id` with `A_S` copied from `x_e` is `(1 - T_δ Ã_S) ⊙ x_id + T_δ Ã_S ⊙ x_e`, and

`u_S(A_S) = mean_{{e ∈ E'}} [ |g_e| - |m(x_id with A_S copied from x_e) - m(x_e)| ]`.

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

"""


def mean_pair(loaded, dataset, backbone, seeds, left, right, metric, area=AREA) -> float | None:
    parts = []
    for seed in seeds:
        methods = loaded.get((dataset, backbone, seed, area), {})
        if left not in methods or right not in methods:
            return None
        diff = _paired(methods[left], methods[right], metric)
        if diff.size == 0:
            return None
        parts.append(diff)
    if not parts:
        return None
    return float(np.mean(np.concatenate(parts)))


def family_s_table(loaded, root: Path) -> list[str]:
    """Family S: Wilcoxon over the five ResNet-50 datasets, confirmatory seeds."""
    lines = [
        "Family S averages the paired transplant difference over seeds 1–3 inside each ResNet-50 dataset, "
        "then applies the two-sided Wilcoxon signed-rank test across the five datasets. "
        "With five datasets the smallest two-sided p is 0.0625, so this check cannot reject at 0.05. "
        "It does not gate claim T.",
        "",
        "| Comparison | Wins | Median difference | Wilcoxon p | n |",
        "|---|---|---|---|---|",
    ]
    means = []
    for other in ("attribution_difference", "gap_attribution"):
        diffs = []
        labels = []
        for dataset in DATASETS:
            done = finished_seeds(root, dataset, "resnet50", CONFIRM_SEEDS)
            if list(done) != list(CONFIRM_SEEDS):
                return [
                    "Family S is incomplete. A ResNet-50 confirmatory seed is missing.",
                ]
            block = claim_block(loaded, dataset, "resnet50", done)
            method = block["method"]
            if method is None:
                return ["Family S is incomplete. A method row is missing."]
            value = mean_pair(loaded, dataset, "resnet50", done, method, other, "tc")
            if value is None:
                return ["Family S is incomplete. A transplant comparison is missing."]
            diffs.append(value)
            labels.append(dataset)
        wins = sum(1 for value in diffs if value > 0)
        test = wilcoxon_signed_rank(diffs)
        median = float(np.median(diffs))
        lines.append(
            f"| method row TC − {other} | {wins}/5 | {median:.2f} | {test['p']:.4f} | {int(test['n'])} |"
        )
        means.append(
            f"Dataset means against {other}: "
            + ", ".join(f"{name} {value:.2f}" for name, value in zip(labels, diffs))
            + "."
        )
    lines.append("")
    lines.extend(means)
    return lines


def val_method_row(val_loaded, dataset: str, backbone: str) -> str | None:
    """The method row the confirmatory val read selected. Test does not re-select it."""
    done = finished_seeds(VAL, dataset, backbone, CONFIRM_SEEDS)
    if list(done) != list(CONFIRM_SEEDS):
        return None
    return claim_block(val_loaded, dataset, backbone, done)["method"]


def test_inventory() -> list[str]:
    lines = ["| Dataset | Backbone | Seeds finished | n |", "|---|---|---|---|"]
    for dataset in TEST_DATASETS:
        for backbone in BACKBONES:
            done = finished_seeds(VAL, dataset, backbone, TEST_SEEDS, "test", TEST_HASH)
            n = 200 if backbone == "resnet50" else 64
            if done:
                meta = summary_of(VAL, dataset, backbone, done[0], "test", TEST_HASH)
                if meta is not None and meta.get("n") is not None:
                    n = int(meta["n"])
            label = ", ".join(str(s) for s in done) if done else "none"
            lines.append(f"| {dataset} | {backbone} | {label} | {n} |")
    return lines


def test_claim_table(test_loaded, val_loaded) -> list[str]:
    lines = [
        "### Finished test cells, area 5 percent",
        "",
        "This table is a partial held-out read. It is not the paper test table until all 40 cells finish. "
        "The method row is the confirmatory val row for that dataset and backbone. "
        "Test framing is reported and does not change that row.",
        "",
        "| Dataset | Backbone | Seed | Val method row | Test framing | Search − assign, TC | Search − assign, ΔD | "
        "Method-row TC − attribution difference | Method-row TC − gap attribution | Method-row ΔD − gap attribution |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for dataset in TEST_DATASETS:
        for backbone in BACKBONES:
            method = val_method_row(val_loaded, dataset, backbone)
            for seed in finished_seeds(VAL, dataset, backbone, TEST_SEEDS, "test", TEST_HASH):
                block = claim_block(test_loaded, dataset, backbone, [seed])
                if method is None:
                    t = g = d = "missing"
                    row = "missing"
                else:
                    row = method
                    t = line(pool_pair(test_loaded, dataset, backbone, [seed], method, "attribution_difference", "tc"))
                    g = line(pool_pair(test_loaded, dataset, backbone, [seed], method, "gap_attribution", "tc"))
                    d = line(pool_pair(test_loaded, dataset, backbone, [seed], method, "gap_attribution", "delta_d"))
                lines.append(
                    f"| {dataset} | {backbone} | {seed} | {row} | {block['framing']} | "
                    f"{line(block['tc'])} | {line(block['delta_d'])} | {t} | {g} | {d} |"
                )
    return lines


def main() -> None:
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    val = load_shift_records(VAL, "val", HASH)
    gate = load_shift_records(GATE, "val", HASH)
    test = load_shift_records(VAL, "test", TEST_HASH)
    parts = [prose(generated)]
    parts.append("Development val cells, seed 0. Stanford Dogs ResNet-50 seed 0 is absent.\n")
    parts.extend(inventory(VAL, range(0, 1)))
    parts.append("\nConfirmatory val cells, seeds 1–3. A missing seed is a cell that has not finished.\n")
    parts.extend(inventory(VAL, CONFIRM_SEEDS))
    missing = missing_cells(VAL, range(0, 1)) + missing_cells(VAL, CONFIRM_SEEDS)
    parts.append("\nMissing development or confirmatory val cells at this stamp:\n")
    if missing:
        parts.extend(f"- {item}" for item in missing)
    else:
        parts.append("- none")
    left_out = []
    for dataset in DATASETS:
        for backbone in BACKBONES:
            if summary_of(VAL, dataset, backbone, 4) is not None:
                left_out.append(f"{dataset} {backbone} seed 4 finished and is not the confirmation")
            else:
                left_out.append(f"{dataset} {backbone} seed 4 left out")
    parts.append("\nSeed 4 val, stopped 2026-12-25:\n")
    parts.extend(f"- {item}" for item in left_out)
    parts.append("\nHeld-out test cells at `9e577f3d`. Stanford Dogs is left out. A missing seed has not finished.\n")
    parts.extend(test_inventory())
    missing_test = []
    for dataset in TEST_DATASETS:
        for backbone in BACKBONES:
            for seed in TEST_SEEDS:
                if summary_of(VAL, dataset, backbone, seed, "test", TEST_HASH) is None:
                    missing_test.append(f"{dataset} {backbone} seed {seed}")
    parts.append("\nMissing test cells at `9e577f3d`:\n")
    if missing_test:
        parts.extend(f"- {item}" for item in missing_test)
    else:
        parts.append("- none")
    parts.append("\n## 6. Confirmatory claims, one cell at a time\n")
    parts.append(
        "This is the claim unit in the plan. A cell whose seed is missing is omitted.\n"
    )
    parts.extend(per_seed_table(val, VAL, CONFIRM_SEEDS, "Finished confirmatory cells, area 5 percent"))
    parts.append("\n## 7. Confirmatory claims, seeds 1–3 pooled\n")
    parts.append(
        "This pool is the confirmatory val summary. Seeds 1–3 are complete on every dataset and backbone.\n"
    )
    parts.extend(claim_table(val, VAL, CONFIRM_SEEDS, "Seeds 1–3 pooled, area 5 percent"))
    parts.append("\n## 7b. Family S, ResNet-50, seeds 1–3\n")
    parts.extend(family_s_table(val, VAL))
    parts.append("\n## 8. Development claims\n")
    parts.append(
        "Seed 0 motivated the claim split. These rows are not a confirmation.\n"
    )
    parts.extend(per_seed_table(val, VAL, range(0, 1), "Seed 0 cells, area 5 percent"))
    parts.append("")
    parts.extend(claim_table(val, VAL, range(0, 1), "Seed 0, area 5 percent"))
    parts.append("\n## 9. Gate cells\n")
    parts.append(
        "Waterbirds and planted-patch, ResNet-50, seeds 0 and 1, 64 images, area 5 percent. "
        "These cells are the development gate, not the confirmatory val read. The plan pools the two gate seeds.\n"
    )
    parts.extend(claim_table(gate, GATE, range(0, 2), "Gate, seeds 0 and 1 pooled, area 5 percent", unit="gate"))
    parts.append("\n## 10. Method means, confirmatory seeds, area 5 percent\n")
    parts.extend(means_table(val, VAL, CONFIRM_SEEDS, 0.05))
    parts.append("\n## 11. Method means, seed 0, area 5 percent\n")
    parts.extend(means_table(val, VAL, range(0, 1), 0.05))
    parts.append("\n## 12. Other areas, confirmatory seeds\n")
    parts.append(
        "Areas 10 and 25 percent are reported. They are not a repair of the 5 percent comparison. "
        "A search-ahead label at 25 percent does not change the 5 percent method row.\n"
    )
    parts.extend(area_table(val, VAL, CONFIRM_SEEDS, 0.10, "10"))
    parts.append("")
    parts.extend(area_table(val, VAL, CONFIRM_SEEDS, 0.25, "25"))
    parts.append("\n## 13. Ablations\n")
    parts.append("Confirmatory seeds that have finished, then seed 0.\n")
    parts.extend(ablation_table(val, VAL, CONFIRM_SEEDS))
    parts.append("")
    parts.extend(ablation_table(val, VAL, range(0, 1)))
    parts.append("\n## 14. Search diagnostics\n")
    parts.append(
        "`same_as_init` is the share of images whose final top cells equal the step-0 plan's top cells. "
        "That is D9. It is not the same bit as the keep-assignment test, which compares payoffs. "
        "`overshoot_share` is the share of the transplant payoff that comes from crossing past the other environment's score. "
        "That is D3. Both are defined for `cdea_shift` only.\n"
    )
    parts.append("Confirmatory seeds:\n")
    parts.extend(diagnostic_lines(val, VAL, CONFIRM_SEEDS))
    parts.append("\nSeed 0:\n")
    parts.extend(diagnostic_lines(val, VAL, range(0, 1)))
    parts.append("\n## 15. Construction masses, confirmatory seeds\n")
    parts.extend(mass_table(val, VAL, CONFIRM_SEEDS))
    parts.append("\n## 16. Runtime and failed rows, confirmatory seeds\n")
    parts.extend(runtime_table(val, VAL, CONFIRM_SEEDS))
    parts.append("\n## 17. Model accuracy on the scored val images\n")
    parts.extend(accuracy_table(val, VAL, CONFIRM_SEEDS, "Confirmatory seeds"))
    parts.append("")
    parts.extend(accuracy_table(val, VAL, range(0, 1), "Seed 0"))
    parts.append("\n## 18. Degenerate checks D2 and D4\n")
    parts.append(
        "These checks are computed from the stored records. D1 and D5 are asserted inside Sinkhorn and are not stored per image.\n"
    )
    parts.extend(d2_d4_table(val, VAL, CONFIRM_SEEDS, "Confirmatory val cells"))
    parts.append("")
    parts.extend(d2_d4_table(val, VAL, range(0, 1), "Seed 0 val cells"))
    parts.append("")
    parts.extend(d2_d4_table(gate, GATE, range(0, 2), "Gate cells"))
    parts.append("\n## 19. Random-floor sanity check, confirmatory seeds\n")
    parts.extend(floor_table(val, VAL, CONFIRM_SEEDS))
    parts.append("\n## 20. Planted-patch SPC of every core method\n")
    parts.extend(spc_methods_table(val, VAL, CONFIRM_SEEDS))
    parts.append("\nSeed 0:\n")
    parts.extend(spc_methods_table(val, VAL, range(0, 1)))
    parts.append("\n## 21. What the finished confirmatory cells say\n")
    parts.extend(reading(val, VAL))
    parts.append("\n## 21b. Partial held-out test read\n")
    parts.append(
        "Finished test cells only. The queue is still running. "
        "Do not take a paper test number from this section until the missing-cell list in section 5 is empty.\n"
    )
    parts.extend(test_claim_table(test, val))
    parts.append("""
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
""")
    OUT.write_text("\n".join(parts) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
