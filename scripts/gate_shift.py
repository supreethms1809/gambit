"""Shift claim read-out (SHIFT_EVAL_PLAN.md).

Cells: Waterbirds and planted-patch val, ResNet-50, seeds 0 and 1, n = 64,
are the pooled gate. A ``--records`` root that holds the val cells is read
one cell at a time. Does not launch cells unless ``--run`` is passed.

The paper row is the assignment. The search is the headline on a cell only
when it is ahead of the assignment on both TC and ΔD at 5%. Ahead means the
95% bootstrap interval of the paired difference is above 0. A loss to gap
attribution on ΔD is printed as the deletion reading and does not fail the
transplant claim. Fast-knob rows are dropped on load.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from analysis.stats import bootstrap_mean_ci  # noqa: E402

DATASETS = ("waterbirds", "planted_patch")
SEEDS = (0, 1)
SCORES = ("delta_d", "rn", "pur_r", "pur_s", "role_sep", "tc", "spc")
COMPARATORS = (
    ("gap_attribution", "path-integrated first-order shortcut"),
    ("attribution_difference", "per-environment attribution difference"),
    ("shift_assign", "additive per-cell LP assignment"),
)
READOUT = (
    "Read-out: framing is cdea_shift minus shift_assign on TC and ΔD at 5%. "
    "The method row is the search only when both are ahead; otherwise it is the assignment. "
    "Transplant is that row minus attribution difference on TC. "
    "Deletion against gap attribution is reported and is not a stop."
)
STOP = (
    "Ahead: the paired difference, images paired by index, has its 95% bootstrap "
    "interval above 0 (4000 resamples, seed 0). Behind: the interval is below 0. "
    "Level: the interval covers 0. On the gate cells, seeds 0 and 1 are pooled."
)
GATE_AREA = 0.05
GATE_BACKBONE = "resnet50"
SEARCH = "cdea_shift"
ASSIGNMENT = "shift_assign"
EXTERNAL = ("attribution_difference", "gap_attribution")


def cells() -> list[dict]:
    return [
        {"dataset": dataset, "backbone": "resnet50", "seed": seed, "split": "val", "n": 64}
        for dataset in DATASETS
        for seed in SEEDS
    ]


def _value(row: dict, key: str) -> float:
    raw = row.get(key, "")
    return float(raw) if raw not in ("", None) else float("nan")


def load_shift_records(root: Path, split: str = "val", expect_hash: str | None = None) -> dict:
    loaded: dict = defaultdict(lambda: defaultdict(dict))
    for path in sorted(root.glob(f"{split}/shift/*/*/seed*/shift.csv.gz")):
        parts = path.parts
        dataset, backbone, seed_part = parts[-4], parts[-3], parts[-2]
        seed = int(seed_part.replace("seed", ""))
        with gzip.open(path, "rt", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("fast", "0") == "1":
                    continue
                if expect_hash and not row.get("method_code_hash", "").startswith(expect_hash):
                    continue
                key = (row.get("dataset") or dataset, row.get("backbone") or backbone,
                       int(row.get("seed", seed)), float(row["area"]))
                loaded[key][row["method"]][row["image_index"]] = row
    return loaded


def _share(rows, key: str) -> str:
    """Share of rows with ``key`` = 1, e.g. failed or constant maps scored as the random floor."""
    flags = [r.get(key) == "1" for r in rows if r.get(key) not in ("", None)]
    return f"{np.mean(flags):7.2f}" if flags else "    n/a"


def _paired(a: dict, b: dict, key: str) -> np.ndarray:
    common = sorted(set(a) & set(b))
    diff = np.array([_value(a[i], key) - _value(b[i], key) for i in common], dtype=float)
    return diff[np.isfinite(diff)]


def _fmt(values: np.ndarray) -> str:
    if values.size == 0:
        return "n/a"
    low, high = bootstrap_mean_ci(values, n_boot=4000, seed=0)
    return f"{values.mean():+.2f} [{low:+.2f}, {high:+.2f}] n={values.size}"


def report_shift_cells(loaded: dict, cdea: str = "cdea_shift") -> None:
    for (dataset, backbone, seed, area), methods in sorted(loaded.items()):
        print(f"\n{dataset} {backbone} seed{seed}  area {area:g}")
        print(f"  {'method':34s}" + "".join(f"{s:>9s}" for s in SCORES) + "     n   failed  constant")
        for method, rows in sorted(methods.items()):
            means = []
            for score in SCORES:
                values = np.array([_value(r, score) for r in rows.values()], dtype=float)
                values = values[np.isfinite(values)]
                means.append(f"{values.mean():9.2f}" if values.size else "      n/a")
            print(f"  {method:34s}" + "".join(means) + f"  {len(rows):4d}"
                  f"  {_share(rows.values(), 'failed_row')}  {_share(rows.values(), 'constant_row')}")
        if cdea not in methods:
            continue
        for other, title in COMPARATORS:
            if other not in methods:
                continue
            print(f"  {cdea} - {other} ({title}):")
            for metric in ("tc", "delta_d", "rn", "pur_r", "pur_s", "spc"):
                diff = _paired(methods[cdea], methods[other], metric)
                if diff.size:
                    print(f"    {metric:8s} {_fmt(diff)}")


def _status(diff: np.ndarray) -> dict:
    """Relation of a paired difference to 0. Ahead only when the interval is above 0."""
    if diff.size == 0:
        return {"missing": True, "relation": "missing", "ahead": False}
    low, high = bootstrap_mean_ci(diff, n_boot=4000, seed=0)
    if low > 0:
        relation = "ahead"
    elif high < 0:
        relation = "behind"
    else:
        relation = "level"
    return {
        "missing": False,
        "mean": float(diff.mean()),
        "low": float(low),
        "high": float(high),
        "n": int(diff.size),
        "relation": relation,
        "ahead": relation == "ahead",
    }


def framing_of(tc: dict, delta_d: dict) -> str:
    """F in SHIFT_EVAL_PLAN.md. The search is the headline only when both metrics are ahead."""
    if tc.get("missing") or delta_d.get("missing"):
        return "incomplete"
    pair = (tc["relation"], delta_d["relation"])
    if pair == ("ahead", "ahead"):
        return "search ahead"
    if pair == ("behind", "behind"):
        return "search behind"
    if pair == ("level", "level"):
        return "assignment"
    return "mixed"


def paper_method(framing: str) -> str | None:
    """The search is the method row only when framing is ``search ahead``."""
    if framing == "search ahead":
        return SEARCH
    if framing in ("assignment", "mixed", "search behind"):
        return ASSIGNMENT
    return None


def _fmt_status(status: dict) -> str:
    if status["missing"]:
        return "missing"
    return (f"{status['mean']:+.2f} [{status['low']:+.2f}, {status['high']:+.2f}] "
            f"n={status['n']}  {status['relation']}")


def _one_pair(methods: dict, left: str, right: str, metric: str) -> dict:
    if left not in methods or right not in methods:
        return {"missing": True, "relation": "missing", "ahead": False}
    return _status(_paired(methods[left], methods[right], metric))


def cell_claim(methods: dict) -> dict:
    """Framing, the method row, and the transplant and deletion comparisons for one cell."""
    tc = _one_pair(methods, SEARCH, ASSIGNMENT, "tc")
    delta_d = _one_pair(methods, SEARCH, ASSIGNMENT, "delta_d")
    framing = framing_of(tc, delta_d)
    method = paper_method(framing)
    external = {}
    if method is not None:
        for other in EXTERNAL:
            external[("tc", other)] = _one_pair(methods, method, other, "tc")
            external[("delta_d", other)] = _one_pair(methods, method, other, "delta_d")
        spc_values = np.array([_value(row, "spc") for row in methods[method].values()], dtype=float)
        external[("spc", method)] = _status(spc_values[np.isfinite(spc_values)])
    return {"tc": tc, "delta_d": delta_d, "framing": framing, "method": method, "external": external}


def report_cell_claims(loaded: dict) -> None:
    """Print claim F, T and D for every cell at the primary area."""
    print(f"\nClaims at area {GATE_AREA:g}. The method row follows framing.")
    rows = [key for key in sorted(loaded) if key[3] == GATE_AREA]
    if not rows:
        print("  no cells at the primary area")
        return
    for dataset, backbone, seed, area in rows:
        claim = cell_claim(loaded[(dataset, backbone, seed, area)])
        print(f"\n{dataset} {backbone} seed{seed}  framing: {claim['framing']}")
        print(f"  tc       {SEARCH} - {ASSIGNMENT}  {_fmt_status(claim['tc'])}")
        print(f"  delta_d  {SEARCH} - {ASSIGNMENT}  {_fmt_status(claim['delta_d'])}")
        method = claim["method"]
        if method is None:
            print("  method row: incomplete")
            continue
        print(f"  method row: {method}")
        for other in EXTERNAL:
            print(f"  tc       {method} - {other}  {_fmt_status(claim['external'][('tc', other)])}")
        for other in EXTERNAL:
            print(f"  delta_d  {method} - {other}  {_fmt_status(claim['external'][('delta_d', other)])}  deletion reading")
        spc = claim["external"][("spc", method)]
        if not spc["missing"]:
            print(f"  spc      {method}  {_fmt_status(spc)}")


def pooled_pair(loaded: dict, dataset: str, left: str, right: str, metric: str) -> dict:
    """Paired difference with seeds 0 and 1 concatenated. Missing a seed is incomplete."""
    parts = []
    for seed in SEEDS:
        methods = loaded.get((dataset, GATE_BACKBONE, seed, GATE_AREA), {})
        if left not in methods or right not in methods:
            return {"missing": True, "relation": "missing", "ahead": False}
        diff = _paired(methods[left], methods[right], metric)
        if diff.size == 0:
            return {"missing": True, "relation": "missing", "ahead": False}
        parts.append(diff)
    return _status(np.concatenate(parts))


def gate_verdict(loaded: dict, cdea: str = "cdea_shift") -> dict:
    """Pooled framing on the two gate datasets.

    ``cdea`` is accepted so older callers keep working. The comparison is always
    the search against the assignment. Each dataset entry has ``framing``,
    the pooled TC and ΔD statuses, and ``ahead`` on each metric (interval above 0).
    A dataset is ``missing`` when either seed lacks the pair.
    """
    del cdea
    out = {}
    for dataset in DATASETS:
        tc = pooled_pair(loaded, dataset, SEARCH, ASSIGNMENT, "tc")
        delta_d = pooled_pair(loaded, dataset, SEARCH, ASSIGNMENT, "delta_d")
        framing = framing_of(tc, delta_d)
        out[dataset] = {
            "missing": framing == "incomplete",
            "framing": framing,
            "tc": tc,
            "delta_d": delta_d,
            "method": paper_method(framing),
            "ahead": bool(tc.get("ahead") and delta_d.get("ahead")),
        }
    return out


def report_gate(verdict: dict, cdea: str = "cdea_shift") -> str:
    """Print the pooled gate framing. Returns ``incomplete``, ``assignment``, ``search ahead``, or ``mixed``."""
    del cdea
    print(f"\nPooled gate: {SEARCH} - {ASSIGNMENT}, TC and ΔD@{GATE_AREA:g}, {GATE_BACKBONE}, seeds "
          f"{' and '.join(map(str, SEEDS))}")
    labels = []
    for dataset in DATASETS:
        result = verdict.get(dataset)
        if result is None or result["missing"]:
            print(f"  {dataset:14s} incomplete")
            labels.append("incomplete")
            continue
        print(f"  {dataset:14s} {result['framing']}")
        print(f"    tc       {_fmt_status(result['tc'])}")
        print(f"    delta_d  {_fmt_status(result['delta_d'])}")
        labels.append(result["framing"])
    if any(label == "incomplete" for label in labels):
        outcome = "incomplete"
    elif all(label == "search ahead" for label in labels):
        outcome = "search ahead"
    elif all(label == "assignment" for label in labels):
        outcome = "assignment"
    else:
        outcome = "mixed"
    print(f"  verdict: {outcome}")
    return outcome


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="score the four cells; default is a dry list")
    parser.add_argument("--fast", action="store_true", help="smoke knobs; cannot satisfy the gate")
    parser.add_argument("--records", default=None, help="read and report shift records from this root")
    parser.add_argument("--split", default="val")
    parser.add_argument("--cdea", default="cdea_shift")
    parser.add_argument("--expect-hash", default=None)
    args = parser.parse_args(argv)
    print(READOUT)
    print(STOP)
    for cell in cells():
        print(
            f"cell {cell['split']} shift {cell['dataset']} {cell['backbone']} "
            f"seed {cell['seed']} n={cell['n']}"
        )
    if args.records:
        loaded = load_shift_records(Path(args.records), args.split, args.expect_hash)
        if not loaded:
            raise SystemExit("no shift records found")
        report_shift_cells(loaded, args.cdea)
        report_cell_claims(loaded)
        report_gate(gate_verdict(loaded, args.cdea), args.cdea)
        return
    if not args.run:
        return
    from scripts.paper_run import parse, run, spec_from_args

    for cell in cells():
        argv_cell = [
            "--game", "shift",
            "--dataset", cell["dataset"],
            "--backbone", cell["backbone"],
            "--seed", str(cell["seed"]),
            "--split", cell["split"],
            "--n", str(cell["n"]),
            "--methods", "cdea_shift,shift_assign,gap_attribution,attribution_difference",
        ]
        if args.fast:
            argv_cell.append("--fast")
        print(run(spec_from_args(parse(argv_cell))))


if __name__ == "__main__":
    main()
