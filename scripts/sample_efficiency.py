"""How fast does each reward learn? Validation cost against training steps, from train logs.

Example (PowerShell, one line; logs in the SAME seed order in every arm):
    python -u -m scripts.sample_efficiency
        --arm hybrid runs\\train_M0Hw2k_n50_s99.log runs\\train_M0Hw2k_n50_s42.log ...
        --arm sampled runs\\train_M0Sw2k_n50_s99.log runs\\train_M0Sw2k_n50_s42.log ...
        --out runs\\sample_efficiency_n50

Offline: reads the "[eval] step ..." lines that train_stoch writes, nothing else.
The FIRST arm is the reference for paired comparisons; runs are paired by position.

For every run it reports:
  * steps to level L: the first evaluation step whose validation cost is <= L
    (one value per --levels entry; "never" if the run does not reach it);
  * area under the curve: the time-average of validation cost over the evaluated
    steps (trapezoidal rule), lower = learned faster and/or better;
  * the late rate at --early-step (how far the policy is from untrained behaviour).

A run counts as failed by the rule fixed on 26 Dec: validation cost > --fail-cost at
--fail-step and not lower by at least --fail-drop at --fail-step + --fail-gap. Failed
runs are listed and excluded from summaries and pairs, never replaced.

Caveat: validation in train_stoch is hindsight-type (optimistic). These curves describe
the learning speed seen in training; a claim about deployable cost needs the
planned-distance evaluation of intermediate checkpoints (steps 2,500 / 5,000 / 7,500).

Outputs: <out>.log (console copy) and <out>.json.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

EVAL_LINE = re.compile(
    r"\[eval\] step\s+(\d+) \| val_cost ([\d.]+) "
    r"\(dist ([\d.]+) tard ([\d.]+) late ([\d.]+)\)"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Learning speed per reward, from train logs")
    p.add_argument("--arm", nargs="+", action="append", required=True,
                   metavar=("NAME", "LOG"),
                   help="a name then one train log per seed (same seed order in every arm)")
    p.add_argument("--levels", type=float, nargs="+", default=[22.0, 21.0, 20.0, 19.5])
    p.add_argument("--early-step", type=int, default=1000)
    p.add_argument("--fail-cost", type=float, default=45.0)
    p.add_argument("--fail-step", type=int, default=2500)
    p.add_argument("--fail-gap", type=int, default=500)
    p.add_argument("--fail-drop", type=float, default=1.0)
    p.add_argument("--out", type=str, default="runs/sample_efficiency")
    return p.parse_args()


def read_text(path: Path) -> str:
    """Read a log written by Tee-Object (UTF-16) or by Kaggle (UTF-8)."""
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff") or b"\x00" in raw[:200]:
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8", errors="replace")


def read_curve(path: Path) -> list[dict[str, float]]:
    """Every evaluation of one run: step, val cost, distance, tardiness, late rate."""
    curve = []
    for line in read_text(path).splitlines():
        m = EVAL_LINE.search(line)
        if m:
            step, cost, dist, tard, late = m.groups()
            curve.append({"step": int(step), "cost": float(cost), "dist": float(dist),
                          "tard": float(tard), "late": float(late)})
    if not curve:
        raise ValueError(f"no '[eval] step' lines in {path}")
    return curve


def value_at(curve: list[dict[str, float]], step: int, key: str = "cost") -> float | None:
    for point in curve:
        if point["step"] == step:
            return point[key]
    return None


def failed(curve: list[dict[str, float]], args: argparse.Namespace) -> bool:
    a = value_at(curve, args.fail_step)
    b = value_at(curve, args.fail_step + args.fail_gap)
    if a is None or b is None:
        raise ValueError(f"no evaluation at step {args.fail_step} or "
                         f"{args.fail_step + args.fail_gap}: cannot apply the failure rule")
    return a > args.fail_cost and not (b <= a - args.fail_drop)


def steps_to(curve: list[dict[str, float]], level: float) -> int | None:
    for point in curve:
        if point["cost"] <= level:
            return point["step"]
    return None


def area(curve: list[dict[str, float]]) -> float:
    """Time-average of validation cost over [first step, last step], trapezoidal rule."""
    total = 0.0
    for p0, p1 in zip(curve, curve[1:]):
        total += 0.5 * (p0["cost"] + p1["cost"]) * (p1["step"] - p0["step"])
    span = curve[-1]["step"] - curve[0]["step"]
    return total / span if span > 0 else curve[0]["cost"]


def fmt_steps(s: int | None) -> str:
    return "never" if s is None else str(s)


def median_steps(values: list[int | None]) -> str:
    """Median that treats "never" as larger than any step (it is a censored value)."""
    big = float("inf")
    xs = sorted(big if v is None else v for v in values)
    if not xs:
        return "-"
    m = statistics.median(xs)
    return "never" if m == big else f"{m:g}"


class Tee:
    def __init__(self, path: Path) -> None:
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, text: str) -> None:
        self.stdout.write(text)
        self.file.write(text)

    def flush(self) -> None:
        self.stdout.flush()
        self.file.flush()


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(Path(f"{out}.log"))
    print("command:", " ".join(sys.argv))

    arms: list[tuple[str, list[dict]]] = []
    for spec in args.arm:
        if len(spec) < 2:
            raise ValueError(f"--arm needs a name and at least one log, got {spec}")
        runs = []
        for log in spec[1:]:
            curve = read_curve(Path(log))
            runs.append({"log": Path(log).name, "curve": curve, "failed": failed(curve, args),
                         "steps_to": {str(l): steps_to(curve, l) for l in args.levels},
                         "area": area(curve),
                         "early_late": value_at(curve, args.early_step, "late"),
                         "last": curve[-1]["cost"]})
        arms.append((spec[0], runs))
    if len({len(r) for _, r in arms}) != 1:
        raise ValueError("every arm must have the same number of logs (paired by position)")

    print("\n1. PER RUN  (steps to reach a validation cost <= level; area = time-average "
          "of validation cost; lower is faster)")
    head = (f"{'arm':>9} {'pos':>3} {'log':>30} {'status':>7} "
            + " ".join(f"{'<=' + format(l, 'g'):>7}" for l in args.levels)
            + f" {'area':>8} {'late@' + str(args.early_step):>10} {'last':>8}")
    print(head)
    print("-" * len(head))
    for name, runs in arms:
        for i, r in enumerate(runs):
            late = "-" if r["early_late"] is None else f"{r['early_late']:.2f}"
            print(f"{name:>9} {i + 1:>3} {r['log']:>30} {'FAILED' if r['failed'] else 'ok':>7} "
                  + " ".join(f"{fmt_steps(r['steps_to'][str(l)]):>7}" for l in args.levels)
                  + f" {r['area']:>8.4f} {late:>10} {r['last']:>8.4f}")

    print("\n2. PER ARM, healthy runs only  (median steps; 'never' counts as larger than "
          "any step)")
    head = (f"{'arm':>9} {'healthy':>8} "
            + " ".join(f"{'<=' + format(l, 'g'):>7}" for l in args.levels)
            + f" {'mean area':>10}")
    print(head)
    print("-" * len(head))
    summary: dict = {"levels": args.levels, "arms": {}}
    for name, runs in arms:
        ok = [r for r in runs if not r["failed"]]
        meds = {str(l): median_steps([r["steps_to"][str(l)] for r in ok]) for l in args.levels}
        mean_area = statistics.fmean(r["area"] for r in ok) if ok else float("nan")
        print(f"{name:>9} {len(ok):>4}/{len(runs):<3} "
              + " ".join(f"{meds[str(l)]:>7}" for l in args.levels) + f" {mean_area:>10.4f}")
        summary["arms"][name] = {
            "healthy": len(ok), "runs": len(runs), "median_steps_to": meds,
            "mean_area": mean_area,
            "per_run": [{k: r[k] for k in ("log", "failed", "steps_to", "area",
                                            "early_late", "last")} for r in runs],
        }

    ref_name, ref_runs = arms[0]
    if len(arms) > 1:
        print(f"\n3. PAIRED BY POSITION, each arm vs {ref_name}  (pairs where both runs are "
              f"healthy; area diff < 0 = arm learns faster than {ref_name})")
        summary["pairs"] = {}
        for name, runs in arms[1:]:
            pairs = [(a, b) for a, b in zip(runs, ref_runs)
                     if not a["failed"] and not b["failed"]]
            diffs = [a["area"] - b["area"] for a, b in pairs]
            agree = bool(diffs) and (all(d < 0 for d in diffs) or all(d > 0 for d in diffs))
            print(f"{name:>9} - {ref_name}: {len(pairs)} pairs | area diff per pair "
                  + " ".join(f"{d:+.4f}" for d in diffs)
                  + (f" | mean {statistics.fmean(diffs):+.4f}" if diffs else "")
                  + f" | all agree: {'yes' if agree else 'NO'}")
            for l in args.levels:
                ratios = []
                for a, b in pairs:
                    sa, sb = a["steps_to"][str(l)], b["steps_to"][str(l)]
                    ratios.append("n/a" if sa is None or sb is None else f"{sa / sb:.2f}")
                print(f"{'':>9}   steps-to-{l:g} ratio ({name}/{ref_name}) per pair: "
                      + " ".join(ratios))
            summary["pairs"][name] = {"area_diff": diffs, "all_agree": agree}

    with open(f"{out}.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\n  wrote {out}.json")


if __name__ == "__main__":
    main()