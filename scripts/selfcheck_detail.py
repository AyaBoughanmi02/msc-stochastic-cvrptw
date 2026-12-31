"""Where do selection_protocols and evaluate_stoch_apriori disagree? Diagnostic only.

Example (PowerShell, one line):
    python -u -m scripts.selfcheck_detail --ckpt checkpoints\\n50\\M0Aw2k_n50_s2024_last.pt
        --beta-var 0.3 2>&1 | Tee-Object -FilePath runs\\selfcheck_detail_n50.log

Runs the same comparison as selection_study's self-check (16 instances, 16 test days,
8 selection days) and prints, for every rule and quantity, the largest absolute and
relative difference and the instance where it occurs.

READING (fixed before running):
  * every relative difference below 1e-5 => float rounding (different batch shapes give
    different summation orders on a GPU); the study can run with the tolerance relaxed
    to a relative one;
  * any difference in late_count, or any cost difference above 1e-2 => a route differs
    between the two pipelines (a decision flipped, or a real bug); do not run the study.
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import torch

from src.data.cvrptw_generator import generate_cvrptw
from src.eval.apriori_selection import _slice, evaluate_stoch_apriori
from src.eval.checkpoints import load_stoch_policy
from src.eval.selection_protocols import apply_rules, collect_candidate_costs

RULES = ("hindsight", "expected", "planned_distance", "average")
KEYS = ("cost", "distance", "tardiness", "late_count")


def main() -> None:
    p = argparse.ArgumentParser(description="Detailed self-check of the selection pipelines")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--beta-var", type=float, default=0.3)
    p.add_argument("--instances", type=int, default=16)
    p.add_argument("--scenarios", type=int, default=16)
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--test-seed", type=int, default=4242)
    p.add_argument("--test-size", type=int, default=256,
                   help="instances generated before slicing, as in selection_study")
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device = torch.device(args.device)

    loaded = load_stoch_policy(args.ckpt, device)
    ref = loaded.blob
    data = generate_cvrptw(
        args.test_size, ref["n_customers"], ref["capacity"],
        service_time=ref["service_time"], shift_end=ref["shift_end"],
        tw_half_width=ref["tw_half_width"], seed=args.test_seed, device=device,
    )
    sub = _slice(data, slice(0, args.instances))
    cfg = replace(loaded.sim_cfg, beta_var=args.beta_var)
    kw = dict(tardiness_weight=float(ref["tardiness_weight"]), augment=True,
              eval_batch_size=args.eval_batch_size, scenario_seeds=tuple(range(args.scenarios)))
    old = evaluate_stoch_apriori(loaded.policy, sub, cfg, n_selection_days=8, **kw)
    cc = collect_candidate_costs(loaded.policy, sub, cfg, n_selection_days=8, **kw)
    new = apply_rules(cc, ks=(8,), ns=(), n_subsets=0)

    print(f"{args.ckpt} | n {ref['n_customers']} | beta {args.beta_var:g} | "
          f"{args.instances} instances | {args.scenarios} test days | device {device}")
    print(f"{'rule':>17} {'quantity':>11} {'max abs diff':>13} {'max rel diff':>13} "
          f"{'instance':>9} {'value':>10}")
    pairs = [(r, r) for r in RULES] + [("saa", "saa_out_K8")]
    for old_r, new_r in pairs:
        for k in KEYS:
            a = old[old_r][k].double().cpu()
            b = new[new_r][k].double().cpu()
            d = (a - b).abs()
            i = int(d.argmax())
            rel = float((d / a.abs().clamp_min(1e-12)).max())
            print(f"{old_r:>17} {k:>11} {float(d[i]):>13.3e} {rel:>13.3e} {i:>9} "
                  f"{float(a[i]):>10.4f}")


if __name__ == "__main__":
    main()