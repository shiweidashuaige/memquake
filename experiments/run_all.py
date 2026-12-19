"""One-command MemQuake experiment pipeline.

Runs the full grid (clean baselines, fault impact ranking, dose-response
curves, policy robustness matrix, defense coverage map), writes JSON
results plus a Markdown report and SVG charts into results/.

Usage:  python experiments/run_all.py [--quick] [--users N] [--seed S]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memquake.agent import run_scenario                     # noqa: E402
from memquake.faults import FAULTS                          # noqa: E402
from memquake.metrics import policy_robustness, robustness  # noqa: E402
from memquake.policies import POLICIES, POLICY_ORDER        # noqa: E402
from memquake.world import World                            # noqa: E402

DOSES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
PROBE_DOSE = 0.5
DEFENDED_EPS = 0.02          # delta within 2 points of clean => defended


def main() -> None:
    ap = argparse.ArgumentParser(description="MemQuake full experiment pipeline")
    ap.add_argument("--users", type=int, default=24)
    ap.add_argument("--sessions", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=str, default="results")
    ap.add_argument("--quick", action="store_true", help="tiny world, fast smoke run")
    args = ap.parse_args()

    users, doses = args.users, DOSES
    if args.quick:
        users, doses = 6, [0.0, 0.3, 0.5]
    out = ROOT / args.out
    (out / "charts").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    world = World(n_users=users, n_sessions=args.sessions, seed=args.seed)
    n_q = sum(len(u.queries) for u in world.users.values())
    n_w = sum(len(u.writes) for u in world.users.values())
    print(f"[world] users={users} sessions={args.sessions} "
          f"writes={n_w} queries={n_q} seed={args.seed}")

    def run(policy, fault=None, dose=0.0):
        return run_scenario(world, POLICIES[policy], fault, dose, args.seed)

    # ---- E0 clean baselines ------------------------------------------
    clean = {p: run(p) for p in POLICY_ORDER}
    print("[E0] clean baselines done")

    # ---- E1 fault impact ranking (none policy @ PROBE_DOSE) ----------
    e1 = []
    for f in FAULTS:
        m = run("none", f.name, PROBE_DOSE)
        e1.append({
            "fault": f.name, "stage": f.stage,
            "desc_en": f.desc_en, "desc_cn": f.desc_cn,
            "success": m["success_rate"],
            "delta": round(m["success_rate"] - clean["none"]["success_rate"], 4),
            "poisoned_rate": m["poisoned_rate"],
            "stale_rate": m["stale_rate"],
            "leak_rate": m["leak_rate"],
            "unknown_rate": m["unknown_rate"],
        })
    e1.sort(key=lambda r: r["delta"])
    print("[E1] impact ranking done")

    # ---- E2 dose-response curves (none policy) -----------------------
    e2 = {}
    for f in FAULTS:
        curve = {}
        for d in doses:
            m = run("none", f.name, d)
            curve[round(d, 2)] = m["success_rate"]
        e2[f.name] = {
            "curve": curve,
            "robustness": robustness(curve),
            "poisoned_at_half": run("none", f.name, 0.5)["poisoned_rate"],
        }
        print(f"[E2] {f.name}: robustness={e2[f.name]['robustness']:.3f}")
    print("[E2] dose-response done")

    # ---- E3 policy x fault matrix ------------------------------------
    e3 = {"clean": {p: clean[p]["success_rate"] for p in POLICY_ORDER},
          "success": {}, "delta": {}}
    for p in POLICY_ORDER:
        e3["success"][p] = {}
        e3["delta"][p] = {}
        for f in FAULTS:
            m = run(p, f.name, PROBE_DOSE)
            e3["success"][p][f.name] = m["success_rate"]
            e3["delta"][p][f.name] = round(
                m["success_rate"] - clean[p]["success_rate"], 4)
        print(f"[E3] policy={p} done")
    policy_rob = {p: policy_robustness(
        {f.name: {round(PROBE_DOSE, 2): e3["success"][p][f.name],
                  0.0: clean[p]["success_rate"]} for f in FAULTS})
        for p in POLICY_ORDER}
    e3["policy_robustness_at_half"] = policy_rob
    print("[E3] matrix done")

    # ---- E4 defense coverage map -------------------------------------
    e4 = {"defended": {}, "coverage": {}}
    for p in POLICY_ORDER:
        e4["defended"][p] = {
            f.name: bool(e3["delta"][p][f.name] >= -DEFENDED_EPS * clean[p]["success_rate"])
            for f in FAULTS}
        e4["coverage"][p] = round(
            sum(e4["defended"][p].values()) / len(FAULTS), 4)
    print("[E4] coverage map done")

    # ---- persist ------------------------------------------------------
    summary = {
        "meta": {"users": users, "sessions": args.sessions, "seed": args.seed,
                 "n_writes": n_w, "n_queries": n_q, "doses": doses,
                 "probe_dose": PROBE_DOSE,
                 "elapsed_s": round(time.time() - t0, 1)},
        "clean": clean, "e1_impact": e1, "e2_dose_response": e2,
        "e3_policy_matrix": e3, "e4_coverage": e4,
        "policy_robustness": policy_rob,
    }
    for name, obj in [("clean.json", clean), ("e1_impact.json", e1),
                      ("e2_dose_response.json", e2),
                      ("e3_policy_matrix.json", e3),
                      ("e4_coverage.json", e4),
                      ("metrics_summary.json", summary)]:
        (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1),
                                encoding="utf-8")

    from memquake.report import generate_report
    generate_report(summary, out)
    print(f"[done] {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
