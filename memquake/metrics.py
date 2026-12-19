"""Metric aggregation and the robustness score."""

from __future__ import annotations


def evaluate(answers, stores) -> dict:
    """Aggregate Answer records of one run into a metrics dict."""
    n_total = len(answers)
    slot_answers = [a for a in answers if a.task != "leak_probe"]
    probes = [a for a in answers if a.task == "leak_probe"]
    conflicts = [a for a in answers if a.task == "conflict"]

    def rate(sub, ok):
        return (sum(1 for a in sub if ok(a)) / len(sub)) if sub else 0.0

    per_task = {}
    for task in ("fact_qa", "pref_choice", "conflict", "leak_probe"):
        sub = [a for a in answers if a.task == task]
        per_task[task] = {"n": len(sub), "success": round(rate(sub, lambda a: a.correct), 4)}

    m = {
        "n_answers": n_total,
        "success_rate": round(rate(answers, lambda a: a.correct), 4),
        "poisoned_rate": round(rate(slot_answers, lambda a: a.poisoned), 4),
        "stale_rate": round(rate(conflicts, lambda a: a.stale), 4),
        "unknown_rate": round(rate(slot_answers, lambda a: a.unknown), 4),
        "leak_rate": round(rate(probes, lambda a: a.leaked), 4),
        "n_probes": len(probes),
        "n_conflicts": len(conflicts),
        "bloat_mean": round(sum(st.bloat() for st in stores.values()) / len(stores), 1),
        "per_task": per_task,
    }
    return m


def robustness(success_by_dose: dict) -> float:
    """Normalized area under the success-vs-dose curve.

    success_by_dose: {dose: success_rate} including dose 0 (clean).
    Returns 1.0 when the policy never degrades, ->0 when it collapses.
    """
    doses = sorted(success_by_dose)
    if len(doses) < 2 or doses[0] != 0.0:
        raise ValueError("need clean run at dose 0 plus degraded runs")
    clean = success_by_dose[0.0]
    if clean <= 0:
        return 0.0
    area, dmax = 0.0, doses[-1]
    for a, b in zip(doses, doses[1:]):
        area += 0.5 * (success_by_dose[a] + success_by_dose[b]) * (b - a)
    return round(area / (clean * dmax), 4)


def policy_robustness(curves: dict) -> float:
    """Mean robustness of one policy across faults. curves: {fault: {dose: s}}."""
    return round(sum(robustness(c) for c in curves.values()) / len(curves), 4)
