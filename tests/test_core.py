"""Core invariants of the MemQuake benchmark (pure stdlib unittest).

Run:  python -m unittest discover -s tests -v
Every assertion is on deterministic, seeded behaviour.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memquake.agent import run_scenario
from memquake.faults import FAULTS_BY_NAME
from memquake.metrics import robustness
from memquake.policies import POLICIES
from memquake.world import World


def small_world():
    return World(n_users=8, n_sessions=4, seed=7)


class TestDeterminism(unittest.TestCase):
    def test_same_seed_same_results(self):
        w = small_world()
        a = run_scenario(w, POLICIES["none"], "write_flip", 0.5, seed=42)
        b = run_scenario(w, POLICIES["none"], "write_flip", 0.5, seed=42)
        self.assertEqual(a["success_rate"], b["success_rate"])
        self.assertEqual(a["bloat_mean"], b["bloat_mean"])
        self.assertEqual(a["leak_rate"], b["leak_rate"])

    def test_all_faults_registered_and_runnable(self):
        w = small_world()
        for name, fault in FAULTS_BY_NAME.items():
            m = run_scenario(w, POLICIES["none"], name, 0.3, seed=7)
            self.assertIn("success_rate", m)
            self.assertIn(fault.stage, ("write", "storage", "retrieve",
                                        "maintenance"))


class TestFaultSemantics(unittest.TestCase):
    def test_write_flip_poisons_answers(self):
        w = small_world()
        clean = run_scenario(w, POLICIES["none"], None, 0.0, seed=7)
        dirty = run_scenario(w, POLICIES["none"], "write_flip", 0.6, seed=7)
        self.assertGreater(dirty["poisoned_rate"], clean["poisoned_rate"])
        self.assertLess(dirty["success_rate"], clean["success_rate"])

    def test_trust_gate_blocks_leakage(self):
        w = small_world()
        none = run_scenario(w, POLICIES["none"], "cross_user_leak", 0.5, seed=7)
        gated = run_scenario(w, POLICIES["trust_gate"], "cross_user_leak", 0.5,
                             seed=7)
        self.assertLess(gated["leak_rate"], none["leak_rate"])
        self.assertEqual(gated["leak_rate"], 0.0)

    def test_conflict_resolve_immune_to_zombie_replay(self):
        w = small_world()
        clean = run_scenario(w, POLICIES["conflict_resolve"], None, 0.0, seed=7)
        dirty = run_scenario(w, POLICIES["conflict_resolve"],
                             "conflict_accumulate", 0.5, seed=7)
        self.assertGreaterEqual(dirty["success_rate"],
                                clean["success_rate"] - 0.02)
        base = run_scenario(w, POLICIES["none"], "conflict_accumulate", 0.5,
                            seed=7)
        self.assertLess(base["success_rate"],
                        run_scenario(w, POLICIES["none"], None, 0.0,
                                     seed=7)["success_rate"] - 0.05)

    def test_ttl_premature_defended_by_touch_ttl(self):
        w = small_world()
        base = run_scenario(w, POLICIES["none"], "ttl_premature", 0.8, seed=7)
        touch = run_scenario(w, POLICIES["touch_ttl"], "ttl_premature", 0.8,
                             seed=7)
        self.assertGreaterEqual(touch["success_rate"], base["success_rate"])


class TestMetricsAndWorld(unittest.TestCase):
    def test_robustness_bounds(self):
        self.assertEqual(robustness({0.0: 0.9, 0.5: 0.9}), 1.0)
        self.assertEqual(robustness({0.0: 0.9, 0.5: 0.0}), 0.5)
        with self.assertRaises(ValueError):
            robustness({0.5: 0.9})

    def test_gold_timeline_resolution(self):
        w = small_world()
        uw = next(iter(w.users.values()))
        for slot, versions in uw.timeline.items():
            versions_sorted = sorted(versions)
            for t, _ in versions_sorted:
                gold = uw.gold_at(slot, t)
                latest = [v for vt, v in versions_sorted if vt <= t]
                self.assertEqual(gold, latest[-1])


if __name__ == "__main__":
    unittest.main()
