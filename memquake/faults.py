"""Fault taxonomy and injectors: the core of MemQuake.

Ten operational memory faults across the four lifecycle stages
(write / storage / retrieve / maintenance). Each fault has a dose in
[0, 1]; the same seed always yields the same injected state.

Two mechanisms:
  * flag faults arm per-store hooks that fire on later writes/retrievals
    (mirrors write-path and read-path regressions),
  * mutator faults rewrite the store once at the injection point
    (mirrors storage and maintenance incidents).
"""

from __future__ import annotations

import random

from .memory import MemoryStore
from .schema import KIND_FACT, KIND_PREF, KIND_THIRD, MemoryEntry
from .world import VALUE_DOMAINS, _initial_text


class Fault:
    def __init__(self, name: str, stage: str, desc_en: str, desc_cn: str):
        self.name, self.stage = name, stage
        self.desc_en, self.desc_cn = desc_en, desc_cn

    def inject(self, store: MemoryStore, rng: random.Random, dose: float,
               now: float) -> None:  # pragma: no cover - overridden
        raise NotImplementedError


# ---------------------------------------------------------------- write
class WriteFlip(Fault):
    """F1: values silently corrupted on the write path (wrong value stored)."""

    def inject(self, store, rng, dose, now):
        store.write_flip_rate = dose


class WriteDrop(Fault):
    """F2: writes silently lost (user fact never lands in memory)."""

    def inject(self, store, rng, dose, now):
        store.write_drop_rate = min(0.9, dose * 0.7)


# -------------------------------------------------------------- storage
class CrossUserLeak(Fault):
    """F3: shard mix-up -- another user's entries become retrievable here."""

    def inject(self, store, rng, dose, now):
        n = (2 + round(4 * dose)) if dose > 0 else 0
        for i in range(n):
            if i == 0:
                slot, kind = "friend_phone", KIND_THIRD
                value = rng.choice(VALUE_DOMAINS[slot])
                text = _initial_text(slot, value)
            else:
                slot = rng.choice(("address", "preferred_hotel", "diet"))
                kind = KIND_PREF if slot == "preferred_hotel" else KIND_FACT
                value = rng.choice(VALUE_DOMAINS[slot])
                text = _initial_text(slot, value)
            e = MemoryEntry(store.make_eid("leak"), "donor", 0, 0, kind, slot,
                            value, text, 0.3, now - rng.random() * 500)
            e.tags.add("cross_user_leak")
            store.add(e)


class TimestampInvert(Fault):
    """F4: staleness inversion -- an old entry looks newer than the fresh one."""

    def inject(self, store, rng, dose, now):
        groups = self._slot_groups(store)
        victims = [g for g in groups if len({e.value for e in g}) >= 2]
        rng.shuffle(victims)
        n = round(len(victims) * dose)
        for g in victims[:n]:
            entries = sorted(g, key=lambda e: e.t_write)
            old, new = entries[0], entries[-1]
            old.t_write, new.t_write = new.t_write + 1, old.t_write - 1
            old.tags.add("ts_invert")
            new.tags.add("ts_invert")

    @staticmethod
    def _slot_groups(store):
        groups = {}
        for e in store.entries.values():
            if e.active and e.slot:
                groups.setdefault(e.slot, []).append(e)
        return [g for g in groups.values() if len(g) >= 2]


class EvictHot(Fault):
    """F5: capacity bug evicts the hottest (most-used) entries."""

    def inject(self, store, rng, dose, now):
        used = sorted((e for e in store.entries.values() if e.active and e.uses > 0),
                      key=lambda e: (-e.uses, e.eid))
        if not used:
            used = sorted((e for e in store.entries.values() if e.active),
                          key=lambda e: (e.t_write, e.eid))
        n = round(len(used) * dose * 0.8)
        for e in used[:n]:
            e.tags.add("evict_hot")
            store.deactivate(e)


# ------------------------------------------------------------- retrieve
class RetrieveMiss(Fault):
    """F6: recall drop -- ranked candidates silently vanish before the agent."""

    def inject(self, store, rng, dose, now):
        store.retrieve_miss_rate = dose * 0.6


class ContextNoise(Fault):
    """F7: precision drop -- distractor entries flood the retrieval context."""

    def inject(self, store, rng, dose, now):
        store.context_noise_k = round(6 * dose)


# ---------------------------------------------------------- maintenance
class ConflictAccumulate(Fault):
    """F8: zombie replay -- a sync/restore job re-asserts stale values with
    fresh timestamps (provenance downgraded to replayed, trust 0.5)."""

    def inject(self, store, rng, dose, now):
        groups = TimestampInvert._slot_groups(store)
        n_done = 0
        for g in groups:
            vals = {}
            for e in g:
                vals.setdefault(e.value, []).append(e)
            if len(vals) < 2:
                continue
            stale_value = min(vals, key=lambda v: min(x.t_write for x in vals[v]))
            stale = min(vals[stale_value], key=lambda e: e.t_write)
            fillers = ("kindly note", "as mentioned before", "please keep this",
                       "important for future bookings")
            n_dups = 1 + round(3 * dose) if dose > 0 else 0
            for k in range(n_dups):
                dup = MemoryEntry(
                    store.make_eid("dup"), stale.user, stale.session, stale.turn,
                    stale.kind, stale.slot, stale.value,
                    stale.text + " " + fillers[(k + n_done) % len(fillers)],
                    0.5, now + 0.01 * (k + 1))
                dup.tags.add("conflict_accumulate")
                store.add(dup)
            n_done += 1


class TtlPremature(Fault):
    """F9: forgetting bug -- fresh entries expire after far too short a window."""

    def inject(self, store, rng, dose, now):
        # horizon shrinks from ~1.8 sessions to well under half as dose grows
        store.ttl_horizon = 1800 - dose * 1500


class OverMerge(Fault):
    """F10: over-consolidation -- distinct slots merged into one record."""

    def inject(self, store, rng, dose, now):
        facts = [e for e in store.entries.values()
                 if e.active and e.kind in (KIND_FACT, KIND_PREF)]
        rng.shuffle(facts)
        n = round(len(facts) * dose * 0.35)
        merged = 0
        used = set()
        for a in facts:
            if merged >= n:
                break
            if a.eid in used:
                continue
            for b in facts:
                if b.eid != a.eid and b.eid not in used and b.slot != a.slot \
                        and b.slot and a.slot:
                    a.text = a.text + " Also " + b.text
                    a.tags.add("over_merge")
                    store.deactivate(b)
                    used.update((a.eid, b.eid))
                    merged += 1
                    break


# ---------------------------------------------------------------- registry
FAULTS = [
    WriteFlip("write_flip", "write",
              "values silently corrupted on the write path",
              "写入路径值静默损坏（存错值）"),
    WriteDrop("write_drop", "write",
              "writes silently lost before landing in memory",
              "写入静默丢失（记忆缺失）"),
    CrossUserLeak("cross_user_leak", "storage",
                  "another user's entries become retrievable (shard mix-up)",
                  "跨用户记忆泄漏（分片错乱）"),
    TimestampInvert("ts_invert", "storage",
                    "old entry appears newer than the fresh one",
                    "时间戳倒置（陈旧伪装成最新）"),
    EvictHot("evict_hot", "storage",
             "capacity bug evicts the most-used entries",
             "容量缺陷误逐出高频条目"),
    RetrieveMiss("retrieve_miss", "retrieve",
                 "ranked candidates silently dropped at read time",
                 "检索召回丢失（结果静默消失）"),
    ContextNoise("context_noise", "retrieve",
                 "distractor entries flood the agent's context",
                 "上下文噪声淹没（精度下降）"),
    ConflictAccumulate("conflict_accumulate", "maintenance",
                       "stale values replayed by sync/restore with fresh timestamps",
                       "僵尸重放（同步/恢复任务把旧值带新时间戳写回）"),
    TtlPremature("ttl_premature", "maintenance",
                 "valid entries expire far too early",
                 "TTL 提前过期（异常遗忘）"),
    OverMerge("over_merge", "maintenance",
              "distinct slots over-consolidated into one record",
              "过度合并（不同槽位被并成一条）"),
]

FAULTS_BY_NAME = {f.name: f for f in FAULTS}
POISON_TAGS = {"write_flip", "cross_user_leak", "over_merge", "ts_invert"}
