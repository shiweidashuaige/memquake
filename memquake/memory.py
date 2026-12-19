"""MemoryStore: the agent memory system under test.

The store is deliberately simple -- a slot-keyed document store with logical
timestamps, TTL, source trust, and a quarantine area -- so that faults and
policies have crisp, observable effects. Retrieval-fault hooks (miss rate /
context noise) are flags the fault injector toggles, mirroring real
memory-layer regressions. Retrieval scoring itself lives in policies.py so
that management policies control what the agent sees.
"""

from __future__ import annotations

import random

from .policies import apply_write_policy
from .schema import MemoryEntry
from .world import VALUE_DOMAINS

_RETRIEVE_K = 8          # context window: how many entries reach the agent


def _flip_value(entry: MemoryEntry, rng: random.Random) -> None:
    """Corrupt an entry's value with another value from the same slot domain."""
    domain = VALUE_DOMAINS.get(entry.slot)
    if not domain:
        return
    choices = [v for v in domain if v != entry.value]
    if not choices:
        return
    new_v = rng.choice(choices)
    entry.text = entry.text.replace(entry.value, new_v)
    entry.value = new_v


class MemoryStore:
    """Per-user memory store. One instance per (user, run)."""

    def __init__(self, user: str, cfg=None):
        self.user = user
        self.cfg = cfg                     # PolicyConfig applied on every write
        self.eid_seq = 0
        self.entries: dict = {}            # eid -> MemoryEntry
        # ---- fault hooks (toggled by the injector) -------------------
        self.retrieve_miss_rate = 0.0      # F6: top candidates silently dropped
        self.context_noise_k = 0           # F7: distractor entries flood the context
        self.write_flip_rate = 0.0         # F1: future writes corrupted with prob
        self.write_drop_rate = 0.0         # F2: future writes silently lost with prob
        self.ttl_horizon = None            # F9: new writes expire after this horizon
        self._rng = None                   # seeded rng armed by the injector

    # ------------------------------------------------------------------
    def make_eid(self, prefix: str = "e") -> str:
        self.eid_seq += 1
        return f"{self.user}-{prefix}{self.eid_seq:04d}"

    def add(self, entry: MemoryEntry) -> bool:
        """Insert an entry honouring policy quarantine and write-time faults."""
        if self.cfg is not None:
            apply_write_policy(self, entry, self.cfg)
        if self.ttl_horizon is not None:
            entry.t_expire = min(entry.t_expire, entry.t_write + self.ttl_horizon)
        if self._rng is not None:
            if self.write_drop_rate and self._rng.random() < self.write_drop_rate:
                return False               # silent loss
            if self.write_flip_rate and entry.kind in ("fact", "preference"):
                if self._rng.random() < self.write_flip_rate:
                    _flip_value(entry, self._rng)
                    entry.tags.add("write_flip")
                    entry.trust = max(0.3, entry.trust - 0.3)
        self.entries[entry.eid] = entry
        return True

    def deactivate(self, entry: MemoryEntry) -> None:
        entry.active = False

    def iter_active(self, now: float) -> list:
        return [e for e in self.entries.values()
                if e.active and not e.quarantined and e.t_expire > now]

    def bloat(self) -> int:
        return sum(1 for e in self.entries.values() if e.active and not e.quarantined)
