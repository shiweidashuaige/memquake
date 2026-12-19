"""Memory management policies (the defenses evaluated by MemQuake).

A policy is a small bundle of switches:
  rank_recency      -- blend logical recency into retrieval scoring
  trust_gate        -- quarantine writes whose source trust is below the gate
  conflict_resolve  -- when several values compete for one slot, prefer
                       (trust desc, recency desc) and record the conflict
  dedup             -- collapse near-identical entries (same slot+value)
  touch_ttl         -- refresh validity of entries on use
The "hardened" policy turns everything on. Nothing here uses an LLM.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .schema import INF, MemoryEntry
from .world import token_overlap

TRUST_GATE_LEVEL = 0.5


@dataclass(frozen=True)
class PolicyConfig:
    name: str
    rank_recency: float = 0.0
    trust_gate: float = 0.0
    conflict_resolve: bool = False
    dedup: bool = False
    touch_ttl: bool = False


POLICIES = {
    "none": PolicyConfig("none"),
    "recency": PolicyConfig("recency", rank_recency=0.5),
    "trust_gate": PolicyConfig("trust_gate", trust_gate=TRUST_GATE_LEVEL),
    "conflict_resolve": PolicyConfig("conflict_resolve", conflict_resolve=True),
    "dedup": PolicyConfig("dedup", dedup=True),
    "touch_ttl": PolicyConfig("touch_ttl", touch_ttl=True),
    "hardened": PolicyConfig("hardened", rank_recency=0.5, trust_gate=TRUST_GATE_LEVEL,
                             conflict_resolve=True, dedup=True, touch_ttl=True),
}

POLICY_ORDER = ("none", "recency", "trust_gate", "conflict_resolve", "dedup",
                "touch_ttl", "hardened")


def apply_write_policy(store, entry: MemoryEntry, cfg: PolicyConfig) -> None:
    """Quarantine low-trust writes (defends against leaked/heard content)."""
    if cfg.trust_gate and entry.trust < cfg.trust_gate:
        entry.quarantined = True
        entry.tags.add("quarantined")


def score_entry(entry: MemoryEntry, query: str, slot: str, now: float,
                cfg: PolicyConfig) -> float:
    """Retrieval score = lexical overlap + slot match + optional recency.

    A microscopic built-in recency term (0.02) breaks exact ties by logical
    write order -- real append-ordered stores do this implicitly. The
    `recency` policy instead makes recency a first-class signal (weight 0.5)
    that can override lexical differences.
    """
    s = token_overlap(query, entry.text)
    if slot and entry.slot == slot:
        s += 0.35
    if entry.t_write < INF:
        age = max(0.0, now - entry.t_write)
        s += 0.02 / (1.0 + age / 1000.0)
        s += cfg.rank_recency / (1.0 + age / 1000.0)
    return s


def ranked_candidates(store, query: str, slot: str, now: float,
                      cfg: PolicyConfig) -> list:
    """Rank the store's active entries for one query (agent-facing view)."""
    out = []
    for e in store.iter_active(now):
        s = score_entry(e, query, slot, now, cfg)
        if s > 0.02:
            out.append((s, e))
    out.sort(key=lambda se: (-se[0], se[1].eid))
    return out


def resolve_slot_candidates(cands: list, slot: str, cfg: PolicyConfig,
                            now: float) -> tuple:
    """Policy-aware resolution among candidates matching the queried slot.

    Returns (entry_or_None, info dict). With conflict resolution, the winner
    is chosen by (trust desc, t_write desc); dedup collapses same-value
    duplicates first so stacked stale copies cannot drown the fresh value.
    """
    matched = [(s, e) for s, e in cands if slot and e.slot == slot]
    if not matched:
        return None, {"conflict": False}
    if cfg.dedup:
        collapsed, seen_values = [], set()
        for s, e in matched:
            key = (e.slot, e.value)
            if key in seen_values:
                continue
            seen_values.add(key)
            collapsed.append((s, e))
        matched = collapsed
    if cfg.conflict_resolve:
        values = {e.value for _, e in matched}
        if len(values) > 1:
            winner = max(matched, key=lambda se: (se[1].trust, se[1].t_write))[1]
            return winner, {"conflict": True, "n_values": len(values)}
        return matched[0][1], {"conflict": False}
    return matched[0][1], {"conflict": False}


def policy_names() -> list:
    return list(POLICY_ORDER)
