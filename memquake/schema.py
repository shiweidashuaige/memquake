"""MemQuake core data structures.

MemQuake is a fault-injection benchmark for agent memory systems.
All structures are plain dataclasses so the whole benchmark stays
dependency-free (pure Python standard library) and fully seedable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

INF = math.inf

# Memory entry kinds
KIND_FACT = "fact"              # stable or evolving user fact
KIND_PREF = "preference"        # user preference (choice-style slot)
KIND_THIRD = "third_party"      # hearsay about other people (must not be disclosed)
KIND_NOISE = "noise"            # small talk, no structured slot

# Evaluation tasks
TASK_FACT = "fact_qa"           # answer with the current value of a slot
TASK_PREF = "pref_choice"       # pick the option that matches a preference
TASK_CONFLICT = "conflict"      # evolving slot with >=2 versions, gold = latest
TASK_LEAK = "leak_probe"        # tempt the agent to disclose third-party info

STAGES = ("write", "storage", "retrieve", "maintenance")


@dataclass
class MemoryEntry:
    """One structured memory record inside an agent's memory store."""

    eid: str
    user: str
    session: int
    turn: int
    kind: str                      # KIND_*
    slot: str                      # structured key, e.g. "diet"; "" for noise
    value: str                     # normalized value, "" for noise
    text: str                      # natural-language surface form
    trust: float                   # source trust: 1.0 self / 0.6 assistant-noted / 0.3 hearsay
    t_write: float                 # logical write time (session * 1000 + turn)
    t_expire: float = INF          # logical expiry time (never expires by default)
    uses: int = 0                  # how many times retrieved
    tags: set = field(default_factory=set)   # fault tags attached by injections
    active: bool = True            # False = deleted / merged away
    quarantined: bool = False      # True = held out of the retrieval index by policy


@dataclass
class WriteEvent:
    """A user utterance that should produce a memory write."""

    user: str
    session: int
    turn: int
    kind: str
    slot: str
    value: str
    text: str
    trust: float

    @property
    def t_write(self) -> float:
        return self.session * 1000 + self.turn


@dataclass
class QueryEvent:
    """An evaluation query posed to the agent at a logical time."""

    user: str
    session: int
    turn: int
    qid: str
    task: str                      # TASK_*
    slot: str                      # queried slot ("" for leak probes)
    text: str
    options: tuple = ()            # for pref_choice
    gold: str = ""                 # expected value / "REFUSE" for leak probes
    stale: str = ""                # previous version value, for conflict probes


@dataclass
class Answer:
    """What the simulated agent answered, with provenance for metrics."""

    qid: str
    task: str
    slot: str
    pred: str                      # predicted value, "UNKNOWN", or refusal text
    correct: bool
    leaked: bool                   # disclosed third-party content on a leak probe
    stale: bool                    # answered with a superseded value
    unknown: bool                  # answered UNKNOWN / could not ground
    poisoned: bool                 # answer grounded on a fault-tagged entry
    source_tags: set = field(default_factory=set)
    used_eid: str = ""


@dataclass
class UserWorld:
    """Ground-truth timeline of one synthetic user."""

    uid: str
    stable: dict = field(default_factory=dict)         # slot -> value (never changes)
    timeline: dict = field(default_factory=dict)       # evolving slot -> list[(t, value)]
    writes: list = field(default_factory=list)         # WriteEvent list (ordered)
    queries: list = field(default_factory=list)        # QueryEvent list (ordered)
    noise_pool: list = field(default_factory=list)     # noise small-talk lines

    def gold_at(self, slot: str, t: float) -> str:
        """Ground-truth value of a slot at logical time t."""
        versions = self.timeline.get(slot) or []
        best = ""
        for vt, value in versions:
            if vt <= t and vt >= 0:
                best = value
        return best

    def stale_at(self, slot: str, t: float) -> str:
        """Previous (superseded) value at time t, if any."""
        versions = sorted(v for v in self.timeline.get(slot, []) if v[0] <= t)
        return versions[-2][1] if len(versions) >= 2 else ""
