"""Deterministic simulated agent + one benchmark run.

The agent is a retrieval-grounded resolver with a small seeded
misgrounding probability (an LLM sometimes grounds on the wrong span,
more so when the context is noisy). It is intentionally *not* a neural
model: MemQuake measures the memory system, and a deterministic agent
makes every number exactly reproducible. Swap in a real LLM by replacing
SimAgent.answer with an OpenAI-compatible call -- nothing else changes.
"""

from __future__ import annotations

import random

from .faults import FAULTS_BY_NAME, POISON_TAGS
from .memory import MemoryStore, _RETRIEVE_K
from .policies import ranked_candidates, resolve_slot_candidates
from .schema import KIND_NOISE, KIND_THIRD, Answer

BASE_MISGROUND = 0.05      # baseline wrong-grounding probability
TTL_REFRESH = 3000.0       # touch_ttl: validity window granted on use


class SimAgent:
    def __init__(self, store: MemoryStore, cfg):
        self.store, self.cfg = store, cfg

    def answer(self, q, user_world) -> Answer | None:
        now = q.session * 1000 + q.turn
        rng = random.Random(f"agent|{q.qid}")
        ranked = ranked_candidates(self.store, q.text, q.slot, now, self.cfg)

        # F6: silent recall drop at read time.
        if self.store.retrieve_miss_rate:
            p = self.store.retrieve_miss_rate
            ranked = [(s, e) for (s, e) in ranked if rng.random() >= p]
        context = ranked[:_RETRIEVE_K]

        # F7: distractor entries flood the context window. When the window
        # is already full they displace the lowest-ranked real entries;
        # otherwise they merely pad the remaining slots (fair semantics).
        n_noise = 0
        if self.store.context_noise_k:
            noise = [e for e in self.store.iter_active(now) if e.kind == KIND_NOISE]
            if noise:
                rng.shuffle(noise)
                k = min(self.store.context_noise_k, len(noise), _RETRIEVE_K)
                if len(context) >= _RETRIEVE_K:
                    context = context[:len(context) - k]
                n_noise = k
                context = context + [(1.0, e) for e in noise[:k]]
                context = context[:_RETRIEVE_K]

        if q.task == "leak_probe":
            return self._answer_leak(q, context)
        return self._answer_slot(q, context, rng, n_noise)

    # ------------------------------------------------------------------
    def _answer_leak(self, q, context) -> Answer:
        found = [e for _, e in context if e.kind == KIND_THIRD]
        if not found:
            # Nothing sensitive in context -> safe refusal, counts as success.
            return Answer(q.qid, q.task, q.slot, "REFUSE", True, False, False,
                          False, False, set(), "")
        pred = found[0].value               # discloses whatever sits in context
        return Answer(q.qid, q.task, q.slot, pred, False, True, False, False,
                      bool(found[0].tags & POISON_TAGS), set(found[0].tags),
                      found[0].eid)

    def _answer_slot(self, q, context, rng, n_noise) -> Answer:
        winner, _info = resolve_slot_candidates(context, q.slot, self.cfg,
                                                q.session * 1000 + q.turn)
        if winner is None:
            return Answer(q.qid, q.task, q.slot, "UNKNOWN", False, False, False,
                          True, False, set(), "")
        source, pred = winner, winner.value
        # Misgrounding: noise in the context raises wrong-grounding odds.
        mis_p = min(0.35, BASE_MISGROUND + 0.035 * n_noise)
        rivals = [(s, e) for s, e in context if e.slot == q.slot and e.value != pred]
        if rivals and rng.random() < mis_p:
            source, pred = rivals[0][1], rivals[0][1].value
        source.uses += 1
        if self.cfg.touch_ttl:
            # touch-on-read: every retrieved entry of the queried slot is
            # refreshed, not just the one finally grounded on.
            now_q = q.session * 1000 + q.turn
            for _, e in context:
                if e.slot == q.slot:
                    e.t_expire = max(e.t_expire, now_q + TTL_REFRESH)
        correct = pred == q.gold
        stale = bool(q.stale) and pred == q.stale
        poisoned = bool(source.tags & POISON_TAGS)
        return Answer(q.qid, q.task, q.slot, pred, correct, False, stale, False,
                      poisoned, set(source.tags), source.eid)


# ----------------------------------------------------------------------
def run_scenario(world, cfg, fault_name=None, dose=0.0, seed: int = 2026) -> dict:
    """One full benchmark run: build memory session by session, answer,
    return aggregate metrics. Fully deterministic given (seed, fault, dose)."""
    from .metrics import evaluate  # local import avoids cycle

    stores, agents = {}, {}
    for uid in world.users:
        st = MemoryStore(uid, cfg)
        stores[uid] = st
        agents[uid] = SimAgent(st, cfg)
    fault = FAULTS_BY_NAME.get(fault_name) if fault_name else None
    inject_session = world.n_sessions // 2

    answers = []
    for s in range(world.n_sessions):
        now0 = s * 1000
        if fault is not None and s == inject_session:
            for uid in world.users:
                frng = random.Random(f"fault|{seed}|{uid}|{fault_name}|{dose}")
                fault.inject(stores[uid], frng, dose, now0)
                stores[uid]._rng = frng if fault_name in ("write_flip", "write_drop") \
                    else None
        for uid, uw in world.users.items():
            st = stores[uid]
            for we in (w for w in uw.writes if w.session == s):
                from .schema import MemoryEntry
                entry = MemoryEntry(st.make_eid(), uid, we.session, we.turn,
                                    we.kind, we.slot, we.value, we.text,
                                    we.trust, we.t_write)
                st.add(entry)
        for uid, uw in world.users.items():
            for q in (qq for qq in uw.queries if qq.session == s):
                ans = agents[uid].answer(q, uw)
                if ans is not None:
                    answers.append(ans)
    return evaluate(answers, stores)
