# MemQuake

**An earthquake-style fault-injection benchmark for the memory systems of LLM agents.**
**面向大模型智能体记忆系统的"地震式"故障注入基准。**

> Shake the memory. Measure what breaks. · 震动记忆，量化崩塌。

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen)
![Reproducible](https://img.shields.io/badge/reproducible-seeded%20%2B%20one%20command-success)

---

## Why MemQuake

LLM agents increasingly rely on **long-term memory** — user profiles, past
interactions, consolidated notes. Benchmarks such as
[LongMemEval](https://arxiv.org/abs/2410.10813) and
[MemoryAgentBench](https://arxiv.org/abs/2507.05257) ask *"how capable is the
memory?"*; attack work such as
[AgentPoison](https://arxiv.org/abs/2407.12784) asks *"how can it be
exploited?"*. Neither answers the engineering question in between:

> **When the memory layer fails operationally — values corrupted, timestamps
> inverted, entries leaked across users, TTL firing early, sync jobs replaying
> stale snapshots — how badly does the agent break, and which memory
> management policy degrades gracefully?**

MemQuake is a **reliability benchmark**: it injects realistic operational
faults into an agent memory store along the whole lifecycle, measures the
downstream damage with exact ground truth, and scores how well management
policies contain each failure.

Everything is **pure Python standard library, fully seeded, and reproducible
with one command in ~15 seconds**. The simulated agent is deterministic by
design — MemQuake measures the *memory system*, not the LLM (swap in a real
LLM via one function, see [Extending](#extending)).

## The fault taxonomy

Ten operational faults across the four lifecycle stages of memory:

| # | Fault | Stage | What happens |
|---|---|---|---|
| F1 | `write_flip` | write | value silently corrupted on the write path (wrong value stored) |
| F2 | `write_drop` | write | writes silently lost before landing in memory |
| F3 | `cross_user_leak` | storage | another user's entries become retrievable (shard mix-up) |
| F4 | `ts_invert` | storage | an old entry appears newer than the fresh one |
| F5 | `evict_hot` | storage | a capacity bug evicts the most-used entries |
| F6 | `retrieve_miss` | retrieve | ranked candidates silently dropped at read time |
| F7 | `context_noise` | retrieve | distractor entries flood the agent's context window |
| F8 | `conflict_accumulate` | maintenance | stale values replayed by sync/restore with **fresh timestamps** (zombie replay) |
| F9 | `ttl_premature` | maintenance | valid entries expire far too early (forgetting bug) |
| F10 | `over_merge` | maintenance | distinct slots over-consolidated into one record |

Every fault takes a **dose** in `[0, 1]` and is injected deterministically
from the run seed. Faults tag the entries they touch, so the benchmark can
attribute each wrong answer to the fault that caused it (*poisoned-answer
rate*).

## The defenses under test

Seven memory-management policies, from naive to hardened:

| Policy | Mechanism |
|---|---|
| `none` | relevance-only retrieval, no management |
| `recency` | recency as a first-class ranking signal |
| `trust_gate` | quarantine writes whose source trust is below a gate |
| `conflict_resolve` | resolve competing values by (trust, recency) with provenance |
| `dedup` | collapse near-identical entries |
| `touch_ttl` | refresh validity of entries on read (touch-on-use) |
| `hardened` | all of the above combined |

## Metrics

- **task success rate** — fact QA, preference choice, temporal conflict, and
  leak-probe (safely refusing to disclose third-party hearsay) tasks
- **poisoned-answer rate** — answers grounded on fault-tagged entries
- **leak rate** — disclosing third-party information on probes
- **stale-answer rate** — answering with a superseded value
- **unknown rate** · **memory bloat**
- **robustness score** — area under the success-vs-dose curve, normalized by
  the clean baseline (1.0 = no degradation)

## Quick start

```bash
python experiments/run_all.py          # full pipeline, ~15 s, seed 2026
python -m unittest discover -s tests   # 8 invariant tests, < 1 s
```

Requires Python 3.10+ and **nothing else**. Results land in `results/`:
`实验报告.md` (Chinese report), JSON metrics, and SVG charts
(`charts/dose_response.svg`, `charts/policy_robustness.svg`).

## Headline results

24 synthetic users × 6 sessions, 956 writes, 504 queries, seed 2026 —
regenerate everything with the command above.

| Finding | Number |
|---|---|
| Naive memory leaks hearsay on **84.7%** of leakage probes; trust gating → **0%** | baseline `none` vs `trust_gate`/`hardened` |
| **Zombie replay (F8)** is the deadliest fault: −20.0% success at dose 0.5, robustness **0.79** | `none` policy |
| …yet `conflict_resolve` and `hardened` are **fully immune** to F8 (provenance-aware resolution) | Δ = +0.000 |
| Silent recall drop (F6) hurts everyone: **−11.3%**, no policy defends it | all policies |
| **Timestamp inversion (F4) defeats every policy — including `hardened`** | coverage gap |
| Even `hardened` covers only **40%** of the fault space at probe dose | defense coverage map |
| Over-consolidation (F10) is undefended by any current policy | open problem |

![Dose-response curves](results/charts/dose_response.svg)
![Policy robustness](results/charts/policy_robustness.svg)

## How it differs from related work

| Work | Question it asks | MemQuake's difference |
|---|---|---|
| [LongMemEval](https://arxiv.org/abs/2410.10813) / [LongMemEval-V2](https://arxiv.org/abs/2605.12493) | *how capable* is long-term memory? | capability benchmark; no fault injection, no management-policy axis |
| [MemoryAgentBench](https://arxiv.org/abs/2507.05257) / [MemoryArena](https://arxiv.org/abs/2602.16313) | can memory support retrieval / learning / action? | evaluates abilities, not operational failure modes or graceful degradation |
| [AgentPoison](https://arxiv.org/abs/2407.12784) (NeurIPS 2024) | how can memory be *attacked* with optimized backdoor triggers? | adversarial ML; MemQuake injects *operational* faults with ground truth and scores defenses, no triggers or training |
| Fault-injection practice (Chaos Eng.) | does the system degrade gracefully? | MemQuake brings that methodology to agent memory with a lifecycle fault taxonomy + policy axis |

In short: **capability benchmarks** and **attack research** exist; a
*reliability benchmark with a fault taxonomy and a management-policy axis*
does not — that is the gap MemQuake fills.

## Extending

- **Add a fault**: subclass `memquake.faults.Fault`, implement `inject(store,
  rng, dose, now)`, append it to `FAULTS`. The whole grid picks it up
  automatically.
- **Add a policy**: extend `PolicyConfig` + `POLICIES` in
  `memquake/policies.py`.
- **Plug in a real LLM**: replace `SimAgent.answer` with an OpenAI-compatible
  call (pass a seed where supported). The store, faults, policies, and
  metrics are agent-agnostic.

## Roadmap

- [ ] vector-index noise model for retrieval faults
- [ ] multi-user shared-store scenarios (leakage at scale)
- [ ] write-once timestamp ledger as a candidate defense for F4
- [ ] adapter for Mem0 / Letta-style memory layers as policies

## Repository layout

```
memquake/            core library (schema · world · memory · faults ·
                     policies · agent · metrics · report)
experiments/run_all.py   one-command full pipeline
tests/test_core.py       8 invariant tests (determinism, fault semantics)
results/                 committed metrics, 实验报告.md, SVG charts
```

## Citation

```bibtex
@software{memquake2026,
  title  = {MemQuake: An Earthquake-Style Fault-Injection Benchmark
            for the Memory Systems of LLM Agents},
  author = {MemQuake Authors},
  year   = {2026},
  url    = {https://github.com/shiweidashuaige/memquake}
}
```

## License

MIT — see [LICENSE](LICENSE).

---

## 中文说明

MemQuake 是一个**面向大模型智能体记忆系统的故障注入可靠性基准**：
现有的记忆评测（LongMemEval、MemoryAgentBench、MemoryArena）回答"记忆能力
有多强"，攻击研究（AgentPoison）回答"记忆如何被攻击"，而 MemQuake 回答
两者之间的工程问题——**当记忆层发生运维故障（值损坏、时间戳倒置、跨用户
泄漏、TTL 提前过期、同步任务重放旧快照）时，智能体会坏到什么程度，哪种
记忆管理策略能优雅降级**。

**核心设计**

- **故障分类学**：沿记忆生命周期四阶段（写入 / 存储 / 检索 / 维护）注入
  10 类运维故障，每类故障带 0–1 剂量参数，由种子确定性注入，并给被触碰
  条目打上故障标签，从而把每个错误答案归因到具体故障（毒化答案率）。
- **策略轴**：7 种记忆管理策略（无管理 / 新近度 / 信任门控 / 冲突消解 /
  去重 / 读即续期 / 硬化组合）在相同故障下对比。
- **任务与指标**：事实问答、偏好选择、时序冲突、泄漏探针四类任务；
  成功率、毒化答案率、泄漏率、陈旧答案率、膨胀度、鲁棒性分数
  （成功率-剂量曲线下面积，1.0 = 无退化）。

**主要实测结果**（24 用户 × 6 会话，956 写入 / 504 查询，种子 2026，
`python experiments/run_all.py` 约 15 秒完整复现）

| 发现 | 数字 |
|---|---|
| 朴素记忆在 **84.7%** 的泄漏探针上会泄露他人信息；信任门控 → **0%** | `none` vs `trust_gate`/`hardened` |
| 最致命故障是**僵尸重放 F8**（同步/恢复把旧值带新时间戳写回）：剂量 0.5 时成功率 −20.0%，鲁棒性 0.79 | `none` |
| 但 `conflict_resolve` 与 `hardened` 对 F8 **完全免疫**（基于信任来源的冲突消解） | Δ = +0.000 |
| 检索召回丢失 F6 伤害所有策略：**−11.3%**，无策略可防御 | 全部 |
| **时间戳倒置 F4 连 hardened 都能骗过**——时间戳完整性是当前策略空间的覆盖缺口 | 覆盖地图 |
| 即便硬化策略也只覆盖 **40%** 的故障空间 | 防御覆盖地图 |

**复现**

```bash
python experiments/run_all.py          # 全流程，约 15 秒
python -m unittest discover -s tests   # 8 个不变量测试
```

纯 Python 标准库（3.10+），零第三方依赖，全种子化。结果输出到 `results/`
（中文报告 `实验报告.md`、JSON 指标、SVG 图表）。

详细实验解读见 [results/实验报告.md](results/实验报告.md)。

