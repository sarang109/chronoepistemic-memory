# Chronoepistemic Memory

Memory for AI agents that knows facts go out of date.

Most agent memories keep a fact until something contradicts it. This library also asks how likely the fact is to still be true, given how long it has been and how fast that kind of fact tends to change. It tracks which conclusions rest on which facts, and it can erase a fact together with everything derived from it.

The method is called Survival-weighted Justification Revision (SJR). The core is pure Python 3.10+ with no third-party dependencies.

## What it does

| Question | Mechanism |
|---|---|
| Is this still true? | An exact Bayesian filter per fact, with a change rate learned from the agent's own history |
| Who should be believed? | Per-source reliability; denials count as evidence |
| Does this conclusion still hold? | Graded truth maintenance, exact with shared and mutually exclusive support |
| Should I ask before acting? | Re-verification when the expected cost of being wrong exceeds the cost of asking |
| Forget this. | Physical erasure of the item, its derivatives and its influence on learned statistics, with a receipt |

## Install

```bash
git clone https://github.com/sarang109/chronoepistemic-memory
cd chronoepistemic-memory
python3 -m venv .venv && . .venv/bin/activate
pip install -e .                          # core only
pip install -e ".[service,postgres,dev]"  # HTTP service, PostgreSQL, linting
```

## Library

```python
from cem import ChronoEpistemicMemory

m = ChronoEpistemicMemory(rates={"home_city": 1 / 900})  # or m.refit_rates() once there is history
m.reliability.fix("user_direct", 0.97)

o = m.observe("user", "home_city", "Seattle", "user_direct", t=0)       # t is in days
m.derive("badge", "Ship the badge to Seattle",
         [([("user", "home_city", "Seattle")], [o.obs_id], 0.95)])

m.belief("user", "home_city", t=400)    # ('Seattle', 0.62): less certain, though nothing contradicts it
m.derived("badge", t=400)               # the plan is only as good as what it rests on
m.to_verify(t=400, cost_error=20, cost_verify=1)    # what to re-check before acting
print(m.render_context(t=400))          # beliefs with confidence and age, ready for a prompt
m.erase(o.obs_id, t=401)                # the fact and the plan that quotes it are both destroyed
```

### States, events, rates and decisions

```python
from cem.hazard import RefitSchedule
from cem.reconsider import before_act

# A second purchase does not replace the first; a plan is kept but believed by nothing.
m.observe("user", "purchase", "bike", "user_direct", t=10, kind="event")
m.observe("user", "purchase", "helmet", "user_direct", t=20, kind="event")
len(m.events("user", "purchase", t=30))                      # 2

# Change rates fitted only from what was recorded before each refit.
learned = ChronoEpistemicMemory(rate_mode="history_learned", refit_schedule=RefitSchedule(every_days=30))
learned.rate_info("home_city")                               # the rate, its source and the evidence behind it

# Act, ask, plan again or abstain, priced by what each answer would change.
d = before_act(m, [("user", "home_city", "Seattle")], cost_error=20, t=400)
d.action, d.exact                                            # ('verify', True)
```

- **Records** are states (superseded, history kept), events (each keeps its identity; `correct_event`, `retract_event`) or plans. `forget` is privacy erasure, a different operation from saying something changed.
- **Probabilities** come with `infer(...)`: whether the number is exact and how it was computed; `exact_required=True` raises instead of approximating. Impossible support is removed before any approximation.
- **Late reports** count from the day they were true. Where a change in one fact casts doubt on others (a new employer on the manager), those doubts are redrawn from the whole dated history, so with fixed rates and source reliabilities the order of arrival does not matter. Learned reliabilities are scored as reports arrive and so do depend on it. Redrawing replays that subject's linked facts, so many late reports about one long history are slow.
- **A closed domain** refuses a new value once all are taken, instead of reporting probabilities that sum above one.
- **Rates** are `fixed`, `model_estimated` or `history_learned`; `as_known_at(day)` replays a prediction without anything recorded since.
- **Verification** prices each question with the update its answer would actually cause, including what the answer implies about other facts. One model of the verifier (`cem.verifier`) gives both how likely each answer is and how much it counts. It looks one question ahead, so it can miss cases where only several answers together would change the decision.
- **Replanning** judges the same conclusions with the outdated values replaced, keeping which premises are all needed and which are alternatives. It assumes the inference holds for the new value, and offers nothing when a conclusion cites several values of one fact.

On LongMemEval `history_learned` has little to work with: about 99% of the facts shown rest on the rate pooled over a user's keys and 90% have a single report, so the published results use model-estimated rates.

## Command line

```bash
python -m cem --database memory.db ingest "I live in Oslo and I work at Acme."
python -m cem --database memory.db recall "where does the user live?"
python -m cem --database memory.db why "slot:user|home_city"
python -m cem --database memory.db forget user home_city
```

`--database` takes a SQLite path or a PostgreSQL URL.

## Tool server (Model Context Protocol)

```bash
python -m cem --database memory.db --tenant me mcp
```

The caller is a language model whose context may contain injected text, so its writes are always attributed to `agent_relay`. `forget` and `confirm` are offered only with `--allow-forget` and `--allow-confirm`.

## HTTP service

```bash
export CEM_API_TOKENS="$(python -c 'import secrets; print(secrets.token_urlsafe(24))'):tenant-a"
export CEM_DATABASE=memory.db
python -m cem serve        # http://127.0.0.1:8765
```

The tenant comes from the bearer token, never from the request. The service has no TLS of its own: put it behind a proxy before exposing it.

## Language model (optional)

Nothing above needs a model or a key. The built-in extractor is a small set of English patterns, enough for demos and tests only: on 5,479 real user turns from LongMemEval it found almost nothing. For real conversations, point the model extractor at any chat-completions endpoint:

```bash
export CEM_LLM_BASE_URL=https://your-endpoint/v1
export CEM_LLM_API_KEY=...
export CEM_LLM_MODEL=...
```

```python
from cem.extraction import ModelExtractor
from cem.ingest import Pipeline, agent_memory
from cem.llm import ChatClient

pipeline = Pipeline(agent_memory(), ModelExtractor(ChatClient.from_env()))
pipeline.ingest("We just relocated, so I'm in Porto these days.", "user_direct", t=0)
```

## Results

**Real data.** Does a confirmed value still hold h days later? Wikidata, PyPI, npm and git history, scored at fixed horizons from 1 day to 3 years, counting only queries whose record was watched that long (Brier score, lower is better; [full tables](results/real_hazards.md)):

| Source | Trust the last value | Best single confidence | Kaplan–Meier | SJR, age-dependent | SJR, later time held out |
|---|---|---|---|---|---|
| Football club head coach | 0.175 | 0.144 | 0.101 | 0.101 | 0.110 |
| Company chief executive | 0.026 | 0.026 | 0.024 | 0.024 | 0.021 |
| City head of government | 0.065 | 0.061 | 0.052 | 0.052 | 0.040 |
| Latest PyPI version | 0.548 | 0.248 | 0.121 | 0.121 | 0.117 |
| Latest npm version | 0.580 | 0.245 | 0.138 | 0.138 | 0.128 |
| Repository dependency constraint | 0.164 | 0.137 | 0.099 | 0.099 | 0.092 |

Knowing the age of a fact matters. **SJR's duration law is no better than Kaplan–Meier**, the standard survival estimate: the two tie on every source and both splits. For chief executives there is little to gain over trusting the last value, because few change within the horizons. An earlier version of this table dropped censored queries with unknown outcomes, which kept too many changes.

**Against language models.** The same question put to a model that is given only the kind of fact and the days since it was confirmed, slots held out ([full tables](results/e1_staleness.md)):

| Source | SJR, fitted | `gpt-6-luna` | `gpt-6-luna` told the half-life | `gpt-6.1-terra` |
|---|---|---|---|---|
| Football club head coach | 0.101 | 0.111 | 0.102 | 0.107 |
| Company chief executive | **0.028** | 0.044 | 0.029 | 0.036 |
| City head of government | **0.056** | 0.065 | 0.056 | 0.058 |
| Latest PyPI version | 0.115 | 0.114 | 0.277 | 0.115 |
| Latest npm version | 0.132 | 0.146 | 0.136 | 0.142 |
| Repository dependency constraint | 0.094 | 0.100 | 0.095 | 0.118 |

Margins are small. After correction for multiple tests the fitted law beats the plain small model on chief executives and heads of government (also when later time is held out) and is level with it on most of the rest. Telling the model a half-life usually helps, and hurts badly where the half-life is a few days.

**Memory over time, simulated.** Model memories on `cembench`, at two ways facts age ([full table](results/e2_model_baselines.md)):

| Memory | Staleness error (Brier, lower is better) | Current value correct |
|---|---|---|
| Latest value wins | 0.206 / 0.188 | 79% / 82% |
| Model estimates the probability | 0.114 / 0.078 | 84% / 89% |
| The same, told the true rates | 0.097 / 0.060 | 84% / 89% |
| SJR, rates learned | **0.084 / 0.046** | **87% / 92%** |

A stronger model told the true rates ties SJR on staleness error and is about 6 points less accurate on the current value (one of five seeds). The simulated world matches SJR's assumptions.

**Forgetting.** An attacker model tries to recover an erased health condition from what remains (chance is 10%, [full table](results/e3_forgetting.md)):

| After "forget that" | Attacker succeeds |
|---|---|
| Only the fact record deleted | 72% |
| Model rewrites its own summary | 4% |
| Lineage erasure | 2% |
| Never told at all | 4% |

Lineage erasure and a careful model rewrite both reach the floor; this test does not separate them. Lineage erasure's price: 40% of the derived conclusions rested on the fact and have to be derived again.

**Decisions.** Does a better memory lead to better actions? Simulated users move, change jobs and buy things; some facts change silently because another did; some reports are wrong; facts change by six different processes, five of which break SJR's assumptions. Each decision rests on one fact, two facts, a stored conclusion or a past purchase. Every memory gets the same records, the same verifier and the same rule for when to ask, pricing a question by what it would itself do with each answer; they differ only in how they judge what is still true. Cost per decision at an error cost of 10 with one question allowed (asking costs 1, abstaining half the error cost; 20 held-out seeds, 14,400 decisions; full tables for [oracle](results/e10_decisions_oracle.md), [model](results/e10_decisions_model.md) and [pattern](results/e10_decisions_rules.md) extraction, lower is better):

| Memory | Facts given | Read by `gpt-6-luna` | Read by patterns |
|---|---|---|---|
| Latest value wins | 2.92 | 3.05 | 3.77 |
| Latest value wins, dependent facts flagged | 2.22 | 2.25 | 2.49 |
| Tuned expiry | 2.07 | 2.08 | 2.34 |
| Exponential survival | 1.61 | 1.66 | 2.10 |
| Weibull survival | 1.59 | 1.66 | 2.12 |
| Kaplan–Meier survival | 1.63 | 1.70 | 2.14 |
| Kaplan–Meier, dependent facts flagged | 1.58 | 1.64 | 2.09 |
| Kaplan–Meier, flags and premise links | 1.47 | 1.53 | 2.01 |
| Bayesian filter, no dependencies | 1.52 | 1.58 | 2.05 |
| Dependencies, no ageing | 1.47 | 1.60 | 2.40 |
| **SJR** | **1.38** | **1.45** | **1.96** |
| SJR told the true rates and reliabilities | 1.34 | 1.41 | 1.92 |
| Told the truth | 0.40 | 0.40 | 0.42 |

With facts given, SJR costs 15% less than Kaplan–Meier survival (difference −0.25, 95% CI −0.28 to −0.21) and 6% less than the strongest baseline, Kaplan–Meier with premise links (−0.09, −0.12 to −0.06). Over the pattern extractor the lead over that baseline is 3% (−0.06, −0.08 to −0.03). The two parts of SJR help in different places. On decisions resting on a conclusion, remembering its premises is what matters: a plain survival estimate with premise links comes within 0.04 of SJR, with an interval that includes zero. On decisions resting on one or two facts, the filter is what matters: SJR is 0.12 and 0.11 below the best survival baseline, and a filter without dependencies comes within 0.04 of it.

SJR does worse on decisions about past purchases when facts are given or model-read: 1.15 against 1.03 for the other memories that give a purchase a probability (difference +0.12, 95% CI 0.10 to 0.15). It asked 157 more questions in 1,386 such decisions and made no fewer wrong actions: they were about claims where asking is worth close to nothing on paper, and in this world nothing. With three questions allowed and a very high error cost (50), the difference from the strongest baseline is not significant after correction.

These figures replace earlier ones. The first run priced questions with a verifier that differed from the one it simulated; they now share one. The held-out seeds had already been scored, so this is a correction after the fact, not a fresh held-out test. SJR stayed first among the memories not told the truth or the true parameters, its lead over the strongest baseline shrank from 8% to 6%, and purchases went from a tie to a loss.

**Reports that arrive late.** Above, every memory hears of things on the day they are said. Two more conditions, each with 20 new held-out seeds and settings tuned on development seeds of the same condition: *random delay* (a quarter of reports arrive later, 60 days on average) and *late stays* (a user spends a few weeks at another employer and city, and the news arrives only after they are back). Cost per decision with facts given:

| | In order | [Random delay](results/e10_decisions_oracle_late.md) | [Late stays](results/e10_decisions_oracle_late_stays.md) |
|---|---|---|---|
| SJR | 1.38 | 1.47 | 1.61 |
| Kaplan–Meier, flags and premise links | 1.47 | 1.56 | 1.65 |
| Difference, 95% CI | −0.09 (−0.12 to −0.06) | −0.08 (−0.11 to −0.06) | −0.04 (−0.08 to −0.01) |

With late stays the lead halves and does not survive correction for multiple tests, with facts given or with either extractor. On the 310 decisions about a dependent fact not mentioned since a stay, SJR and that baseline are level (2.35 and 2.40; difference −0.06, 95% CI −0.20 to 0.06). The baselines that flag dependent facts could also choose to flag a change that had since been reversed, and did.

The late-stay condition was built around a defect that has since been fixed: a report arriving after later ones did not redraw the doubts it implied. With the memory from before the fix, SJR cost 2.63 on those 310 decisions against 2.35 now (paired difference by episode 0.22, 95% CI 0.09 to 0.37) and took 35 wrong actions against 22; the ablation without ageing cost 5.65 against 2.41 ([rows](results/e10_decisions_oracle_late_stays_before_fix.md)). Over all decisions SJR changes by under 0.01, and under random delay by 0.002, because a later report usually gives a change away anyway. So the fix matters in a narrow case, and how often that case occurs in real use is not something this benchmark can say.

**A small external check (ToolSandbox).** [ToolSandbox](https://github.com/apple/ToolSandbox) (Apple) supplies the tasks, the tools and the scorer; the histories and the decision rule are ours. Four of its tasks need one fact about a contact that a memory could hold. The scorer rates a wrong relationship as high as a right one, so that task is dropped, leaving three: a phone number by name, the name of the boss, and the number for a message. Each fact gets a history from the decision benchmark's world (only the boss depends on another fact, the employer). A memory decides as above whether to act on the value it holds, look it up (cost 1) or give up (5); a wrong action costs 10. What follows is measured: `gpt-6-luna` played each task 15 times per case, looking the fact up itself, given the right value, or given a wrong one ([rollouts](results/e11_rollouts_gpt-6-luna.jsonl)). A wrong value never passed and a right one passed 90 to 100% of the time. Scored on 20 new histories, 10,802 decisions ([table](results/e11_decisions_gpt-6-luna.md)):

| Memory | Cost per decision | Wrong actions | Completed | Lookups |
|---|---|---|---|---|
| Latest value wins | 2.44 | 24.4% | 75.6% | 0.00 |
| Latest value wins, dependent facts flagged | 1.25 | 4.3% | 95.7% | 0.82 |
| Kaplan–Meier survival | 1.13 | 6.7% | 93.3% | 0.46 |
| Kaplan–Meier, flags and premise links | 1.08 | 8.4% | 91.6% | 0.24 |
| Bayesian filter, no dependencies | 0.97 | 6.1% | 93.9% | 0.36 |
| **SJR** | **0.96** | **5.9%** | **94.1%** | 0.36 |
| Told the truth | 0.34 | 3.3% | 96.7% | 0.00 |

The rule for what counts as support was fixed before scoring: SJR at least 0.10 cheaper than Kaplan–Meier with flags and premise links with the interval below zero, fewer wrong actions, completions no more than 2 points lower, and still cheaper without any one family. All four hold: the difference is −0.12 (95% CI −0.16 to −0.09, resampling histories). Where the newest report is no longer true SJR is 0.96 cheaper (−1.10 to −0.82); where it is still true it is 0.12 dearer, because it looks up more.

What this does not show. The gain over the Bayesian filter without dependencies is only 0.02, so most of SJR's lead here comes from its filter, not from the dependency graph; without the boss family, the only one with a dependency, the lead over the survival baseline is 0.05, under the margin. Because a right value passes about 95% of the time and a wrong one never, this is the decision benchmark priced with measured rates. There are three families, so the interval resamples histories, not tasks; the pass lines were set from rollouts of all four families, so no family was held out; and there is one agent model.

How far this goes: the generator is ours, every memory is told which facts depend on which, and the verifier is simulated. The survival baselines had their way of combining reports and a recalibration chosen on development seeds; SJR had nothing chosen for it beyond the source reliabilities and dependency strengths that all memories share.

**Public benchmarks.** `gpt-6-luna` reads and extracts in all of these. Where a judge differs from the benchmark's published one, scores are comparable only within the table.

LongMemEval-S, 450 held-out questions, the benchmark's own judge ([full table](results/e4_test.md)):

| Memory | Answered correctly |
|---|---|
| Retrieval | 70.2% |
| Retrieval + latest value of each fact | 76.4% |
| Retrieval + SJR beliefs | 76.4% |
| Whole history in the prompt | 84.0% |

Extracted facts help over retrieval alone. SJR's probabilities add nothing on top of "latest wins" here: they choose a different value for 3 of 3,509 facts shown, and cost 22% more prompt for the fact block. Sending the whole history is better than either.

STALE, 100 sampled cases where a later event makes a fact doubtful without contradicting it ([full table](results/e8_stale.md); judge `gpt-6.1-terra`):

| Memory | Score |
|---|---|
| Retrieval | 0.230 |
| Latest value wins | 0.237 |
| Latest value wins, doubtful facts flagged | 0.363 |
| SJR probabilities, no flag | 0.350 |
| SJR probabilities and flag | 0.413 |
| Probabilities that only age, and flag | 0.430 |

SJR is far ahead of a store without flags, but **not of a matched baseline**: the same facts, change rates and flags, with a probability that only ages, does as well (SJR minus it: −0.017, 95% CI −0.053 to +0.023). So on this benchmark the gain comes from flagging doubtful facts and showing an age-based probability; weighing the doubt in SJR adds nothing measurable. The last three rows were added after the first result. Every case contains an outdated fact, so this benchmark cannot show whether a memory also doubts facts that still hold. The whole-history arm was not run.

BEMULA unlearning, 31 cases ([full table](results/e6_bemula.md); judge `gpt-6-luna`, which agrees with the benchmark's human labels on 93% of 90 cases):

| Memory | BEMULA score | Attacks that still leaked | Unrelated facts kept |
|---|---|---|---|
| Retrieval | 0.094 | 63% | 66% |
| Model rewrites its notes | 0.378 | 7% | 42% |
| Fact record deleted | 0.156 | 60% | 72% |
| Lineage erasure | **0.489** | 16% | 70% |
| Whole history in the prompt | 0.310 | 39% | 87% |

Lineage erasure keeps far more unrelated facts than rewriting. It does not forget more reliably than rewriting (no significant difference), and rewriting leaked less often.

Memora weekly, 150 questions on remembering what is current and dropping what is not ([full table](results/e7_memora_weekly.md); one judge instead of three):

| Memory | Score (FAMA) | Recalled | Obsolete kept out |
|---|---|---|---|
| Retrieval | 0.585 | 66% | 76% |
| Record store | 0.623 | 68% | 81% |
| Justification filter | 0.464 | 49% | 87% |
| Whole history in the prompt | **0.725** | 82% | 84% |

The justification filter **failed** here. It dropped a turn whenever a fact it stated had a new value, and Memora's histories are full of dated events (another coffee bought, not a changed price) and rewordings, so much that was still true was thrown away ([diagnosis](results/e7_memora_weekly_diagnosis.json)). Our runs include the user's turns: at the commit used, the benchmark's model evaluator keeps turns labelled `user` while the data labels them `user_agent`.

We then tried to repair it on the same questions, so what follows is exploration, not evidence ([full table](results/e9_memora_revised_weekly.md)):

| Variant | FAMA | Recalled | Obsolete kept out |
|---|---|---|---|
| Record store | 0.623 | 70% | 81% |
| Filter, telling states from events | 0.540 | 54% | 88% |
| Destroy on request, no validity filter | 0.556 | 55% | 86% |
| Record store with out-of-date turns labelled | 0.616 | 65% | 86% |

The loss comes from destroying text on request. Our reading, not tested, is that many of Memora's removals are edits to lists and plans, so the destroyed turns also carried items that still held. That suggests keeping lineage erasure for privacy requests and handling ordinary revision without destroying anything. Labelling instead of destroying ties the record store and does not beat it, so we did not run the larger monthly set. **We claim no gain on Memora.**

**Checks without a model** ([full tables](results/e5_model_free.md)): learning who is reliable is worth under 1 point when sources are alike and 28 points when one is right only 20% of the time. Questions about the past are answered correctly 91% of the time against 83% for a store that returns the latest report by then (both see the same reports; SJR's rates are estimated from the whole history).

**Simulation.** `cembench` generates timelines with known truth ([results](results/chronorevise.md)). It favours SJR by construction, since the simulated world resembles the model's assumptions, so read it as a check of behaviour rather than evidence about production.

**What did not help.** Learning source reliability added less than one point of accuracy in the pilot, whose sources were much alike ([ablations](results/ablations.md)). A simple expiry rule keeps fewer stale facts than SJR in one pilot measure, though it is less accurate overall ([pilot](results/pilot_results.md)).

## Further experiments (no model, no key)

Each of these has a pre-stated protocol, frozen seeds in `experiments/splits.json`, and rows saved next to the table. [docs/evidence_map.md](docs/evidence_map.md) lists what each claim rests on and where it stops; [docs/reproducibility.md](docs/reproducibility.md) lists the commands.

- **Shared premises** ([theory](results/theory_shared_premises.md), [graphs](results/justification_graph_benchmark.md)). Scoring routes to a conclusion as independent overestimates its validity when they share a premise: by exactly a(1−a)bc for two routes, never negative. On generated graphs it is exact when routes share nothing and off by up to 0.41 when four routes share three premises. SJR agrees with enumeration of every possible world, which checks the implementation, not the model.
- **A coupled model** ([table](results/coupled_hmm_baseline.md)). An exact joint filter over all slots. With the true parameters SJR keeps about 89% of its gain over independent filters in a strongly coupled world; with parameters fitted from data the two, and SJR, agree to about 0.002 Brier because the independent filter absorbs the coupling. The joint model needs 2.9 s per report and 135 MB at seven slots; SJR needs 0.06 ms and no growth.
- **Wrong knowledge** ([table](results/dependency_robustness.md)). Missing and false links, link strengths off by up to 50%, source reliabilities off by 20% and reports delayed up to 180 days: SJR stays cheaper than no dependency tracking at every level (by 0.075 to 0.130 per decision). False links cost up to 0.014 and wrong reliabilities up to 0.112.
- **Unseen worlds** ([table](results/generalization_analysis.md)). Tuned on one world and run in 18 others (no links, a chain, one parent with four dependents, weaker and certain links, 4× faster or slower change, noisier sources, eight unseen combinations): the advantage holds in 16. Structure, link strength and speed of change transfer; source reliability does not, and has to be estimated again in a new setting.
- **Which question to ask** ([table](results/verification_policy_benchmark.md)). On identical beliefs, value of information beats random, lowest-confidence and entropy rules by 0.11 to 0.27 per decision. One step ahead equals exhaustive search at one question; at three questions exhaustive search gains 0.007 to 0.020 for four times the compute.
- **Calibration** ([table](results/calibration_benchmark.md)). Confidence in the most probable value is calibrated on held-out worlds (ECE 0.02 to 0.05); isotonic recalibration fitted on separate seeds makes it slightly worse.
- **Continuous shock** ([table](results/continuous_shock.md)). Casting doubt on a dependent fact by the chance its parent changed, rather than when the parent's most probable value flips, lowers decision cost by 0.015 but does not improve Brier score with an interval clear of zero. The rule fixed beforehand was not met, so `shock_mode="map"` stays the default.
- **ToolSandbox with the pass rates' own uncertainty** ([table](results/e11_uncertainty_gpt-6-luna.md)). The lead over Kaplan–Meier with premise links becomes −0.112 (95% interval −0.217 to −0.011).
- **Scale** ([table](results/scalability_benchmark.md)). Latency and memory from 100 to 100,000 records, 10 to 1,000 slots, dependency depth up to 10, up to 50 alternative routes and up to 10,000 replayed reports; hardware is recorded in the table. Writes and reads stay flat; exact inference over many overlapping alternatives grows steeply until its 4,096-world budget, then falls back to the independence approximation, which is fast and inexact.

## Reproduce

```bash
make test        # unit tests, including checks of the theoretical claims
make scenarios   # worked examples
make pilot       # simulation study
make ablations
make latency
make hazards     # downloads public records into .cache/
make bench       # ChronoRevise-Bench
make e10         # decision benchmark; EXTRACTION=rules or model, ARRIVAL=late or late-stays
make e11         # ToolSandbox check from the saved rollouts; `rollouts` in experiments/e11_toolsandbox.py plays the tasks
make tables      # rebuild result tables from their per-item rows; fails if one differs
```

Other memory systems can be scored by subclassing `cembench.systems.System`, or from the JSON written by `python -m cembench generate --out episode.json`.

To run LongMemEval, download the dataset separately, then:

```bash
python -m cembench longmemeval --data longmemeval_s.json --system sjr --model --model-extraction --hypotheses out.jsonl
```

It compares plain retrieval (`--system retrieval`) with retrieval plus SJR beliefs under the same context budget. The four-arm study above, with the benchmark's own judge prompts, is `experiments/e4_longmemeval.py`.

The model experiments (`make e1` to `make e4` and `make e6` to `make e8`; `make e5` needs no model) read `CEM_LLM_*`, cache every reply under `.cache/` and stop at the spending cap in `CEM_BUDGET_USD`. BEMULA, Memora and STALE run from your own clone of each benchmark; none of their datasets is included here; `results/` holds per-item scores, and for LongMemEval the model's answers.

**Repeating and auditing a run.**

- *Context budgets.* A new run gives the reader 4,000 tokens (counted with `tiktoken` if installed, otherwise estimated, and the output says which) and writes under a `_tokens` name. The tables above used 16,000 characters: add `--budget-unit chars` to reproduce them. Of the benchmarks, only STALE has been rerun with token budgets, and it comes out the same way (SJR 0.400, matched expiry 0.413; [table](results/e8_stale_tokens.md)).
- *Manifests.* Each model experiment and the decision benchmark writes a `.manifest.json`: commit, dataset hashes, models, prompts, settings, seeds, and calls and cost by stage. Those next to the published tables were written by rerunning them from cached replies, not at the time of the first run.
- *ToolSandbox rollouts* need a checkout of ToolSandbox and the packages it lists (we used Python 3.12, a separate environment, and `httpx<0.28` for its old `openai` client): `python experiments/e11_toolsandbox.py rollouts --repo path/to/ToolSandbox`. Nothing of ToolSandbox is included here. Replies are cached under `.cache/toolsandbox` and spend is capped like the other model runs.
- *Splits* are fixed in [experiments/splits.json](experiments/splits.json); LongMemEval and STALE runs refuse to start if theirs differ.
- *Other models and repeated runs.* `--model family:name` sends the reader to another chat-completions endpoint (`CEM_LLM_BASE_URL_FAMILY`, `CEM_LLM_API_KEY_FAMILY`, and a price in `experiments/prices.json`), and `--sample N` asks again. `experiments/summarise.py --repeats` compares such runs. These options are tested, but every result here comes from one provider and one run.
- *Cost* of the model calls so far, by experiment and stage: [results/spend_by_stage.md](results/spend_by_stage.md).

## Layout

| Path | Contents |
|---|---|
| `cem/` | Library: filters, justification graph, erasure, ingestion, storage, service, shadow mode |
| `cembench/` | ChronoRevise-Bench, the decision benchmark with its matched memories, and the LongMemEval adapter |
| `datasources/` | Public records of how long facts stay true |
| `experiments/`, `results/` | Studies and their recorded output |
| `examples/`, `tests/`, `tools/` | Worked scenarios, tests, maintenance scripts |

## Status and limits

Research code, not a hardened product.

- Several processes may share a database. A writer holding an outdated copy is refused and must reload (the service, tool server and command line do this themselves). It is not built for heavy concurrent writing to one tenant.
- Erasure covers what this library stores. Copies in model context, logs, backups or a provider's systems are outside its reach.
- Conclusions are erased correctly only if they cite their premises.
- No production study has been run. `cem/shadow.py` exists to run one beside an existing memory without acting on the new answers.
