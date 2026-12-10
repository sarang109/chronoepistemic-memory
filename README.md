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

**Real data.** How often an unchallenged fact is still true, scored on held-out Wikidata, PyPI, npm and git-history records (Brier score, lower is better):

| Source | Trust the last value | Best single confidence | SJR, age-dependent |
|---|---|---|---|
| Football club head coach | 0.173 | 0.143 | **0.094** |
| Company chief executive | 0.106 | 0.095 | **0.050** |
| City head of government | 0.119 | 0.105 | **0.057** |
| Latest PyPI version | 0.298 | 0.210 | **0.161** |
| Latest npm version | 0.327 | 0.221 | **0.184** |
| Repository dependency constraint | 0.163 | 0.136 | **0.090** |

A constant change rate does about as well as the age-dependent law on some sources, and slightly better on chief executives ([full table](results/real_hazards.md)).

**Simulation.** `cembench` generates timelines with known truth ([results](results/chronorevise.md)). It favours SJR by construction, since the simulated world resembles the model's assumptions, so read it as a check of behaviour rather than evidence about production.

**What did not help.** Learning source reliability added less than one point of accuracy in the pilot ([ablations](results/ablations.md)). A simple expiry rule keeps fewer stale facts than SJR in one pilot measure, though it is less accurate overall ([pilot](results/pilot_results.md)).

## Reproduce

```bash
make test        # unit tests, including checks of the theoretical claims
make scenarios   # worked examples
make pilot       # simulation study
make ablations
make latency
make hazards     # downloads public records into .cache/
make bench       # ChronoRevise-Bench
```

Other memory systems can be scored by subclassing `cembench.systems.System`, or from the JSON written by `python -m cembench generate --out episode.json`.

To run LongMemEval, download the dataset separately, then:

```bash
python -m cembench longmemeval --data longmemeval_s.json --system sjr --model --model-extraction --hypotheses out.jsonl
```

It compares plain retrieval (`--system retrieval`) with retrieval plus SJR beliefs under the same context budget. No model-based results are published here yet.

## Layout

| Path | Contents |
|---|---|
| `cem/` | Library: filters, justification graph, erasure, ingestion, storage, service, shadow mode |
| `cembench/` | ChronoRevise-Bench and the LongMemEval adapter |
| `datasources/` | Public records of how long facts stay true |
| `experiments/`, `results/` | Studies and their recorded output |
| `examples/`, `tests/`, `tools/` | Worked scenarios, tests, maintenance scripts |

## Status and limits

Research code, not a hardened product.

- Several processes may share a database. A writer holding an outdated copy is refused and must reload (the service, tool server and command line do this themselves). It is not built for heavy concurrent writing to one tenant.
- Erasure covers what this library stores. Copies in model context, logs, backups or a provider's systems are outside its reach.
- Conclusions are erased correctly only if they cite their premises.
- No production study has been run. `cem/shadow.py` exists to run one beside an existing memory without acting on the new answers.
