# Chronoepistemic Memory: research workspace

Research and implementation workspace for **Survival-weighted Justification Revision (SJR)**: how AI agents should remember, forget and reconsider facts when the world changes.

- **Blueprint:** [BLUEPRINT.md](BLUEPRINT.md) (source) · [BLUEPRINT.pdf](BLUEPRINT.pdf) (rendered)
- **Reference library:** `cem/`. Pure Python 3.10+, with no third-party dependencies.
- **Pilot experiment:** `experiments/pilot_simulation.py` writes `results/pilot_results.{md,json}`.
- **Worked scenarios:** `examples/scenarios.py` writes `results/scenario_traces.txt`.
- **Executable claims:** `tests/test_core.py` checks Theorems 1 and 3–8 (including the separation theorem by Monte Carlo) and the end-to-end façade.

## Quick start

Run the tests:

```bash
python3 -m unittest -v tests.test_core
```

Run the worked scenarios:

```bash
python3 examples/scenarios.py
```

Run the full pilot (about 45 s):

```bash
python3 experiments/pilot_simulation.py --seeds 5 --entities 150
```

Rebuild the PDF after editing the blueprint (needs Google Chrome):

```bash
python3 tools/build_pdf.py
```

## Using the library

```python
from cem import ChronoEpistemicMemory

m = ChronoEpistemicMemory(rates={"home_city": 1/900})      # or call m.refit_rates() once the ledger has data
m.reliability.fix("user_direct", 0.97)
o = m.observe("user", "home_city", "Seattle", "user_direct", t=0)
m.derive("badge", "Ship badge to Seattle", [([("user", "home_city", "Seattle")], [o.obs_id], 0.95)])
m.belief("user", "home_city", t=400)          # ('Seattle', ~0.62): decays with no contradiction
m.derived("badge", t=400)                     # graded validity of the derived plan
m.to_verify(t=400, cost_error=20, cost_verify=1)  # what to re-check before acting
m.erase(o.obs_id, t=401)                      # derivative erasure: the plan goes too
print(m.render_context(t=10))                 # epistemic status rendered for the LLM prompt
```

## Next implementation steps

See BLUEPRINT.md §12 for the 12-week roadmap. In order:

1. A service layer with the Postgres schema in §8.2.
2. LLM extraction and canonicalisation (§8.3).
3. Real-world hazard data from Wikidata and package registries (§9.3).
4. Public benchmarks (§9.2).
5. A shadow production study (§9.4).
