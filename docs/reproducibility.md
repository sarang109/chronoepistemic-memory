# Reproducing the results

Every table in `results/` comes from a script in `experiments/`, a frozen set of seeds in `experiments/splits.json`, and (for the model-based ones) a cache of replies. Nothing here needs a model or a key except E1–E4 and E6–E9, whose replies are cached or saved.

## Environment

- Python 3.10 or newer; the library (`cem/`) uses only the standard library. The experiments need nothing else. `make setup` installs the extras (tests, linter, PostgreSQL driver).
- Results were produced on Python 3.14 on an Apple-silicon laptop; the manifests record the Python version, the commit and whether the code had uncommitted changes. Timings (latency, scalability) depend on the machine and are reported with their hardware; every other number is deterministic given the seeds.

## Seeds

`experiments/splits.json` lists every block of seeds. A block is *development* (fitting, tuning, recalibration) or *scored* (test, confirmation); `tools/check_reproducibility.py` fails if the two overlap within an experiment. Blocks used for scoring are scored once, with the rule for what counts as support written down before. Blocks already used for scoring in one experiment are not tuned on in another.

| Experiment | Seeds fitted or tuned on | Seeds scored |
|---|---|---|
| Decision benchmark (E10) | 0–4 | 100–119 (twice, see the README's correction), 200–219, 300–319 |
| ToolSandbox check (E11) | 500–504 | 600–619 |
| Dependency robustness | 0–4 (E10 tuning) | 700–719 |
| Verification policies | 0–4 (E10 tuning) | 800–819 |
| Continuous shock | slot worlds 1000–1019, decisions 0–4 | slot worlds 1400–1519, decisions 900–919 |
| Slot-world comparison with a coupled model | 1100–1159 | 1200–1319 |
| Calibration | recalibration 1500–1539 | 1200–1319 (never fitted) |
| Generalization | 0–4 of each variant | 1600–1619 |

## Commands

```bash
make test                # unit tests; they include checks of the theory and of the saved tables
make tables              # rebuild every summary from its saved rows; fails if a saved table differs
make check-repro         # seeds do not overlap; every table has a summary and a manifest
```

| Result | Command | Rows saved |
|---|---|---|
| Shared-premise theory | `make theory` | no (closed forms) |
| Justification graph benchmark | `make graphs` | `justification_graph_benchmark.csv.gz` |
| Coupled-model comparison | `make coupled-hmm` | `coupled_hmm_baseline.csv.gz` |
| Dependency robustness | `make robustness` | `dependency_robustness.csv.gz` |
| Verification policies | `make verification` | `verification_policy_benchmark.csv.gz` |
| Continuous shock | `make continuous-shock` | `continuous_shock.csv.gz` |
| Calibration (needs the coupled-model comparison first) | `make calibration` | `calibration_benchmark.csv.gz` (recalibration rows; test rows are the coupled-model comparison's) |
| Generalization | `python experiments/generalization_analysis.py` | `generalization_analysis.csv.gz` |
| Scalability | `make scalability` (`QUICK=--quick` for the small ranges) | no (timings) |
| ToolSandbox uncertainty | `make e11-uncertainty` | `e11_uncertainty_gpt-6-luna_counts.csv.gz` |

Each run writes `<name>.json` (the numbers), `<name>.md` (the tables) and `<name>.manifest.json` (commit, configuration, seeds, models). `--summarise` rebuilds the tables from the saved rows without rerunning anything.

## Checks before sharing the code

```bash
make check-submission                  # scan tracked files for e-mail addresses, home paths and repository owner URLs
make check-submission PAPER=paper.md PDF=paper.pdf
```

Names and institutions cannot be listed in a public file. Put them, one regular expression per line, in `.anonymity_patterns` (untracked; it is in `.gitignore`) and the same command checks for them.
