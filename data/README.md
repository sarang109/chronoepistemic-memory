# Data

`real_spells.json.gz` holds the validity spells behind `results/real_hazards.*`: for each source, rows of
`[slot id, start day (days since 1970-01-01), length in days, ended by a change, value code]`.  Two rows of a slot
have the same value code if they had the same value, so a value that returns can be told from one that never changed;
the values are not stored.  Retrieved 10 December 2026.

| Source | Origin |
|---|---|
| `wikidata: *` | Statements with start and end qualifiers from query.wikidata.org (CC0). Slot ids are entity ids. |
| `pypi: latest version` | Release upload times of 30 popular packages from the PyPI JSON API |
| `npm: latest version` | Release times of 20 popular packages from the npm registry |
| `repository: *` | `package.json` history of the repositories below, up to the commits listed |

| Repository | Commit |
|---|---|
| github.com/expressjs/express | `43fca52d28a422c8be48fd489cbd4f2d6152bab6` |
| github.com/axios/axios | `26fd9fd43a0c8690341a4254abcd60649c27e9c2` |
| github.com/vuejs/vue | `9e88707940088cb1f4cd7dd210c9168a50dc347c` |

Reproduce: `python experiments/real_hazards.py`.  Fetch again: add `--refresh --repo PATH`.
LongMemEval is not included; download it from its authors.
