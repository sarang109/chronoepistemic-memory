# Chronoepistemic Memory for AI Agents

## Survival-weighted Justification Revision (SJR): a research and implementation blueprint for what an agent should remember, forget, and reconsider when facts change

**Version 1.0, 10 December 2026**
**Companion code:** `cem/` (reference library) · `experiments/` (pilot) · `tests/` (executable claims) · `examples/` (worked traces)

---

### Status of the claims in this document

The document mixes four kinds of statement, and labels each one:

| Label | Meaning |
|---|---|
| **[Literature]** | Reported by others. The 2026 entries were compiled on 10 Dec 2026 from abstracts and search snippets. Read each paper before citing its numbers. |
| **[Proved]** | A theorem with a proof in §7 and an executable check in `tests/test_core.py`. |
| **[Pilot]** | Measured by `experiments/pilot_simulation.py` on a *synthetic, controlled world* (§9.1). This is evidence that the mechanism works. It is not evidence of real-world gains. |
| **[Proposed]** | Designed but not yet run: the benchmark, real-data and production studies in §9.2–9.4. |

No production logs were used, and none are claimed. The production scenarios in §2.2 and §9.5 are illustrative composites. Their outputs come from the real library.

---

## 0. Executive summary

Long-lived agents remember. Assistants with persistent memory, coding agents with repository memory, and enterprise copilots with shared knowledge stores all keep what they learn. None of them reliably un-remember. The 2026 literature documents the failure from several directions:

- Agents reuse invalid memories ([Memora], ACL Findings 2026).
- They miss implicit invalidations ([STALE]).
- They keep conclusions after the premises behind them are withdrawn ([AGM-Bench], [Do LMs Rethink After Retraction?]).
- They largely fail when asked to forget ([BEMULA]).
- Their consolidation step flattens the temporal shape of facts ([Consolidation Flattens]).

Proposed fixes fall into three families, and each solves one slice of the problem:

1. **Deterministic supersession**: newest same-key fact wins ([MemStrata], [TEPA]).
2. **Binary dependency cascades**: invalidate whatever a changed fact supported ([StateGraph], [PACMI], [Dependency-Tethered]).
3. **Bayesian confidence updating**: weigh evidence by source reliability ([Nous]).

The Nous authors report that their Bayesian memory gives *little gain over last-write-wins* on LoCoMo. Their explanation is that the benchmark rarely contains conflicting evidence of differing reliability.

**The thesis of this blueprint.** Remembering, forgetting and reconsidering are one inference problem. Every memory slot is the observation of a *latent process that changes over time*, reported by sources of unequal reliability. Conclusions inherit validity from their premises, and the permission to hold a fact is separate from its truth. From this thesis we derive **Survival-weighted Justification Revision (SJR)**, which has five parts:

1. **An append-only, bitemporal epistemic ledger.** Nothing true is ever overwritten. Supersession is a *view* over the ledger, so historical questions stay answerable.
2. **An exact Bayesian filter for each slot** under a continuous-time jump process with per-relation change rate λ_r and per-source reliability ρ_s. Last-write-wins and majority voting are provable *limits* of this filter (Theorem 1). A closed-form decision boundary separates "the world changed" (KM-update) from "the earlier report was wrong" (AGM-revision) (Theorem 2).
3. **Self-supervised hazard learning.** λ_r is fitted by type-II maximum likelihood from the agent's own ledger, with no labels. This gives every relation class a learned **half-life**. It is what lets the agent detect *silent* staleness, where facts expire without any contradicting report.
4. **A graded truth-maintenance graph.** Derived beliefs combine their justifications as a noisy-OR of noisy-ANDs. Evaluation is lazy and time-indexed, labels use hysteresis, and propagation is incremental with exactness and error bounds (Theorems 5 and 7).
5. **Three orthogonal forgetting operations.** *Supersede* acts on the truth axis and never deletes. *Archive* acts on the utility axis. *Erase* acts on the permission axis and cascades through derivations, with a completeness guarantee (Theorem 6). A **value-of-information reconsideration policy** decides when to re-verify instead of acting, and has closed-form re-verification horizons (Theorem 8).

**A separation result [Proved].** Theorem 3 shows that every memory that revises only when new evidence arrives pays an unavoidable penalty in calibration and in decision cost. This includes every 2026 system reviewed in §3.3. The penalty is at least the variance of the fact's validity over the spread of query delays. No amount of care about *which* evidence to trust removes it; only a time-aware memory such as SJR does. Under exponential query delays the worst case occurs at the golden ratio, r = φ.

**Pilot evidence [Pilot].** The controlled world has 600 slots, 4 relation classes with half-lives from 7 to 1,040 days, 4 sources with reliability from 0.65 to 0.99, about 41k reports per seed, and 5 seeds. Against last-write-wins supersession, SJR with *learned* hazards:

- raises current-value accuracy from **0.751 to 0.806**;
- cuts the Brier score by **53%** (0.249 to 0.116) and the calibration error from 0.249 to **0.023**;
- cuts the expected cost of acting on memory by **71%** (2.50 to 0.72; error cost 10× verification cost);
- on derived beliefs, reaches a Brier score of **0.024**, against 0.047 for a binary dependency cascade and 0.920 for no cascade.

The learned half-lives land within 8–13% of the truth for the three faster-changing relations (+9%, +8%, +13%). They are biased long (+36%) for the slowest relation, as §9.1 explains. Erasure leakage through derived memories is 0, against 1.0 without lineage; this holds by construction (Theorem 6). Performance degrades gracefully when the noise model is deliberately misspecified, for example when sources repeat outdated values.

The rest of the document gives the research questions (§4), the formal model (§5), the algorithm (§6), the proofs (§7), an implementation blueprint down to schema and APIs (§8), and an empirical programme that runs from the pilot through public benchmarks to real-world temporal data and a production shadow deployment (§9). It closes with a manuscript plan (§10).

---

## 1. Why this matters now

Persistent memory has moved from research to default product behaviour. Consumer assistants, coding agents (repository memory files and long-running sessions) and enterprise agent platforms ship memory stores. Memory layers such as Mem0, Zep/Graphiti, Letta and Cognee are common infrastructure. The economics changed too. Storing everything is cheap, but *acting on a stale belief* is expensive. The agent ships a badge to the old address, runs the old test command after a migration, quotes a superseded price, or suggests a medication dose from last year's prescription.

Three properties of production make the problem structural rather than incidental:

1. **Staleness is mostly silent.** Users rarely announce that a previously stated fact has stopped being true. A system that only revises on an explicit contradicting report will hold stale beliefs indefinitely. Every supersession-only design shares this flaw.
2. **Memories are increasingly derived.** Consolidation, reflection and summarisation write *conclusions* such as "user prefers morning meetings" or "run `npx jest` before committing". These outlive their reasons. The 2026 lineage work, including [Dependency-Tethered], [PACMI], [StateGraph], [MemShift] and [Structural Lineage vs Stale State], exists because of this failure. One study reports that correcting a source fact while leaving its derived conclusion in place dropped post-correction accuracy from 0.996 to 0.907 [Literature].
3. **Forgetting has become a legal and ethical requirement, not only an efficiency concern.** Data protection law, such as GDPR Article 17, and user expectations require that "forget this" also removes everything *inferred* from it. [BEMULA] shows that current systems largely fail at this.

---

## 2. Problem statement

### 2.1 The questions in one sentence each

- **Remember:** which observations to admit, and with what provenance, modality and reliability.
- **Forget:** three different things. *Supersede* means it is no longer true, but keep it for history. *Archive* means it is no longer useful in the hot path. *Erase* means the agent is no longer permitted to hold it, nor anything derived from it.
- **Reconsider:** when to lower confidence, how to tell a changed world from a wrong report, which conclusions to re-check when a premise moves, and when to stop and ask instead of acting.

### 2.2 Failure taxonomy (production-motivated)

| ID | Failure | Illustrative production instance | Systems that exhibit it |
|---|---|---|---|
| F1 | **Silent staleness**: a fact expires with no contradicting report | Assistant ships to a home address the user left 14 months ago | Every supersession-only or append-only store |
| F2 | **Update/revision confusion**: a contradiction is treated as a world change when it was noise, or the reverse | A low-quality email parse ("Portland" from a newsletter footer) overwrites a confident, recent user statement | Last-write-wins; LLM arbitration |
| F3 | **Orphaned conclusions**: a derived memory outlives its premises | Coding agent keeps "run jest" after the repo migrated to vitest | Reflection and consolidation memories without lineage |
| F4 | **Reliability blindness**: sources treated as equally credible | A hearsay report ("my colleague said you moved") overrides a verified tool/API value | Last-write-wins; recency heuristics; similarity-keyed stores |
| F5 | **Consolidation drift**: summaries erase temporal shape and provenance | "User lives in Seattle" merged from 2023 and 2026 mentions without dates | Summarising memories |
| F6 | **Derivative leakage on erasure**: "forget X" deletes X but not what was inferred from X | After erasing a diagnosis, "remind about endocrinologist" persists | Nearly all deployed memory layers |
| F7 | **Historical amnesia**: destructive overwrite loses "what was true then" | "Which test runner did we use when the bug was introduced?" cannot be answered | Overwrite-in-place stores |
| F8 | **Belief flapping**: confidence oscillates around a threshold and the agent's behaviour flips | Assistant alternates between two addresses from turn to turn | Threshold-only confidence systems |

---

## 3. State of the art (as of 10 Dec 2026)

### 3.1 Classical foundations [Literature]

- **AGM belief revision.** Alchourrón, Gärdenfors and Makinson (1985) give rationality postulates for revising a belief set by new information. **Iterated revision** is due to Darwiche and Pearl (1997). **Non-prioritised revision**, where new input need not be accepted, is surveyed by Hansson (1999).
- **Update versus revision.** Katsuno and Mendelzon (1991) distinguish *revising* beliefs about a static world, where we were wrong, from *updating* them for a changing world, where the world moved. Most LLM memory systems conflate the two. SJR makes the distinction a posterior quantity (Theorem 2).
- **Truth maintenance.** Doyle's JTMS (1979) relabels conclusions when a justification loses support. de Kleer's ATMS (1986) tracks assumption environments. SJR's graph is a graded, time-indexed JTMS.
- **Temporal reasoning and databases.** The event calculus (Kowalski and Sergot, 1986) handles persistence of fluents. Bitemporal data models (Snodgrass) separate *valid time* from *transaction time*.
- **Memory and forgetting.** Ebbinghaus's forgetting curve. The rational analysis of memory (Anderson and Schooler, 1991) shows that the need for an item decays as a power law of time and use. This motivates SJR's *utility* axis, which is kept separate from the *truth* axis.
- **Truth discovery and crowdsourcing.** Dawid and Skene (1979) jointly estimate truth and source reliability. Subjective logic (Jøsang, 2016) offers an alternative calculus of uncertain opinions.
- **Knowledge editing in model weights.** ROME/MEMIT, MQuAKE and RippleEdits (Cohen et al., 2024) show that editing one fact leaves its *ripple consequences* unedited. This is the in-weights analogue of F3.

### 3.2 LLM agent memory, 2023–2025 [Literature]

- MemGPT/Letta (Packer et al., 2023) introduced OS-style paging of context.
- Generative Agents (Park et al., 2023) score memories by recency, importance and relevance, then reflect into higher-level memories. This is the template for derived memories *without* lineage.
- Mem0 (Chhikara et al., 2025) uses LLM-decided ADD/UPDATE/DELETE/NOOP operations, which amounts to LLM arbitration of conflicts.
- Zep/Graphiti (Rasmussen et al., 2025) is a temporal knowledge graph with `valid_at`/`invalid_at` edges. It sets intervals only when a contradicting fact arrives.
- A-MEM (Xu et al., 2025) builds Zettelkasten-style linked notes.
- Benchmarks: LoCoMo (Maharana et al., 2024); LongMemEval (Wu et al., 2025), which has a *knowledge-update* category; MemoryAgentBench (Hu et al., 2025), which has *conflict resolution* and *selective forgetting* competencies.

### 3.3 The 2026 wave: belief-centric memory [Literature]

| Work | Core idea | What it leaves open, and how SJR addresses it |
|---|---|---|
| **Kumiho** (arXiv 2603.17244) | Graph-native cognitive memory. Formal AGM semantics for versioned memory operations | Symbolic and prioritised. No uncertainty, no learned change dynamics, no silent staleness |
| **Belief Memory** (2605.05583) | Agent memory under partial observability | Our slot process is an explicit POMDP-style latent state with learned dynamics |
| **STALE** (2605.06527) | Benchmark of 400 implicit-conflict scenarios (1,200 queries, contexts up to 150K tokens). CUPMem baseline | Detects *implicit* invalidation. Does not model *time-driven* invalidation |
| **MemConflict** (2605.20926) | Benchmark of long-term memory under conflicts | Evaluation target for SJR (§9.2) |
| **Memora / FAMA** (2604.20006; ACL Findings 2026) | Forgetting-Aware Memory Accuracy penalises reliance on obsolete memory. Memory agents give "marginal improvements" | Evaluation target. SJR's calibrated validity is designed to optimise FAMA |
| **RoMem** (2604.11544) | Temporal KG embeddings with continuous phase rotation; append-only, no destructive overwrite. Argues LLM arbitration is impractical at millions of facts | Embedding-based. SJR is exact per slot and interpretable |
| **Nous** (2606.22030) | Bayesian, reliability-conditional updating with a provenance-capped poisoning defence. Little gain over LWW on LoCoMo | **Theorem 1 explains the null result**: with reliable sources, Bayes collapses to LWW. SJR adds the time dimension, where the gains occur |
| **MemStrata** (2606.26511) | Deterministic supersession per (subject, relation). Cosine similarity separates contradiction from duplication with AUROC 0.59, near chance | Supersession is SJR's ρ→1 limit. SJR keeps key-based slots but adds reliability and survival |
| **TEPA** (2608.07429) | Track validity alongside relevance; revoke contradicted same-key facts before retrieval; archive for audit | Same as above. Binary validity |
| **HiGram** (2608.05095) | Hierarchical graph memory with path-level localisation and rewrite | Structural efficiency. Complementary |
| **PLANFENCE** (2609.03340) | Fresh shared facts do not imply a valid plan. Dependency-scoped validation for distributed agents | Plans are derived beliefs. SJR grades them continuously and decides re-validation by value of information |
| **Provenant Memory** (2609.25054) | Typed operations over a provenance ledger. Fewer stale answers | Ledger-first like SJR. No probabilistic dynamics |
| **Epistemic admission** (2609.30813) | Benchmark of what enters *shared* agent memory | SJR's admission rules (§6.1) plus reliability estimation |
| **Consolidation Flattens** (2609.36457) | Consolidation removes the temporal shape of user facts | Motivates lineage-preserving consolidation (§8.5) |
| **Memory Is a Derivation** (2609.36130) | The distributed-evidence paradox in long-term agents | Supports treating memory as an inferred view |
| **PACMI** (2610.05732) | Provenance-aware *cascading* invalidation. Retraction should be non-destructive for historical queries | Binary cascade. SJR is graded, has alternative support, and is time-indexed |
| **Dependency-Tethered Memory** (2610.25123) | "Memories that outlive their reasons" in tool-using agents | Same as above |
| **BEMULA** (2610.18052) | Memory-unlearning benchmark: 50 dialogues, 135 forget requests, 1,742 questions. Current systems largely fail | SJR's derivative erasure (Theorem 6) targets this directly |
| **Memory as Belief / BEAM** (2610.25119) | Bayesian evolution of memory *usefulness* for self-evolving agents | The utility axis. Orthogonal to SJR's truth axis |
| **StateGraph** (2611.02912) | Dependency-aware state revision. Counterfactual edge tests. Invalidates only when no independent support remains | Closest prior work. SJR adds survival-weighted *graded* confidence, learned hazards and value-of-information re-verification |
| **Dependency-Aware Context Graphs** (2611.19859) | "When facts change, which decisions break?" | Same family |
| **MemShift** (2611.02338) | Separates *detection* from *repair* in LLM-derived personal memory | SJR separates them as filter/propagation versus re-materialisation |
| **HabitusMem** (2611.25855) | Belief memory over *evolving* user preferences | A preference is a slot with a long half-life. SJR learns it |
| **Structural Lineage vs Stale State** (2611.35443) | When does a memory descendant need repair? | Our Theorem 5 bound and Theorem 7 hysteresis answer a graded version |
| **Do LMs Rethink After Retraction?** (2611.37980); **AGM-Bench** (ICLR 2026) | LLMs show *belief inertia*: they keep retracted information. They also cause *collateral damage*: they retract unaffected beliefs | Motivates keeping revision *outside* the LLM, in an explicit calculus |
| Also relevant | MemGuard (2605.28009), MemLeak (2606.29788), FiFA (2512.12856), Stale/Misattributed/Late (2610.10265), GAM (2604.12285), Time and Space (2611.16492), Graph-based personalised memory survey (2609.08599) | Contamination, leakage, privacy and representation |

> No item numbered in the arXiv 2612 range (December 2026) turned up on these topics when this was compiled. The newest relevant items found are the November 2026 papers above. Re-run the literature sweep before submission (§10.4).

### 3.4 Gap analysis: what nobody does yet

- **G1. Time-driven invalidation.** Every 2026 system revises *on evidence*. None predicts that a fact has *probably expired* in the absence of evidence, using learned, relation-specific dynamics. Theorem 3 proves that better handling of evidence cannot close this gap.
- **G2. A principled update/revision decision.** Systems either always accept the newer report (supersession) or ask an LLM (arbitration). None computes the posterior that the world changed against the posterior that the report was wrong, which would depend on time elapsed, source reliability and volatility.
- **G3. Graded and alternative-support maintenance with guarantees.** Cascades are binary, and StateGraph's "independent support path" is the closest thing to alternative support. None gives exactness or error bounds for incremental propagation, or a no-flapping guarantee.
- **G4. Unified forgetting semantics.** Truth (supersede), utility (archive) and permission (erase) are conflated. Derivative erasure has no correctness criterion.
- **G5. Acting under memory uncertainty.** No system decides *when to re-verify* by value of information. Agents either trust memory blindly or hedge everything.
- **G6. Evaluation.** No benchmark has ground truth for *silent* staleness, heterogeneous source reliability (the Nous authors' diagnosis), *and* derivative erasure together.

SJR is designed to close G1–G5 in one calculus. §9 is designed to close G6.

---

## 4. Research questions and hypotheses

**Main research question.** Can an agent memory that treats every fact as the observation of a latent, time-varying process maintain calibrated, consistent and governable beliefs better than supersession-based, cascade-based and LLM-arbitrated memories, at production latency? Such a memory has learned per-relation hazards, per-source reliability, graded justification lineage, and a three-axis forgetting semantics. The comparison covers conflicting observations, staleness and support withdrawal.

| ID | Sub-question | Hypothesis (falsifiable) | Primary metric |
|---|---|---|---|
| **RQ1** | Can a memory tell a *changed world* from a *wrong report*? | H1: SJR's update/revision posterior beats LWW and LLM arbitration on conflict-resolution accuracy, and the gain grows with spread in source reliability | Conflict-resolution accuracy (MemoryAgentBench CR, MemConflict, STALE); accuracy against reliability spread |
| **RQ2** | Can relation half-lives be learned from the agent's own ledger, and do they detect silent staleness? | H2a: the type-II ML half-life lands within ±25% of truth given ≥ 50 slot histories per relation. H2b: validity confidence separates stale from fresh answers with AUROC ≥ 0.80 where supersession scores 0.5 | Half-life error; stale-detection AUROC; FAMA |
| **RQ3** | Does graded justification maintenance cut orphaned conclusions without collateral damage? | H3: lower derived-belief Brier than binary cascades, with fewer collateral retractions (AGM-Bench "collateral damage") | Derived Brier; belief-inertia rate; collateral-damage rate |
| **RQ4** | Does three-axis forgetting give complete erasure while keeping historical answers? | H4: zero derivative leakage on BEMULA-style probes, with no loss of historical-query accuracy relative to append-only stores | Leakage rate; historical-query accuracy; retained-utility accuracy |
| **RQ5** | Does value-of-information reconsideration lower the cost of acting on memory? | H5: cost below both never-verify and always-verify, near the oracle | Cost per decision; verification rate; user burden |
| **RQ6** | Is it deployable? | H6: p95 write latency under 5 ms and read overhead under 2 ms per retrieved slot, excluding LLM extraction; token overhead of epistemic rendering under 15% | Latency; tokens; cost |

---

## 5. Formal model

### 5.1 Objects

- **Entities and relations.** A *slot* is a pair σ = (subject, relation). Each relation r belongs to a *relation class* with change rate λ_r. Examples: `home_city`, `employer`, `test_runner`, `current_project`, `dietary_preference`.
- **Observation.** o = (id, σ, value v, source s, t_event, t_recorded, modality μ, text). The modality μ is one of {assert, negate, plan, hypothetical, reported_by_other, inferred}. Only assertive modalities condition the slot. The others are stored for provenance.
- **Ledger.** 𝓛 is an append-only multiset of observations plus tombstones. It is **bitemporal**: valid time is t_event and transaction time is t_recorded.
- **Belief.** A time-indexed distribution b_σ(t) over the slot's domain. It is a function of 𝓛, the parameters θ = {λ_r, ρ_s} and the query time t.
- **Derived belief.** d carries a set of justifications J(d) = {(P_k, L_k, q_k)}. Here P_k is a set of premise propositions ("σ = v" or another derived belief), L_k is the *lineage*: the set of observation ids the deriving model actually read, and q_k ∈ (0,1] is the reliability of the inference step.

### 5.2 The slot process (the generative model of change)

For each slot σ with relation class r, and a domain of size D (possibly huge; unseen values are tracked as one exchangeable residual):

```
X_σ(t)  is a continuous-time Markov jump process:
        holding time ~ Exponential(λ_r);  on a jump, X moves to a uniformly random different value.

A report from source s at time t:
        P(report = v | X_σ(t) = v)      = ρ_s
        P(report = v | X_σ(t) = u ≠ v)  = (1 − ρ_s) / (D − 1)
```

A source may also **deny** a value ("I no longer live in Seattle", modality `negate`). It answers the yes/no question "is X = v?" correctly with probability ρ_s:

```
P(denies v | X_σ(t) = v) = 1 − ρ_s,        P(denies v | X_σ(t) ≠ v) = ρ_s
```

A denial multiplies the odds of v against every other value by (1 − ρ_s)/ρ_s and leaves all other ratios unchanged. Version 1.0 stored denials but did not condition on them.

The prediction step over a gap Δ is the exact transition law of this chain. It includes paths that leave v and later return to it:

```
P(X(t+Δ) = v) = 1/D + ( P(X(t) = v) − 1/D ) · e^(−κΔ),        κ = λ_r · D/(D − 1)        (1)
```

As D → ∞, κ → λ_r and (1) becomes P(X(t) = v)·e^(−λ_r Δ). The correction step multiplies by the report likelihood and renormalises. Both steps are exact and cost O(K_σ), where K_σ is the number of distinct values ever observed for σ.

**Interpretation.** 1/λ_r is the mean validity time and ln 2/λ_r is the **half-life** of facts of class r. Some approximate figures: an employer half-life of years, a current project of weeks, a travel location of days, a dietary preference of years. A *Weibull* or *semi-Markov* extension (hazard that depends on age) is a drop-in replacement for (1) when "freshly changed facts are stickier" (§8.7).

### 5.3 The three axes of an item's status

| Axis | Values | Changed by | Effect |
|---|---|---|---|
| **Truth** | probability p ∈ [0,1], label IN / OUT / UNCERTAIN | evidence, time, premise changes | Ranking, rendering, re-verification. **Never deletes** |
| **Utility** | activation A (ACT-R base-level: A = ln Σ_j (t − t_j)^(−δ)) | use, recency | Hot/warm/cold tiering (**archive**). Lineage anchors are kept |
| **Permission** | allowed / erased (with legal basis) | user request, retention policy, consent revocation | **Erase** with derivative cascade. Overrides truth and utility |

### 5.4 Epistemic operations

| Operation | Trigger | SJR implementation |
|---|---|---|
| *Remember* | Assertive observation admitted | Append to ledger; filter step (1) plus correction |
| *Revise* (we were wrong) | Contradicting report; posterior says the earlier report was noise | Handled inside the filter (Theorem 2). No overwrite |
| *Update* (the world changed) | Contradicting report; posterior says a change happened | Same filter, other posterior branch. History preserved |
| *Decay* | Time passes | Prediction step (1); hazard refit |
| *Retract / cascade* | Premise confidence changes | Graded justification propagation (Alg. 4) |
| *Re-weight* | A source's reliability is revised (e.g. it was found to be poisoned) | Replay the affected slots with the new ρ_s: **retroactive re-scoring** |
| *Supersede* | Posterior mass moves to a new value | View-level only; history remains queryable |
| *Archive* | Low utility | Move to cold tier; lineage and tombstone-capable |
| *Erase* | Permission withdrawn | Tombstone plus derivative cascade (Alg. 5) plus re-materialisation |
| *Reconsider / verify* | Decision about to use a belief with (1 − p)·C_err > C_v | Ask the user, call a tool, or re-read the source; the result enters as a high-ρ observation |

---

## 6. The SJR algorithm

### 6.1 Write path (Algorithm 1)

```
Algorithm 1  OBSERVE(turn or tool result x, time t)
    # LLM → JSON: (subject, relation, value, modality, span, source)
 1  candidates ← EXTRACT(x)
 2  for c in candidates:
        # entity resolution + relation ontology; see §8.3
 3      σ ← CANONICALIZE(c.subject, c.relation)
        # plans and hypotheticals: provenance only
 4      if c.modality ∉ ASSERTIVE: APPEND(𝓛, c); continue
        # STALE-type
 5      if IMPLICIT_CONFLICT(c, related slots): add an implied report to each affected slot
 6      o ← APPEND(𝓛, c)                       # append-only, bitemporal
 7      (v*, p*) ← MAP(filter_σ, t)
 8      RELIABILITY.score(c.source, c.value, v*, p*)                    # gated Dawid–Skene-lite
        # late reports replay exactly
 9      if t < filter_σ.t: REPLAY(σ) else FILTER_STEP(σ, o, ρ̂_s, λ̂_r)
        # for the event-driven label propagation of Alg. 4
10      MARK_DIRTY(σ)
```

**Admission rules (what to remember).** Admit when the content is *attributable* (has a source), *slottable* (maps to a canonical subject and relation, or is free text with an embedding), and *not merely conversational*. Store the modality. Never store a derived memory without citations; this is the **cite-or-don't-write** rule (§6.4).

### 6.2 Slot filter (Algorithm 2)

```
Algorithm 2  FILTER_STEP(σ, o = (t, v, s), ρ, λ)
 1  A ← exp(−κ (t − t_σ)) with κ = λ·D/(D − 1);  c ← (1 − A)/D      # exact transition (1)
 2  for each known value u:  p_u ← A·p_u + c
 3  r ← A·r + c                       # residual mass of each never-seen value
 4  if v unseen: p_v ← r                       # promote from residual
 5  w ← (1 − ρ)/(D − 1)
 6  for each known u: p_u ← p_u · (ρ if u = v else w);  r ← r·w
 7  normalise so Σ_known p_u + (D − K)·r = 1;  t_σ ← t
 8  return predictive likelihood ρ·p_v^− + w·(1 − p_v^−)       # used by Alg. 3
```

A query at time t' ≥ t_σ applies step 2 *virtually* and does not mutate the filter. Any past time can be queried by replaying the ledger *as of* a transaction time (a bitemporal query).

### 6.3 Self-supervised hazard learning (Algorithm 3)

```
Algorithm 3  FIT_RATE(relation class r)
    # from the agent's own ledger
 1  S ← { [(t_i, v_i, ρ̂_{s_i})]_i  for every live slot σ of class r }
 2  ℓ(λ) ← Σ_{seq ∈ S} Σ_i log PREDICTIVE_i(λ)          # exact marginal likelihood via Alg. 2
 3  λ̂_r ← argmax ℓ  over a log-grid [1/5000, 2] per day, then golden-section refinement
 4  optional: hierarchical shrinkage  log λ_r ~ N(μ_class-family, τ²);  per-user offsets
 5  REPLAY all slots of class r with λ̂_r
```

No labels are needed. Confirmations (same value re-reported) are evidence of persistence. Changes are evidence of hazard. Noise is absorbed by ρ. Refits run on a schedule (nightly, or with doubling intervals). In the pilot they took under a second per relation class for 150 slots.

**Shrinkage for sparse relations.** A slow relation shows few changes in a short ledger, and maximum likelihood is then poorly determined (the pilot's +36% for `preference`). `fit_rate` accepts a log-normal prior (rate, sd) and returns the MAP estimate. Priors can come from public duration data (§9.3) at cold start, or from the pooled population: `fit_hierarchical` fits a relation across all users and then shrinks each user's estimate towards it.

**Age-dependent hazards (`cem/phase.py`).** The exponential law says a fact held for ten years is as likely to change tomorrow as one learned today. A *phase-type* holding time removes the assumption: hyperexponential phases give a falling hazard (some values are sticky), Erlang phases a rising one (terms, leases, contracts). The filter tracks mass per (value, phase). Mass that stays on a value evolves by exp(TΔ), and mass that leaves is spread uniformly with the initial phase distribution. With one phase this equals (1) exactly; with several it is exact as D → ∞, with error O(1/D) from paths that leave a value and return. Theorem 3 parts (i)–(iii) hold unchanged, since they assume nothing about the change process.

To choose a law, fit exponential and Weibull duration models with right censoring (`cem/survival.py`) and compare AIC. A Weibull shape below 1 calls for hyperexponential phases, above 1 for Erlang phases.

### 6.4 Graded justification maintenance (Algorithm 4)

The confidence of a derived belief d at time t is

```
c_t(d) = 1 − Π_k ( 1 − q_k · Π_{p ∈ P_k} c_t(p) )
    (noisy-OR over justifications of noisy-ANDs over premises)
c_t("σ = v") = b_σ(t)(v)
    (slot premises read the filter at time t)
c_t(obs:o) = 1 while o is not erased                          (lineage anchors)
```

```
Algorithm 4  PROPAGATE(changed set Δ, ε)
    # insertion order is topological: premises must pre-exist
 1  heap ← children(Δ) keyed by topological rank
 2  residual[·] ← 0
 3  while heap not empty:
 4      k ← pop-min-rank;  new ← EVAL(k);  δ ← |new − c(k)| + residual[k]
 5      c(k) ← new;  RELABEL_WITH_HYSTERESIS(k, hi, lo)
        # residual accumulator
 6      if δ > ε: push children(k); residual[k] ← 0  else residual[k] ← δ
 7  emit label transitions (IN→OUT, OUT→IN, →UNCERTAIN) as events for re-verification
```

**Lazy, time-indexed reads.** Because premise confidence decays continuously, reads evaluate c_t(d) on demand with memoisation (`JustificationGraph.evaluate`). Event-driven propagation exists for *alerts*: "your plan for Friday depends on a premise that just changed".

**Cite-or-don't-write.** The deriving LLM must return premise ids and lineage ids with every derived memory. Derived memories with no citations are rejected, or stored as low-q orphans that get re-verified on first use.

### 6.5 Three-axis forgetting (Algorithm 5)

```
Algorithm 5  ERASE(observation o, legal basis β, time t)
    # content and value destroyed; keyed MAC kept for audit
 1  TOMBSTONE(o, β, t)
 2  E ← {obs:o};  R ← ∅;  work ← children(obs:o)
 3  for d in work (topological order):
        # drop every justification tainted by o
 4      J(d) ← { j ∈ J(d) : obs:o ∉ ancestors(j) }
 5      if J(d) = ∅:  E ← E ∪ {d};  work ← work ∪ children(d)
 6      else:  R ← R ∪ {d}
        # value-level erasure: no other live report mentions the value
 7  if value(o) is unsupported:  repeat 2–6 from the proposition node "slot(o) = value(o)"
        # anything that read a repaired node's old text is also stale
 8  W ← R ∪ descendants(R);  WITHHOLD(W)
 9  for d in W (topological order):  RE-MATERIALISE(d) from the surviving J(d); un-withhold
        # learned parameters must forget o too
10  REPLAY(ledger);  REFIT(fitted rates)
11  purge E from vector indexes, caches, summaries, and fine-tuning queues; write an erasure receipt
```

Withholding fails closed: until a derived memory is rewritten from its surviving premises, it can still be *reasoned with* (its confidence is maintained) but its text is never rendered. The rewriter receives the surviving premises only, never the old text.

`ARCHIVE` changes only the storage tier and the retrieval prior. `SUPERSEDE` is never an operation at all, because it is what the filter's posterior already says.

### 6.6 Reconsideration (Algorithm 6)

```
Algorithm 6  BEFORE_ACT(decision δ that depends on beliefs B, error cost C_err(δ), verify cost C_v)
    # joint validity of everything δ relies on
 1  p ← c_t(B)
 2  if (1 − p)·C_err ≤ C_v:  act
 3  else:  # pick the most decision-relevant doubt per unit of verification cost
           π* ← argmax_π  (∂c_t(B)/∂c_t(π)) · (1 − c_t(π)) / C_v(π)
 4         VERIFY(π*) via ask-user | tool call | re-read source   → new high-ρ observation → OBSERVE
 5         goto 1
```

The **re-verification horizon** of relation r (Theorem 8) is precomputed: τ*_r = ln(p₀ / (1 − C_v/C_err)) / λ_r. It drives proactive refresh, for example "re-confirm the shipping address if the last confirmation is older than 37 days".

### 6.7 Retrieval and epistemic rendering

```
score(m | query, t) = relevance(m, query) × validity_t(m)^α × utility_t(m)^β
    (validity = c_t, utility = activation)
```

Retrieved items are rendered with their epistemic status, so that the LLM can hedge, ask, or answer a historical question correctly:

```
- user.home_city = 'Seattle'  [p=0.78; last evidence 11d ago; half-life 624d; current]
- (derived) Ship the new office badge to the Seattle address  [p=0.70]
```

This output is real (`examples/scenarios.py`, S1). Superseded values are retrievable *only* for queries classified as historical ("where did I live in 2024?"), by a bitemporal as-of lookup.

### 6.8 Complexity

| Operation | Cost |
|---|---|
| Write (filter step) | O(K_σ) per report; K_σ ≤ a few dozen in practice. Pilot: about 4.4 µs per report in pure Python |
| Read (slot) | O(K_σ) |
| Read (derived) | O(\|ancestors(d)\|) with memoisation |
| Propagation | O(\|desc(Δ)\| log \|desc(Δ)\|); ε-truncation bounds the work |
| Hazard refit | O(G · N_r · K̄) for G grid points and N_r reports of class r; offline/nightly |
| Erasure | O(\|desc(o)\| + reindex) |

---

## 7. Theory

Notation: b_t(v) is the filter posterior, ρ is the reliability of the newest report, a = e^(−λΔ), and D is the domain size.

### Theorem 1 (Generalisation: supersession and voting are limits of SJR) [Proved]

*(i)* For any λ ≥ 0 and D ≥ 2: as ρ → 1, the posterior after a report v converges to the point mass on v. SJR's MAP then equals last-write-wins.
*(ii)* For λ = 0 and a common reliability ρ > 1/D: after N reports in which value v occurs n_v times, b(v) ∝ ρ^(n_v) · w^(N − n_v) with w = (1 − ρ)/(D − 1). The MAP is the most frequent value, so SJR equals majority voting, and order does not matter.
*(iii)* With heterogeneous ρ_s and λ = 0, SJR equals reliability-weighted voting with weights log(ρ_s / w_s). This is the static Bayesian memory of the Nous family.

*Proof.* (i) In the correction step, values u ≠ v are multiplied by w = (1 − ρ)/(D − 1) → 0, and v is multiplied by ρ → 1. The prior mass on v is positive after promotion from the residual, which is positive for D < ∞ and any finite Δ (by (1)). Normalisation gives b(v) → 1. (ii) With λ = 0 the prediction step is the identity, so the posterior is the prior (uniform) times the product of likelihoods. Taking logs, b(v) is proportional to n_v·log ρ + (N − n_v)·log w, which is increasing in n_v iff ρ > w, iff ρ > 1/D. (iii) The same argument with per-report weights. ∎

**Corollary (why Bayesian memory showed no gain on LoCoMo).** When every source is near-reliable (ρ → 1), static Bayesian memory and LWW make the same decisions. Gains require heterogeneous reliability *or* the time dimension (λ > 0 with silent change). This is consistent with the null result the Nous authors report, and it is a testable prediction for §9.2.

### Theorem 2 (The update–revision decision boundary) [Proved]

Suppose that at time t₀ the filter holds b_{t₀}(v) = p for value v, and that v' has not been observed before, so it shares the remaining mass: b_{t₀}(v') = (1 − p)/(D − 1). At t₀ + Δ a report of v' arrives from a source of reliability ρ'. In the limit D → ∞:

```
posterior odds( X = v'  :  X = v )  =  ρ'/(1 − ρ')  ·  (1 − p·e^{−λΔ}) / (p·e^{−λΔ})
```

So the report is accepted as the current value iff

```
ρ'  >  p · e^{−λΔ}
```

and is otherwise treated as a **probable reporting error** (AGM-style revision of the new input, i.e. non-prioritised revision).

*In words: believe the newcomer exactly when its reliability exceeds the confidence in the incumbent that has survived until now.*

*Proof.* Write A = e^(−κΔ). By (1), b⁻(v) = A·p + (1 − A)/D and b⁻(v') = A·(1 − p)/(D − 1) + (1 − A)/D. The correction step multiplies these by w = (1 − ρ')/(D − 1) and by ρ' respectively. As D → ∞, A → e^(−λΔ), b⁻(v) → pA, D·b⁻(v') → 1 − pA and D·w → 1 − ρ'. The odds are therefore ρ'(1 − pA) / ((1 − ρ')·pA), which exceeds 1 iff ρ'(1 − pA) > (1 − ρ')pA, iff ρ' > pA. ∎

*Special cases.* At Δ = 0 the rule is static Bayes (the more reliable report wins), in agreement with Theorem 1(ii). At ρ' = 1 it is last-write-wins. As Δ grows, any report with ρ' > 0 is eventually accepted.

*Correction to version 1.0.* The earlier statement gave odds ρ'/(1 − ρ')·(e^{λΔ} − 1)/p, which assumed that v' carries no prior mass. A never-seen value carries its share of the doubt about v, which is of the same order as the mass it gains by change. The earlier formula predicted that a simultaneous contradicting report is rejected however reliable it is. `tests/test_theory.py::TestTheorem2Boundary` now checks the odds against the filter.

**Reading.** The *same* contradicting report is noise when it arrives soon after a confident observation of a slow relation, and is news when enough half-lives have passed. Scenario S1 in `examples/` shows this directly. A low-reliability "Portland" report 20 days after a confident "Seattle" leaves Seattle at 0.79. The identical report after 1,500 days flips the belief to Portland at 0.77. In the numbers of S1, the incumbent's surviving confidence is 0.95 after 20 days and 0.18 after 1,500, against a newcomer reliability of 0.80. No supersession or cascade system can express this, and the AGM and KM frameworks each capture only one branch. SJR is a *probabilistic mixture of non-prioritised revision and update*, with the switch point given in closed form.

### Theorem 3 (Separation: evidence-triggered memory is strictly suboptimal) [Proved]

**Definition.** A memory is *evidence-triggered* if, for each slot, the answer and the confidence it reports change only when evidence about that slot arrives. Between two observations they do not depend on the query time. Every system in §3.3 whose notion of validity is set by writes is evidence-triggered:
- supersession ([MemStrata], [TEPA]);
- binary dependency cascades ([StateGraph], [PACMI]);
- static Bayesian memory ([Nous]);
- validity intervals closed only by a contradicting fact (Zep/Graphiti).

**Setting.** Fix any evidence history for a slot up to its last observation at t₀, and let v̂ be the answer a memory gives. The slot is queried at t₀ + Δ with no new evidence in between, where the delay Δ ~ Q is independent of the change process. Let Y = 1{X(t₀ + Δ) = v̂}. Let g(Δ) = P(Y = 1 | evidence, Δ) be the *true validity curve*: the probability that the answer is still correct after a delay Δ. Parts (i)–(iii) hold for *any* change process. The slot process gives g in closed form:

```
g(Δ) = 1/D + (p₀ − 1/D) · e^(−κΔ),        κ = λ·D/(D − 1),        p₀ = b_{t₀}(v̂)
```

*(i) Calibration gap.* An evidence-triggered memory reports a confidence c that does not depend on Δ. This holds even if c is tuned with full knowledge of Q. A time-aware memory that reports g(Δ), as SJR does under a correctly specified model, attains the minimum possible expected Brier score E_Q[g(1 − g)]. The evidence-triggered memory's excess is

```
E[(c − Y)²] − E[(g(Δ) − Y)²]   =   E_Q[(c − g(Δ))²]   ≥   Var_Q( g(Δ) )
```

with equality iff c = E_Q[g(Δ)]. Supersession, which reports c = 1, pays E_Q[(1 − g(Δ))²].

*(ii) Decision gap.* Take a decision with costs C_err and C_v as in Theorem 8. Any evidence-triggered policy, deterministic or randomised but independent of Δ given the evidence, has expected cost at least min(C_v, C_err·E_Q[1 − g(Δ)]). The time-aware policy costs E_Q[min(C_v, C_err·(1 − g(Δ)))]. The gap

```
Gap_dec  =  min( C_v , C_err·E_Q[1 − g(Δ)] )  −  E_Q[ min( C_v , C_err·(1 − g(Δ)) ) ]   ≥   0
```

is strictly positive iff Q puts positive probability on both sides of the re-verification horizon τ* (Theorem 8).

*(iii) When the gaps vanish.* Both gaps are zero only if g is constant on the support of Q. That happens only when facts never change (λ = 0) or when every query arrives after the same delay. Neither holds for a deployed assistant.

*Proof.* (i) Given Δ, Y is Bernoulli(g(Δ)). So E[(c − Y)² | Δ] = (c − g)² + g(1 − g), and E[(g − Y)² | Δ] = g(1 − g). Subtracting and averaging over Δ gives E_Q[(c − g)²] = Var_Q(g) + (c − E_Q g)². No predictor that is a function of the evidence and Δ beats g, because the Brier score is a proper scoring rule and g is the conditional probability.
(ii) A Δ-independent policy that verifies with probability q costs q·C_v + (1 − q)·C_err·E_Q[1 − g], which is at least min(C_v, C_err·E_Q[1 − g]). For each Δ, the time-aware policy achieves min(C_v, C_err·(1 − g(Δ))). The function z ↦ min(C_v, z) is concave, so Jensen's inequality gives E[min(C_v, Z)] ≤ min(C_v, E[Z]) for Z = C_err·(1 − g(Δ)). Equality holds iff Z lies on one side of C_v almost surely. When λ > 0 and p₀ > 1/D, g is strictly decreasing, so Z crosses C_v exactly at τ*.
(iii) Var_Q(g) = 0 iff g is Q-almost-surely constant. ∎

**Corollary (closed form and worst case).** Take p₀ = 1 and D → ∞, with query delays exponential of mean m. Write r = λ·m: the mean query delay measured in mean validity times. Then

```
Var_Q(g)                          =  r² / ((1 + 2r)(1 + r)²)
supersession's excess E_Q[(1−g)²] =  1 − 2/(1 + r) + 1/(1 + 2r)
```

The smallest gap any evidence-triggered memory can achieve is largest at r = φ = (1 + √5)/2, the golden ratio. There it equals φ²/((1 + 2φ)(1 + φ)²) ≈ 0.090 Brier.
*Proof.* E[e^(−λΔ)] = 1/(1 + r) and E[e^(−2λΔ)] = 1/(1 + 2r). Setting the derivative of log Var to zero gives 2/r = 2/(1 + 2r) + 2/(1 + r), which reduces to r² = r + 1. ∎

**Reading.** Theorem 3 is the formal version of gap G1. A memory that revises only on evidence has a floor on how calibrated and how cost-efficient it can be, whatever its conflict resolution, dependency tracking or reliability weighting. The floor grows with the spread of query delays relative to the half-life of the fact. Choosing more carefully *which* evidence to trust cannot recover it. Only modelling *time since evidence* can. The result does not depend on the specific change process: it needs only that validity decays with time since evidence, which §9.3 measures on real data.

**What it does not claim.**
- *Accuracy gains.* Under uniform jumps, the prediction step (1) applies the same increasing map to every value, so the most probable value never changes with Δ alone. SJR's accuracy gains in the pilot come from Theorem 2, the interaction of time and reliability when *new* evidence arrives.
- *A limit on the agent as a whole.* The theorem constrains the memory layer. A downstream LLM that sees timestamps could reconstruct some time dependence, but it would then be acting as an uncalibrated time-aware filter. How well it does so is an empirical question (H2, §9.2).

**Executable check** (`tests/test_core.py::TestTheorem3Separation`). A Monte Carlo simulation of the true process, including changes that later revert, with λ = 1/30 per day, D = 40 and 40,000 queries:

| Query delays Q | Var_Q(g): the bound | Measured gap, best constant confidence | Measured gap, supersession (c = 1) | Decision gap, predicted / measured (C_err = 10, C_v = 1) |
|---|---|---|---|---|
| Uniform(0, 120) days | 0.061 | 0.061 | 0.604 | 0.013 / 0.011 |
| Uniform(0, 8) days, straddling τ* ≈ 3 d | 0.0045 | 0.0044 | 0.019 | 0.197 / 0.191 |

The two gaps are complementary. A wide spread of delays makes calibration fail badly. Delays clustered around the horizon make decisions fail even when calibration looks acceptable. The test also checks the corollary's closed form and that its maximum is at the golden ratio.

### Theorem 4 (Calibration and consistency) [Proved, standard]

*(i)* If reports are generated by the slot process with parameters θ and the filter uses θ, then b_t is the exact Bayesian posterior. It is therefore calibrated: among all queries where the filter assigns probability p to its answer, the long-run frequency of correctness is p.
*(ii)* Slot histories of a relation class are i.i.d. given observation times that are independent of X. Assume the class is identifiable (λ_r > 0, reliabilities bounded away from 1/D, and at least two reports per slot with positive probability). Under these conditions the type-II ML estimator λ̂_r of Algorithm 3 is consistent as the number of slots grows, by Wald's consistency of the MLE for i.i.d. samples from an identifiable, finite-dimensional, continuous family on a compact parameter set.

*Caveat.* If sources *systematically* repeat outdated values, the model is misspecified (§9.1, "stale" condition). λ̂ is then a pseudo-true parameter. The pilot shows the resulting degradation is small.

### Theorem 5 (Incremental propagation: exactness and truncation error) [Proved]

Let the justification graph be acyclic. This is guaranteed because premises must exist before a derived node is inserted, so insertion rank is a topological order.
*(i)* With ε = 0, Algorithm 4 run from a changed set Δ produces exactly the confidences that full recomputation would produce. It touches only desc(Δ).
*(ii)* Each node function f(x) = 1 − Π_k(1 − q_k Π_{p∈P_k} x_p) on [0,1]^n satisfies |f(x) − f(y)| ≤ Σ_p m_p |x_p − y_p|, where m_p is the number of justifications of the node that contain p. With residual accumulation, the error at any node d at any time is at most ε · Σ_{π: truncation node → d} Π_{edges e ∈ π} m_e. When no premise is shared between alternative justifications (m ≡ 1), this is ε times the number of paths.

*Proof.* (i) Induction on rank. A node's value depends only on its premises, all of lower rank. Every node whose premises changed is pushed before it is popped, because the heap is ordered by rank, and nodes outside desc(Δ) have unchanged inputs. (ii) ∂f/∂x_p = Σ_{k∋p} q_k Π_{P_k∖p} x · Π_{k'≠k}(1 − s_{k'}) ∈ [0, m_p], since every factor lies in [0,1]. Errors are introduced only at truncation points. With residual accumulators, each truncation leaves less than ε of unpropagated change at its node, and errors compose along paths with the Lipschitz constants as multipliers. ∎ (The ε = 0 case is checked in `tests/test_core.py::TestTheorem5Propagation`.)

### Theorem 6 (Derivative-erasure completeness) [Proved]

Call the store *lineage-complete* if every derived node's justifications list, among their premises and lineage, every observation and derived node whose content the deriving process read. After `ERASE(o)` (Algorithm 5) on a lineage-complete store, every surviving node has at least one justification whose transitive ancestors exclude o. If every node in W (steps 8–9) is re-materialised, in topological order, from those justifications, and is withheld until then, no retrievable content is a function of o.

*Proof.* By induction on rank. Base: obs:o is removed. Step: a node d of rank k survives only if, after removing justifications that contain a removed node, J(d) ≠ ∅. Every premise of a surviving justification has rank < k and, by hypothesis, is either a base node other than o or a survivor with an o-free justification. Concatenating gives an o-free derivation of d. A node outside W never read o, directly or through a repaired node. A node inside W is rebuilt only from premises of lower rank, which are already clean. ∎

*Why step 8 is needed.* Version 1.0 re-materialised only the nodes that lost a justification (set R). A node derived from such a node's text, say a plan built on a consolidated summary, kept content that was a function of o even though its own justification list never changed. Withholding the descendants of R closes this gap (`tests/test_correctness.py::TestValueLevelErasure`).

**Corollary (necessity of lineage).** Without lineage there is no erasure procedure that is sound against an adversary who queries derived memories. In the pilot, erasure without lineage leaves dependent derived memories retrievable in 100% of the erasures that had dependents [Pilot].

### Theorem 7 (Hysteresis prevents flapping) [Proved]

With thresholds lo < hi, a node's IN/OUT label changes only when its confidence path crosses the whole band (hi − lo). The number of label flips over any horizon is therefore at most TV(c)/(hi − lo) + 1, where TV(c) is the total variation of the node's confidence.

*Proof.* Between two consecutive flips, the confidence moves from ≥ hi to ≤ lo or the reverse, which uses at least (hi − lo) of total variation. ∎

### Theorem 8 (Value-of-information re-verification and closed-form horizons) [Proved]

For a single decision with loss C_err when acting on an invalid belief, and a perfect verification of cost C_v followed by correct action, verifying is optimal iff (1 − p)·C_err > C_v. Under the slot process, as D → ∞, the validity of a value last confirmed with confidence p₀ is p(τ) = p₀ e^{−λτ}. For finite D, use (1) directly. Verification therefore becomes optimal at the horizon

```
τ*  =  ln( p₀ / (1 − C_v / C_err) ) / λ
    (τ* = 0 if p₀ ≤ 1 − C_v/C_err;  ∞ if C_v ≥ C_err)
```

*Proof.* Compare the expected costs (1 − p)·C_err and C_v. Substitute p(τ) and solve. ∎
*Example (S1).* For home_city with a 624-day half-life, p₀ = 0.99 and C_err/C_v = 20, the horizon is τ* ≈ 37 days.

### Theorem 9 (Exact unlearning by replay) [Proved]

Let the derived state S = (slot filters, reliability estimates, fitted rates) be computed as a deterministic function F(𝓛, config) of the live ledger in transaction order and of the configuration. Then after `ERASE(o)` followed by recomputation, S = F(𝓛 ∖ {o}, config): it is identical to the state of a memory that never received o.

*Proof.* Immediate from S = F(𝓛, config) and the fact that erasure removes o's value from 𝓛 and excludes o from replay. ∎

**Why it matters.** Theorem 6 covers *content*. But a reliability estimate or a learned change rate is also a function of o, and an online system that only deletes o keeps that influence. SJR can afford the strongest notion of unlearning, equality with a model never trained on the item, because every learned quantity is cheap to recompute from the ledger. The implementation obeys two rules: reliability is estimated only by replay in transaction order, and rates are fitted from reliabilities computed under the *prior* rates, so no fitted value feeds on an earlier fit. The cost is O(N) per erasure plus a refit; §8 discusses sharding by subject.

### Theorem 10 (Robust separation: the rate need only be roughly right) [Proved]

Theorem 3 compares evidence-triggered memories with a time-aware one that knows λ. A real system has an estimate λ̂ = cλ. Take p₀ = 1, D → ∞ and query delays exponential of mean m, and write r = λm. Then the time-aware memory's excess Brier score over the optimum is

```
E[(g_{cλ}(Δ) − g_λ(Δ))²]  =  2r²(c − 1)² / ( (1 + 2cr)(1 + 2r)(1 + r(1 + c)) )
```

and it beats **every** evidence-triggered memory, including one tuned with full knowledge of λ and of Q, iff

```
c₋(r) < c < c₊(r),        c±(r) = ( 3r + 4 ± √(9r² + 16r + 8) ) / 4
```

Both bounds increase with r, from 1 ∓ √2/2 at r → 0, and c₋ → 1/3. Hence **any c in [1/3, 1 + √2/2] wins at every query-delay scale**: an estimated half-life between 0.59 and 3 times the true one is enough.

*Proof.* With g_λ(Δ) = e^(−λΔ), expand the square and use E[e^(−sλΔ)] = 1/(1 + sr): the excess is 1/(1 + 2cr) − 2/(1 + r(1 + c)) + 1/(1 + 2r), which simplifies to the expression above. By Theorem 3 the best evidence-triggered memory has excess Var_Q(g) = r²/((1 + 2r)(1 + r)²). The ratio of the two is below 1 iff 2(c − 1)²(1 + r)² < (1 + 2cr)(1 + r + rc). The difference of the two sides factors as (2r + 1)·(2c² − (3r + 4)c + r + 1), and 2r + 1 > 0, so the condition is the quadratic 2c² − (3r + 4)c + (r + 1) < 0. ∎

**Reading.** This turns the separation from a statement about an oracle into one about a learned system. The pilot's worst half-life error (+36%, c ≈ 0.74) is well inside the interval. It does not cover errors in the *shape* of g (§9.3), only in its rate.

### Positioning against the AGM postulates

SJR deliberately violates **Success**: a low-reliability report need not be believed. This places it in the family of *non-prioritised / credibility-limited* revision (Hansson, 1999). It also violates static **Consistency-preservation** in favour of *calibrated* inconsistency: probability mass sits on competing values until evidence resolves them. Theorem 1 recovers prioritised (lexicographic, latest-wins) behaviour as ρ → 1. Theorem 2 identifies the KM-update/AGM-revision split as a posterior quantity. Proving the probabilistic analogues of the Darwiche–Pearl C1–C4 postulates for the slot filter is an **open problem** (§11).

---

## 8. Implementation blueprint (end to end)

### 8.1 Architecture

```
 user / tools
      │
      ▼
 EXTRACT (LLM → JSON) ─▶ CANONICALIZE (entities, relations) ─▶ OBSERVE
                                                                   │
                                                                   ▼
┌───────────────────── ChronoEpistemic Memory service ─────────────────────┐
│ Ledger (append-only, bitemporal) ─▶ slot filters (λ_r, ρ_s) ─▶ beliefs   │
│    │ lineage             ▲ nightly FIT_RATE (hazards from own ledger)    │
│    ▼                     │                                               │
│ Justification graph (graded TMS) ─▶ label events / alerts                │
│ Permission service: erase, retention ─▶ cascade to indexes, caches       │
└──────────────────────────────────────────────────────────────────────────┘
      │
      ▼
 RETRIEVE (relevance × validity × utility) ─▶ EPISTEMIC RENDER ─▶ prompt
 BEFORE_ACT (value of information) ─▶ verify via ask / tool ─▶ OBSERVE
```

### 8.2 Storage schema (PostgreSQL; SQLite works for single-user)

```sql
CREATE TABLE observation (
  obs_id        TEXT PRIMARY KEY,
  tenant_id     TEXT NOT NULL,
  subject_id    TEXT NOT NULL,
  relation      TEXT NOT NULL,
  value_json    JSONB,                 -- NULL after erasure
  text_span     TEXT,                  -- NULL after erasure
  source        TEXT NOT NULL,         -- user_direct | tool:<name> | doc:<uri>
                                       -- | llm_inferred | agent:<id>
  modality      TEXT NOT NULL CHECK (modality IN ('assert','negate','plan',
                  'hypothetical','reported_by_other','inferred')),
  t_event       TIMESTAMPTZ NOT NULL,  -- valid time
  t_recorded    TIMESTAMPTZ NOT NULL DEFAULT now(),  -- transaction time
  erased        BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE INDEX ON observation (tenant_id, subject_id, relation, t_event);

CREATE TABLE slot_state (               -- materialised filter; rebuildable from observation
  tenant_id TEXT, subject_id TEXT, relation TEXT,
  t_last TIMESTAMPTZ, residual DOUBLE PRECISION, dist JSONB,   -- {value: prob}
  PRIMARY KEY (tenant_id, subject_id, relation));

CREATE TABLE relation_class (relation TEXT PRIMARY KEY, lambda_per_day DOUBLE PRECISION,
  fitted_at TIMESTAMPTZ, n_slots INT, prior_mu DOUBLE PRECISION, prior_tau DOUBLE PRECISION);

CREATE TABLE source_reliability (tenant_id TEXT, source TEXT, agree DOUBLE PRECISION,
  total DOUBLE PRECISION, pinned DOUBLE PRECISION, PRIMARY KEY (tenant_id, source));

CREATE TABLE derived (der_id TEXT PRIMARY KEY, tenant_id TEXT, statement TEXT,
  embedding VECTOR(1024), label TEXT, conf_cached DOUBLE PRECISION, created_at TIMESTAMPTZ);

CREATE TABLE justification (just_id TEXT PRIMARY KEY,
  der_id TEXT REFERENCES derived ON DELETE CASCADE, q DOUBLE PRECISION NOT NULL);
CREATE TABLE justification_premise (
  just_id TEXT REFERENCES justification ON DELETE CASCADE,
  premise_kind TEXT CHECK (premise_kind IN ('prop','derived','obs')),
  premise_ref TEXT, value_json JSONB);

CREATE TABLE tombstone (obs_or_der_id TEXT PRIMARY KEY, t_erased TIMESTAMPTZ, legal_basis TEXT,
  digest TEXT,                          -- HMAC under a per-tenant secret; never a public salt
  cascade_ids TEXT[], receipt_sent BOOLEAN DEFAULT FALSE);
```

### 8.3 Extraction and canonicalisation

- **Extraction prompt contract.** The model must output an array of `{subject, relation, value, modality, source_span, confidence_of_extraction}`. Relations come from a *versioned relation ontology*: a closed core set plus `custom:<snake_case>` with a proposed relation class. Extraction confidence multiplies into ρ.
- **Canonicalisation.** Entity resolution uses alias tables plus embedding nearest-neighbour plus LLM confirmation for ambiguous cases. Relation normalisation maps synonyms ("lives in", "moved to", "home is") to one slot. The slot key matters because [MemStrata] shows cosine similarity cannot tell contradiction from duplication (AUROC 0.59).
- **Implicit conflicts (STALE-type).** A small rule-and-NLI layer maps observations to *implied* reports. For example, "I just started at Fabrikam" implies `employer = Fabrikam` *and* reduces support for any `team` or `manager` slot by marking those slots' justifications as stale. Each rule is a justification with its own q, so it is maintained like any derived belief.

### 8.4 Derived-memory writer (reflection/consolidation) with citations

```json
{
  "derived_id": "der_01J...",
  "statement": "Run `npx vitest run` before committing",
  "justifications": [
    {"premises": [{"kind": "prop", "subject": "repo",
                   "relation": "test_runner", "value": "vitest"}],
     "lineage": ["obs_8812", "obs_8813"],
     "q": 0.95}
  ]
}
```

The service rejects writes whose premises do not resolve (cite-or-don't-write).

### 8.5 Lineage-preserving consolidation

Consolidation (summarising many memories into one) is itself a derivation. The summary's justification lists every merged item as a premise. The summary's text is re-materialised whenever a premise's label changes or is erased. This targets [Consolidation Flattens] and F5. Temporal shape is kept by attaching the valid-time span of each premise to the rendered summary.

### 8.6 Agent-facing API (MCP tools or function calls)

| Tool | Signature | Notes |
|---|---|---|
| `memory.observe` | (subject, relation, value, source, modality, t?) → obs_id | Usually called by the extraction pipeline, not the model |
| `memory.recall` | (query, as_of?, include_history?) → items with p, age, half-life, status | Validity-aware ranking |
| `memory.why` | (item_id) → justification tree with confidences | Explanations and audits |
| `memory.derive` | (statement, justifications) → der_id | Enforces citations |
| `memory.forget` | (subject, relation?, value?, legal_basis) → erasure receipt (erased ids, withheld ids) | Permission axis. "Forget my diagnosis" selects every report of the slot, not one record |
| `memory.verify_needed` | (decision_context, C_err) → ranked premises to check | Algorithm 6 |
| `memory.confirm` | (slot, value, source = "user_confirmed") | Verification result; pinned high ρ |

### 8.7 Extensions (ordered by expected value)

1. **Hierarchical hazards.** *Implemented* as MAP shrinkage and partial pooling (§6.3). Open: covariates such as "the user mentioned an upcoming move" as a Cox-style proportional-hazards term.
2. **Age-dependent hazards.** *Implemented* as phase-type filtering (§6.3). Open: learning the phase structure jointly with source reliability from the ledger.
3. **Structured values.** Numeric slots (salary, weight) use a jump-diffusion filter instead of a categorical one. Set-valued slots (languages spoken) get one Bernoulli slot per element.
4. **Multi-agent shared memory.** A per-agent source reliability ρ_agent. An *admission* gate that requires ρ̂ ≥ ρ_min for writes to shared slots, following [Epistemic admission]. A provenance cap on any single source's influence as a poisoning defence, following [Nous] and [MemGuard].
5. **Learned derivation reliability q.** Calibrate q by checking derived beliefs against later direct observations.

### 8.8 Repository layout (this folder)

```
chronoepistemic_memory_research/
├── BLUEPRINT.md / BLUEPRINT.pdf      ← this document
├── README.md                         ← quick start
├── cem/                              ← reference library (pure Python, no dependencies)
│   ├── slot_filter.py   (Alg. 2: exact slot filter)
│   ├── hazard.py        (Alg. 3: self-supervised hazard learning)
│   ├── justification.py (Alg. 4–5: graded TMS, derivative erasure)
│   ├── reliability.py   (gated Dawid–Skene-lite)
│   ├── policy.py        (Alg. 6: value-of-information re-verification)
│   ├── ledger.py        (append-only bitemporal ledger, tombstones)
│   └── memory.py        (façade: observe / derive / recall / erase / render)
├── tests/test_core.py                ← executable checks of Theorems 1, 3–8 and the façade
├── experiments/pilot_simulation.py   ← §9.1
├── examples/scenarios.py             ← worked traces S1–S3
├── results/                          ← pilot_results.{md,json}, scenario_traces.txt
└── tools/build_pdf.py                ← Markdown → PDF (headless Chrome)
```

---

## 9. Empirical programme

### 9.1 Pilot study (done) [Pilot]

**World.** 150 entities × 4 relations gives 600 slots over 730 days, with a domain of D = 40 values per slot.

| Relation | True half-life | Report rate |
|---|---|---|
| employer | 624 d | 1/40 d |
| project | 52 d | 1/12 d |
| location | 7 d | 1/4 d |
| preference | 1,040 d | 1/60 d |

| Source | Reliability | Share of reports |
|---|---|---|
| user_direct | 0.95 | 45% |
| tool_api | 0.99 | 15% |
| third_party | 0.65 | 20% |
| llm_inferred | 0.75 | 20% |

**Workload per seed.** About 41k reports. About 3.9k derived memories, each a conjunction of two slots of the same entity, written on 10% of turns with lineage. 3,750 current-value queries and 1,800 derived-belief queries at random times after a 90-day warm-up. 300 erasure requests. 5 seeds per condition.

**Noise conditions.**
- *random*: the model is correctly specified.
- *stale*: misspecified. Half of the wrong reports repeat the *previous* true value, as real gossip and stale caches do.

**Systems.**
1. Supersession (LWW, the MemStrata/TEPA family), with derived memories never revisited.
2. Supersession plus binary dependency cascade (the StateGraph/PACMI family).
3. Recency-decay scoring (a Generative-Agents-style heuristic, 30-day half-life).
4. Reliability-weighted Bayes without time (the Nous family; λ = 0).
5. SJR with a fixed prior hazard (ablation; 180-day mean validity).
6. **SJR with learned hazards (proposed)**.
7. SJR oracle (true λ and ρ; upper bound).

**Decision cost.** Acting on a wrong value costs 10; verifying costs 1. Each system verifies iff (1 − p)·10 > 1. LWW reports p = 1, so it never verifies.

**Results: current-value queries, noise = random (mean ± sd over 5 seeds)**

| System | Accuracy ↑ | Brier ↓ | ECE ↓ | AUROC(conf→correct) ↑ | Decision cost ↓ | Silent-stale flagged ↑ | Fresh false-flag ↓ |
|---|---|---|---|---|---|---|---|
| Supersession (LWW) | 0.751 ± 0.009 | 0.249 ± 0.009 | 0.249 ± 0.009 | 0.500 | 2.495 ± 0.093 | 0.000 | 0.000 |
| Recency-decay heuristic | 0.680 ± 0.005 | 0.152 ± 0.004 | 0.039 ± 0.006 | 0.830 ± 0.011 | 0.896 ± 0.046 | 0.857 ± 0.026 | 0.603 ± 0.020 |
| Reliability-Bayes, no time | 0.472 ± 0.013 | 0.481 ± 0.012 | 0.486 ± 0.011 | 0.608 ± 0.014 | 4.461 ± 0.112 | 0.171 ± 0.020 | 0.141 ± 0.008 |
| SJR, fixed hazard (ablation) | 0.750 ± 0.005 | 0.194 ± 0.004 | 0.108 ± 0.011 | 0.639 ± 0.013 | 1.262 ± 0.032 | 0.596 ± 0.026 | 0.600 ± 0.006 |
| **SJR, learned hazard** | **0.806 ± 0.004** | **0.116 ± 0.003** | **0.023 ± 0.006** | **0.838 ± 0.009** | **0.721 ± 0.029** | 0.830 ± 0.017 | **0.401 ± 0.016** |
| SJR, oracle (upper bound) | 0.813 ± 0.004 | 0.110 ± 0.002 | 0.010 ± 0.002 | 0.847 ± 0.007 | 0.693 ± 0.023 | 0.854 ± 0.020 | 0.434 ± 0.005 |

**Results: derived-belief queries, noise = random**

| System | Accuracy ↑ | Brier ↓ | Stale derived kept ↓ | AUROC ↑ |
|---|---|---|---|---|
| Supersession, no cascade | 0.080 ± 0.004 | 0.920 ± 0.004 | 0.920 ± 0.004 | 0.500 |
| Supersession + binary cascade | 0.953 ± 0.008 | 0.047 ± 0.008 | 0.030 ± 0.006 | 0.872 ± 0.011 |
| Recency-decay heuristic | 0.948 ± 0.008 | 0.041 ± 0.005 | **0.014 ± 0.004** | 0.943 ± 0.014 |
| Reliability-Bayes, no time | 0.832 ± 0.010 | 0.156 ± 0.011 | 0.121 ± 0.006 | 0.705 ± 0.028 |
| SJR, fixed hazard | 0.948 ± 0.006 | 0.036 ± 0.005 | 0.028 ± 0.005 | 0.966 ± 0.007 |
| **SJR, learned hazard** | **0.967 ± 0.008** | **0.024 ± 0.005** | 0.018 ± 0.007 | **0.980 ± 0.007** |
| SJR, oracle | 0.968 ± 0.006 | 0.023 ± 0.004 | 0.017 ± 0.005 | 0.981 ± 0.007 |

**Misspecified noise (stale).** SJR-learned scores accuracy 0.796, Brier 0.126, ECE 0.037 and decision cost 0.770. For comparison, LWW scores 0.747, 0.253, 0.253 and 2.531, and the oracle scores 0.811, 0.118, 0.019 and 0.735. Derived Brier is 0.026, against 0.052 for the binary cascade. The full tables are in `results/pilot_results.md`.

**Hazard recovery from the ledger (random condition)**

| Relation | True half-life | Learned half-life |
|---|---|---|
| location | 6.9 d | 7.6 d (+9%) |
| project | 52.0 d | 55.9 d (+8%) |
| employer | 624 d | 703 d (+13%) |
| preference | 1,040 d | 1,414 d (+36%) |

**Derivative erasure.** Erasures whose dependents stayed retrievable (about 45 such erasures per seed):

| System | Leakage |
|---|---|
| Without lineage | 1.00 |
| SJR lineage cascade | 0.00 (by construction; Theorem 6) |

**Cost.** About 4.4 µs per report on the write path in pure Python, against 0.2 µs for LWW. Hazard refits are offline.

**What the pilot shows, and what it does not.**

1. **Time is where the value is.** The fixed-hazard ablation only matches LWW on accuracy (0.750 against 0.751). The learned hazard adds 5.6 points of accuracy and cuts the Brier score by 40% relative to that ablation. Static Bayes is *worse* than LWW (0.472) because without λ it cannot follow genuine changes. This is consistent with the Theorem 1 corollary and with Theorem 3.
2. **Calibration is what makes reconsideration work.** The recency heuristic is fairly well calibrated (AUROC 0.83) but 12.6 points less accurate, because it ignores reliability. It also over-flags fresh facts (0.60). SJR reaches the lowest decision cost of any non-oracle system, 20% below the heuristic and 71% below LWW.
3. **Graded beats binary for derived beliefs.** The Brier score is 0.024 against 0.047. The heuristic keeps slightly fewer stale derived beliefs (0.014 against 0.018) at a worse Brier score and AUROC. This is an honest trade-off to examine in the full study.
4. **Known weaknesses.**
   - SJR's false-flag rate on fresh facts (0.40) is driven by the 7-day-half-life location relation, where re-verifying genuinely is cheap insurance. Production needs per-relation cost models and user-burden budgets (RQ5).
   - Half-lives of rarely-changing relations are biased long. Over 2 years few changes are observed, so the estimate is short on information. Hierarchical shrinkage (§8.7) addresses this.
   - The world is synthetic, slot keys are given (no canonicalisation errors), and there is no LLM in the loop. §9.2–9.4 remove these simplifications.

Reproduce:

```bash
python3 experiments/pilot_simulation.py --seeds 5 --entities 150
```

### 9.2 Public benchmarks [Proposed]

| Benchmark | Capability tested | Protocol for SJR |
|---|---|---|
| LongMemEval (knowledge-update, temporal-reasoning) | Update and temporal QA | Swap the memory layer of a strong baseline; same LLM, same retrieval budget |
| LoCoMo | General long-term recall | Regression guard (no loss on non-conflict QA) |
| MemoryAgentBench (CR + selective forgetting) | Conflict resolution and forgetting | Report both "latest fact given" and "old fact not asserted" |
| STALE | Implicit invalidation | Measures §8.3 implicit-conflict rules plus SJR |
| MemConflict | Conflicting memories | RQ1 |
| Memora / FAMA | Penalises use of obsolete memory | Primary metric for RQ2 |
| BEMULA | Forget requests with control dialogues | RQ4 leakage and retained-utility |
| AGM-Bench; "Rethink After Retraction" | Belief inertia and collateral damage | RQ3, with memory externalised in SJR versus kept in context |

**ChronoRevise-Bench (new; proposed contribution).** A generator with four tracks and known ground truth at every time:

- (T1) *silent staleness*, using real-world change processes (§9.3);
- (T2) *heterogeneous reliability*, which fills the gap the Nous authors identified;
- (T3) *derived beliefs and plans* with alternative support;
- (T4) *erasure with derivations*, including adversarial probes that ask for derived content.

Dialogues are rendered by an LLM from structured event timelines, so the conversational surface is realistic while ground truth stays exact.

### 9.3 Real-world temporal data, without private user logs [Proposed]

Three public sources provide real *validity durations* and change events. They are used to (a) fit and validate hazards and (b) drive ChronoRevise T1:

1. **Wikidata temporal qualifiers.** Statements with start time (P580) and end time (P582) give real validity intervals: heads of government, CEOs, sports-team membership, residence, employer. Estimate λ per property with Kaplan–Meier and the Alg. 3 ML. Replay them as observation streams with injected source noise. Measure stale-detection AUROC against ground truth.
2. **Package registries (PyPI, npm).** "The latest version of package X" and "the default test runner or build tool of repo Y" are facts with exact, timestamped supersession. They are directly relevant to coding agents.
3. **Open-source repository histories.** Commit histories of build and test configuration (`package.json`, `pyproject.toml`, CI files) supply real "repository memory" facts and their invalidation times. Derived beliefs ("run X before committing") come with ground-truth breakage times.

### 9.4 Production study design [Proposed]

- **Setting.** An assistant or coding agent with persistent memory. Run SJR in **shadow mode** next to the incumbent memory: same extractions, beliefs computed by both, only the incumbent's used. Then run a randomised A/B at the user level.
- **Instrumentation.**
  - *Stale-assertion rate*: assertions later contradicted by the user, or audited by humans on a stratified sample.
  - *Correction rate*: "that's outdated" and "I already told you".
  - *Re-verification prompts*: shown, accepted, and found unnecessary.
  - *Task success*.
  - *Erasure audits*: canary facts plus derived probes after forget requests.
  - p95 latency, tokens and cost.
- **Analysis.** Pre-registered primary metric (stale-assertion rate). Mixed-effects model with user random effects. Paired bootstrap confidence intervals. Guardrail metrics: verification burden ≤ 1 extra question per N sessions, and no regression in task success.
- **Ethics and privacy.** Informed consent and opt-out. Data minimisation (slot values hashed for analysis). Erasure receipts. No raw logs leave the tenant. If memory content includes health or finance data (special categories), obtain review board approval or a data protection impact assessment.

### 9.5 Illustrative production traces (real library output on illustrative inputs; `results/scenario_traces.txt`)

- **S1, personal assistant.**
  - Confidence in the home city decays from 0.97 to 0.62 over 400 days with no contradiction, so the derived plan "ship badge to Seattle" falls from 0.89 to 0.40 (silent staleness).
  - A low-reliability "Portland" report on day 20 is held as probable noise; Seattle stays at 0.79. The same report after 1,500 days is accepted as a move, at 0.77 (Theorem 2).
  - The re-verification horizon at C_err/C_v = 20 is 37 days.
- **S2, coding agent.** The jest→vitest migration commit drops "run `npx jest --ci`" from 0.89 to 0.09 and a dependent CI hint from 0.54 to 0.05 at once. "What did we use before?" is still answerable from the ledger.
- **S3, governed erasure.** Erasing a diagnosis removes the observation and the derived "endocrinologist reminder". "Suggest low-sugar restaurants" survives with p = 0.76 because it has an independent, untainted justification (a low-carb diet). Its text must then be re-materialised from that justification alone.

### 9.6 Ablations and analyses for the paper

Ablations:
- no time (λ = 0);
- no reliability learning (ρ fixed);
- no hysteresis;
- binary instead of graded cascade;
- no lineage;
- ε-truncation sweeps;
- hierarchical against flat hazards;
- age-dependent against exponential hazards;
- LLM arbitration (Mem0-style ADD/UPDATE/DELETE) as an additional baseline;
- sensitivity to the domain-size hyperparameter D;
- canonicalisation-error injection (merge and split errors in slot keys).

### 9.7 Threats to validity

- **Synthetic-to-real gap.** Mitigated by §9.3–9.4.
- **Canonicalisation errors.** These can dominate, since a wrong slot key undoes everything downstream. Measure them separately and report SJR with oracle keys against learned keys.
- **Hazard non-stationarity.** Life events cluster. Use covariates and age dependence.
- **Reliability gaming and poisoning.** Use provenance caps and pinned sources.
- **User burden from verification.** Use explicit budgets.
- **Benchmark contamination of LLM extractors.** Use held-out generators.

---

## 10. Manuscript plan

### 10.1 Candidate titles

- *Remember, Forget, Reconsider: Survival-Weighted Justification Revision for Persistent Agent Memory*
- *When Facts Expire: Learned Hazards and Graded Truth Maintenance for LLM Agent Memory*

### 10.2 Contributions as they would appear in the paper

1. **C1.** The *slot process* formulation of agent memory. Supersession and voting are its limits (Thm 1), and it gives a closed-form update–revision boundary (Thm 2). A separation theorem shows that every evidence-triggered memory is strictly suboptimal in calibration and decision cost (Thm 3).
2. **C2.** Self-supervised hazard learning from the agent's ledger, which gives per-relation half-lives and silent-staleness detection (Thm 4).
3. **C3.** Graded, time-indexed truth maintenance with exactness, truncation and no-flapping guarantees (Thms 5 and 7).
4. **C4.** Three-axis forgetting with a derivative-erasure completeness theorem (Thm 6).
5. **C5.** Value-of-information reconsideration with closed-form re-verification horizons (Thm 8).
6. **C6.** ChronoRevise-Bench, built on real-world validity data (Wikidata, package registries, repository histories), plus results on eight public benchmarks and a production shadow study.

### 10.3 Paper outline (9 pages plus appendix)

| Section | Pages | Content |
|---|---|---|
| §1 Introduction | 1 | F1–F8; Fig. 1: the same report as noise versus news |
| §2 Related work | 1 | |
| §3 Model | 1.5 | Slot process; three axes |
| §4 SJR | 1.5 | Algs. 1–6 |
| §5 Theory | 1.25 | Thms 1, 2, 3, 6, 8 in the body; others in the appendix |
| §6 Experiments | 2.5 | Pilot, benchmarks, real-world temporal data, production |
| §7 Limitations and ethics | 0.5 | |

Appendix: proofs; schema; prompts; benchmark generator.

**Figures.**
- Fig. 1: decision boundary of Theorem 2 (ρ' = p·e^{−λΔ} in the (Δ, ρ') plane, for several p).
- Fig. 2: separation gap of Theorem 3, the minimum calibration excess Var_Q(g) against r = λ·m, peaking at the golden ratio, with measured points.
- Fig. 3: architecture.
- Fig. 4: reliability diagrams.
- Fig. 5: learned against true half-lives.
- Fig. 6: decision cost against C_err/C_v.
- Fig. 7: leakage against lineage completeness.

### 10.4 Venues and timeline

- **Venues.** Agent and LLM tracks at NeurIPS, ICML and ICLR. ACL, EMNLP and NAACL for the benchmark and evaluation angle. KR or AAAI for the formal belief-revision contribution, which could be a separate short paper. Check the current calls for papers for deadlines.
- **Before submission.** Re-run the literature sweep (arXiv cs.AI, cs.CL and cs.LG for "agent memory", "belief revision", "staleness", "unlearning", "provenance") to cover anything posted after 10 Dec 2026.

---

## 11. Open problems

1. **Sub-linear exact unlearning.** Theorem 9 replays the whole ledger. Reliability couples slots through shared sources, so a per-slot replay is not exact. Is there an incremental scheme with the same guarantee?
2. **Finite-sample separation.** Theorem 10 shows that a rate within a constant factor suffices. What remains is to bound how many slot histories Algorithm 3 needs to reach that factor with high probability, and to extend the result to misspecified decay *shapes*.
3. **Probabilistic iterated-revision postulates.** Which probabilistic analogues of Darwiche–Pearl C1–C4 does the slot filter satisfy?
4. **Learning q and canonicalisation jointly with λ and ρ.** This is an EM over latent slot identities.
5. **Hazards that are covariate- and conversation-aware.** "I'm thinking of moving" should raise λ for `home_city`.
6. **Memory in weights.** Should beliefs whose survival is high be distilled into model weights, and what derivative-erasure guarantee survives distillation? (Compare with RippleEdits.)
7. **Multi-agent epistemics.** Belief merging across agents with different ledgers; Byzantine-robust ρ estimation.
8. **User-burden-optimal verification.** Batch several verifications into one question; bandit learning of C_v.

---

## 12. Twelve-week implementation roadmap

| Weeks | Deliverable | Exit criterion |
|---|---|---|
| 1–2 | Port `cem/` to a service (FastAPI + Postgres schema §8.2); MCP tool surface §8.6 | Tests green; p95 write under 5 ms |
| 3–4 | LLM extraction plus canonicalisation (§8.3); cite-or-don't-write derived writer (§8.4) | Extraction F1 ≥ 0.85 on a 500-turn annotated set |
| 5–6 | Wikidata and package-registry pipelines (§9.3); hazard fits; ChronoRevise T1–T2 | Half-life error within ±25% on held-out properties |
| 7–8 | Benchmarks §9.2 with three baselines (LWW, binary cascade, LLM arbitration) | Full results table; ablations |
| 9–10 | ChronoRevise T3–T4; erasure audits; BEMULA | Zero derivative leakage; no historical-QA loss |
| 11 | Shadow deployment (own usage or a consenting pilot group) | Stale-assertion rate measured for both systems |
| 12 | Manuscript draft; artefact release | Reproducibility package |

---

## 13. References

**Classical**

- Alchourrón, C., Gärdenfors, P., Makinson, D. (1985). On the logic of theory change: partial meet contraction and revision functions. *Journal of Symbolic Logic* 50(2).
- Katsuno, H., Mendelzon, A. (1991). On the difference between updating a knowledge base and revising it. *KR 1991*.
- Darwiche, A., Pearl, J. (1997). On the logic of iterated belief revision. *Artificial Intelligence* 89.
- Hansson, S. O. (1999). A survey of non-prioritized belief revision. *Erkenntnis* 50.
- Doyle, J. (1979). A truth maintenance system. *Artificial Intelligence* 12(3).
- de Kleer, J. (1986). An assumption-based TMS. *Artificial Intelligence* 28(2).
- Kowalski, R., Sergot, M. (1986). A logic-based calculus of events. *New Generation Computing* 4.
- Snodgrass, R. T. (1999). *Developing Time-Oriented Database Applications in SQL*. Morgan Kaufmann.
- Anderson, J. R., Schooler, L. J. (1991). Reflections of the environment in memory. *Psychological Science* 2(6).
- Dawid, A. P., Skene, A. M. (1979). Maximum likelihood estimation of observer error-rates using the EM algorithm. *Applied Statistics* 28(1).
- Jøsang, A. (2016). *Subjective Logic*. Springer.
- Kaplan, E. L., Meier, P. (1958). Nonparametric estimation from incomplete observations. *JASA* 53.
- Wald, A. (1949). Note on the consistency of the maximum likelihood estimate. *Annals of Mathematical Statistics* 20.
- Regulation (EU) 2016/679 (GDPR), Article 17: right to erasure.

**LLM memory and editing, 2022–2025**

- Packer, C., et al. (2023). MemGPT: Towards LLMs as operating systems. arXiv:2310.08560.
- Park, J. S., et al. (2023). Generative agents: Interactive simulacra of human behavior. *UIST 2023*. arXiv:2304.03442.
- Chhikara, P., et al. (2025). Mem0: Building production-ready AI agents with scalable long-term memory. arXiv:2504.19413.
- Rasmussen, P., et al. (2025). Zep: A temporal knowledge graph architecture for agent memory. arXiv:2501.13956.
- Xu, W., et al. (2025). A-MEM: Agentic memory for LLM agents. arXiv:2502.12110.
- Maharana, A., et al. (2024). Evaluating very long-term conversational memory of LLM agents (LoCoMo). *ACL 2024*. arXiv:2402.17753.
- Wu, D., et al. (2025). LongMemEval: Benchmarking chat assistants on long-term interactive memory. *ICLR 2025*. arXiv:2410.10813.
- Hu, Y., et al. (2025). Evaluating memory in LLM agents via incremental multi-turn interactions (MemoryAgentBench). arXiv:2507.05257.
- Meng, K., et al. (2022). Locating and editing factual associations in GPT (ROME). *NeurIPS 2022*.
- Zhong, Z., et al. (2023). MQuAKE: Assessing knowledge editing via multi-hop questions. arXiv:2305.14795.
- Cohen, R., et al. (2024). Evaluating the ripple effects of knowledge editing in language models. *TACL*. arXiv:2307.12976.
- Yang, Y., Jia, R. (2025). When do LLMs admit their mistakes? Understanding the role of model belief in retraction. arXiv:2505.16170.

**2026 (compiled 10 Dec 2026 from arXiv listings; verify before citing)**

- Kumiho: Graph-native cognitive memory with formal belief revision semantics. arXiv:2603.17244.
- Time is not a label (RoMem). arXiv:2604.11544.
- GAM: Hierarchical graph-based agentic memory. arXiv:2604.12285.
- From recall to forgetting (Memora, FAMA). arXiv:2604.20006; *Findings of ACL 2026*.
- Belief memory: Agent memory under partial observability. arXiv:2605.05583.
- STALE: Can LLM agents know when their memories are no longer valid? arXiv:2605.06527.
- Grounded continuation: A linear-time runtime verifier for LLM conversations. arXiv:2605.14175.
- MemConflict. arXiv:2605.20926.
- MemGuard. arXiv:2605.28009.
- When does belief-based agent memory help? (Nous). arXiv:2606.22030.
- Temporal validity in retrieval memory (MemStrata). arXiv:2606.26511.
- MemLeak. arXiv:2606.29788.
- HiGram: Hierarchical graph memory with path-level localization and rewrite. arXiv:2608.05095.
- TEPA: Revoking stale memories for conflict-robust language agents. arXiv:2608.07429.
- Fresh memory, stale plans (PLANFENCE). arXiv:2609.03340.
- Graph-based personalized memory for LLM agents (survey). arXiv:2609.08599.
- Memory of memory (Provenant Memory). arXiv:2609.25054.
- Epistemic admission in shared agent memory. arXiv:2609.30813.
- Memory is a derivation. arXiv:2609.36130.
- Memory consolidation flattens the temporal shape of user facts. arXiv:2609.36457.
- PACMI: Provenance-aware cascading memory invalidation. arXiv:2610.05732.
- Stale, misattributed, or late. arXiv:2610.10265.
- Can agents forget when asked? (BEMULA). arXiv:2610.18052.
- Memories that outlive their reasons (Dependency-tethered memory). arXiv:2610.25123.
- Memory as belief (BEAM). arXiv:2610.25119.
- MemShift. arXiv:2611.02338.
- A state change is local, its consequences are not (StateGraph). arXiv:2611.02912.
- Time and space: Dual-axis context substrate. arXiv:2611.16492.
- When facts change, which decisions break? arXiv:2611.19859.
- HabitusMem. arXiv:2611.25855.
- When does a memory descendant need repair? arXiv:2611.35443.
- Do language models rethink after retraction? arXiv:2611.37980.
- AGM-Bench: Do large language models revise beliefs rationally? *ICLR 2026*.
- Forgetful but faithful (FiFA). arXiv:2512.12856.

---

## 14. Revision log

| Revision | Change | Why |
|---|---|---|
| 1.1 | Value-level erasure of proposition nodes (Alg. 5, step 7) | The reference code kept the erased value inside the justification graph, and derivations that cited only the proposition survived |
| 1.1 | Withhold and re-materialise descendants of repaired nodes (step 8); Theorem 6 restated | Content derived from a repaired node's text was still a function of the erased item |
| 1.1 | Theorem 9, exact unlearning by replay | Erasure left the item's influence in reliability estimates and fitted rates |
| 1.1 | Keyed MAC for tombstone digests | A public salt allows dictionary attacks on low-entropy values |
| 1.1 | Residual accumulators implemented | Algorithm 4 and Theorem 5 required them; without them the error reached 0.4 at ε = 0.05 |
| 1.2 | Theorem 2 corrected to ρ' > p·e^(−λΔ) | The proof omitted the prior mass of the newly reported value |
| 1.2 | Theorem 10, robust separation | Theorem 3 assumed a known rate |
| 1.2 | Negative evidence in the slot model; selector-based erasure | Denials had no effect; erasure worked only record by record |
| 1.3 | Phase-type (age-dependent) filter, censoring-aware duration fits, MAP shrinkage | The memoryless assumption was untestable, and slow relations were poorly estimated |
