"""Reconsideration before acting (Algorithm 6).

`before_act` prices each question the decision's premises raise by what its
answer would change (see `cem.policy`), asks the most valuable one, folds the
answer into the ledger as ordinary evidence, recomputes the conclusions that
rest on it, and repeats until deciding is cheaper than asking or the
user-burden budget is spent.  It returns what to do: act, verify (when nobody
can be asked from here), replan or abstain.

The verifier is the one `cem.verifier` describes: wrong with probability
`verifier_error`, silent with probability `no_answer`, and, when it disagrees
about a value that excludes others, saying only "no" in a share `deny_share` of
cases and naming the value otherwise.  Answers are weighed with the same
likelihoods they are priced with.

Limits: the lookahead is one question.  Where only several answers together
would change the decision, none looks worth asking on its own.  "Replan" means
drawing the conclusions again from the values now most probable: the same
justifications with the outdated values replaced, which assumes that the
inference holds for the new value as it did for the old one.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .justification import InexactInference, Inference
from .ledger import Slot
from .memory import VERIFIED_SOURCE, ChronoEpistemicMemory, freeze, prop_id
from .phase import PhaseTypeFilter
from .policy import Choice, Costs, Outcome, terminal, value_of_asking
from .slot_filter import SlotFilter
from .structured import NumericFilter
from .verifier import closed_answers, open_answers

# verify(subject, relation, believed_value) -> True (confirmed), False (denied),
# any other value (the correct one), or None (no answer)
Verifier = Callable[[str, str, object], object]


@dataclass
class Question:
    slot: Slot
    value: object
    confidence: float
    gain: float    # rise in joint validity if confirmed
    cost: float
    net: float = 0.0  # expected saving from asking before deciding

    @property
    def priority(self) -> float:
        return self.gain / self.cost if self.cost > 0 else math.inf


@dataclass
class Decision:
    act: bool                     # action == "act"
    validity: float               # P(what the plan rests on holds)
    reason: str
    asked: list[Question] = field(default_factory=list)
    action: str = "abstain"       # "act" | "verify" | "replan" | "abstain"
    expected_loss: float = 0.0
    exact: bool = True            # whether every probability behind the decision was exact
    method: str = "tree"
    replan: list[tuple] | None = None  # for "replan": (subject, relation, value) to plan with instead
    updated: dict[str, float] = field(default_factory=dict)  # conclusions recomputed after the answers


class VerificationBudget:
    """At most `limit` questions in any window of `window` days."""

    def __init__(self, limit: int, window: float = 7.0):
        self.limit, self.window = limit, window
        self._asked: list[float] = []

    def remaining(self, t: float) -> int:
        self._asked = [a for a in self._asked if a > t - self.window]
        return max(0, self.limit - len(self._asked))

    def spend(self, t: float) -> None:
        self._asked.append(t)


def _cost_of(cost_verify: float | dict[str, float], relation: str) -> float:
    if isinstance(cost_verify, dict):
        return cost_verify.get(relation, cost_verify.get("*", 1.0))
    return cost_verify


def _premises(memory: ChronoEpistemicMemory, beliefs: Sequence[object]) -> dict[str, tuple]:
    """Proposition id -> (subject, relation, value) for everything the beliefs rest on."""
    premises = dict(memory.support(beliefs))
    for b in beliefs:  # a bare premise tuple is its own support
        if not isinstance(b, str):
            premises.setdefault(prop_id(b[0], b[1], freeze(b[2])), (b[0], b[1], freeze(b[2])))
    return premises


def rank_questions(memory: ChronoEpistemicMemory, beliefs: Sequence[object],
                   cost_verify: float | dict[str, float] = 1.0, t: float | None = None,
                   min_gain: float = 1e-3) -> list[Question]:
    """Every premise whose confirmation would raise the joint validity, most useful
    per unit of cost first.  A listing; `before_act` decides what is worth asking."""
    t = memory.now if t is None else t
    current = memory.infer(beliefs, t).probability
    out = []
    for pid, (s, r, v) in _premises(memory, beliefs).items():
        p = memory.prop_conf_of(s, r, v, t)
        gain = memory.infer(beliefs, t, assume=[pid]).probability - current
        if gain > min_gain:
            out.append(Question((s, r), v, p, gain, _cost_of(cost_verify, r)))
    return sorted(out, key=lambda q: (-q.priority, repr(q.slot)))


def batch_by_subject(questions: Sequence[Question], size: int = 3) -> list[list[Question]]:
    """Group questions about one subject so they can be asked in one turn."""
    groups: dict[str, list[Question]] = {}
    for q in questions:
        groups.setdefault(q.slot[0], []).append(q)
    return [g[i:i + size] for g in groups.values() for i in range(0, len(g), size)]


class _Pricing:
    """The probabilities one round of questions is priced with."""

    def __init__(self, memory: ChronoEpistemicMemory, beliefs: Sequence[object], t: float, exact_required: bool):
        self.memory, self.beliefs, self.t, self.exact_required = memory, list(beliefs), t, exact_required
        self.premises = _premises(memory, beliefs)
        self.inexact: str | None = None
        self.now = self._infer(memory, t)

    def _infer(self, memory: ChronoEpistemicMemory, t: float, **kw):
        result = memory.infer(self.beliefs, t, exact_required=self.exact_required, **kw)
        if not result.exact:
            self.inexact = result.method
        return result

    def _approximate(self, why: str) -> None:
        self.inexact = why
        if self.exact_required:
            raise InexactInference(Inference(self.now.probability, False, why))

    @staticmethod
    def categorical(memory: ChronoEpistemicMemory, slot: Slot):
        f = memory.filters.get(slot)
        return f if isinstance(f, (SlotFilter, PhaseTypeFilter)) and slot not in memory.event_slots() else None

    def alternative(self, memory: ChronoEpistemicMemory | None = None, t: float | None = None):
        """(validity, plan) of drawing the conclusions again from the values now
        most probable: the same justifications, with each outdated value
        replaced.  None if nothing would be replaced, or if no replacement is
        defined: no value to name, or a slot the beliefs cite several values of."""
        memory, t = memory or self.memory, self.t if t is None else t
        by_slot: dict[Slot, list[str]] = {}
        for pid, (s, r, _) in self.premises.items():
            by_slot.setdefault((s, r), []).append(pid)
        substitute, plan = {}, []
        for slot, pids in by_slot.items():
            f = self.categorical(memory, slot)
            planned = [self.premises[pid][2] for pid in pids]
            value = None if f is None else f.map(max(t, f.t), memory.rate(slot[1]))[0]
            if f is None or value in planned:
                plan += [self.premises[pid] for pid in pids]
                continue
            if value is None or len(pids) > 1:
                return None
            substitute[pids[0]] = (*slot, value)
            plan.append((*slot, value))
        if not substitute:
            return None
        return self._infer(memory, t, substitute=substitute).probability, plan

    def outcomes(self, pid: str, rho: float, no_answer: float, deny_share: float) -> list[Outcome]:
        """Each answer a check of one premise can get, how likely it is, and what
        would be believed after it.  The last is found by giving the answer to a
        throwaway copy of the memory exactly as `before_act` would record it."""
        subject, relation, value = self.premises[pid]
        slot, answered = (subject, relation), 1.0 - no_answer
        confidence, when = _confidence_for(self.memory, rho), max(self.t, self.memory.now)
        current = self.alternative()
        out = [Outcome("no answer", no_answer, self.now.probability, None if current is None else current[0])]

        def answer(label: str, mass: float, said) -> None:
            if mass <= 0:
                return
            twin = self.memory.hypothetical(slot)
            record_answer(twin, slot, value, said, when, confidence)
            other = self.alternative(twin, when)
            out.append(Outcome(label, mass, self._infer(twin, when).probability, None if other is None else other[0]))

        f = self.categorical(self.memory, slot)
        is_event = slot in self.memory.event_slots()
        if f is None and not is_event and slot not in self.memory.filters and relation not in self.memory.dynamics:
            f = self.memory.new_filter(relation)  # nothing recorded: every value is as likely
        if f is None:  # an event, membership or a range: the question is closed
            if is_event:
                about = self.memory.event_about(subject, relation, value, when)
                if about is None:  # no occurrence to ask about
                    return [Outcome("no answer", 1.0, out[0].validity, out[0].alternative)]
                p = about[2]
            else:
                p = self.memory.prop_conf_of(subject, relation, value, when)
                if isinstance(self.memory.filters.get(slot), NumericFilter):
                    self._approximate("a check of a numeric range is priced as a yes/no question")
            for said, mass in closed_answers(p, rho):
                answer("confirm" if said else "deny", answered * mass, said)
            return out

        if f.full and value not in f.p:  # the domain is taken by other values: it cannot be this one
            return [Outcome("no answer", 1.0, out[0].validity, out[0].alternative)]
        rate, at = self.memory.rate(relation), when if f.t is None else max(when, f.t)
        for said, mass in open_answers(lambda y: f.prob(y, at, rate), value, f.p, f.D, rho, deny_share):
            label = "confirm" if said is True else "deny" if said is False else "replace"
            answer(label, answered * mass, said)
        return out


def _confidence_for(memory: ChronoEpistemicMemory, rho: float) -> float:
    """The extraction confidence that gives a verification answer reliability `rho`."""
    chance, pinned = 1.0 / memory.D, memory.reliability.rho(VERIFIED_SOURCE)
    if rho > pinned + 1e-12:
        raise ValueError(f"verification is pinned at reliability {pinned}; raise it with set_reliability")
    if not rho > chance:
        raise ValueError("a verifier no better than chance is not worth asking")
    return min(1.0, (rho - chance) / (pinned - chance))


def record_answer(memory: ChronoEpistemicMemory, slot: Slot, asked, answer, when: float, confidence: float) -> None:
    """Enter the answer to "is it `asked`?".  Both the pricing of a check and its
    execution go through here."""
    value = asked if isinstance(answer, bool) else freeze(answer)
    modality = "negate" if answer is False else "assert"
    if slot not in memory.event_slots():
        memory.observe(*slot, value, VERIFIED_SOURCE, when, modality=modality, confidence=confidence)
        return
    about = memory.event_about(*slot, asked, when)
    event_id, day = (None, when) if about is None else about[:2]
    memory.observe(*slot, value, VERIFIED_SOURCE, day, modality=modality, recorded_at=when, confidence=confidence,
                   kind="event", event_id=event_id)


def _conclusions_on(memory: ChronoEpistemicMemory, slots: set[Slot]) -> list[str]:
    """Derived beliefs that rest, directly or not, on any of the slots."""
    stack = [pid for pid, (s, r, _) in memory._props.items() if (s, r) in slots]
    found: set[str] = set()
    while stack:
        for child in memory.graph.children.get(stack.pop(), ()):
            if child not in found:
                found.add(child)
                stack.append(child)
    return sorted(found)


def _decision(pricing: _Pricing, now: Choice, other, action: str, reason: str, asked: list[Question],
              touched: set[Slot]) -> Decision:
    memory, t = pricing.memory, pricing.t
    updated = {n: memory.infer([n], t).probability for n in _conclusions_on(memory, touched)}
    return Decision(action == "act", pricing.now.probability, reason, asked, action, now.loss,
                    pricing.inexact is None, pricing.inexact or pricing.now.method,
                    other[1] if action == "replan" else None, updated)


def before_act(memory: ChronoEpistemicMemory, beliefs: Sequence[object], cost_error: float,
               cost_verify: float | dict[str, float] = 1.0, verify: Verifier | None = None,
               t: float | None = None, budget: VerificationBudget | None = None,
               cost_abstain: float | None = None, cost_replan: float | None = None,
               verifier_error: float | None = None, no_answer: float = 0.0, deny_share: float = 0.5,
               exact_required: bool = False) -> Decision:
    """What to do with a plan that rests on `beliefs`.  Costs default as in
    `policy.Costs`; `verifier_error` to what the memory assumes of verification."""
    if not (0.0 <= no_answer <= 1.0 and 0.0 <= deny_share <= 1.0):
        raise ValueError("no_answer and deny_share are probabilities")
    costs = Costs(cost_error, _cost_of(cost_verify, "*"), cost_abstain, cost_replan)
    rho = memory.reliability.rho(VERIFIED_SOURCE) if verifier_error is None else 1.0 - verifier_error
    confidence = _confidence_for(memory, rho)
    t = memory.now if t is None else t
    asked: list[Question] = []
    done: set[tuple[Slot, object]] = set()
    touched: set[Slot] = set()
    while True:
        pricing = _Pricing(memory, beliefs, t, exact_required)
        other = pricing.alternative()
        now = terminal(pricing.now.probability, None if other is None else other[0], costs)
        best = None
        for pid, (s, r, v) in sorted(pricing.premises.items()):
            if ((s, r), v) in done:
                continue
            price = _cost_of(cost_verify, r)
            net = value_of_asking(now.loss, pricing.outcomes(pid, rho, no_answer, deny_share), costs, price)
            if net > 1e-12 and (best is None or net > best.net):
                gain = memory.infer(beliefs, t, assume=[pid]).probability - pricing.now.probability
                best = Question((s, r), v, memory.prop_conf_of(s, r, v, t), gain, price, net)

        if best is None:
            reason = {"act": "acting costs less than any check could save",
                      "replan": "what the plan rests on has probably changed",
                      "abstain": "too risky to act and no single check is worth its cost"}[now.action]
            return _decision(pricing, now, other, now.action, reason, asked, touched)
        if verify is None:
            return _decision(pricing, now, other, "verify", "verification needed", [*asked, best], touched)
        if budget is not None and not budget.remaining(t):
            return _decision(pricing, now, other, now.action, "verification budget spent", asked, touched)
        done.add((best.slot, best.value))
        answer = verify(best.slot[0], best.slot[1], best.value)
        if budget is not None:
            budget.spend(t)
        asked.append(best)
        if answer is None:
            continue
        t = max(t, memory.now)
        record_answer(memory, best.slot, best.value, answer, t, confidence)
        touched.add(best.slot)
        touched.update((best.slot[0], r) for r, _ in memory.implications.get(best.slot[1], ()))
