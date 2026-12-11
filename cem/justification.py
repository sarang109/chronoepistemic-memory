"""Probabilistic justification graph for derived beliefs (a graded TMS).

A derived belief d holds one or more justifications J_k = (premises_k, q_k):
the premises are ANDed, q_k is the reliability of the inference step, and
alternative justifications are ORed:

    c(d) = 1 - prod_k ( 1 - q_k * prod_{p in J_k} c(p) )        (noisy-OR of noisy-ANDs)

This is a graded generalisation of Doyle's JTMS labelling: with c in {0,1}
and q = 1 it reproduces IN/OUT labels exactly.  Labels use hysteresis
(IN above `hi`, OUT below `lo`, otherwise keep the old label and flag
UNCERTAIN) so beliefs do not flap (Theorem 7).

Erasure is lineage-aware: deleting a node removes every justification that
uses it; a derived node that loses all justifications is erased in turn
(Theorem 6, derivative erasure).
"""
from __future__ import annotations

import copy
import heapq
from collections import ChainMap
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

IN, OUT = "IN", "OUT"


@dataclass(frozen=True)
class Inference:
    """A probability and how it was obtained."""
    probability: float
    exact: bool
    method: str                     # "tree" | "enumeration" | "contradiction" | "independence approximation"
    worlds: int = 1                 # combinations an exact answer has to enumerate
    max_worlds: int = 4096
    shared_variables: int = 0       # exclusive groups and conclusions that are cited more than once
    impossible_justifications: int = 0  # dropped because they need two values of one slot


class InexactInference(RuntimeError):
    """An exact answer was required and the computation budget does not allow one."""

    def __init__(self, result: Inference):
        super().__init__(f"exact inference needs {result.worlds} worlds, more than the budget of {result.max_worlds}")
        self.result = result


class InexactWarning(UserWarning):
    """A plain number was asked for and only an approximation is available."""


@dataclass
class Node:
    nid: str
    rank: int
    base: bool
    conf: float = 0.0
    justifications: list[tuple[frozenset[str], float]] = field(default_factory=list)
    label: str | None = None
    uncertain: bool = False
    payload: object = None
    residual: float = 0.0    # change accumulated but not yet propagated to children
    withheld: bool = False   # content may reflect erased data; re-materialise before showing it


class JustificationGraph:
    def __init__(self, hi: float = 0.6, lo: float = 0.4):
        if not 0 <= lo < hi <= 1:
            raise ValueError("need 0 <= lo < hi <= 1")
        self.hi, self.lo = hi, lo
        self.nodes: dict[str, Node] = {}
        self.children: dict[str, set[str]] = {}
        self._rank = 0
        self.label_flips = 0

    # ------------------------------------------------------------ building
    def _new(self, nid: str, base: bool, payload=None) -> Node:
        if nid in self.nodes:
            raise KeyError(f"duplicate node {nid}")
        self._rank += 1
        n = Node(nid, self._rank, base, payload=payload)
        self.nodes[nid] = n
        self.children[nid] = set()
        return n

    def fork(self) -> JustificationGraph:
        """A view that takes new base nodes without this graph seeing them."""
        twin = copy.copy(self)
        twin.nodes, twin.children = ChainMap({}, self.nodes), ChainMap({}, self.children)
        return twin

    def add_base(self, nid: str, conf: float, payload=None) -> None:
        n = self._new(nid, True, payload)
        n.conf = conf
        self._relabel(n)

    def add_derived(self, nid: str, justifications: Iterable[tuple[Iterable[str], float]], payload=None) -> None:
        js = [(frozenset(p), q) for p, q in justifications]
        for prem, _ in js:
            missing = [p for p in prem if p not in self.nodes]
            if missing:
                # Premises must already exist => insertion order is a topological order (no cycles).
                raise KeyError(f"unknown premises {missing}: cite-or-don't-write")
        n = self._new(nid, False, payload)
        n.justifications = js
        for prem, _ in js:
            for p in prem:
                self.children[p].add(nid)
        n.conf = self._eval(n)
        self._relabel(n)

    # ---------------------------------------------------------- evaluation
    def _eval(self, n: Node, conf_of: Callable[[str], float] | None = None) -> float:
        get = conf_of or (lambda k: self.nodes[k].conf)
        miss = 1.0
        for prem, q in n.justifications:
            s = q
            for p in prem:
                s *= get(p)
            miss *= 1.0 - s
        return 1.0 - miss

    def _justifications(self, nid: str) -> list[tuple[frozenset[str], float]]:
        node = self.nodes.get(nid)  # an id the graph does not hold is a base event of the caller's
        return [] if node is None else node.justifications

    def evaluate(self, nid: str, base_conf: Callable[[str], float],
                 fixed: dict[str, float] | None = None,
                 justifications: Callable[[str], list] | None = None) -> float:
        """Lazy, time-indexed evaluation: base confidences supplied by caller
        (e.g. slot filters advanced to query time).  Memoised per call and
        iterative, so arbitrarily long derivation chains are safe.

        This treats every citation as independent, which is exact when no node
        is cited twice; use `joint` when support is shared."""
        of = justifications or self._justifications
        memo: dict[str, float] = dict(fixed or {})
        stack = [nid]
        while stack:
            k = stack[-1]
            if k in memo:
                stack.pop()
                continue
            n = self.nodes.get(k)
            if n is None or n.base:
                memo[k] = base_conf(k)
                stack.pop()
                continue
            pending = [p for prem, _ in of(k) for p in prem if p not in memo]
            if pending:
                stack.extend(pending)
                continue
            miss = 1.0
            for prem, q in of(k):
                s = q
                for p in prem:
                    s *= memo[p]
                miss *= 1.0 - s
            memo[k] = 1.0 - miss
            stack.pop()
        return memo[nid]

    def _possible(self, roots: list[str], group_of: Callable[[str], str], justifications: Callable[[str], list]):
        """What can ever hold.  `needs[k]` is the set of base events that are true
        whenever k is, or None if k cannot hold at all: two members of one
        exclusive group would have to be true together.  Returns the
        justifications that can fire and a function combining needs."""
        seen, stack = set(), list(roots)
        while stack:
            k = stack.pop()
            if k not in seen:
                seen.add(k)
                stack.extend(p for prem, _ in justifications(k) for p in prem)

        needs: dict[str, frozenset[str] | None] = {}
        live: dict[str, list] = {}
        dropped = 0

        def together(ids) -> frozenset[str] | None:
            union: set[str] = set()
            for p in ids:
                if needs[p] is None:
                    return None
                union |= needs[p]
            return frozenset(union) if len({group_of(k) for k in union}) == len(union) else None

        def rank(k: str) -> int:
            node = self.nodes.get(k)
            return 0 if node is None or node.base else node.rank

        for k in sorted(seen, key=rank):  # premises before what rests on them
            node = self.nodes.get(k)
            if node is None or node.base:
                needs[k] = frozenset() if k.startswith("obs:") else frozenset([k])
                live[k] = []
                continue
            kept, common = [], None
            for prem, q in justifications(k):
                needed = together(prem) if q > 0 else None
                if needed is None:
                    dropped += 1
                    continue
                kept.append((prem, q))
                common = needed if common is None else common & needed
            live[k] = kept
            needs[k] = common
        return live, together, dropped

    def joint(self, nids: Iterable[str], base_conf: Callable[[str], float],
              group_of: Callable[[str], str] | None = None, max_worlds: int = 4096,
              exact_required: bool = False, rename: dict[str, str] | None = None) -> Inference:
        """P(every node in `nids` holds) under possible-world semantics.

        Each base node is an event, each justification fires independently with
        probability q, and base nodes with the same `group_of` key are mutually
        exclusive (two values of one slot).  Justifications that need two members
        of a group are removed first, and only variables still cited more than
        once are enumerated; the rest of the graph is then a tree, where the
        product formula is exact (Theorem 11).  If more than `max_worlds`
        combinations would be needed the result is marked as an independence
        approximation, or `InexactInference` is raised if `exact_required`.

        `rename` asks about the same structure resting on other base events:
        every citation of a key is read as a citation of its value."""
        roots = list(nids)
        group_of = group_of or (lambda k: k)
        cited_by = self._justifications
        if rename:
            def cited_by(k: str) -> list:
                return [(frozenset(rename.get(p, p) for p in prem), q) for prem, q in self._justifications(k)]

            roots = [rename.get(r, r) for r in roots]
        live, together, dropped = self._possible(roots, group_of, cited_by)
        if together(roots) is None:
            return Inference(0.0, True, "contradiction", max_worlds=max_worlds, impossible_justifications=dropped)
        of = live.__getitem__
        scope, cited, stack = set(), {}, list(roots)
        for r in roots:
            cited[r] = cited.get(r, 0) + 1
        while stack:
            k = stack.pop()
            if k in scope:
                continue
            scope.add(k)
            for prem, _ in of(k):
                for p in prem:
                    cited[p] = cited.get(p, 0) + 1
                    stack.append(p)

        def is_base(k: str) -> bool:
            node = self.nodes.get(k)
            return node is None or node.base

        groups: dict[str, list[str]] = {}
        for k in scope:
            if is_base(k) and not k.startswith("obs:"):  # observation anchors are certain
                groups.setdefault(group_of(k), []).append(k)
        slots = [sorted(m) for m in groups.values() if len(m) > 1 or cited[m[0]] > 1]
        shared = sorted((k for k in scope if not is_base(k) and cited[k] > 1), key=lambda k: self.nodes[k].rank)
        worlds = 1
        for members in slots:
            worlds *= len(members) + 1
        worlds *= 2 ** len(shared)

        def product(fixed):
            out = 1.0
            for r in roots:
                out *= fixed[r] if r in fixed else self.evaluate(r, base_conf, fixed, of)
            return out

        def result(probability: float, exact: bool, method: str) -> Inference:
            return Inference(probability, exact, method, worlds, max_worlds, len(slots) + len(shared), dropped)

        if worlds > max_worlds:
            approximate = result(product({}), False, "independence approximation")
            if exact_required:
                raise InexactInference(approximate)
            return approximate
        base = {k: base_conf(k) for members in slots for k in members}

        def walk(i: int, fixed: dict[str, float]) -> float:
            if i < len(slots):
                members = slots[i]
                total = sum(base[k] for k in members)
                scale = 1.0 / total if total > 1.0 else 1.0
                outcomes = [(base[k] * scale, k) for k in members]
                outcomes.append((max(0.0, 1.0 - total), None))
                return sum(w * walk(i + 1, {**fixed, **{k: float(k == true) for k in members}})
                           for w, true in outcomes if w > 0)
            j = i - len(slots)
            if j < len(shared):
                k = shared[j]
                p = self.evaluate(k, base_conf, fixed, of)
                return sum(w * walk(i + 1, {**fixed, k: v}) for w, v in ((p, 1.0), (1.0 - p, 0.0)) if w > 0)
            return product(fixed)

        return result(walk(0, {}), True, "enumeration" if slots or shared else "tree")

    def _relabel(self, n: Node) -> None:
        old = n.label
        if n.conf >= self.hi:
            n.label, n.uncertain = IN, False
        elif n.conf <= self.lo:
            n.label, n.uncertain = OUT, False
        else:
            n.uncertain = True
            if old is None:  # first labelling inside the band
                n.label = IN if n.conf >= 0.5 else OUT
        if old is not None and n.label != old:
            self.label_flips += 1

    # --------------------------------------------------------- propagation
    def set_base(self, nid: str, conf: float, eps: float = 0.0) -> list[str]:
        n = self.nodes[nid]
        if not n.base:
            raise ValueError("only base nodes take direct confidence")
        n.conf = conf
        self._relabel(n)
        return self.propagate([nid], eps)

    def propagate(self, changed: Iterable[str], eps: float = 0.0) -> list[str]:
        """Incremental re-evaluation of descendants in topological (rank) order.
        With eps = 0 the result equals full recomputation (Theorem 5).  With
        eps > 0 each node accumulates the change it has not yet passed on, so
        many small updates cannot drift without bound."""
        heap: list[tuple[int, str]] = []
        seen: set[str] = set()
        for c in changed:
            for ch in self.children.get(c, ()):
                if ch not in seen:
                    seen.add(ch)
                    heapq.heappush(heap, (self.nodes[ch].rank, ch))
        touched = []
        while heap:
            _, k = heapq.heappop(heap)
            n = self.nodes.get(k)
            if n is None:
                continue
            new = self._eval(n)
            delta = abs(new - n.conf) + n.residual
            n.conf = new
            self._relabel(n)
            touched.append(k)
            n.residual = 0.0 if delta > eps else delta
            if delta > eps:
                for ch in self.children[k]:
                    if ch not in seen:
                        seen.add(ch)
                        heapq.heappush(heap, (self.nodes[ch].rank, ch))
        return touched

    def recompute_all(self) -> None:
        for n in sorted(self.nodes.values(), key=lambda x: x.rank):
            if not n.base:
                n.conf = self._eval(n)
                self._relabel(n)

    # ------------------------------------------------------------- erasure
    def erase(self, nid: str) -> list[str]:
        """Governed erasure with taint cascade. Returns every erased node id.

        A node that loses a justification but keeps another survives, but its
        stored content was written while the erased support existed.  That
        content is destroyed, for it and for everything derived from it, and
        the nodes stay `withheld` until re-materialised."""
        erased: list[str] = []
        stack = [nid]
        dirty: set[str] = set()
        while stack:
            k = stack.pop()
            if k not in self.nodes:
                continue
            erased.append(k)
            kids = self.children.pop(k, set())
            node = self.nodes.pop(k)
            for prem, _ in node.justifications:
                for p in prem:
                    if p in self.children:
                        self.children[p].discard(k)
            for ch in kids:
                c = self.nodes.get(ch)
                if c is None:
                    continue
                c.justifications = [(pr, q) for pr, q in c.justifications if k not in pr]
                if not c.justifications:
                    stack.append(ch)
                else:
                    dirty.add(ch)
        survivors = sorted((d for d in dirty if d in self.nodes), key=lambda k: self.nodes[k].rank)
        for ch in survivors:
            n = self.nodes[ch]
            n.conf = self._eval(n)
            self._relabel(n)
        self.propagate(survivors)
        for k in self.descendants(survivors) | set(survivors):
            self.nodes[k].withheld, self.nodes[k].payload = True, None
        return erased

    def descendants(self, roots: Iterable[str]) -> set[str]:
        out: set[str] = set()
        stack = list(roots)
        while stack:
            for ch in self.children.get(stack.pop(), ()):
                if ch not in out:
                    out.add(ch)
                    stack.append(ch)
        return out

    def ancestors(self, nid: str) -> set[str]:
        out: set[str] = set()
        stack = [nid]
        while stack:
            n = self.nodes[stack.pop()]
            for prem, _ in n.justifications:
                for p in prem:
                    if p not in out:
                        out.add(p)
                        stack.append(p)
        return out
