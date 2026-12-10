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

import heapq
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

IN, OUT = "IN", "OUT"


@dataclass
class Node:
    nid: str
    rank: int
    base: bool
    conf: float = 0.0
    justifications: List[Tuple[FrozenSet[str], float]] = field(default_factory=list)
    label: Optional[str] = None
    uncertain: bool = False
    payload: object = None


class JustificationGraph:
    def __init__(self, hi: float = 0.6, lo: float = 0.4):
        if not 0 <= lo < hi <= 1:
            raise ValueError("need 0 <= lo < hi <= 1")
        self.hi, self.lo = hi, lo
        self.nodes: Dict[str, Node] = {}
        self.children: Dict[str, Set[str]] = {}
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

    def add_base(self, nid: str, conf: float, payload=None) -> None:
        n = self._new(nid, True, payload)
        n.conf = conf
        self._relabel(n)

    def add_derived(self, nid: str, justifications: Iterable[Tuple[Iterable[str], float]], payload=None) -> None:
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
    def _eval(self, n: Node, conf_of: Optional[Callable[[str], float]] = None) -> float:
        get = conf_of or (lambda k: self.nodes[k].conf)
        miss = 1.0
        for prem, q in n.justifications:
            s = q
            for p in prem:
                s *= get(p)
            miss *= 1.0 - s
        return 1.0 - miss

    def evaluate(self, nid: str, base_conf: Callable[[str], float]) -> float:
        """Lazy, time-indexed evaluation: base confidences supplied by caller
        (e.g. slot filters advanced to query time).  Memoised per call."""
        memo: Dict[str, float] = {}

        def rec(k: str) -> float:
            if k in memo:
                return memo[k]
            n = self.nodes[k]
            v = base_conf(k) if n.base else self._eval(n, rec)
            memo[k] = v
            return v

        return rec(nid)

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
    def set_base(self, nid: str, conf: float, eps: float = 0.0) -> List[str]:
        n = self.nodes[nid]
        if not n.base:
            raise ValueError("only base nodes take direct confidence")
        n.conf = conf
        self._relabel(n)
        return self.propagate([nid], eps)

    def propagate(self, changed: Iterable[str], eps: float = 0.0) -> List[str]:
        """Incremental re-evaluation of descendants in topological (rank) order.
        With eps = 0 the result equals full recomputation (Theorem 5)."""
        heap: List[Tuple[int, str]] = []
        seen: Set[str] = set()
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
            delta = abs(new - n.conf)
            n.conf = new
            self._relabel(n)
            touched.append(k)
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
    def erase(self, nid: str) -> List[str]:
        """Governed erasure with taint cascade. Returns every erased node id."""
        erased: List[str] = []
        stack = [nid]
        dirty: Set[str] = set()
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
        for ch in [d for d in dirty if d in self.nodes]:
            n = self.nodes[ch]
            n.conf = self._eval(n)
            self._relabel(n)
        self.propagate([d for d in dirty if d in self.nodes])
        return erased

    def ancestors(self, nid: str) -> Set[str]:
        out: Set[str] = set()
        stack = [nid]
        while stack:
            n = self.nodes[stack.pop()]
            for prem, _ in n.justifications:
                for p in prem:
                    if p not in out:
                        out.add(p)
                        stack.append(p)
        return out
