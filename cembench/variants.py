"""Ways of changing the decision benchmark's world or what a system believes about it.

`world_variant` swaps the tables the generator draws from (relations, dependencies,
sources, how long reports are delayed) for the duration of a block, so an
experiment can use worlds that tuning never saw.  `SubjectLinks` is the library's
memory with its dependency links switched off or on per subject, which a table
shared by all subjects cannot do: it lets a store be wrong about some people's
links and not others'.
"""
from __future__ import annotations

import random
from collections.abc import Iterator, Mapping
from contextlib import contextmanager

from cem import ChronoEpistemicMemory

from . import decisions as world
from . import planners

_TABLES = ("RELATIONS", "DEPENDS", "ANNOUNCED", "SOURCES")


@contextmanager
def world_variant(relations: Mapping | None = None, depends: Mapping | None = None, announced: Mapping | None = None,
                  sources: Mapping | None = None, premises: tuple[str, ...] | None = None,
                  late_days: float | None = None) -> Iterator[None]:
    """Generate episodes from other tables.  Anything left out stays as it is."""
    saved = {name: dict(getattr(world, name)) for name in _TABLES}
    old = {"CONCLUSION_PREMISES": world.CONCLUSION_PREMISES, "LATE_DAYS": world.LATE_DAYS}
    try:
        for name, new in zip(_TABLES, (relations, depends, announced, sources)):
            if new is not None:
                table = getattr(world, name)
                table.clear()
                table.update(new)
        if premises is not None:
            world.CONCLUSION_PREMISES = premises
        if late_days is not None:
            world.LATE_DAYS = late_days
        yield
    finally:
        for name, table in saved.items():
            current = getattr(world, name)
            current.clear()
            current.update(table)
        world.CONCLUSION_PREMISES = old["CONCLUSION_PREMISES"]
        world.LATE_DAYS = old["LATE_DAYS"]


class SubjectLinks(ChronoEpistemicMemory):
    """A memory whose implication rules apply to some subjects only: `off` holds
    (subject, parent relation, dependent relation) triples that are not followed."""
    off: frozenset[tuple[str, str, str]] = frozenset()

    def _imply(self, trigger, filters, applied) -> None:
        if not self.off:
            return super()._imply(trigger, filters, applied)
        kept = {r: [(c, q) for c, q in self.implications[r] if (trigger.subject, r, c) not in self.off]
                for r in (trigger.relation,) if r in self.implications}
        saved = self.implications
        try:
            self.implications = {**saved, **kept}
            super()._imply(trigger, filters, applied)
        finally:
            self.implications = saved


def with_subject_links(planner: planners.Filtering, spurious: Mapping[tuple[str, str], float] | None = None,
                       off: set[tuple[str, str, str]] | None = None) -> planners.Filtering:
    """The planner's memory taught extra links (parent, child) -> strength, and told which
    (subject, parent, child) triples to ignore.  Returns the planner."""
    memory = planner.memory
    memory.__class__ = SubjectLinks
    for (parent, child), q in (spurious or {}).items():
        memory.implications.setdefault(parent, [])
        memory.implications[parent] = [*memory.implications[parent], (child, q)]
    memory.off = frozenset(off or ())
    return planner


def draw_link_errors(users: list[str], true: Mapping[str, tuple[str, float]],
                     candidates: Mapping[tuple[str, str], float], missing: float, wrong: float,
                     seed: str) -> set[tuple[str, str, str]]:
    """The (subject, parent, child) triples a store does not follow.  A true link is lost for a subject with
    probability `missing`; a false link (`candidates`, taught to the memory for everyone) is believed for a
    subject with probability `wrong`, and ignored otherwise."""
    rng = random.Random(seed)
    off: set[tuple[str, str, str]] = set()
    for user in users:
        for child, (parent, _) in true.items():
            if rng.random() < missing:
                off.add((user, parent, child))
        for parent, child in candidates:
            if rng.random() >= wrong:
                off.add((user, parent, child))
    return off
