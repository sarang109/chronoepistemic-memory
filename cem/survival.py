"""Survival analysis of validity durations, with right censoring.

A duration is (length, ended): `ended` is False when the fact was still true at
the end of observation.  Dropping censored facts biases half-lives downwards, so
every estimator here uses them.  Used to test whether a relation's change process
is memoryless (exponential) or age-dependent (Weibull shape != 1).
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

Duration = tuple[float, bool]


def kaplan_meier(durations: Sequence[Duration]) -> list[tuple[float, float]]:
    """Product-limit estimate of S(t) as [(event time, survival just after it)]."""
    data = sorted(durations)
    at_risk, s, curve, i = len(data), 1.0, [], 0
    while i < len(data):
        t, deaths, leaving = data[i][0], 0, 0
        while i < len(data) and data[i][0] == t:
            deaths += data[i][1]
            leaving += 1
            i += 1
        if deaths:
            s *= 1.0 - deaths / at_risk
            curve.append((t, s))
        at_risk -= leaving
    return curve


def survival_at(curve: Sequence[tuple[float, float]], t: float) -> float:
    s = 1.0
    for time, value in curve:
        if time > t:
            break
        s = value
    return s


def median_survival(curve: Sequence[tuple[float, float]]) -> float:
    return next((t for t, s in curve if s <= 0.5), math.inf)


@dataclass
class Fit:
    family: str
    shape: float  # 1 for exponential; < 1 means the hazard falls with age
    scale: float
    log_likelihood: float
    n: int
    events: int

    @property
    def aic(self) -> float:
        return 2 * (1 if self.family == "exponential" else 2) - 2 * self.log_likelihood

    def survival(self, t: float) -> float:
        return math.exp(-((t / self.scale) ** self.shape))

    @property
    def half_life(self) -> float:
        return self.scale * math.log(2) ** (1 / self.shape)

    @property
    def rate(self) -> float:
        """Rate of the exponential law with the same half-life."""
        return math.log(2) / self.half_life


def _clean(durations: Sequence[Duration]) -> list[Duration]:
    data = [(max(float(t), 1e-9), bool(e)) for t, e in durations]
    if not any(e for _, e in data):
        raise ValueError("need at least one observed change to fit a duration law")
    return data


def _loglik(data: Sequence[Duration], shape: float, scale: float) -> float:
    ll = 0.0
    for t, ended in data:
        z = t / scale
        ll -= z ** shape
        if ended:
            ll += math.log(shape / scale) + (shape - 1) * math.log(z)
    return ll


def fit_exponential(durations: Sequence[Duration]) -> Fit:
    data = _clean(durations)
    events = sum(e for _, e in data)
    scale = sum(t for t, _ in data) / events
    return Fit("exponential", 1.0, scale, _loglik(data, 1.0, scale), len(data), events)


def fit_weibull(durations: Sequence[Duration], lo: float = 0.05, hi: float = 20.0) -> Fit:
    """Maximum likelihood.  For a given shape k the scale is (sum t^k / d)^(1/k),
    and the profile score in k is monotone, so bisection finds it."""
    data = _clean(durations)
    events = sum(e for _, e in data)
    t_max = max(t for t, _ in data)
    logs = [math.log(t / t_max) for t, _ in data]
    mean_event_log = sum(x for x, (_, e) in zip(logs, data) if e) / events

    def score(k: float) -> float:
        weights = [math.exp(k * x) for x in logs]
        return sum(w * x for w, x in zip(weights, logs)) / sum(weights) - 1.0 / k - mean_event_log

    a, b = lo, hi
    for _ in range(80):
        mid = (a + b) / 2
        a, b = (mid, b) if score(mid) < 0 else (a, mid)
    k = (a + b) / 2
    scale = t_max * (sum(math.exp(k * x) for x in logs) / events) ** (1 / k)
    return Fit("weibull", k, scale, _loglik(data, k, scale), len(data), events)
