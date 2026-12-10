"""ChronoRevise-Bench: remember, forget and reconsider, with exact ground truth.

Tracks
  T1 silent staleness        is the last stated value still true?  (no contradiction arrives)
  T2 unequal reliability     which value is true now, given conflicting reports?
  T3 derived beliefs         does a conclusion with alternative support still hold?
  T4 erasure                 is erased content gone from storage, including text derived from it?
"""
from .evaluate import evaluate
from .generate import Config, Episode, generate

__all__ = ["Config", "Episode", "generate", "evaluate"]
