"""Model bench: cross-tournament comparison of LLM providers / models.

Given one research goal and a list of `(label, provider, model)` candidates,
the bench:

1. Runs Generation N times for each candidate under a per-candidate Config
   override (its own provider + model + API key resolution).
2. Drops all produced hypotheses into a single round-robin Elo tournament
   judged by ONE fixed `judge_provider` / `judge_model` so the comparison
   is fair (no echo-judge bias and no per-side judge drift).
3. Aggregates per-candidate stats: mean Elo, top Elo, win-rate, $/hyp,
   latency, dollars spent.
4. Persists everything to bench_runs / bench_candidates / bench_matches
   and writes a JSON artifact summary.

This is a *separate* code path from Supervisor: a bench never runs one, never
writes `tournament_matches`, and shares no Elo state with regular sessions. It
reuses the underlying GenerationAgent and the Elo math.

It does leave rows in the main tables. The hypotheses and transcripts the
Generation agent and the LLM clients write have foreign keys into `sessions` and
`tasks`, so each bench creates one private session (found again through
`config_snapshot.bench_id`) and one task per generation call. Nothing in the
bench queues or claims those tasks for a worker. When the bench ends, the
session is marked `done` (`failed` if the bench failed or produced nothing,
`aborted` if it was interrupted) and any task still unfinished is cancelled, so
`co-scientist list` shows a finished session rather than a live run and no work
is left for a worker to pick up.
"""

from .goldset import (
    AML_REPURPOSING_PAPER_5,
    AML_REPURPOSING_PAPER_TOP3,
    GOLDSETS,
    GoldEntity,
    GoldSet,
    HitRecord,
)
from .presets import PRESETS, get_preset
from .runner import BenchCandidate, BenchOutcome, run_bench

__all__ = [
    "AML_REPURPOSING_PAPER_5",
    "AML_REPURPOSING_PAPER_TOP3",
    "GOLDSETS",
    "PRESETS",
    "BenchCandidate",
    "BenchOutcome",
    "GoldEntity",
    "GoldSet",
    "HitRecord",
    "get_preset",
    "run_bench",
]
