"""Preference-pair construction from verifier ranks.

DPO pairs are only as good as the margin between chosen and rejected. Two rules:

* a pair is emitted only when the score gap is at least `min_margin`;
* a pair is dropped when the preferred answer is dramatically longer than the rejected one,
  because otherwise the model learns "longer is better" instead of "correct is better".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .verify import Executor, Verdict, verify


@dataclass
class Pair:
    prompt: str
    chosen: str
    rejected: str
    chosen_score: int
    rejected_score: int
    margin: int
    chosen_error: str
    rejected_error: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "chosen": self.chosen,
            "rejected": self.rejected,
            "chosen_score": self.chosen_score,
            "rejected_score": self.rejected_score,
            "margin": self.margin,
            "chosen_error": self.chosen_error,
            "rejected_error": self.rejected_error,
        }


def _as_text(candidate: Any) -> str:
    return candidate if isinstance(candidate, str) else repr(candidate)


def build_pairs(
    prompt: str,
    candidates: list[Any],
    tools: list[dict[str, Any]],
    executor: Executor | None = None,
    min_margin: int = 1,
    max_length_ratio: float = 3.0,
) -> list[Pair]:
    if len(candidates) < 2:
        return []
    verdicts: list[tuple[Any, Verdict]] = [(c, verify(c, tools, executor)) for c in candidates]
    verdicts.sort(key=lambda pair: pair[1].score, reverse=True)

    pairs: list[Pair] = []
    best_candidate, best = verdicts[0]
    for candidate, verdict in verdicts[1:]:
        margin = best.score - verdict.score
        if margin < min_margin:
            continue
        chosen_text, rejected_text = _as_text(best_candidate), _as_text(candidate)
        long_, short_ = sorted((len(chosen_text), len(rejected_text)), reverse=True)
        if short_ > 0 and long_ / short_ > max_length_ratio:
            continue
        pairs.append(
            Pair(
                prompt=prompt,
                chosen=chosen_text,
                rejected=rejected_text,
                chosen_score=best.score,
                rejected_score=verdict.score,
                margin=margin,
                chosen_error=best.error_type,
                rejected_error=verdict.error_type,
            )
        )
    return pairs
