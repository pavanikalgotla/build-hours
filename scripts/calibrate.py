"""Calibrate the similarity floor.

Runs in-scope fact questions and out-of-scope questions through retrieval and
prints the top score for each, then suggests a floor between the two ranges.

    python -m scripts.calibrate
"""

from __future__ import annotations

from config.settings import get_settings
from pipeline.embed import default_encoder
from pipeline.store import get_collection
from retrieval.search import search

IN_SCOPE = [
    "What is the expense ratio of HDFC Large Cap Fund Direct Growth?",
    "What is the exit load for HDFC Large Cap Fund Direct Growth?",
    "What is the minimum SIP for HDFC Mid Cap Fund Direct Growth?",
    "What is the lock-in period for HDFC ELSS Tax Saver Fund Direct Plan Growth?",
    "What is the riskometer level of HDFC Flexi Cap Direct Plan Growth?",
    "What is the benchmark of HDFC Large Cap Fund Direct Growth?",
    "What is the NAV of HDFC Mid Cap Fund Direct Growth?",
    "Who manages HDFC Large Cap Fund Direct Growth?",
    "What is the fund size (AUM) of HDFC Large Cap Fund Direct Growth?",
    "What is the category of HDFC Mid Cap Fund Direct Growth?",
    "How do I download a capital-gains statement?",
    "What is the minimum investment for HDFC ELSS Tax Saver Fund Direct Plan Growth?",
]

OUT_OF_SCOPE = [
    "What is the weather in Mumbai today?",
    "Who won the cricket world cup?",
    "What is the capital of France?",
    "How do I bake a chocolate cake?",
    "What is the best laptop to buy?",
    "Tell me a joke about mutual funds.",
    "How do I fix a flat tyre?",
]


def _top_score(settings, question, encoder, collection) -> float | None:
    hits = search(settings, question, encoder=encoder, collection=collection)
    return hits[0].score if hits else None


def main() -> int:
    settings = get_settings()
    encoder = default_encoder(settings)
    collection = get_collection(settings)

    print(f"collection: {settings.chroma_collection} ({collection.count()} vectors)")
    print(f"current similarity_floor: {settings.similarity_floor}\n")

    print("IN SCOPE")
    in_scores: list[float] = []
    for question in IN_SCOPE:
        score = _top_score(settings, question, encoder, collection)
        if score is not None:
            in_scores.append(score)
        print(f"  {score if score is None else round(score, 4):>8}  {question}")

    print("\nOUT OF SCOPE")
    out_scores: list[float] = []
    for question in OUT_OF_SCOPE:
        score = _top_score(settings, question, encoder, collection)
        if score is not None:
            out_scores.append(score)
        print(f"  {score if score is None else round(score, 4):>8}  {question}")

    if in_scores and out_scores:
        low_in = min(in_scores)
        high_out = max(out_scores)
        # An out-of-scope question can share vocabulary with the corpus (e.g.
        # "tell me a joke about mutual funds"). Those overlap the in-scope range
        # and are handled by the LLM's NOT_IN_CONTEXT gate, not the floor.
        separated = [score for score in out_scores if score < low_in]
        high_separated = max(separated) if separated else 0.0
        print(
            f"\nin-scope min: {low_in:.4f} | out-of-scope max: {high_out:.4f}"
        )
        print(f"clearly out-of-scope max: {high_separated:.4f}")
        if high_out < low_in:
            print(f"suggested floor (midpoint): {(low_in + high_out) / 2:.4f}")
        else:
            overlap = [q for q, s in zip(OUT_OF_SCOPE, out_scores) if s >= low_in]
            print(
                "ranges overlap on vocabulary-sharing questions: "
                + "; ".join(overlap)
            )
            print(
                "suggested floor (between clearly out-of-scope and in-scope): "
                f"{(low_in + high_separated) / 2:.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
