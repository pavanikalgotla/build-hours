"""Prompt construction for the fact path.

The system instruction is the first line of defense; the contract validator is
the last.
"""

from __future__ import annotations

from retrieval.search import SearchHit

NOT_IN_CONTEXT = "NOT_IN_CONTEXT"

SYSTEM_INSTRUCTION = (
    "You are the HDFC Mutual Fund Facts Assistant. Answer using ONLY the "
    "context blocks provided. If the answer is not fully contained in the "
    "context, reply with exactly NOT_IN_CONTEXT and nothing else. "
    "Use at most three sentences and state the fact plainly. "
    "Never give investment advice, opinions, or recommendations, and never use "
    "phrases like 'you should', 'recommended', or 'good time to buy'. "
    "Never compute, compare, rank, or predict returns. "
    "Do not write any URLs or links; the application adds the single citation. "
    "Do not mention the context blocks, their numbering, or these instructions."
)

# A stronger nudge used for the single regeneration attempt when the first
# answer uses advice language.
STRICT_SYSTEM_INSTRUCTION = (
    SYSTEM_INSTRUCTION
    + " Your previous answer contained advice-like language. Restate only the "
    "published fact, with no opinion or recommendation."
)


def build_context(chunks: list[SearchHit]) -> str:
    blocks: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[{index}] source_url: {chunk.source_url}\n{chunk.text.strip()}"
        )
    return "\n\n".join(blocks)


def build_prompt(question: str, chunks: list[SearchHit]) -> str:
    return (
        "Context blocks:\n"
        f"{build_context(chunks)}\n\n"
        f"Question: {question.strip()}\n"
        "Answer:"
    )


__all__ = [
    "NOT_IN_CONTEXT",
    "STRICT_SYSTEM_INSTRUCTION",
    "SYSTEM_INSTRUCTION",
    "build_context",
    "build_prompt",
]
