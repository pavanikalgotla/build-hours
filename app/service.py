"""Request lifecycle: PII screen -> route -> refuse/retrieve -> generate ->
contract -> trace -> response envelope.
"""

from __future__ import annotations

from uuid import uuid4

from config.settings import Settings
from generation import contract
from generation.client import LLMClient, LLMError, build_client
from generation.prompt import (
    STRICT_SYSTEM_INSTRUCTION,
    SYSTEM_INSTRUCTION,
    build_prompt,
)
from pipeline.load import Manifest
from retrieval.search import SearchHit, above_floor, search
from app import pii, urls
from app.models import Citation, ResponseEnvelope, RetrievedRef, Route, Trace
from app.router import route as route_question

REFUSAL_COPY: dict[str, str] = {
    "advice": (
        "I can share published facts about HDFC Mutual Fund schemes, but I can't "
        "give investment advice or recommendations. Try asking about the expense "
        "ratio, exit load, minimum SIP, or lock-in."
    ),
    "performance": (
        "I can't compute, compare, rank, or predict returns here. I can share "
        "published facts such as the expense ratio, exit load, minimum SIP, or "
        "benchmark."
    ),
    "pii": (
        "I can't accept or store personal identifiers such as PAN, Aadhaar, "
        "account numbers, OTPs, email, or phone numbers. Please remove the "
        "identifier and ask about a published scheme fact."
    ),
}

MISS_COPY = "That fact is not in the stored HDFC Mutual Fund sources I cover."

SAFE_ERROR_COPY = (
    "I couldn't reach the language model just now. Please try again in a moment."
)


def run_date(settings: Settings) -> str:
    """The single 'last updated' date, taken from the ingestion manifest."""
    path = settings.paths.raw / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: python -m scripts.run_ingest"
        )
    manifest = Manifest.model_validate_json(path.read_text(encoding="utf-8"))
    return manifest.run_date


class Assistant:
    """Ties the retrieval and generation stages together behind one method."""

    def __init__(
        self,
        settings: Settings,
        *,
        llm: LLMClient | None = None,
        encoder=None,
        collection=None,
        last_updated: str | None = None,
    ) -> None:
        self.settings = settings
        self._llm = llm
        self._encoder = encoder
        self._collection = collection
        self._last_updated = last_updated

    @property
    def last_updated(self) -> str:
        if self._last_updated is None:
            self._last_updated = run_date(self.settings)
        return self._last_updated

    # --- public API --------------------------------------------------------

    def answer(self, question: str) -> ResponseEnvelope:
        question = (question or "").strip()
        if not question:
            raise ValueError("question must not be empty")

        screen = pii.screen(question)
        if screen.matched:
            return self._refuse(
                route="pii",
                question=screen.redacted,
                redacted=True,
                reason="pii: " + ", ".join(screen.kinds),
            )

        decision = route_question(question, self.settings, llm=self._llm)
        if decision.route in ("advice", "performance"):
            return self._refuse(
                route=decision.route,
                question=question,
                redacted=False,
                reason=decision.reason,
            )

        return self._answer_fact(question, decision.reason)

    # --- fact path ---------------------------------------------------------

    def _answer_fact(self, question: str, reason: str) -> ResponseEnvelope:
        # If the question names a scheme, restrict retrieval to that scheme's own
        # page. Otherwise near-identical phrasing on sibling schemes (the same
        # "Exit load of 1% ..." line on every page) lets a Large Cap question
        # retrieve — and cite — the Mid Cap page.
        scheme_url = urls.scheme_seed_url(self.settings, question)
        where = {"source_url": scheme_url} if scheme_url else None
        hits = search(
            self.settings,
            question,
            encoder=self._encoder,
            collection=self._collection,
            where=where,
        )
        relevant = above_floor(hits, self.settings.similarity_floor)
        if not relevant:
            return self._miss(question, reason, hits)

        prompt = build_prompt(question, relevant)
        raw = self._generate(prompt, SYSTEM_INSTRUCTION)
        if raw is None:
            return self._safe_error(question, reason, hits)

        result = contract.enforce(
            raw,
            settings=self.settings,
            route="fact",
            supporting_url=relevant[0].source_url,
            fallback_url=urls.closest_seed_url(self.settings, question),
        )

        if result.rejected == "advice":
            retry = self._generate(prompt, STRICT_SYSTEM_INSTRUCTION)
            if retry is not None:
                raw = retry
                result = contract.enforce(
                    retry,
                    settings=self.settings,
                    route="fact",
                    supporting_url=relevant[0].source_url,
                    fallback_url=urls.closest_seed_url(self.settings, question),
                )
            if result.rejected == "advice":
                return self._refuse(
                    route="advice",
                    question=question,
                    redacted=False,
                    reason="contract: advice language",
                )

        if not result.ok or not result.answer.strip():
            return self._miss(question, reason, hits, raw_completion=raw)

        envelope = self._envelope(result.answer, result.citation_url, "fact")
        self._write_trace(
            question=question,
            route="fact",
            reason=reason,
            hits=hits,
            prompt=prompt,
            raw_completion=raw,
            envelope=envelope,
        )
        return envelope

    def _miss(
        self,
        question: str,
        reason: str,
        hits: list[SearchHit],
        raw_completion: str = "",
    ) -> ResponseEnvelope:
        allowed = self.settings.allowed_citation_urls
        url = urls.closest_seed_url(self.settings, question)
        # A retrieved page is only preferred when it actually cleared the floor
        # (the model refused a real context). On a true retrieval miss, fall back
        # to the closest seed page rather than citing a below-floor near-miss.
        if (
            hits
            and hits[0].score >= self.settings.similarity_floor
            and hits[0].source_url in allowed
        ):
            url = hits[0].source_url
        envelope = self._envelope(MISS_COPY, url, "fact")
        self._write_trace(
            question=question,
            route="fact",
            reason=reason,
            hits=hits,
            prompt="",
            raw_completion=raw_completion,
            envelope=envelope,
        )
        return envelope

    def _safe_error(
        self, question: str, reason: str, hits: list[SearchHit]
    ) -> ResponseEnvelope:
        url = urls.closest_seed_url(self.settings, question)
        envelope = self._envelope(SAFE_ERROR_COPY, url, "fact")
        self._write_trace(
            question=question,
            route="fact",
            reason=reason,
            hits=hits,
            prompt="",
            raw_completion="<provider error after retry>",
            envelope=envelope,
        )
        return envelope

    # --- refusals ----------------------------------------------------------

    def _refuse(
        self,
        route: Route,
        question: str,
        redacted: bool,
        reason: str,
    ) -> ResponseEnvelope:
        if route == "performance":
            url = urls.performance_url(self.settings, question)
        else:
            url = urls.education_url(self.settings)
        envelope = self._envelope(REFUSAL_COPY[route], url, route)
        self._write_trace(
            question=question,
            route=route,
            reason=reason,
            hits=[],
            prompt="",
            raw_completion="",
            envelope=envelope,
            redacted=redacted,
        )
        return envelope

    # --- helpers -----------------------------------------------------------

    def _envelope(self, answer: str, url: str, route: Route) -> ResponseEnvelope:
        return ResponseEnvelope(
            answer=answer.strip(),
            citation=Citation(label=urls.label_for(url, self.settings), url=url),
            last_updated=self.last_updated,
            route=route,
        )

    def _get_llm(self) -> LLMClient:
        if self._llm is None:
            self._llm = build_client(self.settings)
        return self._llm

    def _generate(self, prompt: str, system: str) -> str | None:
        """Generate with one retry; ``None`` means the provider kept failing."""
        llm = self._get_llm()
        try:
            return llm.generate(prompt, system=system)
        except LLMError:
            pass
        try:
            return llm.generate(prompt, system=system)
        except LLMError:
            return None

    def _write_trace(
        self,
        *,
        question: str,
        route: Route,
        reason: str,
        hits: list[SearchHit],
        prompt: str,
        raw_completion: str,
        envelope: ResponseEnvelope,
        redacted: bool = False,
    ) -> Trace:
        trace = Trace(
            trace_id=uuid4().hex[:12],
            question=question,
            route=route,
            route_reason=reason,
            retrieved=[
                RetrievedRef(
                    chunk_id=hit.chunk_id,
                    score=round(hit.score, 4),
                    source_url=hit.source_url,
                    scheme_name=hit.scheme_name,
                    section=hit.section,
                )
                for hit in hits
            ],
            prompt=prompt,
            raw_completion=raw_completion,
            final_answer=envelope.answer,
            citation=envelope.citation.url,
            last_updated=envelope.last_updated,
            redacted=redacted,
        )
        self.settings.paths.traces.mkdir(parents=True, exist_ok=True)
        (self.settings.paths.traces / f"{trace.trace_id}.json").write_text(
            trace.model_dump_json(indent=2), encoding="utf-8"
        )
        return trace


__all__ = ["Assistant", "MISS_COPY", "REFUSAL_COPY", "SAFE_ERROR_COPY", "run_date"]
