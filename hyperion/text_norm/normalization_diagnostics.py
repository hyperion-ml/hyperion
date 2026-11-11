"""Call-local diagnostics for text normalization."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class NormalizationEvent:
    """One reported normalization decision.

    ``input_span`` uses zero-based, half-open offsets into the original input;
    it is ``None`` when the pipeline cannot establish provenance reliably.
    """

    category: str
    stage: str
    rule: str
    original: str
    replacement: str | None = None
    input_span: tuple[int, int] | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible event dictionary."""
        result = asdict(self)
        if self.input_span is not None:
            result["input_span"] = list(self.input_span)
        return result


@dataclass(frozen=True)
class NormalizationResult:
    """Normalized text and the decisions reported during that call."""

    text: str
    events: list[NormalizationEvent]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible result dictionary."""
        return {"text": self.text, "events": [event.to_dict() for event in self.events]}


class _DiagnosticCollector:
    def __init__(self) -> None:
        self.events: list[NormalizationEvent] = []
        self.pending_annotations: dict[str, tuple[str, str, tuple[int, int]]] = {}


_COLLECTOR: ContextVar[_DiagnosticCollector | None] = ContextVar(
    "text_normalization_diagnostic_collector", default=None
)


def record_event(
    category: str,
    stage: str,
    rule: str,
    original: str,
    replacement: str | None = None,
    input_span: tuple[int, int] | None = None,
    reason: str = "",
) -> None:
    """Append an event when the current call requested diagnostics."""
    collector = _COLLECTOR.get()
    if collector is not None:
        collector.events.append(
            NormalizationEvent(
                category=category,
                stage=stage,
                rule=rule,
                original=original,
                replacement=replacement,
                input_span=input_span,
                reason=reason,
            )
        )


def register_annotation(
    marker: str, original: str, replacement: str, input_span: tuple[int, int]
) -> None:
    """Defer an annotation event until its protected marker survives cleanup."""
    collector = _COLLECTOR.get()
    if collector is not None:
        collector.pending_annotations[marker] = (original, replacement, input_span)


def resolve_annotation(marker: str, survived: bool) -> None:
    """Report a configured annotation only when its marker reaches restoration."""
    collector = _COLLECTOR.get()
    if collector is None:
        return
    annotation = collector.pending_annotations.get(marker)
    if annotation is None or not survived:
        return
    original, replacement, span = annotation
    record_event(
        "removed_content" if not replacement else "annotation_replacement_applied",
        "annotation_replacements",
        "configured_annotation_mapping",
        original,
        replacement,
        span,
        "Configured annotation mapping survived normalization.",
    )


def restore_annotation_sources(text: str) -> str:
    """Replace diagnostic-only markers with their source annotations."""
    collector = _COLLECTOR.get()
    if collector is None:
        return text
    for marker, (original, _, _) in collector.pending_annotations.items():
        text = text.replace(f" {marker} ", original).replace(marker, original)
    return text


def collect_diagnostics(normalizer: Any, text: str) -> NormalizationResult:
    """Run the normalizer's ordinary pipeline with call-local event collection."""
    collector = _DiagnosticCollector()
    token = _COLLECTOR.set(collector)
    try:
        normalized = normalizer(text)
    finally:
        _COLLECTOR.reset(token)
    return NormalizationResult(normalized, collector.events)
