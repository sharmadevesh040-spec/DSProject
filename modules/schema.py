"""Shared output schema and result helpers for all authenticity modules.

Every module in the system returns a dictionary with the exact structure:
    {"score": float, "flags": list[str], "evidence": dict[str, Any]}
"""

from __future__ import annotations

from typing import Any, TypedDict


class ModuleResult(TypedDict):
    """Standardized return dictionary for every verification module."""

    score: float
    flags: list[str]
    evidence: dict[str, Any]


def make_module_result(
    score: float,
    flags: list[str] | None = None,
    evidence: dict[str, Any] | None = None,
) -> ModuleResult:
    """Build and validate a standardized ``{score, flags, evidence}`` result.

    Args:
        score: Normalized risk/probability score clamped to ``[0.0, 1.0]``.
        flags: Machine-readable diagnostic flag identifiers triggered by the module.
        evidence: Structured diagnostic details explaining the score and flags.

    Returns:
        Validated dictionary containing ``score``, ``flags``, and ``evidence``.
    """
    clamped = float(max(0.0, min(1.0, score)))
    return {
        "score": round(clamped, 6),
        "flags": list(flags or []),
        "evidence": dict(evidence or {}),
    }
