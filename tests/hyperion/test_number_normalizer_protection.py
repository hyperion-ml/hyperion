"""Regression tests for protecting unsupported numeric expressions."""

import pytest

from hyperion.text_norm.base_number_normalizer import BaseNumberNormalizer
from hyperion.text_norm.text_normalizer_factory import TextNormalizerFactory

_NON_ENGLISH_TEXT_NORMALIZERS = tuple(
    sorted(
        {
            normalizer
            for normalizer in TextNormalizerFactory.normalizers.values()
            if normalizer.__name__ != "EnglishTextNormalizer"
        },
        key=lambda normalizer: normalizer.__name__,
    )
)


@pytest.mark.parametrize(
    "expression",
    [
        "3.14",
        "-2",
        "+7",
        "$12",
        "£3.50",
        "USD 1,234.50",
        "NPR 1,234.50",
        "BAM 1,25",
        "BZD 15",
        "15 XOF",
        "JMD 2.50",
        "12 EUR",
        "GBP -3.50",
        "50%",
        "2024-03-08",
        "12:30",
        "1,234",
        "1/2",
        "1e-6",
        "2 × 10⁴",
        "٠٣٫١٤",
        "1e-",
        "1e3.4",
        "2×10^",
        "2×10^+",
    ],
)
def test_unsupported_numeric_expressions_are_restored_exactly(expression: str) -> None:
    """Shield unsupported numeric syntax from text cleanup, then restore it."""
    protected, originals = BaseNumberNormalizer.protect_unsupported_numbers(
        f"before {expression} after"
    )

    assert expression not in protected
    assert len(originals) == 1
    assert BaseNumberNormalizer.restore_protected_numbers(protected, originals) == (
        f"before {expression} after"
    )


@pytest.mark.parametrize("integer", ["0", "42", "١٢٣"])
def test_plain_integer_is_not_protected(integer: str) -> None:
    """Supported cardinal integers remain available to reverse normalizers."""
    text = f"before {integer} after"

    protected, originals = BaseNumberNormalizer.protect_unsupported_numbers(text)

    assert protected == text
    assert originals == []


@pytest.mark.parametrize(
    "normalizer_class",
    _NON_ENGLISH_TEXT_NORMALIZERS,
    ids=lambda normalizer: normalizer.__name__,
)
def test_non_english_text_normalizers_preserve_unsupported_numeric_syntax(
    normalizer_class: type,
) -> None:
    """Dates, times, and fractions stay intact across reverse-number pipelines."""
    normalize = normalizer_class()
    for expression in ("2024-03-08", "12:30", "1/2"):
        assert normalize(expression) == expression, (
            normalizer_class.__name__,
            expression,
        )


@pytest.mark.parametrize(
    "normalizer_class",
    _NON_ENGLISH_TEXT_NORMALIZERS,
    ids=lambda normalizer: normalizer.__name__,
)
def test_non_english_text_normalizers_preserve_malformed_scientific_notation(
    normalizer_class: type,
) -> None:
    """Malformed exponents must survive punctuation cleanup as whole tokens."""
    normalize = normalizer_class()
    for expression in ("1e-", "1e3.4", "2×10^", "2×10^+"):
        assert normalize(expression) == expression, (
            normalizer_class.__name__,
            expression,
        )
