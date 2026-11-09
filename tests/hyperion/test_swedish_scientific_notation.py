"""Source-validated Swedish readings for scientific notation."""

from hyperion.text_norm.swedish_number_normalizer import (
    SwedishDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.swedish_text_normalizer import SwedishTextNormalizer


def test_swedish_scientific_notation_matches_uppsala_university_reading():
    normalize = SwedishDigitsToWordsNumberNormalizer()

    # Uppsala University's astronomy answer explicitly reads
    # 1.5 × 10^-27 as "ett komma fem gånger tio upphöjt till minus tjugosju".
    assert normalize("1,5×10^-27") == (
        "ett komma fem gånger tio upphöjt till minus tjugosju"
    )
    assert SwedishTextNormalizer()("Värdet är 1,5×10^-27.") == (
        "värdet är ett komma fem gånger tio upphöjt till minus tjugosju"
    )


def test_swedish_scientific_notation_preserves_supported_exponent_semantics():
    normalize = SwedishDigitsToWordsNumberNormalizer()

    # Tarkett's Swedish EPD guide gives -5,85E-01 and 9,08E-03, reading the
    # exponent literally as a power rather than evaluating it.
    assert normalize("-5,85E-01") == (
        "minus fem komma åttiofem gånger tio upphöjt till minus ett"
    )
    assert normalize("9,08E-03") == (
        "nio komma noll åtta gånger tio upphöjt till minus tre"
    )


def test_swedish_scientific_notation_preserves_ambiguous_and_malformed_forms():
    normalize = SwedishDigitsToWordsNumberNormalizer()

    for source in (
        "1.5e2",  # Period decimals conflict with Swedish decimal-comma notation.
        "1e+",  # Incomplete exponent.
        "1e1000000000000",  # Outside the cardinal renderer's supported bound.
        "2024-01-02",  # Date-like numeric expression.
    ):
        assert normalize(source) == source
