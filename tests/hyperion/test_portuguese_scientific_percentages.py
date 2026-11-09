"""Scientific percentage readings in both Portuguese varieties."""

from hyperion.text_norm.portuguese_number_normalizer import (
    PortugueseDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.portuguese_text_normalizer import PortugueseTextNormalizer


def test_portuguese_scientific_percentages_in_both_dialects():
    examples = {
        "5e2%": "cinco vezes dez elevado a dois por cento",
        "−1,5e2%": "menos um vírgula cinco vezes dez elevado a dois por cento",
        "5×10^-2%": "cinco vezes dez elevado a menos dois por cento",
        "+3e+2%": "mais três vezes dez elevado a mais dois por cento",
    }
    for dialect in ("pt-PT", "pt-BR"):
        normalize = PortugueseDigitsToWordsNumberNormalizer(dialect=dialect)
        text_normalize = PortugueseTextNormalizer(dialect=dialect)
        for source, expected in examples.items():
            assert normalize(source) == expected, (dialect, source)
            assert text_normalize(source) == expected, (dialect, source)


def test_portuguese_scientific_percentages_preserve_unsupported_forms():
    normalize = PortugueseDigitsToWordsNumberNormalizer()
    text_normalize = PortugueseTextNormalizer()
    for source in (
        "EUR 5e2%",
        "BRL 5e2%",
        "5e1000000000000%",
        "5e%",
    ):
        assert normalize(source) == source, source
        assert text_normalize(source) == source.lower(), source
