"""Tests for independently attested Maltese large cardinal forms."""

from hyperion.text_norm.maltese_number_normalizer import (
    MalteseDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.maltese_text_normalizer import MalteseTextNormalizer


def test_maltese_nine_billion_cardinal_and_signed_form():
    normalize = MalteseDigitsToWordsNumberNormalizer()

    assert normalize("9000000000") == "disa’ biljuni"
    assert normalize("-9000000000") == "nieqes disa’ biljuni"
    assert normalize("+9000000000") == "plus disa’ biljuni"


def test_maltese_source_attested_million_cardinals_are_finite():
    normalize = MalteseDigitsToWordsNumberNormalizer()
    text_normalize = MalteseTextNormalizer()

    assert normalize("2000000") == "żewġ miljuni"
    assert normalize("5500000") == "ħames miljuni u ħames mitt elf"
    assert normalize("-5500000") == "nieqes ħames miljuni u ħames mitt elf"
    assert normalize("5600000") == "5600000"
    assert text_normalize("2000000") == "żewġ miljuni"


def test_maltese_nine_billion_text_pipeline_and_unattested_ten_billion():
    normalize = MalteseTextNormalizer()

    # The text normalizer removes Unicode punctuation, including the Maltese
    # apostrophe, after number expansion.
    assert normalize("9000000000") == "disa biljuni"
    assert normalize("10000000000") == "10000000000"


def test_maltese_mixed_billion_cardinal_from_2021_appropriation_act():
    normalize = MalteseDigitsToWordsNumberNormalizer()
    assert normalize("1083657987") == (
        "biljun tlieta u tmenin miljun sitt mija u sebgħa u ħamsin elf "
        "disa’ mija u sebgħa u tmenin"
    )
    assert normalize("1083657988") == "1083657988"


def test_maltese_expands_only_sourced_scaled_euro_amounts():
    normalize = MalteseDigitsToWordsNumberNormalizer()
    examples = {
        "EUR 1,000,000": "miljun ewro",
        "EUR 1,500,000": "miljun u nofs ewro",
        "€2 000 000": "żewġ miljun ewro",
        "€5,000,000": "ħames miljun ewro",
        "EUR 7,000,000": "seba’ miljun ewro",
        "€11,000,000": "ħdax-il miljun ewro",
        "EUR 12,000,000": "tnax-il miljun ewro",
        "€13,000,000": "tlettax-il miljun ewro",
        "EUR 20,000,000": "għoxrin miljun ewro",
        "€30,000,000": "tletin miljun ewro",
        "EUR 32,000,000": "tnejn u tletin miljun ewro",
        "-EUR 30,000,000": "nieqes tletin miljun ewro",
        "EUR 6,000,000": "EUR 6,000,000",
        "EUR 1,999,999.99": (
            "miljun disa’ mija u disgħa u disgħin elf disa’ mija u disgħa u "
            "disgħin ewro u disgħa u disgħin ċenteżmu"
        ),
        "EUR 30,000,000.50": "EUR 30,000,000.50",
    }

    for source, expected in examples.items():
        assert normalize(source) == expected, source
