"""Independently sourced Shona billion-scale cardinal phrases."""

from hyperion.text_norm.shona_number_normalizer import (
    ShonaDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.shona_text_normalizer import ShonaTextNormalizer


def test_shona_digits_to_words_renders_sourced_billion_cardinals() -> None:
    normalize = ShonaDigitsToWordsNumberNormalizer()
    examples = {
        # VOA Shona uses ``bhiriyoni rimwe nechidimbu`` for $1.5 billion.
        "1000000000": "bhiriyoni rimwe",
        # VOA Shona independently uses ``mabhiriyoni maviri``, ``mabhiriyoni
        # mashanu``, and ``mabhiriyoni mazana mana nemakumi maviri``.
        "2000000000": "mabhiriyoni maviri",
        "5000000000": "mabhiriyoni mashanu",
        "420000000000": "mabhiriyoni mazana mana nemakumi maviri",
        # Shona public information independently attests 3 and 6 billion.
        "3000000000": "mabhiriyoni matatu",
        "6000000000": "mabhiriyoni matanhatu",
        # Shona educational material gives ``mabhiriyoni makumi
        # matanhatu nemaviri`` for 62 billion.
        "62000000000": "mabhiriyoni makumi matanhatu nemaviri",
    }
    for digits, words in examples.items():
        assert normalize(digits) == words


def test_shona_exact_billion_multiples_compose_through_999_billion() -> None:
    normalize = ShonaDigitsToWordsNumberNormalizer()
    examples = {
        # Shona budget material independently uses ``mabhiriyoni ZWL$77``.
        "77000000000": "mabhiriyoni makumi manomwe nenomwe",
        # VOA reports ``mabhiriyoni mazana mashanu nemakumi masere``.
        "580000000000": "mabhiriyoni mazana mashanu nemakumi masere",
        # Boundary composition uses the documented Shona coefficient words
        # and the plural billion scale; it is a deterministic extension.
        "999000000000": (
            "mabhiriyoni mazana mapfumbamwe nemakumi mapfumbamwe nepfumbamwe"
        ),
    }
    for digits, words in examples.items():
        assert normalize(digits) == words


def test_shona_billion_cardinals_work_with_signs_and_currency_codes() -> None:
    normalize = ShonaDigitsToWordsNumberNormalizer()
    assert normalize("−3000000000") == "mainasi mabhiriyoni matatu"
    assert normalize("ZWG 2000000000") == "mabhiriyoni maviri ZiG"
    assert ShonaTextNormalizer()("Mutengo: ZWG 3000000000.") == (
        "mutengo mabhiriyoni matatu ZiG"
    )


def test_shona_preserves_unvalidated_billion_compositions() -> None:
    normalize = ShonaDigitsToWordsNumberNormalizer()
    for expression in (
        "62000000001",
        "420000000001",
        "1000000000000",
        "ZWG 8000000000",
    ):
        assert normalize(expression) == expression

    # Expanding the standalone cardinal range must not broaden coded-currency
    # conversion beyond the separately validated currency range.
    assert normalize("ZWG 8000000000") == "ZWG 8000000000"


def test_shona_expands_only_independently_attested_additional_percentages() -> None:
    normalize = ShonaDigitsToWordsNumberNormalizer()
    assert normalize("38%") == "zvikamu makumi matatu nezvisere kubva muzana"
    assert normalize("84%") == "zvikamu makumi masere nezvina"
    assert normalize("−38%") == "mainasi zvikamu makumi matatu nezvisere kubva muzana"
    assert normalize("39%") == "39%"
    assert normalize("85%") == "85%"

    assert ShonaTextNormalizer()("Huwandu hwaiva 38%.") == (
        "huwandu hwaiva zvikamu makumi matatu nezvisere kubva muzana"
    )
