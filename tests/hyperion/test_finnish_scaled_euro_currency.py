"""Source-based tests for Finnish scaled euro amounts.

Independent usage examples:
* Government of Finland: 1,5 miljoonaa euroa
  https://valtioneuvosto.fi/-/1410869/rajaturvallisuuteen-sisaiseen-turvallisuuteen-ja-muuttoliikkeen-hallintaan-haettavissa-noin-74-miljoonaa-eu-rahoitusta
* City of Seinäjoki: 1,5 miljardia euroa
  https://www.seinajoki.fi/pure-dc-kaynnistaa-seinajoella-reilusti-yli-miljardin-euron-tekoalydatakeskushankkeen/
* Kielikello's Finnish decimal-comma guidance:
  https://kielikello.fi/desimaali-ja-murtoluvut/
"""

import pytest

from hyperion.text_norm.finnish_number_normalizer import (
    FinnishDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.finnish_text_normalizer import FinnishTextNormalizer


@pytest.fixture
def normalizer() -> FinnishDigitsToWordsNumberNormalizer:
    return FinnishDigitsToWordsNumberNormalizer()


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("1,5 miljoonaa euroa", "yksi pilkku viisi miljoonaa euroa"),
        ("1,5 miljardia euroa", "yksi pilkku viisi miljardia euroa"),
        ("1 miljoona euroa", "yksi miljoona euroa"),
        ("2 miljoonaa EUR", "kaksi miljoonaa euroa"),
        ("2 miljoonaa €", "kaksi miljoonaa euroa"),
        (
            "−1,5 miljoonaa euroa",
            "miinus yksi pilkku viisi miljoonaa euroa",
        ),
        ("1,0 miljoonaa euroa", "yksi pilkku nolla miljoonaa euroa"),
        ("1 miljoonaa euroa", "1 miljoonaa euroa"),
        ("2 miljoona euroa", "2 miljoona euroa"),
        ("01 miljoona euroa", "01 miljoona euroa"),
        ("1,5 miljoona euroa", "1,5 miljoona euroa"),
    ],
)
def test_scaled_euro_amounts(normalizer, source, expected):
    assert normalizer(source) == expected


def test_scaled_euro_text_pipeline_and_idempotence():
    normalize = FinnishTextNormalizer()
    assert normalize("Rahoitus on 1,5 miljoonaa euroa.") == (
        "rahoitus on yksi pilkku viisi miljoonaa euroa"
    )
    assert normalize("yksi pilkku viisi miljoonaa euroa") == (
        "yksi pilkku viisi miljoonaa euroa"
    )
