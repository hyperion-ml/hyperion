"""Tests for Eastern Armenian scientific-notation readings."""

from hyperion.text_norm.armenian_number_normalizer import (
    ArmenianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.armenian_text_normalizer import ArmenianTextNormalizer


def test_armenian_scientific_notation_reads_signed_powers_of_ten() -> None:
    normalize = ArmenianDigitsToWordsNumberNormalizer()
    assert normalize("1e3") == "մեկ անգամ տասը բարձրացրած երեք աստիճան"
    assert normalize("-1,66E-24") == (
        "մինուս մեկ ամբողջ վաթսունվեց հարյուրերորդական "
        "անգամ տասը բարձրացրած մինուս քսանչորս աստիճան"
    )
    assert normalize("2 x 10^+4") == ("երկու անգամ տասը բարձրացրած պլյուս չորս աստիճան")


def test_armenian_preserves_malformed_and_currency_scientific_expressions() -> None:
    normalize = ArmenianDigitsToWordsNumberNormalizer()
    assert normalize("AMD 1e3") == "AMD 1e3"
    assert normalize("1e3 AMD") == "1e3 AMD"
    assert normalize("1e") == "1e"
    assert normalize("1e1000000000000") == "1e1000000000000"


def test_armenian_text_normalizer_expands_scientific_notation() -> None:
    normalize = ArmenianTextNormalizer()
    assert normalize("Արդյունքը՝ 1,66×10^-24։") == (
        "արդյունքը մեկ ամբողջ վաթսունվեց հարյուրերորդական "
        "անգամ տասը բարձրացրած մինուս քսանչորս աստիճան"
    )
