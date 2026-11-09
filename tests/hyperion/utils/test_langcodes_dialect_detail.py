import pytest

from hyperion.utils.langcodes import (
    alpha3_to_dialect,
    alpha3_to_dialect_detail,
    dialect_to_alpha3,
)


def test_existing_dialect_conversions_remain_compatible():
    assert dialect_to_alpha3("English", "United Kingdom") == "eng-gbr"
    assert alpha3_to_dialect("eng-gbr") == ("english", "united kingdom")


def test_detailed_dialect_round_trip():
    code = dialect_to_alpha3("English", "United States", "New York")
    assert code == "eng-usa-new-york"
    assert alpha3_to_dialect_detail(code) == ("english", "united states", "new york")


def test_kosovo_user_assigned_region_code_round_trip():
    code = dialect_to_alpha3("Albanian", "Kosovo", "Prishtina")
    assert code == "sqi-xkx-prishtina"
    assert alpha3_to_dialect("sqi-xkx") == ("albanian", "kosovo")
    assert alpha3_to_dialect_detail(code) == (
        "albanian",
        "kosovo",
        "prishtina",
    )


def test_unknown_dialect_detail_raises_value_error():
    with pytest.raises(ValueError, match="not in the shared mapping"):
        dialect_to_alpha3("English", "United States", "Unknown Area")
