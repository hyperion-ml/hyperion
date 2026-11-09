"""Marathi decimal, sign, percent, and INR expression regressions."""

from hyperion.text_norm.marathi_number_normalizer import (
    MarathiDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.marathi_text_normalizer import MarathiTextNormalizer


def test_marathi_decimal_readings_follow_maharashtra_board_textbook():
    normalize = MarathiDigitsToWordsNumberNormalizer()
    assert normalize("8.5") == "आठ दशांशचिन्ह पाच"
    assert normalize("7.05") == "सात दशांशचिन्ह शून्य पाच"
    assert normalize("0.82") == "शून्य दशांशचिन्ह आठ दोन"
    assert normalize("25.06") == "पंचवीस दशांशचिन्ह शून्य सहा"


def test_marathi_cardinals_extend_through_billion_and_kharv_scales():
    normalize = MarathiDigitsToWordsNumberNormalizer()
    assert normalize("1000000000") == "एक अब्ज"
    assert normalize("1210193422") == (
        "एक अब्ज एकवीस कोटी एक लाख त्र्याण्णव हजार चारशे बावीस"
    )
    assert normalize("100000000000") == "एक खर्व"
    assert normalize("999999999999") == (
        "नऊ खर्व नव्याण्णव अब्ज नव्याण्णव कोटी नव्याण्णव लाख "
        "नव्याण्णव हजार नऊशे नव्याण्णव"
    )


def test_marathi_negative_numbers_and_percentages():
    normalize = MarathiDigitsToWordsNumberNormalizer()
    assert normalize("-2") == "ऋण दोन"
    assert normalize("−7.20") == "ऋण सात दशांशचिन्ह दोन शून्य"
    assert normalize("50%") == "पन्नास टक्के"
    assert normalize("−2.5%") == "ऋण दोन दशांशचिन्ह पाच टक्के"
    assert normalize("+7") == "धन सात"
    assert normalize("+7.20") == "धन सात दशांशचिन्ह दोन शून्य"
    assert normalize("+50%") == "धन पन्नास टक्के"
    assert normalize("2+3") == "2+3"


def test_marathi_explicit_inr_amounts_and_indian_grouping():
    normalize = MarathiDigitsToWordsNumberNormalizer()
    assert normalize("₹1.50") == "एक रुपया पन्नास पैसे"
    assert normalize("INR 0.05") == "पाच पैसे"
    assert normalize("₹1,23,456.78") == (
        "एक लाख तेवीस हजार चारशे छप्पन्न रुपये अठ्ठ्याहत्तर पैसे"
    )
    assert normalize("−INR 1.01") == "ऋण एक रुपया एक पैसा"
    assert normalize("+INR 1.01") == "धन एक रुपया एक पैसा"
    assert normalize("INR 1.234") == "INR 1.234"
    assert normalize("$1.50") == "$1.50"


def test_marathi_scientific_notation_uses_sourced_math_terms():
    normalize = MarathiDigitsToWordsNumberNormalizer()
    assert normalize("2.5×10^-1") == ("दोन दशांशचिन्ह पाच गुणिले दहाचा घात ऋण एक")
    assert normalize("7.925e-4") == (
        "सात दशांशचिन्ह नऊ दोन पाच गुणिले दहाचा घात ऋण चार"
    )
    assert normalize("−1.20E+3") == (
        "ऋण एक दशांशचिन्ह दोन शून्य गुणिले दहाचा घात धन तीन"
    )
    assert normalize("१.२५e-४") == ("एक दशांशचिन्ह दोन पाच गुणिले दहाचा घात ऋण चार")
    assert MarathiTextNormalizer()("७.९२५e-४") == (
        "सात दशांशचिन्ह नऊ दोन पाच गुणिले दहाचा घात ऋण चार"
    )
    for unsupported in ("0e3", "12e3", "1e", "1e3%", "₹1e3"):
        assert normalize(unsupported) == unsupported


def test_marathi_text_pipeline_normalizes_supported_expressions_only():
    normalize = MarathiTextNormalizer()
    assert normalize("किंमत ₹1.50 आणि वाढ 7.05% आहे.") == (
        "किंमत एक रुपया पन्नास पैसे आणि वाढ सात दशांशचिन्ह शून्य पाच टक्के आहे"
    )
    assert normalize("दिनांक 2024-01-02, वेळ 12:30") == ("दिनांक 2024-01-02 वेळ 12:30")
