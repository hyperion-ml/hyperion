import inspect

import pytest

from hyperion.text_norm.burmese_number_normalizer import (
    BurmeseWordToDigitsNumberNormalizer,
)
from hyperion.text_norm.chinese_number_normalizer import (
    ChineseWordToDigitsNumberNormalizer,
)
from hyperion.text_norm.danish_number_normalizer import (
    DanishDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.french_number_normalizer import (
    FrenchDigitsToWordsNumberNormalizer,
    FrenchWordToDigitsNumberNormalizer,
)
from hyperion.text_norm.german_number_normalizer import (
    GermanDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.italian_number_normalizer import (
    ItalianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.japanese_number_normalizer import (
    JapaneseDigitsToWordsNumberNormalizer,
    JapaneseWordToDigitsNumberNormalizer,
)
from hyperion.text_norm.korean_number_normalizer import (
    KoreanWordToDigitsNumberNormalizer,
)
from hyperion.text_norm.lao_number_normalizer import (
    LaoWordToDigitsNumberNormalizer,
)
from hyperion.text_norm.normalization_diagnostics import collect_diagnostics
from hyperion.text_norm.norwegian_number_normalizer import (
    NorwegianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.portuguese_number_normalizer import (
    PortugueseDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.spanish_number_normalizer import (
    SpanishDigitsToWordsNumberNormalizer,
    SpanishWordToDigitsNumberNormalizer,
)
from hyperion.text_norm.swedish_number_normalizer import (
    SwedishDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.thai_number_normalizer import (
    ThaiWordToDigitsNumberNormalizer,
)
from hyperion.text_norm.tibetan_number_normalizer import (
    TibetanWordToDigitsNumberNormalizer,
)


def test_digits_to_words_common_policies_accept_defaults_without_changing_output():
    text = "12"
    baseline = FrenchDigitsToWordsNumberNormalizer()(text)
    configured = FrenchDigitsToWordsNumberNormalizer(
        measurement_mode="preserve",
        range_mode="preserve",
        date_order=None,
        time_mode="preserve",
        fraction_mode="preserve",
        year_mode="preserve",
        digit_sequence_mode="cardinal",
        lowercase_generated_units=False,
    )(text)

    assert configured == baseline


def test_digits_to_words_rejects_invalid_policy_values():
    with pytest.raises(ValueError, match="range_mode"):
        FrenchDigitsToWordsNumberNormalizer(range_mode="english_to")


def test_unimplemented_lowercase_generated_units_mode_is_not_silently_ignored():
    normalizer = JapaneseDigitsToWordsNumberNormalizer(lowercase_generated_units=True)

    with pytest.raises(NotImplementedError, match="lowercase_generated_units"):
        normalizer("1")


def test_common_policies_are_visible_in_constructor_signatures():
    reverse_parameters = inspect.signature(
        FrenchDigitsToWordsNumberNormalizer
    ).parameters
    forward_parameters = inspect.signature(
        FrenchWordToDigitsNumberNormalizer
    ).parameters

    assert reverse_parameters["measurement_mode"].default == "preserve"
    assert reverse_parameters["range_mode"].default == "preserve"
    assert forward_parameters["currency_ambiguity_policy"].default == "legacy"


def test_word_to_digits_canonicalization_uses_language_parser_and_paired_renderer():
    spanish = SpanishWordToDigitsNumberNormalizer()
    french = FrenchWordToDigitsNumberNormalizer()

    assert spanish.canonicalize_number_words("ciento") == "cien"
    assert spanish.canonicalize_number_words("Los gatos") == "Los gatos"
    assert french.canonicalize_number_words("quatre vingt dix") == "quatre-vingt-dix"


def test_word_to_digits_canonicalization_preserves_configured_locale():
    from hyperion.text_norm.portuguese_number_normalizer import (
        PortugueseWordToDigitsNumberNormalizer,
    )

    brazilian = PortugueseWordToDigitsNumberNormalizer(dialect="pt-BR")
    european = PortugueseWordToDigitsNumberNormalizer(dialect="pt-PT")

    assert brazilian.canonicalize_number_words("dezasseis") == "dezesseis"
    assert european.canonicalize_number_words("dezesseis") == "dezasseis"


def test_number_word_canonicalization_diagnostics_are_call_local():
    normalizer = FrenchWordToDigitsNumberNormalizer()
    canonicalize = normalizer.canonicalize_number_words

    result = collect_diagnostics(canonicalize, "quatre vingt dix")
    assert result.text == "quatre-vingt-dix"
    assert len(result.events) == 1
    assert result.events[0].stage == "non_english_word_canonicalization"
    assert result.events[0].rule == "number_word_canonicalization"
    assert canonicalize("ordinary text") == "ordinary text"


def test_compact_script_number_canonicalization_uses_paired_renderer():
    chinese = ChineseWordToDigitsNumberNormalizer()
    japanese = JapaneseWordToDigitsNumberNormalizer()

    assert chinese.canonicalize_number_words("两百") == "二百"
    assert chinese.canonicalize_number_words("本一百本") == "本一百本"
    assert japanese.canonicalize_number_words("〇") == "零"
    assert japanese.canonicalize_number_words("第十二") == "第十二"


def test_lao_number_word_canonicalization_reuses_language_boundaries():
    normalizer = LaoWordToDigitsNumberNormalizer()

    assert normalizer.canonicalize_number_words("ຫນຶ່ງຮ້ອຍ") == "ຮ້ອຍ"
    assert normalizer.canonicalize_number_words("ໜຶ່ງຮ້ອຍ") == "ຮ້ອຍ"
    for source in ("ເດືອນສອງ", "ທີ່ສອງ", "ສອງກີບ"):
        assert normalizer.canonicalize_number_words(source) == source


def test_thai_number_word_canonicalization_uses_canonical_final_one_form():
    normalizer = ThaiWordToDigitsNumberNormalizer()

    assert normalizer.canonicalize_number_words("ร้อยเอ็ด") == "หนึ่งร้อยเอ็ด"
    assert normalizer.canonicalize_number_words("พันเอ็ด") == "หนึ่งพันเอ็ด"
    assert normalizer.canonicalize_number_words("ยี่สิบเอ็ด") == "ยี่สิบเอ็ด"
    assert normalizer.canonicalize_number_words("ที่สอง") == "ที่สอง"


def test_burmese_number_word_canonicalization_reuses_ambiguity_boundaries():
    normalizer = BurmeseWordToDigitsNumberNormalizer()

    assert normalizer.canonicalize_number_words("တစ်ဆယ်တစ်") == "ဆယ့်တစ်"
    assert normalizer.canonicalize_number_words("တစ်ရာ့တစ်") == "ရာ့တစ်"
    for source in ("နှစ်", "နှစ်ယောက်မြောက်", "သုံးကျပ်"):
        assert normalizer.canonicalize_number_words(source) == source


def test_korean_number_word_canonicalization_uses_sino_output_and_preserves_context():
    normalizer = KoreanWordToDigitsNumberNormalizer()

    assert normalizer.canonicalize_number_words("스물하나") == "이십일"
    assert normalizer.canonicalize_number_words("한 개") == "일 개"
    assert normalizer.canonicalize_number_words("두 개") == "이 개"
    for source in ("이 년", "2024년 2월 29일", "오후 세 시", "제삼"):
        assert normalizer.canonicalize_number_words(source) == source


def test_tibetan_number_word_canonicalization_uses_only_paired_table_coverage():
    normalizer = TibetanWordToDigitsNumberNormalizer()

    assert normalizer.canonicalize_number_words("བཅོ་བརྒྱད") == "བཅུ་བརྒྱད"
    assert normalizer.canonicalize_number_words("བཅུ་བརྒྱད") == "བཅུ་བརྒྱད"
    assert normalizer.canonicalize_number_words("ཉེར་གཅིག") == "ཉེར་གཅིག"
    assert normalizer.canonicalize_number_words("ལན་གཉིས") == "ལན་གཉིས"


def test_french_range_policy_is_implemented():
    normalizer = FrenchDigitsToWordsNumberNormalizer(range_mode="to")

    assert normalizer("3–5") == "de trois à cinq"


@pytest.mark.parametrize(
    "date_order,date_text,spoken",
    [
        (
            "DMY",
            "29.02.2024",
            "der neunundzwanzigste Februar zweitausendvierundzwanzig",
        ),
        (
            "MDY",
            "02/29/2024",
            "der neunundzwanzigste Februar zweitausendvierundzwanzig",
        ),
        (
            "YMD",
            "2024-02-29",
            "der neunundzwanzigste Februar zweitausendvierundzwanzig",
        ),
    ],
)
def test_german_configured_dates_use_ordinal_day_and_validate_calendar(
    date_order, date_text, spoken
):
    normalizer = GermanDigitsToWordsNumberNormalizer(date_order=date_order)

    assert normalizer(date_text) == spoken
    assert normalizer(f"{date_text}.") == f"{spoken}."
    assert normalizer("31.04.2024") == "31.04.2024"
    assert normalizer("29.02.2023") == "29.02.2023"
    assert normalizer("29.02.0999") == "29.02.0999"
    assert normalizer(f"{date_text}-extra") == f"{date_text}-extra"


def test_german_dates_remain_unchanged_without_input_order():
    assert GermanDigitsToWordsNumberNormalizer()("29.02.2024") == "29.02.2024"


@pytest.mark.parametrize(
    "time_text,spoken",
    [
        ("14:30", "vierzehn Uhr dreißig"),
        ("3.05", "drei Uhr fünf"),
        ("01:00", "ein Uhr"),
        ("23:45", "dreiundzwanzig Uhr fünfundvierzig"),
        ("12:30 Uhr", "zwölf Uhr dreißig"),
    ],
)
def test_german_24_hour_time_reading(time_text, spoken):
    normalizer = GermanDigitsToWordsNumberNormalizer(time_mode="24_hour")

    assert normalizer(time_text) == spoken
    assert normalizer(f"{time_text}.") == f"{spoken}."


@pytest.mark.parametrize(
    "time_text,spoken",
    [
        ("3:00", "drei Uhr"),
        ("3:05", "fünf nach drei"),
        ("3:15", "Viertel nach drei"),
        ("3:20", "zehn vor halb vier"),
        ("3:30", "halb vier"),
        ("3:35", "fünf nach halb vier"),
        ("3:45", "Viertel vor vier"),
        ("3:50", "zehn vor vier"),
        ("13:30", "halb zwei"),
    ],
)
def test_german_12_hour_time_reading(time_text, spoken):
    assert GermanDigitsToWordsNumberNormalizer(time_mode="12_hour")(time_text) == spoken


def test_german_time_reading_preserves_unsupported_or_ambiguous_expressions():
    values = (
        "12:30:45",
        "12:30 UTC",
        "12:30Z",
        "12:30 Europe/Berlin",
        "12:30 pm",
        "12:30 nachmittags",
        "24:00",
        "25:61",
        "12:3",
        "123:30",
        "12:345",
        "2024-02-29 12:30 UTC",
        "12:30–13:30",
    )
    normalizer = GermanDigitsToWordsNumberNormalizer(time_mode="24_hour")

    for value in values:
        assert normalizer(value) == value

    assert GermanDigitsToWordsNumberNormalizer()("12:30") == "12:30"


@pytest.mark.parametrize(
    "fraction_text,spoken",
    [
        ("1/1", "ein Ganzes"),
        ("3/1", "drei Ganze"),
        ("1/2", "ein Halb"),
        ("2/2", "zwei Halbe"),
        ("1/3", "ein Drittel"),
        ("2/3", "zwei Drittel"),
        ("3/4", "drei Viertel"),
        ("4/5", "vier Fünftel"),
        ("5/8", "fünf Achtel"),
        ("7/10", "sieben Zehntel"),
        ("15/16", "fünfzehn Sechzehntel"),
        ("−1/4", "minus ein Viertel"),
        ("+1⁄2", "plus ein Halb"),
    ],
)
def test_german_common_fraction_reading(fraction_text, spoken):
    normalizer = GermanDigitsToWordsNumberNormalizer(fraction_mode="common")

    assert normalizer(fraction_text) == spoken
    assert normalizer(f"{fraction_text}.") == f"{spoken}."


def test_german_fraction_mode_preserves_unsupported_expressions_atomically():
    normalizer = GermanDigitsToWordsNumberNormalizer(fraction_mode="common")

    for value in (
        "1 1/2",
        "1/0",
        "1/6",
        "1/2kg",
        "1/2/3",
        "1/2–3/4",
        "2024-02-29-extra",
    ):
        assert normalizer(value) == value
    assert GermanDigitsToWordsNumberNormalizer()("1/2") == "1/2"


def test_german_fraction_diagnostics_match_output_and_remain_call_local():
    normalizer = GermanDigitsToWordsNumberNormalizer(fraction_mode="common")

    ordinary = normalizer("2/3")
    result = collect_diagnostics(normalizer, "2/3")

    assert result.text == ordinary == "zwei Drittel"
    assert [(event.rule, event.original) for event in result.events] == [
        ("common_fraction", "2/3")
    ]
    assert normalizer("ordinary text") == "ordinary text"


@pytest.mark.parametrize(
    "source,expected",
    [
        ("im Jahr 1984", "im Jahr neunzehnhundertvierundachtzig"),
        ("Im Jahre 1997", "Im Jahre neunzehnhundertsiebenundneunzig"),
        ("Jahr 2000", "Jahr zweitausend"),
        ("im Jahr 2011", "im Jahr zweitausendelf"),
        ("Jahr 2024.", "Jahr zweitausendvierundzwanzig."),
        ("1997", "eintausendneunhundertsiebenundneunzig"),
        ("im Jahr 0999", "im Jahr 0999"),
        ("im Jahr 2100", "im Jahr 2100"),
        ("Jahr 1984-extra", "Jahr 1984-extra"),
    ],
)
def test_german_contextual_year_reading_and_bounds(source, expected):
    normalizer = GermanDigitsToWordsNumberNormalizer(year_mode="contextual")

    assert normalizer(source) == expected


def test_german_contextual_year_diagnostics_match_output():
    normalizer = GermanDigitsToWordsNumberNormalizer(year_mode="contextual")

    ordinary = normalizer("im Jahr 1984")
    result = collect_diagnostics(normalizer, "im Jahr 1984")

    assert result.text == ordinary == "im Jahr neunzehnhundertvierundachtzig"
    assert [(event.rule, event.original) for event in result.events] == [
        ("contextual_year", "im Jahr 1984")
    ]


@pytest.mark.parametrize(
    "quantity,spoken",
    [
        ("1mg", "ein Milligramm"),
        ("2 mg", "zwei Milligramm"),
        ("1kg", "ein Kilogramm"),
        ("2kg", "zwei Kilogramm"),
        ("1m", "ein Meter"),
        ("3m", "drei Meter"),
        ("1km", "ein Kilometer"),
        ("2km", "zwei Kilometer"),
        ("1°C", "ein Grad Celsius"),
        ("−5°C", "minus fünf Grad Celsius"),
        ("32°F", "zweiunddreißig Grad Fahrenheit"),
        ("1,5kg", "eins komma fünf Kilogramm"),
        ("1.200kg", "eintausendzweihundert Kilogramm"),
        ("1.200,5kg", "eintausendzweihundert komma fünf Kilogramm"),
    ],
)
def test_german_measurement_mode_verbalizes_supported_quantities(quantity, spoken):
    normalizer = GermanDigitsToWordsNumberNormalizer(measurement_mode="verbalize")

    assert normalizer(quantity) == spoken
    assert normalizer(f"{quantity}.") == f"{spoken}."


def test_german_measurements_preserve_disabled_and_unsupported_quantities():
    unsupported = (
        "01kg",
        "1.20kg",
        "1,2,3kg",
        "1.200 500kg",
        "1KG",
        "1Km",
        "3kg2",
        "3kg-extra",
        "3e4kg",
        "3 × 10^4 kg",
        "3–5kg",
        "3–5 kg",
    )

    assert GermanDigitsToWordsNumberNormalizer()("3kg") == "3kg"
    normalizer = GermanDigitsToWordsNumberNormalizer(measurement_mode="verbalize")
    for value in unsupported:
        assert normalizer(value) == value
    assert normalizer("3–5kg") == "3–5kg"
    assert (
        GermanDigitsToWordsNumberNormalizer(
            measurement_mode="verbalize", lowercase_generated_units=True
        )("2km")
        == "zwei kilometer"
    )


def test_german_measurement_diagnostics_match_output():
    normalizer = GermanDigitsToWordsNumberNormalizer(measurement_mode="verbalize")

    ordinary = normalizer("2kg")
    result = collect_diagnostics(normalizer, "2kg")

    assert result.text == ordinary == "zwei Kilogramm"
    assert [(event.rule, event.original) for event in result.events] == [
        ("measurement_quantity", "2kg")
    ]


def test_german_range_mode_uses_von_bis_and_preserves_unsupported_expressions():
    normalizer = GermanDigitsToWordsNumberNormalizer(range_mode="to")

    assert normalizer("3–5.") == "von drei bis fünf."
    assert normalizer("−3–−5") == "von minus drei bis minus fünf"
    assert normalizer("+3-+5") == "von plus drei bis plus fünf"
    assert normalizer("-3--5") == "von minus drei bis minus fünf"
    assert normalizer("1,5–2,5") == "von eins komma fünf bis zwei komma fünf"
    assert normalizer("1.200–2.000") == "von eintausendzweihundert bis zweitausend"
    for value in ("3–5 kg", "3–5kg", "3–5-extra", "3–9999999999999"):
        assert normalizer(value) == value


def test_german_range_default_preserves_numeric_ranges():
    assert GermanDigitsToWordsNumberNormalizer()("3–5") == "3–5"


def test_german_range_diagnostics_match_output_and_are_call_local():
    normalizer = GermanDigitsToWordsNumberNormalizer(range_mode="to")

    ordinary = normalizer("3–5")
    result = collect_diagnostics(normalizer, "3–5")

    assert result.text == ordinary == "von drei bis fünf"
    assert [(event.rule, event.original) for event in result.events] == [
        ("numeric_range", "3–5")
    ]
    assert normalizer("ordinary text") == "ordinary text"


def test_danish_range_mode_uses_fra_til_and_preserves_unsupported_expressions():
    normalizer = DanishDigitsToWordsNumberNormalizer(range_mode="to")

    assert normalizer("3–5.") == "fra tre til fem."
    assert normalizer("−3–−5") == "fra minus tre til minus fem"
    assert normalizer("+3-+5") == "fra plus tre til plus fem"
    assert normalizer("1,5–2,5") == "fra et komma fem til to komma fem"
    for value in ("3–5 kg", "3–5kg", "3–5-extra", "3–9999999999999"):
        assert normalizer(value) == value


def test_danish_range_default_preserves_numeric_ranges():
    assert DanishDigitsToWordsNumberNormalizer()("3–5") == "3–5"


def test_danish_range_diagnostics_match_normalization():
    normalizer = DanishDigitsToWordsNumberNormalizer(range_mode="to")
    result = collect_diagnostics(normalizer, "3–5")

    assert result.text == "fra tre til fem"
    assert [(event.rule, event.original) for event in result.events] == [
        ("numeric_range", "3–5")
    ]


@pytest.mark.parametrize(
    "date_order,date_text",
    [
        ("DMY", "29.02.2024"),
        ("MDY", "02/29/2024"),
        ("YMD", "2024-02-29"),
    ],
)
def test_danish_dates_use_configured_order_and_danish_ordinal_forms(
    date_order, date_text
):
    normalizer = DanishDigitsToWordsNumberNormalizer(date_order=date_order)

    expected = "den niogtyvende februar to tusinde og fireogtyve"
    assert normalizer(date_text) == expected
    assert normalizer(f"{date_text}.") == f"{expected}."
    assert normalizer(f"{date_text}-extra") == f"{date_text}-extra"


def test_danish_dates_validate_calendar_year_and_time_suffixes():
    normalizer = DanishDigitsToWordsNumberNormalizer(date_order="DMY")

    for value in (
        "29.02.2023",
        "31.04.2024",
        "29.02.0999",
        "29.02.2100",
        "2024-02-29",
        "29.02.2024T12:30Z",
        "29.02.2024 12:30 UTC",
    ):
        assert normalizer(value) == value


def test_danish_date_order_none_preserves_numeric_dates():
    assert DanishDigitsToWordsNumberNormalizer()("2024-02-29") == "2024-02-29"


def test_danish_date_diagnostics_match_output_and_are_call_local():
    normalizer = DanishDigitsToWordsNumberNormalizer(date_order="DMY")
    text = "29.02.2024"
    result = collect_diagnostics(normalizer, text)

    assert result.text == normalizer(text)
    assert result.text == "den niogtyvende februar to tusinde og fireogtyve"
    assert [(event.rule, event.original) for event in result.events] == [
        ("gregorian_date", text)
    ]


def test_danish_times_use_sourced_12_hour_forms():
    normalizer = DanishDigitsToWordsNumberNormalizer(time_mode="12_hour")

    assert normalizer("6:00") == "seks"
    assert normalizer("6.01") == "et minut over seks"
    assert normalizer("6:15") == "kvart over seks"
    assert normalizer("6:26") == "fire minutter i halv syv"
    assert normalizer("6:30") == "halv syv"
    assert normalizer("6:35") == "fem minutter over halv syv"
    assert normalizer("6:45") == "kvart i syv"
    assert normalizer("6:59") == "et minut i syv"
    assert normalizer("13:30") == "halv to"
    assert normalizer("6:30.") == "halv syv."


def test_danish_times_use_sourced_24_hour_forms():
    normalizer = DanishDigitsToWordsNumberNormalizer(time_mode="24_hour")

    assert normalizer("13:00") == "tretten nul nul"
    assert normalizer("17.30") == "sytten tredive"
    assert normalizer("07:00") == "nul syv nul nul"
    assert normalizer("7:05") == "syv fem"


def test_danish_times_preserve_disabled_invalid_and_unsupported_forms_atomically():
    for normalizer in (
        DanishDigitsToWordsNumberNormalizer(),
        DanishDigitsToWordsNumberNormalizer(time_mode="12_hour"),
        DanishDigitsToWordsNumberNormalizer(time_mode="24_hour"),
    ):
        for value in (
            "12:30:45",
            "12:30 UTC",
            "12:30 PST",
            "12:30 Europe/Paris",
            "12:30Z",
            "12:30 pm",
            "12:30 om aftenen",
            "2024-02-29 12:30 UTC",
            "12:30 – 13:30",
            "25:61",
            "12:3",
            "123:30",
            "12:345",
        ):
            assert normalizer(value) == value
    assert DanishDigitsToWordsNumberNormalizer(time_mode="12_hour")("24:00") == "24:00"


def test_danish_time_diagnostics_match_output_and_do_not_split_ranges():
    normalizer = DanishDigitsToWordsNumberNormalizer(time_mode="12_hour")
    text = "Toget går 17:30."
    result = collect_diagnostics(normalizer, text)

    assert result.text == normalizer(text) == "Toget går halv seks."
    assert [(event.rule, event.original) for event in result.events] == [
        ("clock_time", "17:30")
    ]

    preserved = collect_diagnostics(normalizer, "12:30 – 13:30")
    assert preserved.text == "12:30 – 13:30"
    assert [(event.rule, event.original) for event in preserved.events] == [
        ("time_range_unsupported", "12:30 – 13:30")
    ]


@pytest.mark.parametrize(
    "date_order,date_text",
    [
        ("DMY", "29.02.2024"),
        ("MDY", "02/29/2024"),
        ("YMD", "2024-02-29"),
    ],
)
def test_swedish_dates_use_configured_order_and_ordinal_day(date_order, date_text):
    normalizer = SwedishDigitsToWordsNumberNormalizer(date_order=date_order)

    expected = "den tjugonionde februari två tusen tjugofyra"
    assert normalizer(date_text) == expected
    assert normalizer(f"{date_text}.") == f"{expected}."
    assert normalizer(f"{date_text}-extra") == f"{date_text}-extra"


def test_swedish_dates_validate_calendar_year_and_time_suffixes():
    normalizer = SwedishDigitsToWordsNumberNormalizer(date_order="DMY")

    for value in (
        "29.02.2023",
        "31.04.2024",
        "29.02.0999",
        "29.02.2100",
        "2024-02-29",
        "29.02.2024T12:30Z",
        "29.02.2024 12:30 UTC",
    ):
        assert normalizer(value) == value


def test_swedish_date_order_none_preserves_numeric_dates():
    assert SwedishDigitsToWordsNumberNormalizer()("29.02.2024") == "29.02.2024"


def test_swedish_date_diagnostics_match_output_and_are_call_local():
    normalizer = SwedishDigitsToWordsNumberNormalizer(date_order="DMY")
    text = "29.02.2024"
    result = collect_diagnostics(normalizer, text)

    assert result.text == normalizer(text)
    assert result.text == "den tjugonionde februari två tusen tjugofyra"
    assert [(event.rule, event.original) for event in result.events] == [
        ("gregorian_date", text)
    ]


def test_swedish_ranges_use_från_till_and_keep_sentence_punctuation():
    normalizer = SwedishDigitsToWordsNumberNormalizer(range_mode="to")

    assert normalizer("3–5.") == "från tre till fem."
    assert normalizer("−3–−5") == "från minus tre till minus fem"
    assert normalizer("1,5–2,5") == "från ett komma fem till två komma fem"
    assert normalizer("1 200–2 000") == "från ett tusen tvåhundra till två tusen"


def test_swedish_ranges_preserve_units_dates_and_unsupported_expressions():
    normalizer = SwedishDigitsToWordsNumberNormalizer(range_mode="to")

    for value in (
        "3–5 kg",
        "3–5kg",
        "3–5-extra",
        "3–9999999999999",
        "2024-02-29",
        "29.02.2024",
    ):
        assert normalizer(value) == value
    assert SwedishDigitsToWordsNumberNormalizer()("3–5") == "3–5"


def test_swedish_range_diagnostics_match_output_and_are_atomic():
    normalizer = SwedishDigitsToWordsNumberNormalizer(range_mode="to")
    ordinary = normalizer("3–5")
    result = collect_diagnostics(normalizer, "3–5")

    assert result.text == ordinary == "från tre till fem"
    assert [(event.rule, event.original) for event in result.events] == [
        ("numeric_range", "3–5")
    ]

    preserved = collect_diagnostics(normalizer, "3–5 kg")
    assert preserved.text == "3–5 kg"
    assert len(preserved.events) == 1


def test_swedish_common_fractions_use_sourced_forms_and_keep_sentence_punctuation():
    normalizer = SwedishDigitsToWordsNumberNormalizer(fraction_mode="common")

    expected = {
        "1/2": "en halv",
        "3/4": "tre fjärdedelar",
        "2/2": "två halva",
        "1/8": "en åttondel",
        "3/10": "tre tiondelar",
        "2/16": "två sextondelar",
        "1/1": "en hel",
        "2/1": "två hela",
        "−1⁄4": "minus en fjärdedel",
    }
    for source, target in expected.items():
        assert normalizer(source) == target
    assert normalizer("3/4.") == "tre fjärdedelar."
    assert normalizer("1/2 and 1/3") == "en halv and en tredjedel"


def test_swedish_fractions_preserve_unsupported_or_ambiguous_expressions_atomically():
    normalizer = SwedishDigitsToWordsNumberNormalizer(fraction_mode="common")

    for value in (
        "1/0",
        "1/7",
        "01/2",
        "1/02",
        "1 1/2",
        "1/2 kg",
        "1/2–3/4",
        "3/1/2",
    ):
        assert normalizer(value) == value
    assert SwedishDigitsToWordsNumberNormalizer()("3/4") == "3/4"


def test_swedish_fraction_diagnostics_are_atomic_and_match_output():
    normalizer = SwedishDigitsToWordsNumberNormalizer(fraction_mode="common")
    text = "1/2 and 1/3"
    result = collect_diagnostics(normalizer, text)

    assert result.text == normalizer(text) == "en halv and en tredjedel"
    assert [(event.rule, event.original) for event in result.events] == [
        ("simple_fraction", "1/2"),
        ("simple_fraction", "1/3"),
    ]

    mixed = collect_diagnostics(normalizer, "1 1/2")
    assert mixed.text == "1 1/2"
    assert [(event.rule, event.original) for event in mixed.events] == [
        ("mixed_fraction_unsupported", "1 1/2")
    ]


def test_swedish_times_use_sourced_12_hour_readings():
    normalizer = SwedishDigitsToWordsNumberNormalizer(time_mode="12_hour")

    assert normalizer("17:30") == "halv sex"
    assert normalizer("5.05") == "fem över fem"
    assert normalizer("5:15") == "kvart över fem"
    assert normalizer("5:25") == "fem i halv sex"
    assert normalizer("5:35") == "fem över halv sex"
    assert normalizer("5:45") == "kvart i sex"
    assert normalizer("5:59") == "en minut i sex"
    assert normalizer("12:30 pm") == "halv ett på eftermiddagen"
    assert normalizer("12:30 fm") == "halv ett på förmiddagen"
    assert normalizer("17:30.") == "halv sex."


def test_swedish_times_use_sourced_24_hour_readings():
    normalizer = SwedishDigitsToWordsNumberNormalizer(time_mode="24_hour")

    assert normalizer("17:30") == "sjutton och trettio"
    assert normalizer("14.25") == "fjorton och tjugofem"
    assert normalizer("17:00") == "sjutton noll noll"
    assert normalizer("07:00") == "noll sju noll noll"
    assert normalizer("12:30 pm") == "tolv och trettio på eftermiddagen"
    assert normalizer("12:30 am") == "noll och trettio på förmiddagen"
    assert normalizer("12:00 pm") == "tolv noll noll på eftermiddagen"


def test_swedish_times_preserve_disabled_invalid_and_unsupported_forms_atomically():
    for normalizer in (
        SwedishDigitsToWordsNumberNormalizer(),
        SwedishDigitsToWordsNumberNormalizer(time_mode="12_hour"),
        SwedishDigitsToWordsNumberNormalizer(time_mode="24_hour"),
    ):
        for value in (
            "12:30:45",
            "12:30 UTC",
            "12:30 PST",
            "12:30 Europe/Paris",
            "12:30Z",
            "2024-02-29 12:30 UTC",
            "12:30-13:30",
            "12:30 – 13:30",
            "25:61",
            "24:01",
            "12:3",
            "123:30",
            "12:345",
            "13:30 pm",
            "12:30-extra",
        ):
            assert normalizer(value) == value
    assert SwedishDigitsToWordsNumberNormalizer()("12:30") == "12:30"
    assert SwedishDigitsToWordsNumberNormalizer(time_mode="12_hour")("24:00") == "24:00"


def test_swedish_time_diagnostics_match_output_and_are_call_local():
    normalizer = SwedishDigitsToWordsNumberNormalizer(time_mode="12_hour")
    text = "Mötet är 17:30."
    result = collect_diagnostics(normalizer, text)

    assert result.text == normalizer(text) == "Mötet är halv sex."
    assert [(event.rule, event.original) for event in result.events] == [
        ("clock_time", "17:30")
    ]

    preserved = collect_diagnostics(normalizer, "12:30 UTC")
    assert preserved.text == "12:30 UTC"
    assert [(event.rule, event.original) for event in preserved.events] == [
        ("time_seconds_or_zone_unsupported", "12:30 UTC")
    ]


def test_norwegian_ranges_preserve_bokmal_and_nynorsk_output_standards():
    bokmal = NorwegianDigitsToWordsNumberNormalizer(dialect="bokmal", range_mode="to")
    nynorsk = NorwegianDigitsToWordsNumberNormalizer(dialect="nynorsk", range_mode="to")

    assert bokmal("3–5.") == "fra tre til fem."
    assert nynorsk("3–5.") == "frå tre til fem."
    assert bokmal("-3–-5") == "fra minus tre til minus fem"
    assert nynorsk("1–1") == "frå éin til éin"
    assert bokmal("1,5–2,5") == "fra én komma fem til to komma fem"
    for normalizer in (bokmal, nynorsk):
        for value in ("3–5 kg", "3–5kg", "3–5-extra", "2024-02-29"):
            assert normalizer(value) == value


def test_norwegian_range_default_preserves_numeric_ranges():
    assert NorwegianDigitsToWordsNumberNormalizer()("3–5") == "3–5"


def test_norwegian_range_diagnostics_match_normalization():
    normalizer = NorwegianDigitsToWordsNumberNormalizer(range_mode="to")
    result = collect_diagnostics(normalizer, "3–5")

    assert result.text == "fra tre til fem"
    assert [(event.rule, event.original) for event in result.events] == [
        ("numeric_range", "3–5")
    ]


@pytest.mark.parametrize(
    "date_order,date_text",
    [
        ("DMY", "29.02.2024"),
        ("MDY", "02/29/2024"),
        ("YMD", "2024-02-29"),
    ],
)
def test_norwegian_dates_use_configured_input_order_and_ordinal_day(
    date_order, date_text
):
    bokmal = NorwegianDigitsToWordsNumberNormalizer(
        dialect="bokmal", date_order=date_order
    )
    nynorsk = NorwegianDigitsToWordsNumberNormalizer(
        dialect="nynorsk", date_order=date_order
    )

    assert bokmal(date_text) == "den tjueniende februar to tusen og tjuefire"
    assert nynorsk(date_text) == "den tjueniande februar to tusen og tjuefire"
    assert bokmal(f"{date_text}.") == ("den tjueniende februar to tusen og tjuefire.")
    assert bokmal(f"{date_text}-extra") == f"{date_text}-extra"


def test_norwegian_dates_validate_year_and_calendar_and_preserve_suffixes():
    normalizer = NorwegianDigitsToWordsNumberNormalizer(date_order="DMY")

    for value in (
        "29.02.2023",
        "31.04.2024",
        "29.02.0999",
        "29.02.2100",
        "2024-02-29",
        "29.02.2024T12:30Z",
        "29.02.2024 12:30 UTC",
    ):
        assert normalizer(value) == value


def test_norwegian_date_order_none_preserves_numeric_dates_atomically():
    assert NorwegianDigitsToWordsNumberNormalizer()("2024-02-29") == "2024-02-29"


def test_norwegian_date_diagnostics_match_output_and_are_call_local():
    normalizer = NorwegianDigitsToWordsNumberNormalizer(date_order="DMY")
    text = "29.02.2024"
    result = collect_diagnostics(normalizer, text)

    assert result.text == normalizer(text)
    assert result.text == "den tjueniende februar to tusen og tjuefire"
    assert [(event.rule, event.original) for event in result.events] == [
        ("gregorian_date", text)
    ]


@pytest.mark.parametrize(
    "dialect,one",
    [("bokmal", "ett"), ("nynorsk", "eitt")],
)
def test_norwegian_times_use_dialect_specific_12_hour_readings(dialect, one):
    normalizer = NorwegianDigitsToWordsNumberNormalizer(
        dialect=dialect, time_mode="12_hour"
    )

    assert normalizer("13:00") == one
    assert normalizer("13.00") == one
    assert normalizer("13:15") == f"kvart over {one}"
    assert normalizer("13:20") == "ti på halv to"
    assert normalizer("13:30") == "halv to"
    assert normalizer("13:40") == "ti over halv to"
    assert normalizer("13:45") == "kvart på to"
    assert normalizer("18:30") == "halv sju"


def test_norwegian_times_support_24_hour_readings_and_preserve_unsupported_forms():
    normalizer = NorwegianDigitsToWordsNumberNormalizer(time_mode="24_hour")

    assert normalizer("18:30") == "atten tretti"
    assert normalizer("13:05") == "tretten null fem"
    assert normalizer("1:00") == "ett"
    for value in (
        "12:30:45",
        "12:30 UTC",
        "12:30Z",
        "12:30 pm",
        "12:30–13:30",
        "2024-02-29 12:30 UTC",
        "24:00",
        "25:61",
        "12:3",
    ):
        assert normalizer(value) == value
    assert (
        NorwegianDigitsToWordsNumberNormalizer(time_mode="12_hour")("13:17") == "13:17"
    )


def test_norwegian_time_diagnostics_match_normalization_and_preserve_whole_ranges():
    normalizer = NorwegianDigitsToWordsNumberNormalizer(time_mode="12_hour")
    converted = collect_diagnostics(normalizer, "Klokka er 17:30.")
    assert converted.text == normalizer("Klokka er 17:30.") == "Klokka er halv seks."
    assert [(event.rule, event.original) for event in converted.events] == [
        ("clock_time", "17:30")
    ]

    preserved = collect_diagnostics(normalizer, "12:30–13:30")
    assert preserved.text == "12:30–13:30"
    assert [(event.rule, event.original) for event in preserved.events] == [
        ("time_range_unsupported", "12:30–13:30")
    ]


def test_italian_range_mode_uses_da_a_and_preserves_unsupported_expressions():
    normalizer = ItalianDigitsToWordsNumberNormalizer(range_mode="to")

    assert normalizer("3–5.") == "da tre a cinque."
    assert normalizer("−3–−5") == "da meno tre a meno cinque"
    assert normalizer("+3-+5") == "da più tre a più cinque"
    assert normalizer("1,5–2,5") == "da uno virgola cinque a due virgola cinque"
    assert normalizer("1.200–2.000") == "da milleduecento a duemila"
    for value in ("3–5 kg", "3–5kg", "3–5-extra", "3–9999999999999"):
        assert normalizer(value) == value


def test_italian_range_default_preserves_numeric_ranges():
    assert ItalianDigitsToWordsNumberNormalizer()("3–5") == "3–5"


def test_italian_range_diagnostics_match_normalization():
    normalizer = ItalianDigitsToWordsNumberNormalizer(range_mode="to")
    result = collect_diagnostics(normalizer, "3–5")

    assert result.text == "da tre a cinque"
    assert [(event.rule, event.original) for event in result.events] == [
        ("numeric_range", "3–5")
    ]


def test_italian_times_use_sourced_12_hour_readings():
    normalizer = ItalianDigitsToWordsNumberNormalizer(time_mode="12_hour")

    assert normalizer("3:00") == "tre"
    assert normalizer("3:05") == "tre e cinque"
    assert normalizer("3:15") == "tre e un quarto"
    assert normalizer("3:30") == "tre e mezza"
    assert normalizer("3:45") == "quattro meno un quarto"
    assert normalizer("3:50") == "quattro meno dieci"
    assert normalizer("00:00") == "mezzanotte"
    assert normalizer("00:30") == "mezzanotte e mezza"
    assert normalizer("12:00") == "mezzogiorno"
    assert normalizer("12:30") == "mezzogiorno e mezza"
    assert normalizer("13:30") == "una e mezza"
    assert normalizer("17:30") == "cinque e mezza"
    assert normalizer("23:45") == "mezzanotte meno un quarto"


def test_italian_times_use_sourced_24_hour_readings():
    normalizer = ItalianDigitsToWordsNumberNormalizer(time_mode="24_hour")

    assert normalizer("14:30") == "quattordici e trenta"
    assert normalizer("3.05") == "tre e cinque"
    assert normalizer("00:30") == "mezzanotte e trenta"
    assert normalizer("12:00") == "mezzogiorno"
    assert normalizer("23:45") == "ventitré e quarantacinque"


def test_italian_times_preserve_invalid_or_unsupported_expressions_atomically():
    for normalizer in (
        ItalianDigitsToWordsNumberNormalizer(),
        ItalianDigitsToWordsNumberNormalizer(time_mode="12_hour"),
        ItalianDigitsToWordsNumberNormalizer(time_mode="24_hour"),
    ):
        for value in (
            "12:30:45",
            "12:30 UTC",
            "12:30 Europe/Rome",
            "12:30Z",
            "12:30 pm",
            "12:30 di sera",
            "2024-02-29 12:30 UTC",
            "12:30 – 13:30",
            "25:61",
            "12:3",
            "123:30",
            "12:345",
            "24:00",
        ):
            assert normalizer(value) == value
    assert ItalianDigitsToWordsNumberNormalizer()("12:30") == "12:30"


def test_italian_time_diagnostics_match_output_and_keep_ranges_atomic():
    normalizer = ItalianDigitsToWordsNumberNormalizer(time_mode="24_hour")
    text = "Il treno parte alle 17:30."
    result = collect_diagnostics(normalizer, text)

    assert (
        result.text == normalizer(text) == "Il treno parte alle diciassette e trenta."
    )
    assert [(event.rule, event.original) for event in result.events] == [
        ("clock_time", "17:30")
    ]

    preserved = collect_diagnostics(normalizer, "12:30 – 13:30")
    assert preserved.text == "12:30 – 13:30"
    assert [(event.rule, event.original) for event in preserved.events] == [
        ("time_range_unsupported", "12:30 – 13:30")
    ]


def test_french_digit_sequence_mode_preserves_leading_zeroes_and_boundaries():
    normalizer = FrenchDigitsToWordsNumberNormalizer(digit_sequence_mode="digits")

    assert normalizer("Code 007") == "Code zéro zéro sept"
    assert normalizer("A12B") == "A12B"
    assert normalizer("12:30") == "12:30"


def test_digit_sequence_mode_uses_native_names_and_unicode_decimal_digits():
    from hyperion.text_norm.arabic_number_normalizer import (
        ArabicDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.chinese_number_normalizer import (
        ChineseDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.hindi_number_normalizer import (
        HindiDigitsToWordsNumberNormalizer,
    )

    arabic = ArabicDigitsToWordsNumberNormalizer(digit_sequence_mode="digits")
    hindi = HindiDigitsToWordsNumberNormalizer(digit_sequence_mode="digits")
    chinese = ChineseDigitsToWordsNumberNormalizer(digit_sequence_mode="digits")

    assert arabic("٠٠٧") == "صفر صفر سبعة"
    assert hindi("००७") == "शून्य शून्य सात"
    assert chinese("００７") == "零 零 七"


def test_digit_sequence_mode_does_not_split_arabic_structured_numbers():
    from hyperion.text_norm.arabic_number_normalizer import (
        ArabicDigitsToWordsNumberNormalizer,
    )

    cardinal = ArabicDigitsToWordsNumberNormalizer()
    digit_sequence = ArabicDigitsToWordsNumberNormalizer(digit_sequence_mode="digits")

    for value in ("١٬٢٣٤", "١٫٥", "1×10^3", "١/٢", "١:٣٠"):
        assert digit_sequence(value) == cardinal(value)


def test_shared_protection_keeps_unsupported_ranges_and_measurements_atomic():
    from hyperion.text_norm.arabic_number_normalizer import (
        ArabicDigitsToWordsNumberNormalizer,
    )

    cardinal = ArabicDigitsToWordsNumberNormalizer()
    digit_sequence = ArabicDigitsToWordsNumberNormalizer(digit_sequence_mode="digits")

    for value in ("5 kg", "5kg", "3–5 kg", "3–5kg"):
        assert cardinal(value) == value
        assert digit_sequence(value) == value
    assert cardinal("5 months") == "خمسة months"


def test_digit_sequence_mode_does_not_split_supported_measurement_spans():
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishDigitsToWordsNumberNormalizer,
    )

    for measurement_mode in ("preserve", "verbalize"):
        cardinal = SpanishDigitsToWordsNumberNormalizer(
            measurement_mode=measurement_mode
        )
        digit_sequence = SpanishDigitsToWordsNumberNormalizer(
            measurement_mode=measurement_mode,
            digit_sequence_mode="digits",
        )
        for value in ("5 kg", "1,5 metros", "−2°C"):
            assert digit_sequence(value) == cardinal(value)


@pytest.mark.parametrize(
    "value",
    ["3–5", "-3–-5", "3–5kg", "3-5.", "3–5-extra", "1/2", "1 1/2"],
)
def test_french_preserves_disabled_or_unsupported_ranges_and_mixed_fractions(value):
    normalizer = FrenchDigitsToWordsNumberNormalizer()

    assert normalizer(value) == value


def test_french_range_mode_uses_french_composition_and_keeps_sentence_punctuation():
    normalizer = FrenchDigitsToWordsNumberNormalizer(range_mode="to")

    assert normalizer("Il reste 3–5.") == "Il reste de trois à cinq."
    assert normalizer("−3–−5") == "de moins trois à moins cinq"
    assert normalizer("1,5–2,5") == "de un virgule cinq à deux virgule cinq"
    assert normalizer("1 000–2 000") == "de mille à deux mille"
    assert normalizer("3–5 kg") == "3–5 kg"
    assert normalizer("3–5-extra") == "3–5-extra"
    assert normalizer("3–9999999999999") == "3–9999999999999"


def test_french_ranges_are_diagnosed_without_changing_normalized_text():
    normalizer = FrenchDigitsToWordsNumberNormalizer(range_mode="to")
    ordinary = normalizer("3–5")
    result = collect_diagnostics(normalizer, "3–5")

    assert result.text == ordinary == "de trois à cinq"
    assert len(result.events) == 1
    assert result.events[0].rule == "numeric_range"


@pytest.mark.parametrize(
    "date_order,date_text",
    [
        ("DMY", "29/02/2024"),
        ("MDY", "02/29/2024"),
        ("YMD", "2024-02-29"),
    ],
)
def test_french_numeric_dates_use_configured_order_and_french_grammar(
    date_order, date_text
):
    normalizer = FrenchDigitsToWordsNumberNormalizer(date_order=date_order)

    assert normalizer(date_text) == "le vingt-neuf février deux mille vingt-quatre"


def test_french_dates_validate_calendar_and_preserve_unsupported_forms():
    normalizer = FrenchDigitsToWordsNumberNormalizer(date_order="DMY")

    assert normalizer("01/01/2024") == "le premier janvier deux mille vingt-quatre"
    for value in (
        "31/04/2024",
        "29/02/2023",
        "01/01/0999",
        "01/01/24",
        "29/02/2024-extra",
        "2024-02-29 12:30 UTC",
        "2024-02-29T12:30Z",
    ):
        assert normalizer(value) == value


def test_french_times_use_sourced_12_hour_readings():
    normalizer = FrenchDigitsToWordsNumberNormalizer(time_mode="12_hour")

    assert normalizer("3:00") == "trois heures"
    assert normalizer("3:15") == "trois heures et quart"
    assert normalizer("3:30") == "trois heures et demie"
    assert normalizer("3:45") == "quatre heures moins le quart"
    assert normalizer("3:50") == "quatre heures moins dix"
    assert normalizer("00:00") == "minuit"
    assert normalizer("00:30") == "minuit et demi"
    assert normalizer("12:00") == "midi"
    assert normalizer("12:30") == "midi et demi"
    assert normalizer("23:45") == "minuit moins le quart"


def test_french_times_use_sourced_24_hour_readings():
    normalizer = FrenchDigitsToWordsNumberNormalizer(time_mode="24_hour")

    assert normalizer("14:30") == "quatorze heures trente"
    assert normalizer("3.05") == "trois heures cinq"
    assert normalizer("00:30") == "minuit trente"
    assert normalizer("12:00") == "midi"
    assert normalizer("23:45") == "vingt-trois heures quarante-cinq"


def test_french_times_preserve_disabled_invalid_and_unsupported_forms_atomically():
    for normalizer in (
        FrenchDigitsToWordsNumberNormalizer(),
        FrenchDigitsToWordsNumberNormalizer(time_mode="12_hour"),
        FrenchDigitsToWordsNumberNormalizer(time_mode="24_hour"),
    ):
        for value in (
            "12:30:45",
            "12:30 UTC",
            "12:30 Europe/Paris",
            "12:30Z",
            "12:30 pm",
            "12:30 du soir",
            "2024-02-29 12:30 UTC",
            "12:30 – 13:30",
            "25:61",
            "12:3",
            "123:30",
            "12:345",
            "24:00",
        ):
            assert normalizer(value) == value
    assert FrenchDigitsToWordsNumberNormalizer()("12:30") == "12:30"


def test_french_time_diagnostics_match_output_and_keep_ranges_atomic():
    normalizer = FrenchDigitsToWordsNumberNormalizer(time_mode="24_hour")
    text = "Le train part à 17:30."
    result = collect_diagnostics(normalizer, text)

    assert result.text == normalizer(text) == "Le train part à dix-sept heures trente."
    assert [(event.rule, event.original) for event in result.events] == [
        ("clock_time", "17:30")
    ]

    preserved = collect_diagnostics(normalizer, "12:30 – 13:30")
    assert preserved.text == "12:30 – 13:30"
    assert [(event.rule, event.original) for event in preserved.events] == [
        ("time_range_unsupported", "12:30 – 13:30")
    ]


def test_french_date_order_none_preserves_dates():
    normalizer = FrenchDigitsToWordsNumberNormalizer()

    assert normalizer("29/02/2024") == "29/02/2024"


def test_french_common_fractions_use_denominator_nouns_and_agreement():
    normalizer = FrenchDigitsToWordsNumberNormalizer(fraction_mode="common")

    assert normalizer("1/2") == "un demi"
    assert normalizer("1/3") == "un tiers"
    assert normalizer("3/4") == "trois quarts"
    assert normalizer("3/5") == "trois cinquièmes"
    assert normalizer("7/10") == "sept dixièmes"
    assert normalizer("2/16") == "deux seizièmes"
    assert normalizer("1/1") == "une unité"
    assert normalizer("2/2") == "deux demis"
    assert normalizer("-1/4") == "moins un quart"


def test_french_fraction_mode_preserves_zero_denominators_and_mixed_fractions():
    normalizer = FrenchDigitsToWordsNumberNormalizer(fraction_mode="common")

    assert normalizer("1/0") == "1/0"
    assert normalizer("1/7") == "1/7"
    assert normalizer("1 1/2") == "1 1/2"
    assert normalizer("3/1/2") == "3/1/2"


def test_french_default_fraction_mode_preserves_simple_fractions():
    normalizer = FrenchDigitsToWordsNumberNormalizer()

    assert normalizer("3/4") == "3/4"


def test_french_measurement_mode_preserves_complete_quantities_by_default():
    normalizer = FrenchDigitsToWordsNumberNormalizer()

    for value in ("5kg", "5 kg", "1,5 km", "1 200kg", "3–5kg"):
        assert normalizer(value) == value


def test_french_measurement_mode_verbalizes_supported_units_and_agreement():
    normalizer = FrenchDigitsToWordsNumberNormalizer(measurement_mode="verbalize")

    assert normalizer("1 mg") == "un milligramme"
    assert normalizer("2 kg") == "deux kilogrammes"
    assert normalizer("1,5 km") == "un virgule cinq kilomètres"
    assert normalizer("−1 m") == "moins un mètre"
    assert normalizer("1 °C") == "un degré Celsius"
    assert normalizer("2 °F") == "deux degrés Fahrenheit"
    assert normalizer("3–5kg") == "3–5kg"


def test_spanish_measurements_require_explicit_mode_and_preserve_ranges():
    normalizer = SpanishDigitsToWordsNumberNormalizer()

    assert normalizer("1 mg") == "1 mg"
    assert normalizer("3–5kg") == "3–5kg"


def test_spanish_measurement_mode_verbalizes_supported_units():
    normalizer = SpanishDigitsToWordsNumberNormalizer(measurement_mode="verbalize")

    assert normalizer("1 mg") == "un miligramo"
    assert normalizer("2 kg") == "dos kilogramos"
    assert normalizer("1,5 km") == "uno coma cinco kilómetros"
    assert normalizer("−1 m") == "menos un metro"
    assert normalizer("1 °C") == "un grado Celsius"
    assert normalizer("2 °F") == "dos grados Fahrenheit"
    assert normalizer("1.200kg") == "1.200kg"
    assert normalizer("1 KG") == "1 KG"


def test_french_measurement_case_and_numeric_formats_are_validated():
    normalizer = FrenchDigitsToWordsNumberNormalizer(measurement_mode="verbalize")

    assert normalizer("1.5kg") == "1.5kg"
    assert normalizer("1 KG") == "1 KG"
    assert normalizer("1 200kg") == "mille deux cents kilogrammes"
    assert (
        FrenchDigitsToWordsNumberNormalizer(
            measurement_mode="verbalize", lowercase_generated_units=True
        )("1 °C")
        == "un degré celsius"
    )


def test_digit_sequence_diagnostics_match_normalization_and_are_call_local():
    normalizer = FrenchDigitsToWordsNumberNormalizer(digit_sequence_mode="digits")
    ordinary = normalizer("007")
    result = collect_diagnostics(normalizer, "007")

    assert result.text == ordinary
    assert [
        (event.rule, event.original, event.replacement) for event in result.events
    ] == [("digit_sequence", "007", "zéro zéro sept")]
    assert collect_diagnostics(normalizer, "A12B").events == []


def test_words_to_digits_exposes_common_currency_policy():
    normalizer = FrenchWordToDigitsNumberNormalizer(
        currency_ambiguity_policy="conservative"
    )

    assert normalizer.currency_ambiguity_policy == "conservative"
    with pytest.raises(NotImplementedError, match="conservative"):
        normalizer("un franc")


def test_words_to_digits_has_explicit_canonicalization_method():
    normalizer = FrenchWordToDigitsNumberNormalizer()

    assert normalizer.canonicalize_number_words("douze") == "douze"


def test_spanish_conservative_policy_preserves_ambiguous_real_currency_word():
    legacy = SpanishWordToDigitsNumberNormalizer()
    conservative = SpanishWordToDigitsNumberNormalizer(
        currency_ambiguity_policy="conservative"
    )

    assert legacy("cinco reales") == "5 reales"
    assert conservative("cinco reales") == "cinco reales"
    assert conservative("cinco libros") == "5 libros"


def test_spanish_conservative_currency_ambiguity_is_diagnosed_once():
    normalizer = SpanishWordToDigitsNumberNormalizer(
        currency_ambiguity_policy="conservative"
    )
    result = collect_diagnostics(normalizer, "cinco reales")

    assert result.text == "cinco reales"
    assert len(result.events) == 1
    assert result.events[0].rule == "ambiguous_currency_unit"
    assert result.events[0].original == "cinco reales"


def test_spanish_range_policy_uses_de_a_and_supports_signed_decimal_endpoints():
    normalizer = SpanishDigitsToWordsNumberNormalizer(range_mode="to")

    assert normalizer("3–5.") == "de tres a cinco."
    assert normalizer("−3–−5") == "de menos tres a menos cinco"
    assert normalizer("1,5–2,5") == "de uno coma cinco a dos coma cinco"
    assert normalizer("1 200–2 500") == "de mil doscientos a dos mil quinientos"
    assert normalizer("3-5") == "de tres a cinco"


def test_spanish_range_preservation_is_atomic_when_disabled_or_unsupported():
    default = SpanishDigitsToWordsNumberNormalizer()
    enabled = SpanishDigitsToWordsNumberNormalizer(range_mode="to")

    for value in ("3–5", "−3–−5", "3–5kg", "3–5-extra", "3–9999999999999"):
        assert default(value) == value
    for value in (
        "3–5kg",
        "3–5-extra",
        "3–9999999999999",
        "1.200–2.300",
    ):
        assert enabled(value) == value


def test_spanish_range_diagnostics_match_normalization():
    normalizer = SpanishDigitsToWordsNumberNormalizer(range_mode="to")
    ordinary = normalizer("3–5")
    result = collect_diagnostics(normalizer, "3–5")

    assert result.text == ordinary == "de tres a cinco"
    assert len(result.events) == 1
    assert result.events[0].rule == "numeric_range"


@pytest.mark.parametrize(
    "date_order,date_text",
    [
        ("DMY", "29/02/2024"),
        ("MDY", "02/29/2024"),
        ("YMD", "2024-02-29"),
    ],
)
def test_spanish_numeric_dates_follow_configured_order_and_spanish_grammar(
    date_order, date_text
):
    normalizer = SpanishDigitsToWordsNumberNormalizer(date_order=date_order)

    assert normalizer(date_text) == "veintinueve de febrero de dos mil veinticuatro"


def test_spanish_dates_preserve_invalid_ambiguous_and_suffixed_expressions():
    normalizer = SpanishDigitsToWordsNumberNormalizer(date_order="DMY")

    assert normalizer("Nació el 29/02/2024.") == (
        "Nació el veintinueve de febrero de dos mil veinticuatro."
    )
    assert normalizer("01/01/2024") == "uno de enero de dos mil veinticuatro"
    for value in (
        "31/04/2024",
        "29/02/2023",
        "29/02/24",
        "01/01/0999",
        "29/02/2024-extra",
        "29/02/2024 12:30 UTC",
        "29/02/2024T12:30Z",
    ):
        assert normalizer(value) == value
    assert SpanishDigitsToWordsNumberNormalizer()("29/02/2024") == "29/02/2024"


def test_spanish_date_diagnostics_match_normalization():
    normalizer = SpanishDigitsToWordsNumberNormalizer(date_order="DMY")
    ordinary = normalizer("29/02/2024")
    result = collect_diagnostics(normalizer, "29/02/2024")

    assert result.text == ordinary
    assert len(result.events) == 1
    assert result.events[0].rule == "gregorian_date"

    invalid = collect_diagnostics(normalizer, "31/04/2024")
    assert invalid.text == "31/04/2024"
    assert [event.rule for event in invalid.events] == ["invalid_gregorian_date"]


def test_spanish_common_fractions_use_sourced_fractional_nouns():
    normalizer = SpanishDigitsToWordsNumberNormalizer(fraction_mode="common")

    cases = {
        "1/2": "un medio",
        "1⁄2": "un medio",
        "١/٢": "un medio",
        "1/3": "un tercio",
        "3/4": "tres cuartos",
        "2/2": "dos medios",
        "2/4": "dos cuartos",
        "3/5": "tres quintos",
        "7/10": "siete décimos",
        "2/16": "dos dieciseisavos",
        "1/1": "un entero",
        "2/1": "dos enteros",
        "-1/4": "menos un cuarto",
    }
    for source, expected in cases.items():
        assert normalizer(source) == expected


def test_spanish_fractions_preserve_unsupported_and_compound_expressions():
    normalizer = SpanishDigitsToWordsNumberNormalizer(fraction_mode="common")

    for value in (
        "1/0",
        "0/2",
        "1/7",
        "1 1/2",
        "3/1/2",
        "1/2–3/4",
        "1/2kg",
        "1/2 kg",
        "1/2 €",
        "$1/2",
        "1/2-extra",
        "1 1/2 kg",
        "1 1/2kg",
    ):
        assert normalizer(value) == value
    assert SpanishDigitsToWordsNumberNormalizer()("3/4") == "3/4"


def test_spanish_fraction_diagnostics_are_atomic_and_match_output():
    normalizer = SpanishDigitsToWordsNumberNormalizer(fraction_mode="common")
    ordinary = normalizer("3/4")
    result = collect_diagnostics(normalizer, "3/4")

    assert result.text == ordinary == "tres cuartos"
    assert len(result.events) == 1
    assert result.events[0].rule == "simple_fraction"

    mixed = collect_diagnostics(normalizer, "1 1/2")
    assert mixed.text == "1 1/2"
    assert [event.rule for event in mixed.events] == ["mixed_fraction_unsupported"]

    fraction_range = collect_diagnostics(normalizer, "1/2–3/4")
    assert fraction_range.text == "1/2–3/4"
    assert [event.rule for event in fraction_range.events] == [
        "fraction_range_unsupported"
    ]


def test_portuguese_ranges_use_the_configured_dialect_and_preserve_punctuation():
    european = PortugueseDigitsToWordsNumberNormalizer(dialect="pt-PT", range_mode="to")
    brazilian = PortugueseDigitsToWordsNumberNormalizer(
        dialect="pt-BR", range_mode="to"
    )

    assert european("3–5.") == "de três a cinco."
    assert european("−3–−5") == "de menos três a menos cinco"
    assert european("1,5–2,5") == "de um vírgula cinco a dois vírgula cinco"
    assert european("16–17") == "de dezasseis a dezassete"
    assert brazilian("16–17") == "de dezesseis a dezessete"
    assert european("1.200–2.000") == "de mil e duzentos a dois mil"


def test_portuguese_ranges_preserve_disabled_units_and_malformed_suffixes():
    assert PortugueseDigitsToWordsNumberNormalizer()("3–5") == "3–5"
    normalizer = PortugueseDigitsToWordsNumberNormalizer(range_mode="to")

    for value in ("3–5kg", "3–5-extra", "3–5.2"):
        assert normalizer(value) == value


def test_portuguese_range_diagnostics_match_normalization_and_are_atomic():
    normalizer = PortugueseDigitsToWordsNumberNormalizer(range_mode="to")
    source = "3–5."
    ordinary = normalizer(source)
    result = collect_diagnostics(normalizer, source)

    assert result.text == ordinary == "de três a cinco."
    assert [event.rule for event in result.events] == ["numeric_range"]

    preserved = collect_diagnostics(normalizer, "3–5kg")
    assert preserved.text == "3–5kg"
    assert len(preserved.events) == 1


def test_portuguese_measurements_use_locale_spellings_and_unit_agreement():
    european = PortugueseDigitsToWordsNumberNormalizer(measurement_mode="verbalize")
    brazilian = PortugueseDigitsToWordsNumberNormalizer(
        dialect="pt-BR", measurement_mode="verbalize"
    )

    assert european("1mg") == "um miligrama"
    assert european("2kg") == "dois quilogramas"
    assert european("1,5 m") == "um vírgula cinco metros"
    assert european("1.200,5 km") == "mil e duzentos vírgula cinco quilómetros"
    assert brazilian("1 km") == "um quilômetro"
    assert european("−2°C") == "menos dois graus Celsius"
    assert european("1°F") == "um grau Fahrenheit"
    lowercase = PortugueseDigitsToWordsNumberNormalizer(
        measurement_mode="verbalize", lowercase_generated_units=True
    )
    assert lowercase("1°C") == "um grau celsius"


def test_portuguese_measurements_preserve_disabled_and_unsupported_quantities():
    assert PortugueseDigitsToWordsNumberNormalizer()("5 kg") == "5 kg"
    normalizer = PortugueseDigitsToWordsNumberNormalizer(measurement_mode="verbalize")

    assert normalizer("1,200kg") == "um vírgula dois zero zero quilogramas"
    for value in ("1.200.5kg", "2kg-extra", "2KM", "1°c", "3–5 kg"):
        assert normalizer(value) == value


def test_portuguese_measurement_diagnostics_match_normalization():
    normalizer = PortugueseDigitsToWordsNumberNormalizer(measurement_mode="verbalize")
    ordinary = normalizer("2kg")
    result = collect_diagnostics(normalizer, "2kg")

    assert result.text == ordinary == "dois quilogramas"
    assert [event.rule for event in result.events] == ["measurement_quantity"]

    preserved = collect_diagnostics(normalizer, "2kg-extra")
    assert preserved.text == "2kg-extra"
    assert len(preserved.events) == 1


def test_portuguese_times_use_configured_clock_conventions():
    twelve_hour = PortugueseDigitsToWordsNumberNormalizer(time_mode="12_hour")
    twenty_four_hour = PortugueseDigitsToWordsNumberNormalizer(time_mode="24_hour")

    assert twelve_hour("3:10") == "três e dez"
    assert twelve_hour("3:15") == "três e um quarto"
    assert twelve_hour("3:30") == "três e meia"
    assert twelve_hour("3:45 PM") == "quatro menos um quarto da tarde"
    assert twelve_hour("12:00 AM") == "meia-noite"
    assert twelve_hour("12:30 PM") == "meio-dia e meia"
    assert twenty_four_hour("14:30") == "catorze e trinta"
    assert twenty_four_hour("3:15 PM") == "quinze e quinze"
    assert twenty_four_hour("12:00 AM") == "zero horas"
    assert twenty_four_hour("00:05") == "zero e cinco"


def test_portuguese_times_preserve_unsupported_complete_expressions():
    assert PortugueseDigitsToWordsNumberNormalizer()("12:30") == "12:30"
    twelve_hour = PortugueseDigitsToWordsNumberNormalizer(time_mode="12_hour")
    twenty_four_hour = PortugueseDigitsToWordsNumberNormalizer(time_mode="24_hour")

    for value in ("14:30", "24:61", "12:30:45", "12:30 UTC", "−12:30"):
        assert twelve_hour(value) == value
    for value in ("24:61", "12:30:45", "12:30Z", "29/02/2024 12:30 UTC"):
        assert twenty_four_hour(value) == value


def test_portuguese_time_diagnostics_match_normalization_and_preserve_whole_time():
    normalizer = PortugueseDigitsToWordsNumberNormalizer(time_mode="24_hour")
    ordinary = normalizer("14:30")
    result = collect_diagnostics(normalizer, "14:30")

    assert result.text == ordinary == "catorze e trinta"
    assert [event.rule for event in result.events] == ["clock_time"]

    preserved = collect_diagnostics(normalizer, "12:30:45")
    assert preserved.text == "12:30:45"
    assert [event.rule for event in preserved.events] == ["unsupported_time_seconds"]
