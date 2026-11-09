"""Urdu normalization for Bangladesh taka and poisha amounts."""

from hyperion.text_norm.urdu_number_normalizer import (
    UrduDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.urdu_text_normalizer import UrduTextNormalizer


def test_urdu_spells_supported_bdt_amounts_with_urdu_currency_names() -> None:
    normalize = UrduDigitsToWordsNumberNormalizer()
    examples = {
        "BDT 0": "صفر بنگلہ دیشی ٹکا",
        "BDT 1": "ایک بنگلہ دیشی ٹکا",
        "5 BDT": "پانچ بنگلہ دیشی ٹکا",
        "−BDT 2": "منفی دو بنگلہ دیشی ٹکا",
        "BDT 1,23,456": "ایک لاکھ تیئیس ہزار چار سو چھپن بنگلہ دیشی ٹکا",
        "BDT 22.41": "بائس بنگلہ دیشی ٹکا اکتالیس پویشہ",
        "BDT 1.5": "ایک بنگلہ دیشی ٹکا پچاس پویشہ",
        "−BDT 0.01": "منفی صفر بنگلہ دیشی ٹکا ایک پویشہ",
        "BDT 2.05": "دو بنگلہ دیشی ٹکا پانچ پویشہ",
        "BDT ۲۲٫۴۱": "بائس بنگلہ دیشی ٹکا اکتالیس پویشہ",
        "৳ ۰.۰۵": "صفر بنگلہ دیشی ٹکا پانچ پویشہ",
        "BDT ٢٢٫٤١": "بائس بنگلہ دیشی ٹکا اکتالیس پویشہ",
        "৳ 1": "ایک بنگلہ دیشی ٹکا",
        "2 ৳": "دو بنگلہ دیشی ٹکا",
        "৳ 0.00": "صفر بنگلہ دیشی ٹکا",
        "৳ 0.25": "صفر بنگلہ دیشی ٹکا پچیس پویشہ",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected


def test_urdu_preserves_unsupported_bdt_amounts() -> None:
    normalize = UrduDigitsToWordsNumberNormalizer()
    for source in (
        "BDT 1.500",
        "BDT 1٫500",
        "BDT 1,50",
        "৳ 1.500",
        "1.500 ৳",
        "BDT 01",
        "+BDT 1",
        "-BDT -1",
        "BDT 1,000,000,000,000",
    ):
        assert normalize(source) == source


def test_urdu_text_normalizer_localizes_bdt_currency_name() -> None:
    assert UrduTextNormalizer()("BDT 5") == "پانچ بنگلہ دیشی ٹکا"
    assert UrduTextNormalizer()("قیمت ৳ 5 ہے") == "قیمت پانچ بنگلہ دیشی ٹکا ہے"
    assert UrduTextNormalizer()("قیمت BDT 22.41 ہے") == (
        "قیمت بائس بنگلہ دیشی ٹکا اکتالیس پویشہ ہے"
    )
    assert UrduTextNormalizer()("قیمت ৳ 0.05 ہے") == (
        "قیمت صفر بنگلہ دیشی ٹکا پانچ پویشہ ہے"
    )
    assert UrduTextNormalizer()("قیمت −BDT 0.01 ہے") == (
        "قیمت منفی صفر بنگلہ دیشی ٹکا ایک پویشہ ہے"
    )
