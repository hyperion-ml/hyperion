"""Hindi cardinal integers in Devanagari script.

References:
https://open.lib.umn.edu/hindiurdu/chapter/grammar-notes-8-3-numbers/
https://tplsites.s3.amazonaws.com/resources/HINin-ENGus/grammar/Cardinal_Numerals.htm
https://github.com/savoirfairelinux/num2words/blob/master/num2words/lang_HI.py
https://github.com/savoirfairelinux/num2words/blob/master/tests/test_hi.py
https://www.fiji.gov.fj/he-president-ratu-wiliame-katonivere-at-the-opening-of-the-12th-world-hindi-conference/
https://www.rbf.gov.fj/wp-content/uploads/2020/03/act210.pdf
https://www.ifcmarkets.co.in/hi/about-forex/currencies-and-abbreviations
https://philoid.com/ncert/chapter/hhgp102
https://unicode.org/cldr/charts/49/summary/hi.html
https://statsmauritius.govmu.org/Documents/Census_and_Surveys/Census2022/HPC_TR_Vol2_Demography_Yr22.pdf
https://mauritiuslii.org/akn/mu/act/2004/34/eng%402017-06-30
https://www150.statcan.gc.ca/n1/daily-quotidien/221026/dq221026b-eng.htm
https://lois-laws.justice.gc.ca/eng/acts/C-52/section-3.html
https://www.abs.gov.au/articles/cultural-diversity-australia
https://www.legislation.gov.au/C1965A00095/2016-10-21/2016-10-21/text/original/epub/OEBPS/document_1/document_1.html

Supports cardinal integers through 9,999,999,999,999, Hindi numeric ordinals,
decimal readings, percentages, and explicitly marked INR, NPR, MUR, CAD, AUD,
AED, SAR, OMR, QAR, KWD, BHD, and GBP amounts. Both ASCII and Devanagari decimal
digits are accepted; output uses Hindi words.
Scientific notation is read as a coefficient multiplied by a power of ten,
without evaluating the exponent.
"""

import re
import unicodedata

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)

_HINDI_SMALL = (
    "शून्य",
    "एक",
    "दो",
    "तीन",
    "चार",
    "पाँच",
    "छः",
    "सात",
    "आठ",
    "नौ",
    "दस",
    "ग्यारह",
    "बारह",
    "तेरह",
    "चौदह",
    "पंद्रह",
    "सोलह",
    "सत्रह",
    "अट्ठारह",
    "उन्नीस",
    "बीस",
    "इक्कीस",
    "बाईस",
    "तेईस",
    "चौबीस",
    "पच्चीस",
    "छब्बीस",
    "सत्ताईस",
    "अट्ठाईस",
    "उनतीस",
    "तीस",
    "इकत्तीस",
    "बत्तीस",
    "तैंतीस",
    "चौंतीस",
    "पैंतीस",
    "छत्तीस",
    "सैंतीस",
    "अड़तीस",
    "उनतालीस",
    "चालीस",
    "इकतालीस",
    "बयालीस",
    "तैंतालीस",
    "चौवालीस",
    "पैंतालीस",
    "छियालीस",
    "सैंतालीस",
    "अड़तालीस",
    "उनचास",
    "पचास",
    "इक्यावन",
    "बावन",
    "तिरेपन",
    "चौवन",
    "पचपन",
    "छप्पन",
    "सत्तावन",
    "अट्ठावन",
    "उनसठ",
    "साठ",
    "इकसठ",
    "बासठ",
    "तिरसठ",
    "चौंसठ",
    "पैंसठ",
    "छियासठ",
    "सड़सठ",
    "अड़सठ",
    "उनहत्तर",
    "सत्तर",
    "इकहत्तर",
    "बहत्तर",
    "तिहत्तर",
    "चौहत्तर",
    "पचहत्तर",
    "छिहत्तर",
    "सतहत्तर",
    "अठहत्तर",
    "उनासी",
    "अस्सी",
    "इक्यासी",
    "बयासी",
    "तिरासी",
    "चौरासी",
    "पचासी",
    "छियासी",
    "सतासी",
    "अट्ठासी",
    "नवासी",
    "नब्बे",
    "इक्यानवे",
    "बानवे",
    "तिरानवे",
    "चौरानवे",
    "पचानवे",
    "छियानवे",
    "सत्तानवे",
    "अट्ठानवे",
    "निन्यानवे",
)
_HINDI_SMALL_VALUES = {word: value for value, word in enumerate(_HINDI_SMALL)}
_HINDI_SMALL_VALUES.update(
    {
        "छह": 6,
        "छै": 6,
        "पांच": 5,
        "अठारह": 18,
        "इकतीस": 31,
        "अड़तीस": 38,
        "ब्यालीस": 42,
        "तियालीस": 43,
        "चवालीस": 44,
        "अड़तालीस": 48,
        "तिरपन": 53,
        "सतावन": 57,
        "अठावन": 58,
        "सरसठ": 67,
        "उन्यासी": 79,
        "सत्तासी": 87,
        "अठासी": 88,
        "अठानवे": 98,
        "पंचानवे": 95,
        "सतानवे": 97,
    }
)
_HINDI_SCALES = {
    "ख़रब": 100_000_000_000,
    "खरब": 100_000_000_000,
    "अरब": 1_000_000_000,
    "करोड़": 10_000_000,
    "करोड": 10_000_000,
    "लाख": 100_000,
    "हज़ार": 1_000,
    "हज़ार": 1_000,
    "हजार": 1_000,
    "सौ": 100,
}
_HINDI_IRREGULAR_ORDINALS = frozenset(
    {
        "पहला",
        "पहले",
        "पहली",
        "दूसरा",
        "दूसरे",
        "दूसरी",
        "तीसरा",
        "तीसरे",
        "तीसरी",
        "चौथा",
        "चौथे",
        "चौथी",
        "छटा",
        "छठा",
        "छठे",
        "छठी",
        "प्रथम",
        "द्वितीय",
        "द्वितीया",
        "तृतीय",
        "चतुर्थ",
        "पंचम",
        "षष्ठ",
    }
)
_HINDI_ORDINAL_SUFFIXES = ("वाँ", "वें", "वीं")
_HINDI_ORDINAL_STEMS = frozenset(_HINDI_SMALL_VALUES) | frozenset(_HINDI_SCALES)
_HINDI_CONTEXT_WORDS = {
    "ऋण",
    "माइनस",
    "प्लस",
    "तारीख",
    "तारीख़",
    "दिनांक",
    "समय",
    "बजे",
    "दशमलव",
    "प्रतिशत",
    "बटा",
    "आधा",
    "चौथाई",
    "पाव",
    "तिहाई",
    "सवा",
    "साढ़े",
    "साढ़े",
    "डेढ़",
    "ढाई",
    "पौने",
    "रुपया",
    "रुपये",
    "रुपए",
    "डॉलर",
    "यूरो",
    "पाउंड",
    "अमीरात",
    "पैसा",
    "पैसे",
    "जनवरी",
    "फ़रवरी",
    "फरवरी",
    "मार्च",
    "अप्रैल",
    "मई",
    "जून",
    "जुलाई",
    "अगस्त",
    "सितंबर",
    "अक्टूबर",
    "नवंबर",
    "दिसंबर",
}
_HINDI_YEAR_PREFIXES = {"वर्ष", "साल", "सन", "सन्", "संवत", "संवत्"}
_HINDI_CURRENCY_WORDS = frozenset(
    {"रुपया", "रुपये", "रुपए", "डॉलर", "यूरो", "पाउंड", "पैसा", "पैसे"}
)
_HINDI_NUMERIC_SYMBOLS = frozenset("$€£¥₹₽₩¢%‰")
_HINDI_SIGN_SYMBOLS = frozenset("+-−")
# Suffixes and categories follow Unicode CLDR's Hindi digits-ordinal RBNF.
_HINDI_ORDINAL_SUFFIXES_BY_CATEGORY = {
    "one": frozenset({"ला", "ले", "ली"}),
    "two": frozenset({"रा", "रे", "री"}),
    "few": frozenset({"था", "थे", "थी"}),
    "many": frozenset({"ठा", "ठे", "ठी"}),
    "other": frozenset({"वाँ", "वें", "वीँ"}),
}
_HINDI_ORDINAL_NUMBER_TEXT = (
    r"(?:\p{Nd}{1,3}(?:,\p{Nd}{2})*,\p{Nd}{3}|" r"\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
)
_HINDI_ORDINAL_CANDIDATE_PATTERN = regex.compile(
    rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
    rf"(?P<number>{_HINDI_ORDINAL_NUMBER_TEXT})"
    rf"(?P<suffix>वीँ|वाँ|वें|ला|ले|ली|रा|रे|री|था|थे|थी|ठा|ठे|ठी)"
    rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
)


class HindiDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Hindi cardinals, ordinals, decimals, percentages, and currencies.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 9_999_999_999_999
    _HINDI_ORDINAL_CANDIDATE_PATTERN = _HINDI_ORDINAL_CANDIDATE_PATTERN
    _INR_NUMBER_TEXT = (
        r"(?:\p{Nd}{1,3}(?:,\p{Nd}{2})*,\p{Nd}{3}|"
        r"\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
        r"(?:\.\p{Nd}{1,2})?"
    )
    _GULF_CURRENCY_NUMBER_TEXT = (
        r"(?:\p{Nd}{1,3}(?:,\p{Nd}{2})*,\p{Nd}{3}|"
        r"\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
        r"(?:\.\p{Nd}{1,3})?"
    )
    _HINDI_GENERAL_NUMBER_TEXT = (
        r"(?:\p{Nd}{1,3}(?:,\p{Nd}{2})*,\p{Nd}{3}|"
        r"\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
        r"(?:\.\p{Nd}+)?"
    )
    _HINDI_NUMERIC_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−"
        rf"\u066b\u066c\ufe50\ufe52\uff0c\uff0e\uff0d\uff0f\uff1a])"
        rf"(?P<sign>[+\-−]?)(?P<number>{_HINDI_GENERAL_NUMBER_TEXT})"
        rf"(?:\s*(?P<percent>[%％]))?"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}:/+\-−"
        rf"\u066b\u066c\ufe50\ufe52\uff0c\uff0e\uff0d\uff0f\uff1a]|"
        rf"[.,\u066b\u066c\ufe50\ufe52\uff0c\uff0e]\p{{Nd}})"
    )
    _HINDI_SCIENTIFIC_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
        rf"(?P<sign>[+\-−]?)(?P<mantissa>{_HINDI_GENERAL_NUMBER_TEXT})"
        rf"(?:[eE](?P<e_sign>[+\-−]?)(?P<e_exponent>\p{{Nd}}+)"
        rf"|\s*[×xX*]\s*(?P<base>\p{{Nd}}{{2}})(?:\s*\^\s*"
        rf"(?P<p_sign>[+\-−]?)(?P<p_exponent>\p{{Nd}}+)"
        rf"|(?P<superscript>[⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}%％\p{{Sc}}]|"
        rf"\s*(?:[%％₹]|(?i:INR|USD|EUR|GBP|JPY|NPR|PKR|BDT|LKR|MUR|"
        rf"AED|SAR|CAD|AUD|SGD|MYR|CNY|KRW|THB|VND|IDR|OMR|QAR|KWD|BHD)\b|\p{{Sc}})|"
        rf"[+\-−]\p{{Nd}})"
    )
    _HINDI_SCIENTIFIC_PERCENT_NUMBER = (
        rf"[+\-−]?{_HINDI_GENERAL_NUMBER_TEXT}"
        rf"(?:[eE][+\-−]?\p{{Nd}}+|\s*[×xX*]\s*\p{{Nd}}{{2}}"
        rf"(?:\s*\^\s*[+\-−]?\p{{Nd}}+|[⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+))"
    )
    _HINDI_SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _HINDI_CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:(?:(?i:[A-Z]{{3}})|\p{{Sc}})"
        rf"\s*[+\-−]?\s*{_HINDI_SCIENTIFIC_PERCENT_NUMBER}\s*[%％]|"
        rf"{_HINDI_SCIENTIFIC_PERCENT_NUMBER}\s*[%％]\s*"
        rf"(?:(?i:[A-Z]{{3}})|\p{{Sc}}))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
    )
    _HINDI_SCIENTIFIC_CURRENCY_PATTERN = regex.compile(
        rf"(?<![\p{{Latin}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])(?P<sign_before>[+\-−]?)(?:"
        rf"(?P<prefix>(?i:INR|NPR|USD|US\$|FJD|FJ\$|MUR|CAD|CA\$|AUD|A\$|AED|SAR|OMR|QAR|KWD|BHD)|₹)\s*(?P<sign_after>[+\-−]?)\s*"
        rf"(?P<prefix_amount>[+\-−]?{_HINDI_GENERAL_NUMBER_TEXT}"
        rf"(?:[eE][+\-−]?\p{{Nd}}+|\s*[×xX*]\s*\p{{Nd}}{{2}}(?:\s*\^\s*[+\-−]?\p{{Nd}}+|[⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)))|"
        rf"(?P<suffix_amount>[+\-−]?{_HINDI_GENERAL_NUMBER_TEXT}"
        rf"(?:[eE][+\-−]?\p{{Nd}}+|\s*[×xX*]\s*\p{{Nd}}{{2}}(?:\s*\^\s*[+\-−]?\p{{Nd}}+|[⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)))\s*"
        rf"(?P<suffix>(?i:INR|NPR|USD|US\$|FJD|FJ\$|MUR|CAD|CA\$|AUD|A\$|AED|SAR|OMR|QAR|KWD|BHD)|₹))"
        rf"(?![\p{{Latin}}\p{{M}}\p{{N}}\p{{Pc}}%％\p{{Sc}}]|[.,]\p{{Nd}})"
    )
    _HINDI_NUMERIC_CANDIDATE_PATTERN = regex.compile(
        r"(?<![A-Za-z]{3}\s)(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<sign>[+\-−]?)"
        r"\p{Nd}+(?:[.,:/+\-−\u066b\u066c\ufe50\ufe52"
        r"\uff0c\uff0e\uff0d\uff0f\uff1a]\p{Nd}+)*(?:\s*[%％٪])?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|\s*(?:[A-Za-z]{3}\b|\p{Sc}))"
    )
    _INR_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign_before>[+\-−]?)(?:"
        rf"(?P<prefix>NPR|MUR|₹|INR)\s*(?P<sign_after>[+\-−]?)\s*"
        rf"(?P<prefix_amount>{_INR_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_INR_NUMBER_TEXT})\s*(?P<suffix>NPR|MUR|₹|INR))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _SCALED_INR_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign_before>[+\-−]?)(?:"
        rf"(?P<prefix>NPR|MUR|₹|INR)\s*(?P<sign_after>[+\-−]?)\s*"
        rf"(?P<prefix_amount>{_INR_NUMBER_TEXT})\s*"
        rf"(?P<prefix_scale>ख़रब|खरब|अरब|करोड़|करोड|लाख|हज़ार|हज़ार|हजार)|"
        rf"(?P<suffix_amount>{_INR_NUMBER_TEXT})\s*"
        rf"(?P<suffix_scale>ख़रब|खरब|अरब|करोड़|करोड|लाख|हज़ार|हज़ार|हजार)\s*"
        rf"(?P<suffix>NPR|MUR|₹|INR))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _USD_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign_before>[+\-−]?)(?:"
        rf"(?P<prefix>USD|US\$|FJD|FJ\$|MUR|CAD|CA\$|AUD|A\$|AED|SAR|GBP)\s*(?P<sign_after>[+\-−]?)\s*"
        rf"(?P<prefix_amount>{_INR_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_INR_NUMBER_TEXT})\s*(?P<suffix>USD|US\$|FJD|FJ\$|MUR|CAD|CA\$|AUD|A\$|AED|SAR|GBP))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _GULF_CURRENCY_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
        rf"(?P<sign_before>[+\-−]?)(?:"
        rf"(?P<prefix>(?i:OMR|QAR|KWD|BHD))\s*(?P<sign_after>[+\-−]?)\s*"
        rf"(?P<prefix_amount>{_GULF_CURRENCY_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_GULF_CURRENCY_NUMBER_TEXT})\s*"
        rf"(?P<suffix>(?i:OMR|QAR|KWD|BHD)))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _GULF_CURRENCY_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:"
        rf"(?i:OMR|QAR|KWD|BHD)\s*[+\-−]?\s*{_HINDI_GENERAL_NUMBER_TEXT}|"
        rf"[+\-−]?\s*{_HINDI_GENERAL_NUMBER_TEXT}\s*(?i:OMR|QAR|KWD|BHD))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_INR_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"(?P<sign>[+\-−]?)(?:(?:NPR|MUR|₹|INR)\s*[+\-−]?\s*"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*|"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*\s*(?:NPR|MUR|₹|INR))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _AMBIGUOUS_DIRHAM_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:"
        rf"Dhs?\.?\s*[+\-−]?\s*{_HINDI_GENERAL_NUMBER_TEXT}|"
        rf"[+\-−]?\s*{_HINDI_GENERAL_NUMBER_TEXT}\s*Dhs?\.?)"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])",
        flags=regex.IGNORECASE,
    )
    _HINDI_ARITHMETIC_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"{_HINDI_GENERAL_NUMBER_TEXT}(?:\s*\+\s*{_HINDI_GENERAL_NUMBER_TEXT})+"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
    )
    _HINDI_CURRENCY_ARITHMETIC_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:"
        rf"[+\-−]?\s*(?:(?i:INR|NPR|USD|US\$|FJD|FJ\$|MUR|CAD|CA\$|AUD|A\$|"
        rf"AED|SAR|OMR|QAR|KWD|BHD)|₹)\s*[+\-−]?\s*"
        rf"[\p{{Nd}},]+(?:\.[\p{{Nd}}]+)?"
        rf"(?:\s*(?:ख़रब|खरब|अरब|करोड़|करोड|लाख|हज़ार|हज़ार|हजार))?"
        rf"\s*[+\-−×÷*/=]\s*[\p{{Nd}},]+(?:\.[\p{{Nd}}]+)?|"
        rf"[+\-−]?\s*[\p{{Nd}},]+(?:\.[\p{{Nd}}]+)?"
        rf"\s*[+\-−×÷*/=]\s*[\p{{Nd}},]+(?:\.[\p{{Nd}}]+)?"
        rf"(?:\s*(?:ख़रब|खरब|अरब|करोड़|करोड|लाख|हज़ार|हज़ार|हजार))?\s*"
        rf"(?:(?i:INR|NPR|USD|US\$|FJD|FJ\$|MUR|CAD|CA\$|AUD|A\$|AED|SAR|"
        rf"OMR|QAR|KWD|BHD)|₹))(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"(?!\s*\^\s*[+\-−]?\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _HINDI_UNSUPPORTED_NUMERIC_PATTERN = regex.compile(
        rf"(?:{_UNSUPPORTED_INR_PATTERN.pattern}|"
        rf"{_AMBIGUOUS_DIRHAM_PATTERN.pattern}|"
        rf"{_GULF_CURRENCY_CANDIDATE_PATTERN.pattern}|"
        rf"{_HINDI_NUMERIC_CANDIDATE_PATTERN.pattern}|"
        rf"{_HINDI_ORDINAL_CANDIDATE_PATTERN.pattern}|"
        rf"{_HINDI_ARITHMETIC_PATTERN.pattern})",
        flags=_UNSUPPORTED_INR_PATTERN.flags | _HINDI_NUMERIC_CANDIDATE_PATTERN.flags,
    )
    _small = _HINDI_SMALL
    _GULF_CURRENCY_UNITS = {
        "OMR": (3, "ओमानी रियाल", "बैसा"),
        "QAR": (2, "क़तरी रियाल", "दिरहम"),
        "KWD": (3, "कुवैती दिनार", "फिल्स"),
        "BHD": (3, "बहरीनी दिनार", "फिल्स"),
    }
    _scales = (
        (100_000_000_000, "ख़रब"),
        (1_000_000_000, "अरब"),
        (10_000_000, "करोड़"),
        (100_000, "लाख"),
        (1_000, "हज़ार"),
    )

    def __call__(self, text: str) -> str:
        """Convert Hindi numbers, ordinals, currencies, and scientific notation.

        Args:
            text: Text containing supported Hindi numeric expressions.

        Returns:
            Text with supported numeric expressions spelled in Hindi.
        """
        text, currency_scientific_percent_protected = (
            BaseNumberNormalizer.protect_pattern_matches(
                text, self._HINDI_CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN
            )
        )
        text, arithmetic_protected = BaseNumberNormalizer.protect_pattern_matches(
            text, self._HINDI_CURRENCY_ARITHMETIC_PATTERN
        )
        text = self._replace_scientific_currency_amounts(text)
        text = self._replace_scaled_inr_amounts(text)
        text = self._replace_gulf_currency_amounts(text)
        text = self._replace_usd_amounts(text)
        text = self._replace_inr_amounts(text)
        text = self._HINDI_ORDINAL_CANDIDATE_PATTERN.sub(
            self._replace_ordinal_expression, text
        )
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_general_number,
            additional_pattern=self._HINDI_UNSUPPORTED_NUMERIC_PATTERN,
        )
        protected = BaseNumberNormalizer.merge_protected_numbers(
            currency_scientific_percent_protected,
            arithmetic_protected,
            protected,
        )
        text = self._replace_scientific_currency_amounts(text)
        text = self._replace_scientific_percentages(text)
        text = self._HINDI_SCIENTIFIC_PATTERN.sub(
            self._replace_scientific_expression, text
        )
        text = self._HINDI_NUMERIC_PATTERN.sub(self._replace_numeric_expression, text)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _parse_hindi_number(
        cls, number: str, max_fractional_digits: int | None = None
    ) -> tuple[int, str | None] | None:
        """Parse Hindi numeric notation with Indian or western grouping."""
        integer_text, decimal_mark, fraction_text = number.partition(".")
        if decimal_mark and (
            not fraction_text
            or (
                max_fractional_digits is not None
                and len(fraction_text) > max_fractional_digits
            )
        ):
            return None
        groups = integer_text.split(",")
        if len(groups) > 1:
            western_grouping = 1 <= len(groups[0]) <= 3 and all(
                len(group) == 3 for group in groups[1:]
            )
            indian_grouping = (
                1 <= len(groups[0]) <= 3
                and len(groups[-1]) == 3
                and all(len(group) == 2 for group in groups[1:-1])
            )
            if not (western_grouping or indian_grouping):
                return None
        try:
            integer_digits = "".join(
                str(unicodedata.decimal(digit))
                for digit in integer_text
                if digit != ","
            )
            fraction = (
                "".join(str(unicodedata.decimal(digit)) for digit in fraction_text)
                if decimal_mark
                else None
            )
        except (TypeError, ValueError):
            return None
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return None
        value = int(integer_digits)
        if value > cls.max_value:
            return None
        return value, fraction

    @classmethod
    def _is_supported_general_number(cls, token: str) -> bool:
        """Validate an entire ordinary signed/decimal/percentage expression."""
        ordinal = cls._HINDI_ORDINAL_CANDIDATE_PATTERN.fullmatch(token)
        if ordinal is not None:
            return cls._is_supported_ordinal(ordinal)
        if cls._is_supported_scientific_expression(token):
            return True
        scientific_percent = cls._HINDI_SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
        if scientific_percent is not None:
            return cls._is_supported_scientific_expression(
                scientific_percent.group("number")
            )
        if cls._is_supported_scientific_currency_expression(token):
            return True
        match = cls._HINDI_NUMERIC_PATTERN.fullmatch(token)
        return (
            match is not None
            and cls._parse_hindi_number(match.group("number")) is not None
        )

    @classmethod
    def _is_supported_ordinal(cls, match: regex.Match[str]) -> bool:
        """Validate a Hindi digit ordinal using the CLDR suffix category."""
        parsed = cls._parse_hindi_number(match.group("number"))
        if parsed is None:
            return False
        value, fraction = parsed
        if fraction is not None:
            return False
        if value == 1:
            category = "one"
        elif value in {2, 3}:
            category = "two"
        elif value == 4:
            category = "few"
        elif value == 6:
            category = "many"
        else:
            category = "other"
        return match.group("suffix") in _HINDI_ORDINAL_SUFFIXES_BY_CATEGORY[category]

    def _replace_ordinal_expression(self, match: regex.Match[str]) -> str:
        """Render a Hindi ordinal in the gender and case marked by its suffix."""
        if not self._is_supported_ordinal(match):
            return match.group()
        parsed = self._parse_hindi_number(match.group("number"))
        assert parsed is not None
        value, _ = parsed
        suffix = match.group("suffix")
        if suffix in {"ला", "रा", "था", "ठा", "वाँ"}:
            form = "masculine"
        elif suffix in {"ले", "रे", "थे", "ठे", "वें"}:
            form = "oblique"
        else:
            form = "feminine"
        irregular = {
            0: {"masculine": "शून्यवाँ", "oblique": "शून्यवें", "feminine": "शून्यवी"},
            1: {"masculine": "पहला", "oblique": "पहले", "feminine": "पहली"},
            2: {"masculine": "दूसरा", "oblique": "दूसरे", "feminine": "दूसरी"},
            3: {"masculine": "तीसरा", "oblique": "तीसरे", "feminine": "तीसरी"},
            4: {"masculine": "चौथा", "oblique": "चौथे", "feminine": "चौथी"},
            5: {"masculine": "पाँचवाँ", "oblique": "पाँचवें", "feminine": "पाँचवी"},
            6: {"masculine": "छठा", "oblique": "छठे", "feminine": "छठी"},
        }
        if value in irregular:
            return irregular[value][form]
        ending = {"masculine": "वाँ", "oblique": "वें", "feminine": "वीँ"}[form]
        return f"{self._spell(value)}{ending}"

    @classmethod
    def _is_supported_scientific_expression(cls, token: str) -> bool:
        """Validate a complete scientific token without evaluating its power."""
        match = cls._HINDI_SCIENTIFIC_PATTERN.fullmatch(token)
        if match is None:
            return False
        base = match.group("base")
        if (
            base is not None
            and "".join(str(unicodedata.decimal(ch)) for ch in base) != "10"
        ):
            return False
        if cls._parse_hindi_number(match.group("mantissa")) is None:
            return False
        exponent = cls._scientific_exponent(match)
        return exponent is not None and exponent[0] <= cls.max_value

    @classmethod
    def _is_supported_scientific_currency_expression(cls, token: str) -> bool:
        """Validate an explicit supported currency attached to scientific form."""
        match = cls._HINDI_SCIENTIFIC_CURRENCY_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        outer_sign = match.group("sign_before") or match.group("sign_after") or ""
        if outer_sign and amount[:1] in {"+", "-", "−"}:
            return False
        return cls._is_supported_scientific_expression(outer_sign + amount)

    @classmethod
    def _replace_scientific_currency_amounts(cls, text: str) -> str:
        """Append the Hindi major-unit name to a supported scientific reading."""

        def replace(match: regex.Match[str]) -> str:
            if not cls._is_supported_scientific_currency_expression(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            sign = match.group("sign_before") or match.group("sign_after") or ""
            scientific = cls._HINDI_SCIENTIFIC_PATTERN.fullmatch(sign + amount)
            if scientific is None:
                return match.group()
            words = cls()._replace_scientific_expression(scientific)
            code = (match.group("prefix") or match.group("suffix")).upper()
            if code in {"INR", "₹"}:
                unit = "रुपये"
            elif code == "NPR":
                unit = "नेपाली रुपये"
            elif code == "MUR":
                unit = "मॉरिशियन रुपये"
            elif code in {"USD", "US$"}:
                unit = "अमेरिकी डॉलर"
            elif code in {"CAD", "CA$"}:
                unit = "कनाडाई डॉलर"
            elif code in {"AUD", "A$"}:
                unit = "ऑस्ट्रेलियाई डॉलर"
            elif code == "AED":
                unit = "संयुक्त अरब अमीरात दिरहम"
            elif code == "SAR":
                unit = "सउदी रियाल"
            elif code == "OMR":
                unit = "ओमानी रियाल"
            elif code == "QAR":
                unit = "क़तरी रियाल"
            elif code == "KWD":
                unit = "कुवैती दिनार"
            elif code == "BHD":
                unit = "बहरीनी दिनार"
            else:
                unit = "फ़िजी डॉलर"
            return f"{words} {unit}"

        return cls._HINDI_SCIENTIFIC_CURRENCY_PATTERN.sub(replace, text)

    @staticmethod
    def _scientific_exponent(match: regex.Match[str]) -> tuple[int, str] | None:
        """Return the absolute exponent and its explicit sign, if present."""
        exponent = match.group("e_exponent") or match.group("p_exponent")
        sign = match.group("e_sign") or match.group("p_sign") or ""
        superscript = match.group("superscript")
        if superscript is not None:
            mapping = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
            normalized = superscript.translate(mapping)
            if normalized.startswith(("+", "-")):
                sign, normalized = normalized[0], normalized[1:]
            exponent = normalized
        if exponent is None or not exponent or len(exponent) > 13:
            return None
        try:
            value = int("".join(str(unicodedata.decimal(ch)) for ch in exponent))
        except (ValueError, TypeError):
            return None
        normalized_sign = "-" if sign in {"-", "−"} else "+" if sign == "+" else ""
        return value, normalized_sign

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render Hindi scientific notation while preserving its exponent."""
        mantissa_text = f"{match.group('sign') or ''}{match.group('mantissa')}"
        mantissa_match = self._HINDI_NUMERIC_PATTERN.fullmatch(mantissa_text)
        if mantissa_match is None:
            return match.group()
        exponent = self._scientific_exponent(match)
        if exponent is None or exponent[0] > self.max_value:
            return match.group()
        mantissa_words = self._replace_numeric_expression(mantissa_match)
        exponent_words = self._spell(exponent[0])
        if exponent[1] == "-":
            exponent_words = f"ऋणात्मक {exponent_words}"
        elif exponent[1] == "+":
            exponent_words = f"धनात्मक {exponent_words}"
        return f"{mantissa_words} गुणा दस की घात {exponent_words}"

    def _replace_scientific_percentages(self, text: str) -> str:
        """Render Hindi scientific percentages without evaluating the exponent."""

        def replace(match: regex.Match[str]) -> str:
            number = match.group("number")
            scientific = self._HINDI_SCIENTIFIC_PATTERN.fullmatch(number)
            if scientific is None or not self._is_supported_scientific_expression(
                number
            ):
                return match.group()
            return f"{self._replace_scientific_expression(scientific)} प्रतिशत"

        return self._HINDI_SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    def _replace_numeric_expression(self, match: regex.Match[str]) -> str:
        """Render a parsed Hindi number, retaining every decimal digit."""
        parsed = self._parse_hindi_number(match.group("number"))
        if parsed is None:
            return match.group()
        value, fraction = parsed
        words = self._spell(value)
        if fraction is not None:
            fractional_words = " ".join(self._small[int(digit)] for digit in fraction)
            words += f" दशमलव {fractional_words}"
        if match.group("percent") is not None:
            words += " प्रतिशत"
        if match.group("sign") in {"-", "−"}:
            words = f"माइनस {words}"
        elif match.group("sign") == "+":
            words = f"धनात्मक {words}"
        return words

    @classmethod
    def _parse_inr_amount(cls, amount: str) -> tuple[int, str | None] | None:
        """Parse Indian- or western-grouped rupee digits without rounding."""
        return cls._parse_hindi_number(amount, max_fractional_digits=2)

    @classmethod
    def _is_supported_inr_amount(cls, token: str) -> bool:
        """Check one explicit INR/NPR or rupee-symbol amount for valid syntax."""
        match = cls._INR_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        sign_before = match.group("sign_before") or ""
        sign_after = match.group("sign_after") or ""
        if sign_before and sign_after:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_inr_amount(amount) is not None

    @classmethod
    def _replace_inr_amounts(cls, text: str) -> str:
        """Render explicitly identified Indian or Nepalese rupee amounts."""
        normalizer = cls()

        def replace(match: regex.Match[str]) -> str:
            if not cls._is_supported_inr_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = cls._parse_inr_amount(amount)
            sign = match.group("sign_before") or match.group("sign_after") or ""
            currency = (match.group("prefix") or match.group("suffix")).upper()
            return normalizer._render_inr_amount(
                value,
                fraction,
                sign in {"-", "−"},
                positive=sign == "+",
                nepali=currency == "NPR",
                mauritian=currency == "MUR",
            )

        return cls._INR_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_scaled_inr_amounts(cls, text: str) -> str:
        """Expand explicitly marked rupee amounts with a Hindi scale word."""
        normalizer = cls()

        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            parsed = cls._parse_inr_amount(amount)
            sign_before = match.group("sign_before") or ""
            sign_after = match.group("sign_after") or ""
            if parsed is None or (sign_before and sign_after):
                return match.group()
            value, fraction = parsed
            scale_name = match.group("prefix_scale") or match.group("suffix_scale")
            scale = _HINDI_SCALES.get(scale_name)
            if scale is None:
                return match.group()

            # Work in paise so scaled decimal coefficients are exact and are
            # rejected rather than rounded if they imply a sub-paisa amount.
            fractional_digits = fraction or ""
            denominator = 10 ** len(fractional_digits)
            coefficient_numerator = value * denominator + (
                int(fractional_digits) if fractional_digits else 0
            )
            scaled_paise, remainder = divmod(
                coefficient_numerator * scale * 100, denominator
            )
            if remainder:
                return match.group()
            rupees, paise = divmod(scaled_paise, 100)
            if rupees > cls.max_value:
                return match.group()
            currency = (match.group("prefix") or match.group("suffix")).upper()
            rendered_fraction = f"{paise:02d}" if paise else None
            sign = sign_before or sign_after
            return normalizer._render_inr_amount(
                rupees,
                rendered_fraction,
                sign in {"-", "−"},
                positive=sign == "+",
                nepali=currency == "NPR",
                mauritian=currency == "MUR",
            )

        return cls._SCALED_INR_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_usd_amounts(cls, text: str) -> str:
        """Render explicitly identified dollar codes, not ambiguous ``$``."""
        normalizer = cls()

        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            parsed = cls._parse_inr_amount(amount)
            sign_before = match.group("sign_before") or ""
            sign_after = match.group("sign_after") or ""
            if parsed is None or (sign_before and sign_after):
                return match.group()
            value, fraction = parsed
            currency = (match.group("prefix") or match.group("suffix")).upper()
            sign = sign_before or sign_after
            if currency == "MUR":
                return normalizer._render_inr_amount(
                    value,
                    fraction,
                    sign in {"-", "−"},
                    positive=sign == "+",
                    mauritian=True,
                )
            words = normalizer._spell(value)
            if currency in {"FJD", "FJ$"}:
                dollar = "फ़िजी डॉलर"
            elif currency in {"CAD", "CA$"}:
                dollar = "कनाडाई डॉलर"
            elif currency in {"AUD", "A$"}:
                dollar = "ऑस्ट्रेलियाई डॉलर"
            elif currency == "AED":
                dollar = "संयुक्त अरब अमीरात दिरहम"
            elif currency == "SAR":
                dollar = "सउदी रियाल"
            elif currency == "GBP":
                dollar = "ब्रिटिश पाउंड स्टर्लिंग"
            else:
                dollar = "अमेरिकी डॉलर"
            words = f"{words} {dollar}"
            cents = int(fraction.ljust(2, "0")) if fraction is not None else 0
            if cents:
                cent_words = normalizer._spell(cents)
                if currency == "AED":
                    minor_unit = "फिल्स"
                elif currency == "SAR":
                    minor_unit = "हलाला"
                elif currency == "GBP":
                    minor_unit = "पेनी" if cents == 1 else "पेंस"
                else:
                    minor_unit = "सेंट"
                words += f" {cent_words} {minor_unit}"
            if sign in {"-", "−"}:
                words = f"माइनस {words}"
            elif sign == "+":
                words = f"धनात्मक {words}"
            return words

        return cls._USD_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_gulf_currency_amounts(cls, text: str) -> str:
        """Render explicit OMR, QAR, KWD, and BHD amounts exactly."""

        normalizer = cls()

        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            currency = (match.group("prefix") or match.group("suffix")).upper()
            sign_before = match.group("sign_before") or ""
            sign_after = match.group("sign_after") or ""
            if sign_before and sign_after:
                return match.group()
            precision, major_unit, minor_unit = cls._GULF_CURRENCY_UNITS[currency]
            parsed = cls._parse_hindi_number(amount, max_fractional_digits=precision)
            if parsed is None:
                return match.group()
            value, fraction = parsed
            words = f"{normalizer._spell(value)} {major_unit}"
            minor_value = int(fraction.ljust(precision, "0")) if fraction else 0
            if minor_value:
                words += f" {normalizer._spell(minor_value)} {minor_unit}"
            sign = sign_before or sign_after
            if sign in {"-", "−"}:
                words = f"माइनस {words}"
            elif sign == "+":
                words = f"धनात्मक {words}"
            return words

        return cls._GULF_CURRENCY_AMOUNT_PATTERN.sub(replace, text)

    def _render_inr_amount(
        self,
        value: int,
        fraction: str | None,
        negative: bool,
        *,
        positive: bool = False,
        nepali: bool = False,
        mauritian: bool = False,
    ) -> str:
        """Render explicitly identified rupee amounts without rounding."""
        paise = int(fraction.ljust(2, "0")) if fraction is not None else 0
        rupees = self._spell(value)
        if nepali:
            rupee_unit = "नेपाली रुपया" if value == 1 else "नेपाली रुपये"
        elif mauritian:
            rupee_unit = "मॉरिशियन रुपया" if value == 1 else "मॉरिशियन रुपये"
        else:
            rupee_unit = "रुपया" if value == 1 else "रुपये"
        words = f"{rupees} {rupee_unit}"
        if paise:
            paise_words = self._spell(paise)
            paise_unit = "सेंट" if mauritian else ("पैसा" if paise == 1 else "पैसे")
            words = f"{words} {paise_words} {paise_unit}"
        if negative:
            return f"माइनस {words}"
        if positive:
            return f"धनात्मक {words}"
        return words

    @staticmethod
    def protect_unsupported_numbers(text: str) -> tuple[str, list[str]]:
        """Convert supported currency amounts and shield unsupported numeric forms."""
        text, currency_scientific_percent_protected = (
            BaseNumberNormalizer.protect_pattern_matches(
                text,
                HindiDigitsToWordsNumberNormalizer._HINDI_CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN,
            )
        )
        text = HindiDigitsToWordsNumberNormalizer._replace_scientific_currency_amounts(
            text
        )
        text = HindiDigitsToWordsNumberNormalizer._replace_scaled_inr_amounts(text)
        text = HindiDigitsToWordsNumberNormalizer._replace_gulf_currency_amounts(text)
        text = HindiDigitsToWordsNumberNormalizer._replace_usd_amounts(text)
        text = HindiDigitsToWordsNumberNormalizer._replace_inr_amounts(text)
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=HindiDigitsToWordsNumberNormalizer._is_supported_general_number,
            additional_pattern=regex.compile(
                rf"(?:{HindiDigitsToWordsNumberNormalizer._HINDI_CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.pattern}|"
                rf"{HindiDigitsToWordsNumberNormalizer._HINDI_UNSUPPORTED_NUMERIC_PATTERN.pattern})",
                flags=HindiDigitsToWordsNumberNormalizer._HINDI_CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.flags
                | HindiDigitsToWordsNumberNormalizer._HINDI_UNSUPPORTED_NUMERIC_PATTERN.flags,
            ),
        )
        return text, BaseNumberNormalizer.merge_protected_numbers(
            currency_scientific_percent_protected, protected
        )

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        return self._small[value]

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        if not hundreds:
            return self._under_hundred(remainder)
        prefix = f"{self._small[hundreds]} सौ"
        return prefix if not remainder else f"{prefix} {self._under_hundred(remainder)}"

    def _spell(self, value: int) -> str:
        if value == 0:
            return self._small[0]
        words = []
        for scale, name in self._scales:
            group, value = divmod(value, scale)
            if group:
                words.append(f"{self._under_hundred(group)} {name}")
        if value:
            words.append(self._under_thousand(value))
        return " ".join(words)


class HindiWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Hindi cardinal expressions into digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest cardinal integer accepted by this parser.
    """

    digits_to_words_normalizer_class = HindiDigitsToWordsNumberNormalizer
    max_value = HindiDigitsToWordsNumberNormalizer.max_value
    _number_words = set(_HINDI_SMALL_VALUES) | set(_HINDI_SCALES)

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None

        total = 0
        previous_scale = float("inf")
        position = start
        saw_scale = False
        while position < len(words):
            word = words[position]
            if word in _HINDI_SCALES:
                # Hindi scale nouns are also used as standalone cardinals:
                # सौ (100), हज़ार (1,000), लाख (100,000), etc.
                if not saw_scale and position == start:
                    return _HINDI_SCALES[word], position + 1
                else:
                    return None
            else:
                coefficient = _HINDI_SMALL_VALUES.get(word)
                if coefficient is None:
                    return (total, position) if saw_scale else None
                end = position + 1

            if end < len(words) and words[end] in _HINDI_SCALES:
                scale = _HINDI_SCALES[words[end]]
                if coefficient == 0 or coefficient >= 100 or scale >= previous_scale:
                    return None
                total += coefficient * scale
                previous_scale = scale
                saw_scale = True
                position = end + 1
                continue

            if saw_scale:
                if coefficient == 0 or coefficient >= 100:
                    return None
                return total + coefficient, end
            if end == start + 1:
                return coefficient, end
            return None

        return (total, position) if saw_scale else None

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        """Preserve ambiguous standalone ``एक`` unless a numeric list is clear.

        Hindi ``एक`` is both the cardinal ``one`` and an attested indefinite
        determiner. Multiword numeral phrases such as ``एक लाख`` are
        unambiguous; an isolated ``एक`` or ``एक`` before a noun is not.
        Comma- and ``और``-separated lists of numbers provide a numeric context.
        """
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False
        if end < len(words):
            ordinal = words[end]
            if ordinal in _HINDI_IRREGULAR_ORDINALS or any(
                ordinal.endswith(suffix)
                and ordinal[: -len(suffix)] in _HINDI_ORDINAL_STEMS
                for suffix in _HINDI_ORDINAL_SUFFIXES
            ):
                # Ordinals are outside this cardinal parser's scope. Retain
                # the prefix and ordinal together instead of partially
                # converting phrases such as ``एक सौ पहला``.
                return False
        if end != start + 1 or words[start] != "एक":
            return True

        next_index = end
        next_word = (
            cls._normalize_word(matches[next_index].group())
            if next_index < len(matches)
            else ""
        )
        if next_word and cls._is_number_word(next_word):
            gap = text[matches[end - 1].end() : matches[next_index].start()]
            if "," in gap:
                return True
        if (
            next_index + 1 < len(matches)
            and next_word == "और"
            and cls._is_number_word(
                cls._normalize_word(matches[next_index + 1].group())
            )
            and cls._tokens_share_sentence(text, matches, end - 1, next_index + 1)
        ):
            return True

        previous_index = start - 1
        previous_word = (
            cls._normalize_word(matches[previous_index].group())
            if previous_index >= 0
            else ""
        )
        following_gap = (
            text[matches[start].end() : matches[start + 1].start()]
            if start + 1 < len(matches)
            else ""
        )
        is_final_list_item = start + 1 == len(
            matches
        ) or cls._contains_sentence_boundary(following_gap)
        if previous_word and cls._is_number_word(previous_word):
            gap = text[matches[previous_index].end() : matches[start].start()]
            if "," in gap and is_final_list_item:
                return True
        if (
            previous_index >= 1
            and previous_word == "और"
            and cls._is_number_word(
                cls._normalize_word(matches[previous_index - 1].group())
            )
            and cls._tokens_share_sentence(text, matches, previous_index - 1, start)
            and is_final_list_item
        ):
            return True
        return False

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        words = [cls._normalize_word(match.group()) for match in matches]
        before_word = cls._previous_word_in_sentence(text, matches, start) or ""
        after_word = cls._following_word_in_sentence(text, matches, end) or ""

        # Preserve operands when Hindi arithmetic words link number phrases.
        # ``गुणा``/``गुना`` also forms multiplier expressions such as ``दो
        # गुना``; these are outside cardinal conversion even without a second
        # number word.
        arithmetic_words = {
            "जमा",
            "जोड़",
            "जोड़ें",
            "जोड़िए",
            "घटा",
            "घटाकर",
            "घटाना",
            "गुणा",
            "गुना",
            "भाग",
            "भागित",
            "बराबर",
        }
        if after_word in {"गुना", "गुणा"}:
            return False
        if (
            after_word in arithmetic_words
            and end + 1 < len(words)
            and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
        ):
            if cls._is_number_word(words[end + 1]):
                return False
        # A monetary expression may coordinate a major and minor amount, or
        # separate scale groups, before naming the currency only once (for
        # example, ``दस लाख और पाँच हजार रुपये``). If the final number phrase
        # is followed by a currency word, preserve the earlier component too;
        # this normalizer does not add or otherwise interpret amounts.
        if (
            after_word == "और"
            and end + 1 < len(words)
            and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
        ):
            following_number = cls._parse_number_words(words, end + 1)
            if following_number is not None:
                _, following_end = following_number
                currency_word = cls._following_word_in_sentence(
                    text, matches, following_end
                )
                if currency_word in _HINDI_CURRENCY_WORDS:
                    return False
        if (
            before_word in arithmetic_words
            and start >= 2
            and cls._tokens_share_sentence(text, matches, start - 2, start)
        ):
            if cls._is_number_word(words[start - 2]):
                return False
        # ``X में से Y`` is a common subtraction construction. Guard both
        # operands without treating ``में`` or ``से`` as globally numeric
        # context words, since they also occur in ordinary prose.
        if (
            after_word == "में"
            and end + 2 < len(words)
            and cls._tokens_share_sentence(text, matches, end - 1, end + 2)
        ):
            if words[end + 1] == "से" and cls._is_number_word(words[end + 2]):
                return False
        if (
            before_word == "से"
            and start >= 3
            and cls._tokens_share_sentence(text, matches, start - 3, start)
        ):
            if words[start - 2] == "में" and cls._is_number_word(words[start - 3]):
                return False
        if before_word == "बराबर" and any(
            word in arithmetic_words
            and cls._tokens_share_sentence(text, matches, index, start)
            for index, word in enumerate(
                words[max(0, start - 6) : start - 1], start=max(0, start - 6)
            )
        ):
            return False

        span_start = matches[start].start()
        span_end = matches[end - 1].end()
        if (span_start and text[span_start - 1].isdigit()) or (
            span_end < len(text) and text[span_end].isdigit()
        ):
            return False
        before = text[:span_start].rstrip()
        after = text[span_end:].lstrip()
        if (before and before[-1] in _HINDI_NUMERIC_SYMBOLS | _HINDI_SIGN_SYMBOLS) or (
            after and after[0] in _HINDI_NUMERIC_SYMBOLS | _HINDI_SIGN_SYMBOLS
        ):
            return False
        previous = before_word
        following = after_word
        # Year labels precede the spoken year in Hindi (for example ``सन
        # उन्नीस सौ...`` and ``वर्ष दो हज़ार...``). Apply this only to the
        # prefix side so counted durations such as ``दो साल`` remain eligible.
        if previous in _HINDI_YEAR_PREFIXES:
            return False
        if previous in _HINDI_CONTEXT_WORDS or following in _HINDI_CONTEXT_WORDS:
            return False
        if (
            following == "और"
            and end + 1 < len(matches)
            and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
            and matches[end + 1].group() in _HINDI_CONTEXT_WORDS
        ):
            return False
        return True
