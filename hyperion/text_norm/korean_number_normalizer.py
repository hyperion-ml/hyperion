"""Korean Sino-Korean cardinal numbers and unambiguous native variants.

References:
https://www.korean.go.kr/nkview/nknews/200408/73_5.html
https://en.wikipedia.org/wiki/Korean_numerals
Choo & Kwak, *Using Korean: A Guide to Contemporary Usage*, section 14.2.
https://www.korean.go.kr/front/mcfaq/mcfaqView.do?mcfaq_seq=9160
https://www.korean.go.kr/front/mcfaq/mcfaqView.do?mcfaq_seq=6063&mn_id=217&pageIndex=1
https://ko.khanacademy.org/math/pre-algebra/pre-algebra-exponents-radicals/pre-algebra-computing-scientific-notation/v/scientific-notation-example-2
https://english.visitkorea.or.kr/svc/contents/contentsView.do?vcontsId=140040
https://www.bok.or.kr/eng/main/contents.do?menuNo=400113
https://www.bok.or.kr/portal/bbs/P0000547/view.do?menuNo=200387&nttId=10062954&pageIndex=
https://www.korean.go.kr/front/onlineQna/onlineQnaView.do?mn_id=73&pageIndex=1&qna_seq=335332
https://elon.io/grammar/korean/numbers/fractions-and-percentages
https://www.everylingua.com/en/korean/numbers-time-dates.html
https://www.korean.go.kr/front/mcfaq/mcfaqView.do?mcfaq_seq=9129&mn_id=217&pageIndex=6
https://unicode.org/cldr/charts/49/summary/ko.html
https://ysk.upenn.domains/ysk1/chapter/lesson9/
https://unicode.org/cldr/charts/49/summary/ko.html
https://www150.statcan.gc.ca/n1/pub/11-627-m/11-627-m2025007-eng.htm
https://www.canada.ca/en/immigration-refugees-citizenship/services/settle-canada/money.html

Supports nonnegative integers through 10**52 - 1. Arabic numerals are rendered
as Sino-Korean words. Native Korean forms are canonicalized only when a full
number expression is recognizable; standalone 하나/둘/셋/넷 and 열 remain
unchanged because they are ambiguous in ordinary text. Scientific notation is
read with Korean decimal-point and exponent phrasing. Ordinary decimals use
``점`` and read fractional digits individually; percentages use ``퍼센트``.
Explicit ``KRW``/won amounts support whole-won values, grouped commas, and
negative signs. Explicit ``KPW`` amounts additionally support decimal values
through two places, rendered using ``전`` as the 1/100 subunit. Explicit
``USD``/``US$`` amounts use ``미국 달러`` and ``센트``; ``CAD``/``CA$`` amounts
use ``캐나다 달러`` and ``센트``, each through two fractional digits; bare
``$`` remains ambiguous. Output uses Sino-Korean numerals followed
by a spaced currency unit; positive signs, ambiguous ``¥``, and unsupported
currency markers are kept.
"""

import difflib
import re
import unicodedata

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
)
from .normalization_diagnostics import record_event

_KOREAN_DIGITS = ("영", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구")
_KOREAN_SMALL_UNITS = {"십": 10, "백": 100, "천": 1_000}
_KOREAN_LARGE_UNIT_WORDS = (
    "",
    "만",
    "억",
    "조",
    "경",
    "해",
    "자",
    "양",
    "구",
    "간",
    "정",
    "재",
    "극",
)
_KOREAN_LARGE_UNITS = {
    word: 10 ** (4 * index)
    for index, word in enumerate(_KOREAN_LARGE_UNIT_WORDS)
    if word
}
# ``구조`` can be parsed compositionally as 구 (9) + 조 (10^12), but it is
# also a common lexical noun meaning “structure.” With no additional numeric
# material the intended reading is ambiguous, so retain the original text.
_KOREAN_AMBIGUOUS_SINO_FORMS = {"구조"}
_KOREAN_NATIVE_UNITS = (
    ("하나", "한"),
    ("둘", "두"),
    ("셋", "세"),
    ("넷", "네"),
    ("다섯", "다섯"),
    ("여섯", "여섯"),
    ("일곱", "일곱"),
    ("여덟", "여덟"),
    ("아홉", "아홉"),
)
_KOREAN_NATIVE_TENS = (
    (2, "스물", "스무"),
    (3, "서른", "서른"),
    (4, "마흔", "마흔"),
    (5, "쉰", "쉰"),
    (6, "예순", "예순"),
    (7, "일흔", "일흔"),
    (8, "여든", "여든"),
    (9, "아흔", "아흔"),
)
# Counters validated for native numerals. Sino-only counters such as 세
# (age), 개월 (months), and 층 (floors) are deliberately excluded.
_KOREAN_COUNTERS = (
    "개",
    "명",
    "분",
    "살",
    "시",
    "시간",
    "마리",
    "권",
    "장",
    "병",
    "잔",
    "번",
    "곳",
    "대",
    "달",
    "주",
    "해",
    "벌",
    "켤레",
    "그릇",
    "송이",
    "채",
    "통",
    "줄",
    "곡",
    "호",
    "가지",
    "사람",
)
# NIKL independently gives Sino-Korean numeral + 년, 개월, and 그램 examples.
# Other counters after 이 can form common demonstrative or lexical words
# (이번, 이분, 이시간, 이달, 이해, 이층). Bare ``이 년`` can also be read as
# a year-related demonstrative expression, so only the less ambiguous attested
# measure units allow that one-token numeral form.
_KOREAN_CLEAR_TWO_COUNTERS = ("개월", "그램")
# NIKL lists 일 both as the Sino-Korean numeral “one” and as common nouns
# meaning work, day, and a date-counting unit. Convert this one-word span only
# when it is followed by a validated number counter; larger forms such as
# 십일 and 일억 are unambiguous numeral expressions.
_KOREAN_ONE_COUNTERS = (*_KOREAN_COUNTERS, "세", "개월", "층", "년")
_KOREAN_COUNTER_PARTICLES = (
    "에서",
    "에게",
    "한테",
    "으로",
    "하고",
    "이에요",
    "입니다",
    "이었다",
    "은",
    "는",
    "이",
    "가",
    "을",
    "를",
    "도",
    "에",
    "로",
    "의",
    "와",
    "과",
    "랑",
)
_HANGUL_JAMO_PATTERN = regex.compile(r"[\u1100-\u11FF\uA960-\uA97F\uD7B0-\uD7FF]")


def _native_counter_lookahead(counters: tuple[str, ...]) -> str:
    """Build a counter lookahead with a Unicode token boundary."""
    counter_pattern = (
        "(?:"
        + "|".join(re.escape(item) for item in sorted(counters, key=len, reverse=True))
        + ")"
    )
    particle_pattern = (
        "(?:"
        + "|".join(
            re.escape(item)
            for item in sorted(_KOREAN_COUNTER_PARTICLES, key=len, reverse=True)
        )
        + ")?"
    )
    return rf"(?=\s*{counter_pattern}{particle_pattern}(?![\p{{L}}\p{{M}}\p{{N}}]))"


def _build_native_forms() -> tuple[dict[str, int], dict[str, int]]:
    """Build standalone cardinal and counter-conditioned native forms.

    Native Korean numeral forms change before counters. In particular,
    하나/둘/셋/넷 become 한/두/세/네, and 스물 becomes 스무 only when it
    directly precedes a counter. In compounds, the tens retain their cardinal
    form (스물두 살), while only the final unit takes its attributive form.
    """
    standalone: dict[str, int] = {}
    counted: dict[str, int] = {}
    for value, (cardinal, attributive) in enumerate(_KOREAN_NATIVE_UNITS, start=1):
        standalone[cardinal] = value
        counted[attributive] = value

    standalone["열"] = counted["열"] = 10
    for index, (cardinal, attributive) in enumerate(_KOREAN_NATIVE_UNITS, start=1):
        standalone["열" + cardinal] = 10 + index
        counted["열" + attributive] = 10 + index

    for tens, cardinal, attributive in _KOREAN_NATIVE_TENS:
        standalone[cardinal] = tens * 10
        counted[attributive] = tens * 10
        for index, (unit, unit_attr) in enumerate(_KOREAN_NATIVE_UNITS, start=1):
            standalone[cardinal + unit] = tens * 10 + index
            counted[cardinal + unit_attr] = tens * 10 + index
    return standalone, counted


def _build_native_values() -> dict[str, int]:
    """Build all validated native Korean cardinal spellings through 99."""
    standalone, counted = _build_native_forms()
    return {**standalone, **counted}


class KoreanDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell numbers in Korean and align recognized native cardinal phrases.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 10**52 - 1
    _digit = _KOREAN_DIGITS
    _small_units = ("", "십", "백", "천")
    _large_units = (
        "",
        "만",
        "억",
        "조",
        "경",
        "해",
        "자",
        "양",
        "구",
        "간",
        "정",
        "재",
        "극",
    )
    _small_units = ("", "십", "백", "천")
    _large_units = _KOREAN_LARGE_UNIT_WORDS
    _native_units = _KOREAN_NATIVE_UNITS
    _native_tens = _KOREAN_NATIVE_TENS
    _counters = _KOREAN_COUNTERS
    _numeric_token_pattern = regex.compile(
        r"(?<![\w\p{M}.,:/+-])\d+(?![\p{M}A-Za-z0-9_:/+-]|[.,](?=\d))"
    )
    _KRW_NUMBER_TEXT = r"(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
    _KRW_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
        rf"(?P<sign_before>[+\-−]?)(?:"
        rf"(?P<symbol>[₩￦])\s*(?P<sign_after>[+\-−]?)\s*"
        rf"(?P<symbol_amount>{_KRW_NUMBER_TEXT})|"
        rf"(?P<prefix_code>(?i:KRW))\s*(?P<code_sign>[+\-−]?)\s*"
        rf"(?P<prefix_amount>{_KRW_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_KRW_NUMBER_TEXT})\s*(?P<suffix_code>(?i:KRW))|"
        rf"(?P<unit_amount>{_KRW_NUMBER_TEXT})\s*(?P<unit>원))"
        rf"(?:원)?"
        rf"(?![\p{{Latin}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})"
    )
    _KPW_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
        rf"(?P<sign_before>[+\-−]?)KPW\s*(?P<sign_after>[+\-−]?)\s*"
        rf"(?P<integer>{_KRW_NUMBER_TEXT})(?:\.(?P<fraction>\p{{Nd}}{{1,2}}))?"
        rf"(?![\p{{Latin}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _USD_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
        rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>(?i:USD|US\$|CAD|CA\$))\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_integer>{_KRW_NUMBER_TEXT})"
        rf"(?:\.(?P<prefix_fraction>\p{{Nd}}{{1,2}}))?|"
        rf"(?P<suffix_integer>{_KRW_NUMBER_TEXT})"
        rf"(?:\.(?P<suffix_fraction>\p{{Nd}}{{1,2}}))?\s*"
        rf"(?P<suffix>(?i:USD|US\$|CAD|CA\$)))"
        rf"(?![\p{{Latin}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})"
    )
    _JPY_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
        rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>(?i:JPY))\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_integer>{_KRW_NUMBER_TEXT})|"
        rf"(?P<suffix_integer>{_KRW_NUMBER_TEXT})\s*(?P<suffix>(?i:JPY)))"
        rf"(?![\p{{Latin}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})"
    )
    _UNSUPPORTED_KRW_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?\s*(?:(?:KRW|[₩￦])\s*[+\-−]?\s*"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*KRW|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*원)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_USD_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:"
        rf"[+\-−]?(?i:USD|US\$|CAD|CA\$)\s*[+\-−]?\s*\p{{Nd}}+"
        rf"(?:[.,:/+\-−]\p{{Nd}}+)*|"
        rf"[+\-−]?\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*\s*(?i:USD|US\$|CAD|CA\$))"
        rf"(?![\p{{Latin}}\p{{M}}\p{{N}}\p{{Pc}}])"
    )
    _UNSUPPORTED_JPY_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:"
        rf"[+\-−]?(?i:JPY)\s*[+\-−]?\s*\p{{Nd}}+"
        rf"(?:[.,:/+\-−]\p{{Nd}}+)*|"
        rf"[+\-−]?\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*\s*(?i:JPY))"
        rf"(?![\p{{Latin}}\p{{M}}\p{{N}}\p{{Pc}}])"
    )
    _UNSUPPORTED_KOREAN_CURRENCY_PATTERN = regex.compile(
        rf"(?:{_UNSUPPORTED_KRW_PATTERN.pattern}|"
        rf"{_UNSUPPORTED_USD_PATTERN.pattern}|"
        rf"{_UNSUPPORTED_JPY_PATTERN.pattern})",
        flags=(
            _UNSUPPORTED_KRW_PATTERN.flags
            | _UNSUPPORTED_USD_PATTERN.flags
            | _UNSUPPORTED_JPY_PATTERN.flags
        ),
    )
    _PERCENT_WITH_PARTICLE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−\p{Sc}\p{Sm}])"
        r"(?P<token>[\-−]?(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
        r"(?:\.\p{Nd}+)?[%％])"
        r"(?P<particle>은|는|이|가|을|를|도|만|의|에|로|에서|까지|이며|인|이다|입니다|예요)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _DECIMAL_WITH_DEGREE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−\p{Sc}\p{Sm}])"
        r"(?P<number>[\-−]?(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
        r"\.\p{Nd}+)"
        r"(?P<unit>도)(?![\p{N}\p{Pc}])"
    )

    def __init__(self) -> None:
        self._native_values = self._build_native_values()
        standalone_values, counted_values = _build_native_forms()
        counter_lookahead = _native_counter_lookahead(self._counters)
        counter_forms = "|".join(
            re.escape(form)
            for form, _ in sorted(
                counted_values.items(), key=lambda item: len(item[0]), reverse=True
            )
        )
        standalone_forms = "|".join(
            re.escape(form)
            for form, value in sorted(
                standalone_values.items(),
                key=lambda item: len(item[0]),
                reverse=True,
            )
            if value >= 5 and form != "열"
        )
        self._native_pattern = regex.compile(
            rf"(?<![\p{{L}}\p{{M}}\p{{N}}])(?:(?P<counted>{counter_forms}){counter_lookahead}|"
            rf"(?P<standalone>{standalone_forms})(?![\p{{L}}\p{{M}}\p{{N}}]))"
        )

    def __call__(self, text: str) -> str:
        """Convert supported Arabic numerals and native Korean number phrases.

        Args:
        text: Text containing Korean cardinal or supported won expressions.

        Returns:
            Text with supported expressions canonicalized to Sino-Korean.
        """
        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text, r"KRW|₩|원|원화|USD|US\$|CAD|CA\$|JPY"
        )
        text = self._replace_kpw_amounts(text)
        text = self._replace_krw_amounts(text)
        text = self._replace_usd_amounts(text)
        text = self._replace_jpy_amounts(text)
        text, protected = self.protect_unsupported_numbers(text)
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._replace_percentages_with_particles(text)
        text = self._replace_decimals_before_degree_unit(text)
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="점",
            negative_word="마이너스",
            percent_words=" 퍼센트",
            grouping_separators=(",",),
            fractional_reading="digits",
            word_separator=" ",
            ambiguous_three_digit_fraction=False,
        )
        text = self._numeric_token_pattern.sub(self._replace, text)

        def replace_native(match: re.Match[str]) -> str:
            form = match.group("counted") or match.group("standalone")
            return self._spell(self._native_values[form])

        text = self._native_pattern.sub(replace_native, text)
        return self.restore_protected_numbers(text, protected)

    def _replace_percentages_with_particles(self, text: str) -> str:
        """Expand percentages before Korean postpositions attached to ``%``."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group("token")
            if not self._is_supported_numeric_expression(token):
                return match.group()
            spoken = BaseNumberNormalizer._replace_decimal_percent_expressions(
                token,
                self._spell,
                max_value=self.max_value,
                decimal_separator=".",
                decimal_word="점",
                negative_word="마이너스",
                percent_words=" 퍼센트",
                grouping_separators=(",",),
                fractional_reading="digits",
                word_separator=" ",
                ambiguous_three_digit_fraction=False,
            )
            return spoken + (match.group("particle") or "")

        return self._PERCENT_WITH_PARTICLE_PATTERN.sub(replace, text)

    def _replace_decimals_before_degree_unit(self, text: str) -> str:
        """Expand decimal temperatures while retaining the Korean unit ``도``."""

        def replace(match: regex.Match[str]) -> str:
            number = match.group("number")
            if not BaseNumberNormalizer._is_supported_decimal_percent_expression(
                number,
                max_value=self.max_value,
                decimal_separators=(".",),
                grouping_separators=(",",),
                ambiguous_three_digit_fraction=False,
            ):
                return match.group()
            spoken = BaseNumberNormalizer._replace_decimal_percent_expressions(
                number,
                self._spell,
                max_value=self.max_value,
                decimal_separator=".",
                decimal_word="점",
                negative_word="마이너스",
                percent_words=" 퍼센트",
                grouping_separators=(",",),
                fractional_reading="digits",
                word_separator=" ",
                ambiguous_three_digit_fraction=False,
            )
            return spoken + match.group("unit")

        return self._DECIMAL_WITH_DEGREE_PATTERN.sub(replace, text)

    @classmethod
    def _parse_krw_amount(cls, token: str) -> tuple[str, int] | None:
        """Parse an explicit or unit-marked whole-won amount."""
        match = cls._KRW_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return None
        signs = (
            match.group("sign_before") or "",
            match.group("sign_after") or "",
            match.group("code_sign") or "",
        )
        if sum(bool(sign) for sign in signs) > 1 or "+" in signs:
            return None
        amount = (
            match.group("symbol_amount")
            or match.group("prefix_amount")
            or match.group("suffix_amount")
            or match.group("unit_amount")
        )
        groups = amount.split(",")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        try:
            digits = "".join(
                str(unicodedata.decimal(char)) for char in amount if char != ","
            )
            value = int(digits)
        except (ValueError, TypeError):
            return None
        if (len(digits) > 1 and digits.startswith("0")) or value > 999_999_999_999:
            return None
        sign = next((sign for sign in signs if sign), "")
        return sign, value

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Check supported Korean decimals, percentages, science, and won."""
        if cls._parse_krw_amount(token) is not None:
            return True
        if cls._is_supported_usd_amount(token):
            return True
        if cls._parse_jpy_amount(token) is not None:
            return True
        if BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(".",),
            grouping_separators=(",",),
            ambiguous_three_digit_fraction=False,
        ):
            return True
        parts = cls._scientific_components(token)
        if parts is None:
            return False
        _, integer_digits, _, _, _ = parts
        return not (len(integer_digits) > 1 and integer_digits.startswith("0"))

    @classmethod
    def _replace_krw_amounts(cls, text: str) -> str:
        """Render whole-won amounts with Sino-Korean numerals and 원."""
        normalizer = cls()

        def replace(match: regex.Match[str]) -> str:
            parsed = cls._parse_krw_amount(match.group())
            if parsed is None:
                return match.group()
            sign, value = parsed
            words = f"{normalizer._spell(value)} 원"
            return f"마이너스 {words}" if sign in {"-", "−"} else words

        return cls._KRW_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _parse_usd_amount(cls, token: str) -> tuple[str, int, int] | None:
        """Parse an explicitly identified USD amount without rounding."""
        match = cls._USD_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return None
        sign_before = match.group("sign_before") or ""
        sign_after = match.group("sign_after") or ""
        if sign_before and sign_after or "+" in (sign_before, sign_after):
            return None
        integer = match.group("prefix_integer") or match.group("suffix_integer")
        groups = integer.split(",")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        digits = "".join(
            str(unicodedata.decimal(char)) for char in integer if char != ","
        )
        if len(digits) > 1 and digits.startswith("0"):
            return None
        value = int(digits)
        if value > 999_999_999_999:
            return None
        fraction = match.group("prefix_fraction") or match.group("suffix_fraction")
        cents = (
            int(
                "".join(str(unicodedata.decimal(char)) for char in fraction).ljust(
                    2, "0"
                )
            )
            if fraction is not None
            else 0
        )
        sign = sign_before or sign_after
        return sign, value, cents

    @classmethod
    def _is_supported_usd_amount(cls, token: str) -> bool:
        """Check a complete, explicitly identified USD amount."""
        return cls._parse_usd_amount(token) is not None

    @classmethod
    def _parse_jpy_amount(cls, token: str) -> tuple[str, int] | None:
        """Parse an explicitly identified whole-yen amount."""
        match = cls._JPY_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return None
        sign_before = match.group("sign_before") or ""
        sign_after = match.group("sign_after") or ""
        if sign_before and sign_after or "+" in (sign_before, sign_after):
            return None
        integer = match.group("prefix_integer") or match.group("suffix_integer")
        groups = integer.split(",")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        digits = "".join(
            str(unicodedata.decimal(char)) for char in integer if char != ","
        )
        if len(digits) > 1 and digits.startswith("0"):
            return None
        value = int(digits)
        if value > 999_999_999_999:
            return None
        return sign_before or sign_after, value

    @classmethod
    def _replace_jpy_amounts(cls, text: str) -> str:
        """Render explicitly coded Japanese-yen whole-unit amounts."""
        normalizer = cls()

        def replace(match: regex.Match[str]) -> str:
            parsed = cls._parse_jpy_amount(match.group())
            if parsed is None:
                return match.group()
            sign, value = parsed
            words = f"{normalizer._spell(value)} 엔"
            return f"마이너스 {words}" if sign in {"-", "−"} else words

        return cls._JPY_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_usd_amounts(cls, text: str) -> str:
        """Render explicit USD amounts using Korean dollar and cent terms."""
        normalizer = cls()

        def replace(match: regex.Match[str]) -> str:
            parsed = cls._parse_usd_amount(match.group())
            if parsed is None:
                return match.group()
            sign, dollars, cents = parsed
            currency = match.group("prefix") or match.group("suffix")
            currency_name = (
                "캐나다 달러" if currency.upper() in {"CAD", "CA$"} else "미국 달러"
            )
            words = f"{normalizer._spell(dollars)} {currency_name}"
            if cents:
                words += f" {normalizer._spell(cents)} 센트"
            if sign in {"-", "−"}:
                words = "마이너스 " + words
            return words

        return cls._USD_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_kpw_amounts(cls, text: str) -> str:
        """Render explicit KPW values using won and chon (전) units."""
        normalizer = cls()

        def replace(match: regex.Match[str]) -> str:
            signs = (match.group("sign_before"), match.group("sign_after"))
            if sum(bool(sign) for sign in signs) > 1 or "+" in signs:
                return match.group()
            sign = next((sign for sign in signs if sign), "")
            integer = match.group("integer")
            groups = integer.split(",")
            if len(groups) > 1 and (
                not 1 <= len(groups[0]) <= 3
                or any(len(group) != 3 for group in groups[1:])
            ):
                return match.group()
            digits = "".join(
                str(unicodedata.decimal(char)) for char in integer if char != ","
            )
            if len(digits) > 1 and digits.startswith("0"):
                return match.group()
            value = int(digits)
            if value > 999_999_999_999:
                return match.group()
            words = f"{normalizer._spell(value)} 원"
            fraction = match.group("fraction")
            if fraction is not None:
                fraction_value = int(
                    "".join(str(unicodedata.decimal(char)) for char in fraction).ljust(
                        2, "0"
                    )
                )
                if fraction_value:
                    words += f" {normalizer._spell(fraction_value)} 전"
            return f"마이너스 {words}" if sign in {"-", "−"} else words

        return cls._KPW_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Korean scientific notation using a decimal point."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Protect unsupported expressions while allowing valid science and currency."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_numeric_expression,
            additional_pattern=cls._UNSUPPORTED_KOREAN_CURRENCY_PATTERN,
        )

    @classmethod
    def protect_scientific_expressions(cls, text: str) -> tuple[str, list[str]]:
        """Shield numeric notation from the paired word-to-digit parser."""

        def is_not_scientific(token: str) -> bool:
            return cls._scientific_components(token) is None

        return BaseNumberNormalizer.protect_unsupported_numbers(
            text, supported_pattern=is_not_scientific
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render Korean scientific notation without evaluating the exponent."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return match.group()
        mantissa = self._spell(int(integer_digits))
        if fraction_digits:
            mantissa += " 점 " + " ".join(
                self._digit[int(digit)] for digit in fraction_digits
            )
        if sign in {"-", "−"}:
            mantissa = "마이너스 " + mantissa
        elif sign == "+":
            mantissa = "플러스 " + mantissa
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "마이너스 " + exponent
        elif exponent_sign == "+":
            exponent = "플러스 " + exponent
        return f"{mantissa} 곱하기 십의 {exponent} 제곱"

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        text = match.string
        for position in (match.start() - 1, match.end()):
            if not 0 <= position < len(text):
                continue
            char = text[position]
            if unicodedata.category(char)[0] in {"L", "M", "N"} and not (
                0x1100 <= ord(char) <= 0x11FF
                or 0x3130 <= ord(char) <= 0x318F
                or 0xA960 <= ord(char) <= 0xA97F
                or 0xAC00 <= ord(char) <= 0xD7A3
                or 0xD7B0 <= ord(char) <= 0xD7FF
                or 0x3400 <= ord(char) <= 0x4DBF
                or 0x4E00 <= ord(char) <= 0x9FFF
                or 0xF900 <= ord(char) <= 0xFAFF
                or 0x20000 <= ord(char) <= 0x3134F
            ):
                return match.group()
        return self._spell(value) if value <= self.max_value else match.group()

    @classmethod
    def _build_native_values(cls) -> dict[str, int]:
        return _build_native_values()

    def _under_ten_thousand(self, value: int) -> str:
        words = []
        for position in range(3, -1, -1):
            digit = value // (10**position) % 10
            if digit:
                if digit != 1 or position == 0:
                    words.append(self._digit[digit])
                if position:
                    words.append(self._small_units[position])
        return "".join(words)

    def _spell(self, value: int) -> str:
        if value == 0:
            return "영"
        groups = []
        group_index = 0
        while value:
            group = value % 10_000
            if group:
                if group_index >= len(self._large_units):
                    return str(value)
                number = self._under_ten_thousand(group)
                unit = self._large_units[group_index]
                if group_index == 1 and group == 1:
                    number = ""
                elif group_index > 1 and group == 1:
                    number = "일"
                groups.append(number + unit)
            value //= 10_000
            group_index += 1
        return " ".join(reversed(groups))


class KoreanWordToDigitsNumberNormalizer(WordToDigitsNumberNormalizer):
    """Convert supported Sino-Korean and contextually clear native cardinals.

    Sino-Korean values are parsed by their four-place groups. Native Korean
    cardinals are recognized through 99, with attributive forms required
    before counters (for example, ``한 개``, ``스무 살``, and ``스물두 살``).
    Ambiguous standalone forms are preserved. Decimal, signed, ordinal,
    date/time, and currency phrases are preserved.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest value accepted by the Sino-Korean grammar.
    """

    digits_to_words_normalizer_class = KoreanDigitsToWordsNumberNormalizer
    max_value = KoreanDigitsToWordsNumberNormalizer.max_value
    _digit_values = {digit: value for value, digit in enumerate(_KOREAN_DIGITS)}
    _numeric_characters = frozenset(
        _digit_values | _KOREAN_SMALL_UNITS | _KOREAN_LARGE_UNITS
    )
    _native_values = _build_native_values()
    _native_standalone_values, _native_counted_values = _build_native_forms()
    _ambiguous_native = frozenset(
        form for form, value in _native_standalone_values.items() if value < 5
    ) | {"열"}
    _unsupported_suffixes = (
        "퍼센트",
        "프로",
        "원",
        "달러",
        "유로",
        "파운드",
        "위안",
        "엔",
        "점",
        "분의",
        "번째",
        "째",
    )
    _currency_subunit_particles = (
        "으로",
        "에서",
        "부터",
        "입니다",
        "이었다",
        "이에요",
        "은",
        "이",
        "을",
        "도",
        "만",
        "의",
        "",
    )

    def __init__(self) -> None:
        counter_lookahead = _native_counter_lookahead(_KOREAN_COUNTERS)
        native_forms = "|".join(
            re.escape(form)
            for form in sorted(self._native_counted_values, key=len, reverse=True)
        )
        native_unambiguous = "|".join(
            re.escape(form)
            for form in sorted(
                (
                    form
                    for form in self._native_standalone_values
                    if form not in self._ambiguous_native
                ),
                key=len,
                reverse=True,
            )
        )
        self._native_counted_pattern = regex.compile(
            rf"(?<![\p{{L}}\p{{M}}\p{{N}}])(?P<number>{native_forms}){counter_lookahead}"
        )
        self._native_standalone_pattern = regex.compile(
            rf"(?<![\p{{L}}\p{{M}}\p{{N}}])(?P<number>{native_unambiguous})(?![\p{{L}}\p{{M}}\p{{N}}])"
        )
        # Elliptical item counts such as ``라떼 하나랑 샌드위치 두 개`` do
        # not put a counter after the first native numeral. Recognize the
        # first count only when it is embedded between a preceding noun and a
        # separately spaced coordinated noun; standalone ``하나랑`` remains
        # ambiguous and is left unchanged.
        self._native_coordinated_pattern = re.compile(
            r"(?<![가-힣])(?P<number>하나|둘|셋|넷)(?:이랑|랑)(?=\s+[가-힣])"
        )
        number_chars = "".join(
            re.escape(char) for char in sorted(self._numeric_characters)
        )
        number_expression = rf"(?:\d+|[{number_chars}]+(?:\s+[{number_chars}]+)*)"
        # Date and time numerals have unit suffixes that can also be parsed as
        # Sino-Korean digits (notably 일 in 14일). Shield complete expressions
        # before the cardinal scanners can consume those suffixes.
        month_expression = rf"(?:유월|시월|{number_expression})"
        year_month = rf"{number_expression}\s*년\s*{month_expression}\s*월"
        month_day = rf"{month_expression}\s*월\s*{number_expression}\s*일"
        full_date = rf"{year_month}\s*{number_expression}\s*일"
        self._date_pattern = re.compile(
            rf"(?<![가-힣\d])(?:{full_date}|{year_month}|{month_day})"
        )
        time_prefix = r"(?:(?:오전|오후|새벽|아침|저녁|밤)\s*)?"
        native_hours = "|".join(
            re.escape(form)
            for form, value in sorted(
                self._native_counted_values.items(),
                key=lambda item: len(item[0]),
                reverse=True,
            )
            if value <= 12
        )
        self._time_pattern = re.compile(
            rf"(?<![가-힣]){time_prefix}(?:{native_hours}|{number_expression})\s*시(?!간)"
            rf"(?:\s*(?:{number_expression}\s*분|반))?"
        )

    def _protect_date_and_time_expressions(
        self, text: str
    ) -> tuple[str, dict[str, str]]:
        """Shield sourced Korean date and clock-time expressions as whole spans.

        Args:
            text: Original transcript text.

        Returns:
            Text with date/time spans replaced by private-use markers and a
            mapping from each marker back to its original span.
        """
        matches = sorted(
            (*self._date_pattern.finditer(text), *self._time_pattern.finditer(text)),
            key=lambda match: (match.start(), -match.end()),
        )
        spans: list[tuple[int, int]] = []
        for match in matches:
            if spans and match.start() < spans[-1][1]:
                if match.end() > spans[-1][1]:
                    spans[-1] = (spans[-1][0], match.end())
                continue
            spans.append((match.start(), match.end()))

        protected: dict[str, str] = {}
        occupied = set(text)
        markers = (
            chr(code)
            for start, stop in (
                (0xE000, 0xF900),
                (0xF0000, 0xFFFFE),
                (0x100000, 0x10FFFE),
            )
            for code in range(start, stop)
            if chr(code) not in occupied
        )
        for start, end in reversed(spans):
            try:
                marker = next(markers)
            except StopIteration as error:
                raise ValueError(
                    "no unused private-use characters remain for date/time protection"
                ) from error
            protected[marker] = text[start:end]
            text = text[:start] + marker + text[end:]
        return text, protected

    def _parse_sino(self, word: str) -> int | None:
        """Parse one sourced Sino-Korean cardinal expression."""
        compact = []
        for index, char in enumerate(word):
            if char.isspace():
                if not compact or compact[-1] not in _KOREAN_LARGE_UNITS:
                    return None
                continue
            compact.append(char)
        word = "".join(compact)
        if word == "영":
            return 0
        if not word or "영" in word:
            return None

        total = 0
        section = 0
        number = None
        last_small_unit = 10_000
        last_large_unit = self.max_value * 10
        for index, char in enumerate(word):
            if char in self._digit_values and char != "구":
                if number is not None:
                    return None
                number = self._digit_values[char]
                continue

            if char == "구":
                next_char = word[index + 1] if index + 1 < len(word) else ""
                is_coefficient = next_char in _KOREAN_SMALL_UNITS or next_char in {
                    unit for unit in _KOREAN_LARGE_UNITS if unit != "구"
                }
                is_large_unit = number is not None and not is_coefficient
                if not is_large_unit:
                    if number is not None:
                        return None
                    number = 9
                    continue

            if char in _KOREAN_SMALL_UNITS:
                unit = _KOREAN_SMALL_UNITS[char]
                if unit >= last_small_unit or number == 0:
                    return None
                section += (number if number is not None else 1) * unit
                number = None
                last_small_unit = unit
                continue

            large_unit = _KOREAN_LARGE_UNITS.get(char)
            if large_unit is not None:
                if large_unit >= last_large_unit or section > 9_999 or number == 0:
                    return None
                coefficient = section + (number or 0)
                if coefficient == 0:
                    if total or char != "만":
                        return None
                    coefficient = 1
                total += coefficient * large_unit
                section = 0
                number = None
                last_small_unit = 10_000
                last_large_unit = large_unit
                continue

            if char not in self._digit_values:
                return None
            if number is not None:
                return None
            number = self._digit_values[char]

        value = total + section + (number or 0)
        return value if value <= self.max_value else None

    @staticmethod
    def _is_hangul_syllable(char: str) -> bool:
        return "가" <= char <= "힣"

    @staticmethod
    def _is_unicode_word_character(char: str) -> bool:
        """Return whether a character can continue a Unicode word token."""
        return unicodedata.category(char)[0] in {"L", "M", "N"}

    @classmethod
    def _read_sino_span(cls, text: str, start: int) -> int:
        """Read a compact number, allowing orthographic spaces after 큰수 units."""
        position = start
        while position < len(text) and text[position] in cls._numeric_characters:
            position += 1
        while (
            position < len(text)
            and text[position].isspace()
            and position > start
            and text[position - 1] in _KOREAN_LARGE_UNITS
        ):
            next_position = position
            while next_position < len(text) and text[next_position].isspace():
                next_position += 1
            if (
                next_position >= len(text)
                or text[next_position] not in cls._numeric_characters
            ):
                break
            position = next_position
            while position < len(text) and text[position] in cls._numeric_characters:
                position += 1
        return position

    @classmethod
    def _is_safe_right_boundary(cls, text: str, end: int) -> bool:
        if end == len(text) or not cls._is_unicode_word_character(text[end]):
            return True
        # The additional Sino-only counters disambiguate ``일`` and include
        # compounds such as 개월, whose prefix 개 is also a native counter.
        for counter in (*_KOREAN_COUNTERS, *_KOREAN_ONE_COUNTERS):
            if not text.startswith(counter, end):
                continue
            position = end + len(counter)
            if position == len(text) or not cls._is_unicode_word_character(
                text[position]
            ):
                return True
            for particle in _KOREAN_COUNTER_PARTICLES:
                if not text.startswith(particle, position):
                    continue
                particle_end = position + len(particle)
                if particle_end == len(text) or not cls._is_unicode_word_character(
                    text[particle_end]
                ):
                    return True
        return False

    @classmethod
    def _has_clear_two_counter_context(cls, text: str, end: int) -> bool:
        """Allow ambiguous 이 only before independently attested measure units."""
        position = end
        while position < len(text) and text[position].isspace():
            position += 1
        counter = next(
            (
                item
                for item in _KOREAN_CLEAR_TWO_COUNTERS
                if text.startswith(item, position)
            ),
            None,
        )
        if counter is None:
            return False
        position += len(counter)
        return position == len(text) or not cls._is_unicode_word_character(
            text[position]
        )

    @staticmethod
    def _has_one_counter_context(text: str, end: int) -> bool:
        """Check for a counter that disambiguates standalone Sino-Korean 일."""
        position = end
        while position < len(text) and text[position].isspace():
            position += 1
        return any(
            text.startswith(counter, position) for counter in _KOREAN_ONE_COUNTERS
        )

    @classmethod
    def _has_unsupported_adjacent_symbol(cls, text: str, start: int, end: int) -> bool:
        """Check symbols around a Sino/native span and its attached counter."""
        counter = next(
            (item for item in _KOREAN_COUNTERS if text.startswith(item, end)), None
        )
        context_end = end + len(counter) if counter is not None else end
        return BaseNumberNormalizer._has_adjacent_unsupported_number_symbol_at_offsets(
            text, start, context_end
        ) or BaseNumberNormalizer._has_adjacent_numeric_character(
            text, start, context_end
        )

    @classmethod
    def _unsupported_expression_end(cls, text: str, start: int, end: int) -> int:
        position = end
        while position < len(text) and text[position].isspace():
            position += 1
        if position < len(text) and text[position] in {".", "/", ":", "%", "٪"}:
            position += 1
            while position < len(text) and text[position].isspace():
                position += 1
            if position < len(text) and text[position] in cls._numeric_characters:
                return cls._read_sino_span(text, position)
            return end
        # ``전`` is also the Korean currency subunit (100 jeon = 1 won),
        # but is homographic with the ordinary noun/adverb meaning "before".
        # Treat it as a currency suffix only inside a won expression.
        if text.startswith("전", position) and text[:start].rstrip().endswith("원"):
            particle = next(
                (
                    item
                    for item in cls._currency_subunit_particles
                    if text.startswith(item, position + 1)
                ),
                None,
            )
            particle_end = position + 1 + len(particle or "")
            if particle is not None and (
                particle_end == len(text)
                or not cls._is_hangul_syllable(text[particle_end])
            ):
                return particle_end
        suffix = next(
            (
                item
                for item in cls._unsupported_suffixes
                if text.startswith(item, position)
            ),
            None,
        )
        if suffix is None:
            return end
        position += len(suffix)
        if suffix not in {"점", "분의"}:
            return position
        while position < len(text) and text[position].isspace():
            position += 1
        if position < len(text) and text[position] in cls._numeric_characters:
            return cls._read_sino_span(text, position)
        return position

    def _has_numeric_before_separator(self, text: str, start: int) -> bool:
        """Avoid converting the second half of a written decimal or fraction."""
        preceding = text[:start].rstrip()
        if not preceding:
            return False
        if preceding.endswith(("점", "분의")):
            return True
        if preceding[-1] not in {".", "/", ":", "%", "٪"}:
            return False
        left = preceding[:-1].rstrip()
        if left and left[-1].isdigit():
            return True
        native = self._native_standalone_pattern.search(left)
        if native is not None and native.end() == len(left):
            return True
        for candidate in range(max(0, len(left) - 64), len(left)):
            if left[candidate] not in self._numeric_characters:
                continue
            if candidate and self._is_unicode_word_character(left[candidate - 1]):
                continue
            end = self._read_sino_span(left, candidate)
            if end == len(left) and self._parse_sino(left[candidate:end]) is not None:
                return True
        return False

    def __call__(self, text: str) -> str:
        """Canonicalize supported Korean cardinal expressions to Sino digits.

        Args:
            text: Korean text containing cardinal expressions.

        Returns:
            Text with recognized cardinal spans converted to digits.
        """
        normalized, source_boundaries = self._normalize_hangul_jamo(text)
        converted = self._normalize_precomposed_text(normalized)
        if normalized == text:
            return converted

        # Parsing uses NFC Hangul syllables, but unchanged spans must retain
        # their exact original spelling. Map equal regions in the parser input
        # back to source offsets and use normalized text only for replacements.
        matcher = difflib.SequenceMatcher(a=normalized, b=converted, autojunk=False)
        output = []
        for (
            operation,
            start,
            end,
            converted_start,
            converted_end,
        ) in matcher.get_opcodes():
            if operation == "equal":
                output.append(text[source_boundaries[start] : source_boundaries[end]])
            else:
                output.append(converted[converted_start:converted_end])
        return "".join(output)

    def canonicalize_number_words(self, text: str) -> str:
        """Canonicalize validated native and Sino-Korean number spans.

        Args:
            text: Korean text containing number expressions.

        Returns:
            Text with supported number words rendered using the paired
            Sino-Korean normalizer, while preserving counters and context.
        """
        normalized, source_boundaries = self._normalize_hangul_jamo(text)
        converted = self._normalize_precomposed_text(
            normalized, canonicalize_numbers=True
        )
        if normalized == text:
            return converted

        matcher = difflib.SequenceMatcher(a=normalized, b=converted, autojunk=False)
        output = []
        for (
            operation,
            start,
            end,
            converted_start,
            converted_end,
        ) in matcher.get_opcodes():
            if operation == "equal":
                output.append(text[source_boundaries[start] : source_boundaries[end]])
            else:
                output.append(converted[converted_start:converted_end])
        return "".join(output)

    @staticmethod
    def _normalize_hangul_jamo(text: str) -> tuple[str, list[int]]:
        """Compose decomposed Hangul clusters while retaining source offsets.

        Args:
            text: Original Korean text.

        Returns:
            NFC-normalized Hangul text and a boundary map from its character
            offsets to the corresponding source-text offsets.
        """
        jamo_ranges = ((0x1100, 0x11FF), (0xA960, 0xA97F), (0xD7B0, 0xD7FF))
        if _HANGUL_JAMO_PATTERN.search(text) is None:
            return text, []

        pieces = []
        source_boundaries = [0]
        for match in regex.finditer(r"\X", text):
            cluster = match.group()
            contains_jamo = any(
                lower <= ord(char) <= upper
                for char in cluster
                for lower, upper in jamo_ranges
            )
            normalized = (
                unicodedata.normalize("NFC", cluster) if contains_jamo else cluster
            )
            pieces.append(normalized)
            if normalized == cluster:
                source_boundaries.extend(range(match.start() + 1, match.end() + 1))
            else:
                source_boundaries.extend([match.end()] * len(normalized))
        return "".join(pieces), source_boundaries

    def _normalize_precomposed_text(
        self, text: str, *, canonicalize_numbers: bool = False
    ) -> str:
        """Parse precomposed Korean text using the existing span rules."""

        text, protected = self._protect_date_and_time_expressions(text)
        renderer = (
            self.digits_to_words_normalizer_class() if canonicalize_numbers else None
        )
        canonical_native: dict[str, str] = {}
        occupied = set(text) | set(protected)

        def canonical_marker(value: int, source: str) -> str:
            if renderer is None:
                return str(value)
            canonical = renderer(str(value))
            if regex.search(r"\p{Nd}", canonical):
                return source
            marker_code = 0xF0000
            while chr(marker_code) in occupied:
                marker_code += 1
            marker = chr(marker_code)
            occupied.add(marker)
            canonical_native[marker] = canonical
            record_event(
                "numeric_expression_normalized",
                "korean_word_canonicalization",
                "number_word_canonicalization",
                source,
                canonical,
                reason="Canonicalized a validated Korean number span to Sino-Korean.",
            )
            return marker

        def replace_native(match: re.Match[str]) -> str:
            left = text[: match.start("number")].rstrip()
            if left.endswith(("+", "-", "−", "마이너스", "음수")):
                return match.group("number")
            if self._has_unsupported_adjacent_symbol(
                text, match.start("number"), match.end("number")
            ):
                return match.group("number")
            if self._unsupported_expression_end(
                text, match.start("number"), match.end("number")
            ) > match.end("number"):
                return match.group("number")
            # Render directly to digits. Routing through Sino-Korean words and
            # rescanning them would reinterpret a counted ``해`` (year) as the
            # large-number scale ``해`` when the counter is attached.
            number = match.group("number")
            return canonical_marker(self._native_values[number], number)

        text = self._native_counted_pattern.sub(replace_native, text)
        text = self._native_standalone_pattern.sub(replace_native, text)

        def replace_coordinated_native(match: re.Match[str]) -> str:
            left = text[: match.start("number")].rstrip()
            if not left or not self._is_hangul_syllable(left[-1]):
                return match.group()
            if self._has_unsupported_adjacent_symbol(
                text, match.start("number"), match.end()
            ):
                return match.group()
            particle_start = match.end("number") - match.start()
            number = match.group("number")
            return (
                canonical_marker(self._native_values[number], number)
                + match.group()[particle_start:]
            )

        text = self._native_coordinated_pattern.sub(replace_coordinated_native, text)
        replacements = []
        position = 0
        while position < len(text):
            if text[position] not in self._numeric_characters:
                position += 1
                continue
            start = position
            if start and self._is_unicode_word_character(text[start - 1]):
                position += 1
                continue
            if text[start] == "일":
                # ``일`` is both the Sino-Korean digit one and the day
                # counter. Do not reinterpret it as a new number when it
                # follows a numeric token, as in ``14일`` or ``삼 일``.
                previous_end = len(text[:start].rstrip())
                if previous_end and text[previous_end - 1].isdigit():
                    position += 1
                    continue
                if any(end == previous_end for _, end, _ in replacements):
                    position += 1
                    continue
            end = self._read_sino_span(text, start)
            left = text[:start].rstrip()
            if left.endswith(("+", "-", "−", "마이너스", "음수")):
                position = end
                continue
            if self._has_numeric_before_separator(text, start):
                position = end
                continue
            value = self._parse_sino(text[start:end])
            compact = "".join(text[start:end].split())
            if compact == "이" and not self._has_clear_two_counter_context(text, end):
                position = end
                continue
            if compact in _KOREAN_AMBIGUOUS_SINO_FORMS or (
                compact == "일" and not self._has_one_counter_context(text, end)
            ):
                position = end
                continue
            if value is None or not self._is_safe_right_boundary(text, end):
                position = end if end > start else start + 1
                continue
            if self._has_unsupported_adjacent_symbol(text, start, end):
                position = end
                continue
            unsupported_end = self._unsupported_expression_end(text, start, end)
            if unsupported_end > end:
                position = unsupported_end
                continue
            replacement = canonical_marker(value, text[start:end])
            replacements.append((start, end, replacement))
            position = end

        for start, end, value in reversed(replacements):
            text = text[:start] + value + text[end:]
        for marker, original in protected.items():
            text = text.replace(marker, original)
        for marker, canonical in canonical_native.items():
            text = text.replace(marker, canonical)
        return text
