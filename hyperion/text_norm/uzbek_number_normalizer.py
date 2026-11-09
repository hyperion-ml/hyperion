"""Uzbek numeric-expression normalization with Latin/Cyrillic output.

Sources:
https://www.turkolog.ist/uzbek/Uzbek_plural_and_numbers.pdf
https://www.uzbekcha.app/phrases/numbers-1-10/
https://www.omniglot.com/language/numbers/uzbek.htm
https://edarslik.uz/algebra7/mavzu/m9.htm
https://uzfor.net/53325-cheksiz-raqamli-aniq-qoshish-by-arey.html
https://www.turkolog.ist/uzbek/Uzbek_plural_and_numbers.pdf

Supports nonnegative cardinal integers through one trillion. Digits and
recognized Uzbek number-word expressions are emitted in one configured script.
The reverse renderer also handles sourced comma decimals, negative values,
percentages, explicitly marked UZS/soʻm, USD, AFN, and TJS amounts. AFN
supports whole units only; TJS supports somoniy and diram amounts with up to
two decimal places. Currency is never inferred from Uzbek alone.
Scientific notation with a normalized 1-to-10 mantissa and an integer
exponent from -99 through 99 is read as a multiplier followed by a power of
ten; other forms remain unchanged.
"""

import re

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)

_UZBEK_LATIN = (
    "nol",
    "bir",
    "ikki",
    "uch",
    "toʻrt",
    "besh",
    "olti",
    "yetti",
    "sakkiz",
    "toʻqqiz",
    "oʻn",
    "yigirma",
    "oʻttiz",
    "qirq",
    "ellik",
    "oltmish",
    "yetmish",
    "sakson",
    "toʻqson",
    "yuz",
    "ming",
    "million",
    "milliard",
    "trillion",
)
_UZBEK_CYRILLIC = (
    "ноль",
    "бир",
    "икки",
    "уч",
    "тўрт",
    "беш",
    "олти",
    "етти",
    "саккиз",
    "тўққиз",
    "ўн",
    "йигирма",
    "ўттиз",
    "қирқ",
    "эллик",
    "олтмиш",
    "етмиш",
    "саксон",
    "тўқсон",
    "юз",
    "минг",
    "миллион",
    "миллиард",
    "триллион",
)
_UZBEK_VALUES = dict(zip(_UZBEK_LATIN[1:10], range(1, 10)))
_UZBEK_VALUES.update(dict(zip(_UZBEK_CYRILLIC[1:10], range(1, 10))))
for value, latin, cyrillic in zip(
    range(10, 100, 10), _UZBEK_LATIN[10:19], _UZBEK_CYRILLIC[10:19]
):
    _UZBEK_VALUES[latin] = value
    _UZBEK_VALUES[cyrillic] = value
_UZBEK_SCALES = {
    **dict(
        zip(
            _UZBEK_LATIN[19:], (100, 1_000, 1_000_000, 1_000_000_000, 1_000_000_000_000)
        )
    ),
    **dict(
        zip(
            _UZBEK_CYRILLIC[19:],
            (100, 1_000, 1_000_000, 1_000_000_000, 1_000_000_000_000),
        )
    ),
}
_UZBEK_ZERO_FORMS = {"nol", "ноль", "нол"}
_UZBEK_APOSTROPHE_FORMS = str.maketrans(
    {"'": "ʻ", "’": "ʻ", "ʼ": "ʻ", "‘": "ʻ", "`": "ʻ", "ʻ": "ʻ"}
)
_UZBEK_NUMBER_WORDS = set(_UZBEK_VALUES) | set(_UZBEK_SCALES) | _UZBEK_ZERO_FORMS
_UZBEK_IMPLICIT_ONE_SCALES = {1_000, 1_000_000, 1_000_000_000}
_UZBEK_CONTEXT_MARKERS = {
    "butun",
    "chorak",
    "foiz",
    "manfiy",
    "minus",
    "nuqta",
    "vergul",
    "yarim",
    "soat",
    "соат",
    "yanvar",
    "январ",
    "янв",
    "fevral",
    "феврал",
    "фев",
    "mart",
    "март",
    "мар",
    "aprel",
    "апрел",
    "апр",
    "may",
    "май",
    "iyun",
    "июн",
    "iyul",
    "июл",
    "avgust",
    "август",
    "sentabr",
    "сентябр",
    "сен",
    "oktabr",
    "октабр",
    "окт",
    "noyabr",
    "ноябр",
    "ноя",
    "dekabr",
    "декабр",
    "дек",
    # Unsupported signs and numeric constructions are protected in either
    # script. Duration units such as ``дақиқа`` remain eligible cardinals.
    "ярим",
    "бутун",
    "фоиз",
    "манфий",
    "минус",
    "нуқта",
    "вергул",
}
_UZBEK_COUNTED_FORMS = {
    f"{word}{suffix}" for word in _UZBEK_NUMBER_WORDS for suffix in ("ta", "та")
}
_UZBEK_COUNTED_FORMS.add("bitta")
_UZBEK_COUNTED_FORMS.add("битта")
_UZBEK_NUMBER_SUFFIXES = (
    "dan",
    "den",
    "tan",
    "ten",
    "ning",
    "ni",
    "ga",
    "da",
    "ta",
    "дан",
    "ден",
    "тан",
    "тен",
    "нинг",
    "ни",
    "га",
    "да",
    "та",
)


def _uzbek_pattern_word(word: str) -> str:
    """Build a pattern accepting Uzbek apostrophe variants in one number word."""
    return "".join(r"[ʻ'’ʼ‘`]" if char == "ʻ" else re.escape(char) for char in word)


def _is_uzbek_context_marker(word: str) -> bool:
    """Recognize a listed unsupported-number context and its case suffixes."""
    return word in _UZBEK_CONTEXT_MARKERS or any(
        word.endswith(suffix) and word[: -len(suffix)] in _UZBEK_CONTEXT_MARKERS
        for suffix in _UZBEK_NUMBER_SUFFIXES
    )


class UzbekDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Normalize Uzbek cardinals and numeric expressions in either script.

    Attributes:
        script: Output script, either ``latin`` or ``cyrillic``.
        max_value: Largest supported cardinal integer.
        _DECIMAL_DENOMINATORS: Place-value terms used in Uzbek decimal readings.
    """

    max_value = 1_000_000_000_000
    _latin = _UZBEK_LATIN
    _cyrillic = _UZBEK_CYRILLIC
    _values = _UZBEK_VALUES
    _scales = _UZBEK_SCALES
    _zero_forms = _UZBEK_ZERO_FORMS
    _apostrophe_forms = _UZBEK_APOSTROPHE_FORMS
    _DECIMAL_PERCENT_PATTERN = BaseNumberNormalizer._decimal_percent_expression_pattern(
        (",",), allow_positive_sign=True
    )
    _UZS_WORD = r"(?:so[ʻ'’ʼ‘`]m|сўм)"
    _TIYIN_WORD = r"(?:tiyin|тийин)"
    _UZS_AMOUNT = r"(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)(?:,\d{1,2})?"
    _UZS_CURRENCY_PATTERN = regex.compile(
        rf"(?i)(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])"
        rf"(?P<sign>[+\-−]?)(?:(?P<prefix>UZS|{_UZS_WORD})\s*"
        rf"(?P<prefix_amount>{_UZS_AMOUNT})|"
        rf"(?P<suffix_amount>{_UZS_AMOUNT})\s*"
        rf"(?P<suffix>UZS|{_UZS_WORD}))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\d)"
    )
    _UZS_CURRENCY_CANDIDATE_PATTERN = regex.compile(
        rf"(?i)(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])[+\-−]?"
        rf"(?:(?:UZS|{_UZS_WORD})\s*)?\d[\d., \u00a0\u202f]*"
        rf"\s*(?:UZS|{_UZS_WORD}|{_TIYIN_WORD})"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
    )
    # USD is accepted only by its unambiguous ISO code. A bare dollar sign
    # does not identify which dollar currency the speaker intends.
    _USD_AMOUNT = r"(?:\d+)(?:[,.]\d{1,2})?"
    _USD_CURRENCY_PATTERN = regex.compile(
        rf"(?i)(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,+])"
        rf"(?P<sign>[+\-−]?)(?:(?P<prefix>USD)\s*"
        rf"(?P<prefix_amount>{_USD_AMOUNT})|"
        rf"(?P<suffix_amount>{_USD_AMOUNT})\s*(?P<suffix>USD))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\d)"
    )
    _USD_CURRENCY_CANDIDATE_PATTERN = regex.compile(
        rf"(?i)(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,+])[+\-−]?"
        rf"(?:USD\s*\d[\d., \u00a0\u202f]*|"
        rf"\d[\d., \u00a0\u202f]*\s*USD)"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
    )
    # Uzbek is spoken in Afghanistan and Tajikistan as well as Uzbekistan.
    # AFN decimals stay protected because an Uzbek minor-unit reading is not
    # validated; TJS comma decimals have an independently attested diram form.
    _REGIONAL_CURRENCY_AMOUNT = (
        r"(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)(?:,\d{1,2})?"
    )
    _AFGONIY_WORD = r"(?:afg[ʻ'’ʼ‘`]oniy|афғоний)"
    _SOMONIY_WORD = r"(?:somoniy|сомоний)"
    _REGIONAL_CURRENCY_PATTERN = regex.compile(
        rf"(?i)(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,+])"
        rf"(?P<sign>[+\-−]?)(?:(?P<prefix>AFN|TJS|{_AFGONIY_WORD}|{_SOMONIY_WORD})\s*"
        rf"(?P<prefix_amount>{_REGIONAL_CURRENCY_AMOUNT})|"
        rf"(?P<suffix_amount>{_REGIONAL_CURRENCY_AMOUNT})\s*"
        rf"(?P<suffix>AFN|TJS|{_AFGONIY_WORD}|{_SOMONIY_WORD}))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\d)"
    )
    _REGIONAL_CURRENCY_CANDIDATE_PATTERN = regex.compile(
        r"(?i)(?<![\p{L}\p{M}\p{N}\p{Pc}.,+])[+\-−]?"
        rf"(?:(?:AFN|TJS|{_AFGONIY_WORD}|{_SOMONIY_WORD})\s*[+\-−]?\s*"
        rf"\d[\d., \u00a0\u202f]*|\d[\d., \u00a0\u202f]*\s*"
        rf"(?:AFN|TJS|{_AFGONIY_WORD}|{_SOMONIY_WORD}))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _ARITHMETIC_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"\s*(?:\+|−|-|×|x|X|÷|/)\s*"
        r"[+\-−]?(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _DECIMAL_DENOMINATORS = {
        "latin": ("oʻndan", "yuzdan", "mingdan", "oʻn mingdan", "yuz mingdan"),
        "cyrillic": ("ўндан", "юздан", "мингдан", "ўн мингдан", "юз мингдан"),
    }
    _ORDINALS_0_19 = {
        "latin": (
            "nolinchi",
            "birinchi",
            "ikkinchi",
            "uchinchi",
            "toʻrtinchi",
            "beshinchi",
            "oltinchi",
            "yettinchi",
            "sakkizinchi",
            "toʻqqizinchi",
            "oʻninchi",
            "oʻn birinchi",
            "oʻn ikkinchi",
            "oʻn uchinchi",
            "oʻn toʻrtinchi",
            "oʻn beshinchi",
            "oʻn oltinchi",
            "oʻn yettinchi",
            "oʻn sakkizinchi",
            "oʻn toʻqqizinchi",
        ),
        "cyrillic": (
            "нолинчи",
            "биринчи",
            "иккинчи",
            "учинчи",
            "тўртинчи",
            "бешинчи",
            "олтинчи",
            "еттинчи",
            "саккизинчи",
            "тўққизинчи",
            "ўнинчи",
            "ўн биринчи",
            "ўн иккинчи",
            "ўн учинчи",
            "ўн тўртинчи",
            "ўн бешинчи",
            "ўн олтинчи",
            "ўн еттинчи",
            "ўн саккизинчи",
            "ўн тўққизинчи",
        ),
    }
    _ORDINAL_TENS = {
        "latin": (
            "",
            "",
            "yigirmanchi",
            "oʻttizinchi",
            "qirqinchi",
            "elliginchi",
            "oltmishinchi",
            "yetmishinchi",
            "saksoninchi",
            "toʻqsoninchi",
        ),
        "cyrillic": (
            "",
            "",
            "йигирманчи",
            "ўттизинчи",
            "қирқинчи",
            "эллигинчи",
            "олтмишинчи",
            "етмишинчи",
            "саксонинчи",
            "тўқсонинчи",
        ),
    }

    _word_pattern = re.compile(
        r"(?<!\w)(?:"
        + "|".join(
            _uzbek_pattern_word(word)
            for word in sorted(
                set(_values) | set(_scales) | _zero_forms, key=len, reverse=True
            )
        )
        + r")(?:\s+(?:"
        + "|".join(
            _uzbek_pattern_word(word)
            for word in sorted(
                set(_values) | set(_scales) | _zero_forms, key=len, reverse=True
            )
        )
        + r"))*(?!\w)",
        re.IGNORECASE,
    )

    def __init__(self, script: str = "latin") -> None:
        if script not in {"latin", "cyrillic"}:
            raise ValueError("script must be 'latin' or 'cyrillic'")
        self.script = script

    def __call__(self, text: str) -> str:
        """Expand supported numeric tokens and canonicalize number words.

        Args:
            text: Uzbek text containing numbers in either script.

        Returns:
            Text with recognized cardinal expressions in the configured script.
        """
        text, originals = self.protect_unsupported_numbers(text)
        text = self._replace_uzs_amounts(text)
        text = self._replace_usd_amounts(text)
        text = self._replace_regional_currency_amounts(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._replace_decimals_and_percentages(text)
        text = self._unicode_sub(
            r"(?<![\w.,:/+-])\d+(?![\w:/+-]|[.,](?=\d))",
            self._replace_digits,
            text,
        )
        text = self._word_pattern.sub(self._replace_words, text)
        return BaseNumberNormalizer.restore_protected_numbers(text, originals)

    def protect_unsupported_numbers(self, text: str) -> tuple[str, list[str]]:
        """Keep unsupported formats intact while allowing Uzbek conventions."""

        def is_supported(token: str) -> bool:
            scientific = self._scientific_components(token)
            if scientific is not None:
                return True
            currency_token = (
                token[:-1] if token.endswith((".", "!", "?", ";", ":")) else token
            )
            currency = self._UZS_CURRENCY_PATTERN.fullmatch(currency_token)
            if currency is not None:
                amount = currency.group("prefix_amount") or currency.group(
                    "suffix_amount"
                )
                return self._parse_uzs_amount(amount) is not None
            currency = self._USD_CURRENCY_PATTERN.fullmatch(currency_token)
            if currency is not None:
                amount = currency.group("prefix_amount") or currency.group(
                    "suffix_amount"
                )
                return self._parse_usd_amount(amount) is not None
            currency = self._REGIONAL_CURRENCY_PATTERN.fullmatch(currency_token)
            if currency is not None:
                amount = currency.group("prefix_amount") or currency.group(
                    "suffix_amount"
                )
                parsed = self._parse_regional_currency_amount(amount)
                currency_name = currency.group("prefix") or currency.group("suffix")
                is_afn = currency_name.upper() == "AFN" or regex.fullmatch(
                    self._AFGONIY_WORD, currency_name, flags=regex.IGNORECASE
                )
                return parsed is not None and (not is_afn or isinstance(parsed, int))
            match = self._DECIMAL_PERCENT_PATTERN.fullmatch(token)
            if match is None:
                return False
            fraction = match.group("fraction")
            integer = match.group("integer")
            if fraction is not None and len(fraction) > 5:
                return False
            return (
                not (len(integer) > 1 and integer.startswith("0"))
                and int(integer) <= self.max_value
            )

        additional = regex.compile(
            rf"(?:{self._UZS_CURRENCY_CANDIDATE_PATTERN.pattern}|"
            rf"{self._USD_CURRENCY_CANDIDATE_PATTERN.pattern}|"
            rf"{self._REGIONAL_CURRENCY_CANDIDATE_PATTERN.pattern}|"
            rf"{self._ARITHMETIC_CANDIDATE_PATTERN.pattern}|"
            rf"(?i:(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
            rf"[+\-−]?\s*(?:UZS|{self._UZS_WORD})\s*"
            rf"\d[\d., \u00a0\u202f]*(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])))"
        )
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text, supported_pattern=is_supported, additional_pattern=additional
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Uzbek comma-decimal scientific notation within bounds."""
        parts = BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )
        if parts is None:
            return None
        sign, integer, fraction, exponent_sign, exponent = parts
        exponent_value = int(exponent)
        mantissa_integer = int(integer)
        if not 1 <= mantissa_integer < 10 or len(fraction) > 5:
            return None
        if exponent_value > 99:
            return None
        return sign, integer, fraction, exponent_sign, exponent

    def _ordinal_exponent(self, exponent: int) -> str:
        """Render a sourced Uzbek ordinal for a bounded power exponent."""
        forms = self._ORDINALS_0_19[self.script]
        if exponent < 20:
            return forms[exponent]
        tens, units = divmod(exponent, 10)
        if units == 0:
            return self._ORDINAL_TENS[self.script][tens]
        tens_word = self._word(tens + 9)
        return f"{tens_word} {forms[units]}"

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render normalized Uzbek scientific notation without evaluation."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent_digits = parts
        mantissa = self._spell(int(integer))
        if fraction:
            denominator = self._DECIMAL_DENOMINATORS[self.script][len(fraction) - 1]
            whole_word = "butun" if self.script == "latin" else "бутун"
            mantissa += f" {whole_word} {denominator} {self._spell(int(fraction))}"
        words = (
            "koʻpaytirilgan oʻnning"
            if self.script == "latin"
            else "кўпайтирилган ўннинг"
        )
        degree = "darajasi" if self.script == "latin" else "даражаси"
        exponent = int(exponent_digits)
        positive = "musbat" if self.script == "latin" else "мусбат"
        ordinal = self._ordinal_exponent(exponent)
        if exponent_sign in {"-", "−"}:
            minus = "minus" if self.script == "latin" else "минус"
            ordinal = f"{minus} {ordinal}"
        elif exponent_sign == "+":
            ordinal = f"{positive} {ordinal}"
        if sign in {"-", "−"}:
            minus = "minus" if self.script == "latin" else "минус"
            mantissa = f"{minus} {mantissa}"
        elif sign == "+":
            mantissa = f"{positive} {mantissa}"
        return f"{mantissa} {words} {ordinal} {degree}"

    @staticmethod
    def _parse_regional_currency_amount(amount: str) -> int | tuple[int, int] | None:
        """Parse a regional-currency amount with Uzbek grouping."""
        integer, separator, fraction = amount.partition(",")
        groups = re.split(r"[. \u00a0\u202f]", amount)
        if separator:
            groups = re.split(r"[. \u00a0\u202f]", integer)
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        if any(not group.isdigit() for group in groups):
            return None
        digits = "".join(groups)
        if len(digits) > 1 and digits.startswith("0"):
            return None
        value = int(digits)
        if value > UzbekDigitsToWordsNumberNormalizer.max_value:
            return None
        if separator:
            if len(fraction) > 2 or not fraction.isdigit():
                return None
            return value, int(fraction.ljust(2, "0"))
        return value

    def _replace_regional_currency_amounts(self, text: str) -> str:
        """Spell explicitly identified AFN and TJS amounts."""
        sign_word = "minus" if self.script == "latin" else "минус"

        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            parsed = self._parse_regional_currency_amount(amount)
            if parsed is None:
                return match.group()
            currency = match.group("prefix") or match.group("suffix")
            is_afn = currency.upper() == "AFN" or regex.fullmatch(
                self._AFGONIY_WORD, currency, flags=regex.IGNORECASE
            )
            afghani = "afgʻoniy" if self.script == "latin" else "афғоний"
            somoni = "somoniy" if self.script == "latin" else "сомоний"
            diram = "diram" if self.script == "latin" else "дирам"
            if is_afn:
                if not isinstance(parsed, int):
                    return match.group()
                words = f"{self._spell(parsed)} {afghani}"
            else:
                major, minor = parsed if isinstance(parsed, tuple) else (parsed, 0)
                words = f"{self._spell(major)} {somoni}"
                if minor:
                    words += f" {self._spell(minor)} {diram}"
            if match.group("sign") in {"-", "−"}:
                words = f"{sign_word} {words}"
            elif match.group("sign") == "+":
                positive_word = "musbat" if self.script == "latin" else "мусбат"
                words = f"{positive_word} {words}"
            return words

        return self._REGIONAL_CURRENCY_PATTERN.sub(replace, text)

    @staticmethod
    def _parse_uzs_amount(amount: str) -> tuple[int, int] | None:
        """Parse an explicitly marked amount into exact soʻm and tiyin."""
        integer, comma, fraction = amount.partition(",")
        if len(fraction) > 2 or (len(integer) > 1 and integer.startswith("0")):
            return None
        if re.fullmatch(r"\d{1,3}(?:[. \u00a0\u202f]\d{3})+", integer):
            integer = re.sub(r"[. \u00a0\u202f]", "", integer)
        elif not integer.isdigit():
            return None
        major = int(integer)
        if major > UzbekDigitsToWordsNumberNormalizer.max_value:
            return None
        minor = int(fraction.ljust(2, "0")) if comma else 0
        return major, minor

    def _replace_uzs_amounts(self, text: str) -> str:
        """Render explicit UZS/soʻm amounts with the sourced tiyin scale."""
        currency_word = "soʻm" if self.script == "latin" else "сўм"
        tiyin_word = "tiyin" if self.script == "latin" else "тийин"
        sign_word = "minus" if self.script == "latin" else "минус"
        positive_word = "musbat" if self.script == "latin" else "мусбат"

        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            parsed = self._parse_uzs_amount(amount)
            if parsed is None:
                return match.group()
            major, minor = parsed
            major_words = self._spell(major)
            if 1_000 <= major < 1_000_000:
                # Financial amount writing retains ``bir`` before ``ming``.
                major_words = f"{self._word(1)} {major_words}"
            parts = [major_words, currency_word]
            if minor:
                parts.extend((self._spell(minor), tiyin_word))
            if match.group("sign") in {"-", "−"}:
                parts.insert(0, sign_word)
            elif match.group("sign") == "+":
                parts.insert(0, positive_word)
            return " ".join(parts)

        return self._UZS_CURRENCY_PATTERN.sub(replace, text)

    @staticmethod
    def _parse_usd_amount(amount: str) -> tuple[int, int] | None:
        """Parse an explicitly identified USD amount without rounding."""
        match = re.fullmatch(r"(\d+)(?:([,.])(\d{1,2}))?", amount)
        if match is None:
            return None
        integer, separator, fraction = match.groups()
        if len(integer) > 1 and integer.startswith("0"):
            return None
        major = int(integer)
        if major > UzbekDigitsToWordsNumberNormalizer.max_value:
            return None
        minor = int(fraction.ljust(2, "0")) if separator else 0
        return major, minor

    def _replace_usd_amounts(self, text: str) -> str:
        """Render explicit USD amounts using attested Uzbek dollar wording."""
        dollar_word = "dollar" if self.script == "latin" else "доллар"
        cent_word = "senti" if self.script == "latin" else "сенти"
        joiner = "-u" if self.script == "latin" else "-у"
        sign_word = "minus" if self.script == "latin" else "минус"
        positive_word = "musbat" if self.script == "latin" else "мусбат"

        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            parsed = self._parse_usd_amount(amount)
            if parsed is None:
                return match.group()
            major, minor = parsed
            parts = []
            if major:
                parts.extend((self._spell(major), dollar_word))
            if minor:
                if major:
                    parts[-1] += joiner
                parts.extend((self._spell(minor), cent_word))
            if not parts:
                parts.extend((self._spell(0), dollar_word))
            if match.group("sign") in {"-", "−"}:
                parts.insert(0, sign_word)
            elif match.group("sign") == "+":
                parts.insert(0, positive_word)
            return " ".join(parts)

        return self._USD_CURRENCY_PATTERN.sub(replace, text)

    def _replace_decimals_and_percentages(self, text: str) -> str:
        """Render Uzbek decimals as whole plus named fractional place value."""
        denominators = self._DECIMAL_DENOMINATORS[self.script]
        whole_word = "butun" if self.script == "latin" else "бутун"
        minus_word = "minus" if self.script == "latin" else "минус"
        positive_word = "musbat" if self.script == "latin" else "мусбат"
        percent_word = "foiz" if self.script == "latin" else "фоиз"

        def replace(match: regex.Match[str]) -> str:
            original = match.group()
            integer = match.group("integer")
            fraction = match.group("fraction")
            if fraction is not None and len(fraction) > len(denominators):
                return original
            if len(integer) > 1 and integer.startswith("0"):
                return original
            integer_value = int(integer)
            if integer_value > self.max_value:
                return original
            words = self._spell(integer_value)
            if fraction is not None:
                fractional_value = int(fraction)
                words += (
                    f" {whole_word} {denominators[len(fraction) - 1]} "
                    f"{self._spell(fractional_value)}"
                )
            if match.group("percent"):
                words += f" {percent_word}"
            if match.group("sign") in {"-", "−"}:
                words = f"{minus_word} {words}"
            elif match.group("sign") == "+":
                words = f"{positive_word} {words}"
            return words

        return self._DECIMAL_PERCENT_PATTERN.sub(replace, text)

    def _replace_digits(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _replace_words(self, match: re.Match[str]) -> str:
        if self._has_unsupported_word_context(match):
            return match.group()
        words = [
            word.lower().translate(self._apostrophe_forms)
            for word in match.group().split()
        ]
        # ``bir`` is also an indefinite article. Without a numeric compound
        # or other reliable context, preserve it in either script rather than
        # rewriting ordinary text to the configured output script.
        if words in (["bir"], ["бир"], ["yuz"], ["юз"]):
            return match.group()
        if any(word in self._zero_forms for word in words):
            return self._word(0) if len(words) == 1 else match.group()
        total = current = 0
        for word in words:
            if word in self._scales:
                scale = self._scales[word]
                if scale == 100:
                    current = max(current, 1) * scale
                else:
                    total += max(current, 1) * scale
                    current = 0
            elif word in self._values:
                current += self._values[word]
            else:
                return match.group()
        value = total + current
        if value > self.max_value:
            return match.group()
        normalized_words = " ".join(words)
        accepted = {
            self._spell(value, "latin"),
            self._spell(value, "cyrillic"),
        }
        if 100 <= value < 1_000 and normalized_words in {
            "bir " + self._spell(value, "latin"),
            "бир " + self._spell(value, "cyrillic"),
        }:
            accepted.add(normalized_words)
        if normalized_words not in accepted:
            return match.group()
        return self._spell(value)

    @staticmethod
    def _has_unsupported_word_context(match: re.Match[str]) -> bool:
        """Keep number words embedded in unsupported contexts unchanged."""
        text = match.string
        before = list(regex.finditer(r"[\p{L}\p{M}]+", text[: match.start()]))
        after = list(regex.finditer(r"[\p{L}\p{M}]+", text[match.end() :]))
        previous = None
        following = None
        if before:
            previous_match = before[-1]
            gap = text[previous_match.end() : match.start()]
            if not BaseNumberNormalizer._contains_sentence_boundary(gap):
                previous = previous_match.group().lower()
        if after:
            following_match = after[0]
            gap = text[match.end() : match.end() + following_match.start()]
            if not BaseNumberNormalizer._contains_sentence_boundary(gap):
                following = following_match.group().lower()
        return (previous is not None and _is_uzbek_context_marker(previous)) or (
            following is not None and _is_uzbek_context_marker(following)
        )

    def _word(self, index: int, script: str | None = None) -> str:
        script = script or self.script
        words = self._latin if script == "latin" else self._cyrillic
        return words[index]

    def _under_thousand(self, value: int, script: str | None = None) -> str:
        words = []
        hundreds, value = divmod(value, 100)
        if hundreds:
            if hundreds > 1:
                words.append(self._word(hundreds, script))
            words.append(self._word(19, script))
        tens, ones = divmod(value, 10)
        if tens:
            words.append(self._word(tens + 9, script))
        if ones:
            words.append(self._word(ones, script))
        return " ".join(words)

    def _spell(self, value: int, script: str | None = None) -> str:
        script = script or self.script
        if value == 0:
            return self._word(0, script)
        if value == self.max_value:
            return f"{self._word(1, script)} {self._word(23, script)}"
        groups = []
        scales = ((1_000_000_000, 22), (1_000_000, 21), (1_000, 20))
        for divisor, scale_word in scales:
            group, value = divmod(value, divisor)
            if group:
                prefix = self._under_thousand(group, script)
                if group == 1 and divisor == 1_000:
                    prefix = ""
                elif group == 1:
                    prefix = self._word(1, script)
                groups.append(
                    " ".join(
                        part
                        for part in (prefix, self._word(scale_word, script))
                        if part
                    )
                )
        if value:
            groups.append(self._under_thousand(value, script))
        return " ".join(groups)


class UzbekWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Uzbek cardinal integers in Latin or Cyrillic script.

    Attributes:
        script: Configured script retained for consistency with the paired renderer.
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        digits_to_words_normalizer: Configured paired renderer.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = UzbekDigitsToWordsNumberNormalizer
    _zero_words = frozenset({"nol", "нол", "ноль"})
    max_value = UzbekDigitsToWordsNumberNormalizer.max_value
    script = "latin"
    _WORD_PATTERN = regex.compile(r"[\p{L}\p{M}]+(?:['’ʼ‘`ʻ][\p{L}\p{M}]+)*")

    def __init__(self, script: str = "latin") -> None:
        """Initialize a parser accepting both scripts with configured options.

        Args:
            script: Canonical paired-renderer script, ``latin`` or ``cyrillic``.
        """
        if script not in {"latin", "cyrillic"}:
            raise ValueError("script must be 'latin' or 'cyrillic'")
        self.script = script
        self.digits_to_words_normalizer = self.digits_to_words_normalizer_class(
            script=script
        )

    @classmethod
    def _normalize_word(cls, word: str) -> str:
        """Normalize Unicode and Uzbek Latin apostrophe variants."""
        return super()._normalize_word(word).translate(_UZBEK_APOSTROPHE_FORMS)

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in _UZBEK_NUMBER_WORDS

    @classmethod
    def _is_inflected_number_word(cls, word: str) -> bool:
        """Detect common case/count suffixes that need separate parsing rules."""
        return any(
            word.endswith(suffix) and word[: -len(suffix)] in _UZBEK_NUMBER_WORDS
            for suffix in _UZBEK_NUMBER_SUFFIXES
        )

    @classmethod
    def _is_context_marker(cls, word: str) -> bool:
        """Recognize unsupported numeric context words with common suffixes."""
        return _is_uzbek_context_marker(word)

    @classmethod
    def _accept_number_span_at(cls, words: list[str], start: int) -> bool:
        """Reject a context marker at the candidate start itself."""
        return start < len(words) and not cls._is_context_marker(words[start])

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        """Apply Uzbek context rules only to tokens in the same sentence."""
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False

        previous = cls._previous_word_in_sentence(text, matches, start)
        following = cls._following_word_in_sentence(text, matches, end)
        if end - start == 1 and words[start] in {"yuz", "юз"}:
            # ``yuz/юз`` means both "hundred" and "face". Convert it only
            # when another number word makes the cardinal reading clear.
            if following not in _UZBEK_NUMBER_WORDS:
                return False
        if previous is not None and (
            cls._is_context_marker(previous) or cls._is_inflected_number_word(previous)
        ):
            return False
        if following is not None and (
            cls._is_context_marker(following)
            or following in _UZBEK_COUNTED_FORMS
            or cls._is_inflected_number_word(following)
        ):
            return False
        if (
            start >= 2
            and words[start - 2] == "soat"
            and cls._tokens_share_sentence(text, matches, start - 2, start)
        ):
            return False

        # ``bir`` is a determiner as well as a cardinal. Convert it only when
        # the next number word composes with it, or when a comma clearly
        # separates it from another cardinal in a list. A one-token noun
        # phrase such as ``bir kishi`` remains ambiguous and is preserved.
        if words[start] in {"bir", "бир"}:
            starts_compound = (
                start + 1 < len(words)
                and cls._is_number_word(words[start + 1])
                and cls._tokens_share_sentence(text, matches, start, start + 1)
            )
            precedes_list_item = False
            if start + 1 < len(matches) and cls._is_number_word(
                cls._normalize_word(matches[start + 1].group())
            ):
                gap = text[matches[start].end() : matches[start + 1].start()]
                precedes_list_item = re.fullmatch(r"\s*,\s*", gap) is not None

            follows_list_item = False
            if start > 0 and cls._is_number_word(
                cls._normalize_word(matches[start - 1].group())
            ):
                gap = text[matches[start - 1].end() : matches[start].start()]
                follows_list_item = re.fullmatch(r"\s*,\s*", gap) is not None and (
                    cls._following_word_in_sentence(text, matches, start + 1) is None
                    or precedes_list_item
                )

            if follows_list_item or precedes_list_item:
                return True
            return starts_compound
        return True

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        """Avoid consuming cardinal prefixes of Uzbek ordinals and -ta forms."""
        next_word = cls._following_word_in_sentence(text, matches, end)
        if next_word is not None:
            if (
                next_word.endswith(("inchi", "nchi"))
                or cls._is_context_marker(next_word)
                or cls._is_inflected_number_word(next_word)
            ):
                return False
            if next_word in _UZBEK_COUNTED_FORMS:
                return False
        return True

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        word = words[start]
        if word in _UZBEK_ZERO_FORMS:
            return 0, start + 1
        value = _UZBEK_VALUES.get(word)
        if value is None or value >= 100:
            return None
        if (value == 10 or 20 <= value <= 90) and start + 1 < len(words):
            unit = _UZBEK_VALUES.get(words[start + 1])
            if unit is not None and 1 <= unit <= 9:
                return value + unit, start + 2
        return value, start + 1

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        index = start
        if words[index] in {"yuz", "юз"}:
            value = 100
            index += 1
        elif (
            index + 1 < len(words)
            and _UZBEK_VALUES.get(words[index], 0) in range(1, 10)
            and words[index + 1] in {"yuz", "юз"}
        ):
            value = _UZBEK_VALUES[words[index]] * 100
            index += 2
        else:
            return cls._parse_under_hundred(words, start)

        remainder = cls._parse_under_hundred(words, index)
        if remainder is None:
            return value, index
        remainder_value, end = remainder
        if not 1 <= remainder_value <= 99:
            return None
        return value + remainder_value, end

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words) or not cls._is_number_word(words[start]):
            return None
        if words[start] in _UZBEK_ZERO_FORMS:
            return 0, start + 1

        total = 0
        previous_scale = cls.max_value + 1
        consumed_scale = False
        index = start
        while index < len(words):
            if words[index] in _UZBEK_SCALES and _UZBEK_SCALES[words[index]] > 100:
                scale = _UZBEK_SCALES[words[index]]
                if (
                    scale <= 100
                    or scale not in _UZBEK_IMPLICIT_ONE_SCALES
                    or scale >= previous_scale
                ):
                    return None
                coefficient = 1
                index += 1
            else:
                group = cls._parse_under_thousand(words, index)
                if group is None:
                    return None
                coefficient, group_end = group
                if group_end < len(words) and words[group_end] in _UZBEK_SCALES:
                    scale = _UZBEK_SCALES[words[group_end]]
                    if scale <= 100 or scale >= previous_scale:
                        return None
                    if not 1 <= coefficient <= 999:
                        return None
                    total += coefficient * scale
                    previous_scale = scale
                    index = group_end + 1
                    consumed_scale = True
                    continue
                if consumed_scale:
                    total += coefficient
                    return (total, group_end) if total <= cls.max_value else None
                return coefficient, group_end

            total += coefficient * scale
            previous_scale = scale
            consumed_scale = True

        if not consumed_scale or total > cls.max_value:
            return None
        return total, index
