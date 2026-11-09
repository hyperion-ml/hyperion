"""Eastern Armenian numeric expression normalization.

References:
https://api.nla.am/server/api/core/bitstreams/1d619238-6c2e-483a-9058-18e8c79ee357/content
https://www.learneasternarmenian.com/grammar/cardinal-numbers/
https://vahagnakanch.wordpress.com/wp-content/uploads/2011/04/315_elementary_arme.pdf
https://www.omniglot.com/language/numbers/armenian.htm
https://www.arlis.am/en/acts/200192
https://old.cba.am/am/SitePages/ncbrabanknotescirculated3.aspx
https://unicode.org/cldr/charts/49/summary/hy.html

Supports Eastern Armenian cardinal integers through 999,999,999,999, comma
decimals with one to four fractional digits, negative values, and percentages.
Explicit AMD amounts accept up to two luma digits; explicit USD/US$, EUR/€,
CAD/CA$, and AUD/A$ amounts accept up to two cent digits. Explicit GBP amounts
accept up to two pence digits. Explicit RUB/₽ amounts accept up to two kopek
digits. Compound numbers
from 11–99 are written as one word; fused numeral words for 200–900 are also
accepted. Larger expressions use those hundred forms, compact sub-hundred
forms, and spaced scale groups. Other fused spellings and unsupported numeric
forms are preserved.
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

_ARMENIAN_ONES = {
    "զրո": 0,
    "մեկ": 1,
    "երկու": 2,
    "երեք": 3,
    "չորս": 4,
    "հինգ": 5,
    "վեց": 6,
    "յոթ": 7,
    "ութ": 8,
    "ինը": 9,
}
_ARMENIAN_TEENS = {
    "տասը": 10,
    "տաս": 10,
    "տասնմեկ": 11,
    "տասներկու": 12,
    "տասներեք": 13,
    "տասնչորս": 14,
    "տասնհինգ": 15,
    "տասնվեց": 16,
    "տասնյոթ": 17,
    "տասնութ": 18,
    "տասնինը": 19,
}
_ARMENIAN_TENS = {
    "քսան": 20,
    "երեսուն": 30,
    "քառասուն": 40,
    "հիսուն": 50,
    "վաթսուն": 60,
    "յոթանասուն": 70,
    "ութսուն": 80,
    "իննսուն": 90,
}
_ARMENIAN_UNDER_HUNDRED = {
    **_ARMENIAN_ONES,
    **_ARMENIAN_TEENS,
    **_ARMENIAN_TENS,
    **{
        tens_word + unit_word: tens_value + unit_value
        for tens_word, tens_value in _ARMENIAN_TENS.items()
        for unit_word, unit_value in _ARMENIAN_ONES.items()
        if unit_value > 0
    },
}
# The grammar also attests the contextual allomorph ``ինն`` for nine in
# compounds such as ``հիսունինն``. Do not add bare ``ինն`` as a standalone
# cardinal; it is accepted only as the final unit of a tens compound or next
# to ``հարյուր`` in a larger expression.
_ARMENIAN_UNDER_HUNDRED.update(
    {
        tens_word + "ինն": tens_value + 9
        for tens_word, tens_value in _ARMENIAN_TENS.items()
    }
)
_ARMENIAN_SCALES = {
    "հազար": 1_000,
    "միլիոն": 1_000_000,
    "միլիարդ": 1_000_000_000,
}
_ARMENIAN_FUSED_HUNDREDS = {
    "երկուհարյուր": 200,
    "երեքհարյուր": 300,
    "չորսհարյուր": 400,
    "հինգհարյուր": 500,
    "վեցհարյուր": 600,
    "յոթհարյուր": 700,
    "ութհարյուր": 800,
    "իննհարյուր": 900,
}


class ArmenianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Eastern Armenian cardinals and marked ordinals.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _GROUPED_INTEGER = r"(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
    _RICH_NUMBER_PATTERN = BaseNumberNormalizer._decimal_percent_expression_pattern(
        (",",), (" ", "\u00a0", "\u202f"), allow_positive_sign=True
    )
    _ARITHMETIC_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])[+\-−]?{_GROUPED_INTEGER}"
        r"(?:,\p{Nd}+)?(?:\s*[%％])?"
        rf"(?:\s*\+\s*[+\-−]?{_GROUPED_INTEGER}(?:,\p{{Nd}}+)?(?:\s*[%％])?|"
        rf"\s+[\-−]\s+{_GROUPED_INTEGER}(?:,\p{{Nd}}+)?(?:\s*[%％])?|"
        rf"[\-−](?=\p{{Nd}}){_GROUPED_INTEGER}(?:,\p{{Nd}}+)?(?:\s*[%％])?|"
        rf"\s*[*/×÷]\s*[+\-−]?{_GROUPED_INTEGER}(?:,\p{{Nd}}+)?(?:\s*[%％])?)+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _ORDINAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<value>\p{Nd}+)-(?P<suffix>ին|րդ)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _ORDINAL_IRREGULAR = {
        1: "առաջին",
        2: "երկրորդ",
        3: "երրորդ",
        4: "չորրորդ",
        10: "տասներորդ",
    }
    _CURRENCY_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])(?P<sign>[+\-−]?)(?:"
        rf"(?P<prefix>֏|AMD|USD|US\$|EUR|€|CAD|CA\$|AUD|A\$|RUB|₽)\s*(?P<prefix_sign>[+\-−]?)"
        rf"(?P<prefix_amount>{_GROUPED_INTEGER}(?:,\p{{Nd}}{{1,2}})?)|"
        rf"(?P<suffix_amount>{_GROUPED_INTEGER}(?:,\p{{Nd}}{{1,2}})?)"
        r"\s*(?P<suffix>AMD|֏|USD|US\$|EUR|€|CAD|CA\$|AUD|A\$|RUB|₽))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _CURRENCY_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])(?P<sign>[+\-−]?)(?:"
        rf"(?:֏|AMD|USD|US\$|EUR|€|CAD|CA\$|AUD|A\$|RUB|₽)\s*[+\-−]?\s*{_GROUPED_INTEGER}(?:,\p{{Nd}}+)?|"
        rf"{_GROUPED_INTEGER}(?:,\p{{Nd}}+)?\s*(?:AMD|֏|USD|US\$|EUR|€|CAD|CA\$|AUD|A\$|RUB|₽))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _GBP_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])(?P<sign>[+\-−]?)(?:"
        rf"(?P<prefix>GBP)\s*(?P<prefix_sign>[+\-−]?)"
        rf"(?P<prefix_amount>{_GROUPED_INTEGER}(?:[.,]\p{{Nd}}{{1,2}})?)|"
        rf"(?P<suffix_amount>{_GROUPED_INTEGER}(?:[.,]\p{{Nd}}{{1,2}})?)"
        r"\s*(?P<suffix>GBP))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _GBP_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])(?P<sign>[+\-−]?)(?:"
        rf"GBP\s*[+\-−]?\s*{_GROUPED_INTEGER}(?:[.,]\p{{Nd}}+)?|"
        rf"{_GROUPED_INTEGER}(?:[.,]\p{{Nd}}+)?\s*GBP)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _DECIMAL_DENOMINATORS = {
        1: "տասնորդական",
        2: "հարյուրերորդական",
        3: "հազարերորդական",
        4: "տասհազարերորդական",
    }
    _ones = ("զրո", "մեկ", "երկու", "երեք", "չորս", "հինգ", "վեց", "յոթ", "ութ", "ինը")
    _teens = (
        "տասը",
        "տասնմեկ",
        "տասներկու",
        "տասներեք",
        "տասնչորս",
        "տասնհինգ",
        "տասնվեց",
        "տասնյոթ",
        "տասնութ",
        "տասնինը",
    )
    _tens = (
        "",
        "",
        "քսան",
        "երեսուն",
        "քառասուն",
        "հիսուն",
        "վաթսուն",
        "յոթանասուն",
        "ութսուն",
        "իննսուն",
    )
    _hundreds = (
        "",
        "հարյուր",
        "երկու հարյուր",
        "երեք հարյուր",
        "չորս հարյուր",
        "հինգ հարյուր",
        "վեց հարյուր",
        "յոթ հարյուր",
        "ութ հարյուր",
        "ինը հարյուր",
    )
    _scales = (
        (1_000_000_000, "միլիարդ"),
        (1_000_000, "միլիոն"),
        (1_000, "հազար"),
    )

    def __call__(self, text: str) -> str:
        """Convert supported Armenian cardinals, ordinals, and numeric expressions.

        Args:
            text: Text containing cardinal integer expressions.

        Returns:
            Text with supported numeric expressions spelled in Eastern Armenian.
        """
        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text, r"AMD|֏|դրամ|USD|US\$|EUR|€|CAD|CA\$|AUD|A\$|RUB|₽|GBP"
        )
        text = self._ORDINAL_PATTERN.sub(self._replace_ordinal, text)
        text, protected = self.protect_unsupported_numbers(text)
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._replace_currency_amounts(text)
        text = self._replace_decimal_and_percentages(text)
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _replace_ordinal(cls, match: regex.Match[str]) -> str:
        """Render explicitly marked Eastern Armenian ordinals through 100."""
        digits = match.group("value")
        if len(digits) > 1 and unicodedata.decimal(digits[0]) == 0:
            return match.group()
        value = cls._integer_value(digits)
        suffix = match.group("suffix")
        if suffix == "ին":
            return cls._ORDINAL_IRREGULAR[1] if value == 1 else match.group()
        if not 2 <= value <= 100:
            return match.group()
        if value in cls._ORDINAL_IRREGULAR:
            return cls._ORDINAL_IRREGULAR[value]
        cardinal = cls()._spell(value)
        return cardinal + "երորդ"

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Preserve unsupported number forms through Armenian text cleanup."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_rich_number,
            additional_pattern=regex.compile(
                rf"(?:{cls._CURRENCY_CANDIDATE_PATTERN.pattern}|"
                rf"{cls._GBP_CANDIDATE_PATTERN.pattern}|"
                rf"{cls._ARITHMETIC_PATTERN.pattern})",
                flags=cls._CURRENCY_CANDIDATE_PATTERN.flags
                | cls._GBP_CANDIDATE_PATTERN.flags
                | cls._ARITHMETIC_PATTERN.flags,
            ),
        )

    @classmethod
    def _is_supported_rich_number(cls, token: str) -> bool:
        scientific = cls._scientific_components(token)
        if scientific is not None:
            _, integer_digits, fraction_digits, _, _ = scientific
            return (
                not (len(integer_digits) > 1 and integer_digits.startswith("0"))
                and len(fraction_digits) <= 4
            )
        currency = cls._CURRENCY_PATTERN.fullmatch(token)
        if currency is not None:
            return cls._is_supported_currency(currency)
        gbp = cls._GBP_AMOUNT_PATTERN.fullmatch(token)
        if gbp is not None:
            return cls._is_supported_currency(gbp)
        match = cls._RICH_NUMBER_PATTERN.fullmatch(token)
        return (
            match is not None
            and (match.group("fraction") is None or len(match.group("fraction")) <= 4)
            and BaseNumberNormalizer._is_supported_decimal_percent_expression(
                token,
                max_value=cls.max_value,
                decimal_separators=(",",),
                grouping_separators=(" ", "\u00a0", "\u202f"),
                ambiguous_three_digit_fraction=False,
                allow_positive_sign=True,
            )
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Armenian scientific notation without evaluating the power."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Read a scientific literal using Armenian mathematical terminology."""
        original = match.group()
        parts = self._scientific_components(original)
        if parts is None or not self._is_supported_rich_number(original):
            return original
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        mantissa = self._spell(self._integer_value(integer_digits))
        if fraction_digits:
            numerator = self._spell(self._integer_value(fraction_digits))
            denominator = self._DECIMAL_DENOMINATORS[len(fraction_digits)]
            mantissa += f" ամբողջ {numerator} {denominator}"
        if sign in {"-", "−"}:
            mantissa = "մինուս " + mantissa
        elif sign == "+":
            mantissa = "պլյուս " + mantissa

        exponent = self._spell(self._integer_value(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "մինուս " + exponent
        elif exponent_sign == "+":
            exponent = "պլյուս " + exponent
        # Armenian math sources attest multiplication by 10 to a signed power;
        # this wording supplies a stable scoring form, not a unique reading.
        return f"{mantissa} անգամ տասը բարձրացրած {exponent} աստիճան"

    def _replace_decimal_and_percentages(self, text: str) -> str:
        """Render decimals with the Armenian place-name denominator convention."""
        pattern = BaseNumberNormalizer._decimal_percent_expression_pattern(
            (",",), (" ", "\u00a0", "\u202f"), allow_positive_sign=True
        )

        def replace(match: regex.Match[str]) -> str:
            original = match.group()
            if not self._is_supported_rich_number(original):
                return original
            integer_text = regex.sub(r"[ \u00a0\u202f]", "", match.group("integer"))
            integer = self._integer_value(integer_text)
            words = self._spell(integer)
            fraction = match.group("fraction")
            if fraction is not None:
                digits = "".join(str(unicodedata.decimal(char)) for char in fraction)
                numerator = self._spell(self._integer_value(digits))
                denominator = self._DECIMAL_DENOMINATORS[len(digits)]
                words += f" ամբողջ {numerator} {denominator}"
            if match.group("percent"):
                words += " տոկոս"
            if match.group("sign") in {"-", "−"}:
                words = f"մինուս {words}"
            elif match.group("sign") == "+":
                words = f"պլյուս {words}"
            return words

        return pattern.sub(replace, text)

    @staticmethod
    def _integer_value(digits: str) -> int:
        return int("".join(str(unicodedata.decimal(char)) for char in digits))

    def _replace_currency_amounts(self, text: str) -> str:
        """Render explicitly identified supported Armenian currency amounts."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_currency(match):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            currency = (match.group("prefix") or match.group("suffix")).upper()
            separator = "." if currency == "GBP" and "." in amount else ","
            integer_text, decimal_mark, fraction = amount.partition(separator)
            integer = self._integer_value(
                regex.sub(r"[ \u00a0\u202f]", "", integer_text)
            )
            if currency in {"AMD", "֏"}:
                words = f"{self._spell(integer)} դրամ"
                if decimal_mark:
                    luma = self._integer_value(fraction.ljust(2, "0"))
                    words += f" {self._spell(luma)} լումա"
            elif currency == "GBP":
                words = f"{self._spell(integer)} ֆունտ ստեռլինգ"
                if decimal_mark:
                    pence = self._integer_value(fraction.ljust(2, "0"))
                    words += f" եւ {self._spell(pence)} պենս"
            elif currency in {"RUB", "₽"}:
                words = f"{self._spell(integer)} ռուսական ռուբլի"
                if decimal_mark:
                    kopeks = self._integer_value(fraction.ljust(2, "0"))
                    words += f" {self._spell(kopeks)} կոպեկ"
            else:
                currency_name = {
                    "USD": "ԱՄՆ դոլար",
                    "US$": "ԱՄՆ դոլար",
                    "EUR": "եվրո",
                    "€": "եվրո",
                    "CAD": "կանադական դոլար",
                    "CA$": "կանադական դոլար",
                    "AUD": "ավստրալիական դոլար",
                    "A$": "ավստրալիական դոլար",
                    "RUB": "ռուսական ռուբլի",
                    "₽": "ռուսական ռուբլի",
                }[currency]
                words = f"{self._spell(integer)} {currency_name}"
                if decimal_mark:
                    cents = self._integer_value(fraction.ljust(2, "0"))
                    words += f" {self._spell(cents)} ցենտ"
            sign = match.group("sign") or match.group("prefix_sign") or ""
            if sign in {"-", "−"}:
                return f"մինուս {words}"
            return f"պլյուս {words}" if sign == "+" else words

        text = self._CURRENCY_PATTERN.sub(replace, text)
        return self._GBP_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_currency(cls, match: regex.Match[str]) -> bool:
        if match.group("sign") and match.group("prefix_sign"):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        currency = (match.group("prefix") or match.group("suffix")).upper()
        separator = "." if currency == "GBP" and "." in amount else ","
        integer_text, _, fraction = amount.partition(separator)
        groups = regex.split(r"[ \u00a0\u202f]", integer_text)
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return False
        integer_digits = "".join(groups)
        if len(integer_digits) > 1 and unicodedata.decimal(integer_digits[0]) == 0:
            return False
        try:
            return (
                cls._integer_value(integer_digits) <= cls.max_value
                and len(fraction) <= 2
            )
        except ValueError:
            return False

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 10:
            return self._ones[value]
        if value < 20:
            return self._teens[value - 10]
        tens, ones = divmod(value, 10)
        return self._tens[tens] + (self._ones[ones] if ones else "")

    def _under_thousand(self, value: int) -> str:
        if value < 100:
            return self._under_hundred(value)
        hundreds, remainder = divmod(value, 100)
        parts = [self._hundreds[hundreds]]
        if remainder:
            parts.append(self._under_hundred(remainder))
        return " ".join(parts)

    def _spell(self, value: int) -> str:
        if value == 0:
            return self._ones[0]
        parts = []
        for divisor, scale in self._scales:
            group, value = divmod(value, divisor)
            if group:
                prefix = self._under_thousand(group)
                parts.append((prefix + " " if group != 1 else "") + scale)
        if value:
            parts.append(self._under_thousand(value))
        return " ".join(parts)


class ArmenianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert sourced Eastern Armenian cardinal expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = ArmenianDigitsToWordsNumberNormalizer
    max_value = ArmenianDigitsToWordsNumberNormalizer.max_value

    # Independent source-backed vocabulary and composition rules. Armenian
    # compounds tens directly with units. Fused 200–900 forms are independently
    # attested; their following remainder remains a separate number word.
    _ones = _ARMENIAN_ONES
    _under_hundred = _ARMENIAN_UNDER_HUNDRED
    _fused_hundreds = _ARMENIAN_FUSED_HUNDREDS
    _scale_values = _ARMENIAN_SCALES
    _number_words = (
        set(_under_hundred)
        | set(_fused_hundreds)
        | set(_scale_values)
        | {"հարյուր", "ինն"}
    )
    _unsupported_number_context_words = frozenset(
        {
            "առաջին",
            "երկրորդ",
            "երրորդ",
            "չորրորդ",
            "հինգերորդ",
            "վեցերորդ",
            "յոթերորդ",
            "ութերորդ",
            "իններորդ",
            "տասներորդ",
            "քսաներորդ",
        }
    )

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int, end: int
    ) -> tuple[int, int] | None:
        """Parse a spaced hundred group and a compact value below 100."""
        if start >= end:
            return None
        word = words[start]
        if word in cls._fused_hundreds:
            value = cls._fused_hundreds[word]
            index = start + 1
        elif word == "հարյուր":
            value = 100
            index = start + 1
        elif (
            start + 1 < end
            and (
                (words[start] in cls._ones and cls._ones[words[start]] >= 2)
                or words[start] == "ինն"
            )
            and words[start + 1] == "հարյուր"
        ):
            coefficient = 9 if words[start] == "ինն" else cls._ones[words[start]]
            value = coefficient * 100
            index = start + 2
        else:
            if end - start != 1:
                return None
            parsed = cls._under_hundred.get(word)
            return None if parsed is None else (parsed, end)

        if index == end:
            return value, end
        if end - index != 1:
            return None
        remainder = cls._under_hundred.get(words[index])
        if remainder is None and words[index] == "ինն":
            remainder = 9
        if remainder is None or remainder == 0:
            return None
        return value + remainder, end

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse descending Armenian cardinal groups without crossing text."""
        end = start
        while end < len(words) and cls._is_number_word(words[end]):
            end += 1
        if end == start:
            return None

        total = 0
        cursor = start
        previous_scale = cls.max_value + 1
        found_scale = False
        for marker in range(start, end):
            scale = cls._scale_values.get(words[marker])
            if scale is None:
                continue
            if scale >= previous_scale:
                return None
            if marker == cursor:
                if found_scale:
                    return None
                coefficient = 1
            else:
                group = cls._parse_under_thousand(words, cursor, marker)
                if group is None or group[1] != marker or group[0] == 0:
                    return None
                coefficient = group[0]
            total += coefficient * scale
            cursor = marker + 1
            previous_scale = scale
            found_scale = True

        if cursor < end:
            remainder = cls._parse_under_thousand(words, cursor, end)
            if remainder is None or remainder[1] != end:
                return None
            if found_scale and remainder[0] == 0:
                return None
            total += remainder[0]
        elif not found_scale:
            group = cls._parse_under_thousand(words, start, end)
            if group is None or group[1] != end:
                return None
            total = group[0]

        # Bare ``մեկ`` also functions as an indefinite determiner.
        if end - start == 1 and words[start] == "մեկ":
            return None
        if total > cls.max_value:
            return None
        return total, end
