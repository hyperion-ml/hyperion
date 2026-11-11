"""Khmer cardinal and numeric-expression normalization.

The canonical forms follow modern decimal Khmer counting. Historical Khmer
numerals, ordinals, and dialect-specific large-number constructions are not
expanded.
"""

import re
import unicodedata
from functools import lru_cache

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    CharacterToDigitsNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
)

# Decimal, sign, and currency wording follows the Khmer text-normalization
# examples in CodeC-Khmer TTS Technology and the KhmerSpeech toolkit. Currency
# matching requires an explicit code or riel marker; bare ``$`` is ambiguous.
# Khmer financial reports attest million/billion currency compounds such as
# ``លានដុល្លារ`` and ``ប៊ីលានដុល្លារអាមេរិក``:
# https://www.cgcc.com.kh/wp-content/uploads/2025/11/Factsheet-as-of-31-October-2025_KH.pdf
# https://m.freshnews.com.kh/business/379609-2025-03-11-07-51-42
_KHMER_MONEY_AMOUNT = r"(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)(?:\.\p{Nd}+)?"
_KHMER_CURRENCY_PATTERN = regex.compile(
    rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
    rf"(?P<sign_before>[+\-−]?)(?:"
    rf"(?P<prefix>(?i:USD|KHR)|US\$)\s*"
    rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_KHMER_MONEY_AMOUNT})|"
    rf"(?P<suffix_amount>{_KHMER_MONEY_AMOUNT})\s*"
    rf"(?P<suffix>(?i:USD|KHR)|US\$|៛|រៀល))"
    rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})"
)
_KHMER_SCALE_WORD = (
    r"(?:thousands?|millions?|billions?|trillions?|quadrillions?|quintillions?|"
    r"sextillions?|septillions?|octillions?|nonillions?|decillions?|លាន|ប៊ីលាន)"
)
_KHMER_SCALED_CURRENCY_PATTERN = regex.compile(
    rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/])(?P<sign_before>[+\-−]?)(?:(?P<prefix>(?i:USD|KHR)|US\$)\s*"
    rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_KHMER_MONEY_AMOUNT})\s*"
    rf"(?P<prefix_scale>{_KHMER_SCALE_WORD})|"
    rf"(?P<suffix_amount>{_KHMER_MONEY_AMOUNT})\s*(?P<suffix_scale>{_KHMER_SCALE_WORD})\s*"
    rf"(?P<suffix>(?i:USD|KHR)|US\$))"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})"
)
_KHMER_UNSUPPORTED_CURRENCY_PATTERN = regex.compile(
    rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
    rf"[+\-−]?(?:(?:USD|KHR|US\$|\$|៛)\s*[+\-−]?\s*"
    rf"\p{{Nd}}+(?:[.,]\p{{Nd}}+)*|"
    rf"\p{{Nd}}+(?:[.,]\p{{Nd}}+)*\s*(?:USD|KHR|US\$|\$|៛|រៀល))"
    rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])",
    flags=regex.IGNORECASE,
)
_KHMER_CURRENCY_CANDIDATE_PATTERN = regex.compile(
    rf"(?:{_KHMER_UNSUPPORTED_CURRENCY_PATTERN.pattern}|"
    rf"{_KHMER_SCALED_CURRENCY_PATTERN.pattern}"
    rf"(?:\s+\p{{Nd}}+(?:[.,:/]\p{{Nd}}+)*)*)",
    flags=_KHMER_UNSUPPORTED_CURRENCY_PATTERN.flags,
)
_KHMER_SCIENTIFIC_CANDIDATE_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
    r"[+\-−]?(?:\p{Nd}+(?:\.\p{Nd}+)?|\.\p{Nd}+)"
    r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^|\*\*)[+\-−]?\p{Nd}+)"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}%‰٪؉؊\p{Sc}]|[.,:/+\-−]\p{Nd})"
)

_KHMER_SMALL = (
    "សូន្យ",
    "មួយ",
    "ពីរ",
    "បី",
    "បួន",
    "ប្រាំ",
    "ប្រាំមួយ",
    "ប្រាំពីរ",
    "ប្រាំបី",
    "ប្រាំបួន",
)
_KHMER_TENS = {
    10: "ដប់",
    20: "ម្ភៃ",
    30: "សាមសិប",
    40: "សែសិប",
    50: "ហាសិប",
    60: "ហុកសិប",
    70: "ចិតសិប",
    80: "ប៉ែតសិប",
    90: "កៅសិប",
}
_KHMER_SCALES = (
    (10_000_000, "កោដិ"),
    (1_000_000, "លាន"),
    (100_000, "សែន"),
    (10_000, "ម៉ឺន"),
    (1_000, "ពាន់"),
    (100, "រយ"),
)
_KHMER_CANONICAL_SCALES = (
    (1_000_000_000, "ប៊ីលាន"),
    (1_000_000, "លាន"),
    (100_000, "សែន"),
    (10_000, "ម៉ឺន"),
    (1_000, "ពាន់"),
    (100, "រយ"),
)


class KhmerDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Khmer cardinals, decimals, signs, percentages, and currencies.

    Attributes:
        max_value: Largest supported cardinal value (999,999,999,999).
    """

    max_value = 999_999_999_999
    _small = _KHMER_SMALL
    _tens = _KHMER_TENS
    _scales = _KHMER_CANONICAL_SCALES
    _digits = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN

    def __call__(self, text: str) -> str:
        """Expand supported Khmer numbers and preserve unsupported formats.

        Args:
            text: Text containing ASCII or Khmer digit tokens.

        Returns:
            Text with supported integers written in Khmer.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = self._replace_scaled_currency_amounts(text)
        text = self._replace_currency_amounts(text)
        text = self._replace_scientific_percentages(text)
        text = self._replace_scientific_expressions(text, self._replace_scientific)
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="ចុច",
            negative_word="ដក",
            percent_words=" ភាគរយ",
            grouping_separators=(",",),
            fractional_reading="digits",
            word_separator=" ",
            ambiguous_three_digit_fraction=False,
        )
        text = BaseNumberNormalizer._replace_standalone_cardinal_digits(
            text, self._replace
        )
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Shield unsupported currency forms and numeric expressions."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_numeric_expression,
            additional_pattern=_KHMER_CURRENCY_CANDIDATE_PATTERN,
        )

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Validate locale-formatted Khmer decimals, signs, and percentages."""
        scaled_currency = _KHMER_SCALED_CURRENCY_PATTERN.fullmatch(token)
        if scaled_currency is not None:
            return cls._parse_scaled_currency(scaled_currency) is not None
        if cls._is_supported_currency_amount(token):
            return True
        if cls._is_supported_scientific_percentage(token):
            return True
        if _KHMER_SCIENTIFIC_CANDIDATE_PATTERN.fullmatch(token) is not None:
            components = cls._parse_scientific_components(
                token, decimal_separator=".", max_value=cls.max_value
            )
            if components is None:
                return False
            sign, integer, fraction, _, _ = components
            # Scientific notation uses a normalized mantissa in [1, 10).
            # Explicit positive signs are not part of the canonical style.
            return (
                sign != "+"
                and integer in {"1", "2", "3", "4", "5", "6", "7", "8", "9"}
                and bool(integer or fraction)
            )
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(".",),
            grouping_separators=(",",),
            ambiguous_three_digit_fraction=False,
        )

    @classmethod
    def _is_supported_scientific_percentage(cls, token: str) -> bool:
        """Validate a Khmer scientific percentage with the normal mantissa rule."""
        match = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
        return match is not None and cls._is_supported_numeric_expression(
            match.group("number")
        )

    def _replace_scientific_percentages(self, text: str) -> str:
        """Append Khmer ``ភាគរយ`` to a validated scientific reading."""
        return BaseNumberNormalizer._replace_scientific_percent_expressions(
            text,
            self._is_supported_scientific_percentage,
            self._render_scientific_token,
            " ភាគរយ",
        )

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render validated scientific notation using Khmer power wording."""
        return self._render_scientific_token(match.group())

    def _render_scientific_token(self, token: str) -> str:
        """Render scientific notation without an attached percent marker."""
        components = self._parse_scientific_components(
            token, decimal_separator=".", max_value=self.max_value
        )
        if components is None:
            return token
        sign, integer, fraction, exponent_sign, exponent = components
        if sign == "+" or integer not in {str(value) for value in range(1, 10)}:
            return token
        mantissa = self._spell(int(integer))
        if fraction:
            mantissa += " ចុច " + " ".join(
                self._small[int(digit)] for digit in fraction
            )
        exponent_words = self._spell(int(exponent))
        if exponent_sign in {"-", "−"}:
            exponent_words = "ដក " + exponent_words
        words = f"{mantissa} គុណ ដប់ ស្វ័យគុណ {exponent_words}"
        if sign in {"-", "−"}:
            words = "ដក " + words
        return words

    @classmethod
    def _is_supported_currency_amount(cls, token: str) -> bool:
        """Validate explicitly marked USD or whole-KHR amount syntax."""
        match = _KHMER_CURRENCY_PATTERN.fullmatch(token)
        if match is None:
            return False
        before = match.group("sign_before") or ""
        after = match.group("sign_after") or ""
        if (before and after) or before == "+" or after == "+":
            return False
        marker = (match.group("prefix") or match.group("suffix")).upper()
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        integer_text, decimal_mark, fraction = amount.partition(".")
        groups = integer_text.split(",")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return False
        integer_digits = "".join(groups)
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return False
        try:
            value = int(
                "".join(str(unicodedata.decimal(char)) for char in integer_digits)
            )
            fraction_digits = "".join(
                str(unicodedata.decimal(char)) for char in fraction
            )
        except (TypeError, ValueError):
            return False
        if value > cls.max_value:
            return False
        if marker in {"USD", "US$", "$"}:
            return not decimal_mark or len(fraction_digits) in {1, 2}
        return not decimal_mark

    @classmethod
    def _parse_scaled_currency(
        cls, match: regex.Match[str]
    ) -> tuple[str, int, int, str] | None:
        """Parse one scaled USD/KHR amount with exact decimal arithmetic."""
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        scale_word = (
            match.group("prefix_scale") or match.group("suffix_scale")
        ).lower()
        scale = {
            "million": 1_000_000,
            "millions": 1_000_000,
            "លាន": 1_000_000,
            "billion": 1_000_000_000,
            "billions": 1_000_000_000,
            "ប៊ីលាន": 1_000_000_000,
        }.get(scale_word)
        if scale is None:
            return None
        integer, decimal_mark, fraction = amount.partition(".")
        groups = integer.split(",")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        integer_digits = "".join(groups)
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return None
        try:
            integer_digits = "".join(
                str(unicodedata.decimal(char)) for char in integer_digits
            )
            fraction = "".join(str(unicodedata.decimal(char)) for char in fraction)
        except (TypeError, ValueError):
            return None

        places = len(str(scale)) - 1
        digits = integer_digits + fraction
        if len(fraction) <= places:
            whole = digits + "0" * (places - len(fraction))
            fractional = ""
        else:
            split = len(integer_digits) + places
            whole, fractional = digits[:split], digits[split:]
            fractional = fractional.rstrip("0")
        marker = (match.group("prefix") or match.group("suffix")).upper()
        if marker == "US$":
            marker = "USD"
        if len(fractional) > 2 or (marker == "KHR" and fractional):
            return None
        try:
            value = int(whole or "0")
            cents = int(fractional.ljust(2, "0")) if fractional else 0
        except ValueError:
            return None
        if value > cls.max_value:
            return None
        sign_before = match.group("sign_before") or ""
        sign_after = match.group("sign_after") or ""
        if (sign_before and sign_after) or "+" in {sign_before, sign_after}:
            return None
        return marker, value, cents, sign_before or sign_after

    def _replace_scaled_currency_amounts(self, text: str) -> str:
        """Render explicitly marked scaled USD/KHR amounts."""

        def replace(match: regex.Match[str]) -> str:
            parsed = self._parse_scaled_currency(match)
            if parsed is None:
                return match.group()
            marker, value, cents, sign = parsed
            words = f"{self._spell(value)} {'ដុល្លារ' if marker == 'USD' else 'រៀល'}"
            if cents:
                words += f" {self._spell(cents)} សេន"
            if sign in {"-", "−"}:
                words = "ដក " + words
            return words

        return _KHMER_SCALED_CURRENCY_PATTERN.sub(replace, text)

    @classmethod
    def _replace_currency_amounts(cls, text: str) -> str:
        """Render explicitly identified US dollar and Khmer riel amounts."""
        normalizer = cls()

        def replace(match: regex.Match[str]) -> str:
            sign_before = match.group("sign_before") or ""
            sign_after = match.group("sign_after") or ""
            if (sign_before and sign_after) or "+" in {sign_before, sign_after}:
                return match.group()
            marker = match.group("prefix") or match.group("suffix")
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            integer_text, decimal_mark, fraction = amount.partition(".")
            groups = integer_text.split(",")
            if len(groups) > 1 and (
                not 1 <= len(groups[0]) <= 3
                or any(len(group) != 3 for group in groups[1:])
            ):
                return match.group()
            integer_digits = "".join(groups)
            try:
                value = int(
                    "".join(str(unicodedata.decimal(char)) for char in integer_digits)
                )
                fraction_digits = "".join(
                    str(unicodedata.decimal(char)) for char in fraction
                )
            except (TypeError, ValueError):
                return match.group()
            if len(integer_digits) > 1 and integer_digits.startswith("0"):
                return match.group()
            if value > cls.max_value:
                return match.group()

            marker = marker.upper()
            is_usd = marker in {"USD", "US$", "$"}
            if is_usd:
                if decimal_mark and len(fraction_digits) not in {1, 2}:
                    return match.group()
                words = f"{normalizer._spell(value)} ដុល្លារ"
                cents = int(fraction_digits.ljust(2, "0")) if decimal_mark else 0
                if cents:
                    words += f" {normalizer._spell(cents)} សេន"
            else:
                # Preserve decimal-looking KHR amounts because a spoken
                # fractional-riel construction has not been validated.
                if decimal_mark:
                    return match.group()
                words = f"{normalizer._spell(value)} រៀល"
            sign = sign_before or sign_after
            if sign in {"-", "−"}:
                words = "ដក " + words
            return words

        return _KHMER_CURRENCY_PATTERN.sub(replace, text)

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group().translate(self._digits))
        text = match.string
        for position in (match.start() - 1, match.end()):
            if not 0 <= position < len(text):
                continue
            char = text[position]
            if unicodedata.category(char)[0] in {"L", "M", "N"}:
                return match.group()
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 10:
            return self._small[value]
        tens, units = divmod(value, 10)
        if tens == 1:
            return "ដប់" + (self._small[units] if units else "")
        if tens == 2:
            return "ម្ភៃ" + (self._small[units] if units else "")
        return self._tens[tens * 10] + (self._small[units] if units else "")

    def _spell(self, value: int) -> str:
        if value < 100:
            return self._under_hundred(value)
        # មួយកោដិ usually means ten million, but is also used for one billion
        # in some regions. Use the source-attested unambiguous alternative.
        if value == 10_000_000:
            return "ដប់លាន"
        words = []
        for scale, name in self._scales:
            count, value = divmod(value, scale)
            if count:
                words.append(self._spell(count) + name)
        if value:
            words.append(self._under_hundred(value))
        return "".join(words)


class KhmerWordToDigitsNumberNormalizer(CharacterToDigitsNumberNormalizer):
    """Parse supported modern Khmer cardinal expressions into digits.

    Attributes:
        max_value: Largest integer accepted by the forward parser.
        digits_to_words_normalizer_class: Paired digit-to-words converter.
    """

    digits_to_words_normalizer_class = KhmerDigitsToWordsNumberNormalizer
    # Keep the independently validated word parser's existing limit. The
    # expanded digit-to-word renderer does not imply forward-parser coverage.
    max_value = 10_000_000
    _under_hundred: dict[str, int] = {
        word: value for value, word in enumerate(_KHMER_SMALL)
    }
    for _tens_value, _tens_word in _KHMER_TENS.items():
        _under_hundred[_tens_word] = _tens_value
        if _tens_value >= 20:
            for _unit in range(1, 10):
                _under_hundred[_tens_word + _KHMER_SMALL[_unit]] = _tens_value + _unit
        elif _tens_value == 10:
            for _unit in range(1, 10):
                _under_hundred[_tens_word + _KHMER_SMALL[_unit]] = 10 + _unit
    # Modern colloquial variants documented alongside the standard forms.
    for _unit in range(1, 10):
        _under_hundred[_KHMER_SMALL[_unit] + "ដណ្ដប់"] = 10 + _unit
    _under_hundred["ប៉ែតមួយ"] = 81
    _under_hundred["ប៉ែតពីរ"] = 82
    _under_hundred["ប៉ែតបី"] = 83
    _under_hundred["ប៉ែតបួន"] = 84
    _under_hundred["ប៉ែតប្រាំ"] = 85
    _under_hundred["ប៉ែតប្រាំមួយ"] = 86
    _under_hundred["ប៉ែតប្រាំពីរ"] = 87
    _under_hundred["ប៉ែតប្រាំបី"] = 88
    _under_hundred["ប៉ែតប្រាំបួន"] = 89
    _under_hundred_words = tuple(
        sorted(_under_hundred.items(), key=lambda item: len(item[0]), reverse=True)
    )
    _scale_words = tuple(
        sorted(
            ((word, value) for value, word in _KHMER_SCALES),
            key=lambda item: len(item[0]),
            reverse=True,
        )
    )

    @classmethod
    def _is_number_character(cls, char: str) -> bool:
        return unicodedata.name(char, "").startswith("KHMER ") and not (
            "DIGIT" in unicodedata.name(char, "")
        )

    @classmethod
    def _is_number_joiner(cls, char: str) -> bool:
        return char == "\u200b"

    @classmethod
    def _is_valid_number_span(cls, text: str, start: int, end: int) -> bool:
        """Keep compact numerals from being extracted from larger word tokens."""
        return all(
            unicodedata.category(text[position])[0] not in {"L", "M", "N"}
            for position in (start - 1, end)
            if 0 <= position < len(text)
        )

    @classmethod
    def _parse_number_characters(cls, text: str, start: int, end: int) -> int | None:
        source = text[start:end]
        if "\u200b\u200b" in source:
            return None
        expression = unicodedata.normalize("NFC", source.replace("\u200b", ""))
        # A bare មួយ is also an indefinite/counting word; retain it without
        # enough numeric context. Joined cardinals such as មួយរយ are parsed.
        if expression == "មួយ":
            return None
        # មួយកោដិ is usually ten million, but means one billion in some
        # regional usage. The parser has no region setting to disambiguate it.
        if expression == "មួយកោដិ":
            return None

        @lru_cache(maxsize=None)
        def parse(position: int, last_scale: int) -> int | None:
            if position == len(expression):
                return 0

            for number_word, coefficient in cls._under_hundred_words:
                if coefficient == 0 or not expression.startswith(number_word, position):
                    continue
                after_number = position + len(number_word)
                for scale_word, scale_value in cls._scale_words:
                    if scale_value >= last_scale or not expression.startswith(
                        scale_word, after_number
                    ):
                        continue
                    remainder = parse(after_number + len(scale_word), scale_value)
                    if remainder is not None:
                        # A spoken zero is not an additive remainder after a
                        # scale (e.g. ``two hundred zero``). Positional zero
                        # groups are omitted, so do not silently collapse the
                        # malformed phrase to the preceding scale value.
                        if remainder == 0 and after_number + len(scale_word) < len(
                            expression
                        ):
                            return None
                        return coefficient * scale_value + remainder

            remainder_text = expression[position:]
            remainder_value = cls._under_hundred.get(remainder_text)
            if remainder_value is None:
                return None
            return remainder_value

        return parse(0, cls.max_value + 1)
