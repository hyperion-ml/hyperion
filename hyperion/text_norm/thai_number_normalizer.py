"""Thai numeric expressions following standard Thai reading rules.

References:
https://www.orst.go.th/iwfm_list.asp?i=0040002104011001%2F63ERK0020019%24%400001
https://products.innovativelanguage.com/books/findaway_PDFs/Thai/thai_bundle_level1.pdf
https://www.omniglot.com/language/numbers/thai.htm
https://doi.org/10.1515/opli-2024-0021
https://anyflip.com/akgzd/wwne/basic/201-249
https://seasite.niu.edu/thai/classifiers/classifiers/thai_classifiers.htm

The implementation uses the Thai unit/tens/hundred/thousand/ten-thousand/
hundred-thousand pattern and recursively composes groups with ``ล้าน``. It
supports cardinal integers through 94,567,501,654,306, decimal numbers,
negative values, percentages, explicitly marked THB amounts with up to two
satang digits, and scientific notation. Explicit positive signs on marked THB
amounts use the deterministic sign word ``บวก``, following the Thai
mathematical reading vocabulary. Unsupported numeric forms remain unchanged.
"""

import re
import unicodedata

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
)
from .normalization_diagnostics import record_event


class ThaiDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Thai cardinals, decimals, percentages, signs, and THB amounts.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 94_567_501_654_306
    _digits = (
        "ศูนย์",
        "หนึ่ง",
        "สอง",
        "สาม",
        "สี่",
        "ห้า",
        "หก",
        "เจ็ด",
        "แปด",
        "เก้า",
    )
    _places = (
        (100_000, "แสน"),
        (10_000, "หมื่น"),
        (1000, "พัน"),
        (100, "ร้อย"),
    )
    _CURRENCY_NUMBER_TEXT = (
        r"(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)" r"(?:\.\p{Nd}{1,2})?"
    )
    _CURRENCY_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>THB|฿)\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_CURRENCY_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_CURRENCY_NUMBER_TEXT})\s*(?P<suffix>THB))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}%％‰٪]|[.,:/+\-−]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_CURRENCY_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"(?P<sign>[+\-−]*)(?:(?:THB|฿)\s*[+\-−]*\s*\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*|"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*\s*THB)"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_CURRENCY_ARITHMETIC_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:"
        rf"[+\-−]?\s*(?:THB|฿)\s*[+\-−]?\s*{_CURRENCY_NUMBER_TEXT}"
        rf"\s*[+\-−]\s*{_CURRENCY_NUMBER_TEXT}|"
        rf"[+\-−]?\s*{_CURRENCY_NUMBER_TEXT}\s*[+\-−]\s*"
        rf"{_CURRENCY_NUMBER_TEXT}\s*THB)"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])",
        flags=regex.IGNORECASE,
    )

    def __call__(self, text: str) -> str:
        """Convert supported Thai numeric expressions in text.

        Args:
            text: Text containing supported numeric expressions.

        Returns:
            Text with supported numbers spelled in Thai.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = self._replace_currency_amounts(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="จุด",
            negative_word="ลบ",
            percent_words="เปอร์เซ็นต์",
            grouping_separators=(",",),
            fractional_reading="digits",
            word_separator="",
            ambiguous_three_digit_fraction=False,
        )
        text = regex.sub(
            r"(?<![\w\p{M}.,:/+-−])\d+(?![\w\p{M}:/+-−]|[.,](?=\d))",
            self._replace,
            text,
        )
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _is_supported_decimal_percent(cls, token: str) -> bool:
        """Validate one Thai decimal or percentage expression."""
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(".",),
            grouping_separators=(",",),
            ambiguous_three_digit_fraction=False,
        )

    @classmethod
    def _scientific_components(
        cls, token: str
    ) -> tuple[str, str, str, str, str] | None:
        """Parse a Thai scientific literal without evaluating its exponent."""
        components = BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )
        if components is None:
            return None
        _, integer_digits, _, _, _ = components
        # Thai science materials describe normalized notation with a
        # coefficient from 1 inclusive to 10 exclusive. Avoid treating
        # identifiers or non-normalized values as scientific expressions.
        if len(integer_digits) != 1 or integer_digits == "0":
            return None
        return components

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Validate one supported Thai scientific, decimal, or percent form."""
        return (
            cls._is_supported_currency_amount(token)
            or cls._scientific_components(token) is not None
            or cls._is_supported_decimal_percent(token)
        )

    @classmethod
    def _replace_scientific(cls, match: regex.Match[str]) -> str:
        """Render scientific notation as a Thai multiplication and power."""
        components = cls._scientific_components(match.group())
        if components is None:
            return match.group()
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = (
            components
        )
        normalizer = cls()
        mantissa = normalizer._spell(int(integer_digits))
        if fraction_digits:
            mantissa += "จุด" + "".join(
                normalizer._digits[int(digit)] for digit in fraction_digits
            )
        exponent = normalizer._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "ลบ" + exponent
        elif exponent_sign == "+":
            exponent = "บวก" + exponent
        if sign in {"-", "−"}:
            mantissa = "ลบ" + mantissa
        elif sign == "+":
            mantissa = "บวก" + mantissa
        return mantissa + "คูณสิบยกกำลัง" + exponent

    @classmethod
    def _parse_currency_amount(cls, amount: str) -> tuple[int, str | None] | None:
        """Parse a comma-grouped THB amount with period decimal notation."""
        integer_text, decimal_mark, fraction_text = amount.partition(".")
        if decimal_mark and len(fraction_text) not in {1, 2}:
            return None
        groups = integer_text.split(",")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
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
    def _is_supported_currency_amount(cls, token: str) -> bool:
        """Check one explicit baht amount against Thai currency notation."""
        match = cls._CURRENCY_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_currency_amount(amount) is not None

    @classmethod
    def _replace_currency_amounts(cls, text: str) -> str:
        """Render explicit THB/baht-symbol amounts with baht and satang."""

        def replace(match: regex.Match[str]) -> str:
            if not cls._is_supported_currency_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = cls._parse_currency_amount(amount)
            satang = int(fraction.ljust(2, "0")) if fraction else 0
            parts = []
            if value or not satang:
                parts.append(f"{cls()._spell(value)}บาท")
            if satang:
                parts.append(f"{cls()._spell(satang)}สตางค์")
            words = "".join(parts)
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if sign in {"-", "−"}:
                words = "ลบ" + words
            elif sign == "+":
                words = "บวก" + words
            return words

        return cls._CURRENCY_PATTERN.sub(replace, text)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Preserve unsupported numeric expressions through text cleanup."""
        additional_pattern = regex.compile(
            rf"(?:{cls._UNSUPPORTED_CURRENCY_PATTERN.pattern}|"
            rf"{cls._UNSUPPORTED_CURRENCY_ARITHMETIC_PATTERN.pattern})",
            flags=cls._UNSUPPORTED_CURRENCY_PATTERN.flags
            | cls._UNSUPPORTED_CURRENCY_ARITHMETIC_PATTERN.flags,
        )
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_numeric_expression,
            additional_pattern=additional_pattern,
        )

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_million(self, value: int, final_one_as_et: bool = False) -> str:
        if value == 0:
            return ""
        parts: list[str] = []
        remainder = value
        for place, name in self._places:
            digit, remainder = divmod(remainder, place)
            if digit:
                parts.append(self._digits[digit] + name)
        tens, ones = divmod(remainder, 10)
        if tens:
            if tens == 1:
                parts.append("สิบ")
            elif tens == 2:
                parts.append("ยี่สิบ")
            else:
                parts.append(self._digits[tens] + "สิบ")
        if ones:
            if ones == 1 and (value > 1 or final_one_as_et):
                parts.append("เอ็ด")
            else:
                parts.append(self._digits[ones])
        return "".join(parts)

    def _spell(self, value: int, final_one_as_et: bool = False) -> str:
        if value == 0:
            return self._digits[0]
        if value < 1_000_000:
            return self._under_million(value, final_one_as_et)
        millions, remainder = divmod(value, 1_000_000)
        prefix = self._spell(millions) + "ล้าน"
        return (
            prefix
            if not remainder
            else prefix + self._spell(remainder, final_one_as_et=True)
        )


class ThaiWordToDigitsNumberNormalizer(WordToDigitsNumberNormalizer):
    """Convert supported Thai cardinal expressions to digits.

    Attributes:
        max_value: Largest cardinal accepted by the forward parser.
        digits_to_words_normalizer_class: Paired digit-to-words converter.
    """

    digits_to_words_normalizer_class = ThaiDigitsToWordsNumberNormalizer
    max_value = ThaiDigitsToWordsNumberNormalizer.max_value
    _units = {
        "ศูนย์": 0,
        "หนึ่ง": 1,
        "สอง": 2,
        "สาม": 3,
        "สี่": 4,
        "ห้า": 5,
        "หก": 6,
        "เจ็ด": 7,
        "แปด": 8,
        "เก้า": 9,
    }
    _tens = {
        "สิบ": 10,
        "ยี่สิบ": 20,
        "สามสิบ": 30,
        "สี่สิบ": 40,
        "ห้าสิบ": 50,
        "หกสิบ": 60,
        "เจ็ดสิบ": 70,
        "แปดสิบ": 80,
        "เก้าสิบ": 90,
    }
    _scales = (("แสน", 100_000), ("หมื่น", 10_000), ("พัน", 1_000), ("ร้อย", 100))
    _million = "ล้าน"
    _counters = (
        "อัน",
        "คน",
        "ตัว",
        "คัน",
        "แก้ว",
        "จาน",
        "เล่ม",
        "แท่ง",
        "เครื่อง",
        "ใบ",
        "ลูก",
        "ปี",
        "วัน",
        "ครั้ง",
        "ซอง",
    )
    _conjunctions = ("และ", "หรือ")
    _unsupported_prefixes = (
        "ลบ",
        "ติดลบ",
        "จุด",
        "ส่วน",
        "บวก",
        "คูณ",
        "หาร",
        "เท่ากับ",
    )
    # Thai writes years after ``ปี`` or an era label. In a full date, the
    # year also follows the month directly (wan + ordinal day + month + year).
    # Keep those year values intact because date normalization is unsupported.
    _year_prefixes = (
        "ปี",
        "พ.ศ.",
        "ค.ศ.",
        "พุทธศักราช",
        "คริสต์ศักราช",
        "มกราคม",
        "กุมภาพันธ์",
        "มีนาคม",
        "เมษายน",
        "พฤษภาคม",
        "มิถุนายน",
        "กรกฎาคม",
        "สิงหาคม",
        "กันยายน",
        "ตุลาคม",
        "พฤศจิกายน",
        "ธันวาคม",
    )
    _unsupported_symbols = ("+", "-", "−", "$", "€", "£", "¥", "฿", "₹")
    _unsupported_separators = (".", "/", ":", "-", "−", "+")
    _unsupported_suffixes = (
        "จุด",
        "ส่วน",
        "บวก",
        "ลบ",
        "คูณ",
        "หาร",
        "เท่ากับ",
        "เปอร์เซ็นต์",
        "บาท",
        "สตางค์",
        "ดอลลาร์",
        "ยูโร",
        "ปอนด์",
        "โมง",
        "นาฬิกา",
        "ชั่วโมง",
        "นาที",
        "ครึ่ง",
        "%",
        "٪",
        "฿",
        "$",
        "€",
        "£",
        "¥",
        "₹",
    )
    _numeric_tokens = tuple(
        sorted(
            set(_units) | set(_tens) | {"เอ็ด", "ล้าน"} | {s for s, _ in _scales},
            key=len,
            reverse=True,
        )
    )

    @staticmethod
    def _is_thai_letter(char: str) -> bool:
        return "\u0e00" <= char <= "\u0e7f"

    @classmethod
    def _match(cls, text: str, start: int, forms: tuple[str, ...]) -> str | None:
        for form in forms:
            if text.startswith(form, start):
                return form
        return None

    @classmethod
    def _read_under_hundred(
        cls, text: str, start: int, *, allow_เอ็ด: bool = False
    ) -> tuple[int, int] | None:
        if text.startswith("ศูนย์", start):
            return 0, start + len("ศูนย์")

        tens = cls._match(text, start, tuple(sorted(cls._tens, key=len, reverse=True)))
        if tens is not None:
            value = cls._tens[tens]
            end = start + len(tens)
            unit = cls._match(
                text,
                end,
                tuple(
                    sorted(
                        (
                            "เอ็ด",
                            *[word for word, n in cls._units.items() if 2 <= n <= 9],
                        ),
                        key=len,
                        reverse=True,
                    )
                ),
            )
            if unit is not None:
                return value + (1 if unit == "เอ็ด" else cls._units[unit]), end + len(
                    unit
                )
            return value, end

        unit = cls._match(
            text,
            start,
            tuple(
                sorted(
                    (word for word, n in cls._units.items() if n > 0),
                    key=len,
                    reverse=True,
                )
            ),
        )
        if unit is not None:
            return cls._units[unit], start + len(unit)
        if allow_เอ็ด and text.startswith("เอ็ด", start):
            return 1, start + len("เอ็ด")
        return None

    @classmethod
    def _read_under_million(
        cls, text: str, start: int, *, allow_เอ็ด: bool = False
    ) -> tuple[int, int] | None:
        total = 0
        position = start
        consumed = False
        for scale_word, scale_value in cls._scales:
            if text.startswith(scale_word, position):
                coefficient, end = 1, position
            else:
                coefficient_form = cls._read_under_hundred(text, position)
                if coefficient_form is None:
                    continue
                coefficient, end = coefficient_form
                if coefficient == 0 or not text.startswith(scale_word, end):
                    continue
            if coefficient > 9:
                return None
            total += coefficient * scale_value
            position = end + len(scale_word)
            consumed = True

        remainder = cls._read_under_hundred(
            text, position, allow_เอ็ด=consumed or allow_เอ็ด
        )
        if remainder is not None:
            value, position = remainder
            if value == 0 and consumed:
                return None
            # Royal Institute guidance requires เอ็ด when a multi-digit
            # cardinal ends in 1 (for example, 101 is ร้อยเอ็ด, not
            # ร้อยหนึ่ง). Do not accept a noncanonical หนึ่ง in a final
            # remainder after a place-value word.
            if (
                consumed
                and value % 10 == 1
                and text[position - len("เอ็ด") : position] != "เอ็ด"
            ):
                return None
            total += value
            consumed = True
        return (total, position) if consumed else None

    @classmethod
    def _read_number(cls, text: str, start: int) -> tuple[int, int] | None:
        position = start
        groups: list[tuple[int, int, int]] = []
        consumed_scale = False
        while position < len(text):
            if text.startswith(cls._million, position):
                group, group_end = 1, position
            else:
                parsed = cls._read_under_million(
                    text, position, allow_เอ็ด=consumed_scale
                )
                if parsed is None:
                    return None
                group, group_end = parsed

            marker_count = 0
            while text.startswith(cls._million, group_end):
                marker_count += 1
                group_end += len(cls._million)
            # Thai cardinals omit zero-valued groups. ``ศูนย์`` is a valid
            # standalone cardinal, but it cannot serve as a multiplier for
            # ``ล้าน`` or as a following group in a composed cardinal.
            if group == 0 and (marker_count or consumed_scale):
                return None
            scaled_group_end = group_end - marker_count * len(cls._million)
            if (
                marker_count
                and group > 1
                and group % 10 == 1
                and not text[position:scaled_group_end].endswith("เอ็ด")
            ):
                return None

            groups.append((group, marker_count, group_end))
            if not marker_count:
                break
            consumed_scale = True
            position = group_end

        if not groups:
            return None

        # Thai large cardinals can repeat ล้าน with an intervening group:
        # A ล้าน B ล้าน C is A*10^12 + B*10^6 + C. Consecutive ล้าน
        # markers on one group express the corresponding power directly.
        remaining_markers = sum(marker_count for _, marker_count, _ in groups)
        total = 0
        final_group: tuple[int, int, int] | None = None
        for group, marker_count, group_end in groups:
            if marker_count:
                # The bound is below 10**18, so three or more million markers
                # necessarily exceed it. Cap early to keep malformed long
                # inputs linear instead of constructing enormous integers.
                factor = (
                    cls.max_value + 1
                    if remaining_markers > 2
                    else 1_000_000**remaining_markers
                )
                total = min(cls.max_value + 1, total + group * factor)
                remaining_markers -= marker_count
            else:
                final_group = (group, marker_count, group_end)
                total = min(cls.max_value + 1, total + group)

        # A one-valued final group after ล้าน is a multi-digit cardinal and
        # therefore requires เอ็ด (for example, หนึ่งล้านเอ็ด).
        if final_group is not None:
            group, _, group_end = final_group
            if (
                total > 1
                and total % 10 == 1
                and text[group_end - len("เอ็ด") : group_end] != "เอ็ด"
            ):
                return None

        return total, groups[-1][2]

    @classmethod
    def _skip_numeric_run(cls, text: str, start: int) -> int:
        position = start
        while True:
            token = cls._match(text, position, cls._numeric_tokens)
            if token is None:
                return position
            position += len(token)

    @classmethod
    def _safe_right_boundary(cls, text: str, end: int) -> bool:
        if end == len(text):
            return True
        if not cls._is_thai_letter(text[end]):
            return unicodedata.category(text[end])[0] not in {"L", "M", "N"}
        counter = next(
            (item for item in cls._counters if text.startswith(item, end)), None
        )
        if counter is not None:
            after_counter = end + len(counter)
            if after_counter == len(text):
                return True
            following = text[after_counter]
            if cls._is_thai_letter(following):
                return True
            return unicodedata.category(following)[0] not in {"L", "M", "N"}
        return any(
            text.startswith(conjunction, end) for conjunction in cls._conjunctions
        )

    @classmethod
    def _safe_left_boundary(cls, text: str, start: int) -> bool:
        """Reject Thai numerals embedded in mixed-script word tokens.

        Thai noun phrases commonly attach a noun directly before its numeral,
        so Thai-script letters remain valid on the left. Adjacent letters,
        marks, or numbers from other scripts indicate a mixed-script token and
        are not a safe expression boundary.
        """
        if start == 0:
            return True
        previous = text[start - 1]
        return cls._is_thai_letter(previous) or unicodedata.category(previous)[
            0
        ] not in {
            "L",
            "M",
            "N",
        }

    @classmethod
    def _has_unsupported_suffix(cls, text: str, end: int) -> bool:
        position = end
        while position < len(text) and text[position].isspace():
            position += 1
        if any(
            text.startswith(suffix, position) for suffix in cls._unsupported_suffixes
        ):
            return True
        if text.startswith(cls._unsupported_separators, position):
            while position < len(text) and (
                text[position].isspace()
                or text.startswith(cls._unsupported_separators, position)
            ):
                if text[position].isspace():
                    position += 1
                else:
                    separator = cls._match(text, position, cls._unsupported_separators)
                    position += len(separator)
            return any(
                text.startswith(token, position) for token in cls._numeric_tokens
            )
        return False

    @classmethod
    def _has_unsupported_prefix(cls, text: str, start: int) -> bool:
        preceding = text[:start].rstrip()
        if preceding.endswith(cls._year_prefixes):
            return True
        if preceding.endswith(cls._unsupported_symbols) or any(
            preceding.endswith(prefix) for prefix in cls._unsupported_prefixes
        ):
            return True
        position = len(preceding)
        if position and preceding[-1] in cls._unsupported_separators:
            position -= 1
            while position and preceding[position - 1].isspace():
                position -= 1
            return any(
                preceding[:position].endswith(token) for token in cls._numeric_tokens
            )
        return False

    def __call__(self, text: str) -> str:
        """Replace confidently bounded Thai cardinal spans with digits.

        Args:
            text: Thai text containing cardinal number expressions.

        Returns:
            Text with supported cardinal spans converted to digits.
        """
        replacements = []
        position = 0
        while position < len(text):
            parsed = self._read_number(text, position)
            if parsed is None:
                if self._match(text, position, self._numeric_tokens) is not None:
                    position = self._skip_numeric_run(text, position)
                    continue
                position += 1
                continue
            value, end = parsed
            if end <= position:
                raise ValueError("Thai number parser returned an invalid span")
            if not self._safe_left_boundary(text, position):
                position = end
                continue
            ordinal_prefix = text[:position].rstrip(" \t\u00a0")
            if ordinal_prefix.endswith("ที่"):
                position = end
                continue
            if self._has_unsupported_prefix(text, position):
                position = end
                continue
            if self._has_unsupported_suffix(text, end):
                position = end
                continue
            context_end = end
            counter = next(
                (item for item in self._counters if text.startswith(item, end)), None
            )
            if counter is not None:
                context_end += len(counter)
                if self._has_unsupported_suffix(text, context_end):
                    position = context_end
                    continue
            if BaseNumberNormalizer._has_adjacent_unsupported_number_symbol_at_offsets(
                text, position, context_end, preserve_slash=False
            ) or BaseNumberNormalizer._has_adjacent_numeric_character(
                text, position, context_end
            ):
                position = end
                continue
            if not self._safe_right_boundary(text, end):
                if any(text.startswith(token, end) for token in self._numeric_tokens):
                    position = self._skip_numeric_run(text, end)
                else:
                    position += 1
                continue
            if value < 0 or value > self.max_value:
                position = end
                continue
            replacements.append((position, end, str(value)))
            position = end

        for start, end, value in reversed(replacements):
            text = text[:start] + value + text[end:]
        return text

    def canonicalize_number_words(self, text: str) -> str:
        """Canonicalize bounded Thai number words with the paired renderer.

        Args:
            text: Thai text containing cardinal expressions.

        Returns:
            Text with supported Thai number words rendered canonically.
        """
        renderer = self.digits_to_words_normalizer_class()
        replacements = []
        position = 0
        while position < len(text):
            parsed = self._read_number(text, position)
            if parsed is None:
                if self._match(text, position, self._numeric_tokens) is not None:
                    position = self._skip_numeric_run(text, position)
                    continue
                position += 1
                continue
            value, end = parsed
            if end <= position:
                raise ValueError("Thai number parser returned an invalid span")
            if not self._safe_left_boundary(text, position):
                position = end
                continue
            ordinal_prefix = text[:position].rstrip(" \t\u00a0")
            if ordinal_prefix.endswith("ที่") or self._has_unsupported_prefix(
                text, position
            ):
                position = end
                continue
            if self._has_unsupported_suffix(text, end):
                record_event(
                    "ambiguous_expression_preserved",
                    "thai_word_canonicalization",
                    "unsupported_number_suffix",
                    text[position:end],
                    reason="Preserved a Thai number word with an unsupported suffix.",
                )
                position = end
                continue
            context_end = end
            counter = next(
                (item for item in self._counters if text.startswith(item, end)), None
            )
            if counter is not None:
                context_end += len(counter)
                if self._has_unsupported_suffix(text, context_end):
                    position = context_end
                    continue
            if BaseNumberNormalizer._has_adjacent_unsupported_number_symbol_at_offsets(
                text, position, context_end, preserve_slash=False
            ) or BaseNumberNormalizer._has_adjacent_numeric_character(
                text, position, context_end
            ):
                position = end
                continue
            if not self._safe_right_boundary(text, end):
                if any(text.startswith(token, end) for token in self._numeric_tokens):
                    position = self._skip_numeric_run(text, end)
                else:
                    position += 1
                continue
            if value < 0 or value > self.max_value:
                position = end
                continue
            canonical = renderer(str(value))
            if regex.search(r"\p{Nd}", canonical):
                position = end
                continue
            replacements.append((position, end, canonical))
            record_event(
                "numeric_expression_normalized",
                "thai_word_canonicalization",
                "number_word_canonicalization",
                text[position:end],
                canonical,
                reason="Canonicalized a parsed Thai cardinal with its paired renderer.",
            )
            position = end

        for start, end, canonical in reversed(replacements):
            text = text[:start] + canonical + text[end:]
        return text
