"""Pashto numeric normalization for sourced forms and local currencies.

The explicit AFN amount form is supported by Pashto price examples in the
Afghan mathematics text; its pul subunit is supported by an economics
dictionary and the Open Pashto-English Dictionary. PKR vocabulary is
supported by Pashto dictionary and Swat market phrase sources. CLDR supplies
the localized AFN/PKR names and the AFN symbol:
https://moe.gov.af/sites/default/files/2020-03/G3-Ps-Pashto.pdf
https://discoverswat.com/learn-pashto/
https://oped.univie.ac.at/oped.php?alph=3&dev=1&dir=1&entry=23986&how=1&let=&nons=0&what=0
https://unicode.org/cldr/charts/49/summary/ps.html
https://ecampus-afghanistan.org/wp-content/uploads/2024/03/2023-9-20-The-Descriptive-Dictionary-of-Economics-English-Pashto.pdf
https://oped.univie.ac.at/gt23vd5npniqnz/blocks.php?start=7001
https://docs.steinhardt.nyu.edu/pdfs/metrocenter/atn293/elemath/elementary_math_pashto.pdf
https://moe.gov.af/sites/default/files/2020-03/G7-IS-Ps-Math.pdf
https://pashtoonkhwa.com/files/books/CancerandEnvironmentalRadioactivty.pdf
https://archive.taand.net/%D9%BE%D9%87-%D9%85%D8%AA%D9%86-%DA%A9%DB%90-%D8%B4%D9%85%DB%90%D8%B1%DB%90-%DA%85%D9%86%DA%AB%D9%87-%D9%88%D9%84%DB%8C%DA%A9%D9%88%D8%9F-%D9%BE%D9%88%D9%87%D9%86%D9%85%D9%84-%D8%A7%D8%B3%D8%AF%D8%A7/
https://unicode.org/cldr/charts/50/verify/numbers/ps.html
Pakistani Pashto price reporting attests rupee-and-paisa amounts (including
``5 روپې 31 پيسې``):
https://pashto.khybernews.tv/the-government-has-announced-a-reduction-in-the-price-of-petroleum-products/
The Pashto dictionary records ``پيسه`` as the feminine singular for paisa:
https://thepashto.com/word.php?roman=Paisa
CLDR Pashto number formats use Arabic decimal and grouping separators:
https://unicode.org/cldr/charts/50/verify/numbers/ps.html

Digit-to-words also supports signed values, digitwise period decimals,
percentages, scientific notation, and valid CLDR Arabic thousands grouping.
General decimal-point readings and scientific expressions use deterministic
ASR scoring conventions composed from sourced Pashto mathematical terms. AFN
and PKR amounts support exact hundredths; IRR remains ISO-coded because a
Pashto rial phrase is not validated.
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

PASHTO_CARDINAL_FORMS = {
    0: "صفر",
    1: "يو",
    2: "دوه",
    3: "درې",
    4: "څلور",
    5: "پنځه",
    6: "شپږ",
    7: "اووه",
    8: "اته",
    9: "نهه",
    10: "لس",
    11: "يوولس",
    12: "دولس",
    13: "دیار لس",
    14: "څوار لس",
    15: "پنځه لس",
    16: "شپاړس",
    17: "اووه لس",
    18: "ات لس",
    19: "نولس",
    20: "شل",
    21: "یوویشت",
    22: "دوه ویشت",
    23: "در ویشت",
    24: "څلېر ویشت",
    25: "پنځهٔ ویشت",
    26: "شپږ ویشت",
    27: "اووهٔ ویشت",
    28: "اتهٔ ویشت",
    29: "نهه ویشت",
    30: "دېرش",
    40: "څلویښت",
    50: "پنځوس",
    60: "شپېته",
    70: "اويا",
    80: "اتیا",
    90: "نوي",
    100: "سل",
    1_000: "زر",
    10_000: "لس زره",
    1_000_000: "ميليون",
}

# Tegey and Robson, Beginning Pashto, Unit 11, §2, Textbook pp. 125–126,
# explicitly lists unit-before-tens composition from 31 through 99. The unit
# stems differ by range: the 30–69 forms are not identical to the 70–99 forms.
_PASHTO_TENS_FORMS = {
    30: "دیرش",
    40: "څلوېښت",
    50: "پنځوس",
    60: "شپېته",
    70: "اویا",
    80: "اتیا",
    90: "نوی",
}
_PASHTO_THIRTIES_UNITS = {
    1: "یو",
    2: "دو",
    3: "دری",
    4: "څلور",
    5: "پنځه",
    6: "شپږ",
    7: "اوہ",
    8: "اته",
    9: "نه",
}
_PASHTO_SEVENTIES_UNITS = {
    1: "یو",
    2: "دوه",
    3: "دری",
    4: "څلور",
    5: "پنځه",
    6: "شپږ",
    7: "اوہ",
    8: "اته",
    9: "نه",
}
_PASHTO_COMPOUND_FORMS = {
    f"{unit_phrase} {_PASHTO_TENS_FORMS[tens]}": tens + unit
    for tens, unit_forms in (
        (30, _PASHTO_THIRTIES_UNITS),
        (40, _PASHTO_THIRTIES_UNITS),
        (50, _PASHTO_THIRTIES_UNITS),
        (60, _PASHTO_THIRTIES_UNITS),
        (70, _PASHTO_SEVENTIES_UNITS),
        (80, _PASHTO_SEVENTIES_UNITS),
        (90, _PASHTO_SEVENTIES_UNITS),
    )
    for unit, unit_phrase in unit_forms.items()
}


class PashtoDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell sourced Pashto cardinals and scientific notation.

    Attributes:
        max_value: Largest cardinal or scientific exponent supported.

    Scientific readings use the sourced mathematical terms ``ضرب`` and
    ``د لس په طاقت``. Fractional mantissa digits are spoken separately to
    preserve precision; the exponent is spoken without evaluating the power.
    This is a deterministic scoring convention based on Pashto science-text
    examples, not a claim that it is the sole oral reading.
    """

    max_value = 999_999_999_999
    _forms = {
        **PASHTO_CARDINAL_FORMS,
        **{value: phrase for phrase, value in _PASHTO_COMPOUND_FORMS.items()},
    }
    _AFN_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<sign>[+\-−]?)(?:"
        r"(?P<prefix>AFN|؋|PKR|IRR)\s*(?P<prefix_amount>\p{Nd}+(?:\.\p{Nd}{1,2})?)|"
        r"(?P<suffix_amount>\p{Nd}+(?:\.\p{Nd}{1,2})?)\s*"
        r"(?P<suffix>AFN|؋|PKR|IRR))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+\-−]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _AFN_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<sign>[+\-−]?)(?:"
        r"(?:AFN|؋|PKR|IRR)\s*[+\-−]?\s*\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*(?:AFN|؋|PKR|IRR))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _AMBIGUOUS_NUMERIC_SEQUENCE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?=[\p{Nd}\s.,:/+\-−]*[.,:/+\-−]\p{Nd})"
        r"[+\-−]?\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*"
        r"(?:\s+[+\-−]?\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*)+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _SIGNED_CARDINAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[+\-−])(?P<number>\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
    )
    _DECIMAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[+\-−]?)(?P<integer>\p{Nd}+)\.(?P<fraction>\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
    )
    _PERCENT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<number>[+\-−]?(?:\p{Nd}+\.\p{Nd}+|\p{Nd}+))"
        r"\s*(?P<marker>%|٪|％)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _NATIVE_GROUPED_NUMBER_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[+\-−]?)(?P<integer>\p{Nd}{1,3}(?:٬\p{Nd}{3})+)"
        r"(?P<fraction>(?:٫|\.)\p{Nd}+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-−]|[.,٫٬]\p{Nd})"
    )
    _MALFORMED_NATIVE_GROUP_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?:(?:AFN|؋|PKR|IRR)\s*)?[+\-−]?\p{Nd}+(?:٬\p{Nd}+)"
        r"+(?:[٫.]\p{Nd}+)?\s*(?:AFN|؋|PKR|IRR)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )

    def __call__(self, text: str) -> str:
        """Expand supported Pashto numeric expressions and preserve others.

        Args:
            text: Pashto text containing numeric tokens.

        Returns:
            Text with supported Pashto numbers and marked currencies spelled out.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = self._normalize_native_number_separators(text)
        text = self._replace_afn_amounts(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._PERCENT_PATTERN.sub(self._spell_percentage, text)
        text = self._DECIMAL_PATTERN.sub(self._spell_decimal, text)
        text = self._SIGNED_CARDINAL_PATTERN.sub(self._spell_signed_cardinal, text)
        text = self._unicode_sub(
            r"(?<![\w.,:/+-])\d+(?![\w:/+-]|[.,](?=\d))",
            lambda match: self._spell(int(match.group())) or match.group(),
            text,
        )
        return BaseNumberNormalizer.restore_protected_numbers(text, protected)

    @classmethod
    def _normalize_native_number_separators(cls, text: str) -> str:
        """Normalize valid CLDR Pashto digit grouping and decimal marks.

        Valid U+066C groups must use three digits after every separator. Invalid
        grouping is left in place for the unsupported-number shield to preserve.
        """

        def normalize_group(match: regex.Match[str]) -> str:
            integer = match.group("integer")
            first_group = integer.split("٬", maxsplit=1)[0]
            if len(first_group) > 1 and unicodedata.decimal(first_group[0]) == 0:
                return match.group()
            fraction = match.group("fraction") or ""
            return (
                match.group("sign")
                + integer.replace("٬", "")
                + fraction.replace("٫", ".")
            )

        text = cls._NATIVE_GROUPED_NUMBER_PATTERN.sub(normalize_group, text)
        return regex.sub(r"(?<=\p{Nd})٫(?=\p{Nd})", ".", text)

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Pashto scientific notation with either attested decimal mark."""
        for decimal_separator in (",", "."):
            parts = BaseNumberNormalizer._parse_scientific_components(
                token,
                decimal_separator=decimal_separator,
                max_value=cls.max_value,
            )
            if parts is not None:
                return parts
        return None

    @classmethod
    def _is_supported_scientific_expression(cls, token: str) -> bool:
        """Accept normalized mantissas and bounded, exact exponent values."""
        parts = cls._scientific_components(token)
        if parts is None:
            return False
        _, integer_digits, fraction_digits, _, _ = parts
        return (
            not (
                len(integer_digits) > 1 and unicodedata.decimal(integer_digits[0]) == 0
            )
            and 1 <= int(integer_digits) <= 9
            and len(fraction_digits) <= 18
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render Pashto scientific notation without evaluating its exponent."""
        token = match.group()
        parts = self._scientific_components(token)
        if parts is None or not self._is_supported_scientific_expression(token):
            return token
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        mantissa = self._spell(int(integer_digits))
        if mantissa is None:
            return token
        if fraction_digits:
            fraction_words = [
                self._spell(unicodedata.decimal(digit)) for digit in fraction_digits
            ]
            if any(word is None for word in fraction_words):
                return token
            mantissa += " عشاریه " + " ".join(fraction_words)
        if sign in {"-", "−"}:
            mantissa = "منفي " + mantissa
        elif sign == "+":
            mantissa = "مثبت " + mantissa

        exponent = self._spell(int(exponent_digits))
        if exponent is None:
            return token
        if exponent_sign in {"-", "−"}:
            exponent = "منفي " + exponent
        elif exponent_sign == "+":
            exponent = "مثبت " + exponent
        return f"{mantissa} ضرب د لس په طاقت {exponent}"

    @classmethod
    def _spell_percentage(cls, match: regex.Match[str]) -> str:
        """Render a supported Pashto percentage using the sourced ``سلنه`` unit."""
        number = match.group("number")
        decimal = cls._DECIMAL_PATTERN.fullmatch(number)
        if decimal is not None:
            words = cls._spell_decimal(decimal)
        else:
            signed = cls._SIGNED_CARDINAL_PATTERN.fullmatch(number)
            if signed is None:
                value_text, sign = number, ""
            else:
                value_text, sign = signed.group("number"), signed.group("sign")
            try:
                value = int(
                    "".join(str(unicodedata.decimal(char)) for char in value_text)
                )
            except (TypeError, ValueError):
                return match.group()
            cardinal = cls._spell(value)
            if cardinal is None:
                return match.group()
            sign_word = (
                "منفي " if sign in {"-", "−"} else "مثبت " if sign == "+" else ""
            )
            words = sign_word + cardinal
        if words == number:
            return match.group()
        return f"{words} سلنه"

    @classmethod
    def _spell_decimal(cls, match: regex.Match[str]) -> str:
        """Spell a supported decimal using Pashto ``عشاریه`` and digit names."""
        integer = int(
            "".join(str(unicodedata.decimal(char)) for char in match.group("integer"))
        )
        integer_words = cls._spell(integer)
        fraction = " ".join(
            cls._spell(unicodedata.decimal(char)) or char
            for char in match.group("fraction")
        )
        if integer_words is None or any(
            cls._spell(unicodedata.decimal(char)) is None
            for char in match.group("fraction")
        ):
            return match.group()
        sign = (
            "منفي "
            if match.group("sign") in {"-", "−"}
            else "مثبت " if match.group("sign") == "+" else ""
        )
        return f"{sign}{integer_words} عشاریه {fraction}"

    @classmethod
    def _spell_signed_cardinal(cls, match: regex.Match[str]) -> str:
        """Spell a signed cardinal using textbook positive/negative terminology."""
        try:
            value = int(
                "".join(
                    str(unicodedata.decimal(char)) for char in match.group("number")
                )
            )
        except ValueError:
            return match.group()
        words = cls._spell(value)
        if words is None:
            return match.group()
        sign = "منفي" if match.group("sign") in {"-", "−"} else "مثبت"
        return f"{sign} {words}"

    @classmethod
    def _spell_under_1000(cls, value: int) -> str | None:
        """Compose Pashto hundreds and their sourced remainder linker."""
        if value in cls._forms:
            return cls._forms[value]
        if not 0 <= value < 1_000:
            return None
        hundreds, remainder = divmod(value, 100)
        if not hundreds:
            return None
        if hundreds == 1:
            prefix = "یو سل" if remainder else "سل"
        else:
            coefficient = cls._spell_under_1000(hundreds)
            if coefficient is None:
                return None
            prefix = f"{coefficient} سوه"
        if not remainder:
            return prefix
        remainder_words = cls._forms.get(remainder)
        if remainder_words is None:
            return None
        linker = " او " if hundreds == 1 else " "
        return prefix + linker + remainder_words

    @classmethod
    def _spell(cls, value: int) -> str | None:
        """Compose sourced Pashto cardinals through the billion scale."""
        if value in cls._forms:
            return cls._forms[value]
        if not 0 <= value <= cls.max_value:
            return None
        if value < 1_000:
            return cls._spell_under_1000(value)
        parts = []
        remainder = value
        for scale, singular, plural in (
            (1_000_000_000, "میلیارد", "میلیارده"),
            (1_000_000, "میلیون", "میلیونه"),
            (100_000, "لک", "لکه"),
            (1_000, "زر", "زره"),
        ):
            count, remainder = divmod(remainder, scale)
            if not count:
                continue
            count_words = cls._spell_under_1000(count)
            if count_words is None:
                return None
            if count == 1:
                # Source examples omit ``یو`` for an exact scale amount, but
                # include it when the amount has a following scale group.
                scale_words = (
                    singular if not remainder and not parts else f"یو {singular}"
                )
            else:
                scale_words = f"{count_words} {plural}"
            parts.append(scale_words)
        if remainder:
            remainder_words = cls._spell_under_1000(remainder)
            if remainder_words is None:
                return None
            parts.append(remainder_words)
        return " ".join(parts) if parts else cls._forms[0]

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Accept sourced cardinals, decimals, percentages, signs, and currencies."""
        token = cls._normalize_native_number_separators(token)
        if cls._is_supported_scientific_expression(token):
            return True

        percent = cls._PERCENT_PATTERN.fullmatch(token)
        if percent is not None:
            rendered = cls._spell_percentage(percent)
            return rendered != token

        match = cls._AFN_AMOUNT_PATTERN.fullmatch(token)
        if match is not None:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            currency_token = match.group("prefix") or match.group("suffix")
            currency = "AFN" if currency_token == "؋" else currency_token.upper()
            if currency not in {"AFN", "PKR"} and "." in amount:
                return False
            parsed = cls._parse_afn_amount(amount)
            if parsed is None:
                return False
            value, pul = parsed
            if currency not in {"AFN", "PKR"} and pul:
                return False
            return value <= cls.max_value and cls._spell(value) is not None

        if any(char.isspace() for char in token):
            parts = token.split()
            return len(parts) > 1 and all(
                cls._is_supported_numeric_expression(part) for part in parts
            )

        decimal = cls._DECIMAL_PATTERN.fullmatch(token)
        if decimal is not None:
            integer = decimal.group("integer")
            if len(integer) > 1 and unicodedata.decimal(integer[0]) == 0:
                return False
            try:
                integer_value = int(
                    "".join(str(unicodedata.decimal(char)) for char in integer)
                )
                fraction_values = [
                    unicodedata.decimal(char) for char in decimal.group("fraction")
                ]
            except (TypeError, ValueError):
                return False
            return cls._spell(integer_value) is not None and all(
                cls._spell(value) is not None for value in fraction_values
            )

        signed = cls._SIGNED_CARDINAL_PATTERN.fullmatch(token)
        if signed is None:
            return False
        number = signed.group("number")
        if len(number) > 1 and unicodedata.decimal(number[0]) == 0:
            return False
        try:
            value = int("".join(str(unicodedata.decimal(char)) for char in number))
        except (TypeError, ValueError):
            return False
        return cls._spell(value) is not None

    @classmethod
    def protect_unsupported_numbers(
        cls,
        text: str,
        supported_pattern=None,
        currency_markers=None,
        additional_pattern=None,
    ):
        """Protect unsupported expressions while allowing sourced local currencies."""
        patterns = [
            cls._AFN_CANDIDATE_PATTERN,
            cls._AMBIGUOUS_NUMERIC_SEQUENCE_PATTERN,
        ]
        if additional_pattern is not None:
            patterns.append(additional_pattern)
        combined_pattern = regex.compile(
            "(?:"
            + "|".join(
                pattern.pattern
                for pattern in (*patterns, cls._MALFORMED_NATIVE_GROUP_PATTERN)
            )
            + ")",
            flags=regex.IGNORECASE,
        )
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_numeric_expression,
            currency_markers=currency_markers,
            additional_pattern=combined_pattern,
        )

    @classmethod
    def _replace_afn_amounts(cls, text: str) -> str:
        """Render AFN with validated pul fractions; retain other codes as needed."""

        def replace(match: regex.Match[str]) -> str:
            if not cls._is_supported_numeric_expression(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            currency_token = match.group("prefix") or match.group("suffix")
            currency = "AFN" if currency_token == "؋" else currency_token.upper()
            parsed = cls._parse_afn_amount(amount)
            if parsed is None:
                return match.group()
            value, pul = parsed
            if currency == "IRR":
                # Pashto speakers also live in Iran. Keep its explicit ISO
                # code because this normalizer has no validated Pashto
                # sentence-level rendering for Iranian rial.
                number = cls._spell(value)
                if number is None:
                    return match.group()
                sign = match.group("sign")
                sign_word = (
                    "منفي " if sign in {"-", "−"} else "مثبت " if sign == "+" else ""
                )
                return f"{sign_word}{number} IRR"
            number = "يوه" if value == 1 else cls._spell(value)
            if number is None:
                return match.group()
            sign = match.group("sign")
            sign_word = (
                "منفي " if sign in {"-", "−"} else "مثبت " if sign == "+" else ""
            )
            if currency in {"AFN", "PKR"}:
                parts = []
                if value or not pul or currency == "PKR":
                    major_unit = "افغانۍ" if currency == "AFN" else "روپۍ"
                    parts.append(f"{number} {major_unit}")
                if pul:
                    if currency == "AFN":
                        pul_words = "يو پول" if pul == 1 else f"{cls._spell(pul)} پوله"
                    else:
                        pul_words = (
                            "يوه پيسه" if pul == 1 else f"{cls._spell(pul)} پيسې"
                        )
                    parts.append(pul_words)
                return sign_word + " او ".join(parts)
            return f"{sign_word}{number} روپۍ"

        return cls._AFN_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _parse_afn_amount(cls, amount: str) -> tuple[int, int] | None:
        """Parse an exact AFN amount into whole afghani and pul components."""
        whole, decimal_mark, fraction = amount.partition(".")
        if decimal_mark and not 1 <= len(fraction) <= 2:
            return None
        if len(whole) > 1 and unicodedata.decimal(whole[0]) == 0:
            return None
        try:
            value = int("".join(str(unicodedata.decimal(char)) for char in whole))
            pul = (
                int(
                    "".join(str(unicodedata.decimal(char)) for char in fraction).ljust(
                        2, "0"
                    )
                )
                if fraction
                else 0
            )
        except (TypeError, ValueError):
            return None
        if value > cls.max_value or pul > 99:
            return None
        return value, pul


class PashtoWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert sourced Pashto cardinal phrases through one million.

    Attributes:
        digits_to_words_normalizer_class: Paired reverse converter for API metadata.
        max_value: Largest cardinal value accepted by this parser.
    """

    digits_to_words_normalizer_class = PashtoDigitsToWordsNumberNormalizer
    # Keep the forward parser's independently validated range separate from
    # the expanded digit-to-words renderer above.
    max_value = 1_000_000
    _WORD_PATTERN = regex.compile(r"[\p{L}\p{M}]+")
    _forms = {
        tuple(unicodedata.normalize("NFC", phrase).lower().split()): value
        for value, phrase in PASHTO_CARDINAL_FORMS.items()
    }
    _forms.update(
        {
            tuple(unicodedata.normalize("NFC", phrase).lower().split()): value
            for phrase, value in _PASHTO_COMPOUND_FORMS.items()
        }
    )
    # The Pashto introductory course uses the Persian-yeh spelling ``میلیون``
    # (with and without the coefficient ``یو``) in addition to Omniglot's
    # Arabic-yeh ``ميليون``. Accept these exact one-million forms; larger
    # million compositions remain outside the parser's validated scope.
    _forms[tuple("میلیون".split())] = 1_000_000
    _forms[("یو", "میلیون")] = 1_000_000
    # The table renderer preserves Omniglot's spacing, but textbook and
    # grammar sources also attest these fused spellings as ordinary cardinals.
    # Preserve the yeh variants as targeted aliases; do not fold letters
    # globally because Pashto script distinctions matter outside numerals.
    _forms.update(
        {
            ("یوولس",): 11,
            ("یولس",): 11,
            ("دیارلس",): 13,
            ("ديارلس",): 13,
            ("څوارلس",): 14,
            ("څورلس",): 14,
            ("پنځلس",): 15,
            ("اوولس",): 17,
            ("اتلس",): 18,
            ("نونس",): 19,
        }
    )
    _under_100_forms = {
        phrase: value for phrase, value in _forms.items() if 0 <= value < 100
    }
    _under_100_forms[("یو",)] = 1
    _scale_words = frozenset({"سل", "سوه", "زر", "زره", "ميليون"})
    # These sourced scale spellings are recognized as number-run boundaries
    # so unsupported lakh/billion compositions are preserved as a whole
    # instead of partially converting their adjacent supported components.
    _unsupported_scale_words = frozenset(
        {"لک", "لکه", "میلیونه", "میلیارد", "میلیارده"}
    )
    _number_words = (
        {word for phrase in _forms for word in phrase}
        | _scale_words
        | _unsupported_scale_words
        | {"او"}
    )
    _ambiguous_standalone_one = {"يو", "یو"}
    # The parser intentionally handles cardinal integers only. Pashto writing
    # guidance treats decimal expressions and percentages as distinct number
    # types; do not convert just the cardinal part of those phrases.
    _unsupported_number_context_words = frozenset(
        {"اعشاريه", "اعشاريې", "سلنه", "فیصدي", "فيصدي"}
    )

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        # The listed one form is also a determiner; retain it without an
        # unambiguous multiword numeric context.
        return (
            word in cls._number_words
            and word != "او"
            and word not in cls._ambiguous_standalone_one
        )

    @classmethod
    def _parse_under_100(cls, words: list[str], start: int) -> tuple[int, int] | None:
        """Parse the longest table-backed value below one hundred."""
        for stop in range(len(words), start, -1):
            value = cls._under_100_forms.get(tuple(words[start:stop]))
            if value is not None:
                return value, stop
        return None

    @classmethod
    def _parse_under_1000(cls, words: list[str], start: int) -> tuple[int, int] | None:
        """Parse Pashto hundred groups and the required hundred linker.

        Tegey and Robson document ``سل`` for one hundred, plural ``سوه``
        after a coefficient for other hundreds, and ``او`` between one
        hundred and its remainder. For other hundreds that linker is
        optional.
        """
        cursor = start
        if words[cursor : cursor + 2] in (["یو", "سل"], ["يو", "سل"]):
            value, cursor = 100, cursor + 2
        elif words[cursor : cursor + 1] == ["سل"]:
            value, cursor = 100, cursor + 1
        else:
            coefficient = cls._parse_under_100(words, start)
            if coefficient is None:
                return None
            coefficient_value, coefficient_end = coefficient
            if (
                coefficient_end < len(words)
                and words[coefficient_end] == "سوه"
                and coefficient_value > 1
            ):
                value = coefficient_value * 100
                cursor = coefficient_end + 1
            else:
                return coefficient

        if cursor == len(words):
            return value, cursor

        # A lone hundred requires the linker; after plural hundreds either
        # linked or unlinked remainders are attested by the grammar.
        if words[cursor] == "او":
            remainder_start = cursor + 1
        elif value == 100:
            return value, cursor
        else:
            remainder_start = cursor
        remainder = cls._parse_under_100(words, remainder_start)
        if remainder is None:
            return value, cursor
        remainder_value, remainder_end = remainder
        if remainder_value == 0:
            return value, cursor
        return value + remainder_value, remainder_end

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None

        # The CAL grammar documents plural ``زره`` for multiple thousands,
        # units before tens, and the same descending order as English for the
        # groups above one thousand. Keep the supported composition bounded
        # below one million; the million itself remains an exact table entry.
        if words[start] == "زر":
            return 1_000, start + 1
        coefficient = cls._parse_under_1000(words, start)
        if coefficient is not None:
            value, end = coefficient
            if end < len(words) and words[end] in {"زر", "زره"}:
                singular = words[end] == "زر"
                if (value == 1) != singular or value == 0:
                    return None
                total = value * 1_000
                end += 1
                if end < len(words):
                    remainder = cls._parse_under_1000(words, end)
                    if remainder is not None:
                        remainder_value, remainder_end = remainder
                        if remainder_value == 0:
                            return None
                        total += remainder_value
                        end = remainder_end
                return total, end
            if not (end == start + 1 and words[start] in cls._ambiguous_standalone_one):
                return value, end

        # Preserve the exact one-million scale anchor. It is not evidence for
        # a composed million grammar.
        for stop in range(len(words), start, -1):
            phrase = tuple(words[start:stop])
            if stop == start + 1 and phrase[0] in cls._ambiguous_standalone_one:
                continue
            value = cls._forms.get(phrase)
            if value is not None:
                return value, stop
        return None

    @classmethod
    def _is_number_boundary(cls, words: list[str], start: int, end: int) -> bool:
        """Treat ``او`` as a list boundary unless it follows a scale group."""
        if end >= len(words) or words[end] != "او":
            return False
        return not any(word in cls._scale_words for word in words[start:end])
