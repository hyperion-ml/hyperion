"""Kannada cardinal and marked numeric-expression normalization.

Canonical standalone forms and Indian scale grouping follow the AI4Bharat
Indic number-to-words table, checked against the Kannaḍa Kalike numeral guide
and the VTU Vyavahārika Kannada textbook. The source table's duplicated
entry for 83 is corrected using independent Kannada number charts.

References:
https://github.com/AI4Bharat/indic-numtowords/blob/master/indic_numtowords/kan/data/nums.py
https://kannadakalike.org/grammar/numerals
https://vtu.ac.in/pdf/cbcs/201718/kan2.pdf
https://www.sletubalapa.in/Banni-Kannada-Maathadi/2-general-words
https://samagra.kite.kerala.gov.in/files/samagra-resource/uploads/tbookscmq/VOL1/STD6/MathsKannada/MathsKannada.pdf
https://textbooksarchives.scert.kerala.gov.in/consolidated%20pdf/STANDARD%20WISE/Standard%207/TB_7_2014_510%5BK%5D_MATHS_PART%202.pdf
https://anuvadasampada.azimpremjiuniversity.edu.in/684/1/Percentages.pdf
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

_KANNADA_SMALL_NUMBERS = (
    "ಸೊನ್ನೆ",
    "ಒಂದು",
    "ಎರಡು",
    "ಮೂರು",
    "ನಾಲ್ಕು",
    "ಐದು",
    "ಆರು",
    "ಏಳು",
    "ಎಂಟು",
    "ಒಂಬತ್ತು",
    "ಹತ್ತು",
    "ಹನ್ನೊಂದು",
    "ಹನ್ನೆರಡು",
    "ಹದಿಮೂರು",
    "ಹದಿನಾಲ್ಕು",
    "ಹದಿನೈದು",
    "ಹದಿನಾರು",
    "ಹದಿನೇಳು",
    "ಹದಿನೆಂಟು",
    "ಹತ್ತೊಂಬತ್ತು",
    "ಇಪ್ಪತ್ತು",
    "ಇಪ್ಪತ್ತೊಂದು",
    "ಇಪ್ಪತ್ತೆರಡು",
    "ಇಪ್ಪತ್ತ್ಮೂರು",
    "ಇಪ್ಪತ್ನಾಲ್ಕು",
    "ಇಪ್ಪತ್ತೈದು",
    "ಇಪ್ಪತ್ತಾರು",
    "ಇಪ್ಪತ್ತೇಳು",
    "ಇಪ್ಪತ್ತೆಂಟು",
    "ಇಪ್ಪತ್ತೊಂಬತ್ತು",
    "ಮೂವತ್ತು",
    "ಮೂವತ್ತೊಂದು",
    "ಮೂವತ್ತೆರಡು",
    "ಮೂವತ್ತ್ಮೂರು",
    "ಮೂವತ್ನಾಲ್ಕು",
    "ಮೂವತ್ತೈದು",
    "ಮೂವತ್ತಾರು",
    "ಮೂವತ್ತೇಳು",
    "ಮೂವತ್ತೆಂಟು",
    "ಮೂವತ್ತೊಂಬತ್ತು",
    "ನಲವತ್ತು",
    "ನಲವತ್ತೊಂದು",
    "ನಲವತ್ತೆರಡು",
    "ನಲವತ್ತ್ಮೂರು",
    "ನಲವತ್ನಾಲ್ಕು",
    "ನಲವತ್ತೈದು",
    "ನಲವತ್ತಾರು",
    "ನಲವತ್ತೇಳು",
    "ನಲವತ್ತೆಂಟು",
    "ನಲವತ್ತೊಂಬತ್ತು",
    "ಐವತ್ತು",
    "ಐವತ್ತೊಂದು",
    "ಐವತ್ತೆರಡು",
    "ಐವತ್ತ್ಮೂರು",
    "ಐವತ್ತ್ನಾಲ್ಕು",
    "ಐವತ್ತೈದು",
    "ಐವತ್ತಾರು",
    "ಐವತ್ತೇಳು",
    "ಐವತ್ತೆಂಟು",
    "ಐವತ್ತೊಂಬತ್ತು",
    "ಅರವತ್ತು",
    "ಅರವತ್ತೊಂದು",
    "ಅರವತ್ತೆರಡು",
    "ಅರವತ್ತ್ಮೂರು",
    "ಅರವತ್ನಾಲ್ಕು",
    "ಅರವತ್ತೈದು",
    "ಅರವತ್ತಾರು",
    "ಅರವತ್ತೇಳು",
    "ಅರವತ್ತೆಂಟು",
    "ಅರವತ್ತೊಂಬತ್ತು",
    "ಎಪ್ಪತ್ತು",
    "ಎಪ್ಪತ್ತೊಂದು",
    "ಎಪ್ಪತ್ತೆರಡು",
    "ಎಪ್ಪತ್ತ್ಮೂರು",
    "ಎಪ್ಪತ್ತ್ನಾಲ್ಕು",
    "ಎಪ್ಪತ್ತೈದು",
    "ಎಪ್ಪತ್ತಾರು",
    "ಎಪ್ಪತ್ತೇಳು",
    "ಎಪ್ಪತ್ತೆಂಟು",
    "ಎಪ್ಪತ್ತೊಂಬತ್ತು",
    "ಎಂಬತ್ತು",
    "ಎಂಬತ್ತೊಂದು",
    "ಎಂಬತ್ತೆರಡು",
    "ಎಂಬತ್ತ್ಮೂರು",
    "ಎಂಬತ್ತ್ನಾಲ್ಕು",
    "ಎಂಬತ್ತೈದು",
    "ಎಂಬತ್ತಾರು",
    "ಎಂಬತ್ತೇಳು",
    "ಎಂಬತ್ತೆಂಟು",
    "ಎಂಬತ್ತೊಂಬತ್ತು",
    "ತೊಂಬತ್ತು",
    "ತೊಂಬತ್ತೊಂದು",
    "ತೊಂಬತ್ತೆರಡು",
    "ತೊಂಬತ್ತ್ಮೂರು",
    "ತೊಂಬತ್ತ್ನಾಲ್ಕು",
    "ತೊಂಬತ್ತೈದು",
    "ತೊಂಬತ್ತಾರು",
    "ತೊಂಬತ್ತೇಳು",
    "ತೊಂಬತ್ತೆಂಟು",
    "ತೊಂಬತ್ತೊಂಬತ್ತು",
)

_KANNADA_HUNDREDS = {
    1: "ನೂರ",
    2: "ಇನ್ನೂರ",
    3: "ಮುನ್ನೂರ",
    4: "ನಾನ್ನೂರ",
    5: "ಐನೂರ",
    6: "ಆರುನೂರ",
    7: "ಏಳುನೂರ",
    8: "ಎಂಟುನೂರ",
    9: "ಒಂಬೈನೂರ",
}

_KANNADA_SMALL_VALUES = {
    word: value for value, word in enumerate(_KANNADA_SMALL_NUMBERS)
}
# AI4Bharat's Kannada table records these independently attested lexical
# alternatives. Keep them as targeted numeric aliases, including in scale
# coefficients, while the reverse renderer uses the canonical spellings above.
_KANNADA_SMALL_VALUES.update({"ನಾಕು": 4, "ನಾಲಕ್ಕು": 4, "ಯೋಳು": 7})
_KANNADA_HUNDRED_EXACT = {
    100: "ನೂರು",
    200: "ಇನ್ನೂರು",
    300: "ಮುನ್ನೂರು",
    400: "ನಾನ್ನೂರು",
    500: "ಐನೂರು",
    600: "ಆರುನೂರು",
    700: "ಏಳುನೂರು",
    800: "ಎಂಟುನೂರು",
    900: "ಒಂಬೈನೂರು",
}
_KANNADA_HUNDRED_VALUES = {
    word: value for value, word in _KANNADA_HUNDRED_EXACT.items()
}
_KANNADA_HUNDRED_STEM_VALUES = {
    word: value for value, word in _KANNADA_HUNDREDS.items()
}
_KANNADA_SCALE_VALUES = {
    "ಸಾವಿರ": 1_000,
    "ಸಾವಿರದ": 1_000,
    "ಲಕ್ಷ": 100_000,
    "ಲಕ್ಷದ": 100_000,
    "ಕೋಟಿ": 10_000_000,
}
_KANNADA_TENS_PREFIX_VALUES = {
    "ಇಪ್ಪತ್ತ": 20,
    "ಮೂವತ್ತ": 30,
    "ನಲವತ್ತ": 40,
    "ಐವತ್ತ": 50,
    "ಅರವತ್ತ": 60,
    "ಎಪ್ಪತ್ತ": 70,
    "ಎಂಬತ್ತ": 80,
    "ತೊಂಬತ್ತ": 90,
}


class KannadaDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Kannada cardinal and marked numeric expressions.

    Attributes:
        max_value: Largest supported nonnegative integer component.
    """

    max_value = 999_999_999_999
    _small = _KANNADA_SMALL_NUMBERS
    _hundreds = _KANNADA_HUNDREDS
    _kannada_digits = str.maketrans("೦೧೨೩೪೫೬೭೮೯", "0123456789")
    _number_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])\d+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-]|[.,](?=\d))"
    )
    _INR_NUMBER_TEXT = (
        r"(?:\p{Nd}{1,3}(?:,\p{Nd}{2})*,\p{Nd}{3}|"
        r"\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
        r"(?:\.\p{Nd}{1,2})?"
    )
    _INR_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])"
        rf"(?P<sign_before>[+\-−]?)(?:"
        rf"(?P<prefix>INR|₹)\s*(?P<sign_after>[+\-−]?)\s*"
        rf"(?P<prefix_amount>{_INR_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_INR_NUMBER_TEXT})\s*(?P<suffix>INR|₹))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _INR_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<sign>[+\-−]?)(?:(?:INR|₹)\s*[+\-−]?\s*"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*(?:INR|₹))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )

    def __call__(self, text: str) -> str:
        """Expand supported Kannada integers and numeric expressions.

        Args:
            text: Text containing ASCII or Kannada decimal digits.

        Returns:
            Text with supported cardinal tokens spelled in Kannada.
        """
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=self._INR_CANDIDATE_PATTERN,
        )
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._replace_inr_amounts(text)
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="ದಶಮಾಂಶ ಬಿಂದು",
            negative_word="ಋಣಾತ್ಮಕ",
            percent_words=" ಶೇಕಡಾ",
            grouping_separators=(",",),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        text = text.translate(self._kannada_digits)
        text = self._number_pattern.sub(self._replace, text)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _parse_inr_amount(cls, amount: str) -> tuple[int, int] | None:
        """Parse a rupee amount with Indian or western comma grouping."""
        integer_text, decimal_mark, fraction_text = amount.partition(".")
        if decimal_mark and (not fraction_text or len(fraction_text) > 2):
            return None
        groups = integer_text.split(",")
        if len(groups) > 1:
            indian = (
                1 <= len(groups[0]) <= 3
                and len(groups[-1]) == 3
                and all(len(group) == 2 for group in groups[1:-1])
            )
            western = 1 <= len(groups[0]) <= 3 and all(
                len(group) == 3 for group in groups[1:]
            )
            if not (indian or western):
                return None
        try:
            whole = "".join(
                str(unicodedata.decimal(char)) for char in integer_text if char != ","
            )
            fractional = "".join(
                str(unicodedata.decimal(char)) for char in fraction_text
            )
            if not whole or (len(whole) > 1 and whole.startswith("0")):
                return None
            rupees = int(whole)
            paise = int(fractional.ljust(2, "0")) if fractional else 0
        except (ValueError, TypeError):
            return None
        if rupees > cls.max_value:
            return None
        return rupees, paise

    @classmethod
    def _is_supported_inr_amount(cls, token: str) -> bool:
        match = cls._INR_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_inr_amount(amount) is not None

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        if cls._is_supported_inr_amount(token):
            return True
        scientific = cls._scientific_components(token)
        if scientific is not None:
            _, integer_digits, _, _, _ = scientific
            return not (len(integer_digits) > 1 and integer_digits.startswith("0"))
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(".",),
            grouping_separators=(",",),
            ambiguous_three_digit_fraction=False,
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Kannada scientific notation with dot-decimal mantissas."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render a power-of-ten expression without evaluating its exponent."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return match.group()

        mantissa = self._spell(int(integer_digits))
        if fraction_digits:
            mantissa += " ದಶಮಾಂಶ ಬಿಂದು " + " ".join(
                self._small[int(digit)] for digit in fraction_digits
            )
        if sign in {"-", "−"}:
            mantissa = f"ಋಣಾತ್ಮಕ {mantissa}"
        elif sign == "+":
            mantissa = f"ಧನಾತ್ಮಕ {mantissa}"

        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = f"ಋಣಾತ್ಮಕ {exponent}"
        elif exponent_sign == "+":
            exponent = f"ಧನಾತ್ಮಕ {exponent}"
        return f"{mantissa} ಗುಣಿಸಿ ಹತ್ತರ ಘಾತ {exponent}"

    def _replace_inr_amounts(self, text: str) -> str:
        """Render explicitly marked Indian rupee amounts."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_inr_amount(token):
                return token
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            rupees, paise = self._parse_inr_amount(amount)
            parts = []
            if rupees or not paise:
                parts.extend((self._spell(rupees), "ರೂಪಾಯಿ"))
            if paise:
                parts.extend((self._spell(paise), "ಪೈಸೆ"))
            words = " ".join(parts)
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if sign in {"-", "−"}:
                words = "ಋಣಾತ್ಮಕ " + words
            elif sign == "+":
                words = "ಧನಾತ್ಮಕ " + words
            return words

        return self._INR_AMOUNT_PATTERN.sub(replace, text)

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_thousand(self, value: int) -> str:
        if value < 100:
            return self._small[value]
        hundreds, remainder = divmod(value, 100)
        if remainder == 0:
            return _KANNADA_HUNDRED_EXACT[hundreds * 100]
        return f"{self._hundreds[hundreds]} {self._small[remainder]}"

    def _scale(self, count: int, scale: str, remainder: bool) -> str:
        count_words = self._spell(count)
        if scale == "crore":
            return f"{count_words} ಕೋಟಿ"
        if scale == "lakh":
            if count == 1:
                return "ಒಂದು ಲಕ್ಷದ" if remainder else "ಒಂದು ಲಕ್ಷ"
            return f"{count_words} ಲಕ್ಷದ" if remainder else f"{count_words} ಲಕ್ಷ"
        if scale == "thousand":
            if count == 1:
                return "ಸಾವಿರದ" if remainder else "ಸಾವಿರ"
            return f"{count_words} ಸಾವಿರದ" if remainder else f"{count_words} ಸಾವಿರ"
        raise ValueError(f"Unknown Kannada scale: {scale}")

    def _spell(self, value: int) -> str:
        if value < 1_000:
            return self._under_thousand(value)
        parts = []
        for scale_value, scale_name in (
            (10_000_000, "crore"),
            (100_000, "lakh"),
            (1_000, "thousand"),
        ):
            count, value = divmod(value, scale_value)
            if count:
                parts.append(self._scale(count, scale_name, bool(value)))
        if value:
            parts.append(self._under_thousand(value))
        return " ".join(parts)


class KannadaWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert supported Kannada cardinal word expressions to digits.

    Attributes:
        max_value: Largest integer accepted by the forward parser.
        digits_to_words_normalizer_class: Paired digit-to-words converter.
    """

    digits_to_words_normalizer_class = KannadaDigitsToWordsNumberNormalizer
    _zero_words = frozenset(["ಸೊನ್ನೆ"])
    max_value = 999_999_999
    _number_words = (
        set(_KANNADA_SMALL_VALUES)
        | set(_KANNADA_HUNDRED_VALUES)
        | set(_KANNADA_HUNDRED_STEM_VALUES)
        | set(_KANNADA_SCALE_VALUES)
        | set(_KANNADA_TENS_PREFIX_VALUES)
    )
    _fractional_prefixes = {"ಮೂರೂವರೆ", "ಎರಡೂಕಾಲು", "ಒಂದೂವರೆ", "ಅರ್ಧ", "ಕಾಲು"}

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _accept_number_span_at(cls, words: list[str], start: int) -> bool:
        word = words[start]
        if word == "ಒಂದು":
            return start + 1 < len(words) and words[start + 1] in cls._number_words
        return True

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False
        if words[start] in {"ಸಾವಿರ", "ಸಾವಿರದ", "ಲಕ್ಷ", "ಲಕ್ಷದ", "ಕೋಟಿ"}:
            previous = cls._previous_word_in_sentence(text, matches, start)
            if previous in cls._fractional_prefixes:
                return False
        return True

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        total = 0
        last_scale = float("inf")
        index = start
        consumed = False

        while index < len(words):
            segment = cls._parse_under_thousand(words, index)
            if segment is None:
                if words[index] not in _KANNADA_SCALE_VALUES:
                    break
                if consumed:
                    return None
                # A bare scale word represents one scale unit in Kannada.
                coefficient, after_segment = 1, index
            else:
                coefficient, after_segment = segment

            if (
                after_segment < len(words)
                and words[after_segment] in _KANNADA_SCALE_VALUES
            ):
                scale_word = words[after_segment]
                scale = _KANNADA_SCALE_VALUES[scale_word]
                if scale >= last_scale or coefficient <= 0:
                    return None
                has_remainder = after_segment + 1 < len(words) and cls._is_number_word(
                    words[after_segment + 1]
                )
                if scale_word.endswith("ದ") and not has_remainder:
                    return None
                total += coefficient * scale
                last_scale = scale
                index = after_segment + 1
                consumed = True
                continue

            if segment is None:
                break
            if total and coefficient == 0:
                # Do not absorb a zero as a remainder after a nonzero scale.
                return None
            total += coefficient
            index = after_segment
            consumed = True
            break

        if not consumed:
            return None
        return total, index

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        word = words[start]
        if word in _KANNADA_HUNDRED_VALUES:
            return _KANNADA_HUNDRED_VALUES[word], start + 1
        if word in _KANNADA_HUNDRED_STEM_VALUES:
            if start + 1 >= len(words) or words[start + 1] not in _KANNADA_SMALL_VALUES:
                return None
            remainder = _KANNADA_SMALL_VALUES[words[start + 1]]
            if remainder == 0:
                # A zero is not a valid additive remainder in a fused
                # hundred construction. Preserve the whole malformed phrase.
                return None
            return (
                _KANNADA_HUNDRED_STEM_VALUES[word] * 100 + remainder,
                start + 2,
            )
        if word in _KANNADA_TENS_PREFIX_VALUES:
            if start + 1 >= len(words) or words[start + 1] not in _KANNADA_SMALL_VALUES:
                return None
            unit = _KANNADA_SMALL_VALUES[words[start + 1]]
            if not 1 <= unit <= 9:
                return None
            return _KANNADA_TENS_PREFIX_VALUES[word] + unit, start + 2
        if word in _KANNADA_SMALL_VALUES:
            return _KANNADA_SMALL_VALUES[word], start + 1
        return None
