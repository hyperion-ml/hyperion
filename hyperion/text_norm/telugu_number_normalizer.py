"""Telugu cardinal and marked numeric-expression normalization.

Cardinal forms follow Telugu.cc, Omniglot, and Telugu Wikibooks. Decimal,
negative, percentage, and INR vocabulary follows Andhra Pradesh/Telangana
mathematics materials and Government of India financial-literacy material.
Scientific notation follows Telugu mathematics materials and the technical
term for an exponent documented in Telugu physics sources.

References:
https://telugu.cc/numbers
https://www.omniglot.com/language/numbers/telugu.htm
https://en.wikibooks.org/wiki/Telugu/Numbers
https://cse.ap.gov.in/downloadBooks/Maths%20Books/7_Maths_SEM-1_Textbook.pdf/7
https://cse.ap.gov.in/downloadBooks/Maths%20Books/6_Maths_SEM-1_Textbook.pdf/6
https://www.pmjdy.gov.in/files/Financial-Literacy/flc-skilling-material/Telugu/Presentation-telugu.pdf
https://scert.odisha.gov.in/wp-content/uploads/2024/06/Ganita-VI-Telugu-1_11zon.pdf
https://www.cs.ucdavis.edu/~vemuri/TeluguBooks/TwentiethCenturyphysics.pdf
https://te.khanacademy.org/math/class-7-tg/x476671d9fb9d8978%3Apowers-and-exponents/x476671d9fb9d8978%3Aexpressing-large-numbers-in-standard-form/v/introduction-to-scientific-notation-indian-accent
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

_TELUGU_SMALL = (
    "సున్నా",
    "ఒకటి",
    "రెండు",
    "మూడు",
    "నాలుగు",
    "ఐదు",
    "ఆరు",
    "ఏడు",
    "ఎనిమిది",
    "తొమ్మిది",
    "పది",
    "పదకొండు",
    "పన్నెండు",
    "పదమూడు",
    "పద్నాలుగు",
    "పదిహేను",
    "పదహారు",
    "పదిహేడు",
    "పద్దెనిమిది",
    "పందొమ్మిది",
)
_TELUGU_TENS = {
    2: "ఇరవై",
    3: "ముప్పై",
    4: "నలభై",
    5: "యాభై",
    6: "అరవై",
    7: "డెబ్బై",
    8: "ఎనభై",
    9: "తొంభై",
}
_TELUGU_SMALL_VALUES = {word: value for value, word in enumerate(_TELUGU_SMALL)}
_TELUGU_SMALL_VALUES.update({"సున్న": 0, "అయిదు": 5})
_TELUGU_SMALL_VALUES.update({"పధ్నాలుగు": 14, "పదునయిదు": 15, "పధ్ధెనిమిది": 18})
_TELUGU_TENS_VALUES = {word: value * 10 for value, word in _TELUGU_TENS.items()}
_TELUGU_SCALE_VALUES = {
    "కోటి": 10_000_000,
    "కోట్లు": 10_000_000,
    "లక్ష": 100_000,
    "లక్షలు": 100_000,
    "లక్షల": 100_000,
    "లక్షా": 100_000,
    "వెయ్యి": 1_000,
    "వేలు": 1_000,
    "వేల": 1_000,
}
_TELUGU_BARE_SCALE_VALUES = {"కోటి": 10_000_000, "లక్ష": 100_000, "వెయ్యి": 1_000}
_TELUGU_HUNDRED_VALUES = {"వంద": 100, "నూరు": 100}
_TELUGU_HUNDRED_MULTIPLIERS = {"వందలు": 100, "వందల": 100}
_TELUGU_FRACTION_WORDS = {"ఒకటిన్నర", "రెండున్నర", "మూడున్నర"}
_TELUGU_MAX_VALUE = 999_999_999_999
_TELUGU_WORD_TO_DIGITS_MAX_VALUE = 999_999_999


class TeluguDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Telugu cardinals using lakh/crore grouping.

    Attributes:
        max_value: Largest supported value (99,999 crore).
    """

    max_value = _TELUGU_MAX_VALUE
    _small = _TELUGU_SMALL
    _tens = _TELUGU_TENS
    _telugu_digits = str.maketrans("౦౧౨౩౪౫౬౭౮౯", "0123456789")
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
    _SCIENTIFIC_PATTERN = regex.compile(
        r"(?<![\w.,])(?P<mantissa>[+\-−]?\p{Nd}+(?:[.,]\p{Nd}+)?)"
        r"(?:[eE](?P<exponent>[+\-−]?\p{Nd}+)|"
        r"\s*[×x*·⋅]\s*10(?:\^\s*(?P<power>[+\-−]?\p{Nd}+)|"
        r"\*\*\s*(?P<power2>[+\-−]?\p{Nd}+)|"
        r"(?P<superscript>[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)))"
        r"(?P<percent>[%％])?(?![\w.,/:\-−]\p{Nd})"
    )
    _SCIENTIFIC_CANDIDATE_PATTERN = regex.compile(
        r"(?<!\w)[+\-−]?\p{Nd}+(?:[.,:/\-−]\p{Nd}+)*(?:[eE]|"
        r"\s*[×x*·⋅]\s*10(?:\^|\*\*))"
        r"[+\-−]?(?:\p{Nd}+(?:[.,:/\-−]\p{Nd}+)*)?(?:[%％])?(?!\w)"
    )

    def __call__(self, text: str) -> str:
        """Expand Telugu cardinals and supported marked numeric expressions.

        Args:
            text: Text containing ASCII or Telugu decimal digits.

        Returns:
            Text with supported integers spelled in Telugu.
        """
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=regex.compile(
                rf"(?:{self._INR_CANDIDATE_PATTERN.pattern}|"
                rf"{self._SCIENTIFIC_CANDIDATE_PATTERN.pattern})",
                flags=self._INR_CANDIDATE_PATTERN.flags
                | self._SCIENTIFIC_CANDIDATE_PATTERN.flags,
            ),
        )
        text = self._replace_scientific_expressions(text)
        text = self._replace_inr_amounts(text)
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="దశాంశ బిందువు",
            negative_word="ఋణాత్మక",
            percent_words=" శాతం",
            grouping_separators=(",",),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        text = text.translate(self._telugu_digits)
        text = self._number_pattern.sub(self._replace, text)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _parse_inr_amount(cls, amount: str) -> tuple[int, int] | None:
        """Parse Indian rupees with Indian or western comma grouping."""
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
            fraction = "".join(str(unicodedata.decimal(char)) for char in fraction_text)
            if not whole or (len(whole) > 1 and whole.startswith("0")):
                return None
            rupees = int(whole)
            paise = int(fraction.ljust(2, "0")) if fraction else 0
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
        if match.group("sign_before") == "+" or match.group("sign_after") == "+":
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_inr_amount(amount) is not None

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        return (
            cls._is_supported_scientific_expression(token)
            or cls._is_supported_inr_amount(token)
            or (
                BaseNumberNormalizer._is_supported_decimal_percent_expression(
                    token,
                    max_value=cls.max_value,
                    decimal_separators=(".",),
                    grouping_separators=(",",),
                    ambiguous_three_digit_fraction=False,
                )
            )
        )

    @classmethod
    def _parse_scientific_expression(
        cls, match: regex.Match[str]
    ) -> tuple[int, str | None, str, int, str, str] | None:
        mantissa_match = regex.fullmatch(
            r"(?P<sign>[+\-−]?)(?P<integer>\p{Nd}+)(?:[.,](?P<fraction>\p{Nd}+))?",
            match.group("mantissa"),
        )
        if mantissa_match is None:
            return None
        integer_digits = "".join(
            str(unicodedata.decimal(char)) for char in mantissa_match.group("integer")
        )
        try:
            integer = int(integer_digits)
        except (ValueError, TypeError):
            return None
        if integer > cls.max_value:
            return None
        fraction = mantissa_match.group("fraction")
        if fraction is not None:
            fraction = "".join(str(unicodedata.decimal(char)) for char in fraction)

        exponent_text = (
            match.group("exponent") or match.group("power") or match.group("power2")
        )
        superscript = match.group("superscript")
        if superscript is not None:
            exponent_sign = (
                "-"
                if superscript.startswith("⁻")
                else "+" if superscript.startswith("⁺") else ""
            )
            superscript = superscript.lstrip("⁺⁻").translate(
                str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
            )
            exponent_text = exponent_sign + superscript
        if exponent_text is None:
            return None
        exponent_text = "".join(
            (
                "-"
                if char == "−"
                else (
                    str(unicodedata.decimal(char))
                    if unicodedata.category(char) == "Nd"
                    else char
                )
            )
            for char in exponent_text
        )
        try:
            exponent = int(exponent_text)
        except (ValueError, TypeError):
            return None
        if abs(exponent) > cls.max_value:
            return None
        exponent_sign = (
            "-" if exponent < 0 else "+" if exponent_text.startswith("+") else ""
        )
        return (
            integer,
            fraction,
            mantissa_match.group("sign") or "",
            abs(exponent),
            exponent_sign,
            match.group("percent") or "",
        )

    @classmethod
    def _is_supported_scientific_expression(cls, token: str) -> bool:
        match = cls._SCIENTIFIC_PATTERN.fullmatch(token)
        return match is not None and cls._parse_scientific_expression(match) is not None

    def _replace_scientific_expressions(self, text: str) -> str:
        def replace(match: regex.Match[str]) -> str:
            parsed = self._parse_scientific_expression(match)
            if parsed is None:
                return match.group()
            integer, fraction, sign, exponent, exponent_sign, percent = parsed
            words = self._spell(integer)
            if fraction is not None:
                digits = " ".join(self._spell(int(digit)) for digit in fraction)
                words += " దశాంశ బిందువు " + digits
            if sign in {"-", "−"}:
                words = "ఋణాత్మక " + words
            elif sign == "+":
                words = "ధనాత్మక " + words
            exponent_words = self._spell(exponent)
            if exponent_sign == "-":
                exponent_words = "ఋణాత్మక " + exponent_words
            elif exponent_sign == "+":
                exponent_words = "ధనాత్మక " + exponent_words
            words += f" గుణించి పది ఘాతాంకం {exponent_words}"
            if percent:
                words += " శాతం"
            return words

        return self._SCIENTIFIC_PATTERN.sub(replace, text)

    def _replace_inr_amounts(self, text: str) -> str:
        """Render explicitly marked Indian rupee amounts in Telugu."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_inr_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            rupees, paise = self._parse_inr_amount(amount)
            parts = []
            if rupees or not paise:
                rupee_words = "ఒక" if rupees == 1 else self._spell(rupees)
                parts.extend((rupee_words, "రూపాయి" if rupees == 1 else "రూపాయలు"))
            if paise:
                paise_words = "ఒక" if paise == 1 else self._spell(paise)
                parts.extend((paise_words, "పైసా" if paise == 1 else "పైసలు"))
            words = " ".join(parts)
            if match.group("sign_before") or match.group("sign_after"):
                words = "ఋణాత్మక " + words
            return words

        return self._INR_AMOUNT_PATTERN.sub(replace, text)

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 20:
            return self._small[value]
        tens, units = divmod(value, 10)
        if not units:
            return self._tens[tens]
        return f"{self._tens[tens]} {self._small[units]}"

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        if not hundreds:
            return self._under_hundred(remainder)
        if hundreds == 1:
            prefix = "వంద" if not remainder else "నూట"
        else:
            prefix = (
                f"{self._small[hundreds]} వందలు"
                if not remainder
                else (f"{self._small[hundreds]} వందల")
            )
        return prefix if not remainder else f"{prefix} {self._under_hundred(remainder)}"

    def _scale_group(self, count: int, remainder: int, scale: str) -> str:
        number = self._spell(count)
        if scale == "crore":
            if count == 1:
                return "ఒక కోటి"
            return f"{number} కోట్లు"
        if scale == "lakh":
            if count == 1:
                return "ఒక లక్ష" if not remainder else "ఒక లక్షా"
            return f"{number} {'లక్షలు' if not remainder else 'లక్షల'}"
        if scale == "thousand":
            if count == 1:
                return "వెయ్యి" if not remainder else "ఒక వెయ్యి"
            return f"{number} {'వేలు' if not remainder else 'వేల'}"
        raise ValueError(f"unknown scale: {scale}")

    def _spell(self, value: int) -> str:
        if value < 100:
            return self._under_hundred(value)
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
                parts.append(self._scale_group(count, value, scale_name))
        if value:
            parts.append(self._under_thousand(value))
        return " ".join(parts)


class TeluguWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert supported Telugu cardinal expressions to digits.

    Attributes:
        max_value: Largest integer accepted by the forward parser.
        digits_to_words_normalizer_class: Paired digit-to-words converter.
    """

    digits_to_words_normalizer_class = TeluguDigitsToWordsNumberNormalizer
    max_value = _TELUGU_WORD_TO_DIGITS_MAX_VALUE
    _number_words = (
        set(_TELUGU_SMALL_VALUES)
        | set(_TELUGU_TENS_VALUES)
        | set(_TELUGU_SCALE_VALUES)
        | set(_TELUGU_HUNDRED_VALUES)
        | set(_TELUGU_HUNDRED_MULTIPLIERS)
        | {"నూట", "ఒక"}
    )
    _unsupported_number_context_words = frozenset(
        {
            "మొదటి",
            "ఒకటో",
            "రెండవ",
            "రెండవది",
            "మూడవ",
            "మూడవది",
            "నాలుగవ",
            "నాలుగవది",
            "ఐదవ",
            "ఐదవది",
            # Omniglot's ordinal column continues through twenty. Keep these
            # forms visible to the shared span guard so a supported cardinal
            # prefix is not converted out of an unsupported compound ordinal.
            "ఆరవ",
            "ఏడవ",
            "ఎనిమిదవ",
            "తొమ్మిదవ",
            "పదవ",
            "పదకొండవ",
            "పన్నెండవ",
            "పదమూడవ",
            "పధ్నాల్గవ",
            "పదిహేనవ",
            "పదహారవ",
            "పదిహేడవ",
            "పద్ధెనిమిదవ",
            "పందొమ్మిదవ",
            "ఇరువదవ",
        }
    )

    @classmethod
    def _normalize_word(cls, word: str) -> str:
        word = super()._normalize_word(word)
        # Omniglot lists several orthographic variants in addition to the
        # everyday spellings used by the paired renderer.
        return {
            "ఇరవై": "ఇరవై",
            "ముప్పై": "ముప్పై",
            "నలభై": "నలభై",
            "యాభై": "యాభై",
            "అరవై": "అరవై",
            "డెబ్బై": "డెబ్బై",
            "ఎనభై": "ఎనభై",
            "తొంభై": "తొంభై",
        }.get(word, word)

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _accept_number_span_at(cls, words: list[str], start: int) -> bool:
        if words[start] == "ఒక":
            return start + 1 < len(words) and words[start + 1] in _TELUGU_SCALE_VALUES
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
        # Bare ``N వేల`` is not accepted as a standalone Telugu cardinal in
        # this parser, but a following counted noun makes it a clear amount.
        if words[end - 1] == "వేల":
            following = cls._following_word_in_sentence(text, matches, end)
            if following is None:
                return False
        # Do not absorb a scale into a half-number, but do not let such a
        # phrase in the previous sentence suppress this cardinal either.
        if words[start] in _TELUGU_SCALE_VALUES:
            previous = cls._previous_word_in_sentence(text, matches, start)
            if previous in _TELUGU_FRACTION_WORDS:
                return False
        return True

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        word = words[start]
        if word == "ఒక":
            return 1, start + 1
        if word in _TELUGU_SMALL_VALUES:
            return _TELUGU_SMALL_VALUES[word], start + 1
        if word in _TELUGU_TENS_VALUES:
            value = _TELUGU_TENS_VALUES[word]
            if start + 1 < len(words) and words[start + 1] in _TELUGU_SMALL_VALUES:
                unit = _TELUGU_SMALL_VALUES[words[start + 1]]
                if 1 <= unit <= 9:
                    return value + unit, start + 2
            return value, start + 1
        return None

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        word = words[start]
        if word in _TELUGU_HUNDRED_VALUES:
            return _TELUGU_HUNDRED_VALUES[word], start + 1
        if word == "నూట":
            remainder = cls._parse_under_hundred(words, start + 1)
            if remainder is None or remainder[0] == 0:
                return None
            return 100 + remainder[0], remainder[1]

        leading = cls._parse_under_hundred(words, start)
        if leading is not None and leading[0] > 0 and leading[1] < len(words):
            hundred_word = words[leading[1]]
            if hundred_word in _TELUGU_HUNDRED_MULTIPLIERS:
                if leading[0] == 1:
                    return None
                value = leading[0] * 100
                after = leading[1] + 1
                if hundred_word == "వందలు":
                    return value, after
                remainder = cls._parse_under_hundred(words, after)
                if remainder is not None and remainder[0] > 0:
                    return value + remainder[0], remainder[1]
                return None
        return cls._parse_under_hundred(words, start)

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        total = 0
        last_scale = float("inf")
        index = start
        consumed = False

        while index < len(words):
            if words[index] in _TELUGU_BARE_SCALE_VALUES:
                coefficient, after = 1, index
            else:
                segment = cls._parse_under_thousand(words, index)
                if segment is None:
                    break
                coefficient, after = segment

            if after < len(words) and words[after] in _TELUGU_SCALE_VALUES:
                scale_word = words[after]
                scale = _TELUGU_SCALE_VALUES[scale_word]
                if scale >= last_scale or coefficient <= 0 or coefficient >= 1_000:
                    return None
                if coefficient == 1 and scale_word in {
                    "కోట్లు",
                    "లక్షలు",
                    "లక్షల",
                    "వేలు",
                    "వేల",
                }:
                    return None
                if coefficient > 1 and scale_word in {"కోటి", "లక్ష", "వెయ్యి"}:
                    return None
                has_remainder = after + 1 < len(words) and cls._is_number_word(
                    words[after + 1]
                )
                if scale_word == "లక్షా" and not has_remainder:
                    return None
                if scale == 1_000:
                    if after == index and scale_word == "వెయ్యి" and has_remainder:
                        return None
                    if coefficient > 1 and scale_word == "వేలు" and has_remainder:
                        return None
                total += coefficient * scale
                last_scale = scale
                index = after + 1
                consumed = True
                continue

            if after == index:
                break
            total += coefficient
            index = after
            consumed = True
            break

        return (total, index) if consumed else None
