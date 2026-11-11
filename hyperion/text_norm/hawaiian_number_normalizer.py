"""Contemporary Hawaiian decimal cardinal normalization.

References:
    `Hawaiian Reference Grammar, “Nā Helu,” §63
    <https://hawaiian-grammar.org/current/>`_ and
    `Wehewehe Wikiwiki, Nā Helu <https://wehe.hilo.hawaii.edu/numbers.php>`_.

The word-to-digits parser handles decimal cardinal composition through
999,999,999,999, using sourced ``miliona`` and ``piliona`` scales. The
digit-to-words renderer uses the same scales and range. The billion scale is
directly attested at one billion; other billion-scale compositions follow the
documented number-building pattern. The renderer also expands explicitly
identified USD whole and cent amounts using the sourced ``kālā`` and
``keneka`` terms, including negative amounts with the sourced ``emi`` sign
word. It also handles decimal numbers, negative values, percentages, and
scientific notation. Historical base-four numerals and other non-cardinal
constructions are not part of this parser.

Decimal, multiplication, exponent, and minus terminology follows Māmaka Kaiao
and University of Hawaiʻi dictionary entries. The full scientific-notation
phrase is a deterministic scoring convention assembled from those terms; the
sources do not prescribe a single spoken sentence for scientific notation.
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


class HawaiianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Hawaiian cardinals through 999,999,999,999 and explicit USD amounts.

    Explicit positive-sign integers use the sourced ``helu piha ʻiʻo`` wording;
    positive decimals, percentages, scientific expressions, and currency amounts
    remain unchanged until an equally specific reading is validated.

    Attributes:
        max_value: Largest supported nonnegative cardinal value.
    """

    max_value = 999_999_999_999
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _standalone = {
        0: "ʻole",
        1: "ʻekahi",
        2: "ʻelua",
        3: "ʻekolu",
        4: "ʻehā",
        5: "ʻelima",
        6: "ʻeono",
        7: "ʻehiku",
        8: "ʻewalu",
        9: "ʻeiwa",
    }
    _base = {
        1: "kahi",
        2: "lua",
        3: "kolu",
        4: "hā",
        5: "lima",
        6: "ono",
        7: "hiku",
        8: "walu",
        9: "iwa",
    }
    _tens = {
        20: "iwakālua",
        30: "kanakolu",
        40: "kanahā",
        50: "kanalima",
        60: "kanaono",
        70: "kanahiku",
        80: "kanawalu",
        90: "kanaiwa",
    }
    _POSITIVE_INTEGER_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])\+(?P<value>\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}%％]|[.,]\p{Nd})"
    )
    _USD_AMOUNT = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign_before>[+\-−]?)(?:(?P<prefix>USD|US\$)\s*"
        r"(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>\d{1,3}(?:,\d{3})*|\d+)"
        r"(?:\.(?P<prefix_cents>\d{1,2}))?|"
        r"(?P<suffix_sign>[+\-−]?)(?P<suffix_amount>\d{1,3}(?:,\d{3})*|\d+)"
        r"(?:\.(?P<suffix_cents>\d{1,2}))?\s*(?P<suffix>USD|US\$))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}%％]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _USD_CANDIDATE = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])(?:"
        r"(?:USD|US\$)\s*[+\-−]?\s*\p{Nd}+(?:[.,:/−-]\p{Nd}+)*(?:[%％])?|"
        r"[+\-−]?\s*\p{Nd}+(?:[.,:/−-]\p{Nd}+)*(?:[%％])?\s*(?:USD|US\$))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _MALFORMED_USD_SIGN_CANDIDATE = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"(?:USD|US\$)\s*(?:[+\-−]\s*){2,}\p{Nd}+"
        r"(?:[.,:/−-]\p{Nd}+)*|"
        r"(?:[+\-−]\s*){2,}\p{Nd}+(?:[.,:/−-]\p{Nd}+)*\s*(?:USD|US\$))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _PERCENT_CANDIDATE = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?\s*\p{Nd}+(?:[.,:/−-]\p{Nd}+)*\s*[%％]"
        r"[\p{L}\p{M}\p{N}\p{Pc}]*"
    )

    def __call__(self, text: str) -> str:
        """Expand supported Hawaiian numeric expressions.

        Args:
            text: Hawaiian text containing integer tokens.

        Returns:
            Text with supported values spelled in Hawaiian.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = self._replace_positive_integers(text)
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="kiko kekimala",
            negative_word="emi",
            percent_words=" pākēneka",
            grouping_separators=(",",),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Shield numeric forms outside the validated Hawaiian conventions."""
        text = cls._replace_usd_amounts(text)
        additional_pattern = regex.compile(
            rf"(?:{cls._USD_CANDIDATE.pattern}|{cls._PERCENT_CANDIDATE.pattern}|"
            rf"{cls._POSITIVE_INTEGER_PATTERN.pattern}|"
            rf"{cls._MALFORMED_USD_SIGN_CANDIDATE.pattern})",
            flags=(
                cls._USD_CANDIDATE.flags
                | cls._PERCENT_CANDIDATE.flags
                | cls._MALFORMED_USD_SIGN_CANDIDATE.flags
            ),
        )
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_numeric_expression,
            additional_pattern=additional_pattern,
        )

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Validate one Hawaiian decimal, percentage, or scientific token."""
        scientific_percent = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
        if scientific_percent is not None:
            return cls._is_supported_numeric_expression(
                scientific_percent.group("number")
            )
        positive_integer = cls._POSITIVE_INTEGER_PATTERN.fullmatch(token)
        if positive_integer is not None:
            digits = "".join(
                str(unicodedata.decimal(char))
                for char in positive_integer.group("value")
            )
            value = int(digits)
            return (
                value > 0
                and not (len(digits) > 1 and digits.startswith("0"))
                and value <= cls.max_value
            )
        scientific = cls._scientific_components(token)
        if scientific is not None:
            sign, integer_digits, _, exponent_sign, _ = scientific
            return not (
                (len(integer_digits) > 1 and integer_digits.startswith("0"))
                or sign == "+"
                or exponent_sign == "+"
            )
        if not BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(".",),
            grouping_separators=(",",),
            ambiguous_three_digit_fraction=False,
        ):
            return False
        return True

    def _replace_scientific_percentages(self, text: str) -> str:
        """Append Hawaiian ``pākēneka`` to supported scientific readings."""
        return BaseNumberNormalizer._replace_scientific_percent_expressions(
            text,
            self._is_supported_numeric_expression,
            self._render_scientific_token,
            " pākēneka",
        )

    def _replace_positive_integers(self, text: str) -> str:
        """Render explicit positive integer signs with sourced Hawaiian wording."""

        def replace(match: regex.Match[str]) -> str:
            raw = match.group("value")
            digits = "".join(str(unicodedata.decimal(char)) for char in raw)
            value = int(digits)
            if (
                value == 0
                or (len(digits) > 1 and digits.startswith("0"))
                or value > self.max_value
            ):
                return match.group()
            return f"helu piha ʻiʻo {self._spell(value)}"

        return self._POSITIVE_INTEGER_PATTERN.sub(replace, text)

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse supported Hawaiian scientific notation without evaluation."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render a scientific literal using the sourced terms as a convention."""
        return self._render_scientific_token(match.group())

    def _render_scientific_token(self, token: str) -> str:
        """Render a supported scientific literal without evaluating it."""
        parts = self._scientific_components(token)
        if parts is None or not self._is_supported_numeric_expression(token):
            return token
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        mantissa = self._spell(int(integer_digits))
        if fraction_digits:
            mantissa += " kiko kekimala " + " ".join(
                self._standalone[int(digit)] for digit in fraction_digits
            )
        if sign in {"-", "−"}:
            mantissa = "emi " + mantissa
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "emi " + exponent
        return f"{mantissa} hoʻonui i ka ʻumi pāhoʻonui {exponent}"

    @classmethod
    def _replace_usd_amounts(cls, text: str) -> str:
        """Render explicitly marked USD amounts using sourced Hawaiian terms."""

        def replace(match: regex.Match[str]) -> str:
            sign_before = match.group("sign_before") or match.group("suffix_sign") or ""
            sign_after = match.group("sign_after") or ""
            if sign_before and sign_after:
                return match.group()
            sign = sign_before or sign_after
            if sign == "+":
                return match.group()
            if match.group("prefix") is not None:
                amount = match.group("prefix_amount")
                cents = match.group("prefix_cents")
            else:
                amount = match.group("suffix_amount")
                cents = match.group("suffix_cents")
            integer = amount.replace(",", "")
            if len(integer) > 1 and integer.startswith("0"):
                return match.group()
            value = int(integer)
            if value > cls.max_value:
                return match.group()
            if cents is not None and len(cents) not in {1, 2}:
                return match.group()

            words = []
            if value:
                dollar_words = "hoʻokahi" if value == 1 else cls()._spell(value)
                words.append(f"{dollar_words} kālā")
            if cents is not None:
                cents_value = int(cents.ljust(2, "0"))
                if cents_value:
                    words.append(f"{cls()._spell(cents_value)} keneka")
            if not words:
                # Zero-dollar amounts have no sourced Hawaiian money phrase.
                return match.group()
            result = " me ".join(words)
            return f"emi {result}" if sign in {"-", "−"} else result

        return cls._USD_AMOUNT.sub(replace, text)

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_100(self, value: int) -> str:
        if value < 10:
            return self._standalone[value]
        if value == 10:
            return "ʻumi"
        if value < 20:
            return f"ʻumikūmā{self._base[value - 10]}"
        tens = value // 10 * 10
        remainder = value % 10
        prefix = self._tens[tens]
        return prefix if not remainder else f"{prefix}kūmā{self._base[remainder]}"

    def _under_1000(self, value: int) -> str:
        if value < 100:
            return self._under_100(value)
        hundreds, remainder = divmod(value, 100)
        prefix = (
            "hoʻokahi haneli"
            if hundreds == 1
            else f"{self._standalone[hundreds]} haneli"
        )
        if not remainder:
            return prefix
        if remainder < 10:
            return f"{prefix} a me {self._standalone[remainder]}"
        return f"{prefix} {self._under_100(remainder)}"

    def _under_1m(self, value: int) -> str:
        if value < 1000:
            return self._under_1000(value)
        thousands, remainder = divmod(value, 1000)
        if thousands == 1:
            prefix = "kaukani"
        else:
            prefix = f"{self._under_1000(thousands)} kaukani"
        if not remainder:
            return prefix
        if remainder < 10:
            return f"{prefix} a me {self._standalone[remainder]}"
        return f"{prefix} {self._under_1000(remainder)}"

    def _spell(self, value: int) -> str:
        if value == 0:
            return self._standalone[0]
        if value < 1_000_000:
            return self._under_1m(value)
        if value < 1_000_000_000:
            millions, remainder = divmod(value, 1_000_000)
            prefix = (
                "miliona" if millions == 1 else f"{self._under_1000(millions)} miliona"
            )
            if not remainder:
                return prefix
            if remainder < 10:
                return f"{prefix} a me {self._standalone[remainder]}"
            return f"{prefix} {self._under_1m(remainder)}"

        billions, remainder = divmod(value, 1_000_000_000)
        prefix = "piliona" if billions == 1 else f"{self._under_1000(billions)} piliona"
        if not remainder:
            return prefix
        if remainder < 10:
            return f"{prefix} a me {self._standalone[remainder]}"
        return f"{prefix} {self._spell(remainder)}"


class HawaiianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse sourced contemporary Hawaiian decimal cardinal expressions.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
    """

    digits_to_words_normalizer_class = HawaiianDigitsToWordsNumberNormalizer
    max_value = 999_999_999_999

    _standalone_units = {
        "ʻole": 0,
        "ʻaʻohe": 0,
        "ʻekahi": 1,
        "hoʻokahi": 1,
        "ʻelua": 2,
        "ʻekolu": 3,
        "ʻehā": 4,
        "ʻelima": 5,
        "ʻeono": 6,
        "ʻehiku": 7,
        "ʻewalu": 8,
        "ʻeiwa": 9,
    }
    _base_units = {
        "kahi": 1,
        "lua": 2,
        "kolu": 3,
        "hā": 4,
        "lima": 5,
        "ono": 6,
        "hiku": 7,
        "walu": 8,
        "iwa": 9,
    }
    _tens = {
        "ʻumi": 10,
        "iwakālua": 20,
        "ʻiwakālua": 20,
        "kanakolu": 30,
        "kanahā": 40,
        "kanalima": 50,
        "kanaono": 60,
        "kanahiku": 70,
        "kanawalu": 80,
        "kanaiwa": 90,
    }
    _number_words = (
        set(_standalone_units)
        | set(_base_units)
        | set(_tens)
        | {"haneli", "kaukani", "miliona", "piliona", "a", "me"}
    )

    @classmethod
    def _parse_unit_word(cls, word: str, *, standalone: bool = True) -> int | None:
        if standalone and word in cls._standalone_units:
            return cls._standalone_units[word]
        if not standalone and word in cls._base_units:
            return cls._base_units[word]
        return None

    @classmethod
    def _parse_under_hundred(cls, word: str) -> int | None:
        if word in cls._standalone_units:
            return cls._standalone_units[word]
        if word in cls._tens:
            return cls._tens[word]

        for tens_word, tens_value in cls._tens.items():
            for infix in ("kūmā", "kumamā"):
                prefix = tens_word + infix
                if word.startswith(prefix):
                    unit = cls._base_units.get(word[len(prefix) :])
                    if unit is not None:
                        return tens_value + unit
        return None

    @classmethod
    def _parse_under_thousand(cls, words: list[str]) -> int | None:
        if "haneli" not in words:
            if len(words) == 1:
                return cls._parse_under_hundred(words[0])
            return None
        if words.count("haneli") != 1:
            return None

        index = words.index("haneli")
        prefix = words[:index]
        if not prefix:
            hundreds = 1
        elif len(prefix) == 1:
            hundreds = cls._parse_unit_word(prefix[0])
        else:
            return None
        if hundreds is None or hundreds == 0:
            return None

        suffix = words[index + 1 :]
        if not suffix:
            return hundreds * 100
        if suffix[:2] == ["a", "me"]:
            if len(suffix) != 3:
                return None
            remainder = cls._parse_unit_word(suffix[2])
            if remainder is None or remainder < 1:
                return None
        elif len(suffix) == 1:
            remainder = cls._parse_under_hundred(suffix[0])
            if remainder is None or remainder < 10:
                return None
        else:
            return None
        return hundreds * 100 + remainder

    @classmethod
    def _parse_below_million(cls, words: list[str]) -> int | None:
        if "kaukani" not in words:
            return cls._parse_under_thousand(words)
        if words.count("kaukani") != 1:
            return None

        index = words.index("kaukani")
        prefix = words[:index]
        coefficient = cls._parse_under_thousand(prefix) if prefix else 1
        if coefficient is None or coefficient < 1:
            return None

        suffix = words[index + 1 :]
        if not suffix:
            return coefficient * 1_000
        if suffix[:2] == ["a", "me"]:
            if len(suffix) != 3:
                return None
            remainder = cls._parse_unit_word(suffix[2])
            if remainder is None or remainder < 1:
                return None
        else:
            remainder = cls._parse_under_thousand(suffix)
            if remainder is None or remainder < 10:
                return None
        return coefficient * 1_000 + remainder

    @classmethod
    def _parse_phrase(cls, words: list[str]) -> int | None:
        if "piliona" in words:
            if words.count("piliona") != 1:
                return None
            index = words.index("piliona")
            prefix = words[:index]
            coefficient = cls._parse_under_thousand(prefix) if prefix else 1
            if coefficient is None or coefficient < 1:
                return None
            suffix = words[index + 1 :]
            if not suffix:
                remainder = 0
            elif suffix[:2] == ["a", "me"]:
                if len(suffix) != 3:
                    return None
                remainder = cls._parse_unit_word(suffix[2])
                if remainder is None or remainder < 1:
                    return None
            else:
                remainder = cls._parse_phrase(suffix)
                if remainder is None or remainder < 10 or remainder >= 1_000_000_000:
                    return None
            return coefficient * 1_000_000_000 + remainder
        if "miliona" not in words:
            return cls._parse_below_million(words)
        if words.count("miliona") != 1:
            return None
        index = words.index("miliona")
        prefix = words[:index]
        coefficient = cls._parse_under_thousand(prefix) if prefix else 1
        if coefficient is None or coefficient < 1:
            return None
        suffix = words[index + 1 :]
        if suffix[:2] == ["a", "me"]:
            if len(suffix) != 3:
                return None
            remainder = cls._parse_unit_word(suffix[2])
            if remainder is None or remainder < 1:
                return None
        elif suffix:
            remainder = cls._parse_below_million(suffix)
            if remainder is None or remainder < 10:
                return None
        else:
            remainder = 0
        return coefficient * 1_000_000 + remainder

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        best = None
        for end in range(start + 1, min(start + 32, len(words) + 1)):
            value = cls._parse_phrase(words[start:end])
            if value is not None:
                best = (value, end)
        return best

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        if word in cls._number_words:
            return True
        return cls._parse_under_hundred(word) is not None

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        # Bare base forms are used in phone-number sequences and other
        # contexts; the standalone cardinal forms carry the ʻe- prefix.
        return word not in {"a", "me"} and (
            word in cls._standalone_units
            or word in cls._tens
            or word in {"haneli", "kaukani", "miliona"}
            or cls._parse_under_hundred(word) is not None
        )

    @classmethod
    def _is_joinable_gap(cls, gap: str) -> bool:
        if cls._contains_sentence_boundary(gap):
            return False
        return bool(gap) and (
            gap.isspace() or (gap.count(",") == 1 and not gap.replace(",", "").strip())
        )

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        previous = cls._previous_word_in_sentence(text, matches, start)
        following = cls._following_word_in_sentence(text, matches, end)
        if previous in {"ka", "ke"} and following == "o":
            # The sourced Hawaiian ordinal construction is determiner + number
            # + ``o`` + noun; preserve the complete ordinal phrase.
            return False
        for index in range(start + 1, end):
            gap = text[matches[index - 1].end() : matches[index].start()]
            if "," in gap and cls._normalize_word(matches[index - 1].group()) not in {
                "haneli",
                "kaukani",
                "miliona",
            }:
                return False
        return True
