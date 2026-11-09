"""Te reo Māori cardinal integers in standalone counting forms.

References:
https://www.omniglot.com/language/numbers/maori.htm
https://www.maorilanguage.net/maori-made-easy/week-2-monday/
https://maoridictionary.co.nz/word/3459
https://maoridictionary.co.nz/search?keywords=miriona
https://maoridictionary.co.nz/word/10485
https://media.paekupu.co.nz/words/wordlist/p%C4%81ngarau/maori-to-english
https://manamaths.co.nz/resources/objectives/lo-scientific-notation
https://paekupu.co.nz/word/putake
https://media.paekupu.co.nz/words/wordlist/p%C4%81ngarau/english-to-maori
https://kauwhatareo.tahurangi.education.govt.nz/mi/kauwhata-reo-online/he-whakam-rama-i-ng-wh-inga-paetae---te-tau-me-te-taurangi/5637202405.p
https://paperspast.natlib.govt.nz/books/ALMA1875-9919186368502836-K%C5%8Drero-M%C4%81ori---first-lessons-in-
https://paekupu.co.nz/word/tau-a-ira
https://media.paekupu.co.nz/word/orau
https://akopanuku.education.govt.nz/assets/ResourceFiles/AP_A4_Pangarau_CONCERTINA_w.pdf
https://kauwhatareo.tahurangi.education.govt.nz/kauwhata-reo-online/he-reo-tupu-he-reo-ora---ng-tau-unit-6/5637257089.p
https://www.rbnz.govt.nz/statistics/series/reserve-bank/bank-notes-in-the-hands-of-the-public
https://unicode.org/cldr/charts/49/summary/mi.html
https://media.paekupu.co.nz/word/moni-2
https://www.taiuru.co.nz/publicationslib/Dictionary-of-M%C4%81ori-Computer-and-Social-Media-terms-KTaiuru.pdf
https://www.dictionary.maori.nz/Tara

The reverse renderer supports cardinals through 999,999,999,999, decimal values,
negative numbers, percentages, and explicitly identified NZD and AUD amounts.
Decimal fractions are read digitwise; negatives use the postposed ``tōraro``;
NZD uses ``tāra`` and AUD uses ``tāra Ahitereiria``, with ``hēneti`` for cents.
Bare ``$`` remains ambiguous and is preserved. The
forward parser accepts cardinals through 999,999,999,999, including sourced
``piriona`` (billion) and ``miriona`` (million) compositions. The number of
counted objects is not inferred, so sentence-level ``e``/``ka`` particles are
omitted. Scientific notation uses sourced Māori mathematical terms for
multiplication, powers, and exponents, in a documented canonical reading.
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

_MAORI_DECIMAL_PATTERN = BaseNumberNormalizer._decimal_percent_expression_pattern(
    decimal_separators=(".",),
    grouping_separators=(",", " ", "\u00a0", "\u202f"),
    allow_positive_sign=True,
)
_NZD_AMOUNT_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}])(?P<sign>[+\-−]?)(?P<code>NZ\$|NZD)\s*"
    r"(?P<amount>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?)"
    r"(?![\p{L}\p{M}\p{N}]|[.,]\d)",
    flags=regex.IGNORECASE,
)
_NZD_CANDIDATE_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}])[+\-−]?(?:NZ\$|NZD)\s*[+\-−]?"
    r"(?:\d[\d.,\s\u00a0\u202f]*|\.\d+)(?![\p{L}\p{M}\p{N}])",
    flags=regex.IGNORECASE,
)
_AUD_AMOUNT_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}])(?P<sign>[+\-−]?)(?P<code>AUD)\s*"
    r"(?P<amount>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?)"
    r"(?![\p{L}\p{M}\p{N}]|[.,]\d)",
    flags=regex.IGNORECASE,
)
_AUD_CANDIDATE_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}])[+\-−]?AUD\s*[+\-−]?\s*"
    r"(?:\d[\d.,\s\u00a0\u202f]*|\.\d+)"
    r"(?![\p{L}\p{M}\p{N}])",
    flags=regex.IGNORECASE,
)
_CURRENCY_SCALE_WORD = (
    r"(?:thousand|thousands|million|millions|billion|billions|trillion|trillions|"
    r"quadrillion|quadrillions|miriona|piriona)"
)
_SCALED_CURRENCY_AMOUNT_PATTERN = regex.compile(
    rf"(?<![\p{{L}}\p{{M}}\p{{N}}])(?P<sign>[+\-−]?)(?:(?P<prefix>NZ\$|NZD|AUD)\s*"
    rf"(?P<prefix_sign>[+\-−]?)\s*(?P<prefix_amount>\p{{Nd}}+(?:\.\p{{Nd}}+)?)\s*"
    rf"(?P<prefix_scale>{_CURRENCY_SCALE_WORD})|"
    rf"(?P<suffix_sign>[+\-−]?)(?P<suffix_amount>\p{{Nd}}+(?:\.\p{{Nd}}+)?)\s*"
    rf"(?P<suffix_scale>{_CURRENCY_SCALE_WORD})\s*(?P<suffix>NZ\$|NZD|AUD))"
    r"(?![\p{L}\p{M}\p{N}]|[.,]\p{Nd})",
    flags=regex.IGNORECASE,
)
_SCALED_CURRENCY_CANDIDATE_PATTERN = regex.compile(
    rf"(?<![\p{{L}}\p{{M}}\p{{N}}])[+\-−]?(?:NZ\$|NZD|AUD)\s*[+\-−]?\s*"
    rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*\s*{_CURRENCY_SCALE_WORD}"
    rf"(?:\s+\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*)*"
    rf"|(?<![\p{{L}}\p{{M}}\p{{N}}])[+\-−]?\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*"
    rf"\s*{_CURRENCY_SCALE_WORD}\s*(?:NZ\$|NZD|AUD)"
    rf"(?:\s+\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*)*"
    r"(?![\p{L}\p{M}\p{N}])",
    flags=regex.IGNORECASE,
)
_CURRENCY_CANDIDATE_PATTERN = regex.compile(
    rf"(?:{_SCALED_CURRENCY_CANDIDATE_PATTERN.pattern}|"
    rf"{_NZD_CANDIDATE_PATTERN.pattern}|{_AUD_CANDIDATE_PATTERN.pattern})",
    flags=_NZD_CANDIDATE_PATTERN.flags | _AUD_CANDIDATE_PATTERN.flags,
)


class MaoriDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported te reo Māori numeric expressions.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _ones = (
        "kore",
        "tahi",
        "rua",
        "toru",
        "whā",
        "rima",
        "ono",
        "whitu",
        "waru",
        "iwa",
    )
    _scales = ("", "mano", "miriona", "piriona")

    def __call__(self, text: str) -> str:
        """Convert supported Māori numbers and explicitly marked NZD/AUD amounts.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with supported Māori cardinal forms.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._replace_scaled_currency_amounts(text)
        text = _NZD_AMOUNT_PATTERN.sub(self._replace_nzd_amount, text)
        text = _AUD_AMOUNT_PATTERN.sub(self._replace_aud_amount, text)
        text = _MAORI_DECIMAL_PATTERN.sub(self._replace_decimal_percent, text)
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Validate a complete scientific, decimal, percent, or NZD expression."""
        scientific = cls._scientific_components(token)
        if scientific is not None:
            _, integer_digits, _, _, _ = scientific
            return not (len(integer_digits) > 1 and integer_digits.startswith("0"))
        scaled_currency = _SCALED_CURRENCY_AMOUNT_PATTERN.fullmatch(token)
        if scaled_currency is not None:
            return cls._parse_scaled_currency_amount(scaled_currency) is not None
        currency = _NZD_AMOUNT_PATTERN.fullmatch(
            token
        ) or _AUD_AMOUNT_PATTERN.fullmatch(token)
        if currency is not None:
            return cls._parse_currency_amount(currency) is not None
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(".",),
            grouping_separators=(",", " ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=False,
            allow_positive_sign=True,
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Māori scientific notation without evaluating its exponent."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render scientific notation using sourced Māori math terminology."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return match.group()
        mantissa = integer_digits + ("." + fraction_digits if fraction_digits else "")
        words = BaseNumberNormalizer._replace_decimal_percent_expressions(
            mantissa,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="ira",
            negative_word="",
            percent_words="",
            grouping_separators=(",", " ", "\u00a0", "\u202f"),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        if sign in {"-", "−"}:
            words += " tōraro"
        elif sign == "+":
            words += " tōrunga"
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            power = "pū tōraro"
        elif exponent_sign == "+":
            power = "pū tōrunga"
        elif int(exponent_digits) == 0:
            power = "pū"
        else:
            power = "pū tōrunga"
        return f"{words} whakareatia ki te tekau ki te {power} {exponent}"

    @staticmethod
    def protect_unsupported_numbers(text: str) -> tuple[str, list[str]]:
        """Preserve unsupported numeric expressions through text cleanup."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=MaoriDigitsToWordsNumberNormalizer._is_supported_numeric_expression,
            additional_pattern=_CURRENCY_CANDIDATE_PATTERN,
        )

    def _replace_decimal_percent(self, match: regex.Match[str]) -> str:
        original = match.group()
        if not BaseNumberNormalizer._is_supported_decimal_percent_expression(
            original,
            max_value=self.max_value,
            decimal_separators=(".",),
            grouping_separators=(",", " ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=False,
            allow_positive_sign=True,
        ):
            return original
        integer = match.group("integer")
        for separator in (",", " ", "\u00a0", "\u202f"):
            integer = integer.replace(separator, "")
        value = int("".join(str(unicodedata.decimal(char)) for char in integer))
        words = self._spell(value)
        fraction = match.group("fraction")
        if fraction is not None:
            digits = " ".join(
                self._ones[unicodedata.decimal(char)] for char in fraction
            )
            words += " ira " + digits
        if match.group("percent"):
            words += " ōrau"
        if match.group("sign") in {"-", "−"}:
            words += " tōraro"
        elif match.group("sign") == "+":
            words += " tōrunga"
        return words

    @staticmethod
    def _parse_currency_amount(
        match: regex.Match[str],
    ) -> tuple[int, int, str] | None:
        """Parse an explicitly identified amount without rounding."""
        amount = match.group("amount")
        integer, separator, fraction = amount.partition(".")
        if separator and len(fraction) not in {1, 2}:
            return None
        groups = integer.split(",")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        digits = "".join(str(unicodedata.decimal(char)) for char in "".join(groups))
        if len(digits) > 1 and digits.startswith("0"):
            return None
        value = int(digits)
        if value > MaoriDigitsToWordsNumberNormalizer.max_value:
            return None
        cents = int((fraction + "00")[:2]) if separator else 0
        return value, cents, match.group("sign") or ""

    def _replace_nzd_amount(self, match: regex.Match[str]) -> str:
        parsed = self._parse_currency_amount(match)
        if parsed is None:
            return match.group()
        value, cents, sign = parsed
        words = self._spell_currency_count(value) + " tāra"
        if cents:
            cents_words = (
                "kotahi hēneti"
                if cents == 1
                else self._spell_currency_count(cents) + " hēneti"
            )
            words = f"{words} {cents_words}" if words else cents_words
        if sign in {"-", "−"}:
            words += " tōraro"
        elif sign == "+":
            words += " tōrunga"
        return words

    @classmethod
    def _parse_scaled_currency_amount(
        cls, match: regex.Match[str]
    ) -> tuple[int, int, str, str] | None:
        """Scale one explicitly marked NZD/AUD amount exactly."""
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        scale_word = match.group("prefix_scale") or match.group("suffix_scale")
        scale = {
            "million": 1_000_000,
            "millions": 1_000_000,
            "miriona": 1_000_000,
            "billion": 1_000_000_000,
            "billions": 1_000_000_000,
            "piriona": 1_000_000_000,
        }.get(scale_word.lower())
        if scale is None:
            return None
        integer, _, fraction = amount.partition(".")
        if len(integer) > 1 and unicodedata.decimal(integer[0]) == 0:
            return None
        try:
            integer = "".join(str(unicodedata.decimal(char)) for char in integer)
            fraction = "".join(str(unicodedata.decimal(char)) for char in fraction)
        except (TypeError, ValueError):
            return None

        digits = integer + fraction
        places = len(str(scale)) - 1
        if len(fraction) <= places:
            whole = digits + "0" * (places - len(fraction))
            fractional = ""
        else:
            split = len(integer) + places
            whole, fractional = digits[:split], digits[split:]
            fractional = fractional.rstrip("0")
        if len(fractional) > 2:
            return None
        try:
            value = int(whole or "0")
            cents = int(fractional.ljust(2, "0")) if fractional else 0
        except ValueError:
            return None
        if value > cls.max_value:
            return None

        sign = (
            match.group("sign")
            or match.group("prefix_sign")
            or match.group("suffix_sign")
            or ""
        )
        if match.group("sign") and (
            match.group("prefix_sign") or match.group("suffix_sign")
        ):
            return None
        if match.group("prefix_sign") and match.group("suffix_sign"):
            return None
        marker = match.group("prefix") or match.group("suffix")
        marker = "NZD" if marker == "NZ$" else marker.upper()
        return value, cents, sign, marker

    def _replace_scaled_currency_amounts(self, text: str) -> str:
        """Render explicitly coded NZD/AUD amounts with million/billion scales."""

        def replace(match: regex.Match[str]) -> str:
            parsed = self._parse_scaled_currency_amount(match)
            if parsed is None:
                return match.group()
            value, cents, sign, marker = parsed
            currency_words = "tāra Ahitereiria" if marker == "AUD" else "tāra"
            words = self._spell_currency_count(value) + " " + currency_words
            if cents:
                cents_words = (
                    "kotahi hēneti"
                    if cents == 1
                    else self._spell_currency_count(cents) + " hēneti"
                )
                words += " " + cents_words
            if sign in {"-", "−"}:
                words += " tōraro"
            elif sign == "+":
                words += " tōrunga"
            return words

        return _SCALED_CURRENCY_AMOUNT_PATTERN.sub(replace, text)

    def _replace_aud_amount(self, match: regex.Match[str]) -> str:
        """Render explicit AUD using Māori currency terms for Australia."""
        parsed = self._parse_currency_amount(match)
        if parsed is None:
            return match.group()
        value, cents, sign = parsed
        words = self._spell_currency_count(value) + " tāra Ahitereiria"
        if cents:
            cents_words = (
                "kotahi hēneti"
                if cents == 1
                else self._spell_currency_count(cents) + " hēneti"
            )
            words = f"{words} {cents_words}" if words else cents_words
        if sign in {"-", "−"}:
            words += " tōraro"
        elif sign == "+":
            words += " tōrunga"
        return words

    def _spell_currency_count(self, value: int) -> str:
        return "kotahi" if value == 1 else self._spell(value)

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 10:
            return self._ones[value]
        if value == 10:
            return "tekau"
        if value < 20:
            return "tekau mā " + self._ones[value - 10]
        tens, ones = divmod(value, 10)
        prefix = self._ones[tens] + " tekau"
        return prefix if not ones else prefix + " mā " + self._ones[ones]

    def _under_thousand(self, value: int) -> str:
        if value < 100:
            return self._under_hundred(value)
        hundreds, remainder = divmod(value, 100)
        prefix = "kotahi rau" if hundreds == 1 else self._ones[hundreds] + " rau"
        if not remainder:
            return prefix
        if remainder < 10:
            return prefix + " mā " + self._ones[remainder]
        return prefix + " e " + self._under_hundred(remainder)

    def _spell(self, value: int) -> str:
        if value < 1000:
            return self._under_thousand(value)
        groups = []
        while value:
            groups.append(value % 1000)
            value //= 1000
        words = []
        for index in range(len(groups) - 1, -1, -1):
            group = groups[index]
            if not group:
                continue
            if index:
                scale = self._scales[index]
                if group == 1:
                    phrase = "kotahi " + scale
                else:
                    phrase = self._under_thousand(group) + " " + scale
                words.append(phrase)
            else:
                phrase = self._under_thousand(group)
                if index == 0 and groups[0] < 10 and groups[1]:
                    phrase = "mā " + phrase
                words.append(phrase)
        for index in range(1, len(words)):
            if not words[index].startswith(("e ", "mā ")):
                words[index] = "e " + words[index]
        return " ".join(words)


class MaoriWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse standard Te Reo Māori decimal cardinal expressions.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
    """

    digits_to_words_normalizer_class = MaoriDigitsToWordsNumberNormalizer
    max_value = MaoriDigitsToWordsNumberNormalizer.max_value
    _units = {
        "tahi": 1,
        "kotahi": 1,
        "rua": 2,
        "toru": 3,
        # Modern sources use ``whā``; the historical first-lesson spelling
        # records ``wha``. Keep both as explicit lexical entries rather than
        # stripping macrons from all Māori tokens.
        "wha": 4,
        "whā": 4,
        "rima": 5,
        "ono": 6,
        "whitu": 7,
        "waru": 8,
        "iwa": 9,
    }
    _number_words = set(_units) | {
        "kore",
        "tekau",
        "ma",
        "mā",
        "rau",
        "mano",
        "miriona",
        "piriona",
        "e",
    }

    @classmethod
    def _normalize_word(cls, word: str) -> str:
        """Normalize case and canonical Unicode composition for lookup."""
        return super()._normalize_word(word)

    @staticmethod
    def _is_additive_linker(word: str) -> bool:
        """Recognize the marked modern linker and its historical spelling."""
        # Māori Language.net prints ``mā``; the 1875 Papers Past lesson uses
        # ``ma``. Restrict this unmarked form to the numeric linker position.
        return word in {"mā", "ma"}

    @classmethod
    def _parse_unit(cls, words: list[str]) -> int | None:
        if len(words) != 1:
            return None
        return cls._units.get(words[0])

    @classmethod
    def _parse_under_hundred(cls, words: list[str]) -> int | None:
        if words == ["kore"]:
            return 0
        if len(words) == 1 and words[0] == "tekau":
            return 10
        if (
            len(words) == 3
            and words[0] == "tekau"
            and cls._is_additive_linker(words[1])
        ):
            unit = cls._parse_unit(words[2:])
            return 10 + unit if unit is not None else None
        if len(words) in {2, 4} and words[1] == "tekau":
            tens = cls._parse_unit(words[:1])
            if tens is None or tens < 2:
                return None
            if len(words) == 2:
                return tens * 10
            if not cls._is_additive_linker(words[2]):
                return None
            unit = cls._parse_unit(words[3:])
            return tens * 10 + unit if unit is not None else None
        return cls._parse_unit(words)

    @classmethod
    def _parse_under_thousand(cls, words: list[str]) -> int | None:
        if "rau" not in words:
            return cls._parse_under_hundred(words)
        if words.count("rau") != 1:
            return None
        index = words.index("rau")
        prefix = words[:index]
        if not prefix:
            hundreds = 1
        else:
            hundreds = cls._parse_unit(prefix)
        if hundreds is None:
            return None
        if not words[index + 1 :]:
            return hundreds * 100
        suffix = words[index + 1 :]
        if suffix[0] == "e" or cls._is_additive_linker(suffix[0]):
            suffix = suffix[1:]
        remainder = cls._parse_under_hundred(suffix)
        if remainder is None or remainder == 0:
            return None
        return hundreds * 100 + remainder

    @classmethod
    def _parse_below_million(cls, words: list[str]) -> int | None:
        if "mano" not in words:
            return cls._parse_under_thousand(words)
        if words.count("mano") != 1:
            return None
        index = words.index("mano")
        prefix = words[:index]
        coefficient = cls._parse_under_thousand(prefix) if prefix else 1
        if coefficient is None or coefficient == 0:
            return None
        suffix = words[index + 1 :]
        if suffix and (suffix[0] == "e" or cls._is_additive_linker(suffix[0])):
            suffix = suffix[1:]
        remainder = cls._parse_under_thousand(suffix) if suffix else 0
        # A lower-order group with value zero is omitted in ordinary cardinal
        # composition (for example, ``kotahi mano`` rather than
        # ``kotahi mano kore``). Keep an explicit zero tail unsupported.
        if remainder is None or (suffix and remainder == 0):
            return None
        return coefficient * 1_000 + remainder

    @classmethod
    def _parse_phrase(cls, words: list[str]) -> int | None:
        scales = (("piriona", 1_000_000_000), ("miriona", 1_000_000))
        scale_word = next((word for word, _ in scales if word in words), None)
        if scale_word is None:
            return cls._parse_below_million(words)
        if words.count(scale_word) != 1:
            return None
        index = words.index(scale_word)
        prefix = words[:index]
        coefficient = cls._parse_under_thousand(prefix) if prefix else 1
        if coefficient is None or coefficient == 0:
            return None
        suffix = words[index + 1 :]
        if suffix and suffix[0] == "e":
            suffix = suffix[1:]
        if scale_word == "piriona":
            remainder = cls._parse_phrase(suffix) if suffix else 0
            scale = 1_000_000_000
        else:
            remainder = cls._parse_below_million(suffix) if suffix else 0
            scale = 1_000_000
        if remainder is None or (suffix and remainder == 0):
            return None
        return coefficient * scale + remainder

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        best = None
        for end in range(start + 1, min(start + 64, len(words) + 1)):
            value = cls._parse_phrase(words[start:end])
            if value is not None:
                best = (value, end)
        return best

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        return word not in {"ma", "e"} and cls._is_number_word(word)

    @classmethod
    def _is_joinable_gap(cls, gap: str) -> bool:
        """Allow sourced commas only inside a multi-place numeral."""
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
        if previous == "toko":
            # Toko marks a people-counting construction; this parser handles
            # standalone cardinals, not the surrounding counting morphology.
            return False
        for index in range(start + 1, end):
            gap = text[matches[index - 1].end() : matches[index].start()]
            if "," in gap and cls._normalize_word(matches[index - 1].group()) not in {
                "rau",
                "mano",
                "miriona",
            }:
                return False
        return True
