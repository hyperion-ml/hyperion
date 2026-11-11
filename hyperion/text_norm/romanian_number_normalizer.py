"""Romanian cardinal and numeric-expression normalization.

References:
https://romanalia.ro/ro/rules/romanian-cardinal-numbers
https://github.com/savoirfairelinux/num2words/blob/master/num2words/lang_RO.py
https://github.com/savoirfairelinux/num2words
https://consumer.huawei.com/ro/support/content/ro-ro00408022/
https://www.scientia.ro/images/A1_2019/Introducere-in-circuite-electrice-si-electronice.pdf

Supports cardinal integers through 999,999,999,999, signs, decimals,
percentages, and explicitly marked RON/MDL/EUR and local leu/bani amounts.
EUR is recognized only by its explicit code or symbol, never inferred from
Romanian locale; EUR subunits are rendered as ``cent``/``cenți`` rather than
the local-currency ``ban``/``bani``.
Scientific notation is read as the mantissa multiplied by ten to the written
signed exponent, without evaluating the power.
"""

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)


class RomanianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Romanian cardinals, decimals, percentages, and explicit currencies.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _NUMERIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign>[+\-−]?)(?P<integer>"
        r"(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+))"
        r"(?:,(?P<fraction>\d+))?(?P<percent>%?)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}.,])"
    )
    _CURRENCY_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign>[+\-−]?)"
        r"(?:(?P<prefix>RON|MDL|EUR|€)\s*"
        r"(?P<prefix_amount>(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)"
        r"(?:,\d{1,2})?)|(?P<suffix_amount>"
        r"(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)(?:,\d{1,2})?)\s*"
        r"(?P<suffix>RON|MDL|EUR|€|leu|lei|ban|bani))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _CURRENCY_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])[+\-−]?"
        r"(?:(?:RON|MDL|EUR|€)\s*)?\d+(?:[., \u00a0\u202f]\d+)*\s*"
        r"(?:RON|MDL|EUR|€|leu|lei|ban|bani)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _CURRENCY_SCIENTIFIC_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])[+\-−]?"
        r"(?:(?:RON|MDL|EUR|€)\s*)?(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))"
        r"\s*(?:RON|MDL|EUR|€|leu|lei|ban|bani)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _ORDINAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<article>al|a)\s+"
        r"(?P<value>\p{Nd}{1,2})-(?P<ending>lea|a)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _ORDINAL_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:(?:al|a)\s+)?"
        r"(?P<value>\p{Nd}+)-(?P<ending>lea|a)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _ORDINAL_FORMS = {
        2: ("doilea", "doua"),
        3: ("treilea", "treia"),
        4: ("patrulea", "patra"),
        5: ("cincilea", "cincea"),
        6: ("șaselea", "șasea"),
        7: ("șaptelea", "șaptea"),
        8: ("optulea", "opta"),
        9: ("nouălea", "noua"),
        10: ("zecelea", "zecea"),
        11: ("unsprezecelea", "unsprezecea"),
        12: ("doisprezecelea", "douăsprezecea"),
        13: ("treisprezecelea", "treisprezecea"),
        14: ("paisprezecelea", "paisprezecea"),
        15: ("cincisprezecelea", "cincisprezecea"),
        16: ("șaisprezecelea", "șaisprezecea"),
        17: ("șaptesprezecelea", "șaptesprezecea"),
        18: ("optsprezecelea", "optsprezecea"),
        19: ("nouăsprezecelea", "nouăsprezecea"),
        20: ("douăzecilea", "douăzecea"),
    }
    _ones_m = (
        "zero",
        "unu",
        "doi",
        "trei",
        "patru",
        "cinci",
        "șase",
        "șapte",
        "opt",
        "nouă",
    )
    _ones_f = (
        "zero",
        "una",
        "două",
        "trei",
        "patru",
        "cinci",
        "șase",
        "șapte",
        "opt",
        "nouă",
    )
    _teens_m = (
        "zece",
        "unsprezece",
        "doisprezece",
        "treisprezece",
        "paisprezece",
        "cincisprezece",
        "șaisprezece",
        "șaptesprezece",
        "optsprezece",
        "nouăsprezece",
    )
    _teens_f = (
        "zece",
        "unsprezece",
        "douăsprezece",
        "treisprezece",
        "paisprezece",
        "cincisprezece",
        "șaisprezece",
        "șaptesprezece",
        "optsprezece",
        "nouăsprezece",
    )
    _tens = (
        "",
        "",
        "douăzeci",
        "treizeci",
        "patruzeci",
        "cincizeci",
        "șaizeci",
        "șaptezeci",
        "optzeci",
        "nouăzeci",
    )
    _hundreds = (
        "",
        "o sută",
        "două sute",
        "trei sute",
        "patru sute",
        "cinci sute",
        "șase sute",
        "șapte sute",
        "opt sute",
        "nouă sute",
    )

    def __call__(self, text: str) -> str:
        """Convert supported Romanian numeric expressions in text.

        Args:
            text: Text containing Romanian numeric expressions.

        Returns:
            Text with supported values spelled in Romanian.
        """
        text = self._replace_numeric_ordinals(text)
        text, ordinal_protected = BaseNumberNormalizer.protect_pattern_matches(
            text, self._ORDINAL_CANDIDATE_PATTERN
        )
        text, protected = self.protect_unsupported_numbers(text)
        protected = BaseNumberNormalizer.merge_protected_numbers(
            ordinal_protected, protected
        )
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._CURRENCY_PATTERN.sub(self._replace_currency, text)
        text = self._NUMERIC_PATTERN.sub(self._replace_numeric_expression, text)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _replace_numeric_ordinals(cls, text: str) -> str:
        """Expand Romanian ``al/a N-lea/N-a`` ordinals for 2 through 20."""

        def replace(match: regex.Match[str]) -> str:
            value_text = match.group("value")
            value = int(value_text)
            article = match.group("article").lower()
            ending = match.group("ending").lower()
            if value_text.startswith("0") or value not in cls._ORDINAL_FORMS:
                return match.group()
            gender_index = 0 if article == "al" and ending == "lea" else 1
            if (article, ending) not in {("al", "lea"), ("a", "a")}:
                return match.group()
            ordinal = cls._ORDINAL_FORMS[value][gender_index]
            return f"{article} {ordinal}"

        return cls._ORDINAL_PATTERN.sub(replace, text)

    def protect_unsupported_numbers(self, text: str) -> tuple[str, list[str]]:
        """Preserve unsupported numeric syntax while allowing Romanian forms."""
        extra_pattern = regex.compile(
            rf"(?:{self._CURRENCY_CANDIDATE_PATTERN.pattern}|"
            rf"{self._CURRENCY_SCIENTIFIC_CANDIDATE_PATTERN.pattern}|"
            rf"{self._ORDINAL_CANDIDATE_PATTERN.pattern})",
            flags=self._CURRENCY_CANDIDATE_PATTERN.flags
            | self._CURRENCY_SCIENTIFIC_CANDIDATE_PATTERN.flags
            | self._ORDINAL_CANDIDATE_PATTERN.flags,
        )
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=extra_pattern,
        )

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Check whether a complete Romanian numeric token is supported."""
        scientific = cls._scientific_components(token)
        if scientific is not None:
            _, integer_digits, _, _, _ = scientific
            return not (len(integer_digits) > 1 and integer_digits.startswith("0"))
        scientific_percent = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
        if scientific_percent is not None:
            components = cls._scientific_components(scientific_percent.group("number"))
            if components is None:
                return False
            _, integer_digits, _, _, _ = components
            return not (len(integer_digits) > 1 and integer_digits.startswith("0"))
        currency = cls._CURRENCY_PATTERN.fullmatch(token)
        if currency:
            amount = currency.group("prefix_amount") or currency.group("suffix_amount")
            return cls._parse_amount(amount) is not None
        numeric = cls._NUMERIC_PATTERN.fullmatch(token)
        if numeric is None:
            return False
        return cls._parse_numeric_parts(numeric) is not None

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Romanian comma-decimal scientific notation exactly."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render scientific notation without evaluating the exponent."""
        return self._render_scientific_token(match.group())

    def _render_scientific_token(self, token: str) -> str:
        """Render one Romanian scientific token without its percent suffix."""
        parts = self._scientific_components(token)
        if parts is None:
            return token
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return token
        mantissa = self._spell(int(integer_digits or "0"))
        if fraction_digits:
            fraction_words = (
                " ".join(self._ones_m[int(digit)] for digit in fraction_digits)
                if "0" in fraction_digits
                else self._spell(int(fraction_digits))
            )
            mantissa += " virgulă " + fraction_words
        if sign in {"-", "−"}:
            mantissa = "minus " + mantissa
        elif sign == "+":
            mantissa = "plus " + mantissa
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "minus " + exponent
        elif exponent_sign == "+":
            exponent = "plus " + exponent
        return f"{mantissa} înmulțit cu zece la puterea {exponent}"

    def _replace_scientific_percentages(self, text: str) -> str:
        """Append Romanian ``la sută`` to supported scientific readings."""
        return BaseNumberNormalizer._replace_scientific_percent_expressions(
            text,
            self._is_supported_numeric_expression,
            self._render_scientific_token,
            " la sută",
        )

    @staticmethod
    def _parse_amount(
        amount: str | None, *, max_fraction_digits: int | None = 2
    ) -> tuple[int, str | None] | None:
        if amount is None:
            return None
        integer, separator, fraction = amount.partition(",")
        grouping_marks = set(integer) & set(". \u00a0\u202f")
        if len(grouping_marks) > 1:
            return None
        if grouping_marks:
            mark = next(iter(grouping_marks))
            groups = integer.split(mark)
            if not (1 <= len(groups[0]) <= 3) or any(
                len(group) != 3 for group in groups[1:]
            ):
                return None
            integer = "".join(groups)
        if not integer.isdecimal() or (len(integer) > 1 and integer.startswith("0")):
            return None
        value = int(integer)
        if value > RomanianDigitsToWordsNumberNormalizer.max_value:
            return None
        if separator and (
            not fraction.isdecimal()
            or (max_fraction_digits is not None and len(fraction) > max_fraction_digits)
        ):
            return None
        return value, fraction if separator else None

    @classmethod
    def _parse_numeric_parts(
        cls, match: regex.Match[str]
    ) -> tuple[int, str | None] | None:
        amount = match.group("integer")
        parsed = cls._parse_amount(
            amount + ("," + match.group("fraction") if match.group("fraction") else ""),
            max_fraction_digits=None,
        )
        if parsed is None:
            return None
        value, fraction = parsed
        return value, fraction

    def _replace_numeric_expression(self, match: regex.Match[str]) -> str:
        parsed = self._parse_numeric_parts(match)
        if parsed is None:
            return match.group()
        value, fraction = parsed
        words = self._spell(value)
        if fraction is not None:
            fraction_words = (
                " ".join(self._ones_m[int(digit)] for digit in fraction)
                if "0" in fraction
                else self._spell(int(fraction))
            )
            words = f"{words} virgulă {fraction_words}"
        if match.group("percent"):
            words = f"{words} la sută"
        sign = match.group("sign")
        if sign in {"-", "−"}:
            words = f"minus {words}"
        elif sign == "+":
            words = f"plus {words}"
        return words

    def _replace_currency(self, match: regex.Match[str]) -> str:
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        parsed = self._parse_amount(amount)
        if parsed is None:
            return match.group()
        value, fraction = parsed
        marker = (match.group("prefix") or match.group("suffix")).lower()
        if marker == "ron" or marker in {"leu", "lei"}:
            singular, plural = "leu", "lei"
        elif marker == "mdl":
            singular, plural = "leu moldovenesc", "lei moldovenești"
        elif marker in {"eur", "€"}:
            major_words = "un" if value == 1 else self._spell(value)
            if value >= 20:
                major_words += " de"
            words = f"{major_words} euro"
            cents = int(fraction.ljust(2, "0")) if fraction else 0
            if cents:
                cents_words = "un cent" if cents == 1 else self._spell(cents)
                if cents != 1:
                    cents_words += " de" if cents >= 20 else ""
                    cents_words += " cenți"
                words = f"{words} și {cents_words}"
            sign = match.group("sign")
            if sign in {"-", "−"}:
                words = f"minus {words}"
            elif sign == "+":
                words = f"plus {words}"
            return words
        else:
            value_words = "un" if value == 1 else self._spell(value)
            if value >= 20:
                value_words += " de"
            unit = "ban" if value == 1 else "bani"
            words = f"{value_words} {unit}"
            if fraction is not None:
                return match.group()
            sign = match.group("sign")
            if sign in {"-", "−"}:
                words = f"minus {words}"
            elif sign == "+":
                words = f"plus {words}"
            return words
        major_words = "un" if value == 1 else self._spell(value)
        if value >= 20:
            major_words += " de"
        words = f"{major_words} {singular if value == 1 else plural}"
        cents = int(fraction.ljust(2, "0")) if fraction else 0
        if cents:
            cents_words = "un ban" if cents == 1 else self._spell(cents)
            if cents != 1:
                cents_words += " de" if cents >= 20 else ""
                cents_words += " bani"
            # Preserve the explicitly identified major currency for
            # subunit-only amounts (especially MDL, which would otherwise
            # become indistinguishable from RON).
            words = f"{words} și {cents_words}"
        sign = match.group("sign")
        if sign in {"-", "−"}:
            words = f"minus {words}"
        elif sign == "+":
            words = f"plus {words}"
        return words

    def _replace(self, match: regex.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int, feminine: bool = False) -> str:
        if value < 10:
            return (self._ones_f if feminine else self._ones_m)[value]
        if value < 20:
            return (self._teens_f if feminine else self._teens_m)[value - 10]
        tens, ones = divmod(value, 10)
        if not ones:
            return self._tens[tens]
        return f"{self._tens[tens]} și {(self._ones_f if feminine else self._ones_m)[ones]}"

    def _under_thousand(self, value: int, feminine: bool = False) -> str:
        if value < 100:
            return self._under_hundred(value, feminine)
        hundreds, remainder = divmod(value, 100)
        prefix = self._hundreds[hundreds]
        return (
            prefix
            if not remainder
            else f"{prefix} {self._under_hundred(remainder, feminine)}"
        )

    @staticmethod
    def _plural_form(
        value: int, singular: str, plural_two_four: str, plural_other: str
    ) -> str:
        if value == 1:
            return singular
        last_two = value % 100
        if 2 <= value % 10 <= 4 and not 12 <= last_two <= 14:
            return plural_two_four
        return plural_other

    def _spell(self, value: int) -> str:
        if value == 0:
            return "zero"
        groups = []
        scales = (
            (1_000_000_000, "un miliard", "miliarde", "miliarde"),
            (1_000_000, "un milion", "milioane", "milioane"),
            (1_000, "o mie", "mii", "mii"),
        )
        for divisor, singular, plural_two_four, plural_other in scales:
            group, value = divmod(value, divisor)
            if not group:
                continue
            if group == 1:
                groups.append(singular)
                continue
            words = self._under_thousand(group, feminine=True)
            scale = self._plural_form(group, singular, plural_two_four, plural_other)
            if group >= 20:
                words += " de"
            groups.append(f"{words} {scale}")
        if value:
            groups.append(self._under_thousand(value))
        return " ".join(groups)


class RomanianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert validated Romanian cardinal expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired reverse converter for API metadata.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = RomanianDigitsToWordsNumberNormalizer
    max_value = RomanianDigitsToWordsNumberNormalizer.max_value
    _units = {
        "unu": 1,
        "una": 1,
        "doi": 2,
        "două": 2,
        "trei": 3,
        "patru": 4,
        "cinci": 5,
        "șase": 6,
        "șapte": 7,
        "opt": 8,
        "nouă": 9,
    }
    _teens = {
        "zece": 10,
        "unsprezece": 11,
        "doisprezece": 12,
        "douăsprezece": 12,
        "treisprezece": 13,
        "paisprezece": 14,
        "cincisprezece": 15,
        "șaisprezece": 16,
        "șaptesprezece": 17,
        "optsprezece": 18,
        "nouăsprezece": 19,
    }
    _tens = {
        "douăzeci": 20,
        "treizeci": 30,
        "patruzeci": 40,
        "cincizeci": 50,
        "șaizeci": 60,
        "șaptezeci": 70,
        "optzeci": 80,
        "nouăzeci": 90,
    }
    _hundreds = {"sută": (100, "one"), "sute": (100, "many")}
    _scales = {
        "mie": (1_000, "one"),
        "mii": (1_000, "many"),
        "milion": (1_000_000, "one"),
        "milioane": (1_000_000, "many"),
        "miliard": (1_000_000_000, "one"),
        "miliarde": (1_000_000_000, "many"),
    }
    _number_words = (
        set(_units)
        | set(_teens)
        | set(_tens)
        | set(_hundreds)
        | set(_scales)
        | {"zero", "si", "de", "o", "un"}
    )
    _ordinal_words = {"primul", "prima", "primele", "primii", "întâi", "intai"}
    _month_words = {
        "ianuarie",
        "februarie",
        "martie",
        "aprilie",
        "mai",
        "iunie",
        "iulie",
        "august",
        "septembrie",
        "octombrie",
        "noiembrie",
        "decembrie",
    }
    _currency_words = {
        "leu",
        "lei",
        "ban",
        "bani",
        "euro",
        "dolar",
        "dolari",
        "cent",
        "cenți",
        "centi",
        "liră",
        "lire",
    }
    _other_numeric_followers = {
        "virgulă",
        "virgula",
        "punct",
        "întreg",
        "întreagă",
        "întregi",
        "zecime",
        "zecimi",
        "sutime",
        "sutimi",
        "jumătate",
        "jumătăți",
        "treime",
        "treimi",
        "sfert",
        "sferturi",
        "pe",
        "supra",
        "procent",
        "procente",
    }
    _date_time_prefixes = {
        "an",
        "anul",
        "ora",
        "orele",
        "minutul",
        "secunda",
        "la",
    }

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _is_number_linker(cls, word: str) -> bool:
        return word in {"și", "si"}

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        return word not in {"și", "si", "de"} and cls._is_number_word(word)

    @classmethod
    def _parse_under_hundred(cls, words: list[str], start: int, end: int) -> int | None:
        if start >= end:
            return None
        if end - start == 1:
            word = words[start]
            if word == "zero":
                return 0
            if word == "una":
                return None
            return cls._units.get(word, cls._teens.get(word, cls._tens.get(word)))
        if end - start == 3 and words[start + 1] == "și":
            tens = cls._tens.get(words[start])
            unit = cls._units.get(words[start + 2])
            return tens + unit if tens is not None and unit is not None else None
        return None

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int, end: int
    ) -> int | None:
        if start >= end:
            return None
        hundred_index = next(
            (i for i in range(start, end) if words[i] in cls._hundreds), None
        )
        if hundred_index is None:
            return cls._parse_under_hundred(words, start, end)
        if hundred_index - start != 1:
            return None
        coefficient = 1 if words[start] == "o" else cls._units.get(words[start])
        if coefficient is None:
            return None
        if not cls._agrees_with_feminine_scale(
            words, start, hundred_index, coefficient
        ):
            return None
        form = cls._hundreds[words[hundred_index]][1]
        if (coefficient == 1) != (form == "one"):
            return None
        if hundred_index + 1 == end:
            return coefficient * 100
        remainder = cls._parse_under_hundred(words, hundred_index + 1, end)
        if remainder is None or remainder == 0:
            return None
        return coefficient * 100 + remainder

    @staticmethod
    def _agrees_with_feminine_scale(
        words: list[str], start: int, end: int, value: int
    ) -> bool:
        """Check feminine 2/12 forms before ``sută`` or ``mie``.

        Args:
            words: Normalized words in the current expression.
            start: Start of the coefficient expression.
            end: Exclusive end of the coefficient expression.
            value: Parsed coefficient value.

        Returns:
            Whether the coefficient uses the feminine form required by the
            feminine scale noun.
        """
        if value == 1:
            return words[start:end] == ["o"]
        last_two = value % 100
        if value % 10 == 1 and last_two != 11:
            return end > start and words[end - 1] == "una"
        if value % 10 == 2 and last_two != 12:
            return end > start and words[end - 1] == "două"
        if last_two == 12:
            return end > start and words[end - 1] == "douăsprezece"
        return True

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        end = start
        while end < len(words):
            if words[end] == "și":
                if (
                    end > start
                    and words[end - 1] in cls._tens
                    and end + 1 < len(words)
                    and words[end + 1] in cls._units
                ):
                    end += 1
                    continue
                break
            if not cls._is_number_word(words[end]):
                break
            if words[end] == "de" and (
                end + 1 >= len(words) or words[end + 1] not in cls._scales
            ):
                break
            end += 1
        if end == start:
            return None
        total = 0
        cursor = start
        previous_scale = cls.max_value + 1
        while cursor < end:
            marker = next(
                (i for i in range(cursor, end) if words[i] in cls._scales), end
            )
            if marker == end:
                group = cls._parse_under_thousand(words, cursor, end)
                if group is None or (group == 0 and end - start > 1):
                    return None
                total += group
                cursor = end
                break
            scale, form = cls._scales[words[marker]]
            if scale >= previous_scale or marker == cursor:
                return None
            coefficient_end = marker
            has_de = words[coefficient_end - 1] == "de"
            if has_de:
                coefficient_end -= 1
            if coefficient_end == cursor + 1 and words[cursor] in {"o", "un"}:
                coefficient = 1
                if (scale == 1_000) != (words[cursor] == "o"):
                    return None
            else:
                coefficient = cls._parse_under_thousand(words, cursor, coefficient_end)
            if coefficient is None or coefficient == 0:
                return None
            if scale == 1_000 and not cls._agrees_with_feminine_scale(
                words, cursor, coefficient_end, coefficient
            ):
                return None
            if (form == "one") != (coefficient == 1):
                return None
            if has_de != (coefficient >= 20):
                return None
            total += coefficient * scale
            cursor = marker + 1
            previous_scale = scale
        return (total, end) if total <= cls.max_value else None

    @classmethod
    def _is_number_boundary(cls, words: list[str], start: int, end: int) -> bool:
        return (
            end < len(words)
            and words[end] == "de"
            and (end + 1 >= len(words) or words[end + 1] not in cls._scales)
        )

    @classmethod
    def _is_valid_number_span(cls, text, matches, start, end):
        if cls._has_adjacent_unsupported_number_symbol(text, matches, start, end):
            return False
        preceding = cls._previous_word_in_sentence(text, matches, start)
        if preceding is not None:
            if (
                preceding == "de"
                and start >= 2
                and cls._tokens_share_sentence(text, matches, start - 2, start - 1)
                and cls._is_number_word(cls._normalize_word(matches[start - 2].group()))
            ):
                # ``de`` belongs to the preceding number phrase here; do not
                # normalize a second numeric fragment after an invalid linker.
                return False
            if preceding in {
                "minus",
                "negativ",
                "plus",
                "virgulă",
                "virgula",
                "punct",
                "întreg",
                "întreagă",
                "întregi",
                "al",
                "a",
                "ai",
                "ale",
            }:
                return False
            if preceding in cls._date_time_prefixes:
                return False
            if (
                preceding in {"pe", "supra"}
                and start > 1
                and cls._tokens_share_sentence(text, matches, start - 2, start - 1)
                and cls._is_number_word(cls._normalize_word(matches[start - 2].group()))
            ):
                # Keep both operands intact in spoken fraction forms such as
                # ``doi pe trei`` and ``doi supra trei``.
                return False
        following = cls._following_word_in_sentence(text, matches, end)
        if following is not None:
            gap = text[matches[end - 1].end() : matches[end].start()]
            if (
                gap.isspace()
                and following == "de"
                and end + 1 < len(matches)
                and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
                and cls._is_number_word(cls._normalize_word(matches[end + 1].group()))
            ):
                # ``de`` before a counted noun follows a complete cardinal;
                # it cannot link two cardinal fragments.
                return False
            if (
                gap.isspace()
                and following == "și"
                and cls._tens.get(cls._normalize_word(matches[end - 1].group()))
                is not None
            ):
                # An incomplete conjunction construction must not be partly read
                # as a cardinal tens value.
                if (
                    end + 1 >= len(matches)
                    or not cls._tokens_share_sentence(text, matches, end - 1, end + 1)
                    or cls._normalize_word(matches[end + 1].group()) not in cls._units
                ):
                    return False
            if gap.isspace() and (
                following in cls._ordinal_words
                or following in cls._month_words
                or following in cls._currency_words
                or following in cls._other_numeric_followers
            ):
                return False
            if (
                following == "de"
                and end + 1 < len(matches)
                and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
            ):
                next_word = cls._normalize_word(matches[end + 1].group())
                if next_word in cls._currency_words:
                    return False
            if (
                following == "la"
                and end + 1 < len(matches)
                and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
                and cls._normalize_word(matches[end + 1].group()) == "sută"
            ):
                return False
        return True
