"""Standard Albanian cardinal and selected numeric expression normalization.

References:
https://files.peacecorps.gov/multimedia/audio/languagelessons/albania/AL_Albanian_Language_Lessons.pdf
https://theswissbay.ch/pdf/Books/Linguistics/Mega%20linguistics%20pack/Indo-European/Other/Albanian%2C%20Standard%20-%20A%20Reference%20Grammar%20for%20Students%20%28Newmark%29.pdf
https://dspace.aab-edu.net/bitstream/handle/123456789/1161/07.%20Locutions%20with%20value%20of%20numeral%20in%20the%20Albanian%20Language%20-%20Haredin%20Xhaferi.pdf?isAllowed=y&sequence=1
https://lingweb.eva.mpg.de/channumerals/Albanian-Tosk.htm
https://www.bankofalbania.org/About_the_Bank/Core_functions/Currency_issue.html
https://www.bankofalbania.org/Currency/Coins_in_circulation/
https://lsiaal.org/wp-content/uploads/2020/07/6.-Ne-dyqan.pdf
https://unicode.org/cldr/charts/49/summary/sq.html
https://altabanka.com.mk/persona-juridik/depozitat-persona-juridik/depozitat-persona-juridik.nspx

Supports nonnegative cardinal integers through 999,999,999,999. Standalone
forms use tre as the canonical form for three; agreement is not inferred.
Digit-to-words additionally supports Albanian comma decimals, negative signs,
percentages, explicit whole-ALL amounts, and explicitly marked EUR and MKD
amounts. MKD decimals use comma notation and are read digitwise before the
currency name; they are not converted to ``deni`` because an Albanian
minor-unit phrase has not been validated. Explicit RSD amounts use the CLDR Albanian singular/plural names
``dinar serb`` and ``dinarë serbë``. Comma-decimal RSD values through
hundredths are read exactly as decimals before the currency name; they are not
converted to para because a para-based Albanian phrase is not validated.
Fractional ALL amounts and ambiguous or unsupported EUR notation remain
unchanged.
"""

import re

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)

_UNSUPPORTED_ALL_AMOUNT_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
    r"ALL\s*[+\-−]?\s*\p{Nd}+(?:[.,:/\- \u00a0\u202f]\p{Nd}+)*|"
    r"[+\-−]?\s*\p{Nd}+(?:[.,:/\- \u00a0\u202f]\p{Nd}+)*\s*ALL)"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
)
_UNSUPPORTED_MKD_AMOUNT_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
    r"MKD\s*[+\-−]?\s*\p{Nd}+(?:[.,:/\- \u00a0\u202f]\p{Nd}+)*|"
    r"[+\-−]?\s*\p{Nd}+(?:[.,:/\- \u00a0\u202f]\p{Nd}+)*\s*MKD)"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
    flags=regex.IGNORECASE,
)


class AlbanianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported standard Albanian cardinal integer tokens.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _ones = (
        "zero",
        "një",
        "dy",
        "tre",
        "katër",
        "pesë",
        "gjashtë",
        "shtatë",
        "tetë",
        "nëntë",
    )
    _teens = (
        "dhjetë",
        "njëmbëdhjetë",
        "dymbëdhjetë",
        "trembëdhjetë",
        "katërmbëdhjetë",
        "pesëmbëdhjetë",
        "gjashtëmbëdhjetë",
        "shtatëmbëdhjetë",
        "tetëmbëdhjetë",
        "nëntëmbëdhjetë",
    )
    _tens = (
        "",
        "",
        "njëzet",
        "tridhjetë",
        "dyzet",
        "pesëdhjetë",
        "gjashtëdhjetë",
        "shtatëdhjetë",
        "tetëdhjetë",
        "nëntëdhjetë",
    )
    _scales = (("mijë", "mijë"), ("milion", "milionë"), ("miliard", "miliardë"))
    _ALL_AMOUNT_NUMBER = r"(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
    _ALL_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
        rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>ALL)\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_ALL_AMOUNT_NUMBER})|"
        rf"(?P<suffix_amount>{_ALL_AMOUNT_NUMBER})\s*(?P<suffix>ALL))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})"
    )
    _EUR_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign_before>[+\-−]?)(?:(?P<prefix>(?i:EUR)|€)\s*"
        r"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>\p{Nd}+(?:[., \u00a0\u202f]\p{Nd}+)*)|"
        r"(?P<suffix_amount>\p{Nd}+(?:[., \u00a0\u202f]\p{Nd}+)*)\s*"
        r"(?P<suffix>(?i:EUR)|€))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})"
    )
    _MKD_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
        rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>MKD)\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_ALL_AMOUNT_NUMBER})"
        rf"(?:,(?P<prefix_fraction>\p{{Nd}}{{1,2}}))?|"
        rf"(?P<suffix_amount>{_ALL_AMOUNT_NUMBER})"
        rf"(?:,(?P<suffix_fraction>\p{{Nd}}{{1,2}}))?\s*(?P<suffix>MKD))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _RSD_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
        rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>RSD)\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_ALL_AMOUNT_NUMBER})"
        rf"(?:,(?P<prefix_fraction>\p{{Nd}}{{1,2}}))?|"
        rf"(?P<suffix_amount>{_ALL_AMOUNT_NUMBER})"
        rf"(?:,(?P<suffix_fraction>\p{{Nd}}{{1,2}}))?\s*(?P<suffix>RSD))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN = (
        BaseNumberNormalizer.scientific_currency_percent_candidate_pattern(
            r"(?:ALL|EUR|MKD|RSD|€)"
        )
    )

    def __call__(self, text: str) -> str:
        """Convert standalone supported integer tokens in text.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with supported Albanian cardinal forms.
        """
        text = self.normalize_explicit_currency_amounts(text)
        text = self.normalize_explicit_euro_amounts(text)
        text = self.normalize_explicit_mkd_amounts(text)
        text = self.normalize_explicit_rsd_amounts(text)
        text, protected = self.protect_unsupported_numbers(text)
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="presje",
            negative_word="minus",
            positive_word="plus",
            percent_words=" për qind",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            fractional_reading="cardinal",
            ambiguous_three_digit_fraction=False,
            ambiguous_single_grouping_separator=False,
        )
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    def normalize_explicit_currency_amounts(self, text: str) -> str:
        """Render explicitly marked whole Albanian lek amounts.

        Call before case normalization so the uppercase ISO code ``ALL`` stays
        distinguishable from the ordinary word ``all``.
        """

        def replace(match: regex.Match[str]) -> str:
            sign_before = match.group("sign_before") or ""
            sign_after = match.group("sign_after") or ""
            if sign_before and sign_after:
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            separators = {char for char in amount if char in ". \u00a0\u202f"}
            if len(separators) > 1:
                return match.group()
            groups = regex.split(r"[. \u00a0\u202f]", amount)
            if len(groups) > 1 and (
                not 1 <= len(groups[0]) <= 3
                or any(len(group) != 3 for group in groups[1:])
            ):
                return match.group()
            digits = "".join(groups)
            if len(digits) > 1 and digits.startswith("0"):
                return match.group()
            try:
                value = int("".join(str(int(char)) for char in digits))
            except ValueError:
                return match.group()
            if value > self.max_value:
                return match.group()
            currency = "lek" if value == 1 else "lekë"
            words = f"{self._spell(value)} {currency}"
            sign = sign_before or sign_after
            if sign in {"-", "−"}:
                return f"minus {words}"
            return f"plus {words}" if sign == "+" else words

        return self._ALL_AMOUNT_PATTERN.sub(replace, text)

    def normalize_explicit_euro_amounts(self, text: str) -> str:
        """Render explicitly marked EUR amounts without inferring a locale.

        A single period followed by three digits is preserved because it can
        represent either a grouped integer or a decimal with excessive
        precision. Comma decimals follow Albanian notation; point decimals
        accept one or two digits for common machine-readable euro amounts.
        """

        def replace(match: regex.Match[str]) -> str:
            signs = (match.group("sign_before") or "", match.group("sign_after") or "")
            if sum(bool(sign) for sign in signs) > 1:
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            parsed = self._parse_euro_amount(amount)
            if parsed is None:
                return match.group()
            euros, cents = parsed
            parts = []
            if euros or cents == 0:
                parts.append(f"{self._spell(euros)} euro")
            if cents:
                parts.append(f"{self._spell(cents)} cent")
            words = " e ".join(parts)
            sign = next((candidate for candidate in signs if candidate), "")
            if sign in {"-", "−"}:
                return f"minus {words}"
            return f"plus {words}" if sign == "+" else words

        return self._EUR_AMOUNT_PATTERN.sub(replace, text)

    def normalize_explicit_mkd_amounts(self, text: str) -> str:
        """Render explicit Macedonian denar amounts marked with ``MKD``.

        Decimal fractions are read digitwise with ``presje`` and retain the
        currency name. They are not converted to deni because an Albanian
        minor-unit phrase has not been independently validated.
        """

        def replace(match: regex.Match[str]) -> str:
            signs = (
                match.group("sign_before") or "",
                match.group("sign_after") or "",
            )
            if sum(bool(sign) for sign in signs) > 1:
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            separators = {char for char in amount if char in ". \u00a0\u202f"}
            if len(separators) > 1:
                return match.group()
            groups = regex.split(r"[. \u00a0\u202f]", amount)
            if len(groups) > 1 and (
                not 1 <= len(groups[0]) <= 3
                or any(len(group) != 3 for group in groups[1:])
            ):
                return match.group()
            try:
                digits = "".join(str(int(char)) for group in groups for char in group)
                value = int(digits)
            except ValueError:
                return match.group()
            if (len(digits) > 1 and digits.startswith("0")) or value > self.max_value:
                return match.group()
            fraction = match.group("prefix_fraction") or match.group("suffix_fraction")
            fraction_digits = (
                "".join(str(int(char)) for char in fraction) if fraction else ""
            )
            words = self._spell(value)
            if fraction is not None:
                words += " presje " + " ".join(
                    self._ones[int(digit)] for digit in fraction_digits
                )
            singular = value == 1 and not any(digit != "0" for digit in fraction_digits)
            unit = "denar maqedonas" if singular else "denarë maqedonas"
            words = f"{words} {unit}"
            sign = next((candidate for candidate in signs if candidate), "")
            if sign in {"-", "−"}:
                return f"minus {words}"
            return f"plus {words}" if sign == "+" else words

        return self._MKD_AMOUNT_PATTERN.sub(replace, text)

    def normalize_explicit_rsd_amounts(self, text: str) -> str:
        """Render explicitly coded whole RSD amounts with Albanian CLDR names."""

        def replace(match: regex.Match[str]) -> str:
            signs = (
                match.group("sign_before") or "",
                match.group("sign_after") or "",
            )
            if sum(bool(sign) for sign in signs) > 1:
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            separators = {char for char in amount if char in ". \u00a0\u202f"}
            if len(separators) > 1:
                return match.group()
            groups = regex.split(r"[. \u00a0\u202f]", amount)
            if len(groups) > 1 and (
                not 1 <= len(groups[0]) <= 3
                or any(len(group) != 3 for group in groups[1:])
            ):
                return match.group()
            digits = "".join(groups)
            if (len(digits) > 1 and digits.startswith("0")) or not digits.isdigit():
                return match.group()
            value = int(digits)
            if value > self.max_value:
                return match.group()
            fraction = match.group("prefix_fraction") or match.group("suffix_fraction")
            if fraction is None:
                fraction_digits = ""
                words = self._spell(value)
            else:
                fraction_digits = "".join(str(int(char)) for char in fraction)
                words = f"{self._spell(value)} presje " + " ".join(
                    self._ones[int(digit)] for digit in fraction_digits
                )
            singular = value == 1 and all(digit == "0" for digit in fraction_digits)
            unit = "dinar serb" if singular else "dinarë serbë"
            words = f"{words} {unit}"
            sign = next((candidate for candidate in signs if candidate), "")
            if sign in {"-", "−"}:
                return f"minus {words}"
            return f"plus {words}" if sign == "+" else words

        return self._RSD_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _parse_euro_amount(cls, amount: str) -> tuple[int, int] | None:
        """Parse explicitly marked EUR notation exactly, without rounding."""
        if amount.count(",") > 1:
            return None
        integer_text = amount
        fraction_text = ""
        if "," in amount:
            integer_text, fraction_text = amount.split(",")
            if len(fraction_text) not in {1, 2}:
                return None
        elif "." in amount:
            if amount.count(".") == 1:
                integer_text, fraction_text = amount.split(".")
                if len(fraction_text) not in {1, 2}:
                    return None
            else:
                integer_text = amount

        grouping_marks = {char for char in integer_text if char in ". \u00a0\u202f"}
        if len(grouping_marks) > 1:
            return None
        separator = next(iter(grouping_marks)) if grouping_marks else None
        groups = integer_text.split(separator) if separator else [integer_text]
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        if len(groups) == 2 and separator == "." and not fraction_text:
            return None
        digits = "".join(groups)
        if len(digits) > 1 and digits.startswith("0"):
            return None
        try:
            euros = int("".join(str(int(char)) for char in digits))
            cents = int(
                ("".join(str(int(char)) for char in fraction_text)).ljust(2, "0")
            )
        except ValueError:
            return None
        if euros > cls.max_value:
            return None
        return euros, cents

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Keep unsupported numeric forms intact during text cleanup."""
        text = cls().normalize_explicit_currency_amounts(text)
        text = cls().normalize_explicit_euro_amounts(text)
        text = cls().normalize_explicit_mkd_amounts(text)
        text = cls().normalize_explicit_rsd_amounts(text)

        def supported(token: str) -> bool:
            scientific_percent = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
            if scientific_percent is not None:
                parts = cls._scientific_components(scientific_percent.group("number"))
                return parts is not None and not (
                    len(parts[1]) > 1 and parts[1].startswith("0")
                )
            parts = cls._scientific_components(token)
            if parts is not None:
                _, integer_digits, _, _, _ = parts
                return not (len(integer_digits) > 1 and integer_digits.startswith("0"))
            return BaseNumberNormalizer._is_supported_decimal_percent_expression(
                token,
                max_value=cls.max_value,
                decimal_separators=(",",),
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
                ambiguous_three_digit_fraction=False,
                allow_positive_sign=True,
            )

        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=supported,
            currency_markers=("ALL",),
            additional_pattern=regex.compile(
                rf"(?:{cls._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.pattern}|"
                rf"{_UNSUPPORTED_ALL_AMOUNT_PATTERN.pattern}|"
                rf"{_UNSUPPORTED_MKD_AMOUNT_PATTERN.pattern})",
                flags=(
                    cls._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.flags
                    | _UNSUPPORTED_ALL_AMOUNT_PATTERN.flags
                    | _UNSUPPORTED_MKD_AMOUNT_PATTERN.flags
                ),
            ),
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse scientific notation with Albanian or textbook decimal marks."""
        for separator in (",", "."):
            parts = BaseNumberNormalizer._parse_scientific_components(
                token, decimal_separator=separator, max_value=cls.max_value
            )
            if parts is not None:
                return parts
        return None

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render scientific notation without evaluating its exponent.

        The wording follows Albanian mathematics terminology for scientific
        notation and powers of ten; it is a deterministic normalization form.
        """
        rendered = self._render_scientific(match.group())
        return rendered if rendered is not None else match.group()

    @classmethod
    def _render_scientific(cls, token: str) -> str | None:
        """Render one validated scientific number, or return ``None``."""
        parts = cls._scientific_components(token)
        if parts is None:
            return None
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return None
        mantissa = integer_digits + ("," + fraction_digits if fraction_digits else "")
        normalizer = cls()
        words = BaseNumberNormalizer._replace_decimal_percent_expressions(
            mantissa,
            normalizer._spell,
            max_value=cls.max_value,
            decimal_separator=",",
            decimal_word="presje",
            negative_word="",
            percent_words="",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            fractional_reading="cardinal",
            ambiguous_three_digit_fraction=False,
            ambiguous_single_grouping_separator=False,
        )
        exponent = normalizer._spell(int(exponent_digits))
        if sign in {"-", "−"}:
            words = "minus " + words
        elif sign == "+":
            words = "plus " + words
        if exponent_sign in {"-", "−"}:
            exponent = "minus " + exponent
        elif exponent_sign == "+":
            exponent = "plus " + exponent
        return f"{words} shumëzuar me dhjetë në fuqi të {exponent}"

    @classmethod
    def _replace_scientific_percentages(cls, text: str) -> str:
        """Append Albanian ``për qind`` to supported scientific readings."""

        def replace(match: regex.Match[str]) -> str:
            number = match.group("number")
            rendered = cls._render_scientific(number)
            return f"{rendered} për qind" if rendered is not None else match.group()

        return cls._SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 10:
            return self._ones[value]
        if value < 20:
            return self._teens[value - 10]
        tens, ones = divmod(value, 10)
        if not ones:
            return self._tens[tens]
        return f"{self._tens[tens]} e {self._ones[ones]}"

    def _under_thousand(self, value: int) -> str:
        if value < 100:
            return self._under_hundred(value)
        hundreds, remainder = divmod(value, 100)
        prefix = "njëqind" if hundreds == 1 else self._ones[hundreds] + "qind"
        return (
            prefix if not remainder else prefix + " e " + self._under_hundred(remainder)
        )

    @staticmethod
    def _scale_form(value: int, forms: tuple[str, str]) -> str:
        return forms[0] if value == 1 else forms[1]

    def _spell(self, value: int) -> str:
        if value < 1000:
            return self._under_thousand(value)
        chunks = []
        while value:
            chunks.append(value % 1000)
            value //= 1000
        words = []
        for index in range(len(chunks) - 1, -1, -1):
            chunk = chunks[index]
            if not chunk:
                continue
            if index:
                scale = self._scale_form(chunk, self._scales[index - 1])
                prefix = "një" if chunk == 1 else self._under_thousand(chunk)
                words.append(f"{prefix} {scale}")
            else:
                words.append(self._under_thousand(chunk))
        return " e ".join(words)


class AlbanianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse standard Albanian cardinal words with explicit composition rules.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = AlbanianDigitsToWordsNumberNormalizer.max_value
    digits_to_words_normalizer_class = AlbanianDigitsToWordsNumberNormalizer

    _ONES = {
        "zero": 0,
        "një": 1,
        "dy": 2,
        "tre": 3,
        "tri": 3,
        "katër": 4,
        "pesë": 5,
        "gjashtë": 6,
        "shtatë": 7,
        "tetë": 8,
        "nëntë": 9,
    }
    _TEENS = {
        "dhjetë": 10,
        "njëmbëdhjetë": 11,
        "dymbëdhjetë": 12,
        "trembëdhjetë": 13,
        "katërmbëdhjetë": 14,
        "pesëmbëdhjetë": 15,
        "gjashtëmbëdhjetë": 16,
        "shtatëmbëdhjetë": 17,
        "tetëmbëdhjetë": 18,
        "nëntëmbëdhjetë": 19,
    }
    _TENS = {
        "njëzet": 20,
        "njëzetë": 20,
        "tridhjetë": 30,
        "dyzet": 40,
        "dyzetë": 40,
        "pesëdhjetë": 50,
        "gjashtëdhjetë": 60,
        "shtatëdhjetë": 70,
        "tetëdhjetë": 80,
        "nëntëdhjetë": 90,
    }
    _HUNDREDS = {
        "njëqind": 100,
        "dyqind": 200,
        "treqind": 300,
        "katërqind": 400,
        "pesëqind": 500,
        "gjashtëqind": 600,
        "shtatëqind": 700,
        "tetëqind": 800,
        "nëntëqind": 900,
    }
    _SCALE_VALUES = {
        "mijë": 1_000,
        "milion": 1_000_000,
        "milionë": 1_000_000,
        "miliard": 1_000_000_000,
        "miliardë": 1_000_000_000,
    }
    _UNSUPPORTED_CONTEXT_WORDS = frozenset(
        {
            "minus",
            "negativ",
            "negative",
            "presje",
            "pikë",
            "përqind",
            "përqindje",
            "lek",
            "lekë",
            "euro",
            "euros",
            "dollar",
            "dollarë",
            "ora",
            "orë",
            "minutë",
            "minuta",
            "sekondë",
            "sekonda",
            "gjysmë",
            "çerek",
            "janar",
            "shkurt",
            "mars",
            "prill",
            "maj",
            "qershor",
            "korrik",
            "gusht",
            "shtator",
            "tetor",
            "nëntor",
            "dhjetor",
        }
    )
    _NUMBER_WORDS = frozenset(
        {*_ONES, *_TEENS, *_TENS, *_HUNDREDS, *_SCALE_VALUES, "qind", "e"}
    )

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._NUMBER_WORDS

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        # ``e`` is also an ordinary conjunction and cannot start a cardinal.
        return word != "e" and cls._is_number_word(word)

    @classmethod
    def _under_hundred(cls, words: list[str]) -> int | None:
        if not words:
            return None
        if len(words) == 1:
            word = words[0]
            return cls._ONES.get(word, cls._TEENS.get(word, cls._TENS.get(word)))
        if len(words) == 3 and words[1] == "e" and words[0] in cls._TENS:
            unit = cls._ONES.get(words[2])
            if unit is not None and unit > 0:
                return cls._TENS[words[0]] + unit
        return None

    @classmethod
    def _under_thousand(cls, words: list[str]) -> int | None:
        if not words:
            return None
        direct = cls._under_hundred(words)
        if direct is not None:
            return direct
        if len(words) >= 2 and words[0] in cls._ONES and words[1] == "qind":
            coefficient = cls._ONES[words[0]]
            if coefficient <= 0:
                return None
            hundred = coefficient * 100
            if len(words) == 2:
                return hundred
            if words[2] != "e":
                return None
            remainder = cls._under_hundred(words[3:])
            return hundred + remainder if remainder is not None and remainder else None
        if words[0] in cls._HUNDREDS:
            hundred = cls._HUNDREDS[words[0]]
            if len(words) == 1:
                return hundred
            if words[1] != "e":
                return None
            remainder = cls._under_hundred(words[2:])
            if remainder is not None and remainder > 0:
                return hundred + remainder
        return None

    @classmethod
    def _parse_value(cls, words: list[str], max_value: int) -> int | None:
        if not words:
            return 0
        direct = cls._under_thousand(words)
        if direct is not None and direct <= max_value:
            return direct

        # High scales precede lower ones; ``e`` separates the scale groups.
        for scale in (1_000_000_000, 1_000_000, 1_000):
            if scale > max_value:
                continue
            for index, word in enumerate(words):
                if cls._SCALE_VALUES.get(word) != scale:
                    continue
                coefficient = cls._parse_value(words[:index], 999)
                if coefficient is None or coefficient == 0:
                    return None
                if index + 1 < len(words):
                    if words[index + 1] != "e":
                        return None
                    remainder_words = words[index + 2 :]
                else:
                    remainder_words = []
                remainder = cls._parse_value(remainder_words, scale - 1)
                if remainder is None:
                    return None
                value = coefficient * scale + remainder
                return value if value <= max_value else None
        return None

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        """Keep neighboring unsupported numeric markers from partial conversion."""
        if cls._has_adjacent_unsupported_number_symbol(text, matches, start, end):
            return False
        for index in (start - 1, end):
            if index < 0 or index >= len(matches):
                continue
            gap = (
                text[matches[index].end() : matches[start].start()]
                if index < start
                else text[matches[end - 1].end() : matches[index].start()]
            )
            if gap and not gap.isspace():
                continue
            if (
                cls._normalize_word(matches[index].group())
                in cls._UNSUPPORTED_CONTEXT_WORDS
            ):
                return False
        return True

    def _parse_number_words(
        self, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse the longest complete standard Albanian cardinal prefix."""
        end = start
        best = None
        while end < len(words) and self._is_number_word(words[end]):
            end += 1
            candidate = words[start:end]
            # ``një`` is also the indefinite article; require numeral context.
            if len(candidate) == 1 and candidate[0] == "një":
                continue
            value = self._parse_value(candidate, self.max_value)
            if value is not None:
                best = (value, end)
        return best
