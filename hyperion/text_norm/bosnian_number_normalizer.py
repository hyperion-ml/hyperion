"""Bosnian cardinal integer normalization.

References:
https://www.omniglot.com/language/numbers/bosnian.htm
https://www.grammatiken.de/bosnische-grammatik-online-lernen/bosnische-zahlen-ab-einhunderteins-sto-jedan-aufzaehlung-uebersicht-tabelle.php
https://www.grammatiken.de/bosnische-grammatik-online-lernen/bosnische-zahlen-einundzwanzig-bis-einhundert-anhaengen-von-deset-zehnerstelle-einerstelle-osamdeset-devedeset-sto-uebung.php
https://pf.unsa.ba/images/casopis/Casopis%20Prozor%20u%20svijet%20obrazovanja%2C%20nauke%20i%20mladih%2C%20Br.%201_2023.pdf

Supports nonnegative cardinal integers through 999,999,999,999. Uses hiljada,
milion/miliona, and milijarda forms. Optional conjunctions and alternate
regional number words are not emitted. Comma-decimal, signed, percentage,
scientific, and explicitly marked BAM expressions are verbalized with
language-specific forms. Ambiguous or unsupported numeric forms are preserved.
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


class BosnianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Expand supported Bosnian cardinal and numeric expressions.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _ones = (
        "nula",
        "jedan",
        "dva",
        "tri",
        "četiri",
        "pet",
        "šest",
        "sedam",
        "osam",
        "devet",
    )
    _feminine_ones = (
        "nula",
        "jedna",
        "dvije",
        "tri",
        "četiri",
        "pet",
        "šest",
        "sedam",
        "osam",
        "devet",
    )
    _teens = (
        "deset",
        "jedanaest",
        "dvanaest",
        "trinaest",
        "četrnaest",
        "petnaest",
        "šesnaest",
        "sedamnaest",
        "osamnaest",
        "devetnaest",
    )
    _tens = (
        "",
        "",
        "dvadeset",
        "trideset",
        "četrdeset",
        "pedeset",
        "šezdeset",
        "sedamdeset",
        "osamdeset",
        "devedeset",
    )
    _hundreds = (
        "",
        "sto",
        "dvjesto",
        "tristo",
        "četiristo",
        "petsto",
        "šeststo",
        "sedamsto",
        "osamsto",
        "devetsto",
    )
    _scales = (
        (1_000_000_000, "billion"),
        (1_000_000, "million"),
        (1_000, "thousand"),
    )
    _BAM_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<sign_before>[+\-−]?)(?:(?P<prefix>(?i:BAM)|KM)\s*"
        r"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>"
        r"(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}{1,2})?)|"
        r"(?P<suffix_amount>(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}{1,2})?)\s*(?P<suffix>(?i:BAM)|KM))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})"
    )
    _POSITIVE_EXPRESSION_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])\+"
        r"(?P<body>(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}+)?(?:\s*[%％])?)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-−]|[.,]\p{Nd})"
    )

    def __call__(self, text: str) -> str:
        """Expand supported Bosnian cardinal and common numeric expressions.

        Args:
            text: Text containing numeric expressions.

        Returns:
            Text with supported expressions written in Bosnian.
        """
        text = regex.sub(
            r"\p{Nd}",
            lambda m: str(unicodedata.decimal(m.group())),
            text,
        )
        text, protected = self.protect_unsupported_numbers(text)
        text = self._replace_bam_amounts(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="zarez",
            negative_word="minus",
            percent_words=" posto",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=True,
            ambiguous_single_grouping_separator=True,
        )
        text = self._replace_positive_expressions(text)
        text = BaseNumberNormalizer._replace_standalone_cardinal_digits(
            text, self._replace_digits
        )
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Preserve unsupported formatted expressions while allowing Bosnian decimals.

        Decimal comma is accepted; periods and spaces are grouping marks only
        when grouped in triplets. A lone period between digits is ambiguous
        and remains protected.
        """

        def supported(token: str) -> bool:
            if token.startswith("+"):
                token = token[1:]
            if cls._is_supported_bam_amount(token):
                return True
            parts = cls._scientific_components(token)
            if parts is not None:
                _, integer, _, _, _ = parts
                return not (len(integer) > 1 and integer.startswith("0"))
            return BaseNumberNormalizer._is_supported_decimal_percent_expression(
                token,
                max_value=cls.max_value,
                decimal_separators=(",",),
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
                ambiguous_three_digit_fraction=True,
                ambiguous_single_grouping_separator=True,
            )

        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=supported,
            additional_pattern=cls._BAM_AMOUNT_PATTERN,
        )

    @classmethod
    def _is_supported_decimal_percent_expression(cls, token: str) -> bool:
        """Validate a complete Bosnian comma-decimal or percentage token."""
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(",",),
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=True,
            ambiguous_single_grouping_separator=True,
        )

    def _replace_positive_expressions(self, text: str) -> str:
        """Render explicit plus signs for otherwise supported expressions."""

        def replace(match: regex.Match[str]) -> str:
            body = match.group("body")
            if not self._is_supported_decimal_percent_expression(body):
                return match.group()
            spoken = BaseNumberNormalizer._replace_decimal_percent_expressions(
                body,
                self._spell,
                max_value=self.max_value,
                decimal_separator=",",
                decimal_word="zarez",
                negative_word="minus",
                percent_words=" posto",
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
                fractional_reading="digits",
                ambiguous_three_digit_fraction=True,
                ambiguous_single_grouping_separator=True,
            )
            return "plus " + spoken

        return self._POSITIVE_EXPRESSION_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_bam_amount(cls, token: str) -> bool:
        """Check one fully marked BAM or KM amount with an optional sign."""
        match = cls._BAM_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        before = match.group("sign_before") or ""
        after = match.group("sign_after") or ""
        if before and after:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return (
            BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=cls.max_value,
                decimal_separator=",",
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
            )
            is not None
        )

    def _replace_bam_amounts(self, text: str) -> str:
        """Render explicitly identified Bosnian convertible-mark amounts."""

        def replace(match: regex.Match[str]) -> str:
            before = match.group("sign_before") or ""
            after = match.group("sign_after") or ""
            if before and after:
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            parsed = BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=self.max_value,
                decimal_separator=",",
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
            )
            if parsed is None:
                return match.group()
            value, fraction = parsed
            sign = before or after
            rendered = self._render_bam_amount(value, fraction, sign in {"-", "−"})
            return "plus " + rendered if sign == "+" else rendered

        return self._BAM_AMOUNT_PATTERN.sub(replace, text)

    def _render_bam_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render a mark amount using Bosnian gender and plural forms."""
        last_two = value % 100
        last_digit = value % 10
        words = self._spell(value)
        if last_digit == 1 and last_two != 11:
            words = self._replace_final_cardinal(words, "jedan", "jedna")
            currency = "konvertibilna marka"
        elif 2 <= last_digit <= 4 and not 12 <= last_two <= 14:
            words = self._replace_final_cardinal(words, "dva", "dvije")
            currency = "konvertibilne marke"
        else:
            currency = "konvertibilnih maraka"
        parts = [f"{words} {currency}"]
        if fraction is not None:
            feninga = int(fraction.ljust(2, "0"))
            if feninga:
                fening_words = self._spell(feninga)
                last_two_feninga = feninga % 100
                fening_form = (
                    "fening"
                    if feninga % 10 == 1 and last_two_feninga != 11
                    else "feninga"
                )
                parts.append(f"{fening_words} {fening_form}")
        result = " i ".join(parts)
        return f"minus {result}" if negative else result

    @staticmethod
    def _replace_final_cardinal(text: str, source: str, target: str) -> str:
        """Apply a feminine agreement form to a final one or two in an amount."""
        words = text.split()
        if words and words[-1] == source:
            words[-1] = target
        return " ".join(words)

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Bosnian comma-decimal scientific notation exactly."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Read scientific notation as a technical power expression."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent = parts
        if len(integer) > 1 and integer.startswith("0"):
            return match.group()
        mantissa = integer + ("," + fraction if fraction else "")
        if sign in {"-", "−"}:
            mantissa = "-" + mantissa
        mantissa_words = BaseNumberNormalizer._replace_decimal_percent_expressions(
            mantissa,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="zarez",
            negative_word="minus",
            percent_words="",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=True,
            ambiguous_single_grouping_separator=True,
        )
        if sign == "+":
            mantissa_words = "plus " + mantissa_words
        exponent_words = self._spell(int(exponent))
        if exponent_sign in {"-", "−"}:
            exponent_words = "minus " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "plus " + exponent_words
        return f"{mantissa_words} puta deset na stepen s eksponentom {exponent_words}"

    def _replace_digits(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_thousand(self, value: int, feminine: bool = False) -> str:
        if value == 0:
            return ""
        hundreds, remainder = divmod(value, 100)
        words = [self._hundreds[hundreds]] if hundreds else []
        if remainder >= 20:
            tens, ones = divmod(remainder, 10)
            words.append(self._tens[tens])
            if ones:
                words.append(
                    self._feminine_ones[ones] if feminine else self._ones[ones]
                )
        elif remainder >= 10:
            words.append(self._teens[remainder - 10])
        elif remainder:
            words.append(
                self._feminine_ones[remainder] if feminine else self._ones[remainder]
            )
        return " ".join(words)

    @staticmethod
    def _thousand_word(value: int) -> str:
        last_digit = value % 10
        last_two = value % 100
        if last_digit == 1 and last_two != 11:
            return "hiljada"
        if 2 <= last_digit <= 4 and not 12 <= last_two <= 14:
            return "hiljade"
        return "hiljada"

    @staticmethod
    def _million_word(value: int) -> str:
        return "milion" if value % 10 == 1 and value % 100 != 11 else "miliona"

    @staticmethod
    def _billion_word(value: int) -> str:
        last_two = value % 100
        if value % 10 == 1 and last_two != 11:
            return "milijarda"
        if 2 <= value % 10 <= 4 and not 12 <= last_two <= 14:
            return "milijarde"
        return "milijardi"

    def _scale_group(self, value: int, scale: str) -> str:
        if scale == "thousand":
            if value == 1:
                return "hiljada"
            number = self._under_thousand(value, feminine=True)
            return f"{number} {self._thousand_word(value)}"
        if scale == "million":
            if value == 1:
                return "milion"
            number = self._under_thousand(value)
            return f"{number} {self._million_word(value)}"
        if value == 1:
            return "milijarda"
        number = self._under_thousand(value, feminine=True)
        return f"{number} {self._billion_word(value)}"

    def _spell(self, value: int) -> str:
        if value == 0:
            return self._ones[0]
        groups = []
        for scale_value, scale_name in self._scales:
            group, value = divmod(value, scale_value)
            if group:
                groups.append(self._scale_group(group, scale_name))
        if value:
            groups.append(self._under_thousand(value))
        return " ".join(groups)


class BosnianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert validated Bosnian cardinal expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Reverse converter supplying canonical forms.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = BosnianDigitsToWordsNumberNormalizer
    max_value = BosnianDigitsToWordsNumberNormalizer.max_value
    # Bosnian/currency, time, and fraction terms mark unsupported expressions;
    # the selected forms are sourced in the language support inventory.
    _unsupported_number_prefix_words = frozenset(
        {
            "minus",
            "plus",
            "negativan",
            "negativna",
            "negativno",
            "pola",
            "po",
            "kroz",
            "zarez",
        }
    )
    _unsupported_number_context_words = frozenset(
        {
            "euro",
            "eura",
            "evro",
            "evra",
            "cent",
            "centa",
            "centi",
            "fening",
            "feninga",
            "feninge",
            "marka",
            "marke",
            "maraka",
            "konvertibilna",
            "konvertibilne",
            "konvertibilnih",
            "konvertibilni",
            "konvertibilnu",
            "bam",
            "dolar",
            "dolara",
            "dolari",
            "posto",
            "procenat",
            "procenta",
            "procenti",
            "procenata",
            "procent",
            "polovina",
            "polovinu",
            "polovine",
            "trećina",
            "trećinu",
            "trećine",
            "četvrtina",
            "četvrtinu",
            "četvrtine",
            "petina",
            "petinu",
            "petine",
            "šestina",
            "šestinu",
            "šestine",
            "sedmina",
            "sedminu",
            "sedmine",
            "osmina",
            "osminu",
            "osmine",
            "devetina",
            "devetinu",
            "devetine",
            "desetina",
            "desetinu",
            "desetine",
            "zarez",
            "januar",
            "januara",
            "februar",
            "februara",
            "mart",
            "marta",
            "april",
            "aprila",
            "maj",
            "maja",
            "juni",
            "juna",
            "juli",
            "jula",
            "avgust",
            "avgusta",
            "septembar",
            "septembra",
            "oktobar",
            "oktobra",
            "novembar",
            "novembra",
            "decembar",
            "decembra",
            "sat",
            "sata",
            "sati",
            "čas",
            "časa",
            "časova",
            "minut",
            "minuta",
            "minute",
            "sekunda",
            "sekunde",
            "sekundi",
            "prvi",
            "prva",
            "prvo",
            "prvog",
            "prvoj",
            "prvom",
            "drugi",
            "druga",
            "drugo",
            "drugog",
            "drugoj",
            "drugom",
            "treći",
            "treća",
            "treće",
            "trećeg",
            "trećoj",
            "trećem",
            "četvrti",
            "četvrta",
            "četvrto",
            "četvrtog",
            "peti",
            "peta",
            "peto",
            "šesti",
            "šesta",
            "šesto",
            "sedmi",
            "sedma",
            "sedmo",
            "osmi",
            "osma",
            "osmo",
            "deveti",
            "deveta",
            "deveto",
        }
    )

    _ones = {
        "nula": 0,
        "jedan": 1,
        "jedna": 1,
        "dva": 2,
        "dvije": 2,
        "tri": 3,
        "četiri": 4,
        "pet": 5,
        "šest": 6,
        "sedam": 7,
        "osam": 8,
        "devet": 9,
    }
    _teens = {
        "deset": 10,
        "jedanaest": 11,
        "dvanaest": 12,
        "trinaest": 13,
        "četrnaest": 14,
        "petnaest": 15,
        "šesnaest": 16,
        "sedamnaest": 17,
        "osamnaest": 18,
        "devetnaest": 19,
    }
    _tens = {
        "dvadeset": 20,
        "trideset": 30,
        "četrdeset": 40,
        "pedeset": 50,
        "šezdeset": 60,
        "sedamdeset": 70,
        "osamdeset": 80,
        "devedeset": 90,
    }
    _hundreds = {
        "sto": 100,
        "dvjesto": 200,
        "tristo": 300,
        "četiristo": 400,
        "petsto": 500,
        "šeststo": 600,
        "sedamsto": 700,
        "osamsto": 800,
        "devetsto": 900,
    }
    _scales = {
        "hiljada": 1_000,
        "hiljade": 1_000,
        "milion": 1_000_000,
        "miliona": 1_000_000,
        "milijarda": 1_000_000_000,
        "milijarde": 1_000_000_000,
        "milijardi": 1_000_000_000,
    }
    _number_words = (
        set(_ones) | set(_teens) | set(_tens) | set(_hundreds) | set(_scales) | {"i"}
    )

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int, end: int
    ) -> tuple[int, int] | None:
        if start >= end:
            return None
        if end - start == 1:
            value = cls._ones.get(words[start])
            if value is None:
                value = cls._teens.get(words[start])
            if value is None:
                value = cls._tens.get(words[start])
            return None if value is None else (value, end)
        if end - start == 2 and words[start] in cls._tens:
            unit = cls._ones.get(words[start + 1])
            if unit is not None and 1 <= unit <= 9:
                return cls._tens[words[start]] + unit, end
        if end - start == 3 and words[start] in cls._tens and words[start + 1] == "i":
            unit = cls._ones.get(words[start + 2])
            if unit is not None and 1 <= unit <= 9:
                return cls._tens[words[start]] + unit, end
        return None

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int, end: int
    ) -> tuple[int, int] | None:
        if start >= end:
            return None
        if words[start] not in cls._hundreds:
            return cls._parse_under_hundred(words, start, end)
        value = cls._hundreds[words[start]]
        if start + 1 == end:
            return value, end
        remainder = cls._parse_under_hundred(words, start + 1, end)
        if remainder is None or remainder[1] != end or remainder[0] == 0:
            return None
        return value + remainder[0], end

    @classmethod
    def _scale_form_is_valid(cls, coefficient: int, word: str) -> bool:
        last_two = coefficient % 100
        last_digit = coefficient % 10
        if word in {"hiljada", "hiljade"}:
            if last_digit == 1 and last_two != 11:
                return word == "hiljada"
            if 2 <= last_digit <= 4 and not 12 <= last_two <= 14:
                return word == "hiljade"
            return word == "hiljada"
        if word == "milijarda":
            return last_digit == 1 and last_two != 11
        if word == "milijarde":
            return 2 <= last_digit <= 4 and not 12 <= last_two <= 14
        if word == "milijardi":
            return not (
                (last_digit == 1 and last_two != 11)
                or (2 <= last_digit <= 4 and not 12 <= last_two <= 14)
            )
        # Million follows the final one/two-digit agreement pattern: a group
        # ending in one (except 11) takes ``milion``; all other groups take
        # ``miliona``. The rule applies to compound coefficients too, e.g.
        # ``dvadeset i jedan milion``.
        last_two = coefficient % 100
        last_digit = coefficient % 10
        singular_million = last_digit == 1 and last_two != 11
        if word == "milion":
            return singular_million
        return word == "miliona" and not singular_million

    @classmethod
    def _scale_coefficient_gender_is_valid(
        cls, words: list[str], start: int, end: int, scale_word: str, value: int
    ) -> bool:
        """Check gender agreement of one/two immediately before a scale.

        Bosnian ``hiljada`` and ``milijarda`` are feminine, while ``milion``
        is masculine. The difference is visible in one/two forms (``jedna`` /
        ``dvije`` versus ``jedan`` / ``dva``), including compound coefficients
        such as ``dvadeset i jedna``. Other unit forms are shared across these
        genders.
        """
        if value % 100 in {11, 12} or value % 10 not in {1, 2}:
            return True

        feminine_scale = scale_word in {
            "hiljada",
            "hiljade",
            "milijarda",
            "milijarde",
            "milijardi",
        }
        expected = (
            {1: "jedna", 2: "dvije"} if feminine_scale else {1: "jedan", 2: "dva"}
        )[value % 10]
        return end > start and words[end - 1] == expected

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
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
            scale = cls._scales.get(words[marker])
            if scale is None:
                continue
            if scale >= previous_scale:
                return None
            if marker == cursor:
                if not found_scale:
                    coefficient = 1
                else:
                    return None
            else:
                group = cls._parse_under_thousand(words, cursor, marker)
                if group is None or group[1] != marker or group[0] == 0:
                    return None
                coefficient = group[0]
                if not cls._scale_coefficient_gender_is_valid(
                    words, cursor, marker, words[marker], coefficient
                ):
                    return None
            if not cls._scale_form_is_valid(coefficient, words[marker]):
                return None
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
            parsed = cls._parse_under_thousand(words, start, end)
            if parsed is None or parsed[1] != end:
                return None
            total = parsed[0]

        # Bare ``jedan`` commonly serves as a determiner, and ``sto`` also
        # means "table" in Bosnian. Keep either word unless another numeric
        # component makes the cardinal reading clear.
        if end - start == 1 and words[start] in {"jedan", "sto"}:
            return None
        if total > cls.max_value:
            return None
        return total, end

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        """Keep unsupported Bosnian mixed-number and half constructions whole."""
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False
        if (
            end + 1 < len(words)
            and words[end] == "i"
            and words[end + 1] in {"po", "pola"}
            and cls._tokens_share_sentence(text, matches, end, end + 1)
        ):
            return False
        if (
            end < len(words)
            and words[end] == "i"
            and end + 1 < len(words)
            and cls._tokens_share_sentence(text, matches, end, end + 1)
        ):
            remainder = cls._parse_number_words(words, end + 1)
            if (
                remainder is not None
                and remainder[1] < len(words)
                and words[remainder[1]] in {"polovina", "polovinu", "polovine"}
            ):
                return False
        return True
