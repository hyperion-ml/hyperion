"""Breton numeric normalization using modern vigesimal forms.

Scientific-notation terminology follows Brezhoneg21's ``notadur skiantel``
and math lexicon (``liesaat`` for multiplication and ``mac'h`` for a power).
The verbalization composes these attested terms as a deterministic scoring
convention, not as a claim that the complete phrase is a single established
spoken reading.

References:
https://www.brezhoneg21.com/resources/geriadur/skiantBG.pdf
https://www.brezhoneg21.com/geriadurBG.php?brezhoneg=niverenn
https://www.sksk.de/images/GRUNDWORTSCHATZ%20BRETONISCH.pdf
https://www.open.edu/openlearn/science-maths-technology/mathematics-statistics/mathematics-science-and-technology/content-section-2.2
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


class BretonDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Breton cardinals and selected numeric expressions.

    Attributes:
        max_value: Largest supported nonnegative cardinal value.
        max_currency_value: Largest supported integer EUR amount.
    """

    # Meurgorf documents numerals composing before ``miliard``; the renderer
    # applies that productive scale rule through the English baseline bound.
    max_value = 999_999_999_999
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    max_currency_value = 999_999_999_999
    _units = (
        "zero",
        "unan",
        "daou",
        "tri",
        "pevar",
        "pemp",
        "c'hwec'h",
        "seizh",
        "eizh",
        "nav",
    )
    _teens = {
        10: "dek",
        11: "unnek",
        12: "daouzek",
        13: "trizek",
        14: "pevarzek",
        15: "pemzek",
        16: "c'hwezek",
        17: "seitek",
        18: "triwec'h",
        19: "naontek",
    }
    _money_units = (
        "zero",
        "un",
        "daou",
        "tri",
        "pevar",
        "pemp",
        "c'hwec'h",
        "seizh",
        "eizh",
        "nav",
    )

    def __call__(self, text: str) -> str:
        """Expand supported cardinal numerals.

        Args:
            text: Breton text containing nonnegative cardinal integers.

        Returns:
        Text with supported values spelled in Breton.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._replace_euro_amounts(
            text,
            self._render_euro_amount,
            max_value=self.max_currency_value,
            decimal_separator=",",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            allow_positive_sign=True,
            positive_word="pozitivel",
        )
        text = self._replace_decimal_percent(text)
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Protect unsupported formats and allow supported Breton rich forms."""

        def supported(token: str) -> bool:
            scientific = cls._scientific_components(token)
            if scientific is not None:
                _, integer, _, _, _ = scientific
                coefficient = int(integer)
                return 1 <= coefficient < 10 and not (
                    len(integer) > 1 and integer.startswith("0")
                )
            if cls._is_supported_scientific_percent(token):
                return True
            currency_match = BaseNumberNormalizer._EURO_AMOUNT_PATTERN.fullmatch(token)
            if currency_match is not None:
                if currency_match.group("sign_before") and currency_match.group(
                    "sign_after"
                ):
                    return False
                amount = currency_match.group("prefix_amount") or currency_match.group(
                    "suffix_amount"
                )
                parsed_amount = BaseNumberNormalizer._parse_euro_amount(
                    amount,
                    max_value=cls.max_currency_value,
                    decimal_separator=",",
                    grouping_separators=(".", " ", "\u00a0", "\u202f"),
                )
                if parsed_amount is not None:
                    value, fraction = parsed_amount
                    if value < 1_000_000:
                        return True
                    return fraction is None and value % 1_000_000 == 0
            integer_match = regex.fullmatch(r"[+\-−]?(\p{Nd}+)", token)
            if integer_match is not None:
                digits = "".join(
                    str(unicodedata.decimal(char)) for char in integer_match.group(1)
                )
                value = int(digits)
                return digits == "0" or (
                    not digits.startswith("0") and value <= cls.max_value
                )
            return BaseNumberNormalizer._is_supported_decimal_percent_expression(
                token,
                max_value=cls.max_value,
                decimal_separators=(",",),
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
                ambiguous_three_digit_fraction=True,
                ambiguous_single_grouping_separator=True,
                allow_positive_sign=True,
            )

        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=supported,
            additional_pattern=BaseNumberNormalizer._EURO_AMOUNT_PATTERN,
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse comma-decimal Breton scientific notation without evaluation."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render scientific notation with a documented Breton scoring phrase."""
        return self._render_scientific_token(match.group())

    def _render_scientific_token(self, token: str) -> str:
        """Render one Breton scientific number without its percent marker."""
        parts = self._scientific_components(token)
        if parts is None:
            return token
        sign, integer, fraction, exponent_sign, exponent = parts
        coefficient = int(integer)
        if not 1 <= coefficient < 10 or (len(integer) > 1 and integer.startswith("0")):
            return token

        mantissa = self._spell(coefficient)
        if fraction:
            mantissa += " virgulenn " + " ".join(
                self._spell(int(digit)) for digit in fraction
            )
        if sign in {"-", "−"}:
            mantissa += " negativel"
        elif sign == "+":
            mantissa += " pozitivel"

        exponent_words = self._spell(int(exponent))
        if exponent_sign in {"-", "−"}:
            exponent_words += " negativel"
        elif exponent_sign == "+":
            exponent_words += " pozitivel"
        # Brezhoneg21 defines ``notadur skiantel``; its math glossary gives
        # ``liesaat`` for the multiplication operator and ``mac'h`` for a
        # power. This is an explicit scoring readout composed from those
        # terms, not a claim of a unique spoken Breton formula.
        return f"{mantissa} liesaat dek d'ar mac'h {exponent_words}"

    def _replace_scientific_percentages(self, text: str) -> str:
        """Append Breton ``dre gant`` to supported scientific readings."""
        return BaseNumberNormalizer._replace_scientific_percent_expressions(
            text,
            self._is_supported_scientific_percent,
            self._render_scientific_token,
            " dre gant",
        )

    @classmethod
    def _is_supported_scientific_percent(cls, token: str) -> bool:
        """Validate Breton scientific percentages with a normalized mantissa."""
        match = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
        if match is None:
            return False
        parts = cls._scientific_components(match.group("number"))
        if parts is None:
            return False
        _, integer, _, _, exponent = parts
        coefficient = int(integer)
        return (
            1 <= coefficient < 10
            and not (len(integer) > 1 and integer.startswith("0"))
            and not (len(exponent) > 1 and exponent.startswith("0"))
        )

    def _replace_decimal_percent(self, text: str) -> str:
        """Read comma decimals, negative values, and percentages in Breton."""
        pattern = BaseNumberNormalizer._decimal_percent_expression_pattern(
            (",",),
            (".", " ", "\u00a0", "\u202f"),
            allow_positive_sign=True,
        )

        def verbalize(match: regex.Match[str]) -> str:
            original = match.group()
            if not BaseNumberNormalizer._is_supported_decimal_percent_expression(
                original,
                max_value=self.max_value,
                decimal_separators=(",",),
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
                ambiguous_three_digit_fraction=True,
                ambiguous_single_grouping_separator=True,
                allow_positive_sign=True,
            ):
                return original
            integer = match.group("integer")
            for separator in (".", " ", "\u00a0", "\u202f"):
                integer = integer.replace(separator, "")
            digits = "".join(str(unicodedata.decimal(char)) for char in integer)
            value = int(digits)
            words = self._spell(value)
            fraction = match.group("fraction")
            if fraction is not None:
                fraction_words = " ".join(
                    self._spell(unicodedata.decimal(char)) for char in fraction
                )
                words += " virgulenn " + fraction_words
            if match.group("sign") in {"-", "−"}:
                words += " negativel"
            elif match.group("sign") == "+":
                words += " pozitivel"
            if match.group("percent"):
                words += " dre gant"
            return words

        return pattern.sub(verbalize, text)

    def _money_under_hundred(self, value: int, unit: str) -> str:
        """Spell a monetary count with the unit in the attested Breton position."""
        if value < 10:
            return f"{self._money_units[value]} {unit}"
        if value < 20:
            return f"{self._teens[value]} {unit}"
        if value == 20:
            return f"ugent {unit}"
        if value == 30:
            return f"tregont {unit}"
        if value == 40:
            return f"daou-ugent {unit}"
        if value == 50:
            return f"hanter-kant {unit}"
        if value == 60:
            return f"tri-ugent {unit}"
        if value == 70:
            return f"dek {unit} ha tri-ugent"
        if value == 80:
            return f"pevar-ugent {unit}"
        if value == 90:
            return f"dek {unit} ha pevar-ugent"

        _, remainder = divmod(value, 10)
        if value < 30:
            return f"{self._money_unit(remainder)} {unit} warn-ugent"
        if value < 40:
            return f"{self._money_unit(remainder)} {unit} ha tregont"
        if value < 50:
            return f"{self._money_unit(remainder)} {unit} ha daou-ugent"
        if value < 60:
            return f"{self._money_unit(remainder)} {unit} hag hanter-kant"
        if value < 70:
            return f"{self._money_unit(remainder)} {unit} ha tri-ugent"
        if value < 80:
            return f"{self._teens[value - 60]} {unit} ha tri-ugent"
        if value < 90:
            return f"{self._money_unit(remainder)} {unit} ha pevar-ugent"
        return f"{self._teens[value - 80]} {unit} ha pevar-ugent"

    @staticmethod
    def _money_unit(value: int) -> str:
        """Return the attested monetary form for a one-digit coefficient."""
        return BretonDigitsToWordsNumberNormalizer._money_units[value]

    def _money_under_thousand(self, value: int, unit: str) -> str:
        if value < 100:
            return self._money_under_hundred(value, unit)
        hundreds, remainder = divmod(value, 100)
        prefix = (
            self._under_1000(value)
            if not remainder
            else self._under_1000(hundreds * 100)
        )
        if not remainder:
            return f"{prefix} {unit}"
        return f"{prefix} {self._money_under_hundred(remainder, unit)}"

    def _spell_money(self, value: int, unit: str) -> str:
        if value == 1_000_000:
            return f"milion a euroioù" if unit == "euro" else f"milion {unit}"
        if value < 1000:
            return self._money_under_thousand(value, unit)
        thousands, remainder = divmod(value, 1000)
        prefix = self._spell(thousands * 1000)
        if not remainder:
            return f"{prefix} {unit}"
        return f"{prefix} {self._money_under_thousand(remainder, unit)}"

    def _render_euro_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render explicitly marked EUR using Breton monetary word order."""
        if value > self.max_currency_value:
            return f"{value} EUR"
        if value > 1_000_000:
            if fraction is not None or value % 1_000_000:
                return f"{value} EUR"
            words = f"{self._spell(value)} a euroioù"
        else:
            words = self._spell_money(value, "euro")
        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                cents_words = self._spell_money(cents, "sent")
                words = cents_words if value == 0 else f"{words}, {cents_words}"
        if negative:
            words += " negativel"
        return words

    def _replace(self, match: re.Match[str]) -> str:
        token = match.group()
        if len(token) > 1 and unicodedata.decimal(token[0]) == 0:
            return token
        value = int(token)
        if value > self.max_value:
            return token
        return self._spell(value)

    def _under_100(self, value: int) -> str:
        if value < 10:
            return self._units[value]
        if value < 20:
            return self._teens[value]
        if value == 20:
            return "ugent"
        if value == 30:
            return "tregont"
        if value == 40:
            return "daou-ugent"
        if value == 50:
            return "hanter-kant"
        if value == 60:
            return "tri-ugent"
        if value == 70:
            return "dek ha tri-ugent"
        if value == 80:
            return "pevar-ugent"
        if value == 90:
            return "dek ha pevar-ugent"

        if value < 30:
            unit = value - 20
            return f"{self._units[unit]} warn-ugent"
        if value < 40:
            unit = value - 30
            return f"{self._units[unit]} ha tregont"
        if value < 50:
            unit = value - 40
            return f"{self._units[unit]} ha daou-ugent"
        if value < 60:
            unit = value - 50
            return f"{self._units[unit]} hag hanter-kant"
        if value < 70:
            unit = value - 60
            return f"{self._units[unit]} ha tri-ugent"
        if value < 80:
            return f"{self._teens[value - 60]} ha tri-ugent"
        if value < 90:
            unit = value - 80
            return f"{self._units[unit]} ha pevar-ugent"
        return f"{self._teens[value - 80]} ha pevar-ugent"

    def _under_1000(self, value: int) -> str:
        if value < 100:
            return self._under_100(value)
        hundreds, remainder = divmod(value, 100)
        if hundreds == 1:
            prefix = "kant"
        else:
            mutation = "c'hant" if hundreds in {2, 3, 4} else "kant"
            prefix = f"{self._units[hundreds]} {mutation}"
        return prefix if not remainder else f"{prefix} {self._under_100(remainder)}"

    def _spell(self, value: int) -> str:
        if value >= 1_000_000_000:
            miliards, remainder = divmod(value, 1_000_000_000)
            if miliards == 1:
                prefix = "ur miliard"
            elif miliards == 2:
                prefix = "daou viliard"
            else:
                prefix = f"{self._under_1000(miliards)} miliard"
            return prefix if not remainder else f"{prefix} {self._spell(remainder)}"
        if value >= 1_000_000:
            millions, remainder = divmod(value, 1_000_000)
            if millions == 1:
                prefix = "milion"
            elif millions == 2:
                prefix = "daou vilion"
            else:
                prefix = f"{self._under_1000(millions)} milion"
            return prefix if not remainder else f"{prefix} {self._spell(remainder)}"
        if value == 2_000:
            # NHU Bretagne explicitly gives the mutated form ``daou vil``.
            return "daou vil"
        if value < 1000:
            return self._under_1000(value)
        thousands, remainder = divmod(value, 1000)
        prefix = "mil" if thousands == 1 else f"{self._under_1000(thousands)} mil"
        return prefix if not remainder else f"{prefix} {self._under_1000(remainder)}"


class BretonWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse sourced Breton cardinal phrases through one thousand plus examples.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest cardinal supported by the independent parser.
    """

    digits_to_words_normalizer_class = BretonDigitsToWordsNumberNormalizer
    max_value = 2_000
    _WORD_PATTERN = regex.compile(r"[\p{L}\p{M}]+(?:[-‐‑'’][\p{L}\p{M}]+)*")

    _units = {
        1: ("unan",),
        2: ("daou", "div"),
        3: ("tri", "teir"),
        4: ("pevar", "peder"),
        5: ("pemp",),
        6: ("c'hwec'h", "c’hwec’h"),
        7: ("seizh",),
        8: ("eizh",),
        9: ("nav",),
    }
    _teens = {
        10: ("dek",),
        11: ("unnek",),
        12: ("daouzek",),
        13: ("trizek",),
        14: ("pevarzek",),
        15: ("pemzek",),
        16: ("c'hwezek", "c’hwezek"),
        17: ("seitek", "seitek"),
        18: ("triwec'h", "triwec’h"),
        19: ("naontek",),
    }
    _tens = {
        20: ("ugent",),
        30: ("tregont",),
        40: ("daou-ugent",),
        50: ("hanter-kant",),
        60: ("tri-ugent",),
        80: ("pevar-ugent",),
    }
    _phrase_to_value: dict[str, int] = {"zero": 0, "mann": 0}

    for _value, _forms in _units.items():
        for _form in _forms:
            _phrase_to_value[_form] = _value
    for _value, _forms in _teens.items():
        for _form in _forms:
            _phrase_to_value[_form] = _value
    for _value, _forms in _tens.items():
        for _form in _forms:
            _phrase_to_value[_form] = _value
    for _value, _prefixes in (
        (70, ("dek ha tri-ugent",)),
        (90, ("dek ha pevar-ugent",)),
    ):
        for _form in _prefixes:
            _phrase_to_value[_form] = _value

    # Generate only the attested modern cardinal constructions: units over
    # twenty use ``warn-ugent``; the other vigesimal/decimal bases take ``ha``
    # (or ``hag`` before ``hanter-kant``).
    for _base, _suffixes in (
        (20, ("warn-ugent",)),
        (30, ("ha tregont",)),
        (40, ("ha daou-ugent",)),
        (50, ("hag hanter-kant", "ha hanter-kant")),
        (60, ("ha tri-ugent",)),
        (80, ("ha pevar-ugent",)),
    ):
        for _unit, _forms in _units.items():
            for _form in _forms:
                for _suffix in _suffixes:
                    _phrase_to_value[f"{_form} {_suffix}"] = _base + _unit
    for _unit, _forms in _teens.items():
        for _form in _forms:
            _phrase_to_value[f"{_form} ha tri-ugent"] = 60 + _unit
            _phrase_to_value[f"{_form} ha pevar-ugent"] = 80 + _unit

    _under_100_values = dict(_phrase_to_value)
    for _hundred, _prefix_forms in (
        (2, ("daou c'hant", "div c'hant", "daou kant", "div kant")),
        (3, ("tri c'hant", "teir c'hant", "tri kant", "teir kant")),
        (4, ("pevar c'hant", "peder c'hant", "pevar kant", "peder kant")),
        (5, ("pemp kant", "pemp c'hant")),
        (6, ("c'hwec'h kant", "c’hwec’h kant")),
        (7, ("seizh kant",)),
        (8, ("eizh kant",)),
        (9, ("nav kant", "nav c'hant", "nav c’hant")),
    ):
        for _prefix in _prefix_forms:
            _phrase_to_value[_prefix] = _hundred * 100
            for _remainder_phrase, _remainder_value in _under_100_values.items():
                if not _remainder_value:
                    continue
                _phrase_to_value[f"{_prefix} {_remainder_phrase}"] = (
                    _hundred * 100 + _remainder_value
                )
    _phrase_to_value["kant"] = 100
    for _remainder_phrase, _remainder_value in _under_100_values.items():
        if _remainder_value:
            _phrase_to_value[f"kant {_remainder_phrase}"] = 100 + _remainder_value
    _phrase_to_value["mil"] = 1_000
    # Lexilogos lists these exact cardinal constructions: 99 as an idiomatic
    # subtraction from 100, and 150 as 100 plus half a hundred. Accept the
    # attested phrases without generalizing those patterns arithmetically.
    _phrase_to_value.update(
        {
            "kant nemet unan": 99,
            "kant hanter": 150,
        }
    )
    # NHU Bretagne gives these exact thousand constructions. Keep the
    # independently sourced examples explicit rather than inferring every
    # coefficient/remainder combination from the reverse renderer.
    _phrase_to_value.update(
        {
            "mil daou c'hant": 1_200,
            "mil pemp kant": 1_500,
            "daou vil": 2_000,
        }
    )

    _number_words = {word for phrase in _phrase_to_value for word in phrase.split()}
    _number_words.update({"nemet", "hanter"})
    # Internal hyphens are retained by tokenization; normalize apostrophe
    # variants without stripping any Breton orthographic information.
    _number_words.update({"c’hwec’h", "c’hwezek", "triwec’h"})

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Recognize one complete phrase from the bounded grammar."""
        phrase_end = start
        while phrase_end < len(words) and cls._is_number_word(words[phrase_end]):
            phrase_end += 1
        for end in range(phrase_end, start, -1):
            value = cls._phrase_to_value.get(" ".join(words[start:end]))
            if value is not None:
                # Unan is commonly the indefinite article; only recognize it
                # inside an unambiguous numeral phrase, not by itself.
                if end == start + 1 and value == 1:
                    return None
                return value, end
        return None

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        """Preserve ``mann`` outside a clear comma-separated number list.

        ``mann`` is attested as cardinal zero, but also means ``nothing``.
        A list separator with another recognized numeral gives enough context
        to identify the numeric reading without rewriting ordinary prose.
        """
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False
        if words[start:end] != ["mann"]:
            return True

        def word_at(index: int) -> str:
            if index < 0 or index >= len(matches):
                return ""
            return cls._normalize_word(matches[index].group())

        def gap_at(left: int, right: int) -> str:
            gap = text[matches[left].end() : matches[right].start()]
            return "" if cls._contains_sentence_boundary(gap) else gap

        next_word = word_at(start + 1)
        if (
            next_word
            and cls._is_number_word(next_word)
            and "," in gap_at(start, start + 1)
        ):
            return True

        previous_word = word_at(start - 1)
        following_gap = (
            text[matches[start].end() : matches[start + 1].start()]
            if start + 1 < len(matches)
            else ""
        )
        is_final_list_item = start + 1 == len(
            matches
        ) or cls._contains_sentence_boundary(following_gap)
        return (
            previous_word != ""
            and cls._is_number_word(previous_word)
            and "," in gap_at(start - 1, start)
            and is_final_list_item
        )

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        """Return whether a token can participate in a supported phrase."""
        return word in cls._number_words

    @classmethod
    def _normalize_word(cls, word: str) -> str:
        """Normalize Breton apostrophe variants for lexical matching."""
        return word.lower().replace("’", "'").replace("‘", "'")
