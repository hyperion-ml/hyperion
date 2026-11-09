"""Occitan cardinal normalization in classical Languedocian orthography.

Scientific notation follows the Occitan pedagogical ``notacion scientifica``
standard form. Its spoken rendering is a deterministic scoring convention
composed from the attested mathematical terms ``còps`` (times) and
``poténcia`` (power); it is not presented as the sole natural oral reading.

References:
https://maleta.occitanica.eu/talhier.html
https://locongres.org/competencias/tecnologias-de-la-lenga/los-obradors/revoc?id=47&start=10&view=category
https://oc.wiktionary.org/wiki/separador_decimal
https://fr.wiktionary.org/wiki/mens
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


class OccitanDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Occitan cardinals and selected numeric expressions.

    Attributes:
        max_value: Largest supported cardinal value.
    """

    max_value = 999_999_999_999
    _units = (
        "zèro",
        "un",
        "dos",
        "tres",
        "quatre",
        "cinc",
        "sièis",
        "sèt",
        "uèch",
        "nòu",
    )
    _teens = {
        10: "dètz",
        11: "onze",
        12: "dotze",
        13: "tretze",
        14: "catòrze",
        15: "quinze",
        16: "setze",
        17: "dètz-e-sèt",
        18: "dètz-e-uèch",
        19: "dètz-e-nòu",
    }
    _tens = {
        20: "vint",
        30: "trenta",
        40: "quaranta",
        50: "cinquanta",
        60: "seissanta",
        70: "setanta",
        80: "ochanta",
        90: "nonanta",
    }

    def __call__(self, text: str) -> str:
        """Expand supported cardinal, decimal, signed, and percent numerals.

        Args:
            text: Occitan text containing supported numeric expressions.

        Returns:
            Text with supported numeric expressions spelled out.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = BaseNumberNormalizer._replace_euro_amounts(
            text,
            self._render_euro_amount,
            max_value=self.max_value,
            decimal_separator=",",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
        )
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            alternate_decimal_separator=".",
            decimal_word="virgula",
            negative_word="mens",
            percent_words=" per cent",
            grouping_separators=(" ", "\u00a0", "\u202f"),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=True,
        )
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _is_supported_expression(cls, token: str) -> bool:
        """Check whether an entire signed decimal or percentage is supported."""
        scientific = cls._scientific_components(token)
        if scientific is not None:
            sign, integer, fraction, _, _ = scientific
            coefficient_integer = int(integer)
            return (
                coefficient_integer > 0
                and coefficient_integer < 10
                and not (len(integer) > 1 and integer.startswith("0"))
            )
        if BaseNumberNormalizer._is_supported_euro_amount(
            token,
            max_value=cls.max_value,
            decimal_separator=",",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
        ):
            return True
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(",", "."),
            grouping_separators=(" ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=True,
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse comma-decimal or period-decimal scientific notation exactly."""
        for decimal_separator in (",", "."):
            parts = BaseNumberNormalizer._parse_scientific_components(
                token, decimal_separator=decimal_separator, max_value=cls.max_value
            )
            if parts is not None:
                return parts
        return None

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render a sourced Occitan scientific expression without evaluation."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent = parts
        coefficient_integer = int(integer)
        if (
            coefficient_integer == 0
            or coefficient_integer >= 10
            or (len(integer) > 1 and integer.startswith("0"))
        ):
            return match.group()
        words = self._spell(coefficient_integer)
        if fraction:
            words += " virgula " + " ".join(
                self._units[int(digit)] for digit in fraction
            )
        if sign in {"-", "−"}:
            words = f"mens {words}"
        elif sign == "+":
            words = f"mai {words}"
        exponent_words = self._spell(int(exponent))
        if exponent_sign in {"-", "−"}:
            exponent_words = f"mens {exponent_words}"
        elif exponent_sign == "+":
            exponent_words = f"mai {exponent_words}"
        return f"{words} còps dètz a la poténcia {exponent_words}"

    def _render_euro_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render an explicitly identified EUR amount in Languedocian Occitan."""
        words = f"{self._spell(value)} {'euro' if value == 1 else 'euros'}"
        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                centim = "centim" if cents == 1 else "centims"
                words += f" e {self._spell(cents)} {centim}"
        return f"mens {words}" if negative else words

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Retain unsupported expressions while admitting sourced forms."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text, supported_pattern=cls._is_supported_expression
        )

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_100(self, value: int) -> str:
        if value < 10:
            return self._units[value]
        if value < 20:
            return self._teens[value]
        tens, unit = divmod(value, 10)
        base = self._tens[tens * 10]
        if not unit:
            return base
        if tens == 2:
            return f"vint-e-{self._units[unit]}"
        return f"{base}-{self._units[unit]}"

    def _under_1000(self, value: int) -> str:
        if value < 100:
            return self._under_100(value)
        hundreds, remainder = divmod(value, 100)
        prefix = "cent" if hundreds == 1 else f"{self._units[hundreds]} cents"
        if not remainder:
            return prefix
        return f"{prefix} {self._under_100(remainder)}"

    def _spell(self, value: int) -> str:
        if value < 1000:
            return self._under_1000(value)

        parts = []
        for scale, singular, plural in (
            (1_000_000_000, "miliard", "miliards"),
            (1_000_000, "milion", "milions"),
        ):
            coefficient, value = divmod(value, scale)
            if coefficient:
                coefficient_words = (
                    "un" if coefficient == 1 else self._under_1000(coefficient)
                )
                scale_word = singular if coefficient == 1 else plural
                parts.append(f"{coefficient_words} {scale_word}")

        thousands, remainder = divmod(value, 1000)
        if thousands:
            parts.append(
                "mila" if thousands == 1 else f"{self._under_1000(thousands)} mila"
            )
        if remainder:
            parts.append(self._under_1000(remainder))
        return " ".join(parts)


class OccitanWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse explicit Classical Languedocian cardinal constructions.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest cardinal integer accepted by this parser. The
            forward parser accepts a single million or milliard scale group
            with an under-thousand coefficient; it does not combine scales.
    """

    digits_to_words_normalizer_class = OccitanDigitsToWordsNumberNormalizer
    _zero_words = frozenset(["zèro"])
    max_value = 999_000_000_000
    _WORD_PATTERN = regex.compile(r"[\p{L}\p{M}]+(?:-[\p{L}\p{M}]+)*")

    _under_100 = {
        "zèro": 0,
        "un": 1,
        "una": 1,
        "dos": 2,
        "doas": 2,
        "doás": 2,
        "tres": 3,
        "quatre": 4,
        "cinc": 5,
        "sièis": 6,
        "sèt": 7,
        "uèch": 8,
        "nòu": 9,
        "dètz": 10,
        "onze": 11,
        "dotze": 12,
        "tretze": 13,
        "catòrze": 14,
        "quinze": 15,
        "setze": 16,
        "dètz-e-sèt": 17,
        "dètz-e-uèch": 18,
        "dètz-e-nòu": 19,
        "vint": 20,
        "trenta": 30,
        "quaranta": 40,
        "cinquanta": 50,
        "seissanta": 60,
        "setanta": 70,
        "ochanta": 80,
        "nonanta": 90,
    }
    _unit_forms = {
        1: ("un", "una"),
        2: ("dos", "doas"),
        3: ("tres",),
        4: ("quatre",),
        5: ("cinc",),
        6: ("sièis",),
        7: ("sèt",),
        8: ("uèch",),
        9: ("nòu",),
    }
    _tens = {
        30: "trenta",
        40: "quaranta",
        50: "cinquanta",
        60: "seissanta",
        70: "setanta",
        80: "ochanta",
        90: "nonanta",
    }

    # These compositions follow the cited Languedocian examples and retain
    # explicit phrase boundaries. The generated entries come from this local
    # grammar, not from the reverse renderer.
    for _unit, _forms in _unit_forms.items():
        for _form in _forms:
            _under_100[f"vint-e-{_form}"] = 20 + _unit
    for _base, _tens_form in _tens.items():
        for _unit, _forms in _unit_forms.items():
            for _form in _forms:
                # The Toulouse Occitan grammar marks compounds below 100
                # with hyphens (e.g. ``trenta-dos`` and ``ochanta-tres``).
                _under_100[f"{_tens_form}-{_form}"] = _base + _unit
    # The Toulouse grammar also lists a vigesimal 80 and one explicit
    # compound from that system alongside the decimal ``ochanta`` forms.
    _under_100["quatre-vints"] = 80
    _under_100["quatre-vints-dos"] = 82

    _under_1000 = dict(_under_100)
    _under_1000["cent"] = 100
    for _hundreds in range(2, 10):
        _prefixes = _unit_forms[_hundreds]
        _hundred_form = "cents"
        for _prefix in _prefixes:
            _phrase = f"{_prefix} {_hundred_form}"
            _under_1000[_phrase] = _hundreds * 100
            for _remainder_phrase, _remainder_value in _under_100.items():
                if _remainder_value:
                    _under_1000[f"{_phrase} {_remainder_phrase}"] = (
                        _hundreds * 100 + _remainder_value
                    )
    for _remainder_phrase, _remainder_value in _under_100.items():
        if _remainder_value:
            _under_1000[f"cent {_remainder_phrase}"] = 100 + _remainder_value

    # Easy Occitan explicitly gives ``mila nòu cents nonanta uèch`` for
    # 1,998, using a spaced 98 after the hundred. Keep this attested form
    # without generalizing spaced tens compounds to other numbers.
    _under_1000["nòu cents nonanta uèch"] = 998

    _number_words = {word for phrase in _under_1000 for word in phrase.split()} | {
        "mila",
        "milion",
        "milions",
        "miliard",
        "miliards",
        "e",
    }
    _scale_words = frozenset(
        {"cent", "cents", "mila", "milion", "milions", "miliard", "miliards"}
    )

    @classmethod
    def _normalize_word(cls, word: str) -> str:
        """Match lowercase NFC Occitan lexical forms."""
        return unicodedata.normalize("NFC", word.lower())

    @classmethod
    def _parse_under_1000(cls, words: list[str], start: int, end: int) -> int | None:
        """Parse an exact under-thousand phrase from the local grammar."""
        return cls._under_1000.get(" ".join(words[start:end]))

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse one bounded cardinal, including thousand, million, or milliard."""
        phrase_end = start
        while phrase_end < len(words) and cls._is_number_word(words[phrase_end]):
            phrase_end += 1
        for end in range(phrase_end, start, -1):
            value = cls._parse_cardinal_phrase(words, start, end)
            if value is not None:
                # Do not consume a scale followed by an unsupported additive
                # construction. The same ``e`` between independent cardinals
                # remains a list boundary and each cardinal is parsed alone.
                if (
                    end < len(words)
                    and words[end] == "e"
                    and any(word in cls._scale_words for word in words[start:end])
                ):
                    continue
                return value, end
        return None

    @classmethod
    def _parse_cardinal_phrase(
        cls, words: list[str], start: int, stop: int
    ) -> int | None:
        """Parse an exact token span without consuming adjacent ordinary text."""
        phrase = " ".join(words[start:stop])
        direct = cls._under_1000.get(phrase)
        if direct is not None:
            if direct == 1 and phrase in {"un", "una"}:
                return None
            return direct

        scale_values = {
            "milion": 1_000_000,
            "milions": 1_000_000,
            "miliard": 1_000_000_000,
            "miliards": 1_000_000_000,
        }
        scale_positions = [i for i in range(start, stop) if words[i] in scale_values]
        if scale_positions:
            if len(scale_positions) != 1:
                return None
            scale = scale_positions[0]
            coefficient = cls._parse_under_1000(words, start, scale)
            # The Toulouse grammar explicitly contrasts singular one-million
            # with plural five-million and six-billion forms. Require the
            # scale noun's number to agree with the coefficient.
            if coefficient is None or scale + 1 != stop:
                return None
            noun_is_singular = words[scale] in {"milion", "miliard"}
            if noun_is_singular != (coefficient == 1):
                return None
            return coefficient * scale_values[words[scale]]

        thousand_positions = [i for i in range(start, stop) if words[i] == "mila"]
        if thousand_positions:
            if len(thousand_positions) != 1:
                return None
            scale = thousand_positions[0]
            coefficient = (
                1 if scale == start else cls._parse_under_1000(words, start, scale)
            )
            remainder = (
                0
                if scale + 1 == stop
                else cls._parse_under_1000(words, scale + 1, stop)
            )
            if (
                coefficient is None
                or coefficient <= 0
                or (scale > start and coefficient == 1)
                or remainder is None
                or remainder >= 1_000
            ):
                return None
            value = coefficient * 1_000 + remainder
            if value <= cls.max_value:
                return value
        return None

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        """Identify tokens used by the Occitan cardinal grammar."""
        return word in cls._number_words

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        """Do not start an expression at the connective used between numbers."""
        return word != "e" and super()._can_start_number(word)

    @classmethod
    def _is_number_boundary(cls, words: list[str], start: int, end: int) -> bool:
        """Treat ``e`` as a list boundary unless the prior phrase has a scale."""
        if end >= len(words) or words[end] != "e":
            return False
        return not any(word in cls._scale_words for word in words[start:end])
