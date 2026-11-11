"""Galician cardinal integers with masculine canonical forms.

References:
https://gl.wikisource.org/wiki/Normativa_oficial_do_galego_-_Numerais
https://www.edu.xunta.gal/centros/eoipontevedra/system/files/Resumo_Gram%C3%A1tica_do_Galego.pdf
https://www.lingua.gal/c/document_library/get_file?file_path=/portal-lingua/celga/celga-1/material-alumno/Manual_Aula_de_Galego_1_libro_completo_red.pdf

Supports ungrouped cardinal integers through 999,999,999,999, comma and
unambiguous point decimals, negative values, percentages, scientific notation,
and explicitly identified EUR amounts with up to two fractional digits.
"""

import re

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)


class GalicianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Galician cardinal integer tokens.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _units_m = (
        "cero",
        "un",
        "dous",
        "tres",
        "catro",
        "cinco",
        "seis",
        "sete",
        "oito",
        "nove",
    )
    _units_f = (
        "cero",
        "unha",
        "dúas",
        "tres",
        "catro",
        "cinco",
        "seis",
        "sete",
        "oito",
        "nove",
    )
    _teens = (
        "dez",
        "once",
        "doce",
        "trece",
        "catorce",
        "quince",
        "dezaseis",
        "dezasete",
        "dezaoito",
        "dezanove",
    )
    _tens = {
        2: "vinte",
        3: "trinta",
        4: "corenta",
        5: "cincuenta",
        6: "sesenta",
        7: "setenta",
        8: "oitenta",
        9: "noventa",
    }
    _hundreds_m = (
        "",
        "cen",
        "douscentos",
        "trescentos",
        "catrocentos",
        "cincocentos",
        "seiscentos",
        "setecentos",
        "oitocentos",
        "novecentos",
    )
    _hundreds_f = (
        "",
        "cen",
        "douscentas",
        "trescentas",
        "catrocentas",
        "cincocentas",
        "seiscentas",
        "setecentas",
        "oitocentas",
        "novecentas",
    )

    def __call__(self, text: str) -> str:
        """Convert supported Galician numeric expressions in text.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with supported numbers spelled in masculine canonical Galician.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = self._replace_euro_amounts(
            text,
            self._render_euro_amount,
            max_value=self.max_value,
            decimal_separator=",",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
        )
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            alternate_decimal_separator=".",
            decimal_word="coma",
            negative_word="menos",
            percent_words=" por cento",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=True,
            ambiguous_single_grouping_separator=True,
        )
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    def _render_euro_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render an explicitly identified euro amount in Galician."""
        words = f"{self._spell(value)} euro{'' if value == 1 else 's'}"
        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                cents_words = (
                    "un céntimo" if cents == 1 else f"{self._spell(cents)} céntimos"
                )
                words = f"{words} e {cents_words}" if value else cents_words
        return f"menos {words}" if negative else words

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Allow supported EUR, decimal, sign, and percentage forms."""

        def is_supported(token: str) -> bool:
            if BaseNumberNormalizer._is_supported_euro_amount(
                token,
                max_value=cls.max_value,
                decimal_separator=",",
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
            ):
                return True
            components = cls._scientific_components(token)
            if components is not None:
                sign, integer, fraction, _, exponent = components
                return (
                    sign != "+"
                    and not (len(integer) > 1 and integer.startswith("0"))
                    and len(fraction) <= 18
                    and not (len(exponent) > 1 and exponent.startswith("0"))
                )
            if cls._is_supported_scientific_percent(token):
                return True
            if not BaseNumberNormalizer._is_supported_decimal_percent_expression(
                token,
                max_value=cls.max_value,
                decimal_separators=(",", "."),
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
                ambiguous_three_digit_fraction=True,
                ambiguous_single_grouping_separator=True,
            ):
                return False
            match = BaseNumberNormalizer._decimal_percent_expression_pattern(
                (",", "."), (".", " ", "\u00a0", "\u202f")
            ).fullmatch(token)
            return (
                match is not None
                and len(match.group("fraction") or "") <= 18
                and not token.startswith("+")
            )

        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=is_supported,
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse supported comma- or point-decimal scientific notation."""
        for separator in (",", "."):
            components = BaseNumberNormalizer._parse_scientific_components(
                token,
                decimal_separator=separator,
                max_value=cls.max_value,
            )
            if components is not None:
                return components
        return None

    def _replace_scientific(self, match):
        """Verbalize a scientific expression without evaluating its exponent."""
        return self._render_scientific_token(match.group())

    def _render_scientific_token(self, token: str) -> str:
        """Render one Galician scientific number without its percent marker."""
        components = self._scientific_components(token)
        if components is None:
            return token
        sign, integer, fraction, exponent_sign, exponent = components
        if (len(integer) > 1 and integer.startswith("0")) or (
            len(exponent) > 1 and exponent.startswith("0")
        ):
            return token

        mantissa = integer + ("," + fraction if fraction else "")
        if sign:
            mantissa = sign + mantissa
        mantissa_words = BaseNumberNormalizer._replace_decimal_percent_expressions(
            mantissa,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            alternate_decimal_separator=".",
            decimal_word="coma",
            negative_word="menos",
            percent_words="",
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        exponent_words = self._spell(int(exponent))
        if exponent_sign in {"-", "−"}:
            exponent_words = "menos " + exponent_words
        return f"{mantissa_words} multiplicado por dez elevado a {exponent_words}"

    def _replace_scientific_percentages(self, text: str) -> str:
        """Append Galician ``por cento`` to supported scientific readings."""
        return BaseNumberNormalizer._replace_scientific_percent_expressions(
            text,
            self._is_supported_scientific_percent,
            self._render_scientific_token,
            " por cento",
        )

    @classmethod
    def _is_supported_scientific_percent(cls, token: str) -> bool:
        """Validate supported Galician scientific percentages atomically."""
        match = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
        if match is None:
            return False
        components = cls._scientific_components(match.group("number"))
        if components is None:
            return False
        sign, integer, fraction, _, exponent = components
        return (
            sign != "+"
            and not (len(integer) > 1 and integer.startswith("0"))
            and len(fraction) <= 18
            and not (len(exponent) > 1 and exponent.startswith("0"))
        )

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int, feminine: bool = False) -> str:
        units = self._units_f if feminine else self._units_m
        if value < 10:
            return units[value]
        if value < 20:
            return self._teens[value - 10]
        tens, remainder = divmod(value, 10)
        if not remainder:
            return self._tens[tens]
        return f"{self._tens[tens]} e {units[remainder]}"

    def _under_thousand(self, value: int, feminine: bool = False) -> str:
        if value < 100:
            return self._under_hundred(value, feminine)
        hundreds, remainder = divmod(value, 100)
        if not remainder:
            return (self._hundreds_f if feminine else self._hundreds_m)[hundreds]
        if hundreds == 1:
            prefix = "cento"
        else:
            prefix = (self._hundreds_f if feminine else self._hundreds_m)[hundreds]
        return prefix + " " + self._under_hundred(remainder, feminine)

    def spell_under_thousand(self, value: int, feminine: bool = False) -> str:
        """Return a sourced under-thousand cardinal in the requested gender."""
        if not 0 <= value < 1000:
            raise ValueError("value must be between 0 and 999")
        return self._under_thousand(value, feminine)

    def _spell(self, value: int) -> str:
        if value < 1000:
            return self._under_thousand(value)
        if value < 1_000_000:
            thousands, remainder = divmod(value, 1000)
            prefix = (
                "mil" if thousands == 1 else self._under_thousand(thousands) + " mil"
            )
            return (
                prefix
                if not remainder
                else prefix + " " + self._under_thousand(remainder)
            )
        if value < 1_000_000_000:
            millions, remainder = divmod(value, 1_000_000)
            prefix = (
                "un millón"
                if millions == 1
                else self._under_thousand(millions) + " millóns"
            )
            return prefix if not remainder else prefix + " " + self._spell(remainder)
        billions, remainder = divmod(value, 1_000_000_000)
        prefix = (
            "mil millóns"
            if billions == 1
            else self._under_thousand(billions) + " mil millóns"
        )
        return prefix if not remainder else prefix + " " + self._spell(remainder)


class GalicianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert Galician cardinal phrases to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
    """

    digits_to_words_normalizer_class = GalicianDigitsToWordsNumberNormalizer
    _zero_words = frozenset(["cero"])
    max_value = GalicianDigitsToWordsNumberNormalizer.max_value

    _units = {
        "cero": 0,
        "un": 1,
        "unha": 1,
        "dous": 2,
        "dúas": 2,
        "tres": 3,
        "catro": 4,
        "cinco": 5,
        "seis": 6,
        "sete": 7,
        "oito": 8,
        "nove": 9,
    }
    _under_twenty = {
        **_units,
        "dez": 10,
        "once": 11,
        "doce": 12,
        "trece": 13,
        "catorce": 14,
        "quince": 15,
        "dezaseis": 16,
        "dezasete": 17,
        "dezaoito": 18,
        "dezanove": 19,
    }
    _tens = {
        "vinte": 20,
        "trinta": 30,
        "corenta": 40,
        "cincuenta": 50,
        "sesenta": 60,
        "setenta": 70,
        "oitenta": 80,
        "noventa": 90,
    }
    _hundreds = {
        "cen": 100,
        "douscentos": 200,
        "douscentas": 200,
        # RAG Normas ortográficas, §16.1, lists the feminine as ``duascentas``.
        "duascentas": 200,
        "trescentos": 300,
        "trescentas": 300,
        "catrocentos": 400,
        "catrocentas": 400,
        "cincocentos": 500,
        "cincocentas": 500,
        "quiñentos": 500,
        "quiñentas": 500,
        "seiscentos": 600,
        "seiscentas": 600,
        "setecentos": 700,
        "setecentas": 700,
        "oitocentos": 800,
        "oitocentas": 800,
        "novecentos": 900,
        "novecentas": 900,
    }
    _hundred_prefixes = {"cento": 100}
    _scales = {"mil": 1_000, "millón": 1_000_000, "millóns": 1_000_000}
    # Numerals agree with the noun they quantify. ``mil`` admits feminine
    # coefficients when the counted noun is feminine (``dúas mil nenas``),
    # while ``millón`` is masculine and therefore requires masculine forms.
    _feminine_cardinal_words = frozenset(
        {
            "unha",
            "dúas",
            "douscentas",
            "duascentas",
            "trescentas",
            "catrocentas",
            "cincocentas",
            "quiñentas",
            "seiscentas",
            "setecentas",
            "oitocentas",
            "novecentas",
        }
    )
    _number_words = (
        set(_under_twenty)
        | set(_tens)
        | set(_hundreds)
        | set(_hundred_prefixes)
        | set(_scales)
        | {"e"}
    )
    _unsupported_context = {
        "coma",
        "punto",
        "menos",
        "negativo",
        "por",
        "euro",
        "euros",
        "dólar",
        "dólares",
        "libra",
        "libras",
        "data",
        "día",
        "mes",
        "ano",
        "hora",
        "horas",
        "minuto",
        "minutos",
        "segundo",
        "segundos",
    }
    _unsupported_number_prefix_words = frozenset({"un", "unha"})

    @classmethod
    def _parse_under_hundred(cls, words: list[str]) -> int | None:
        if len(words) == 1:
            if words[0] in cls._under_twenty:
                return cls._under_twenty[words[0]]
            return cls._tens.get(words[0])
        if len(words) == 3 and words[1] == "e":
            ten, unit = cls._tens.get(words[0]), cls._units.get(words[2])
            if ten is not None and unit is not None and unit > 0:
                return ten + unit
        return None

    @classmethod
    def _parse_under_thousand(cls, words: list[str]) -> int | None:
        if not words:
            return None
        if words[0] in cls._hundreds or words[0] in cls._hundred_prefixes:
            hundreds = cls._hundreds.get(words[0], cls._hundred_prefixes.get(words[0]))
            if len(words) == 1:
                return cls._hundreds.get(words[0])
            remainder = cls._parse_under_hundred(words[1:])
            return (
                hundreds + remainder
                if remainder is not None and remainder > 0
                else None
            )
        return cls._parse_under_hundred(words)

    @classmethod
    def _parse_grouped(cls, words: list[str]) -> int | None:
        """Parse descending Galician mil/millón/mil millóns groups."""
        if not words:
            return 0

        # Parse the million scale before ``mil`` because ``mil millóns`` is
        # the ordinary long-scale expression for one billion, and a phrase
        # such as ``mil dous millóns`` means 1,002 million.
        for index, word in enumerate(words):
            if word not in {"millón", "millóns"}:
                continue
            coefficient_words = words[:index]
            if any(
                token in cls._feminine_cardinal_words for token in coefficient_words
            ):
                return None
            coefficient = cls._parse_grouped(coefficient_words) if index else None
            remainder = cls._parse_grouped(words[index + 1 :])
            if (
                coefficient is None
                or not 1 <= coefficient < 1_000_000
                or remainder is None
            ):
                return None
            if (word == "millón" and coefficient != 1) or (
                word == "millóns" and coefficient == 1
            ):
                return None
            # A coefficient containing ``mil`` makes this a higher long-scale
            # group (e.g. ``mil millóns`` = one billion), so its remainder may
            # include a lower ``millóns`` group. Plain million expressions
            # still require a remainder below one million.
            remainder_limit = 1_000_000_000 if coefficient >= 1_000 else 1_000_000
            if remainder >= remainder_limit:
                return None
            return coefficient * 1_000_000 + remainder

        for index, word in enumerate(words):
            scale = cls._scales.get(word)
            if scale is None:
                continue
            coefficient_words = words[:index]
            coefficient = (
                1 if index == 0 else cls._parse_under_thousand(coefficient_words)
            )
            remainder = cls._parse_grouped(words[index + 1 :])
            if coefficient is None or not 1 <= coefficient <= 999 or remainder is None:
                return None
            if word == "mil" and coefficient_words in (["un"], ["unha"]):
                # The Xunta grammar gives ``mil``/``un milleiro`` for 1,000;
                # unlike ``dous/dúas mil``, ``un mil`` is not its listed form.
                return None
            if remainder >= scale:
                return None
            return coefficient * scale + remainder

        return cls._parse_under_thousand(words)

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        end = start
        while end < len(words) and words[end] in cls._number_words:
            end += 1
        if end == start:
            return None
        value = cls._parse_grouped(words[start:end])
        return None if value is None else (value, end)

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        # ``un/unha`` are common indefinite articles. They are accepted as
        # numeric one only when a following number word supplies context.
        return word in cls._number_words and word not in {"un", "unha"}

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        # Preserve an isolated ambiguous article, while still accepting it in
        # compound cardinals such as ``vinte e un`` and ``un millón``.
        if end == start + 1 and cls._normalize_word(matches[start].group()) in {
            "un",
            "unha",
        }:
            return False
        previous = cls._previous_word_in_sentence(text, matches, start)
        following = cls._following_word_in_sentence(text, matches, end)
        if (
            previous in cls._unsupported_context
            or following in cls._unsupported_context
        ):
            return False
        if (
            following == "por"
            and end + 1 < len(matches)
            and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
        ):
            if cls._normalize_word(matches[end + 1].group()) == "cento":
                return False
        return True
