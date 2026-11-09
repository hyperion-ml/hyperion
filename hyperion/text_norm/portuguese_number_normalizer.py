"""Portuguese cardinal integers with Brazilian and European scale variants.

The vocabulary and locale split follow the established ``num2words`` Portuguese
implementations and test vectors:
https://github.com/savoirfairelinux/num2words/blob/master/num2words/lang_PT.py
https://github.com/savoirfairelinux/num2words/blob/master/num2words/lang_PT_BR.py
https://github.com/savoirfairelinux/num2words/tree/master/tests

The accepted locale identifiers use Portuguese ``por`` and ISO 3166 regions
``BRA`` and ``PRT``. Only nonnegative cardinal integers through 999,999,999,999
are supported. The digits-to-words renderer also supports negative cardinals,
comma decimals, and percentages in both variants. Decimal digits are read
as cardinals when nonzero and digitwise when they contain zeros, preserving
written precision. Explicit EUR amounts are rendered with ``cêntimo(s)`` in
European Portuguese and the qualified ``centavo(s) de euro`` in Brazilian
Portuguese. Explicit Brazilian real amounts use ``real/reais`` and
``centavo(s)`` in either selected Portuguese variety; other currencies remain
unchanged. Explicit EUR amounts also support exact ``milhão(s)`` and, in
European Portuguese, ``mil milhões`` scale expressions.
Decimal punctuation and number grouping follow the Portugal Government style
guide; Brazilian Portuguese uses the same comma-decimal convention.
Scientific notation is rendered as ``<mantissa> vezes dez elevado a <exponent>``;
percentages append ``por cento`` without evaluating the exponent.
https://literature.hpcalc.org/official/hp10biiplus-ug-pt.pdf
https://ienci.if.ufrgs.br/index.php/ienci/article/download/1027/pdf/2756
https://justica.gov.pt/sdj/Normas-dos-servicos-digitais/Criacao-de-Conteudos/Livro-de-Estilo/Escrever-II-a-coerencia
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


def _parse_portuguese_dialect(dialect: str | None) -> str:
    """Map Portuguese locale aliases to the canonical reverse-number variant."""
    if dialect is None:
        return "pt"
    value = dialect.strip().lower().replace("_", "-")
    if value in {"pt", "por", "pt-pt", "por-prt", "portugal", "prt"}:
        return "pt"
    if value in {"pt-br", "por-bra", "brazil", "brasil", "bra", "br"}:
        return "br"
    raise ValueError(f"unsupported Portuguese dialect: {dialect!r}")


class PortugueseDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Portuguese cardinal integers.

    Attributes:
        dialect: ``"pt"`` for European or ``"br"`` for Brazilian Portuguese.
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _SCIENTIFIC_NUMBER = (
        r"(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*\s*[+\-−]?\p{Nd}+))"
    )
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _ORDINAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.])(?P<value>\p{Nd}{1,2})\.(?P<gender>[ºª])"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _units = (
        "zero",
        "um",
        "dois",
        "três",
        "quatro",
        "cinco",
        "seis",
        "sete",
        "oito",
        "nove",
    )
    _teens = (
        "dez",
        "onze",
        "doze",
        "treze",
        "catorze",
        "quinze",
        "dezesseis",
        "dezessete",
        "dezoito",
        "dezenove",
    )
    _tens = (
        "",
        "",
        "vinte",
        "trinta",
        "quarenta",
        "cinquenta",
        "sessenta",
        "setenta",
        "oitenta",
        "noventa",
    )
    _hundreds = (
        "",
        "cento",
        "duzentos",
        "trezentos",
        "quatrocentos",
        "quinhentos",
        "seiscentos",
        "setecentos",
        "oitocentos",
        "novecentos",
    )
    _BRL_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign_before>[+\-−]?)(?:"
        r"(?P<prefix>BRL|R\$)\s*(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)"
        r"(?:,\d{1,2})?)|"
        r"(?P<suffix_amount>(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)"
        r"(?:,\d{1,2})?)\s*(?P<suffix>BRL))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _BRL_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign_before>[+\-−]?)(?:"
        r"(?P<prefix>BRL|R\$)\s*(?P<sign_after>[+\-−]?)\s*"
        r"\d+(?:[.,:/−-]\d+)*|"
        r"\d+(?:[.,:/−-]\d+)*\s*(?P<suffix>BRL))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    # Brazilian sources commonly abbreviate currency amounts with a scaled
    # value (for example, ``R$ 1,5 milhão``). Keep the scale attached to the
    # amount so the ordinary decimal and integer passes cannot consume only
    # its numeric prefix.
    _BRL_SCALED_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign_before>[+\-−]?)(?:"
        r"(?P<prefix>BRL|R\$)\s*(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>\d+(?:,\d{1,3})?)\s*"
        r"(?P<prefix_scale>milh(?:ão|ões))|"
        r"(?P<suffix_amount>\d+(?:,\d{1,3})?)\s*"
        r"(?P<suffix_scale>milh(?:ão|ões))\s*(?:de\s+)?(?P<suffix>BRL|R\$))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _BRL_SCALED_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?:[+\-−]?(?:BRL|R\$)\s*"
        r"[+\-−]?\s*\d+(?:,\d+)?\s*milh(?:ão|ões)|"
        r"[+\-−]?\d+(?:,\d+)?\s*milh(?:ão|ões)\s*(?:de\s+)?(?:BRL|R\$))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _EUR_SCALED_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign>[+\-−]?)\s*"
        r"(?:(?:EUR|€)\s*)?\p{Nd}+(?:,\p{Nd}+)?\s*"
        r"(?:mil\s+milhões|milh(?:ão|ões))"
        r"(?:\s+(?:de\s+)?(?:EUR|€|euros?))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _EUR_SCALED_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign>[+\-−]?)\s*"
        r"(?:(?P<prefix>EUR|€)\s*)?"
        r"(?P<coefficient>\p{Nd}+(?:,\p{Nd}{1,18})?)\s*"
        r"(?P<scale>mil\s+milhões|milh(?:ão|ões))"
        r"(?:\s+(?P<de>de)\s+)?"
        r"\s*"
        r"(?P<suffix>EUR|€|euros?)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    # Portuguese is spoken in countries and territories with distinct
    # currencies. Require an ISO code for these regional renderings; the
    # unqualified currency symbols are either ambiguous or not independently
    # validated here. Currency names follow CLDR's Portuguese locale data.
    _REGIONAL_CURRENCIES = {
        "AOA": ("kwanza angolano", "kwanzas angolanos", "m"),
        "CVE": ("escudo cabo-verdiano", "escudos cabo-verdianos", "m"),
        "MOP": ("pataca macaense", "patacas macaenses", "f"),
        "MZN": ("metical moçambicano", "meticais moçambicanos", "m"),
        "INR": ("rupia indiana", "rupias indianas", "f"),
        "CHF": ("franco suíço", "francos suíços", "m"),
        "STN": (
            "dobra de são tomé e príncipe",
            "dobras de são tomé e príncipe",
            "f",
        ),
        "USD": ("dólar dos estados unidos", "dólares dos estados unidos", "m"),
        "XOF": ("franco cfa de bceao", "francos cfa de bceao", "m"),
        "XAF": ("franco cfa de beac", "francos cfa de beac", "m"),
    }
    _REGIONAL_CURRENCY_CODES = "|".join(
        sorted(_REGIONAL_CURRENCIES, key=len, reverse=True)
    )
    _CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:(?:EUR|€|BRL|R\$|"
        rf"{_REGIONAL_CURRENCY_CODES})\s*[+\-−]?\s*{_SCIENTIFIC_NUMBER}|"
        rf"[+\-−]?{_SCIENTIFIC_NUMBER}\s*(?:EUR|€|BRL|R\$|"
        rf"{_REGIONAL_CURRENCY_CODES}))%"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _REGIONAL_FRACTIONAL_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign_before>[+\-−]?)(?:"
        r"(?P<prefix>AOA|CVE|MZN|MOP|STN|CHF|USD|INR)\s*(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)"
        r"(?:,\d{1,2})?)|"
        r"(?P<suffix_amount>(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)"
        r"(?:,\d{1,2})?)\s*(?P<suffix>AOA|CVE|MZN|MOP|STN|CHF|USD|INR))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _REGIONAL_FRACTIONAL_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?:[+\-−]?(?:AOA|CVE|MZN|MOP|STN|CHF|USD|INR)\s*[+\-−]?\s*"
        r"\d+(?:[.,:/−-]\d+)*|[+\-−]?\d+(?:[.,:/−-]\d+)*\s*(?:AOA|CVE|MZN|MOP|STN|CHF|USD|INR))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _REGIONAL_CURRENCY_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign_before>[+\-−]?)(?:"
        rf"(?P<prefix>{_REGIONAL_CURRENCY_CODES})\s*(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+))|"
        r"(?P<suffix_amount>(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+))\s*"
        rf"(?P<suffix>{_REGIONAL_CURRENCY_CODES}))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _REGIONAL_CURRENCY_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])(?:[+\-−]?(?:{_REGIONAL_CURRENCY_CODES})"
        r"\s*[+\-−]?\s*\d+(?:[.,:/−-]\d+)*|"
        rf"[+\-−]?\d+(?:[.,:/−-]\d+)*\s*(?:{_REGIONAL_CURRENCY_CODES}))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )

    def __init__(self, dialect: str | None = None) -> None:
        """Initialize with an optional language, locale, or dialect identifier.

        Args:
            dialect: Accepts ``pt-BR``, ``por-bra``, ``brazil`` and equivalent
                Brazil aliases, or ``pt-PT``, ``por-prt``, ``portugal`` and
                equivalent Portugal aliases. ``None`` and bare ``pt``/``por``
                select European Portuguese.
        """
        self.dialect = self._parse_dialect(dialect)

    @staticmethod
    def _parse_dialect(dialect: str | None) -> str:
        return _parse_portuguese_dialect(dialect)

    def __call__(self, text: str) -> str:
        """Convert supported integer tokens in text.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with supported integers spelled in the selected dialect.
        """
        text = self._replace_ordinals(text)
        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text,
            rf"EUR|€|BRL|R\$|{self._REGIONAL_CURRENCY_CODES}|euros?",
            scale_pattern=r"mil\s+milhões|milh(?:ão|ões)",
        )
        text, protected = self.protect_unsupported_numbers(text)
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._replace_scaled_brl_amounts(text)
        text = self._replace_scaled_euro_amounts(text)
        text = self._replace_euro_amounts(
            text,
            self._render_euro_amount,
            max_value=self.max_value,
            decimal_separator=",",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            allow_positive_sign=True,
            positive_word="mais",
        )
        text = self._replace_brl_amounts(text)
        text = self._replace_regional_fractional_amounts(text)
        text = self._replace_regional_currency_amounts(text)
        text = self._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="vírgula",
            negative_word="menos",
            positive_word="mais",
            percent_words=" por cento",
            fractional_reading="cardinal",
            grouping_separators=(".",),
            ambiguous_three_digit_fraction=False,
        )
        return self.restore_protected_numbers(text, protected)

    def _replace_ordinals(self, text: str) -> str:
        """Spell validated masculine and feminine ordinal abbreviations 1–20."""
        units = (
            ("primeiro", "primeira"),
            ("segundo", "segunda"),
            ("terceiro", "terceira"),
            ("quarto", "quarta"),
            ("quinto", "quinta"),
            ("sexto", "sexta"),
            ("sétimo", "sétima"),
            ("oitavo", "oitava"),
            ("nono", "nona"),
        )
        teens = (
            ("décimo primeiro", "décima primeira"),
            ("décimo segundo", "décima segunda"),
            ("décimo terceiro", "décima terceira"),
            ("décimo quarto", "décima quarta"),
            ("décimo quinto", "décima quinta"),
            ("décimo sexto", "décima sexta"),
            ("décimo sétimo", "décima sétima"),
            ("décimo oitavo", "décima oitava"),
            ("décimo nono", "décima nona"),
        )
        ordinals = {index + 1: forms for index, forms in enumerate(units)}
        ordinals[10] = ("décimo", "décima")
        ordinals.update({index + 11: forms for index, forms in enumerate(teens)})
        ordinals[20] = ("vigésimo", "vigésima")

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            value_text = match.group("value")
            value = int(value_text)
            # A leading zero is more likely an identifier than an ordinal.
            if value_text.startswith("0") or value not in ordinals:
                return token
            gender_index = 0 if match.group("gender") == "º" else 1
            return ordinals[value][gender_index]

        return self._ORDINAL_PATTERN.sub(replace, text)

    @classmethod
    def _scientific_components(cls, token: str):
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    @classmethod
    def _is_supported_scientific_percentage(cls, token: str) -> bool:
        match = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token.strip())
        return (
            match is not None
            and cls._scientific_components(match.group("number")) is not None
        )

    def _replace_scientific_percentages(self, text: str) -> str:
        """Render Portuguese scientific percentages without evaluating exponents."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_scientific_percentage(token):
                return token
            number = match.group("number")
            scientific = regex.fullmatch(rf"[+\-−]?{self._SCIENTIFIC_NUMBER}", number)
            if scientific is None:
                return token
            return f"{self._replace_scientific(scientific)} por cento"

        return self._SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent = parts
        mantissa = integer + ("," + fraction if fraction else "")
        words = BaseNumberNormalizer._replace_decimal_percent_expressions(
            mantissa,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="vírgula",
            negative_word="",
            percent_words="",
            fractional_reading="cardinal",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=False,
        )
        exponent_words = self._spell(int(exponent))
        if sign in {"-", "−"}:
            words = "menos " + words
        elif sign == "+":
            words = "mais " + words
        if exponent_sign in {"-", "−"}:
            exponent_words = "menos " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "mais " + exponent_words
        return f"{words} vezes dez elevado a {exponent_words}"

    @classmethod
    def _is_supported_currency_amount(cls, token: str) -> bool:
        """Check whether a complete explicitly identified currency is supported."""
        return (
            cls._is_supported_euro_amount(
                token,
                max_value=cls.max_value,
                decimal_separator=",",
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
                allow_positive_sign=True,
            )
            or cls._is_supported_brl_amount(token)
            or cls._is_supported_scaled_euro_amount(token)
            or cls._is_supported_regional_fractional_amount(token)
            or cls._is_supported_regional_currency_amount(token)
        )

    @classmethod
    def _is_supported_regional_fractional_amount(cls, token: str) -> bool:
        """Check complete regional amounts that use validated minor units."""
        match = cls._REGIONAL_FRACTIONAL_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return (
            cls._parse_euro_amount(
                amount,
                max_value=cls.max_value,
                decimal_separator=",",
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
            )
            is not None
        )

    def _replace_regional_fractional_amounts(self, text: str) -> str:
        """Expand explicit regional currency amounts with validated minor units."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_regional_fractional_amount(token):
                return token
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = self._parse_euro_amount(
                amount,
                max_value=self.max_value,
                decimal_separator=",",
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
            )
            code = (match.group("prefix") or match.group("suffix")).upper()
            singular, plural, gender = self._REGIONAL_CURRENCIES[code]
            if value == 1:
                major = f"{'uma' if gender == 'f' else 'um'} {singular}"
            else:
                amount_words = self._spell_currency_count(value, gender)
                major = f"{amount_words} {plural}"
            words = major
            if fraction is not None:
                cents = int(fraction.ljust(2, "0"))
                if cents:
                    if code == "MOP":
                        minor_unit = "avo" if cents == 1 else "avos"
                    elif code == "INR":
                        minor_unit = "paisa" if cents == 1 else "paisas"
                    elif code in {"AOA", "STN", "CHF"}:
                        minor_unit = "cêntimo" if cents == 1 else "cêntimos"
                    else:
                        minor_unit = "centavo" if cents == 1 else "centavos"
                    minor_count = (
                        self._spell_currency_count(cents, "f")
                        if code == "INR"
                        else "um" if cents == 1 else self._spell(cents)
                    )
                    minor = f"{minor_count} {minor_unit}"
                    words += f" e {minor}"
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if sign in {"-", "−"}:
                return f"menos {words}"
            return f"mais {words}" if sign == "+" else words

        return self._REGIONAL_FRACTIONAL_AMOUNT_PATTERN.sub(replace, text)

    def _spell_currency_count(self, value: int, gender: str) -> str:
        """Render a counted currency amount with feminine agreement if needed."""
        if gender != "f":
            return self._spell(value)
        if value >= 1_000_000:
            millions, remainder = divmod(value, 1_000_000)
            prefix = self._spell(millions) + (
                " milhão" if millions == 1 else " milhões"
            )
            return (
                prefix
                if remainder == 0
                else f"{prefix} e {self._feminize_under_million(remainder)}"
            )
        return self._feminize_under_million(value)

    def _feminize_under_million(self, value: int) -> str:
        """Apply feminine numeral forms for a feminine currency noun."""
        words = self._spell(value)
        for masculine, feminine in (
            ("duzentos", "duzentas"),
            ("trezentos", "trezentas"),
            ("quatrocentos", "quatrocentas"),
            ("quinhentos", "quinhentas"),
            ("seiscentos", "seiscentas"),
            ("setecentos", "setecentas"),
            ("oitocentos", "oitocentas"),
            ("novecentos", "novecentas"),
        ):
            words = words.replace(masculine, feminine)
        final_word = words.rsplit(" ", 1)[-1]
        if final_word == "dois":
            words = words[: -len(final_word)] + "duas"
        elif final_word == "um":
            words = words[: -len(final_word)] + "uma"
        return words

    @classmethod
    def _is_supported_regional_currency_amount(cls, token: str) -> bool:
        """Check one whole-unit amount marked with a supported regional code."""
        match = cls._REGIONAL_CURRENCY_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        digits = amount
        for separator in (".", " ", "\u00a0", "\u202f"):
            digits = digits.replace(separator, "")
        return (len(digits) == 1 or not digits.startswith("0")) and int(
            digits
        ) <= cls.max_value

    def _replace_regional_currency_amounts(self, text: str) -> str:
        """Expand ISO-coded whole-unit currencies used in Portuguese locales."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_regional_currency_amount(token):
                return token
            code = (match.group("prefix") or match.group("suffix")).upper()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            digits = amount
            for separator in (".", " ", "\u00a0", "\u202f"):
                digits = digits.replace(separator, "")
            value = int(digits)
            singular, plural, gender = self._REGIONAL_CURRENCIES[code]
            if value == 1:
                unit = "uma" if gender == "f" else "um"
                amount_words = f"{unit} {singular}"
            elif value and value >= 1_000_000 and value % 1_000_000 == 0:
                amount_words = f"{self._spell(value)} de {plural}"
            else:
                amount_words = f"{self._spell_currency_count(value, gender)} {plural}"
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if sign in {"-", "−"}:
                return f"menos {amount_words}"
            return f"mais {amount_words}" if sign == "+" else amount_words

        return self._REGIONAL_CURRENCY_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_brl_amount(cls, token: str) -> bool:
        """Check one full Brazilian-real amount, including precision and signs."""
        match = cls._BRL_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return (
            cls._parse_euro_amount(
                amount,
                max_value=cls.max_value,
                decimal_separator=",",
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
            )
            is not None
        )

    def _replace_brl_amounts(self, text: str) -> str:
        """Expand explicitly marked Brazilian-real amounts."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_brl_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = self._parse_euro_amount(
                amount,
                max_value=self.max_value,
                decimal_separator=",",
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
            )
            sign = match.group("sign_before") or match.group("sign_after") or ""
            return self._render_brl_amount(value, fraction, sign)

        return self._BRL_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_scaled_brl_amount(cls, token: str) -> bool:
        """Validate an explicitly marked Brazilian-real million amount."""
        match = cls._BRL_SCALED_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        integer_part = amount.split(",", 1)[0]
        if len(integer_part) > 1 and integer_part.startswith("0"):
            return False
        coefficient = amount.replace(",", ".")
        try:
            scaled_value = int(coefficient.replace(".", "")) * 10 ** (
                6 - len(coefficient.partition(".")[2])
            )
        except ValueError:
            return False
        if scaled_value > cls.max_value:
            return False
        scale = match.group("prefix_scale") or match.group("suffix_scale")
        expected = "milhão" if scaled_value < 2_000_000 else "milhões"
        return scale.lower() == expected

    def _replace_scaled_brl_amounts(self, text: str) -> str:
        """Expand validated BRL amounts written with the ``milhão`` scale."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_scaled_brl_amount(token):
                return token
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            coefficient = amount.replace(",", ".")
            fractional_digits = len(coefficient.partition(".")[2])
            value = int(coefficient.replace(".", "")) * 10 ** (6 - fractional_digits)
            sign = match.group("sign_before") or match.group("sign_after") or ""
            return self._render_brl_amount(value, None, sign)

        return self._BRL_SCALED_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _parse_scaled_euro_amount(cls, token: str) -> tuple[str, int] | None:
        """Parse a marked EUR scale phrase using exact integer arithmetic."""
        match = cls._EUR_SCALED_AMOUNT_PATTERN.fullmatch(token)
        if (
            match is None
            or (match.group("prefix") is None and match.group("suffix") is None)
            or (
                match.group("suffix")
                and match.group("suffix").lower().startswith("euro")
                and match.group("de") is None
            )
        ):
            return None
        coefficient = "".join(
            str(unicodedata.decimal(char)) if char.isdecimal() else char
            for char in match.group("coefficient")
        )
        integer, _, fraction = coefficient.partition(",")
        if len(fraction) > 6 or (len(integer) > 1 and integer.startswith("0")):
            return None
        numerator = int(integer + fraction)
        denominator = 10 ** len(fraction)
        scale_name = regex.sub(r"\s+", " ", match.group("scale").lower())
        if scale_name == "milhão":
            scale = 1_000_000
            if numerator != denominator:
                return None
        elif scale_name == "milhões":
            scale = 1_000_000
            if numerator == denominator:
                return None
        else:
            scale = 1_000_000_000
        scaled_numerator = numerator * scale
        if scaled_numerator % denominator:
            return None
        value = scaled_numerator // denominator
        if not 0 < value <= cls.max_value:
            return None
        return match.group("sign"), value

    @classmethod
    def _is_supported_scaled_euro_amount(cls, token: str) -> bool:
        return cls._parse_scaled_euro_amount(token) is not None

    def _replace_scaled_euro_amounts(self, text: str) -> str:
        """Expand supported EUR scale amounts into whole-euro cardinals."""

        def replace(match: regex.Match[str]) -> str:
            parsed = self._parse_scaled_euro_amount(match.group())
            if parsed is None:
                return match.group()
            sign, value = parsed
            words = self._spell(value)
            words += (
                " de euros"
                if value >= 1_000_000 and value % 1_000_000 == 0
                else " euros"
            )
            if sign in {"-", "−"}:
                return f"menos {words}"
            return f"mais {words}" if sign == "+" else words

        return self._EUR_SCALED_AMOUNT_PATTERN.sub(replace, text)

    def _render_brl_amount(self, value: int, fraction: str | None, sign: str) -> str:
        """Render reais and centavos with Portuguese singular/plural forms."""
        if value == 1:
            words = "um real"
        elif value and value >= 1_000_000 and value % 1_000_000 == 0:
            words = f"{self._spell(value)} de reais"
        else:
            words = f"{self._spell(value)} reais"

        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                minor = "um centavo" if cents == 1 else f"{self._spell(cents)} centavos"
                if value == 0:
                    words = f"{minor} de real"
                else:
                    words += f" e {minor}"
        if sign in {"-", "−"}:
            return f"menos {words}"
        return f"mais {words}" if sign == "+" else words

    def _render_euro_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render explicitly identified EUR amounts in the configured variant."""
        words = ""
        if value:
            major = "um euro" if value == 1 else f"{self._spell(value)} euros"
            words = major
        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                if self.dialect == "br":
                    unit = "centavo" if cents == 1 else "centavos de euro"
                else:
                    unit = "cêntimo" if cents == 1 else "cêntimos"
                minor = f"um {unit}" if cents == 1 else f"{self._spell(cents)} {unit}"
                words = f"{words} e {minor}" if words else minor
        if not words:
            words = "zero euros"
        return f"menos {words}" if negative else words

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    @staticmethod
    def protect_unsupported_numbers(text: str) -> tuple[str, list[str]]:
        """Pass supported Portuguese decimal and percent literals to the renderer."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=lambda token: (
                PortugueseDigitsToWordsNumberNormalizer._scientific_components(token)
                is not None
                or PortugueseDigitsToWordsNumberNormalizer._is_supported_scientific_percentage(
                    token
                )
                or BaseNumberNormalizer._is_supported_euro_amount(
                    token,
                    max_value=PortugueseDigitsToWordsNumberNormalizer.max_value,
                    decimal_separator=",",
                    grouping_separators=(".", " ", "\u00a0", "\u202f"),
                )
                or BaseNumberNormalizer._is_supported_decimal_percent_expression(
                    token,
                    max_value=PortugueseDigitsToWordsNumberNormalizer.max_value,
                    decimal_separators=(",",),
                    grouping_separators=(".",),
                    ambiguous_three_digit_fraction=False,
                    allow_positive_sign=True,
                )
                or PortugueseDigitsToWordsNumberNormalizer._is_supported_brl_amount(
                    token
                )
                or PortugueseDigitsToWordsNumberNormalizer._is_supported_scaled_brl_amount(
                    token
                )
                or PortugueseDigitsToWordsNumberNormalizer._is_supported_scaled_euro_amount(
                    token
                )
                or PortugueseDigitsToWordsNumberNormalizer._is_supported_regional_fractional_amount(
                    token
                )
                or PortugueseDigitsToWordsNumberNormalizer._is_supported_regional_currency_amount(
                    token
                )
            ),
            additional_pattern=regex.compile(
                rf"(?:{PortugueseDigitsToWordsNumberNormalizer._BRL_CANDIDATE_PATTERN.pattern}|"
                rf"{PortugueseDigitsToWordsNumberNormalizer._BRL_SCALED_CANDIDATE_PATTERN.pattern}|"
                rf"{PortugueseDigitsToWordsNumberNormalizer._EUR_SCALED_CANDIDATE_PATTERN.pattern}|"
                rf"{PortugueseDigitsToWordsNumberNormalizer._REGIONAL_FRACTIONAL_CANDIDATE_PATTERN.pattern}|"
                rf"{PortugueseDigitsToWordsNumberNormalizer._REGIONAL_CURRENCY_CANDIDATE_PATTERN.pattern}|"
                rf"{PortugueseDigitsToWordsNumberNormalizer._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.pattern}|"
                r"(?<![\p{L}\p{M}\p{N}\p{Pc}])\p{Nd}+\.?[ºª](?![\p{L}\p{M}\p{N}\p{Pc}])|"
                r"(?<![\p{L}\p{M}\p{N}\p{Pc}])[+\-−]?(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
                r"\s*(?:\+|−|-|×|x|X|÷|/)\s*[+\-−]?(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
                r"(?![\p{L}\p{M}\p{N}\p{Pc}]))",
                flags=PortugueseDigitsToWordsNumberNormalizer._BRL_CANDIDATE_PATTERN.flags
                | PortugueseDigitsToWordsNumberNormalizer._REGIONAL_CURRENCY_CANDIDATE_PATTERN.flags,
            ),
        )

    def _under_hundred(self, value: int) -> str:
        if value < 10:
            return self._units[value]
        if value < 20:
            if self.dialect == "pt" and value in {16, 17}:
                return "dezasseis" if value == 16 else "dezassete"
            return self._teens[value - 10]
        tens, units = divmod(value, 10)
        return (
            self._tens[tens]
            if not units
            else f"{self._tens[tens]} e {self._units[units]}"
        )

    def _under_thousand(self, value: int) -> str:
        if value < 100:
            return self._under_hundred(value)
        if value == 100:
            return "cem"
        hundreds, remainder = divmod(value, 100)
        prefix = "cento" if hundreds == 1 else self._hundreds[hundreds]
        return (
            prefix if not remainder else f"{prefix} e {self._under_hundred(remainder)}"
        )

    def _spell(self, value: int) -> str:
        if value < 1000:
            return self._under_thousand(value)
        if value < 1_000_000:
            quotient, remainder = divmod(value, 1000)
            prefix = "mil" if quotient == 1 else f"{self._under_thousand(quotient)} mil"
            return (
                prefix
                if not remainder
                else f"{prefix} e {self._under_thousand(remainder)}"
            )
        if value < 1_000_000_000:
            quotient, remainder = divmod(value, 1_000_000)
            noun = "milhão" if quotient == 1 else "milhões"
            prefix = f"{self._spell(quotient)} {noun}"
            return prefix if not remainder else f"{prefix} e {self._spell(remainder)}"
        quotient, remainder = divmod(value, 1_000_000_000)
        if self.dialect == "br":
            noun = "bilhão" if quotient == 1 else "bilhões"
            prefix = f"{self._spell(quotient)} {noun}"
        else:
            prefix = (
                "mil milhões"
                if quotient == 1
                else f"{self._spell(quotient)} mil milhões"
            )
        return prefix if not remainder else f"{prefix} e {self._spell(remainder)}"


class PortugueseWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Portuguese cardinal words using an explicit scale grammar.

    Attributes:
        dialect: ``"pt"`` for European or ``"br"`` for Brazilian Portuguese.
        max_value: Largest supported cardinal integer.
    """

    max_value = PortugueseDigitsToWordsNumberNormalizer.max_value
    digits_to_words_normalizer_class = PortugueseDigitsToWordsNumberNormalizer
    _zero_words = frozenset(["zero"])
    _unsupported_number_prefix_words = frozenset(
        {"menos", "negativo", "negativa", "negativos", "negativas"}
    )
    _unsupported_number_context_words = frozenset(
        {
            "vírgula",
            "virgula",
            "ponto",
            "por",
            "cento",
            "porcento",
            "porcentagem",
            "terço",
            "terços",
            "metade",
            "quarto",
            "quartos",
            "euro",
            "euros",
            "cêntimo",
            "cêntimos",
            "centimo",
            "centimos",
            "centavo",
            "centavos",
            "dólar",
            "dólares",
            "real",
            "reais",
            "libra",
            "libras",
            "hora",
            "horas",
            "minuto",
            "minutos",
            "segundo",
            "segundos",
            "meio",
            "meia",
            "meios",
            "meias",
            "janeiro",
            "fevereiro",
            "março",
            "marco",
            "abril",
            "maio",
            "junho",
            "julho",
            "agosto",
            "setembro",
            "outubro",
            "novembro",
            "dezembro",
            # Aulete's numeral table lists these ordinals and compounds. They
            # are preservation cues only; this parser supports cardinals.
            "primeiro",
            "primeira",
            "primeiros",
            "primeiras",
            "segundo",
            "segunda",
            "segundos",
            "segundas",
            "terceiro",
            "terceira",
            "terceiros",
            "terceiras",
            "quarto",
            "quarta",
            "quartos",
            "quartas",
            "quinto",
            "quinta",
            "quintos",
            "quintas",
            "sexto",
            "sexta",
            "sextos",
            "sextas",
            "sétimo",
            "sétima",
            "sétimos",
            "sétimas",
            "oitavo",
            "oitava",
            "oitavos",
            "oitavas",
            "nono",
            "nona",
            "nonos",
            "nonas",
            "décimo",
            "décima",
            "décimos",
            "décimas",
            "undécimo",
            "undécima",
            "duodécimo",
            "duodécima",
            "vigésimo",
            "vigésima",
            "trigésimo",
            "trigésima",
            "quadragésimo",
            "quadragésima",
            "quinquagésimo",
            "quinquagésima",
            "sexagésimo",
            "sexagésima",
            "septuagésimo",
            "septuagésima",
            "octogésimo",
            "octogésima",
            "nonagésimo",
            "nonagésima",
            "centésimo",
            "centésima",
            "ducentésimo",
            "ducentésima",
            "trecentésimo",
            "trecentésima",
            "tricentésimo",
            "tricentésima",
            "quadrigentésimo",
            "quadrigentésima",
            "quingentésimo",
            "quingentésima",
            "seiscentésimo",
            "seiscentésima",
            "sexcentésimo",
            "sexcentésima",
            "septingentésimo",
            "septingentésima",
            "octingentésimo",
            "octingentésima",
            "nongentésimo",
            "nongentésima",
            "nonigentésimo",
            "nonigentésima",
            "milésimo",
            "milésima",
            "milionésimo",
            "milionésima",
            "bilionésimo",
            "bilionésima",
        }
    )
    _MONTHS = frozenset(
        {
            "janeiro",
            "fevereiro",
            "março",
            "marco",
            "abril",
            "maio",
            "junho",
            "julho",
            "agosto",
            "setembro",
            "outubro",
            "novembro",
            "dezembro",
        }
    )
    _FEMININE_COEFFICIENT_WORDS = frozenset(
        {
            "uma",
            "duas",
            "duzentas",
            "trezentas",
            "quatrocentas",
            "quinhentas",
            "seiscentas",
            "setecentas",
            "oitocentas",
            "novecentas",
        }
    )

    _SMALL = {
        "zero": 0,
        "um": 1,
        "uma": 1,
        "dois": 2,
        "duas": 2,
        "três": 3,
        "tres": 3,
        "quatro": 4,
        "cinco": 5,
        "seis": 6,
        "sete": 7,
        "oito": 8,
        "nove": 9,
        "dez": 10,
        "onze": 11,
        "doze": 12,
        "treze": 13,
        "catorze": 14,
        "quatorze": 14,
        "quinze": 15,
        "dezasseis": 16,
        "dezesseis": 16,
        "dezassete": 17,
        "dezessete": 17,
        "dezoito": 18,
        "dezanove": 19,
        "dezenove": 19,
    }
    _TENS = {
        "vinte": 20,
        "trinta": 30,
        "quarenta": 40,
        "cinquenta": 50,
        "sessenta": 60,
        "setenta": 70,
        "oitenta": 80,
        "noventa": 90,
    }
    _HUNDREDS = {
        "cem": 100,
        "duzentos": 200,
        "duzentas": 200,
        "trezentos": 300,
        "trezentas": 300,
        "quatrocentos": 400,
        "quatrocentas": 400,
        "quinhentos": 500,
        "quinhentas": 500,
        "seiscentos": 600,
        "seiscentas": 600,
        "setecentos": 700,
        "setecentas": 700,
        "oitocentos": 800,
        "oitocentas": 800,
        "novecentos": 900,
        "novecentas": 900,
    }
    _NUMBER_WORDS = frozenset(
        {*_SMALL, *_TENS, *_HUNDREDS, "cento", "e", "mil", "milhão", "milhões"}
    ) | frozenset(
        {
            "bilhão",
            "bilhões",
            "bilião",
            "biliões",
        }
    )

    def __init__(self, dialect: str | None = None) -> None:
        """Initialize with the existing Portuguese locale aliases.

        Args:
            dialect: Portuguese locale or region identifier. Missing or bare
                Portuguese identifiers use European Portuguese.
        """
        super().__init__()
        self.dialect = _parse_portuguese_dialect(dialect)

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        """Keep unsupported symbol-attached amounts and signed values intact."""
        return not cls._has_adjacent_unsupported_number_symbol(
            text, matches, start, end
        )

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._NUMBER_WORDS

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        """Do not treat Portuguese ``e`` as a number-expression start."""
        return word != "e" and super()._can_start_number(word)

    @classmethod
    def _is_number_boundary(cls, words: list[str], start: int, end: int) -> bool:
        """Keep a coordinating ``e`` between independent cardinals outside spans.

        Valid Portuguese compositions such as ``vinte e três`` are consumed
        as one span by the parser. If a parsed cardinal ends immediately before
        ``e`` and another number can start after it, the conjunction separates
        two independent expressions; normalize each expression without
        interpreting the conjunction as arithmetic.
        """
        if (
            end + 1 >= len(words)
            or words[end] != "e"
            or words[end - 1] == "cem"
            or not cls._can_start_number(words[end + 1])
        ):
            return False

        # A valid number phrase may have been rejected by contextual handling
        # (for example, a spoken year). Do not split it into smaller values
        # during the malformed-span recovery path. Try both scale variants so
        # this boundary rule does not depend on the configured output locale.
        run_end = end + 1
        while run_end < len(words) and cls._is_number_word(words[run_end]):
            run_end += 1
        candidate = words[start:run_end]
        return all(
            cls._parse_value(candidate, cls.max_value, dialect) is None
            for dialect in ("pt", "br")
        )

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        """Preserve full date, fraction, and clock constructions."""
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False

        # Do not recover a numeric suffix from a malformed scale expression.
        # For example, ``milhão e cinco`` is missing the required coefficient
        # before ``milhão``; converting only ``cinco`` would partially rewrite
        # an expression whose intended value is unclear. Valid expressions
        # such as ``um milhão e cinco`` have the scale before the candidate's
        # conjunction, but the parsed cardinal at the start of the phrase is
        # accepted normally by the parser.
        if (
            start >= 2
            and words[start - 1] == "e"
            and words[start - 2]
            in {"milhão", "milhões", "bilhão", "bilhões", "bilião", "biliões"}
            and cls._tokens_share_sentence(text, matches, start - 2, start)
        ):
            return False

        # Spoken calendar years can follow either ``ano`` or ``ano de``.
        # Do not treat those date values as ordinary cardinals, while leaving
        # counted durations such as ``dois anos`` eligible for conversion.
        if (
            start > 0
            and words[start - 1] == "ano"
            and cls._tokens_share_sentence(text, matches, start - 1, start)
        ) or (
            start >= 2
            and words[start - 2 : start] == ["ano", "de"]
            and cls._tokens_share_sentence(text, matches, start - 2, start)
        ):
            return False

        # Dates conventionally place a day before ``de`` and a month, and a
        # year after a month plus ``de``.
        if (
            end + 1 < len(words)
            and words[end] == "de"
            and words[end + 1] in cls._MONTHS
        ):
            return False
        if (
            start >= 2
            and words[start - 1] == "de"
            and words[start - 2] in cls._MONTHS
            and cls._tokens_share_sentence(text, matches, start - 2, start)
        ):
            return False

        # Keep a cardinal numerator with its unsupported spoken fraction.
        if end < len(words) and words[end] == "e" and end + 1 < len(words):
            if words[end + 1] in {
                "meio",
                "meia",
                "meios",
                "meias",
                "quarto",
                "quartos",
                "terço",
                "terços",
            } or (
                end + 2 < len(words)
                and words[end + 1] in {"um", "uma"}
                and words[end + 2] in {"quarto", "terço"}
            ):
                return False

        # An explicit clock phrase may express the minutes with a conjunction
        # (``às três e vinte``) or with ``menos`` (``às quatro menos vinte``).
        clock_start = (
            start > 0
            and words[start - 1] in {"às", "à"}
            and cls._tokens_share_sentence(text, matches, start - 1, start)
        )
        if clock_start:
            tail = words[end : end + 4]
            clock_minute_number = (
                len(tail) > 1
                and tail[0] in {"e", "menos"}
                and (tail[1] in cls._SMALL or tail[1] in cls._TENS)
            )
            minute_to_hour = (
                len(tail) > 2
                and tail[0] in {"para", "pras"}
                and tail[1] in {"as", "a"}
                and (tail[2] in cls._SMALL or tail[2] in cls._TENS)
            )
            if (
                end == len(words)
                or clock_minute_number
                or minute_to_hour
                or tail[:2] in (["da", "tarde"], ["da", "manhã"], ["da", "noite"])
                or tail[:2] in (["à", "tarde"], ["à", "noite"])
            ):
                return False

        tail = words[end : end + 3]
        if (
            len(tail) >= 3
            and tail[:2] in (["para", "as"], ["para", "a"])
            and (tail[2] in cls._SMALL or tail[2] in cls._TENS)
        ) or (
            len(tail) >= 2
            and tail[0] == "pras"
            and (tail[1] in cls._SMALL or tail[1] in cls._TENS)
        ):
            return False

        # Preserve the minute cardinal when the hour has already been seen.
        if (
            start >= 2
            and words[start - 1] in {"e", "menos"}
            and cls._tokens_share_sentence(text, matches, start - 2, start)
        ):
            hour_start = start - 2
            if (
                hour_start > 0
                and words[hour_start - 1] in {"às", "à", "são"}
                and cls._tokens_share_sentence(text, matches, hour_start - 1, start)
            ):
                return False
            if (
                hour_start > 0
                and words[hour_start - 1] in {"as", "a"}
                and cls._tokens_share_sentence(text, matches, hour_start - 1, start)
            ):
                if (
                    hour_start >= 2
                    and words[hour_start - 2]
                    in {
                        "para",
                        "vinte",
                        "quinze",
                        "dez",
                    }
                    and cls._tokens_share_sentence(text, matches, hour_start - 2, start)
                ):
                    return False
            if (
                start >= 2
                and words[start - 2] in {"hora", "horas", "minuto", "minutos"}
                and cls._tokens_share_sentence(text, matches, start - 2, start)
            ):
                return False

        if (
            start >= 3
            and words[start - 1] in {"as", "a"}
            and words[start - 2] == "para"
            and words[start - 3] in cls._NUMBER_WORDS
            and cls._tokens_share_sentence(text, matches, start - 3, start)
        ):
            return False

        # ``são três`` is a clock reading when it stands alone or introduces
        # explicit minute information; with a following noun it is a count.
        if (
            start
            and words[start - 1] == "são"
            and cls._tokens_share_sentence(text, matches, start - 1, start)
        ):
            tail = words[end : end + 2]
            if (
                not tail
                or tail[:1] in (["e"], ["menos"])
                and len(tail) > 1
                and (tail[1] in cls._SMALL or tail[1] in cls._TENS)
            ):
                return False

        # Day-part words make these clock phrases unambiguous even without an
        # introductory preposition.
        if words[end : end + 2] in (["da", "tarde"], ["da", "manhã"], ["da", "noite"]):
            return False
        return True

    @classmethod
    def _under_thousand(cls, words: list[str]) -> int | None:
        """Parse one sourced Portuguese hundreds/tens expression."""
        if not words:
            return None
        if len(words) == 1:
            word = words[0]
            if word in cls._SMALL:
                return cls._SMALL[word]
            if word in cls._TENS:
                return cls._TENS[word]
            if word in cls._HUNDREDS:
                return cls._HUNDREDS[word]
            return None

        # Portuguese joins tens and units, and hundreds and their remainder,
        # with ``e`` (for example, ``cento e vinte e um``).
        if words[0] in cls._TENS and len(words) == 3 and words[1] == "e":
            unit = cls._SMALL.get(words[2])
            if unit is not None and 0 < unit < 10:
                return cls._TENS[words[0]] + unit
        if words[0] == "cento" and len(words) >= 3 and words[1] == "e":
            remainder = cls._under_thousand(words[2:])
            if remainder is not None and 0 < remainder < 100:
                return 100 + remainder
        if words[0] in cls._HUNDREDS and len(words) >= 3 and words[1] == "e":
            if words[0] == "cem":
                return None
            remainder = cls._under_thousand(words[2:])
            if remainder is not None and 0 < remainder < 100:
                return cls._HUNDREDS[words[0]] + remainder
        return None

    @classmethod
    def _parse_value(
        cls, words: list[str], max_value: int, dialect: str = "pt"
    ) -> int | None:
        """Parse a complete cardinal phrase bounded by ``max_value``."""
        if not words:
            return 0
        direct = cls._under_thousand(words)
        if direct is not None and direct <= max_value:
            return direct

        # European Portuguese expresses 10^9 as ``mil milhões``. The phrase
        # is recognized separately so it cannot be mistaken for 1,000,000.
        for i in range(len(words) - 1):
            if words[i : i + 2] == ["mil", "milhões"]:
                if max_value < 1_000_000_000:
                    return None
                coefficient = (
                    1 if i == 0 else cls._parse_value(words[:i], 999_999, dialect)
                )
                remainder_words = words[i + 2 :]
                if any(word in cls._FEMININE_COEFFICIENT_WORDS for word in words[:i]):
                    return None
                has_remainder_conjunction = remainder_words[:1] == ["e"]
                if has_remainder_conjunction:
                    remainder_words = remainder_words[1:]
                    if not remainder_words:
                        return None
                remainder = cls._parse_value(remainder_words, 999_999_999, dialect)
                if remainder is None:
                    return None
                value = (coefficient or 0) * 1_000_000_000 + remainder
                return value if value <= max_value else None

        scale_specs = (
            ("milhão", "milhões", 1_000_000, 999_999),
            ("mil", "mil", 1_000, 999),
        )
        for singular, plural, scale, coefficient_max in scale_specs:
            if scale > max_value:
                continue
            positions = [
                i for i, word in enumerate(words) if word in {singular, plural}
            ]
            if not positions:
                continue
            i = positions[0]
            coefficient = (
                1 if i == 0 else cls._parse_value(words[:i], coefficient_max, dialect)
            )
            if coefficient is None:
                return None
            if scale == 1_000 and i > 0 and coefficient == 1:
                # In ordinary cardinal expressions Portuguese says ``mil``,
                # not ``um mil``. The latter is a check-writing convention,
                # outside this normalizer's cardinal scope.
                return None
            if scale == 1_000_000 and any(
                word in cls._FEMININE_COEFFICIENT_WORDS for word in words[:i]
            ):
                # ``milhão`` is masculine even when it counts feminine people
                # or objects: ``dois milhões de pessoas``.
                return None
            if scale == 1_000_000 and i == 0:
                # Unlike ``mil``, a million noun needs an expressed numeral.
                return None
            if singular == "milhão" and ((words[i] == singular) != (coefficient == 1)):
                return None
            remainder_words = words[i + 1 :]
            has_remainder_conjunction = remainder_words[:1] == ["e"]
            if has_remainder_conjunction:
                remainder_words = remainder_words[1:]
                if not remainder_words:
                    return None
            remainder = cls._parse_value(remainder_words, scale - 1, dialect)
            if remainder is None:
                return None
            value = coefficient * scale + remainder
            return value if value <= max_value else None

        # ``bilhão`` is a short-scale Brazilian form (10^9). ``bilião`` is
        # the European long-scale 10^12 form and is outside this class range.
        for i, word in enumerate(words):
            if word in {"bilhão", "bilhões"} and dialect == "br":
                if max_value < 1_000_000_000:
                    return None
                coefficient = 1 if i == 0 else cls._parse_value(words[:i], 999, dialect)
                if coefficient is None:
                    return None
                if any(
                    prefix_word in cls._FEMININE_COEFFICIENT_WORDS
                    for prefix_word in words[:i]
                ):
                    return None
                if i == 0 or ((word == "bilhão") != (coefficient == 1)):
                    return None
                remainder_words = words[i + 1 :]
                has_remainder_conjunction = remainder_words[:1] == ["e"]
                if has_remainder_conjunction:
                    remainder_words = remainder_words[1:]
                    if not remainder_words:
                        return None
                remainder = cls._parse_value(remainder_words, 999_999_999, dialect)
                if remainder is None:
                    return None
                value = coefficient * 1_000_000_000 + remainder
                return value if value <= max_value else None
            if word in {"bilião", "biliões"}:
                return None
        return None

    def _parse_number_words(
        self, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse the longest complete Portuguese cardinal prefix."""
        cls = type(self)
        end = start
        best = None
        while end < len(words) and cls._is_number_word(words[end]):
            end += 1
            candidate = words[start:end]
            # A single ``um`` or ``uma`` is indistinguishable from an article;
            # leave it untouched unless scale/composition supplies context.
            if len(candidate) == 1 and candidate[0] in {"um", "uma"}:
                continue
            value = cls._parse_value(candidate, cls.max_value, self.dialect)
            if value is not None:
                best = (value, end)
        return best
