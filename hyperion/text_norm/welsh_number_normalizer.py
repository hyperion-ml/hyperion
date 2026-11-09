"""Welsh cardinal and selected numeric-expression normalization.

References:
https://en.wikipedia.org/wiki/Welsh_numerals
https://www.omniglot.com/language/numbers/welsh.htm
https://www.geiriadurffrangeg.cymru/Home/Numbers
https://github.com/savoirfairelinux/num2words/blob/master/num2words/lang_CY.py
"""

import re
import unicodedata
from collections.abc import Callable

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)


class WelshDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Normalize Welsh cardinal number words and expand supported digits.

    Attributes:
        system: Canonical output system, ``decimal`` or ``vigesimal``.
        gender: Canonical gender for forms with gender variation.
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _ones = {
        0: "sero",
        1: "un",
        2: "dau",
        3: "tri",
        4: "pedwar",
        5: "pump",
        6: "chwech",
        7: "saith",
        8: "wyth",
        9: "naw",
    }
    _feminine = {2: "dwy", 3: "tair", 4: "pedair"}
    _teens = {
        11: "un deg un",
        12: "un deg dau",
        13: "un deg tri",
        14: "un deg pedwar",
        15: "un deg pump",
        16: "un deg chwech",
        17: "un deg saith",
        18: "un deg wyth",
        19: "un deg naw",
    }
    _tens = {
        2: "dau ddeg",
        3: "tri deg",
        4: "pedwar deg",
        5: "pum deg",
        6: "chwe deg",
        7: "saith deg",
        8: "wyth deg",
        9: "naw deg",
    }
    _traditional_small = {
        11: ("un ar ddeg",),
        12: ("deuddeg", "deuddeng"),
        13: ("tri ar ddeg", "tair ar ddeg"),
        14: ("pedwar ar ddeg", "pedair ar ddeg"),
        15: ("pymtheg", "pymtheng"),
        16: ("un ar bymtheg",),
        17: ("dau ar bymtheg", "dwy ar bymtheg"),
        18: ("deunaw", "tri ar bymtheg", "tair ar bymtheg"),
        19: ("pedwar ar bymtheg", "pedair ar bymtheg"),
    }
    _scales = (
        (1_000_000_000, "biliwn", "biliwn"),
        (1_000_000, "miliwn", "filiwn"),
        (1_000, "mil", "fil"),
    )

    def __init__(self, system: str = "decimal", gender: str = "masc") -> None:
        """Create a normalizer.

        Args:
            system: Canonical output system: ``decimal`` or ``vigesimal``.
            gender: Canonical number gender: ``masc`` or ``fem``.
        """
        aliases = {"traditional": "vigesimal", "modern": "decimal"}
        self.system = aliases.get(system.lower(), system.lower())
        if self.system not in {"decimal", "vigesimal"}:
            raise ValueError("system must be 'decimal' or 'vigesimal'")
        self.gender = {"masculine": "masc", "feminine": "fem"}.get(
            gender.lower(), gender.lower()
        )
        if self.gender not in {"masc", "fem"}:
            raise ValueError("gender must be 'masc' or 'fem'")

    def __call__(self, text: str) -> str:
        """Canonicalize recognized number phrases and expand unsigned integers.

        Args:
            text: Welsh text containing number words or digits.

        Returns:
            Text with recognized cardinal expressions in the configured system.
        """
        # Reuse the explicit forward grammar so safe single-word cardinals and
        # multiword alternatives receive the same context checks. Maintaining
        # a reverse-generated phrase vocabulary here missed unambiguous forms
        # such as ``deuddeg`` and could drift from forward parsing behavior.
        scaled_gbp: list[tuple[str, str]] = []
        currency_words: list[tuple[str, str]] = []

        def protect_currency(
            match: regex.Match[str], render: Callable[[regex.Match[str]], str]
        ) -> str:
            marker = chr(0xE100 + len(currency_words))
            while marker in text:
                marker = chr(ord(marker) + 1)
            currency_words.append((marker, render(match)))
            return marker

        def protect_scaled_gbp(match: regex.Match[str]) -> str:
            marker = chr(0xE000 + len(scaled_gbp))
            while marker in text:
                marker = chr(ord(marker) + 1)
            scaled_gbp.append((marker, self._replace_scaled_gbp(match)))
            return marker

        text = self._GBP_SCALED_AMOUNT_PATTERN.sub(protect_scaled_gbp, text)
        text, protected = self.protect_unsupported_numbers(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._GBP_AMOUNT_PATTERN.sub(
            lambda match: protect_currency(match, self._replace_gbp), text
        )
        text = self._EUR_AMOUNT_PATTERN.sub(
            lambda match: protect_currency(match, self._replace_eur), text
        )
        text = self._ARS_AMOUNT_PATTERN.sub(
            lambda match: protect_currency(match, self._replace_ars), text
        )
        text = self._NUMERIC_EXPRESSION_PATTERN.sub(self._replace_numeric, text)
        text = WelshWordToDigitsNumberNormalizer(
            system=self.system, gender=self.gender
        )(text)
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        text = self.restore_protected_numbers(text, protected)
        for marker, rendered in currency_words:
            text = text.replace(marker, rendered)
        for marker, rendered in scaled_gbp:
            text = text.replace(marker, rendered)
        text = self._ORDINAL_PATTERN.sub(self._replace_ordinal, text)
        return text

    _WELSH_AMOUNT_NUMBER = r"(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)(?:\.\p{Nd}{1,2})?"
    _GBP_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\w.,])(?P<sign>[+\-−]?)(?:(?P<prefix>£|GBP)\s*"
        rf"(?P<prefix_sign>[+\-−]?)\s*(?P<prefix_amount>{_WELSH_AMOUNT_NUMBER})|"
        rf"(?P<suffix_amount>{_WELSH_AMOUNT_NUMBER})\s*(?P<suffix>GBP|£))"
        r"(?![\w]|\.\d)",
        flags=re.IGNORECASE,
    )
    # Welsh sources use numeral coefficients with ``miliwn``/``biliwn``;
    # explicit examples include £36 million and £1.4 million. The parser
    # expands a scaled amount only when exact arithmetic yields whole pounds.
    _GBP_SCALES = r"(?:million|billion|miliwn|biliwn)"
    _GBP_SCALED_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\w.,])(?P<sign>[+\-−]?)(?:(?P<prefix>£|GBP)\s*"
        rf"(?P<prefix_sign>[+\-−]?)\s*"
        rf"(?P<prefix_coefficient>\p{{Nd}}+(?:[.,]\p{{Nd}}+)?)\s*"
        rf"(?P<prefix_scale>{_GBP_SCALES})|"
        rf"(?P<suffix_coefficient>\p{{Nd}}+(?:[.,]\p{{Nd}}+)?)\s*"
        rf"(?P<suffix_scale>{_GBP_SCALES})\s*"
        rf"(?P<suffix>GBP|£))"
        r"(?![\w]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _EUR_AMOUNT_PATTERN = regex.compile(
        r"(?<![\w.,])(?P<sign>[+\-−]?)(?:(?P<prefix>€|EUR)\s*"
        r"(?P<prefix_sign>[+\-−]?)\s*(?P<prefix_amount>"
        r"(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)(?:[.,]\p{Nd}{1,2})?)|"
        r"(?P<suffix_amount>(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
        r"(?:[.,]\p{Nd}{1,2})?)\s*(?P<suffix>EUR|€))"
        r"(?![\w]|[.,]\d)",
        flags=re.IGNORECASE,
    )
    # Argentina has an established Welsh-speaking community in Patagonia.
    # Match only the unambiguous ISO code: the peso's ``$`` symbol is shared
    # with many currencies and must not be inferred from Welsh alone.
    _ARS_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\w.,])(?P<sign>[+\-−]?)(?:(?P<prefix>ARS)\s*"
        rf"(?P<prefix_sign>[+\-−]?)\s*(?P<prefix_amount>{_WELSH_AMOUNT_NUMBER})|"
        rf"(?P<suffix_amount>{_WELSH_AMOUNT_NUMBER})\s*(?P<suffix>ARS))"
        r"(?![\w]|\.\d)",
        flags=re.IGNORECASE,
    )
    _NUMERIC_EXPRESSION_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}\p{Sc}.,:/+\-−])(?P<sign>[+\-−]?)(?P<integer>"
        r"(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+))(?P<decimal>\.\p{Nd}+)?"
        r"(?P<percent>%|％)?(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-−]|[.,]\p{Nd})"
    )
    # Finite, sourced ordinal coverage: unsupported ordinals are preserved
    # instead of being guessed from a cardinal phrase.
    _ORDINAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}/:+\-−])"
        r"(?P<value>\p{Nd}+)(?P<suffix>af|il|ydd|edd|ed|fed|eg|ain)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _ORDINAL_SUFFIXES = {
        1: {"af"},
        2: {"il"},
        3: {"ydd", "edd"},
        4: {"ydd", "edd"},
        5: {"ed"},
        6: {"ed"},
        7: {"fed"},
        8: {"fed"},
        9: {"fed"},
        10: {"fed"},
        11: {"eg", "fed"},
        12: {"fed"},
        13: {"eg", "ydd", "edd"},
        14: {"eg", "ydd", "edd"},
        15: {"fed", "ed"},
        16: {"eg"},
        17: {"eg", "fed"},
        18: {"fed"},
        19: {"eg", "fed"},
        20: {"fed"},
        21: {"ain", "fed"},
        22: {"ain", "fed"},
        23: {"ain", "ydd", "edd"},
        24: {"ain", "ydd", "edd"},
        25: {"ain", "ed"},
        26: {"ain", "ed"},
        27: {"ain", "fed"},
        28: {"ain", "fed"},
        29: {"ain", "fed"},
        30: {"ain", "fed"},
        31: {"ain", "fed"},
    }
    _ORDINAL_FORMS = {
        1: ("cyntaf", "cyntaf"),
        2: ("ail", "ail"),
        3: ("trydydd", "trydydd"),
        4: ("pedwerydd", "pedwerydd"),
        5: ("pumed", "pumed"),
        6: ("chweched", "chweched"),
        7: ("seithfed", "seithfed"),
        8: ("wythfed", "wythfed"),
        9: ("nawfed", "nawfed"),
        10: ("degfed", "degfed"),
        11: ("unfed ar ddeg", "un deg unfed"),
        12: ("deuddegfed", "un deg eilfed"),
        13: ("trydydd ar ddeg", "un deg trydydd"),
        14: ("pedwerydd ar ddeg", "un deg pedwerydd"),
        15: ("pymthegfed", "un deg pumed"),
        16: ("unfed ar bymtheg", "un deg chweched"),
        17: ("ail ar bymtheg", "un deg seithfed"),
        18: ("deunawfed", "un deg wythfed"),
        19: ("pedwerydd ar bymtheg", "un deg nawfed"),
        20: ("ugeinfed", "dau ddegfed"),
        21: ("unfed ar hugain", "dau ddeg unfed"),
        22: ("ail ar hugain", "dau ddeg eilfed"),
        23: ("trydydd ar hugain", "dauddeg trydydd"),
        24: ("pedwerydd ar hugain", "dau ddeg pedwerydd"),
        25: ("pumed ar hugain", "dau ddeg pumed"),
        26: ("chweched ar hugain", "dau ddeg chweched"),
        27: ("seithfed ar hugain", "dau ddeg seithfed"),
        28: ("wythfed ar hugain", "dau ddeg wythfed"),
        29: ("nawfed ar hugain", "dau ddeg nawfed"),
        30: ("degfed ar hugain", "tri degfed"),
        31: ("unfed ar ddeg ar hugain", "tri deg unfed"),
    }

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Protect unsupported spans while allowing validated Welsh forms."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_numeric_expression,
            additional_pattern=regex.compile(
                rf"(?:{cls._GBP_AMOUNT_PATTERN.pattern}|{cls._EUR_AMOUNT_PATTERN.pattern}|"
                rf"{cls._ARS_AMOUNT_PATTERN.pattern}|"
                rf"{cls._GBP_SCALED_AMOUNT_PATTERN.pattern})",
                flags=(
                    cls._GBP_AMOUNT_PATTERN.flags
                    | cls._EUR_AMOUNT_PATTERN.flags
                    | cls._ARS_AMOUNT_PATTERN.flags
                    | cls._GBP_SCALED_AMOUNT_PATTERN.flags
                ),
            ),
        )

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        ordinal = cls._ORDINAL_PATTERN.fullmatch(token)
        if ordinal is not None:
            value = int(cls._ascii_digits(ordinal.group("value")))
            return value in cls._ORDINAL_FORMS and ordinal.group(
                "suffix"
            ).lower() in cls._ORDINAL_SUFFIXES.get(value, set())
        if cls._scientific_components(token) is not None:
            return True
        scaled = cls._GBP_SCALED_AMOUNT_PATTERN.fullmatch(token)
        if scaled is not None:
            if scaled.group("sign") and scaled.group("prefix_sign"):
                return False
            coefficient = scaled.group("prefix_coefficient") or scaled.group(
                "suffix_coefficient"
            )
            scale_text = scaled.group("prefix_scale") or scaled.group("suffix_scale")
            return cls._scaled_gbp_value(coefficient, scale_text) is not None
        currency = cls._GBP_AMOUNT_PATTERN.fullmatch(token)
        if currency is not None:
            if currency.group("sign") and currency.group("prefix_sign"):
                return False
            amount = currency.group("prefix_amount") or currency.group("suffix_amount")
            return cls._parse_amount(amount) is not None
        euro = cls._EUR_AMOUNT_PATTERN.fullmatch(token)
        if euro is not None:
            if euro.group("sign") and euro.group("prefix_sign"):
                return False
            amount = euro.group("prefix_amount") or euro.group("suffix_amount")
            return cls._parse_euro_amount(amount) is not None
        argentine_peso = cls._ARS_AMOUNT_PATTERN.fullmatch(token)
        if argentine_peso is not None:
            if argentine_peso.group("sign") and argentine_peso.group("prefix_sign"):
                return False
            amount = argentine_peso.group("prefix_amount") or argentine_peso.group(
                "suffix_amount"
            )
            return cls._parse_ars_amount(amount) is not None
        if regex.search(r"\p{Sc}|(?i:\b[A-Z]{3}\b)", token):
            return False
        match = cls._NUMERIC_EXPRESSION_PATTERN.fullmatch(token)
        if match is None:
            return False
        groups = match.group("integer").split(",")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return False
        digits = cls._ascii_digits("".join(groups))
        return (
            (len(digits) == 1 or not digits.startswith("0"))
            and int(digits) <= cls.max_value
            and (match.group("decimal") is None or len(match.group("decimal")) <= 19)
        )

    def _replace_ordinal(self, match: regex.Match[str]) -> str:
        """Render an attested Welsh ordinal in the configured system/gender."""
        value = int(self._ascii_digits(match.group("value")))
        suffix = match.group("suffix").lower()
        if (
            value not in self._ORDINAL_FORMS
            or suffix not in self._ORDINAL_SUFFIXES.get(value, set())
        ):
            return match.group()
        traditional, decimal = self._ORDINAL_FORMS[value]
        words = traditional if self.system == "vigesimal" else decimal
        if self.gender == "fem":
            words = words.replace("trydydd", "trydedd").replace(
                "pedwerydd", "pedwaredd"
            )
        return words

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse supported Welsh scientific notation without evaluating it."""
        parts = BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )
        if parts is None:
            return None
        _, integer_digits, _, _, _ = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return None
        return parts

    @classmethod
    def _scaled_gbp_value(cls, coefficient_text: str, scale_text: str) -> int | None:
        """Return an exact whole-pound value for a supported scaled amount."""
        if "," in coefficient_text:
            return None
        integer_text, separator, fraction_text = coefficient_text.partition(".")
        if len(fraction_text) > 9:
            return None
        try:
            integer_digits = cls._ascii_digits(integer_text)
            fraction_digits = cls._ascii_digits(fraction_text) if separator else ""
        except (TypeError, ValueError):
            return None
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return None

        scale = (
            1_000_000 if scale_text.lower() in {"million", "miliwn"} else 1_000_000_000
        )
        denominator = 10 ** len(fraction_digits)
        coefficient_numerator = int(integer_digits + fraction_digits)
        scaled_numerator = coefficient_numerator * scale
        if scaled_numerator % denominator:
            return None
        value = scaled_numerator // denominator
        if value <= 0 or value > cls.max_value:
            return None
        return value

    def _replace_scaled_gbp(self, match: regex.Match[str]) -> str:
        """Render scaled GBP amounts when they resolve to whole pounds."""
        if match.group("sign") and match.group("prefix_sign"):
            return match.group()
        coefficient_text = match.group("prefix_coefficient") or match.group(
            "suffix_coefficient"
        )
        scale_text = match.group("prefix_scale") or match.group("suffix_scale")
        value = self._scaled_gbp_value(coefficient_text, scale_text)
        if value is None:
            return match.group()
        is_million = scale_text.lower() in {"million", "miliwn"}
        counted = WelshDigitsToWordsNumberNormalizer(
            system=self.system, gender="fem" if is_million else "masc"
        )._spell(value)
        counted = counted.replace("pump miliwn", "pum miliwn").replace(
            "chwech miliwn", "chwe miliwn"
        )
        counted += " o bunnoedd"
        sign = match.group("sign") or match.group("prefix_sign") or ""
        if sign in {"-", "−"}:
            counted = "minws " + counted
        elif sign == "+":
            counted = "plws " + counted
        return counted

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render a technical Welsh reading of scientific notation.

        The canonical form is ``<mantissa> gwaith deg i'r pŵer <exponent>``.
        It is a scoring convention based on sourced Welsh math terminology.
        """
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        mantissa = self._spell(int(integer_digits))
        if fraction_digits:
            mantissa += " pwynt " + " ".join(
                self._spell(int(digit)) for digit in fraction_digits
            )
        if sign in {"-", "−"}:
            mantissa = "minws " + mantissa
        elif sign == "+":
            mantissa = "plws " + mantissa
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "minws " + exponent
        elif exponent_sign == "+":
            exponent = "plws " + exponent
        return f"{mantissa} gwaith deg i'r pŵer {exponent}"

    @staticmethod
    def _ascii_digits(value: str) -> str:
        return "".join(str(unicodedata.decimal(char)) for char in value)

    @classmethod
    def _parse_amount(cls, amount: str) -> tuple[int, str] | None:
        integer, dot, fraction = amount.partition(".")
        groups = integer.split(",")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        integer_digits = cls._ascii_digits("".join(groups))
        fraction_digits = cls._ascii_digits(fraction) if dot else ""
        value = int(integer_digits)
        if value > cls.max_value or len(fraction_digits) > 2:
            return None
        return value, fraction_digits

    @classmethod
    def _parse_euro_amount(cls, amount: str) -> tuple[int, str] | None:
        """Parse euro amounts with sourced decimal point or comma notation."""
        if "." in amount and "," in amount:
            integer, fraction = amount.rsplit(".", 1)
            groups = integer.split(",")
            if (
                not 1 <= len(groups[0]) <= 3
                or any(len(group) != 3 for group in groups[1:])
                or not 1 <= len(fraction) <= 2
            ):
                return None
            try:
                value = int(cls._ascii_digits("".join(groups)))
                fraction_digits = cls._ascii_digits(fraction)
            except (TypeError, ValueError):
                return None
            return (value, fraction_digits) if value <= cls.max_value else None

        if "," in amount:
            groups = amount.split(",")
            if len(groups) > 2:
                if not 1 <= len(groups[0]) <= 3 or any(
                    len(group) != 3 for group in groups[1:]
                ):
                    return None
                integer = "".join(groups)
                fraction = ""
                mark = ""
            elif len(groups) == 2 and len(groups[1]) == 3:
                # In this language, a comma can be either a grouping or a
                # decimal separator; with one three-digit group the value is
                # ambiguous, so do not choose an interpretation.
                return None
            else:
                integer, mark, fraction = amount.partition(",")
        else:
            integer, mark, fraction = amount.partition(".")
        if len(fraction) > 2:
            return None
        if mark and not 1 <= len(fraction) <= 2:
            return None
        try:
            integer_digits = cls._ascii_digits(integer)
            fraction_digits = cls._ascii_digits(fraction) if mark else ""
        except (TypeError, ValueError):
            return None
        value = int(integer_digits)
        if value > cls.max_value:
            return None
        return value, fraction_digits

    @classmethod
    def _parse_ars_amount(cls, amount: str) -> tuple[int, str] | None:
        """Parse explicit Argentine-peso amounts using Welsh decimal syntax."""
        integer, dot, fraction = amount.partition(".")
        groups = integer.split(",")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        if dot and not 1 <= len(fraction) <= 2:
            return None
        integer_digits = cls._ascii_digits("".join(groups))
        fraction_digits = cls._ascii_digits(fraction) if dot else ""
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return None
        value = int(integer_digits)
        return (value, fraction_digits) if value <= cls.max_value else None

    def _replace_ars(self, match: regex.Match[str]) -> str:
        """Render explicitly identified Argentine-peso amounts.

        The Welsh CLDR currency name is ``peso yr Ariannin``. Decimal
        fractions use the normal Welsh mathematical decimal reading, rather
        than claiming an independently sourced Welsh name for the centavo.
        """
        if match.group("sign") and match.group("prefix_sign"):
            return match.group()
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        parsed = self._parse_ars_amount(amount)
        if parsed is None:
            return match.group()
        value, fraction = parsed
        words = self._spell(value)
        if fraction:
            words += " pwynt " + " ".join(self._spell(int(digit)) for digit in fraction)
        sign_value = match.group("sign") or match.group("prefix_sign") or ""
        sign = "minws " if sign_value in {"-", "−"} else "plws " if sign_value else ""
        return f"{sign}{words} peso yr Ariannin"

    def _money_count(self, value: int, noun: str) -> str:
        words = WelshDigitsToWordsNumberNormalizer(
            system=self.system, gender="masc" if noun == "ewro" else "fem"
        )._spell(value)
        if noun == "ewro":
            return f"{words} ewro"
        if noun == "punt":
            if value == 1:
                return "un bunt"
            if value == 2:
                return "dwy bunt"
            if value == 5:
                return "pum punt"
            if value == 6:
                return "chwe phunt"
            if value > 10:
                return f"{words} o bunnoedd"
            return f"{words} punt"
        if noun == "ceiniog" and value == 1:
            return "un geiniog"
        if noun == "ceiniog" and value == 2:
            return "dwy geiniog"
        if noun == "ceiniog" and value == 5:
            return "pum ceiniog"
        if noun == "ceiniog" and value == 6:
            return "chwe cheiniog"
        if noun == "sent":
            return f"{words} sent"
        # Welsh price examples commonly retain singular ceiniog after the
        # amount (including 83p); plural ceiniogau is also attested.
        return f"{words} ceiniog"

    def _replace_eur(self, match: regex.Match[str]) -> str:
        """Expand explicitly marked euro amounts in validated Welsh forms."""
        if match.group("sign") and match.group("prefix_sign"):
            return match.group()
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        parsed = self._parse_euro_amount(amount)
        if parsed is None:
            return match.group()
        euros, fraction = parsed
        parts = []
        sign_value = match.group("sign") or match.group("prefix_sign") or ""
        if sign_value in {"-", "−"}:
            parts.append("minws")
        elif sign_value == "+":
            parts.append("plws")
        if euros or not fraction or not int(fraction):
            parts.append(self._money_count(euros, "ewro"))
        cents = int(fraction.ljust(2, "0")) if fraction else 0
        if cents:
            if euros:
                parts.append("a")
            parts.append(
                "hanner can sent" if cents == 50 else self._money_count(cents, "sent")
            )
        return " ".join(parts)

    def _replace_gbp(self, match: re.Match[str]) -> str:
        if match.group("sign") and match.group("prefix_sign"):
            return match.group()
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        parsed = self._parse_amount(amount)
        if parsed is None:
            return match.group()
        pounds, fraction = parsed
        parts = []
        sign_value = match.group("sign") or match.group("prefix_sign") or ""
        if sign_value in {"-", "−"}:
            parts.append("minws")
        elif sign_value == "+":
            parts.append("plws")
        parts.append(self._money_count(pounds, "punt"))
        pence = int(fraction.ljust(2, "0")) if fraction else 0
        if pence:
            parts.append(self._money_count(pence, "ceiniog"))
        return " ".join(parts)

    def _replace_numeric(self, match: re.Match[str]) -> str:
        integer_text = match.group("integer")
        groups = integer_text.split(",")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return match.group()
        integer_digits = self._ascii_digits("".join(groups))
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return match.group()
        value = int(integer_digits)
        if value > self.max_value:
            return match.group()
        parts = []
        if match.group("sign") in {"-", "−"}:
            parts.append("minws")
        elif match.group("sign") == "+":
            parts.append("plws")
        parts.append(self._spell(value))
        decimal = match.group("decimal")
        if decimal:
            fraction = self._ascii_digits(decimal[1:])
            parts.append("pwynt")
            parts.extend(self._spell(int(digit)) for digit in fraction)
        if match.group("percent"):
            parts.extend(("y", "cant"))
        if not decimal and not match.group("percent") and not match.group("sign"):
            return match.group()
        return " ".join(parts)

    def _replace(self, match: re.Match[str]) -> str:
        token = match.group()
        if len(token) > 1 and token.startswith("0"):
            return token
        value = int(token)
        return self._spell(value) if value <= self.max_value else match.group()

    def _unit(self, value: int, gender: str | None = None) -> str:
        gender = gender or self.gender
        return (
            self._feminine.get(value, self._ones[value])
            if gender == "fem"
            else self._ones[value]
        )

    def _decimal_under_hundred(self, value: int, gender: str | None = None) -> str:
        gender = gender or self.gender
        if value < 10:
            return self._unit(value, gender)
        if value == 10:
            return "deg"
        if value < 20:
            if value == 11:
                return "un deg un"
            return "un deg " + self._unit(value - 10, gender)
        tens, ones = divmod(value, 10)
        head = self._tens[tens]
        return head + (" " + self._unit(ones, gender) if ones else "")

    def _traditional_under_hundred(self, value: int, gender: str | None = None) -> str:
        gender = gender or self.gender
        if value < 10:
            return self._unit(value, gender)
        if value == 10:
            return "deg"
        if value < 20:
            variants = self._traditional_small.get(value)
            if variants:
                for phrase in variants:
                    if gender == "fem":
                        phrase = (
                            phrase.replace("tri ar", "tair ar")
                            .replace("pedwar ar", "pedair ar")
                            .replace("dau ar", "dwy ar")
                        )
                    if gender == "fem" or not phrase.startswith(
                        ("tair ", "pedair ", "dwy ")
                    ):
                        return phrase
            return self._decimal_under_hundred(value, gender)
        if value == 20:
            return "ugain"
        if value < 40:
            lower = value - 20
            if lower == 10:
                return "deg ar hugain"
            return self._traditional_under_hundred(lower, gender) + " ar hugain"
        if value == 40:
            return "deugain"
        if value < 60:
            lower = value - 40
            if lower == 10:
                return "deg a deugain"
            return self._traditional_under_hundred(lower, gender) + " a deugain"
        if value == 60:
            return "trigain"
        if value < 80:
            lower = value - 60
            if lower == 10:
                return "deg a thrigain"
            return self._traditional_under_hundred(lower, gender) + " a thrigain"
        if value == 80:
            return "pedwar ugain"
        lower = value - 80
        if lower == 10:
            return "deg a phedwar ugain"
        return self._traditional_under_hundred(lower, gender) + " a phedwar ugain"

    @staticmethod
    def _and(first: str, rest: str) -> str:
        if rest.startswith(("un", "wyth")):
            return f"{first} ac {rest}"
        return f"{first} a {rest}"

    def _under_thousand(self, value: int, gender: str | None = None) -> str:
        gender = gender or self.gender
        hundreds, remainder = divmod(value, 100)
        parts = []
        if hundreds:
            if hundreds == 1:
                head = "cant"
            else:
                forms = {
                    2: ("dau" if gender != "fem" else "dwy") + " gant",
                    3: ("tri" if gender != "fem" else "tair") + " chant",
                    4: ("pedwar" if gender != "fem" else "pedair") + " cant",
                    5: "pum cant",
                    6: "chwe chant",
                    7: "saith cant",
                    8: "wyth cant",
                    9: "naw cant",
                }
                head = forms[hundreds]
            parts.append(head)
        if remainder:
            if self.system == "vigesimal":
                rest = self._traditional_under_hundred(remainder, gender)
            else:
                rest = self._decimal_under_hundred(remainder, gender)
            if hundreds and (
                remainder < 10
                or remainder in {11, 16, 21, 31, 41, 48, 61, 68, 71, 81, 88, 91}
            ):
                parts.append(self._and("", rest).strip())
            else:
                parts.append(rest)
        return " ".join(parts) if parts else "sero"

    def _spell(self, value: int) -> str:
        if value == 0:
            return "sero"
        if self.system == "vigesimal" and 150 <= value <= 153:
            # Coleg Cymraeg's traditional table explicitly gives these
            # hundred-and-half forms, which differ from the mechanically
            # composed equivalent produced by the general vigesimal rules.
            forms = {
                150: "cant a hanner",
                151: "cant a hanner cant ac un",
                152: "cant a hanner cant a " + self._unit(2),
                153: "cant a hanner cant a "
                + ("thri" if self.gender == "masc" else "thair"),
            }
            return forms[value]
        if self.system == "vigesimal" and value < 100:
            return self._traditional_under_hundred(value)
        if value < 100:
            return self._decimal_under_hundred(value)
        if value < 1_000:
            return self._under_thousand(value)
        parts = []
        for scale, singular, mutated in self._scales:
            count, value = divmod(value, scale)
            if count:
                if count == 1:
                    count_words = ""
                    scale_word = singular
                elif count == 2 and scale in {1_000, 1_000_000}:
                    count_words = "dwy"
                    scale_word = mutated
                elif count == 3 and scale == 1_000:
                    count_words = "tair"
                    scale_word = singular
                elif count == 100 and scale == 1_000:
                    # The sourced Welsh form for 100,000 is ``can mil``.
                    count_words = "can"
                    scale_word = singular
                else:
                    count_gender = "fem" if scale in {1_000, 1_000_000} else "masc"
                    count_words = self._under_thousand(count, count_gender)
                    scale_word = singular
                if count_words:
                    parts.append(count_words)
                parts.append(scale_word)
        if value:
            tail = self._under_thousand(value)
            if parts and value < 100:
                parts[-1] = self._and(parts[-1], tail)
            else:
                parts.append(tail)
        return " ".join(parts)


class WelshWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse sourced Welsh decimal and traditional cardinal expressions.

    The parser accepts both number systems regardless of the configured
    rendering system. It recognizes masculine and feminine forms, while the
    settings remain available for API parity with the paired reverse class.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words class for API metadata.
        max_value: Largest cardinal integer accepted by the parser.
        system: Validated canonical-output system setting.
        gender: Validated canonical-output gender setting.
    """

    digits_to_words_normalizer_class = WelshDigitsToWordsNumberNormalizer
    max_value = WelshDigitsToWordsNumberNormalizer.max_value

    _units = {
        "sero": 0,
        "dim": 0,
        "un": 1,
        "dau": 2,
        "dwy": 2,
        "tri": 3,
        "tair": 3,
        "pedwar": 4,
        "pedair": 4,
        "pump": 5,
        "pum": 5,
        "chwech": 6,
        "chwe": 6,
        "saith": 7,
        "wyth": 8,
        "naw": 9,
    }
    _decimal_tens = {
        ("dau", "ddeg"): 20,
        ("dwy", "ddeg"): 20,
        ("dau", "deg"): 20,
        ("dwy", "deg"): 20,
        ("tri", "deg"): 30,
        ("tair", "deg"): 30,
        ("pedwar", "deg"): 40,
        ("pedair", "deg"): 40,
        ("pum", "deg"): 50,
        ("pump", "deg"): 50,
        ("chwe", "deg"): 60,
        ("chwech", "deg"): 60,
        ("saith", "deg"): 70,
        ("wyth", "deg"): 80,
        ("naw", "deg"): 90,
    }
    _traditional_teens = {
        ("un", "ar", "ddeg"): 11,
        ("deuddeg",): 12,
        ("deuddeng",): 12,
        ("tri", "ar", "ddeg"): 13,
        ("tair", "ar", "ddeg"): 13,
        ("pedwar", "ar", "ddeg"): 14,
        ("pedair", "ar", "ddeg"): 14,
        ("pymtheg",): 15,
        ("pymtheng",): 15,
        ("un", "ar", "bymtheg"): 16,
        ("dau", "ar", "bymtheg"): 17,
        ("dwy", "ar", "bymtheg"): 17,
        ("deunaw",): 18,
        ("tri", "ar", "bymtheg"): 18,
        ("tair", "ar", "bymtheg"): 18,
        ("pedwar", "ar", "bymtheg"): 19,
        ("pedair", "ar", "bymtheg"): 19,
    }
    _hundreds = {
        ("cant",): 100,
        ("dau", "gant"): 200,
        ("dwy", "gant"): 200,
        ("tri", "chant"): 300,
        ("tair", "chant"): 300,
        ("pedwar", "cant"): 400,
        ("pedair", "cant"): 400,
        ("pum", "cant"): 500,
        ("pump", "cant"): 500,
        ("chwe", "chant"): 600,
        ("chwech", "chant"): 600,
        ("saith", "cant"): 700,
        ("wyth", "cant"): 800,
        ("naw", "cant"): 900,
    }
    _scales = {
        "mil": (1_000, "mil"),
        "fil": (1_000, "fil"),
        "miliwn": (1_000_000, "miliwn"),
        "filiwn": (1_000_000, "filiwn"),
        "biliwn": (1_000_000_000, "biliwn"),
        "milfiliwn": (1_000_000_000, "milfiliwn"),
    }
    _number_words = (
        set(_units)
        | {
            "deg",
            "deng",
            "ddeg",
            "ugain",
            "hanner",
            "cant",
            "gant",
            "chant",
            "deuddeg",
            "deuddeng",
            "pymtheg",
            "pymtheng",
            "deunaw",
            "bymtheg",
            "ddeg",
            "hugain",
            "deugain",
            "trigain",
            "thrigain",
            "phedwar",
            "namyn",
            "miliwn",
            "filiwn",
            "biliwn",
            "milfiliwn",
            "mil",
            "fil",
            "can",
        }
        | set(
            _decimal_tens_word for pair in _decimal_tens for _decimal_tens_word in pair
        )
    )
    _connectors = {"ar", "a", "ac", "namyn"}
    _unsupported_context = {
        "minws",
        "plws",
        "pwynt",
        "coma",
        "canran",
        "canrannau",
        "punt",
        "punnoedd",
        "ewro",
        "ceiniog",
        "ceiniogau",
        "doler",
        "doleri",
        "awr",
        "oriau",
        "munud",
        "munudau",
        "eiliad",
        "eiliadau",
        "blwyddyn",
        "flwyddyn",
        "mlynedd",
        "blwydd",
        "dydd",
        "ionawr",
        "chwefror",
        "mawrth",
        "ebrill",
        "mai",
        "mehefin",
        "gorffennaf",
        "awst",
        "medi",
        "hydref",
        "tachwedd",
        "rhagfyr",
        "cyntaf",
        "ail",
        "trydydd",
        "trydedd",
        "pedwerydd",
        "pedwaredd",
        "pumed",
        "chweched",
        "seithfed",
        "wythfed",
        "nawfed",
        "degfed",
    }
    _mutations = {
        "thri": "tri",
        "thair": "tair",
        "phump": "pump",
        "phymtheg": "pymtheg",
        "phedwar": "pedwar",
        "phedair": "pedair",
        "thrigain": "trigain",
    }
    _contextual_mutations = frozenset(_mutations)

    def __init__(self, system: str = "decimal", gender: str = "masc") -> None:
        """Validate the configured output settings while accepting either input system.

        Args:
            system: Canonical-output system, ``decimal`` or ``vigesimal``.
            gender: Canonical-output gender, ``masc`` or ``fem``.
        """
        system_aliases = {"traditional": "vigesimal", "modern": "decimal"}
        self.system = system_aliases.get(system.lower(), system.lower())
        if self.system not in {"decimal", "vigesimal"}:
            raise ValueError("system must be 'decimal' or 'vigesimal'")
        gender_aliases = {"masculine": "masc", "feminine": "fem"}
        self.gender = gender_aliases.get(gender.lower(), gender.lower())
        if self.gender not in {"masc", "fem"}:
            raise ValueError("gender must be 'masc' or 'fem'")

    @classmethod
    def _parse_unit(cls, word: str) -> int | None:
        """Parse a Welsh unit, applying only listed number-word mutations."""
        return cls._units.get(cls._mutations.get(word, word))

    @classmethod
    def _parse_under_hundred(cls, words: tuple[str, ...]) -> int | None:
        """Parse decimal and vigesimal Welsh values below one hundred."""
        words = tuple(cls._mutations.get(word, word) for word in words)
        if words in cls._traditional_teens:
            return cls._traditional_teens[words]
        if len(words) == 1:
            unit = cls._parse_unit(words[0])
            if unit is not None:
                return unit
            if words[0] == "deg":
                return 10
            if words[0] in {"ugain", "deugain", "trigain", "thrigain"}:
                return {"ugain": 20, "deugain": 40, "trigain": 60, "thrigain": 60}[
                    words[0]
                ]
            if words[0] == "deunaw":
                return 18
            return None
        if words in {
            ("pedwar", "ugain"),
            ("pedair", "ugain"),
            ("phedwar", "ugain"),
        }:
            return 80
        if words == ("hanner", "cant"):
            return 50
        if words[:2] == ("hanner", "cant") and len(words) >= 4:
            if words[2] in {"a", "ac"}:
                remainder = cls._parse_under_hundred(words[3:])
                if remainder is not None and 0 < remainder < 10:
                    return 50 + remainder
        if words == ("cant", "namyn", "un"):
            return 99

        if len(words) == 3 and words[:2] == ("un", "deg"):
            unit = cls._parse_unit(words[2])
            return 10 + unit if unit is not None and unit > 0 else None

        for prefix, tens in cls._decimal_tens.items():
            if words[: len(prefix)] == prefix:
                if len(words) == len(prefix):
                    return tens
                if len(words) == len(prefix) + 1:
                    unit = cls._parse_unit(words[-1])
                    if unit is not None and unit > 0:
                        return tens + unit

        for suffix, base in (
            (("ar", "hugain"), 20),
            (("a", "deugain"), 40),
            (("ac", "deugain"), 40),
            (("a", "trigain"), 60),
            (("ac", "trigain"), 60),
            (("a", "thrigain"), 60),
            (("ac", "thrigain"), 60),
            (("a", "phedwar", "ugain"), 80),
            (("ac", "phedwar", "ugain"), 80),
            (("a", "pedwar", "ugain"), 80),
            (("ac", "pedwar", "ugain"), 80),
            (("a", "pedair", "ugain"), 80),
            (("ac", "pedair", "ugain"), 80),
        ):
            if len(words) > len(suffix) and words[-len(suffix) :] == suffix:
                lower = cls._parse_under_hundred(words[: -len(suffix)])
                if lower is not None and 0 < lower < 20:
                    return base + lower

        for base_words, base in (
            (("deugain",), 40),
            (("trigain",), 60),
            (("thrigain",), 60),
            (("pedwar", "ugain"), 80),
            (("pedair", "ugain"), 80),
            (("phedwar", "ugain"), 80),
            (("hanner", "cant"), 50),
        ):
            if words[: len(base_words)] != base_words:
                continue
            remainder = words[len(base_words) :]
            if remainder and remainder[0] in {"a", "ac"}:
                lower = cls._parse_under_hundred(remainder[1:])
                if lower is not None and 0 < lower < 20:
                    return base + lower

        if len(words) == 3 and words[1:] == ("namyn", "un"):
            base = cls._parse_under_hundred((words[0],))
            if base in {20, 40, 60, 80}:
                return base - 1
        return None

    @classmethod
    def _parse_under_thousand(cls, words: tuple[str, ...]) -> int | None:
        """Parse Welsh hundreds with optional linkers and mutation variants."""
        value = cls._parse_under_hundred(words)
        if value is not None:
            return value
        for head, hundreds in sorted(
            cls._hundreds.items(), key=lambda item: -len(item[0])
        ):
            if words[: len(head)] != head:
                continue
            remainder = words[len(head) :]
            if not remainder:
                return hundreds
            if remainder[0] in {"a", "ac"}:
                remainder = remainder[1:]
            if head == ("cant",) and remainder == ("hanner",):
                lower = 50
            else:
                lower = cls._parse_under_hundred(remainder)
            if lower is not None and lower > 0:
                return hundreds + lower
        return None

    @classmethod
    def _parse_below_million(cls, words: tuple[str, ...]) -> int | None:
        """Parse a Welsh number below one million, including thousand groups."""
        if "mil" not in words and "fil" not in words:
            return cls._parse_under_thousand(words)
        scale_index = next(i for i, word in enumerate(words) if word in {"mil", "fil"})
        prefix, suffix = words[:scale_index], words[scale_index + 1 :]
        if prefix == ("can",):
            # Omniglot attests ``can mil`` for 100,000. Keep ``can`` scoped
            # to this scale construction rather than treating it as a general
            # synonym for standalone ``cant``.
            coefficient = 100
        elif prefix == ("deng",):
            # ``deng`` is a contextual form of ``deg``. The cited cardinal
            # table supports it here before ``mil`` (10,000), but not as a
            # free-standing cardinal or as a general coefficient for other
            # scales.
            coefficient = 10
        elif prefix:
            coefficient = cls._parse_under_thousand(prefix)
        else:
            coefficient = 1
        if coefficient is None or coefficient <= 0:
            return None
        if words[scale_index] == "fil" and coefficient != 2:
            return None
        if suffix and suffix[0] in {"a", "ac"}:
            suffix = suffix[1:]
        remainder = cls._parse_under_thousand(suffix) if suffix else 0
        if remainder is None:
            return None
        return coefficient * 1_000 + remainder

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        """Return whether a Welsh word can participate in a cardinal expression."""
        return word not in cls._connectors and (
            word in cls._number_words or cls._parse_unit(word) is not None
        )

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        """Connectors join number phrases but cannot begin one independently."""
        return cls._is_number_word(word)

    @classmethod
    def _accept_number_span_at(cls, words: list[str], start: int) -> bool:
        """Require a larger numeral phrase before accepting mutated forms.

        These mutations are licensed by their Welsh context. The parser can
        recognize them as components of a complete cardinal, but cannot infer
        a missing noun or linker when one appears at the start of a candidate.
        """
        return words[start] not in cls._contextual_mutations

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse a Welsh cardinal using explicit decimal/vigesimal grammar."""
        for zero_index in range(start + 1, len(words)):
            if words[zero_index] not in {"sero", "dim"}:
                continue
            prefix = words[start:zero_index]
            preceding = cls._parse_number_words(prefix, 0)
            if preceding is not None and preceding[1] == len(prefix):
                return None
        if (
            words[start] == "dim"
            and start + 1 < len(words)
            and words[start + 1] not in cls._connectors
            and cls._is_number_word(words[start + 1])
        ):
            # ``dim`` is a zero form and an ordinary negative quantifier. Do
            # not let a malformed adjacent numeral cause a partial conversion.
            return None
        index = start
        total = 0
        previous_scale = cls.max_value + 1
        saw_scale = False
        while index < len(words):
            high_scale_index = next(
                (
                    i
                    for i in range(index, len(words))
                    if words[i] in cls._scales and cls._scales[words[i]][0] > 1_000
                ),
                None,
            )
            if high_scale_index is not None:
                if high_scale_index == index:
                    if index != start:
                        return None
                    coefficient = 1
                    coefficient_words = ()
                else:
                    coefficient_words = tuple(words[index:high_scale_index])
                    coefficient = cls._parse_below_million(coefficient_words)
                if coefficient is None or coefficient <= 0 or coefficient >= 1_000_000:
                    return None
                scale_word = words[high_scale_index]
                scale, _ = cls._scales[scale_word]
                if (
                    scale_word == "filiwn"
                    and coefficient == 2
                    and coefficient_words == ("dau",)
                ):
                    # The feminine mutation of masculine ``biliwn`` is also
                    # ``filiwn``: ``dau filiwn`` means two billion, while
                    # ``dwy filiwn`` means two million.
                    scale = 1_000_000_000
                if (
                    scale >= previous_scale
                    or (scale_word == "filiwn" and coefficient != 2)
                    or (scale_word == "miliwn" and coefficient == 2)
                    or (scale_word == "biliwn" and coefficient_words == ("dwy",))
                ):
                    return None
                total += coefficient * scale
                previous_scale = scale
                saw_scale = True
                index = high_scale_index + 1
                continue

            parsed_end = None
            remainder = None
            for end in range(len(words), index, -1):
                candidate_words = tuple(words[index:end])
                if saw_scale and candidate_words and candidate_words[0] in {"a", "ac"}:
                    candidate_words = candidate_words[1:]
                candidate = cls._parse_below_million(candidate_words)
                if candidate is not None:
                    parsed_end, remainder = end, candidate
                    break
            if parsed_end is None or remainder is None:
                break
            if saw_scale and (remainder == 0 or remainder >= previous_scale):
                return None
            total += remainder
            index = parsed_end
            break

        if index == start or total > cls.max_value:
            return None
        return total, index

    @classmethod
    def _is_valid_number_span(
        cls,
        text: str,
        matches: list[re.Match[str]],
        start: int,
        end: int,
    ) -> bool:
        """Keep Welsh article and count-noun homographs when context is unclear."""
        words = [cls._normalize_word(match.group()) for match in matches[start:end]]
        if words in (["sero"], ["dim"]) and start:
            for previous_start in range(max(0, start - 6), start):
                if any(
                    not cls._is_joinable_gap(
                        text[matches[index].end() : matches[index + 1].start()]
                    )
                    for index in range(previous_start, start - 1)
                ):
                    continue
                preceding_words = [
                    cls._normalize_word(matches[index].group())
                    for index in range(previous_start, start)
                ]
                preceding = cls._parse_number_words(preceding_words, 0)
                if (
                    preceding is not None
                    and preceding[1] == len(preceding_words)
                    and preceding[0] > 0
                ):
                    return False
        if words in (["un"], ["cant"], ["dim"]):
            return False
        prefix = text[: matches[start].start()]
        suffix = text[matches[end - 1].end() :]
        if re.search(r"[$€£¥₹]\s*$", prefix) or re.match(r"\s*%", suffix):
            return False
        context = []
        previous = cls._previous_word_in_sentence(text, matches, start)
        following = cls._following_word_in_sentence(text, matches, end)
        if previous is not None:
            context.append(previous)
        if following is not None:
            context.append(following)
        if any(word in cls._unsupported_context for word in context):
            return False
        if following is not None:
            if following in cls._connectors:
                is_list = (
                    following in {"a", "ac"}
                    and end + 1 < len(matches)
                    and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
                    and cls._normalize_word(matches[end + 1].group()) in cls._units
                )
                if not is_list:
                    return False
            if (
                following in {"a", "ac"}
                and end + 1 < len(matches)
                and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
                and cls._normalize_word(matches[end + 1].group()) == "hanner"
            ):
                return False
        return True
