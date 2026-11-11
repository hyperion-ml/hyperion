"""Vietnamese cardinal numbers with an explicit regional vocabulary choice.

Northern forms use ``nghìn`` and ``linh``; Southern forms use ``ngàn`` and
``lẻ``. Central canonical output uses the attested ``lẻ`` bridge with the
standard ``nghìn`` scale form. The vocabulary and examples follow the
university Vietnamese text, FSI course material, and the documented cardinal
examples here:
https://openbooks.lib.msu.edu/vietnamese/chapter/u3-vocabulary/
https://www.biblio.nhat-nam.ru/Vietnamese_elementary.pdf
https://en.wikipedia.org/wiki/Vietnamese_numerals
https://vncomp.github.io/docs/grammar/numbers
https://english.luatvietnam.vn/law-no-46-2010-qh12-dated-june-29-2010-of-the-national-assembly-on-the-state-bank-of-vietnam-53469-doc1.html
https://openbooks.lib.msu.edu/vietnamese/chapter/u13-culture-notes/
https://vietlingo.com/blog/cracking-academic-vietnamese-terminology-charts-symbols
https://thamvan.mae.gov.vn/Uploads/01082024/ND1.8.%20BC%20DTM%20%20Amphenola%20Xgiga%20-%20BAC%20NINH.pdf
https://static3.luatvietnam.vn/uploaded/LawJudgs/2018/11/27/ban-an-165-2018-kdtm-083806.pdf
https://www.cucthuyloi.gov.vn/tin-dia-phuong/vinh-long-bo-tri-hon-1-5-ty-dong-cap-39831
https://www.angiang.gov.vn/truong-th-h-thcs-binh-son-hai-hoc-sinh-tra-lai-15-trieu-dong-cho-nguoi-danh-roi
https://vncomp.github.io/docs/grammar/numbers
https://www.abs.gov.au/statistics/people/people-and-communities/cultural-diversity-census/latest-release
https://www.sbs.com.au/language/vietnamese/vi/podcast-episode/do-la-den-tien-xu-cung-den-60-nam-su-dung-tien-te-thap-phan-o-uc/7bd4ivlrw
https://www.legislation.gov.au/C1965A00095/2016-10-21/2016-10-21/text/original/epub/OEBPS/document_1/document_1.html
https://unicode.org/cldr/charts/49/summary/vi.html
https://www150.statcan.gc.ca/n1/daily-quotidien/250122/dq250122b-eng.htm
https://hdbank.com.vn/vi/news/detail/tin-tuc-khac/ty-gia-do-canada

Converts cardinal integers through 999,999,999,999 and explicitly marked whole
đồng amounts. Explicit VND amounts with decimal coefficients followed by the
``triệu`` or ``tỷ`` scale are expanded exactly when the result is an integer
đồng amount in range. Currency grouping uses periods. Ordinary decimal đồng
values are preserved because the legal hao/xu subdivisions are not normal
modern spoken currency units and must not be inferred or rounded. Scientific
notation uses the attested reading ``[mantissa] nhân mười mũ [exponent]``.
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

_VIETNAMESE_DIGITS = (
    "không",
    "một",
    "hai",
    "ba",
    "bốn",
    "năm",
    "sáu",
    "bảy",
    "tám",
    "chín",
)
_VIETNAMESE_TENS = (
    "",
    "mười",
    "hai mươi",
    "ba mươi",
    "bốn mươi",
    "năm mươi",
    "sáu mươi",
    "bảy mươi",
    "tám mươi",
    "chín mươi",
)
_VIETNAMESE_DIALECTS = {
    "north": {
        "north",
        "northern",
        "vi-north",
        "vi-northern",
        "vie-vnm-hanoi",
    },
    "south": {
        "south",
        "southern",
        "vi-south",
        "vi-southern",
        "vie-vnm-southern-vietnam",
        "vie-vnm-saigon",
    },
    "central": {
        "central",
        "central-vietnam",
        "vi-central",
        "vi-central-vietnam",
        "vie-vnm-central-vietnam",
    },
}

_USD_INTEGER_TEXT = r"(?:\p{Nd}{1,3}(?:\.\p{Nd}{3})+|\p{Nd}+)"
_USD_AMOUNT_PATTERN = regex.compile(
    rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
    rf"(?P<sign>[+\-−]?)(?:"
    rf"(?P<prefix>USD|US\$)\s*(?P<prefix_amount>{_USD_INTEGER_TEXT}(?:,\p{{Nd}}{{1,2}})?)|"
    rf"(?P<suffix_amount>{_USD_INTEGER_TEXT}(?:,\p{{Nd}}{{1,2}})?)\s*(?P<suffix>USD)"
    rf")"
    rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
    flags=regex.IGNORECASE,
)
_AUD_AMOUNT_PATTERN = regex.compile(
    rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
    rf"(?P<sign>[+\-−]?)(?:"
    rf"(?P<prefix>AUD|A\$)\s*(?P<prefix_amount>{_USD_INTEGER_TEXT}(?:,\p{{Nd}}{{1,2}})?)|"
    rf"(?P<suffix_amount>{_USD_INTEGER_TEXT}(?:,\p{{Nd}}{{1,2}})?)\s*(?P<suffix>AUD)"
    rf")"
    rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
    flags=regex.IGNORECASE,
)
_CAD_AMOUNT_PATTERN = regex.compile(
    rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
    rf"(?P<sign>[+\-−]?)(?:"
    rf"(?P<prefix>CAD|CA\$)\s*(?P<prefix_amount>{_USD_INTEGER_TEXT}(?:,\p{{Nd}}{{1,2}})?)|"
    rf"(?P<suffix_amount>{_USD_INTEGER_TEXT}(?:,\p{{Nd}}{{1,2}})?)\s*(?P<suffix>CAD)"
    rf")"
    rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
    flags=regex.IGNORECASE,
)
_UNSUPPORTED_CAD_CANDIDATE_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?:[+\-−]?(?:CAD|CA\$)\s*[+\-−]?"
    r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|[+\-−]?\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*"
    r"\s*(?:CAD|CA\$))(?![\p{L}\p{M}\p{N}\p{Pc}])",
    flags=regex.IGNORECASE,
)

_VND_SCALED_AMOUNT_NUMBER = (
    r"(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)" r"(?:,\p{Nd}+)?"
)
_VND_SCALED_AMOUNT_PATTERN = regex.compile(
    rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
    rf"(?P<sign_before>[+\-−]?)(?:"
    rf"(?P<prefix>VND|₫|đ)\s*(?P<sign_after>[+\-−]?)\s*"
    rf"(?P<prefix_amount>{_VND_SCALED_AMOUNT_NUMBER})\s*"
    r"(?P<prefix_scale>triệu|tỷ|tỉ)\s*(?:đồng)?|"
    rf"(?P<suffix_amount>{_VND_SCALED_AMOUNT_NUMBER})\s*"
    r"(?P<suffix_scale>triệu|tỷ|tỉ)\s*(?P<suffix_currency>VND|₫|đ|đồng))"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
    flags=regex.IGNORECASE,
)
_UNSUPPORTED_VND_SCALED_CANDIDATE_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
    r"(?P<sign>[+\-−]?)(?:(?:VND|₫|đ)\s*[+\-−]?\s*"
    r"\p{Nd}[\p{Nd}., \u00a0\u202f]*\s*(?:triệu|tỷ|tỉ)\s*(?:đồng)?|"
    r"\p{Nd}[\p{Nd}., \u00a0\u202f]*\s*(?:triệu|tỷ|tỉ)\s*"
    r"(?:VND|₫|đ|đồng)))"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
    flags=regex.IGNORECASE,
)
_ARITHMETIC_CANDIDATE_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
    r"[+\-−]?(?:(?:VND|USD|US\$|₫|đ)\s*[+\-−]?\s*)?"
    r"\p{Nd}+(?:[.,]\p{Nd}+)?"
    r"\s*(?:(?:VND|USD|₫|đ|%|％)|(?:triệu|tỷ|tỉ)(?:\s*đồng)?)?\s*"
    r"(?:\+|−|-|×|x|X|÷|/)\s*"
    r"[+\-−]?(?:(?:VND|USD|US\$|₫|đ)\s*[+\-−]?\s*)?"
    r"\p{Nd}+(?:[.,]\p{Nd}+)?"
    r"\s*(?:(?:VND|USD|₫|đ|%|％)|(?:triệu|tỷ|tỉ)(?:\s*đồng)?)?"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
)


def _normalize_dialect(dialect: str | None) -> str:
    """Validate and canonicalize a Vietnamese number-word dialect."""
    value = "north" if dialect is None else dialect.strip().lower().replace("_", "-")
    for canonical, aliases in _VIETNAMESE_DIALECTS.items():
        if value in aliases:
            return canonical
    raise ValueError(f"unsupported Vietnamese dialect: {dialect!r}")


class VietnameseDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Vietnamese cardinals and explicitly marked VND/USD/AUD amounts.

    Attributes:
        dialect: ``"north"``, ``"south"``, or ``"central"``.
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _digits = _VIETNAMESE_DIGITS
    _tens = _VIETNAMESE_TENS
    _ORDINAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}])thứ\s+"
        r"(?P<value>[+\-−]?\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*"
        r"(?:[eE][+\-−]?\p{Nd}+)?%?)(?P<suffix>[\p{L}\p{M}]*)"
        r"(?!\s+\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _VND_INTEGER_TEXT = r"(?:\p{Nd}{1,3}(?:\.\p{Nd}{3})+|\p{Nd}+)"
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _VND_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign>[+\-−]?)(?:"
        rf"(?P<prefix>VND|₫|đ)\s*(?P<prefix_amount>{_VND_INTEGER_TEXT})|"
        rf"(?P<suffix_amount>{_VND_INTEGER_TEXT})\s*(?P<suffix>VND|₫|đ))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_VND_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"(?:(?P<sign>[+\-−]?)(?:(?:VND|₫|đ)\s*"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*|"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*\s*(?:VND|₫|đ)))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_VND_SCIENTIFIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"(?:VND|₫|đ)\s*[+\-−]?\s*[.,]?\p{Nd}+(?:[.,]\p{Nd}+)?"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^|\*\*)[+\-−]?\p{Nd}+)"
        r"|[+\-−]?[.,]?\p{Nd}+(?:[.,]\p{Nd}+)?"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^|\*\*)[+\-−]?\p{Nd}+)"
        r"\s*(?:VND|₫|đ))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )

    def __init__(self, dialect: str | None = None) -> None:
        """Initialize a regional Vietnamese number policy.

        Args:
            dialect: A region alias such as ``north``, ``south``, ``central``,
                ``vie-vnm-hanoi``, or ``vie-vnm-central-vietnam``. ``None``
                defaults to Northern forms. Central output is a documented
                scoring convention, not a complete Central Vietnamese profile.
        """
        self.dialect = _normalize_dialect(dialect)
        self.thousand = "ngàn" if self.dialect == "south" else "nghìn"
        self.zero_bridge = "linh" if self.dialect == "north" else "lẻ"

    def __call__(self, text: str) -> str:
        """Convert validated Vietnamese cardinal and decimal expressions.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with supported integers, decimals, percentages, and VND
            amounts spelled in Vietnamese.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text, protected_ordinals = self._replace_ordinals(text)
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="phẩy",
            negative_word="âm",
            positive_word="dương",
            percent_words=" phần trăm",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        text = self.restore_protected_numbers(text, protected)
        for index, original in enumerate(protected_ordinals):
            text = text.replace(f"\ue000VIORDINAL{index}\ue001", original)
        return text

    def _replace_ordinals(self, text: str) -> tuple[str, list[str]]:
        """Expand marked Vietnamese ordinals and shield unsupported forms."""
        protected: list[str] = []

        def replace(match: regex.Match[str]) -> str:
            raw = match.group("value")
            suffix = match.group("suffix")
            if suffix or not raw.isdecimal() or (len(raw) > 1 and raw.startswith("0")):
                protected.append(match.group())
                return f"\ue000VIORDINAL{len(protected) - 1}\ue001"
            try:
                value = int(raw)
            except ValueError:
                protected.append(match.group())
                return f"\ue000VIORDINAL{len(protected) - 1}\ue001"
            if not 1 <= value <= self.max_value:
                protected.append(match.group())
                return f"\ue000VIORDINAL{len(protected) - 1}\ue001"
            if value == 1:
                ordinal = "nhất"
            else:
                ordinal = self._spell(value)
                if value == 4 or (value % 10 == 4 and value % 100 >= 20):
                    ordinal = regex.sub(r"bốn$", "tư", ordinal)
            return f"thứ {ordinal}"

        return self._ORDINAL_PATTERN.sub(replace, text), protected

    @classmethod
    def _parse_vnd_amount(cls, amount: str) -> int | None:
        """Parse whole VND amounts with Vietnamese period grouping."""
        groups = amount.split(".")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        try:
            digits = "".join(
                str(unicodedata.decimal(digit)) for digit in amount if digit != "."
            )
        except (TypeError, ValueError):
            return None
        if len(digits) > 1 and digits[0] == "0":
            return None
        value = int(digits)
        return value if value <= cls.max_value else None

    @classmethod
    def _parse_scaled_vnd_amount(
        cls, match: regex.Match[str]
    ) -> tuple[int, str] | None:
        """Parse one explicitly marked scaled VND amount exactly."""
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        scale_word = match.group("prefix_scale") or match.group("suffix_scale")
        integer_text, decimal_mark, fraction = amount.partition(",")
        separators = {char for char in integer_text if char in ". \u00a0\u202f"}
        if len(separators) > 1:
            return None
        groups = regex.split(r"[. \u00a0\u202f]", integer_text)
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        try:
            integer_digits = "".join(
                str(unicodedata.decimal(char)) for char in "".join(groups)
            )
            fraction_digits = "".join(
                str(unicodedata.decimal(char)) for char in fraction
            )
            if len(integer_digits) > 12 or (
                len(integer_digits) > 1 and integer_digits.startswith("0")
            ):
                return None
            coefficient_numerator = int(integer_digits + fraction_digits)
            multiplier = (
                1_000_000 if scale_word.casefold() == "triệu" else 1_000_000_000
            )
            denominator = 10 ** len(fraction_digits) if decimal_mark else 1
            scaled_numerator = coefficient_numerator * multiplier
            if scaled_numerator % denominator:
                return None
            value = scaled_numerator // denominator
        except (TypeError, ValueError):
            return None
        if value > cls.max_value:
            return None
        sign = match.group("sign_before") or match.group("sign_after") or ""
        return value, sign

    @classmethod
    def _is_supported_scaled_vnd_amount(cls, token: str) -> bool:
        """Check an explicitly marked scaled VND amount."""
        match = _VND_SCALED_AMOUNT_PATTERN.fullmatch(token)
        return match is not None and cls._parse_scaled_vnd_amount(match) is not None

    def _replace_scaled_vnd_amounts(self, text: str) -> str:
        """Expand explicit ``triệu``/``tỷ`` VND amounts without rounding."""

        def replace(match: regex.Match[str]) -> str:
            parsed = self._parse_scaled_vnd_amount(match)
            if parsed is None:
                return match.group()
            value, sign = parsed
            words = f"{self._spell(value)} đồng"
            if sign in {"-", "−"}:
                return f"âm {words}"
            return f"dương {words}" if sign == "+" else words

        return _VND_SCALED_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _parse_usd_amount(cls, amount: str) -> tuple[int, int] | None:
        """Parse Vietnamese-grouped USD as exact dollars and cents."""
        integer, separator, fraction = amount.partition(",")
        groups = integer.split(".")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        try:
            digits = "".join(
                str(unicodedata.decimal(digit)) for digit in integer if digit != "."
            )
            cents = (
                int("".join(str(unicodedata.decimal(digit)) for digit in fraction))
                if separator
                else 0
            )
        except (TypeError, ValueError):
            return None
        if len(digits) > 1 and digits.startswith("0"):
            return None
        dollars = int(digits)
        if dollars > cls.max_value:
            return None
        if separator:
            cents *= 10 if len(fraction) == 1 else 1
        return dollars, cents

    @classmethod
    def _is_supported_vnd_amount(cls, token: str) -> bool:
        """Check a whole đồng amount against explicit VND syntax."""
        match = cls._VND_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_vnd_amount(amount) is not None

    @classmethod
    def _is_supported_usd_amount(cls, token: str) -> bool:
        """Check an explicitly marked USD amount and its Vietnamese grouping."""
        match = _USD_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_usd_amount(amount) is not None

    @classmethod
    def _is_supported_aud_amount(cls, token: str) -> bool:
        """Check an explicitly marked Australian-dollar amount."""
        match = _AUD_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_usd_amount(amount) is not None

    @classmethod
    def _is_supported_cad_amount(cls, token: str) -> bool:
        """Check an explicitly marked Canadian-dollar amount."""
        match = _CAD_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_usd_amount(amount) is not None

    def _replace_vnd_amounts(self, text: str) -> str:
        """Render explicitly marked whole VND amounts in Vietnamese words."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_vnd_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value = self._parse_vnd_amount(amount)
            sign = match.group("sign")
            words = self._spell(value)
            if sign in {"-", "−"}:
                return f"âm {words} đồng"
            if sign == "+":
                return f"dương {words} đồng"
            return f"{words} đồng"

        return self._VND_AMOUNT_PATTERN.sub(replace, text)

    def _replace_usd_amounts(self, text: str) -> str:
        """Render explicit USD amounts using sourced Vietnamese money terms."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_usd_amount(token):
                return token
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            dollars, cents = self._parse_usd_amount(amount)
            # Keep generated output lowercase like the surrounding normalized
            # text; Vietnamese sources capitalize ``Mỹ`` as a proper name.
            words = f"{self._spell(dollars)} đô la mỹ"
            if cents:
                words += f" và {self._spell(cents)} cent"
            if match.group("sign") in {"-", "−"}:
                words = "âm " + words
            elif match.group("sign") == "+":
                words = "dương " + words
            return words

        return _USD_AMOUNT_PATTERN.sub(replace, text)

    def _replace_aud_amounts(self, text: str) -> str:
        """Render explicitly marked AUD amounts in Vietnamese."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_aud_amount(token):
                return token
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            dollars, cents = self._parse_usd_amount(amount)
            words = f"{self._spell(dollars)} đô la úc"
            if cents:
                words += f" và {self._spell(cents)} cent"
            if match.group("sign") in {"-", "−"}:
                words = "âm " + words
            elif match.group("sign") == "+":
                words = "dương " + words
            return words

        return _AUD_AMOUNT_PATTERN.sub(replace, text)

    def _replace_cad_amounts(self, text: str) -> str:
        """Render explicit CAD/CA$ amounts using CLDR Vietnamese terminology."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_cad_amount(token):
                return token
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            dollars, cents = self._parse_usd_amount(amount)
            words = f"{self._spell(dollars)} đô la canada"
            if cents:
                words += f" và {self._spell(cents)} cent"
            if match.group("sign") in {"-", "−"}:
                words = "âm " + words
            elif match.group("sign") == "+":
                words = "dương " + words
            return words

        return _CAD_AMOUNT_PATTERN.sub(replace, text)

    def protect_unsupported_numbers(self, text: str) -> tuple[str, list[str]]:
        """Convert supported currencies and shield unsupported expressions."""
        additional_pattern = regex.compile(
            rf"(?:{_ARITHMETIC_CANDIDATE_PATTERN.pattern}|"
            rf"{self._UNSUPPORTED_VND_PATTERN.pattern}|"
            rf"{self._UNSUPPORTED_VND_SCIENTIFIC_PATTERN.pattern}|"
            rf"{_UNSUPPORTED_VND_SCALED_CANDIDATE_PATTERN.pattern}|"
            rf"{_UNSUPPORTED_CAD_CANDIDATE_PATTERN.pattern})",
            flags=_ARITHMETIC_CANDIDATE_PATTERN.flags
            | self._UNSUPPORTED_VND_PATTERN.flags
            | self._UNSUPPORTED_VND_SCIENTIFIC_PATTERN.flags
            | _UNSUPPORTED_VND_SCALED_CANDIDATE_PATTERN.flags
            | _UNSUPPORTED_CAD_CANDIDATE_PATTERN.flags,
        )
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=additional_pattern,
        )
        text = self._replace_usd_amounts(text)
        text = self._replace_aud_amounts(text)
        text = self._replace_cad_amounts(text)
        text = self._replace_scaled_vnd_amounts(text)
        text = self._replace_vnd_amounts(text)
        return text, protected

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Check full Vietnamese decimal, percentage, or explicit VND syntax."""
        if cls._is_supported_scaled_vnd_amount(token):
            return True
        if cls._is_supported_vnd_amount(token):
            return True
        if cls._is_supported_usd_amount(token):
            return True
        if cls._is_supported_aud_amount(token):
            return True
        if cls._is_supported_cad_amount(token):
            return True
        if cls._is_supported_scientific_percentage(token):
            return True
        if cls._scientific_components(token) is not None:
            return True
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(",",),
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=False,
            allow_positive_sign=True,
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Vietnamese scientific notation without evaluating its power."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render scientific notation using Vietnamese ``nhân mười mũ``."""
        return self._render_scientific_token(match.group())

    def _render_scientific_token(self, token: str) -> str:
        """Render scientific notation without an attached percent marker."""
        parts = self._scientific_components(token)
        if parts is None:
            return token
        sign, integer, fraction, exponent_sign, exponent = parts
        mantissa = integer + ("," + fraction if fraction else "")
        mantissa_words = BaseNumberNormalizer._replace_decimal_percent_expressions(
            mantissa,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="phẩy",
            negative_word="",
            percent_words="",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        if sign in {"-", "−"}:
            mantissa_words = "âm " + mantissa_words
        elif sign == "+":
            mantissa_words = "dương " + mantissa_words
        exponent_words = self._spell(int(exponent))
        if exponent_sign in {"-", "−"}:
            exponent_words = "âm " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "dương " + exponent_words
        return f"{mantissa_words} nhân mười mũ {exponent_words}"

    @classmethod
    def _is_supported_scientific_percentage(cls, token: str) -> bool:
        """Validate a scientific percentage using Vietnamese numeric syntax."""
        match = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
        return (
            match is not None
            and cls._scientific_components(match.group("number")) is not None
        )

    def _replace_scientific_percentages(self, text: str) -> str:
        """Append the standard Vietnamese ``phần trăm`` phrase."""
        return BaseNumberNormalizer._replace_scientific_percent_expressions(
            text,
            self._is_supported_scientific_percentage,
            self._render_scientific_token,
            " phần trăm",
        )

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_thousand(self, value: int, full: bool = False) -> str:
        hundreds, remainder = divmod(value, 100)
        if not hundreds:
            if not full:
                return self._under_hundred(remainder)
            if remainder == 0:
                return "không trăm"
            if remainder < 10:
                return f"{self.zero_bridge} {self._digits[remainder]}"
            return f"không trăm {self._under_hundred(remainder)}"
        prefix = f"{self._digits[hundreds]} trăm"
        if remainder == 0:
            return prefix
        if remainder < 10:
            return f"{prefix} {self.zero_bridge} {self._digits[remainder]}"
        return f"{prefix} {self._under_hundred(remainder)}"

    def _under_hundred(self, value: int) -> str:
        if value < 10:
            return self._digits[value]
        if value < 20:
            unit = value - 10
            if unit == 0:
                return "mười"
            ending = "lăm" if unit == 5 else self._digits[unit]
            return f"mười {ending}"
        tens, units = divmod(value, 10)
        prefix = self._tens[tens]
        if units == 0:
            return prefix
        if units == 1:
            unit_word = "mốt"
        elif units == 5:
            unit_word = "lăm"
        else:
            unit_word = self._digits[units]
        return f"{prefix} {unit_word}"

    def _spell(self, value: int) -> str:
        if value < 1000:
            return self._under_thousand(value)
        groups = ((1_000_000_000, "tỷ"), (1_000_000, "triệu"), (1000, self.thousand))
        parts: list[str] = []
        remainder = value
        for scale, name in groups:
            quotient, remainder = divmod(remainder, scale)
            if quotient:
                parts.extend((self._under_thousand(quotient), name))
        if remainder:
            if value < 1_000_000 and parts and remainder < 100:
                parts.append(self._under_thousand(remainder, full=True))
            elif parts and remainder < 100:
                parts.extend((self.zero_bridge, self._under_thousand(remainder)))
            elif parts and remainder < 1000:
                parts.append(self._under_thousand(remainder, full=True))
            else:
                parts.append(self._under_thousand(remainder))
        return " ".join(parts)


class VietnameseWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert Vietnamese cardinal expressions to digits.

    Attributes:
    dialect: Configured output variant; either region's input forms parse.
    digits_to_words_normalizer_class: Paired digit-to-words converter.
    max_value: Largest cardinal integer accepted by this parser.
    """

    digits_to_words_normalizer_class = VietnameseDigitsToWordsNumberNormalizer
    max_value = VietnameseDigitsToWordsNumberNormalizer.max_value
    _DIGIT_VALUES = {word: value for value, word in enumerate(_VIETNAMESE_DIGITS)}
    _SCALES = {
        "nghìn": 1_000,
        "ngàn": 1_000,
        # ``vạn`` is a documented ten-thousand grouping in some Vietnamese
        # materials. Accept it as input while keeping reverse output in the
        # configured nghìn/ngàn convention.
        "vạn": 10_000,
        "triệu": 1_000_000,
        "tỷ": 1_000_000_000,
    }
    _BRIDGES = {"linh", "lẻ"}
    _NUMBER_WORDS = (
        set(_DIGIT_VALUES)
        | set(_SCALES)
        | {"trăm", "mươi", "mười", "lăm", "mốt", "tư"}
        | _BRIDGES
    )
    _unsupported_number_prefix_words = frozenset(
        {
            "âm",
            "trừ",
            "cộng",
            "thứ",
            "ngày",
            "tháng",
            "năm",
            "lúc",
            "vào",
            "giờ",
            "phút",
            "giây",
            "phẩy",
            "chấm",
            "phần",
        }
    )
    _unsupported_number_context_words = frozenset(
        {
            "phẩy",
            "chấm",
            "phần",
            "trăm",
            "đồng",
            "đô",
            "usd",
            "eur",
            "euro",
            "ngày",
            "tháng",
            "giờ",
            "phút",
            "giây",
            "nay",
            "qua",
            "ngoái",
            "sau",
            "tới",
        }
    )

    def __init__(self, dialect: str | None = None) -> None:
        """Initialize the forward parser with an explicit regional setting.

        Args:
            dialect: A supported regional alias. Input forms from all supported
                regions are recognized independently.
        """
        self.dialect = _normalize_dialect(dialect)

    @classmethod
    def _accept_number_span_at(cls, words: list[str], start: int) -> bool:
        return True

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        if words[start:end] == ["năm"] and end == len(words):
            previous_gap = (
                text[matches[start - 1].end() : matches[start].start()]
                if start > 0
                else ""
            )
            if not any(separator in previous_gap for separator in ",;、"):
                # An isolated final ``năm`` remains ambiguous between 5 and
                # “year”. Comma-separated list items are numeric by context.
                return False
        if (
            words[start] == "năm"
            and start > 0
            and words[start - 1] in cls._NUMBER_WORDS
            and text[matches[start - 1].end() : matches[start].start()].isspace()
        ):
            # After a cardinal, ``năm`` is the year unit. The gap check keeps
            # comma-separated independent numbers such as ``hai, năm`` valid.
            return False
        return super()._accept_number_span_in_text(text, matches, words, start, end)

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        word = words[start]
        if word == "mười":
            if start + 1 == len(words):
                return 10, start + 1
            unit_word = words[start + 1]
            if unit_word == "lăm":
                return 15, start + 2
            if unit_word == "năm":
                # Here ``năm`` is a year unit after ten, not a spelling of
                # fifteen (which is ``mười lăm``).
                return 10, start + 1
            unit = cls._DIGIT_VALUES.get(unit_word)
            if unit is not None and unit > 0:
                return 10 + unit, start + 2
            if unit is None:
                return 10, start + 1
            return None

        if start + 1 < len(words) and words[start + 1] == "mươi":
            tens_digit = cls._DIGIT_VALUES.get(word)
            if tens_digit is None or not 2 <= tens_digit <= 9:
                return None
            value, end = tens_digit * 10, start + 2
            if end < len(words):
                unit_word = words[end]
                # After tens, ``năm`` is the year unit; five is ``lăm``.
                if unit_word == "năm":
                    return value, end
                unit = cls._DIGIT_VALUES.get(unit_word)
                if unit is None:
                    unit = {"mốt": 1, "tư": 4, "lăm": 5}.get(unit_word)
                if unit is not None and unit > 0:
                    return value + unit, end + 1
            return value, end

        unit = cls._DIGIT_VALUES.get(word)
        return None if unit is None else (unit, start + 1)

    @classmethod
    def _parse_under_thousand(
        cls,
        words: list[str],
        start: int,
        *,
        allow_full: bool = False,
        allow_leading_bridge: bool = False,
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None

        if (
            words[start] == "không"
            and start + 1 < len(words)
            and words[start + 1] == "trăm"
        ):
            if not allow_full:
                return None
            remainder_start = start + 2
            if remainder_start >= len(words):
                return None
            if words[remainder_start] in cls._BRIDGES:
                unit = (
                    cls._DIGIT_VALUES.get(words[remainder_start + 1])
                    if remainder_start + 1 < len(words)
                    else None
                )
                if unit is None or unit == 0:
                    return None
                return unit, remainder_start + 2
            remainder = cls._parse_under_hundred(words, remainder_start)
            if remainder is None or remainder[0] < 10:
                return None
            return remainder

        if (
            start + 1 < len(words)
            and words[start + 1] == "trăm"
            and cls._DIGIT_VALUES.get(words[start]) in range(1, 10)
        ):
            value = cls._DIGIT_VALUES[words[start]] * 100
            end = start + 2
            if end >= len(words):
                return value, end
            if words[end] in cls._BRIDGES:
                unit = (
                    cls._DIGIT_VALUES.get(words[end + 1])
                    if end + 1 < len(words)
                    else None
                )
                if unit is None or unit == 0:
                    return None
                return value + unit, end + 2
            remainder = cls._parse_under_hundred(words, end)
            if remainder is None and (
                words[end] in cls._SCALES or words[end] not in cls._NUMBER_WORDS
            ):
                # Let the caller consume a following scale (``một trăm
                # nghìn``) and let ordinary counted text follow a complete
                # hundred (``một trăm người``). A recognized number word that
                # cannot form a valid remainder still makes the expression
                # malformed, so do not partially normalize it.
                return value, end
            if remainder is not None and remainder[0] < 10:
                # A zero tens place is written with linh/lẻ (e.g. 207), not
                # by concatenating the unit directly after trăm.
                return None
            return None if remainder is None else (value + remainder[0], remainder[1])

        if allow_leading_bridge and words[start] in cls._BRIDGES:
            unit = (
                cls._DIGIT_VALUES.get(words[start + 1])
                if start + 1 < len(words)
                else None
            )
            if unit is not None and unit > 0:
                return unit, start + 2
        return cls._parse_under_hundred(words, start)

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        total = 0
        last_scale = float("inf")
        position = start
        has_scale = False
        while position < len(words):
            group_start = position
            group = cls._parse_under_thousand(
                words,
                position,
                allow_full=has_scale,
                allow_leading_bridge=has_scale,
            )
            if group is None:
                return None
            value, end = group
            if end < len(words) and words[end] in cls._SCALES:
                scale = cls._SCALES[words[end]]
                if value == 0 or scale >= last_scale:
                    return None
                total += value * scale
                last_scale = scale
                position = end + 1
                has_scale = True
                if position == len(words):
                    return total, position
                continue
            if has_scale and value < 10 and words[group_start] not in cls._BRIDGES:
                return None
            if (
                has_scale
                and 10 <= value < 100
                and words[group_start : group_start + 2]
                != [
                    "không",
                    "trăm",
                ]
            ):
                return None
            return total + value, end
        return None

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._NUMBER_WORDS

    @classmethod
    def _is_number_boundary(cls, words: list[str], start: int, end: int) -> bool:
        # A trailing ``năm`` is the duration unit “year” after a cardinal,
        # rather than another component of the number (25 is ``hai mươi lăm``).
        return end < len(words) and words[end] == "năm"

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        suffix = text[matches[end - 1].end() :].lstrip()
        if suffix[:1].isdigit():
            return False
        return True
