"""Indonesian cardinals and explicit rupiah amounts.

References:
https://elon.io/grammar/indonesian/numbers/large-cardinals
https://www.livelingua.com/dli/Indonesian/student%20manuals/DLI%20Indonesian%20-%20M2L2.pdf
https://ejaan.kemendikdasmen.go.id/eyd/penulisan-kata/angka-dan-bilangan/
https://balaibahasaprovinsimaluku.kemendikdasmen.go.id/2018/11/nol-atau-kosong/
https://peraturan.bpk.go.id/Download/28597/UU%207%20Tahun%202011.pdf
https://repositori.kemendikdasmen.go.id/35912/1/Bahasa_Indonesia_BG_KLS_IV_Rev.pdf
https://www.bi.go.id/id/publikasi/laporan/lpp/Documents/Laporan%20Perekonomian%20Provinsi%20Sumatera%20Barat%20Mei%202020.pdf
https://unicode.org/cldr/charts/49/summary/id.html
https://repository.uinsaizu.ac.id/29490/1/Prosiding%20151.pdf
https://www.antaranews.com/berita/5592797/uae-buka-500-lowongan-pekerja-indonesia-siap-isi-sektor-hospitality
https://u.ae/en/information-and-services/finance-and-investment/the-uae-national-currency
https://www.qcb.gov.qa/LegislationFilesLaws/%D8%A7%D9%84%D9%86%D8%B5%20%D8%A7%D9%84%D8%A5%D9%86%D8%AC%D9%84%D9%8A%D8%B2%D9%8A%20%D8%A7%D9%84%D9%85%D8%B9%D8%AA%D9%85%D8%AF%20%D9%84%D9%82%D8%A7%D9%86%D9%88%D9%86%20%D8%B1%D9%82%D9%85%2013%20%D9%84%D8%B3%D9%86%D8%A9%202012%20%D8%A8%D8%A5%D8%B5%D8%AF%D8%A7%D8%B1%20%D9%82%D8%A7%D9%86%D9%88%D9%86%20%D9%85%D8%B5%D8%B1%D9%81%20%D9%82%D8%B7%D8%B1%20%D8%A7%D9%84%D9%85%D8%B1%D9%83%D8%B2%D9%8A%20%D9%88%D8%AA%D9%86%D8%B8%D9%8A%D9%85%20%D8%A7%D9%84%D9%85%D8%A4%D8%B3%D8%B3%D8%A7%D8%AA%20%D8%A7%D9%84%D9%85%D8%A7%D9%84%D9%8A%D8%A9.pdf
https://rulebook.sama.gov.sa/en/entiresection/1429
https://www.qcb.gov.qa/LegislationFilesLaws/%D8%A7%D9%84%D9%86%D8%B5%20%D8%A7%D9%84%D8%A5%D9%86%D8%AC%D9%84%D9%8A%D8%B2%D9%8A%20%D8%A7%D9%84%D9%85%D8%B9%D8%AA%D9%85%D8%AF%20%D9%84%D9%82%D8%A7%D9%86%D9%88%D9%86%20%D8%B1%D9%82%D9%85%2013%20%D9%84%D8%B3%D9%86%D8%A9%202012%20%D8%A8%D8%A5%D8%B5%D8%AF%D8%A7%D8%B1%20%D9%82%D8%A7%D9%86%D9%88%D9%86%20%D9%85%D8%B5%D8%B1%D9%81%20%D9%82%D8%B7%D8%B1%20%D8%A7%D9%84%D9%85%D8%B1%D9%83%D8%B2%D9%8A%20%D9%88%D8%AA%D9%86%D8%B8%D9%8A%D9%85%20%D8%A7%D9%84%D9%85%D8%A4%D8%B3%D8%B3%D8%A7%D8%AA%20%D8%A7%D9%84%D9%85%D8%A7%D9%84%D9%8A%D8%A9.pdf
https://www.kemlu.go.id/muscat/pelayanan-perwakilan/surat-keterangan-cuti
https://cbo.gov.om/Pages/Currency.aspx
https://www.babypips.com/id/forexpedia/oman-rials
https://www.bancocentral.tl/about/inst/
https://www.kemendikdasmen.go.id/en/news_search/4303-the-indonesian-embassy-in-dili-conducts-a-trial-of-developing-an-indonesian-language-curriculum-for-schools-in-timor-leste
https://studyres.com/doc/7895384/peace-corps-tetun-language

Supports nonnegative cardinal integers through 999,999,999,999 and explicitly
marked rupiah amounts using ``Rp`` or ``IDR``. Explicit MYR, BND, SGD, USD,
AED, QAR, SAR, and OMR amounts use Indonesian currency names. USD accepts
``USD`` and ``US$``; the bare dollar sign remains ambiguous.
EYD V period grouping and comma decimals are used for monetary values; regional
amounts support up to two fractional digits with their currency-specific minor-unit
names (``sen``, ``fils``, ``dirham``, or ``halalah``), while OMR supports three
fractional digits as ``baisa``, without rounding. Scaled ``Rp``/``IDR`` forms accept
``ribu``, ``juta``, ``miliar``, and ``triliun`` and are expanded exactly when
the result is within the supported cardinal range. Ordinary decimals use comma
notation and digitwise fractional reading; negative and explicitly positive
numbers use ``negatif`` and ``positif`` respectively, and percentages use
``persen``. Scientific notation is rendered as ``kali sepuluh pangkat`` while
preserving the exponent. Other non-cardinal expressions are preserved.
Scientific percentages compose this scientific readout with the ``persen``
suffix without evaluating the exponent. Currency-attached scientific
percentages remain unchanged.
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

_INDONESIAN_UNITS = (
    "nol",
    "satu",
    "dua",
    "tiga",
    "empat",
    "lima",
    "enam",
    "tujuh",
    "delapan",
    "sembilan",
)

_INDONESIAN_REGIONAL_CURRENCY_NAMES = {
    "MYR": "ringgit Malaysia",
    "BND": "dolar Brunei",
    "SGD": "dolar Singapura",
    "USD": "dolar AS",
    "AED": "dirham Uni Emirat Arab",
    "QAR": "rial Qatar",
    "SAR": "riyal Arab Saudi",
}

_INDONESIAN_REGIONAL_MINOR_UNIT_NAMES = {
    "MYR": "sen",
    "BND": "sen",
    "SGD": "sen",
    "USD": "sen",
    "AED": "fils",
    "QAR": "dirham",
    "SAR": "halalah",
}

_INDONESIAN_OMR_NUMBER_TEXT = (
    r"(?:\p{Nd}{1,3}(?:\.\p{Nd}{3})+|\p{Nd}+)" r"(?:,\p{Nd}{1,3})?"
)


class IndonesianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Indonesian cardinal integers and explicit rupiah amounts.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _units = _INDONESIAN_UNITS
    _IDR_NUMBER_TEXT = r"(?:\p{Nd}{1,3}(?:\.\p{Nd}{3})+|\p{Nd}+)(?:,\p{Nd}{1,2})?"
    _IDR_SCALE_TEXT = r"ribu|juta|miliar|triliun"
    _IDR_SCALE_VALUES = {
        "ribu": 1_000,
        "juta": 1_000_000,
        "miliar": 1_000_000_000,
        "triliun": 1_000_000_000_000,
    }
    _IDR_SCALED_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign_before>[+\-−]?)(?P<prefix>Rp|IDR)\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<amount>{_IDR_NUMBER_TEXT})\s*"
        rf"(?P<scale>{_IDR_SCALE_TEXT})(?:\s+rupiah)?"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_IDR_SCALED_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"[+\-−]?(?:Rp|IDR)\s*[+\-−]?\s*"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*\s*"
        rf"(?:{_IDR_SCALE_TEXT})[\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]*",
        flags=regex.IGNORECASE,
    )
    _IDR_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign_before>[+\-−]?)(?:"
        rf"(?P<prefix>Rp|IDR)\s*(?P<sign_after>[+\-−]?)\s*"
        rf"(?P<prefix_amount>{_IDR_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_IDR_NUMBER_TEXT})\s*(?P<suffix>IDR))"
        rf"(?!\s*(?:{_IDR_SCALE_TEXT}))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _REGIONAL_CURRENCY_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>MYR|BND|SGD|USD|US\$|AED|QAR|SAR)\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_IDR_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_IDR_NUMBER_TEXT})\s*(?P<suffix>MYR|BND|SGD|USD|US\$|AED|QAR|SAR))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _OMR_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>OMR)\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_INDONESIAN_OMR_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_INDONESIAN_OMR_NUMBER_TEXT})\s*(?P<suffix>OMR))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_REGIONAL_CURRENCY_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"(?:(?P<sign>[+\-−]?)(?:(?:MYR|BND|SGD|USD|US\$|AED|QAR|SAR|OMR)\s*[+\-−]?\s*"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*|"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*\s*(?:MYR|BND|SGD|USD|US\$|AED|QAR|SAR|OMR)))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_IDR_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"(?:(?P<sign>[+\-−]?)(?:(?:Rp|IDR)\s*[+\-−]?\s*"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*|"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*\s*IDR))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _SCIENTIFIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<mantissa>[+\-−]?(?:\p{Nd}+(?:[.,]\p{Nd}+)?|[.,]\p{Nd}+))"
        r"(?:[eE](?P<e_sign>[+\-−]?)(?P<e_exp>\p{Nd}+)|"
        r"\s*(?:[xX×*·⋅])\s*10(?:\^\s*(?P<p_sign>[+\-−]?)"
        r"(?P<p_exp>\p{Nd}+)|(?P<sup_sign>[⁺⁻]?)(?P<sup_exp>"
        r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+)))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}%‰٪\p{Sc}])"
    )
    _SCIENTIFIC_PERCENT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<number>[+\-−]?(?:\p{Nd}+(?:[.,]\p{Nd}+)?|[.,]\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*(?:[xX×*·⋅])\s*10"
        r"(?:\^\s*[+\-−]?\p{Nd}+|[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)))"
        r"\s*[%％](?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+\-−]\p{Nd})"
    )
    _CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:(?:Rp|IDR|OMR|MYR|BND|SGD|"
        r"USD|US\$|AED|QAR|SAR)\s*[+\-−]?\s*"
        r"[+\-−]?(?:\p{Nd}+(?:[.,]\p{Nd}+)?|[.,]\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*(?:[xX×*·⋅])\s*10"
        r"(?:\^\s*[+\-−]?\p{Nd}+|[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))\s*[%％]|"
        r"[+\-−]?(?:\p{Nd}+(?:[.,]\p{Nd}+)?|[.,]\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*(?:[xX×*·⋅])\s*10"
        r"(?:\^\s*[+\-−]?\p{Nd}+|[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))\s*[%％]\s*"
        r"(?:Rp|IDR|OMR|MYR|BND|SGD|USD|US\$|AED|QAR|SAR))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_SCIENTIFIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?(?:\p{Nd}+(?:[.,]\p{Nd}+)?|[.,]\p{Nd}+)"
        r"(?:[eE][+\-−]?|\s*(?:[xX×*·⋅])\s*10\^\s*[+\-−]?)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}+\-−])"
    )
    _ORDINAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])ke-(?P<value>\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}\-])",
        flags=regex.IGNORECASE,
    )
    _SUPERSCRIPT_DIGITS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
    _ARITHMETIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])[+\-−]?\p{Nd}+"
        r"(?:[,.]\p{Nd}+)?"
        r"\s*\+\s*[+\-−]?\p{Nd}+(?:[,.]\p{Nd}+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _CURRENCY_ARITHMETIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"[+\-−]?\s*(?:Rp|IDR|OMR|MYR|BND|SGD|USD|US\$|AED|QAR|SAR)"
        r"\s*[+\-−]?\s*\p{Nd}+(?:[.,]\p{Nd}+)*"
        r"(?:\s*(?:ribu|juta|miliar|triliun))?\s*[+\-−]\s*"
        r"\p{Nd}+(?:[.,]\p{Nd}+)*|"
        r"[+\-−]?\s*\p{Nd}+(?:[.,]\p{Nd}+)*\s*[+\-−]\s*"
        r"\p{Nd}+(?:[.,]\p{Nd}+)*"
        r"(?:\s*(?:ribu|juta|miliar|triliun))?\s*"
        r"(?:Rp|IDR|OMR|MYR|BND|SGD|USD|US\$|AED|QAR|SAR))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )

    def __call__(self, text: str) -> str:
        """Convert supported Indonesian numeric expressions in text.

        Args:
            text: Text containing integer tokens.

        Returns:
            Text with supported cardinals, decimals, percentages, and coded
            currency amounts spelled in Indonesian.
        """
        text, arithmetic_protected = BaseNumberNormalizer.protect_pattern_matches(
            text, self._CURRENCY_ARITHMETIC_PATTERN
        )
        text, protected = self.protect_unsupported_numbers(text)
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = self._replace_ordinal_expressions(text)
        text = self._replace_scientific_percentages(text)
        text = self._replace_scientific_expressions(text)
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="koma",
            negative_word="negatif",
            positive_word="positif",
            percent_words=" persen",
            grouping_separators=(".",),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _parse_idr_amount(
        cls, amount: str, max_fraction_digits: int = 2
    ) -> tuple[int, str | None] | None:
        """Parse Indonesian period-grouped, comma-decimal currency notation."""
        integer_text, decimal_mark, fraction_text = amount.partition(",")
        if decimal_mark and not 1 <= len(fraction_text) <= max_fraction_digits:
            return None
        groups = integer_text.split(".")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        try:
            integer_digits = "".join(
                str(unicodedata.decimal(digit))
                for digit in integer_text
                if digit != "."
            )
            fraction = (
                "".join(str(unicodedata.decimal(digit)) for digit in fraction_text)
                if decimal_mark
                else None
            )
        except (TypeError, ValueError):
            return None
        if len(integer_digits) > 1 and integer_digits[0] == "0":
            return None
        value = int(integer_digits)
        if value > cls.max_value:
            return None
        return value, fraction

    @classmethod
    def _is_supported_idr_amount(cls, token: str) -> bool:
        """Check an explicitly marked IDR amount against Indonesian syntax."""
        scaled_match = cls._IDR_SCALED_AMOUNT_PATTERN.fullmatch(token)
        if scaled_match is not None:
            sign_before = scaled_match.group("sign_before") or ""
            sign_after = scaled_match.group("sign_after") or ""
            if (sign_before and sign_after) or "+" in {sign_before, sign_after}:
                return False
            scale = cls._IDR_SCALE_VALUES[scaled_match.group("scale").lower()]
            return (
                cls._parse_idr_scaled_amount(scaled_match.group("amount"), scale)
                is not None
            )
        match = cls._IDR_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        sign_before = match.group("sign_before") or ""
        sign_after = match.group("sign_after") or ""
        if sign_before and sign_after:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_idr_amount(amount) is not None

    @classmethod
    def _replace_idr_amounts(cls, text: str) -> str:
        """Render explicit Rp/IDR amounts using Indonesian rupiah and sen."""
        normalizer = cls()

        def replace_scaled(match: regex.Match[str]) -> str:
            if not cls._is_supported_idr_amount(match.group()):
                return match.group()
            sign = match.group("sign_before") or match.group("sign_after") or ""
            scale = cls._IDR_SCALE_VALUES[match.group("scale").lower()]
            value = cls._parse_idr_scaled_amount(match.group("amount"), scale)
            return normalizer._render_idr_amount(value, None, sign)

        text = cls._IDR_SCALED_AMOUNT_PATTERN.sub(replace_scaled, text)

        def replace(match: regex.Match[str]) -> str:
            if not cls._is_supported_idr_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = cls._parse_idr_amount(amount)
            sign = match.group("sign_before") or match.group("sign_after") or ""
            return normalizer._render_idr_amount(value, fraction, sign)

        return cls._IDR_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_regional_currency_amounts(cls, text: str) -> str:
        """Render explicitly coded regional currency amounts in Indonesian."""
        normalizer = cls()

        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            parsed = cls._parse_idr_amount(amount)
            if parsed is None:
                return match.group()
            value, fraction = parsed
            sign = match.group("sign_before") or match.group("sign_after") or ""
            code = (match.group("prefix") or match.group("suffix")).upper()
            if code == "US$":
                code = "USD"
            currency = _INDONESIAN_REGIONAL_CURRENCY_NAMES[code]
            if value == 0 and fraction and int(fraction):
                words = f"nol {currency}"
            else:
                words = f"{normalizer._spell(value)} {currency}"
            if fraction and int(fraction):
                minor_unit = _INDONESIAN_REGIONAL_MINOR_UNIT_NAMES[code]
                words += (
                    f" {normalizer._spell(int(fraction.ljust(2, '0')))} "
                    f"{minor_unit}"
                )
            if sign in {"-", "−"}:
                return f"negatif {words}"
            if sign == "+":
                return f"positif {words}"
            return words

        return cls._REGIONAL_CURRENCY_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_omr_amount(cls, token: str) -> bool:
        """Validate an explicitly coded Omani rial amount, including 3 decimals."""
        match = cls._OMR_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_idr_amount(amount, max_fraction_digits=3) is not None

    @classmethod
    def _replace_omr_amounts(cls, text: str) -> str:
        """Render OMR amounts exactly as rial and baisa, with 1,000 baisa per rial."""

        def replace(match: regex.Match[str]) -> str:
            if not cls._is_supported_omr_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = cls._parse_idr_amount(amount, max_fraction_digits=3)
            sign = match.group("sign_before") or match.group("sign_after") or ""
            baisa = int(fraction.ljust(3, "0")) if fraction is not None else 0
            if value == 0 and baisa:
                words = "nol rial Oman"
            else:
                words = f"{cls()._spell(value)} rial Oman"
            if baisa:
                words += f" {cls()._spell(baisa)} baisa"
            if sign in {"-", "−"}:
                words = f"negatif {words}"
            elif sign == "+":
                words = f"positif {words}"
            return words

        return cls._OMR_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _parse_idr_scaled_amount(cls, amount: str, scale: int) -> int | None:
        """Expand an exact rupiah coefficient and named scale into rupiah."""
        parsed = cls._parse_idr_amount(amount)
        if parsed is None:
            return None
        value, fraction = parsed
        scaled_value = value * scale
        if fraction:
            denominator = 10 ** len(fraction)
            fractional_product = int(fraction) * scale
            if fractional_product % denominator:
                return None
            scaled_value += fractional_product // denominator
        return scaled_value if scaled_value <= cls.max_value else None

    def _render_idr_amount(
        self, value: int, fraction: str | None, sign: str = ""
    ) -> str:
        """Render rupiah and sen without rounding a fractional amount."""
        sen = int(fraction.ljust(2, "0")) if fraction is not None else 0
        if value == 0 and sen:
            words = ""
        else:
            words = f"{self._spell(value)} rupiah"
        if sen:
            words = f"{words} {self._spell(sen)} sen".strip()
        if sign in {"-", "−"}:
            return f"minus {words}"
        if sign == "+":
            return f"positif {words}"
        return words

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Convert supported coded currencies and shield unsupported numbers."""
        text = cls._replace_idr_amounts(text)
        text = cls._replace_omr_amounts(text)
        text = cls._replace_regional_currency_amounts(text)
        additional_pattern = regex.compile(
            rf"(?:{cls._UNSUPPORTED_IDR_PATTERN.pattern}|"
            rf"{cls._UNSUPPORTED_IDR_SCALED_PATTERN.pattern}|"
            rf"{cls._UNSUPPORTED_REGIONAL_CURRENCY_PATTERN.pattern}|"
            rf"{cls._UNSUPPORTED_SCIENTIFIC_PATTERN.pattern}|"
            rf"{cls._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.pattern}|"
            rf"{cls._ORDINAL_PATTERN.pattern}|"
            rf"{cls._ARITHMETIC_PATTERN.pattern})",
            flags=cls._UNSUPPORTED_IDR_PATTERN.flags
            | cls._UNSUPPORTED_IDR_SCALED_PATTERN.flags
            | cls._UNSUPPORTED_SCIENTIFIC_PATTERN.flags
            | cls._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.flags
            | cls._ORDINAL_PATTERN.flags
            | cls._ARITHMETIC_PATTERN.flags,
        )
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_numeric_expression,
            additional_pattern=additional_pattern,
        )

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Validate a full Indonesian decimal, percent, or IDR expression."""
        ordinal = cls._ORDINAL_PATTERN.fullmatch(token)
        if ordinal is not None:
            digits = ordinal.group("value")
            return (
                len(digits) <= 3
                and not (len(digits) > 1 and digits.startswith("0"))
                and 1 <= int(digits) <= 100
            )
        match = cls._SCIENTIFIC_PATTERN.fullmatch(token)
        if match is not None:
            return cls._parse_scientific_match(match) is not None
        scientific_percent = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
        if scientific_percent is not None:
            scientific = cls._SCIENTIFIC_PATTERN.fullmatch(
                scientific_percent.group("number")
            )
            return (
                scientific is not None
                and cls._parse_scientific_match(scientific) is not None
            )
        if cls._is_supported_idr_amount(token):
            return True
        if cls._is_supported_omr_amount(token):
            return True
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(",",),
            grouping_separators=(".",),
            ambiguous_three_digit_fraction=False,
            allow_positive_sign=True,
        )

    @classmethod
    def _parse_scientific_match(
        cls, match: regex.Match[str]
    ) -> tuple[str, int, str] | None:
        """Validate and render the structured parts of a scientific literal."""
        mantissa = match.group("mantissa")
        exponent_digits = (
            match.group("e_exp") or match.group("p_exp") or match.group("sup_exp")
        )
        exponent_digits = exponent_digits.translate(cls._SUPERSCRIPT_DIGITS)
        if len(exponent_digits) > 1 and exponent_digits.startswith("0"):
            return None
        try:
            exponent = int(exponent_digits)
        except ValueError:
            return None
        if exponent > cls.max_value:
            return None
        mantissa_words = BaseNumberNormalizer._replace_decimal_percent_expressions(
            mantissa,
            cls()._spell,
            max_value=cls.max_value,
            decimal_separator=",",
            alternate_decimal_separator=".",
            decimal_word="koma",
            negative_word="negatif",
            positive_word="positif",
            percent_words="",
            fractional_reading="digits",
            ambiguous_three_digit_fraction=True,
        )
        if mantissa_words == mantissa:
            return None
        exponent_sign = (
            match.group("e_sign")
            or match.group("p_sign")
            or match.group("sup_sign")
            or ""
        )
        sign_word = ""
        if exponent_sign in {"-", "−", "⁻"}:
            sign_word = "negatif "
        elif exponent_sign in {"+", "⁺"}:
            sign_word = "positif "
        return mantissa_words, exponent, sign_word

    @classmethod
    def _replace_scientific_expressions(cls, text: str) -> str:
        """Read supported scientific notation without evaluating its power."""

        def replace(match: regex.Match[str]) -> str:
            parsed = cls._parse_scientific_match(match)
            if parsed is None:
                return match.group()
            mantissa_words, exponent, exponent_sign = parsed
            return (
                f"{mantissa_words} kali sepuluh pangkat "
                f"{exponent_sign}{cls()._spell(exponent)}"
            )

        return cls._SCIENTIFIC_PATTERN.sub(replace, text)

    @classmethod
    def _replace_scientific_percentages(cls, text: str) -> str:
        """Render scientific percentages without evaluating their exponent."""

        def replace(match: regex.Match[str]) -> str:
            number_match = cls._SCIENTIFIC_PATTERN.fullmatch(match.group("number"))
            if number_match is None:
                return match.group()
            parsed = cls._parse_scientific_match(number_match)
            if parsed is None:
                return match.group()
            mantissa_words, exponent, exponent_sign = parsed
            return (
                f"{mantissa_words} kali sepuluh pangkat "
                f"{exponent_sign}{cls()._spell(exponent)} persen"
            )

        return cls._SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_ordinal_expressions(cls, text: str) -> str:
        """Convert the explicitly marked Indonesian ``ke-`` ordinal form."""
        ordinal_prefixes = {
            "satu": "kesatu",
            "dua": "kedua",
            "tiga": "ketiga",
            "empat": "keempat",
            "lima": "kelima",
            "enam": "keenam",
            "tujuh": "ketujuh",
            "delapan": "kedelapan",
            "sembilan": "kesembilan",
            "sepuluh": "kesepuluh",
            "sebelas": "kesebelas",
        }

        def replace(match: regex.Match[str]) -> str:
            digits = match.group("value")
            if len(digits) > 1 and digits.startswith("0"):
                return match.group()
            try:
                value = int(digits)
            except ValueError:
                return match.group()
            if not 1 <= value <= 100:
                return match.group()
            if value == 1:
                return "pertama"
            if value == 100:
                return "keseratus"
            cardinal = cls()._spell(value)
            first, *remaining = cardinal.split(" ")
            ordinal_first = ordinal_prefixes.get(first)
            if ordinal_first is None:
                return match.group()
            return " ".join((ordinal_first, *remaining))

        return cls._ORDINAL_PATTERN.sub(replace, text)

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 10:
            return self._units[value]
        if value == 10:
            return "sepuluh"
        if value == 11:
            return "sebelas"
        if value < 20:
            return f"{self._units[value - 10]} belas"
        tens, units = divmod(value, 10)
        result = f"{self._units[tens]} puluh"
        return result if units == 0 else f"{result} {self._units[units]}"

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        if not hundreds:
            return self._under_hundred(remainder)
        prefix = "seratus" if hundreds == 1 else f"{self._units[hundreds]} ratus"
        return (
            prefix if remainder == 0 else f"{prefix} {self._under_hundred(remainder)}"
        )

    def _spell(self, value: int) -> str:
        if value < 1000:
            return self._under_thousand(value)
        if value < 1_000_000:
            thousands, remainder = divmod(value, 1000)
            prefix = "seribu" if thousands == 1 else f"{self._spell(thousands)} ribu"
            return (
                prefix
                if not remainder
                else f"{prefix} {self._under_thousand(remainder)}"
            )
        millions, remainder = divmod(value, 1_000_000)
        prefix = "satu juta" if millions == 1 else f"{self._spell(millions)} juta"
        if value < 1_000_000_000:
            return prefix if not remainder else f"{prefix} {self._spell(remainder)}"
        billions, remainder = divmod(value, 1_000_000_000)
        prefix = "satu miliar" if billions == 1 else f"{self._spell(billions)} miliar"
        return prefix if not remainder else f"{prefix} {self._spell(remainder)}"


class IndonesianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert Indonesian cardinal expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Reverse converter supplying canonical forms.
    """

    digits_to_words_normalizer_class = IndonesianDigitsToWordsNumberNormalizer
    max_value = IndonesianDigitsToWordsNumberNormalizer.max_value
    _UNIT_VALUES = {word: value for value, word in enumerate(_INDONESIAN_UNITS)}
    _NUMBER_WORDS = set(_UNIT_VALUES) | {
        "sepuluh",
        "sebelas",
        "belas",
        "puluh",
        "seratus",
        "ratus",
        "seribu",
        "ribu",
        "juta",
        "sejuta",
        # Higher Indonesian scales exceed this parser's declared maximum.
        # Classify them as number words so a coefficient is not converted on
        # its own while the unsupported scale remains in the text.
        "miliar",
        "triliun",
    }
    _unsupported_number_context_words = frozenset(
        {
            "koma",
            "per",
            "perempat",
            "persen",
            "rupiah",
            "sen",
            "dolar",
            "euro",
            "pound",
            "yen",
            "yuan",
            "ringgit",
            "jam",
            "menit",
            "detik",
        }
    )
    _unsupported_number_prefix_words = frozenset(
        {
            "minus",
            "negatif",
            "ke",
            "jam",
            "pukul",
            "tanggal",
        }
    )
    _MONTHS = frozenset(
        {
            "januari",
            "februari",
            "maret",
            "april",
            "mei",
            "juni",
            "juli",
            "agustus",
            "september",
            "oktober",
            "november",
            "desember",
        }
    )
    _ORDINAL_CONTEXT_WORDS = frozenset(
        {
            "pertama",
            "kesatu",
            "kedua",
            "ketiga",
            "keempat",
            "kelima",
            "keenam",
            "ketujuh",
            "kedelapan",
            "kesembilan",
            "kesepuluh",
            "kesebelas",
            "kedua belas",
            "ketiga belas",
            "keempat belas",
            "kelima belas",
            "keenam belas",
            "ketujuh belas",
            "kedelapan belas",
            "kesembilan belas",
            "kedua puluh",
            "ketiga puluh",
            "keempat puluh",
            "kelima puluh",
            "keenam puluh",
            "ketujuh puluh",
            "kedelapan puluh",
            "kesembilan puluh",
            "keseratus",
        }
    )
    _unsupported_number_context_words |= _MONTHS | _ORDINAL_CONTEXT_WORDS

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        word = words[start]
        if word == "sepuluh":
            return 10, start + 1
        if word == "sebelas":
            return 11, start + 1
        if start + 1 < len(words) and words[start + 1] == "belas":
            unit = cls._UNIT_VALUES.get(word)
            if unit is not None and 2 <= unit <= 9:
                return 10 + unit, start + 2
            return None
        if start + 1 < len(words) and words[start + 1] == "puluh":
            tens = cls._UNIT_VALUES.get(word)
            if tens is None or tens < 2:
                return None
            value = tens * 10
            end = start + 2
            if end < len(words):
                unit = cls._UNIT_VALUES.get(words[end])
                if unit is not None and 1 <= unit <= 9:
                    return value + unit, end + 1
            return value, end
        unit = cls._UNIT_VALUES.get(word)
        return None if unit is None else (unit, start + 1)

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        if words[start] == "seratus":
            value, end = 100, start + 1
        elif start + 1 < len(words) and words[start + 1] == "ratus":
            coefficient = cls._UNIT_VALUES.get(words[start])
            if coefficient is None or not 2 <= coefficient <= 9:
                return None
            value, end = coefficient * 100, start + 2
        else:
            return cls._parse_under_hundred(words, start)
        if end < len(words):
            remainder = cls._parse_under_hundred(words, end)
            if remainder is not None:
                if remainder[0] == 0:
                    return None
                value += remainder[0]
                end = remainder[1]
        return value, end

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        if words[start] == "sejuta":
            value, end = 1_000_000, start + 1
            remainder = cls._parse_number_words(words, end)
            if remainder is not None:
                if remainder[0] == 0 or remainder[0] >= 1_000_000:
                    return None
                value += remainder[0]
                end = remainder[1]
            return (value, end) if value <= cls.max_value else None
        if words[start] == "seribu":
            value, end = 1000, start + 1
            remainder = cls._parse_under_thousand(words, end)
            if remainder is not None:
                if remainder[0] == 0:
                    return None
                value += remainder[0]
                end = remainder[1]
            return value, end

        group = cls._parse_under_thousand(words, start)
        if group is None:
            return None
        coefficient, end = group
        if end < len(words) and words[end] == "ribu":
            if coefficient == 0 or coefficient == 1:
                return None
            value = coefficient * 1000
            end += 1
            remainder = cls._parse_under_thousand(words, end)
            if remainder is not None:
                if remainder[0] == 0:
                    return None
                value += remainder[0]
                end = remainder[1]
            return value, end
        if end < len(words) and words[end] == "juta":
            if coefficient == 0:
                return None
            value = coefficient * 1_000_000
            end += 1
            remainder = cls._parse_number_words(words, end)
            if remainder is not None:
                if remainder[0] == 0 or remainder[0] >= 1_000_000:
                    return None
                value += remainder[0]
                end = remainder[1]
            return (value, end) if value <= cls.max_value else None
        if end < len(words) and words[end] == "miliar":
            if coefficient == 0:
                return None
            value = coefficient * 1_000_000_000
            end += 1
            remainder = cls._parse_number_words(words, end)
            if remainder is not None:
                if remainder[0] == 0 or remainder[0] >= 1_000_000_000:
                    return None
                value += remainder[0]
                end = remainder[1]
            return (value, end) if value <= cls.max_value else None
        return coefficient, end

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._NUMBER_WORDS
