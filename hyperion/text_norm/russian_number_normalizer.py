"""Russian nominative cardinals and explicitly identified currency amounts.

References:
https://github.com/savoirfairelinux/num2words/blob/master/num2words/lang_RU.py
https://github.com/savoirfairelinux/num2words/blob/master/tests/test_ru.py
https://russian.cornell.edu/grammar/html/numbers_1.htm
https://zakony-by.com/bankovskij_kodeks_rb/10-1.htm
https://lib.uchebnik.academy/image/catalog/books/Matematika.%206%20klass%20-%20Dorofeev%20G.V.%2C%20Sharygin%20I.F.%2C%20Suvorova%20S.B.%20i%20dr/pdf/matematika_-6kl__dorofeev-g_v_-i-dr_2019-288s.pdf
https://www.cba.am/file_manager/Currency/Programs/Dram_2023.pdf
https://eec.eaeunion.org/upload/files/dep_stat/econstat/Booklets/Booklet_LivingStandardsEAEU2026.pdf
https://www.bnm.md/ru/content/oktavian-armashu-v-den-moldavskogo-leya-denezhnaya-nezavisimost-i-nacionalnaya-valyuta
https://ance.gov.md/sites/default/files/04_mat_test2_ru_es18.pdf

Supports cardinal integers through 999,999,999,999 and researched Russian
scientific-notation phrasing. Explicit RUB, BYN, KZT, KGS, UZS, TJS, TMT, AZN,
GEL, UAH, whole-unit AMD, and MDL codes are rendered as Russian rubles,
Belarusian rubles, Kazakhstani tenge, Kyrgyzstani soms, Uzbekistani sums,
Tajikistani somoni, Turkmen manat, Azerbaijani manat, Georgian lari,
Ukrainian hryvnia, Armenian dram, and Moldovan lei; ``₽``, ``₸``, ``₼``,
``₾``, and ``₴`` identify RUB, KZT, AZN, GEL, and UAH.
Currency is never inferred from language.
Unary positive signs use ``плюс``; numeric addition expressions are preserved.
"""

import re

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)


class RussianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Russian cardinal integer tokens.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _RUB_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign_before>[+\-−]?)(?:"
        r"(?P<prefix>CA\$|CAD|US\$|USD|EUR|€|ILS|NIS|₪|RUB|BYN|KZT|KGS|UZS|TJS|TMT|AZN|GEL|UAH|AMD|MDL|₽|₸|₼|₾|₴)\s*(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>(?:\d{1,3}(?:[ \u00a0\u2009\u202f]\d{3})+|\d+)"
        r"(?:,\d{1,2})?)|"
        r"(?P<suffix_amount>(?:\d{1,3}(?:[ \u00a0\u2009\u202f]\d{3})+|\d+)"
        r"(?:,\d{1,2})?)\s*(?P<suffix>CA\$|CAD|US\$|USD|EUR|€|ILS|NIS|₪|RUB|BYN|KZT|KGS|UZS|TJS|TMT|AZN|GEL|UAH|AMD|MDL|₽|₸|₼|₾|₴))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _RUB_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign>[+\-−]?)(?:"
        r"(?:CA\$|CAD|US\$|USD|EUR|€|ILS|NIS|₪|RUB|BYN|KZT|KGS|UZS|TJS|TMT|AZN|GEL|UAH|AMD|MDL|Br|₽|₸|₼|₾|₴|\$)\s*[+\-−]?\s*\d+"
        r"(?:(?:[.,:/−-]|[ \u00a0\u2009\u202f])\d+)*|"
        r"\d+(?:(?:[.,:/−-]|[ \u00a0\u2009\u202f])\d+)*\s*(?:CA\$|CAD|US\$|USD|EUR|€|ILS|NIS|₪|RUB|BYN|KZT|KGS|UZS|TJS|TMT|AZN|GEL|UAH|AMD|MDL|Br|₽|₸|₼|₾|₴|\$))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _ARITHMETIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])\p{Nd}+(?:[,.]\p{Nd}+)?"
        r"\s*\+\s*\p{Nd}+(?:[,.]\p{Nd}+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _ADDITIONAL_UNSUPPORTED_PATTERN = regex.compile(
        rf"(?:{_RUB_CANDIDATE_PATTERN.pattern}|{_ARITHMETIC_PATTERN.pattern})",
        flags=_RUB_CANDIDATE_PATTERN.flags | _ARITHMETIC_PATTERN.flags,
    )
    _ones_m = (
        "ноль",
        "один",
        "два",
        "три",
        "четыре",
        "пять",
        "шесть",
        "семь",
        "восемь",
        "девять",
    )
    _ones_f = (
        "ноль",
        "одна",
        "две",
        "три",
        "четыре",
        "пять",
        "шесть",
        "семь",
        "восемь",
        "девять",
    )
    _teens = (
        "десять",
        "одиннадцать",
        "двенадцать",
        "тринадцать",
        "четырнадцать",
        "пятнадцать",
        "шестнадцать",
        "семнадцать",
        "восемнадцать",
        "девятнадцать",
    )
    _tens = (
        "",
        "",
        "двадцать",
        "тридцать",
        "сорок",
        "пятьдесят",
        "шестьдесят",
        "семьдесят",
        "восемьдесят",
        "девяносто",
    )
    _hundreds = (
        "",
        "сто",
        "двести",
        "триста",
        "четыреста",
        "пятьсот",
        "шестьсот",
        "семьсот",
        "восемьсот",
        "девятьсот",
    )

    def __call__(self, text: str) -> str:
        """Convert supported Russian cardinals, decimals, percentages, and currencies.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with supported numeric expressions spelled in Russian.
        """
        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text,
            r"CA\$|CAD|US\$|USD|EUR|€|ILS|NIS|₪|RUB|BYN|KZT|KGS|UZS|TJS|TMT|AZN|GEL|UAH|AMD|MDL|₽|₸|₼|₾|₴",
        )
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=self._ADDITIONAL_UNSUPPORTED_PATTERN,
        )
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = self._replace_rub_amounts(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="запятая",
            negative_word="минус",
            percent_words=self._percent_suffix,
            grouping_separators=(" ", "\u00a0", "\u2009", "\u202f"),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
            positive_word="плюс",
        )
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Validate the complete syntax of a supported Russian expression."""
        return (
            cls._scientific_components(token) is not None
            or cls._is_supported_rub_amount(token)
            or (
                BaseNumberNormalizer._is_supported_decimal_percent_expression(
                    token,
                    max_value=cls.max_value,
                    decimal_separators=(",",),
                    grouping_separators=(" ", "\u00a0", "\u2009", "\u202f"),
                    ambiguous_three_digit_fraction=False,
                    allow_positive_sign=True,
                )
            )
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Russian scientific notation using a comma decimal mark."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render a Russian scientific expression without evaluating it."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        mantissa = self._spell(int(integer_digits))
        if fraction_digits:
            mantissa += " запятая " + " ".join(
                self._ones_m[int(digit)] for digit in fraction_digits
            )
        if sign in {"-", "−"}:
            mantissa = "минус " + mantissa
        elif sign == "+":
            mantissa = "плюс " + mantissa
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "минус " + exponent
        elif exponent_sign == "+":
            exponent = "плюс " + exponent
        return f"{mantissa} умножить на десять в степени {exponent}"

    @classmethod
    def _is_supported_rub_amount(cls, token: str) -> bool:
        """Check one complete supported amount identified by code or symbol."""
        match = cls._RUB_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        currency_code = (match.group("prefix") or match.group("suffix") or "").upper()
        # The Central Bank of Armenia reports that luma coins were forced out
        # of circulation. Preserve fractional AMD instead of inferring a
        # spoken major/minor-unit construction.
        if currency_code == "AMD" and "," in amount:
            return False
        return (
            BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=cls.max_value,
                decimal_separator=",",
                grouping_separators=(" ", "\u00a0", "\u2009", "\u202f"),
            )
            is not None
        )

    def _replace_rub_amounts(self, text: str) -> str:
        """Expand explicitly marked currencies, including AMD and MDL."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_rub_amount(token):
                return token
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=self.max_value,
                decimal_separator=",",
                grouping_separators=(" ", "\u00a0", "\u2009", "\u202f"),
            )
            sign = match.group("sign_before") or match.group("sign_after") or ""
            currency_code = (
                match.group("prefix") or match.group("suffix") or ""
            ).upper()
            if currency_code in {"USD", "US$"}:
                words = self._render_foreign_dollar_amount(
                    value, fraction, sign in {"-", "−"}
                )
            elif currency_code in {"CAD", "CA$"}:
                words = self._render_canadian_dollar_amount(
                    value, fraction, sign in {"-", "−"}
                )
            elif currency_code in {"EUR", "€"}:
                words = self._render_euro_amount(value, fraction, sign in {"-", "−"})
            elif currency_code in {"ILS", "NIS", "₪"}:
                words = self._render_shekel_amount(value, fraction, sign in {"-", "−"})
            elif currency_code == "AMD":
                words = self._render_amd_amount(value, sign in {"-", "−"})
            elif currency_code == "MDL":
                words = self._render_mdl_amount(value, fraction, sign in {"-", "−"})
            elif currency_code in {"KZT", "₸"}:
                words = self._render_tenge_amount(value, fraction, sign in {"-", "−"})
            elif currency_code == "KGS":
                words = self._render_som_amount(value, fraction, sign in {"-", "−"})
            elif currency_code == "UZS":
                words = self._render_uzs_amount(value, fraction, sign in {"-", "−"})
            elif currency_code == "TJS":
                words = self._render_tjs_amount(value, fraction, sign in {"-", "−"})
            elif currency_code == "TMT":
                words = self._render_tmt_amount(value, fraction, sign in {"-", "−"})
            elif currency_code in {"AZN", "₼"}:
                words = self._render_azn_amount(value, fraction, sign in {"-", "−"})
            elif currency_code in {"UAH", "₴"}:
                words = self._render_uah_amount(value, fraction, sign in {"-", "−"})
            elif currency_code in {"GEL", "₾"}:
                words = self._render_gel_amount(value, fraction, sign in {"-", "−"})
            else:
                words = self._render_rub_amount(
                    value,
                    fraction,
                    sign in {"-", "−"},
                    belarusian=currency_code == "BYN",
                )
            return f"плюс {words}" if sign == "+" else words

        return self._RUB_AMOUNT_PATTERN.sub(replace, text)

    def _render_foreign_dollar_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render explicitly identified US dollars and cents in Russian."""
        dollar_forms = ("доллар США", "доллара США", "долларов США")
        words = f"{self._spell(value)} {self._scale_form(value, dollar_forms)}"
        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                words += f" {self._under_thousand(cents)} "
                words += self._scale_form(cents, ("цент", "цента", "центов"))
        return f"минус {words}" if negative else words

    def _render_canadian_dollar_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render explicitly identified Canadian dollars and cents in Russian."""
        dollar_forms = (
            "канадский доллар",
            "канадских доллара",
            "канадских долларов",
        )
        words = f"{self._spell(value)} {self._scale_form(value, dollar_forms)}"
        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                words += f" {self._under_thousand(cents)} "
                words += self._scale_form(cents, ("цент", "цента", "центов"))
        return f"минус {words}" if negative else words

    def _render_euro_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render explicitly identified euros and cents in Russian."""
        words = f"{self._spell(value)} евро"
        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                words += f" {self._under_thousand(cents)} "
                words += self._scale_form(cents, ("цент", "цента", "центов"))
        return f"минус {words}" if negative else words

    def _render_shekel_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render explicitly identified Israeli shekels and agorot in Russian."""
        shekel_forms = (
            "новый израильский шекель",
            "новых израильских шекеля",
            "новых израильских шекелей",
        )
        words = f"{self._spell(value)} {self._scale_form(value, shekel_forms)}"
        if fraction is not None:
            agorot = int(fraction.ljust(2, "0"))
            if agorot:
                agorot_words = self._under_thousand(agorot, feminine=True)
                agorot_words += " " + self._scale_form(
                    agorot, ("агора", "агоры", "агорот")
                )
                words += f" {agorot_words}"
        return f"минус {words}" if negative else words

    def _render_amd_amount(self, value: int, negative: bool) -> str:
        """Render whole Armenian dram amounts with Russian numeral agreement."""
        forms = ("армянский драм", "армянских драма", "армянских драмов")
        words = f"{self._spell(value)} {self._scale_form(value, forms)}"
        return f"минус {words}" if negative else words

    def _render_mdl_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render Moldovan lei and bani using sourced Russian usage forms."""
        lei_forms = ("молдавский лей", "молдавских лея", "молдавских леев")
        words = f"{self._spell(value)} {self._scale_form(value, lei_forms)}"
        if fraction is not None:
            bani = int(fraction.ljust(2, "0"))
            if bani:
                bani_words = self._under_thousand(bani)
                bani_words += " " + self._scale_form(bani, ("бан", "бана", "банов"))
                words += f" {bani_words}"
        return f"минус {words}" if negative else words

    def _render_gel_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render explicit Georgian lari amounts with sourced unit names."""
        lari_forms = ("грузинский лари", "грузинских лари", "грузинских лари")
        words = f"{self._spell(value)} {self._scale_form(value, lari_forms)}"
        if fraction is not None:
            tetri = int(fraction.ljust(2, "0"))
            if tetri:
                words += f" {self._under_thousand(tetri)} тетри"
        return f"минус {words}" if negative else words

    def _render_uah_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render explicit Ukrainian hryvnia amounts in Russian."""
        hryvnia_forms = (
            "украинская гривна",
            "украинские гривны",
            "украинских гривен",
        )
        words = f"{self._spell(value, feminine=True)} {self._scale_form(value, hryvnia_forms)}"
        if fraction is not None:
            kopecks = int(fraction.ljust(2, "0"))
            if kopecks:
                kopeck_words = self._under_thousand(kopecks, feminine=True)
                kopeck_words += " " + self._scale_form(
                    kopecks, ("копейка", "копейки", "копеек")
                )
                words += f" {kopeck_words}"
        return f"минус {words}" if negative else words

    def _render_azn_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render explicitly identified Azerbaijani manat amounts."""
        manat_forms = (
            "азербайджанский манат",
            "азербайджанских маната",
            "азербайджанских манатов",
        )
        words = f"{self._spell(value)} {self._scale_form(value, manat_forms)}"
        if fraction is not None:
            gapiks = int(fraction.ljust(2, "0"))
            if gapiks:
                gapik_words = self._under_thousand(gapiks)
                gapik_words += " " + self._scale_form(
                    gapiks, ("гяпик", "гяпика", "гяпиков")
                )
                words += f" {gapik_words}"
        return f"минус {words}" if negative else words

    def _render_tmt_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render explicit Turkmen manat amounts with Russian unit forms."""
        manat_forms = ("туркменский манат", "туркменских маната", "туркменских манатов")
        words = f"{self._spell(value)} {self._scale_form(value, manat_forms)}"
        if fraction is not None:
            tenge = int(fraction.ljust(2, "0"))
            if tenge:
                words += f" {self._under_thousand(tenge)} тенге"
        return f"минус {words}" if negative else words

    def _render_tjs_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render explicit Tajik somoni amounts with Russian unit forms."""
        words = f"{self._spell(value)} сомони"
        if fraction is not None:
            dirams = int(fraction.ljust(2, "0"))
            if dirams:
                diram_words = self._under_thousand(dirams)
                diram_words += " " + self._scale_form(
                    dirams, ("дирам", "дирама", "дирамов")
                )
                words += f" {diram_words}"
        return f"минус {words}" if negative else words

    def _render_uzs_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render Russian UZS amounts with sourced sum and tiyin forms."""
        major_forms = (
            "узбекский сум",
            "узбекских сума",
            "узбекских сумов",
        )
        words = f"{self._spell(value)} {self._scale_form(value, major_forms)}"
        if fraction is not None:
            tiyin = int(fraction.ljust(2, "0"))
            if tiyin:
                tiyin_words = self._under_thousand(tiyin)
                # Uzbek financial disclosures use the same written unit form
                # after the minor-unit count (for example, ``25 тийин``).
                words += f" {tiyin_words} тийин"
        return f"минус {words}" if negative else words

    def _render_som_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render Russian KGS amounts with sourced som and tyiyn forms."""
        major_form = self._scale_form(value, ("сом", "сома", "сомов"))
        words = f"{self._spell(value)} {major_form}"
        if fraction is not None:
            tyiyn = int(fraction.ljust(2, "0"))
            if tyiyn:
                tyiyn_words = self._under_thousand(tyiyn)
                tyiyn_words += " " + self._scale_form(
                    tyiyn, ("тыйын", "тыйына", "тыйынов")
                )
                words += f" {tyiyn_words}"
        return f"минус {words}" if negative else words

    def _render_tenge_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render Russian KZT amounts with the sourced tenge and tiyn units."""
        words = f"{self._spell(value)} тенге"
        if fraction is not None:
            tiyn = int(fraction.ljust(2, "0"))
            if tiyn:
                tiyn_words = self._under_thousand(tiyn)
                tiyn_words += " " + self._scale_form(tiyn, ("тиын", "тиына", "тиынов"))
                words += f" {tiyn_words}"
        return f"минус {words}" if negative else words

    def _render_rub_amount(
        self,
        value: int,
        fraction: str | None,
        negative: bool,
        *,
        belarusian: bool = False,
    ) -> str:
        """Render Russian or Belarusian rubles and kopecks with agreement."""
        if belarusian:
            ruble_forms = (
                "белорусский рубль",
                "белорусских рубля",
                "белорусских рублей",
            )
        else:
            ruble_forms = ("рубль", "рубля", "рублей")
        ruble_form = self._scale_form(value, ruble_forms)
        if value == 0:
            words = f"ноль {ruble_form}"
        else:
            words = f"{self._spell(value)} {ruble_form}"
        if fraction is not None:
            kopecks = int(fraction.ljust(2, "0"))
            if kopecks:
                minor = self._under_thousand(kopecks, feminine=True)
                minor += " " + self._scale_form(
                    kopecks, ("копейка", "копейки", "копеек")
                )
                words = f"{words} {minor}" if value or belarusian else minor
        return f"минус {words}" if negative else words

    @staticmethod
    def _percent_suffix(value: int) -> str:
        """Select the Russian grammatical form of ``процент``."""
        return " " + RussianDigitsToWordsNumberNormalizer._scale_form(
            value, ("процент", "процента", "процентов")
        )

    @staticmethod
    def protect_unsupported_numbers(text: str) -> tuple[str, list[str]]:
        """Protect unsupported Russian expressions and allow validated forms."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=RussianDigitsToWordsNumberNormalizer._is_supported_numeric_expression,
            additional_pattern=RussianDigitsToWordsNumberNormalizer._ADDITIONAL_UNSUPPORTED_PATTERN,
        )

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_thousand(self, value: int, feminine: bool = False) -> str:
        if value == 0:
            return ""
        words = []
        hundreds, value = divmod(value, 100)
        if hundreds:
            words.append(self._hundreds[hundreds])
        if value >= 20:
            tens, units = divmod(value, 10)
            words.append(self._tens[tens])
            if units:
                words.append((self._ones_f if feminine else self._ones_m)[units])
        elif value >= 10:
            words.append(self._teens[value - 10])
        elif value:
            words.append((self._ones_f if feminine else self._ones_m)[value])
        return " ".join(words)

    @staticmethod
    def _scale_form(value: int, forms: tuple[str, str, str]) -> str:
        last_two = value % 100
        if 11 <= last_two <= 14:
            return forms[2]
        last = value % 10
        if last == 1:
            return forms[0]
        if 2 <= last <= 4:
            return forms[1]
        return forms[2]

    def _spell(self, value: int, feminine: bool = False) -> str:
        if value == 0:
            return self._ones_m[0]
        groups = []
        for index, scale in enumerate(("", "тысяча", "миллион", "миллиард")):
            value, group = divmod(value, 1000)
            if not group:
                continue
            if index == 1:
                group_words = self._under_thousand(group, feminine=True)
                scale_words = self._scale_form(group, ("тысяча", "тысячи", "тысяч"))
            else:
                group_words = self._under_thousand(
                    group, feminine=feminine and index == 0
                )
                scale_words = (
                    self._scale_form(
                        group,
                        (
                            ("миллион", "миллиона", "миллионов")
                            if index == 2
                            else ("миллиард", "миллиарда", "миллиардов")
                        ),
                    )
                    if index
                    else ""
                )
            groups.append(" ".join(part for part in (group_words, scale_words) if part))
        return " ".join(reversed(groups))


class RussianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert validated nominative Russian cardinal expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Reverse converter supplying canonical forms.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = RussianDigitsToWordsNumberNormalizer
    max_value = RussianDigitsToWordsNumberNormalizer.max_value
    _unsupported_number_prefix_words = frozenset(
        {"минус", "отрицательный", "отрицательная", "отрицательное"}
    )
    _unsupported_number_context_words = frozenset(
        {
            "целый",
            "целая",
            "целых",
            "запятая",
            "процент",
            "процента",
            "процентов",
            "рубль",
            "рубля",
            "рублей",
            "копейка",
            "копейки",
            "копеек",
            "доллар",
            "доллара",
            "долларов",
            "евро",
            "цент",
            "цента",
            "центов",
            "треть",
            "трети",
            "половина",
            "четверть",
        }
    )
    _units_m = {
        "один": 1,
        "два": 2,
        "три": 3,
        "четыре": 4,
        "пять": 5,
        "шесть": 6,
        "семь": 7,
        "восемь": 8,
        "девять": 9,
    }
    _units_f = {"одна": 1, "две": 2, **{k: v for k, v in _units_m.items() if v > 2}}
    _units_n = {"одно": 1, "два": 2, **{k: v for k, v in _units_m.items() if v > 2}}
    _ambiguous_one_forms = frozenset({"один", "одна", "одно"})
    _teens = {
        "десять": 10,
        "одиннадцать": 11,
        "двенадцать": 12,
        "тринадцать": 13,
        "четырнадцать": 14,
        "пятнадцать": 15,
        "шестнадцать": 16,
        "семнадцать": 17,
        "восемнадцать": 18,
        "девятнадцать": 19,
    }
    _tens = {
        "двадцать": 20,
        "тридцать": 30,
        "сорок": 40,
        "пятьдесят": 50,
        "шестьдесят": 60,
        "семьдесят": 70,
        "восемьдесят": 80,
        "девяносто": 90,
    }
    _hundreds = {
        "сто": 100,
        "двести": 200,
        "триста": 300,
        "четыреста": 400,
        "пятьсот": 500,
        "шестьсот": 600,
        "семьсот": 700,
        "восемьсот": 800,
        "девятьсот": 900,
    }
    _scales = {
        "тысяча": (1_000, "one"),
        "тысячи": (1_000, "few"),
        "тысяч": (1_000, "many"),
        "миллион": (1_000_000, "one"),
        "миллиона": (1_000_000, "few"),
        "миллионов": (1_000_000, "many"),
        "миллиард": (1_000_000_000, "one"),
        "миллиарда": (1_000_000_000, "few"),
        "миллиардов": (1_000_000_000, "many"),
    }
    _number_words = (
        set(_units_m)
        | set(_units_f)
        | set(_units_n)
        | set(_teens)
        | set(_tens)
        | set(_hundreds)
        | set(_scales)
        | {"ноль", "нуль"}
    )
    _currency_words = {
        "рубль",
        "рубля",
        "рублей",
        "рубли",
        "копейка",
        "копейки",
        "копеек",
        "доллар",
        "доллара",
        "долларов",
        "евро",
        "процент",
        "процента",
        "процентов",
    }
    _month_words = {
        "январь",
        "января",
        "февраль",
        "февраля",
        "март",
        "марта",
        "апрель",
        "апреля",
        "май",
        "мая",
        "июнь",
        "июня",
        "июль",
        "июля",
        "август",
        "августа",
        "сентябрь",
        "сентября",
        "октябрь",
        "октября",
        "ноябрь",
        "ноября",
        "декабрь",
        "декабря",
    }
    _ordinal_words = {
        "первый",
        "первого",
        "первому",
        "первым",
        "первом",
        "первая",
        "первой",
        "первую",
        "первые",
        "второй",
        "второго",
        "второму",
        "вторым",
        "втором",
        "вторая",
        "вторую",
        "вторые",
        "третий",
        "третьего",
        "третьему",
        "третьим",
        "третьем",
        "третья",
        "третью",
        "третьи",
    }
    # Ordinals inflect like adjectives, and in a compound ordinal only the
    # final component is ordinal (e.g. двадцать пятого). Keep these forms
    # intact rather than converting the preceding cardinal prefix. The stems
    # cover common simple ordinals through hundreds; ordinal conversion itself
    # remains unsupported.
    _ordinal_stems = (
        "четверт",
        "пят",
        "шест",
        "седьм",
        "восьм",
        "девят",
        "десят",
        "одиннадцат",
        "двенадцат",
        "тринадцат",
        "четырнадцат",
        "пятнадцат",
        "шестнадцат",
        "семнадцат",
        "восемнадцат",
        "девятнадцат",
        "двадцат",
        "тридцат",
        "сороков",
        "пятидесят",
        "шестидесят",
        "семидесят",
        "восьмидесят",
        "девяност",
        "сот",
        "двухсот",
        "трехсот",
        "четырехсот",
        "пятисот",
        "шестисот",
        "семисот",
        "восьмисот",
        "девятисот",
    )
    _other_numeric_followers = {
        "целая",
        "целое",
        "целых",
        "десятая",
        "десятых",
        "сотая",
        "сотых",
        "тысячная",
        "тысячных",
        "половина",
        "половины",
    }
    _inflected_scale_followers = {
        "тысячу",
        "тысяче",
        "тысячей",
        "тысячью",
        "тысячам",
        "тысячами",
        "тысячах",
        "миллиону",
        "миллионом",
        "миллионе",
        "миллионы",
        "миллионами",
        "миллионах",
        "миллиарду",
        "миллиардом",
        "миллиарде",
        "миллиарды",
        "миллиардами",
        "миллиардах",
    }

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        parsed = cls._parse_number_words(words, start)
        if (
            parsed is not None
            and parsed[0] == 1
            and parsed[1] == end
            and words[start] in cls._ambiguous_one_forms
        ):
            # A single gendered form can be a pronoun/adjective or an
            # indefinite-like determiner. Preserve it unless it participates
            # in a larger, explicit cardinal expression (such as 21 or 1,000).
            return False
        return super()._accept_number_span_in_text(text, matches, words, start, end)

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int, end: int, feminine: bool | None = None
    ) -> int | None:
        if start >= end:
            return None
        value = 0
        cursor = start
        if words[cursor] in cls._hundreds:
            value = cls._hundreds[words[cursor]]
            cursor += 1
        if cursor == end:
            return value if value else None
        token = words[cursor]
        if token in cls._teens:
            return value + cls._teens[token] if cursor + 1 == end else None
        if token in cls._tens:
            value += cls._tens[token]
            cursor += 1
            if cursor == end:
                return value
            # Gendered один/два forms occur in compound cardinals before a
            # feminine noun (e.g. двадцать одна книга).
            units = (
                cls._units_f
                if feminine is True
                else (
                    cls._units_m
                    if feminine is False
                    else {**cls._units_m, **cls._units_f, **cls._units_n}
                )
            )
            unit = units.get(words[cursor])
            return value + unit if unit is not None and cursor + 1 == end else None
        units = (
            cls._units_f
            if feminine is True
            else (
                cls._units_m
                if feminine is False
                else {**cls._units_m, **cls._units_f, **cls._units_n}
            )
        )
        unit = units.get(token)
        return value + unit if unit is not None and cursor + 1 == end else None

    @classmethod
    def _valid_scale_form(cls, value: int, form: str) -> bool:
        last_two = value % 100
        last = value % 10
        expected = (
            "many"
            if 11 <= last_two <= 14 or last == 0 or last >= 5
            else "one" if last == 1 else "few"
        )
        return form == expected

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        end = start
        while end < len(words) and cls._is_number_word(words[end]):
            end += 1
        if end == start:
            return None
        if end - start == 1:
            word = words[start]
            if word in {"ноль", "нуль"}:
                return 0, end

        total = 0
        cursor = start
        previous_scale = cls.max_value + 1
        while cursor < end:
            marker = next(
                (i for i in range(cursor, end) if words[i] in cls._scales), end
            )
            if marker == end:
                group = cls._parse_under_thousand(words, cursor, end)
                if group is None or group == 0:
                    return None
                total += group
                cursor = end
                break
            scale, form = cls._scales[words[marker]]
            if scale >= previous_scale:
                return None
            if marker == cursor:
                # The singular scale words themselves denote their numeric
                # values (тысяча = 1,000; миллион = 1,000,000; миллиард =
                # 1,000,000,000). Plural/genitive scale forms still require
                # an agreeing coefficient.
                if form != "one":
                    return None
                coefficient = 1
            else:
                coefficient = cls._parse_under_thousand(
                    words, cursor, marker, feminine=scale == 1_000
                )
            if coefficient is None or not cls._valid_scale_form(coefficient, form):
                return None
            total += coefficient * scale
            cursor = marker + 1
            previous_scale = scale
        if total > cls.max_value:
            return None
        return total, end

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        # Do not turn a numeric-looking prefix into a value when it is part of
        # an unsupported amount/date expression.
        if cls._has_adjacent_unsupported_number_symbol(text, matches, start, end):
            return False
        cursor = end
        while cursor < len(matches):
            gap = text[matches[cursor - 1].end() : matches[cursor].start()]
            # A line break separates utterances/list items even though it is
            # whitespace; never let it join two independent cardinal spans.
            if not gap.isspace() or any(char in gap for char in "\r\n\u2028\u2029"):
                break
            following = cls._normalize_word(matches[cursor].group())
            ordinal_lookup = following.replace("ё", "е")
            if (
                following in cls._currency_words
                or following in cls._month_words
                or following in cls._ordinal_words
                or ordinal_lookup in cls._ordinal_words
                or any(ordinal_lookup.startswith(stem) for stem in cls._ordinal_stems)
                or following in cls._other_numeric_followers
                or following in cls._inflected_scale_followers
            ):
                return False
            if following not in cls._number_words and following != "и":
                break
            cursor += 1
        return True
