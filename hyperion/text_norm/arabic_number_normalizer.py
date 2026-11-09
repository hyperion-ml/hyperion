"""Modern Standard Arabic cardinal integers and number-word variants.

References:
https://modern-standard-arabic.net/en/ee_chapters/the-numerals/
https://imamhamzatcoed.edu.ng/library/ebooks/resources/Modern_Standard_Arabic_Reference_Grammar.pdf
https://github.com/savoirfairelinux/num2words/blob/master/num2words/lang_AR.py
https://github.com/savoirfairelinux/num2words/blob/master/tests/test_ar.py
https://arabiska.matteboken.se/lektioner/skolar-8/tal-och-rakning/grundpotensform
https://one-course.com/books/math/1/ar/chapter/63-fractions-and-powers
https://unicode.org/cldr/charts/49/summary/ar.html
https://boi.org.il/ar/roles-ar/الأوراق-النقدي-ة/first-series-of-the-new-sheqel/
https://www.boi.org.il/ar/roles-ar/coins/سلسلة-الأغورات-والليرات-1960/
https://www.unicode.org/cldr/charts/49/summary/ar.html
https://www.somalia.gov.so/about-somalia
https://centralbank.gov.so/wp-content/uploads/2024/11/CBS-Annual-Report_2023.pdf

Supports nonnegative cardinal integers through 999,999,999,999. Output uses
unvocalized, masculine nominative MSA. Other dialects are intentionally left
for separately sourced and validated implementations.

Digit-to-word conversion also supports negative numbers, decimals, and
percentages, including supported scientific percentages. Decimal fractions are
read digit by digit to retain precision.
Scientific notation is spoken as a mantissa multiplied by ten to the written
signed exponent. Explicit currency codes, including ILS and SOS, and the
unambiguous Israeli new-shekel symbol use sourced names; currency is never
inferred from Arabic alone. SOS is limited to whole-unit amounts because its
Arabic minor-unit rendering is not validated here.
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


def _normalize_arabic_word(word: str) -> str:
    """Normalize a word for Arabic numeral lookup while retaining source text."""
    word = "".join(
        char
        for char in unicodedata.normalize("NFD", word)
        if unicodedata.category(char) != "Mn" and char != "ـ"
    )
    return word.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"}))


class ArabicDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Expand MSA cardinal integers and canonicalize recognized number words.

    Attributes:
        dialect: Explicit dialect identifier; currently only MSA is implemented.
        max_value: Largest supported cardinal integer.
        canonicalize_number_words: Whether to canonicalize sourced MSA word forms
            before expanding digits.
    """

    max_value = 999_999_999_999
    _ones = (
        "",
        "واحد",
        "اثنان",
        "ثلاثة",
        "أربعة",
        "خمسة",
        "ستة",
        "سبعة",
        "ثمانية",
        "تسعة",
        "عشرة",
        "أحد عشر",
        "اثنا عشر",
        "ثلاثة عشر",
        "أربعة عشر",
        "خمسة عشر",
        "ستة عشر",
        "سبعة عشر",
        "ثمانية عشر",
        "تسعة عشر",
    )
    _tens = (
        "",
        "",
        "عشرون",
        "ثلاثون",
        "أربعون",
        "خمسون",
        "ستون",
        "سبعون",
        "ثمانون",
        "تسعون",
    )
    _hundreds = (
        "",
        "مائة",
        "مئتان",
        "ثلاثمائة",
        "أربعمائة",
        "خمسمائة",
        "ستمائة",
        "سبعمائة",
        "ثمانمائة",
        "تسعمائة",
    )
    _scale_words = {
        1_000: ("ألف", "ألفان", "آلاف", "ألفا"),
        1_000_000: ("مليون", "مليونان", "ملايين", "مليونا"),
        1_000_000_000: ("مليار", "ملياران", "مليارات", "مليارا"),
    }

    _word_values = {
        "صفر": 0,
        "واحد": 1,
        "واحدة": 1,
        "احد": 1,
        "احدى": 1,
        "اثنان": 2,
        "اثنين": 2,
        "اثنا": 2,
        "اثني": 2,
        "اثنتان": 2,
        "اثنتين": 2,
        "اثنتا": 2,
        "اثنتي": 2,
        "ثلاثة": 3,
        "ثلاث": 3,
        "اربعة": 4,
        "اربع": 4,
        "خمسة": 5,
        "خمس": 5,
        "ستة": 6,
        "ست": 6,
        "سبعة": 7,
        "سبع": 7,
        "ثمانية": 8,
        "ثماني": 8,
        "ثمان": 8,
        "تسعة": 9,
        "تسع": 9,
        "عشرة": 10,
        "عشر": 10,
        "عشرون": 20,
        "عشرين": 20,
        "ثلاثون": 30,
        "ثلاثين": 30,
        "اربعون": 40,
        "اربعين": 40,
        "خمسون": 50,
        "خمسين": 50,
        "ستون": 60,
        "ستين": 60,
        "سبعون": 70,
        "سبعين": 70,
        "ثمانون": 80,
        "ثمانين": 80,
        "تسعون": 90,
        "تسعين": 90,
    }
    _hundred_values = {
        "مائة": 100,
        "مئة": 100,
        "مائه": 100,
        "مئه": 100,
        "ماية": 100,
        "ميه": 100,
        "مية": 100,
        "مئتان": 200,
        "مائتان": 200,
        "مئتين": 200,
        "مائتين": 200,
        "ميتان": 200,
        "ميتين": 200,
        "ثلاثمائة": 300,
        "ثلاثمئة": 300,
        "ثلاثمائه": 300,
        "ثلاثماية": 300,
        "ثلاثمية": 300,
        "اربعُمائة": 400,
        "اربعمائة": 400,
        "اربعمئة": 400,
        "اربعماية": 400,
        "اربعميه": 400,
        "خمسمائة": 500,
        "خمسمئة": 500,
        "خمماية": 500,
        "خممية": 500,
        "ستمائة": 600,
        "ستمئة": 600,
        "ستماية": 600,
        "ستمية": 600,
        "سبعمائة": 700,
        "سبعمئة": 700,
        "سبعماية": 700,
        "سبعمية": 700,
        "ثمانمائة": 800,
        "ثمانمئة": 800,
        "ثمانماية": 800,
        "ثمانمية": 800,
        "تسعمائة": 900,
        "تسعمئة": 900,
        "تسعماية": 900,
        "تسعمية": 900,
    }
    _scale_values = {
        "الف": (1_000, 1),
        "الفان": (1_000, 2),
        "الفين": (1_000, 2),
        "الاف": (1_000, None),
        "الفا": (1_000, None),
        "مليون": (1_000_000, 1),
        "مليونان": (1_000_000, 2),
        "مليونين": (1_000_000, 2),
        "مليونا": (1_000_000, None),
        "ملايين": (1_000_000, None),
        "مليار": (1_000_000_000, 1),
        "ملياران": (1_000_000_000, 2),
        "مليارين": (1_000_000_000, 2),
        "مليارا": (1_000_000_000, None),
        "مليارات": (1_000_000_000, None),
    }
    _digit_translation = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
    _currency_units = {
        "USD": (
            (
                "دولار أمريكي",
                "دولاران أمريكيان",
                "دولارات أمريكية",
                "دولاراً أمريكياً",
            ),
            ("سنت", "سنتان", "سنتات", "سنتاً"),
            2,
        ),
        "SAR": (
            ("ريال", "ريالان", "ريالات", "ريالاً"),
            ("هللة", "هللتان", "هللات", "هللة"),
            2,
        ),
        "EGP": (
            ("جنيه", "جنيهان", "جنيهات", "جنيهاً"),
            ("قرش", "قرشان", "قروش", "قرش"),
            2,
        ),
        # CLDR's ar_ER locale gives the invariant localized ERN name; the UN
        # multilingual currency list attests سنت / سنتات for cents.
        "ERN": (
            ("ناكفا أريتري",) * 4,
            ("سنت", "سنتان", "سنتات", "سنتاً"),
            2,
        ),
        "KWD": (
            ("دينار", "ديناران", "دينارات", "ديناراً"),
            ("فلس", "فلسان", "فلس", "فلس"),
            3,
        ),
        "JOD": (
            ("دينار", "ديناران", "دينارات", "ديناراً"),
            ("فلس", "فلسان", "فلس", "فلس"),
            3,
        ),
        "AED": (
            ("درهم", "درهمان", "دراهم", "درهماً"),
            ("فلس", "فلسان", "فلوس", "فلس"),
            2,
        ),
        "TND": (
            ("دينار", "ديناران", "دينارات", "ديناراً"),
            ("مليم", "مليمان", "مليمات", "مليم"),
            3,
        ),
        "OMR": (
            ("ريال عماني", "ريالان عمانيان", "ريالات عمانية", "ريالاً عمانياً"),
            ("بيسة", "بيستان", "بيسات", "بيسة"),
            3,
        ),
        "QAR": (
            ("ريال قطري", "ريالان قطريان", "ريالات قطرية", "ريالاً قطرياً"),
            ("درهم", "درهمان", "دراهم", "درهماً"),
            2,
        ),
        "BHD": (
            ("دينار بحريني", "ديناران بحرينيان", "دنانير بحرينية", "ديناراً بحرينياً"),
            ("فلس", "فلسان", "فلوس", "فلساً"),
            3,
        ),
        "LYD": (
            ("دينار ليبي", "ديناران ليبيان", "دنانير ليبية", "ديناراً ليبياً"),
            ("درهم", "درهمان", "دراهم", "درهماً"),
            3,
        ),
        "MAD": (
            ("درهم مغربي", "درهمان مغربيان", "دراهم مغربية", "درهماً مغربياً"),
            ("سنتيم", "سنتيمان", "سنتيمات", "سنتيماً"),
            2,
        ),
        "DZD": (
            ("دينار جزائري", "ديناران جزائريان", "دنانير جزائرية", "ديناراً جزائرياً"),
            ("سنتيم", "سنتيمان", "سنتيمات", "سنتيماً"),
            2,
        ),
        "IQD": (
            ("دينار عراقي", "ديناران عراقيان", "دنانير عراقية", "ديناراً عراقياً"),
            ("فلس", "فلسان", "فلوس", "فلساً"),
            3,
        ),
        "YER": (
            ("ريال يمني", "ريالان يمنيان", "ريالات يمنية", "ريالاً يمنياً"),
            ("فلس", "فلسان", "فلوس", "فلساً"),
            2,
        ),
        "LBP": (
            ("ليرة لبنانية", "ليرتان لبنانيتان", "ليرات لبنانية", "ليرةً لبنانيةً"),
            ("قرش", "قرشان", "قروش", "قرشاً"),
            0,
        ),
        "SDG": (
            ("جنيه سوداني", "جنيهان سودانيان", "جنيهات سودانية", "جنيهاً سودانياً"),
            ("قرش", "قرشان", "قروش", "قرشاً"),
            2,
        ),
        "SSP": (
            (
                "جنيه جنوب السودان",
                "جنيهان من جنوب السودان",
                "جنيهات جنوب السودان",
                "جنيهاً من جنوب السودان",
            ),
            ("قرش", "قرشان", "قروش", "قرشاً"),
            2,
        ),
        "SYP": (
            ("ليرة سورية", "ليرتان سوريتان", "ليرات سورية", "ليرةً سوريةً"),
            ("قرش", "قرشان", "قروش", "قرشاً"),
            2,
        ),
        # CLDR supplies the locale's currency name, but its zero standard
        # fraction digits mean this implementation deliberately handles only
        # whole KMF amounts. Do not turn legacy centime notation into KMF
        # fractional units without a current-use grammar source.
        "KMF": (
            ("فرنك جزر القمر",) * 4,
            ("سنتيم", "سنتيمان", "سنتيمات", "سنتيماً"),
            0,
        ),
        # The Mauritanian ouguiya has five khoums per unit, not a decimal
        # subdivision. Accept only whole-unit MRU amounts until a validated
        # MSA rendering for khoums is available.
        "MRU": (
            (
                "أوقية موريتانية",
                "أوقيتان موريتانيتان",
                "أوقيات موريتانية",
                "أوقية موريتانية",
            ),
            ("خمس",) * 4,
            0,
        ),
        # CLDR Arabic data supplies the localized major-unit name. DJF has
        # zero standard fraction digits, so do not parse legacy centime forms.
        "DJF": (
            (
                "فرنك جيبوتي",
                "فرنكان جيبوتيان",
                "فرنكات جيبوتية",
                "فرنكاً جيبوتياً",
            ),
            ("سنتيم", "سنتيمان", "سنتيمات", "سنتيماً"),
            0,
        ),
        # CLDR supplies the Arabic name and the FCFA symbol. The symbol is
        # shared with XOF, so require the unambiguous ISO code; XAF has no
        # standard minor unit and only whole-unit amounts are accepted.
        "XAF": (
            ("فرنك وسط أفريقي",) * 4,
            ("", "", "", ""),
            0,
        ),
        "ILS": (
            (
                "شيكل إسرائيلي جديد",
                "شيكلان إسرائيليان جديدان",
                "شواكل إسرائيلية جديدة",
                "شيكلاً إسرائيلياً جديداً",
            ),
            ("أغورة", "أغورتان", "أغورات", "أغورة"),
            2,
        ),
        "SOS": (
            (
                "شلن صومالي",
                "شلنان صوماليان",
                "شلنات صومالية",
                "شلناً صومالياً",
            ),
            ("", "", "", ""),
            0,
        ),
    }
    _currency_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/])"
        r"(?P<sign_before>[+\-−]?)(?:(?P<prefix>USD|US\$|SAR|EGP|ERN|KWD|JOD|AED|TND|OMR|QAR|BHD|LYD|MAD|DZD|IQD|YER|LBP|SDG|SSP|SYP|KMF|MRU|DJF|XAF|ILS|SOS|₪)\s*"
        r"(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>\d{1,3}(?:[,٬]\d{3})+|\d+)"
        r"(?:\.(?P<prefix_fraction>\d+))?|"
        r"(?P<suffix_amount>\d{1,3}(?:[,٬]\d{3})+|\d+)"
        r"(?:\.(?P<suffix_fraction>\d+))?\s*"
        r"(?P<suffix>USD|US\$|SAR|EGP|ERN|KWD|JOD|AED|TND|OMR|QAR|BHD|LYD|MAD|DZD|IQD|YER|LBP|SDG|SSP|SYP|KMF|MRU|DJF|XAF|ILS|SOS|₪))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    # CLDR uses FCFA for both XAF and XOF. Preserve the complete amount unless
    # callers provide an unambiguous ISO code.
    _ambiguous_currency_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])FCFA\s*[+\-−]?"
        r"\d+(?:[.,٬٫]\d+)?(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _scientific_number = (
        r"\p{Nd}+(?:[.,٫]\p{Nd}+)?"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*(?:10|\p{Nd}{2})"
        r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*\s*[+\-−]?\p{Nd}+))"
    )
    _scientific_percent_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])"
        rf"(?P<number>[+\-−]?{_scientific_number})%"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+\-]\p{Nd})"
    )
    _currency_scientific_percent_candidate_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        rf"(?:(?:[A-Z]{{3}}|US\$|₪|FCFA)\s*[+\-−]?\s*{_scientific_number}|"
        rf"[+\-−]?{_scientific_number}\s*(?:[A-Z]{{3}}|US\$|₪|FCFA))%"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _number_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])\d+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-]|[.,](?=\d))"
    )
    _arabic_word = re.compile(r"[\u0600-\u06ff]+")

    def __init__(
        self, dialect: str = "msa", *, canonicalize_number_words: bool = True
    ) -> None:
        """Validate MSA selection and configure word-form canonicalization.

        Args:
            dialect: MSA alias. Other dialects are not implemented.
            canonicalize_number_words: Canonicalize number words before digit
                expansion. Disable this when an upstream parser has already
                processed supported word expressions.
        """
        dialect_key = dialect.lower().replace("_", "-")
        if dialect_key not in {"msa", "ar", "arb", "ar-001"}:
            raise NotImplementedError(
                f"Arabic dialect {dialect!r} has no validated number normalizer yet"
            )
        self.dialect = "msa"
        self._canonicalize_number_words_enabled = canonicalize_number_words

    def __call__(self, text: str) -> str:
        """Expand MSA cardinal, decimal, negative, and percentage expressions.

        Args:
            text: Text with supported numeric expressions.

        Returns:
            Text with supported numeric expressions in canonical MSA spelling.
        """
        # Arabic percent sign is equivalent to the percent sign accepted by
        # the shared numeric syntax helper.
        text = text.translate(str.maketrans({"٪": "%", "٫": "."}))
        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text,
            r"USD|US\$|SAR|EGP|ERN|KWD|JOD|AED|TND|OMR|QAR|BHD|LYD|MAD|DZD|IQD|YER|LBP|SDG|SSP|SYP|KMF|MRU|DJF|XAF|ILS|SOS|₪",
        )
        # Normalize written forms before expanding digits so generated words
        # are not accidentally parsed a second time as input variants.
        if self._canonicalize_number_words_enabled:
            text = self._canonicalize_number_words(text)
        text = text.translate(self._digit_translation)
        text, protected = self.protect_unsupported_numbers(text)
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = self._replace_currency_amounts(text)
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="فاصلة",
            negative_word="سالب",
            percent_words=" بالمائة",
            grouping_separators=("٬",),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        text = self._number_pattern.sub(self._replace_digits, text)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _is_supported_decimal_percent(cls, token: str) -> bool:
        """Validate a complete MSA decimal or percentage expression."""
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(".",),
            grouping_separators=("٬",),
            ambiguous_three_digit_fraction=False,
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse an Arabic scientific literal without evaluating its exponent."""
        mantissa = regex.split(r"[eE]|[xX×*·⋅]", token, maxsplit=1)[0]
        if regex.search(r"\p{Nd},\p{Nd}{3}$", mantissa):
            # Without a locale setting, a three-digit comma suffix can mean
            # either a decimal mantissa or a grouped integer.
            return None
        separator = "," if "," in token else "."
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=separator, max_value=cls.max_value
        )

    @classmethod
    def _is_supported_scientific_percentage(cls, token: str) -> bool:
        match = cls._scientific_percent_pattern.fullmatch(token.strip())
        if match is None:
            return False
        parts = cls._scientific_components(match.group("number"))
        if parts is None:
            return False
        _, integer_digits, _, _, _ = parts
        return not (len(integer_digits) > 1 and integer_digits.startswith("0"))

    def _replace_scientific_percentages(self, text: str) -> str:
        """Render MSA scientific percentages without evaluating powers."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_scientific_percentage(token):
                return token
            number = match.group("number")
            numeric = regex.fullmatch(rf"[+\-−]?{self._scientific_number}", number)
            if numeric is None:
                return token
            return f"{self._replace_scientific_expression(numeric)} بالمائة"

        return self._scientific_percent_pattern.sub(replace, text)

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Accept supported numeric and explicitly coded currency forms."""
        if cls._is_supported_scientific_percentage(token):
            return True
        if cls._currency_scientific_percent_candidate_pattern.fullmatch(token.strip()):
            return False
        if cls._is_supported_currency_amount(token):
            return True
        if cls._is_supported_decimal_percent(token):
            return True
        parts = cls._scientific_components(token)
        if parts is None:
            return False
        _, integer_digits, _, _, _ = parts
        return not (len(integer_digits) > 1 and integer_digits.startswith("0"))

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render a scientific literal in canonical MSA words."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return match.group()
        mantissa = self._spell(int(integer_digits or "0"))
        if fraction_digits:
            mantissa += " فاصلة " + " ".join(
                self._ones[int(digit)] for digit in fraction_digits
            )
        if sign in {"-", "−"}:
            mantissa = "سالب " + mantissa
        elif sign == "+":
            mantissa = "موجب " + mantissa
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "سالب " + exponent
        elif exponent_sign == "+":
            exponent = "موجب " + exponent
        return f"{mantissa} مضروب في عشرة أس {exponent}"

    def protect_unsupported_numbers(self, text: str) -> tuple[str, list[str]]:
        """Preserve unsupported numeric forms while allowing supported syntax."""
        text = text.translate(str.maketrans({"٪": "%", "٫": "."}))
        additional_pattern = regex.compile(
            rf"(?:{self._currency_pattern.pattern}|"
            rf"{self._ambiguous_currency_pattern.pattern}|"
            rf"{self._scientific_percent_pattern.pattern}|"
            rf"{self._currency_scientific_percent_candidate_pattern.pattern})",
            flags=self._currency_pattern.flags
            | self._ambiguous_currency_pattern.flags
            | self._scientific_percent_pattern.flags
            | self._currency_scientific_percent_candidate_pattern.flags,
        )
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=additional_pattern,
        )

    @classmethod
    def _parse_currency_amount(cls, token: str):
        """Validate and parse one explicit ISO currency amount exactly."""
        match = cls._currency_pattern.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return None
        code = (match.group("prefix") or match.group("suffix")).upper()
        if code == "US$":
            code = "USD"
        if code == "₪":
            code = "ILS"
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        fraction = match.group("prefix_fraction") or match.group("suffix_fraction")
        precision = cls._currency_units[code][2]
        if fraction is not None and len(fraction) > precision:
            return None
        groups = regex.split(r"[,٬]", amount)
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        integer_digits = regex.sub(r"[,٬]", "", amount)
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return None
        value = int(integer_digits)
        if value > cls.max_value:
            return None
        sign = match.group("sign_before") or match.group("sign_after") or ""
        return code, value, fraction, sign

    @classmethod
    def _is_supported_currency_amount(cls, token: str) -> bool:
        return cls._parse_currency_amount(token) is not None

    @staticmethod
    def _currency_noun(value: int, forms: tuple[str, str, str, str]) -> str:
        """Select a currency noun form from standard Arabic number agreement."""
        final_two = value % 100
        if final_two == 2 and value == 2:
            return forms[1]
        if 3 <= final_two <= 10:
            return forms[2]
        if 11 <= final_two <= 99:
            return forms[3]
        return forms[0]

    def _spell_currency_major(self, value: int) -> str:
        """Use construct forms for dual scales before a currency noun."""
        words = self._spell(value)
        if value == 200:
            return "مئتا"
        for scale, forms in self._scale_words.items():
            coefficient = value // scale % 1000
            if coefficient == 2 and value == 2 * scale:
                return forms[3]
            if coefficient >= 11 and coefficient % 100 >= 11:
                words = words.replace(forms[3], forms[0], 1)
        return words

    def _spell_currency_subunit(self, value: int) -> str:
        """Spell a subunit count with feminine agreement, as in the references."""
        feminine = (
            "",
            "إحدى",
            "اثنتان",
            "ثلاث",
            "أربع",
            "خمس",
            "ست",
            "سبع",
            "ثمان",
            "تسع",
            "عشر",
            "إحدى عشرة",
            "اثنتا عشرة",
            "ثلاث عشرة",
            "أربع عشرة",
            "خمس عشرة",
            "ست عشرة",
            "سبع عشرة",
            "ثماني عشرة",
            "تسع عشرة",
        )
        hundreds, remainder = divmod(value, 100)
        if value == 200:
            return "مئتا"
        parts = [self._hundreds[hundreds]] if hundreds else []
        if remainder:
            if parts:
                parts.append("و")
            if remainder < 20:
                parts.append(feminine[remainder])
            else:
                tens, ones = divmod(remainder, 10)
                if ones:
                    parts.extend((feminine[ones], "و"))
                parts.append(self._tens[tens])
        return " ".join(parts) if parts else self._spell(0)

    def _replace_currency_amounts(self, text: str) -> str:
        """Render explicitly coded Arab-region currency amounts."""

        def replace(match: regex.Match[str]) -> str:
            parsed = self._parse_currency_amount(match.group())
            if parsed is None:
                return match.group()
            code, value, fraction, sign = parsed
            major_forms, minor_forms, precision = self._currency_units[code]
            if code == "USD" and value == 1:
                words = "دولار أمريكي واحد"
            elif code == "USD" and value == 2:
                words = "دولاران أمريكيان"
            elif code == "BHD" and value == 1:
                words = "دينار بحريني واحد"
            elif code == "BHD" and value == 2:
                words = "ديناران بحرينيان"
            elif code == "LYD" and value == 1:
                words = "دينار ليبي واحد"
            elif code == "LYD" and value == 2:
                words = "ديناران ليبيان"
            elif code == "MAD" and value == 1:
                words = "درهم مغربي واحد"
            elif code == "MAD" and value == 2:
                words = "درهمان مغربيان"
            elif code == "DZD" and value == 1:
                words = "دينار جزائري واحد"
            elif code == "DZD" and value == 2:
                words = "ديناران جزائريان"
            elif code == "IQD" and value == 1:
                words = "دينار عراقي واحد"
            elif code == "IQD" and value == 2:
                words = "ديناران عراقيان"
            elif code == "YER" and value == 1:
                words = "ريال يمني واحد"
            elif code == "YER" and value == 2:
                words = "ريالان يمنيان"
            elif code == "LBP" and value == 1:
                words = "ليرة لبنانية واحدة"
            elif code == "LBP" and value == 2:
                words = "ليرتان لبنانيتان"
            elif code == "LBP":
                words = self._spell_currency_subunit(value)
                words += " " + self._currency_noun(value, major_forms)
            elif code == "SDG" and value == 1:
                words = "جنيه سوداني واحد"
            elif code == "SDG" and value == 2:
                words = "جنيهان سودانيان"
            elif code == "SSP" and value == 1:
                words = "جنيه جنوب السودان واحد"
            elif code == "SSP" and value == 2:
                words = "جنيهان من جنوب السودان"
            elif code == "SYP" and value == 1:
                words = "ليرة سورية واحدة"
            elif code == "SYP" and value == 2:
                words = "ليرتان سوريتان"
            elif code == "DJF" and value == 1:
                words = "فرنك جيبوتي واحد"
            elif code == "DJF" and value == 2:
                words = "فرنكان جيبوتيان"
            elif code == "ILS" and value == 1:
                words = "شيكل إسرائيلي جديد واحد"
            elif code == "ILS" and value == 2:
                words = "شيكلان إسرائيليان جديدان"
            elif code == "SOS" and value == 1:
                words = "شلن صومالي واحد"
            elif code == "SOS" and value == 2:
                words = "شلنان صوماليان"
            elif code == "SYP":
                words = self._spell_currency_subunit(value)
                words += " " + self._currency_noun(value, major_forms)
            elif code in {"OMR", "QAR"} and value == 1:
                words = "ريال عماني واحد" if code == "OMR" else "ريال قطري واحد"
            elif code in {"OMR", "QAR"} and value == 2:
                words = "ريالان عمانيان" if code == "OMR" else "ريالان قطريان"
            else:
                words = self._spell_currency_major(value)
                words += " " + self._currency_noun(value, major_forms)
            if fraction is not None:
                minor_value = int(fraction.ljust(precision, "0"))
                if minor_value:
                    if code == "USD" and minor_value == 1:
                        minor_words = "سنت واحد"
                    elif code == "USD" and minor_value == 2:
                        minor_words = "سنتان"
                    elif code == "OMR" and minor_value == 1:
                        minor_words = "بيسة واحدة"
                    elif code == "OMR" and minor_value == 2:
                        minor_words = "بيستان"
                    elif code == "QAR" and minor_value == 1:
                        minor_words = "درهم واحد"
                    elif code == "QAR" and minor_value == 2:
                        minor_words = "درهمان"
                    elif code == "BHD" and minor_value == 1:
                        minor_words = "فلس واحد"
                    elif code == "BHD" and minor_value == 2:
                        minor_words = "فلسان"
                    elif code == "LYD" and minor_value == 1:
                        minor_words = "درهم واحد"
                    elif code == "LYD" and minor_value == 2:
                        minor_words = "درهمان"
                    elif code == "MAD" and minor_value == 1:
                        minor_words = "سنتيم واحد"
                    elif code == "MAD" and minor_value == 2:
                        minor_words = "سنتيمان"
                    elif code == "DZD" and minor_value == 1:
                        minor_words = "سنتيم واحد"
                    elif code == "DZD" and minor_value == 2:
                        minor_words = "سنتيمان"
                    elif code == "IQD" and minor_value == 1:
                        minor_words = "فلس واحد"
                    elif code == "IQD" and minor_value == 2:
                        minor_words = "فلسان"
                    elif code == "YER" and minor_value == 1:
                        minor_words = "فلس واحد"
                    elif code == "YER" and minor_value == 2:
                        minor_words = "فلسان"
                    elif code == "SDG" and minor_value == 1:
                        minor_words = "قرش واحد"
                    elif code == "SDG" and minor_value == 2:
                        minor_words = "قرشان"
                    elif code == "SSP" and minor_value == 1:
                        minor_words = "قرش واحد"
                    elif code == "SSP" and minor_value == 2:
                        minor_words = "قرشان"
                    elif code == "ILS" and minor_value == 1:
                        minor_words = "أغورة واحدة"
                    elif code == "ILS" and minor_value == 2:
                        minor_words = "أغورتان"
                    elif code == "SYP" and minor_value == 1:
                        minor_words = "قرش واحد"
                    elif code == "SYP" and minor_value == 2:
                        minor_words = "قرشان"
                    elif code == "ERN" and minor_value == 1:
                        minor_words = "سنت واحد"
                    elif code == "ERN" and minor_value == 2:
                        minor_words = "سنتان"
                    else:
                        minor_words = (
                            self._spell_currency_major(minor_value)
                            if code
                            in {
                                "QAR",
                                "BHD",
                                "LYD",
                                "MAD",
                                "DZD",
                                "IQD",
                                "YER",
                                "SDG",
                                "SSP",
                                "SYP",
                                "ERN",
                            }
                            else self._spell_currency_subunit(minor_value)
                        )
                        minor_words += " " + self._currency_noun(
                            minor_value, minor_forms
                        )
                    words += " و " + minor_words
            if sign in {"-", "−"}:
                words = "سالب " + words
            elif sign == "+":
                words = "موجب " + words
            return words

        return self._currency_pattern.sub(replace, text)

    def _replace_digits(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    @staticmethod
    def _normalize_word(word: str) -> str:
        word = "".join(
            char
            for char in unicodedata.normalize("NFD", word)
            if unicodedata.category(char) != "Mn"
        )
        return word.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"}))

    def _canonicalize_number_words(self, text: str) -> str:
        matches = list(self._arabic_word.finditer(text))
        replacements = []
        index = 0
        while index < len(matches):
            best = None
            for end in range(min(len(matches), index + 16), index, -1):
                first, last = matches[index], matches[end - 1]
                if any(
                    not gap.isspace()
                    for gap in [
                        text[matches[j].end() : matches[j + 1].start()]
                        for j in range(index, end - 1)
                    ]
                ):
                    continue
                phrase = text[first.start() : last.end()]
                value = self._parse_words(phrase)
                if value is not None:
                    best = (end, first.start(), last.end(), self._spell(value))
                    break
            if best is None:
                index += 1
                continue
            end, start, stop, replacement = best
            if text[start:stop] != replacement:
                replacements.append((start, stop, replacement))
            index = end
        for start, stop, replacement in reversed(replacements):
            text = text[:start] + replacement + text[stop:]
        return text

    def _parse_words(self, phrase: str) -> int | None:
        words = [
            self._normalize_word(word) for word in self._arabic_word.findall(phrase)
        ]
        expanded = []
        for word in words:
            if word == "و":
                continue
            if (
                word not in self._word_values
                and word not in self._hundred_values
                and word not in self._scale_values
            ):
                if (
                    word.startswith("و")
                    and word[1:]
                    in self._word_values | self._hundred_values | self._scale_values
                ):
                    word = word[1:]
                else:
                    return None
            expanded.append(word)
        if not expanded:
            return None
        total = 0
        group_words = []
        previous_scale = self.max_value * 10
        for word in expanded:
            scale_entry = self._scale_values.get(word)
            if scale_entry is None:
                group_words.append(word)
                continue
            scale, default_multiplier = scale_entry
            if scale >= previous_scale:
                return None
            group = (
                self._parse_under_thousand(group_words)
                if group_words
                else default_multiplier
            )
            if group is None or group == 0 or group > 999:
                return None
            if group_words and default_multiplier not in (None, 1):
                return None
            if group is None:
                return None
            total += group * scale
            group_words = []
            previous_scale = scale
        remainder = self._parse_under_thousand(group_words) if group_words else 0
        if remainder is None:
            return None
        value = total + remainder
        return value if value <= self.max_value else None

    def _parse_under_thousand(self, words: list[str]) -> int | None:
        if not words:
            return 0
        if words == ["صفر"]:
            return 0
        if (
            len(words) >= 2
            and words[0] in self._word_values
            and words[1] in {"مائة", "مئة"}
        ):
            multiplier = self._word_values[words[0]]
            if not 1 <= multiplier <= 9:
                return None
            words = [str(multiplier * 100)] + words[2:]
        hundred = self._hundred_values.get(words[0])
        if hundred is None and words[0].isdigit():
            hundred = int(words[0])
        if hundred is not None:
            if len(words) == 1:
                return hundred
            rest = self._parse_below_hundred(words[1:])
            return hundred + rest if rest is not None and rest > 0 else None
        return self._parse_below_hundred(words)

    def _parse_below_hundred(self, words: list[str]) -> int | None:
        values = [self._word_values.get(word) for word in words]
        if len(values) == 1 and values[0] is not None:
            return values[0]
        if len(values) == 2 and all(value is not None for value in values):
            first, second = values
            if 1 <= first <= 9 and 10 <= second <= 90:
                return first + second
            if 10 <= first <= 90 and 1 <= second <= 9:
                return first + second
        return None

    def _under_thousand(self, value: int) -> str:
        if value == 0:
            return ""
        words = []
        hundreds, remainder = divmod(value, 100)
        if hundreds:
            words.append(self._hundreds[hundreds])
        if remainder:
            if words:
                words.append("و")
            if remainder >= 20:
                tens, ones = divmod(remainder, 10)
                if ones:
                    words.extend((self._ones[ones], "و"))
                words.append(self._tens[tens])
            else:
                words.append(self._ones[remainder])
        return " ".join(words)

    def _scale_form(self, group: int, scale: int) -> str:
        singular, dual, plural, accusative = self._scale_words[scale]
        if group == 1:
            return singular
        if group == 2:
            return dual
        if 3 <= group % 100 <= 10:
            return plural
        if group % 100 >= 11:
            return accusative
        return singular

    def _spell(self, value: int) -> str:
        if value == 0:
            return "صفر"
        groups = []
        for scale in (1_000_000_000, 1_000_000, 1_000):
            group, value = divmod(value, scale)
            if not group:
                continue
            if group == 1:
                phrase = self._scale_words[scale][0]
            elif group == 2:
                phrase = self._scale_words[scale][1]
            else:
                phrase = " ".join(
                    part
                    for part in (
                        self._under_thousand(group),
                        self._scale_form(group, scale),
                    )
                    if part
                )
            groups.append(phrase)
        if value:
            groups.append(self._under_thousand(value))
        return " و ".join(groups)


class ArabicWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse sourced Modern Standard Arabic cardinal expressions into digits.

    The parser accepts unvocalized spelling and supported case/gender variants,
    enforces Arabic conjunction order in compound cardinals, and leaves
    unsupported numeric constructions unchanged.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words normalizer.
        digits_to_words_normalizer: Configured paired normalizer retained for API
            compatibility; the parser does not inspect its generated forms.
        dialect: Explicitly selected Arabic variety; only MSA is supported.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = ArabicDigitsToWordsNumberNormalizer
    max_value = ArabicDigitsToWordsNumberNormalizer.max_value
    joined_prefixes = ("و",)

    _small = {
        _normalize_arabic_word(word): value
        for word, value in {
            "صفر": 0,
            "واحد": 1,
            "واحدة": 1,
            "احد": 1,
            "احدى": 1,
            "اثنان": 2,
            "اثنين": 2,
            "اثنا": 2,
            "اثني": 2,
            "اثنتان": 2,
            "اثنتين": 2,
            "اثنتا": 2,
            "اثنتي": 2,
            "ثلاثة": 3,
            "ثلاث": 3,
            "اربعة": 4,
            "اربع": 4,
            "خمسة": 5,
            "خمس": 5,
            "ستة": 6,
            "ست": 6,
            "سبعة": 7,
            "سبع": 7,
            "ثمانية": 8,
            "ثماني": 8,
            "ثمان": 8,
            "تسعة": 9,
            "تسع": 9,
            "عشرة": 10,
            "عشر": 10,
        }.items()
    }
    _tens = {
        _normalize_arabic_word(word): value
        for word, value in {
            "عشرون": 20,
            "عشرين": 20,
            "ثلاثون": 30,
            "ثلاثين": 30,
            "اربعون": 40,
            "اربعين": 40,
            "خمسون": 50,
            "خمسين": 50,
            "ستون": 60,
            "ستين": 60,
            "سبعون": 70,
            "سبعين": 70,
            "ثمانون": 80,
            "ثمانين": 80,
            "تسعون": 90,
            "تسعين": 90,
        }.items()
    }
    _hundreds = {
        _normalize_arabic_word(word): value
        for word, value in {
            "مائة": 100,
            "مئة": 100,
            "مائه": 100,
            "مئه": 100,
            "مئتان": 200,
            "مائتان": 200,
            "مئتين": 200,
            "مائتين": 200,
            "مئتا": 200,
            "مائتا": 200,
            "ثلاثمائة": 300,
            "ثلاثمئة": 300,
            "ثلاثمائه": 300,
            "اربعُمائة": 400,
            "اربعمائة": 400,
            "اربعمئة": 400,
            "اربعمائه": 400,
            "خمسمائة": 500,
            "خمسمئة": 500,
            "خمسمائه": 500,
            "ستمائة": 600,
            "ستمئة": 600,
            "ستمائه": 600,
            "سبعمائة": 700,
            "سبعمئة": 700,
            "سبعمائه": 700,
            "ثمانمائة": 800,
            "ثمانمئة": 800,
            "ثمانمائه": 800,
            "تسعمائة": 900,
            "تسعمئة": 900,
            "تسعمائه": 900,
        }.items()
    }
    _scales = {
        _normalize_arabic_word(word): value
        for word, value in {
            "الف": (1_000, "singular", 1),
            "الفان": (1_000, "dual", 2),
            "الفين": (1_000, "dual", 2),
            "الاف": (1_000, "plural", None),
            "الفا": (1_000, "dual_or_accusative", 2),
            "مليون": (1_000_000, "singular", 1),
            "مليونان": (1_000_000, "dual", 2),
            "مليونين": (1_000_000, "dual", 2),
            "ملايين": (1_000_000, "plural", None),
            "مليونا": (1_000_000, "dual_or_accusative", 2),
            "مليار": (1_000_000_000, "singular", 1),
            "ملياران": (1_000_000_000, "dual", 2),
            "مليارين": (1_000_000_000, "dual", 2),
            "مليارات": (1_000_000_000, "plural", None),
            "مليارا": (1_000_000_000, "dual_or_accusative", 2),
        }.items()
    }
    # Ryding §15.1.3 and §15.1.9 show the gender-polarity forms for 3–10
    # counted masculine nouns, including ألف. The scale nouns ألف، مليون,
    # and مليار are masculine; only these listed forms are accepted before
    # their plural forms when the coefficient is a bare 3–10 numeral.
    _masculine_scale_plural_forms = {
        3: "ثلاثة",
        4: "اربعة",
        5: "خمسة",
        6: "ستة",
        7: "سبعة",
        8: "ثمانية",
        9: "تسعة",
        10: "عشرة",
    }
    _lexical_words = set(_small) | set(_tens) | set(_hundreds) | set(_scales)
    _number_words = _lexical_words | {"و"}
    _unsupported_context = {
        _normalize_arabic_word(word)
        for word in {
            "فاصلة",
            "فاصله",
            "نقطة",
            "نقطه",
            "سالب",
            "سالبة",
            "ناقص",
            "زائد",
            "بالمئة",
            "بالمائة",
            "في",
            "المئة",
            "المائة",
            "درهم",
            "دراهم",
            "دينار",
            "دنانير",
            "دولار",
            "دولارات",
            "ريال",
            "ريالات",
            "جنيه",
            "جنيهات",
            "يورو",
            "قرش",
            "قروش",
            "فلس",
            "فلوس",
            "ساعة",
            "ساعات",
            "دقيقة",
            "دقائق",
            "ثانية",
            "ثوان",
            "يوم",
            "أيام",
            "ايام",
            "شهر",
            "أشهر",
            "اشهر",
            "سنة",
            "سنوات",
            "عام",
            "أعوام",
            "اعوام",
            "يناير",
            "فبراير",
            "مارس",
            "أبريل",
            "ابريل",
            "مايو",
            "يونيو",
            "يوليو",
            "أغسطس",
            "اغسطس",
            "سبتمبر",
            "أكتوبر",
            "اكتوبر",
            "نوفمبر",
            "ديسمبر",
            # The MSA numeral table lists gendered ordinal forms through
            # twentieth; use them only to prevent partial cardinal matches.
            # https://modern-standard-arabic.net/en/ee_chapters/the-numerals/
            "الأول",
            "الاول",
            "أول",
            "اول",
            "أولى",
            "اولى",
            "الأولى",
            "الاولى",
            "ثان",
            "ثاني",
            "ثانية",
            "الثاني",
            "الثانية",
            "ثالث",
            "ثالثة",
            "الثالث",
            "الثالثة",
            "رابع",
            "رابعة",
            "الرابع",
            "الرابعة",
            "خامس",
            "خامسة",
            "الخامس",
            "الخامسة",
            "سادس",
            "سادسة",
            "السادس",
            "السادسة",
            "سابع",
            "سابعة",
            "السابع",
            "السابعة",
            "ثامن",
            "ثامنة",
            "الثامن",
            "الثامنة",
            "تاسع",
            "تاسعة",
            "التاسع",
            "التاسعة",
            "عاشر",
            "عاشرة",
            "العاشر",
            "العاشرة",
            "حادي",
            "حادية",
            "الحادي",
            "الحادية",
        }
    }

    def __init__(self, dialect: str = "msa") -> None:
        """Validate MSA selection and retain the prior constructor contract.

        Args:
            dialect: MSA alias. Other dialects are not implemented.
        """
        self.digits_to_words_normalizer = ArabicDigitsToWordsNumberNormalizer(dialect)
        self.dialect = self.digits_to_words_normalizer.dialect

    @classmethod
    def _normalize_word(cls, word: str) -> str:
        """Normalize Arabic tokens while distinguishing ``wa-ʾaḥad``.

        The conjunction is attached in Arabic orthography. In ``وأحد عشر``
        (and eleven), the first token is conjunction ``و`` plus ``أحد``; it
        must not collapse to the separate lexical cardinal ``واحد`` (one).
        Preserve that distinction with an internal token marker before the
        general hamzated-alif folding.
        """
        normalized = unicodedata.normalize("NFC", word)
        normalized = "".join(
            char
            for char in normalized
            if char != "ـ"
            and (
                unicodedata.category(char) != "Mn"
                or char in {"\u0653", "\u0654", "\u0655"}
            )
        )
        if normalized.startswith("وأ"):
            return "__wa_hamza_ahad__"
        return _normalize_arabic_word(word)

    @classmethod
    def _expand_word(cls, word: str) -> list[str]:
        """Split a conjunction prefix only when its remainder is cardinal.

        Keep definite articles intact: for example, ``العشرون`` is an ordinal
        decade, not the cardinal ``عشرون``.
        """
        word = cls._normalize_word(word)
        if word == "__wa_hamza_ahad__":
            return ["و", "احد"]
        if word == "و" or word in cls._lexical_words:
            return [word]
        if word.startswith("و"):
            remainder = word[1:]
            if remainder in cls._lexical_words:
                return ["و", remainder]
        return [word]

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        expanded = cls._expand_word(word)
        return (
            cls._normalize_word(word) != "و"
            and bool(expanded)
            and all(part in cls._number_words for part in expanded)
        )

    @classmethod
    def _is_number_linker(cls, word: str) -> bool:
        return cls._normalize_word(word) == "و"

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        return cls._normalize_word(word) != "و" and cls._is_number_word(word)

    @classmethod
    def _is_number_boundary(cls, words: list[str], start: int, end: int) -> bool:
        """Treat a failed wa-linked unit construction as an independent list.

        Valid MSA compounds are consumed by the parser as a whole. If that
        parse fails and the next token has conjunction-prefixed number words,
        the conjunction separates adjacent values (for example, five and six).
        """
        next_parts = cls._expand_word(words[end])
        return len(next_parts) == 2 and next_parts[0] == "و"

    @classmethod
    def _parse_below_hundred(cls, words: list[str]) -> int | None:
        if len(words) == 1:
            word = words[0]
            if word in cls._small:
                return cls._small[word]
            return cls._tens.get(word)
        if len(words) == 2:
            first, second = words
            if second in {"عشر", "عشرة"}:
                if second == "عشر":
                    if first == "احد":
                        return 11
                    if first in {"اثنا", "اثني"}:
                        return 12
                    for value in range(3, 10):
                        if first == cls._masculine_scale_plural_forms[value]:
                            return 10 + value
                else:
                    if first == "احدى":
                        return 11
                    if first in {"اثنتا", "اثنتي"}:
                        return 12
                    for value in range(3, 10):
                        if first == cls._masculine_scale_plural_forms[value][:-1]:
                            return 10 + value
        if len(words) == 3 and words[1] == "و":
            unit = cls._small.get(words[0])
            tens = cls._tens.get(words[2])
            if unit is not None and 1 <= unit <= 9 and tens is not None:
                return unit + tens
        return None

    @classmethod
    def _parse_under_thousand(cls, words: list[str]) -> int | None:
        if not words:
            return None
        if len(words) == 1:
            if words[0] in cls._small:
                return cls._small[words[0]]
            if words[0] in cls._hundreds:
                return cls._hundreds[words[0]]
            return cls._parse_below_hundred(words)

        # Three-to-nine plus ``mi'a`` is a separate, attested hundred form.
        if len(words) == 2 and words[1] in {"مائة", "مئة"}:
            unit = cls._small.get(words[0])
            return unit * 100 if unit is not None and 3 <= unit <= 9 else None

        hundred = cls._hundreds.get(words[0])
        if hundred is not None:
            if len(words) == 1:
                return hundred
            if len(words) >= 3 and words[1] == "و":
                remainder = cls._parse_below_hundred(words[2:])
                if remainder is not None and remainder > 0:
                    return hundred + remainder
            return None
        return cls._parse_below_hundred(words)

    @classmethod
    def _valid_scale_form(cls, scale_form: str, value: int) -> bool:
        remainder = value % 100
        if scale_form == "dual":
            return value == 2
        if scale_form == "plural":
            return 3 <= remainder <= 10
        if scale_form == "dual_or_accusative":
            return value == 2 or remainder >= 11
        # Singular scale nouns follow 1, 11–99, and hundreds; only 2 and
        # 3–10 take the dual and plural forms respectively. The final two
        # digits determine agreement for compound coefficients such as
        # خمسة وعشرون ألف (25,000) and ثلاثمائة وخمسة وعشرون ألف (325,000).
        return value == 1 or (value != 2 and remainder not in range(3, 11))

    @classmethod
    def _valid_masculine_scale_coefficient(cls, words: list[str]) -> bool:
        """Check gender polarity of the final coefficient component.

        Arabic agreement before a scale noun is determined by the final
        component of a compound numeral. In particular, compounds such as
        ``مئة وثلاثة آلاف`` retain the feminine-form numeral required by the
        masculine scale noun ``ألف``.
        """
        if not words:
            return True

        if len(words) >= 3 and words[0] in cls._hundreds and words[1] == "و":
            return cls._valid_masculine_scale_coefficient(words[2:])

        if len(words) == 1:
            value = cls._small.get(words[0])
            if value is None:
                return True
            if 3 <= value <= 10:
                return words[0] == cls._masculine_scale_plural_forms[value]
            if value == 1:
                return words[0] in {"واحد", "احد"}
            if value == 2:
                return words[0] in {"اثنان", "اثنين", "اثنا", "اثني"}
            return True

        if len(words) == 2 and words[1] in {"عشر", "عشرة"}:
            value = cls._parse_below_hundred(words)
            if value is None:
                return False
            if value == 11:
                return words == ["احد", "عشر"]
            if value == 12:
                return words[0] in {"اثنا", "اثني"} and words[1] == "عشر"
            if 13 <= value <= 19:
                return (
                    words[0] == cls._masculine_scale_plural_forms[value - 10]
                    and words[1] == "عشر"
                )
            return True

        if len(words) == 3 and words[1] == "و" and words[2] in cls._tens:
            value = cls._small.get(words[0])
            if value is None:
                return True
            if value == 1:
                return words[0] in {"واحد", "احد"}
            if value == 2:
                return words[0] in {"اثنان", "اثنين", "اثنا", "اثني"}
            if 3 <= value <= 9:
                return words[0] == cls._masculine_scale_plural_forms[value]

        return True

    @classmethod
    def _parse_arabic_span(cls, words: list[str]) -> int | None:
        expanded = []
        for word in words:
            parts = cls._expand_word(word)
            if any(part not in cls._number_words for part in parts):
                return None
            expanded.extend(parts)
        if not expanded or expanded[0] == "و" or expanded[-1] == "و":
            return None

        scale_positions = [
            index for index, word in enumerate(expanded) if word in cls._scales
        ]
        if not scale_positions:
            return cls._parse_under_thousand(expanded)

        total = 0
        previous_scale = cls.max_value + 1
        cursor = 0
        for index in scale_positions:
            scale, scale_form, default = cls._scales[expanded[index]]
            if scale >= previous_scale:
                return None
            coefficient_words = expanded[cursor:index]
            if coefficient_words:
                coefficient = cls._parse_under_thousand(coefficient_words)
                if coefficient is None or coefficient <= 0:
                    return None
                # In the sourced MSA scale forms, 1,000/1,000,000/1,000,000,000
                # are ألف/مليون/مليار without an overt واحد. Keep unsupported
                # coefficient-one variants intact instead of silently
                # canonicalizing them as standard MSA.
                if coefficient == 1:
                    return None
                if scale_form == "dual" or (
                    scale_form == "dual_or_accusative" and coefficient == 2
                ):
                    return None
            else:
                coefficient = default
            if coefficient is None or not cls._valid_scale_form(
                scale_form, coefficient
            ):
                return None
            if not cls._valid_masculine_scale_coefficient(coefficient_words):
                return None
            total += coefficient * scale
            previous_scale = scale
            cursor = index + 1
            if cursor < len(expanded):
                if expanded[cursor] != "و":
                    return None
                cursor += 1

        remainder_words = expanded[cursor:]
        if remainder_words:
            remainder = cls._parse_under_thousand(remainder_words)
            if remainder is None or remainder == 0:
                return None
            total += remainder
        return total if total <= cls.max_value else None

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse the longest valid MSA cardinal beginning at ``start``."""
        stop = start
        while stop < len(words) and (
            cls._is_number_word(words[stop]) or cls._normalize_word(words[stop]) == "و"
        ):
            stop += 1
        for end in range(stop, start, -1):
            source_words = words[start:end]
            expanded = [
                part for word in source_words for part in cls._expand_word(word)
            ]
            if (
                source_words
                and cls._normalize_word(source_words[0]) != "و"
                and expanded
                and expanded[0] == "و"
            ):
                expanded = expanded[1:]
            value = cls._parse_arabic_span(expanded)
            if value is not None:
                return value, end
        return None

    @classmethod
    def _replacement_offsets(
        cls,
        text: str,
        matches: list[re.Match[str]],
        start: int,
        end: int,
    ) -> tuple[int, int]:
        """Retain a conjunction attached before an Arabic number token."""
        token = matches[start].group()
        expanded = cls._expand_word(token)
        if cls._normalize_word(token) != "و" and expanded and expanded[0] == "و":
            replace_start = matches[start].start() + 1
            while (
                replace_start < matches[start].end()
                and unicodedata.category(text[replace_start]) == "Mn"
            ):
                replace_start += 1
            return replace_start, matches[end - 1].end()
        return super()._replacement_offsets(text, matches, start, end)

    @classmethod
    def _is_valid_number_span(
        cls,
        text: str,
        matches: list[re.Match[str]],
        start: int,
        end: int,
    ) -> bool:
        context = []
        previous = cls._previous_word_in_sentence(text, matches, start)
        following = cls._following_word_in_sentence(text, matches, end)
        if previous is not None:
            normalized_previous = cls._normalize_word(previous)
            context.append(normalized_previous)
            if normalized_previous.startswith("و"):
                context.append(normalized_previous[1:])
        if following is not None:
            context.append(cls._normalize_word(following))
        if any(word in cls._unsupported_context for word in context):
            return False
        if following is not None:
            normalized_following = cls._normalize_word(following)
            if (
                normalized_following.startswith("و")
                and normalized_following[1:] in cls._unsupported_context
            ):
                return False
        if (
            cls._normalize_word(following or "") == "و"
            and end + 1 < len(matches)
            and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
            and cls._normalize_word(matches[end + 1].group())
            in cls._unsupported_context
        ):
            return False
        if (
            end + 2 < len(matches)
            and cls._normalize_word(following or "") == "و"
            and cls._tokens_share_sentence(text, matches, end - 1, end + 2)
            and cls._is_number_word(matches[end + 1].group())
            and cls._normalize_word(matches[end + 2].group())
            in cls._unsupported_context
        ):
            return False
        if (
            end + 1 < len(matches)
            and following is not None
            and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
            and len(cls._expand_word(matches[end].group())) == 2
            and cls._expand_word(matches[end].group())[0] == "و"
            and cls._normalize_word(matches[end + 1].group())
            in cls._unsupported_context
        ):
            return False
        if cls._has_adjacent_unsupported_number_symbol(text, matches, start, end):
            return False
        return True
