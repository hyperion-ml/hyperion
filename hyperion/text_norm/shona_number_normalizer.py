"""Shona cardinal, decimal, and source-backed percentage normalization.

References:
https://bantucalculator.com/numbers/sna
https://www.omniglot.com/language/numbers/shona.htm
https://shona.mofeko.com/numbers.html
https://www.researchgate.net/publication/362194777_ChiShona_neMufaro_Introduzione_alla_grammatica_shona_con_elementi_di_storia_della_lingua_e_analisi_contrastiva_shonaswahili
https://shonadictionary.com/word/poshi
https://bantuplaza.com/learn/shona/
https://wikitravel.org/en/Shona_phrasebook#Numbers
https://en.wiktionary.org/wiki/churu
https://books.google.com/books/about/Shona_Companion.html?id=QGEHAQAAIAAJ
https://www.rbz.co.zw/documents/press/2024/July/PRESS_STATEMENT_ON_ZiG_CURRENCY_CODE.pdf
https://lexikos.journals.ac.za/pub/article/view/895/414
https://www.statsbots.org.bw/sites/default/files/Botswana%20Population%20%26%20Housing%20Census%202022%20Analytical%20Report%20Volume%201.pdf
https://www.bankofbotswana.bw/content/history-botswana-currency
https://www.fnc.org.zw/wp-content/uploads/2023/04/Shona-ZimVAC-2022-RLA-Factsheet.pdf
https://www.voashona.com/a/7289118.html
https://github.com/kasahorow/kwl/blob/master/data/english_shona_woaka.tsv

Uses the BantuNomics attested-first counting forms. Million and billion
expressions above one million use independently attested entries or productive
exact-billion composition through 999 billion; mixed billion remainders remain
unchanged until their composition is validated. Negative integers use the attested
mathematical term ``mainasi`` for minus. The converter uses uninflected
standalone number forms; noun-class concords are not inferred. The percentage
converter accepts independently attested whole-number and selected decimal
examples and preserves other percentage expressions. Negative percentages combine the
attested mathematical minus term ``mainasi`` with those supported percentage
phrases as a deterministic scoring convention, not as a sourced quotation.
"""

import re

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)


class ShonaDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Shona cardinal integers, decimals, and percentages.

    Attributes:
        max_value: Largest supported integer token, including exact billion
            multiples through 999 billion.
    """

    max_value = 999_999_999_999
    _BILLION = 1_000_000_000
    _ATTESTED_LARGE_CARDINALS = {
        3_000_000: "mamiriyoni matatu",
        3_300_000: "mamiriyoni matatu nezviuru mazana matatu",
        17_000_000: "mamiriyoni gumi nemanomwe",
        30_000_000: "mamiriyoni makumi matatu",
        200_000_000: "mamiriyoni mazana maviri",
        # The phrases below are finite entries, not a claim that every
        # coefficient/remainder construction through the class limit is
        # validated. Sources include Shona news, public information, and
        # educational material; see the language-support documentation.
        1_000_000_000: "bhiriyoni rimwe",
        2_000_000_000: "mabhiriyoni maviri",
        3_000_000_000: "mabhiriyoni matatu",
        4_000_000_000: "mabhiriyoni mana",
        5_000_000_000: "mabhiriyoni mashanu",
        6_000_000_000: "mabhiriyoni matanhatu",
        7_000_000_000: "mabhiriyoni manomwe",
        62_000_000_000: "mabhiriyoni makumi matanhatu nemaviri",
        420_000_000_000: "mabhiriyoni mazana mana nemakumi maviri",
    }
    _PERCENT_PATTERN = regex.compile(
        r"(?:(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])|(?<=\bne))"
        r"(?P<sign>[+\-−]?)(?P<value>\p{Nd}+)"
        r"(?:\.(?P<fraction>\p{Nd}+))?\s*(?P<percent>[%％])"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _DECIMAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[+\-−]?)(?P<integer>\p{Nd}+)\.(?P<fraction>\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+\-−]\p{Nd})"
    )
    _DECIMAL_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?!ne[+\-−]?\p{Nd})"
        r"[\p{L}\p{M}]*[+\-−]?\p{Nd}+(?:[.,:/+\-−]\p{Nd}++)+"
        r"[\p{L}\p{M}]*"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _MAX_DECIMAL_PLACES = 18
    _DECIMAL_PERCENT_CANDIDATE_PATTERN = regex.compile(
        r"(?:(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])|(?<=\bne))"
        r"[+\-−]?\p{Nd}+\.\p{Nd}+\s*[%％]"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _NEGATIVE_INTEGER_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[\-−])(?P<value>\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/%]|[.,]\p{Nd})"
    )
    # Exact whole-number percentage phrases attested in the Shona Conflict
    # Transformation manual (pp. 4–5). Keep the source's local constructions:
    # it uses ``zvinhu`` for 10/20 and omits an overt noun for several others.
    _ATTESTED_PERCENTAGES = {
        10: "zvinhu gumi kubva muzana",
        20: "zvinhu makumi maviri kubva muzana",
        30: "makumi matatu kubva muzana",
        38: "zvikamu makumi matatu nezvisere kubva muzana",
        50: "makumi mashanu kubva muzana",
        70: "makumi manomwe kubva muzana",
        80: "zvinhu makumi masere kubva muzana",
        84: "zvikamu makumi masere nezvina",
        95: "makumi mapfumbamwe nezvishanu kubva muzana",
    }
    # VOA Shona independently gives 18.4%, 5.4%, 3.5%, and 4.5% in words.
    # Keep these as finite forms; the examples do not establish a productive
    # decimal-percentage grammar for arbitrary values.
    _ATTESTED_DECIMAL_PERCENTAGES = {
        (18, "4"): "zvikamu gumi nesere nezviga zvina kubva muzana",
        (5, "4"): "zvikamu zvishanu nezviga zvina kubva muzana",
        (3, "5"): "zvikamu zvitatu nezviga zvishanu kubva muzana",
        (4, "5"): "zvikamu zvina nezviga zvishanu kubva muzana",
    }
    # The University of Wisconsin Shona buying/selling lesson attests
    # ``dhora rimwe`` and ``madhora mashanu``. Dale's Shona Companion (1986,
    # pp. 230–231) lists the same currency construction for 1–10. Separate
    # sources independently attest Shona price phrases for 12, 15, 20, 30,
    # 35, 40, 50, 85, 100, 195, 200, 250, and 300 dollars. Keep these exact
    # forms finite instead of inferring agreement for unvalidated values.
    _USD_AMOUNT_FORMS = {
        1: "dhora rimwe",
        2: "madhora maviri",
        3: "madhora matatu",
        4: "madhora mana",
        5: "madhora mashanu",
        6: "madhora matanhatu",
        7: "madhora manomwe",
        8: "madhora masere",
        9: "madhora mapfumbamwe",
        10: "madhora gumi",
        12: "madhora gumi nemaviri",
        15: "madhora gumi nemashanu",
        20: "makumi maviri emadhora",
        30: "madhora makumi matatu",
        35: "madhora makumi matatu nemashanu",
        40: "madhora makumi mana",
        50: "madhora makumi mashanu",
        85: "madhora makumi masere nemashanu",
        100: "zana remadhora",
        195: "madhora zana nemakumi mapfumbamwe nemashanu",
        200: "mazana maviri emadhora",
        250: "mazana maviri nemakumi mashanu emadhora",
        300: "mazana matatu emadhora",
    }
    _USD_CENT_AMOUNT_FORMS = {
        4: "masendi mana",
        20: "masendi makumi maviri",
        25: "masendi makumi maviri neshanu",
        30: "masendi makumi matatu",
        50: "masendi makumi mashanu",
        60: "masendi makumi matanhatu",
    }
    _USD_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+])"
        r"(?P<sign_before>[\-−]?)(?:"
        r"(?P<prefix>USD)\s*(?P<sign_after>[\-−]?)\s*(?P<prefix_amount>\p{Nd}+)|"
        r"(?P<suffix_amount>\p{Nd}+)\s*(?P<suffix>USD))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+\-−]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    # The Shona leadership-training text documents ``masendi makumi maviri``;
    # the land booklet documents ``masendi 50-60`` and ``US$25c–US$30c``. Keep
    # fractional support finite until broader currency grammar is sourced.
    # A Shona-subtitled currency discussion independently gives ``masendi mana``
    # for four cents.
    _USD_CENT_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+])(?P<sign_before>[\-−]?)USD\s*"
        r"(?P<sign_after>[\-−]?)\s*"
        r"(?P<amount>0\.(?:04|20|25|30|50|60))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+\-−]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _USD_SYMBOL_CENT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+])(?P<sign_before>[\-−]?)"
        r"US\$\s*(?P<sign_after>[\-−]?)\s*(?P<amount>25|30)c"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+\-−]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _USD_SYMBOL_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<sign>[+\-−]?)US\$\s*"
        r"[+\-−]?\s*\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*c?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _USD_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:[+\-−]?\s*)?(?:"
        r"USD\s*[+\-−]?\s*\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*USD)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _ZIG_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+])"
        r"(?P<sign_before>[\-−]?)(?:"
        r"(?P<prefix>(?i:ZWG|ZiG))\s*(?P<sign_after>[\-−]?)\s*"
        r"(?P<prefix_amount>\p{Nd}+)|"
        r"(?P<suffix_amount>\p{Nd}+)\s*(?P<suffix>(?i:ZWG|ZiG)))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+\-−]\p{Nd})"
    )
    # These currencies have two decimal places. Shona names and agreement for
    # their minor units have not been validated, so read each exact decimal as
    # an ordinary Shona number and retain its ISO code. ZAR and ZMW are
    # included because Shona speakers are documented in South Africa and
    # Zambia, respectively.
    _CODED_CURRENCY_DECIMAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+])"
        r"(?P<sign_before>[+\-−]?)(?:"
        r"(?P<prefix>(?i:ZWG|ZiG|MZN|BWP|ZAR|ZMW))\s*(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>\p{Nd}+\.\p{Nd}{1,2})|"
        r"(?P<suffix_amount>\p{Nd}+\.\p{Nd}{1,2})\s*"
        r"(?P<suffix>(?i:ZWG|ZiG|MZN|BWP|ZAR|ZMW)))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+\-−]\p{Nd})"
    )
    _ZMW_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+])"
        r"(?P<sign_before>[+\-−]?)(?:"
        r"(?P<prefix>ZMW)\s*(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>\p{Nd}+)|"
        r"(?P<suffix_amount>\p{Nd}+)\s*(?P<suffix>ZMW))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+\-−]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _ZMW_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<sign>[+\-−]?)(?:"
        r"ZMW\s*[+\-−]?\s*\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*ZMW)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _ZIG_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<sign>[+\-−]?)(?:(?:ZWG|ZiG)\s*[+\-−]?\s*"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*(?:ZWG|ZiG))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    # Mozambique's national-language list includes Shona, and MZN is the
    # current metical code. Retain the code because a Shona metical name and
    # minor-unit phrase have not been independently validated.
    _MZN_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+])"
        r"(?P<sign_before>[\-−]?)(?:"
        r"(?P<prefix>MZN)\s*(?P<sign_after>[\-−]?)\s*(?P<prefix_amount>\p{Nd}+)|"
        r"(?P<suffix_amount>\p{Nd}+)\s*(?P<suffix>MZN))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+\-−]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _MZN_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<sign>[+\-−]?)(?:"
        r"MZN\s*[+\-−]?\s*\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*MZN)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    # Statistics Botswana lists Shona among languages spoken at home in the
    # country. Render BWP's validated Shona cardinal value but retain the ISO
    # code: a Shona pula/thebe phrase has not been independently established.
    _BWP_INTEGER_TEXT = r"(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
    _BWP_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+])"
        r"(?P<sign_before>[\-−]?)(?:"
        rf"(?P<prefix>BWP)\s*(?P<sign_after>[\-−]?)\s*(?P<prefix_amount>{_BWP_INTEGER_TEXT})|"
        rf"(?P<suffix_amount>{_BWP_INTEGER_TEXT})\s*(?P<suffix>BWP))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+\-−]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _BWP_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<sign>[+\-−]?)(?:"
        r"BWP\s*[+\-−]?\s*\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*BWP)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    # CLDR's Shona currency name is ``Randi``. Keep ZAR support finite to the
    # independently validated ``randi rimwe`` and ``marandi maviri`` forms.
    _ZAR_AMOUNT_FORMS = {1: "randi rimwe", 2: "marandi maviri"}
    _ZAR_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+])"
        r"(?P<sign_before>[\-−]?)(?:"
        r"(?P<prefix>ZAR)\s*(?P<sign_after>[\-−]?)\s*(?P<prefix_amount>\p{Nd}+)|"
        r"(?P<suffix_amount>\p{Nd}+)\s*(?P<suffix>ZAR))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+\-−]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _ZAR_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<sign>[+\-−]?)(?:"
        r"ZAR\s*[+\-−]?\s*\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*ZAR)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    # ``R`` is a rand symbol, but the ISO code is clearer in transcript text.
    # Shield marked R amounts whole without assigning them a currency phrase.
    _AMBIGUOUS_RAND_SYMBOL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<sign>[+\-−]?)(?:"
        r"R\s*[+\-−]?\s*\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*R)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _ones = (
        "zai",
        "motsi",
        "piri",
        "tatu",
        "ina",
        "shanu",
        "tanhatu",
        "nomwe",
        "sere",
        "pfumbamwe",
    )
    _after_ne = (
        "",
        "imwe",
        "mbiri",
        "nhatu",
        "ina",
        "shanu",
        "nhanhatu",
        "nomwe",
        "sere",
        "pfumbamwe",
    )
    _tens_agreement = (
        "",
        "",
        "maviri",
        "matatu",
        "mana",
        "mashanu",
        "matanhatu",
        "manomwe",
        "masere",
        "mapfumbamwe",
    )
    _hundreds_agreement = _tens_agreement
    _thousands_agreement = (
        "",
        "",
        "zviviri",
        "zvitatu",
        "zvina",
        "zvishanu",
        "zvitanhatu",
        "zvinomwe",
        "zvisere",
        "pfumbamwe",
    )

    def __call__(self, text: str) -> str:
        """Expand supported cardinal integers, decimals, and percentages.

        Args:
            text: Text containing Shona cardinal expressions.

        Returns:
            Text with supported digits spelled in Shona.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = self._PERCENT_PATTERN.sub(self._replace_percent, text)
        text = self._DECIMAL_PATTERN.sub(self._replace_decimal, text)
        text = self._NEGATIVE_INTEGER_PATTERN.sub(self._replace_negative, text)
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _is_supported_percentage(cls, token: str) -> bool:
        match = cls._PERCENT_PATTERN.fullmatch(token)
        if match is None:
            return False
        if match.group("sign") == "+":
            return False
        digits = "".join(str(int(char)) for char in match.group("value"))
        if len(digits) > 1 and digits.startswith("0"):
            return False
        fraction = match.group("fraction")
        if fraction is not None:
            fraction_digits = "".join(str(int(char)) for char in fraction)
            return (int(digits), fraction_digits) in cls._ATTESTED_DECIMAL_PERCENTAGES
        return int(digits) in cls._ATTESTED_PERCENTAGES

    @classmethod
    def _is_supported_usd_amount(cls, token: str) -> bool:
        """Check a whole USD amount against the attested Shona price phrases."""
        symbol_cents_match = cls._USD_SYMBOL_CENT_PATTERN.fullmatch(token)
        if symbol_cents_match is not None:
            return not (
                symbol_cents_match.group("sign_before")
                and symbol_cents_match.group("sign_after")
            )
        cents_match = cls._USD_CENT_AMOUNT_PATTERN.fullmatch(token)
        if cents_match is not None:
            cents = int(cents_match.group("amount")[-2:])
            return cents in cls._USD_CENT_AMOUNT_FORMS
        match = cls._USD_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        try:
            digits = "".join(str(int(char)) for char in amount)
        except (TypeError, ValueError):
            return False
        if len(digits) > 1 and digits.startswith("0"):
            return False
        value = int(digits)
        return value in cls._USD_AMOUNT_FORMS

    @classmethod
    def _is_supported_zig_amount(cls, token: str) -> bool:
        """Validate explicit whole-unit ZWG/ZiG amounts in Shona's range."""
        match = cls._ZIG_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        signs = (match.group("sign_before") or "", match.group("sign_after") or "")
        if (signs[0] and signs[1]) or "+" in signs:
            return False
        digits = "".join(
            str(int(char))
            for char in (match.group("prefix_amount") or match.group("suffix_amount"))
        )
        if len(digits) > 1 and digits.startswith("0"):
            return False
        value = int(digits)
        return cls._is_supported_currency_cardinal_value(value) and not (
            value == 0 and any(signs)
        )

    @classmethod
    def _is_supported_mzn_amount(cls, token: str) -> bool:
        """Validate whole MZN amounts whose Shona cardinal is supported."""
        match = cls._MZN_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        signs = (match.group("sign_before") or "", match.group("sign_after") or "")
        if (signs[0] and signs[1]) or "+" in signs:
            return False
        digits = "".join(
            str(int(char))
            for char in (match.group("prefix_amount") or match.group("suffix_amount"))
        )
        if len(digits) > 1 and digits.startswith("0"):
            return False
        value = int(digits)
        return cls._is_supported_currency_cardinal_value(value) and not (
            value == 0 and any(signs)
        )

    @classmethod
    def _is_supported_zmw_amount(cls, token: str) -> bool:
        """Validate explicit whole-unit ZMW amounts in Shona's range."""
        match = cls._ZMW_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        signs = (match.group("sign_before") or "", match.group("sign_after") or "")
        if (signs[0] and signs[1]) or "+" in signs:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        digits = "".join(str(int(char)) for char in amount)
        if len(digits) > 1 and digits.startswith("0"):
            return False
        value = int(digits)
        return cls._is_supported_currency_cardinal_value(value) and not (
            value == 0 and any(signs)
        )

    @classmethod
    def _is_supported_zar_amount(cls, token: str) -> bool:
        """Validate only the independently attested one- and two-rand forms."""
        match = cls._ZAR_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        signs = (match.group("sign_before") or "", match.group("sign_after") or "")
        if (signs[0] and signs[1]) or "+" in signs:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        digits = "".join(str(int(char)) for char in amount)
        if len(digits) > 1 and digits.startswith("0"):
            return False
        return int(digits) in cls._ZAR_AMOUNT_FORMS

    @classmethod
    def _is_supported_bwp_amount(cls, token: str) -> bool:
        """Validate whole-unit BWP amounts with a supported Shona cardinal."""
        match = cls._BWP_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        signs = (match.group("sign_before") or "", match.group("sign_after") or "")
        if (signs[0] and signs[1]) or "+" in signs:
            return False
        digits = "".join(
            str(int(char))
            for char in (match.group("prefix_amount") or match.group("suffix_amount"))
            if char != ","
        )
        if len(digits) > 1 and digits.startswith("0"):
            return False
        value = int(digits)
        return cls._is_supported_currency_cardinal_value(value) and not (
            value == 0 and any(signs)
        )

    @classmethod
    def _replace_bwp_amounts(cls, text: str) -> str:
        """Spell BWP whole amounts while retaining the ISO currency code."""

        def replace(match: regex.Match[str]) -> str:
            if not cls._is_supported_bwp_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value = int("".join(str(int(char)) for char in amount if char != ","))
            sign = match.group("sign_before") or match.group("sign_after") or ""
            prefix = "mainasi " if sign in {"-", "−"} else ""
            return f"{prefix}{cls()._spell(value)} BWP"

        return cls._BWP_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_zar_amounts(cls, text: str) -> str:
        """Render explicit ZAR amounts only for sourced cardinal values."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not cls._is_supported_zar_amount(token):
                return token
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value = int("".join(str(int(char)) for char in amount))
            sign = match.group("sign_before") or match.group("sign_after") or ""
            phrase = cls._ZAR_AMOUNT_FORMS[value]
            return f"mainasi {phrase}" if sign in {"-", "−"} else phrase

        return cls._ZAR_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_zig_amounts(cls, text: str) -> str:
        """Render whole ZiG amounts while retaining the code."""

        def replace(match: regex.Match[str]) -> str:
            if not cls._is_supported_zig_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value = int("".join(str(int(char)) for char in amount))
            sign = match.group("sign_before") or match.group("sign_after") or ""
            prefix = "mainasi " if sign in {"-", "−"} else ""
            return f"{prefix}{cls()._spell(value)} ZiG"

        return cls._ZIG_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_coded_currency_decimals(cls, text: str) -> str:
        """Read coded currency decimals exactly and retain their ISO codes."""

        def replace(match: regex.Match[str]) -> str:
            sign_before = match.group("sign_before") or ""
            sign_after = match.group("sign_after") or ""
            if (sign_before and sign_after) or "+" in (sign_before, sign_after):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            normalized = "".join(
                str(int(char)) if char != "." else char for char in amount
            )
            decimal_match = cls._DECIMAL_PATTERN.fullmatch(
                f"{sign_before or sign_after}{normalized}"
            )
            if decimal_match is None or not cls._is_supported_decimal(
                decimal_match.group()
            ):
                return match.group()
            currency = (match.group("prefix") or match.group("suffix")).upper()
            if currency == "ZIG":
                currency = "ZWG"
            return f"{cls()._replace_decimal(decimal_match)} {currency}"

        return cls._CODED_CURRENCY_DECIMAL_PATTERN.sub(replace, text)

    @classmethod
    def _replace_mzn_amounts(cls, text: str) -> str:
        """Spell validated MZN cardinal values and retain the ISO code."""

        def replace(match: regex.Match[str]) -> str:
            if not cls._is_supported_mzn_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value = int("".join(str(int(char)) for char in amount))
            sign = match.group("sign_before") or match.group("sign_after") or ""
            prefix = "mainasi " if sign in {"-", "−"} else ""
            return f"{prefix}{cls()._spell(value)} MZN"

        return cls._MZN_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_zmw_amounts(cls, text: str) -> str:
        """Spell supported ZMW cardinals while retaining the ISO code."""

        def replace(match: regex.Match[str]) -> str:
            if not cls._is_supported_zmw_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value = int("".join(str(int(char)) for char in amount))
            sign = match.group("sign_before") or match.group("sign_after") or ""
            prefix = "mainasi " if sign in {"-", "−"} else ""
            return f"{prefix}{cls()._spell(value)} ZMW"

        return cls._ZMW_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_usd_amounts(cls, text: str) -> str:
        """Render only source-backed whole-dollar and cent expressions."""

        def replace_symbol_cents(match: regex.Match[str]) -> str:
            if match.group("sign_before") and match.group("sign_after"):
                return match.group()
            cents = int(match.group("amount"))
            phrase = cls._USD_CENT_AMOUNT_FORMS[cents]
            if match.group("sign_before") or match.group("sign_after"):
                phrase = "mainasi " + phrase
            return phrase

        text = cls._USD_SYMBOL_CENT_PATTERN.sub(replace_symbol_cents, text)

        def replace_cents(match: regex.Match[str]) -> str:
            token = match.group()
            if not cls._is_supported_usd_amount(token):
                return token
            cents = int(match.group("amount")[-2:])
            phrase = cls._USD_CENT_AMOUNT_FORMS[cents]
            if match.group("sign_before") or match.group("sign_after"):
                phrase = "mainasi " + phrase
            return phrase

        text = cls._USD_CENT_AMOUNT_PATTERN.sub(replace_cents, text)

        def replace(match: regex.Match[str]) -> str:
            if not cls._is_supported_usd_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            digits = "".join(str(int(char)) for char in amount)
            value = int(digits)
            phrase = cls._USD_AMOUNT_FORMS[value]
            if match.group("sign_before") or match.group("sign_after"):
                phrase = "mainasi " + phrase
            return phrase

        return cls._USD_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Convert supported currency amounts and protect unsupported numbers."""
        text = cls._replace_coded_currency_decimals(text)
        text = cls._replace_usd_amounts(text)
        text = cls._replace_zig_amounts(text)
        text = cls._replace_mzn_amounts(text)
        text = cls._replace_zmw_amounts(text)
        text = cls._replace_bwp_amounts(text)
        text = cls._replace_zar_amounts(text)
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=lambda token: (
                cls._is_supported_percentage(token)
                or cls._is_supported_decimal(token)
                or cls._is_supported_usd_amount(token)
                or cls._is_supported_zig_amount(token)
                or cls._is_supported_mzn_amount(token)
                or cls._is_supported_zmw_amount(token)
                or cls._is_supported_bwp_amount(token)
                or cls._is_supported_zar_amount(token)
                or cls._is_supported_negative_integer(token)
            ),
            additional_pattern=regex.compile(
                rf"(?:{cls._USD_CANDIDATE_PATTERN.pattern}|"
                rf"{cls._USD_SYMBOL_CANDIDATE_PATTERN.pattern}|"
                rf"{cls._ZIG_CANDIDATE_PATTERN.pattern}|"
                rf"{cls._MZN_CANDIDATE_PATTERN.pattern}|"
                rf"{cls._ZMW_CANDIDATE_PATTERN.pattern}|"
                rf"{cls._BWP_CANDIDATE_PATTERN.pattern}|"
                rf"{cls._ZAR_CANDIDATE_PATTERN.pattern}|"
                rf"{cls._DECIMAL_CANDIDATE_PATTERN.pattern}|"
                rf"{cls._DECIMAL_PERCENT_CANDIDATE_PATTERN.pattern}|"
                rf"{cls._AMBIGUOUS_RAND_SYMBOL_PATTERN.pattern})",
                flags=(
                    cls._USD_CANDIDATE_PATTERN.flags
                    | cls._USD_SYMBOL_CANDIDATE_PATTERN.flags
                    | cls._ZIG_CANDIDATE_PATTERN.flags
                    | cls._MZN_CANDIDATE_PATTERN.flags
                    | cls._ZMW_CANDIDATE_PATTERN.flags
                    | cls._BWP_CANDIDATE_PATTERN.flags
                    | cls._ZAR_CANDIDATE_PATTERN.flags
                    | cls._DECIMAL_CANDIDATE_PATTERN.flags
                    | cls._DECIMAL_PERCENT_CANDIDATE_PATTERN.flags
                    | cls._AMBIGUOUS_RAND_SYMBOL_PATTERN.flags
                ),
            ),
        )

    def _replace_percent(self, match: regex.Match[str]) -> str:
        value = int("".join(str(int(char)) for char in match.group("value")))
        fraction = match.group("fraction")
        if fraction is None:
            phrase = self._ATTESTED_PERCENTAGES[value]
        else:
            fraction_digits = "".join(str(int(char)) for char in fraction)
            phrase = self._ATTESTED_DECIMAL_PERCENTAGES[(value, fraction_digits)]
        return "mainasi " + phrase if match.group("sign") in ("-", "−") else phrase

    @classmethod
    def _is_supported_decimal(cls, token: str) -> bool:
        """Check an ordinary point decimal with a supported Shona whole part."""
        match = cls._DECIMAL_PATTERN.fullmatch(token)
        if match is None or match.group("sign") == "+":
            return False
        integer = "".join(str(int(char)) for char in match.group("integer"))
        fraction = "".join(str(int(char)) for char in match.group("fraction"))
        if len(integer) > 1 and integer.startswith("0"):
            return False
        if len(fraction) > cls._MAX_DECIMAL_PLACES:
            return False
        value = int(integer)
        if not cls._is_supported_currency_cardinal_value(value):
            return False
        return (
            match.group("sign") not in ("-", "−")
            or value != 0
            or any(digit != "0" for digit in fraction)
        )

    def _replace_decimal(self, match: regex.Match[str]) -> str:
        """Render a supported decimal with Shona ``chimiso`` and digit words."""
        if not self._is_supported_decimal(match.group()):
            return match.group()
        integer = "".join(str(int(char)) for char in match.group("integer"))
        fraction = "".join(str(int(char)) for char in match.group("fraction"))
        whole = "ziro" if int(integer) == 0 else self._spell(int(integer))
        phrase = f"{whole} chimiso " + " ".join(
            "ziro" if digit == "0" else self._ones[int(digit)] for digit in fraction
        )
        return "mainasi " + phrase if match.group("sign") in ("-", "−") else phrase

    @classmethod
    def _is_supported_negative_integer(cls, token: str) -> bool:
        """Check one unambiguous negative integer within the cardinal range."""
        match = cls._NEGATIVE_INTEGER_PATTERN.fullmatch(token)
        if match is None:
            return False
        digits = "".join(str(int(char)) for char in match.group("value"))
        if len(digits) > 1 and digits.startswith("0"):
            return False
        if len(digits) > len(str(cls.max_value)):
            return False
        value = int(digits)
        if value == 0:
            return False
        return cls._is_supported_cardinal_value(value)

    @classmethod
    def _is_supported_cardinal_value(cls, value: int) -> bool:
        """Check the supported sub-million range and exact billion forms."""
        return (
            value <= 1_000_000
            or value in cls._ATTESTED_LARGE_CARDINALS
            or (
                cls._BILLION <= value <= 999 * cls._BILLION
                and value % cls._BILLION == 0
            )
        )

    @classmethod
    def _is_supported_currency_cardinal_value(cls, value: int) -> bool:
        """Keep coded-currency coverage within its previously verified range."""
        return value <= 1_000_000 or value in cls._ATTESTED_LARGE_CARDINALS

    def _replace_negative(self, match: regex.Match[str]) -> str:
        if not self._is_supported_negative_integer(match.group()):
            return match.group()
        digits = "".join(str(int(char)) for char in match.group("value"))
        return f"mainasi {self._spell(int(digits))}"

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return (
            self._spell(value)
            if self._is_supported_cardinal_value(value)
            else match.group()
        )

    @staticmethod
    def _with_ne(text: str) -> str:
        return "ne" + text

    def _after_conjunction(self, value: int) -> str:
        """Spell a remainder following additive ``ne`` in its bound form."""
        if 0 < value < 10:
            return self._after_ne[value]
        return self._under_hundred(value)

    def _under_hundred(self, value: int) -> str:
        if value < 10:
            return self._ones[value]
        if value == 10:
            return "gumi"
        if value == 11:
            return "gumi nerimwe"
        if value < 20:
            return "gumi " + self._with_ne(self._after_ne[value - 10])
        tens, ones = divmod(value, 10)
        text = f"makumi {self._tens_agreement[tens]}"
        return text + (" " + self._with_ne(self._after_ne[ones]) if ones else "")

    def _under_thousand(self, value: int) -> str:
        if value < 100:
            return self._under_hundred(value)
        hundreds, remainder = divmod(value, 100)
        if hundreds == 1:
            text = "zana"
        else:
            text = f"mazana {self._hundreds_agreement[hundreds]}"
        return text + (
            " " + self._with_ne(self._after_conjunction(remainder)) if remainder else ""
        )

    def _spell(self, value: int) -> str:
        if value == 0:
            return "zai"
        if value in self._ATTESTED_LARGE_CARDINALS:
            return self._ATTESTED_LARGE_CARDINALS[value]
        if value == 1_000_000:
            return "miriyoni imwe"
        if self._BILLION <= value <= 999 * self._BILLION:
            coefficient, remainder = divmod(value, self._BILLION)
            if remainder == 0:
                if coefficient == 1:
                    return "bhiriyoni rimwe"
                return f"mabhiriyoni {self._under_thousand(coefficient)}"
        return self._spell_below_million(value)

    def _spell_below_million(self, value: int) -> str:
        thousands, remainder = divmod(value, 1_000)
        parts = []
        if thousands == 1:
            parts.append("chiuru")
        elif thousands:
            parts.append(f"zviuru {self._thousand_group(thousands)}")
        if remainder:
            part = self._under_thousand(remainder)
            if parts:
                parts.append("ne" + part)
            else:
                parts.append(part)
        return " ".join(parts)

    def _thousand_group(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        if value == 100:
            return "zana"
        if hundreds:
            head = (
                f"zana {self._hundreds_agreement[hundreds]}" if hundreds > 1 else "zana"
            )
            if remainder:
                head += " ne" + self._after_conjunction(remainder)
            return head
        if value < 10:
            return self._thousands_agreement[value]
        if value < 100:
            return self._under_hundred(value)
        return self._under_thousand(value)


class ShonaWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert sourced Shona cardinal constructions to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
    """

    digits_to_words_normalizer_class = ShonaDigitsToWordsNumberNormalizer
    # The word parser has a separate, independently validated range; sparse
    # digit-to-words million examples do not imply reverse-parser coverage.
    max_value = 1_000_000

    _units = {
        # BantuNomics lists ``zai`` for zero, but it is also the common noun
        # ``egg``. Preserve that ambiguous word in transcripts; ``ziro`` is
        # accepted as the unambiguous zero spelling below.
        "ziro": 0,
        "motsi": 1,
        # VaShona lists ``modza`` as a Zezuru synonym for numeric ``motsi``.
        "modza": 1,
        # Bantu Plaza and independent Shona number tables list ``potsi`` as
        # another form for one; keep BantuNomics' ``motsi`` as canonical.
        "potsi": 1,
        "poshi": 1,
        "piri": 2,
        "tatu": 3,
        "ina": 4,
        "shanu": 5,
        "tanhatu": 6,
        "nhanhatu": 6,
        "nomwe": 7,
        "sere": 8,
        "pfumbamwe": 9,
    }
    _after_ne = {
        "imwe": 1,
        "rimwe": 1,
        "mbiri": 2,
        "nhatu": 3,
        "ina": 4,
        "shanu": 5,
        "nhanhatu": 6,
        "tanhatu": 6,
        "nomwe": 7,
        "sere": 8,
        "pfumbamwe": 9,
    }
    # Mofeko independently lists these forms specifically for 13, 14, 16, and 17.
    # Keep them scoped to the ``gumi ne...`` teen construction below instead
    # of treating them as unrestricted replacements for the canonical forms.
    _mofeko_teen_alternatives = {
        "matatu": 3,
        "mana": 4,
        "matanhatu": 6,
        "manomwe": 7,
    }
    _tens_agreement = {
        "maviri": 2,
        "matatu": 3,
        "mana": 4,
        "mashanu": 5,
        "matanhatu": 6,
        "manomwe": 7,
        "masere": 8,
        "mapfumbamwe": 9,
    }
    _thousands_agreement = {
        "zviviri": 2,
        "zvitatu": 3,
        "zvina": 4,
        "zvishanu": 5,
        "zvitanhatu": 6,
        "zvinomwe": 7,
        "zvisere": 8,
        "pfumbamwe": 9,
    }
    _fused_ne_words = {
        "nerimwe": "rimwe",
        "neimwe": "imwe",
        "nembiri": "mbiri",
        "nenhatu": "nhatu",
        "neina": "ina",
        "neshanu": "shanu",
        "nenhanhatu": "nhanhatu",
        "netanhatu": "tanhatu",
        "nenomwe": "nomwe",
        "nesere": "sere",
        "nepfumbamwe": "pfumbamwe",
    }
    _fused_ne = {
        "nerimwe": 1,
        "neimwe": 1,
        "nembiri": 2,
        "nenhatu": 3,
        "neina": 4,
        "neshanu": 5,
        "nenhanhatu": 6,
        "netanhatu": 6,
        "nenomwe": 7,
        "nesere": 8,
        "nepfumbamwe": 9,
    }
    # Exact published Shona cardinal phrases from the Shona Contemporary
    # Bible, Nehemiah 7:9 and 7:17. These use ``na`` linkers and, for 2,322,
    # juxtapose the thousands and hundreds groups. Keep them as a finite table
    # until broader ``na`` composition rules are independently established.
    _attested_compound_phrases = {
        # Mofeko lists the bare ``mazana ezviuru`` construction as 100,000.
        # Independent Shona Bible and VOA examples attest the multiplier
        # construction for 300,000 and 800,000. Keep these large forms finite:
        # the examples do not establish every possible hundreds coefficient.
        ("mazana", "ezviuru"): 100_000,
        ("mazana", "matatu", "ezviuru"): 300_000,
        ("mazana", "masere", "ezviuru"): 800_000,
        ("mazana", "matatu", "namakumi", "manomwe", "navaviri"): 372,
        (
            "zviuru",
            "zviviri",
            "mazana",
            "matatu",
            "namakumi",
            "maviri",
            "navaviri",
        ): 2_322,
    }
    _simple_words = (
        set(_units)
        | set(_fused_ne)
        | set(_tens_agreement)
        | set(_thousands_agreement)
        | {
            "gumi",
            "makumi",
            "zana",
            "mazana",
            "ana",
            "chiuru",
            "churu",
            "zviuru",
            "miriyoni",
            "ne",
            "imwe",
            "chimwe",
        }
        | {word for phrase in _attested_compound_phrases for word in phrase}
    )
    _unsupported_context = {
        "minus",
        "negative",
        "dhora",
        "madhora",
        "dollar",
        "dollars",
        "euro",
        "euros",
        "percent",
        "percentage",
        "ordinal",
        "date",
        "time",
        # The cardinal parser does not support ordinal numerals. These forms
        # are sourced from BantuNomics' ordinal column; FSI Unit 17 gives
        # class-concord variants for ``second`` (we-/re-/che-/ye-/rwe-).
        "chokutanga",
        "chechipiri",
        "chechitatu",
        "chechina",
        "chechishanu",
        "chechitanhatu",
        "chechinomwe",
        "chechisere",
        "chechipfumbamwe",
        "chechigumi",
        "wechipiri",
        "wechípiri",
        "rechipiri",
        "rechípiri",
        "yechipiri",
        "yechípiri",
        "rwechipiri",
        "rwechípiri",
        # Gregorian month names in Shona and commonly encountered English.
        "ndira",
        "kukadzi",
        "kurume",
        "kubvumbi",
        "chivabvu",
        "chukumi",
        "chikumi",
        "chikunguru",
        "nyamavhuvhu",
        "gunyana",
        "gumiguru",
        "mbudzi",
        "zvita",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    }

    @classmethod
    def _parse_under_hundred(cls, words: list[str]) -> int | None:
        if not words:
            return None
        if len(words) == 1:
            word = words[0]
            if word in cls._units:
                return cls._units[word]
            if word in cls._after_ne:
                return cls._after_ne[word]
            if word == "gumi":
                return 10
            return None

        if words[0] == "gumi":
            if len(words) == 2 and words[1] in cls._fused_ne:
                return 10 + cls._fused_ne[words[1]]
            if len(words) == 3 and words[1] == "ne" and words[2] in cls._after_ne:
                return 10 + cls._after_ne[words[2]]
            if len(words) == 3 and words[1] == "ne":
                alternative = cls._mofeko_teen_alternatives.get(words[2])
                if alternative is not None:
                    return 10 + alternative
            return None

        if len(words) < 2 or words[0] != "makumi":
            return None
        tens = cls._tens_agreement.get(words[1])
        if tens is None:
            return None
        if len(words) == 2:
            return tens * 10
        if len(words) == 3 and words[2] in cls._fused_ne:
            return tens * 10 + cls._fused_ne[words[2]]
        if len(words) == 4 and words[2] == "ne" and words[3] in cls._after_ne:
            return tens * 10 + cls._after_ne[words[3]]
        return None

    @classmethod
    def _parse_under_thousand(cls, words: list[str]) -> int | None:
        if not words:
            return None
        below_hundred = cls._parse_under_hundred(words)
        if below_hundred is not None:
            return below_hundred

        if words[0] == "zana":
            hundreds = 1
            remainder = words[1:]
        elif len(words) >= 2 and words[0] == "mazana":
            hundreds = cls._tens_agreement.get(words[1])
            remainder = words[2:]
            if hundreds is None:
                return None
        else:
            return None

        if not remainder:
            return hundreds * 100
        if (
            len(remainder) == 3
            and remainder[0] == "ana"
            and remainder[1] == "makumi"
            and remainder[2] in cls._tens_agreement
        ):
            # The Shona grammar describes a relative "have" construction
            # for adding tens to hundreds: ``mazana maviri ana makumi mana``
            # (two hundreds that have four tens) = 240. Keep this exact
            # construction bounded; other ``ana`` phrases need their own
            # validation before they can be treated as cardinals.
            return hundreds * 100 + cls._tens_agreement[remainder[2]] * 10
        if remainder[0] == "ne":
            tail = remainder[1:]
        else:
            return None
        value = cls._parse_under_hundred(tail)
        return None if value is None or value == 0 else hundreds * 100 + value

    @classmethod
    def _parse_thousand_group(cls, words: list[str]) -> int | None:
        if not words:
            return None
        if len(words) == 1:
            return cls._thousands_agreement.get(
                words[0], cls._parse_under_thousand(words)
            )
        if words[0] == "zana":
            if len(words) == 1:
                return 100
            if words[1] == "ne":
                remainder = cls._parse_under_hundred(words[2:])
                return None if remainder is None or remainder == 0 else 100 + remainder
            hundreds = cls._tens_agreement.get(words[1])
            if hundreds is None:
                return None
            if len(words) == 2:
                return hundreds * 100
            if words[2] != "ne":
                return None
            tail = words[3:]
            if tail and tail[0] in cls._fused_ne:
                tail = [str(cls._fused_ne[tail[0]])] + tail[1:]
            remainder = cls._parse_under_hundred(tail)
            return (
                None
                if remainder is None or remainder == 0
                else hundreds * 100 + remainder
            )
        return cls._parse_under_hundred(words)

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        end = start
        while end < len(words) and cls._is_number_word(words[end]):
            end += 1
        if end == start:
            return None
        phrase = cls._expand_words(words[start:end])
        attested_value = cls._attested_compound_phrases.get(tuple(phrase))
        if attested_value is not None:
            return attested_value, end
        if phrase[0] == "miriyoni":
            if phrase in (["miriyoni"], ["miriyoni", "imwe"]):
                return 1_000_000, end
            return None
        if phrase[0] == "chiuru":
            if phrase == ["chiuru"] or phrase == ["chiuru", "chimwe"]:
                return 1_000, end
            multiplier, remainder = 1_000, phrase[1:]
            if not remainder or remainder[0] != "ne":
                return None
            value = cls._parse_under_thousand(remainder[1:])
            return (multiplier + value, end) if value is not None else None
        if phrase == ["churu"]:
            # The phrasebook and Shona dictionary attest this lexical variant
            # for 1,000; no broader churu-based composition is inferred.
            return 1_000, end

        if phrase[0] != "zviuru":
            value = cls._parse_under_thousand(phrase)
            return None if value is None else (value, end)

        # Try each syntactically valid place-value boundary. A following
        # ``ne`` may continue the thousands coefficient (``zana nemakumi``)
        # or introduce the sub-thousand remainder; full-span parsing decides.
        values: set[int] = set()
        for split in range(len(phrase), 1, -1):
            coefficient = cls._parse_thousand_group(phrase[1:split])
            if coefficient is None or coefficient < 2:
                continue
            tail = phrase[split:]
            if not tail:
                values.add(coefficient * 1_000)
                continue
            if tail[0] != "ne":
                continue
            remainder = cls._parse_under_thousand(tail[1:])
            if remainder is not None and remainder < 1_000:
                values.add(coefficient * 1_000 + remainder)

        # The local grammar yields distinct readings for ``zviuru zana
        # nemotsi``. The available sources do not establish which segmentation
        # is appropriate, so preserve the phrase instead of guessing.
        return (values.pop(), end) if len(values) == 1 else None

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        if word in cls._simple_words:
            return True
        return (
            word.startswith("ne")
            and word in cls._fused_ne_words
            or (
                word.startswith("ne")
                and word[2:] in cls._simple_words | set(cls._after_ne)
            )
        )

    @classmethod
    def _expand_words(cls, words: list[str]) -> list[str]:
        expanded = []
        for word in words:
            if word in cls._fused_ne_words:
                expanded.extend(("ne", cls._fused_ne_words[word]))
            elif word.startswith("ne") and word[2:] in cls._simple_words | set(
                cls._after_ne
            ):
                expanded.extend(("ne", word[2:]))
            else:
                expanded.append(word)
        return expanded

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        return word in cls._simple_words and word not in {"ne", "imwe", "chimwe"}

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        # A bare agreement form can be a noun phrase fragment; require the
        # canonical standalone forms or a complete multiword construction.
        if not (
            end > start + 1
            or matches[start].group().lower()
            in {
                "ziro",
                "motsi",
                "modza",
                "potsi",
                "poshi",
                "piri",
                "tatu",
                "ina",
                "shanu",
                "tanhatu",
                "nhanhatu",
                "nomwe",
                "sere",
                "pfumbamwe",
                "gumi",
                "zana",
                "chiuru",
                "churu",
                "miriyoni",
            }
        ):
            return False
        previous = cls._previous_word_in_sentence(text, matches, start)
        following = cls._following_word_in_sentence(text, matches, end)
        if (
            cls._normalize_word(matches[start].group()) in {"motsi", "modza", "potsi"}
            and following
        ):
            # Dictionary examples attest ``motsi iyi`` (“this one”) and
            # ``motsi wechikwata`` (“first on the team”); keep those phrases
            # intact instead of reading their first token as cardinal one.
            if following in {
                "iyi",
                "iyo",
                "yangu",
                "yako",
                "yenyu",
                "yake",
                "yedu",
                "yacho",
                "yavo",
            } or following.startswith("we"):
                return False
        return (
            previous not in cls._unsupported_context
            and following not in cls._unsupported_context
        )
