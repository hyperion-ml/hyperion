"""Source-backed Yorùbá cardinal normalization.

Standard Yorùbá numbers use several lexical and arithmetic constructions.
This module emits the convention in the number tables for the values covered
below, and only accepts alternate forms documented in its explicit alias map.
It deliberately leaves unvalidated compositions unchanged.

References:
https://coerll.utexas.edu/yemi/pdfs/yy_ch4.pdf
https://jlm.ipipan.waw.pl/index.php/JLM/article/view/83
https://www.leskoff.com/s02845-0
https://benin.bj/en/news/currency-in-benin-a-comprehensive-guide-to-managing-your-money-with-complete-peace-of-mind
https://en.wiktionary.org/wiki/n%E1%BB%8Dmba (citing National Language Centre mathematical vocabulary for “negative number”)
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

_YORUBA_FORMS = {
    0: "òdo",
    1: "ọ̀kan",
    2: "èjì",
    3: "ẹ̀ta",
    4: "ẹ̀rin",
    5: "àrún",
    6: "ẹ̀fà",
    7: "èje",
    8: "ẹ̀jọ",
    9: "ẹ̀sán",
    10: "ẹ̀wá",
    11: "ọ̀kànlá",
    12: "èjìlá",
    13: "ẹ̀tàlá",
    14: "ẹ̀rìnlá",
    15: "àrùndínlógún",
    16: "ẹ̀rìndínlógún",
    17: "ẹ̀tàdínlógún",
    18: "èjìdínlógún",
    19: "ọ̀kàndínlógún",
    20: "ogún",
    21: "ọ̀kànlélógún",
    22: "èjìlélógún",
    23: "ẹ̀tàlélógún",
    24: "ẹ̀rìnlélógún",
    25: "ẹ̀ẹ́dọ́gbọ̀n",
    26: "ẹ̀rindínlọgbọ̀n",
    27: "ẹ̀tàdínlọgbọ̀n",
    28: "èjìdínlọgbọ̀n",
    29: "ọ̀kàndínlọgbọ̀n",
    30: "ọgbọ̀n",
    31: "ọ̀kànlélọgbọ̀n",
    32: "èjìlélọgbọ̀n",
    33: "ẹ̀tàlélọgbọ̀n",
    34: "ẹ̀rìnlélọgbọ̀n",
    35: "àrùndínlógójì",
    36: "ẹ̀rìndínlógójì",
    37: "ẹ̀tàdínlógójì",
    38: "èjìdínlógójì",
    39: "ọ̀kàndínlógójì",
    40: "ogójì",
    # COERLL, Yorùbá Yé Mi, ch. 3, p. 73, explicitly lists these
    # post-40 forms. The subtraction forms for 45–49 must remain lexical
    # entries: they are not safely derivable from the neighboring decade
    # forms by a generic descending-chunk rule.
    41: "oókànlélógójì",
    42: "eéjìlélógójì",
    43: "ẹ̀tàlélógójì",
    44: "ẹ̀rìnlélógójì",
    45: "aárùnúndínláàádọ́ta",
    46: "ẹ̀rìndínláàádọ́ta",
    47: "ẹ̀tàdínláàádọ́ta",
    48: "eéjìdínláàádọ́ta",
    49: "oókàndínláàádọ́ta",
    50: "àádọ́ta",
    # Lagos State University GNS 104, p. 165, lists 51–54 in the counting
    # forms below. Retain these lexical forms rather than deriving the 50s.
    51: "oókànléláàádọ́ta",
    52: "eéjìléláàádọ́ta",
    53: "ẹ̀tàléláàádọ́ta",
    54: "ẹ̀rìnléláàádọ́ta",
    # Mofeko's Yorùbá number table independently lists these subtractive
    # decade forms; the source does not establish the intervening values.
    55: "aárùndínlọ́gọ́ta",
    # Lagos State University GNS 104, p. 165, lists the number forms through
    # 70. These remain explicit lexical entries rather than a generated rule.
    56: "ẹ̀rìndínlọ́gọ́ta",
    57: "ẹ̀tàdínlọ́gọ́ta",
    58: "èjìdínlọ́gọ́ta",
    59: "ọ̀kàndínlọ́gọ́ta",
    60: "ọgọ́ta",
    61: "oókànlélógọ́ta",
    62: "eéjìlélógọ́ta",
    63: "ẹ̀tàlélógọ́ta",
    64: "ẹ̀rìnlélógọ́ta",
    65: "aárùndínláàádọ́rin",
    66: "ẹ̀rìndínláàádọ́rin",
    67: "ẹ̀tàdínláàádọ́rin",
    68: "èjìdínláàádọ́rin",
    69: "ọ̀kàndínláàádọ́rin",
    70: "àádọ́rin",
    71: "oókànléláàádọ́rin",
    72: "eéjìléláàádọ́rin",
    73: "ẹ̀tàléláàádọ́rin",
    74: "ẹ̀rìnléláàádọ́rin",
    75: "aárùndínlọ́gọ́rin",
    76: "ẹ̀rìndínlọ́gọ́rin",
    77: "ẹ̀tàdínlọ́gọ́rin",
    78: "èjìdínlọ́gọ́rin",
    79: "ọ̀kàndínlọ́gọ́rin",
    80: "ọgọ́rin",
    81: "oókànlélógọ́rin",
    82: "eéjìlélógọ́rin",
    83: "ẹ̀tàlélógọ́rin",
    84: "ẹ̀rìnlélógọ́rin",
    85: "aárùndínláàádọ́rùn-ún",
    86: "ẹ̀rìndínláàádọ́rùn-ún",
    87: "ẹ̀tàdínláàádọ́rùn-ún",
    88: "èjìdínláàádọ́rùn-ún",
    89: "ọ̀kàndínláàádọ́rùn-ún",
    90: "àádọ́rùn-ún",
    91: "oókànléláàádọ́rùn-ún",
    92: "eéjìléláàádọ́rùn-ún",
    93: "ẹ̀tàléláàádọ́rùn-ún",
    94: "ẹ̀rìnléláàádọ́rùn-ún",
    95: "aárùndínlọ́gọ́rùn-ún",
    96: "ẹ̀rìndínlọ́gọ́rùn-ún",
    97: "ẹ̀tàdínlọ́gọ́rùn-ún",
    98: "èjìdínlọ́gọ́rùn-ún",
    99: "ọ̀kàndínlọ́gọ́rùn-ún",
    100: "ọgọ́rùn-ún",
    # Lagos State University GNS 104, p. 165, lists these complete 101–139
    # forms. Keep the attested compositions explicit rather than extrapolating.
    101: "oókànlélógọ́rùn-ún",
    102: "eéjìlélógọ́rùn-ún",
    103: "ẹ̀tàlélógọ́rùn-ún",
    104: "ẹ̀rìnlélógọ́rùn-ún",
    105: "aárùndínláàádọ́fà",
    106: "ẹ̀rìndínláàádọ́fà",
    107: "ẹ̀tàdínláàádọ́fà",
    108: "èjìdínláàádọ́fà",
    109: "ọ̀kàndínláàádọ́fà",
    110: "àádọ́fà",
    111: "oókànléláàádọ́fà",
    112: "eéjìléláàádọ́fà",
    113: "ẹ̀tàléláàádọ́fà",
    114: "ẹ̀rìnléláàádọ́fà",
    115: "aárùndínlọ́gọ́fà",
    116: "ẹ̀rìndínlọ́gọ́fà",
    117: "ẹ̀tàdínlọ́gọ́fà",
    118: "èjìdínlọ́gọ́fà",
    119: "ọ̀kàndínlọ́gọ́fà",
    120: "ọgọ́fà",
    121: "oókànlélógọ́fà",
    122: "eéjìlélógọ́fà",
    123: "ẹ̀tàlélógọ́fà",
    124: "ẹ̀rìnlélógọ́fà",
    125: "aárùndínláàádóje",
    126: "ẹ̀rìndínláàádóje",
    127: "ẹ̀tàdínláàádóje",
    128: "èjìdínláàádóje",
    129: "ọ̀kàndínláàádóje",
    130: "àádóje",
    131: "oókànléláàádóje",
    132: "eéjìléláàádóje",
    133: "ẹ̀tàléláàádóje",
    134: "ẹ̀rìnléláàádóje",
    135: "aárùndínlọ́gọ́je",
    136: "ẹ̀rìndínlọ́gọ́je",
    137: "ẹ̀tàdínlọ́gọ́je",
    138: "èjìdínlọ́gọ́je",
    139: "ọ̀kàndínlọ́gọ́je",
    140: "ogóje",
    141: "oókànlélógóje",
    142: "eéjìlélógóje",
    143: "ẹ̀tàlélógóje",
    144: "ẹ̀rìnlélógóje",
    145: "aárùndínláàádọ́jọ",
    146: "ẹ̀rìndínláàádọ́jọ",
    147: "ẹ̀tàdínláàádọ́jọ",
    148: "èjìdínláàádọ́jọ",
    149: "ọ̀kàndínláàádọ́jọ",
    150: "àádọ́jọ",
    151: "oókànléláàádọ́jọ",
    152: "eéjìléláàádọ́jọ",
    153: "ẹ̀tàléláàádọ́jọ",
    154: "ẹ̀rìnléláàádọ́jọ",
    155: "aárùndínlọ́gọ́jọ",
    156: "ẹ̀rìndínlọ́gọ́jọ",
    157: "ẹ̀tàdínlọ́gọ́jọ",
    158: "èjìdínlọ́gọ́jọ",
    159: "ọ̀kàndínlọ́gọ́jọ",
    160: "ọgọ́jọ",
    161: "oókànlélógọ́jọ",
    162: "eéjìlélógọ́jọ",
    163: "ẹ̀tàlélógọ́jọ",
    164: "ẹ̀rìnlélógọ́jọ",
    165: "aárùndínláàádọ́sàn-án",
    166: "ẹ̀rìndínláàádọ́sàn-án",
    167: "ẹ̀tàdínláàádọ́sàn-án",
    168: "èjìdínláàádọ́sàn-án",
    169: "ọ̀kàndínláàádọ́sàn-án",
    170: "àádọ́sàn-án",
    171: "oókànléláàádọ́sàn-án",
    172: "eéjìléláàádọ́sàn-án",
    173: "ẹ̀tàléláàádọ́sàn-án",
    174: "ẹ̀rìnléláàádọ́sàn-án",
    175: "aárùndínlọ́gọ́sàn-án",
    176: "ẹ̀rìndínlọ́gọ́sàn-án",
    177: "ẹ̀tàdínlọ́gọ́sàn-án",
    178: "èjìdínlọ́gọ́sàn-án",
    179: "ọ̀kàndínlọ́gọ́sàn-án",
    180: "ọgọ́sàn-án",
    181: "oókànlélógọ́sàn-án",
    182: "eéjìlélógọ́sàn-án",
    183: "ẹ̀tàlélógọ́sàn-án",
    184: "ẹ̀rìnlélógọ́sàn-án",
    185: "aárùndínláàádọ́wàá",
    186: "ẹ̀rìndínláàádọ́wàá",
    187: "ẹ̀tàdínláàádọ́wàá",
    188: "èjìdínláàádọ́wàá",
    189: "ọ̀kàndínláàádọ́wàá",
    190: "àádọ́wàá",
    191: "oókànléláàádọ́wàá",
    192: "eéjìléláàádọ́wàá",
    193: "ẹ̀tàléláàádọ́wàá",
    194: "ẹ̀rìnléláàádọ́wàá",
    195: "aárùndínlọ́gọ́wàá",
    196: "ẹ̀rìndínlọ́gọ́wàá",
    197: "ẹ̀tàdínlọ́gọ́wàá",
    198: "èjìdínlọ́gọ́wàá",
    199: "ọ̀kàndínlọ́gọ́wàá",
    200: "igba",
    300: "ọ̀ọ́dúrún",
    400: "irinwó",
    500: "ẹ̀ẹ́dẹ́gbẹ̀ta",
    600: "ẹgbẹ̀ta",
    700: "ẹ̀ẹ́dẹ́gbẹ̀rin",
    800: "ẹgbẹ̀rin",
    900: "ẹ̀ẹ́dẹ́gbẹ̀rún",
    1_000: "ẹgbẹ̀rún",
    2_000: "ẹgbẹ̀wá",
    3_000: "ẹgbẹ̀ẹ́dógún",
    4_000: "ẹgbàajì",
    5_000: "ẹgbẹ̀ẹ́dọ́gbọ̀n",
    6_000: "ẹgbàata",
    7_000: "ẹ̀ẹ́dẹ́gbàárin",
    8_000: "ẹgbàárin",
    9_000: "ẹ̀ẹ́dẹ́gbàárùn-ún",
    10_000: "ẹgbàárùn-ún",
    20_000: "ọ̀kẹ́ kan",
    # Akinadé & Ọdẹ́jọbí (2014), §2.3, explicitly gives both
    # ``igba ó lé ogún`` and compact ``okòólérúgba`` for 220, with the
    # latter using the context-specific ``okòó`` form of twenty.
    220: "igba ó lé ogún",
    100_000: "ọ̀kẹ́ márùn-ún",
    # The same section gives 40,000 as 2 × 20,000 (``ọ̀kẹ́ méjì``).
    40_000: "ọ̀kẹ́ méjì",
    1_000_000: "àádọ́ta ọ̀kẹ́",
}

_YORUBA_ALIASES = {
    # COERLL, Yorùbá Yé Mi, ch. 2, p. 66, independently lists these forms
    # in its 0–40 table. Keep the spellings as targeted aliases; do not erase
    # tone marks or underdots globally.
    "ẹ̀wàá": "ẹ̀wá",
    "aárùnúndínlógún": "àrùndínlógún",
    "oókànlélógún": "ọ̀kànlélógún",
    "eéjìlélógún": "èjìlélógún",
    "aárùnúndínlọgbọ̀n": "ẹ̀ẹ́dọ́gbọ̀n",
    "ẹ̀rìndínlọgbọ̀n": "ẹ̀rindínlọgbọ̀n",
    "eéjìdínlọgbọ̀n": "èjìdínlọgbọ̀n",
    "oókàndínlọgbọ̀n": "ọ̀kàndínlọgbọ̀n",
    "oókànlélọgbọ̀n": "ọ̀kànlélọgbọ̀n",
    "eéjìlélọgbọ̀n": "èjìlélọgbọ̀n",
    "aárùnúndínlógójì": "àrùndínlógójì",
    "eéjìdínlógójì": "èjìdínlógójì",
    "oókàndínlógójì": "ọ̀kàndínlógójì",
    "okòó": "ogún",
    "oókàn": "ọ̀kan",
    "oókànlá": "ọ̀kànlá",
    "eéjì": "èjì",
    "eéjìlá": "èjìlá",
    "ẹẹ́ta": "ẹ̀ta",
    "aárùnún": "àrún",
    "eéje": "èje",
    "ẹ̀sànán": "ẹ̀sán",
    # COERLL, Yorùbá Yé Mi, ch. 3, p. 73, also indexes 44 with the
    # counting-form prefix ``ẹ̀ẹ́-``; canonicalize only this sourced numeral.
    "ẹ̀ẹ́rìnlélógójì": "ẹ̀rìnlélógójì",
    # Source-listed forms from the computational analysis differ from
    # the canonical renderer in vowel harmony or hyphenation.
    "ẹ̀tànlá": "ẹ̀tàlá",
    "àrún-úndínlógún": "àrùndínlógún",
    "ẹ̀tadínlógún": "ẹ̀tàdínlógún",
    "ẹ̀ẹ́dógún": "àrùndínlógún",
    "ẹ̀ẹ́rìndínlógún": "ẹ̀rìndínlógún",
    "eéjìdínlógún": "èjìdínlógún",
    "oókàndínlógún": "ọ̀kàndínlógún",
    "igbéo": "igba",
    # COERLL, Yorùbá Yé Mi, ch. 2, pp. 66–67, lists ``oókan`` for one and
    # uses it in ``Oókan àti oókan jẹ́ eéjì``. Accept this exact spelling as a
    # targeted alias; the context guard below still preserves it when bare.
    "oókan": "ọ̀kan",
}

_YORUBA_EXTENDED_FORMS = {
    182: "ọgọ́sán ó lé méjì",
    187: "ọgọ́sán ó lé méje",
    365: "irinwó ó dín márùndínlógójí",
    595: "ẹgbẹ̀ta ó dín márùn-ún",
    666: "ọ̀tàlélẹgbẹ̀ta ó lé mẹfà",
    760: "òjìdínlẹ́gbẹ̀rin",
    777: "ẹ̀ẹ̀dẹ́gbẹ̀rin ó lé mẹ́tàdínlọ́gọ́rin",
    815: "ẹgbẹ̀rin ó lé márùndínlógún",
    840: "òjìlélẹ́gbẹ̀rin",
    969: "òjìdínlẹ́gbẹ̀rún ó lé mẹ́sàn-án",
    905: "ẹ̀ẹ̀dẹ́gbẹ̀rún ó lé márùn-ún",
    1_247: "òjìlélẹ́gbẹ̀fà ó lé méje",
    600_000: "ọgbọ̀n ọ̀kẹ́",
    # These exact higher-scale expressions are listed in Adeniyi, Ajiboye,
    # and Ilori (2025), §§5–6. Keep them finite; the paper's proposed
    # recursive multiplicand analysis does not independently validate every
    # intermediate number or show that these spellings are everyday usage.
    2_000_000: "ẹgbẹgbàá",
    5_000_000: "ẹ̀ẹ́dẹ́gbẹgbàáta",
    6_000_000: "ẹgbẹgbàáta",
    10_000_000: "ẹgbẹgbàárùn-ún",
    20_000_000: "ẹgbọ̀kẹ́",
    50_000_000: "ẹ̀ẹ́dẹ́gbọ̀kẹ́ta",
    60_000_000: "ẹgbọ̀kẹ́ta",
    100_000_000: "ẹgbọ̀kẹ́rùn-ún",
    200_000_000: "ẹgbẹgbẹ̀gbà",
    500_000_000: "ẹ̀ẹ́dẹ́gbẹgbẹ̀gbẹ̀ta",
    600_000_000: "ẹgbẹgbẹ̀gbẹ̀ta",
    1_000_000_000: "ẹgbẹgbẹ̀gbẹ̀rún",
    2_000_000_000: "ẹgbẹgbẹ̀gbàá",
    # The source repeats the 5,000,000 form for 5,000,000,000; omit that
    # collision rather than assigning one phrase to two values.
    6_000_000_000: "ẹgbẹgbẹ̀gbàáta",
    10_000_000_000: "ẹgbẹgbẹ̀gbàárùn-ún",
    16_000_000_000: "ẹgbẹgbẹ̀gbàájọ",
    20_000_000_000: "ẹgbẹgbọ̀kẹ́",
    200_000_000_000: "ẹgbẹgbẹ̀gbẹ̀gba",
    1_000_000_000_000: "ẹgbẹgbẹgbẹ̀gbẹ̀rún",
}

# The numerical-model source gives these additive expressions as its canonical
# outputs, even though the counting table lists alternate forms for the same
# values.
_YORUBA_CANONICAL_MODEL_FORMS = {
    value: _YORUBA_EXTENDED_FORMS[value] for value in (182, 187)
}

_YORUBA_PHRASE_ALIASES = {
    # The 2025 morphological analysis independently gives ``ẹgbẹ̀gbẹ̀rún``
    # for one million; the computational model's canonical table uses
    # ``àádọ́ta ọ̀kẹ́``. Recognize the documented alternative and render the
    # existing Standard Yorùbá canonical form.
    "ẹgbẹ̀gbẹ̀rún": "àádọ́ta ọ̀kẹ́",
    "okòólérúgba": "igba ó lé ogún",
    "ọ̀tàdínlẹ́gbẹ̀rún ó lé mọkandínlọgbọ̀n": ("òjìdínlẹ́gbẹ̀rún ó lé mẹ́sàn-án"),
    "okòódínlẹ́gbẹ̀rún ó dín mókanlàá": ("òjìdínlẹ́gbẹ̀rún ó lé mẹ́sàn-án"),
    "ẹ̀ẹ̀dẹ́gbẹ̀rún ó lé mókandínlaàdọ́rin": ("òjìdínlẹ́gbẹ̀rún ó lé mẹ́sàn-án"),
    "ẹgbẹ̀rún ó dín mọkanlélọgbọ̀n": ("òjìdínlẹ́gbẹ̀rún ó lé mẹ́sàn-án"),
}

# Akinadé and Ọdẹ́jọbí (2014), Figure 20, gives this full parse for 19,669.
# Keep it as a sourced recognition phrase rather than inferring a productive
# arithmetic grammar from the paper's number-to-text model.
_YORUBA_MODEL_PHRASE_VALUES = {
    "ọ̀kẹ́ kan ó dín òjìlélọ̀dúnrún ó lé mẹ́sàn-án": 19_669,
}

_YORUBA_POSTNOMINAL_VALUES = {
    # The University of Texas Yorùbá Yé Mi course distinguishes standalone
    # counting forms from cardinal forms used after a noun. Include only the
    # post-nominal forms explicitly listed or exemplified there. ``kan`` is
    # excluded except for ``kan`` in post-nominal position, which COERLL
    # explicitly gives as the natural form in ``àga kan`` (one chair).
    "kan": 1,
    "méjì": 2,
    "mẹ́ta": 3,
    "mẹ́rin": 4,
    "márùnún": 5,
    "márùn-ún": 5,
    "mẹ́fà": 6,
    "méje": 7,
    "mẹ́jọ": 8,
    "mẹ́sànán": 9,
    "mẹ́sàn-án": 9,
    "mẹ́wàá": 10,
    "mókànlá": 11,
    "méjìlá": 12,
    "mẹ́tàlá": 13,
    "mẹ́tàdínlógún": 17,
}

# The mathematical terminology proposed in Ẹlẹ́ṣin (2022), p. 52, lists
# ``ojú dẹ́símà`` for decimal point. Fractional digits are read individually
# below as a deterministic, precision-preserving scoring convention.
_YORUBA_DECIMAL_POINT = "ojú dẹ́símà"

# The National Language Centre's Yoruba mathematics vocabulary gives
# ``nọ́ḿbà adínsódo`` for “negative number”. Use the complete sourced term as
# an explicit sign phrase rather than inventing a bound morpheme.
_YORUBA_NEGATIVE_NUMBER = "nọ́ḿbà adínsódo"

# These are complete, source-attested percentage phrases, retained as a finite
# table because the references show more than one construction. They do not
# establish a productive renderer for unlisted values.
_YORUBA_PERCENT_FORMS = {
    2: "ìdá méjì nínú ọgọ́rùn-ún",
    27: "ìdá ọgbọ̀n-ódín mẹ́ta",
    29: "ìdá mọ́kàndínlọ́gbọ̀n nínú ọgọ́rùn-ún",
    30: "ìdá ọgbọ̀n nínú ọgọ́rùn-ún",
    33: "ìdá ọgbọ̀n-ólémẹ́ta",
    40: "ogójì nínú ọgọ́rùn-ún",
    60: "ìdá ọgọ́ta",
    70: "ìdá àádọ́rin nínú ọgọ́rùn-ún",
    98: "ìdá ọgọ́rùn-ún ó dín méjì",
}


def _build_yoruba_phrase_table(
    forms: dict[int, str],
    aliases: dict[str, str],
    phrase_aliases: dict[str, str],
    postnominal_values: dict[str, int],
    source_phrase_values: dict[str, int] | None = None,
) -> tuple[dict[str, int], set[str], set[str]]:
    """Build unique phrase values and retain ambiguous phrases as protected tokens.

    Args:
        forms: Canonical phrase forms keyed by numeric value.
        aliases: Alternative phrases mapped to canonical phrases.
        phrase_aliases: Longer alternative phrases mapped to canonical phrases.
        source_phrase_values: Independently sourced expressions mapped directly
            to their documented values.
        postnominal_values: Source-attested forms used after counted nouns.

    Returns:
        A unique phrase-to-value mapping, ambiguous phrases, and all number
        tokens used by either kind of phrase.

    Raises:
        ValueError: If an alias points to a phrase absent from the source tables.
    """
    candidates: dict[str, set[int]] = {}

    def add(phrase: str, value: int) -> None:
        candidates.setdefault(unicodedata.normalize("NFC", phrase), set()).add(value)

    for value, phrase in forms.items():
        add(phrase, value)
    for alias_map in (aliases, phrase_aliases):
        for alias, canonical in alias_map.items():
            canonical_values = candidates.get(unicodedata.normalize("NFC", canonical))
            if not canonical_values:
                raise ValueError(f"Unknown canonical Yorùbá number phrase: {canonical}")
            for value in canonical_values:
                add(alias, value)
    for phrase, value in (source_phrase_values or {}).items():
        add(phrase, value)
    for phrase, value in postnominal_values.items():
        add(phrase, value)

    phrase_to_value = {
        phrase: next(iter(values))
        for phrase, values in candidates.items()
        if len(values) == 1
    }
    ambiguous_phrases = {
        phrase for phrase, values in candidates.items() if len(values) > 1
    }
    number_words = {word for phrase in candidates for word in phrase.split()}
    return phrase_to_value, ambiguous_phrases, number_words


class YorubaDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell validated Standard Yorùbá cardinal values.

    Attributes:
        max_value: Largest listed reverse output; intermediate values above
            the complete 0–40 range are sparse and are not all supported.
        canonicalize_aliases: Whether to canonicalize listed word aliases in
            addition to expanding digits. Text pipelines disable this because
            the forward parser already handles validated numeric spans and
            global alias replacement could alter unsupported expressions.
    """

    max_value = 1_000_000_000_000
    forms = _YORUBA_FORMS
    _canonical_model_forms = _YORUBA_CANONICAL_MODEL_FORMS
    # Alternative forms that the cited sources explicitly identify as values
    # equivalent to the canonical forms above.
    aliases = _YORUBA_ALIASES
    extended_forms = _YORUBA_EXTENDED_FORMS
    phrase_aliases = _YORUBA_PHRASE_ALIASES
    # These spellings map to one in the source table, but the explicit parser
    # only accepts the documented numeric contexts. Avoid alias-only global
    # rewriting of an ordinary, potentially ambiguous standalone word.
    _context_sensitive_aliases = frozenset({"oókan", "oókàn"})
    canonicalize_aliases = True
    _PERCENT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<value>\p{Nd}+)\s*(?P<percent>[%％])"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _DECIMAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<integer>\p{Nd}+)[.](?P<fraction>\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-−%％]|[.,]\p{Nd})"
    )
    _NEGATIVE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[\-−])(?P<number>\p{Nd}+(?:\.\p{Nd}+)?)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-−%％]|[.,](?=\p{Nd}))"
    )
    _INVALID_SPACE_GROUP_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])\p{Nd}{1,3}"
        r"[ \u00a0\u202f]+\p{Nd}{4,}"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _CURRENCY_ARITHMETIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"[+\-−]?\s*(?:NGN|₦|XOF)\s*[+\-−]?\s*"
        r"\p{Nd}+(?:[.,]\p{Nd}+)*\s*[+\-−]\s*"
        r"\p{Nd}+(?:[.,]\p{Nd}+)*|"
        r"[+\-−]?\s*\p{Nd}+(?:[.,]\p{Nd}+)*\s*[+\-−]\s*"
        r"\p{Nd}+(?:[.,]\p{Nd}+)*\s*(?:NGN|₦|XOF))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _percent_forms = _YORUBA_PERCENT_FORMS
    # COERLL, Yorùbá Yé Mi, Chapter 6, pp. 146–150, explicitly uses these
    # kobo values in prices and dialogue. Do not generalize the currency
    # grammar to other minor-unit values based only on the cardinal table.
    _sourced_kobo_values = frozenset({1, 16, 30, 40, 50, 60, 80})
    _NGN_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?:(?P<prefix>NGN|₦)\s*(?P<prefix_amount>"
        r"(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
        r"(?:\.\p{Nd}{2})?)|(?P<suffix_amount>"
        r"(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
        r"(?:\.\p{Nd}{2})?)\s*(?P<suffix>NGN|₦))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    # Yoruba is also spoken in Benin, where XOF is legal tender. This supports
    # only whole XOF amounts whose cardinals are independently attested above.
    _XOF_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?:(?P<prefix>XOF)\s*(?P<prefix_amount>"
        r"\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)|"
        r"(?P<suffix_amount>\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
        r"\s*(?P<suffix>XOF))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )

    def __call__(self, text: str) -> str:
        """Expand validated numeral tokens while preserving unsupported forms.

        Args:
            text: Yorùbá text containing cardinal numerals.

        Returns:
            Text with supported cardinal values spelled in marked orthography.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        if self.canonicalize_aliases:
            text = self._canonicalize_aliases(text, self.aliases)
            text = self._canonicalize_aliases(text, self.phrase_aliases)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _replace_negative_numbers(cls, text: str) -> str:
        """Render supported negative cardinals and dot-decimal expressions."""

        def replace(match: regex.Match[str]) -> str:
            number = match.group("number")
            if "." in number:
                rendered = cls._replace_supported_decimals(number)
                if rendered == number:
                    return match.group()
            else:
                digits = "".join(str(unicodedata.decimal(char)) for char in number)
                if (len(digits) > 1 and digits.startswith("0")) or int(digits) == 0:
                    return match.group()
                rendered = cls.forms.get(
                    int(digits), cls.extended_forms.get(int(digits))
                )
                if rendered is None:
                    return match.group()
            return f"{_YORUBA_NEGATIVE_NUMBER} {rendered}"

        return cls._NEGATIVE_PATTERN.sub(replace, text)

    @classmethod
    def _replace_supported_decimals(cls, text: str) -> str:
        """Render decimals whose integer part has a sourced cardinal form."""

        def replace(match: regex.Match[str]) -> str:
            # Do not detach an unsupported decimal from a preceding currency
            # marker. Supported NGN amounts have already been converted.
            prefix = text[: match.start()]
            if regex.search(r"(?:NGN|XOF|USD|₦)\s*$", prefix, flags=regex.IGNORECASE):
                return match.group()
            integer_digits = "".join(
                str(unicodedata.decimal(char)) for char in match.group("integer")
            )
            if len(integer_digits) > 1 and integer_digits.startswith("0"):
                return match.group()
            integer_value = int(integer_digits)
            integer_words = cls.forms.get(
                integer_value, cls.extended_forms.get(integer_value)
            )
            if integer_words is None:
                return match.group()
            fraction_words = []
            for char in match.group("fraction"):
                digit = unicodedata.decimal(char)
                word = cls.forms.get(digit)
                if word is None:
                    return match.group()
                fraction_words.append(word)
            return (
                f"{integer_words} {_YORUBA_DECIMAL_POINT} "
                f"{' '.join(fraction_words)}"
            )

        return cls._DECIMAL_PATTERN.sub(replace, text)

    @classmethod
    def _parse_ngn_amount(cls, amount: str) -> tuple[int, int] | None:
        """Parse a whole-naira amount with optional two-digit kobo."""
        integer, separator, fraction = amount.partition(".")
        groups = integer.split(",")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        try:
            integer_digits = "".join(
                str(unicodedata.decimal(char)) for group in groups for char in group
            )
            fraction_digits = (
                "".join(str(unicodedata.decimal(char)) for char in fraction)
                if separator
                else "00"
            )
            value = int(integer_digits)
            kobo = int(fraction_digits)
        except (TypeError, ValueError):
            return None
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return None
        return value, kobo

    @classmethod
    def _replace_ngn_amounts(cls, text: str) -> str:
        """Render explicitly marked NGN amounts with source-backed units."""

        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            parsed = cls._parse_ngn_amount(amount)
            if parsed is None:
                return match.group()
            naira, kobo = parsed
            if naira > 1_000_000:
                return match.group()
            naira_words = cls.forms.get(naira, cls.extended_forms.get(naira))
            kobo_words = cls.forms.get(kobo, cls.extended_forms.get(kobo))
            if (naira and naira_words is None) or (kobo and kobo_words is None):
                return match.group()
            if kobo and kobo not in cls._sourced_kobo_values:
                return match.group()
            amount_parts: list[str] = []
            if naira:
                # The University of Wisconsin Yoruba market lesson states
                # that ``naira`` follows 20, 30, 40, etc., but precedes other
                # numbers (for example, ``àádọta naira`` vs. ``naira mẹ́ta``).
                if naira == 1:
                    amount_parts.append("náírà kan")
                elif 20 <= naira <= 90 and naira % 10 == 0:
                    amount_parts.append(f"{naira_words} náírà")
                else:
                    amount_parts.append(f"náírà {naira_words}")
            if kobo:
                if kobo == 1:
                    # GNS 104, currency-counting section, lists ``kóbò kan``
                    # as one kobo.
                    amount_parts.append("kóbò kan")
                elif kobo == 16:
                    # COERLL p. 150 attests the noun-before-number phrase
                    # ``Kọ́bọ̀ mérìndínlógún`` (16 kobo).
                    amount_parts.append("kóbò mérìndínlógún")
                else:
                    amount_parts.append(f"{kobo_words} kóbò")
            if not amount_parts:
                zero_words = cls.forms.get(0, cls.extended_forms.get(0))
                if zero_words is None:
                    return match.group()
                amount_parts.append(f"{zero_words} náírà")
            return " àti ".join(amount_parts)

        return cls._NGN_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_sourced_percentages(cls, text: str) -> str:
        """Render only complete percentage phrases independently attested."""

        def replace(match: regex.Match[str]) -> str:
            digits = "".join(
                str(unicodedata.decimal(char)) for char in match.group("value")
            )
            if len(digits) > 1 and digits.startswith("0"):
                return match.group()
            return cls._percent_forms.get(int(digits), match.group())

        return cls._PERCENT_PATTERN.sub(replace, text)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Expand supported forms before shielding remaining numeric syntax."""
        text, currency_protected = cls._protect_currency_arithmetic(text)
        text = cls._replace_negative_numbers(text)
        text = cls._replace_sourced_percentages(text)
        text = cls._replace_ngn_amounts(text)
        text = cls._replace_xof_amounts(text)
        text = cls._replace_supported_decimals(text)
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text, additional_pattern=cls._INVALID_SPACE_GROUP_PATTERN
        )
        return text, BaseNumberNormalizer.merge_protected_numbers(
            currency_protected, protected
        )

    @classmethod
    def _protect_currency_arithmetic(cls, text: str) -> tuple[str, list[str]]:
        """Shield currency arithmetic before individual amounts can be read."""
        return BaseNumberNormalizer.protect_pattern_matches(
            text, cls._CURRENCY_ARITHMETIC_PATTERN
        )

    @classmethod
    def _replace_xof_amounts(cls, text: str) -> str:
        """Render explicitly coded whole XOF amounts for sourced cardinals."""

        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            groups = amount.split(",")
            if len(groups) > 1 and (
                not 1 <= len(groups[0]) <= 3
                or any(len(group) != 3 for group in groups[1:])
            ):
                return match.group()
            try:
                digits = "".join(
                    str(unicodedata.decimal(char)) for group in groups for char in group
                )
                value = int(digits)
            except (TypeError, ValueError):
                return match.group()
            if value > 1_000_000:
                return match.group()
            if len(digits) > 1 and digits.startswith("0"):
                return match.group()
            words = cls.forms.get(value, cls.extended_forms.get(value))
            if words is None:
                return match.group()
            unit = "franki CFA ìwọ̀orùn Áfríkà"
            if value == 1:
                return f"{unit} kan"
            return f"{words} {unit}"

        return cls._XOF_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _canonicalize_aliases(cls, text: str, aliases: dict[str, str]) -> str:
        """Canonicalize sourced aliases without matching inside Unicode words.

        Python's ``re`` considers combining marks non-word characters. That
        makes ``(?<!\\w)`` an unsafe boundary for Yorùbá: an alias could match
        after a decomposed accent that belongs to the preceding letter. Match
        Unicode letters, marks, numbers, and connector punctuation as word
        characters, and accept both NFC and NFD spellings of each listed alias.
        """
        for alias, canonical in aliases.items():
            if alias in cls._context_sensitive_aliases:
                continue
            spellings = {alias, unicodedata.normalize("NFD", alias)}
            for spelling in spellings:
                pattern = regex.compile(
                    rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
                    rf"{regex.escape(spelling)}"
                    rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
                )
                text = pattern.sub(canonical, text)
        return text

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._canonical_model_forms.get(
            value,
            self.forms.get(value, self.extended_forms.get(value, match.group())),
        )


class YorubaWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert explicitly listed Standard Yorùbá cardinal phrases to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest value represented by the validated phrase table.
    """

    digits_to_words_normalizer_class = YorubaDigitsToWordsNumberNormalizer
    max_value = YorubaDigitsToWordsNumberNormalizer.max_value
    _WORD_PATTERN = regex.compile(r"[\p{L}\p{M}]+(?:-[\p{L}\p{M}]+)*")
    # ``kan`` is also the tone-unmarked spelling of the verb ``kàn`` (“touch”).
    # Only convert it after nouns explicitly exercised by the cited COERLL
    # cardinal material; an arbitrary preceding word does not establish noun
    # context (for example, ``Má ṣe fọwọ kan!``).
    _postnominal_one_noun_cues = frozenset({"àga", "ìwé"})
    _unsupported_number_prefix_words = frozenset(
        {
            "aago",
            "owó",
            "náírà",
            "naira",
            "kóbò",
            "kobo",
            "ìpín",
        }
    )
    _unsupported_number_context_words = frozenset(
        {
            # Month names from the Unicode CLDR Yoruba Gregorian calendar.
            "oṣù",
            "ṣẹ́rẹ́",
            "èrèlè",
            "ẹrẹ̀nà",
            "ìgbé",
            "ẹ̀bibi",
            "òkúdu",
            "agẹmọ",
            "ògún",
            "owewe",
            "ọ̀wàrà",
            "bélú",
            "ọ̀pẹ̀",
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
            # Clock-time and money expressions documented in COERLL lessons.
            "aago",
            "àárọ̀",
            "ọ̀sán",
            "ìrọ̀lẹ́",
            "alẹ́",
            "òru",
            "ìṣẹ́jú",
            "wákàtí",
            "àbọ̀",
            "ku",
            "kọjá",
            "owó",
            "náírà",
            "naira",
            "kóbò",
            "kobo",
            # Percentage expressions are outside the supported cardinal list.
            "ìpín",
            "ìdá-ọgọ́rùn-ún",
            "percentage",
            "percent",
            # COERLL Yoruba Yé Mi, Chapter 10, lists these ordinal forms and
            # notes deletion of the initial /i/ when they modify a noun.
            "ìkíní",
            "ìkejì",
            "ìkẹta",
            "ìkẹrin",
            "ìkarùnún",
            "ìkẹfà",
            "ìkeje",
            "ìkẹjọ",
            "ìkẹsànán",
            "ìkẹwàá",
            "ìkẹkànlá",
            "ìkejìlá",
            "kìíní",
            "kejì",
            "kẹta",
            "kẹrin",
            "karùnún",
            "kẹfà",
            "keje",
            "kẹjọ",
            "kẹsànán",
            "kẹwàá",
            "kẹkànlá",
            "kejìlá",
        }
    )

    (
        _phrase_to_value,
        _ambiguous_phrases,
        _number_words,
    ) = _build_yoruba_phrase_table(
        {**_YORUBA_FORMS, **_YORUBA_EXTENDED_FORMS},
        _YORUBA_ALIASES,
        _YORUBA_PHRASE_ALIASES,
        _YORUBA_POSTNOMINAL_VALUES,
        source_phrase_values=_YORUBA_MODEL_PHRASE_VALUES,
    )

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Match the longest complete expression in the sourced phrase table."""
        phrase_end = start
        while phrase_end < len(words) and cls._is_number_word(words[phrase_end]):
            phrase_end += 1
        for end in range(phrase_end, start, -1):
            phrase = " ".join(words[start:end])
            if phrase in cls._ambiguous_phrases:
                return None
            value = cls._phrase_to_value.get(phrase)
            if value is not None:
                # Bare ``ọ̀kan`` is also used pronominally and as a determiner;
                # without a counted noun or larger numeral, retain it. COERLL
                # specifically attests ``kan`` after a counted noun (``àga
                # kan``), so permit only that contextual one form here.
                if end == start + 1 and value == 1:
                    if phrase not in {"kan", "ọ̀kan", "oókan"}:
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
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False
        if words[start:end] == ["kan"]:
            previous = cls._previous_word_in_sentence(text, matches, start)
            return previous in cls._postnominal_one_noun_cues
        if words[start:end] in (["ọ̀kan"], ["oókan"]):
            previous = cls._previous_word_in_sentence(text, matches, start)
            following = cls._following_word_in_sentence(text, matches, end)
            if following == "ni":
                # SettemilaLingue explicitly gives ``Ọ̀kan ni`` for “It is
                # one,” where the numeral itself is being named.
                return True
            if following in {"àti", "ati"} and end + 1 < len(words):
                return cls._is_number_word(
                    words[end + 1]
                ) and cls._tokens_share_sentence(text, matches, start, end + 1)
            if (
                previous in {"àti", "ati"}
                and start >= 2
                and cls._is_number_word(words[start - 2])
            ):
                return cls._tokens_share_sentence(text, matches, start - 2, start)
            return False
        return True

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        """Recognize tokens that occur in explicitly listed number phrases."""
        return word in cls._number_words

    @classmethod
    def _normalize_word(cls, word: str) -> str:
        """Normalize canonically equivalent Unicode spellings to NFC."""
        return unicodedata.normalize("NFC", word.lower())
