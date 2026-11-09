"""Hindi amounts for currencies used by Gulf Hindi-speaking communities.

Currency names follow CLDR Hindi 49. The UAE central bank establishes 100
fils per dirham, and a Hindi government-hosted UAE reference attests ``फिल्स``
as the subunit name. Saudi Central Bank sources establish the riyal and
halala denominations; a Government of India Hindi publication states that a
Saudi riyal contains 100 halala.

Sources: https://unicode.org/cldr/charts/49/summary/hi.html;
https://rulebook.centralbank.ae/en/rulebook/article-52-currency-unit;
https://tropmet.res.in/rajbhasha_pdf/Hindi-Smarika-2023-Final.pdf;
https://www.sama.gov.sa/en-us/Currency/Pages/SixthIssue.aspx;
https://commerce.gov.in/hi/wp-content/uploads/sites/2/2020/02/MOC_635574490537678966_conf_wana.pdf.
Other Gulf currency sources are the Central Bank of Oman, the Central Bank of
Kuwait, Qatar Central Bank Law No. 13 of 2012, the Central Bank of Bahrain
law, and Hindi currency glossaries that attest the subunit names.
Sources: https://cbo.gov.om/Pages/Currency.aspx;
https://www.cbk.gov.kw/en/legislation-and-regulation/cbk-law/chapter-one;
https://www.qcb.gov.qa/LegislationFilesLaws/%D8%A7%D9%84%D9%86%D8%B5%20%D8%A7%D9%84%D8%A5%D9%86%D8%AC%D9%84%D9%8A%D8%B2%D9%8A%20%D8%A7%D9%84%D9%85%D8%B9%D8%AA%D9%85%D8%AF%20%D9%84%D9%82%D8%A7%D9%86%D9%88%D9%86%20%D8%B1%D9%82%D9%85%2013%20%D9%84%D8%B3%D9%86%D8%A9%202012%20%D8%A8%D8%A5%D8%B5%D8%AF%D8%A7%D8%B1%20%D9%82%D8%A7%D9%86%D9%88%D9%86%20%D9%85%D8%B5%D8%B1%D9%81%20%D9%82%D8%B7%D8%B1%20%D8%A7%D9%84%D9%85%D8%B1%D9%83%D8%B2%D9%8A%20%D9%88%D8%AA%D9%86%D8%B8%D9%8A%D9%85%20%D8%A7%D9%84%D9%85%D8%A4%D8%B3%D8%B3%D8%A7%D8%AA%20%D8%A7%D9%84%D9%85%D8%A7%D9%84%D9%8A%D8%A9.pdf;
https://www.cbb.gov.bh/wp-content/uploads/2018/12/THE_CENTRAL_BANK_OF_BAHRAIN_AND_FINANCIAL_INSTITUTIONS_LAW_ENGLISH.pdf;
https://www.countryreports.org/hi/glossary/k;
https://www.countryreports.org/hi/glossary/b;
https://dict.hinkhoj.com/baisa-meaning-in-hindi.words;
https://timesnowhindi.com/web-stories/business/qatar-100-riyal-in-indian-rupees-how-many-types-of-notes-in-qatar/photostory/107713392.cms.
"""

from hyperion.text_norm.hindi_number_normalizer import (
    HindiDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.hindi_text_normalizer import HindiTextNormalizer


def test_hindi_expands_explicit_aed_and_sar_amounts() -> None:
    normalize = HindiDigitsToWordsNumberNormalizer()
    examples = {
        "AED 0": "शून्य संयुक्त अरब अमीरात दिरहम",
        "AED 1": "एक संयुक्त अरब अमीरात दिरहम",
        "AED 1.50": "एक संयुक्त अरब अमीरात दिरहम पचास फिल्स",
        "−AED 0.01": "माइनस शून्य संयुक्त अरब अमीरात दिरहम एक फिल्स",
        "SAR 1.05": "एक सउदी रियाल पाँच हलाला",
        "2.50 SAR": "दो सउदी रियाल पचास हलाला",
        "+SAR 1": "धनात्मक एक सउदी रियाल",
        "SAR 1e3": "एक गुणा दस की घात तीन सउदी रियाल",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected
    text_normalize = HindiTextNormalizer()
    assert text_normalize("मूल्य AED 1.50") == (
        "मूल्य एक संयुक्त अरब अमीरात दिरहम पचास फिल्स"
    )
    assert text_normalize("SAR 1.005") == "sar 1.005"


def test_hindi_preserves_ambiguous_and_unsupported_gulf_currency_forms() -> None:
    normalize = HindiDigitsToWordsNumberNormalizer()
    for source in ("Dh 1.50", "SAR 1.005", "AED 01.50", "$ 1.50"):
        assert normalize(source) == source


def test_hindi_expands_explicit_omr_qar_kwd_and_bhd_amounts() -> None:
    normalize = HindiDigitsToWordsNumberNormalizer()
    examples = {
        "OMR 1": "एक ओमानी रियाल",
        "OMR 1.005": "एक ओमानी रियाल पाँच बैसा",
        "+0.1 OMR": "धनात्मक शून्य ओमानी रियाल एक सौ बैसा",
        "QAR 1.05": "एक क़तरी रियाल पाँच दिरहम",
        "QAR 0.01": "शून्य क़तरी रियाल एक दिरहम",
        "KWD 0.001": "शून्य कुवैती दिनार एक फिल्स",
        "−KWD 2.5": "माइनस दो कुवैती दिनार पाँच सौ फिल्स",
        "1.025 BHD": "एक बहरीनी दिनार पच्चीस फिल्स",
        "BHD 2e3": "दो गुणा दस की घात तीन बहरीनी दिनार",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected

    text_normalize = HindiTextNormalizer()
    assert text_normalize("मूल्य KWD 0.001") == ("मूल्य शून्य कुवैती दिनार एक फिल्स")
    for unchanged in (
        "OMR 1.0001",
        "QAR 1.005",
        "KWD 01.000",
        "BHD 1.0000",
        "KWD 1,23.000",
    ):
        assert normalize(unchanged) == unchanged
