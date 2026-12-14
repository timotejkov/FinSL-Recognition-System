import pytest

from finsl.data.glosses import classify, split_codes


@pytest.mark.parametrize(
    ("value", "category"),
    [
        ("TALO", "lexical"),
        ("ISÄ(Ax)", "lexical"),
        ("OS:minä", "pointing"),
        ("OS(B):tuo", "pointing"),
        ("p-e-k-k-a_sa", "fingerspelling"),
        ("zzz_sa", "fingerspelling"),
        ("AUTO-AJAA_kvkk", "depicting"),
        ("LIIKKUA_kvx", "depicting"),
        ("PALM-UP_ele", "gesture"),
        ("KUUSI-VUOTTA_num", "numeral"),
        ("ZZZ", "other"),
        ("TALO?", "other"),
        ("", "other"),
        ("KOIRA@neg", "lexical"),
        ("TAKSI@sv", "lexical"),
    ],
)
def test_categories(value: str, category: str) -> None:
    assert classify(value).category == category


def test_child_code_marks_uncertain() -> None:
    info = classify("KISSA", ["@epä"])
    assert info.category == "other"
    assert info.uncertain
    assert info.codes == ("@epä",)


def test_codes_stripped_from_gloss() -> None:
    assert split_codes("KOIRA@neg@toisto") == ("KOIRA", ("@neg", "@toisto"))
    assert classify("KOIRA@neg").gloss == "KOIRA"


def test_unclear_fingerspelling_stays_fingerspelling_but_uncertain() -> None:
    info = classify("zzz_sa")
    assert info.category == "fingerspelling"
    assert info.uncertain


def test_uncertain_pointing_is_other() -> None:
    from finsl.data.glosses import classify

    assert classify("OS:minä", ("@epä",)).category == "other"
    assert classify("zzz_sa").category == "fingerspelling"
