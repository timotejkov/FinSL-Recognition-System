"""Classify CFinSL gloss values into token categories.

The conventions follow the CFinSL annotation guidelines (University of Jyväskylä) and
Salonen et al. (2020), Table 3:

=================  ==========================  ==================
Category           Marker                      Example
=================  ==========================  ==================
pointing           prefix ``OS:`` / ``OS(..):``  ``OS:minä``
fingerspelling     suffix ``_sa``              ``p-e-k-k-a_sa``
depicting          suffix ``_kv`` + subtype     ``_kvkk``
gesture            suffix ``_ele``             ``PALM-UP_ele``
numeral            suffix ``_num``             ``KUUSI-VUOTTA_num``
unclear sign       ``ZZZ`` or a child code      ``@epä``, ``@hv``, ``@kes``
=================  ==========================  ==================

Grammatical codes (``@neg``, ``@toisto``, ``@y``, ``@poijul``, ``@sv``, ``@lv``) may appear
in the gloss value or on the child tier. They do not change the sign class and are removed
from the gloss used as the class key; ``@sv`` (lexicalised fingerspelling) and ``@lv``
(loan) remain lexical signs. Variant markers in parentheses, such as ``ISÄ(Ax)``, are kept,
because Suomen Signbank lists variants as separate ID-glosses; :func:`sign_name` gives the
sign that such variants share.

The released corpus may differ from the guidelines in detail. The importer records every
raw value and the audit reports category counts, so a mismatch is visible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Child-tier or inline codes that mark the token as uncertain or unclear.
UNCERTAIN_CODES = frozenset({"@epä", "@hv", "@kes"})

_CODE_RE = re.compile(r"@[^\s@]+")
_POINTING_RE = re.compile(r"^OS(\([^)]*\))?:", re.IGNORECASE)
_SUFFIX_RES = (
    ("fingerspelling", re.compile(r"_sa\b")),
    ("depicting", re.compile(r"_kv[a-zäö]*\b", re.IGNORECASE)),
    ("gesture", re.compile(r"_ele\b")),
    ("numeral", re.compile(r"_num\b")),
)
_UNCLEAR_RE = re.compile(r"^(ZZZ|zzz)\b|\?")


@dataclass(frozen=True)
class GlossInfo:
    raw: str
    gloss: str
    category: str
    codes: tuple[str, ...]
    uncertain: bool


def split_codes(value: str) -> tuple[str, tuple[str, ...]]:
    """Separate ``@`` codes from a gloss value: ``"ISÄ@neg"`` -> ``("ISÄ", ("@neg",))``."""
    codes = tuple(_CODE_RE.findall(value))
    base = _CODE_RE.sub("", value).strip()
    return base, codes


# ID-glosses that share their name with others and are another sign all the same: Suomen
# Signbank translates them differently from the entries they share the name with. Judged
# from the translations of the 209 candidate signs; a new vocabulary needs the same check
# of every name that occurs more than once.
OWN_SIGNS = frozenset(
    {
        "PÄÄ(G)",  # remember, come to mind; PÄÄ(B) is the head
        "VAPAA(O_ylös)",  # melt, spring, vanish; VAPAA(Vl) is free, to have time
        "TEHDÄ(SS-L_eteen)",  # stone, smith, to craft; TEHDÄ(BB) is to do, work
        "PUUTTUA(1T)",  # not to know; PUUTTUA(2T) is to lack, need
    }
)


def sign_name(gloss: str) -> str:
    """The sign an ID-gloss is a variant of: the gloss without its variant marker,
    ``"KATSOA(O_eteen)"`` -> ``"KATSOA"``. A gloss without a marker is its own sign, and
    so is one of :data:`OWN_SIGNS`, under its whole gloss. Everything from the first
    parenthesis on is taken for a variant marker; that the entries are one sign is a
    decision made name by name, not something the marker says."""
    return gloss if gloss in OWN_SIGNS else gloss.split("(", 1)[0]


def classify(value: str, child_codes: tuple[str, ...] | list[str] = ()) -> GlossInfo:
    """Classify one annotation value, given any codes from its child tier."""
    raw = value
    base, inline_codes = split_codes(value or "")
    extra: list[str] = []
    for c in child_codes:
        extra.extend(_CODE_RE.findall(c) or [c.strip()] if c and c.strip() else [])
    codes = tuple(dict.fromkeys([*inline_codes, *extra]))  # ordered, unique
    uncertain = any(c in UNCERTAIN_CODES for c in codes)

    if not base:
        return GlossInfo(raw, base, "other", codes, uncertain)
    if _POINTING_RE.match(base):
        category = "pointing"
    else:
        category = "lexical"
        for cat, rx in _SUFFIX_RES:
            if rx.search(base):
                category = cat
                break
    if category == "fingerspelling" and base.lower().startswith("zzz"):
        uncertain = True  # unclear fingerspelling, e.g. zzz_sa; still counted as fingerspelling
    elif category == "lexical" and _UNCLEAR_RE.search(base):
        uncertain = True
    # An uncertain annotation is not a reliable token of its category. Unclear
    # fingerspelling (zzz_sa) is the exception: it stays fingerspelling, flagged uncertain,
    # because the audit counts fingerspelled tokens whether or not they are legible.
    if uncertain and category != "fingerspelling":
        category = "other"
    return GlossInfo(raw, base, category, codes, uncertain)
