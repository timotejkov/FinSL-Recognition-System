#!/usr/bin/env python3
"""Prepare the training material of the released models from the full feature stores.

Usage:
  scripts/clean-training-stores.py --corpus-store work/store-corpus \\
      --dictionary-store work/store-dictionary --sessions data/cfinsl/sessions --out work/clean

  --corpus-store      store of CFinSL tokens (finsl model store corpus)
  --dictionary-store  store of Suomen Signbank videos (finsl model store dictionary)
  --sessions          folder with one folder per CFinSL recording, each holding its .eaf file
  --material          which clips to leave out (default configs/training-material.json)
  --out               receives store-corpus/, store-dictionary/ and report.json

Corpus tokens that are a marked part of a compound and the dictionary videos listed in the
material file are left out (finsl.model.cleaning explains the rules). Train on the result
with `finsl model fit --store OUT/store-corpus --dictionary-store OUT/store-dictionary`.
"""

from __future__ import annotations

import argparse
import collections
import functools
import json
import sys
from pathlib import Path

from finsl.model import cleaning
from finsl.model.store import open_store

HERE = Path(__file__).resolve().parent.parent


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--corpus-store", type=Path, required=True)
    p.add_argument("--dictionary-store", type=Path, required=True)
    p.add_argument("--sessions", type=Path, required=True)
    p.add_argument("--material", type=Path, default=HERE / "configs" / "training-material.json")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    material = json.loads(a.material.read_text(encoding="utf-8"))
    compounds = {f"signbank:{i}" for i in material["compound_entries"]["entries"]}
    left_out = {(v["entry"], v["video"]) for v in material["dictionary_videos_left_out"]["videos"]}

    @functools.cache
    def notes_of(session: str, file: str) -> dict[str, list[cleaning.Span]]:
        return cleaning.compound_notes(a.sessions / session / f"{file}.eaf")

    corpus = open_store(a.corpus_store).items
    part = cleaning.corpus_compound_parts(corpus, notes_of, compounds)
    cleaning.write_subset(
        a.corpus_store,
        a.out / "store-corpus",
        [not x for x in part],
        "without corpus tokens that are a marked part of a compound",
    )

    dictionary = open_store(a.dictionary_store).items
    videos = [cleaning.dictionary_video(it["clip_id"]) for it in dictionary]
    missing = sorted(left_out - set(videos))
    if missing:
        print(f"listed videos that are not in the dictionary store: {missing}", file=sys.stderr)
        return 1
    cleaning.write_subset(
        a.dictionary_store,
        a.out / "store-dictionary",
        [v not in left_out for v in videos],
        "without dictionary videos judged to show another sign",
    )

    removed = collections.Counter(it["gloss"] for it, x in zip(corpus, part, strict=True) if x)
    labels_before = collections.Counter(it["label"] for it in corpus)
    labels_after = collections.Counter(
        it["label"] for it, x in zip(corpus, part, strict=True) if not x
    )
    report = {
        "corpus_tokens": len(corpus),
        "compound_parts_left_out": sum(part),
        "corpus_tokens_kept": len(corpus) - sum(part),
        "signs_losing_all_corpus_tokens": sorted(set(labels_before) - set(labels_after)),
        "most_parts_left_out": removed.most_common(20),
        "dictionary_videos": len(dictionary),
        "dictionary_videos_left_out": sum(v in left_out for v in videos),
        "dictionary_signs_kept": len(
            {it["label"] for it, v in zip(dictionary, videos, strict=True) if v not in left_out}
        ),
        "dictionary_signs": len({it["label"] for it in dictionary}),
    }
    (a.out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
