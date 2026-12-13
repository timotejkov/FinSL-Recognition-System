# FinSL Recognition System

An open-source system for recognising Finnish Sign Language (FinSL, *suomalainen viittomakieli*) from an ordinary camera, built to be embedded in apps, public services and commercial products.

> **Status:** M1 (sign model). Data tooling, landmark cache, data audit and the feasibility checks are done; the isolated-sign model, ASL pretraining and signer-independent cross-validation are implemented and being evaluated. Requirements are in the [project wiki](https://github.com/timotejkov/FinSL-Recognition-System/wiki/PRD).

## Scope of version 1.0

- **Isolated signs:** one sign per segment, classified into a vocabulary of Suomen Signbank ID-glosses, with ranked results, confidence and "unknown". The vocabulary size is set by measured accuracy (at least 30 signs).
- **Fingerspelled letters:** single letters of the FinSL manual alphabet, including Å, Ä and Ö.
- **On the user's machine:** video is turned into body, hand and face landmarks locally; no video leaves the device.
- **Deliverables:** Python package, ONNX model bundles with test vectors, and a demo application.

Sign spotting and fingerspelled words are planned for v2.0; continuous recognition is a research track.

## Install

```bash
pip install -e ".[landmarks,compat,dev]"   # Python 3.10 to 3.12
finsl landmarks fetch-model                # pinned MediaPipe Holistic Landmarker, SHA-256 checked
```

On Linux, OpenCV and MediaPipe need `libgl1`, `libegl1` and `libgles2`.

## Data workflow

```bash
finsl import signbank --source signbank_export.csv --out data            # FR-DAT-02
finsl import cfinsl --eaf corpus/eaf --video corpus/video --out data      # FR-DAT-01
finsl landmarks extract --manifest data/manifest.jsonl --cache data/cache # FR-DAT-05
finsl audit --manifest data/manifest.jsonl --cache data/cache --out data/reports/audit.json

finsl check data-audit         --audit data/reports/audit.json --out data/reports/data-audit.json
finsl check landmark-quality   --audit data/reports/audit.json --out data/reports/landmark-quality.json
finsl check hardware-benchmark --camera 0 --out data/reports/hardware-benchmark.json
finsl check landmark-compat    --reference gislr_sample.parquet --out data/reports/landmark-compat.json
```

The hardware benchmark counts only when run on a machine of the minimum hardware class (PRD 7.2); the report records the machine so that this can be judged.

## Sign model workflow

```bash
pip install -e ".[train]"
scripts/m1-transfer-experiment.sh data gislr.zip work   # stores, ASL pretraining, CV, transfer check
```

The script builds the feature stores (`finsl model store corpus|gislr`), pretrains on the Google Isolated Sign Language Recognition data (`finsl model pretrain`), runs 5-fold cross-validation by signer with and without pretraining (`finsl model cv`), summarises it (`finsl model summarise`) and runs `finsl check transfer`. The deciding metric is class-balanced top-5 accuracy; token-weighted accuracy and a most-frequent-signs baseline are reported beside it. Training settings are in `configs/m1-*.yaml`.

## Live demo

```bash
pip install -e ".[demo]"
finsl landmarks fetch-model
finsl model fit --store work/store-corpus --audit data/reports/audit.json --vocabulary-size 30 \
  --train-config configs/m1-cv.yaml --backbone work/pretrain/backbone.pt --out work/model
finsl demo --model work/model/model.pt
```

`finsl model fit` trains one model on every fold and saves it with its sign list (`model.pt`, CC BY-NC-SA 4.0, never committed); cross-validation with the same settings is its accuracy estimate. `finsl demo` opens the camera, draws the landmarks the model sees and shows the recognised sign with its probability and the two runners-up. One sign is one excursion of the hands from where they rest: make the sign, then bring the hands back to where they were or out of the picture (a green dot shows while a sign is being followed). The sign is shown when the model is confident enough (`--min-confidence`, default 0.5); a status line at the bottom reports every attempt, shown or not, and `--log DIR` saves the landmarks and answer of each one. The model knows only its own vocabulary, so another sign can come out as the most similar one it knows. `--hand left` is for left-handed signers (the default takes the hand that moves more), and `--video FILE` runs on a video instead of the camera. `--guide KOIRA,VESI,... --videos DIR` is a guided test: the right half of the window names the sign to make and plays its Signbank reference video from `DIR`, and each answer is scored (`--rounds N` repeats the list). On macOS the terminal needs camera permission (System Settings > Privacy & Security > Camera). Quit with `q`.

Every other command prints a JSON report. Exit codes: `0` pass, `1` check failed, `2` usage or input format error, `3` required input missing (check blocked). Settings can be given in a YAML file with `--config`; see `src/finsl/config.py` for the keys and defaults.

## Data formats

Manifests, dictionary entries, audit and check reports have JSON Schemas in [`src/finsl/schemas/`](src/finsl/schemas); `finsl schema NAME` prints one.

## Data and licensing

- Code: [Apache License 2.0](LICENSE). Licences of all data sources and dependencies: [`licence-inventory.yaml`](licence-inventory.yaml).
- Trained models: [CC BY-NC-SA 4.0](MODEL_LICENSE.md), the licence of the Finnish Sign Language data they are trained on (Corpus of Finnish Sign Language, Suomen Signbank). Models may be used and adapted for non-commercial purposes with attribution; adaptations are shared under the same licence.
- Corpus video and landmarks derived from it are personal data. They stay outside the repository (`data/` is ignored) and are never redistributed.

## Contributing

Changes go through pull requests with review, Conventional Commits titles and green CI (lint, type check, tests on Python 3.10 to 3.12 and on macOS and Windows, package build). Install the hooks with `pre-commit install --hook-type pre-commit --hook-type commit-msg`.

## Acknowledgements

The overall approach builds on ideas from [ASL-Recognition-System](https://github.com/Muhib-Mehdi/ASL-Recognition-System) (MIT). FinSL resources come from the University of Jyväskylä and the Finnish Association of the Deaf.
