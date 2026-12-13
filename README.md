# FinSL Recognition System

An open-source system for recognising Finnish Sign Language (FinSL, *suomalainen viittomakieli*) from an ordinary camera, built to be embedded in apps, public services and commercial products.

> **Status:** phase 0 (M0 Foundation). The data tooling, landmark cache, data audit and phase 0 checks are implemented; no recognition model exists yet. Requirements are in the [project wiki](https://github.com/timotejkov/FinSL-Recognition-System/wiki/PRD).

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

On Linux, OpenCV and MediaPipe need `libgl1`, `libegl1` and `libgles2`. A container image is defined in `Dockerfile`.

## Phase 0 workflow

```bash
finsl import signbank --source signbank_export.csv --out data            # FR-DAT-02
finsl import cfinsl --eaf corpus/eaf --video corpus/video --out data      # FR-DAT-01
finsl landmarks extract --manifest data/manifest.jsonl --cache data/cache # FR-DAT-05
finsl audit --manifest data/manifest.jsonl --cache data/cache --out data/reports/audit.json

finsl check data-audit         --audit data/reports/audit.json --out data/reports/data-audit.json
finsl check landmark-quality   --audit data/reports/audit.json --out data/reports/landmark-quality.json
finsl check hardware-benchmark --camera 0 --attest-reference-class --out data/reports/hardware-benchmark.json
finsl check landmark-compat    --reference gislr_sample.parquet --out data/reports/landmark-compat.json
finsl gate m0 --reports data/reports --out data/reports/gate-m0.json
```

Every command prints a JSON report. Exit codes: `0` pass, `1` check failed, `2` usage or input format error, `3` required input missing (check blocked). Settings can be given in a YAML file with `--config`; see `src/finsl/config.py` for the keys and defaults.

## Data contracts

Every file the tools read or write has a JSON Schema in [`src/finsl/schemas/`](src/finsl/schemas) (`finsl schema NAME` prints one). The same schemas are published as OpenAPI 3.1 components in [`openapi/finsl.openapi.yaml`](openapi/finsl.openapi.yaml).

## Data and licensing

- Code: [Apache License 2.0](LICENSE). Licences of all data sources and dependencies: [`licence-inventory.yaml`](licence-inventory.yaml).
- Trained models: [CC BY-NC-SA 4.0](MODEL_LICENSE.md), the licence of the Finnish Sign Language data they are trained on (Corpus of Finnish Sign Language, Suomen Signbank). Models may be used and adapted for non-commercial purposes with attribution; adaptations are shared under the same licence.
- Corpus video and landmarks derived from it are personal data. They stay outside the repository (`data/` is ignored) and are never redistributed.

## Contributing

Changes go through pull requests with review, Conventional Commits titles and green CI (lint, type check, tests on Python 3.10 to 3.12 and on macOS and Windows, package and container build). Install the hooks with `pre-commit install --hook-type pre-commit --hook-type commit-msg`.

## Acknowledgements

The overall approach builds on ideas from [ASL-Recognition-System](https://github.com/Muhib-Mehdi/ASL-Recognition-System) (MIT). FinSL resources come from the University of Jyväskylä and the Finnish Association of the Deaf.
