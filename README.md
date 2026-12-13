# FinSL Recognition System

Recognition of isolated Finnish Sign Language (FinSL, *suomalainen viittomakieli*) signs from an ordinary camera. Video is turned into body, hand and face landmarks with MediaPipe on the user's machine, and a small neural network classifies each sign from the landmarks into a vocabulary of [Suomen Signbank](https://signbank.csc.fi/) glosses.

The repository holds the recognition core only: data tooling, landmark extraction, model training and evaluation, and a camera demo. It is a Python package with a command-line tool, `finsl`. No data and no trained models are included.

## Status

Under development; nothing is released yet.

| Part | State |
| --- | --- |
| Import of the corpus and dictionaries, landmark cache, data audit | Working |
| Isolated-sign model: training, cross-validation by signer, optional ASL pretraining | Working, accepted at a 30-sign vocabulary |
| Live camera demo | Working, not yet formally tested with signers |
| Larger vocabulary, live test set with fluent signers | In progress |
| Speed benchmark on minimum-class hardware | Open ([#11](https://github.com/timotejkov/FinSL-Recognition-System/issues/11)) |
| Fingerspelled letters, exported model bundles | Not started |
| Sign spotting and continuous signing | Not planned for the first version |

Requirements and milestones are in the [PRD](https://github.com/timotejkov/FinSL-Recognition-System/wiki/PRD) in the project wiki. Open work is in the [issue tracker](https://github.com/timotejkov/FinSL-Recognition-System/issues).

## Results so far

All figures are class-balanced top-5 accuracy (the mean over signs of how often the right sign is among the five best guesses).

| Test | 30 signs | 209 signs |
| --- | --- | --- |
| Corpus tokens of signers not seen in training, single model | 0.91 | 0.77 |
| Same, six models averaged | 0.95 | |
| Signbank dictionary clips not used in training, trimmed to the signing span, six models averaged | 0.96 | 0.90 |
| Suvi dictionary clips not used in training, six models averaged | 0.93 | 0.89 |

The corpus figures come from 5-fold cross-validation with folds split by recording pair, three seeds, with and without pretraining ([#14](https://github.com/timotejkov/FinSL-Recognition-System/issues/14)). The dictionary figures come from an experiment whose trimming step is not in the package yet, and the 30-sign dictionary sets are small: 97 Signbank clips, and Suvi clips for only 15 of the 30 signs ([#61](https://github.com/timotejkov/FinSL-Recognition-System/issues/61)). Pretraining on American Sign Language data has shown no measurable effect at 30 signs. Accuracy on live signing has not been measured.

## Requirements

- Python 3.10, 3.11 or 3.12.
- Linux, macOS or Windows. On Linux, OpenCV and MediaPipe need `libgl1`, `libegl1` and `libgles2`.
- For training, PyTorch 2.4 or later. A GPU (CUDA or Apple MPS) is used when present.
- The data, which you obtain yourself (see [Data](#data)).

## Installation

```bash
git clone https://github.com/timotejkov/FinSL-Recognition-System.git
cd FinSL-Recognition-System
pip install -e ".[landmarks,train,demo]"
finsl landmarks fetch-model    # MediaPipe Holistic Landmarker, checksum verified
```

The extras are `landmarks` (MediaPipe), `train` (PyTorch), `demo` (both, plus Pillow), `compat` (reading the pretraining files for `finsl check landmark-compat`) and `dev` (tests and linters).

## Usage

From raw data to a model in front of the camera:

```bash
# 1. Import the dictionary (class list) and the corpus (training tokens) into a data root
finsl import signbank --source signbank.csv --out data
finsl import cfinsl --eaf corpus/eaf --video corpus/video --out data

# 2. Extract landmarks once per video, then audit the data
finsl landmarks extract --manifest data/manifest.jsonl --cache cache
finsl audit --manifest data/manifest.jsonl --cache cache --out data/reports/audit.json

# 3. Build the feature store and train one model on a 30-sign vocabulary
finsl model store corpus --manifest data/manifest.jsonl --cache cache --out work/store-corpus
finsl model fit --store work/store-corpus --audit data/reports/audit.json \
  --vocabulary-size 30 --train-config configs/m1-cv.yaml --out work/model

# 4. Try it
finsl demo --model work/model/model.pt
```

`finsl demo` opens the camera, draws the landmarks and shows the recognised sign with its probability. A model fitted with `--background 1` (and `--dictionary-store`, a store of dictionary clips) has a "no sign" answer and finds the signs in the stream itself: nothing has to mark where a sign starts or ends. `--background-store` (a corpus store of what is not a sign) gives a quarter of the "no sign" examples, and `--spot-windows` cuts the training windows as the demo cuts the stream. Without it, one sign is one movement of the hands away from where they rest and back, and any sign outside the vocabulary comes out as the most similar one the model knows. Several model files after `--model` (fits of the same model with other seeds) are averaged, which gives fewer wrong answers. The signer is taken as right-handed; a left-handed signer starts the demo with `--hand left` (the status line shows which is in force), and a model fitted with `--both-views` needs neither. 

Where the signs are in a stream can also be left to a separate model in front of the classifier. `finsl model store streams` stores whole corpus recordings with their annotated tokens, and `finsl model tagger --streams STORE --out DIR` trains a small network on them that tags every frame as the beginning of a sign, the inside of one, or no sign (`--holdout-fold K` leaves a fold's signers out and scores it on them). `finsl.model.spot.spot_segments` cuts a stream with it and names each cut with the classifier. `finsl demo --model MODEL --tagger DIR/tagger.pt` does the same on the camera, a frame at a time.

`--log DIR` keeps the landmarks of the session, and `--replay DIR/stream-001.npz` reports its signs again without the camera. `--video FILE` runs on a video instead of the camera, and `--guide GLOSS,GLOSS,... --videos DIR` runs a scored test against Signbank reference videos. Quit with `q`. On macOS the terminal needs camera permission (System Settings > Privacy & Security > Camera).

Other commands:

| Command | Purpose |
| --- | --- |
| `finsl model cv`, `finsl model summarise` | Cross-validation by signer and its summary; this is the accuracy estimate for a fitted model |
| `finsl model store gislr`, `finsl model pretrain` | Optional pretraining on the Google Isolated Sign Language Recognition data |
| `finsl model store dictionary` | Feature store of dictionary clips |
| `finsl folds assign` | Reassign cross-validation folds, keeping signers recorded together in one fold |
| `finsl check NAME` | Feasibility checks on the data, landmarks, hardware speed and cross-validation results |
| `finsl schema [NAME]` | Print the JSON Schema of a manifest or report |

`scripts/m1-transfer-experiment.sh DATA_ROOT GISLR_ZIP WORK_DIR` runs the whole cross-validation experiment, with and without pretraining. Every command has `--help`. Apart from the demo, commands print a JSON report and exit with `0` (pass), `1` (check failed), `2` (usage or input error) or `3` (required input missing). Defaults can be overridden with `--config FILE.yaml`; the keys are in [`src/finsl/config.py`](src/finsl/config.py), and training settings are in [`configs/`](configs).

## Data

Nothing here is redistributed with the repository. Each source has its own terms, which you accept when you download it.

| Source | Used for | Where |
| --- | --- | --- |
| Corpus of Finnish Sign Language (CFinSL), narratives, parts 1 and 2 | Training and cross-validation tokens (ELAN annotations and video) | [Language Bank of Finland](https://www.kielipankki.fi/) |
| Suomen Signbank | Class list (ID-glosses), citation clips | [signbank.csc.fi](https://signbank.csc.fi/) |
| Suvi, the dictionary of the Finnish Association of the Deaf | Additional dictionary clips, so far only as a test set | [suvi.viittomat.net](https://suvi.viittomat.net/) |
| Google Isolated Sign Language Recognition (ASL landmarks) | Optional pretraining | [Kaggle `asl-signs`](https://www.kaggle.com/competitions/asl-signs) |

- CFinSL video shows identifiable people and is personal data, as are the landmarks derived from it. The corpus terms include obligations for whoever processes it; read them before downloading.
- Signbank has no public bulk export. `finsl import signbank` reads a CSV or JSON Lines file with one entry per sign; `finsl schema finsl.dictionary-entry/1` prints the format.
- Licences of all sources and dependencies are listed in [`licence-inventory.yaml`](licence-inventory.yaml).

## Repository layout

```
src/finsl/data/        importers for CFinSL and dictionary exports, manifest, folds
src/finsl/landmarks/   MediaPipe backend and the landmark cache
src/finsl/model/       features, feature stores, network, training and cross-validation
src/finsl/demo.py      live camera demo
src/finsl/phase0/      feasibility checks
src/finsl/schemas/     JSON Schemas of manifests and reports
configs/               training settings
tests/unit/            unit tests
tests/acceptance/      acceptance tests against the command-line tool
```

## Development

```bash
pip install -e ".[landmarks,compat,train,dev]"
pip install pre-commit && pre-commit install --hook-type pre-commit --hook-type commit-msg
pytest
ruff check src tests && ruff format --check src tests && mypy
```

Changes go through pull requests that link an issue, use [Conventional Commits](https://www.conventionalcommits.org/) titles and pass CI (lint, type check, unit tests on Python 3.10 to 3.12 on Linux and on 3.12 on macOS and Windows, acceptance tests, package build).

## Licence

- Code: [Apache License 2.0](LICENSE).
- Trained models: [CC BY-NC-SA 4.0](MODEL_LICENSE.md), the licence of the FinSL data they are trained on. Non-commercial use with attribution; adaptations under the same licence.

To cite the software, see [`CITATION.cff`](CITATION.cff).

## Acknowledgements

The approach builds on ideas from [ASL-Recognition-System](https://github.com/Muhib-Mehdi/ASL-Recognition-System) (MIT). The FinSL resources are the work of the University of Jyväskylä and the Finnish Association of the Deaf.
