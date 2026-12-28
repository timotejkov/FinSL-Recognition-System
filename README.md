# FinSL Recognition System

Software that recognises signs of Finnish Sign Language (FinSL, *suomalainen viittomakieli*) from an ordinary camera. It watches a signer, follows the hands, arms and face, and names each sign it knows with its label in [Suomen Signbank](https://signbank.csc.fi/), the reference dictionary of FinSL.

It recognises signs one at a time from a fixed vocabulary. It does not translate sentences.

The repository holds the recognition core: the tools that prepare the data, the code that trains and tests the models, and a demo that runs a trained model on a camera. Everything is one Python package with one command-line tool, `finsl`. Neither data nor trained models are included; the data comes from the sources listed under [Data](#data).

## Status

Current release: [v0.2.0](https://github.com/timotejkov/FinSL-Recognition-System/releases/tag/v0.2.0), with trained models for 192 signs made one at a time; see [Quick start](#quick-start). Against the first release, v0.1.0, it was trained on material with compound parts and mislabelled dictionary videos left out, and with one hand removed from part of the training examples, so that it answers more two-handed signs made with one hand; on unchanged public videos the two releases do not differ measurably, and v0.2.0 answers somewhat more signs it never learnt ([Results so far](#results-so-far)). On public videos from sources outside the training data the models come close to the accuracy target (on the same videos their settings were chosen on, so these figures are likely somewhat high), but they have not yet been tested against it with fluent signers at a camera, which needs at least three ([#119](https://github.com/timotejkov/FinSL-Recognition-System/issues/119)). To train your own, use the sources listed under [Data](#data).

| Part | State |
| --- | --- |
| Data import, landmark extraction, data audit | Working |
| Sign classifier: training and testing on signers it has never seen | Working; close to the accuracy target at 30 to 50 signs, see [Results so far](#results-so-far) |
| Camera demo | Working; tested with one fluent signer during development, test with three or more to come |
| Interface for other programs (`finsl.Recognizer`) | Working for single signs |
| Finding where signs start and end in continuous signing | Built, accuracy not yet good enough |
| Larger vocabulary, test set recorded with fluent signers | In progress |
| Speed benchmark on minimum-class hardware | Open ([#11](https://github.com/timotejkov/FinSL-Recognition-System/issues/11)) |
| Fingerspelled letters | Recording of samples and training built; no samples recorded yet, so no model and no accuracy figure |
| Model files in an exchange format | Not started |
| Sentence-level recognition | Not planned for the first version |

Requirements and milestones are in the [PRD](https://github.com/timotejkov/FinSL-Recognition-System/wiki/PRD) in the project wiki. Open work is in the [issue tracker](https://github.com/timotejkov/FinSL-Recognition-System/issues).

## Quick start

This runs the released models on your camera, without any training. The models know 192 signs made one at a time. Expect signs without an answer and some wrong answers; [Results so far](#results-so-far) says how often.

You need Python 3.10, 3.11 or 3.12 on Linux, macOS or Windows. On Linux, also install the system libraries `libgl1`, `libegl1` and `libgles2`.

1. Install the package and fetch the MediaPipe landmark model:

   ```bash
   git clone --branch v0.2.0 https://github.com/timotejkov/FinSL-Recognition-System.git
   cd FinSL-Recognition-System
   python -m venv .venv
   source .venv/bin/activate          # on Windows: .venv\Scripts\activate
   pip install -e ".[train,demo]"
   finsl landmarks fetch-model
   ```

   `finsl --version` should now print a version number.

2. Download the four `.pt` files from the [release v0.2.0](https://github.com/timotejkov/FinSL-Recognition-System/releases/tag/v0.2.0) into one folder. `SHA256SUMS.txt` there lets you check them. Read the licence note below before you use them.

3. Start the demo from that folder:

   ```bash
   finsl demo --model sign-model-209-seed0.pt sign-model-209-seed1.pt sign-model-209-seed2.pt --tagger sign-finder.pt --single-signs --min-confidence 0.3 --min-signing 0.3
   ```

   The demo listens for all 192 signs. The figures under [Results so far](#results-so-far) are for a program that listens for 30 signs at a time; see [Using it from your own program](#using-it-from-your-own-program).

4. Sit so that your head, your shoulders and both hands are in the picture, also when your hands rest. Make one sign, then lower your hands and keep them down. The answer appears about a second after the hands stop. Press `q` to quit.

On macOS the terminal needs camera permission (System Settings > Privacy & Security > Camera). Left-handed signers add `--hand left`.

**Licence of the models.** The models are under CC BY-NC-SA 4.0: non-commercial use only. Clips of the ASL Citizen dataset, which Microsoft licenses for non-commercial research, were used in training. The project gives no assurance that a use beyond non-commercial research fits that dataset's terms. The development [models of 2026-12-14](https://github.com/timotejkov/FinSL-Recognition-System/releases/tag/models-dev-2026-12-14), trained without ASL Citizen, stay available and are used the same way. The release has a model card that says what the models were trained on and how they were measured.

The same files work from your own program; see [Using it from your own program](#using-it-from-your-own-program).

## How it works

```mermaid
flowchart LR
    V[Camera or video] --> L[Landmarks<br>MediaPipe]
    L --> F[Features<br>99 points per frame]
    F --> T[Sign finder<br>where is a sign?]
    T --> C[Sign classifier<br>which sign is it?]
    C --> R[Sign label<br>and probability]
```

### 1. Landmarks

Each video frame goes through Google's [MediaPipe Holistic Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/holistic_landmarker), which finds the positions of points on the body, hands and face. Everything after this step works on those positions, never on the picture. This keeps the models small, makes them indifferent to clothing, background and lighting, and means no video has to leave the machine.

### 2. Features

From each frame the system keeps 99 points: 21 on each hand, 17 on the upper body (face, shoulders, elbows, wrists) and 40 around the lips. Only the horizontal and vertical positions are used, because MediaPipe's depth estimate is unreliable. The points are then made comparable between recordings:

- Frames are resampled to 25 per second.
- Positions are measured from the midpoint between the shoulders, in units of shoulder width, so the signer's distance from the camera and place in the picture do not matter.
- A point MediaPipe could not find is marked as missing, so that a hidden hand is not mistaken for a hand at some position.
- The classifier expects a right-handed signer. A sign made left-handed is mirrored, or the classifier is trained on every sign both ways so that handedness does not matter (`--both-views`).

The code is in [`src/finsl/model/features.py`](src/finsl/model/features.py).

### 3. Sign classifier

The classifier takes the features of one sign, up to 48 frames, and gives a probability for every sign in its vocabulary. For each frame it reads the position of every point, how far the point moved since the previous frame, and which body parts were found. The network has three blocks, each a convolution over time followed by a transformer encoder layer, at a width of 192. The frame outputs are averaged into one vector, and a linear layer turns that into the probabilities. The design follows the leading entries of Google's 2023 isolated sign language recognition competition, which solved the same task for American Sign Language on phones. See [Acknowledgements](#acknowledgements).

The code is in [`src/finsl/model/net.py`](src/finsl/model/net.py).

### 4. Finding the signs in a stream

A camera delivers an unbroken stream, so something has to decide where a sign starts and ends before the classifier can name it. The package has three ways, from the simplest to the one development is now aimed at:

- **Rest position.** A sign starts when the hands leave their resting place and ends when they return. This needs no training, but it only works when the signer rests the hands between signs.
- **Sliding window.** The classifier is trained with an extra "no sign" answer and is run several times a second over the last two seconds of the stream. A sign is reported where it stays the most likely answer for a few steps in a row.
- **Frame tagger.** A second, smaller network (a recurrent network that reads the stream forward) marks every frame as "a sign begins", "inside a sign" or "no sign". The marked stretches are cut out and handed to the classifier. The tagger knows no vocabulary; it is trained on the corpus recordings, in which annotators have marked where every sign starts and ends. With a small vocabulary most of what a person signs is outside it, and a classifier that can only answer with its own signs names those too. It can therefore be given an extra "other sign" answer, trained on corpus signs outside the vocabulary. The approach follows Moryossef et al. (2020, 2023); see [Acknowledgements](#acknowledgements).

The code is in [`src/finsl/model/segment.py`](src/finsl/model/segment.py), [`spot.py`](src/finsl/model/spot.py) and [`tagger.py`](src/finsl/model/tagger.py).

### 5. Training and testing

The models learn from the Corpus of Finnish Sign Language, in which annotators have marked every sign with its start, its end and its Signbank label. A model that is tested on people it was trained on looks far better than it is, so every score comes from signers the model has never seen: the signers are divided into five groups, and each group is tested by a model trained on the other four.

A caller acts on the first answer, so the main figure is how often the first answer is right. The model may also give no answer when its confidence is below a cut-off. The target is that at least 95% of the answers given are right and at least 90% of the signs get an answer.

The full method is in [docs/evaluation.md](docs/evaluation.md).

## Results so far

**The released models** (v0.2.0), with the settings of [Using it from your own program](#using-it-from-your-own-program), on 205 single-sign recordings from sources outside the training data (the archived Suvi dictionary, the Kipo corpus lexicon of Suomen Signbank and SignWiki Suomi), listening for 30 signs at a time. Brackets are 95% intervals:

| | v0.2.0 | v0.1.0 |
| --- | --- | --- |
| Listened signs that get an answer | 88.0% (80.8 to 94.0) | 87.8% |
| Answers that are right | 96.0% (91.4 to 99.0) | 95.5% |
| Other signs of the vocabulary that get an answer | 3.3% (1.8 to 5.1) | 3.5% |
| Signs the models were never trained on that get an answer | 11.9% (10.8 to 13.2) | 9.7% |
| Two-handed signs made with one hand, answered and right (simulated) | 69.7% | 57.6% |

On the first three rows the two releases do not differ measurably. v0.2.0 answers more two-handed signs made with one hand (12.1 points, 95% interval 3.8 to 20.4) and more signs it never learnt (2.2 points, 1.0 to 3.4). One-handed signing was simulated: the weaker hand's points were removed from 140 public recordings of two-handed signs and that arm was placed at rest. No one-handed signer was recorded.

One of the 205 recordings shows a signer who also signs dictionary videos used in training ([#190](https://github.com/timotejkov/FinSL-Recognition-System/issues/190)); without it none of the first three rows changes by more than 0.2 points. The settings were chosen on these same videos, so the figures are likely somewhat high; the per-source figures and the comparisons are in [docs/evaluation.md](docs/evaluation.md#the-released-models).

**Forms of a sign.** A label of the models covers every form that Suomen Signbank files under one entry, and a model learns a form only if its training material shows it ([#74](https://github.com/timotejkov/FinSL-Recognition-System/issues/74)). In a first check the released models answered 92.5% of the listened signs, with 99.4% of the answers right, on the 165 test recordings that show a form with a dictionary video in training. On the 34 recordings that show another form they answered 62.1%, with 66.7% of the answers right. The second group is small and the forms were judged by one person, so the size of the drop is uncertain; see [docs/evaluation.md](docs/evaluation.md#forms-of-a-sign).

These are figures on public videos, not the test of the accuracy target, which is made with fluent signers at a camera ([#119](https://github.com/timotejkov/FinSL-Recognition-System/issues/119)). The target is an answer for at least 90% of the signs with at least 95% of the answers right and at most 5% of other signs answered.

**Earlier figures.** Single signs from dictionary videos of signers the model was not trained on, with a confidence cut-off of 0.3:

| Vocabulary | Videos | First answer right, no cut-off | Signs answered | Answers right |
| --- | --- | --- | --- | --- |
| 30 signs | 69 | 0.93 | 0.87 | 0.97 |
| 50 signs | 108 | 0.92 | 0.88 | 0.97 |
| 100 signs | 216 | 0.85 | 0.91 | 0.90 |
| 209 signs | 420 | 0.81 | 0.87 | 0.87 |

The target (0.90 answered, 0.95 right) is close at 30 to 50 signs and not met beyond. The table predates the models of 2026-12-15.

On signs cut out of fluent signing in the corpus, the first answer is right 78% of the time with 30 signs and 52% with 209 signs. Accuracy with live users has so far been measured with one signer.

How these figures were measured, what they leave open and the live reading are in [docs/evaluation.md](docs/evaluation.md).

## Train your own model

These steps take you from the raw data to your own model running on your camera. Allow several hours for step 4.

### What you need

- Python and system libraries as in the [Quick start](#quick-start).
- About 100 GB of free disk space for the corpus videos.
- A graphics processor is not required. Training uses one if it is there (NVIDIA CUDA or Apple Silicon).

### Step 1: install the package

Do step 1 of the [Quick start](#quick-start).

### Step 2: get the data

Download these yourself; see [Data](#data) for where and under which terms.

1. **The corpus.** From the Language Bank of Finland, download the narratives of the Corpus of Finnish Sign Language, parts 1 and 2. You get annotation files (`.eaf`) and video files (`.mp4`). Put them in two folders, here `corpus/eaf` and `corpus/video`.
2. **The sign list.** Signbank has no download of all its signs, so you have to assemble a table yourself, as a CSV file with one row per sign. It needs a column `Signbank ID` (the number of the sign in Signbank) and a column `Gloss` (its label, such as `KOIRA`). Here it is called `signbank.csv`.

### Step 3: import the data

```bash
finsl import signbank --source signbank.csv --out data
finsl import cfinsl --eaf corpus/eaf --video corpus/video --out data
```

The first command reads the sign list. The second reads the annotation files, matches every marked sign to the sign list and to its video, and assigns each signer to a fold. The result is `data/manifest.jsonl`, a list of every token: which sign, which signer, which video, from when to when.

### Step 4: extract the landmarks

```bash
finsl landmarks extract --manifest data/manifest.jsonl --cache cache
```

This runs MediaPipe over every video and saves the landmarks in the folder `cache`. It is the slow step, and it is done only once: a video that is already in the cache is skipped, so the command can be stopped and started again.

### Step 5: check the data

```bash
finsl audit --manifest data/manifest.jsonl --cache cache --out data/reports/audit.json
```

The audit counts tokens and signers per sign and writes the ranked list of candidate signs that the next steps choose the vocabulary from.

### Step 6: train a model

```bash
finsl model store corpus --manifest data/manifest.jsonl --cache cache --out work/store-corpus
finsl model fit --store work/store-corpus --audit data/reports/audit.json \
  --vocabulary-size 30 --train-config configs/cv.yaml --out work/model
```

The first command turns the landmarks of every token into features and packs them into one folder, so that training does not have to read the cache again. The second trains a classifier for the 30 most frequent candidate signs and saves it as `work/model/model.pt`. Training settings are in [`configs/cv.yaml`](configs/cv.yaml).

**How the released models were trained.** The models of release v0.2.0 were trained with more data and options than the command above:

```bash
finsl model fit --store work/clean/store-corpus --audit data/reports/audit.json \
  --vocabulary-size 209 --train-config configs/release-v0.2.0.yaml --lr 0.001 --epochs 60 \
  --backbone work/pretrain/backbone.pt \
  --dictionary-store work/clean/store-dictionary --dictionary-repeat 10 \
  --background 3 --background-store work/store-background --other-signs-only \
  --aux-store work/store-aslcitizen --seed 0 --out work/model-seed0
```

`--backbone` starts from a network pretrained with `finsl model pretrain`. `--dictionary-store` adds dictionary videos of the vocabulary and `--dictionary-repeat` shows each of them ten times an epoch. `--background` trains a "no sign" class, here on whole signs outside the vocabulary and on the items of `--background-store`. `--aux-store` adds a second training task: a store of labelled single signs, built with `finsl model store dictionary` and typically of another sign language (ASL Citizen for the release). Its clips are trained on in the same batches through an output layer of their own, which is dropped when the model is saved, so the saved file is the same kind of model as without the option. The stores under `work/clean` are those of the next paragraph, and [`configs/release-v0.2.0.yaml`](configs/release-v0.2.0.yaml) sets `one_hand`, described under "Points a webcam loses" below. The release holds three such models, trained with seeds 0, 1 and 2.

The release's files were trained at commit `78a3143`, kept as tag [`training-code-v0.2.0`](https://github.com/timotejkov/FinSL-Recognition-System/tree/training-code-v0.2.0); the code of the release differs from it by one check of a setting the release does not use. On the machine that trained them, a second training with the same seed gave the same file byte for byte (checked for this recipe without `one_hand`); other hardware was not tested and may give different weights. The models of v0.1.0 were trained on the full stores and without `one_hand`; its model card says how far they can be rebuilt.

**Leaving out clips that do not show the sign.** Two kinds of clip carry a sign's name without being an example of it. A corpus token can be one part of a compound: the annotators mark compounds with `@y` on the signer's notes tier, and a part is often shortened or fused with its neighbour. A dictionary entry can hold a video that shows another sign. This script writes copies of the two stores without them:

```bash
scripts/clean-training-stores.py --corpus-store work/store-corpus \
  --dictionary-store work/store-dictionary --sessions data/cfinsl/sessions --out work/clean
```

Train on `work/clean/store-corpus` and `work/clean/store-dictionary` in place of the full stores. A corpus token is left out when a compound note covers at least half of it, unless its own sign is a compound with a dictionary entry of its own. The dictionary videos to leave out, and those compound entries, are listed in [`configs/training-material.json`](configs/training-material.json): eight videos that a signer of Finnish Sign Language marked as another sign when comparing the videos of each entry. On the corpus and dictionary data named under [Data](#data) this removes 1,078 of 17,062 tokens and 8 of 539 videos. `work/clean/report.json` gives the counts for your data. In a comparison of ten training runs each, leaving the compound parts out did not change accuracy on public test videos by more than about three points either way; they are left out because they are not examples of the sign, not because it raises a figure.

### Step 7: try it on the camera

```bash
finsl demo --model work/model/model.pt
```

A window opens with the camera picture and the landmarks drawn over it. Stand so that your head, shoulders and hands are in the picture. Start with your hands at rest, make one sign, and bring your hands back to rest. The recognised sign and its probability appear in the window, and a line at the bottom says what the demo is doing. Press `q` to quit.

- The model knows only its 30 signs. Any other sign comes out as the most similar one it knows.
- To run on a video file instead of the camera, add `--video FILE`.
- To test yourself against reference videos, or to record a test with other signers, see [docs/recording.md](docs/recording.md).

### Step 8: train a sign finder

With the model from step 6 alone, the demo needs your hands to return to rest after every sign. A frame tagger finds the signs instead (see [Finding the signs in a stream](#4-finding-the-signs-in-a-stream)). `finsl.Recognizer` needs one too. Train it and pass it to the demo:

```bash
finsl model store streams --manifest data/manifest.jsonl --cache cache --out work/store-streams
finsl model tagger --streams work/store-streams --out work/tagger
finsl demo --model work/model/model.pt --tagger work/tagger/tagger.pt
```

The first command stores whole recordings with the positions of their tokens, which is what the tagger learns from. Continuous signing is under development and makes more mistakes than signing one sign at a time. When you sign one sign at a time with a pause in between, add `--single-signs`: a sign is then never split, and it ends after 0.6 s without signing.

**Points a webcam loses.** Dictionary and corpus videos show both hands, the head and the space in front of the chest. A webcam often does not. Both trainings can therefore remove points as a webcam loses them: a hand missed for a few frames at a time (`hand_miss`, the largest share of frames), one hand missing throughout, as when a two-handed sign is made with one hand (`one_hand`, the share of examples), and a picture that ends above the waist or below the forehead (`edge_cut`, the share of examples). All three are off unless set: in the file given to `finsl model fit --train-config`, and as `--hand-miss`, `--one-hand` and `--edge-cut` of `finsl model tagger`. The code is in [`occlusion.py`](src/finsl/model/occlusion.py). The models of release v0.2.0 are trained with `one_hand` 0.3: on public recordings with one hand removed and its arm at rest they answered more two-handed signs correctly than the same models trained without it and did not differ on unchanged recordings, but they also answered more signs they had never learnt ([docs/evaluation.md](docs/evaluation.md#the-released-models)). The other two settings are not used by a release; what was measured for them is in [issue 184](https://github.com/timotejkov/FinSL-Recognition-System/issues/184).

The sign finder takes a frame for part of a sign when its probability of a sign is above 0.5. It is less sure of a sign when the hands leave the picture at the bottom, which the recordings it learnt from never show. Framing comes first: keep both hands in the picture, also at rest. For signs it still misses, lower the line with `--min-signing 0.3`. On 259 dictionary videos from sources outside the training data, the videos in which no sign was found fell from 19 to 2 with that value. It has a cost: on 101 minutes of footage without signing the finder cut 1,246 movements instead of 1,134, although the answers shown stayed at 29, and signs the model does not know were answered in 7.9% of videos instead of 7.5% (#164). The release's settings use 0.3, chosen on those videos; the default stays at 0.5 until the value has been measured on webcam recordings of new signers.

## Using it from your own program

The package gives your program a result for every sign a person makes, with a pause between signs. It finds the signs as `finsl demo --tagger T --single-signs` does, not by the rest position that the plain demo of step 7 uses. Every movement the sign finder takes for a sign gets a result, so a reach for a cup can come out as a sign, and a sign it misses gets none.

1. Have two files ready: a sign model (`model.pt` from step 6) and a sign finder (`tagger.pt` from step 8), which tells where a sign starts and ends.
2. Load them and read results:

   ```python
   from finsl import Recognizer

   rec = Recognizer.load(
       models=["work/model/model.pt"],   # several fits of one model are averaged
       tagger="work/tagger/tagger.pt",
       vocabulary=30,                    # answer among the model's first 30 signs
       min_confidence=0.3,               # below this the answer is "unknown"
   )
   for result in rec.stream(camera=0):   # or rec.recognize_video("clip.mp4")
       if result["status"] == "recognised":
           best = result["candidates"][0]
           print(best["sign"], best["p"])
   ```

3. With the models of the [release](https://github.com/timotejkov/FinSL-Recognition-System/releases/tag/v0.2.0), these are the settings it was measured with:

   ```python
   rec = Recognizer.load(
       models=["sign-model-209-seed0.pt", "sign-model-209-seed1.pt", "sign-model-209-seed2.pt"],
       tagger="sign-finder.pt",
       vocabulary=30,                    # or the signs your program asks for
       min_confidence=0.3,
       strict=True,                      # other signs are refused ...
       strict_lead=2,                    # ... when they are more than twice as likely
       min_signing=0.3,                  # finds signs the sign finder is less sure of
   )
   ```

Each result is a dictionary:

- `status` is `recognised` or `unknown`. A model trained with an "other sign" class can say `unknown` by itself; the model of step 6 can only do so through `min_confidence`.
- `candidates` holds up to five signs, best first. Each has the name of the sign (`sign`, such as `KATSOA`), the Signbank id (`sign_id`) and the `gloss` of the variant the model finds likeliest (`KATSOA(O_eteen)`), and a probability `p` for the sign in all its variants.
- `segment` gives the start and end of the sign in milliseconds.

The full description is in [`result.schema.json`](src/finsl/schemas/result.schema.json).

| You want to | Do this |
| --- | --- |
| Listen for a few signs only | `vocabulary=["signbank:1591", "signbank:1073"]`, or `rec.listen_for([...])` at any time; a sign is listened for in all its variants, so a candidate can carry the id of another variant than the one you named |
| Ignore other signs more firmly | `strict=True`: a movement the model takes for a sign outside your list is `unknown` |
| Still answer a sign whose look-alike is outside your list | `strict=True, strict_lead=2`: `unknown` only when the outside sign is more than twice as likely as your best one. Signs the model was never trained on are then answered more often (about 10% instead of 8%, [#167](https://github.com/timotejkov/FinSL-Recognition-System/issues/167)), and a candidate's `p` does not show how close the outside sign was ([#169](https://github.com/timotejkov/FinSL-Recognition-System/issues/169)) |
| Find signs the sign finder is less sure of | `min_signing=0.3` (default 0.5), as `--min-signing` above; for sign models only |
| Recognise a left-handed signer | `hand="left"` |
| Recognise fingerspelled letters | `Recognizer.load_letters("letters.pt", tagger="tagger.pt")`: results have `task` `letters`, and a candidate's `gloss` is the letter |
| Use landmarks you already have | `rec.feed(t_ms, points)` for each frame, then `rec.end()` |

Nothing leaves the computer: landmarks and recognition run locally.

## More guides

| Guide | What it covers |
| --- | --- |
| [docs/evaluation.md](docs/evaluation.md) | How models are trained and tested, all results so far, and how to measure a model of your own |
| [docs/recording.md](docs/recording.md) | Guided tests at the camera, saving sessions, recording a test set with signers, recording letter samples |
| [docs/letters.md](docs/letters.md) | Training and checking a model for fingerspelled letters |

## Other commands

Every command explains its options with `--help`, for example `finsl model fit --help`.

| Command | Purpose |
| --- | --- |
| `finsl model store dictionary` | Prepare dictionary videos for training or testing, as `store corpus` does for the corpus |
| `finsl model store gislr`, `finsl model pretrain` | Pretrain on the American Sign Language dataset |
| `finsl folds assign` | Divide the signers into folds again |
| `finsl benchmark --video FILE` | Measure how many frames per second landmark extraction reaches on this machine, and describe the machine |
| `finsl schema [NAME]` | Print the formal description of a file format the tool reads or writes |

Apart from the demo, every command prints its result as JSON and ends with exit code `0` (success), `1` (the command ran, but part of its work failed), `2` (wrong usage or unreadable input) or `3` (a required input is missing).

## Data

Nothing here is redistributed with the repository. Each source has its own terms, which you accept when you download it.

| Source | Used for | Where |
| --- | --- | --- |
| Corpus of Finnish Sign Language (CFinSL), narratives, parts 1 and 2 | Training and testing: recordings in which every sign is annotated | [Language Bank of Finland](https://www.kielipankki.fi/) |
| Suomen Signbank | The list of signs and their labels; dictionary videos | [signbank.csc.fi](https://signbank.csc.fi/) |
| Suvi, the dictionary of the Finnish Association of the Deaf (archived edition) | Further dictionary videos, so far used only for testing | [Arkisto-Suvi](https://aineisto.viittomakielinenkirjasto.fi/arkisto-suvi/) |
| Google Isolated Sign Language Recognition (ASL landmarks) | Optional pretraining | [Kaggle `asl-signs`](https://www.kaggle.com/competitions/asl-signs) |

- Signbank has no download of all its signs. `finsl import signbank` reads a CSV or JSON Lines file with one entry per sign; `finsl schema finsl.dictionary-entry/1` prints the full format, which can also name each sign's translations and dictionary videos.
- Licences of all sources and dependencies are listed in [`licence-inventory.yaml`](licence-inventory.yaml).

## Privacy

Video of signers is personal data, and so are the landmarks derived from it. This covers the corpus and dictionary videos, the landmark cache and feature stores built from them, and every session you save or record with `finsl demo` or `finsl letters`.

- Keep all of it out of the repository. The pre-commit checks refuse data files.
- The corpus terms include obligations for whoever processes the corpus. Read them before downloading.
- How the project itself processes personal data is set out in its [privacy notice](https://github.com/timotejkov/FinSL-Recognition-System/wiki/Privacy-Notice).

## Repository layout

```
src/finsl/data/        importers for CFinSL and dictionary exports, manifest, folds
src/finsl/landmarks/   MediaPipe backend and the landmark cache
src/finsl/model/       features, feature stores, classifier, sign finding, letter model, training and cross-validation
src/finsl/recognizer.py the interface for other programs (`finsl.Recognizer`)
src/finsl/stream.py    recognising signs in a camera or video stream
src/finsl/demo.py      live camera demo
src/finsl/ui.py        drawing for the camera windows
src/finsl/letters.py   recording of letter samples at the camera
src/finsl/benchmark.py speed benchmark of landmark extraction
src/finsl/schemas/     formal descriptions (JSON Schema) of the files the tool reads and writes
configs/               training settings
scripts/               the transfer experiment, preparing the training material
docs/                  guides on evaluation, recording and the letter model
tests/unit/            tests, on synthetic data
```

## Development

```bash
pip install -e ".[train,demo,dev]"
pre-commit install
pytest
ruff check src tests && ruff format --check src tests && mypy
```

`pre-commit install` sets up checks that run on every commit: formatting, lint, a guard against committing data files, and a check of the commit message.

- Every change goes through a pull request that links an issue.
- Commit messages follow the [Conventional Commits](https://www.conventionalcommits.org/) specification in full: a `type(scope): description` first line, then an optional body and footers.
- A pull request is merged as a single commit that takes the pull request's title as its first line, so the title follows the same specification. CI checks it.
- CI also runs lint, type check, the tests (Python 3.10, 3.11 and 3.12 on Linux, 3.12 on macOS and Windows) and a package build.

## Licence

- Code: [Apache License 2.0](LICENSE).
- Trained models: [CC BY-NC-SA 4.0](MODEL_LICENSE.md), the licence of the FinSL data they are trained on. Non-commercial use with attribution; adaptations under the same licence.

To cite the software, see [`CITATION.cff`](CITATION.cff).

## Acknowledgements

The project builds on the work of others:

- **Starting point.** [ASL-Recognition-System](https://github.com/Muhib-Mehdi/ASL-Recognition-System) by Muhib Mehdi (MIT), whose approach this project adapts to FinSL.
- **Landmarks.** Google's [MediaPipe Holistic Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/holistic_landmarker).
- **Classifier design.** The leading entries of the [Google Isolated Sign Language Recognition](https://www.kaggle.com/competitions/asl-signs) competition on Kaggle (2023).
- **Finding signs in a stream.** Moryossef et al., [Real-Time Sign Language Detection using Human Pose Estimation](https://arxiv.org/abs/2008.04637) (2020), for telling signing from not signing, and Moryossef et al., [Linguistically Motivated Sign Language Segmentation](https://arxiv.org/abs/2310.13960) (2023), for the begin and inside marks of the frame tagger.
- **FinSL data.** The Corpus of Finnish Sign Language and Suomen Signbank are the work of the University of Jyväskylä and the Finnish Association of the Deaf. Suvi is the dictionary of the Finnish Association of the Deaf.
- **Other data.** The PopSign ASL data of the Kaggle competition (Georgia Institute of Technology, Rochester Institute of Technology, Google) for pretraining, and ASL Citizen (Microsoft Research) in the development models of 2026-12-15.

Licences of the data and the dependencies are in [`licence-inventory.yaml`](licence-inventory.yaml).
