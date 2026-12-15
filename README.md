# FinSL Recognition System

Software that recognises signs of Finnish Sign Language (FinSL, *suomalainen viittomakieli*) from an ordinary camera. It watches a signer, follows the hands, arms and face, and names each sign it knows with its label in [Suomen Signbank](https://signbank.csc.fi/), the reference dictionary of FinSL.

It recognises signs one at a time from a fixed vocabulary. It does not translate sentences.

The repository holds the recognition core: the tools that prepare the data, the code that trains and tests the models, and a demo that runs a trained model on a camera. Everything is one Python package with one command-line tool, `finsl`. Neither data nor trained models are included; the data comes from the sources listed under [Data](#data).

## Status

Under development. The code is public, and the models the project is currently testing are published as a [development pre-release](https://github.com/timotejkov/FinSL-Recognition-System/releases/tag/models-dev-2026-12-15). They do not meet the accuracy target yet and will be replaced; see [Trying it without training](#trying-it-without-training). To train your own, use the sources listed under [Data](#data).

| Part | State |
| --- | --- |
| Data import, landmark extraction, data audit | Working |
| Sign classifier: training and testing on signers it has never seen | Working; close to the accuracy target at 30 to 50 signs, see [Results so far](#results-so-far) |
| Camera demo | Working, not yet formally tested with signers |
| Interface for other programs (`finsl.Recognizer`) | Working for single signs |
| Finding where signs start and end in continuous signing | Built, accuracy not yet good enough |
| Larger vocabulary, test set recorded with fluent signers | In progress |
| Speed benchmark on minimum-class hardware | Open ([#11](https://github.com/timotejkov/FinSL-Recognition-System/issues/11)) |
| Fingerspelled letters | Recording of samples and training built; no samples recorded yet, so no model and no accuracy figure |
| Model files in an exchange format | Not started |
| Sentence-level recognition | Not planned for the first version |

Requirements and milestones are in the [PRD](https://github.com/timotejkov/FinSL-Recognition-System/wiki/PRD) in the project wiki. Open work is in the [issue tracker](https://github.com/timotejkov/FinSL-Recognition-System/issues).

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

The classifier takes the features of one sign, up to 48 frames, and gives a probability for every sign in its vocabulary. For each frame it reads the position of every point, how far the point moved since the previous frame, and which body parts were found. The network has three blocks, each a convolution over time followed by a transformer encoder layer, at a width of 192. The frame outputs are averaged into one vector, and a linear layer turns that into the probabilities. The design follows the leading entries of Google's 2023 isolated sign language recognition competition, which solved the same task for American Sign Language on phones.

The code is in [`src/finsl/model/net.py`](src/finsl/model/net.py).

### 4. Finding the signs in a stream

A camera delivers an unbroken stream, so something has to decide where a sign starts and ends before the classifier can name it. The package has three ways, from the simplest to the one development is now aimed at:

- **Rest position.** A sign is taken to be one movement of the hands away from where they rest and back. This needs no training but only works when the signer pauses with the hands at rest between signs.
- **Sliding window.** The classifier is trained with an extra "no sign" answer and is run several times a second over the last two seconds of the stream. A sign is reported where it stays the most likely answer for a few steps in a row.
- **Frame tagger.** A second, smaller network (a recurrent network that reads the stream forward) marks every frame as "a sign begins", "inside a sign" or "no sign". The marked stretches are cut out and handed to the classifier. The tagger knows no vocabulary; it is trained on the corpus recordings, in which annotators have marked where every sign starts and ends. With a small vocabulary most of what a person signs is outside it, and a classifier that can only answer with its own signs names those too. It can therefore be given an extra "other sign" answer, trained on corpus signs outside the vocabulary. The approach is after Moryossef et al., [Real-Time Sign Language Detection using Human Pose Estimation](https://arxiv.org/abs/2008.04637) (2020), for telling signing from not signing, and [Linguistically Motivated Sign Language Segmentation](https://arxiv.org/abs/2310.13960) (2023), for the begin and inside marks.

The code is in [`src/finsl/model/segment.py`](src/finsl/model/segment.py), [`spot.py`](src/finsl/model/spot.py) and [`tagger.py`](src/finsl/model/tagger.py).

## Training and evaluation

**Training data.** The models learn from the Corpus of Finnish Sign Language: recordings of signers telling stories to each other, in which annotators have marked every sign with its start, its end and its Signbank label. One such marked occurrence is called a *token*. Dictionary videos, which show one sign made on its own, can be added. A sign becomes a candidate for the vocabulary when the corpus has at least 20 tokens of it from at least 5 signers. Candidates are ranked by token count, and a vocabulary of size N is the first N. Signbank lists some signs in several variants, such as `KATSOA(O_eteen)` (look forward) and `KATSOA(O_taakse)` (look back). The model has a class for each variant, and the variants count as one sign: an answer is the sign with the variant the model finds likeliest, and the first N signs come with all their variants.

**Testing on unseen signers.** A model that is tested on people it was trained on looks far better than it is. The signers (33 in the two corpus parts used here) are therefore divided into five groups, called folds. Five models are trained, each on four folds, and each is tested on the fold it never saw. Signers who were recorded together are always in the same fold, because they retell the same stories to each other. The whole procedure is repeated with three random seeds.

**No choices made on test data.** Decisions such as when to stop training or which learning rate to use are made on a few signers set aside from the training folds. The test fold is used once, for the final score.

**Metric.** A caller acts on the first answer, so the main figure is how often the first answer is the sign that was made. The model may also give no answer when its confidence is below a cut-off fixed before the test. The target is that at least 95% of the answers given are right and that at least 90% of the signs get an answer. Accuracy among the five best guesses (top-5) is reported beside it; it describes a caller that offers the user a list. On corpus tokens the figures are averaged over the signs rather than over the tokens, which stops a few very frequent signs from dominating the score.

**Variations during training.** Each training example is changed slightly every time it is shown: start and end shifted, played faster or slower, scaled, stretched, rotated and moved a little, with some frames and occasionally a hand removed. This makes the model tolerant of different cameras and signing styles.

**A second test on dictionary videos.** Corpus tokens are cut from fluent signing, while a user in front of a camera makes one sign at a time. Models are therefore also tested on dictionary videos of other signers that were kept out of training.

**Pretraining.** The classifier can first be trained on the much larger American Sign Language dataset of the Google competition and then continued on FinSL. So far this has made no measurable difference.

**Repeatability.** Every run records its settings, the fingerprints of its input data, the code version and the random seed, and a saved run is reused only when all of them match.

**The model you use.** Cross-validation produces scores, not a model to use. `finsl model fit` trains one model on all five folds with the same settings, and the cross-validation score is the estimate of how good that model is.

## Results so far

Single signs from dictionary videos that the model was not trained on: the 105 checked Suvi videos, which are never used in training and show other signers, and Signbank videos held out of the fit that is tested on them (other videos of the same Signbank signers stay in training). Each video is played whole through the frame tagger in its mode for signs made one at a time (`finsl demo --tagger T --single-signs`), the first cut is the answer, and a single classifier fit per held-out part, with 209 signs and an "other sign" class names it, with its answers restricted to the first N signs. With a confidence cut-off of 0.3:

| Vocabulary | Videos | First answer right, no cut-off | Signs answered | Answers right |
| --- | --- | --- | --- | --- |
| 30 signs | 69 | 0.93 | 0.87 | 0.97 |
| 50 signs | 108 | 0.92 | 0.88 | 0.97 |
| 100 signs | 216 | 0.85 | 0.91 | 0.90 |
| 209 signs | 420 | 0.81 | 0.87 | 0.87 |

The target (0.90 answered, 0.95 right) is close at 30 to 50 signs and not met beyond. With so few videos the share answered at 30 signs is uncertain by about 8 points either way. When an application listens for 20 of the signs and should ignore the rest, the answers for those 20 are right 98% of the time, but 6 to 8% of the other signs also get an answer; refusing signs outside the vocabulary is the open problem.

Signs cut out of fluent signing in the corpus by the annotators' marks, on signers the models were not trained on (averaged over the signs, six cross-validation models averaged; these models are trained on the corpus only and are not the model of the table above):

| | 30 signs | 209 signs |
| --- | --- | --- |
| First answer right | 0.78 | 0.52 |
| Right answer among the five best | 0.95 | 0.78 |

The corpus figures are recorded in [#14](https://github.com/timotejkov/FinSL-Recognition-System/issues/14) and the dictionary figures in [#61](https://github.com/timotejkov/FinSL-Recognition-System/issues/61). Finding the signs in continuous signing has no accepted figure yet ([#85](https://github.com/timotejkov/FinSL-Recognition-System/issues/85)), and accuracy with live users has so far been measured with one signer ([#119](https://github.com/timotejkov/FinSL-Recognition-System/issues/119)); both tables above predate the models of 2026-12-15.

## Getting started

These steps take you from nothing to a model running on your camera. Steps 3 to 6 need the data; allow several hours for step 4.

### Trying it without training

The development models recognise 192 signs made one at a time (209 classes, because several forms of one word count as one sign). They are not a release. A reading from one fluent signer outside the training data, in two recordings with three rounds in all: listening only for the model's first 30 signs with the firmer refusal of other signs and the confidence cut-off of 0.3 (`vocabulary=30, strict=True, min_confidence=0.3` in `finsl.Recognizer`), 74 of the 99 prompts for those signs got an answer and 71 of the 74 answers were correct, while 1 of the 51 prompts for other signs was wrongly given an answer. The earlier models of 2026-12-14, scored on the same recordings without the firmer refusal, answered more of the signs and many more of the other signs: 78 of 99 with 76 correct, and 7 of the 51 other prompts. The new models without the firmer refusal: 85 of 99 with 81 correct, and 8 of 51. The target is an answer for 90% of the signs, so expect signs without an answer, and some wrong answers. One signer is not a reliable figure; the recordings and the scoring rule are recorded in [#119](https://github.com/timotejkov/FinSL-Recognition-System/issues/119).

The demo command below listens for all the signs and has no firmer refusal, and there is no live figure for these models in that setting; the figures above need `finsl.Recognizer` with the arguments named.

1. Do step 1 below: it installs the package and fetches the landmark model.
2. Download the four `.pt` files from the [development pre-release](https://github.com/timotejkov/FinSL-Recognition-System/releases/tag/models-dev-2026-12-15) into one folder. Its model card says what they were trained on and how they were measured. They are under CC BY-NC-SA 4.0: non-commercial use only. Clips of the ASL Citizen dataset, which Microsoft licenses for non-commercial research, were used in training; the project gives no assurance that a use beyond non-commercial research fits that dataset's terms. The [models of 2026-12-14](https://github.com/timotejkov/FinSL-Recognition-System/releases/tag/models-dev-2026-12-14), trained without ASL Citizen, stay available and are used the same way.
3. Start the demo from that folder:

   ```bash
   finsl demo --model sign-model-209-seed0.pt sign-model-209-seed1.pt sign-model-209-seed2.pt --tagger sign-finder.pt --single-signs --min-confidence 0.3
   ```

4. Sit so that your head, your shoulders and both hands are in the picture, also when your hands rest. Make one sign, lower your hands and keep them down: the answer comes about a second after the hands stop.

The same files work with `finsl.Recognizer` (see [Using it from your own program](#using-it-from-your-own-program)).

### What you need

- Python 3.10, 3.11 or 3.12.
- Linux, macOS or Windows. On Linux, also install the system libraries `libgl1`, `libegl1` and `libgles2`.
- About 100 GB of free disk space for the corpus videos.
- A graphics processor is not required. Training uses one if it is there (NVIDIA CUDA or Apple Silicon).

### Step 1: install the package

```bash
git clone https://github.com/timotejkov/FinSL-Recognition-System.git
cd FinSL-Recognition-System
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -e ".[train,demo]"
finsl landmarks fetch-model
```

The last command downloads the MediaPipe model file and checks that it is the expected file. `finsl --version` should now print a version number.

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

### Step 7: try it on the camera

```bash
finsl demo --model work/model/model.pt
```

A window opens with the camera picture and the landmarks drawn over it. Stand so that your head, shoulders and hands are in the picture. Start with your hands at rest, make one sign, and bring your hands back to rest. The recognised sign and its probability appear in the window, and a line at the bottom says what the demo is doing. Press `q` to quit.

- The model knows only its 30 signs. Any other sign comes out as the most similar one it knows.
- Left-handed signers add `--hand left`.
- On macOS the terminal needs camera permission (System Settings > Privacy & Security > Camera).
- To run on a video file instead of the camera, add `--video FILE`.
- For a guided test, add `--guide KOIRA,VESI,MIES --videos DIR` (`DIR` holds the Signbank videos): the window shows which sign to make, with its reference video, and scores the answers. An answer is what the demo recognised until your hands pause (with `--tagger T --single-signs`, every sign that is cut, sure or not); `n` marks a sign that was not recognised, `u` takes the last answer back. `KOIRA@vid3706` names the reference video where an entry holds several forms.
- With `--log DIR`, the session is saved in `DIR` (personal data: keep it out of the repository).
- To record a test of single signs, add `--tagger T --single-signs --guide ... --videos DIR --record SETS --signer S01`. The signer agrees on the screen first. At a camera a framing check follows: the signer rests their hands, and the recording can be started with space only after head, shoulders and both resting hands have been in the picture for two seconds, because hands that leave the picture cannot be read. What the check measured is kept in `session.json`; `o` starts the recording without it, and the session then says so. The signer is then shown the signs in an order of their own, and never what the demo took a sign for, so that nobody adapts to the model. `SETS/S01-001` holds the landmarks of the session, the prompts and every cut with its five best signs, and no picture or video. The first cut after a prompt is the answer. `n` marks a sign that was made and not cut, `k` a sign the signer does not know (left out of the score), `u` shows the last sign again (both tries are kept). `--guide-file FILE` takes the programme from a tab-separated file with the columns `sign_id`, `gloss` and `video` instead of `--guide`. `finsl demo --model M --tagger T --single-signs --rescore SETS/S01-001 SETS/S02-001` scores recordings again with other models, without the signers. With `--vocabulary 30 --min-confidence 0.3` it also counts, for a caller that listens for the model's first 30 signs and takes an answer from a confidence of 0.3, how many of the signs were answered and how many answers were right, per recording and together, and for each time through the signs. Without `--rounds`, a recording goes through the signs three times, each time in another order. The recording is personal data: keep it out of the repository.
- To record samples of the letters of the manual alphabet, run `finsl letters --out LETTERS --signer L01` (`--hand left` for a person who makes them with the left hand). No labelled FinSL letter data exists, so a letter recogniser is trained on such samples. No model runs, and `LETTERS/L01-001` holds the landmarks of the session with the prompts and keys, and no picture or video. It is personal data: keep it out of the repository.
  1. The person reads on the screen what is stored and agrees with space. The text is not that of a test recording: these samples are training data.
  2. The 29 letters appear one at a time, three times through, each time in another order.
  3. The person makes the letter and space is pressed when it is made. A second person at the keyboard makes this easier.
  4. The person lowers the hand into the lap or lets it hang, and only then does the next letter appear, so that no sample begins with the letter before still held. A hand that is not seen to go down gets the next letter after four seconds, and the recording says so for that sample.
  5. `u` brings the letter before back to be made again, `k` passes a letter the person cannot make.

### Using it from your own program

The package gives your program a result for every sign a person makes, with a pause between signs. It finds the signs as `finsl demo --tagger T --single-signs` does, not by the rest position that the plain demo of step 7 uses. Every movement the sign finder takes for a sign gets a result, so a reach for a cup can come out as a sign, and a sign it misses gets none.

1. Have two files ready: a sign model (`model.pt` from step 6) and a sign finder (`tagger.pt`, see [Signing without pauses](#signing-without-pauses)), which tells where a sign starts and ends.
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

Each result is a dictionary: `status` is `recognised` or `unknown` (a model trained with an "other sign" class can say `unknown` by itself; the model of step 6 can only by `min_confidence`), `candidates` holds up to five signs, best first, each with its name (`sign`, such as `KATSOA`), the Signbank id (`sign_id`) and `gloss` of the variant the model finds likeliest (`KATSOA(O_eteen)`), and a probability `p` for the sign in all its variants, and `segment` gives the start and end of the sign in milliseconds. The full description is in [`result.schema.json`](src/finsl/schemas/result.schema.json).

| You want to | Do this |
| --- | --- |
| Listen for a few signs only | `vocabulary=["signbank:1591", "signbank:1073"]`, or `rec.listen_for([...])` at any time; a sign is listened for in all its variants, so a candidate can carry the id of another variant than the one you named |
| Ignore other signs more firmly | `strict=True`: a movement the model takes for a sign outside your list is `unknown` |
| Recognise a left-handed signer | `hand="left"` |
| Recognise fingerspelled letters | `Recognizer.load_letters("letters.pt", tagger="tagger.pt")`: results have `task` `letters`, and a candidate's `gloss` is the letter |
| Use landmarks you already have | `rec.feed(t_ms, points)` for each frame, then `rec.end()` |

Nothing leaves the computer: landmarks and recognition run locally.

### Measuring accuracy

To find out how good a model with these settings is, run the cross-validation described under [Training and evaluation](#training-and-evaluation). It trains five models per seed, so it takes five times as long as step 6.

```bash
finsl model cv --store work/store-corpus --audit data/reports/audit.json \
  --vocabulary-size 30 --train-config configs/cv.yaml --seed 0 --out work/cv
finsl model summarise --store work/store-corpus --audit data/reports/audit.json \
  --vocabulary-size 30 --train-config configs/cv.yaml --seed 0 --out work/cv
```

The scores are written to `work/cv/cv-results.json`.

### Fingerspelled letters

The corpus holds too few fingerspelled letters to learn them from (a few hundred, and some letters never), so the letter model is trained on samples that people record for it. It looks at the signing hand only: the 21 points of the hand around the wrist, and where the wrist is, because Å, Ä and Ö are A and O with a movement.

1. Record samples from several people with `finsl letters` (see step 7). Five or more people, and none of those who will later test the model.
2. Put the sessions into a store. Each sample is cut by the sign finder, as a letter is cut when the system is used:

   ```sh
   finsl model store letters --sessions LETTERS/L01-001 LETTERS/L02-001 --tagger work/tagger/tagger.pt --out work/store-letters
   ```

   The output says how many samples were kept, how many had no cut or no readable hand, and for how many the hand had not been lowered after the letter before.
3. Check how well the letters of a new person are named. Each person is left out in turn and named by a model trained on the others:

   ```sh
   finsl model letters check --store work/store-letters --out work/letters-check.json
   ```

   The report gives how many first guesses are right, with an interval, per person and per letter, for three training runs. It gives the same for a simpler model that looks at single frames, to compare against. With a handful of people the figure for new people is less certain than the interval says: look at how far the people differ. Only the x and y position of each point is known, so letters that differ in how far the hand is turned towards the camera are the hardest.
4. Train the model on all samples. It is saved as `work/letters/letters.pt`:

   ```sh
   finsl model letters fit --store work/store-letters --out work/letters
   ```

From your own program, `Recognizer.load_letters("work/letters/letters.pt", tagger="work/tagger/tagger.pt")` gives a recogniser that names letters made one at a time (see [Using it from your own program](#using-it-from-your-own-program)). The demo does not show letters yet. The code is in [`src/finsl/letters.py`](src/finsl/letters.py) (recording) and [`src/finsl/model/letters.py`](src/finsl/model/letters.py) (store, model, check).

### Signing without pauses

With the model from step 6, the demo needs your hands to return to rest after every sign. To let a frame tagger find the signs instead (see [Finding the signs in a stream](#4-finding-the-signs-in-a-stream)), train one and pass it to the demo:

```bash
finsl model store streams --manifest data/manifest.jsonl --cache cache --out work/store-streams
finsl model tagger --streams work/store-streams --out work/tagger
finsl demo --model work/model/model.pt --tagger work/tagger/tagger.pt
```

The first command stores whole recordings with the positions of their tokens, which is what the tagger learns from. This path is under development and makes more mistakes than signing one sign at a time. When you do sign one sign at a time with a pause in between, add `--single-signs`: a sign is then never split and ends after 0.6 s without signing.

### Training many models at once on rented GPUs

A comparison of training variants needs many trainings (five folds, several seeds), and one computer runs two or three at a time. [`scripts/modal_train.py`](scripts/modal_train.py) runs them side by side on GPUs rented by the second from [Modal](https://modal.com), each training on its own GPU and up to ten at once.

```bash
pip install modal && modal setup                          # once; opens the browser to sign in
modal volume put finsl-data work/store-corpus stores/store-corpus
modal volume put finsl-data data/reports/audit.json stores/audit.json
modal run --detach scripts/modal_train.py --jobs jobs.tsv
modal volume get finsl-data runs/seed0 work/seed0
```

`jobs.tsv` has one training per line, a name and the command separated by a tab. Paths in the command are those on the Modal volume, and the name is the result folder:

```
seed0	finsl model fit --store stores/store-corpus --audit stores/audit.json --vocabulary-size 30 --seed 0 --out runs/seed0
seed1	finsl model fit --store stores/store-corpus --audit stores/audit.json --vocabulary-size 30 --seed 1 --out runs/seed1
```

Run it from the root of the checkout: the script sends the package as it is on disk (`src/` and `pyproject.toml`), uncommitted changes included, and saves the commit and the diff with every result. A training of the 209-sign model takes about ten minutes there. The volume is storage at a third party: the feature stores hold landmarks of identifiable people, so check the terms of your data before uploading, and never upload data whose licence forbids passing it on.

### Other commands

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

- CFinSL video shows identifiable people and is personal data, as are the landmarks derived from it. The corpus terms include obligations for whoever processes it; read them before downloading.
- Signbank has no download of all its signs. `finsl import signbank` reads a CSV or JSON Lines file with one entry per sign; `finsl schema finsl.dictionary-entry/1` prints the full format, which can also name each sign's translations and dictionary videos.
- Licences of all sources and dependencies are listed in [`licence-inventory.yaml`](licence-inventory.yaml).

## Repository layout

```
src/finsl/data/        importers for CFinSL and dictionary exports, manifest, folds
src/finsl/landmarks/   MediaPipe backend and the landmark cache
src/finsl/model/       features, feature stores, classifier, sign finding, letter model, training and cross-validation
src/finsl/recognizer.py the interface for other programs (`finsl.Recognizer`)
src/finsl/demo.py      live camera demo
src/finsl/letters.py   recording of letter samples at the camera
src/finsl/benchmark.py speed benchmark of landmark extraction
src/finsl/schemas/     formal descriptions (JSON Schema) of the files the tool reads and writes
configs/               training settings
scripts/               the transfer experiment and training on rented GPUs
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

The approach builds on ideas from [ASL-Recognition-System](https://github.com/Muhib-Mehdi/ASL-Recognition-System) (MIT). The FinSL resources are the work of the University of Jyväskylä and the Finnish Association of the Deaf.
