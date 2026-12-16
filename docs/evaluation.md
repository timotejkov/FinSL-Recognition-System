# Evaluation

How the models are trained and tested, the results so far, and how to measure a model of your own. The README has the short version.

## Method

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

### Single signs from dictionary videos

The test videos are dictionary videos the model was not trained on:

- the 105 checked Suvi videos, which are never used in training and show other signers;
- Signbank videos held out of the fit that is tested on them. Other videos of the same Signbank signers stay in training.

Each video is played whole through the frame tagger in its mode for signs made one at a time (`finsl demo --tagger T --single-signs`). The first cut is the answer. The classifier that names it has 209 signs and an "other sign" class, with one fit per held-out part, and its answers are restricted to the first N signs. With a confidence cut-off of 0.3:

| Vocabulary | Videos | First answer right, no cut-off | Signs answered | Answers right |
| --- | --- | --- | --- | --- |
| 30 signs | 69 | 0.93 | 0.87 | 0.97 |
| 50 signs | 108 | 0.92 | 0.88 | 0.97 |
| 100 signs | 216 | 0.85 | 0.91 | 0.90 |
| 209 signs | 420 | 0.81 | 0.87 | 0.87 |

The target (0.90 answered, 0.95 right) is close at 30 to 50 signs and not met beyond. With so few videos the share answered at 30 signs is uncertain by about 8 points either way. When an application listens for 20 of the signs and should ignore the rest, the answers for those 20 are right 98% of the time, but 6 to 8% of the other signs also get an answer; refusing signs outside the vocabulary is the open problem.

### Signs cut out of fluent signing

Corpus signs, cut by the annotators' marks, from signers the models were not trained on. The figures are averaged over the signs and over six cross-validation models. These models are trained on the corpus only and are not the model of the table above.

| | 30 signs | 209 signs |
| --- | --- | --- |
| First answer right | 0.78 | 0.52 |
| Right answer among the five best | 0.95 | 0.78 |

The corpus figures are recorded in [#14](https://github.com/timotejkov/FinSL-Recognition-System/issues/14) and the dictionary figures in [#61](https://github.com/timotejkov/FinSL-Recognition-System/issues/61). Finding the signs in continuous signing has no accepted figure yet ([#85](https://github.com/timotejkov/FinSL-Recognition-System/issues/85)), and accuracy with live users has so far been measured with one signer ([#119](https://github.com/timotejkov/FinSL-Recognition-System/issues/119)); both tables above predate the models of 2026-12-15.

### The released models

The [release v0.1.0](https://github.com/timotejkov/FinSL-Recognition-System/releases/tag/v0.1.0) holds the recipe 2 models of 2026-12-15 (the same files as that development pre-release) and is meant to be used with `vocabulary=30, min_confidence=0.3, strict=True, strict_lead=2, min_signing=0.3`. These settings were chosen on public videos only, each with its decision rule fixed before its result was read, and registered for the next test signers on [#119](https://github.com/timotejkov/FinSL-Recognition-System/issues/119). The fixed rules protect the choice, not the level: the figures below are measured on the same videos the settings were chosen on, so they are likely somewhat high. The registration gives the gain of the lower sign-finder line with an interval: with `strict_lead=2`, 8.1 points more of the listened signs answered and right (95% interval 3.3 to 13.9).

| Settings, first 30 signs and 20 random sets of 30 | Listened signs answered | Answers right | Other vocabulary signs answered |
| --- | --- | --- | --- |
| Firmer refusal (`strict=True`) | 77.6% | 96.3% | 2.0% |
| ... with `strict_lead=2` | 80.8% | 96.2% | 2.5% |
| ... and `min_signing=0.3` (the release) | 89.1% | 96.4% | 3.0% |

The videos are 259 single signs from sources outside the training data: 122 from the Kipo corpus lexicon of Suomen Signbank, 105 from the archived Suvi dictionary and 32 from SignWiki Suomi. The test videos share no file and no dictionary entry with the training videos. The sources do not record who signs each video, so that the signers are not among the training signers rests on the sources being separate recordings, not on a check of each person. Signs the models were never trained on get one of the 30 signs as an answer in 10.5% of 1,112 Suvi videos, 7.9% of 979 SignWiki videos and 11.0% of 698 dictionary videos held apart. On 101 minutes of people talking and gesturing without signing, 33 movements got an answer. The reasons for the choices are in [#164](https://github.com/timotejkov/FinSL-Recognition-System/issues/164) and [#167](https://github.com/timotejkov/FinSL-Recognition-System/issues/167).

### One live signer

One fluent signer outside the training data made the signs at a camera, in two recordings with three rounds in all. These recordings are now used to find out why signs fail, so they no longer count for the accuracy target. With the release's settings 81 of the 99 prompts for the 30 signs got an answer, 78 of them right, and 1 of the 51 prompts for other signs. The recogniser listened only for the model's first 30 signs, with a confidence cut-off of 0.3. "Strict" means `strict=True` in `finsl.Recognizer`: a movement the model takes for a sign outside the 30 gets no answer.

Earlier readings of the same recordings, under the rules of their time:

| Models | Prompts for the 30 signs answered | Answers right | Prompts for other signs wrongly answered |
| --- | --- | --- | --- |
| 2026-12-15, strict | 74 of 99 | 71 of 74 | 1 of 51 |
| 2026-12-15, not strict | 85 of 99 | 81 of 85 | 8 of 51 |
| 2026-12-14, not strict | 78 of 99 | 76 of 78 | 7 of 51 |

The target is an answer for 90% of the signs, so expect signs without an answer, and some wrong answers. One signer is not a reliable figure. The recordings and the scoring rule are recorded in [#119](https://github.com/timotejkov/FinSL-Recognition-System/issues/119).

The models recognise 192 signs (209 classes, because several forms of one word count as one sign). The demo command in the README's quick start listens for all of them and is not strict. There is no figure for the models in that setting; the figures above need `finsl.Recognizer` with `vocabulary=30` and the settings given.

## Measuring a model of your own

To find out how good a model with these settings is, run the cross-validation described under [Method](#method). It trains five models per seed, so it takes five times as long as step 6 of the [README](../README.md#train-your-own-model).

```bash
finsl model cv --store work/store-corpus --audit data/reports/audit.json \
  --vocabulary-size 30 --train-config configs/cv.yaml --seed 0 --out work/cv
finsl model summarise --store work/store-corpus --audit data/reports/audit.json \
  --vocabulary-size 30 --train-config configs/cv.yaml --seed 0 --out work/cv
```

The scores are written to `work/cv/cv-results.json`.

