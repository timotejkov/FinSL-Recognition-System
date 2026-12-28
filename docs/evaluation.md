# Evaluation

How the models are trained and tested, the results so far, and how to measure a model of your own. The README has the short version.

## Method

**Training data.** The models learn from the Corpus of Finnish Sign Language: recordings of signers telling stories to each other, in which annotators have marked every sign with its start, its end and its Signbank label. One such marked occurrence is called a *token*. Dictionary videos, which show one sign made on its own, can be added. A sign becomes a candidate for the vocabulary when the corpus has at least 20 tokens of it from at least 5 signers. Candidates are ranked by token count, and a vocabulary of size N is the first N. Signbank lists some signs in several variants, such as `KATSOA(O_eteen)` (look forward) and `KATSOA(O_taakse)` (look back). The model has a class for each variant, and the variants count as one sign: an answer is the sign with the variant the model finds likeliest, and the first N signs come with all their variants.

**Testing on unseen signers.** A model that is tested on people it was trained on looks far better than it is. The signers (33 in the two corpus parts used here) are therefore divided into five groups, called folds. Five models are trained, each on four folds, and each is tested on the fold it never saw. Signers who were recorded together are always in the same fold, because they retell the same stories to each other. The whole procedure is repeated with three random seeds.

**No choices made on test data.** Decisions such as when to stop training or which learning rate to use are made on a few signers set aside from the training folds. The test fold is used once, for the final score.

**Metric.** A caller acts on the first answer, so the main figure is how often the first answer is the sign that was made. The model may also give no answer when its confidence is below a cut-off fixed before the test. The target is that at least 95% of the answers given are right and that at least 90% of the signs get an answer. Accuracy among the five best guesses (top-5) is reported beside it; it describes a caller that offers the user a list. On corpus tokens the figures are averaged over the signs rather than over the tokens, which stops a few very frequent signs from dominating the score.

**Variations during training.** Each training example is changed slightly every time it is shown: start and end shifted, played faster or slower, scaled, stretched, rotated and moved a little, with some frames and occasionally a hand removed. This makes the model tolerant of different cameras and signing styles.

**A second test on dictionary videos.** Corpus tokens are cut from fluent signing, while a user in front of a camera makes one sign at a time. Models are therefore also tested on dictionary videos that were kept out of training.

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

#### Release v0.2.0

The [release v0.2.0](https://github.com/timotejkov/FinSL-Recognition-System/releases/tag/v0.2.0) holds three sign classifiers trained with the recipe of v0.1.0 on the training material with compound parts and mislabelled dictionary videos left out ([#182](https://github.com/timotejkov/FinSL-Recognition-System/issues/182)) and with `one_hand: 0.3`: in 30% of the training views the weaker hand is missing, in half of them with its arm at rest ([#184](https://github.com/timotejkov/FinSL-Recognition-System/issues/184)). The sign finder is the file of v0.1.0, and the settings are those of v0.1.0: `vocabulary=30, min_confidence=0.3, strict=True, strict_lead=2, min_signing=0.3`. They were chosen on the public videos below, so the figures are likely somewhat high.

On the 205 recordings described under v0.1.0 below, listening for the first 30 signs and for 20 random sets of 30, with 95% intervals from resampling the signs with all their recordings:

| Source | Recordings | Listened signs answered | Answers right | Answered and right | Other vocabulary signs answered |
| --- | --- | --- | --- | --- | --- |
| All | 205 | 88.0% (80.8 to 94.0) | 96.0% (91.4 to 99.0) | 84.5% (75.7 to 92.0) | 3.3% (1.8 to 5.1) |
| Suvi | 105 | 89.6% (82.7 to 95.3) | 99.7% (99.0 to 100) | 89.3% (82.2 to 95.2) | 2.0% (0.8 to 3.4) |
| Kipo | 68 | 85.6% (75.4 to 94.9) | 88.6% (73.4 to 97.7) | 75.8% (56.3 to 91.7) | 5.4% (1.7 to 9.7) |
| SignWiki Suomi | 32 | 87.4% (67.1 to 100) | 97.9% (93.5 to 100) | 85.6% (65.7 to 100) | 3.4% (0.5 to 6.8) |

One of the 32 SignWiki recordings shows a signer of dictionary videos used in training ([#190](https://github.com/timotejkov/FinSL-Recognition-System/issues/190)). The figures above include it; the correction of 2026-12-29 under v0.1.0 below gives them without it.

Signs the models were never trained on get one of the 30 signs as an answer in 12.7% (10.7 to 14.7) of 1,112 Suvi videos, 8.9% (7.2 to 10.7) of 979 SignWiki videos and 15.0% (12.5 to 17.8) of 698 dictionary videos held apart; 11.9% (10.8 to 13.2) of the 2,789 together. On 101 minutes of people talking and gesturing without signing, 32 movements got an answer.

**Against v0.1.0**, with the same sign finder and settings, as paired differences with 95% intervals:

| Measure | v0.2.0 | v0.1.0 | Difference | Sample |
| --- | --- | --- | --- | --- |
| Listened signs answered and right | 84.5% | 83.9% | +0.6 (-6.4 to 6.6) | 205 recordings |
| Answers right | 96.0% | 95.5% | +0.5 (-0.6 to 1.6) | 205 recordings |
| Listened signs answered | 88.0% | 87.8% | +0.1 (-6.8 to 6.1) | 205 recordings |
| Other vocabulary signs answered | 3.3% | 3.5% | -0.1 (-1.2 to 1.0) | 205 recordings |
| Two-handed signs with one hand removed and its arm at rest, answered and right | 69.7% | 57.6% | +12.1 (3.8 to 20.4) | 140 recordings |
| Never-learnt signs answered | 11.9% | 9.7% | +2.2 (1.0 to 3.4) | 2,789 videos |
| Answers on footage without signing | 32 | 33 | -1 (-10 to 8) | 101 minutes in 1,476 stretches |

The 205 recordings cannot show a difference smaller than about six points on the first row. The two differences whose intervals exclude zero are the gain on one-handed signing and the cost on never-learnt signs.

**What `one_hand` does**, measured against the same recipe, code and seeds without it. That control is not a second run that happens to be close: trained again, it gave files identical byte for byte to models trained a day earlier, so the differences below come from the setting alone.

| Measure | With `one_hand` 0.3 | Without | Difference | Sample |
| --- | --- | --- | --- | --- |
| Two-handed signs with one hand removed and its arm at rest, answered and right | 69.7% | 56.9% | +12.8 (3.5 to 22.0) | 140 recordings |
| Listened signs answered and right, unchanged recordings | 84.5% | 82.2% | +2.3 (-2.3 to 6.9) | 205 recordings |
| Never-learnt signs answered | 11.9% | 9.4% | +2.5 (1.4 to 3.7) | 2,789 videos |
| Answers on footage without signing | 32 | 29 | +3 (-5 to 11) | 101 minutes in 1,476 stretches |

Other simulated conditions, v0.2.0 against v0.1.0, answered and right: the weaker hand not detected while its arm still moves, 78.1% against 72.7% (+5.4, -1.8 to 12.1, 140 recordings); a picture that ends 0.6 shoulder widths above the shoulders, 66.4% against 64.6% (+1.7, -2.2 to 5.8); a hand not detected in 20% of the frames, 76.3% against 75.8% (+0.5, -4.4 to 4.7); a left-handed signer using one hand with the other arm at rest, 68.8% against 57.1% (+11.7, 3.1 to 20.2, 140 recordings).

Read this with care:

- **One-handed signing is simulated.** The weaker hand's points are removed from public recordings of two-handed signs and that arm's elbow and wrist are placed at rest. No one-handed signer was recorded, and the comparison with really cropped video in [#184](https://github.com/timotejkov/FinSL-Recognition-System/issues/184) covers picture edges only.
- **The cost is real on this material.** Training with a hand removed makes the models answer more signs they never learnt. Why is not known ([#184](https://github.com/timotejkov/FinSL-Recognition-System/issues/184)).
- **The same videos again.** The settings and many earlier choices were made on these 205 recordings.
- **Seeds.** Each release is three models with seeds 0, 1 and 2 used together. How much another set of seeds would differ is not measured.
- **Forms.** On the 165 recordings of a form with a dictionary video in training v0.2.0 answers 92.5% of the listened signs with 99.4% of the answers right; on the 34 recordings of another form 62.1% (45.0 to 79.1) with 66.7% (33.3 to 95.6) right. See [Forms of a sign](#forms-of-a-sign), whose table is for v0.1.0.

#### Release v0.1.0

The [release v0.1.0](https://github.com/timotejkov/FinSL-Recognition-System/releases/tag/v0.1.0) holds the recipe 2 models of 2026-12-15 (the same files as that development pre-release) and is meant to be used with `vocabulary=30, min_confidence=0.3, strict=True, strict_lead=2, min_signing=0.3`. These settings were chosen on public videos only, each with its decision rule fixed before its result was read, and registered for the next test signers on [#119](https://github.com/timotejkov/FinSL-Recognition-System/issues/119). The fixed rules protect the choice, not the level: the figures below are measured on the same videos the settings were chosen on, so they are likely somewhat high. With `strict_lead=2`, the lower sign-finder line gives 6.8 points more of the listened signs answered and right (95% interval 2.5 to 12.3).

| Settings, first 30 signs and 20 random sets of 30 | Listened signs answered | Answers right | Other vocabulary signs answered |
| --- | --- | --- | --- |
| Firmer refusal (`strict=True`) | 77.7% | 95.5% | 2.4% |
| ... with `strict_lead=2` | 80.9% | 95.3% | 3.0% |
| ... and `min_signing=0.3` (the release) | 87.8% | 95.5% | 3.5% |

The 95% intervals of the release's row, from resampling the signs with all their recordings, are 82.8 to 92.5% for the listened signs answered, 90.7 to 98.8% for the answers right and 2.1 to 5.2% for the other vocabulary signs answered.

The videos are 205 single-sign recordings from sources outside the training data: 105 from the archived Suvi dictionary, 68 from the Kipo corpus lexicon of Suomen Signbank and 32 from SignWiki Suomi. With the release's settings:

| Source | Recordings | Listened signs answered | Answers right | Other vocabulary signs answered |
| --- | --- | --- | --- | --- |
| Suvi | 105 | 90.7% | 99.4% | 2.8% |
| Kipo | 68 | 79.5% | 86.0% | 5.3% |
| SignWiki Suomi | 32 | 94.6% | 99.0% | 2.0% |

The groups are small: for Kipo the 95% interval of the answers right is 69 to 97%.

**Correction of 2026-12-27.** The set was first counted as 259 videos, 122 of them from Kipo. Of those, 54 are the same recordings as 54 of the Suvi videos ([#180](https://github.com/timotejkov/FinSL-Recognition-System/issues/180)). Each recording now counts once, as its Suvi file; which copy stays was fixed without looking at any model's answers. The figures published before the correction counted both copies and were 77.6%, 96.3% and 2.0% for the first row of the table, 80.8%, 96.2% and 2.5% for the second and 89.1%, 96.4% and 3.0% for the release, with a gain of the lower sign-finder line of 8.1 points (3.3 to 13.9). The registration on [#119](https://github.com/timotejkov/FinSL-Recognition-System/issues/119) quotes those earlier figures. Its rule for the lower line is also met on the 205 recordings. The models gave the two copies of a recording the same result in all 182 cases in which their sign was listened for.

**Correction of 2026-12-29.** One of the 32 SignWiki recordings shows a signer who also signs Suomen Signbank dictionary videos used in training ([#190](https://github.com/timotejkov/FinSL-Recognition-System/issues/190)). The figures of both releases on this page include it. Without it, on 204 recordings, v0.2.0 answers 87.9% of the listened signs instead of 88.0%, with 96.0% of the answers right as before, and answers 3.2% of the other vocabulary signs instead of 3.3%; v0.1.0 answers 87.9% instead of 87.8%, with 95.7% of the answers right instead of 95.5%, and 3.4% of the other vocabulary signs instead of 3.5%. The SignWiki rows rest on few recordings and move more (listened signs answered, answers right, other vocabulary signs answered): for v0.2.0 from 87.4%, 97.9% and 3.4% to 87.2%, 97.9% and 2.6%, and for v0.1.0 from 94.6%, 99.0% and 2.0% to 95.4%, 100% and 1.1%. These are point figures; the intervals were not computed again. From the next release on the recording is left out of the test set.

The test videos share no file and no dictionary entry with the training videos, and no test recording is a copy of a dictionary video used in training. The sources do not record who signs each video. One test recording is known to show a signer of the training videos (see the correction of 2026-12-29 above); for the others, that the signers are not among the training signers rests on the sources being separate recordings, not on a check of each person.

Signs the models were never trained on get one of the 30 signs as an answer in 10.5% of 1,112 Suvi videos, 7.9% of 979 SignWiki videos and 11.0% of 698 dictionary videos held apart. On 101 minutes of people talking and gesturing without signing, 33 movements got an answer. The reasons for the choices are in [#164](https://github.com/timotejkov/FinSL-Recognition-System/issues/164) and [#167](https://github.com/timotejkov/FinSL-Recognition-System/issues/167).

### Forms of a sign

Suomen Signbank files several forms of a sign under one entry, and some entries also hold videos titled with another word. All training videos of an entry were trained under one label ([#74](https://github.com/timotejkov/FinSL-Recognition-System/issues/74)), so a label covers several forms, and the models can only be expected to know the forms that their training material shows. Which form a corpus sign shows is not recorded, so the check below goes by the dictionary videos.

On 2026-12-26 one judge compared every test recording with the dictionary videos that carry the sign's own word. Of the 205 recordings, 165 show a form that has such a video in training and 34 show another form. For 15 of the 34 the judge saw the difference; the other 19 were placed by the form code in the name of the Kipo file, which matches no dictionary video. Six recordings are left out of the comparison: three that the judge found not to show the sign they are labelled with, and three whose sign has no dictionary video under its own word. All six still count in the tables above.

The models of v0.1.0 with the release's settings, listening for 30 signs at a time:

| Test recording shows | Recordings | Listened signs answered | Answers right |
| --- | --- | --- | --- |
| A form with a dictionary video in training | 165 | 93.4% | 99.4% |
| Another form | 34 | 56.3% | 59.2% |

The share of listened signs that are answered and right is 92.9% for the first group and 33.3% for the second, a difference of 59.6 points (95% interval 35.1 to 78.8).

Read this with care:

- The second group is 34 recordings of 21 signs. Its share of answers right has a 95% interval of 28 to 94%.
- One person judged the forms. A second judge has not checked them.
- The training data also held dictionary videos titled with another word, which were not compared. A recording of the second group may show a form that was in training under such a title.
- The comparison shows that the models do worse on these recordings, not why. They may be harder for other reasons as well.

### One live signer

One fluent signer outside the training data made the signs at a camera, in two recordings with three rounds in all. These recordings are now used to find out why signs fail, so they no longer count for the accuracy target. With the models and settings of v0.1.0 81 of the 99 prompts for the 30 signs got an answer, 78 of them right, and 1 of the 51 prompts for other signs. The recogniser listened only for the model's first 30 signs, with a confidence cut-off of 0.3. "Strict" means `strict=True` in `finsl.Recognizer`: a movement the model takes for a sign outside the 30 gets no answer.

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

