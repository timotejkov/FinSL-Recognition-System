# Guided tests and recordings

How to test a model at the camera against reference videos, how to record a test set with signers, and how to record letter samples. All of these build on `finsl demo`; see the [README](../README.md) for the basic demo.

Everything saved by the commands on this page is personal data. See [Privacy](../README.md#privacy).

## Guided test

A guided test shows which sign to make, with its reference video, and scores the answers.

```bash
finsl demo --model work/model/model.pt --guide KOIRA,VESI,MIES --videos DIR
```

- `DIR` holds the Signbank videos.
- An answer is what the demo recognised until your hands pause. With `--tagger T --single-signs`, every sign that is cut is an answer, sure or not.
- Where a Signbank entry holds videos of several forms, `KOIRA@vid3706` names the reference video to show.
- `--guide-file FILE` takes the signs from a tab-separated file with the columns `sign_id`, `gloss` and `video` instead of `--guide`.

| Key | Effect |
| --- | --- |
| `n` | The sign was not recognised; go to the next |
| `u` | Take the last answer back |
| `q` | Quit |

## Saving a session

Add `--log DIR` to any demo run. The landmarks of the session and every sign that was found are saved in `DIR`, and the session can be played again without the camera:

```bash
finsl demo --model work/model/model.pt --replay DIR/stream-001.npz
```

## Recording a test set

A test recording measures a model on signers it has never seen. It stores the landmarks of the session, the prompts and every cut with its five best signs. It stores no picture and no video.

```bash
finsl demo --model M --tagger T --single-signs --guide-file FILE --videos DIR --record SETS --signer S01
```

`S01` is a code for the signer, not a name. The session is saved as `SETS/S01-001`. Without `--rounds`, the recording goes through the signs three times, each time in another order.

`--outside-file FILE` adds signs that are no sign of the model, in the format of `--guide-file`. Each is prompted once after the last round, in an order of the signer's own, and `session.json` lists them under `outside`. They test that the recogniser names nothing for a sign it does not know. A sign of the model, or a variant of one, is refused.

What happens in a session:

1. **Consent.** The signer reads on the screen what is stored and agrees with space.
2. **Framing check.** The signer rests their hands. The recording can be started with space once head, shoulders and both resting hands have been in the picture for two seconds, because hands that leave the picture cannot be read. What the check measured is kept in `session.json`. `o` starts the recording without a passed check, and the session then says so.
3. **Signs.** The signer is shown one sign at a time, with its reference video. The first cut after a prompt is the answer. The signer never sees what the model took a sign for, so that nobody adapts to the model.
4. **End.** The window closes by itself after the last sign.

| Key | Effect |
| --- | --- |
| `n` | The sign was made and nothing was cut |
| `k` | The signer does not know this sign; it is left out of the score |
| `u` | Show the last sign again; both tries are kept |
| `q` | Quit |

### Scoring recordings with other models

Recordings can be scored again with other models, without the signers:

```bash
finsl demo --model M --tagger T --single-signs --rescore SETS/S01-001 SETS/S02-001
```

With `--vocabulary 30 --min-confidence 0.3` it also counts the result for a caller that listens for the model's first 30 signs and takes an answer from a confidence of 0.3: how many of the signs were answered and how many answers were right. The counts are given per recording and together, and for each time through the signs; the signs outside the model count as one more time through. They are counted apart, as `outside_model` and `outside_model_answered`: every answer for one is wrong. To score with another line for the sign finder, add `--min-signing` (see the README); the output names the value under `min_signing`. Scoring uses the value of the command. The `min_signing` in a recording's `session.json` is what the signer saw while recording; a recording without that key was made at 0.5.

## Letter samples

No labelled FinSL letter data exists, so a letter recogniser is trained on samples that people record. Unlike a test recording, these samples are training data, and the consent text says so.

```bash
finsl letters --out LETTERS --signer L01
```

Add `--hand left` for a person who makes the letters with the left hand. No model runs. `LETTERS/L01-001` holds the landmarks of the session with the prompts and keys, and no picture or video.

What happens in a session:

1. The person reads on the screen what is stored and agrees with space.
2. The 29 letters appear one at a time, three times through, each time in another order.
3. The person makes the letter, and someone presses space once it is made. A second person at the keyboard makes this easier.
4. The person lowers the hand into the lap or lets it hang. Only then does the next letter appear, so that no sample begins with the previous letter still held. If the camera does not see the hand go down, the next letter appears after four seconds anyway, and the recording marks that sample.

| Key | Effect |
| --- | --- |
| space | The letter is made |
| `u` | Go back to the previous letter and make it again |
| `k` | Skip a letter the person cannot make |
| `q` | Quit |

Training a letter model from the samples is described in [letters.md](letters.md).
