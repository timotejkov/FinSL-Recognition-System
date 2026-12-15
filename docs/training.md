# Further training

Training a model for fingerspelled letters, and running many trainings at once on rented GPUs. Training the sign model itself is in the [README](../README.md#train-your-own-model).

## Fingerspelled letters

The corpus holds too few fingerspelled letters to learn them from (a few hundred, and some letters never), so the letter model is trained on samples that people record for it. It looks at the signing hand only: the 21 points of the hand around the wrist, and where the wrist is, because Å, Ä and Ö are A and O with a movement.

1. Record samples from several people with `finsl letters` (see [recording.md](recording.md#letter-samples)). Five or more people, and none of those who will later test the model.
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

From your own program, `Recognizer.load_letters("work/letters/letters.pt", tagger="work/tagger/tagger.pt")` gives a recogniser that names letters made one at a time (see [Using it from your own program](../README.md#using-it-from-your-own-program)). The demo does not show letters yet. The code is in [`src/finsl/letters.py`](../src/finsl/letters.py) (recording) and [`src/finsl/model/letters.py`](../src/finsl/model/letters.py) (store, model, check).

## Training many models at once on rented GPUs

A comparison of training variants needs many trainings (five folds, several seeds), and one computer runs two or three at a time. [`scripts/modal_train.py`](../scripts/modal_train.py) runs them side by side on GPUs rented by the second from [Modal](https://modal.com), each training on its own GPU and up to ten at once.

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

Run it from the root of the checkout: the script sends the package as it is on disk (`src/` and `pyproject.toml`), uncommitted changes included, and saves the commit and the diff with every result. A training of the 209-sign model takes about ten minutes there. The volume is storage at a third party, and feature stores hold landmarks of identifiable people. Check the terms of your data before uploading, and never upload data whose licence forbids passing it on. The project's own rule is in section 5 of its [privacy notice](https://github.com/timotejkov/FinSL-Recognition-System/wiki/Privacy-Notice): only landmarks and annotations from public sources go there, never video, ASL Citizen data, test recordings or letter samples.

