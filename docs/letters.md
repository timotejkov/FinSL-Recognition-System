# Fingerspelled letters

How to train and check a model for the letters of the manual alphabet.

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
