# Licence of trained models

The source code in this repository is licensed under the [Apache License 2.0](LICENSE).

Trained model weights and model bundles produced by this project (network weights, ONNX
files, vocabularies, test vectors and model cards) are licensed under the
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International licence](https://creativecommons.org/licenses/by-nc-sa/4.0/)
(CC BY-NC-SA 4.0), the licence of the Finnish Sign Language data they are trained on.

This means that a model may be used, shared and adapted for non-commercial purposes, with
attribution, and adapted models must be shared under the same licence. Commercial use of a
trained model is not permitted under this licence. The Apache 2.0 code may be used
commercially, including with models trained on data whose licence allows it.

## Attribution

A model bundle names its training data in its model card. Attribute the sources it lists:

| Source | Owner | Licence |
| --- | --- | --- |
| Corpus of Finnish Sign Language (CFinSL) part 1 and part 2, narratives | University of Jyväskylä, via the Language Bank of Finland | CC BY-NC-SA 4.0 |
| Suomen Signbank | University of Jyväskylä and the Finnish Association of the Deaf | CC BY-NC-SA 4.0 |
| Google Isolated Sign Language Recognition data (PopSign ASL), used for pretraining | Georgia Institute of Technology, Rochester Institute of Technology, Google | CC BY 4.0 |
| ASL Citizen, used as a second training task for the development models of 2026-12-15 | Microsoft Research | ASL Citizen dataset licence (non-commercial research) |

## What is never distributed

Model bundles contain no video and no landmarks of the corpus, the dictionaries, the test
recordings or the letter samples.

Where the project processes video and landmarks is set out in section 5 of its
[privacy notice](https://github.com/timotejkov/FinSL-Recognition-System/wiki/Privacy-Notice).
In short: video stays on the data controller's own computers in the European Union, and
landmarks from the public sources may also be processed at the two service providers the
notice names, which includes training on rented GPU servers.
