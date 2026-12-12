# FinSL Recognition System

An open-source system for recognising Finnish Sign Language (FinSL, *suomalainen viittomakieli*) from an ordinary camera, built to be embedded in apps, public services and commercial products.

> **Status:** planning. The product requirements are in the [project wiki](https://github.com/timotejkov/FinSL-Recognition-System/wiki) (draft v0.1). No code has been released yet.

## Planned scope for version 1.0

- **Fingerspelling:** the full FinSL manual alphabet (including Å, Ä, Ö) and spelled words.
- **Isolated signs:** a vocabulary of 500 FinSL signs, identified by Suomen Signbank ID-glosses, with calibrated confidence and an "unknown" result.
- **On-device by default:** video stays on the user's device; recognition works from body, hand and face landmarks.
- **SDKs:** Web, Android, iOS and Python, plus a self-hostable inference service.

Sign spotting in continuous signing is planned for v2.0, and continuous recognition is a research track. See the PRD for requirements, data strategy, architecture, metrics and milestones.

## Approach

1. Extract landmarks per frame (MediaPipe Holistic by default).
2. Pretrain compact sequence models (1D convolutions + transformer, CTC for fingerspelling) on large open sign language datasets.
3. Fine-tune on consented FinSL data and evaluate on signers never seen in training, with fairness and robustness reporting.

## Data and licensing

- Code: [Apache License 2.0](LICENSE).
- Project-collected data: planned under CC BY 4.0, within the consent each contributor chooses.
- Existing FinSL resources such as the Corpus of Finnish Sign Language and Suomen Signbank are licensed CC BY-NC-SA 4.0. Models trained on them will be released separately and labelled non-commercial.

## Acknowledgements

The capture loop and landmark normalisation build on ideas from [ASL-Recognition-System](https://github.com/Muhib-Mehdi/ASL-Recognition-System) (MIT). FinSL resources come from the University of Jyväskylä and the Finnish Association of the Deaf.
