@contract @FR_DAT_01 @FR_DAT_04 @PRD_8_6
Feature: Import CFinSL annotations into labelled sign segments
  As a researcher
  I want the CFinSL ELAN files turned into labelled sign segments with a manifest
  So that I can train on the corpus without cutting video by hand
  (FR-DAT-01, FR-DAT-04, PRD 8.6)

  Background:
    Given a CFinSL session "A01" with signers "S01" and "S02"

  Scenario: A sign annotated on both hand tiers becomes one two-handed segment
    Given signer "S01" has annotations:
      | hand  | start_ms | end_ms | gloss |
      | right | 1000     | 1500   | TALO  |
      | left  | 1020     | 1480   | TALO  |
    When I import the CFinSL corpus
    Then the import succeeds
    And signer "S01" has 1 segment
    And the segment of signer "S01" with gloss "TALO" has hands "both", start 1000 ms and end 1500 ms

  Scenario: Different signs on the two hands at the same time stay separate segments
    Given signer "S01" has annotations:
      | hand  | start_ms | end_ms | gloss  |
      | right | 1000     | 1500   | TALO   |
      | left  | 1000     | 1500   | OS:tuo |
    When I import the CFinSL corpus
    Then signer "S01" has 2 segments

  Scenario: One-handed signs keep the hand that produced them
    Given signer "S01" has annotations:
      | hand  | start_ms | end_ms | gloss |
      | left  | 2000     | 2400   | KOIRA |
    When I import the CFinSL corpus
    Then the segment of signer "S01" with gloss "KOIRA" has hands "left", start 2000 ms and end 2400 ms

  Scenario: Each segment points at the camera view of the signer who produced it
    Given signer "S01" has annotations:
      | hand  | start_ms | end_ms | gloss |
      | right | 1000     | 1500   | TALO  |
    And signer "S02" has annotations:
      | hand  | start_ms | end_ms | gloss |
      | right | 2000     | 2500   | KOIRA |
    When I import the CFinSL corpus
    Then the segment of signer "S01" uses the video of "S01"
    And the segment of signer "S02" uses the video of "S02"

  Scenario Outline: Gloss codes separate lexical signs from other material
    Given signer "S01" has annotations:
      | hand  | start_ms | end_ms | gloss   |
      | right | 1000     | 1500   | <gloss> |
    When I import the CFinSL corpus
    Then the segment of signer "S01" has category "<category>"

    Examples: CFinSL annotation conventions
      | gloss              | category       |
      | TALO               | lexical        |
      | MENNÄ-KOTIIN       | lexical        |
      | OS:minä            | pointing       |
      | OS(B):tuo          | pointing       |
      | IHMINEN-KÄVELEE_kvkk | depicting      |
      | KUPPI-PITÄÄ_kvkt   | depicting      |
      | KUPPI_kvmk         | depicting      |
      | p-e-k-k-a_sa       | fingerspelling |
      | zzz_sa             | fingerspelling |
      | HEI-KUULE_ele      | gesture        |
      | _ele               | gesture        |
      | TUHAT-YKSI_num     | numeral        |
      | ZZZ                | other          |

  Scenario Outline: Uncertain annotations are never lexical training material
    Given signer "S01" has annotations:
      | hand  | start_ms | end_ms | gloss | child   |
      | right | 1000     | 1500   | TALO  | <child> |
    When I import the CFinSL corpus
    Then no segment of signer "S01" has category "lexical"

    Examples:
      | child |
      | @epä  |
      | @hv   |
      | @kes  |

  Scenario: Every manifest row carries provenance and licence
    Given signer "S01" has annotations:
      | hand  | start_ms | end_ms | gloss |
      | right | 1000     | 1500   | TALO  |
      | right | 1600     | 2000   | KOIRA |
    When I import the CFinSL corpus
    Then every manifest row matches the manifest contract
    And every manifest row has source "cfinsl-p1" and licence "CC-BY-NC-SA-4.0"
    And every manifest row's video_sha256 matches its video file
    And every segment lies within its video

  Scenario: All segments of a signer fall in one cross-validation fold
    Given 7 further CFinSL sessions with 2 signers each and 3 lexical tokens per signer
    When I import the CFinSL corpus
    Then every signer's segments are in exactly one fold
    And the folds are numbered 0 to 4 and none is empty
    And folds.json agrees with the manifest

  Scenario: Importing the same input twice gives an identical manifest
    Given 2 further CFinSL sessions with 2 signers each and 3 lexical tokens per signer
    When I import the CFinSL corpus
    And I import the CFinSL corpus again
    Then the manifest is byte-identical to the first import
    And folds.json is byte-identical to the first import

  Scenario: An annotation that points at a missing video is reported, not silently dropped
    Given signer "S01" has annotations:
      | hand  | start_ms | end_ms | gloss |
      | right | 1000     | 1500   | TALO  |
    And the video of signer "S01" is missing
    When I import the CFinSL corpus
    Then the import report lists the missing video of signer "S01"
    And no manifest row refers to the missing video
