@contract @FR_DAT_02 @FR_DAT_04 @PRD_8_6
Feature: Import Suomen Signbank entries as citation clips
  As a researcher
  I want dictionary entries imported as citation clips linked by Signbank ID
  So that citation forms can be added to training
  (FR-DAT-02, PRD 8.6)

  Scenario: Signbank entries become training-only citation clips
    Given a Signbank export with entries:
      | id   | gloss | fi    | sv    |
      | 1234 | TALO  | talo  | hus   |
      | 5678 | KOIRA | koira | hund  |
    When I import the Signbank export
    Then the import succeeds
    And the manifest has 2 rows with source "signbank"
    And every "signbank" row has a sign_id of the form "signbank:<id>"
    And every "signbank" row has fold null
    And every "signbank" row has licence "CC-BY-NC-SA-4.0"
    And every manifest row matches the manifest contract

  Scenario: Corpus and dictionary imports merge into one manifest
    Given a CFinSL session "A01" with signers "S01" and "S02"
    And signer "S01" has annotations:
      | hand  | start_ms | end_ms | gloss |
      | right | 1000     | 1500   | TALO  |
    And a Signbank export with entries:
      | id   | gloss | fi   | sv  |
      | 1234 | TALO  | talo | hus |
    When I import the CFinSL corpus
    And I import the Signbank export
    Then the manifest has 1 rows with source "cfinsl-p1"
    And the manifest has 1 rows with source "signbank"
    And clip_id values are unique

  Scenario: Re-importing the dictionary does not duplicate rows
    Given a Signbank export with entries:
      | id   | gloss | fi   | sv  |
      | 1234 | TALO  | talo | hus |
    When I import the Signbank export
    And I import the Signbank export again
    Then the manifest has 1 rows with source "signbank"
