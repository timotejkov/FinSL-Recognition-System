@gate @PRD_12 @PRD_9_3 @PRD_8_3 @PRD_8_6 @NFR_PRIV_02 @NFR_PRIV_03 @NFR_LIC_03 @G7
Feature: M0 gate evidence on the real data
  As the maintainer
  I want the M0 gate verified on the imported corpus, the stored check reports and the evidence of the manual steps
  So that the gate decision can be reproduced and audited
  (PRD 12, 9.3, 8.3, 8.6, NFR-PRIV-02, NFR-PRIV-03, NFR-LIC-03, G7)

  Background:
    Given the M0 data root

  Scenario: The M0 gate passes
    When I evaluate the M0 gate from the stored check reports
    Then the gate status is "pass"
    And the gate reports at least 30 candidate signs

  Scenario: Check reports were produced from the current manifest
    Then every stored check report that names a manifest refers to the current manifest
    And the stored audit lists the same candidate signs as a fresh audit of the current manifest

  Scenario: The privacy notice was published before any corpus data was processed
    Then the evidence names the published privacy notice and the date it was published
    And the privacy notice was published before the first corpus import

  Scenario: Only the public CFinSL narratives and Signbank are used
    Then every corpus row has licence "CC-BY-NC-SA-4.0"
    And no row comes from a source other than "cfinsl-p1, cfinsl-p2, signbank, suvi, spot"
    And "suvi" or "spot" rows are present only if the evidence records permission

  Scenario: Corpus data stays private
    Then the data root is outside the repository or ignored by git
    And no landmark cache file or manifest is tracked by git

  Scenario: Cross-validation folds separate signers
    Then every signer's segments are in exactly one fold
    And the folds are numbered 0 to 4 and none is empty

  Scenario: The request for Suvi and S-pot has been sent
    Then the evidence records the date the Suvi and S-pot request was sent
