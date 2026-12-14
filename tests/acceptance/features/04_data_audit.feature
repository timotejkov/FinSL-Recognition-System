@contract @FR_DAT_03 @PRD_8_4 @PRD_9_3
Feature: Audit the imported data and rank candidate signs
  As the maintainer
  I want an audit of tokens, signers, video properties and landmark quality
  So that the choice of vocabulary rests on measured numbers
  (FR-DAT-03, PRD 8.4, 9.3)

  Scenario: Candidate signs need at least 20 tokens from at least 5 signers
    Given a manifest with lexical signs:
      | gloss  | tokens | signers |
      | TALO   | 20     | 5       |
      | KOIRA  | 40     | 4       |
      | KISSA  | 19     | 5       |
      | AUTO   | 25     | 6       |
    When I run the audit
    Then the audit matches the audit contract
    And the candidate signs are "AUTO, TALO" in this order
    And the audit records thresholds of 20 tokens and 5 signers

  Scenario: Thresholds can be changed for the transfer-learning revision
    Given a manifest with lexical signs:
      | gloss  | tokens | signers |
      | TALO   | 20     | 5       |
      | KOIRA  | 12     | 3       |
    When I run the audit with at least 10 tokens from at least 3 signers
    Then the candidate signs are "TALO, KOIRA" in this order

  Scenario: Only lexical signs count toward candidates
    Given a manifest with lexical signs:
      | gloss  | tokens | signers |
      | TALO   | 20     | 5       |
    And the manifest also has 30 "pointing" tokens glossed "OS:minä" from 6 signers
    And the manifest also has 25 "fingerspelling" tokens glossed "t-a-l-o_sa" from 5 signers
    When I run the audit
    Then the candidate signs are "TALO" in this order
    And the audit counts 25 fingerspelled tokens

  Scenario: Dictionary clips do not count as signers or tokens toward the thresholds
    Given a manifest with lexical signs:
      | gloss  | tokens | signers |
      | TALO   | 19     | 5       |
    And the manifest also has 3 Signbank citation clips glossed "TALO"
    When I run the audit
    Then there are no candidate signs

  Scenario: The audit reports video properties
    Given a manifest with lexical signs:
      | gloss  | tokens | signers |
      | TALO   | 20     | 5       |
    When I run the audit
    Then the audit reports a frame rate of 25 fps and a resolution of 320x240

  Scenario: The audit is reproducible
    Given a manifest with lexical signs:
      | gloss  | tokens | signers |
      | TALO   | 20     | 5       |
      | KOIRA  | 30     | 6       |
    When I run the audit
    And I run the audit again
    Then both audit reports are identical apart from their generation time
