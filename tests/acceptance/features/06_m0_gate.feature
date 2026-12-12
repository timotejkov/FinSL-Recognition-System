@contract @PRD_12 @PRD_9_3
Feature: The M0 gate aggregates the six phase 0 checks
  As the maintainer
  I want one command that decides the M0 gate from the check reports
  So that the gate cannot pass while any check has failed, is blocked or is missing
  (PRD 12, 9.3)

  Scenario: All six checks pass with 30 candidate signs
    Given check reports in which every check has status "pass" and 30 candidate signs
    When I evaluate the M0 gate
    Then the gate matches the gate contract
    And the gate status is "pass"
    And the gate reports 30 candidate signs
    And the command exits with the success code

  Scenario: A blocked check blocks the gate
    Given check reports in which every check has status "pass" and 30 candidate signs
    And the "test-signers" check has status "blocked"
    When I evaluate the M0 gate
    Then the gate status is "blocked"
    And the command exits with the missing-input code

  Scenario: A failed check fails the gate, even when another is blocked
    Given check reports in which every check has status "pass" and 30 candidate signs
    And the "transfer" check has status "blocked"
    And the "landmark-quality" check has status "fail"
    When I evaluate the M0 gate
    Then the gate status is "fail"
    And the command exits with the check-failed code

  Scenario Outline: A missing check report never lets the gate pass
    Given check reports in which every check has status "pass" and 30 candidate signs
    And the "<check>" report is missing
    When I evaluate the M0 gate
    Then the gate status is not "pass"

    Examples:
      | check              |
      | data-audit         |
      | landmark-quality   |
      | hardware-benchmark |
      | landmark-compat    |
      | transfer           |
      | test-signers       |
