@contract @PRD_12 @PRD_9_3
Feature: The M0 gate aggregates the phase 0 checks that decide it
  As the maintainer
  I want one command that decides the M0 gate from the check reports
  So that the gate cannot pass while a deciding check has failed, is blocked or is missing,
  unless a recorded waiver accepts the hardware benchmark blocked for want of an input
  (PRD 12, 9.3)

  The M0 gate is decided by data-audit, landmark-quality, hardware-benchmark and
  landmark-compat. The transfer check decides the M1 gate and the test-signers check
  the M2 gate; at M0 they are reported but do not decide the gate.

  Scenario: The four deciding checks pass with 30 candidate signs
    Given check reports in which every check has status "pass" and 30 candidate signs
    When I evaluate the M0 gate
    Then the gate matches the gate contract
    And the gate status is "pass"
    And the gate reports 30 candidate signs
    And the command exits with the success code

  Scenario Outline: A blocked deciding check blocks the gate
    Given check reports in which every check has status "pass" and 30 candidate signs
    And the "<check>" check has status "blocked"
    When I evaluate the M0 gate
    Then the gate status is "blocked"
    And the command exits with the missing-input code

    Examples:
      | check              |
      | data-audit         |
      | landmark-quality   |
      | hardware-benchmark |
      | landmark-compat    |

  Scenario: A failed check fails the gate, even when another is blocked
    Given check reports in which every check has status "pass" and 30 candidate signs
    And the "hardware-benchmark" check has status "blocked"
    And the "landmark-quality" check has status "fail"
    When I evaluate the M0 gate
    Then the gate status is "fail"
    And the command exits with the check-failed code

  Scenario Outline: A missing deciding report never lets the gate pass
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

  Scenario Outline: Checks of later gates are reported but do not decide M0
    Given check reports in which every check has status "pass" and 30 candidate signs
    And the "<check>" check has status "<status>"
    When I evaluate the M0 gate
    Then the gate status is "pass"
    And the gate reports the "<check>" check as "<status>"

    Examples:
      | check        | status  |
      | transfer     | blocked |
      | transfer     | fail    |
      | test-signers | blocked |
      | test-signers | fail    |

  Scenario: Missing reports of later-gate checks do not decide M0
    Given check reports in which every check has status "pass" and 30 candidate signs
    And the "transfer" report is missing
    And the "test-signers" report is missing
    When I evaluate the M0 gate
    Then the gate status is "pass"

  Scenario: A recorded waiver lets the gate pass while the hardware benchmark stays blocked
    Given check reports in which every check has status "pass" and 30 candidate signs
    And the "hardware-benchmark" check has status "blocked"
    And a recorded waiver for the "hardware-benchmark" check while it is blocked
    When I evaluate the M0 gate
    Then the gate matches the gate contract
    And the gate status is "pass"
    And the gate reports the "hardware-benchmark" check as "blocked"
    And the gate lists the waiver for the "hardware-benchmark" check
    And the command exits with the success code

  Scenario: A waiver never turns a failed check into a pass
    Given check reports in which every check has status "pass" and 30 candidate signs
    And the "hardware-benchmark" check has status "fail"
    And a recorded waiver for the "hardware-benchmark" check while it is blocked
    When I evaluate the M0 gate
    Then the gate status is "fail"
    And the gate lists the waiver for the "hardware-benchmark" check as not applied
    And the command exits with the check-failed code
