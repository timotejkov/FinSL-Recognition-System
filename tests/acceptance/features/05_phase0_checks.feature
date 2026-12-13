@contract @PRD_9_3 @PRD_8_4 @PRD_7_2 @NFR_PERF_01 @NFR_PERF_02 @NFR_PRIV_04
Feature: Phase 0 checks apply the PRD 9.3 decisions
  As the maintainer
  I want each phase 0 check to compare a measured value with its threshold and name the decision it triggers
  So that the M0 gate is decided by evidence, and a failure leads to the action the PRD prescribes
  (PRD 9.3, 8.4, 7.2, NFR-PERF-01, NFR-PERF-02)

  Rule: Data audit: at least 30 candidate signs

    Scenario: 30 candidate signs pass
      Given a manifest with 30 lexical signs of 20 tokens from 5 signers each
      And I have run the audit
      When I run the "data-audit" check
      Then the check matches the check contract
      And the check status is "pass"
      And the check reports 30 candidate signs

    Scenario: 29 candidate signs fail and point to the S-pot and Suvi data
      Given a manifest with 29 lexical signs of 20 tokens from 5 signers each
      And I have run the audit
      When I run the "data-audit" check
      Then the check status is "fail"
      And the check decision mentions "S-pot"
      And the check decision mentions "Suvi"

  Rule: Landmark quality: hands detected in at least 80% of token frames

    Scenario Outline: The 80% threshold is inclusive
      Given a manifest with lexical signs:
        | gloss | tokens | signers |
        | TALO  | 20     | 5       |
      And I have run the audit
      And the audit reports hands detected in <share> of token frames
      When I run the "landmark-quality" check
      Then the check status is "<status>"

      Examples:
        | share | status |
        | 0.80  | pass   |
        | 0.79  | fail   |

    Scenario: A failed landmark-quality check prescribes hand tracking on cropped video
      Given a manifest with lexical signs:
        | gloss | tokens | signers |
        | TALO  | 20     | 5       |
      And I have run the audit
      And the audit reports hands detected in 0.50 of token frames
      When I run the "landmark-quality" check
      Then the check decision mentions "crop"

    Scenario: Without extracted landmarks the check is blocked, not passed
      Given a manifest with lexical signs:
        | gloss | tokens | signers |
        | TALO  | 20     | 5       |
      And I have run the audit
      And the audit has no landmark measurements
      When I run the "landmark-quality" check
      Then the check status is "blocked"
      And the command exits with the missing-input code

  Rule: Landmark compatibility fixes the landmark subset shared with the pretraining data

    @pandas
    Scenario: Holistic Landmarker output is mapped onto the Kaggle ASL landmark layout
      Given a pretraining landmark file in the Kaggle isolated-sign layout
      When I run the "landmark-compat" check with that reference
      Then the check status is "pass"
      And the check reports 21 shared points for each hand
      And the check reports 33 shared body points
      And the check reports 468 shared face points

    Scenario: Without a reference file the check is blocked
      When I run the "landmark-compat" check without inputs
      Then the check status is "blocked"
      And the command exits with the missing-input code

  Rule: Transfer-learning check needs cross-validation results

    Scenario: Without training results the check is blocked and says what it waits for
      When I run the "transfer" check without inputs
      Then the check matches the check contract
      And the check status is "blocked"
      And the check names what it is pending on
      And the command exits with the missing-input code

  Rule: At least 3 fluent, consenting test signers who appear in no training data

    Scenario Outline: Only qualifying signers count
      Given a test-signer roster:
        | id | fluent   | consent   | in_training   |
        | T1 | true     | true      | false         |
        | T2 | true     | true      | false         |
        | T3 | <fluent> | <consent> | <in_training> |
      When I run the "test-signers" check with that roster
      Then the check status is "<status>"

      Examples:
        | fluent | consent | in_training | status   |
        | true   | true    | false       | pass     |
        | false  | true    | false       | not pass |
        | true   | false   | false       | not pass |
        | true   | true    | true        | not pass |

    Scenario: The roster report holds no personal data beyond pseudonymous IDs
      Given a test-signer roster:
        | id | fluent | consent | in_training |
        | T1 | true   | true    | false       |
        | T2 | true   | true    | false       |
        | T3 | true   | true    | false       |
      When I run the "test-signers" check with that roster
      Then the check report contains no field named "name", "email" or "phone"

  Rule: Hardware benchmark is valid only on hardware that meets the minimum

    @mediapipe @slow
    Scenario: The benchmark records the machine and never passes below the minimum hardware
      Given a synthetic 720p webcam recording of 10 seconds at 30 fps
      When I run the "hardware-benchmark" check on that recording
      Then the check matches the check contract
      And the check records the CPU model, physical cores, instruction set, memory, operating system, Python and backend versions
      And the check records whether the machine meets the minimum hardware
      And the check records the sustained frame rate and the 95th percentile frame latency
      And the check status is not "pass" unless the machine meets the minimum hardware
