@contract @mediapipe @FR_DAT_05 @FR_CAP_05
Feature: Extract landmarks once per video and cache them
  As a researcher
  I want each video processed by the landmark backend once
  So that repeated training and audit runs do not repeat extraction
  (FR-DAT-05, FR-CAP-05)

  Background:
    Given a CFinSL session "A01" with signers "S01" and "S02"
    And signer "S01" has annotations:
      | hand  | start_ms | end_ms | gloss |
      | right | 500      | 1000   | TALO  |
      | right | 1500     | 2000   | KOIRA |
    And signer "S02" has annotations:
      | hand  | start_ms | end_ms | gloss |
      | right | 500      | 1000   | TALO  |
    And I have imported the CFinSL corpus

  Scenario: Each referenced video is extracted once, however many segments it holds
    When I extract landmarks
    Then the extraction summary matches the extract contract
    And the extraction summary reports 2 videos, 2 extracted, 0 cached and 0 failed

  Scenario: A second run uses the cache
    When I extract landmarks
    And I extract landmarks again
    Then the extraction summary reports 2 videos, 0 extracted, 2 cached and 0 failed
    And no cache file changed between the two runs

  Scenario: Cache entries record the landmark backend that produced them
    When I extract landmarks
    Then every cache file names the landmark backend and its version
