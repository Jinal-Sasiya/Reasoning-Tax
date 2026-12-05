# The Reasoning Tax — Experiment Analysis

Generated: 2026-12-05T09:11:01.186447+00:00

## Experiment Overview

- Total requests: 990
- Eligible responses: 974
- Unscorable responses: 16
- Models: 3

## Accuracy Results

| model_id              | strategy   |   evaluated |   correct |   accuracy |   accuracy_percent |
|:----------------------|:-----------|------------:|----------:|-----------:|-------------------:|
| llama-3.2-3b-instruct | direct     |         164 |        68 |   0.414634 |            41.4634 |
| llama-3.2-3b-instruct | reasoning  |         165 |        76 |   0.460606 |            46.0606 |
| qwen2.5-1.5b-instruct | direct     |         164 |        66 |   0.402439 |            40.2439 |
| qwen2.5-1.5b-instruct | reasoning  |         161 |        72 |   0.447205 |            44.7205 |
| qwen2.5-3b-instruct   | direct     |         165 |        76 |   0.460606 |            46.0606 |
| qwen2.5-3b-instruct   | reasoning  |         155 |       103 |   0.664516 |            66.4516 |

## Statistical Results

| model_id              |   paired_evaluated |   direct_accuracy |   reasoning_accuracy |   accuracy_difference |   improvement_percentage_points |   bootstrap_ci_low |   bootstrap_ci_high |   mcnemar_p_value |   direct_only_correct |   reasoning_only_correct |   holm_adjusted_p | significant_after_holm   |
|:----------------------|-------------------:|------------------:|---------------------:|----------------------:|--------------------------------:|-------------------:|--------------------:|------------------:|----------------------:|-------------------------:|------------------:|:-------------------------|
| llama-3.2-3b-instruct |                164 |          0.414634 |             0.463415 |             0.0487805 |                         4.87805 |         -0.0182927 |            0.115854 |       0.229481    |                    13 |                       21 |       0.458962    | False                    |
| qwen2.5-1.5b-instruct |                160 |          0.4125   |             0.44375  |             0.03125   |                         3.125   |         -0.05625   |            0.11875  |       0.575849    |                    23 |                       28 |       0.575849    | False                    |
| qwen2.5-3b-instruct   |                155 |          0.477419 |             0.664516 |             0.187097  |                        18.7097  |          0.109677  |            0.264516 |       1.53741e-05 |                     8 |                       37 |       4.61223e-05 | True                     |

## Token Analysis

| model_id              |   direct |   reasoning |   additional_tokens |   token_overhead_percent |
|:----------------------|---------:|------------:|--------------------:|-------------------------:|
| llama-3.2-3b-instruct |  149.727 |     268.691 |             118.964 |                  79.4536 |
| qwen2.5-1.5b-instruct |  146.388 |     313.273 |             166.885 |                 114.002  |
| qwen2.5-3b-instruct   |  146.139 |     297.461 |             151.321 |                 103.546  |

## Latency Analysis

| model_id              |   direct |   reasoning |   latency_slowdown |
|:----------------------|---------:|------------:|-------------------:|
| llama-3.2-3b-instruct | 0.275745 |     4.99134 |            18.1013 |
| qwen2.5-1.5b-instruct | 0.357479 |     7.68334 |            21.4931 |
| qwen2.5-3b-instruct   | 0.454037 |     8.6064  |            18.9553 |

## Cost Analysis

| model_id              | strategy   |   requests |   total_estimated_cost_usd |   available_cost_records |
|:----------------------|:-----------|-----------:|---------------------------:|-------------------------:|
| llama-3.2-3b-instruct | direct     |        165 |                        nan |                        0 |
| llama-3.2-3b-instruct | reasoning  |        165 |                        nan |                        0 |
| qwen2.5-1.5b-instruct | direct     |        165 |                        nan |                        0 |
| qwen2.5-1.5b-instruct | reasoning  |        165 |                        nan |                        0 |
| qwen2.5-3b-instruct   | direct     |        165 |                        nan |                        0 |
| qwen2.5-3b-instruct   | reasoning  |        165 |                        nan |                        0 |

## Interpretation Notes

- Statistical comparisons use questions eligible under both strategies.
- Holm correction is applied across the three model-level McNemar tests.
- Accuracy is calculated using eligible responses only.
- Unavailable monetary costs are reported as missing, not zero.
- Token and latency summaries include all recorded requests.
- Results are descriptive of the sampled questions and tested configurations.