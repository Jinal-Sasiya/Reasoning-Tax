# The Reasoning Tax
## Experiment Phase 3: Robustness and Sensitivity Analysis

Generated: 2026-12-05T09:15:54.589084+00:00

## 1. Experiment Overview

- Total requests: 990
- Eligible responses: 974
- Unscorable responses: 16
- Models: 3
- Dataset categories: 3

## 2. Sample-Size Robustness

| model_id              | category              |   sample_size |   available_paired_questions |   mean_accuracy_difference |     ci_low |    ci_high |   probability_positive_gain |
|:----------------------|:----------------------|--------------:|-----------------------------:|---------------------------:|-----------:|-----------:|----------------------------:|
| llama-3.2-3b-instruct | commonsense_reasoning |            10 |                           55 |                0.018       | -0.2       |  0.2       |                      0.3866 |
| llama-3.2-3b-instruct | commonsense_reasoning |            20 |                           55 |                0.01831     | -0.1       |  0.15      |                      0.4632 |
| llama-3.2-3b-instruct | commonsense_reasoning |            30 |                           55 |                0.0187133   | -0.0666667 |  0.1       |                      0.5194 |
| llama-3.2-3b-instruct | commonsense_reasoning |            40 |                           55 |                0.01796     | -0.05      |  0.075     |                      0.5704 |
| llama-3.2-3b-instruct | commonsense_reasoning |            50 |                           55 |                0.01788     | -0.02      |  0.06      |                      0.7008 |
| llama-3.2-3b-instruct | commonsense_reasoning |            55 |                           55 |                0.0181818   |  0.0181818 |  0.0181818 |                      1      |
| llama-3.2-3b-instruct | general_knowledge     |            10 |                           55 |                0.05898     | -0.2       |  0.3       |                      0.5266 |
| llama-3.2-3b-instruct | general_knowledge     |            20 |                           55 |                0.05435     | -0.1       |  0.25      |                      0.6176 |
| llama-3.2-3b-instruct | general_knowledge     |            30 |                           55 |                0.0561      | -0.0666667 |  0.166667  |                      0.7288 |
| llama-3.2-3b-instruct | general_knowledge     |            40 |                           55 |                0.054895    | -0.025     |  0.15      |                      0.8376 |
| llama-3.2-3b-instruct | general_knowledge     |            50 |                           55 |                0.05466     |  0.02      |  0.1       |                      0.9774 |
| llama-3.2-3b-instruct | general_knowledge     |            55 |                           55 |                0.0545455   |  0.0545455 |  0.0545455 |                      1      |
| llama-3.2-3b-instruct | math_gsm8k            |            10 |                           54 |                0.07474     | -0.2       |  0.3       |                      0.5702 |
| llama-3.2-3b-instruct | math_gsm8k            |            20 |                           54 |                0.07481     | -0.05      |  0.2       |                      0.7482 |
| llama-3.2-3b-instruct | math_gsm8k            |            30 |                           54 |                0.0736667   | -0.0333333 |  0.166667  |                      0.8618 |
| llama-3.2-3b-instruct | math_gsm8k            |            40 |                           54 |                0.07439     |  0         |  0.15      |                      0.9626 |
| llama-3.2-3b-instruct | math_gsm8k            |            50 |                           54 |                0.073932    |  0.04      |  0.1       |                      1      |
| qwen2.5-1.5b-instruct | commonsense_reasoning |            10 |                           55 |               -0.23414     | -0.5       |  0         |                      0.019  |
| qwen2.5-1.5b-instruct | commonsense_reasoning |            20 |                           55 |               -0.23588     | -0.4       | -0.05      |                      0.0014 |
| qwen2.5-1.5b-instruct | commonsense_reasoning |            30 |                           55 |               -0.235313    | -0.366667  | -0.1       |                      0      |
| qwen2.5-1.5b-instruct | commonsense_reasoning |            40 |                           55 |               -0.23707     | -0.325     | -0.15      |                      0      |
| qwen2.5-1.5b-instruct | commonsense_reasoning |            50 |                           55 |               -0.236164    | -0.28      | -0.2       |                      0      |
| qwen2.5-1.5b-instruct | commonsense_reasoning |            55 |                           55 |               -0.236364    | -0.236364  | -0.236364  |                      0      |
| qwen2.5-1.5b-instruct | general_knowledge     |            10 |                           51 |               -0.07946     | -0.3       |  0.1       |                      0.1398 |
| qwen2.5-1.5b-instruct | general_knowledge     |            20 |                           51 |               -0.0786      | -0.2       |  0.05      |                      0.088  |
| qwen2.5-1.5b-instruct | general_knowledge     |            30 |                           51 |               -0.0780867   | -0.166667  |  0.0333333 |                      0.0286 |
| qwen2.5-1.5b-instruct | general_knowledge     |            40 |                           51 |               -0.078645    | -0.15      | -0.025     |                      0.0028 |
| qwen2.5-1.5b-instruct | general_knowledge     |            50 |                           51 |               -0.078296    | -0.1       | -0.06      |                      0      |
| qwen2.5-1.5b-instruct | math_gsm8k            |            10 |                           54 |                0.40858     |  0.1       |  0.7       |                      0.9936 |
| qwen2.5-1.5b-instruct | math_gsm8k            |            20 |                           54 |                0.40782     |  0.2       |  0.6       |                      1      |
| qwen2.5-1.5b-instruct | math_gsm8k            |            30 |                           54 |                0.407407    |  0.266667  |  0.533333  |                      1      |
| qwen2.5-1.5b-instruct | math_gsm8k            |            40 |                           54 |                0.40768     |  0.325     |  0.5       |                      1      |
| qwen2.5-1.5b-instruct | math_gsm8k            |            50 |                           54 |                0.40776     |  0.36      |  0.44      |                      1      |
| qwen2.5-3b-instruct   | commonsense_reasoning |            10 |                           55 |                0.0186      | -0.2       |  0.2       |                      0.3632 |
| qwen2.5-3b-instruct   | commonsense_reasoning |            20 |                           55 |                0.01803     | -0.1       |  0.15      |                      0.4546 |
| qwen2.5-3b-instruct   | commonsense_reasoning |            30 |                           55 |                0.01944     | -0.0666667 |  0.1       |                      0.523  |
| qwen2.5-3b-instruct   | commonsense_reasoning |            40 |                           55 |                0.0178      | -0.025     |  0.075     |                      0.575  |
| qwen2.5-3b-instruct   | commonsense_reasoning |            50 |                           55 |                0.018252    | -0.02      |  0.04      |                      0.7404 |
| qwen2.5-3b-instruct   | commonsense_reasoning |            55 |                           55 |                0.0181818   |  0.0181818 |  0.0181818 |                      1      |
| qwen2.5-3b-instruct   | general_knowledge     |            10 |                           54 |                0.00394     | -0.2       |  0.2       |                      0.341  |
| qwen2.5-3b-instruct   | general_knowledge     |            20 |                           54 |               -0.00125     | -0.15      |  0.15      |                      0.3466 |
| qwen2.5-3b-instruct   | general_knowledge     |            30 |                           54 |                0.000626667 | -0.1       |  0.1       |                      0.3764 |
| qwen2.5-3b-instruct   | general_knowledge     |            40 |                           54 |                2.5e-05     | -0.05      |  0.05      |                      0.3414 |
| qwen2.5-3b-instruct   | general_knowledge     |            50 |                           54 |               -0.000208    | -0.02      |  0.02      |                      0.2108 |
| qwen2.5-3b-instruct   | math_gsm8k            |            10 |                           46 |                0.6096      |  0.3       |  0.9       |                      1      |
| qwen2.5-3b-instruct   | math_gsm8k            |            20 |                           46 |                0.61017     |  0.45      |  0.8       |                      1      |
| qwen2.5-3b-instruct   | math_gsm8k            |            30 |                           46 |                0.608327    |  0.5       |  0.733333  |                      1      |
| qwen2.5-3b-instruct   | math_gsm8k            |            40 |                           46 |                0.60937     |  0.55      |  0.675     |                      1      |

## 3. Dataset-Wise Statistical Testing

| model_id              | category              |   paired_evaluated |   direct_accuracy |   reasoning_accuracy |   improvement_pp |   ci_low_pp |   ci_high_pp |   mcnemar_p_value |   direct_only_correct |   reasoning_only_correct |   holm_adjusted_p | significant_after_holm   | label                 |
|:----------------------|:----------------------|-------------------:|------------------:|---------------------:|-----------------:|------------:|-------------:|------------------:|----------------------:|-------------------------:|------------------:|:-------------------------|:----------------------|
| llama-3.2-3b-instruct | commonsense_reasoning |                 55 |         0.654545  |             0.672727 |          1.81818 |    -9.09091 |     12.7273  |       1           |                     4 |                        5 |       1           | False                    | llama-3.2-3b-instruct |
|                       |                       |                    |                   |                      |                  |             |              |                   |                       |                          |                   |                          | commonsense_reasoning |
| llama-3.2-3b-instruct | general_knowledge     |                 55 |         0.490909  |             0.545455 |          5.45455 |    -7.27273 |     20       |       0.607239    |                     6 |                        9 |       1           | False                    | llama-3.2-3b-instruct |
|                       |                       |                    |                   |                      |                  |             |              |                   |                       |                          |                   |                          | general_knowledge     |
| llama-3.2-3b-instruct | math_gsm8k            |                 54 |         0.0925926 |             0.166667 |          7.40741 |    -3.7037  |     18.5185  |       0.34375     |                     3 |                        7 |       1           | False                    | llama-3.2-3b-instruct |
|                       |                       |                    |                   |                      |                  |             |              |                   |                       |                          |                   |                          | math_gsm8k            |
| qwen2.5-1.5b-instruct | commonsense_reasoning |                 55 |         0.763636  |             0.527273 |        -23.6364  |   -36.3636  |    -10.9091  |       0.00234985  |                    15 |                        2 |       0.016449    | True                     | qwen2.5-1.5b-instruct |
|                       |                       |                    |                   |                      |                  |             |              |                   |                       |                          |                   |                          | commonsense_reasoning |
| qwen2.5-1.5b-instruct | general_knowledge     |                 51 |         0.411765  |             0.333333 |         -7.84314 |   -19.6078  |      3.92157 |       0.34375     |                     7 |                        3 |       1           | False                    | qwen2.5-1.5b-instruct |
|                       |                       |                    |                   |                      |                  |             |              |                   |                       |                          |                   |                          | general_knowledge     |
| qwen2.5-1.5b-instruct | math_gsm8k            |                 54 |         0.0555556 |             0.462963 |         40.7407  |    25.9259  |     55.5556  |       2.98023e-06 |                     1 |                       23 |       2.38419e-05 | True                     | qwen2.5-1.5b-instruct |
|                       |                       |                    |                   |                      |                  |             |              |                   |                       |                          |                   |                          | math_gsm8k            |
| qwen2.5-3b-instruct   | commonsense_reasoning |                 55 |         0.709091  |             0.727273 |          1.81818 |    -7.27273 |     10.9091  |       1           |                     3 |                        4 |       1           | False                    | qwen2.5-3b-instruct   |
|                       |                       |                    |                   |                      |                  |             |              |                   |                       |                          |                   |                          | commonsense_reasoning |
| qwen2.5-3b-instruct   | general_knowledge     |                 54 |         0.592593  |             0.592593 |          0       |   -11.1111  |     11.1111  |       1           |                     4 |                        4 |       1           | False                    | qwen2.5-3b-instruct   |
|                       |                       |                    |                   |                      |                  |             |              |                   |                       |                          |                   |                          | general_knowledge     |
| qwen2.5-3b-instruct   | math_gsm8k            |                 46 |         0.0652174 |             0.673913 |         60.8696  |    43.4783  |     76.087   |       5.7742e-08  |                     1 |                       29 |       5.19678e-07 | True                     | qwen2.5-3b-instruct   |
|                       |                       |                    |                   |                      |                  |             |              |                   |                       |                          |                   |                          | math_gsm8k            |

## 4. Reasoning-Length Analysis

| model_id              | category              |   eligible_responses |   spearman_token_accuracy |   spearman_p_value |   median_tokens_correct |   median_tokens_incorrect |   mann_whitney_p_value |
|:----------------------|:----------------------|---------------------:|--------------------------:|-------------------:|------------------------:|--------------------------:|-----------------------:|
| llama-3.2-3b-instruct | commonsense_reasoning |                   55 |                -0.274778  |          0.0423297 |                      61 |                        76 |              0.0444077 |
| llama-3.2-3b-instruct | general_knowledge     |                   55 |                -0.0655692 |          0.634347  |                      95 |                        94 |              0.635942  |
| llama-3.2-3b-instruct | math_gsm8k            |                   55 |                 0.238447  |          0.0795782 |                     125 |                        91 |              0.081711  |
| qwen2.5-1.5b-instruct | commonsense_reasoning |                   55 |                -0.150337  |          0.27327   |                      66 |                        73 |              0.27294   |
| qwen2.5-1.5b-instruct | general_knowledge     |                   52 |                -0.157581  |          0.264552  |                      86 |                       108 |              0.264536  |
| qwen2.5-1.5b-instruct | math_gsm8k            |                   54 |                 0.0738778 |          0.59548   |                     183 |                       173 |              0.596692  |
| qwen2.5-3b-instruct   | commonsense_reasoning |                   55 |                -0.205808  |          0.131696  |                      63 |                        72 |              0.132859  |
| qwen2.5-3b-instruct   | general_knowledge     |                   54 |                -0.274508  |          0.0445598 |                      98 |                       124 |              0.0466299 |
| qwen2.5-3b-instruct   | math_gsm8k            |                   46 |                 0.31265   |          0.0343879 |                     198 |                       139 |              0.0370144 |

## 5. Model Efficiency

| model_id              | strategy   |   evaluated |   accuracy |   avg_tokens |   avg_output_tokens |   avg_latency |   avg_gpu_time |   accuracy_percent |   accuracy_per_100_tokens |   accuracy_per_second |
|:----------------------|:-----------|------------:|-----------:|-------------:|--------------------:|--------------:|---------------:|-------------------:|--------------------------:|----------------------:|
| llama-3.2-3b-instruct | direct     |         164 |   0.414634 |      149.506 |             3.28659 |      0.256836 |       0.252897 |            41.4634 |                  0.277336 |             1.61439   |
| llama-3.2-3b-instruct | reasoning  |         165 |   0.460606 |      268.691 |            93.6182  |      4.99134  |       4.98743  |            46.0606 |                  0.171426 |             0.0922811 |
| qwen2.5-1.5b-instruct | direct     |         164 |   0.402439 |      145.787 |             5.77439 |      0.339444 |       0.33532  |            40.2439 |                  0.276047 |             1.18558   |
| qwen2.5-1.5b-instruct | reasoning  |         161 |   0.447205 |      305.124 |           136.584   |      7.28817  |       7.28413  |            44.7205 |                  0.146565 |             0.0613604 |
| qwen2.5-3b-instruct   | direct     |         165 |   0.460606 |      146.139 |             5.87879 |      0.454037 |       0.449985 |            46.0606 |                  0.315183 |             1.01447   |
| qwen2.5-3b-instruct   | reasoning  |         155 |   0.664516 |      296.955 |           127.355   |      8.55163  |       8.54769  |            66.4516 |                  0.223777 |             0.0777064 |

## 6. Efficiency Trade-offs

| model_id              |   accuracy_gain_pp |   additional_tokens |   token_overhead_percent |   latency_slowdown |   accuracy_per_100_tokens_change |
|:----------------------|-------------------:|--------------------:|-------------------------:|-------------------:|---------------------------------:|
| llama-3.2-3b-instruct |            4.59719 |             119.185 |                   79.719 |            19.434  |                       -0.10591   |
| qwen2.5-1.5b-instruct |            4.47659 |             159.338 |                  109.295 |            21.4709 |                       -0.129482  |
| qwen2.5-3b-instruct   |           20.391   |             150.815 |                  103.2   |            18.8346 |                       -0.0914059 |

## 7. Error Analysis

| model_id              | category              | strategy   |   total_requests |   correct |   unscorable |   truncated |   avg_output_tokens |   avg_latency |   incorrect |   error_rate_percent |
|:----------------------|:----------------------|:-----------|-----------------:|----------:|-------------:|------------:|--------------------:|--------------:|------------:|---------------------:|
| llama-3.2-3b-instruct | commonsense_reasoning | direct     |               55 |        36 |            0 |           0 |             3       |      0.234797 |          19 |              34.5455 |
| llama-3.2-3b-instruct | commonsense_reasoning | reasoning  |               55 |        37 |            0 |           0 |            73.4545  |      3.93941  |          18 |              32.7273 |
| llama-3.2-3b-instruct | general_knowledge     | direct     |               55 |        27 |            0 |           0 |             2.8     |      0.237078 |          28 |              50.9091 |
| llama-3.2-3b-instruct | general_knowledge     | reasoning  |               55 |        30 |            0 |           0 |           108.709   |      5.78707  |          25 |              45.4545 |
| llama-3.2-3b-instruct | math_gsm8k            | direct     |               55 |         5 |            1 |           1 |             5.16364 |      0.35536  |          49 |              89.0909 |
| llama-3.2-3b-instruct | math_gsm8k            | reasoning  |               55 |         9 |            0 |           0 |            98.6909  |      5.24754  |          46 |              83.6364 |
| qwen2.5-1.5b-instruct | commonsense_reasoning | direct     |               55 |        42 |            0 |           0 |             4.16364 |      0.247548 |          13 |              23.6364 |
| qwen2.5-1.5b-instruct | commonsense_reasoning | reasoning  |               55 |        29 |            0 |           0 |            74.3636  |      3.9371   |          26 |              47.2727 |
| qwen2.5-1.5b-instruct | general_knowledge     | direct     |               55 |        21 |            1 |           1 |             6.07273 |      0.349845 |          33 |              60      |
| qwen2.5-1.5b-instruct | general_knowledge     | reasoning  |               55 |        18 |            3 |           5 |           180.327   |      9.59131  |          34 |              61.8182 |
| qwen2.5-1.5b-instruct | math_gsm8k            | direct     |               55 |         3 |            0 |           0 |             8.14545 |      0.475045 |          52 |              94.5455 |
| qwen2.5-1.5b-instruct | math_gsm8k            | reasoning  |               55 |        25 |            1 |           0 |           177.345   |      9.52162  |          29 |              52.7273 |
| qwen2.5-3b-instruct   | commonsense_reasoning | direct     |               55 |        39 |            0 |           0 |             5       |      0.384336 |          16 |              29.0909 |
| qwen2.5-3b-instruct   | commonsense_reasoning | reasoning  |               55 |        40 |            0 |           0 |            76.0727  |      5.12511  |          15 |              27.2727 |
| qwen2.5-3b-instruct   | general_knowledge     | direct     |               55 |        33 |            0 |           0 |             5       |      0.401965 |          22 |              40      |
| qwen2.5-3b-instruct   | general_knowledge     | reasoning  |               55 |        32 |            1 |           2 |           136.436   |      9.16229  |          22 |              40      |
| qwen2.5-3b-instruct   | math_gsm8k            | direct     |               55 |         4 |            0 |           0 |             7.63636 |      0.575811 |          51 |              92.7273 |
| qwen2.5-3b-instruct   | math_gsm8k            | reasoning  |               55 |        31 |            9 |           0 |           172.091   |     11.5318   |          15 |              27.2727 |

## 8. Finish Reason Analysis

| model_id              | strategy   | finish_reason   |   count |
|:----------------------|:-----------|:----------------|--------:|
| llama-3.2-3b-instruct | direct     | length          |       1 |
| llama-3.2-3b-instruct | direct     | stop            |     164 |
| llama-3.2-3b-instruct | reasoning  | stop            |     165 |
| qwen2.5-1.5b-instruct | direct     | length          |       1 |
| qwen2.5-1.5b-instruct | direct     | stop            |     164 |
| qwen2.5-1.5b-instruct | reasoning  | length          |       5 |
| qwen2.5-1.5b-instruct | reasoning  | stop            |     160 |
| qwen2.5-3b-instruct   | direct     | stop            |     165 |
| qwen2.5-3b-instruct   | reasoning  | length          |       2 |
| qwen2.5-3b-instruct   | reasoning  | stop            |     163 |

## 9. Interpretation and Limitations

- Sample-size analysis uses repeated subsampling without replacement from the existing matched evaluation data. It is not an independent replication or a formal power analysis.
- Dataset-wise statistical tests use only questions eligible under both direct and reasoning strategies.
- Holm correction is applied across all model-by-dataset tests.
- Correlation between output tokens and correctness does not establish that longer reasoning causes higher accuracy.
- Error categories are based on recorded correctness, eligibility, and truncation metadata; semantic error types require manual review.
- Findings are limited to the sampled questions, model versions, prompts, inference settings, and hardware configuration.
- This phase reuses the existing 990 requests and does not constitute a new inference experiment.