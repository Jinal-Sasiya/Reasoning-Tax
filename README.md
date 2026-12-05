# The Reasoning Tax — Is Chain-of-Thought Worth the Extra Cost?

## Project Overview

**The Reasoning Tax** is an empirical research project investigating the trade-offs between **accuracy gains** and **computational overhead** when using Chain-of-Thought (CoT) prompting versus Direct Answering across Large Language Models (LLMs).

While reasoning-enabled prompting often improves task performance on complex benchmarks, it introduces additional token generation, higher inference latency, increased GPU execution time, and higher monetary or energy cost. This project systematically quantifies that "reasoning tax" across multiple reasoning domains.

## Objectives

Compare LLMs under two prompting strategies:
1. **Direct Answering** (without Chain-of-Thought)
2. **Reasoning-Enabled Answering** (Chain-of-Thought prompting)

### Evaluation Categories
- **Mathematical Reasoning** (GSM8K)
- **General Knowledge**
- **Common-Sense Reasoning**

### Measured Metrics
- **Answer Accuracy**
- **Token Consumption** (input tokens and output tokens)
- **Inference Latency** (end-to-end wall-clock response time)
- **GPU Execution Time**
- **Computational Cost** (token/compute cost per query and per correct answer)

## Execution Architecture & Constraints

- **Local Development & Analysis**: Built for local execution and data analysis on Windows 11 (Python).
- **Hosted GPU Execution**: Larger language models and heavy inference workloads are executed on hosted GPU resources rather than downloading large model weights locally.
- **Modular & Reproducible**: Configurations, prompt templates, experiment runners, and analysis scripts are cleanly separated.

## Directory Structure

```text
Reasoning-Tax/
├── configs/        # Project, model, and experiment configuration files
├── datasets/       # Benchmark datasets and preprocessed evaluation splits
├── prompts/        # Direct and Chain-of-Thought prompt templates
├── src/            # Core modular source code (loaders, runners, metrics, pricing)
├── experiments/    # Experiment execution scripts and run definitions
├── results/        # Raw inference outputs, logs, and metric tables
├── analysis/       # Statistical analysis scripts and notebooks
├── dashboard/      # Interactive visualization / results dashboard
├── reports/        # Research summaries, figures, and final write-ups
└── tests/          # Unit and integration tests
```



## Completed Experimental Study

### Experimental Setup

The main experiment evaluated three instruction-tuned language models:

| Model | Parameters |
|---|---:|
| Qwen2.5-1.5B-Instruct | 1.5B |
| Qwen2.5-3B-Instruct | 3B |
| Llama-3.2-3B-Instruct | 3B |

Two prompting strategies were compared:
- Direct answering
- Reasoning-enabled answering

The evaluation covered GSM8K, MMLU and CommonsenseQA.

**Main experiment:** 990 inference requests (55 questions per dataset, three models and two strategies).

- 974 responses were eligible for evaluation.
- 16 responses remained unscorable after automated parsing and manual review.
- All monetary cost fields are unavailable because inference was performed using free Kaggle GPU resources. They are not reported as zero monetary cost.

### Key Experimental Findings

The following results are based on paired eligible responses.

| Model | Direct Accuracy | Reasoning Accuracy | Improvement |
|---|---:|---:|---:|
| Llama-3.2-3B | 41.46% | 46.34% | +4.88 pp |
| Qwen2.5-1.5B | 41.25% | 44.38% | +3.13 pp |
| Qwen2.5-3B | 47.74% | 66.45% | +18.71 pp |

After Holm correction, only Qwen2.5-3B showed a statistically significant overall improvement (adjusted p = 0.000046).

The impact also varied by task:
- Reasoning significantly improved GSM8K performance for both Qwen models.
- Reasoning significantly reduced CommonsenseQA performance for Qwen2.5-1.5B.
- No other dataset-level comparisons were statistically significant after Holm correction.

### Computational Overhead

Reasoning-enabled prompting increased average token consumption and response latency.

| Model | Direct Avg. Tokens | Reasoning Avg. Tokens | Direct Latency | Reasoning Latency |
|---|---:|---:|---:|---:|
| Llama-3.2-3B | 149.73 | 268.69 | 0.276 s | 4.991 s |
| Qwen2.5-1.5B | 146.39 | 313.27 | 0.358 s | 7.683 s |
| Qwen2.5-3B | 146.14 | 297.46 | 0.454 s | 8.606 s |

Latency values represent measured client response latency in this experiment.

### Robustness and Statistical Validation

The project includes:
- Paired bootstrap confidence intervals.
- McNemar tests for paired accuracy comparisons.
- Holm multiple-testing correction.
- Sample-size sensitivity analysis using repeated subsampling.
- Reasoning-length and correctness analysis.
- Unscorable-response sensitivity analysis.
- Dataset-wise computational overhead comparisons.

Reasoning-length findings are treated as exploratory because none of the nine Spearman correlations remained significant after Holm correction.

### Repository Structure

```text
Reasoning-Tax/
├── configs/
├── datasets/
├── prompts/
├── src/
├── experiments/
├── scripts/
├── tests/
├── Dataset_Phase_1/
│   ├── datasets/
│   ├── model_audits/
│   ├── adjudication/
│   ├── metadata/
│   └── logs/
├── Experiment_Results/
│   ├── raw/
│   ├── evaluation/
│   ├── adjudication/
│   ├── analysis/
│   ├── robustness/
│   └── validation/
├── results/
├── dashboard/
└── README.md
```

### Reproducing the Analysis

1. Clone the repository.
2. Install dependencies from `requirements.txt` or `requirements-colab.txt`, as appropriate.
3. Review model and experiment configurations under `configs/`.
4. Follow the experiment execution instructions in `experiments/run_colab.py`.
5. Review the saved raw outputs and evaluation datasets under `Experiment_Results/`.
6. Consult the analysis reports and validation outputs for the statistical results.

Model access, hardware availability and dataset access may be subject to their respective licenses and platform requirements.

### Limitations

- The evaluation uses a limited sample of 55 questions per dataset.
- Sixteen responses were unscorable and are explicitly documented.
- The study compares three models and does not establish that the findings generalize to all LLMs.
- Free Kaggle GPU execution does not provide a directly measured monetary API cost.
- Sample-size subsampling results are descriptive, not conventional confidence intervals.
- The experiment is not an independent replication.
