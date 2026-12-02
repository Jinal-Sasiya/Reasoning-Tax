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
