# The Reasoning Tax — Is Chain-of-Thought Worth the Extra Cost?

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-PyTorch-orange)](https://pytorch.org/)
[![Hardware](https://img.shields.io/badge/GPU-NVIDIA%20Tesla%20T4-green)](https://www.nvidia.com/)
[![Tests](https://img.shields.io/badge/Tests-43%20Passed-success)]()

## Project Overview

**The Reasoning Tax** is an empirical research project investigating the trade-off between answer accuracy and computational overhead when using Chain-of-Thought (CoT) prompting compared with Direct Answering across Large Language Models (LLMs).

Reasoning-enabled prompting can improve performance on complex tasks, but generating additional reasoning text may increase token consumption and inference latency. This project measures these trade-offs across multiple models and reasoning domains to investigate whether accuracy improvements justify the additional computational resources.

The study evaluates three dimensions:

- **Performance:** Does reasoning-enabled prompting improve answer accuracy?
- **Efficiency:** How much additional token consumption and inference latency does it introduce?
- **Statistical reliability:** Are the observed accuracy differences statistically significant?

## Research Objectives

Compare LLMs under two prompting strategies:

1. **Direct Answering:** The model provides an answer without an explicit request for step-by-step reasoning.
2. **Reasoning-Enabled Answering:** The model is prompted to provide a brief explanation of its reasoning before answering.

### Evaluation Benchmarks

| Category | Dataset | Evaluation Focus |
|---|---|---|
| Mathematical Reasoning | GSM8K | Grade-school mathematical problem solving |
| General Knowledge | MMLU | Multiple-choice questions across academic and professional subjects |
| Common-Sense Reasoning | CommonsenseQA | Common-sense question answering |

### Models Evaluated

| Model | Parameters |
|---|---:|
| Qwen2.5-1.5B-Instruct | 1.5B |
| Qwen2.5-3B-Instruct | 3B |
| Llama-3.2-3B-Instruct | 3B |

### Evaluation Metrics

- Answer accuracy
- Input, output and total token consumption
- Client-side end-to-end response latency
- Server inference duration
- GPU execution time
- Accuracy relative to token consumption and response latency
- Estimated monetary cost, where reliable pricing information is available

Monetary cost and energy consumption were not directly quantified in this experiment.

## Experimental Architecture

The project uses a modular Python-based architecture separating configuration, model inference, response parsing, evaluation and statistical analysis.

### Execution Environment

- **Development and orchestration:** Python
- **GPU environment:** Kaggle
- **GPU hardware:** NVIDIA Tesla T4
- **Inference framework:** PyTorch and Hugging Face Transformers
- **Quantization:** 4-bit NF4 with double quantization and FP16 compute
- **Inference server:** FastAPI-based local inference endpoint
- **Experiment execution:** Sequential model loading to manage GPU memory

The inference server exposes an OpenAI-compatible chat-completion endpoint. It records token usage, server inference duration and GPU execution timing, while client response latency is measured separately.

## Experimental Workflow

The research was conducted in three major phases, followed by final validation.

### Phase 1 — Dataset Preparation and Gold-Label Auditing

The initial phase focused on preparing benchmark samples and identifying potentially incorrect or ambiguous gold labels.

- GSM8K: 500 sampled questions
- MMLU: 500 sampled questions
- CommonsenseQA: 500 sampled questions
- Random seed: 42

**GSM8K audit**
- 473 source labels verified correct
- 25 cases requiring manual review
- 2 potentially incorrect source labels

Model-assisted audit:
- 410 model agreements
- 32 model disagreements
- 58 cases requiring manual review

**MMLU audit**
- 482 source labels verified correct
- 11 cases requiring manual review
- 7 potentially incorrect source labels

Model-assisted audit:
- 287 model agreements
- 213 model disagreements

One MMLU parsing failure was independently adjudicated mathematically. It was not counted as a successful model prediction.

**CommonsenseQA audit**

Initial model-assisted audit:
- 390 model agreements
- 109 disagreements
- 1 low-confidence response

Review of the disagreements:
- 53 gold answers considered defensible
- 54 cases requiring manual review
- 1 invalid question with no correct option
- 1 potential gold-label error

Model agreement or disagreement alone was not treated as proof of gold-label correctness.

Audit documentation is preserved in `Dataset_Phase_1/`.

### Phase 2 — Main Experimental Evaluation

The main experiment compared all three models under both prompting strategies across the three datasets.

**Experimental configuration**

| Parameter | Value |
|---|---:|
| Models | 3 |
| Datasets | 3 |
| Prompting strategies | 2 |
| Questions per dataset | 55 |
| Total inference requests | 990 |
| Requests per model | 330 |
| Direct requests | 495 |
| Reasoning requests | 495 |

**Final evaluation status**

- 990 total inference records
- 974 eligible responses
- 16 unscorable responses
- 0 duplicate experiment records

The original inference outputs were preserved separately from reparsed outputs and manually adjudicated evaluation records.

### Phase 3 — Robustness and Sensitivity Analysis

The final analysis examined whether the observed findings remained consistent under different evaluation conditions.

Analyses included:

- Dataset-wise paired statistical comparisons
- Sample-size sensitivity using repeated subsampling
- Reasoning-length and correctness analysis
- Unscorable-response sensitivity
- Computational efficiency comparisons
- Error and finish-reason analysis
- Accuracy-versus-token and accuracy-versus-latency comparisons

## Key Experimental Findings

### Overall Accuracy

The following table reports paired accuracy comparisons. Each model's direct and reasoning results are evaluated on the same eligible questions.

| Model | Paired Questions | Direct | Reasoning | Difference |
|---|---:|---:|---:|---:|
| Llama-3.2-3B | 164 | 41.46% | 46.34% | +4.88 pp |
| Qwen2.5-1.5B | 160 | 41.25% | 44.38% | +3.13 pp |
| Qwen2.5-3B | 155 | 47.74% | 66.45% | +18.71 pp |

### Statistical Significance

Paired McNemar tests and paired bootstrap confidence intervals were used to evaluate accuracy differences. Holm correction was applied to account for multiple comparisons.

| Model | Accuracy Difference | Bootstrap 95% CI | Holm-Adjusted p-value | Significant |
|---|---:|---:|---:|---|
| Llama-3.2-3B | +4.88 pp | [-1.83, +11.59] pp | 0.458962 | No |
| Qwen2.5-1.5B | +3.13 pp | [-5.63, +11.88] pp | 0.575849 | No |
| Qwen2.5-3B | +18.71 pp | [+10.97, +26.45] pp | 0.000046 | Yes |

**Key finding:** Only Qwen2.5-3B demonstrated a statistically significant overall accuracy improvement after Holm correction.

### Dataset-Level Findings

The impact of reasoning-enabled prompting varied across models and tasks.

| Model | Dataset | Accuracy Difference | Holm-Adjusted p-value | Finding |
|---|---|---:|---:|---|
| Qwen2.5-1.5B | GSM8K | +40.74 pp | 0.0000238 | Significant improvement |
| Qwen2.5-1.5B | CommonsenseQA | -23.64 pp | 0.01645 | Significant reduction |
| Qwen2.5-3B | GSM8K | +60.87 pp | 0.00000052 | Significant improvement |

No other dataset-level comparisons remained statistically significant after Holm correction.

These results suggest that reasoning-enabled prompting is task-dependent rather than universally beneficial.

### Computational Overhead

Reasoning-enabled prompting increased average token consumption and response latency.

| Model | Direct Avg. Tokens | Reasoning Avg. Tokens | Token Increase | Direct Latency | Reasoning Latency |
|---|---:|---:|---:|---:|---:|
| Llama-3.2-3B | 149.73 | 268.69 | 79.45% | 0.276 s | 4.991 s |
| Qwen2.5-1.5B | 146.39 | 313.27 | 114.00% | 0.358 s | 7.683 s |
| Qwen2.5-3B | 146.14 | 297.46 | 103.55% | 0.454 s | 8.606 s |

Latency represents measured client response latency.

The results show that reasoning-enabled prompting introduces substantial additional token and latency overhead. Consequently, accuracy improvements should be considered alongside the computational resources required to achieve them.

### Reasoning Efficiency

The experiment also evaluated accuracy relative to token consumption and response time.

The analysis found that reasoning-enabled prompting reduced accuracy-per-token and accuracy-per-second efficiency for all three models, despite the accuracy improvement observed for Qwen2.5-3B.

### Cost and Energy Considerations

The experiment ran using free Kaggle GPU resources.

- Monetary cost fields were unavailable and are stored as null, not zero.
- No paid API pricing was used to estimate cost per query.
- Energy consumption was not directly measured.

Therefore, the project quantifies token and latency overhead rather than claiming a measured monetary or energy cost.

## Robustness and Validation

### Statistical Methods

- Paired bootstrap confidence intervals
- McNemar tests for paired accuracy comparisons
- Holm multiple-testing correction
- Dataset-level statistical comparisons
- Repeated subsampling for sample-size sensitivity

### Reasoning-Length Analysis

Nine Spearman correlation tests examined the relationship between reasoning length and correctness.

None remained statistically significant after Holm correction. These results are therefore exploratory and do not establish a statistically reliable relationship.

### Unscorable-Response Sensitivity

Sixteen responses remained unscorable after automated parsing and manual review.

Sensitivity analysis examined how these responses could affect the observed accuracy differences under conservative evaluation assumptions.

### Sample-Size Sensitivity

Repeated subsampling was used to examine how accuracy differences varied with sample size. These empirical subsampling distributions are descriptive and should not be interpreted as conventional confidence intervals.

## Repository Structure

```text
Reasoning-Tax/
│
├── configs/
│   └── Project and experiment configurations
│
├── datasets/
│   └── Dataset loading and preprocessing resources
│
├── prompts/
│   └── Direct and reasoning-enabled prompt templates
│
├── src/
│   └── Core inference, parsing and evaluation modules
│
├── experiments/
│   └── Experiment execution pipeline
│
├── scripts/
│   └── GPU inference server and supporting scripts
│
├── tests/
│   └── Unit and integration tests
│
├── Dataset_Phase_1/
│   ├── datasets/
│   ├── model_audits/
│   ├── adjudication/
│   ├── metadata/
│   ├── logs/
│   └── README.md
│
├── Experiment_Results/
│   ├── raw/
│   ├── evaluation/
│   ├── adjudication/
│   ├── analysis/
│   ├── robustness/
│   └── validation/
│
├── results/
├── dashboard/
└── README.md
```

## Experimental Results and Reports

The experiment outputs are preserved in `Experiment_Results/`.

| Directory | Contents |
|---|---|
| `raw/` | Original inference records, reparsed outputs and experiment metadata |
| `evaluation/` | Evaluation datasets and normalized predictions |
| `adjudication/` | Manual answer adjudication records |
| `analysis/` | Accuracy, token, latency and statistical analysis |
| `robustness/` | Sensitivity analysis, error analysis and robustness reports |
| `validation/` | Final validation reports and sensitivity outputs |

### Important Reports

- [Experiment Analysis Report](Experiment_Results/analysis/experiment_analysis_report.md)
- [Phase 3 Robustness Report](Experiment_Results/robustness/phase_3_robustness_report.md)
- [Final Validation Report](Experiment_Results/validation/final_validation_report.md)
- [Dataset Phase 1 Audit Documentation](Dataset_Phase_1/README.md)

### Visual Results

**Accuracy comparison**

![Accuracy Comparison](Experiment_Results/analysis/accuracy_comparison.png)

**Token consumption comparison**

![Token Comparison](Experiment_Results/analysis/token_comparison.png)

**Latency comparison**

![Latency Comparison](Experiment_Results/analysis/latency_comparison.png)

**Accuracy versus computational overhead**

![Accuracy versus Tokens](Experiment_Results/robustness/accuracy_vs_tokens.png)

## Reproducing the Experiment

### Requirements

- Python
- PyTorch
- Hugging Face Transformers
- Accelerate
- BitsAndBytes
- FastAPI
- Uvicorn
- OpenAI Python SDK
- Pandas
- NumPy
- SciPy
- Matplotlib

### Execution Workflow

1. Clone the repository:

   ```bash
   git clone https://github.com/Jinal-Sasiya/Reasoning-Tax.git
   cd Reasoning-Tax
   ```

2. Install dependencies using the appropriate requirements file.

3. Review model and experiment configurations under `configs/`.

4. Inspect the GPU inference server in `scripts/colab_server.py`.

5. Follow the experiment execution pipeline in `experiments/run_colab.py`.

6. Review raw inference records and evaluation datasets under `Experiment_Results/`.

7. Consult the analysis, robustness and validation reports.

**Testing**

Run the project test suite:

```bash
python -m pytest tests/ -q
```

The completed project validation recorded **43 passing tests**.

**Hardware and access requirements:** Reproducing the full experiment requires suitable GPU resources and access to the selected model repositories. Model and dataset usage must comply with their respective licenses and access conditions.

## Limitations

- The main experiment evaluates 55 questions per dataset.
- Sixteen responses remained unscorable and were excluded from the primary eligible-response accuracy analysis.
- Only three instruction-tuned models were evaluated.
- Results may not generalize to larger models, other model families or unseen benchmark datasets.
- Monetary inference cost was not directly measured.
- Energy consumption was not directly measured.
- Timing results depend on the inference instrumentation and execution environment.
- Sample-size subsampling results are descriptive rather than conventional inferential confidence intervals.
- The study is an empirical comparison, not an independent replication across multiple hardware environments.

## Future Work

Potential extensions include:

- Expanding the evaluation to larger models and additional model families.
- Increasing the number of evaluation questions.
- Including additional reasoning-intensive benchmarks.
- Measuring GPU energy consumption and hardware utilization.
- Comparing different reasoning prompt designs and reasoning verbosity levels.
- Evaluating cost per correct answer using standardized hardware or paid inference pricing.
- Repeating experiments across different GPU architectures and inference environments.

## License and Model Usage

The project source code and selected model weights may be governed by different licenses.

Users should review the respective model and dataset terms before redistributing model weights or using them for commercial applications.

---

**The Reasoning Tax — Measuring the accuracy gains and computational overhead of reasoning-enabled language models.**
