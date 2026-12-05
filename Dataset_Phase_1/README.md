# Dataset Phase 1 — Dataset Preparation and Label Auditing

## 1. Objective
Prepare and audit the datasets for the research project:
**The Reasoning Tax — Is Chain-of-Thought Worth the Extra Cost?**

This phase focuses on dataset sampling, source-label inspection, model-assisted auditing, and adjudication of disagreements.

## 2. Datasets
Three benchmark datasets are used:
- GSM8K
- MMLU
- CommonsenseQA

Planned sampling: 500 questions per dataset, using random seed 42.

## 3. Audit Outputs

### Source-label audit
- `datasets/commonsenseqa_gold_label_audit.csv`

### Model-assisted audits
- `model_audits/gsm8k_model_audit.csv`
- `model_audits/mmlu_model_audit.csv`

### CommonsenseQA adjudication
- `adjudication/commonsenseqa_disagreement_review.csv`
- `adjudication/commonsenseqa_disagreement_review_complete.csv`
- `adjudication/commonsenseqa_final_adjudication.csv`

### Metadata and logs
- `metadata/gold_label_audit.json`
- `logs/llama_server.log`
- `logs/server_smoke.log`

## 4. Key Audit Findings

### GSM8K
Model-assisted audit of 500 questions:
- Model agreement: 410
- Model disagreement: 32
- Needs manual review: 58

The source-label audit previously identified 2 incorrect gold labels and 25 cases requiring manual review. Its CSV is not currently included in this folder.

### MMLU
Model-assisted audit of 500 questions:
- Model agreement: 287
- Model disagreement: 213

One question was independently verified mathematically after a model parsing failure. It was manually adjudicated as agreement; it was not a successful model prediction.

The source-label audit previously identified 482 verified labels, 11 cases requiring manual review, and 7 potentially incorrect labels. Its CSV is not currently included in this folder.

### CommonsenseQA
Initial model-assisted audit of 500 questions:
- Model agreement: 390
- Model disagreement: 109
- Low-confidence response: 1

Review of the 109 disagreements:
- Gold answer defensible: 53
- Needs manual review: 54
- Invalid question with no correct option: 1
- Potential gold-label error: 1

These review categories are adjudication assessments, not all independently confirmed ground truth.

## 5. Important Limitations
- Model agreement does not prove that a gold label is correct.
- Model disagreement does not automatically indicate a dataset-label error.
- Cases requiring manual review should not be treated as verified errors.
- One MMLU case was manually adjudicated after a model parsing failure.
- The GSM8K and MMLU source-label audit CSVs were not available when this folder was assembled. Their previously recorded summary counts are documented above, but the original files must be recovered separately.

## 6. Reproducibility
- Planned sample size: 500 per dataset.
- Random seed: 42.
- Original benchmark labels are preserved; audit outputs are stored separately.

## 7. Folder Structure
- `datasets/` — source-label audit outputs
- `model_audits/` — model-assisted audit results
- `adjudication/` — disagreement review and final adjudication
- `metadata/` — audit metadata
- `logs/` — inference and server logs

---
Research project: The Reasoning Tax
