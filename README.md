# Multilabel ICD-10 Prediction: Top-50 Benchmark

This repository provides the experimental source code for
a comparative evaluation of transformer architectures,
clinical text-selection strategies, and imbalance-aware
optimization for multilabel ICD-10 prediction.

## Authors

- Umme Habiba
- Simone A. Ludwig

## Dataset

The experiments use the following credentialed-access datasets:

- MIMIC-IV v3.1:
  https://physionet.org/content/mimiciv/3.1/

- MIMIC-IV-Note v2.2:
  https://physionet.org/content/mimic-iv-note/2.2/

### Data Access and Privacy

Access to these datasets requires PhysioNet credentialing,
completion of the required training, and acceptance of
the applicable Data Use Agreement.

This repository distributes experimental source code only.
Clinical records, discharge summaries, patient identifiers,
processed clinical data, patient-level predictions, and
trained model checkpoints derived from MIMIC are not
publicly redistributed.

Researchers must independently obtain authorized access
through PhysioNet and download the required datasets.

## Experimental Framework

The study investigates:

- Four pretrained transformer architectures:
  DistilBERT, BERT, BioBERT, and ClinicalBERT.
- Standard truncation, head/tail truncation, and
  diagnosis-guided sentence filtering.
- Binary cross-entropy, focal loss, weighted sampling,
  and positive-class weighting.
- Multi-seed text-selection and loss-function experiments.
- TF-IDF with logistic regression.
- Chunk-based DistilBERT.
- Adapted label attention architecture (LAAT).
- Training-duration sensitivity analysis.
- Patient-level bootstrap confidence intervals.
- Code-frequency-stratified performance.
- LIME and grouped-token SHAP explanations.
- Quantitative explanation faithfulness.

## Dataset Preparation

The experimental framework uses patient-level partitioning
and selects the 50 most frequent ICD-10 codes exclusively
from the training partition.

The final dataset consists of:

| Partition | Patients | Discharge summaries |
|-----------|---------:|--------------------:|
| Training | 42,858 | 80,818 |
| Validation | 9,189 | 17,158 |
| Test | 9,163 | 17,126 |

After obtaining authorized access, configure the dataset
paths in the relevant scripts.

The core pipeline expects the following files:

- discharge.csv.gz
- diagnoses_icd (1).csv.gz
- d_icd_diagnoses.csv.gz

These files are not included in this repository.

## Main Experimental Scripts

| Script | Purpose |
|--------|---------|
| revised_pipeline.py | Core data preparation and model training |
| run_clinicalbert.py | ClinicalBERT evaluation |
| run_ablations.py | Optimization ablation experiments |
| run_text_selection_final.py | Text-selection comparison |
| harmonize_v2.py | Harmonized threshold evaluation |
| run_multiseed_textselection.py | Multi-seed text-selection evaluation |
| run_loss_sweep_v2.py | Loss-function sensitivity |
| run_multiseed_loss.py | Multi-seed optimization evaluation |
| tfidf_baseline.py | TF-IDF logistic regression baseline |
| run_chunk_baseline.py | Long-document chunk-based baseline |
| run_laat_baseline.py | Adapted LAAT baseline |
| run_training_sensitivity.py | Extended training analysis |
| fix_efficiency.py | Computational efficiency benchmark |
| filter_stats.py | Content-retention statistics |
| audit_filter_vocab.py | Vocabulary contribution analysis |
| analyze_epochs.py | Training history analysis |
| analyze_length.py | Document-length analysis |
| run_percode_analysis.py | Per-code performance and confidence intervals |
| verify_prediction_alignment.py | Prediction alignment verification |
| evaluate_explanation_faithfulness.py | Quantitative explanation evaluation |

## Installation

Install the required Python dependencies:

    pip install -r requirements.txt

A compatible CUDA-enabled PyTorch installation and GPU
environment are recommended for neural-model training.

The scripts generate local experimental outputs.
These outputs must remain in an appropriately secured
research environment.

## Responsible Use

This repository is intended for scientific research.
The experimental models have not been validated for
independent clinical decision-making or deployment.

Users must comply with the applicable PhysioNet
Data Use Agreements and institutional data-security
requirements.
