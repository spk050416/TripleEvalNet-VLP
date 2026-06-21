# TripleEval-Net: Joint Assessment of Signal Quality, Ranging Confidence, and Location Reliability for Visible Light Positioning System

This repository contains the core implementation of **TripleEval-Net**, an end-to-end framework for joint assessment of signal integrity, ranging confidence, and localization reliability in Visible Light Positioning (VLP) systems using self-supervised learning and Graph Neural Networks (GNN).

## 🚀 Framework Overview

The pipeline consists of three sequential steps designed to filter high-quality signals, estimate ranging confidence, and provide reliable localization results with uncertainty quantification.

### Step 1: Signal Quality Evaluation
- **Script**: `step1_signal_quality_evaluation.py`
- **Output**: A signal quality score (0-1) based on reconstruction uncertainty. Lower uncertainty indicates higher signal integrity.

### Step 2: Ranging Confidence Estimation
- **Script**: `step2_ranging_confidence_estimation.py`
- **Output**: A consolidated `ranging_score` (0-1). It maps predicted absolute errors to a confidence interval where 1.0 represents the highest reliability.

### Step 3: Localization Reliability Estimation
- **Script**: `step3_localization_reliability_estimation.py`
- **Feature**:
    - Selects the "cleanest" anchor as the reference based on Step 2 scores.
    - Propagates ranging uncertainty to localization space.
    - Validates 95% confidence ellipses using Mahalanobis distance.

## 🛠️ Requirements

- Python 3.8+
- PyTorch 1.10+
- NumPy
- SciPy

## 📦 Usage

1. **Prepare Data**: Place your `.pth` datasets in the `merged_dataset/` directory.
2. **Run Pipeline**:
   ```bash
   python step1_signal_quality_evaluation.py
   python step2_ranging_confidence_estimation.py
   python step3_localization_reliability_estimation.py
   ```

## 📂 Project Structure
```
github/
├── step1_signal_quality_evaluation.py
├── step2_ranging_confidence_estimation.py
├── step3_localization_reliability_estimation.py
├── MergedData1.pth.(a set of data for demonstration)
└── README.md
```
