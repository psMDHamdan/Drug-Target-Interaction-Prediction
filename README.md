# Drug–Target Interaction (DTI) Prediction Tool

A machine learning pipeline for predicting binding interactions between drug molecules (SMILES) and protein targets (amino acid sequences).

## Table of Contents
- [Overview](#overview)
- [Installation](#installation)
- [Usage](#usage)
- [Features](#features)
- [Dataset](#dataset)

## Overview
Identifying whether a drug molecule can bind to a specific protein target is a crucial step in drug discovery. This tool provides a binary classification pipeline that uses molecular fingerprints for drugs and amino acid composition for proteins to predict interaction probability.

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/psMDHamdan/Drug-Target-Interaction-Prediction.git
   cd Drug-Target-Interaction-Prediction
   ```

2. **Set up virtual environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: If `requirements.txt` is missing, install the following manually:*
   `pip install rdkit torch pytdc pandas scikit-learn matplotlib requests tqdm setuptools==69.5.1`

## Usage

### Training the Model
To train the baseline Random Forest model on the Davis dataset:
```bash
python main.py --mode train
```

### Prediction
To predict the binding probability for a specific drug-target pair:
```bash
python main.py --mode predict --smiles "SMILES_STRING" --sequence "PROTEIN_SEQUENCE"
```

## Features
- **Drug Featurization**: ECFP4 fingerprints (Morgan fingerprints) generated via RDKit.
- **Protein Featurization**: Amino Acid Composition (AAC) encoding.
- **Model**: Baseline Random Forest classifier with evaluation metrics (AUC, Accuracy, Precision, Recall).
- **Extensible**: Designed to modularly include new featurizers and models.

## Dataset
By default, the tool uses the **Davis dataset** (Kinase interaction dataset) via the Therapeutics Data Commons (`PyTDC`).
