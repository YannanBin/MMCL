# MMCL-AOP
**Multi-Modal Contrastive Learning and Computational Simulation for Antioxidant Peptide Prediction and Multi-Attribute Analysis**

## Overview

This repository contains the code for **MMCL-AOP**, a multi-modal representation and contrastive learning framework designed to enhance the modeling of structure–function relationships in antioxidant peptides.

The framework consists of **three core modules**:

1. **Sequence Feature Extraction**
   - Two pretrained protein language models, **ESM-2** and **PTM-Mamba**, are jointly employed to capture diverse information from peptide sequences.
   - ESM-2 model: `facebook/esm2_t33_650M_UR50D` (residue embedding dimension: **1280**)

2. **Structure Feature Extraction**
   - Peptide 3D structures are predicted using **ESMFold**, and residue-level spatial coordinates are parsed from the resulting PDB files.
   - Each peptide is modeled as an **undirected molecular graph**, where:
     - Nodes represent amino acid residues
     - Edges represent spatial proximity between residues
     - Node features concatenate **ESM-2 embeddings** and **AAindex physicochemical properties**

3. **Multi-Modal Contrastive Learning**
   - A cross-modal contrastive loss aligns sequence and structure representations in a shared latent space:
     - pulls together representations from the same peptide across modalities
     - pushes apart representations from different peptides
   - The overall objective combines **contrastive loss** and **classification loss**.


## Model Architecture

<p align="center">
  <img src="figures/image.png" width="700"><br>
  <em>Overall pipeline of the proposed MMCL-AOP framework.</em>
</p>

---

## Environment Setup (Conda)

This project uses **Conda** (recommended).

### Create and activate environment

```bash
conda env create -f environment.yml
conda activate yucejiegou
```

### Key dependencies (experimental environment)

- Python 3.8.18
- PyTorch 2.4.0 + CUDA 12.4
- NumPy 1.24.4
- scikit-learn 1.3.2
- Matplotlib 3.7.3

> **Note:** The complete dependency specification is provided in `environment.yml`.

---

## Pretrained Models

- **ESM-2 (Hugging Face):**
  - Model: `facebook/esm2_t33_650M_UR50D`
  - Link: https://huggingface.co/facebook/esm2_t33_650M_UR50D
  - Embedding dimension: **1280**

- **PTM-Mamba:**
  - Official repo: https://github.com/programmablebio/ptm-mamba

- **ESMFold:**
  - Used to predict peptide PDB structures prior to graph construction.

---

## Data Preparation and Feature Construction

### 1) Structure prediction (ESMFold)

Peptide PDB structures are predicted via ESMFold and stored in:

```
aoppdb/
```

---

### 2) Structure feature extraction (graph features)

Structure features are constructed using:

- PDB files: `aoppdb/`
- AAindex file: `AAindex1.csv`
- ESM-2 residue embeddings (1280-d)

Run:

```bash
python process.py
```

Outputs are saved to:

```
graph_data/
```

---

### 3) Sequence feature extraction (ESM-2 + PTM-Mamba)

Sequence features are obtained by concatenating:

- PTM-Mamba features
- ESM-2 features (1280-d)

Outputs are saved to:

```
esm_mamba_features/
```

---

## Training

After preparing both sequence and structure features, train the multi-modal contrastive learning model:

```bash
python cppcontrast.py
```

The trained model weights will be saved to the corresponding checkpoint/weight directory defined by your code/config.

---

## Prediction on Unseen Peptide Sequences

To predict antioxidant-related properties for **unseen peptide sequences**:

```bash
python predict.py
```

This script loads the trained model and produces predictions for new peptide inputs.

---

## Notes

- ESM-2 used: `esm2_t33_650M_UR50D`
- Residue embedding dimension: **1280**
- Structure representation is residue-centric and graph-based.
- Contrastive learning is applied across **sequence and structure modalities**.

