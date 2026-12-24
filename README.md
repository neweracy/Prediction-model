<div align="center">

# Predicting Materials Band Gaps from Chemical Composition

**A composition-based machine learning framework for predicting electronic band gaps of inorganic materials.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Materials Project](https://img.shields.io/badge/data-Materials%20Project-orange.svg)](https://materialsproject.org/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/neweracy/Prediction-model/blob/main/bandgap_prediction.ipynb)
[![arXiv](https://img.shields.io/badge/arXiv-preprint-b31b1b.svg)](#citation)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.XXXXXXX-blue.svg)](#citation)

[Quick Start](#quick-start) · [CLI Usage](#cli--api-usage) · [Results](#benchmark-results) · [Contributing](#contributing) · [Citation](#citation)

</div>

---

## Why This Project?

Band gap — the energy difference between a material's valence and conduction bands — determines whether a compound is a metal, semiconductor, or insulator. Accurate band gap prediction accelerates discovery of:

- **Photovoltaic absorbers** (optimal ~1.1–1.5 eV)
- **LED phosphors and display materials**
- **Wide-gap power electronics** (SiC, GaN replacements)
- **Transparent conductors and dielectrics**

This repository provides a complete, reproducible pipeline that predicts PBE-level DFT band gaps from chemical composition alone — no crystal structure required.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        INPUT                                     │
│              Chemical formula (e.g., "SrTiO3")                  │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    FEATURIZATION                                  │
│         matminer Magpie preset → 132 descriptors                │
│   (electronegativity, atomic radius, valence electrons, ...)    │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                  ML REGRESSION                                    │
│         Random Forest  ·  XGBoost  ·  (extensible)              │
│                StandardScaler preprocessing                      │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                       OUTPUT                                     │
│         Predicted band gap (eV) + feature importance            │
└─────────────────────────────────────────────────────────────────┘
```

## Benchmark Results

Held-out test set: 3,108 compounds (20% split) from 15,537 Materials Project compounds (12,429 for training), as printed by `bandgap_prediction.ipynb`.

| Model | R² | MAE (eV) | RMSE (eV) | Features |
|-------|:--:|:--------:|:---------:|:--------:|
| Random Forest | 0.828 | 0.453 | 0.678 | 132 (Magpie) |
| **XGBoost** | **0.851** | 0.455 | **0.631** | 132 (Magpie) |

XGBoost leads on R² and RMSE. The two models tie on MAE.

> **Note:** Band gaps are PBE-GGA values from the Materials Project, which systematically underestimate experimental gaps. Relative trends and ranking remain valid.

> **Limitation:** The model uses chemical composition only, so it cannot tell polymorphs apart. Two structures with the same formula get the same prediction. Use it for fast first-pass screening, not for choosing between structures.

## Quick Start

### Prerequisites

- Python 3.10+
- A free [Materials Project API key](https://next-gen.materialsproject.org/api) (for data ingestion only)

### Installation

```bash
# Clone the repository
git clone https://github.com/neweracy/Prediction-model.git
cd Prediction-model

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### Configure API Key

```bash
cp .env.example .env
# Edit .env and add your Materials Project API key
```

### Run the Notebook

```bash
jupyter notebook bandgap_prediction.ipynb
```

Or run the full pipeline headlessly:

```bash
jupyter nbconvert --to notebook --execute bandgap_prediction.ipynb
```

## CLI / API Usage

Use the trained model as a standalone prediction tool — no notebook required:

### Command Line

```bash
# Single prediction
python predict.py SrTiO3

# Multiple formulas
python predict.py GaN ZnO CdTe Si3N4

# JSON output (for scripting / pipelines)
python predict.py --format json GaN ZnO
```

**Example output (illustrative format only; run the command for real values):**

```
Formula          Predicted Band Gap (eV)
─────────────────────────────────────────
SrTiO3           3.21
GaN              2.04
ZnO              1.87
```

### Python API

```python
from predict import BandGapPredictor

predictor = BandGapPredictor()  # Loads saved model from models/

# Single prediction
gap = predictor.predict("SrTiO3")
print(f"Predicted band gap: {gap:.3f} eV")

# Batch prediction
results = predictor.predict_batch(["GaN", "ZnO", "CdTe", "BaTiO3"])
for formula, gap in results.items():
    print(f"  {formula}: {gap:.3f} eV")
```

## Dataset

| Property | Value |
|----------|-------|
| Source | [Materials Project](https://materialsproject.org/) v2024+ |
| Compounds | 15,537 thermodynamically stable phases |
| Filter | `is_stable=True`, `band_gap > 0.1 eV` |
| Target | PBE-GGA band gap (eV) |
| Features | 132 Magpie compositional descriptors |
| Train/Test | 80/20 split, `random_state=42` |

## Project Structure

```
Prediction-model/
├── bandgap_prediction.ipynb    # Full ML pipeline (6-stage notebook)
├── predict.py                  # CLI & Python API entrypoint
├── requirements.txt            # Pinned dependencies
├── .env.example                # API key template
├── CONTRIBUTING.md             # Contribution guide
├── CODE_OF_CONDUCT.md          # Community standards
├── CITATION.cff                # Machine-readable citation
├── LICENSE                     # MIT License
│
├── data/                       # Cached datasets
│   └── mp_bandgap_data.csv     # Materials Project query cache
├── models/                     # Trained model artifacts
│   ├── xgb_model.joblib        # Best model (XGBoost)
│   ├── rf_model.joblib         # Random Forest baseline
│   ├── scaler.joblib           # StandardScaler (fitted)
│   └── featurizer.joblib       # Magpie featurizer (fitted)
├── figures/                    # Publication-quality plots
│   ├── bandgap_distribution.png
│   ├── correlation_heatmap.png
│   ├── feature_importance.png
│   └── parity_plot.png
├── tests/                      # Property-based tests
│   └── test_properties.py
└── .github/                    # GitHub automation
    ├── ISSUE_TEMPLATE/
    └── PULL_REQUEST_TEMPLATE.md
```

## Figures

<details>
<summary>Click to expand sample outputs</summary>

| Band Gap Distribution | Parity Plot (XGBoost) |
|:---------------------:|:---------------------:|
| ![distribution](figures/bandgap_distribution.png) | ![parity](figures/parity_plot.png) |

| Feature Importance | Correlation Heatmap |
|:------------------:|:-------------------:|
| ![importance](figures/feature_importance.png) | ![correlation](figures/correlation_heatmap.png) |

</details>

## Reproduction Checklist

To fully reproduce results from scratch:

- [ ] Obtain a Materials Project API key
- [ ] Run all cells in `bandgap_prediction.ipynb` sequentially
- [ ] Verify `data/mp_bandgap_data.csv` contains ~15,500 rows
- [ ] Confirm test-set R² is about 0.83 for Random Forest and about 0.85 for XGBoost
- [ ] Check `figures/` directory contains 4 PNG files
- [ ] Run `pytest tests/` to verify model properties

## Contributing

We welcome contributions from materials scientists, ML researchers, and software engineers alike. See [CONTRIBUTING.md](CONTRIBUTING.md) for:

- Adding new featurizers (e.g., SOAP, orbital-field matrix)
- Implementing additional ML models (e.g., neural networks, Gaussian processes)
- Extending the dataset (multi-fidelity, experimental band gaps)
- Improving documentation or adding tutorials

**Quick contribution paths:**

| Path | Difficulty | Impact |
|------|:----------:|:------:|
| Fix typos / improve docs | Beginner | Medium |
| Add a new ML model | Intermediate | High |
| Add structural descriptors | Advanced | High |
| Multi-fidelity learning | Advanced | Very High |

## Citation

If you use this code or data in your research, please cite:

```bibtex
@software{bandgap_prediction_2024,
  author       = {Your Name},
  title        = {Predicting Materials Band Gaps from Chemical Composition},
  year         = {2024},
  url          = {https://github.com/neweracy/Prediction-model},
  license      = {MIT}
}
```

See [CITATION.cff](CITATION.cff) for a machine-readable citation file.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

## Acknowledgements

- [Materials Project](https://materialsproject.org/) for open DFT data
- [matminer](https://hackingmaterials.lbl.gov/matminer/) for featurization tools
- [pymatgen](https://pymatgen.org/) for materials analysis infrastructure
- [scikit-learn](https://scikit-learn.org/) and [XGBoost](https://xgboost.readthedocs.io/) for ML models

---

<div align="center">

**[Report Bug](../../issues/new?template=bug_report.md) · [Request Feature](../../issues/new?template=feature_request.md) · [Ask Question](../../discussions)**

Made with care for the materials informatics community.

</div>
