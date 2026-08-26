# Contributing to Band Gap Prediction

Thank you for your interest in contributing! This project benefits from expertise across materials science, machine learning, and software engineering. Whether you're fixing a typo or adding a new model architecture, your contribution is valued.

## Table of Contents

- [Getting Started](#getting-started)
- [Contribution Paths](#contribution-paths)
- [Development Setup](#development-setup)
- [Coding Conventions](#coding-conventions)
- [Submitting Changes](#submitting-changes)
- [Code Review Process](#code-review-process)

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/neweracy/Prediction-model.git`
3. Create a feature branch: `git checkout -b feature/your-feature-name`
4. Make your changes
5. Push and open a Pull Request

## Contribution Paths

### Path 1: Documentation & Examples (Beginner)

- Fix typos or improve existing explanations
- Add usage examples or tutorials
- Improve inline code comments
- Translate documentation

### Path 2: New ML Models (Intermediate)

Add a new regression model to the pipeline:

1. Add the model class to the modeling section of the notebook
2. Use the same train/test split (`test_size=0.2`, `random_state=42`)
3. Apply `StandardScaler` to features before training
4. Report R², MAE, and RMSE on the test set
5. Save the model to `models/` using `joblib`
6. Update the benchmark table in README.md

**Suggested models:**
- Gaussian Process Regression
- Neural Network (PyTorch / TensorFlow)
- CatBoost
- LightGBM
- Support Vector Regression
- LASSO / ElasticNet

### Path 3: New Featurizers (Intermediate-Advanced)

Extend the feature space beyond Magpie descriptors:

1. Implement featurization in a new function following the `create_feature_matrix()` pattern
2. Handle errors gracefully (`ignore_errors=True`, drop NaN rows, report counts)
3. Demonstrate improvement (or complementarity) with existing Magpie features
4. Cache intermediate results to `data/`

**Suggested featurizers:**
- Orbital Field Matrix (OFM)
- SOAP descriptors (requires structure)
- Atom2Vec embeddings
- mat2vec word embeddings
- Custom electronegativity-based descriptors

### Path 4: Dataset Extensions (Advanced)

- Add experimental band gap data (AFLOW, ICSD, literature)
- Implement multi-fidelity learning (PBE + HSE + experimental)
- Add new target properties (formation energy, stability)
- Cross-validate with other DFT databases

### Path 5: Infrastructure & Tooling (Intermediate)

- Add CI/CD pipeline (GitHub Actions)
- Improve test coverage
- Add type checking (mypy)
- Create Docker container for reproducibility
- Build a web demo (Streamlit / Gradio)

## Development Setup

```bash
# Clone and enter the project
git clone https://github.com/neweracy/Prediction-model.git
cd Prediction-model

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Configure API key (needed for data ingestion only)
cp .env.example .env
# Edit .env with your Materials Project API key

# Run tests to verify setup
pytest tests/
```

## Coding Conventions

### Python Style

- Follow **PEP 8** naming conventions
- Use **f-strings** for string formatting
- Use **type hints** in all function definitions
- Maximum line length: 100 characters
- Use explicit imports (no `from module import *`)

### Notebook Structure

- Every code cell **must** be preceded by a markdown cell explaining what it does
- Code cells should be short and focused (max ~40 lines)
- Use `## Level 2` headers for the six pipeline stages
- Include inline comments for non-obvious logic

### Reproducibility

- Set `random_state=42` for all stochastic operations
- Use `train_test_split(X, y, test_size=0.2, random_state=42)`
- Cache downloaded data to `data/` directory
- Print DataFrame shapes after major transformations

### Error Handling

- Wrap API calls in `try-except` blocks with descriptive messages
- Use `ignore_errors=True` for featurization, then drop/report NaN rows
- Validate user input in prediction functions
- Never let exceptions crash silently

### Visualization

- Use seaborn style (`whitegrid` or `ticks`)
- Include axis labels and titles on **all** plots
- Call `plt.tight_layout()` before `plt.show()`
- Save figures to `figures/` directory
- Use colorblind-friendly palettes (e.g., `colorblind`, `viridis`)

### Model Training

- Always use `StandardScaler` on features
- Report R², MAE, and RMSE for every model
- Save trained models to `models/` using `joblib`

## Submitting Changes

### Commit Messages

Use clear, descriptive commit messages:

```
feat: add Gaussian Process regression model
fix: handle NaN values in electronegativity features
docs: add usage example for batch prediction
test: add property tests for model output range
refactor: extract featurization into standalone module
```

### Pull Request Checklist

Before submitting your PR, verify:

- [ ] Code follows the project's style conventions
- [ ] All existing tests pass (`pytest tests/`)
- [ ] New functionality includes appropriate tests
- [ ] Notebook cells run sequentially without errors
- [ ] Documentation is updated (README, docstrings)
- [ ] No API keys, credentials, or large data files are committed
- [ ] Figures are saved to `figures/` and display correctly

### PR Template

When you open a PR, fill out the template provided. Include:

- What the change does (1-2 sentences)
- Why it's needed
- How to test it
- Any breaking changes

## Code Review Process

1. A maintainer will review your PR within 3-5 days
2. Feedback may be provided as inline comments
3. Address feedback and push updates to the same branch
4. Once approved, the PR will be squash-merged

## Questions?

- Open a [Discussion](../../discussions) for general questions
- Open an [Issue](../../issues) for bugs or feature requests
- Tag `@maintainers` in your PR if you need help

---

Thank you for helping advance materials informatics!
