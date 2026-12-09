# TabularRobustness

An empirical study of gradient boosting and deep learning robustness on tabular data.

## Overview

TabularRobustness investigates the performance and robustness of machine learning models under controlled changes in data quality, training conditions, and feature distributions.

The project focuses on CatBoost and compares it with other gradient boosting algorithms and neural network architectures.

## Models

- [ ] Logistic Regression
- [ ] CatBoost
- [ ] XGBoost
- [ ] LightGBM
- [ ] Multilayer Perceptron (MLP)
- [ ] FT-Transformer
- [ ] TabM

## Research Directions

- Training dataset size
- Missing values
- Feature noise
- Label noise
- Class imbalance
- High-cardinality categorical features
- Distribution shift
- Categorical feature encoding
- Ordered Boosting
- Computational efficiency

## Technology Stack

Python, CatBoost, PyTorch, Scikit-learn, XGBoost, LightGBM, NumPy, Pandas, SciPy, Matplotlib, Seaborn.

## Installation

The project uses Python 3.12.6.

```bash
python -m venv .venv
```

Activate the virtual environment and install PyTorch according to the official installation instructions for your platform.

```bash
python -m pip install -r requirements.txt
```

## Project Status

Under active development. Experimental results, methodology, and conclusions will be added as the research progresses.