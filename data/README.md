# Dataset Documentation

## Dataset

**Name:** Energy Efficiency

**Source:** UCI Machine Learning Repository

**Authors:** A. Tsanas and A. Xifara (2012)

**DOI:** https://doi.org/10.24432/C51307

**Dataset URL:**
https://archive.ics.uci.edu/ml/machine-learning-databases/00242/ENB2012_data.xlsx

**Licence:** CC BY 4.0

## Description

The dataset contains 768 simulated building configurations. It records
eight building characteristics and two energy-load targets.

### Input features

| Feature | Description |
|---|---|
| X1 | Relative compactness |
| X2 | Surface area |
| X3 | Wall area |
| X4 | Roof area |
| X5 | Overall height |
| X6 | Orientation |
| X7 | Glazing area |
| X8 | Glazing area distribution |

### Prediction targets

| Target | Description |
|---|---|
| Y1 | Heating load |
| Y2 | Cooling load |

## Data organisation

- `raw/ENB2012_data.xlsx`: Original downloaded dataset.
- `processed/regression_data.npz`: Prepared training and test arrays,
  standardisation statistics, split indices, and normal-equation matrices.
- `processed/regression_coefficients.npz`: Estimated regression coefficients.
- `processed/model_evaluation.npz`: Saved model evaluation results.

## Data preparation

I inspected the dataset for missing values and duplicate observations.
The dataset contained no missing values or duplicate rows.

I identified an exact dependency among the original input variables:

`X2 = X3 + 2*X4`

I therefore excluded X2 from the regression design matrix to obtain a
full-column-rank system.

I standardised the retained input features using training-set means and
standard deviations. I applied the same training statistics to the test set
to avoid information leakage.

## Licence and attribution

The dataset is distributed under the Creative Commons Attribution 4.0
International licence (CC BY 4.0).

Please retain attribution to the original dataset authors when reusing
the data.

Citation:

Tsanas, A. and Xifara, A. (2012). Energy efficiency. UCI Machine Learning
Repository. https://doi.org/10.24432/C51307

## Important limitation

The observations represent simulated building configurations rather than
measurements collected from occupied buildings. Model performance on this
dataset should not be interpreted as proof of predictive performance on
real-world buildings.
