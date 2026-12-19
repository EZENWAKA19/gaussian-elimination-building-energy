# Project 01 — Development Checkpoint Log

**Project:** Gaussian Elimination for Building Energy Analysis  
**Date:** 2026-12-19  
**Status:** Experimental implementation and evaluation completed; repository documentation and publication remain.

## Research question

Can I use Gaussian elimination to solve the linear equations
behind a multiple linear regression model and estimate the
heating and cooling loads of buildings from their physical
characteristics?

## Checkpoints

| Checkpoint | Work completed | Status |
|---|---|---|
| 01 | Created project directory structure and downloaded the UCI dataset. | Complete |
| 02 | Inspected dataset dimensions, columns, missing values, duplicates and summary statistics. | Complete |
| 03 | Examined feature relationships, correlations and design-matrix rank. | Complete |
| 04 | Used singular-value diagnostics to investigate exact feature dependency. | Complete |
| 05 | Verified the dependency X2 = X3 + 2*X4 and removed X2. | Complete |
| 06 | Prepared training and test regression systems and saved normal equations. | Complete |
| 07 | Implemented Gaussian elimination with partial pivoting and eight unit tests. | Complete |
| 08 | Executed unit tests: all eight passed. | Complete |
| 09 | Inspected solver interface and saved regression arrays. | Complete |
| 10 | Solved both regression systems and verified normal equations. | Complete |
| 11 | Evaluated training and test predictions using MAE, RMSE and R². | Complete |
| 12 | Generated actual-versus-predicted and residual figures. | Complete |
| 13 | Calculated residual distribution diagnostics. | Complete |
| 14 | Investigated residual behaviour across five prediction groups. | Complete |
| 15 | Generated grouped residual diagnostic figures. | Complete |
| 16 | Consolidated performance reports and permanent project log. | Complete |


| 17 | Audited required repository files and source structure. | Complete |
| 18 | Verified availability of required Python dependencies. | Complete |
| 19 | Reviewed solver tests and checked for prohibited scikit-learn imports. | Complete |
| 20 | Generated the reproducible project notebook. | Complete |
| 21–24 | Diagnosed and corrected notebook data-standardisation inconsistency. | Complete |
| 25 | Executed the complete notebook successfully with zero errors. | Complete |
| 26 | Verified notebook results against the original experiment. | Complete |
| 27–28 | Audited generated figures and experiment reports. | Complete |
| 29 | Created dataset attribution and documentation. | Complete |
| 30A | Created the main project README. | Complete |
| 30B | Created licence, dependency list, ignore rules and results documentation. | Complete |
| 31 | Audited documentation and identified three consistency issues. | Complete |
| 31B | Corrected notebook references, results documentation and checkpoint status. | Complete |

## Dataset and split

- Total observations: 768
- Training observations: 614
- Test observations: 154
- Features: X1, X3, X4, X5, X6, X7, X8
- Targets: Y1, Y2
- Split random seed: 42

## Test-set performance

| Target   | Dataset   |     MAE |    RMSE |       R2 |
|:---------|:----------|--------:|--------:|---------:|
| Y1       | Test      | 1.92256 | 2.78942 | 0.927018 |
| Y2       | Test      | 2.03238 | 2.82356 | 0.914114 |

## Numerical verification

- Normal equation maximum absolute residual: approximately 1.82e-12.
- Unit tests: 8 passed, 0 failures, 0 errors, 0 skipped.
- Original feature dependency was verified exactly.
- Revised design matrix had full column rank.

## Key experimental observation

Grouped residual diagnostics suggest that residual variability increases at higher predicted loads, particularly for cooling load. This is a possible heteroscedasticity pattern, not a formal statistical confirmation.

## Remaining work

1. Inspect and complete the Jupyter notebook.
2. Finalize README, dataset attribution and project documentation.
3. Review source code, tests and repository structure.
4. Run final reproducibility and file-integrity checks.
5. Create and verify a ZIP backup.
6. Publish the repository to GitHub and verify the remote contents.

## Stages 17–30

| Stage | Activity | Status |
|---|---|---|
| 17–19 | Source and structure review | Completed |
| 20 | Notebook generation | Completed |
| 21–24 | Notebook debugging and correction | Completed |
| 25 | Full notebook execution | Completed; 0 errors |
| 26 | Performance reproduction verification | Completed |
| 27–28 | Figures and reports inventory | Completed |
| 29 | Dataset documentation | Created; pending audit |
| 30A | Main README | Created |
| 30B | Repository documentation | Created |
