# Results and Reports

This directory contains the figures and reports generated during the
building-energy regression experiment.

## Figures

The `figures/` directory contains eight diagnostic plots:

- Actual versus predicted heating load.
- Heating-load residual plot.
- Grouped mean heating-load residuals.
- Grouped heating-load residual spread.
- Actual versus predicted cooling load.
- Cooling-load residual plot.
- Grouped mean cooling-load residuals.
- Grouped cooling-load residual spread.

## Reports

- `model_performance.csv`: Original training and test performance.
- `notebook_model_performance.csv`: Performance reproduced by the notebook.
- `notebook_residual_summary.csv`: Notebook residual statistics.
- `residual_pattern_analysis.csv`: Grouped residual analysis.
- `experiment_summary.txt`: Experiment summary.

The notebook-generated performance report should agree with the
original experiment report.

These results describe evaluation on the UCI Energy Efficiency dataset.
They are not validation on occupied real-world buildings.

## Directory organisation

- `figures/` contains the eight generated diagnostic figures.
- `reports/` contains CSV performance metrics, residual analyses, and the experiment summary.
