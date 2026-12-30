# Student Performance Predictor

A Streamlit application that estimates a student's final mathematics grade (`G3`, on a 0–20 scale) from background, family, study, and lifestyle information in the UCI Student Performance dataset.

> **Responsible use:** This is a small, historical Portuguese dataset and an educational demonstration, not a validated decision tool. Predictions are estimates, not guarantees. The dataset does not identify when every input was collected, so the intended “start-of-year” use must be validated before relying on it.

## Problem statement

Can a model estimate a student's final mathematics grade using candidate inputs that do not include earlier period grades? The project predicts `G3` from 29 candidate features and excludes `G1`, `G2`, and `absences`. Excluding these fields avoids using earlier grades and attendance that would not be available for the defined prediction point; however, the source does not establish that all remaining features are available at that time.

## Features

- Interactive Streamlit dashboard with Overview, Student Prediction, Model Insights, Dataset Overview, and About Project sections.
- One-row prediction form that retains the original dataset values behind its display labels.
- Input-schema and dataset validation.
- Cross-validated comparison of five regression models and a separate held-out evaluation.
- Saved scikit-learn preprocessing-and-model pipeline, with evaluation results displayed by the app.
- No API keys, credentials, or external services are required.

## Technology stack

- Python
- Streamlit
- pandas
- scikit-learn
- joblib
- Python `unittest` for focused workflow tests

The notebook under `notebooks/` is an unimplemented exploration template. Model training and evaluation are implemented in `src/`; Jupyter is not required to run the app.

## Dataset and citation

This project uses the **Mathematics** file (`student-mat.csv`) from the [UCI Student Performance dataset](https://doi.org/10.24432/C5TG7T). It contains 395 student records. The dataset is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/); retain attribution and the license when redistributing it.

Suggested dataset citation:

> Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T

Related publication:

> Cortez, P., & Silva, A. M. G. (2008). *Using Data Mining to Predict Secondary School Student Performance*. Proceedings of the 5th Annual Future Business Technology Conference (FUBUTEC 2008).

The bundled CSV is semicolon-separated. `G3` is the target; the project uses 29 candidate inputs and excludes `G1`, `G2`, and `absences`. The original dataset documentation describes `failures` differently from its observed CSV values (0–3); preprocessing follows the observed values. See [`data/README.md`](data/README.md) for the bundled data files and attribution note.

The dataset has student-level demographic and lifestyle attributes, even though it does not contain direct name or contact fields. Do not add private student records to this public repository.

## Machine-learning workflow

1. Load and validate the source CSV and target grades.
2. Select the 29 candidate inputs and `G3`; exclude `G1`, `G2`, and `absences`.
3. Split records into training and held-out test sets (80/20, random state 42).
4. Compare Linear Regression, Ridge Regression, Random Forest, Gradient Boosting, and Extra Trees using shuffled 5-fold cross-validation on the training partition. Select the lowest mean cross-validation MAE.
5. Fit the selected pipeline on the training partition and calculate held-out MAE, RMSE, and R².
6. Refit the selected pipeline on all records for the saved inference artifact. The published test metrics remain those from the held-out evaluation.

Preprocessing is part of the scikit-learn pipeline: categorical values are imputed and one-hot encoded; ordinal values use explicit category order and a dedicated unknown-value code; and `age` is median-imputed and standardized. Preprocessing is fitted within each training fold during model comparison.

## Model evaluation

The saved evaluation report (`models/model_metadata.json`) records the results for the current 80/20 split:

| Metric | Held-out result | Interpretation |
| --- | ---: | --- |
| MAE | 3.37 | Mean absolute error, in grade points |
| RMSE | 4.21 | Root mean squared error, in grade points |
| R² | 0.137 | Fraction of held-out target variation explained |

Gradient Boosting was selected, with a mean 5-fold training-partition CV MAE of **3.25**. These are results from one small held-out split, not evidence of performance on other schools, populations, or future cohorts. The app also shows the model comparison and held-out predictions from the saved metadata.

## Project structure

```text
Student Performance Predictor/
├── app.py
├── data/
│   ├── README.md
│   └── student+performance/
│       └── student/
│           ├── student-mat.csv
│           └── student.txt
├── models/
│   ├── model_metadata.json
│   ├── student_performance_pipeline.joblib
│   └── student_performance_model.pkl  # Preserved legacy artifact; not used by the app
├── notebooks/
│   └── model_training.ipynb            # Exploration template, not the training workflow
├── requirements.txt
├── src/
│   ├── evaluation.py
│   ├── prediction.py
│   ├── preprocessing.py
│   ├── presentation.py
│   └── train.py
└── tests/
    └── test_workflow.py
```

The redundant Portuguese-course CSV, source ZIP archives, and R merge script are not needed by this application and are excluded by `.gitignore`. The math CSV, model pipeline, legacy model file, and evaluation metadata are small enough to include and are required or intentionally preserved.

## Installation and execution (Windows PowerShell)

From the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.train
streamlit run app.py
```

The training command reads the bundled math CSV and creates or replaces `models/student_performance_pipeline.joblib` and `models/model_metadata.json`. It does not replace the preserved `student_performance_model.pkl`. The Streamlit app loads the pipeline, dataset, and metadata from their project-relative locations.

Run the automated tests in a second activated terminal:

```powershell
python -m unittest discover -s tests -v
```

The listed requirements are sufficient for the application, training workflow, and tests. The notebook template is not executable modeling code and does not add a Jupyter dependency.

## Screenshots

No screenshots are currently included. After launching the app, capture the Overview and Student Prediction sections and add them under `screenshots/`; link the images here when they are available.

## Limitations and future improvements

- The dataset has only 395 Mathematics records from two schools in Portugal; it may not generalize to other schools, countries, or current student populations.
- The source does not document the collection time for every feature, so “start-of-year” availability is an assumption that must be checked.
- The reported metrics come from one random holdout split; there is no external, temporal, or subgroup validation.
- The model estimates associations in historical data. Feature importance is not causal evidence, and the prediction is not a confidence interval or a guarantee.
- Student and household attributes can be sensitive. Use the public sample responsibly and do not use predictions as a substitute for educator judgment.

Potential next steps include external and subgroup evaluation, uncertainty estimates, a clearer assessment of feature availability and fairness, and adding representative screenshots.
