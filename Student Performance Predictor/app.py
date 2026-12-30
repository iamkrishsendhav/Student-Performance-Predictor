"""Streamlit dashboard for the UCI Student Performance mathematics dataset."""

import json

import pandas as pd
import streamlit as st

from src.prediction import DEFAULT_MODEL_PATH, load_model, predict_grade
from src.preprocessing import (
    DEFAULT_DATASET_PATH,
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    TARGET_COLUMN,
    load_dataset,
)
from src.presentation import (
    DEFAULT_VALUES,
    DISPLAY_OPTIONS,
    FIELD_GROUPS,
    FIELD_HELP,
    FIELD_LABELS,
    display_option,
)

METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
NAVIGATION = (
    "Overview",
    "Student Prediction",
    "Model Insights",
    "Dataset Overview",
    "About Project",
)
PAGE_INTROS = {
    "Overview": "A transparent, early-year estimate of final mathematics performance.",
    "Student Prediction": "Enter information expected to be available at the start of the year.",
    "Model Insights": "Review measured cross-validation and held-out evaluation results.",
    "Dataset Overview": "Understand the original data and its important limitations.",
    "About Project": "Project methodology, intended use, and responsible interpretation.",
}

st.set_page_config(
    page_title="Student Performance Predictor",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #172b4d;
        --muted: #62748a;
        --line: #e4eaf1;
        --surface: #ffffff;
        --canvas: #f5f7fa;
        --accent: #146c72;
        --accent-soft: #e6f3f2;
    }
    .stApp {background: var(--canvas);}
    .block-container {max-width: 1320px; padding: 4rem 2.5rem 3rem;}
    [data-testid="stSidebar"] {
        background: #10243d;
        border-right: 1px solid #203955;
    }
    [data-testid="stSidebar"] * {color: #eef4fa;}
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        border-radius: 8px;
        padding: 0.35rem 0.5rem;
    }
    h1, h2, h3, h4 {color: var(--ink);}
    .page-kicker {
        color: var(--accent);
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        line-height: 1.35;
        margin: 0 0 0.5rem;
        text-transform: uppercase;
    }
    [data-testid="stLayoutWrapper"]:has(> .st-key-page_header) {
        position: sticky;
        top: 3.75rem;
        z-index: 10;
    }
    .st-key-page_header {
        background: var(--canvas);
        padding: 0.5rem 0 0.75rem;
    }
    .st-key-page_header h1 {
        line-height: 1.2;
        margin-block: 0 0.4rem;
        overflow-wrap: anywhere;
    }
    .page-intro {
        color: var(--muted);
        font-size: 1.02rem;
        line-height: 1.5;
        margin: 0.25rem 0 0;
    }
    .section-note {color: var(--muted); font-size: 0.9rem;}
    .result-card {
        background: linear-gradient(120deg, #10243d, #174c5b);
        border: 1px solid #2d6470;
        border-radius: 16px;
        color: #f5fbff;
        padding: 1.5rem 1.75rem;
    }
    .result-label {color: #c9dde7; font-size: 0.9rem; font-weight: 600;}
    .result-value {font-size: 2.6rem; font-weight: 750; line-height: 1.2; margin-top: 0.4rem;}
    .result-value span {font-size: 1.15rem; font-weight: 500; color: #c9dde7;}
    .result-copy {color: #d7e5ec; margin-bottom: 0; margin-top: 0.55rem;}
    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: 0.9rem 1rem;
    }
    [data-testid="stForm"] {
        background: transparent;
        border: 0;
        padding: 0;
    }
    @media (max-width: 768px) {
        .block-container {padding: 4rem 1rem 2rem;}
    }
    @media (max-width: 736px) {
        [data-testid="stSidebar"][aria-expanded="true"] {
            width: min(16rem, 36vw) !important;
            min-width: min(16rem, 36vw) !important;
        }
        [data-testid="stSidebar"][aria-expanded="true"] + div [data-testid="stMain"] {
            left: min(16rem, 36vw);
            width: calc(100% - min(16rem, 36vw));
        }
        [data-testid="stSidebar"][aria-expanded="false"] + div [data-testid="stMain"] {
            left: 0;
            width: 100%;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():
    """Cache the saved preprocessing-and-estimator pipeline."""
    return load_model()


@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    """Load and cache the validated dataset for non-identifying summaries."""
    return load_dataset()


def read_metadata() -> dict:
    """Read the measured results created by the existing training workflow."""
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"Evaluation metadata was not found: {METADATA_PATH}")
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


with st.sidebar:
    st.markdown("## Student Performance")
    st.caption("Early mathematics prediction")
    st.divider()
    selected_page = st.radio(
        "Application sections",
        NAVIGATION,
        label_visibility="collapsed",
        key="application_section",
    )
    st.divider()
    st.caption("Target: G3 final mathematics grade")
    st.caption("Excluded: G1, G2, absences")

with st.container(key="page_header"):
    st.markdown(
        '<p class="page-kicker">UCI STUDENT PERFORMANCE</p>',
        unsafe_allow_html=True,
    )
    st.title(selected_page)
    st.markdown(
        f'<p class="page-intro">{PAGE_INTROS[selected_page]}</p>',
        unsafe_allow_html=True,
    )

model = None
model_error = None
try:
    model = get_model()
except (FileNotFoundError, ValueError) as error:
    model_error = str(error)

metadata = None
metadata_error = None
try:
    metadata = read_metadata()
except FileNotFoundError as error:
    metadata_error = str(error)

dataset = None
dataset_error = None
try:
    dataset = get_dataset()
except (FileNotFoundError, ValueError, OSError) as error:
    dataset_error = str(error)

if selected_page == "Overview":
    if model is None:
        st.warning(
            "The saved model pipeline could not be loaded. "
            f"Details: {model_error}"
        )
    if dataset is None:
        st.error(f"Dataset overview is unavailable: {dataset_error}")

    with st.container(border=True):
        st.markdown("#### Project at a glance")
        first_row = st.columns(4)
        first_row[0].metric(
            "Dataset records",
            f"{len(dataset):,}" if dataset is not None else "Unavailable",
        )
        first_row[1].metric("Candidate inputs", len(FEATURE_COLUMNS))
        first_row[2].metric("Prediction target", TARGET_COLUMN)
        first_row[3].metric(
            "Selected model",
            metadata["model_name"] if metadata is not None else "Not evaluated",
        )

    st.subheader("A simple workflow")
    workflow_columns = st.columns(3)
    workflow_columns[0].markdown(
        "**1. Enter start-of-year details**  \n"
        "Use the student and household information in the prediction form."
    )
    workflow_columns[1].markdown(
        "**2. Review the estimate**  \n"
        "The saved pipeline estimates a final grade on the source scale of 0-20."
    )
    workflow_columns[2].markdown(
        "**3. Understand the limits**  \n"
        "This is a small Portuguese dataset, not a validated Indian-student model."
    )

    if metadata is not None:
        metrics = metadata["test_metrics"]
        st.caption(
            "Held-out results: "
            f"MAE {metrics['mae']:.2f} | RMSE {metrics['rmse']:.2f} | "
            f"R-squared {metrics['r2']:.3f}. See Model Insights for context."
        )
    st.info(
        "The dataset does not record when every feature was collected. "
        "Confirm that all selected inputs are available at the intended "
        "beginning-of-year prediction time."
    )

elif selected_page == "Student Prediction":
    st.markdown(
        '<p class="section-note">The display labels are for readability. '
        "The form sends the original dataset values to the saved pipeline.</p>",
        unsafe_allow_html=True,
    )
    form_values = {}
    with st.form("student_prediction_form"):
        for group_name, fields in FIELD_GROUPS:
            with st.container(border=True):
                st.markdown(f"#### {group_name}")
                columns = st.columns(2)
                for position, feature in enumerate(fields):
                    with columns[position % 2]:
                        if feature == "age":
                            form_values[feature] = st.number_input(
                                FIELD_LABELS[feature],
                                min_value=15,
                                max_value=22,
                                value=int(DEFAULT_VALUES[feature]),
                                step=1,
                                help=FIELD_HELP[feature],
                                key=f"input_{feature}",
                            )
                        else:
                            original_values = list(DISPLAY_OPTIONS[feature])
                            form_values[feature] = st.selectbox(
                                FIELD_LABELS[feature],
                                options=original_values,
                                index=original_values.index(DEFAULT_VALUES[feature]),
                                format_func=lambda value, name=feature: display_option(
                                    name, value
                                ),
                                help=FIELD_HELP[feature],
                                key=f"input_{feature}",
                            )
        submitted = st.form_submit_button(
            "Generate grade estimate",
            type="primary",
            width="stretch",
        )

    if submitted:
        if model is None:
            st.error(
                "Prediction is unavailable because the saved model could not be "
                f"loaded. Details: {model_error}"
            )
        else:
            student = pd.DataFrame([form_values], columns=FEATURE_COLUMNS)
            try:
                prediction = predict_grade(model, student)
            except ValueError as error:
                st.error(f"Could not generate an estimate: {error}")
            else:
                st.markdown(
                    f"""
                    <div class="result-card">
                      <div class="result-label">Estimated final mathematics grade</div>
                      <div class="result-value">{prediction:.1f}<span> / 20</span></div>
                      <p class="result-copy">This is the model's point estimate on
                      the original dataset grade scale.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption(
                    "This estimate has no confidence percentage and is not a "
                    "guarantee of a student's academic result."
                )

elif selected_page == "Model Insights":
    st.subheader("Evaluation summary")
    if metadata is None:
        st.info(
            "No saved evaluation report is available. Model metrics and charts "
            "are not fabricated."
        )
    else:
        metrics = metadata["test_metrics"]
        st.markdown(
            f"Selected model: **{metadata['model_name']}**  \n"
            f"Evaluation used {metadata['test_rows']} held-out records; "
            f"cross-validation used the training partition."
        )
        metric_columns = st.columns(3)
        metric_columns[0].metric("Holdout MAE", f"{metrics['mae']:.2f}")
        metric_columns[1].metric("Holdout RMSE", f"{metrics['rmse']:.2f}")
        metric_columns[2].metric("Holdout R-squared", f"{metrics['r2']:.3f}")
        explanation_columns = st.columns(3)
        explanation_columns[0].caption(
            "MAE: average absolute difference between predicted and actual "
            "grades; lower is better."
        )
        explanation_columns[1].caption(
            "RMSE: error measure that penalizes larger mistakes more strongly; "
            "lower is better."
        )
        explanation_columns[2].caption(
            "R-squared: how much target variation is explained by the model; "
            "higher is generally better and it can be negative."
        )

        cross_validation = pd.DataFrame.from_dict(
            metadata["cross_validation"],
            orient="index",
        )
        cross_validation.index.name = "Model"
        cross_validation = cross_validation.sort_values("mean_mae")
        st.subheader("Model comparison - cross-validation")
        st.caption(
            "Mean absolute error across the same five training folds; "
            "lower scores indicate smaller average errors."
        )
        st.bar_chart(cross_validation["mean_mae"])
        st.dataframe(
            cross_validation.rename(
                columns={
                    "mean_mae": "Mean CV MAE",
                    "std_mae": "CV MAE standard deviation",
                }
            ),
            width="stretch",
        )

        holdout = pd.DataFrame(metadata["holdout_predictions"])
        if {"actual", "predicted"}.issubset(holdout.columns):
            st.subheader("Held-out predictions")
            st.caption(
                "Each point uses actual and predicted values saved from the "
                "held-out test split, not training predictions."
            )
            st.scatter_chart(holdout, x="actual", y="predicted")
            holdout["residual"] = holdout["actual"] - holdout["predicted"]
            st.markdown("**Residuals by actual grade**")
            st.scatter_chart(holdout, x="actual", y="residual")

        feature_importance = metadata.get("feature_importance")
        if feature_importance:
            importance_frame = (
                pd.DataFrame(feature_importance)
                .sort_values("importance", ascending=False)
                .head(12)
                .set_index("feature")
            )
            st.subheader("Feature importance")
            st.caption(
                "The saved tree model's importances are aligned with the "
                "preprocessor's transformed feature names. Importance is not "
                "evidence of cause or effect."
            )
            st.bar_chart(importance_frame["importance"])
        else:
            st.info(
                "The selected model does not expose a supported feature-importance "
                "measure, so no importance chart is shown."
            )

elif selected_page == "Dataset Overview":
    if dataset is None:
        st.error(f"Dataset could not be loaded: {dataset_error}")
    else:
        summary_columns = st.columns(4)
        summary_columns[0].metric("Records", f"{len(dataset):,}")
        summary_columns[1].metric("Candidate inputs", len(FEATURE_COLUMNS))
        summary_columns[2].metric("Target", TARGET_COLUMN)
        summary_columns[3].metric(
            "Missing candidate values",
            int(dataset.loc[:, FEATURE_COLUMNS].isna().sum().sum()),
        )

        st.subheader("Dataset facts")
        fact_columns = st.columns(2)
        with fact_columns[0]:
            st.markdown(
                "- **Dataset:** UCI Student Performance Dataset (Math course)\n"
                "- **Original country:** Portugal\n"
                "- **School codes:** `GP` and `MS`\n"
                "- **Target:** `G3`, final mathematics grade (0-20)"
            )
        with fact_columns[1]:
            st.markdown(
                "- **Candidate prediction inputs:** 29\n"
                "- **Excluded:** `G1`, `G2`, and `absences`\n"
                "- **Original values:** retained for model inference\n"
                "- **Raw student rows:** not displayed in this app"
            )

        st.subheader("Final-grade distribution")
        st.bar_chart(dataset[TARGET_COLUMN].value_counts().sort_index())

        st.warning(
            "This is the original Portuguese school dataset; it has not been "
            "converted into Indian student records. Friendly labels only change "
            "the presentation, not the underlying dataset values. The model has "
            "not been specifically trained or validated on Indian students."
        )
        st.info(
            "The source does not record when every feature was collected. "
            "Confirm that each feature is available at the intended start-of-year "
            "prediction point before using it in practice."
        )

elif selected_page == "About Project":
    st.subheader("Purpose and responsible use")
    st.write(
        "This project demonstrates a regression workflow that estimates the "
        "final mathematics grade (G3) from 29 candidate background and lifestyle "
        "features."
    )
    st.write(
        "The saved scikit-learn pipeline contains the fitted preprocessing "
        "transformations and estimator, so inference uses the same feature "
        "handling as training."
    )
    st.write(
        "G1, G2, and absences are excluded because they are not available at the "
        "defined beginning-of-year prediction time."
    )
    st.warning(
        "The dataset is small and historical, represents schools in Portugal, "
        "and does not establish feature collection timing. Predictions are "
        "estimates, not guarantees or a substitute for educational judgment."
    )
    st.caption(f"Dataset location: {DEFAULT_DATASET_PATH}")
    st.caption(f"Model artifact: {DEFAULT_MODEL_PATH}")
