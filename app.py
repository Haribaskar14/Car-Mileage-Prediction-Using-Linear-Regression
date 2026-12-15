"""Car Mileage Prediction Dashboard using Streamlit and Linear Regression."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

from model import (
    DATASET_PATH,
    FEATURE_COLUMNS,
    DatasetInfo,
    TrainedModelResult,
    load_and_prepare_data,
    predict_mpg,
    train_mpg_model,
)

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Car Mileage Prediction Dashboard",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Antigravity Dark Palette Constants
# ---------------------------------------------------------------------------
PALETTE = {
    "bg": "#0B0E14",
    "sidebar": "#111622",
    "card": "#161B26",
    "card_alt": "#1C2333",
    "border": "#263044",
    "accent": "#5B8CFF",
    "accent_hover": "#4374F5",
    "cyan": "#38BDF8",
    "violet": "#8B5CF6",
    "text": "#F1F5F9",
    "muted_text": "#94A3B8",
    "subtle_text": "#CBD5E1",
}


def inject_custom_css() -> None:
    """Apply Antigravity dark styling across cards, sidebar, inputs, and buttons."""
    st.markdown(
        f"""
        <style>
        /* Global canvas & typography */
        .stApp {{
            background-color: {PALETTE["bg"]};
            color: {PALETTE["text"]};
            font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif;
        }}

        /* Top header bar blend */
        header[data-testid="stHeader"] {{
            background-color: rgba(11, 14, 20, 0.85);
            backdrop-filter: blur(8px);
        }}

        /* Sidebar surface */
        [data-testid="stSidebar"] {{
            background-color: {PALETTE["sidebar"]};
            border-right: 1px solid {PALETTE["border"]};
        }}

        [data-testid="stSidebar"] * {{
            color: {PALETTE["text"]};
        }}

        /* Main container spacing */
        .block-container {{
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1220px;
        }}

        /* Inline code styling */
        code {{
            background-color: {PALETTE["card_alt"]};
            color: {PALETTE["cyan"]};
            padding: 0.12rem 0.38rem;
            border-radius: 5px;
            border: 1px solid {PALETTE["border"]};
            font-size: 0.88em;
        }}

        /* Hero / Section Header */
        .hero-card {{
            background: linear-gradient(135deg, {PALETTE["card"]} 0%, #121826 60%, #172036 100%);
            border: 1px solid {PALETTE["border"]};
            border-left: 5px solid {PALETTE["accent"]};
            border-radius: 14px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 8px 28px rgba(0, 0, 0, 0.38);
        }}

        .hero-eyebrow {{
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.11em;
            text-transform: uppercase;
            color: {PALETTE["cyan"]};
            margin-bottom: 0.35rem;
        }}

        .hero-title {{
            font-size: 2rem;
            font-weight: 700;
            color: {PALETTE["text"]};
            margin: 0 0 0.4rem 0;
            line-height: 1.2;
        }}

        .hero-subtitle {{
            font-size: 0.98rem;
            color: {PALETTE["muted_text"]};
            margin: 0;
            line-height: 1.55;
        }}

        /* KPI Metric Cards */
        .kpi-card {{
            background-color: {PALETTE["card"]};
            border: 1px solid {PALETTE["border"]};
            border-top: 3px solid {PALETTE["accent"]};
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.28);
            height: 100%;
        }}

        .kpi-card-secondary {{
            border-top-color: {PALETTE["cyan"]};
        }}

        .kpi-label {{
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: {PALETTE["muted_text"]};
            margin-bottom: 0.4rem;
        }}

        .kpi-value {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {PALETTE["text"]};
            line-height: 1.2;
            margin-bottom: 0.25rem;
        }}

        .kpi-caption {{
            font-size: 0.82rem;
            color: {PALETTE["subtle_text"]};
        }}

        /* Surface Cards */
        .surface-card {{
            background-color: {PALETTE["card"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 14px;
            padding: 1.35rem 1.5rem;
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.26);
            margin-bottom: 1.25rem;
        }}

        .section-heading {{
            font-size: 1.25rem;
            font-weight: 700;
            color: {PALETTE["text"]};
            margin: 0.5rem 0 0.25rem 0;
        }}

        .section-desc {{
            font-size: 0.92rem;
            color: {PALETTE["muted_text"]};
            margin-bottom: 1rem;
        }}

        /* Sidebar Info Card */
        .sidebar-card {{
            background-color: {PALETTE["card"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 10px;
            padding: 0.95rem 1rem;
            margin-top: 0.85rem;
            font-size: 0.85rem;
            line-height: 1.65;
        }}

        .sidebar-card-title {{
            font-weight: 700;
            color: {PALETTE["cyan"]};
            margin-bottom: 0.45rem;
            font-size: 0.88rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }}

        /* Prominent Prediction Result Card */
        .prediction-card {{
            background: linear-gradient(145deg, {PALETTE["card"]} 0%, #151F33 100%);
            border: 1.5px solid {PALETTE["accent"]};
            border-radius: 16px;
            padding: 1.75rem 1.5rem;
            text-align: center;
            box-shadow: 0 10px 30px rgba(91, 140, 255, 0.16);
        }}

        .prediction-eyebrow {{
            font-size: 0.8rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: {PALETTE["cyan"]};
            margin-bottom: 0.5rem;
        }}

        .prediction-value {{
            font-size: 3.15rem;
            font-weight: 800;
            color: {PALETTE["text"]};
            line-height: 1.1;
            margin-bottom: 0.3rem;
        }}

        .prediction-unit {{
            font-size: 1rem;
            font-weight: 600;
            color: {PALETTE["subtle_text"]};
            margin-bottom: 0.9rem;
        }}

        .prediction-badge {{
            display: inline-block;
            background-color: rgba(91, 140, 255, 0.16);
            border: 1px solid rgba(91, 140, 255, 0.45);
            color: {PALETTE["cyan"]};
            padding: 0.35rem 0.9rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
        }}

        /* Primary Button */
        div.stButton > button[kind="primary"],
        div.stFormSubmitButton > button {{
            background: linear-gradient(90deg, {PALETTE["accent"]} 0%, #4C7AF7 100%);
            color: #FFFFFF;
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 10px;
            padding: 0.65rem 1.25rem;
            font-weight: 700;
            font-size: 1rem;
            transition: filter 0.2s ease, transform 0.1s ease;
        }}

        div.stButton > button[kind="primary"]:hover,
        div.stFormSubmitButton > button:hover {{
            background: linear-gradient(90deg, {PALETTE["accent_hover"]} 0%, #3B68E8 100%);
            color: #FFFFFF;
            filter: brightness(1.06);
        }}

        /* Form container */
        [data-testid="stForm"] {{
            background-color: {PALETTE["card"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 14px;
            padding: 1.25rem;
        }}

        /* Dataframes & tables */
        [data-testid="stDataFrame"] {{
            background-color: {PALETTE["card"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 10px;
            padding: 0.25rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def get_dataset() -> tuple[pd.DataFrame, DatasetInfo]:
    """Load and clean auto-mpg.csv automatically from the project directory."""
    return load_and_prepare_data(DATASET_PATH)


@st.cache_resource(show_spinner=False)
def get_trained_model(df: pd.DataFrame) -> TrainedModelResult:
    """Train and cache the Linear Regression model on the cleaned dataset."""
    return train_mpg_model(df)


def render_kpi_card(
    label: str, value: str, caption: str, secondary_accent: bool = False
) -> None:
    """Render a styled KPI metric card."""
    accent_class = "kpi-card kpi-card-secondary" if secondary_accent else "kpi-card"
    st.markdown(
        f"""
        <div class="{accent_class}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_matplotlib_axis(ax: plt.Axes) -> None:
    """Apply consistent Antigravity dark theme styling to a Matplotlib axis."""
    ax.set_facecolor(PALETTE["card"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["border"])
    ax.spines["bottom"].set_color(PALETTE["border"])
    ax.tick_params(colors=PALETTE["subtle_text"], labelsize=9)
    ax.xaxis.label.set_color(PALETTE["text"])
    ax.yaxis.label.set_color(PALETTE["text"])
    ax.title.set_color(PALETTE["text"])
    ax.grid(axis="y", linestyle="--", linewidth=0.6, color=PALETTE["border"], alpha=0.85)


def render_overview(df: pd.DataFrame, info: DatasetInfo) -> None:
    """Render Section A: Dashboard Overview."""
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-eyebrow">Predictive Analytics • Auto MPG Dataset</div>
            <h1 class="hero-title">Car Mileage Prediction Dashboard</h1>
            <p class="hero-subtitle">
                An interactive machine learning dashboard that explores vehicle engineering
                specifications and predicts fuel efficiency (Miles Per Gallon) using a
                Scikit-learn Linear Regression model trained automatically on startup.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4, gap="medium")
    with col1:
        render_kpi_card(
            "Dataset Records",
            f"{info.cleaned_rows:,}",
            f"{info.raw_rows:,} raw • {info.dropped_rows} missing dropped",
        )
    with col2:
        render_kpi_card(
            "Input Features",
            f"{info.feature_count}",
            "7 vehicle specification variables",
            secondary_accent=True,
        )
    with col3:
        render_kpi_card(
            "Selected Algorithm",
            "Linear Regression",
            "80% Train / 20% Test (seed=42)",
        )
    with col4:
        render_kpi_card(
            "Average Fuel Economy",
            f"{df['mpg'].mean():.1f} MPG",
            f"Range: {df['mpg'].min():.1f} – {df['mpg'].max():.1f} MPG",
            secondary_accent=True,
        )

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

    st.markdown('<div class="section-heading">Dataset Preview</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-desc">Automatically loaded and cleaned records from <code>auto-mpg.csv</code>.</div>',
        unsafe_allow_html=True,
    )

    preview_rows = st.slider(
        "Number of rows to preview",
        min_value=5,
        max_value=min(50, len(df)),
        value=10,
        step=5,
    )
    st.dataframe(df.head(preview_rows), width="stretch", hide_index=True)

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        st.markdown(
            """
            <div class="surface-card">
                <div class="kpi-label">Input Features (X)</div>
                <p style="margin: 0.4rem 0 0 0; font-size: 0.92rem; line-height: 1.6; color: #CBD5E1;">
                    <strong style="color: #F1F5F9;">cylinders</strong>,
                    <strong style="color: #F1F5F9;">displacement</strong>,
                    <strong style="color: #F1F5F9;">horsepower</strong>,
                    <strong style="color: #F1F5F9;">weight</strong>,
                    <strong style="color: #F1F5F9;">acceleration</strong>,
                    <strong style="color: #F1F5F9;">model year</strong>,
                    and <strong style="color: #F1F5F9;">origin</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_right:
        st.markdown(
            """
            <div class="surface-card">
                <div class="kpi-label">Target Variable (y) & Preprocessing</div>
                <p style="margin: 0.4rem 0 0 0; font-size: 0.92rem; line-height: 1.6; color: #CBD5E1;">
                    Target: <strong style="color: #F1F5F9;">mpg</strong> (Miles Per Gallon).
                    <code>horsepower</code> is coerced to numeric format and incomplete records
                    are removed prior to model training.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_eda(df: pd.DataFrame, info: DatasetInfo) -> None:
    """Render Section B: Exploratory Data Analysis."""
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-eyebrow">Data Understanding</div>
            <h1 class="hero-title">Exploratory Data Analysis</h1>
            <p class="hero-subtitle">
                Inspect dataset structure, summary statistics, feature distributions,
                and pairwise linear correlations across numeric attributes.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Dataset Info & Summary Statistics
    st.markdown('<div class="section-heading">Dataset Information & Summary Statistics</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="section-desc">Cleaned shape: <strong>{info.cleaned_rows} rows × {info.cleaned_cols} columns</strong> (after numeric conversion of <code>horsepower</code> and dropping {info.dropped_rows} rows with missing values).</div>',
        unsafe_allow_html=True,
    )

    info_tab1, info_tab2 = st.tabs(["Descriptive Statistics", "Column Schema & Types"])
    with info_tab1:
        desc_df = df.describe().T[["count", "mean", "std", "min", "50%", "max"]].rename(
            columns={"50%": "median"}
        )
        st.dataframe(desc_df.round(2), width="stretch")

    with info_tab2:
        schema_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Data Type": [str(dtype) for dtype in df.dtypes],
                "Non-Null Count": [int(df[col].notna().sum()) for col in df.columns],
                "Unique Values": [int(df[col].nunique()) for col in df.columns],
                "Role": [
                    "Target"
                    if col == "mpg"
                    else ("Input Feature" if col in FEATURE_COLUMNS else "Identifier")
                    for col in df.columns
                ],
            }
        )
        st.dataframe(schema_df, width="stretch", hide_index=True)

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Feature Distributions
    st.markdown('<div class="section-heading">Feature & Target Distributions</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-desc">Frequency distributions for fuel efficiency (MPG) and all seven predictor features.</div>',
        unsafe_allow_html=True,
    )

    dist_cols = ["mpg"] + FEATURE_COLUMNS
    discrete_cols = {"cylinders", "origin"}

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.8), facecolor=PALETTE["card"])
    axes_flat = axes.flatten()

    for idx, col in enumerate(dist_cols):
        ax = axes_flat[idx]
        style_matplotlib_axis(ax)
        if col in discrete_cols:
            counts = df[col].value_counts().sort_index()
            ax.bar(
                counts.index.astype(str),
                counts.values,
                color=PALETTE["accent"],
                edgecolor=PALETTE["cyan"],
                linewidth=0.8,
                alpha=0.88,
            )
            ax.set_ylabel("Count", fontsize=9)
        else:
            sns.histplot(
                df[col],
                kde=True,
                bins=18,
                ax=ax,
                color=PALETTE["accent"],
                edgecolor=PALETTE["card"],
                alpha=0.82,
                line_kws={"color": PALETTE["cyan"], "linewidth": 2},
            )
            ax.set_ylabel("Frequency", fontsize=9)

        title_label = "MPG (Target)" if col == "mpg" else col.title()
        ax.set_title(title_label, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("")

    plt.tight_layout(pad=1.8)
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Correlation Heatmap
    st.markdown('<div class="section-heading">Correlation Heatmap</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-desc">Pearson correlation coefficients between numeric features and MPG.</div>',
        unsafe_allow_html=True,
    )

    numeric_df = df.select_dtypes(include="number")
    corr_matrix = numeric_df.corr()

    dark_cmap = LinearSegmentedColormap.from_list(
        "antigravity_diverging",
        [PALETTE["violet"], "#1C2436", PALETTE["cyan"]],
    )

    fig_corr, ax_corr = plt.subplots(figsize=(9.5, 6.2), facecolor=PALETTE["card"])
    ax_corr.set_facecolor(PALETTE["card"])
    heatmap = sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap=dark_cmap,
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=1.0,
        linecolor=PALETTE["card"],
        square=True,
        cbar_kws={"shrink": 0.85},
        annot_kws={"size": 9.5, "color": PALETTE["text"], "weight": "bold"},
        ax=ax_corr,
    )
    cbar = heatmap.collections[0].colorbar
    cbar.ax.tick_params(colors=PALETTE["subtle_text"], labelsize=9)
    cbar.outline.set_edgecolor(PALETTE["border"])

    ax_corr.set_title(
        "Feature Correlation Matrix",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["text"],
        pad=14,
    )
    ax_corr.tick_params(colors=PALETTE["subtle_text"], labelsize=9.5)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    st.pyplot(fig_corr, width="stretch")
    plt.close(fig_corr)


def render_model_performance(result: TrainedModelResult) -> None:
    """Render Section C: Model Performance."""
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-eyebrow">Model Evaluation</div>
            <h1 class="hero-title">Linear Regression Performance</h1>
            <p class="hero-subtitle">
                Evaluated on an 80/20 train-test split (<code>random_state=42</code>)
                using R² goodness-of-fit and Mean Absolute Error (MAE).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        render_kpi_card(
            "Training R² Score",
            f"{result.train_r2:.4f}",
            f"{result.train_r2 * 100:.2f}% variance explained on train set",
        )
    with c2:
        render_kpi_card(
            "Testing R² Score",
            f"{result.test_r2:.4f}",
            f"{result.test_r2 * 100:.2f}% variance explained on test set",
            secondary_accent=True,
        )
    with c3:
        render_kpi_card(
            "Mean Absolute Error (MAE)",
            f"{result.mae:.4f} MPG",
            f"Evaluated across {len(result.y_test)} test samples",
        )

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

    plot_col, coef_col = st.columns([1.65, 1.0], gap="large")

    with plot_col:
        st.markdown('<div class="section-heading">Actual vs. Predicted MPG</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-desc">Points closer to the diagonal reference line indicate more accurate predictions.</div>',
            unsafe_allow_html=True,
        )

        fig, ax = plt.subplots(figsize=(7.6, 5.4), facecolor=PALETTE["card"])
        style_matplotlib_axis(ax)
        ax.grid(True, linestyle="--", linewidth=0.6, color=PALETTE["border"], alpha=0.85)

        ax.scatter(
            result.y_test,
            result.y_pred,
            color=PALETTE["cyan"],
            edgecolors=PALETTE["accent"],
            linewidths=0.9,
            s=58,
            alpha=0.85,
            label="Test Observations",
        )

        min_val = float(min(result.y_test.min(), result.y_pred.min()))
        max_val = float(max(result.y_test.max(), result.y_pred.max()))
        ax.plot(
            [result.y_test.min(), result.y_test.max()],
            [result.y_test.min(), result.y_test.max()],
            color=PALETTE["text"],
            linestyle="--",
            linewidth=2.0,
            label="Ideal Reference Line (y = x)",
        )

        pad = (max_val - min_val) * 0.06
        ax.set_xlim(min_val - pad, max_val + pad)
        ax.set_ylim(min_val - pad, max_val + pad)
        ax.set_xlabel("Actual MPG", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Predicted MPG", fontsize=10.5, fontweight="bold")
        ax.set_title(
            "Linear Regression Prediction Graph",
            fontsize=12.5,
            fontweight="bold",
            pad=12,
        )
        ax.legend(
            frameon=True,
            facecolor=PALETTE["bg"],
            edgecolor=PALETTE["border"],
            labelcolor=PALETTE["text"],
            fontsize=9,
        )
        plt.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with coef_col:
        st.markdown('<div class="section-heading">Model Coefficients</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="section-desc">Intercept: <code>{result.model.intercept_:.4f}</code></div>',
            unsafe_allow_html=True,
        )
        coef_df = pd.DataFrame(
            {
                "Feature": FEATURE_COLUMNS,
                "Coefficient": result.model.coef_,
            }
        ).sort_values(by="Coefficient", key=abs, ascending=False)
        st.dataframe(
            coef_df.style.format({"Coefficient": "{:+.4f}"}),
            width="stretch",
            hide_index=True,
        )


def render_prediction(df: pd.DataFrame, result: TrainedModelResult) -> None:
    """Render Section D: Interactive Car Mileage Prediction."""
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-eyebrow">Real-Time Inference</div>
            <h1 class="hero-title">Car Mileage Prediction</h1>
            <p class="hero-subtitle">
                Enter vehicle specifications below and click <strong>Predict MPG</strong>
                to estimate fuel efficiency using the trained Linear Regression model.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    origin_labels = {
        1: "1 — USA",
        2: "2 — Europe",
        3: "3 — Japan",
    }
    available_origins = sorted(int(v) for v in df["origin"].unique())
    available_cylinders = sorted(int(v) for v in df["cylinders"].unique())
    default_cyl_index = available_cylinders.index(4) if 4 in available_cylinders else 0
    default_origin_index = available_origins.index(1) if 1 in available_origins else 0

    input_col, output_col = st.columns([1.35, 1.0], gap="large")

    with input_col:
        st.markdown('<div class="section-heading">Vehicle Specifications</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-desc">Defaults reflect a standard 4-cylinder mid-size reference vehicle.</div>',
            unsafe_allow_html=True,
        )

        with st.form("mpg_prediction_form"):
            r1_c1, r1_c2 = st.columns(2, gap="medium")
            with r1_c1:
                cylinders = st.selectbox(
                    "Cylinders",
                    options=available_cylinders,
                    index=default_cyl_index,
                    help="Number of engine cylinders",
                )
            with r1_c2:
                origin = st.selectbox(
                    "Origin",
                    options=available_origins,
                    index=default_origin_index,
                    format_func=lambda val: origin_labels.get(val, str(val)),
                    help="Region of manufacture (1: USA, 2: Europe, 3: Japan)",
                )

            r2_c1, r2_c2 = st.columns(2, gap="medium")
            with r2_c1:
                displacement = st.number_input(
                    "Displacement (cu. in.)",
                    min_value=40.0,
                    max_value=600.0,
                    value=140.0,
                    step=5.0,
                    help="Engine displacement in cubic inches",
                )
            with r2_c2:
                horsepower = st.number_input(
                    "Horsepower (hp)",
                    min_value=30.0,
                    max_value=400.0,
                    value=90.0,
                    step=5.0,
                    help="Engine horsepower",
                )

            r3_c1, r3_c2 = st.columns(2, gap="medium")
            with r3_c1:
                weight = st.number_input(
                    "Weight (lbs)",
                    min_value=1000.0,
                    max_value=6500.0,
                    value=2500.0,
                    step=50.0,
                    help="Vehicle curb weight in pounds",
                )
            with r3_c2:
                acceleration = st.number_input(
                    "Acceleration (0–60 mph sec)",
                    min_value=5.0,
                    max_value=30.0,
                    value=15.0,
                    step=0.5,
                    help="Time to accelerate from 0 to 60 mph in seconds",
                )

            model_year = st.number_input(
                "Model Year (2-digit, e.g., 80 for 1980)",
                min_value=60,
                max_value=99,
                value=80,
                step=1,
                help="Two-digit model year from the Auto MPG convention (70–82 in dataset)",
            )

            submitted = st.form_submit_button(
                "Predict MPG",
                type="primary",
                width="stretch",
            )

    user_features = {
        "cylinders": cylinders,
        "displacement": displacement,
        "horsepower": horsepower,
        "weight": weight,
        "acceleration": acceleration,
        "model year": model_year,
        "origin": origin,
    }

    if submitted or "last_prediction" not in st.session_state:
        st.session_state["last_prediction"] = predict_mpg(result.model, user_features)
        st.session_state["last_features"] = user_features

    predicted_val = st.session_state["last_prediction"]
    shown_features = st.session_state["last_features"]
    dataset_avg = float(df["mpg"].mean())
    diff_from_avg = predicted_val - dataset_avg

    with output_col:
        st.markdown('<div class="section-heading">Prediction Result</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-desc">Real-time estimate from the trained Linear Regression model.</div>',
            unsafe_allow_html=True,
        )

        comparison_text = (
            f"+{diff_from_avg:.1f} MPG above dataset average ({dataset_avg:.1f})"
            if diff_from_avg >= 0
            else f"{diff_from_avg:.1f} MPG vs dataset average ({dataset_avg:.1f})"
        )

        st.markdown(
            f"""
            <div class="prediction-card">
                <div class="prediction-eyebrow">Estimated Fuel Efficiency</div>
                <div class="prediction-value">{predicted_val:.2f}</div>
                <div class="prediction-unit">Miles Per Gallon (MPG)</div>
                <div class="prediction-badge">{comparison_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

        summary_rows = pd.DataFrame(
            {
                "Specification": [
                    "Cylinders",
                    "Displacement",
                    "Horsepower",
                    "Weight",
                    "Acceleration",
                    "Model Year",
                    "Origin",
                ],
                "Value": [
                    str(shown_features["cylinders"]),
                    f"{shown_features['displacement']:.1f} cu. in.",
                    f"{shown_features['horsepower']:.1f} hp",
                    f"{shown_features['weight']:,.0f} lbs",
                    f"{shown_features['acceleration']:.1f} sec",
                    f"19{int(shown_features['model year']):02d} ({int(shown_features['model year'])})",
                    origin_labels.get(
                        int(shown_features["origin"]),
                        str(shown_features["origin"]),
                    ),
                ],
            }
        )
        st.dataframe(summary_rows, width="stretch", hide_index=True)
        st.caption(f"Model test MAE: ±{result.mae:.2f} MPG")


def main() -> None:
    """Entry point for the Car Mileage Prediction Streamlit Dashboard."""
    inject_custom_css()

    if not Path(DATASET_PATH).exists():
        st.error(
            f"Dataset `{DATASET_PATH}` was not found in the project directory. "
            "Please ensure `auto-mpg.csv` is placed next to `app.py`."
        )
        st.stop()

    df, info = get_dataset()
    result = get_trained_model(df)

    with st.sidebar:
        st.markdown("## Car Mileage Dashboard")
        st.caption("Fuel Efficiency Prediction & Analysis")
        st.divider()

        section = st.radio(
            "Navigation",
            options=[
                "Dashboard Overview",
                "Exploratory Data Analysis",
                "Model Performance",
                "Car Mileage Prediction",
            ],
            index=0,
        )

        st.markdown(
            f"""
            <div class="sidebar-card">
                <div class="sidebar-card-title">Pipeline Status</div>
                <div><strong>Dataset:</strong> <code>{DATASET_PATH}</code></div>
                <div><strong>Records:</strong> {info.cleaned_rows} cleaned rows</div>
                <div><strong>Model:</strong> Linear Regression</div>
                <div><strong>Test R²:</strong> {result.test_r2:.4f}</div>
                <div><strong>Test MAE:</strong> {result.mae:.2f} MPG</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if section == "Dashboard Overview":
        render_overview(df, info)
    elif section == "Exploratory Data Analysis":
        render_eda(df, info)
    elif section == "Model Performance":
        render_model_performance(result)
    else:
        render_prediction(df, result)


if __name__ == "__main__":
    main()
