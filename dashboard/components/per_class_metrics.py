"""Per-class metrics visualization component."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

try:
    import seaborn as sns
    import matplotlib.pyplot as plt
    SNS_AVAILABLE = True
except ImportError:
    SNS_AVAILABLE = False


# Class names for PlantVillage dataset
CLASS_NAMES = [
    "Apple_scab", "Apple_Black_rot", "Apple_Cedar_rust", "Apple_healthy",
    "Blueberry_healthy", "Cherry_Powdery_mildew", "Cherry_healthy",
    "Corn_Cercospora", "Corn_Common_rust", "Corn_NLB", "Corn_healthy",
    "Grape_Black_rot", "Grape_Esca", "Grape_Leaf_blight", "Grape_healthy",
    "Orange_Haunglongbing", "Peach_Bacterial_spot", "Peach_healthy",
    "Pepper_Bacterial_spot",
]


def render_per_class_metrics(
    predictions: dict[str, dict],
    metrics_df: pd.DataFrame,
) -> None:
    """Render per-class recall heatmap and metrics.

    Args:
        predictions: Dictionary of model predictions.
        metrics_df: DataFrame with model metrics.
    """
    if not predictions:
        st.warning("No prediction data available")
        return

    # Model selection
    model_names = list(predictions.keys())
    selected_model = st.selectbox(
        "Select Model",
        model_names,
        index=0 if "reference_cap50" not in model_names else model_names.index("reference_cap50"),
    )

    if selected_model not in predictions:
        st.error(f"Model {selected_model} not found")
        return

    preds = predictions[selected_model]["predictions"]
    labels = predictions[selected_model]["labels"]

    # Compute per-class recall
    from sklearn.metrics import recall_score, precision_score, f1_score

    per_class_recall = recall_score(labels, preds, average=None, zero_division=0)
    per_class_precision = precision_score(labels, preds, average=None, zero_division=0)
    per_class_f1 = f1_score(labels, preds, average=None, zero_division=0)

    num_classes = len(per_class_recall)
    class_names = CLASS_NAMES[:num_classes]

    # Per-class metrics table
    st.subheader("Per-Class Metrics")

    metrics_table = pd.DataFrame({
        "Class": class_names,
        "Recall": per_class_recall,
        "Precision": per_class_precision,
        "F1 Score": per_class_f1,
    })

    # Color code by threshold
    threshold = 0.70

    def color_recall(val):
        if val >= 0.90:
            return "background-color: #90EE90"  # Light green
        elif val >= threshold:
            return "background-color: #FFFACD"  # Light yellow
        else:
            return "background-color: #FFB6C1"  # Light pink

    styled_table = metrics_table.style.applymap(
        color_recall,
        subset=["Recall"],
    ).format({
        "Recall": "{:.4f}",
        "Precision": "{:.4f}",
        "F1 Score": "{:.4f}",
    })

    st.dataframe(styled_table, use_container_width=True, hide_index=True)

    # Summary statistics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Mean Recall",
            f"{per_class_recall.mean():.4f}",
        )

    with col2:
        above_threshold = sum(r >= threshold for r in per_class_recall)
        st.metric(
            f"Classes ≥ {threshold:.0%}",
            f"{above_threshold}/{num_classes}",
        )

    with col3:
        st.metric(
            "Min Recall",
            f"{per_class_recall.min():.4f}",
        )

    # Recall heatmap
    st.subheader("Recall Heatmap")

    if PLOTLY_AVAILABLE:
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=per_class_recall.reshape(-1, 1),
            y=class_names,
            x=["Recall"],
            colorscale=[
                [0, "#FFB6C1"],
                [0.7, "#FFFACD"],
                [0.9, "#90EE90"],
                [1, "#228B22"],
            ],
            zmin=0,
            zmax=1,
            text=per_class_recall.reshape(-1, 1),
            texttemplate="%{text:.3f}",
            textfont={"size": 12},
        ))

        fig.update_layout(
            title=f"Per-Class Recall - {selected_model}",
            height=max(400, num_classes * 25),
            yaxis={"tickmode": "linear"},
        )

        st.plotly_chart(fig, use_container_width=True)

    elif SNS_AVAILABLE:
        # Use seaborn/matplotlib as fallback
        fig, ax = plt.subplots(figsize=(6, max(6, num_classes * 0.3)))

        sns.heatmap(
            per_class_recall.reshape(-1, 1),
            annot=True,
            fmt=".3f",
            cmap="RdYlGn",
            vmin=0,
            vmax=1,
            yticklabels=class_names,
            xticklabels=["Recall"],
            ax=ax,
        )

        ax.set_title(f"Per-Class Recall - {selected_model}")
        st.pyplot(fig)
        plt.close()

    else:
        # Simple bar chart
        st.bar_chart(pd.DataFrame({"Recall": per_class_recall}, index=class_names))

    # Recall distribution
    st.subheader("Recall Distribution")

    if PLOTLY_AVAILABLE:
        fig = go.Figure()

        fig.add_trace(go.Histogram(
            x=per_class_recall,
            nbinsx=20,
            marker_color="#4CAF50",
            opacity=0.75,
        ))

        # Add threshold line
        fig.add_vline(
            x=threshold,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Threshold ({threshold})",
        )

        fig.update_layout(
            title="Distribution of Per-Class Recall",
            xaxis_title="Recall",
            yaxis_title="Number of Classes",
            height=300,
        )

        st.plotly_chart(fig, use_container_width=True)

    # Multi-model comparison
    st.subheader("Compare Multiple Models")

    compare_models = st.multiselect(
        "Select models to compare",
        model_names,
        default=[model_names[0]] if len(model_names) == 1 else model_names[:2],
    )

    if compare_models and PLOTLY_AVAILABLE:
        comparison_data = []

        for model_name in compare_models:
            if model_name in predictions:
                preds = predictions[model_name]["predictions"]
                labels = predictions[model_name]["labels"]
                recalls = recall_score(labels, preds, average=None, zero_division=0)

                for i, recall in enumerate(recalls):
                    comparison_data.append({
                        "Class": class_names[i] if i < len(class_names) else f"Class {i}",
                        "Recall": recall,
                        "Model": model_name,
                    })

        comparison_df = pd.DataFrame(comparison_data)

        fig = px.bar(
            comparison_df,
            x="Class",
            y="Recall",
            color="Model",
            barmode="group",
            title="Per-Class Recall Comparison",
        )

        fig.update_layout(
            xaxis_tickangle=-45,
            height=600,
        )

        st.plotly_chart(fig, use_container_width=True)
