"""Confusion matrix visualization component."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.figure_factory as ff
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


# Abbreviated class names for display
SHORT_CLASS_NAMES = [
    "Apple_scab", "Apple_BR", "Apple_CR", "Apple_h",
    "Blue_h", "Cherry_PM", "Cherry_h",
    "Corn_Cerc", "Corn_CR", "Corn_NLB", "Corn_h",
    "Grape_BR", "Grape_Esca", "Grape_LB", "Grape_h",
    "Orange_HLB", "Peach_BS", "Peach_h",
    "Pepper_BS",
]


def render_confusion_matrix(
    predictions: dict[str, dict],
    metrics_df: pd.DataFrame,
) -> None:
    """Render interactive confusion matrix visualization.

    Args:
        predictions: Dictionary of model predictions.
        metrics_df: DataFrame with model metrics.
    """
    if not predictions:
        st.warning("No prediction data available")
        return

    # Model selection
    model_names = list(predictions.keys())

    col1, col2 = st.columns([2, 1])

    with col1:
        selected_model = st.selectbox(
            "Select Model",
            model_names,
            index=0 if "reference_cap50" not in model_names else model_names.index("reference_cap50"),
        )

    with col2:
        normalize = st.checkbox(
            "Normalize by Row (Recall)",
            value=True,
            help="Show recall (normalized by true class) instead of raw counts",
        )

    if selected_model not in predictions:
        st.error(f"Model {selected_model} not found")
        return

    preds = predictions[selected_model]["predictions"]
    labels = predictions[selected_model]["labels"]

    # Compute confusion matrix
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(labels, preds)

    if normalize:
        # Normalize by row (recall view)
        with np.errstate(divide="ignore", invalid="ignore"):
            cm_normalized = cm.astype("float") / cm.sum(axis=1, keepdims=True)
            cm_normalized = np.nan_to_num(cm_normalized)
        cm_display = cm_normalized
    else:
        cm_display = cm

    num_classes = cm.shape[0]
    class_names = SHORT_CLASS_NAMES[:num_classes]

    # Display confusion matrix
    if PLOTLY_AVAILABLE:
        # Create interactive heatmap
        if normalize:
            colorscale = "RdYlGn"
            zmin, zmax = 0, 1
        else:
            colorscale = "Blues"
            zmin, zmax = 0, None

        # Create hover text
        hover_text = []
        for i in range(num_classes):
            row_text = []
            for j in range(num_classes):
                text = (
                    f"True: {class_names[i]}<br>"
                    f"Predicted: {class_names[j]}<br>"
                    f"Count: {cm[i, j]}"
                )
                if normalize:
                    text += f"<br>Recall: {cm_normalized[i, j]:.3f}"
                row_text.append(text)
            hover_text.append(row_text)

        fig = go.Figure(data=go.Heatmap(
            z=cm_display,
            x=class_names,
            y=class_names,
            colorscale=colorscale,
            zmin=zmin,
            zmax=zmax,
            text=hover_text,
            hoverinfo="text",
        ))

        fig.update_layout(
            title=f"Confusion Matrix - {selected_model}" + (" (Normalized)" if normalize else ""),
            xaxis_title="Predicted Class",
            yaxis_title="True Class",
            height=max(600, num_classes * 30),
            width=max(600, num_classes * 30),
            xaxis={"tickangle": -45},
        )

        st.plotly_chart(fig, use_container_width=True)

    elif SNS_AVAILABLE:
        # Use seaborn/matplotlib as fallback
        fig, ax = plt.subplots(figsize=(12, 10))

        sns.heatmap(
            cm_display,
            annot=True,
            fmt=".2f" if normalize else "d",
            cmap="RdYlGn" if normalize else "Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
            vmin=0 if normalize else None,
            vmax=1 if normalize else None,
        )

        ax.set_title(f"Confusion Matrix - {selected_model}")
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        st.pyplot(fig)
        plt.close()

    else:
        # Display as table
        st.dataframe(
            pd.DataFrame(cm_display, index=class_names, columns=class_names),
            use_container_width=True,
        )

    # Misclassification analysis
    st.subheader("Top Misclassifications")

    misclassifications = []

    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and cm[i, j] > 0:
                misclassifications.append({
                    "True Class": class_names[i],
                    "Predicted As": class_names[j],
                    "Count": int(cm[i, j]),
                    "Rate": f"{cm[i, j] / cm[i].sum():.2%}",
                })

    if misclassifications:
        misclass_df = pd.DataFrame(misclassifications)
        misclass_df = misclass_df.sort_values("Count", ascending=False).head(10)

        st.dataframe(misclass_df, use_container_width=True, hide_index=True)
    else:
        st.success("Perfect classification! No misclassifications.")

    # Per-class accuracy summary
    st.subheader("Per-Class Accuracy")

    class_accuracy = []
    for i in range(num_classes):
        total = cm[i].sum()
        correct = cm[i, i]
        accuracy = correct / total if total > 0 else 0
        class_accuracy.append({
            "Class": class_names[i],
            "Correct": int(correct),
            "Total": int(total),
            "Accuracy": f"{accuracy:.2%}",
        })

    acc_df = pd.DataFrame(class_accuracy)
    st.dataframe(acc_df, use_container_width=True, hide_index=True)

    # Zoom functionality
    with st.expander("🔍 Zoom to Specific Classes"):
        col1, col2 = st.columns(2)

        with col1:
            start_class = st.number_input(
                "Start Class Index",
                min_value=0,
                max_value=num_classes - 1,
                value=0,
            )

        with col2:
            end_class = st.number_input(
                "End Class Index",
                min_value=start_class,
                max_value=num_classes - 1,
                value=min(start_class + 5, num_classes - 1),
            )

        if PLOTLY_AVAILABLE:
            zoom_cm = cm_display[start_class : end_class + 1, start_class : end_class + 1]
            zoom_classes = class_names[start_class : end_class + 1]

            fig = go.Figure(data=go.Heatmap(
                z=zoom_cm,
                x=zoom_classes,
                y=zoom_classes,
                colorscale="RdYlGn" if normalize else "Blues",
                zmin=0 if normalize else None,
                zmax=1 if normalize else None,
            ))

            fig.update_layout(
                title=f"Zoomed Confusion Matrix (Classes {start_class}-{end_class})",
                height=400,
            )

            st.plotly_chart(fig, use_container_width=True)
