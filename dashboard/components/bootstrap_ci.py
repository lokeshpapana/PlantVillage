"""Bootstrap confidence interval visualization component."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False


def render_bootstrap_ci(
    bootstrap_results: dict | None,
    metrics_df: pd.DataFrame,
) -> None:
    """Render bootstrap confidence interval visualizations.

    Args:
        bootstrap_results: Dictionary with bootstrap analysis results.
        metrics_df: DataFrame with model metrics.
    """
    if bootstrap_results is None:
        st.warning("No bootstrap analysis results available. Run the bootstrap analysis stage first.")
        return

    st.subheader("Bootstrap Analysis Configuration")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Bootstrap Draws", bootstrap_results.get("n_draws", "N/A"))

    with col2:
        confidence_level = bootstrap_results.get("confidence_level", 0.95)
        st.metric("Confidence Level", f"{confidence_level:.0%}")

    with col3:
        threshold = bootstrap_results.get("recall_threshold", 0.70)
        st.metric("Recall Threshold", f"{threshold:.0%}")

    # Per-class recall confidence intervals
    st.subheader("Per-Class Recall Confidence Intervals")

    if "per_class_recall_ci" in bootstrap_results:
        ci_data = bootstrap_results["per_class_recall_ci"]

        ci_lower = ci_data.get("ci_lower", [])
        ci_upper = ci_data.get("ci_upper", [])
        mean_recall = ci_data.get("mean_recall", [])

        if ci_lower and ci_upper:
            num_classes = len(ci_lower)

            # Create class names
            class_names = [f"Class {i}" for i in range(num_classes)]

            # Create confidence interval plot
            if PLOTLY_AVAILABLE:
                fig = go.Figure()

                # Add confidence intervals as error bars
                errors_lower = [mean_recall[i] - ci_lower[i] for i in range(num_classes)]
                errors_upper = [ci_upper[i] - mean_recall[i] for i in range(num_classes)]

                fig.add_trace(go.Scatter(
                    x=list(range(num_classes)),
                    y=mean_recall,
                    mode="markers",
                    marker=dict(size=10, color="#4CAF50"),
                    error_y=dict(
                        type="data",
                        symmetric=False,
                        array=errors_upper,
                        arrayminus=errors_lower,
                        color="#81C784",
                    ),
                    name="Mean Recall",
                    hovertemplate=(
                        "Class %{x}<br>"
                        "Mean: %{y:.4f}<br>"
                        "95% CI: [%{error_y.arrayminus:.4f}, %{error_y.array:.4f}]"
                        "<extra></extra>"
                    ),
                ))

                # Add threshold line
                fig.add_hline(
                    y=threshold,
                    line_dash="dash",
                    line_color="red",
                    annotation_text=f"Threshold ({threshold})",
                )

                fig.update_layout(
                    title="Per-Class Recall with 95% Confidence Intervals",
                    xaxis_title="Class Index",
                    yaxis_title="Recall",
                    height=500,
                    yaxis_range=[0, 1],
                )

                st.plotly_chart(fig, use_container_width=True)

            # Summary table
            ci_df = pd.DataFrame({
                "Class": list(range(num_classes)),
                "Mean Recall": [f"{r:.4f}" for r in mean_recall],
                "CI Lower": [f"{r:.4f}" for r in ci_lower],
                "CI Upper": [f"{r:.4f}" for r in ci_upper],
                "Meets Threshold": ["✓" if cl >= threshold else "✗" for cl in ci_lower],
            })

            st.dataframe(ci_df, use_container_width=True, hide_index=True)

            # Summary
            meets_threshold = sum(1 for cl in ci_lower if cl >= threshold)
            st.metric(
                "Classes with CI Lower Bound ≥ Threshold",
                f"{meets_threshold}/{num_classes}",
            )

    # Paired comparisons
    st.subheader("Paired Model Comparisons")

    if "paired_comparisons" in bootstrap_results:
        comparisons = bootstrap_results["paired_comparisons"]

        if PLOTLY_AVAILABLE:
            # Create comparison visualization
            fig = go.Figure()

            for i, comp in enumerate(comparisons):
                name = comp["name"]
                diff = comp["difference"]
                ci_lower = comp["ci_lower"]
                ci_upper = comp["ci_upper"]
                significant = comp["significant"]

                # Color based on significance
                color = "#4CAF50" if significant else "#9E9E9E"

                fig.add_trace(go.Bar(
                    name=name,
                    x=[name],
                    y=[diff * 100],
                    error_y=dict(
                        type="data",
                        array=[(ci_upper - diff) * 100],
                        arrayminus=[(diff - ci_lower) * 100],
                    ),
                    marker_color=color,
                    text=f"{'*' if significant else ''} {diff * 100:.2f}%",
                    textposition="outside",
                ))

            # Add zero line
            fig.add_hline(
                y=0,
                line_dash="solid",
                line_color="black",
            )

            fig.update_layout(
                title="Paired Accuracy Differences (Model A - Model B)",
                xaxis_title="Comparison",
                yaxis_title="Difference (%)",
                height=400,
                showlegend=False,
            )

            st.plotly_chart(fig, use_container_width=True)

        # Comparison table
        comp_df = pd.DataFrame([
            {
                "Comparison": comp["name"],
                "Accuracy A": f"{comp['accuracy_a']:.4f}",
                "Accuracy B": f"{comp['accuracy_b']:.4f}",
                "Difference": f"{comp['difference_percent']:.2f}%",
                "95% CI": f"[{comp['ci_lower']:.4f}, {comp['ci_upper']:.4f}]",
                "Significant": "Yes" if comp["significant"] else "No",
            }
            for comp in comparisons
        ])

        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        # Interpretation
        st.subheader("Interpretation")

        for comp in comparisons:
            with st.expander(f"📊 {comp['name']}"):
                diff = comp["difference_percent"]
                ci_lower = comp["ci_lower"] * 100
                ci_upper = comp["ci_upper"] * 100
                sig = comp["significant"]

                if sig:
                    if diff > 0:
                        st.write(f"Model A significantly **outperforms** Model B by {diff:.2f}% (95% CI: [{ci_lower:.2f}%, {ci_upper:.2f}%])")
                    else:
                        st.write(f"Model B significantly **outperforms** Model A by {-diff:.2f}% (95% CI: [{ci_lower:.2f}%, {ci_upper:.2f}%])")
                else:
                    st.write(f"No significant difference detected. Difference: {diff:.2f}% (95% CI includes 0: [{ci_lower:.2f}%, {ci_upper:.2f}%])")

    # Classes meeting threshold
    st.subheader("Recall Threshold Analysis")

    classes_meeting = bootstrap_results.get("classes_meeting_threshold", "N/A")
    total_classes = bootstrap_results.get("total_classes", "N/A")
    all_meet = bootstrap_results.get("all_classes_meet_threshold", False)

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Classes Meeting Threshold",
            f"{classes_meeting}/{total_classes}",
        )

    with col2:
        st.metric(
            "All Classes Meet Threshold?",
            "Yes ✓" if all_meet else "No ✗",
        )
