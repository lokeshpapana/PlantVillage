"""Model comparison visualization component."""

from __future__ import annotations

import pandas as pd
import streamlit as st

try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False


def render_model_comparison(metrics_df: pd.DataFrame) -> None:
    """Render model comparison table and bar charts.

    Args:
        metrics_df: DataFrame with model metrics.
    """
    if metrics_df is None or metrics_df.empty:
        st.warning("No metrics data available")
        return

    # Metrics table
    st.subheader("Performance Metrics")

    # Format the dataframe for display
    display_df = metrics_df.copy()

    if "test_accuracy" in display_df.columns:
        display_df["test_accuracy"] = display_df["test_accuracy"].apply(lambda x: f"{x:.4f}")
    if "test_macro_f1" in display_df.columns:
        display_df["test_macro_f1"] = display_df["test_macro_f1"].apply(lambda x: f"{x:.4f}")
    if "test_macro_recall" in display_df.columns:
        display_df["test_macro_recall"] = display_df["test_macro_recall"].apply(lambda x: f"{x:.4f}")

    st.dataframe(
        display_df[["model", "test_accuracy", "test_macro_f1", "test_macro_recall"]],
        use_container_width=True,
        hide_index=True,
    )

    # Bar chart comparison
    st.subheader("Metric Comparison")

    if PLOTLY_AVAILABLE:
        # Prepare data for plotting
        metrics_to_plot = ["test_accuracy", "test_macro_f1", "test_macro_recall"]
        available_metrics = [m for m in metrics_to_plot if m in metrics_df.columns]

        if available_metrics:
            # Melt dataframe for plotting
            plot_df = metrics_df[["model"] + available_metrics].melt(
                id_vars="model",
                var_name="Metric",
                value_name="Value",
            )

            # Clean up metric names
            plot_df["Metric"] = plot_df["Metric"].str.replace("test_", "").str.replace("_", " ").str.title()

            fig = px.bar(
                plot_df,
                x="model",
                y="Value",
                color="Metric",
                barmode="group",
                title="Model Performance Comparison",
                labels={"model": "Model", "Value": "Score"},
                color_discrete_sequence=px.colors.qualitative.Set2,
            )

            fig.update_layout(
                xaxis_tickangle=-45,
                yaxis_range=[0, 1],
                legend_title_text="Metric",
                height=500,
            )

            st.plotly_chart(fig, use_container_width=True)

        # Accuracy ranking
        st.subheader("Accuracy Ranking")

        ranking_df = metrics_df.sort_values("test_accuracy", ascending=False).reset_index(drop=True)
        ranking_df.index = ranking_df.index + 1  # Start ranking from 1

        fig = go.Figure(go.Bar(
            x=ranking_df["test_accuracy"],
            y=ranking_df["model"],
            orientation="h",
            marker_color=px.colors.sequential.Viridis[4],
            text=ranking_df["test_accuracy"].apply(lambda x: f"{x:.4f}"),
            textposition="outside",
        ))

        fig.update_layout(
            title="Models Ranked by Test Accuracy",
            xaxis_title="Accuracy",
            yaxis_title="Model",
            height=400,
            yaxis={"categoryorder": "total ascending"},
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("Install plotly for interactive charts: pip install plotly")

        # Show simple bar chart with Streamlit
        st.bar_chart(
            metrics_df.set_index("model")[["test_accuracy", "test_macro_f1", "test_macro_recall"]]
        )

    # Inference time comparison
    if "inference_seconds" in metrics_df.columns:
        st.subheader("Inference Time")

        inference_df = metrics_df[["model", "inference_seconds"]].copy()
        inference_df["inference_ms"] = inference_df["inference_seconds"] * 1000

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Fastest Model",
                inference_df.loc[inference_df["inference_seconds"].idxmin(), "model"],
            )

        with col2:
            st.metric(
                "Average Inference Time",
                f"{inference_df['inference_ms'].mean():.1f} ms",
            )

        if PLOTLY_AVAILABLE:
            fig = px.bar(
                inference_df.sort_values("inference_seconds"),
                x="model",
                y="inference_ms",
                title="Inference Time per Model",
                labels={"inference_ms": "Inference Time (ms)", "model": "Model"},
            )

            fig.update_layout(xaxis_tickangle=-45, height=400)
            st.plotly_chart(fig, use_container_width=True)
