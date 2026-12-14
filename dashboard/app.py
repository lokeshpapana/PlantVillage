"""
PlantVillage Disease Classifier Dashboard
Interactive Streamlit application for exploring experimental results.
"""
import streamlit as st
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.paths import get_project_root, get_results_dir

# Page configuration
st.set_page_config(
    page_title="PlantVillage Classifier Dashboard",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #2E7D32;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #F1F8E9;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #4CAF50;
    }
    .stMetric {
        background-color: #E8F5E9;
        padding: 1rem;
        border-radius: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main dashboard application."""
    
    # Header
    st.markdown('<p class="main-header">🌿 PlantVillage Leaf Disease Classifier</p>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    **A rigorous deep learning system for plant disease classification with leak-free protocol**
    """)
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["📊 Overview", "📈 Model Comparison", "🎯 Per-Class Metrics", 
         "📊 Confusion Matrix", "🔬 Bootstrap Analysis", "📉 Cap Progression"]
    )
    
    # Quick Stats in sidebar
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Quick Stats")
    
    try:
        import pandas as pd
        results_dir = get_results_dir()
        metrics_file = results_dir / "test_metrics_comparison.csv"
        
        if metrics_file.exists():
            df = pd.read_csv(metrics_file)
            best_acc = df['test_accuracy'].max()
            st.sidebar.metric("Best Accuracy", f"{best_acc:.2%}")
            st.sidebar.metric("Models Evaluated", len(df))
            st.sidebar.metric("Classes", 19)
        else:
            st.sidebar.warning("No results found. Run pipeline first.")
    except Exception as e:
        st.sidebar.error(f"Error loading stats: {e}")
    
    # Page routing
    if page == "📊 Overview":
        show_overview()
    elif page == "📈 Model Comparison":
        show_model_comparison()
    elif page == "🎯 Per-Class Metrics":
        show_per_class_metrics()
    elif page == "📊 Confusion Matrix":
        show_confusion_matrix()
    elif page == "🔬 Bootstrap Analysis":
        show_bootstrap_analysis()
    elif page == "📉 Cap Progression":
        show_cap_progression()


def show_overview():
    """Display overview page."""
    st.header("📊 Project Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Best Test Accuracy", "94.00%", delta="Reference Cap 50")
    with col2:
        st.metric("Usable Classes", "19/19", delta="100%", delta_color="normal")
    with col3:
        st.metric("At Cap 10", "18/19", delta="20 imgs/class")
    with col4:
        st.metric("Best Macro-F1", "0.9406")
    
    st.markdown("---")
    
    st.subheader("🎯 Key Findings")
    
    findings = [
        ("✅ Perfect Usability", "All 19 classes achieve ≥0.70 recall at Cap 50 with 95% confidence"),
        ("⚡ High Data Efficiency", "18/19 classes usable with only 20 images per class"),
        ("📊 Statistical Rigor", "1,000-draw leaf-group bootstrap validation"),
        ("🔄 Cap 25 ≈ Cap 50", "No significant difference (p > 0.05)"),
        ("❌ Attention Ineffective", "CBAM provides zero measurable benefit"),
        ("🏆 Classical Baseline Strong", "Random Forest achieves 90.5% accuracy"),
    ]
    
    for title, desc in findings:
        with st.expander(title):
            st.write(desc)
    
    st.markdown("---")
    st.subheader("📋 Models Evaluated")
    
    models_info = {
        "MobileNetV2 Reference": "Frozen ImageNet backbone + trained 19-class head",
        "MobileNetV2 Cap 10/25": "Data efficiency analysis (10, 25 leaf groups)",
        "MobileNetV2 + CBAM": "Attention mechanism ablation study",
        "1-D Profile CNN": "Horizontal intensity profiles (information-loss control)",
        "HSV + LBP RF": "Classical ML baseline with hand-crafted features",
        "Two-Model Fusion": "Combining spatial and profile representations"
    }
    
    for model, desc in models_info.items():
        st.markdown(f"**{model}**: {desc}")


def show_model_comparison():
    """Display model comparison page."""
    st.header("📈 Model Comparison")
    
    try:
        import pandas as pd
        import plotly.express as px
        
        results_dir = get_results_dir()
        metrics_file = results_dir / "test_metrics_comparison.csv"
        
        if not metrics_file.exists():
            st.warning("No results found. Run pipeline first.")
            return
        
        df = pd.read_csv(metrics_file)
        
        # Sortable table
        st.subheader("Performance Metrics")
        
        sort_col = st.selectbox("Sort by:", df.columns.tolist())
        ascending = st.checkbox("Ascending order", value=False)
        
        df_sorted = df.sort_values(by=sort_col, ascending=ascending)
        st.dataframe(df_sorted, use_container_width=True)
        
        # Bar charts
        st.subheader("Visual Comparison")
        
        metric_to_plot = st.selectbox(
            "Select metric:",
            ["test_accuracy", "test_macro_f1", "test_macro_recall", "inference_seconds"]
        )
        
        fig = px.bar(
            df,
            x="model",
            y=metric_to_plot,
            title=f"{metric_to_plot.replace('_', ' ').title()} by Model",
            color=metric_to_plot,
            color_continuous_scale="Greens"
        )
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
        
    except Exception as e:
        st.error(f"Error loading model comparison: {e}")


def show_per_class_metrics():
    """Display per-class metrics page."""
    st.header("🎯 Per-Class Performance")
    
    try:
        import pandas as pd
        import plotly.express as px
        
        results_dir = get_results_dir()
        metrics_file = results_dir / "core_experiment_1_recall_support.csv"
        
        if not metrics_file.exists():
            st.warning("No per-class metrics found. Run evaluation first.")
            return
        
        df = pd.read_csv(metrics_file)
        
        # Heatmap
        st.subheader("Recall by Class (Cap 50)")
        
        fig = px.bar(
            df.sort_values('test_mean_recall', ascending=False),
            x='class',
            y='test_mean_recall',
            color='test_mean_recall',
            color_continuous_scale='RdYlGn',
            title="Test Mean Recall with 95% CI",
            hover_data=['ci95_lo', 'ci95_hi', 'crop']
        )
        fig.add_hline(y=0.70, line_dash="dash", line_color="red", 
                      annotation_text="Usable Threshold (0.70)")
        fig.update_layout(xaxis_tickangle=-45, height=600)
        st.plotly_chart(fig, use_container_width=True)
        
        # Data table
        st.subheader("Detailed Metrics")
        st.dataframe(df, use_container_width=True)
        
    except Exception as e:
        st.error(f"Error loading per-class metrics: {e}")


def show_confusion_matrix():
    """Display confusion matrix page."""
    st.header("📊 Confusion Matrix Explorer")
    
    try:
        import json
        import pandas as pd
        import plotly.figure_factory as ff
        import numpy as np
        
        results_dir = get_results_dir()
        
        # Model selection
        model_options = [
            "reference_cap50", "image_cap10", "image_cap25",
            "image_cap50_cbam", "profile_cnn", "hsv_lbp_rf_baseline"
        ]
        
        selected_model = st.selectbox("Select Model:", model_options)
        
        metrics_file = results_dir / f"{selected_model}_test_metrics.json"
        
        if not metrics_file.exists():
            st.warning(f"Confusion matrix for {selected_model} not found.")
            return
        
        with open(metrics_file, 'r') as f:
            data = json.load(f)
        
        cm = np.array(data['confusion_matrix'])
        classes = [pc['class'] for pc in data['per_class']]
        
        # Heatmap
        fig = ff.create_annotated_heatmap(
            z=cm,
            x=classes,
            y=classes,
            colorscale='Blues',
            showscale=True
        )
        fig.update_layout(
            title=f"Confusion Matrix: {selected_model}",
            xaxis_title="Predicted",
            yaxis_title="True",
            height=800,
            width=800
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Summary stats
        st.subheader("Summary Statistics")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Accuracy", f"{data['test_metrics']['accuracy']:.2%}")
        with col2:
            st.metric("Macro F1", f"{data['test_metrics']['macro_f1']:.4f}")
        with col3:
            st.metric("Macro Recall", f"{data['test_metrics']['macro_recall']:.4f}")
        
    except Exception as e:
        st.error(f"Error loading confusion matrix: {e}")


def show_bootstrap_analysis():
    """Display bootstrap CI analysis."""
    st.header("🔬 Bootstrap Confidence Interval Analysis")
    
    try:
        import pandas as pd
        import plotly.graph_objects as go
        
        results_dir = get_results_dir()
        ci_file = results_dir / "test_bootstrap_intervals.csv"
        paired_file = results_dir / "paired_bootstrap_differences.csv"
        
        if ci_file.exists():
            st.subheader("95% Confidence Intervals")
            df_ci = pd.read_csv(ci_file)
            
            # Select model
            model_cols = [col for col in df_ci.columns if 'mean_recall' in col]
            models = [col.replace('_mean_recall', '') for col in model_cols]
            
            selected = st.selectbox("Select Model:", models)
            
            # Error bars
            fig = go.Figure()
            
            mean_col = f"{selected}_mean_recall"
            lo_col = f"{selected}_ci95_lo"
            hi_col = f"{selected}_ci95_hi"
            
            if all(col in df_ci.columns for col in [mean_col, lo_col, hi_col]):
                fig.add_trace(go.Scatter(
                    x=df_ci['class'],
                    y=df_ci[mean_col],
                    error_y=dict(
                        type='data',
                        symmetric=False,
                        array=df_ci[hi_col] - df_ci[mean_col],
                        arrayminus=df_ci[mean_col] - df_ci[lo_col]
                    ),
                    mode='markers',
                    name=selected,
                    marker=dict(size=10, color='green')
                ))
                
                fig.add_hline(y=0.70, line_dash="dash", line_color="red",
                              annotation_text="Usable Threshold")
                fig.update_layout(
                    title=f"Bootstrap 95% CI: {selected}",
                    xaxis_title="Class",
                    yaxis_title="Recall",
                    height=600,
                    xaxis_tickangle=-45
                )
                st.plotly_chart(fig, use_container_width=True)
        
        if paired_file.exists():
            st.subheader("Paired Bootstrap Differences")
            df_paired = pd.read_csv(paired_file)
            st.dataframe(df_paired, use_container_width=True)
            
            st.markdown("""
            **Interpretation**: 
            - If CI does not include 0, the difference is statistically significant
            - `significantly_different=True` indicates non-overlapping CI with zero
            """)
        
    except Exception as e:
        st.error(f"Error loading bootstrap analysis: {e}")


def show_cap_progression():
    """Display cap progression analysis."""
    st.header("📉 Training Cap Progression")
    
    try:
        import pandas as pd
        import plotly.graph_objects as go
        
        results_dir = get_results_dir()
        prog_file = results_dir / "core_experiment_2_cap_progression.csv"
        
        if not prog_file.exists():
            st.warning("Cap progression data not found.")
            return
        
        df = pd.read_csv(prog_file)
        
        # Line chart showing progression
        fig = go.Figure()
        
        for idx, row in df.iterrows():
            fig.add_trace(go.Scatter(
                x=[10, 25, 50],
                y=[row['cap10_recall'], row['cap25_recall'], row['cap50_recall']],
                mode='lines+markers',
                name=row['class'],
                hovertemplate=f"{row['class']}<br>Recall: %{{y:.3f}}<extra></extra>"
            ))
        
        fig.add_hline(y=0.70, line_dash="dash", line_color="red",
                      annotation_text="Usable Threshold (0.70)")
        
        fig.update_layout(
            title="Recall Progression Across Training Caps",
            xaxis_title="Training Cap (Leaf Groups per Class)",
            yaxis_title="Test Recall",
            height=600,
            xaxis=dict(tickmode='array', tickvals=[10, 25, 50])
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Summary table
        st.subheader("Threshold Crossing Analysis")
        st.dataframe(df[['class', 'crop', 'smallest_cap_reaching_0.70']], 
                     use_container_width=True)
        
        # Key insight
        cap10_count = (df['smallest_cap_reaching_0.70'].str.contains('Cap 10')).sum()
        st.info(f"**{cap10_count}/19 classes** reach usable recall at Cap 10 (only 20 images per class)")
        
    except Exception as e:
        st.error(f"Error loading cap progression: {e}")


if __name__ == "__main__":
    main()
