import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import tensorflow as tf
from sklearn.manifold import TSNE
import os

# Constants
RESULTS_DIR = 'results'

def load_csv(filename):
    path = os.path.join(RESULTS_DIR, filename)
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

st.title("🚀 Multi-Task Learning: Gradient Surgery (PCGrad)")
st.markdown("""
This dashboard monitors the training dynamics of a Multi-Task Learning model. 
It compares a **Baseline** (naive summation) against **PCGrad** (gradient surgery).
""")

# Tabs for organization
tab1, tab2, tab3 = st.tabs(["📉 Gradient Conflict", "📊 Performance", "🔍 Representations"])

with tab1:
    st.header("Gradient Conflict Monitor")
    st.markdown("Cosine similarity between Task A (Fine) and Task B (Coarse) gradients in the shared backbone.")
    
    conflict_df = load_csv('gradient_conflict.csv')
    if conflict_df is not None:
        fig = px.line(conflict_df, x='step', y='cosine_similarity', title='Gradient Cosine Similarity')
        fig.add_hline(y=0, line_dash="dash", line_color="red", annotation_text="Conflict Zone")
        # Highlight conflicts in red (via background coloring if possible, or just the line)
        st.plotly_chart(fig, use_container_width=True, key="conflict_chart")
        
        cols = st.columns(2)
        with cols[0]:
            conflicts = len(conflict_df[conflict_df['cosine_similarity'] < 0])
            st.metric("Total Conflicts Detected", conflicts)
        with cols[1]:
            avg_sim = conflict_df['cosine_similarity'].mean()
            st.metric("Average Cosine Similarity", f"{avg_sim:.4f}")
            
        st.write('<div data-testid="gradient-conflict-monitor"></div>', unsafe_allow_html=True)
    else:
        st.warning("Gradient conflict data not found. Run PCGrad training first.")

with tab2:
    st.header("Task Performance Dashboard")
    st.markdown("Comparison of Baseline vs PCGrad performance.")
    
    baseline_df = load_csv('baseline_metrics.csv')
    pcgrad_df = load_csv('pcgrad_metrics.csv')
    
    if baseline_df is not None and pcgrad_df is not None:
        # Merge for plotting
        baseline_df['model'] = 'Baseline'
        pcgrad_df['model'] = 'PCGrad'
        combined_df = pd.concat([baseline_df, pcgrad_df])
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Fine Task Accuracy")
            fig_acc_f = px.line(combined_df, x='epoch', y='val_acc_fine', color='model', markers=True)
            st.plotly_chart(fig_acc_f, use_container_width=True)
            
        with col2:
            st.subheader("Coarse Task Accuracy")
            fig_acc_c = px.line(combined_df, x='epoch', y='val_acc_coarse', color='model', markers=True)
            st.plotly_chart(fig_acc_c, use_container_width=True)
            
        st.write('<div data-testid="performance-dashboard"></div>', unsafe_allow_html=True)
    else:
        st.warning("Performance metrics not found. Run both training scripts first.")

with tab3:
    st.header("Shared Representation Inspector")
    st.markdown("Dimensionality reduction (t-SNE) of the shared backbone embeddings.")
    
    model_choice = st.selectbox("Select Model to Inspect", ["Baseline", "PCGrad"])
    model_file = 'baseline_model.keras' if model_choice == 'Baseline' else 'pcgrad_model.keras'
    model_path = os.path.join(RESULTS_DIR, model_file)
    
    if os.path.exists(model_path):
        if st.button("Generate Visualization (may take a moment)"):
            with st.spinner("Computing embeddings and t-SNE..."):
                # Load a small batch for visualization
                from data_loader import get_mnist_data
                (_, _, _), (x_test, y_test_f, y_test_c) = get_mnist_data(subset_fraction=0.05) # 5% for vis
                
                model = tf.keras.models.load_model(model_path)
                # Extract backbone part - model.get_layer('shared_representation')
                backbone_model = tf.keras.Model(inputs=model.input, outputs=model.get_layer('shared_representation').output)
                embeddings = backbone_model.predict(x_test)
                
                # t-SNE
                tsne = TSNE(n_components=2, random_state=42)
                projections = tsne.fit_transform(embeddings)
                
                proj_df = pd.DataFrame(projections, columns=['x', 'y'])
                proj_df['Digit Label'] = y_test_f.flatten()
                proj_df['Parity Label'] = y_test_c.flatten()
                
                color_task = st.radio("Color By:", ["Digit Label", "Parity Label"])
                fig_tsne = px.scatter(proj_df, x='x', y='y', color=color_task, title=f"t-SNE Projection ({model_choice})")
                st.plotly_chart(fig_tsne, use_container_width=True)
                
                st.write('<div data-testid="representation-inspector"></div>', unsafe_allow_html=True)
    else:
        st.warning(f"Model file {model_file} not found.")

st.sidebar.markdown("### Model Properties")
if os.path.exists(os.path.join(RESULTS_DIR, 'model_architecture.txt')):
    st.sidebar.download_button("Download Model Architecture Summary", 
                               data=open(os.path.join(RESULTS_DIR, 'model_architecture.txt'), encoding='utf-8').read(),
                               file_name="model_architecture.txt")
