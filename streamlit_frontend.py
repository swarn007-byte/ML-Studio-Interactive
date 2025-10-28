import streamlit as st
import pandas as pd
import requests

st.set_page_config(layout="wide", page_title="Decision Tree Playground", page_icon="🌱")


st.markdown("""
<style>
body { background-color: #F5FBF8; }
.big-title { font-size: 3em; color: #18AD8E; font-weight: bold; text-align: center; margin-bottom: 0.7em; }
.sub-title { font-size: 1.4em; color: #297373; font-weight: 500; text-align: center; margin-bottom: 1.2em;}
.info-box {
    background: #e8f8f5;
    color: #185B5B;
    border-radius: 15px;
    padding: 1em;
    margin-bottom: 1em;
    font-size: 1.1em;
    border: 1px solid #93e0d7;
}
.notes-section {
    background: #fff;
    border-radius: 15px;
    border: 1.5px solid #d9f2ee;
    box-shadow: 0 2px 12px #d0f4ef2b;
    margin: 2em 0 1em 0;
    padding: 2em 2.5em;
    color: #145554;
}
.warning { color: #eb5757; font-weight: bold; }
.good-hint { color: #14806A; font-weight: bold; }
hr { border-top: 1.5px solid #acebe2;}
</style>
""", unsafe_allow_html=True)

# --- About the App Section ---
st.markdown('<div class="big-title">🌱 Decision Tree Hyperparameter Playground</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Upload a CSV, tune parameters, and visualize beautiful, interactive decision trees!</div>', unsafe_allow_html=True)
st.markdown('''
<div class="info-box">
<b>👋 Welcome!</b> This app helps you <b>understand Decision Trees</b> by letting you upload your own dataset, tweak every important parameter used in scikit-learn, and see instant visualizations plus <i>learning material</i> to guide you.
</div>
''', unsafe_allow_html=True)

with st.sidebar:
    st.header("🌿 Customize Tree")
    uploaded_file = st.file_uploader("📄 Upload CSV dataset", type="csv", help="Only CSV. E.g., Iris, Titanic, Titanic-cleaned, etc.")

    max_depth = st.slider("🌲 Max Depth",
                          1, 20, value=5,
                          help="How far can the tree split? Lower values = more regularization, less overfitting.")

    min_samples_split = st.slider("➗ Min Samples Split",
                                  2, 20, value=2,
                                  help="Minimum number of samples needed to split an internal node. Large values = shallower trees, fewer splits.")
    min_samples_leaf = st.slider("🌱 Min Samples Leaf",
                                 1, 20, value=1,
                                 help="Minimum samples on each leaf. Higher = smoother boundaries/less overfitting.")

    impurity_criterion = st.radio("📏 Impurity Criterion",
                                ["gini", "entropy"],
                                help="Gini is default for classification trees. Try entropy (information gain) for more mathy splits!")
    color_theme = st.selectbox("🎨 Tree Diagram Theme",
                               ["Soft Mint (Default)", "Charcoal", "Midnight", "Whiteboard"],
                               help="Changes the tree diagram colors in the future release.")

    st.markdown("""<hr style="margin: 0.2em;" />""", unsafe_allow_html=True)
    st.subheader("📘 Learning & Notes")
    with st.expander("Open: Learn Decision Trees  (with parameter guides!)", expanded=False):

        st.markdown("""
        **🌱 What's a Decision Tree?**
        - A classic ML algorithm for tabular data. Trees learn rules by splitting your data recursively.
        - Leaf nodes represent predictions (class or value).

        **🌳 Hyperparameters Explained:**
        - **Max Depth**: Maximum depth (levels) of your tree. 
            - **Low:** Prevents overfit, may underfit.
            - **High/None:** Finer structure, may overfit.
        - **Min Samples Split**: Least samples required to split any internal node. 
            - Setting higher = blocks tiny splits (less overfit).
        - **Min Samples Leaf**: Least samples required on a leaf.
            - High values = fewer, bigger, less noisy leaves.
        - **Criterion**: Score how splits are chosen.
            - Gini (default): Popular, fast.
            - Entropy: Based on information theory.

        **🔍 Pro Tips**
        - If your tree is one long branch, try lowering `min_samples_split` or increasing `max_depth`.
        - Try multiple runs! Data changes, hyperparameters matter.
        - Hover over controls (or see this tab) for what each option means.

        **💡 Common Use Cases:** Feature selection, explainability (white-box models), basic classifiers/regressors.

        **🚩 When NOT to Use Trees:** Highly collinear data, "blackbox" required, massive text/image data (use forests or boosting instead!).

        ---
        **📚 Decision Tree Resources:**
        - [scikit-learn docs](https://scikit-learn.org/stable/modules/tree.html)
        - [StatQuest Decision Trees](https://www.youtube.com/watch?v=7VeUPuFGJHk)
        - [Wikipedia](https://en.wikipedia.org/wiki/Decision_tree_learning)
        - [Explained Visually](http://www.r2d3.us/visual-intro-to-machine-learning-part-1/)
        ---
        # FAQ & Gotchas
        - If your tree is "boring" or only root/one split: check your target/labels, or you filtered to few columns.
        - Always select your categorical variable (class/label) as the target, never "id" or "row".

        **✨ Want to learn how the math works?** Many guides linked above go deep... or click *Show Example Code* below!
        """, unsafe_allow_html=True)

        with st.expander("Show Example: Python Decision Tree Code", expanded=False):
            st.code("""
from sklearn.tree import DecisionTreeClassifier
clf = DecisionTreeClassifier(max_depth=5, min_samples_split=3)
clf.fit(X, y)
            """)
        st.markdown("-------")

help_text = """
 - If your model is underfitting, try increasing max depth or decreasing min_samples_split/leaf.
 - Overfitting? Lower max_depth, raise min_samples_leaf, or try entropy.
"""

# ----- MAIN DATASET & MODEL WORKFLOW -----
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.markdown('<div class="sub-title">📊 Preview of Your Data</div>', unsafe_allow_html=True)
    st.dataframe(df.head(), width='stretch')
    valid_targets = [c for c in df.columns if c.lower() not in ['id', 'index', 'row']]
    target_col = st.selectbox("🎯 Select Target Column (your class/label variable):", options=valid_targets)

    st.markdown('<div class="sub-title">🔢 Class Distribution in Target</div>', unsafe_allow_html=True)
    st.pyplot(df[target_col].value_counts().plot.pie(autopct="%.1f%%", colors=["#18AD8E","#93e0d7","#88a9a1","#dbeeea"])\
        .get_figure())

    if min_samples_split <= min_samples_leaf:
        st.warning("⚠️ `Min Samples Split` should almost always be > `Min Samples Leaf` for healthy trees.", icon="⚠️")

    if st.button("🚀 Train & Visualize Decision Tree"):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
        data = {
            "max_depth": max_depth,
            "min_samples_split": min_samples_split,
            "min_samples_leaf": min_samples_leaf,
            "target_col": target_col,
        }
        res = requests.post("http://localhost:8000/train-tree/", files=files, data=data)
        if res.status_code == 200 and "tree_image_base64_svg" in res.json():
            svg_b64 = res.json()["tree_image_base64_svg"]
            svg_html = f'''
            <div style="text-align:center;">
            <object type="image/svg+xml" data="data:image/svg+xml;base64,{svg_b64}" width="90%" height="600"></object>
            <div style="color:#297373; margin-top:8px; font-size:1.08em;">Decision Tree Visualization</div>
            </div>
            '''
            st.markdown(svg_html, unsafe_allow_html=True)
            st.success("🌱 Done! Visualization above. Play more with hyperparameters or try your own data.", icon="🌈")
        else:
            st.error("Backend error or missing visualization: " + res.text)
else:
    st.info("Upload a dataset to begin the magic! (e.g. Iris)")

st.markdown('<div style="margin-top:2.5em; color:#145554; font-size:0.95em;">⚡ Made with love for learners — by Swarn.<br/>'
            '<i>Tip: Try different max depths &amp; sample sizes for real intuition 💡</i></div>', unsafe_allow_html=True)

# -- End of file --
