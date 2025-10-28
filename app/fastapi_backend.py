from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_graphviz
from sklearn.preprocessing import LabelEncoder
import graphviz
import io
import base64
import traceback

app = FastAPI()

@app.get("/")
def root():
    return {"message": "FastAPI backend is running!"}

@app.post("/train-tree/")
async def train_tree(
    file: UploadFile = File(...),
    max_depth: int = Form(5),
    min_samples_split: int = Form(2),
    min_samples_leaf: int = Form(1),
    target_col: str = Form(...)
):
    contents = await file.read()
    try:
        df = pd.read_csv(io.StringIO(contents.decode()))
        if target_col not in df.columns:
            return JSONResponse(status_code=400, content={"error": f"Target column '{target_col}' not found in dataset."})
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": f"Could not read CSV: {str(e)}"})

    if target_col.lower() == "id":
        return JSONResponse(status_code=400, content={"error": "Please select a valid label/target column, not 'Id'."})

    drop_cols = [target_col]
    if "Id" in df.columns:
        drop_cols.append("Id")

    features = df.drop(columns=drop_cols)
    # Universal encoding: turn all non-numeric columns into numeric labels
    for col in features.columns:
        if features[col].dtype == "object" or str(features[col].dtype).startswith("category"):
            features[col] = LabelEncoder().fit_transform(features[col].astype(str))
    y = df[target_col]
    # Encode target if categorical
    if y.dtype == "object" or str(y.dtype).startswith("category"):
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y.astype(str))
        class_names = list(label_encoder.classes_)
    else:
        class_names = [str(cls) for cls in pd.unique(y)]

    try:
        clf = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=42
        )
        clf.fit(features.values, y)
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": f"Error training Decision Tree: {str(e)}"})

    try:
        dot_data = export_graphviz(
            clf,
            out_file=None,
            feature_names=list(features.columns),
            class_names=[str(cls) for cls in class_names],
            filled=True,
            rounded=True,
            special_characters=True
        )
        src = graphviz.Source(dot_data)
        svg_data = src.pipe(format="svg")
        if svg_data is None:
            raise RuntimeError("graphviz returned no data. Ensure 'dot' is installed on your system.")
        image_base64 = base64.b64encode(svg_data).decode('utf-8')
    except Exception as e:
        return JSONResponse(
            status_code=400,
            content={
                "error": f"SVG render error: {str(e)}",
                "trace": traceback.format_exc()
            }
        )
    return {"tree_image_base64_svg": image_base64}
