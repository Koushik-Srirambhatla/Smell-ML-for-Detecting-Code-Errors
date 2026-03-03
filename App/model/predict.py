import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_model.joblib")

print(f"Loading model from: {MODEL_PATH}")
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
target_col = bundle["target_column"]
binary_top_class = bundle.get("binary_top_class")

CODE_SMELL_MAP = {
    0: "Brain Class",
    1: "Brain Method",
    2: "Class Change Pronenes",
    3: "Class Data Should be Private",
    4: "Complex Class",
    5: "Data Class",
    6: "Data Clump",
    7: "Dead Code",
    8: "Divergent Change",
    9: "Duplicate Code",
    10: "Feature Envy",
    11: "God Class",
    12: "Inappropriate Intimacy",
    13: "Large Class",
    14: "Lazy Class",
    15: "Long Method",
    16: "Long Parameter List",
    17: "Middle Man",
    18: "Parallel Inheritance",
    19: "Premitive Obsession",
    20: "Refused Parent Bequest",
    21: "Shotgun Surgery",
    22: "Spaghetti Code",
    23: "Speculative Generality",
    24: "Swiss Army Knife",
    25: "Switch Statement",
}

top_class_name = CODE_SMELL_MAP.get(binary_top_class, f"Label {binary_top_class}") if binary_top_class is not None else None
negative_class_name = f"Not {top_class_name}" if top_class_name else "Negative Class"


def decode_prediction(raw_prediction):
    raw_prediction = int(raw_prediction)
    classes = set(getattr(model, "classes_", []))
    if classes == {0, 1} and binary_top_class is not None:
        if raw_prediction == 1:
            resolved_label = int(binary_top_class)
            return resolved_label, CODE_SMELL_MAP.get(resolved_label, f"Label {resolved_label}")
        return -1, negative_class_name
    return raw_prediction, CODE_SMELL_MAP.get(raw_prediction, f"Label {raw_prediction}")


custom_input = {
    "Min": 0.951,
    "Median": 0.96,
    "Mean": 0.958,
    "SD": 0.964,
    "Max": 0.964,
    "Machine Learning Algorithm_labeled": 12,
    "Evaluation Metric_labeled": 2,
}
input_df = pd.DataFrame([custom_input])
raw_prediction = model.predict(input_df)[0]
prediction, smell_name = decode_prediction(raw_prediction)

print(f"\nPredicted Label: {prediction} -> Code Smell: {smell_name}")
