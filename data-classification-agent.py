
import gradio as gr
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tempfile
import torch
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Load Flan-T5
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")

def flan_explanation(prompt: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    outputs = model.generate(**inputs, max_new_tokens=300)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

def analyze_best_column(file):
    if file.name.endswith(".csv"):
        df = pd.read_csv(file.name)
    else:
        df = pd.read_excel(file.name)
    df.columns = df.columns.str.strip()

    full_describe = df.describe(include='all').to_string()
    summary_results = f"📊 Dataset Summary (df.describe(include='all')):\n{full_describe}\n\n"

    best_accuracy = 0
    best_output = ""
    
    for target in df.columns:
        if df[target].nunique() < 2 or df[target].nunique() > len(df) * 0.9:
            continue  # skip low/very high cardinality targets

        try:
            X = df.drop(columns=[target]).copy()
            y = df[target].copy()

            for col in X.select_dtypes(include='object').columns:
                X[col] = LabelEncoder().fit_transform(X[col])
            if y.dtype == 'object':
                y = LabelEncoder().fit_transform(y)

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            clf = RandomForestClassifier(random_state=42)
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)

            acc = accuracy_score(y_test, y_pred)
            if acc > best_accuracy:
                report = classification_report(y_test, y_pred)
                importances = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)

                prompt = f"""
We tried to predict the column '{target}' using the rest of the dataset.
Accuracy: {acc:.4f}
Classification report:
{report}
Feature importances:
{importances.to_string()}
Explain the model performance and results in simple terms.
"""
                explanation = flan_explanation(prompt)

                best_output = f"{summary_results}"
                best_output += f"Best Target Column: {target}\n"
                best_output += f"{report}\n"
                best_output += f"Accuracy: {acc:.4f}\n"
                best_output += f"Feature Importances:\n{importances.to_string()}\n"
                best_output += f"Explanation:\n{explanation}\n\n"
                best_accuracy = acc

        except Exception as e:
            continue  # skip columns that raise errors

    if best_output:
        return best_output
    else:
        return "Could not perform analysis on any column. Please check your data."



demo = gr.Interface(
    fn=analyze_best_column,
    inputs=gr.File(label="Upload CSV or Excel File"),
    outputs=gr.Textbox(label="Best Single Column Analysis"),
    title="LLM-Powered Best Column Predictor",
    description="Finds the single best target column for classification and explains the results using Flan-T5."
)


if __name__ == "__main__":
    demo.launch()
