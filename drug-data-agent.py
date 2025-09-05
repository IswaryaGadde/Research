import gradio as gr
import pandas as pd
import numpy as np
import joblib
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from PIL import Image

# Load ML models
clf_model = joblib.load("drug_model.pkl")   # Classification model (Active/Inactive)
reg_model = joblib.load("ic50_model.pkl")   # Regression model (IC50)

def featurize(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return np.array(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048))
    except:
        return None

def predict_from_smiles(smiles):
    features = featurize(smiles)
    if features is None:
        return "❌ Invalid SMILES", "N/A", None

    activity = clf_model.predict([features])[0]
    ic50 = reg_model.predict([features])[0]
    activity_result = "🟢 Active" if activity == 1 else "🔴 Inactive"
    mol = Chem.MolFromSmiles(smiles)
    image = Draw.MolToImage(mol, size=(300, 300))
    return activity_result, f"{ic50:.2f} nM", image

def process_uploaded_file(file):
    try:
        if file.name.endswith(".xlsx"):
            df = pd.read_excel(file.name)
        elif file.name.endswith(".csv"):
            df = pd.read_csv(file.name)
        else:
            return "❌ Unsupported file type", None, None, None

        if 'smiles' not in df.columns:
            return "❌ No 'smiles' column found", None, None, None

        first_smiles = df['smiles'].iloc[0]
        activity, ic50, image = predict_from_smiles(first_smiles)
        return activity, ic50, image, df

    except Exception as e:
        return f"❌ Error: {str(e)}", None, None, None

# Gradio interface
demo = gr.Interface(
    fn=process_uploaded_file,
    inputs=gr.File(label="Upload Excel or CSV with SMILES column"),
    outputs=[
        gr.Textbox(label="Activity Prediction"),
        gr.Textbox(label="Predicted IC50 (nM)"),
        gr.Image(type="pil", label="Molecule Structure"),
        gr.Dataframe(label="Parsed File Preview")
    ],
    title="🧪 Drug Screening + IC50 + File Handler",
    description="Upload a .csv or .xlsx file with a 'smiles' column to get activity & IC50 prediction."
)

if __name__ == "__main__":
    demo.launch()
