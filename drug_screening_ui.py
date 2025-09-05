import gradio as gr
import joblib
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from PIL import Image

# Load models
clf_model = joblib.load("drug_model.pkl")   # Classification
reg_model = joblib.load("ic50_model.pkl")   # Regression

def featurize(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return np.array(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048))

def analyze_drug(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "Invalid SMILES", "N/A", None

    features = featurize(smiles)

    # Predict activity
    activity_pred = clf_model.predict([features])[0]
    activity_result = "Active" if activity_pred == 1 else "Inactive"

    # Predict IC50
    ic50_pred = reg_model.predict([features])[0]
    ic50_result = f"{ic50_pred:.2f} nM"

    # Generate 2D molecule image
    img = Draw.MolToImage(mol, size=(300, 300))
    
    return activity_result, ic50_result, img

# Gradio UI
gr.Interface(
    fn=analyze_drug,
    inputs=gr.Textbox(label="Enter Drug SMILES"),
    outputs=[
        gr.Textbox(label="Activity Prediction"),
        gr.Textbox(label="Predicted IC50 (nM)"),
        gr.Image(type="pil", label="Molecular Structure")
    ],
    title="Drug Screening + IC50 + Structure Viewer",
    description="Paste a drug SMILES to predict activity, potency, and view its 2D structure"
).launch()
