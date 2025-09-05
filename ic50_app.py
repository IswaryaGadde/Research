# ic50_app.py
import gradio as gr
import joblib
from rdkit import Chem
from rdkit.Chem import AllChem
import numpy as np

# Load the trained IC50 regression model
model = joblib.load("ic50_model.pkl")

def featurize(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    return np.array(fp)

def predict_ic50(smiles):
    features = featurize(smiles)
    if features is None:
        return "❌ Invalid SMILES"
    pred = model.predict([features])[0]
    return f"Predicted IC50: {pred:.2f} nM"

gr.Interface(
    fn=predict_ic50,
    inputs=gr.Textbox(label="Enter Drug SMILES"),
    outputs="text",
    title="💊 Drug Potency Predictor",
    description="Predicts IC50 (nM) from molecular structure using Random Forest"
).launch()
