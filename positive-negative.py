import gradio as gr
import joblib
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Draw

# Load IC50 prediction model
# To build this IC50 prediction model, I started by referring to online resources and a 
# few research papers, including ones from ChemCrow, to understand the concept of IC50 thoroughly.
# While I initially used some base code available online, 
# I made a lot of changes to customize it for our specific use case. 
# These changes involved tweaking the logic, improving the user flow, 
# and adapting the model for more flexible drug identification.
# For handling chemical data and generating molecular structures, I used the RDKit library — 
# specifically the AllChem and Draw modules — which helped display molecule structures 
# and extract useful features from SMILES strings. 
# Most of the chemistry-related processing and visualization in the app was implemented by me.
# after experimenting and understanding how RDKit works.
# Overall, the final model is the result of combining external resources with my own research, 
# experimentation, and hands-on development to create a working and interactive IC50 predictor. 

reg_model = joblib.load("ic50_model.pkl")

def featurize(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return np.array(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048))

def is_same_structure(smiles1, smiles2):
    mol1 = Chem.MolFromSmiles(smiles1)
    mol2 = Chem.MolFromSmiles(smiles2)
    if mol1 is None or mol2 is None:
        return False
    return Chem.MolToInchiKey(mol1) == Chem.MolToInchiKey(mol2)

def drug_identifier(input_smiles, target_smiles, drug_name):
    mol = Chem.MolFromSmiles(input_smiles)
    if mol is None:
        return "Invalid input SMILES", "N/A", None

    target_mol = Chem.MolFromSmiles(target_smiles)
    if target_mol is None:
        return "Invalid target drug SMILES", "N/A", None

    # Check if input structure matches target drug structure
    if is_same_structure(input_smiles, target_smiles):
        drug_presence = f"✅ Positive ({drug_name} is present)"
    else:
        drug_presence = f"❌ Negative ({drug_name} not present)"

    # Predict IC50 potency
    features = featurize(input_smiles)
    if features is None:
        return drug_presence, "Feature extraction failed", None

    ic50_pred = reg_model.predict([features])[0]
    ic50_result = f"{ic50_pred:.2f} nM"

    # Generate molecular structure
    img = Draw.MolToImage(mol, size=(300, 300))

    return drug_presence, ic50_result, img

# Gradio Interface Setup
interface = gr.Interface(
    fn=drug_identifier,
    inputs=[
        gr.Textbox(label="Enter Input Drug SMILES"),
        gr.Textbox(label="Enter Target Drug SMILES (to detect presence)"),
        gr.Textbox(label="Enter Target Drug Name")
    ],
    outputs=[
        gr.Textbox(label="Drug Identification Result"),
        gr.Textbox(label="Predicted IC50 (nM)"),
        gr.Image(type="pil", label="Input Drug Structure")
    ],
    title="Universal Drug Identifier & IC50 Predictor",
    description="Input any drug SMILES, specify target drug SMILES to dynamically detect presence, predict potency, and visualize the structure."
)

interface.launch()
