# ic50_train_model.py
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib

# Example dataset with IC50 values (in nM)
data = {
    "smiles": [
        "CC(=O)OC1=CC=CC=C1C(=O)O",       # Aspirin
        "CC(=O)NC1=CC=C(O)C=C1",          # Paracetamol
        "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",  # Ibuprofen
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"    # Caffeine
    ],
    "ic50": [9000, 3000, 10000, 800]  # Fake sample IC50 values
}
df = pd.DataFrame(data)

def featurize(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)

X = np.array([np.array(featurize(s)) for s in df["smiles"]])
y = df["ic50"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestRegressor(n_estimators=100)
model.fit(X_train, y_train)

joblib.dump(model, "ic50_model.pkl")
print("✅ Model trained and saved as ic50_model.pkl")
