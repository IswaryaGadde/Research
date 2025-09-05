# train_model.py
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import numpy as np
import joblib

# Sample drug-like molecules
data = {
    'smiles': ['CC(=O)OC1=CC=CC=C1C(=O)O', 'CCN(CC)CCCC(C)NC1=C2C=CC=CC2=NC=C1'],
    'activity': [1, 0]
}
df = pd.DataFrame(data)

def featurize(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)

X = np.array([featurize(smi) for smi in df['smiles']])
X = np.array([np.array(fp) for fp in X])
y = df['activity']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# Save the model
joblib.dump(model, "drug_model.pkl")
print("✅ Model trained and saved.")
