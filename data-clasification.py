import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

dataset = pd.read_excel('C:\\Users\\gadde\\OneDrive\\Desktop\\UAH-Research\\chem_agent_demo\\dataset.xlsx', 
                     sheet_name=None)

data = pd.concat(dataset.values(), ignore_index=True)
feature_encoder = LabelEncoder()

data.iloc[:, 6] = feature_encoder.fit_transform(data.iloc[:, 6])

feature = data.iloc[:, :-1]  
#print(feature)
label = data.iloc[:, -1]
#print(label)


feature_train, feature_test, label_train, label_test = train_test_split(feature, label, test_size=0.4, random_state=42)
feature_test, feature_val, label_test, label_val = train_test_split(feature_test, label_test, test_size=0.5, random_state=42)
#print(feature_test)
print(feature_train.describe())
print(feature_test.describe())

scaler = StandardScaler()
train_feature_scaled = scaler.fit_transform(feature_train)
test_feature_scaled = scaler.transform(feature_test)

#print(train_feature_scaled)
#print(test_feature_scaled)

train_labels_scaled = np.array(label_train)
#print(train_labels_scaled)
test_labels_scaled = np.array(label_test)

classifier = RandomForestClassifier(n_estimators=200, random_state=100, max_depth=20)
classifier.fit(train_feature_scaled, train_labels_scaled)

test_labels_pred = classifier.predict(test_feature_scaled)


print(classification_report(test_labels_scaled, test_labels_pred, zero_division=1))
print("Accuracy:", accuracy_score(test_labels_scaled, test_labels_pred))
