import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils import resample
import pickle

# Load CSV
data = pd.read_csv('Heart_Disease_Prediction.csv')

# Encode target: Absence = 0, Presence = 1
data['Heart Disease'] = data['Heart Disease'].map({'Absence': 0, 'Presence': 1})

# Features to use
feature_cols = ['Age', 'Sex', 'Chest pain type', 'BP', 'Cholesterol', 
                'ST depression', 'Slope of ST', 'Number of vessels fluro', 'Thallium']

X = data[feature_cols]
y = data['Heart Disease']

# Balance classes by upsampling minority
df_majority = data[data['Heart Disease'] == 0]
df_minority = data[data['Heart Disease'] == 1]

df_minority_upsampled = resample(df_minority,
                                 replace=True,
                                 n_samples=len(df_majority),
                                 random_state=42)

data_balanced = pd.concat([df_majority, df_minority_upsampled])

# Use balanced data
X_balanced = data_balanced[feature_cols]
y_balanced = data_balanced['Heart Disease']

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(X_balanced, y_balanced, test_size=0.2, random_state=42)

# Train RandomForest
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model
with open('heart_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("heart_model.pkl has been created successfully!")
