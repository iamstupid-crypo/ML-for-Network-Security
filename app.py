# Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings

# Ignore future warnings for cleaner output
warnings.filterwarnings('ignore', category=FutureWarning)

# --- 1. Load the Dataset ---
# Make sure the 'cicids2017_cleaned.csv' file is in the same directory as this script
try:
    df = pd.read_csv('cicids2017_cleaned.csv')
    print("✅ Dataset loaded successfully.")
    print(f"Dataset shape: {df.shape}")
except FileNotFoundError:
    print("❌ Error: 'cicids2017_cleaned.csv' not found.")
    print("Please download the dataset from Kaggle and place it in the same folder as this script.")
    exit()

# --- 2. Data Preprocessing ---
# Display the column names to verify the target column
print("\nAvailable columns in dataset:")
print(df.columns.tolist())

# Identify the target column
# ⚠️ If your dataset uses a different name for the label (e.g. 'Label' or 'class'),
# replace 'Attack Type' below with the correct column name.
target_col = 'Attack Type'

if target_col not in df.columns:
    raise KeyError(f"❌ Column '{target_col}' not found in dataset. Please check column names.")

# a. Encode the target variable into numerical labels
label_encoder = LabelEncoder()
df['Label'] = label_encoder.fit_transform(df[target_col])

# b. Separate features (X) and target variable (y)
X = df.drop([target_col, 'Label'], axis=1)
y = df['Label']

print("\n✅ Data preprocessing complete. Features and target variable are ready.")
print(f"Number of features: {X.shape[1]}")
print(f"Target classes: {label_encoder.classes_}")

# --- 3. Split Data into Training and Testing Sets ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("\n📊 Data split into 80% training and 20% testing sets.")

# --- 4. Scale Numerical Features ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("⚙️ Features have been standardized (mean=0, variance=1).")

# --- 5. Train Random Forest Classifier ---
print("\n🚀 Training the Random Forest model... (this may take a few minutes)")
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1  # Use all CPU cores
)
model.fit(X_train_scaled, y_train)
print("✅ Model training complete.")

# --- 6. Make Predictions ---
print("\n🔍 Making predictions on the test set...")
y_pred = model.predict(X_test_scaled)
print("✅ Predictions complete.")

# --- 7. Model Evaluation ---
print("\n--- 📈 Model Evaluation Results ---")

# a. Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"🎯 Overall Accuracy: {accuracy:.4f}")

# b. Confusion Matrix
print("\n🧩 Confusion Matrix:")
conf_matrix = confusion_matrix(y_test, y_pred)
conf_matrix_df = pd.DataFrame(
    conf_matrix,
    index=label_encoder.classes_,
    columns=label_encoder.classes_
)
print(conf_matrix_df)

# c. Classification Report
print("\n📋 Classification Report:")
class_report = classification_report(
    y_test, y_pred, target_names=label_encoder.classes_
)
print(class_report)

# --- 8. Feature Importance (Optional but Useful) ---
import matplotlib.pyplot as plt

feature_importances = pd.Series(model.feature_importances_, index=X.columns)
top_features = feature_importances.sort_values(ascending=False).head(10)

plt.figure(figsize=(10, 6))
top_features.plot(kind='barh')
plt.title("Top 10 Most Important Features (Random Forest)")
plt.gca().invert_yaxis()
plt.xlabel("Feature Importance Score")
plt.show()
# import os

# print("📂 Current Working Directory:", os.getcwd())
# print("📄 Files in this directory:", os.listdir())
