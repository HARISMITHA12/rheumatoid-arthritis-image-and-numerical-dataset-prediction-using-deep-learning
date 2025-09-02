import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

# ==============================
# CONFIGURATION
# ==============================
DATA_PATH = r"C:\Users\WELCOME\PycharmProjects\ra_detection_project\numerical\numerical_dataset.csv"
MODEL_PATH = r"C:\Users\WELCOME\PycharmProjects\ra_detection_project\numerical\numerical_model.h5"
SCALER_PATH = r"C:\Users\WELCOME\PycharmProjects\ra_detection_project\numerical\numerical_scaler.pkl"
TARGET_COLUMN = "Disease"
FEATURES = ["Age", "Gender", "ESR", "CRP", "RF", "Anti-CCP"]  # Only these
VALID_CLASSES = ["Rheumatoid Arthritis", "Normal"]
# ==============================

# Load dataset
df = pd.read_csv(DATA_PATH)

# Filter only valid classes
df = df[df[TARGET_COLUMN].isin(VALID_CLASSES)].copy()

# Encode target labels
label_encoder = LabelEncoder()
df[TARGET_COLUMN] = label_encoder.fit_transform(df[TARGET_COLUMN])  # RA=1, Normal=0

# Select only the chosen features
X = df[FEATURES].copy()
y = df[TARGET_COLUMN]

# Encode categorical if needed
for col in X.columns:
    if X[col].dtype == 'object':
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

# Handle missing values
X = X.fillna(0)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save scaler
joblib.dump(scaler, SCALER_PATH)
print(f"Scaler saved to {SCALER_PATH}")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Build DNN model
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Train model
model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=50,
    batch_size=8,
    verbose=1
)

# Save model
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
model.save(MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")
