# test_pipeline.py
from src.data_loader import load_team_data
from src.feature_engineer import engineer_features
from src.model_trainer import train_ats_model
from src.config import CONFIG  # Added import

# Load data
df = load_team_data()
if df.empty:
    print("Failed to load data. Check paths and files.")
    exit()

# Engineer features
df = engineer_features(df)

# Train model
X = df[CONFIG['features_ats']]
y = df['Covered']
model, calibrator = train_ats_model(X, y)
print("Model trained successfully!")