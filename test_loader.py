# test_loader.py
from src.data_loader import load_team_data
df = load_team_data()
print(df.head())
print(df.columns)