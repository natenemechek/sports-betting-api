# test_predictor.py
from src.data_loader import load_team_data
from src.predictor import SportsPredictor
import pandas as pd

# Load historical data
df = load_team_data()
if df.empty:
    print("Failed to load data.")
    exit()

# Create mock upcoming games (Week 5 2025)
upcoming_games = pd.DataFrame({
    'Week': [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
    'Team': ['SEA', 'WAS', 'BAL', 'NO', 'NE', 'LV', 'DEN', 'DET', 'DAL', 'TEN', 'IND', 'JAX', 'LAC', 'PHI'],
    'Opp': ['ARI', 'ATL', 'KC', 'BUF', 'CAR', 'CHI', 'CIN', 'CLE', 'GB', 'HOU', 'LAR', 'SF', 'NYG', 'TB'],
    'Spread': [-1.5, -1.5, -2.5, 15.5, -5.5, -1.5, -7.5, -9.5, 6.5, 7.5, 3.5, 3.5, -6.5, -3.5],
    'Season': ['2025'] * 14
})

# Train predictor
predictor = SportsPredictor()
predictor.train(df)

# Predict
predictions = predictor.predict_week(upcoming_games, week=5)
print("Week 5 2025 Predictions:\n", predictions[['Week', 'Team', 'Opp', 'Spread', 'ATS_Prob', 'ATS_Pick']])