# src/main.py
from fastapi import FastAPI
from src.predictor import SportsPredictor
from src.data_loader import load_team_data
from src.config import CONFIG
import pandas as pd
import numpy as np

app = FastAPI()
predictor = SportsPredictor()

@app.on_event("startup")
def startup_event():
    df = load_team_data()
    if not df.empty:
        predictor.train(df)
        print("Model trained on startup")

@app.get("/predict/nfl/week/{week}")
def predict_nfl_week(week: int):
    # Mock upcoming games for Week 5 2025 (replace with real data source, e.g., The Odds API)
    upcoming_games = pd.DataFrame({
        'Week': [5] * 14,  # Updated to Week 5
        'Team': ['SEA', 'WAS', 'BAL', 'NO', 'NE', 'LV', 'DEN', 'DET', 'DAL', 'TEN', 'IND', 'JAX', 'LAC', 'PHI'],
        'Opp': ['ARI', 'ATL', 'KC', 'BUF', 'CAR', 'CHI', 'CIN', 'CLE', 'GB', 'HOU', 'LAR', 'SF', 'NYG', 'TB'],
        'Spread': [-1.5, -1.5, -2.5, 15.5, -5.5, -1.5, -7.5, -9.5, 6.5, 7.5, 3.5, 3.5, -6.5, -3.5],
        'Season': ['2025'] * 14
    })
    predictions = predictor.predict_week(upcoming_games, week)
    return predictions[['Week', 'Team', 'Opp', 'Spread', 'ATS_Prob', 'ATS_Pick']].to_dict(orient='records')

@app.get("/features/importance")
def get_feature_importance():
    if predictor.model is None:
        return {"error": "Model not trained"}
    try:
        rf_importance = predictor.model.named_estimators_['rf'].feature_importances_
        xgb_importance = predictor.model.named_estimators_['xgb'].feature_importances_
        lgb_importance = predictor.model.named_estimators_['lgb'].feature_importances_
        lgb_importance = lgb_importance / np.max(lgb_importance) if np.max(lgb_importance) > 0 else lgb_importance
        weighted_importance = (rf_importance + xgb_importance + lgb_importance) / 3
        return {
            "features": CONFIG['features_ats'],
            "importance": weighted_importance.tolist()
        }
    except Exception as e:
        return {"error": f"Failed to compute feature importance: {str(e)}"}

@app.get("/health")
def health_check():
    return {"status": "API is running"}