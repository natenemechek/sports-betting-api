# src/predictor.py
import pandas as pd
from src.feature_engineer import engineer_features
from src.config import CONFIG

class SportsPredictor:
    def __init__(self, sport='nfl'):
        self.sport = sport
        self.model = None
        self.calibrator = None
        self.historical_df = None

    def train(self, df):
        from src.model_trainer import train_ats_model
        self.historical_df = df.copy()  # Store historical data
        df = engineer_features(df)
        X = df[CONFIG['features_ats']]
        y = df['Covered']
        self.model, self.calibrator = train_ats_model(X, y)

    def predict_week(self, upcoming_df, week):
        upcoming_df = engineer_features(upcoming_df, historical_df=self.historical_df)
        X = upcoming_df[CONFIG['features_ats']]
        probs = self.model.predict_proba(X)[:, 1]
        calibrated_probs = self.calibrator.predict_proba(probs.reshape(-1, 1))[:, 1]
        upcoming_df['ATS_Prob'] = calibrated_probs
        upcoming_df['ATS_Pick'] = upcoming_df.apply(
            lambda x: x['Team'] if x['ATS_Prob'] > 0.5 else x['Opp'], axis=1
        )
        return upcoming_df