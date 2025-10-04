# src/model_trainer.py
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from src.config import CONFIG

def train_ats_model(X, y):
    rf = RandomForestClassifier(**CONFIG['model_params']['rf'])
    xgb = XGBClassifier(**CONFIG['model_params']['xgb'])
    lgb = LGBMClassifier(**CONFIG['model_params']['lgb'])
    ensemble = VotingClassifier(estimators=[('rf', rf), ('xgb', xgb), ('lgb', lgb)], voting='soft')
    ensemble.fit(X, y)
    calibrator = LogisticRegression().fit(ensemble.predict_proba(X)[:, 1].reshape(-1, 1), y)
    print(f"Train ROC-AUC: {roc_auc_score(y, ensemble.predict_proba(X)[:, 1]):.4f}")
    return ensemble, calibrator