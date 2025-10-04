# src/feature_engineer.py
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from src.config import CONFIG
from src.mappings import team_elo, team_injuries, public_ats_pct_fav, line_movement, rest_days_team, rest_days_opp, offseason_impact

def engineer_features(df, historical_df=None):
    features = CONFIG['features_ats']
    # Use historical_df for groupby-based features if provided, else use df
    data_for_groupby = historical_df if historical_df is not None else df

    # Simple mappings
    df['Team_Elo'] = df['Team'].map(team_elo)
    df['Opp_Elo'] = df['Opp'].map(team_elo)
    df['Elo_Diff'] = df['Team_Elo'] - df['Opp_Elo']
    df['Injury_Count_Team'] = df['Team'].map(team_injuries)
    df['Injury_Count_Opp'] = df['Opp'].map(team_injuries)
    df['public_ats_pct_fav'] = df['Team'].map(public_ats_pct_fav)
    df['line_movement'] = df['Team'].map(line_movement)
    df['rest_days_team'] = df['Team'].map(rest_days_team)
    df['rest_days_opp'] = df['Opp'].map(rest_days_opp)
    df['offseason_impact'] = df['Team'].map(offseason_impact)
    
    # Team stats (use historical_df for past seasons)
    team_ppg = data_for_groupby.groupby(['Team', 'Season'])['Team_Score'].mean().fillna(22.0).to_dict()
    opp_ppg_allowed = data_for_groupby.groupby(['Opp', 'Season'])['Opp_Score'].mean().fillna(22.0).to_dict()
    df['Team_PPG'] = df.apply(lambda x: team_ppg.get((x['Team'], str(int(x['Season']) - 1)), 22.0) if x['Season'] == '2025' else team_ppg.get((x['Team'], x['Season']), 22.0), axis=1)
    df['Opp_PPG_Allowed'] = df.apply(lambda x: opp_ppg_allowed.get((x['Opp'], str(int(x['Season']) - 1)), 22.0) if x['Season'] == '2025' else opp_ppg_allowed.get((x['Opp'], x['Season']), 22.0), axis=1)
    df['PPG_Diff'] = df['Team_PPG'] - df['Opp_PPG_Allowed']
    
    # Score volatility
    team_score_vol = data_for_groupby.groupby(['Team', 'Season'])['Team_Score'].std().fillna(0).to_dict()
    opp_score_vol = data_for_groupby.groupby(['Opp', 'Season'])['Opp_Score'].std().fillna(0).to_dict()
    df['Team_Score_Volatility'] = df.apply(lambda x: team_score_vol.get((x['Team'], str(int(x['Season']) - 1)), 0) if x['Season'] == '2025' else team_score_vol.get((x['Team'], x['Season']), 0), axis=1)
    df['Opp_Score_Volatility'] = df.apply(lambda x: opp_score_vol.get((x['Opp'], str(int(x['Season']) - 1)), 0) if x['Season'] == '2025' else opp_score_vol.get((x['Opp'], x['Season']), 0), axis=1)
    
    # Past win rate and spread cover rate
    df['Past_Win_Rate'] = data_for_groupby.groupby(['Team', 'Season'])['Covered'].transform(lambda x: x.expanding().mean().shift().fillna(0.5)) if 'Covered' in df.columns else 0.5
    df['Team_Spread_Cover_Rate'] = data_for_groupby.groupby(['Team', 'Season'])['Covered'].transform('mean').fillna(0.5) if 'Covered' in df.columns else 0.5
    
    # Pace (games played per season, simplified)
    team_pace = data_for_groupby.groupby(['Team', 'Season'])['Game_Num'].count().fillna(17).to_dict()
    df['team_pace'] = df.apply(lambda x: team_pace.get((x['Team'], str(int(x['Season']) - 1)), 17) if x['Season'] == '2025' else team_pace.get((x['Team'], x['Season']), 17), axis=1)
    df['opp_pace'] = df.apply(lambda x: team_pace.get((x['Opp'], str(int(x['Season']) - 1)), 17) if x['Season'] == '2025' else team_pace.get((x['Opp'], x['Season']), 17), axis=1)
    
    # Red zone efficiency (simplified as score ratio)
    team_red_zone = data_for_groupby.groupby(['Team', 'Season'])['Team_Score'].apply(lambda x: (x / x.max()).mean() if x.size > 0 and x.max() > 0 else 0.57).to_dict()
    df['red_zone_efficiency_team'] = df.apply(lambda x: team_red_zone.get((x['Team'], str(int(x['Season']) - 1)), 0.57) if x['Season'] == '2025' else team_red_zone.get((x['Team'], x['Season']), 0.57), axis=1)
    df['red_zone_efficiency_opp'] = df.apply(lambda x: team_red_zone.get((x['Opp'], str(int(x['Season']) - 1)), 0.57) if x['Season'] == '2025' else team_red_zone.get((x['Opp'], x['Season']), 0.57), axis=1)
    
    # Defensive DVOA (simplified)
    team_dvoa_def = data_for_groupby.groupby(['Team', 'Season'])['Opp_Score'].apply(lambda x: (x.mean() - data_for_groupby['Opp_Score'].mean()) / data_for_groupby['Opp_Score'].std() if x.size > 0 and x.std() > 0 else 0.0).to_dict()
    df['team_dvoa_def'] = df.apply(lambda x: team_dvoa_def.get((x['Team'], str(int(x['Season']) - 1)), 0.0) if x['Season'] == '2025' else team_dvoa_def.get((x['Team'], x['Season']), 0.0), axis=1)
    df['opp_dvoa_def'] = df.apply(lambda x: team_dvoa_def.get((x['Opp'], str(int(x['Season']) - 1)), 0.0) if x['Season'] == '2025' else team_dvoa_def.get((x['Opp'], x['Season']), 0.0), axis=1)
    
    # Turnover diff (simplified as win rate)
    team_turnover_diff = data_for_groupby.groupby(['Team', 'Season'])['Covered'].mean().fillna(0.5).to_dict()
    df['turnover_diff_team'] = df.apply(lambda x: team_turnover_diff.get((x['Team'], str(int(x['Season']) - 1)), 0.0) if x['Season'] == '2025' else team_turnover_diff.get((x['Team'], x['Season']), 0.0), axis=1)
    df['turnover_diff_opp'] = df.apply(lambda x: team_turnover_diff.get((x['Opp'], str(int(x['Season']) - 1)), 0.0) if x['Season'] == '2025' else team_turnover_diff.get((x['Opp'], x['Season']), 0.0), axis=1)
    
    # QB rating diff (simplified)
    team_qb_rating_diff = data_for_groupby.groupby(['Team', 'Season'])['Team_Score'].apply(lambda x: (x.mean() - data_for_groupby['Team_Score'].mean()) / data_for_groupby['Team_Score'].std() if x.size > 0 and x.std() > 0 else 0.0).to_dict()
    df['qb_rating_diff_team'] = df.apply(lambda x: team_qb_rating_diff.get((x['Team'], str(int(x['Season']) - 1)), 0.0) if x['Season'] == '2025' else team_qb_rating_diff.get((x['Team'], x['Season']), 0.0), axis=1)
    
    # Placeholders
    df['Temperature'] = 70.0
    df['Wind'] = 5.0
    df['Precipitation'] = 0.0
    df['Wind_Category'] = 0
    df['Home'] = df['Opp'].apply(lambda x: 1 if '@' not in x else 0)
    df['Spread_Sign'] = df['Spread'].apply(lambda x: 1 if x > 0 else -1 if x < 0 else 0)
    df['Opp_Win_Pct'] = 0.5  # Placeholder
    df['Off_PPG_Team'] = df['Team_PPG']
    df['Def_PPG_Opp'] = df['Opp_PPG_Allowed']
    df['Head_To_Head_Cover'] = 0.5  # Placeholder
    
    # Impute missing values
    imputer = SimpleImputer(strategy='median')
    df[features] = imputer.fit_transform(df[features])
    
    return df