# src/data_loader.py
import pandas as pd
import os
from src.config import CONFIG
from src.nfl_team_mapping import nfl_team_mapping

def load_team_data(directories=None, csv_files=None):
    if directories is None:
        directories = CONFIG['data_paths']['directories']
    if csv_files is None:
        csv_files = CONFIG['data_paths']['csv_files']

    all_data = []
    
    # Load CSVs first
    for csv_file in csv_files:
        if os.path.exists(csv_file):
            try:
                df = pd.read_csv(csv_file)
                # Make Covered binary: 1 for 'Won', 0 for 'Lost' or 'Push'
                df['Covered'] = df['vs. Line'].apply(lambda x: 1 if x == 'Won' else 0)
                df['Week'] = df['G#']
                season = csv_file.split('_')[-1].split('.')[0]
                df['Season'] = season
                df = df.rename(columns={
                    'G#': 'Game_Num',
                    'Opp': 'Opp',
                    'Spread': 'Spread',
                    'Over/Under': 'Total',
                    'Result': 'Result',
                    'vs. Line': 'ATS_Result',
                    'OU Result': 'OU_Result',
                    'source_file': 'Source_File',
                    'TEAM': 'Team'
                })
                df['Team_Score'] = df['Result'].apply(lambda x: int(x.split(', ')[1].split('-')[0]) if isinstance(x, str) else 0)
                df['Opp_Score'] = df['Result'].apply(lambda x: int(x.split(', ')[1].split('-')[1]) if isinstance(x, str) else 0)
                all_data.append(df)
            except Exception as e:
                print(f"Error loading CSV {csv_file}: {e}")
    
    # Fallback to Excel
    if not all_data:
        for dir_path in directories:
            if not os.path.exists(dir_path):
                print(f"Directory not found: {dir_path}")
                continue
            for file in os.listdir(dir_path):
                if file.endswith('.xls') or file.endswith('.xlsx'):
                    filepath = os.path.join(dir_path, file)
                    try:
                        df = pd.read_excel(filepath)
                        team = nfl_team_mapping.get(file, 'Unknown')
                        if team == 'Unknown':
                            print(f"Warning: No team mapping for {file}")
                        df['Team'] = team
                        df = df.rename(columns={
                            'Tm': 'Team_Score',
                            'Opp.1': 'Opp_Score',
                            'G#': 'Game_Num',
                            'Opp': 'Opp',
                            'Spread': 'Spread',
                            'Over/Under': 'Total',
                            'Result': 'Result',
                            'vs. Line': 'ATS_Result',
                            'OU Result': 'OU_Result'
                        })
                        df['Covered'] = df['ATS_Result'].apply(lambda x: 1 if x == 'Won' else 0)
                        df['Week'] = df['Game_Num']
                        season = os.path.basename(dir_path).split('_')[-1]
                        df['Season'] = season
                        all_data.append(df)
                    except Exception as e:
                        print(f"Error loading {file}: {e}")
    
    if not all_data:
        print("No data loaded. Check CSVs, directories, and files.")
        return pd.DataFrame()
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"Loaded {len(combined_df)} games for {combined_df['Team'].nunique()} teams across {combined_df['Season'].nunique()} seasons")
    return combined_df