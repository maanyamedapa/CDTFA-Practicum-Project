"""
process.py
Cleans data, merges sources, and applies log transformations for the Heckman Model.
"""
import pandas as pd
import numpy as np

def clean_and_merge(cannabis_df, census_df, disp_counts_df):
    # 1. Standardize City names for safe merging
    cannabis_df['City_Merge'] = cannabis_df['City'].astype(str).str.strip().str.lower()
    census_df['City_Merge'] = census_df['City'].astype(str).str.strip().str.lower()
    disp_counts_df['City_Merge'] = disp_counts_df['City_Clean'].astype(str).str.strip().str.lower()
    
    # 2. Sequential Merges
    df = pd.merge(cannabis_df, census_df, on='City_Merge', how='left')
    df = pd.merge(df, disp_counts_df[['City_Merge', 'Disp_Count']], on='City_Merge', how='left')
    
    # 3. Clean variable names to be Statsmodels friendly
    df.columns = df.columns.str.replace(' ', '_').str.lower()
    df = df.rename(columns={
        'pol_ideology_dem_pct': 'dem_pct',
    })
    
    # 4. Handle Dispensary Count NaNs
    df['disp_count'] = df['disp_count'].fillna(0)
    
    # 5. Handle Tax Rate
    if 'tax_rate_retailing' in df.columns:
        df['tax_rate_clean'] = df['tax_rate_retailing'].astype(str).str.extract(r'(\d+\.?\d*)').astype(float)
    else:
        df['tax_rate_clean'] = 0.0
    df['tax_rate_clean'] = df['tax_rate_clean'].fillna(0)

    # 6. Apply Log Transformations
    df['log_population'] = np.log(df['population'].replace(0, np.nan))
    df['log_income'] = np.log(df['median_income'].replace(0, np.nan))
    df['log_per_cap_rev'] = np.log(df['per_cap_rev'].replace(0, np.nan))
    
    return df

def prep_for_heckman(df):
    """Isolates the complete cases required to run the regression matrices."""
    required_cols = [
        'city_legality', 'log_population', 'log_income', 'median_age', 
        'pct_hispanic', 'pct_white', 'dem_pct', 'disp_count'
    ]
    return df.dropna(subset=required_cols).copy()
