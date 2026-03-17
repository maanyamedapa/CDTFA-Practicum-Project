# src/process.py
import pandas as pd
import numpy as np

def clean_and_merge(cannabis_df, census_df, disp_counts_df):
    """
    Merges the cannabis panel data with static Census demographics AND 
    local dispensary counts, creating the econometric variables needed 
    for the Heckman model.
    """
    # 1. Standardize City names (lowercase, strip whitespace) for safer merging
    cannabis_df['City_Merge'] = cannabis_df['City'].astype(str).str.strip().str.lower()
    census_df['City_Merge'] = census_df['City'].astype(str).str.strip().str.lower()
    disp_counts_df['City_Merge'] = disp_counts_df['City'].astype(str).str.strip().str.lower()
    
    # 2. Merge Data (Census first, then Dispensary Counts)
    df = pd.merge(cannabis_df, census_df, on='City_Merge', how='left')
    df = pd.merge(df, disp_counts_df[['City_Merge', 'Disp_Count']], on='City_Merge', how='left')
    
    # 3. Clean Variable Names to be Stata/Statsmodels friendly (no spaces)
    df.columns = df.columns.str.replace(' ', '_').str.lower()
    df = df.rename(columns={
        'pol_ideology_dem_pct': 'dem_pct',
        'per_capita_sales': 'per_cap_rev'
    })
    
    # 4. Handle Dispensary Count NaNs
    # If a city isn't in the state's active registry, it has 0 dispensaries.
    df['disp_count'] = df['disp_count'].fillna(0)
    
    # 5. Handle Tax Rate (Extract numeric value from strings like "up to 15%")
    df['tax_rate_clean'] = df['tax_rate_retailing'].astype(str).str.extract(r'(\d+\.?\d*)').astype(float)
    df['tax_rate_clean'] = df['tax_rate_clean'].fillna(0) # Assume 0 for banned cities

    # 6. Apply Log Transformations (As specified in your methodology)
    # We use np.log() but handle zeros/NaNs carefully to avoid -inf
    df['log_population'] = np.log(df['population'].replace(0, np.nan))
    df['log_income'] = np.log(df['median_income'].replace(0, np.nan))
    
    # 7. For the outcome equation, we want log of revenue. 
    # (Only needed for legal cities, so we leave 0s as NaNs to be dropped in stage 2)
    df['log_per_cap_rev'] = np.log(df['per_cap_rev'].replace(0, np.nan))
    
    return df

def prep_for_heckman(df):
    """
    Drops rows with missing critical values to ensure matrices align 
    for the two-step model.
    """
    required_cols = [
        'city_legality', 'log_population', 'log_income', 'median_age', 
        'pct_hispanic', 'pct_white', 'dem_pct', 'disp_count'
    ]
    return df.dropna(subset=required_cols).copy()
