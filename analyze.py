"""
analyze.py
Executes the Heckman Selection model and saves the outputs as clean CSV tables.
"""
import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy.stats import norm
import matplotlib.pyplot as plt
import seaborn as sns
from .config import RESULTS_DIR

def save_clean_table(model, filename):
    """
    Extracts the core coefficient table from a statsmodels result 
    and saves it as a clean, perfectly formatted CSV.
    """
    # summary2().tables[1] isolates just the coefficients, p-values, and std errors
    results_df = model.summary2().tables[1]
    
    # Round the numbers to 4 decimal places for academic readability
    results_df = results_df.round(4)
    
    # Save to the results directory
    results_df.to_csv(RESULTS_DIR / filename)

def run_heckman_two_step(df):
    print("\n--- STAGE 1: PROBIT SELECTION EQUATION ---")
    
    # First stage: Selection into Legal Market
    stage1_cols = ['log_population', 'log_income', 'median_age', 'pct_hispanic', 'pct_white', 'dem_pct']
    X1 = sm.add_constant(df[stage1_cols])
    y1 = df['city_legality']
    
    probit_model = sm.Probit(y1, X1).fit(disp=0)
    print(probit_model.summary())
    
    # Save Stage 1 as a clean tabular CSV
    save_clean_table(probit_model, 'Stage1_Probit_Results.csv')
    
    # Calculate Inverse Mills Ratio (IMR)
    z = probit_model.fittedvalues
    df['imr'] = norm.pdf(z) / norm.cdf(z)
    
    print("\n--- STAGE 2: OLS OUTCOME EQUATION ---")
    
    # Second Stage: Only legal cities. dem_pct EXCLUDED. IMR INCLUDED.
    legal_df = df[df['city_legality'] == 1].dropna(subset=['log_per_cap_rev', 'tax_rate_clean'])
    stage2_cols = ['tax_rate_clean', 'disp_count', 'log_population', 'log_income', 'median_age', 'pct_hispanic', 'pct_white', 'imr']
    
    X2 = sm.add_constant(legal_df[stage2_cols])
    y2 = legal_df['log_per_cap_rev']
    
    # Fit with Robust Standard Errors (HC3)
    ols_model = sm.OLS(y2, X2).fit(cov_type='HC3')
    print(ols_model.summary())
    
    # Save Stage 2 as a clean tabular CSV
    save_clean_table(ols_model, 'Stage2_OLS_Results.csv')
        
    print(f"\n[Success] Clean, publication-ready regression tables saved to {RESULTS_DIR.name}/")

def save_imr_distribution(df):
    """Plots the distribution of the calculated Inverse Mills Ratio."""
    if 'imr' not in df.columns: return
    
    plt.figure(figsize=(8, 5))
    sns.histplot(df['imr'], kde=True, color='purple')
    plt.title('Distribution of Inverse Mills Ratio (\u03BB)')
    plt.xlabel('IMR Value')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'imr_distribution.png')
    plt.close()
