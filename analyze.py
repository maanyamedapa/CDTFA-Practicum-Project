# src/analyze.py
import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy.stats import norm
import matplotlib.pyplot as plt
import seaborn as sns
from .config import RESULTS_DIR

def run_heckman_two_step(df):
    """
    Executes the Heckman Two-Step Sample Selection Model.
    """
    print("\n--- STAGE 1: PROBIT SELECTION EQUATION ---")
    # Exclusion Restriction: dem_pct (Ideology) is IN the first stage
    stage1_cols = ['log_population', 'log_income', 'median_age', 'pct_hispanic', 'pct_white', 'dem_pct']
    
    X1 = sm.add_constant(df[stage1_cols])
    y1 = df['city_legality']
    
    # Fit Probit Model
    probit_model = sm.Probit(y1, X1).fit(disp=0)
    print(probit_model.summary())
    
    # Calculate the Inverse Mills Ratio (IMR / Lambda)
    # IMR = PDF(z) / CDF(z)
    z = probit_model.fittedvalues
    df['imr'] = norm.pdf(z) / norm.cdf(z)
    
    print("\n--- STAGE 2: OLS OUTCOME EQUATION ---")
    # Filter for ONLY cities that legally permit retail (city_legality == 1)
    legal_df = df[df['city_legality'] == 1].dropna(subset=['log_per_cap_rev', 'tax_rate_clean'])
    
    # Notice: dem_pct is EXCLUDED here. IMR is INCLUDED.
    stage2_cols = ['tax_rate_clean', 'log_population', 'log_income', 'median_age', 'pct_hispanic', 'pct_white', 'imr']
    
    X2 = sm.add_constant(legal_df[stage2_cols])
    y2 = legal_df['log_per_cap_rev']
    
    # Fit OLS Model with Robust Standard Errors (HC3)
    ols_model = sm.OLS(y2, X2).fit(cov_type='HC3')
    print(ols_model.summary())
    
    # Check for Selection Bias
    rho_p_value = ols_model.pvalues['imr']
    print(f"\n[Diagnostic] P-value for Inverse Mills Ratio (IMR): {rho_p_value:.4f}")
    if rho_p_value < 0.05:
        print("-> Selection bias is present and statistically significant. The Heckman model is justified.")
    else:
        print("-> IMR is not significant. Selection bias may not be severely impacting the OLS estimates.")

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
    print(f"Saved IMR distribution plot to {RESULTS_DIR.name}/")
