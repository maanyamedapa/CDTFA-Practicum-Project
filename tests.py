# src/tests.py
import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Ensure the src directory is in the path to allow imports
sys.path.append(str(Path(__file__).resolve().parent.parent))

try:
    from src import config, load, process, analyze
except ImportError as e:
    print(f"Error importing modules: {e}")
    sys.exit(1)

# --- Test Functions ---

def test_environment():
    """Checks if directories and required raw data files exist."""
    print("Testing Environment & File Paths...")
    assert config.DATA_DIR.exists(), "Data directory does not exist."
    assert config.CANNABIS_FILE.exists(), f"Cannabis data missing at: {config.CANNABIS_FILE}"
    assert config.CENSUS_FILE.exists(), f"Census data missing at: {config.CENSUS_FILE}"
    print("  - [PASS] File paths and directories are correctly configured.")

def test_loaders():
    """Tests if the raw datasets can be loaded into Pandas DataFrames."""
    print("\nTesting Data Loaders...")
    can_df = load.load_cannabis_data()
    cen_df = load.load_census_data()
    
    assert not can_df.empty, "Cannabis dataset loaded but is empty."
    assert not cen_df.empty, "Census dataset loaded but is empty."
    assert 'City' in can_df.columns, "Cannabis data missing primary key 'City'."
    assert 'City' in cen_df.columns, "Census data missing primary key 'City'."
    
    print(f"  - [PASS] Loaded Cannabis Data ({len(can_df)} rows) and Census Data ({len(cen_df)} rows).")
    return can_df, cen_df

def test_processing(can_df, cen_df):
    """Tests the merging logic and econometric variable transformations."""
    print("\nTesting Data Processing & Variable Engineering...")
    merged_df = process.clean_and_merge(can_df, cen_df)
    
    # 1. Check if engineered columns were successfully created
    expected_cols = ['log_population', 'log_income', 'tax_rate_clean', 'city_legality', 'log_per_cap_rev']
    for col in expected_cols:
        assert col in merged_df.columns, f"Missing engineered column: {col}"
        
    # 2. Check for infinite values caused by log(0)
    assert not np.isinf(merged_df['log_population']).any(), "Infinite values found in log_population."
    assert not np.isinf(merged_df['log_income']).any(), "Infinite values found in log_income."
    
    print("  - [PASS] Merging and log-transformations successful (No infinite values).")
    
    # 3. Test Heckman Prep (Dropping missing independent variables)
    model_df = process.prep_for_heckman(merged_df)
    assert len(model_df) > 0, "All rows were dropped during prep_for_heckman. Check your raw data for excessive NaNs in required columns."
    print(f"  - [PASS] Heckman prep retained {len(model_df)} complete cases for the Stage 1 selection matrix.")
    
    return model_df

def test_analysis_execution(model_df):
    """Performs a dry-run of the Heckman model to ensure matrix invertibility."""
    print("\nTesting Heckman Model Execution (Dry Run)...")
    try:
        # We temporarily disable the plot saving for the test
        analyze.run_heckman_two_step(model_df)
        print("\n  - [PASS] Heckman Two-Step Model executed without fatal matrix errors.")
    except np.linalg.LinAlgError:
        print("\n  - [FAIL] Linear Algebra Error: This usually means perfect multicollinearity in your variables. Check your Stage 1 controls.")
        raise
    except Exception as e:
        print(f"\n  - [FAIL] Error running Heckman Model: {e}")
        raise

def run_all_tests():
    """Executes all test functions in sequence."""
    print("=== Starting California Cannabis Pipeline Tests ===\n")
    try:
        test_environment()
        can_df, cen_df = test_loaders()
        model_df = test_processing(can_df, cen_df)
        test_analysis_execution(model_df)
        print("\n=== ALL TESTS PASSED SUCCESSFULLY ===")
    except AssertionError as e:
        print(f"\n[!] PIPELINE TEST FAILED: {e}")
        sys.exit(1)

if __name__ == "__main__":
    run_all_tests()
