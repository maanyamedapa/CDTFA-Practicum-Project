"""
tests.py
Diagnostics to ensure data flows properly through the pipeline.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))

try:
    from src import config, load, process, analyze
except ImportError as e:
    print(f"Error importing modules: {e}")
    sys.exit(1)

def run_all_tests():
    print("=== Starting Pipeline Tests ===")
    
    # 1. Test Paths
    assert config.CANNABIS_FILE.exists(), f"Cannabis V5 file missing at {config.CANNABIS_FILE}"
    assert config.DISPENSARY_FILE.exists(), f"Dispensary file missing at {config.DISPENSARY_FILE}"
    print("  - [PASS] Raw data files found.")
    
    # 2. Test Loaders
    can_df = load.load_cannabis_data()
    disp_df = load.load_dispensary_data()
    cen_df = load.fetch_and_load_census_data()
    print("  - [PASS] Data loaded successfully.")
    
    # 3. Test Processing
    merged_df = process.clean_and_merge(can_df, cen_df, disp_df)
    assert 'disp_count' in merged_df.columns, "Disp count failed to merge."
    assert not np.isinf(merged_df['log_population']).any(), "Infinite values in log_population."
    print("  - [PASS] Data processed without infinite log errors.")
    
    # 4. Test Matrix Prep
    model_df = process.prep_for_heckman(merged_df)
    assert len(model_df) > 0, "All rows dropped. Check for excessive NaNs."
    print("  - [PASS] Matrices prepared for Heckman.")
    
    print("\n=== ALL TESTS PASSED ===")

if __name__ == "__main__":
    run_all_tests()
