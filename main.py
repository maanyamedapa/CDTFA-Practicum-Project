"""
main.py
The master pipeline script.
"""
from . import load, process, analyze
from .config import PROCESSED_DATA_DIR

def main():
    print("=== Starting California Cannabis Tax Analysis Pipeline ===\n")
    
    # 1. LOAD
    cannabis_raw = load.load_cannabis_data()
    disp_raw = load.load_dispensary_data()
    census_raw = load.fetch_and_load_census_data()
    
    # 2. PROCESS
    print("\nProcessing and merging datasets...")
    merged_df = process.clean_and_merge(cannabis_raw, census_raw, disp_raw)
    
    model_df = process.prep_for_heckman(merged_df)
    
    processed_path = PROCESSED_DATA_DIR / "Heckman_Ready_Data.csv"
    model_df.to_csv(processed_path, index=False)
    print(f"Saved modeling dataset to {processed_path.name}")
    
    # 3. ANALYZE
    print("\nExecuting Econometric Models...")
    analyze.run_heckman_two_step(model_df)
    analyze.save_imr_distribution(model_df)
    
    print("\n=== Pipeline Complete ===")

if __name__ == "__main__":
    main()
