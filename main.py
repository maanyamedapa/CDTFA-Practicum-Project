# src/main.py
from . import load, process, analyze
from .config import PROCESSED_DATA_DIR

def main():
    print("=== Starting California Cannabis Tax Analysis Pipeline ===")
  
    # 1. LOAD
    cannabis_raw = load.load_cannabis_data()
    census_raw = load.load_census_data()
    disp_raw = load.load_dispensary_data() # <--- New
    
    # 2. PROCESS
    print("\nProcessing and merging datasets...")
    # Pass all three dataframes into the process function
    merged_df = process.clean_and_merge(cannabis_raw, census_raw, disp_raw)
    
    # Filter down to complete cases for the econometric models
    model_df = process.prep_for_heckman(merged_df)
    
    # Save processed data for record keeping
    processed_path = PROCESSED_DATA_DIR / "Heckman_Ready_Data.csv"
    model_df.to_csv(processed_path, index=False)
    print(f"Saved processed dataset to {processed_path.name}")
    
    # 3. ANALYZE
    print("\nRunning Econometric Models...")
    analyze.run_heckman_two_step(model_df)
    
    print("\nGenerating Visualizations...")
    analyze.save_imr_distribution(model_df)
    
    print("\n=== Pipeline Complete ===")

if __name__ == "__main__":
    main()
