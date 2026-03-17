# src/load.py
import pandas as pd
from .config import CANNABIS_FILE, CENSUS_FILE

def load_cannabis_data():
    """Loads the main quarterly cannabis tax and legality dataset."""
    print(f"Loading {CANNABIS_FILE.name}...")
    return pd.read_csv(CANNABIS_FILE)

def load_census_data():
    """Loads the city-level demographic data."""
    print(f"Loading {CENSUS_FILE.name}...")
    return pd.read_csv(CENSUS_FILE)

def load_dispensary_data():
    """Loads the cleaned dispensary counts per city."""
    # Assuming you saved it in data/processed/ or data/raw/
    filepath = PROJECT_ROOT / "data" / "raw" / "Cleaned_Dispensaries_Per_City.csv"
    print(f"Loading {filepath.name}...")
    return pd.read_csv(filepath)
