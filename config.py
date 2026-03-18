"""
config.py
Configuration settings, API endpoints, and file paths.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# ==========================================
# 1. Project Root & Environment
# ==========================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / "src" / ".env"
load_dotenv(ENV_PATH)

# ==========================================
# 2. Directory Structure
# ==========================================
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

# Ensure output directories exist
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 3. File Paths
# ==========================================
CANNABIS_FILE = RAW_DATA_DIR / "Final_Project_Variables_V5.csv"
DISPENSARY_FILE = RAW_DATA_DIR / "Cleaned_Dispensaries_Per_City.csv"
CENSUS_FILE = RAW_DATA_DIR / "CA_City_Census_Data.csv"

# ==========================================
# 4. APIs & Spatial Configurations
# ==========================================
CENSUS_API_KEY = os.getenv("CENSUS_API_KEY")
ACS_BASE_URL = "https://api.census.gov/data/2022/acs/acs5"
