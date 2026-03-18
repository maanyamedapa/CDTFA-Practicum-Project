"""
load.py
Handles loading local files and fetching API data.
"""
import pandas as pd
import requests
from .config import CANNABIS_FILE, DISPENSARY_FILE, CENSUS_FILE, CENSUS_API_KEY, ACS_BASE_URL

def load_cannabis_data():
    print(f"Loading {CANNABIS_FILE.name}...")
    return pd.read_csv(CANNABIS_FILE)

def load_dispensary_data():
    print(f"Loading {DISPENSARY_FILE.name}...")
    return pd.read_csv(DISPENSARY_FILE)

def fetch_and_load_census_data():
    if CENSUS_FILE.exists():
        print(f"Loading existing {CENSUS_FILE.name}...")
        return pd.read_csv(CENSUS_FILE)

    print("Census data not found. Fetching from U.S. Census API...")
    if not CENSUS_API_KEY:
        raise ValueError("CENSUS_API_KEY is missing from your src/.env file!")

    variables = {
        "NAME": "Census_Name",
        "B01003_001E": "Census_Population",
        "B19013_001E": "Median_Income",
        "B01002_001E": "Median_Age",
        "B03002_012E": "Pop_Hispanic",
        "B03002_003E": "Pop_White_NonHisp",
        "B03002_004E": "Pop_Black_NonHisp"
    }
    
    var_list = ",".join(variables.keys())
    url = f"{ACS_BASE_URL}?get={var_list}&for=place:*&in=state:06&key={CENSUS_API_KEY}"
    
    response = requests.get(url)
    if response.status_code != 200:
        raise ConnectionError(f"Census API Error: {response.status_code} - {response.text}")
        
    data = response.json()
    census_df = pd.DataFrame(data[1:], columns=data[0])
    census_df = census_df.rename(columns=variables)
    
    numeric_cols = ["Census_Population", "Median_Income", "Median_Age", "Pop_Hispanic", "Pop_White_NonHisp", "Pop_Black_NonHisp"]
    for col in numeric_cols:
        census_df[col] = pd.to_numeric(census_df[col], errors='coerce')
        census_df.loc[census_df[col] < 0, col] = pd.NA 

    census_df['Pct_Hispanic'] = (census_df['Pop_Hispanic'] / census_df['Census_Population']) * 100
    census_df['Pct_White'] = (census_df['Pop_White_NonHisp'] / census_df['Census_Population']) * 100
    census_df['Pct_Black'] = (census_df['Pop_Black_NonHisp'] / census_df['Census_Population']) * 100

    census_df['City'] = census_df['Census_Name'].str.replace(r' (city|town|CDP|municipality), California$', '', regex=True)
    census_df = census_df.drop(columns=['state', 'place', 'Census_Name', 'Pop_Hispanic', 'Pop_White_NonHisp', 'Pop_Black_NonHisp'])
    
    census_df.to_csv(CENSUS_FILE, index=False)
    print(f"Successfully pulled and saved {CENSUS_FILE.name}")
    
    return census_df
