import requests
import pandas as pd

# 1. Insert your Census API Key here
CENSUS_API_KEY = "YOUR_API_KEY_HERE"

# 2. Define the exact Census variables we want for the Heckman model
# You can look up more variables here: https://api.census.gov/data/2022/acs/acs5/variables.html
variables = {
    "NAME": "Census_Name",
    "B01003_001E": "Census_Population",
    "B19013_001E": "Median_Income",
    "B01002_001E": "Median_Age",
    "B03002_012E": "Pop_Hispanic",
    "B03002_003E": "Pop_White_NonHisp",
    "B03002_004E": "Pop_Black_NonHisp"
}

# 3. Construct the API Request URL
# We are querying the 2022 ACS 5-Year Data
# 'in=state:06' specifies California. 'for=place:*' specifies all cities/towns/CDPs.
var_list = ",".join(variables.keys())
url = f"https://api.census.gov/data/2022/acs/acs5?get={var_list}&for=place:*&in=state:06&key={CENSUS_API_KEY}"

print("Fetching data from the U.S. Census API...")

# 4. Make the request and parse the JSON
response = requests.get(url)

if response.status_code == 200:
    data = response.json()
    
    # The first row of the response contains the headers
    headers = data[0]
    # The rest is the actual data
    rows = data[1:]
    
    # Create the DataFrame
    census_df = pd.DataFrame(rows, columns=headers)
    
    # Rename the columns to our readable names
    census_df = census_df.rename(columns=variables)
    
    # 5. Clean the Data
    # Convert numeric columns from strings to floats
    numeric_cols = ["Census_Population", "Median_Income", "Median_Age", "Pop_Hispanic", "Pop_White_NonHisp", "Pop_Black_NonHisp"]
    for col in numeric_cols:
        # The Census API uses negative numbers (like -666666666) for missing data; we turn those to NaNs
        census_df[col] = pd.to_numeric(census_df[col], errors='coerce')
        census_df.loc[census_df[col] < 0, col] = pd.NA 

    # 6. Create demographic percentage variables for your regression
    census_df['Pct_Hispanic'] = (census_df['Pop_Hispanic'] / census_df['Census_Population']) * 100
    census_df['Pct_White'] = (census_df['Pop_White_NonHisp'] / census_df['Census_Population']) * 100
    census_df['Pct_Black'] = (census_df['Pop_Black_NonHisp'] / census_df['Census_Population']) * 100

    # 7. Clean the City Names for Merging
    # The Census returns names like "Los Angeles city, California" or "Adelanto city, California"
    # We need to strip this so it matches your main dataset exactly.
    census_df['City'] = census_df['Census_Name'].str.replace(r' (city|town|CDP|municipality), California$', '', regex=True)
    
    # Drop the state and place ID columns the API automatically appends
    census_df = census_df.drop(columns=['state', 'place', 'Census_Name', 'Pop_Hispanic', 'Pop_White_NonHisp', 'Pop_Black_NonHisp'])
    
    print("Data fetched and cleaned successfully!")
    print(census_df.head())
    
    # Save to CSV
    census_df.to_csv('CA_City_Census_Data.csv', index=False)
    print("\nSaved as 'CA_City_Census_Data.csv'")

else:
    print(f"Failed to fetch data. Status code: {response.status_code}")
    print(response.text)

