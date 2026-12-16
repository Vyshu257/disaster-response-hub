# UC-077 redesigned demo project

## Run in VS Code
1. Extract this ZIP.
2. Open the extracted `uc077_redesigned` folder in VS Code.
3. Open Terminal > New Terminal.
4. Run:
   `python -m pip install -r requirements.txt`
5. Run:
   `python -m streamlit run app.py`
6. Open the Local URL shown in the terminal (usually http://localhost:8501).

## Included datasets
The `datasets` folder contains rainfall, river-level, zones, shelters, warehouses and road-network CSV files. The app loads these automatically. Uploading a custom rainfall or river CSV is optional.

## Important data note
All included records are synthetic demonstration data, not official or live observations. Do not use this prototype for real emergency decisions. Replace the sample data and thresholds with verified authoritative information before any operational use.
