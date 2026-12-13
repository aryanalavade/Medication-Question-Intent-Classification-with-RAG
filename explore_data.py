from pathlib import Path

import pandas as pd

dataset_path = (
    Path(__file__).resolve().parent
    / "data/raw/Medication_QA_MedInfo2019-master/MedInfo2019-QA-Medications.xlsx"
)

with pd.ExcelFile(dataset_path) as workbook:
    for sheet_name in workbook.sheet_names:
        preview = workbook.parse(sheet_name, nrows=3)
        print(f"\nSheet: {sheet_name}")
        print("Columns:", preview.columns.tolist())
