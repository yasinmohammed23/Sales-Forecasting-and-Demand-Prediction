import pandas as pd


def read_m2(path) -> pd.DataFrame:
    """Read the Milestone 2 export. Accepts a real CSV and also an Excel file that was saved with a .csv name
    (opened and re-saved in Excel), which is a common accident."""
    with open(path, "rb") as f:
        magic = f.read(2)
    if magic == b"PK":                         # .xlsx is a zip archive
        return pd.read_excel(path, engine="openpyxl")
    return pd.read_csv(path)
