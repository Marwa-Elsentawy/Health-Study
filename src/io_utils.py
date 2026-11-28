"""Inläsning och rensning av hälsodatan.

Funktioner för att läsa in datafilen och rensa den.
"""

from pathlib import Path
import pandas as pd

KOLUMNER = ["age", "sex", "height", "weight", "systolic_bp",
            "cholesterol", "smoker", "disease"]
NUMERISKA_COLS = ["age", "height", "weight", "systolic_bp", "cholesterol"]


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Rensar datasetet och returnerar en ny DataFrame."""

    # Kontrollera att alla kolumner som behövs finns.
    saknas = [kolumn for kolumn in KOLUMNER if kolumn not in df.columns]
    if saknas:
        raise ValueError(f"Kolumner saknas i datasetet: {saknas}")

    # Skapa en kopia med projektets kolumner och ta bort dubbletter.
    data = df[KOLUMNER].drop_duplicates().copy()

    # Konvertera numeriska kolumner i kopian som används vidare.
    for kolumn in NUMERISKA_COLS + ["disease"]:
        data[kolumn] = pd.to_numeric(data[kolumn], errors="coerce")

    # Standardisera textvärden.
    data["sex"] = data["sex"].astype("string").str.strip().str.upper()
    data["smoker"] = data["smoker"].astype("string").str.strip().str.capitalize()

    # Behåll bara förväntade kategorier.
    giltiga_rader = (
        data["sex"].isin(["M", "F"])
        & data["smoker"].isin(["Yes", "No"])
        & data["disease"].isin([0, 1])
    )
    data = data[giltiga_rader].copy()

    # Ta bort rader med saknade värden.
    data = data.dropna().reset_index(drop=True)

    # Spara sjukdomsstatus som heltal.
    data["disease"] = data["disease"].astype(int)

    return data

def load_data(path: str | Path) -> pd.DataFrame:
    """Läser en csv-fil och returnerar rensade hälsodata"""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Filen hittades inte: {path}")

    raw_data = pd.read_csv(path)
    return clean_data(raw_data)


