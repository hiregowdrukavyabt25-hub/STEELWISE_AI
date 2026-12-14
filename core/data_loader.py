"""
Dataset loader, Figshare documentation metadata, element metallurgy knowledge,
and composition-based material classification for STEELWISE AI.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "steel_strength.csv"

COMPOSITION_FEATURES = [
    "c",
    "mn",
    "si",
    "cr",
    "ni",
    "mo",
    "v",
    "n",
    "nb",
    "co",
    "w",
    "al",
    "ti",
]

FIGSHARE_METADATA: dict[str, Any] = {
    "title": "Steel Strength Data",
    "doi": "10.6084/m9.figshare.7250453",
    "doi_url": "https://doi.org/10.6084/m9.figshare.7250453",
    "origin": "Extracted, cleaned, and de-duplicated from Citrine Informatics (also distributed in matminer as `steel_strength`).",
    "n_records": 312,
    "n_columns": 17,
    "composition_unit": "Weight percent (wt.%)",
    "strength_unit": "Megapascals (MPa)",
    "elongation_unit": "Percent (%)",
    "formula_meaning": "Atomic / molar fraction chemical formula derived from composition.",
    "material_conditions": (
        "All 312 records represent high-strength / ultra-high-strength alloyed steels "
        "(Yield Strength: 1005.9–2510.3 MPa; Tensile Strength: 1019.0–2570.0 MPa), "
        "including maraging, secondary-hardening Co-Ni, and precipitation-hardening / martensitic stainless steels. "
        "The dataset does NOT include heat-treatment parameters (solutionizing/austenitizing temperature, "
        "aging time/temperature, cooling rate) or verified standardized AISI/SAE/ASTM grade designations."
    ),
}

ELEMENT_INFO: dict[str, dict[str, str]] = {
    "c": {
        "symbol": "C",
        "name": "Carbon",
        "role": "Primary interstitial hardener and carbide former",
        "detail": (
            "Increases martensite hardness and ultimate tensile strength via interstitial solid-solution "
            "and carbide precipitation, while reducing ductility and weldability at elevated levels."
        ),
    },
    "mn": {
        "symbol": "Mn",
        "name": "Manganese",
        "role": "Deoxidizer, solid-solution & hardenability enhancer",
        "detail": (
            "Improves hardenability, binds sulfur as MnS to prevent hot shortness, and provides moderate "
            "solid-solution strengthening."
        ),
    },
    "si": {
        "symbol": "Si",
        "name": "Silicon",
        "role": "Deoxidizer, solid-solution strengthener, temper resistance",
        "detail": (
            "Strengthens ferrite in solid solution and retards cementite precipitation during tempering, "
            "supporting high yield strength in spring and ultra-high-strength steels."
        ),
    },
    "cr": {
        "symbol": "Cr",
        "name": "Chromium",
        "role": "Corrosion passivity, hardenability & carbide formation",
        "detail": (
            "Forms a passive Cr2O3 surface oxide above ~10.5 wt.% for stainless corrosion resistance; "
            "also increases hardenability and forms wear-resistant alloy carbides."
        ),
    },
    "ni": {
        "symbol": "Ni",
        "name": "Nickel",
        "role": "Toughness enhancer, austenite stabilizer & maraging matrix",
        "detail": (
            "Improves low-temperature toughness and ductility; at 12–20 wt.% with low carbon it forms "
            "a soft Fe-Ni lath martensite matrix ideal for intermetallic maraging."
        ),
    },
    "mo": {
        "symbol": "Mo",
        "name": "Molybdenum",
        "role": "Secondary hardening, temper resistance & pitting resistance",
        "detail": (
            "Suppresses temper embrittlement, promotes fine Mo2C / intermetallic precipitates during aging, "
            "and boosts localized pitting corrosion resistance in stainless alloys."
        ),
    },
    "v": {
        "symbol": "V",
        "name": "Vanadium",
        "role": "Microalloying grain refiner & secondary carbide former",
        "detail": (
            "Forms fine VC / V(C,N) precipitates that pin austenite grain boundaries and raise yield strength "
            "and wear resistance."
        ),
    },
    "n": {
        "symbol": "N",
        "name": "Nitrogen",
        "role": "Interstitial strengthener & austenite/nitride former",
        "detail": (
            "Strongly strengthens austenitic and martensitic stainless steels in solid solution or as fine "
            "nitrides and raises pitting resistance."
        ),
    },
    "nb": {
        "symbol": "Nb",
        "name": "Niobium",
        "role": "Grain-boundary pinning & precipitation strengthener",
        "detail": (
            "Forms stable NbC/Nb(C,N) carbonitrides that refine prior-austenite grain size during "
            "thermomechanical processing."
        ),
    },
    "co": {
        "symbol": "Co",
        "name": "Cobalt",
        "role": "Maraging aging accelerator & solid-solution strengthener",
        "detail": (
            "Lowers Mo solubility in Fe-Ni martensite to promote dense intermetallic precipitation during "
            "aging and raises the martensite start (Ms) temperature."
        ),
    },
    "w": {
        "symbol": "W",
        "name": "Tungsten",
        "role": "High-temperature strength & hard refractory carbide former",
        "detail": (
            "Increases hot hardness, creep resistance, and secondary hardening via stable tungsten carbides."
        ),
    },
    "al": {
        "symbol": "Al",
        "name": "Aluminum",
        "role": "Deoxidizer & intermetallic precipitation hardener",
        "detail": (
            "Acts as an effective deoxidizer and forms coherent NiAl / Ni3Al precipitates in PH stainless "
            "and maraging steels for high yield strength."
        ),
    },
    "ti": {
        "symbol": "Ti",
        "name": "Titanium",
        "role": "Strong precipitation hardener & carbon/nitrogen stabilizer",
        "detail": (
            "Drives rapid age-hardening via Ni3Ti precipitates in maraging steels and stabilizes carbon "
            "in stainless alloys."
        ),
    },
}


def classify_composition_family(row: pd.Series | dict[str, float]) -> str:
    """
    Assign a scientifically transparent composition-based metallurgical family label.
    Never invents or assigns standardized AISI/SAE grade designations.
    """
    c = float(row.get("c", 0.0))
    cr = float(row.get("cr", 0.0))
    ni = float(row.get("ni", 0.0))
    co = float(row.get("co", 0.0))
    mo = float(row.get("mo", 0.0))
    al = float(row.get("al", 0.0))
    ti = float(row.get("ti", 0.0))

    if cr >= 10.5 and ni >= 5.0 and (al >= 0.20 or ti >= 0.20 or mo >= 1.0):
        return "PH / High-Alloy Stainless Steel (Composition-Based)"
    if cr >= 10.5 and ni >= 5.0:
        return "Cr-Ni High-Alloy Stainless Steel (Composition-Based)"
    if cr >= 10.5 and ni < 5.0 and c >= 0.10:
        return "Martensitic High-Cr Alloy Steel (Composition-Based)"
    if cr >= 10.5 and ni < 5.0:
        return "High-Cr Ferritic/Martensitic Stainless (Composition-Based)"
    if ni >= 12.0 and co >= 5.0 and c <= 0.05:
        return "Maraging Fe-Ni-Co-Mo-Ti Steel (Composition-Based)"
    if co >= 5.0 and cr < 10.5:
        return "Co-Ni Secondary-Hardening UHS Steel (Composition-Based)"
    if ni >= 5.0 and cr < 10.5:
        return "Ni-Cr-Mo Ultra-High-Strength Steel (Composition-Based)"
    return "High-Strength Alloy Steel (Composition-Based)"


def compute_engineering_indicators(row: pd.Series | dict[str, float]) -> dict[str, float | None]:
    """Compute derived metallurgical indicators from composition and mechanical properties."""
    alloy_sum = sum(float(row.get(el, 0.0)) for el in COMPOSITION_FEATURES)
    fe_balance = max(0.0, 100.0 - alloy_sum)
    cr = float(row.get("cr", 0.0))
    mo = float(row.get("mo", 0.0))
    n = float(row.get("n", 0.0))
    c = float(row.get("c", 0.0))
    mn = float(row.get("mn", 0.0))
    v = float(row.get("v", 0.0))
    ni = float(row.get("ni", 0.0))

    pren = (cr + 3.3 * mo + 16.0 * n) if cr >= 10.5 else None
    ceq_iiw = c + mn / 6.0 + (cr + mo + v) / 5.0 + ni / 15.0

    ys = row.get("yield strength")
    uts = row.get("tensile strength")
    ys_uts_ratio = None
    if ys is not None and uts is not None and float(uts) > 0:
        ys_uts_ratio = float(ys) / float(uts)

    return {
        "alloy_sum_pct": round(alloy_sum, 3),
        "fe_balance_pct": round(fe_balance, 3),
        "pren": round(pren, 2) if pren is not None else None,
        "ceq_iiw": round(ceq_iiw, 3),
        "ys_uts_ratio": round(ys_uts_ratio, 3) if ys_uts_ratio is not None else None,
    }


def load_dataset(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load steel_strength.csv and enrich with Record IDs and composition-based descriptors."""
    df = pd.read_csv(data_path)
    df = df.copy()
    df.insert(0, "record_id", [f"SW-{i + 1:03d}" for i in range(len(df))])
    df["alloy_family"] = df.apply(classify_composition_family, axis=1)
    df["alloy_total_wt_pct"] = df[COMPOSITION_FEATURES].sum(axis=1).round(3)
    df["fe_balance_wt_pct"] = (100.0 - df["alloy_total_wt_pct"]).clip(lower=0.0).round(3)
    df["ys_uts_ratio"] = (df["yield strength"] / df["tensile strength"]).round(3)
    return df
