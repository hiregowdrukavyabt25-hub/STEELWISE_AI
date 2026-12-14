"""
Verified commercial steel-grade reference library for STEELWISE AI.

Contains documented standard handbook nominal compositions (wt.%) and
mechanical properties in specified conditions, strictly separated from the
unlabeled experimental records in steel_strength.csv.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

VERIFIED_REFERENCE_GRADES: list[dict[str, Any]] = [
    {
        "grade_id": "AISI-1018",
        "grade_name": "AISI 1018 (Cold-Drawn)",
        "standard": "ASTM A108 / SAE J403",
        "category": "Low-Carbon Mild Steel",
        "condition": "Cold-drawn bar",
        "composition": {
            "c": 0.18,
            "mn": 0.75,
            "si": 0.20,
            "cr": 0.0,
            "ni": 0.0,
            "mo": 0.0,
            "v": 0.0,
            "n": 0.0,
            "nb": 0.0,
            "co": 0.0,
            "w": 0.0,
            "al": 0.0,
            "ti": 0.0,
        },
        "composition_range_note": "C 0.15–0.20%, Mn 0.60–0.90%, P <= 0.04%, S <= 0.05%",
        "yield_strength_mpa": 370.0,
        "tensile_strength_mpa": 440.0,
        "elongation_pct": 15.0,
        "source": "ASM Metals Handbook / MatWeb (AISI 1018 Cold Drawn)",
        "verified_applications": [
            "General structural pins, brackets, tie rods, and light-duty shafts",
            "Cold-formed and carburized automotive bushings, spacers, and fasteners",
            "Machinery frames and fixtures requiring good weldability and machinability",
        ],
        "limitations": (
            "Low hardenability and low corrosion resistance (no Cr); not suitable for heavy load-bearing "
            "gears without case carburizing or for corrosive environments."
        ),
    },
    {
        "grade_id": "AISI-1045",
        "grade_name": "AISI 1045 (Normalized)",
        "standard": "ASTM A576 / SAE J403",
        "category": "Medium-Carbon Steel",
        "condition": "Normalized (850 °C, air cooled)",
        "composition": {
            "c": 0.45,
            "mn": 0.75,
            "si": 0.25,
            "cr": 0.0,
            "ni": 0.0,
            "mo": 0.0,
            "v": 0.0,
            "n": 0.0,
            "nb": 0.0,
            "co": 0.0,
            "w": 0.0,
            "al": 0.0,
            "ti": 0.0,
        },
        "composition_range_note": "C 0.43–0.50%, Mn 0.60–0.90%, P <= 0.04%, S <= 0.05%",
        "yield_strength_mpa": 450.0,
        "tensile_strength_mpa": 660.0,
        "elongation_pct": 16.0,
        "source": "ASM Metals Handbook / MatWeb (AISI 1045 Normalized)",
        "verified_applications": [
            "Medium-duty shafts, axles, spindles, and induction-hardened gears",
            "Automotive connecting rods, studs, bolts, and crankshafts (Q&T)",
            "General machinery components requiring higher strength than mild steel",
        ],
        "limitations": (
            "Limited through-section hardenability in large diameters; requires preheat/PWHT when welding; "
            "unprotected against atmospheric or chemical corrosion."
        ),
    },
    {
        "grade_id": "AISI-4140",
        "grade_name": "AISI 4140 (Quenched & Tempered)",
        "standard": "ASTM A322 / SAE J404",
        "category": "Cr-Mo Low-Alloy Steel",
        "condition": "Oil-quenched & tempered (~540 °C)",
        "composition": {
            "c": 0.40,
            "mn": 0.88,
            "si": 0.25,
            "cr": 0.95,
            "ni": 0.0,
            "mo": 0.20,
            "v": 0.0,
            "n": 0.0,
            "nb": 0.0,
            "co": 0.0,
            "w": 0.0,
            "al": 0.0,
            "ti": 0.0,
        },
        "composition_range_note": "C 0.38–0.43%, Mn 0.75–1.00%, Cr 0.80–1.10%, Mo 0.15–0.25%",
        "yield_strength_mpa": 900.0,
        "tensile_strength_mpa": 1020.0,
        "elongation_pct": 17.5,
        "source": "ASM Specialty Handbook: Carbon and Alloy Steels (4140 Q&T)",
        "verified_applications": [
            "Heavy-duty gears, pinions, drive shafts, and power transmission axles",
            "Oil & gas drill collars, valve bodies, and high-strength pressure bolting (ASTM A193 B7)",
            "Automotive steering knuckles, torsion bars, and forged crankshafts",
        ],
        "limitations": (
            "Not stainless (~1% Cr only); requires protective coatings in corrosive environments and controlled "
            "preheat/post-weld heat treatment due to high carbon equivalent."
        ),
    },
    {
        "grade_id": "AISI-4340",
        "grade_name": "AISI 4340 (Quenched & Tempered)",
        "standard": "AMS 6415 / ASTM A322",
        "category": "Ni-Cr-Mo High-Strength Alloy Steel",
        "condition": "Oil-quenched & tempered (~425–540 °C)",
        "composition": {
            "c": 0.40,
            "mn": 0.70,
            "si": 0.25,
            "cr": 0.80,
            "ni": 1.83,
            "mo": 0.25,
            "v": 0.0,
            "n": 0.0,
            "nb": 0.0,
            "co": 0.0,
            "w": 0.0,
            "al": 0.0,
            "ti": 0.0,
        },
        "composition_range_note": "C 0.38–0.43%, Ni 1.65–2.00%, Cr 0.70–0.90%, Mo 0.20–0.30%",
        "yield_strength_mpa": 1100.0,
        "tensile_strength_mpa": 1240.0,
        "elongation_pct": 14.0,
        "source": "ASM / MIL-HDBK-5 / MatWeb (4340 Q&T)",
        "verified_applications": [
            "Aerospace landing gear, structural airframe forgings, and rotor shafts",
            "High-torque heavy machinery transmission gears and heavy-section axles",
            "Defense and high-impact structural pins requiring deep hardenability and toughness",
        ],
        "limitations": (
            "Susceptible to hydrogen embrittlement and stress-corrosion cracking at ultra-high strength levels; "
            "requires strict welding procedures and corrosion protection."
        ),
    },
    {
        "grade_id": "AISI-304",
        "grade_name": "AISI 304 (Annealed)",
        "standard": "ASTM A240 / ASTM A276",
        "category": "Austenitic Stainless Steel",
        "condition": "Solution-annealed (1050 °C, water quenched)",
        "composition": {
            "c": 0.04,
            "mn": 1.50,
            "si": 0.50,
            "cr": 18.5,
            "ni": 9.0,
            "mo": 0.0,
            "v": 0.0,
            "n": 0.05,
            "nb": 0.0,
            "co": 0.0,
            "w": 0.0,
            "al": 0.0,
            "ti": 0.0,
        },
        "composition_range_note": "C <= 0.08%, Cr 18.0–20.0%, Ni 8.0–10.5%, Mn <= 2.0%",
        "yield_strength_mpa": 215.0,
        "tensile_strength_mpa": 505.0,
        "elongation_pct": 45.0,
        "source": "ASM Specialty Handbook: Stainless Steels / ASTM A240 minimum/typical",
        "verified_applications": [
            "Chemical processing tanks, food & dairy equipment, and architectural cladding",
            "Cryogenic pressure vessels and sanitary piping systems",
            "Corrosion-resistant fasteners, kitchenware, and heat exchangers",
        ],
        "limitations": (
            "Moderate annealed yield strength (~215 MPa) limits pure high-load structural use unless cold-worked; "
            "susceptible to chloride pitting/crevice corrosion without Mo."
        ),
    },
    {
        "grade_id": "AISI-316",
        "grade_name": "AISI 316 (Annealed)",
        "standard": "ASTM A240 / ASTM A276",
        "category": "Mo-Bearing Austenitic Stainless Steel",
        "condition": "Solution-annealed",
        "composition": {
            "c": 0.04,
            "mn": 1.50,
            "si": 0.50,
            "cr": 17.0,
            "ni": 11.5,
            "mo": 2.25,
            "v": 0.0,
            "n": 0.05,
            "nb": 0.0,
            "co": 0.0,
            "w": 0.0,
            "al": 0.0,
            "ti": 0.0,
        },
        "composition_range_note": "C <= 0.08%, Cr 16.0–18.0%, Ni 10.0–14.0%, Mo 2.0–3.0%",
        "yield_strength_mpa": 240.0,
        "tensile_strength_mpa": 550.0,
        "elongation_pct": 45.0,
        "source": "ASM Specialty Handbook: Stainless Steels / ASTM A240",
        "verified_applications": [
            "Marine hardware, coastal pipelines, and seawater heat exchangers",
            "Pharmaceutical reactors, chemical process vessels, and pulp/paper equipment",
            "Medical implants (316LVM variant) and chloride-exposed industrial equipment",
        ],
        "limitations": (
            "Relatively low annealed yield strength (~240 MPa) compared to martensitic/PH steels; "
            "higher Ni+Mo cost than 304."
        ),
    },
    {
        "grade_id": "AISI-630-17-4PH",
        "grade_name": "17-4PH / AISI 630 (H900)",
        "standard": "ASTM A564 Type 630 / AMS 5643",
        "category": "Precipitation-Hardening Stainless Steel",
        "condition": "Solution-treated + Aged H900 (482 °C, 1 h)",
        "composition": {
            "c": 0.04,
            "mn": 0.50,
            "si": 0.50,
            "cr": 16.0,
            "ni": 4.2,
            "mo": 0.0,
            "v": 0.0,
            "n": 0.0,
            "nb": 0.30,
            "co": 0.0,
            "w": 0.0,
            "al": 0.0,
            "ti": 0.0,
        },
        "composition_range_note": "Cr 15.0–17.5%, Ni 3.0–5.0%, Cu 3.0–5.0% (not tracked in dataset), Nb+Ta 0.15–0.45%",
        "yield_strength_mpa": 1170.0,
        "tensile_strength_mpa": 1310.0,
        "elongation_pct": 10.0,
        "source": "ASTM A564 / ASM Aerospace Specification Metals (H900 min/typical)",
        "verified_applications": [
            "Aerospace structural fittings, turbine blades, and actuator shafts",
            "Oilfield valve stems, pump shafts, and marine propeller shafts",
            "High-strength corrosion-resistant gears, dies, and precision medical tooling",
        ],
        "limitations": (
            "Contains ~3–5 wt.% Cu (a key age-hardening element absent from the 13 dataset features); "
            "H900 condition has lower toughness/SCC resistance than over-aged H1025/H1150 conditions."
        ),
    },
    {
        "grade_id": "MARAGING-18NI-300",
        "grade_name": "18Ni-300 Maraging (C300)",
        "standard": "AMS 6514 / MIL-S-46850",
        "category": "Ultra-High-Strength Maraging Steel",
        "condition": "Solution-annealed + Aged (480 °C, 3–6 h)",
        "composition": {
            "c": 0.01,
            "mn": 0.05,
            "si": 0.05,
            "cr": 0.0,
            "ni": 18.5,
            "mo": 4.8,
            "v": 0.0,
            "n": 0.0,
            "nb": 0.0,
            "co": 9.0,
            "w": 0.0,
            "al": 0.10,
            "ti": 0.65,
        },
        "composition_range_note": "Ni 18.0–19.0%, Co 8.5–9.5%, Mo 4.6–5.2%, Ti 0.50–0.80%, Al 0.05–0.15%, C <= 0.03%",
        "yield_strength_mpa": 1930.0,
        "tensile_strength_mpa": 2000.0,
        "elongation_pct": 8.0,
        "source": "ASM Specialty Handbook / MIL-S-46850 / MatWeb (Vascomax C300)",
        "verified_applications": [
            "Rocket motor casings, missile skins, and aerospace landing-gear linkages",
            "High-speed centrifuge rotors, precision drive shafts, and defense tooling",
            "Die-casting cores and ultra-high-pressure extrusion rams",
        ],
        "limitations": (
            "Very high alloy cost (high Ni and Co); minimal corrosion resistance (no Cr); "
            "susceptible to hydrogen embrittlement if exposed to wet acidic environments without coating."
        ),
    },
]


def get_reference_grades_df() -> pd.DataFrame:
    """Return verified reference grades as a clean tabular DataFrame."""
    rows = []
    for g in VERIFIED_REFERENCE_GRADES:
        row = {
            "grade_id": g["grade_id"],
            "grade_name": g["grade_name"],
            "standard": g["standard"],
            "category": g["category"],
            "condition": g["condition"],
            "yield strength": g["yield_strength_mpa"],
            "tensile strength": g["tensile_strength_mpa"],
            "elongation": g["elongation_pct"],
            "source": g["source"],
        }
        row.update(g["composition"])
        rows.append(row)
    return pd.DataFrame(rows)


def get_reference_grade_by_id(grade_id: str) -> dict[str, Any] | None:
    """Retrieve a verified reference grade dictionary by grade_id."""
    for g in VERIFIED_REFERENCE_GRADES:
        if g["grade_id"] == grade_id:
            return g
    return None
