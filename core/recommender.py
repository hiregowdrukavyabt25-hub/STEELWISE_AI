"""
Smart Industrial Application Recommender for STEELWISE AI.

Evaluates steel materials across multiple engineering criteria—Yield Strength,
Ultimate Tensile Strength, Elongation (% ductility), YS/UTS ratio, Cr/Mo/N
corrosion passivity, carbon weldability/hardenability, and alloy family/cost—
to recommend suitable industrial sectors and explicitly document limitations.
Never recommends an application using tensile strength alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.data_loader import classify_composition_family, compute_engineering_indicators

SECTORS = [
    "Automotive Components",
    "Gears, Shafts & Power Transmission",
    "Structural & Construction Applications",
    "Machinery, Tooling & Dies",
    "Aerospace & Ultra-High-Strength Structures",
    "Pipelines, Pressure Vessels & Energy",
    "Corrosion-Resistant & Chemical/Marine Equipment",
]


@dataclass
class SectorAssessment:
    sector: str
    suitability: str  # "Highly Suitable" | "Conditionally Suitable" | "Limited / Not Recommended"
    score: int  # 0..100 engineering fit score
    rationale: str
    limitations: str
    example_components: str


def _fmt_el(el: float | None) -> str:
    if el is None:
        return "Not reported (missing in dataset)"
    return f"{el:.1f}%"


def assess_material_applications(
    composition: dict[str, float],
    tensile_strength_mpa: float,
    yield_strength_mpa: float | None = None,
    elongation_pct: float | None = None,
    material_label: str = "Composition-Based Material Record",
    is_verified_grade: bool = False,
    verified_notes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Generate multi-property industrial application assessments across 7 sectors.

    Returns a dictionary containing material summary, verification status,
    derived metallurgical indicators, overall engineering profile, and sorted
    SectorAssessment entries.
    """
    c = float(composition.get("c", 0.0))
    cr = float(composition.get("cr", 0.0))
    ni = float(composition.get("ni", 0.0))
    mo = float(composition.get("mo", 0.0))
    co = float(composition.get("co", 0.0))
    v = float(composition.get("v", 0.0))
    w = float(composition.get("w", 0.0))
    n = float(composition.get("n", 0.0))
    al = float(composition.get("al", 0.0))
    ti = float(composition.get("ti", 0.0))

    uts = float(tensile_strength_mpa)
    ys = float(yield_strength_mpa) if yield_strength_mpa is not None else None
    el = float(elongation_pct) if elongation_pct is not None else None

    family = (
        verified_notes["category"]
        if is_verified_grade and verified_notes
        else classify_composition_family(composition)
    )
    indicators = compute_engineering_indicators(
        {
            **composition,
            "yield strength": ys,
            "tensile strength": uts,
        }
    )

    is_stainless = cr >= 10.5
    pren = indicators["pren"] or 0.0
    is_marine_stainless = is_stainless and (mo >= 1.5 or pren >= 22.0)
    is_maraging_or_high_co_ni = (ni >= 12.0 and co >= 5.0) or (co >= 8.0)
    is_expensive_alloy = (co >= 3.0) or (ni >= 8.0) or (w >= 2.0)
    weldability_good = c <= 0.22 and (indicators["ceq_iiw"] or 0.0) <= 0.45
    high_ductility = el is not None and el >= 15.0
    moderate_ductility = el is not None and 10.0 <= el < 15.0
    low_ductility = el is not None and el < 8.0
    unknown_ductility = el is None

    assessments: list[SectorAssessment] = []

    # 1. Aerospace & Ultra-High-Strength Structures
    aero_score = 35
    aero_reasons = []
    aero_limits = []
    if uts >= 1500 and (ys is None or ys >= 1250):
        aero_score += 40
        aero_reasons.append(
            f"Ultra-high strength (UTS {uts:.0f} MPa"
            + (f", YS {ys:.0f} MPa" if ys is not None else "")
            + ") provides superior strength-to-weight efficiency for weight-critical airframes."
        )
    elif uts >= 1100 and (ys is None or ys >= 900):
        aero_score += 28
        aero_reasons.append(
            f"High strength level (UTS {uts:.0f} MPa"
            + (f", YS {ys:.0f} MPa" if ys is not None else "")
            + ") fits primary structural fittings and landing gear forgings."
        )
    else:
        aero_score -= 10
        aero_limits.append(
            f"UTS ({uts:.0f} MPa) is below typical ultra-high-strength aerospace steel regimes (>1100 MPa)."
        )

    if is_maraging_or_high_co_ni or (cr >= 10.5 and ni >= 4.0):
        aero_score += 15
        aero_reasons.append(
            "Alloy chemistry (Ni-Co-Mo-Ti maraging or PH stainless character) supports high fracture toughness and dimensional stability during aging."
        )
    if el is not None and el >= 8.0:
        aero_score += 10
        aero_reasons.append(f"Elongation of {el:.1f}% satisfies minimum structural ductility margins.")
    elif low_ductility:
        aero_score -= 20
        aero_limits.append(
            f"Low elongation ({el:.1f}%) increases brittle-fracture / notch sensitivity; requires fracture-mechanics qualification (KIC)."
        )
    elif unknown_ductility:
        aero_score -= 10
        aero_limits.append("Elongation is missing in the dataset; experimental ductility and KIC verification are mandatory.")

    if not is_stainless:
        aero_limits.append("Low Cr (<10.5 wt.%) requires cadmium/Zn-Ni plating or barrier coatings against atmospheric corrosion and hydrogen embrittlement.")

    assessments.append(
        _make_assessment(
            "Aerospace & Ultra-High-Strength Structures",
            aero_score,
            " ".join(aero_reasons) or "Evaluated against aerospace strength-to-weight and ductility thresholds.",
            " ".join(aero_limits) or "Requires strict aerospace NDT, fatigue, and hydrogen-embrittlement certification.",
            "Landing gear forgings, actuator shafts, rocket motor casings, high-load airframe lugs",
        )
    )

    # 2. Gears, Shafts & Power Transmission
    gear_score = 40
    gear_reasons = []
    gear_limits = []
    if 900 <= uts <= 2200 and (ys is None or ys >= 700):
        gear_score += 30
        gear_reasons.append(
            f"High load-carrying capacity (UTS {uts:.0f} MPa"
            + (f", YS {ys:.0f} MPa" if ys is not None else "")
            + ") resists bending fatigue and contact stresses in power transmission."
        )
    elif uts >= 600:
        gear_score += 18
        gear_reasons.append(f"Moderate-to-good strength (UTS {uts:.0f} MPa) suits medium-duty shafting and surface-hardened gears.")
    else:
        gear_score -= 10
        gear_limits.append(f"Lower strength (UTS {uts:.0f} MPa) limits torque density unless case-carburized.")

    if el is not None and el >= 10.0:
        gear_score += 15
        gear_reasons.append(f"Elongation of {el:.1f}% provides adequate impact/shock tolerance under torsional spikes.")
    elif el is not None and el >= 7.0:
        gear_score += 5
        gear_limits.append(f"Moderate ductility ({el:.1f}%) calls for careful fillet design to avoid root stress concentration.")
    elif low_ductility:
        gear_score -= 18
        gear_limits.append(f"Low elongation ({el:.1f}%) increases risk of tooth chipping under shock loads.")
    elif unknown_ductility:
        gear_score -= 8
        gear_limits.append("Elongation missing; torsional impact toughness must be experimentally tested.")

    if mo >= 0.15 or cr >= 0.7 or ni >= 1.5:
        gear_score += 10
        gear_reasons.append("Cr/Mo/Ni additions enhance deep hardenability and temper resistance in thick shaft sections.")
    if is_expensive_alloy:
        gear_limits.append("High Co/Ni content makes this cost-effective mainly for aerospace, motorsport, or extreme-torque drives rather than commodity gearboxes.")

    assessments.append(
        _make_assessment(
            "Gears, Shafts & Power Transmission",
            gear_score,
            " ".join(gear_reasons) or "Assessed on torsional yield resistance, hardenability, and shock ductility.",
            " ".join(gear_limits) or "Verify surface hardness/fatigue life (S-N) and lubrication compatibility.",
            "Drive shafts, heavy-duty pinions, aerospace splines, torsion bars, turbine spindles",
        )
    )

    # 3. Corrosion-Resistant & Chemical/Marine Equipment
    corr_score = 15
    corr_reasons = []
    corr_limits = []
    if is_stainless:
        corr_score += 50
        corr_reasons.append(
            f"Chromium content ({cr:.2f} wt.% >= 10.5 wt.% threshold) forms a protective Cr2O3 passive film against oxidation and aqueous corrosion."
        )
        if is_marine_stainless:
            corr_score += 20
            corr_reasons.append(
                f"Molybdenum ({mo:.2f} wt.%) and Cr raise the pitting resistance indicator (PREN ~ {pren:.1f}) for chloride/marine resistance."
            )
        else:
            corr_limits.append("Low Mo limits resistance to warm chloride pitting and crevice corrosion compared to 316-class steels.")
        if el is not None and el >= 12.0:
            corr_score += 10
            corr_reasons.append(f"Good ductility ({el:.1f}%) supports fabrication into pressure-retaining or fluid-handling hardware.")
        elif low_ductility:
            corr_score -= 12
            corr_limits.append(f"Low elongation ({el:.1f}%) and high strength increase stress-corrosion cracking (SCC) sensitivity in chlorides.")
    else:
        corr_score = 15
        corr_limits.append(
            f"Chromium is only {cr:.2f} wt.% (<10.5 wt.% passive film threshold); lacks intrinsic stainless corrosion resistance and will rust/corrode without coatings."
        )

    assessments.append(
        _make_assessment(
            "Corrosion-Resistant & Chemical/Marine Equipment",
            corr_score,
            " ".join(corr_reasons) or "Evaluated primarily on passive Cr2O3 film stability (Cr >= 10.5 wt.%) and Mo/N pitting resistance.",
            " ".join(corr_limits) or "Confirm chloride, temperature, and crevice-corrosion limits for target media.",
            "Chemical valve stems, marine propeller shafts, pump impellers, process vessels",
        )
    )

    # 4. Machinery, Tooling & Dies
    tool_score = 40
    tool_reasons = []
    tool_limits = []
    if uts >= 1400 and (ys is None or ys >= 1150):
        tool_score += 32
        tool_reasons.append(
            f"High compressive/tensile strength (UTS {uts:.0f} MPa) resists plastic deformation in dies, mandrels, and high-load tooling."
        )
    elif uts >= 850:
        tool_score += 18
        tool_reasons.append(f"Adequate structural strength (UTS {uts:.0f} MPa) for general machinery pins, fixtures, and wear plates.")
    else:
        tool_score -= 10
        tool_limits.append(f"Lower strength (UTS {uts:.0f} MPa) limits suitability for heavy forging dies or high-contact tooling.")

    if mo >= 1.0 or w >= 0.5 or v >= 0.2 or cr >= 4.0:
        tool_score += 18
        tool_reasons.append("Mo/W/V/Cr carbide or intermetallic formers promote secondary hardening, temper resistance, and wear durability.")
    if el is not None and el >= 5.0:
        tool_score += 5
    elif unknown_ductility:
        tool_limits.append("Elongation missing; evaluate impact toughness before cyclic die-striking service.")

    assessments.append(
        _make_assessment(
            "Machinery, Tooling & Dies",
            tool_score,
            " ".join(tool_reasons) or "Assessed on yield resistance, secondary-hardening elements, and wear tolerance.",
            " ".join(tool_limits) or "Surface nitriding or PVD coating may further improve abrasive wear life.",
            "Extrusion rams, die-casting cores, heavy machinery pins, precision punches, wear liners",
        )
    )

    # 5. Automotive Components
    auto_score = 40
    auto_reasons = []
    auto_limits = []
    if high_ductility and 500 <= uts <= 1600:
        auto_score += 30
        auto_reasons.append(
            f"Balanced strength (UTS {uts:.0f} MPa) and ductility (El {el:.1f}%) suit crash/fatigue-critical automotive suspension, axle, and fastener parts."
        )
    elif uts > 1600:
        auto_score += 12
        auto_reasons.append(f"Ultra-high strength (UTS {uts:.0f} MPa) enables extreme lightweighting for motorsport/specialty fasteners.")
        if is_expensive_alloy:
            auto_score -= 18
            auto_limits.append("High Co/Ni alloy cost is generally prohibitive for mass-market automotive production.")
    else:
        auto_score += 15
        auto_reasons.append(f"Cost-effective strength level (UTS {uts:.0f} MPa) for brackets, shafts, and cold-formed hardware.")

    if low_ductility:
        auto_score -= 20
        auto_limits.append(f"Low elongation ({el:.1f}%) limits cold-forming and energy-absorbing crash applications.")
    elif unknown_ductility:
        auto_score -= 8
        auto_limits.append("Missing elongation prevents full formability/crash-energy verification.")

    if not weldability_good and c >= 0.25:
        auto_limits.append("Elevated carbon/hardenability requires controlled heat treatment or mechanical fastening rather than standard spot welding.")

    assessments.append(
        _make_assessment(
            "Automotive Components",
            auto_score,
            " ".join(auto_reasons) or "Evaluated on strength-ductility balance, formability, and alloy economics.",
            " ".join(auto_limits) or "Validate cyclic fatigue endurance and corrosion coating for underbody exposure.",
            "Connecting rods, axle shafts, high-tensile wheel/engine bolts, suspension linkages",
        )
    )

    # 6. Pipelines, Pressure Vessels & Energy
    pipe_score = 35
    pipe_reasons = []
    pipe_limits = []
    if el is not None and el >= 14.0:
        pipe_score += 25
        pipe_reasons.append(f"Ductility of {el:.1f}% supports leak-before-break toughness margins in pressurized hardware.")
    elif moderate_ductility:
        pipe_score += 10
        pipe_reasons.append(f"Moderate ductility ({el:.1f}%) acceptable for specialized pressure-retaining valves and turbine bolting.")
    elif low_ductility:
        pipe_score -= 25
        pipe_limits.append(f"Low elongation ({el:.1f}%) violates standard pressure-vessel toughness/ductility safety margins.")
    elif unknown_ductility:
        pipe_score -= 15
        pipe_limits.append("Elongation missing; ASME/API pressure-vessel qualification requires measured elongation and Charpy impact energy.")

    if is_stainless:
        pipe_score += 20
        pipe_reasons.append(f"Cr ({cr:.2f} wt.%) enhances corrosion/oxidation resistance for process piping and sour/wet energy service.")
    elif mo >= 0.2 and cr >= 0.8:
        pipe_score += 12
        pipe_reasons.append("Cr-Mo alloying improves creep resistance and high-temperature strength for power/energy hardware.")

    if uts > 1500 and not weldability_good:
        pipe_score -= 15
        pipe_limits.append(
            "Ultra-high strength (>1500 MPa) and high alloy content increase field-welding complexity and hydrogen-induced cracking (HIC) risk in sour service."
        )

    assessments.append(
        _make_assessment(
            "Pipelines, Pressure Vessels & Energy",
            pipe_score,
            " ".join(pipe_reasons) or "Assessed on ductility safety margin, weldability, and environmental resistance.",
            " ".join(pipe_limits) or "Must verify Charpy V-notch toughness and NACE MR0175 limits if H2S is present.",
            "High-pressure valve bodies, turbine bolting, downhole oilfield tools, process vessels",
        )
    )

    # 7. Structural & Construction Applications
    struct_score = 25
    struct_reasons = []
    struct_limits = []
    if weldability_good and high_ductility and 350 <= uts <= 900:
        struct_score += 55
        struct_reasons.append(
            f"Good weldability (C {c:.2f} wt.%), high ductility (El {el:.1f}%), and structural strength (UTS {uts:.0f} MPa) fit bridges and building frames."
        )
    else:
        if is_expensive_alloy:
            struct_score -= 15
            struct_limits.append(
                "High Co/Ni/Mo alloying makes this far too expensive for bulk civil/construction tonnage."
            )
        if not weldability_good:
            struct_limits.append(
                f"High alloy/carbon hardenability (CEq ~ {indicators['ceq_iiw']}) impedes standard field welding in construction."
            )
        if uts >= 1000 and (el is None or el >= 10.0):
            struct_score += 20
            struct_reasons.append(
                f"High tensile/yield capacity (UTS {uts:.0f} MPa) can serve niche high-strength structural tension rods or bridge cable/bolt hardware."
            )
        elif low_ductility:
            struct_score -= 15
            struct_limits.append(f"Low elongation ({el:.1f}%) is unsuitable for seismic or ductile civil structures.")

    assessments.append(
        _make_assessment(
            "Structural & Construction Applications",
            struct_score,
            " ".join(struct_reasons) or "Assessed on field weldability, seismic ductility, and cost-to-strength efficiency.",
            " ".join(struct_limits) or "Verify ASTM structural code compliance and weld procedure specification (WPS).",
            "High-strength structural tension bolts, bridge pins, seismic brackets (where weldable)",
        )
    )

    assessments.sort(key=lambda a: a.score, reverse=True)

    verification_badge = (
        "Verified Commercial Standard Grade"
        if is_verified_grade
        else "Composition-Based Material Record (No Official AISI Grade Assigned)"
    )

    top_sectors = [a.sector for a in assessments if a.suitability == "Highly Suitable"]
    if not top_sectors:
        top_sectors = [assessments[0].sector]

    summary_text = (
        f"{material_label} belongs to **{family}** with UTS = {uts:.1f} MPa"
        + (f", YS = {ys:.1f} MPa" if ys is not None else "")
        + f", and Elongation = {_fmt_el(el)}. "
        + f"Primary multi-property fit: {', '.join(top_sectors[:2])}."
    )

    return {
        "material_label": material_label,
        "verification_status": verification_badge,
        "metallurgical_family": family,
        "summary": summary_text,
        "indicators": indicators,
        "properties": {
            "yield_strength_mpa": ys,
            "tensile_strength_mpa": uts,
            "elongation_pct": el,
        },
        "assessments": assessments,
    }


def _make_assessment(
    sector: str,
    raw_score: int,
    rationale: str,
    limitations: str,
    example_components: str,
) -> SectorAssessment:
    score = max(0, min(100, int(raw_score)))
    if score >= 70:
        suitability = "Highly Suitable"
    elif score >= 45:
        suitability = "Conditionally Suitable"
    else:
        suitability = "Limited / Not Recommended"
    return SectorAssessment(
        sector=sector,
        suitability=suitability,
        score=score,
        rationale=rationale,
        limitations=limitations,
        example_components=example_components,
    )
