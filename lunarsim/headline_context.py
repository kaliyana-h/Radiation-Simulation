"""Provenance / trust flags that ride on every GCR headline in the GUI and report.

Dash-free on purpose (so it is laptop-testable): gui.py renders these, this module
only decides WHAT to say. Every flag is ADVISORY -- nothing here changes a computed
dose, and nothing reads a dose target or a limit (target-blind). Inputs are the
design's areal density, which engine served the number, and the assessment's mean Q.

Flags, in display order:
  engine      which engine produced the headline (thin-wall kernel fold vs flood MC)
  confidence  dosimetry.areal_density_confidence HIGH / MEDIUM / LOW band
  near_gate   areal density within +/-NEAR_GATE_FRAC of the kernel<->flood crossover,
              where a small wall change can switch engines and step the headline
  q_fallback  the mean Q is the flat DEFAULT_QUALITY_FACTOR, i.e. no LET-weighted
              dose-equivalent scorer reported and the dose-equivalent is NOT emergent
"""
from __future__ import annotations

from .dosimetry import (DEFAULT_QUALITY_FACTOR, NASA_Q_ORGAN_RATIO,
                        areal_density_confidence)

NEAR_GATE_FRAC = 0.20          # +/-20% of the crossover areal density
DEFAULT_CROSSOVER_GCM2 = 19.0  # kernel meta "crossover_gcm2" (all shipped kernels)
ORBIT_CROSSOVER_GCM2 = 50.0    # orbit hand-off (dosimetry.ORBIT_CROSSOVER_GCM2, 2026-12-19)

ENGINE_TEXT = {
    "kernel": ("Engine: thin-wall kernel fold — precomputed phantom-matched R(E) "
               "folded against the free-field GCR flux (no flood normalisation)."),
    "flood": ("Engine: flood Monte Carlo — this design transported in Geant4, "
              "scored on the habitat-wide wall lining."),
}

CONFIDENCE_LEVEL = {"high": "ok", "medium": "warn", "low": "alert"}

COMBINED_ENVELOPE_NOTE = (
    "Conservative envelope, not a single solar epoch: the GCR gate uses the "
    "selected solar-modulation phase and the SPE gate the selected design event "
    "independently. Large SPEs cluster near solar maximum, when GCR is suppressed, "
    "so the default pairing (solar-minimum GCR + hardest event) is a worst + worst "
    "bound. Pick a high solar-modulation phase to pair the event with the GCR "
    "field it would actually co-occur with.")


# ---------------------------------------------------------------------------
# Systematic (model) uncertainty band -- separate from the headline ± (MC (+) phi).
# Each term is a documented model spread, not a fit; none reads a dose target.
# Symmetric terms combine in quadrature (log-symmetric: lo = 1/(1+s)); one-sided
# terms are known-direction biases and multiply onto one edge only.
GCR_MODEL_REL = 0.15       # GCR input spectrum/normalisation (Matthiae vs PAMELA /
                           # BON2020 spread; memory flood-heavy-abundance-overweight)
TRANSPORT_REL = 0.25       # cross-code transport spread (Geant4 vs HZETRN/OLTARIS,
                           # 20-30%); SUBSUMES the in-Geant4 physics-list swap
PHYSICS_LIST_REL = 0.074   # QMD vs modular fragmentation (fragmentation_sensitivity);
                           # listed for transparency, inside TRANSPORT_REL
# Energy above the 20 GeV/n source ceiling, which NEITHER engine transports. The
# 5/6-20 GeV/n band the kernel used to miss (+7.6% @0 -> +21% @50, measured by the
# tail MC) is in the central value since the 2026-11-05 tail promotion. What is
# left is the >20 GeV/n flux: 1.3% of the free-field flux vs 6.7% for that band, so
# the bias is ESTIMATED as the measured lift scaled by 1.3/6.7 (not measured).
CEILING_SURFACE = 0.015    # +1.5% at 0 g/cm2 ...
CEILING_DEEP = 0.04        # ... growing to +4% at 50 g/cm2
CEILING_DEEP_GCM2 = 50.0
GATE_STEP = 1.092          # kernel->flood headline step at the 19 g/cm2 crossover.
                           # 2026-12-19 CAL 0.94932 -> 1.0 rescales the flood side:
                           # 215.5 / 0.94932 = 227.0, / 207.9 = 1.092 (DERIVED, not
                           # re-measured; the next validation-suite run checks it).
                           # Was 1.037 at CAL 0.949:
                           # flood skin 215.5 (+/-0.6%, MEASURED 2026-11-16) / kernel E
                           # 207.9 (Al dome) since the 2026-12-14 regolith-floor kernel
                           # promotion (paper/kernel_floor_probe.py, 180 cm floor arms,
                           # kernel E@19 x1.178 +/- 0.061). Was 1.221 on the pre-floor
                           # kernel (E 176.5, 2026-12-08 20 g/cm2 anchor), 1.169 before
                           # that anchor, 1.180 with the 22 cm kernel, ~1.4 before the
                           # tail promotion (paper/tail_vs_flood.py)
# Before the floor the 1.221 step split, approximately, into ~1.10 like-for-like
# engine (kernel sphere vs flood phantom, paper/qbar_breakdown.py) x ~1.11 lining-H
# -> organ-E quantity switch, part of which was the regolith-albedo neutron share the
# kernel had no floor for (review 2026-12-08 #3). The floor lift lands on both parts
# (E x1.18, skin x1.12 at 19), so that split is RETIRED, not re-measured: the residual
# (1.037 then, 1.092 at CAL 1.0) is reported unsplit. The band term uses the full
# GATE_STEP as before.
GATE_STEP_ENGINE = GATE_STEP   # residual, unsplit since the 2026-12-14 floor promotion
GATE_STEP_QUANTITY = 1.0
# Flux below the kernel's lowest energy node is dropped by the fold (kernel engine
# only; the flood transports the full spectrum). Bounded 2026-11-20 as an UPPER
# limit of the low read: <=5% bare, <=3% at 2.025 g/cm2, 0 from 10 g/cm2 up (those
# low-energy ions stop in the wall). Piecewise-linear between the kernel anchors.
BOTTOM_NODE_BIAS = ((0.0, 0.05), (2.025, 0.03), (10.0, 0.0))
NASA_Q_RATIO = NASA_Q_ORGAN_RATIO  # 1.20, ICRP-60 -> NASA/Cucinotta Q at the organ level (Option C
                           # i3); a CONVENTION choice, reported, not added to the band
# Flood normalisation. Until 2026-12-19 the shipped CAL was 0.94932, a historical
# re-anchor that read ~5% low of the geometric CAL_phys 0.999 +/- 0.026 (gauge
# ray-trace; PC per-species measure 0.981 +/- 0.031, 2026-11-05). USER DECISION
# 2026-12-19: CAL = 1.0, the geometric value. The one-sided "~5% low" band term is
# replaced by the derivation's own symmetric +/-2.6%. Flood engine only (the kernel
# is normalised to the free-field flux directly).
CAL_SHIPPED = 1.0
CAL_PHYS = 0.999
CAL_REL = 0.026
# Orbit hand-off step at 50 g/cm2 (flood / kernel): the pooled PC orbit check
# (paper/orbit_flood_check.py, 4 seeds, 2026-12-18) read flood/kernel skin
# 0.92 / 0.89 / 0.91 at 19 / 30 / 54 g/cm2 at CAL 0.949, flat with depth; at CAL 1.0
# that is ~0.96, so in orbit the kernel reads slightly HIGH of the flood.
ORBIT_GATE_STEP = 0.96
# Delta-ray Q convention: giving an ion's delta electrons the parent's Q (instead
# of their own L) raises E by +0.34% at 54 g/cm2 and +1.8% at 19 (paired parent-Q
# twin, full-composition fold, 2026-11-18; a LOWER bound). User decision: keep
# own-L ICRP scoring, so like NASA Q this is a convention, reported not in band.
# Linear in depth between the two measured points, held flat outside them.
DELTA_RAY_BIAS = ((19.0, 0.018), (54.0, 0.0034))
# Phantom organ depth / size (revised 2026-12-08 after the PC r20 run, 93fd971/3dec684).
# The kernel's 15 cm water sphere puts its organ shells at mean isotropic shielding
# 8.1-14.8 g/cm2, wT-weighted ~2.3 g/cm2 shallower than the ICRP-103 organ set (15.3;
# Matthiae, Berger & Reitz 2013, Table 1). A mean-shielding REWEIGHT of the shipped
# shells predicted the SPE effective dose reads up to ~3x high; the TRANSPORTED 20 cm
# phantom (organs placed by Table 1) REFUTES that: E r20/r15 0.84-1.10, skin D
# 0.87-0.98, BFO D 0.80-0.92 (a mean underweights an organ's thin directions on a
# steep SPE depth-dose). External checks agree: our BFO tracks NASA's CAM
# (Bier 1998, ~+-10% at 2-5 g/cm2) and sits inside the JAXA-NASA-RSA spread
# (Shavers 2024, 0.85-0.97x NASA/RSA). So phantom size is a MEASURED ~+-10-20%
# spread, reported, never in the band, never applied. The BFO verdict keeps its
# depth-defined 3-6 cm shell (NASA's 5 cm point).
# GCR: the reweight (a flat depth-dose, where a mean is adequate) stays as the kernel
# term, capped at +-10% (GCR_ORGAN_DEPTH_CAP); the flood headline is lining H, not
# an organ effective dose, so it carries no term.
ORGAN_DEPTH_GCR = ((0.0, 1.091), (1.4, 1.057), (2.7, 1.033), (8.1, 1.008),
                   (18.9, 0.967), (50.0, 0.960))
# REFUTED mean-shielding reweight for the SPE NASA-Q effective dose (kept ONLY as the
# 'pred' column of paper/spe_depth_kernel.py compare; never shown as a caveat).
ORGAN_DEPTH_SPE = {
    "aluminium": {
        "feb1956": ((0.5, .70), (1, .77), (2, .82), (5, .91), (10, .96), (20, .99),
                    (50, .97), (100, .90), (200, .85)),
        "oct1989": ((0.5, .60), (1, .65), (2, .71), (5, .84), (10, .91), (20, .96),
                    (50, .94), (100, .85), (200, .85)),
        "aug1972": ((0.5, .36), (1, .45), (2, .56), (5, .74), (10, .85), (20, .92),
                    (50, .89), (100, .76), (200, .85)),
    },
    "polyethylene": {
        "feb1956": ((0.5, .73), (2, .83), (10, 1.03), (50, .98)),
        "oct1989": ((0.5, .62), (2, .75), (10, .98), (50, .96)),
        "aug1972": ((0.5, .39), (2, .61), (10, .93), (50, .94)),
    },
    "evasuit": {
        "feb1956": ((0.3, .68), (0.5, .72), (1, .79), (2, .85)),
        "oct1989": ((0.3, .59), (0.5, .62), (1, .68), (2, .75)),
        "aug1972": ((0.3, .33), (0.5, .38), (1, .48), (2, .59)),
    },
}
GCR_ORGAN_DEPTH_CAP = 0.10
# Measured phantom-size spread for SPE quantities: r20/r15 ratio ranges over the
# three events, Al walls 0-200 g/cm2 (PC 2026-12-08; Aug 150-200 unconverged).
SPE_PHANTOM_RANGE = {"E": (0.84, 1.10), "skin": (0.87, 0.98), "bfo": (0.80, 0.92)}
# Skin basis. The 1500 mGy-Eq skin limit is judged on the MOST-EXPOSED skin (the
# upward-facing basal layer, dosimetry.SKIN_MAX_FACTOR, measured by transport); the
# body-averaged 0-5 mm shell (~JAXA organ-mean) is shown alongside. Shavers et al.
# 2024 (NASA/RSA point vs body average, Oct-89 x2.7 @5 / x2.0 @20 g/cm2 Al) is a
# target-blind cross-check of the measured factors, not an input.
SKIN_MAX_LABEL = "Skin, most-exposed area"
SKIN_MAX_TOOLTIP = (
    "Dose to the skin on the upward side of the body, where solar protons arrive "
    "from open sky; the ground shields the other side. Taken at the basal layer "
    "(50–100 µm deep, top 30° of the body). NASA and the Russian agency report skin "
    "at a point like this, and the skin limit exists to prevent local skin injury. "
    "'Body average' spreads the same energy over the whole skin, which is how JAXA "
    "reports it.")


def _interp_clamped(pts, x: float) -> float:
    """Piecewise-linear through (x, y) points, held flat outside them."""
    if x <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return pts[-1][1]


def organ_depth_factor_gcr(ad_gcm2: float) -> float:
    """Implied / shipped kernel effective dose for ICRP-depth organs (advisory,
    capped at +-GCR_ORGAN_DEPTH_CAP)."""
    f = _interp_clamped(ORGAN_DEPTH_GCR, max(ad_gcm2, 0.0))
    return min(max(f, 1 - GCR_ORGAN_DEPTH_CAP), 1 + GCR_ORGAN_DEPTH_CAP)


def spe_organ_depth_factor(ad_gcm2, event, material="aluminium"):
    """Implied / shipped SPE effective dose for ICRP-depth organs, or None when the
    event or depth is unknown. Unknown materials use the aluminium table (the fold
    itself falls back to the Al kernel)."""
    if ad_gcm2 is None:
        return None
    table = ORGAN_DEPTH_SPE.get(material, ORGAN_DEPTH_SPE["aluminium"])
    pts = table.get(event)
    if pts is None:
        return None
    return _interp_clamped(pts, float(ad_gcm2))


def spe_phantom_note(quantity: str = "E"):
    """Measured phantom-size spread for an SPE quantity ('E', 'skin', 'bfo'), as a
    short note, or None for an unknown quantity. Advisory: numbers unchanged."""
    r = SPE_PHANTOM_RANGE.get(quantity)
    if r is None:
        return None
    return (f"phantom size: a 20 cm phantom with ICRP-depth organs gives "
            f"×{r[0]:.2f}–{r[1]:.2f} (measured, not in ±)")


def spe_skin_note(a):
    """(text, loud) note on the basis of an SPE skin headline (advisory).

    With a measured most-exposed factor: names the factor and why it may be a lower
    bound (loud) or held above 20 g/cm2 (reads high). Without one (King,
    unknown event): says the shown skin is the body average and, where the event
    is known, quotes the aluminium factor at this depth for scale (loud)."""
    from .dosimetry import skin_max_factor
    f = getattr(a, "skin_max_factor", None)
    held = getattr(a, "skin_max_held", None)
    if f is not None and held == "orbit":
        reasons = list(getattr(a, "skin_max_lower_bound_reasons", []) or [])
        return ("most-exposed = body-averaged skin (orbit, isotropic sky); lower bound: "
                + "; ".join(reasons)), True
    if f is not None:
        donor = getattr(a, "skin_max_borrowed", None)
        t = (f"most-exposed = body-averaged skin × {f:.2f} (upward-facing basal layer, "
             + (f"measured for a {donor} wall and applied provisionally to "
                f"{getattr(a, 'kernel_material', '') or 'this material'})" if donor
                else "measured by transport)"))
        if held == "above":
            t += "; factor held at its 20 g/cm² value (still falling with depth, reads high)"
        elif held == "single":
            t += "; factor measured at one suit thickness only"
        if getattr(a, "skin_max_node_fold", False):
            t += ("; factor from the mono-node fold, which read 15–31% high where "
                  "bin-checked")
        reasons = list(getattr(a, "skin_max_lower_bound_reasons", []) or [])
        if reasons:
            t += "; lower bound: " + "; ".join(reasons)
        return t, bool(reasons)
    ad = getattr(a, "kernel_wall_gcm2", None)
    mat = getattr(a, "kernel_material", "") or ""
    spec = getattr(a, "spectrum", "") or ""
    why = ("legacy King spectrum" if spec != "k2021" else
           f"{mat or 'this material'} wall")
    t = f"body-averaged 0–5 mm skin; most-exposed skin not measured for the {why}"
    ref = skin_max_factor(ad, getattr(a, "event", "") or "", "aluminium", "k2021")
    if ref is not None:
        t += (f" (an aluminium wall of this depth gives most-exposed ×{ref['factor']:.1f}"
              " the body average)")
    return t, True


def _ceiling_bias(ad_gcm2: float) -> float:
    x = min(max(ad_gcm2, 0.0), CEILING_DEEP_GCM2) / CEILING_DEEP_GCM2
    return CEILING_SURFACE + (CEILING_DEEP - CEILING_SURFACE) * x


def _bottom_node_bias(ad_gcm2: float) -> float:
    pts = BOTTOM_NODE_BIAS
    x = max(ad_gcm2, 0.0)
    if x >= pts[-1][0]:
        return 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return 0.0


def _delta_ray_bias(ad_gcm2: float) -> float:
    (x0, y0), (x1, y1) = DELTA_RAY_BIAS
    x = min(max(ad_gcm2, x0), x1)
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def _gate_weight(ad_gcm2: float, crossover_gcm2: float) -> float:
    """1 at the crossover, fading linearly to 0 at the near-gate window edge."""
    half = NEAR_GATE_FRAC * crossover_gcm2
    return max(0.0, 1.0 - abs(ad_gcm2 - crossover_gcm2) / half)


def systematic_band(ad_gcm2: float, engine: str,
                    crossover_gcm2: float = DEFAULT_CROSSOVER_GCM2) -> dict:
    """Multiplicative systematic band for a GCR headline: {lo, hi, terms}.

    terms is a list of {key, label, lo, hi, kind, in_band} (multipliers; kind
    'sym' = two-sided spread, 'bias' = known-direction one-sided). The headline
    times lo/hi brackets the model spread; MC statistics and phi are NOT included
    (the GUI shows them as the separate ±). Purely advisory -- never feeds the physics."""
    if engine not in ENGINE_TEXT:
        raise ValueError(f"unknown engine {engine!r}")
    terms = [
        {"key": "gcr_model", "label": "GCR input spectrum",
         "lo": 1 / (1 + GCR_MODEL_REL), "hi": 1 + GCR_MODEL_REL, "kind": "sym",
         "in_band": True},
        {"key": "transport", "label": "transport code (cross-code spread)",
         "lo": 1 / (1 + TRANSPORT_REL), "hi": 1 + TRANSPORT_REL, "kind": "sym",
         "in_band": True},
        {"key": "physics_list", "label": "Geant4 physics list (within transport)",
         "lo": 1 / (1 + PHYSICS_LIST_REL), "hi": 1 + PHYSICS_LIST_REL,
         "kind": "sym", "in_band": False},
        {"key": "ceiling", "label": "energy above the 20 GeV/n ceiling (estimate)",
         "lo": 1.0, "hi": 1 + _ceiling_bias(ad_gcm2),
         "kind": "bias", "in_band": True},
    ]
    if engine == "kernel" and _bottom_node_bias(ad_gcm2) > 0:
        terms.append({"key": "bottom_node",
                      "label": "flux below the kernel's lowest energy node (bound)",
                      "lo": 1.0, "hi": 1 + _bottom_node_bias(ad_gcm2),
                      "kind": "bias", "in_band": True})
    if engine == "flood":
        terms.append({"key": "cal",
                      "label": f"flood normalisation (geometric CAL, ±{CAL_REL:.1%})",
                      "lo": 1 / (1 + CAL_REL), "hi": 1 + CAL_REL, "kind": "sym",
                      "in_band": True})
    orbit = crossover_gcm2 == ORBIT_CROSSOVER_GCM2
    gate_step = ORBIT_GATE_STEP if orbit else GATE_STEP
    w = _gate_weight(ad_gcm2, crossover_gcm2)
    if w > 0:
        step = 1 + (gate_step - 1) * w
        # Surface: the kernel reads low of the flood at the hand-off (step > 1).
        # Orbit: the kernel reads slightly high (step < 1). Either way the term
        # spans the other engine's value from this one.
        x = step if engine == "kernel" else 1 / step
        lo, hi = min(1.0, x), max(1.0, x)
        label = (f"engine hand-off (orbit, flood/kernel ≈×{gate_step:.2f} at "
                 f"{crossover_gcm2:.0f} g/cm²)" if orbit else
                 f"engine hand-off (≈×{gate_step:.2f} residual, kernel "
                 f"floor-lifted; lining H → organ E unsplit)")
        terms.append({"key": "gate", "label": label,
                      "lo": lo, "hi": hi, "kind": "bias", "in_band": True})
    terms.append({"key": "q_model", "label": "quality-factor convention (NASA Q)",
                  "lo": 1.0, "hi": NASA_Q_RATIO, "kind": "bias", "in_band": False})
    terms.append({"key": "delta_ray",
                  "label": "delta-ray Q convention (parent-ion Q, lower bound)",
                  "lo": 1.0, "hi": 1 + _delta_ray_bias(ad_gcm2),
                  "kind": "bias", "in_band": False})
    if engine == "kernel":
        f = organ_depth_factor_gcr(ad_gcm2)
        terms.append({"key": "organ_depth",
                      "label": "phantom organ depth (15 cm sphere vs ICRP organs, "
                               "reweight, capped ±10%)",
                      "lo": min(f, 1.0), "hi": max(f, 1.0),
                      "kind": "bias", "in_band": False})

    used =[t for t in terms if t["in_band"]]
    sym = sum((t["hi"] - 1) ** 2 for t in used if t["kind"] == "sym") ** 0.5
    lo, hi = 1 / (1 + sym), 1 + sym
    for t in used:
        if t["kind"] == "bias":
            lo *= t["lo"]
            hi *= t["hi"]
    return {"lo": lo, "hi": hi, "terms": terms}


def band_text(value: float, band: dict, unit: str = "mSv/yr") -> str:
    """'systematic 142-246 mSv/yr' -- the bracket the model spread allows."""
    return (f"systematic {value * band['lo']:.0f}–{value * band['hi']:.0f} {unit}")


def is_q_fallback(quality_factor) -> bool:
    """True when the mean Q is exactly the flat default, i.e. no LET-weighted
    dose-equivalent scorer was present. An emergent H/D landing on 3.5 to 1e-9
    is not a realistic coincidence."""
    if quality_factor is None:
        return False
    return abs(float(quality_factor) - DEFAULT_QUALITY_FACTOR) < 1e-9


def headline_flags(ad_gcm2: float, engine: str, quality_factor=None,
                   crossover_gcm2: float = DEFAULT_CROSSOVER_GCM2) -> list:
    """Ordered list of {key, level, text} dicts for one GCR headline.
    level is one of 'info' | 'ok' | 'warn' | 'alert'."""
    if engine not in ENGINE_TEXT:
        raise ValueError(f"unknown engine {engine!r}")
    flags = [{"key": "engine", "level": "info", "text": ENGINE_TEXT[engine]}]

    band = areal_density_confidence(
        ad_gcm2, orbit=crossover_gcm2 == ORBIT_CROSSOVER_GCM2)
    flags.append({"key": "confidence", "level": CONFIDENCE_LEVEL[band["level"]],
                  "label": band["label"],
                  "text": f"Confidence: {band['level'].upper()} ({band['label']}) — "
                          f"{band['message']}"})

    if abs(ad_gcm2 - crossover_gcm2) <= NEAR_GATE_FRAC * crossover_gcm2:
        side = "below" if ad_gcm2 < crossover_gcm2 else "at/above"
        other = "flood MC" if ad_gcm2 < crossover_gcm2 else "thin-wall kernel"
        flags.append({"key": "near_gate", "level": "alert",
                      "text": f"Near the engine hand-off: {ad_gcm2:.1f} g/cm² is "
                              f"{side} the {crossover_gcm2:.0f} g/cm² crossover "
                              f"(within ±{NEAR_GATE_FRAC:.0%}). A small wall change "
                              f"switches to the {other} and can step the headline; "
                              "compare against a design clearly on either side."})

    if is_q_fallback(quality_factor):
        flags.append({"key": "q_fallback", "level": "warn",
                      "text": f"Mean Q is the flat {DEFAULT_QUALITY_FACTOR:g} "
                              "default — no LET-weighted dose-equivalent scorer "
                              "reported, so the dose-equivalent is assumed, not "
                              "emergent. Treat it as indicative."})
    return flags
