"""Habitat Dose -- Dash GUI for the lunar-habitat radiation workshop.

Layout matches the agreed mockup:

  * Left rail  : branded "Habitat Dose" -> Habitat Geometry -> Primary Wall
                 (+ collapsible extra shielding layer) -> exposure -> Run.
  * Header     : "Habitat Dose" + a live config subtitle line.
  * Tabs       : Habitat Overview | GCR Environment | Dose Analysis.
  * Overview   : Dose cross-section / 3-D wireframe toggle over the habitat model.
  * Right rail : Dose Metrics card stack + Design Parameters.

The numbers are NOT analytical -- TOPAS runs in the background (Run button ->
job poll) and the Dose Metrics fill in when the run converges. Geometry, the
config line and Design Parameters update live as the design changes.

Run:  TOPAS_G4_DATA_DIR=~/G4Data ~/topas/.venv/bin/python -m lunarsim.gui
"""
from __future__ import annotations

import os
os.environ.setdefault("TOPAS_G4_DATA_DIR", os.path.expanduser("~/G4Data"))

import math
from pathlib import Path
from dash import Dash, html, dcc, Input, Output, State, ALL, ctx, no_update
import plotly.graph_objects as go

import base64
import datetime as _dt
import json
from dataclasses import replace as _dc_replace

from .spec import (HabitatSpec, WallLayer, MATERIALS, SHAPES, REGOLITH_SITES,
                   SUIT_MATERIALS, eva_suit_spec)
from .bridge import (FULL_RUN, WORST_CASE_SPE, SOFT_SPE, OCT1989_SPE,
                     DEFAULT_BEAM_SPOT_CM)
from .dosimetry import (assess, assess_composition, assess_spe, provenance_str,
                        headline_rel_err, SPE_EXTRAPOLATED_FRACTION,
                        gcr_scalar_fluence_rate, DOSE_LIMITS_MSV,
                        gauge_size_flag, _gauge_corr,
                        beam_footprint_flag,
                        assess_gcr_thinwall, _gcr_thinwall_applies, career_basis,
                        _gcr_thinwall_calibrated, areal_density_confidence,
                        gcr_floor_lift, spe_orbit_scenario)
from .geometry import _enclosing_radius_cm, check_orbit_shape
from .headline_context import (headline_flags, is_q_fallback, COMBINED_ENVELOPE_NOTE,
                               ENGINE_TEXT,
                               systematic_band, band_text, spe_phantom_note,
                               DEFAULT_CROSSOVER_GCM2, ORBIT_CROSSOVER_GCM2,
                               spe_skin_note, SKIN_MAX_LABEL, SKIN_MAX_TOOLTIP)
from .jobs import default_runner, JobStatus, ConvergedComposition
from .trajviz import run_cascade, build_figure, cascade_histories

# ----------------------------------------------------------------------
# Theme  (dark, red-orange accent, light-blue metric values)
# ----------------------------------------------------------------------
BG       = "#0a0d12"      # main canvas, near-black
RAIL     = "#0e131a"      # side rails
CARD_BG  = "#141a22"      # panel / metric card
BORDER   = "#222a34"
INK      = "#e6edf3"      # primary text
MUTED    = "#8b97a7"      # secondary text
ACCENT   = "#f24f3d"      # red-orange: sliders, active tab, live values
METRIC   = "#6ea9da"      # light-blue metric numbers
GROUND   = "#6b7280"

SHAPE_LABELS = {"dome": "Dome (half-sphere)", "cylinder": "Cylinder",
                "quonset": "Half-cylinder (tunnel)",
                "buried": "Buried cylinder (regolith-covered)",
                "eva": "EVA suit"}
# Regolith type (composition only; mass/areal-density identical). Mare is the
# default and reproduces every shipped anchor; highland is the feldspathic soil
# with far less Ti+Fe (a weaker secondary-neutron producer). Soil type, not
# latitude: highlands also occur near the equator (Apollo 16), and the Moon has
# no global field, so latitude itself does not change the incident dose.
SITE_LABELS = {"mare": "Mare (basaltic)",
               "highland": "Highland (anorthositic)"}
# Example sites shown under the dropdown once a type is chosen.
SITE_EXAMPLES = {"mare": "e.g. Apollo 11/12/15/17 sites",
                 "highland": "e.g. Apollo 16, Artemis south-polar sites"}
# The suit layers are preset-only: they are consumed by the fixed EVA shape, not
# offered as free wall materials, so keep them out of the layer-material picker.
MATERIAL_OPTIONS = [{"label": m.replace("_", " ").capitalize(), "value": m}
                    for m in MATERIALS if m not in SUIT_MATERIALS]
VERDICT_COLOUR = {"SAFE": "#3fb950", "MARGINAL": "#d29922", "EXCEEDS LIMIT": ACCENT,
                  "NOT ASSESSED": MUTED}

# The headline score is compared against MORE THAN ONE agency limit, because a
# career dose limit is a risk-policy choice, not a physical constant: the same
# simulated mSv/yr can read EXCEEDS under one programme and MARGINAL under
# another. Rows are (DOSE_LIMITS_MSV key, display name, short annotation). This
# is purely a post-hoc comparison table -- no limit ever feeds back into the
# Monte-Carlo / kernel fold, so the tool stays target-blind.
# The 4th field is the quality-factor basis the limit is defined on: NASA's career
# limit is a NASA/Cucinotta-Q effective dose (judged on dosimetry.career_basis);
# ESA uses ICRP effective dose, i.e. the ICRP-60 headline itself.
SCORE_STANDARDS = (
    ("career",     "NASA career",            "flat limit, 2021 · NASA-Q", "nasa"),
    ("esa_career", "ESA career", "ICRP Q",                    "icrp"),
)
_PILL_LABEL = {"SAFE": "SAFE", "MARGINAL": "MARGINAL", "EXCEEDS LIMIT": "EXCEEDS"}
_PILL_BG = {"SAFE": "rgba(63,185,80,0.14)", "MARGINAL": "rgba(210,153,34,0.16)",
            "EXCEEDS LIMIT": "rgba(242,79,61,0.16)"}

# --- Fixed scoring preset --------------------------------------------------
# Every evaluation uses THESE settings, hidden from the student, so that two
# teams' scores -- generated in separate sessions -- are on one comparable
# scale and cannot be gamed. The graded number is the habitat-wide (wall-lining)
# annual dose equivalent (an effective-dose proxy); converge it tightly since it is the official score.
SCORING_TIER = FULL_RUN
SCORING_MISSION_DAYS = 365
# Converge on BOTH the skin (wall-lining) dose -- the official score,
# _metric_cards reads a_skin.annual_msv -- and the central crew phantom, but to
# DIFFERENT targets: skin 5%, phantom 10% (SCORING_PHANTOM_SLACK = 2x).
#
# Why both: the phantom is the crew-representative geometry, not a curiosity. A
# human torso has a ~20 cm mean chord and the phantom ~27 cm, so both are thick
# enough to stop the degraded 50-200 MeV protons a thick shield produces; the
# 2 cm lining (~4 cm mean chord) is thick enough for none of them and is a
# SHIELDING figure of merit, not a person. It reads ~1.5x lower for that reason
# (see INTERFACE_SUMMARY.md 4.1), so leaving the phantom un-converged left the
# more crew-like number as the untrustworthy one. It now converges too.
#
# Why a looser target for it: the two converge at wildly different rates, and a
# shared target lets the phantom set the whole run length. Measured on a 3 m dome
# (5 cm Al + 30 cm regolith), by round:
#     round  2:  skin 0.0071   phantom 0.0765
#     round 12:  skin 0.0064   phantom 0.0490
# The skin is done at round 2 and never improves; the phantom is a 1/sqrt(N)
# grind that needed ten further rounds (~17 h) to crawl to 4.9% -- and BARELY
# inside 5%, so a slightly noisier design just hits SCORING_MAX_BATCHES and stops
# un-converged anyway. 10% is reached in ~4 rounds, which is ~1-2 extra hours,
# clears PHANTOM_MIN_BATCHES so a real error bar is shown instead of a batch
# count, and is honest about a quantity with 135x less scoring mass than the
# skin. Tighten the slack toward 1.0 if wall-time ever stops being the binding
# constraint.
# A floor on rounds, and the reason the above is not enough on its own. The
# phantom's rel_err at n=2 is a standard error off a TWO-sample stdev, which has
# ~76% relative uncertainty and is skewed LOW -- so it frequently reports a
# SMALLER error than the truth and satisfies the target spuriously. Measured 3 m
# dome: round 2 phantom reads 0.0765, which passes a 10% target outright, yet the
# same design still read 0.0490 at round 12; on the SHARC dome the n=2 estimate
# was 3% against a 5-round value of 7%. Converging on "both" without a floor
# therefore changes nothing -- the loop stops at round 2 exactly as before, on an
# error bar that cannot be believed. The floor makes the phantom take enough
# samples for its error to mean anything before any stop is allowed.
SCORING_TARGET_REL_ERR = 0.05
SCORING_MAX_BATCHES = 12
SCORING_MIN_BATCHES = 4         # must be >= 3 for a usable stdev; see above
SCORING_CONVERGE_ON = "both"
SCORING_PHANTOM_SLACK = 2.0     # phantom target = SLACK x SCORING_TARGET_REL_ERR

# --- Solar-cycle modulation (force-field potential phi, MV) ----------------
# GCR intensity rides the ~11-year solar cycle: the heliospheric field suppresses
# the low-energy flux that dominates dose, so the annual dose swings ~2x between
# solar minimum (weak modulation, LOW phi, MAX GCR) and solar maximum (strong
# modulation, HIGH phi, suppressed GCR). phi is a pure source-normalisation knob
# -- it feeds make_source.py (the generated spectrum) and the dosimetry flux
# normalisation / thin-wall + SPE folds IDENTICALLY, through the SAME phi on the
# run's RunTier -- so selecting a phase re-generates the field at that modulation
# with NO change to geometry, transport, or CAL (no re-anchor; see
# bridge.beam_radius_for / dosimetry.gcr_species_fluence_rate). The pinned default
# stays solar minimum: it is the conservative worst case for a chronic-exposure
# verdict. The other presets answer "what if the crew flies mid-cycle / at solar
# max", and drive the phi-sweep validation (paper/phi_sweep.py).
PHI_DEFAULT_MV = SCORING_TIER.phi_mv            # 400 MV, solar minimum
PHI_DEFAULT = str(int(round(PHI_DEFAULT_MV)))   # "400" -- the radio's default value
PHI_PRESETS = [                                 # (value, short name, caption)
    ("400",  "Solar minimum", "maximum GCR · worst case"),
    ("650",  "Cycle mean",    "mid-cycle average"),
    ("1100", "Solar maximum", "suppressed GCR"),
]
_PHI_NAME = {v: name for v, name, _ in PHI_PRESETS}


def _phi_phase(phi_mv) -> str:
    """Short solar-cycle phase name for a modulation potential (falls back to the
    nearest intent when a non-preset phi is supplied)."""
    key = str(int(round(float(phi_mv))))
    if key in _PHI_NAME:
        return _PHI_NAME[key]
    phi = float(phi_mv)
    return ("Solar minimum" if phi <= 500 else
            "Solar maximum" if phi >= 950 else "Mid-cycle")


def _phi_caption(phi_mv) -> str:
    """'φ=400 MV (Solar minimum)' for the scoring-conditions / subtitle display."""
    return f"φ={int(round(float(phi_mv)))} MV ({_phi_phase(phi_mv)})"


# --- SPE design-event selector --------------------------------------------
# The acute-exposure scenario was pinned to WORST_CASE_SPE (Feb-1956, the hardest
# modern event -- worst *behind thick shielding* because its hard tail penetrates).
# For a general design tool a research user wants to test the other canonical
# events: Aug-1972 (soft, extreme fluence -- worst for skin / thin shielding) and
# Oct-1989 (hard-intermediate). Default stays Feb-1956 as the shielded worst case.
SPE_SCENARIOS = {                               # radio value -> SPEScenario
    "feb1956": WORST_CASE_SPE,
    "oct1989": OCT1989_SPE,
    "aug1972": SOFT_SPE,
}
SPE_DEFAULT = "feb1956"
SPE_PRESETS = [                                 # (value, short name, caption)
    ("feb1956", "Feb-1956", "hardest tail · shielded worst case"),
    ("oct1989", "Oct-1989", "hard-intermediate · large fluence"),
    ("aug1972", "Aug-1972", "soft · extreme fluence · worst for skin"),
]


# Sky fraction of the event fold. An isotropic event seen from the lunar surface
# arrives over 2π only (the Moon blocks the lower hemisphere): 0.5, the OLTARIS /
# GCR convention and the default. 1.0 folds the full free-space fluence onto the
# crew, an upper bound for a strongly beamed (field-aligned) onset.
SPE_SKY_DEFAULT = 0.5
SPE_SKY_PRESETS = [                             # (value, short name, caption)
    (0.5, "Isotropic", "Moon blocks half the sky (default)"),
    (1.0, "Beamed event", "full fluence on the crew · upper bound"),
]

# Site horizon: a uniform terrain mask at elevation alpha (crater floor, ridge
# shadow). The GCR flood source loses the masked rings (make_source --horizon) and
# its normalisation takes f_open = 1 - sin(alpha). The presets are the two A/B-tested
# elevations (PC 2026-12-03: domes = 1 - sin(alpha), buried150 lining 0.89/0.77).
# Rim albedo (secondaries from the crater wall) is not modelled.
HORIZON_DEFAULT = "0"
HORIZON_PRESETS = [                             # (value, short name, caption)
    ("0", "Open plain", "flat terrain, no mask (default)"),
    ("10", "10° horizon", "crater floor / ridge"),
    ("20", "20° horizon", "deep crater floor"),
]


def _horizon_deg(value) -> float:
    """Radio value -> elevation in deg (unknown values fall back to the open plain)."""
    v = str(value) if value is not None else HORIZON_DEFAULT
    return float(v) if v in {p for p, _, _ in HORIZON_PRESETS} else 0.0


def _horizon_caption(value) -> str:
    h = _horizon_deg(value)
    return ("open plain (0°)" if not h
            else f"{h:g}° mask · open sky ×{1.0 - math.sin(math.radians(h)):.3f}")


# Location: lunar surface or a free-flying module in lunar orbit. In orbit the
# regolith is removed and the sky is the full sphere less the Moon's disc (f =
# solid-angle share blocked): dose = 2(1 - f) x the surface hemisphere. NRHO f is the
# orbit average 0.15% (nrho_reference_values.md); LLO 100 km f = 0.5(1 - sqrt(1 -
# (R/r)^2)) with R = 1737.4 km. Dome only; no horizon in orbit.
ORBIT_DEFAULT = "surface"
ORBIT_PRESETS = [                               # (value, short name, caption, f)
    ("surface", "Lunar surface", "regolith ground, upper-hemisphere sky (default)", None),
    ("nrho", "Orbit · NRHO", "Gateway-class, near free space", 0.0015),
    ("llo", "Orbit · low lunar orbit", "100 km circular, Moon blocks 34% of sky",
     0.5 * (1.0 - math.sqrt(1.0 - (1737.4 / 1837.4) ** 2))),
]


def _orbit_block(value):
    """Radio value -> Moon-blocked sky fraction f for an orbit, None on the surface
    (unknown values fall back to the surface)."""
    for v, _, _, f in ORBIT_PRESETS:
        if str(value) == v:
            return f
    return None


def _orbit_caption(value) -> str:
    f = _orbit_block(value)
    if f is None:
        return "lunar surface"
    name = next(n for v, n, _, _ in ORBIT_PRESETS if v == str(value))
    return f"{name} · Moon blocks {100 * f:.2g}% of sky · sky ×{2 * (1 - f):.3f} of surface"


# Orbit shapes: closed free-flying modules (geometry.ORBIT_SHAPES). The dome closes
# into a sphere; the cylinder gains a floor mirroring its roof. Quonset, buried and
# the EVA suit are ground-bound / surface presets and are not offered in orbit.
ORBIT_SHAPE_LABELS = {"cylinder": "Cylinder module (closed)",
                      "dome": "Sphere module (closed)"}
ORBIT_SHAPE_DEFAULT = "cylinder"

# Station module presets (orbit only). GENERIC, not models of real modules: no
# published HALO / I-Hab / ESPRIT wall areal density exists (nrho_reference_values.md
# section 6). Areal densities are the aluminium-equivalent spacecraft regions of
# Wilson et al. (NTRS 20040100724 p.2; NTRS 20040087145 p.2): pressure vessel 1,
# equipped room 5, storm shelter 10 g/cm2, with water / polymer liners preferred
# for the shelter (NTRS 20040100724 p.6) and the water-wall / onboard-supplies
# shelter of Ewert et al. 2017 (NTRS 20170007947 p.8-10). Radius and length are
# notional (unsourced); the thin-wall kernel does not depend on them. Choosing a
# preset fills the editor once; "custom" leaves it alone, and every field stays
# editable afterwards.
STATION_PRESET_DEFAULT = "custom"
STATION_PRESETS = {                     # value -> (label, note, shape, r_m, len_m, layers)
    "custom": ("Custom module (define walls)",
               "Set the shape, size and wall layers yourself below.",
               None, None, None, None),
    "pressurised": (
        "Pressurised module (generic)",
        "Aluminium cylinder, 18.5 mm = 5.0 g/cm² Al: the 'equipped room' of "
        "Wilson et al. Generic, not a specific Gateway module; size notional (r 2.0 m, 6 m long).",
        "cylinder", 2.0, 6.0, [{"m": "aluminium", "t": 18.5}]),
    "shelter": (
        "Storm shelter (generic)",
        "5.0 g/cm² Al module wall lined with 50 mm water (5.0 g/cm²) = 10 g/cm², "
        "the storm shelter of Wilson et al. built from water / "
        "supplies as in Ewert et al. 2017. Generic; size "
        "notional (r 1.5 m, 2 m long, crew-quarters scale).",
        "cylinder", 1.5, 2.0, [{"m": "water", "t": 50.0}, {"m": "aluminium", "t": 18.5}]),
}


def _station_preset(value):
    """Preset tuple for a dropdown value; unknown values read as custom."""
    return STATION_PRESETS.get(str(value), STATION_PRESETS["custom"])


def _station_preset_fill(value, n_rows=None):
    """What a preset writes into the sidebar: (shape, inner_r_m, length_m,
    active_rows, mats, thks), each None for 'leave unchanged'. Layers go into pool
    rows 0..k-1; the other rows get 10 mm aluminium (what '+ Add layer' then shows)
    and stay hidden."""
    _, _, shape, r, length, layers = _station_preset(value)
    if layers is None:
        return None
    n = MAX_LAYERS if n_rows is None else n_rows
    mats = [layers[i]["m"] if i < len(layers) else "aluminium" for i in range(n)]
    thks = [f"{layers[i]['t']:g}" if i < len(layers) else "10" for i in range(n)]
    return shape, r, length, list(range(len(layers))), mats, thks


def _orbit_short(value) -> str:
    """Short location name for the headline subtitle: 'NRHO orbit',
    'low lunar orbit', or 'lunar mission' on the surface."""
    if _orbit_block(value) is None:
        return "lunar mission"
    name = next(n for v, n, _, _ in ORBIT_PRESETS if v == str(value))
    name = name.split(" · ", 1)[-1]
    return name if name.endswith("orbit") else f"{name} orbit"


CASCADE_NOTE_SURFACE = (
    "Headless Monte-Carlo: ~100 GCR protons from the same inward sky the "
    "dose runs use (parallel rays from 40 directions over the open sky, "
    "horizon mask included), traced through the shielding and ground "
    "with their secondary shower. Illustration only: the disc is sized "
    "to the habitat and heavy ions are left out. First run takes a few "
    "seconds.")
CASCADE_NOTE_SUIT = (
    "Headless Monte-Carlo: ~120 GCR protons with the directions and spectrum of "
    "the dose runs' sky. The suit is a small target, so most rays are aimed "
    "around it to show the interactions; an even sky would hit it far less often. "
    "Illustration only: do not read a hit rate from it, and heavy ions are "
    "left out. First run takes a few seconds.")
CASCADE_NOTE_ORBIT = (
    "Headless Monte-Carlo: ~100 GCR protons from the same full-sphere sky the "
    "orbit dose runs use (parallel rays from every direction except the Moon's "
    "disc), traced through the closed module with their secondary shower; "
    "there is no ground. Illustration only: the disc is sized to the module "
    "and heavy ions are left out. First run takes a few seconds.")


def _location_note(value) -> str:
    if _orbit_block(value) is None:
        return "Habitat on the regolith; sky = upper hemisphere."
    return ("Free-flying closed module: no ground, sky = full sphere less the "
            "Moon's disc. Regolith type and site horizon do not apply; SPE "
            "arrives from the whole sky. Indicative.")


def _shape_options(value) -> list[dict]:
    """Habitat-type dropdown options for a Location radio value."""
    if _orbit_block(value) is not None:
        return [{"label": ORBIT_SHAPE_LABELS[s], "value": s}
                for s in ("cylinder", "dome")]
    return ([{"label": SHAPE_LABELS[s], "value": s} for s in SHAPES]
            + [{"label": SHAPE_LABELS["eva"], "value": "eva"}])


# wall material the SPE depth kernel was transported through (dosimetry._spe_kernel_material)
_SPE_KERNEL_LABEL = {"aluminium": "Al kernel", "polyethylene": "polyethylene kernel",
                     "evasuit": "EVA-suit kernel", "water": "water kernel"}


def _spe_scenario(event, sky=None, horizon=None, orbit=None) -> "SPEScenario":
    """SPEScenario for a radio value (falls back to the shielded worst case),
    with the chosen sky fraction (falls back to the isotropic 0.5) and site horizon
    (falls back to the open plain). In orbit the sky and horizon selectors do not
    apply: the event arrives from the whole sphere, designed with f = 0 (an event is
    not orbit-averaged; see dosimetry.spe_orbit_scenario)."""
    sc = SPE_SCENARIOS.get(str(event), WORST_CASE_SPE)
    if _orbit_block(orbit) is not None:
        return spe_orbit_scenario(sc, 0.0)
    try:
        f = float(sky)
    except (TypeError, ValueError):
        f = SPE_SKY_DEFAULT
    if f not in {v for v, _, _ in SPE_SKY_PRESETS}:
        f = SPE_SKY_DEFAULT
    h = _horizon_deg(horizon)
    if f == sc.sky_fraction and h == sc.horizon_deg:
        return sc
    return _dc_replace(sc, sky_fraction=f, horizon_deg=h)

CARD = {"background": CARD_BG, "border": f"1px solid {BORDER}",
        "borderRadius": "10px", "padding": "16px", "marginBottom": "14px"}
SECTION = {"color": INK, "fontSize": "13px", "fontWeight": 700,
           "letterSpacing": "0.6px", "textTransform": "uppercase",
           "margin": "22px 0 12px"}
FIELD_LABEL = {"color": MUTED, "fontSize": "12px", "marginBottom": "6px"}
INPUT = {"width": "100%", "background": "#0b0f15", "color": INK,
         "border": f"1px solid {BORDER}", "borderRadius": "6px",
         "padding": "8px", "boxSizing": "border-box", "fontSize": "13px"}


# ----------------------------------------------------------------------
# Spec assembly from UI state  (UI is metres + millimetres; spec is cm)
# ----------------------------------------------------------------------
def _marks(values):
    """Slider tick labels with explicit light colour (inline, so it can't be
    overridden by Dash's own stylesheet load order)."""
    return {v: {"label": str(v), "style": {"color": "#b8c2cf", "fontSize": "10px"}}
            for v in values}


# Default wall stack the GUI opens on (innermost first; thickness in mm).
DEFAULT_LAYERS = [{"m": "aluminium", "t": 6.0}, {"m": "regolith", "t": 300.0}]

# The layer rows are a *fixed pool* baked into the initial layout (so the
# browser always sends their values); the `active-rows` store lists which pool
# rows are in use, innermost-first. No callback ever writes to a row's value —
# add/remove only edit this index list — so typing in a field is never fought
# by a "controlled value" re-render. Hidden (inactive) rows are ignored.
MAX_LAYERS = 8


# Inner-radius slider range (m); a loaded design is clamped to it.
INNER_R_MIN_M, INNER_R_MAX_M = 1.5, 8.0


def _layers_from_components(mats, ids, thks, active=None):
    """Collect the live layer-row widgets into the wall stack (innermost first)
    as a list of {m, t(mm)} dicts. Pattern-matching ALL returns each property
    in its own list; we key them by the row index in the component id, then
    read out in `active` order (the only rows that are part of the design).
    `active=None` falls back to every present row, index-ordered."""
    by_idx = {_id["index"]: (m, t) for _id, m, t in zip(ids, mats, thks)}
    order = active if active is not None else sorted(by_idx)
    return [{"m": (by_idx[i][0] or "aluminium"), "t": _num(by_idx[i][1])}
            for i in order if i in by_idx]


def _num(x):
    """Parse a thickness field (text input) to mm; blank -> 0.0 (layer unused),
    unreadable text -> nan so _layer_problem can say so instead of dropping it."""
    t = "" if x is None else str(x).strip()
    if not t:
        return 0.0
    try:
        return float(t)
    except ValueError:
        return float("nan")


MAX_LAYER_MM = 5000.0


def _layer_problem(layers, shape=None):
    """Why this wall stack cannot be scored, as a user message, or None. The EVA suit
    is a fixed preset, so its hidden layer fields are not checked."""
    if shape == "eva":
        return None
    for i, L in enumerate(layers or [], 1):
        t = L.get("t") or 0.0
        if not math.isfinite(t):
            return f"⚠ Layer {i}: the thickness is not a number (enter it in mm)"
        if t < 0:
            return f"⚠ Layer {i}: the thickness cannot be negative"
        if t > MAX_LAYER_MM:
            return f"⚠ Layer {i}: the thickness must be {MAX_LAYER_MM:,.0f} mm or less"
    if not any((L.get("t") or 0.0) > 0 for L in layers or []):
        return "⚠ Enter a wall thickness (mm) for at least one layer"
    return None


def spec_from_inputs(name, shape, inner_r_m, layers, length_m=None,
                     burial_depth_m=None, regolith_site="mare") -> HabitatSpec:
    # EVA is a fixed one-click preset: a human-sized cylinder in the two-layer
    # suit. Ignore the geometry/layer inputs entirely (the GUI hides them) and
    # return the canned spec so every call site -- preview, cascade, run -- agrees.
    if shape == "eva":
        return eva_suit_spec(name)
    walls = [WallLayer(L.get("m") or "aluminium", float(L.get("t") or 0) / 10.0)
             for L in (layers or []) if float(L.get("t") or 0) > 0]
    if not walls:                                   # never build a wall-less habitat
        walls = [WallLayer("aluminium", 0.6)]
    shape = shape or "dome"
    # Axial length applies to the elongated shapes (cylinder/quonset) and to the
    # buried cylinder; a dome is a hemisphere with no independent length, so it keeps
    # height_cm=None and the spec falls back to its radius-driven default.
    height_cm = (float(length_m) * 100.0
                 if (length_m and shape in ("cylinder", "quonset", "buried"))
                 else None)
    # Burial depth (regolith overburden above the ceiling) applies only to the
    # buried shape; other shapes keep the dataclass default.
    kw = {}
    if shape == "buried" and burial_depth_m is not None:
        kw["burial_depth_cm"] = float(burial_depth_m) * 100.0
    return HabitatSpec(
        name=(name or "habitat").strip().replace(" ", "_") or "habitat",
        shape=shape,
        inner_radius_cm=float(inner_r_m) * 100.0,
        walls=walls,
        height_cm=height_cm,
        regolith_site=regolith_site or "mare",
        **kw,
    )


LAYER_BOX_STYLE = {"background": "#0b0f15", "border": f"1px solid {BORDER}",
                   "borderRadius": "8px", "padding": "10px 12px",
                   "marginBottom": "10px"}


def _layer_state(i, active):
    """The display state of pool row `i` given the ordered `active` index list:
    box style (hidden when i is not active), header label (numbered/located by
    its *position* in the stack, not its pool index), and the remove button's
    disabled flag and style. Shared by the initial render (`_layer_row`) and the
    callback that maintains it (`_render_layers`) so first paint and updates
    agree."""
    n = len(active)
    is_active = i in active
    box = LAYER_BOX_STYLE if is_active else {"display": "none"}
    if not is_active:
        pos, where = i, ""
    else:
        pos = active.index(i)
        if n == 1:
            where = "wall"
        elif pos == 0:
            where = "innermost"
        elif pos == n - 1:
            where = "outermost"
        else:
            where = f"layer {pos + 1}"
    rm_disabled = (n == 1)
    rm_style = {"background": "transparent",
                "color": MUTED if rm_disabled else ACCENT,
                "border": "none", "cursor": "pointer", "fontSize": "13px",
                "padding": "0 4px"}
    return box, f"Layer {pos + 1} · {where}", rm_disabled, rm_style


def _layer_row(i, material, thickness_mm, active_init):
    """One editable wall layer (material + thickness mm + remove button) in the
    fixed pool. index `i` is the row's fixed slot in the pool. The box, label
    and remove button carry stable ids so `_render_layers` can show/hide the row
    and relabel it as the active set changes; `active_init` sets the correct
    first-paint state so unused rows start hidden (no flash). The dropdown/input
    values are never outputs of any callback, so editing is never fought."""
    box, label, rm_disabled, rm_style = _layer_state(i, active_init)
    head = html.Div(style={"display": "flex", "justifyContent": "space-between",
                           "alignItems": "center", "marginBottom": "6px"}, children=[
        html.Span(label, id={"type": "layer-label", "index": i},
                  style={"color": INK, "fontSize": "12px", "fontWeight": 700}),
        html.Button("✕", id={"type": "layer-remove", "index": i},
                    disabled=rm_disabled, n_clicks=0, style=rm_style),
    ])
    return html.Div(id={"type": "layer-box", "index": i}, style=box, children=[
        head,
        dcc.Dropdown(id={"type": "layer-mat", "index": i}, value=material,
                     options=MATERIAL_OPTIONS, clearable=False,
                     style={"marginBottom": "8px"}),
        html.Div("Thickness (mm)", style=FIELD_LABEL),
        # type="text" (not "number"): the number widget doesn't reliably sync
        # typed digits to Dash -- only its spinners/clears fire -- so typed
        # thicknesses were lost. Text fires onChange every keystroke; _num()
        # parses it. inputMode shows a numeric keypad on touch devices.
        dcc.Input(id={"type": "layer-thk", "index": i}, type="text",
                  inputMode="decimal", value=f"{thickness_mm:g}",
                  debounce=False, style=INPUT),
    ])


# ----------------------------------------------------------------------
# 3-D wireframe habitat model
# ----------------------------------------------------------------------
def _hemisphere_lines(r, n_meridians=12, n_parallels=5, n_seg=26):
    """Lat/long wireframe of an upper hemisphere of radius r (one trace, None-gapped)."""
    xs, ys, zs = [], [], []
    for m in range(n_meridians):                       # meridians
        phi = 2 * math.pi * m / n_meridians
        for s in range(n_seg + 1):
            th = (math.pi / 2) * s / n_seg
            xs.append(r * math.sin(th) * math.cos(phi))
            ys.append(r * math.sin(th) * math.sin(phi))
            zs.append(r * math.cos(th))
        xs.append(None); ys.append(None); zs.append(None)
    for p in range(1, n_parallels + 1):                # parallels
        th = (math.pi / 2) * p / (n_parallels + 1)
        for s in range(n_seg + 1):
            phi = 2 * math.pi * s / n_seg
            xs.append(r * math.sin(th) * math.cos(phi))
            ys.append(r * math.sin(th) * math.sin(phi))
            zs.append(r * math.cos(th))
        xs.append(None); ys.append(None); zs.append(None)
    return xs, ys, zs


def _cylinder_lines(r, H, n_meridians=12, n_seg=48):
    """Wireframe of a vertical open cylinder (base z=0, top z=H)."""
    xs, ys, zs = [], [], []
    for z in (0.0, H):                                  # base + top rings
        for s in range(n_seg + 1):
            phi = 2 * math.pi * s / n_seg
            xs.append(r * math.cos(phi)); ys.append(r * math.sin(phi)); zs.append(z)
        xs.append(None); ys.append(None); zs.append(None)
    for m in range(n_meridians):                        # vertical ribs
        phi = 2 * math.pi * m / n_meridians
        xs += [r * math.cos(phi), r * math.cos(phi), None]
        ys += [r * math.sin(phi), r * math.sin(phi), None]
        zs += [0.0, H, None]
    return xs, ys, zs


def _arch_lines(r, HL, n_long=9, n_seg=40):
    """Wireframe of a quonset half-cylinder: axis along Y in [-HL, HL], arch z>=0."""
    xs, ys, zs = [], [], []
    for y in (-HL, HL):                                 # end semicircle arches
        for s in range(n_seg + 1):
            t = math.pi * s / n_seg
            xs.append(r * math.cos(t)); ys.append(y); zs.append(r * math.sin(t))
        xs.append(None); ys.append(None); zs.append(None)
    for k in range(n_long):                             # longitudinal ribs (incl. ground edges)
        t = math.pi * k / (n_long - 1)
        xs += [r * math.cos(t), r * math.cos(t), None]
        ys += [-HL, HL, None]
        zs += [r * math.sin(t), r * math.sin(t), None]
    return xs, ys, zs


def _mirror_z(xs, ys, zs, z0=0.0):
    """Reflect a None-gapped wireframe through the plane z=z0."""
    return xs, ys, [None if z is None else 2 * z0 - z for z in zs]


def _cat(a, b):
    return tuple(list(p) + [None] + list(q) for p, q in zip(a, b))


def wireframe_3d(spec: HabitatSpec, orbit: bool = False) -> go.Figure:
    ri, ro = spec.inner_radius_cm / 100.0, spec.outer_radius_cm / 100.0
    fig = go.Figure()
    gx = gy = gz = None
    if orbit and spec.shape == "cylinder":
        # closed module: barrel z in [0, H], roof above and a mirrored floor below
        H = spec.effective_height_cm / 100.0
        T = spec.total_wall_cm / 100.0
        xi, yi, zi = _cylinder_lines(ri, H)
        xo, yo, zo = _cylinder_lines(ro, H + 2 * T)
        zo = [None if z is None else z - T for z in zo]
    elif orbit:                                         # dome -> closed sphere
        xi, yi, zi = _cat(_hemisphere_lines(ri), _mirror_z(*_hemisphere_lines(ri)))
        xo, yo, zo = _cat(_hemisphere_lines(ro), _mirror_z(*_hemisphere_lines(ro)))
    elif spec.shape == "cylinder":
        H = spec.effective_height_cm / 100.0
        xi, yi, zi = _cylinder_lines(ri, H)
        xo, yo, zo = _cylinder_lines(ro, H + spec.total_wall_cm / 100.0)
        gx = [ro * math.cos(2 * math.pi * s / 72) for s in range(73)]
        gy = [ro * math.sin(2 * math.pi * s / 72) for s in range(73)]
        gz = [0] * 73
    elif spec.shape == "buried":
        # crew cylinder (void) with the engineered ceiling + regolith overburden
        # column drawn directly above it -- the overhead shield the depth controls.
        H = spec.effective_height_cm / 100.0
        lid = (spec.total_wall_cm + spec.burial_depth_cm) / 100.0
        xi, yi, zi = _cylinder_lines(ri, H)
        xo, yo, zo = _cylinder_lines(ri, lid)
        zo = [None if z is None else z + H for z in zo]   # raise the lid onto the roof
        gx = [ri * math.cos(2 * math.pi * s / 72) for s in range(73)]
        gy = [ri * math.sin(2 * math.pi * s / 72) for s in range(73)]
        gz = [0] * 73
    elif spec.shape == "quonset":
        HL = spec.effective_height_cm / 200.0           # half-length, m
        xi, yi, zi = _arch_lines(ri, HL)
        xo, yo, zo = _arch_lines(ro, HL)
        gx = [-ro, ro, ro, -ro, -ro]                    # ground footprint rectangle
        gy = [-HL, -HL, HL, HL, -HL]
        gz = [0, 0, 0, 0, 0]
    else:                                               # dome
        xi, yi, zi = _hemisphere_lines(ri)
        xo, yo, zo = _hemisphere_lines(ro)
        gx = [ro * math.cos(2 * math.pi * s / 72) for s in range(73)]
        gy = [ro * math.sin(2 * math.pi * s / 72) for s in range(73)]
        gz = [0] * 73
    outer_name = ("Regolith cover (ceiling + overburden)"
                  if spec.shape == "buried" else "Outer surface")
    fig.add_trace(go.Scatter3d(x=xi, y=yi, z=zi, mode="lines",
                  line=dict(color="#9aa7b3", width=2), name="Inner surface"))
    fig.add_trace(go.Scatter3d(x=xo, y=yo, z=zo, mode="lines",
                  line=dict(color=METRIC, width=2), name=outer_name))
    if gx is not None:
        fig.add_trace(go.Scatter3d(x=gx, y=gy, z=gz, mode="lines",
                      line=dict(color=GROUND, width=1), name="Ground level"))
    ax = dict(backgroundcolor=BG, gridcolor="#1d242d", zerolinecolor="#2a323d",
              color=MUTED, showspikes=False)
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=BG, height=470,
        margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(orientation="h", x=0, y=1.04, font=dict(size=11),
                    bgcolor="rgba(0,0,0,0)"),
        scene=dict(aspectmode="data",
                   xaxis=dict(title="X (m)", **ax),
                   yaxis=dict(title="Y (m)", **ax),
                   zaxis=dict(title="Z (m)", **ax),
                   camera=dict(eye=dict(x=1.5, y=1.5, z=0.9))))
    return fig


# ----------------------------------------------------------------------
# 2-D dose cross-section (vertical slice through the dome)
# ----------------------------------------------------------------------
def _semi_annulus(ri, ro, colour, name):
    th = [i * math.pi / 60 for i in range(61)]
    xo = [ro * math.cos(t) for t in th]
    yo = [ro * math.sin(t) for t in th]
    xi = [ri * math.cos(t) for t in reversed(th)]
    yi = [ri * math.sin(t) for t in reversed(th)]
    return go.Scatter(x=xo + xi, y=yo + yi, fill="toself", mode="lines",
                      line=dict(color=BG, width=0.5), fillcolor=colour,
                      name=name, hoverinfo="name")


def _semi_disc(r, colour):
    """Filled HALF-disc sitting on the floor (y=0). A dome's cavity is a
    hemisphere -- drawing it as a full circle put half the interior underground
    and made the crew phantom look like it was floating."""
    th = [i * math.pi / 60 for i in range(61)]
    return go.Scatter(x=[r * math.cos(t) for t in th],
                      y=[r * math.sin(t) for t in th],
                      fill="toself", mode="lines",
                      line=dict(color=colour, width=0.5), fillcolor=colour,
                      hoverinfo="skip", showlegend=False)


def _rect_trace(x0, x1, y0, y1, colour, name, legend=True):
    return go.Scatter(x=[x0, x1, x1, x0, x0], y=[y0, y0, y1, y1, y0],
                      fill="toself", mode="lines",
                      line=dict(color=BG, width=0.5), fillcolor=colour,
                      name=name, hoverinfo="name", showlegend=legend)


def _cross_arch(spec: HabitatSpec, dose=None) -> go.Figure:
    """Radial slice: a half-arch (dome and quonset share this cross-section)."""
    fig = go.Figure()
    outer = spec.outer_radius_cm
    span = outer * 1.25
    fig.add_shape(type="rect", x0=-span, x1=span, y0=-span * 0.35, y1=0,
                  fillcolor=MATERIALS["regolith"]["colour"], line_width=0, layer="below")
    fig.add_trace(_semi_disc(spec.inner_radius_cm, "#0b1d2e"))
    for i, ((ri, ro), w) in enumerate(zip(spec.layer_radii_cm(), spec.walls)):
        fig.add_trace(_semi_annulus(ri, ro, MATERIALS[w.material]["colour"],
                                    f"L{i}: {w.material} {w.thickness_cm:g} cm"))
    cz, pr = spec.crew_height_cm, spec.phantom_radius_cm   # matches geometry.py
    _add_scorers(fig, spec, dose, cz, pr, lining_r=spec.inner_radius_cm,
                 label_x=spec.inner_radius_cm * 0.62)
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG,
        margin=dict(l=10, r=10, t=10, b=10), height=470,
        showlegend=True, legend=dict(font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(visible=False, range=[-span, span], scaleanchor="y"),
        yaxis=dict(visible=False, range=[-span * 0.35, span]))
    return fig


def _overlay_num(v):
    """Whole numbers for habitat mSv/yr; 3 significant figures for small rates
    (the EVA suit's mSv/h would otherwise print as 0)."""
    return f"{v:,.0f}" if abs(v) >= 10 else f"{v:.3g}"


def _add_scorers(fig, spec, dose, cz, pr, lining_r, label_x, lining_y=None):
    """Draw the two things the simulation ACTUALLY scores -- the inner-wall lining
    and the central crew phantom -- and label them with real dose when a finished
    run matches this geometry.

    There is no spatially-resolved dose field to paint: TOPAS scores exactly these
    two locations (skin_doseeq_sv, phantom_doseeq_sv), so the figure shows where
    dose is measured and what was measured, rather than a fabricated gradient.
    """
    unit = (dose or {}).get("unit", "")
    skin_v = (dose or {}).get("skin")
    phan_v = (dose or {}).get("phantom")

    # --- crew phantom: label OUTSIDE the circle on a leader line so it stays
    # readable no matter how small the phantom is drawn ----------------------
    fig.add_shape(type="circle", x0=-pr, x1=pr, y0=cz - pr, y1=cz + pr,
                  fillcolor="#6fb3ff", line=dict(color="#cfe8ff", width=1))
    ptxt = "crew phantom"
    if phan_v is not None:
        ptxt += f"<br><b>{_overlay_num(phan_v)}</b> {unit}"
    fig.add_annotation(x=pr * 0.7, y=cz + pr * 0.7, text=ptxt,
                       showarrow=True, arrowhead=0, arrowsize=1, arrowwidth=1,
                       arrowcolor="#cfe8ff", ax=48, ay=-34,
                       xanchor="left", align="left",
                       font=dict(color="#cfe8ff", size=10),
                       bgcolor="rgba(11,29,46,0.85)", borderpad=3)

    # --- inner-wall lining: the headline scorer, a thin ring on the whole
    # inner surface ---------------------------------------------------------
    # The leader's tip sits ON the inner wall surface (curved walls: the ring at
    # ~50 deg; flat walls: the right-hand side wall) and the label hangs inward,
    # over the empty interior, so it never covers the wall layers or regolith.
    if lining_y is None:
        tip_x, tip_y = label_x, lining_r * 0.78
    else:
        tip_x, tip_y = lining_r, lining_y
    stxt = "inner-wall lining (skin)"
    if skin_v is not None:
        stxt += f"<br><b>{_overlay_num(skin_v)}</b> {unit}"
    fig.add_annotation(x=tip_x, y=tip_y,
                       text=stxt, showarrow=True, arrowhead=0, arrowwidth=1,
                       arrowcolor="#ffd479", ax=-36, ay=28,
                       xanchor="right", align="right",
                       font=dict(color="#ffd479", size=10),
                       bgcolor="rgba(11,29,46,0.85)", borderpad=3)

    if dose is None:
        fig.add_annotation(
            x=0, y=-0.06, xref="paper", yref="paper", showarrow=False,
            text="No dose overlaid — press Evaluate to score this design",
            font=dict(color=MUTED, size=10), xanchor="left")
    else:
        fig.add_annotation(
            x=0, y=-0.06, xref="paper", yref="paper", showarrow=False,
            text=f"Dose at the two scored locations · {dose.get('scenario','')}",
            font=dict(color=MUTED, size=10), xanchor="left")


def _cross_cylinder(spec: HabitatSpec, dose=None) -> go.Figure:
    """Axial slice through a vertical cylinder: rectangular interior, side walls,
    and a flat layered roof."""
    fig = go.Figure()
    inner, outer = spec.inner_radius_cm, spec.outer_radius_cm
    H = spec.effective_height_cm
    span = outer * 1.25
    top = (H + spec.total_wall_cm) * 1.12
    fig.add_shape(type="rect", x0=-span, x1=span, y0=-span * 0.35, y1=0,
                  fillcolor=MATERIALS["regolith"]["colour"], line_width=0, layer="below")
    fig.add_trace(_rect_trace(-inner, inner, 0, H, "#0b1d2e", "interior", legend=False))
    for i, ((ri, ro), w) in enumerate(zip(spec.layer_radii_cm(), spec.walls)):
        c = MATERIALS[w.material]["colour"]
        lab = f"L{i}: {w.material} {w.thickness_cm:g} cm"
        fig.add_trace(_rect_trace(ri, ro, 0, H, c, lab))                 # right wall (legend)
        fig.add_trace(_rect_trace(-ro, -ri, 0, H, c, lab, legend=False))  # left wall
        below = ri - inner
        fig.add_trace(_rect_trace(-outer, outer, H + below, H + below + w.thickness_cm,
                                  c, lab, legend=False))                  # roof cap
    cz, pr = spec.crew_height_cm, spec.phantom_radius_cm   # matches geometry.py
    _add_scorers(fig, spec, dose, cz, pr, lining_r=inner,
                 label_x=inner * 0.55, lining_y=H * 0.65)
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG,
        margin=dict(l=10, r=10, t=10, b=10), height=470,
        showlegend=True, legend=dict(font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(visible=False, range=[-span, span], scaleanchor="y"),
        yaxis=dict(visible=False, range=[-span * 0.35, top]))
    return fig


def _cross_buried(spec: HabitatSpec, dose=None) -> go.Figure:
    """Axial slice through a buried cylinder: the whole field is native regolith
    (sides, floor AND the overburden above), with the crew void and the engineered
    ceiling stack carved into it. The regolith depth above the ceiling -- the
    dominant, user-set shield -- is drawn to scale down to the lunar surface line."""
    fig = go.Figure()
    inner = spec.inner_radius_cm
    H = spec.effective_height_cm
    ceiling = spec.total_wall_cm
    surface = H + ceiling + spec.burial_depth_cm          # top of the overburden
    span = inner * 1.6
    top = surface * 1.08
    # entire slice is regolith (native sides/floor + heaped overburden)
    fig.add_shape(type="rect", x0=-span, x1=span, y0=-span * 0.35, y1=top,
                  fillcolor=MATERIALS["regolith"]["colour"], line_width=0, layer="below")
    # crew void
    fig.add_trace(_rect_trace(-inner, inner, 0, H, "#0b1d2e", "interior", legend=False))
    # engineered ceiling: flat layers stacked directly above the void (r<=inner)
    for i, ((ri, ro), w) in enumerate(zip(spec.layer_radii_cm(), spec.walls)):
        c = MATERIALS[w.material]["colour"]
        lab = f"L{i}: {w.material} {w.thickness_cm:g} cm"
        below = ri - inner
        fig.add_trace(_rect_trace(-inner, inner, H + below, H + below + w.thickness_cm,
                                  c, lab))
    # lunar surface line at the top of the overburden -- makes the burial depth read
    fig.add_shape(type="line", x0=-span, x1=span, y0=surface, y1=surface,
                  line=dict(color=GROUND, width=1, dash="dot"))
    fig.add_annotation(x=-span * 0.96, y=surface, text="lunar surface",
                       showarrow=False, xanchor="left", yanchor="bottom",
                       font=dict(color=MUTED, size=10))
    if spec.burial_depth_cm > 0.0:
        fig.add_annotation(x=0, y=(H + ceiling + surface) / 2.0,
                           text=f"regolith overburden<br>{spec.burial_depth_cm:g} cm",
                           showarrow=False, font=dict(color="#f0e2cf", size=10))
    else:
        fig.add_annotation(x=0, y=surface, text="ceiling flush with surface",
                           showarrow=False, yanchor="bottom",
                           font=dict(color="#f0e2cf", size=10))
    cz, pr = spec.crew_height_cm, spec.phantom_radius_cm   # matches geometry.py
    _add_scorers(fig, spec, dose, cz, pr, lining_r=inner,
                 label_x=inner * 0.55, lining_y=H * 0.65)
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG,
        margin=dict(l=10, r=10, t=10, b=10), height=470,
        showlegend=True, legend=dict(font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(visible=False, range=[-span, span], scaleanchor="y"),
        yaxis=dict(visible=False, range=[-span * 0.35, top]))
    return fig


def _spec_sig(spec: HabitatSpec, phi=None, orbit_block=None, horizon_deg=0.0) -> str:
    """Identity of a design AND the conditions it was scored under (length, soil,
    solar phase, location, horizon). A dose overlay is only drawn when its signature
    still matches the screen, so no edit can leave last run's numbers sitting on a
    case they were not scored for. The horizon is ignored in orbit and the soil is
    unused there."""
    where = ("surface" if orbit_block is None else f"orbit:{float(orbit_block):.4f}")
    ground = ("" if orbit_block is not None
              else f"{spec.regolith_site}|{float(horizon_deg or 0.0):g}")
    return (f"{spec.shape}|{spec.inner_radius_cm:.3f}|{spec.effective_height_cm:.3f}|"
            f"{spec.burial_depth_cm:.3f}|{where}|{ground}|"
            f"{'' if phi is None else format(float(phi), 'g')}|"
            + ";".join(f"{w.material}:{w.thickness_cm:.4f}" for w in spec.walls))


def _job_sig(job) -> str:
    """_spec_sig of the design and conditions a job was actually run with."""
    kw = _job_orbit_kw(job)
    return _spec_sig(job.spec, getattr(job.tier, "phi_mv", None),
                     kw["moon_block"] if kw else None, _job_horizon(job))


def _annulus(ri, ro, colour, name):
    th = [i * math.pi / 60 for i in range(121)]
    xo = [ro * math.cos(t) for t in th]
    yo = [ro * math.sin(t) for t in th]
    xi = [ri * math.cos(t) for t in reversed(th)]
    yi = [ri * math.sin(t) for t in reversed(th)]
    return go.Scatter(x=xo + xi, y=yo + yi, fill="toself", mode="lines",
                      line=dict(color=BG, width=0.5), fillcolor=colour,
                      name=name, hoverinfo="name")


def _orbit_layout(fig, span, y0, y1):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG,
        margin=dict(l=10, r=10, t=10, b=10), height=470,
        showlegend=True, legend=dict(font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(visible=False, range=[-span, span], scaleanchor="y"),
        yaxis=dict(visible=False, range=[y0, y1]))
    return fig


def _cross_sphere_orbit(spec: HabitatSpec, dose=None) -> go.Figure:
    """Slice through a closed spherical module in free space (no ground)."""
    fig = go.Figure()
    outer = spec.outer_radius_cm
    span = outer * 1.25
    fig.add_shape(type="circle", x0=-spec.inner_radius_cm, x1=spec.inner_radius_cm,
                  y0=-spec.inner_radius_cm, y1=spec.inner_radius_cm,
                  fillcolor="#0b1d2e", line_width=0, layer="below")
    for i, ((ri, ro), w) in enumerate(zip(spec.layer_radii_cm(), spec.walls)):
        fig.add_trace(_annulus(ri, ro, MATERIALS[w.material]["colour"],
                               f"L{i}: {w.material} {w.thickness_cm:g} cm"))
    cz, pr = spec.crew_height_cm, spec.phantom_radius_cm   # matches geometry.py
    _add_scorers(fig, spec, dose, cz, pr, lining_r=spec.inner_radius_cm,
                 label_x=spec.inner_radius_cm * 0.62)
    return _orbit_layout(fig, span, -span, span)


def _cross_cylinder_orbit(spec: HabitatSpec, dose=None) -> go.Figure:
    """Axial slice through a closed cylindrical module: barrel, roof and a floor
    mirroring the roof (geometry._cylinder(orbit=True)); no ground."""
    fig = go.Figure()
    inner, outer = spec.inner_radius_cm, spec.outer_radius_cm
    H, T = spec.effective_height_cm, spec.total_wall_cm
    span = outer * 1.25
    fig.add_trace(_rect_trace(-inner, inner, 0, H, "#0b1d2e", "interior", legend=False))
    for i, ((ri, ro), w) in enumerate(zip(spec.layer_radii_cm(), spec.walls)):
        c = MATERIALS[w.material]["colour"]
        lab = f"L{i}: {w.material} {w.thickness_cm:g} cm"
        fig.add_trace(_rect_trace(ri, ro, 0, H, c, lab))
        fig.add_trace(_rect_trace(-ro, -ri, 0, H, c, lab, legend=False))
        below = ri - inner
        fig.add_trace(_rect_trace(-outer, outer, H + below, H + below + w.thickness_cm,
                                  c, lab, legend=False))                  # roof cap
        fig.add_trace(_rect_trace(-outer, outer, -below - w.thickness_cm, -below,
                                  c, lab, legend=False))                  # floor cap
    cz, pr = spec.crew_height_cm, spec.phantom_radius_cm
    _add_scorers(fig, spec, dose, cz, pr, lining_r=inner,
                 label_x=inner * 0.55, lining_y=H * 0.65)
    pad = (H + 2 * T) * 0.08
    return _orbit_layout(fig, span, -T - pad, H + T + pad)


def cross_section(spec: HabitatSpec, dose=None, orbit: bool = False) -> go.Figure:
    if orbit and spec.shape == "cylinder":
        return _cross_cylinder_orbit(spec, dose)
    if orbit:
        return _cross_sphere_orbit(spec, dose)
    if spec.shape == "cylinder":
        return _cross_cylinder(spec, dose)
    if spec.shape == "buried":
        return _cross_buried(spec, dose)
    return _cross_arch(spec, dose)  # dome + quonset share the half-arch slice


# ----------------------------------------------------------------------
# App  + CSS (dark dropdowns, red sliders, native disclosure)
# ----------------------------------------------------------------------
app = Dash(__name__, title="Habitat Dose",
           suppress_callback_exceptions=True)
server = app.server

# Theme CSS lives in assets/lunarsim.css (Dash auto-serves the assets folder;
# a custom index_string did not load reliably under Dash 3.x).


# ----------------------------------------------------------------------
# Reusable bits
# ----------------------------------------------------------------------
def slider_field(label, value_id, slider):
    return html.Div(style={"marginBottom": "18px"}, children=[
        html.Div(style={"display": "flex", "justifyContent": "space-between",
                        "alignItems": "baseline"}, children=[
            html.Span(label, style=FIELD_LABEL),
            html.Span(id=value_id, style={"color": ACCENT, "fontSize": "13px",
                                          "fontWeight": 700})]),
        slider,
    ])


def metric_card(label, value, sub, value_color=METRIC, accent=False):
    style = dict(CARD)
    if accent:
        style["borderLeft"] = f"3px solid {ACCENT}"
    return html.Div(style=style, children=[
        html.Div(label, style={"color": MUTED, "fontSize": "12px", "marginBottom": "8px"}),
        html.Div(value, style={"color": value_color, "fontSize": "28px",
                               "fontWeight": 800, "marginBottom": "6px"}),
        html.Div(sub, style={"color": MUTED, "fontSize": "11px"}),
    ])


def _pm(rel, sep=" ± ", unknown=" (error n/a)"):
    """Format a relative MC error for display.

    None means the error is UNKNOWN (fewer than 2 batches, or a species without an
    estimate), so the label says so instead of silently printing a bare value that
    looks exact. 0.0 is printed as an error, not hidden. Errors under 10% keep one
    decimal so a 0.5% skin error is not rounded to "± 0%"."""
    if rel is None:
        return unknown
    return f"{sep}{rel:.1%}" if rel < 0.095 else f"{sep}{rel:.0%}"


def _pct(rel):
    """A relative error as a percentage, one decimal under 10% (as _pm)."""
    return f"{rel:.1%}" if rel < 0.095 else f"{rel:.0%}"


def _gcr_pm(mc, a, unknown=" (error n/a)", brief=False):
    """Headline ± for a GCR dose: MC statistics (+) the solar-modulation phi
    uncertainty in quadrature, with the two parts named. Falls back to the MC
    error alone when the assessment carries no phi term (older results).
    brief=True (score cards) gives the total only; the Dose Analysis tab and the
    report keep the breakdown."""
    phi = getattr(a, "phi_rel_err", None)
    if mc is None:
        return unknown
    if phi is None:
        return _pm(mc)
    tot = _pm(headline_rel_err(mc, phi))
    return tot if brief else f"{tot} (MC {_pct(mc)}, φ {_pct(phi)})"


def _spe_pm(a, shell=None, brief=False):
    """Headline ± for an SPE dose: kernel MC error (+) the K2021 spectrum-fit
    uncertainty in quadrature, with the parts named.

    The spectrum term is each GLE's quoted fit accuracy weighted by its dose share
    and combined linearly (dosimetry._spe_spectrum_uncert). When >= 10% of the dose
    comes from protons below the 30 MeV fit range, the ± is marked as a floor: that
    part is an extrapolation with no quoted error. shell None is the headline
    shell, "skin" the skin shell. Legacy King has no spectrum error, so it shows
    the MC error alone. brief=True (score cards) gives the total only, keeping the
    "≥" floor mark when it applies."""
    p = {"skin": "skin_", "skin_rbe": "skin_rbe_",
         "skin_max": "skin_max_"}.get(shell, "")
    u = getattr(a, f"{p}spectrum_uncert", None)
    mc = getattr(a, f"{p}rel_err", None)
    if not u:
        return _pm(mc)
    tot = headline_rel_err(mc, u) if mc is not None else u
    parts = f"spectrum {_pct(u)}" + (f", MC {_pct(mc)}" if mc is not None else "")
    below = getattr(a, f"{p}below_fit_fraction", None) or 0.0
    floor = below >= SPE_EXTRAPOLATED_FRACTION
    if brief:
        return f" ≥ ±{_pct(tot)}" if floor else f" ± {_pct(tot)}"
    if floor:
        return (f" ≥ ±{_pct(tot)} ({parts}; {below:.0%} of the dose is from protons "
                "below the 30 MeV fit range, extrapolated)")
    return f" ± {_pct(tot)} ({parts})"


def _kv(k, v):
    return html.Div(style={"display": "flex", "justifyContent": "space-between",
                           "fontSize": "13px", "padding": "5px 0",
                           "borderBottom": f"1px solid {BORDER}"}, children=[
        html.Span(k, style={"color": MUTED}), html.Span(v, style={"color": INK})])


def _band_kv(value, band):
    """Dose Analysis row: the systematic model band (separate from the ±)."""
    if value is None:
        return _kv("   Systematic band (model spread)", "n/a")
    return html.Div(_kv("   Systematic band (model spread)",
                        f"{band_text(value, band)} (×{band['lo']:.2f}–{band['hi']:.2f})"),
                    title=_band_tooltip(value, band), style={"cursor": "help"})


PLACEHOLDER_METRICS = [
    html.Div(style={**CARD, "borderLeft": f"4px solid {BORDER}",
                    "background": "#161d27", "padding": "18px"}, children=[
        html.Div("RADIATION PROTECTION SCORE", style={
            "color": MUTED, "fontSize": "11px", "letterSpacing": "0.8px",
            "fontWeight": 700, "marginBottom": "8px"}),
        html.Div("—", style={"color": METRIC, "fontSize": "42px", "fontWeight": 900,
                             "lineHeight": "1"}),
        html.Div("Evaluate a design to compute its score (mSv/yr).",
                 style={"color": MUTED, "fontSize": "11px", "marginTop": "10px"})]),
    metric_card("Absorbed dose", "—", "evaluate a design to populate"),
    metric_card("Dose equivalent", "—", "ISS baseline = 0.70 mSv/day"),
    metric_card("Crew-phantom point dose", "—", "central diagnostic"),
]


# ----------------------------------------------------------------------
# Left rail
# ----------------------------------------------------------------------
sidebar = html.Div(style={"width": "270px", "minWidth": "270px", "padding": "22px 20px",
                          "background": RAIL, "borderRight": f"1px solid {BORDER}",
                          "height": "100vh", "overflowY": "auto", "boxSizing": "border-box"},
                   children=[
    html.Div(style={"display": "flex", "alignItems": "center", "gap": "8px"}, children=[
        html.Span("☢", style={"color": ACCENT, "fontSize": "20px"}),
        html.Span("Habitat Dose", style={"color": INK, "fontSize": "18px",
                                          "fontWeight": 800})]),
    html.P("Space-radiation dose tool for conceptual habitat shielding",
           style={"color": MUTED, "fontSize": "12px", "lineHeight": "1.5",
                  "marginTop": "8px"}),
    html.Hr(style={"borderColor": BORDER, "margin": "16px 0"}),

    html.Div("Location", style={**SECTION, "marginTop": "0"}),
    dcc.RadioItems(id="orbit-select", value=ORBIT_DEFAULT,
                   options=[{"label": f" {name}: {cap}", "value": v}
                            for v, name, cap, _ in ORBIT_PRESETS],
                   style={"color": INK, "fontSize": "13px"},
                   labelStyle={"display": "flex", "alignItems": "center",
                               "marginBottom": "6px", "color": INK},
                   inputStyle={"marginRight": "8px", "accentColor": ACCENT}),
    html.Div(id="orbit-note", children=_location_note(ORBIT_DEFAULT),
             style={"color": MUTED, "fontSize": "11px", "lineHeight": "1.5",
                    "margin": "4px 0 0"}),

    html.Div(id="station-preset-field", style={"display": "none"}, children=[
        html.Div("Station module", style={**FIELD_LABEL, "marginTop": "12px"}),
        dcc.Dropdown(id="station-preset", value=STATION_PRESET_DEFAULT,
                     clearable=False,
                     options=[{"label": lab, "value": v}
                              for v, (lab, *_r) in STATION_PRESETS.items()],
                     style={"marginBottom": "6px"}),
        html.Div(id="station-preset-note",
                 children=_station_preset(STATION_PRESET_DEFAULT)[1],
                 style={"color": MUTED, "fontSize": "11px", "lineHeight": "1.5"})]),

    html.Div("Habitat Geometry", style=SECTION),
    html.Div("Habitat type", style=FIELD_LABEL),
    dcc.Dropdown(id="shape", value="dome", clearable=False,
                 options=_shape_options(ORBIT_DEFAULT),
                 style={"marginBottom": "16px"}),
    html.Div(id="regolith-field", children=[   # surface only (_location_controls)
    html.Div("Regolith type", style=FIELD_LABEL),
    dcc.Dropdown(id="regolith-site", value="mare", clearable=False,
                 options=[{"label": SITE_LABELS[s], "value": s}
                          for s in REGOLITH_SITES],
                 style={"marginBottom": "4px"}),
    html.Div(id="regolith-example", children=SITE_EXAMPLES["mare"],
             style={"color": MUTED, "fontSize": "11px", "marginBottom": "16px"})]),
    # Geometry + wall-stack editor. Hidden as a group when the EVA preset is
    # selected (its geometry and suit wall are fixed -- see _geo_controls_vis).
    html.Div(id="geo-controls", children=[
    slider_field("Inner radius (m)", "inner-r-val",
                 dcc.Slider(id="inner-r", min=INNER_R_MIN_M, max=INNER_R_MAX_M, step=0.05, value=2.5,
                            marks=_marks([2, 3, 4, 5, 6, 7, 8]), tooltip=None)),
    # Axial length — only meaningful for the two elongated shapes, so this field
    # is shown for cylinder/quonset and hidden for the dome (see _length_control).
    html.Div(id="length-field", style={"display": "none"}, children=[
        slider_field("Axial length (m)", "length-val",
                     dcc.Slider(id="length-slider", min=2.0, max=12.0, step=0.5,
                                value=6.0, marks=_marks([2, 4, 6, 8, 10, 12]),
                                tooltip=None))]),
    # Regolith overburden above the ceiling — buried shape only (see _length_control).
    html.Div(id="burial-field", style={"display": "none"}, children=[
        slider_field("Burial depth (m of regolith)", "burial-val",
                     dcc.Slider(id="burial-slider", min=0.1, max=5.0, step=0.1,
                                value=1.0, marks=_marks([0.1, 1, 2, 3, 4, 5]),
                                tooltip=None))]),

    html.Div("Wall Layers", id="layers-title", style=SECTION),
    html.Div("Innermost first.",
             id="layers-note",
             style={"color": MUTED, "fontSize": "11px", "lineHeight": "1.5",
                    "marginBottom": "12px"}),
    html.Div(id="layer-rows", children=[
        _layer_row(i,
                   DEFAULT_LAYERS[i]["m"] if i < len(DEFAULT_LAYERS) else "regolith",
                   DEFAULT_LAYERS[i]["t"] if i < len(DEFAULT_LAYERS) else 100.0,
                   list(range(len(DEFAULT_LAYERS))))
        for i in range(MAX_LAYERS)]),
    html.Button("+  Add layer", id="add-layer", n_clicks=0, style={
        "background": "transparent", "color": INK, "border": f"1px dashed {BORDER}",
        "borderRadius": "8px", "padding": "9px", "cursor": "pointer", "fontSize": "13px",
        "width": "100%", "marginTop": "2px"}),
    # Memory storage (the default): the active-layer set and the per-row widgets
    # both reset to DEFAULT_LAYERS on every page load, so each session starts from
    # a clean, deterministic design. Session persistence here (added in cfea018)
    # desynced the pool<->active-rows<->values triad after a reload -- edits stopped
    # reaching the Run callback -- and would also bleed one team's design into the
    # next in a reused tab. Design inputs are intentionally NOT persisted.
    dcc.Store(id="active-rows", data=list(range(len(DEFAULT_LAYERS)))),
    ]),  # end geo-controls

    # Shown only for the EVA preset, in place of the geometry/layer editor.
    html.Div(id="eva-fixed-note", style={"display": "none"}, children=[
        html.Div("Fixed suit geometry", style=SECTION),
        html.Div("A single crew member as a human-sized cylinder in the two-layer "
                 "pressure garment (LCVG + outer suit laminate, ~0.28 g/cm²). "
                 "Geometry and wall are fixed — nothing further to set.",
                 style={"color": MUTED, "fontSize": "11px", "lineHeight": "1.5"})]),

    html.Div("Exposure Scenario", style=SECTION),
    dcc.RadioItems(id="scenario", value="both",
                   options=[
                       {"label": " GCR + SPE", "value": "both"},
                       {"label": " GCR only", "value": "gcr"},
                       {"label": " Solar Particle Event only", "value": "spe"}],
                   style={"color": INK, "fontSize": "13px"},
                   labelStyle={"display": "flex", "alignItems": "center",
                               "marginBottom": "6px", "color": INK},
                   inputStyle={"marginRight": "8px", "accentColor": ACCENT}),
    html.Div(id="scenario-note",
             style={"color": MUTED, "fontSize": "11px", "lineHeight": "1.5",
                    "margin": "4px 0 0"}),

    html.Div("Solar Cycle Phase", style=SECTION),
    dcc.RadioItems(id="phi-select", value=PHI_DEFAULT,
                   options=[{"label": f" {name}: {cap}", "value": v}
                            for v, name, cap in PHI_PRESETS],
                   style={"color": INK, "fontSize": "13px"},
                   labelStyle={"display": "flex", "alignItems": "center",
                               "marginBottom": "6px", "color": INK},
                   inputStyle={"marginRight": "8px", "accentColor": ACCENT}),
    html.Div("GCR modulation potential φ. Does not affect the SPE event.",
             style={"color": MUTED, "fontSize": "11px", "lineHeight": "1.5",
                    "margin": "4px 0 0"}),

    html.Div(id="horizon-section", children=[   # surface only (_location_controls)
    html.Div("Site Horizon", style=SECTION),
    dcc.RadioItems(id="horizon-select", value=HORIZON_DEFAULT,
                   options=[{"label": f" {name}: {cap}", "value": v}
                            for v, name, cap in HORIZON_PRESETS],
                   style={"color": INK, "fontSize": "13px"},
                   labelStyle={"display": "flex", "alignItems": "center",
                               "marginBottom": "6px", "color": INK},
                   inputStyle={"marginRight": "8px", "accentColor": ACCENT}),
    html.Div("Terrain blocking the low sky. GCR: open sky × (1 − sin α). "
             "SPE: credited for domes only. Rim albedo not modelled.",
             style={"color": MUTED, "fontSize": "11px", "lineHeight": "1.5",
                    "margin": "4px 0 0"})]),

    html.Div("SPE Design Event", style=SECTION),
    dcc.RadioItems(id="spe-select", value=SPE_DEFAULT,
                   options=[{"label": f" {name}: {cap}", "value": v}
                            for v, name, cap in SPE_PRESETS],
                   style={"color": INK, "fontSize": "13px"},
                   labelStyle={"display": "flex", "alignItems": "center",
                               "marginBottom": "6px", "color": INK},
                   inputStyle={"marginRight": "8px", "accentColor": ACCENT}),
    html.Div("Defines the acute case. Used only when the scenario includes an SPE.",
             style={"color": MUTED, "fontSize": "11px", "lineHeight": "1.5",
                    "margin": "4px 0 0"}),
    html.Div(id="spe-sky-section", children=[   # surface only (_location_controls)
    dcc.RadioItems(id="spe-sky", value=SPE_SKY_DEFAULT,
                   options=[{"label": f" {name}: {cap}", "value": v}
                            for v, name, cap in SPE_SKY_PRESETS],
                   style={"color": INK, "fontSize": "13px", "marginTop": "8px"},
                   labelStyle={"display": "flex", "alignItems": "center",
                               "marginBottom": "6px", "color": INK},
                   inputStyle={"marginRight": "8px", "accentColor": ACCENT}),
    html.Div("Event arrival. The dose scales linearly: beamed is exactly 2× isotropic.",
             style={"color": MUTED, "fontSize": "11px", "lineHeight": "1.5",
                    "margin": "4px 0 0"})]),

    html.Div("Scoring Conditions", style=SECTION),
    html.Div(id="scoring-conditions", style={**CARD, "padding": "12px"}),

    html.Button("▶  Evaluate protection", id="run", n_clicks=0, style={
        "background": ACCENT, "color": "#fff", "border": "none", "borderRadius": "8px",
        "padding": "12px", "cursor": "pointer", "fontWeight": 700, "fontSize": "14px",
        "width": "100%", "marginTop": "22px"}),
    html.Button("Cancel run", id="cancel", style={
        "background": "transparent", "color": MUTED, "border": f"1px solid {BORDER}",
        "borderRadius": "8px", "padding": "8px", "cursor": "pointer", "fontSize": "12px",
        "width": "100%", "marginTop": "8px"}),

    html.Div("Design File", style=SECTION),
    html.Div(style={"display": "flex", "gap": "8px"}, children=[
        html.Button("⭳ Save", id="save-design", n_clicks=0, style={
            "flex": "1", "background": "transparent", "color": INK,
            "border": f"1px solid {BORDER}", "borderRadius": "8px",
            "padding": "8px", "cursor": "pointer", "fontSize": "12px"}),
        dcc.Upload(id="load-design", style={"flex": "1"}, children=html.Div(
            "⭱ Load", style={"background": "transparent", "color": INK,
                             "border": f"1px dashed {BORDER}", "borderRadius": "8px",
                             "padding": "8px", "cursor": "pointer", "fontSize": "12px",
                             "textAlign": "center"})),
    ]),
    html.Button("📄 Download results report", id="save-report", n_clicks=0, style={
        "background": "transparent", "color": INK, "border": f"1px solid {BORDER}",
        "borderRadius": "8px", "padding": "8px", "cursor": "pointer", "fontSize": "12px",
        "width": "100%", "marginTop": "8px"}),
    html.Div(id="design-file-note",
             style={"color": MUTED, "fontSize": "11px", "marginTop": "6px",
                    "minHeight": "14px"}),
    dcc.Download(id="download-design"),
    dcc.Download(id="download-report"),
])


# ----------------------------------------------------------------------
# Centre column  (header, tabs, tab panels)
# ----------------------------------------------------------------------
TAB_STYLE = {"backgroundColor": "transparent", "border": "none", "color": MUTED,
             "padding": "10px 4px", "marginRight": "22px", "fontSize": "14px"}
TAB_SELECTED = {"backgroundColor": "transparent", "border": "none",
                "borderBottom": f"2px solid {ACCENT}", "color": ACCENT,
                "padding": "10px 4px", "marginRight": "22px", "fontSize": "14px",
                "fontWeight": 700}

overview_panel = html.Div(id="panel-overview", children=[
    dcc.RadioItems(id="view-mode", value="wire", inline=True,
                   options=[{"label": " Shielding cross-section", "value": "cross"},
                            {"label": " 3-D wireframe", "value": "wire"}],
                   style={"color": INK, "fontSize": "13px"},
                   labelStyle={"marginRight": "20px", "color": INK,
                               "display": "inline-flex", "alignItems": "center"},
                   inputStyle={"marginRight": "6px", "accentColor": ACCENT}),
    html.Div(id="view-title", style={"color": INK, "fontSize": "14px",
                                     "fontWeight": 700, "margin": "16px 0 4px"}),
    dcc.Graph(id="habitat-view", config={"displayModeBar": False}),

    html.Hr(style={"borderColor": BORDER, "margin": "22px 0 16px"}),
    html.Div(style={"display": "flex", "alignItems": "center", "gap": "16px",
                    "flexWrap": "wrap"}, children=[
        html.Button("☄  Visualise particle cascade", id="run-cascade", n_clicks=0,
                    style={"background": "transparent", "color": ACCENT,
                           "border": f"1px solid {ACCENT}", "borderRadius": "8px",
                           "padding": "10px 16px", "cursor": "pointer",
                           "fontWeight": 700, "fontSize": "13px"}),
        dcc.RadioItems(id="cascade-colour", value="origin", inline=True,
                       options=[{"label": " In vs out (origin)", "value": "origin"},
                                {"label": " By particle", "value": "family"}],
                       style={"color": INK, "fontSize": "13px"},
                       labelStyle={"marginRight": "18px", "color": INK,
                                   "display": "inline-flex", "alignItems": "center"},
                       inputStyle={"marginRight": "6px", "accentColor": ACCENT}),
    ]),
    html.Div(CASCADE_NOTE_SURFACE, id="cascade-note",
             style={"color": MUTED, "fontSize": "11px", "margin": "8px 0 4px"}),
    html.Div(id="cascade-status", style={"color": MUTED, "fontSize": "12px",
                                         # minHeight (not a fixed height): reserve one
                                         # line so the layout doesn't jump, but let a
                                         # multi-line error (e.g. an overlap abort) grow
                                         # instead of overflowing under the plot below.
                                         "minHeight": "18px", "lineHeight": "1.5",
                                         "margin": "6px 0 10px",
                                         "whiteSpace": "pre-wrap"}),
    dcc.Loading(type="default", color=ACCENT, children=dcc.Graph(
        id="cascade-view", config={"displayModeBar": True},
        style={"height": "520px"}, figure=go.Figure(
            layout=dict(paper_bgcolor=BG, plot_bgcolor=BG, height=520,
                        margin=dict(l=0, r=0, t=0, b=0))))),
    dcc.Store(id="cascade-dir", data=None),
])

gcr_panel = html.Div(id="panel-gcr", style={"display": "none"}, children=[
    html.Div("GCR Environment", style={"color": INK, "fontSize": "15px",
                                       "fontWeight": 700, "marginBottom": "12px"}),
    html.Div(style=CARD, children=[
        html.P("Source: Matthiä et al. (2013) per-element GCR model, its "
               "modulation parameter W mapped from the selected solar potential φ, "
               "sampled over the upper hemisphere at the lunar surface, or the "
               "whole sky in orbit (sky bands weighted by solid angle), and transported with FTFP_BERT_HP. "
               "(The legacy force-field / Usoskin-2005 LIS path is kept only as the "
               "'none' fallback.) The proton "
               "spectrum below is the reference; the scored run transports the "
               "full weighted GCR ion composition — protons plus the heavier ions "
               "(He, C, O … up to Fe), whose per-ion dose shares appear in the "
               "Dose Analysis breakdown.", style={"color": MUTED,
                                                   "fontSize": "13px",
                                                   "lineHeight": "1.6"}),
        _kv("Solar modulation φ", "selectable 400–1100 MV; default 400 (solar min, worst case)"),
        _kv("Integral proton flux", f"{gcr_scalar_fluence_rate(400.0):.2f} /cm²/s  (at φ=400 MV)"),
        _kv("Ion composition", "H + He … Fe (weighted GCR abundances)"),
        _kv("Angular distribution", "isotropic over 2π sr (sky dome)"),
    ]),
])

dose_panel = html.Div(id="panel-dose", style={"display": "none"}, children=[
    html.Div("Dose Analysis", style={"color": INK, "fontSize": "15px",
                                     "fontWeight": 700, "marginBottom": "12px"}),
    html.Div(id="dose-analysis-body", style=CARD, children=[
        html.Div("Run a simulation to see the per-quantity breakdown.",
                 style={"color": MUTED, "fontSize": "13px"})]),
])

centre = html.Div(style={"flex": "1", "padding": "26px 30px", "overflowY": "auto",
                         "height": "100vh", "boxSizing": "border-box"}, children=[
    html.H1("Habitat Dose", style={"color": INK, "fontSize": "30px",
                                                "fontWeight": 800, "margin": 0}),
    html.Div(id="subtitle", style={"color": MUTED, "fontSize": "13px",
                                   "margin": "8px 0 4px"}),
    # EVA/spacesuit indicative-regime banner (populated by _live; empty otherwise)
    html.Div(id="eva-warning"),
    # thin progress line
    html.Div(style={"background": "#11161d", "borderRadius": "4px", "height": "3px",
                    "overflow": "hidden", "margin": "10px 0 0"}, children=[
        html.Div(id="progress-bar", style={"background": ACCENT, "height": "100%",
                                           "width": "0%", "transition": "width .3s"})]),
    html.Div(id="status-line", style={"color": MUTED, "fontSize": "11px",
                                      "height": "16px", "marginBottom": "8px"}),
    dcc.Tabs(id="tabs", value="overview", style={"borderBottom": f"1px solid {BORDER}"},
             children=[
        dcc.Tab(label="\U0001F6F0 Habitat Overview", value="overview",
                style=TAB_STYLE, selected_style=TAB_SELECTED),
        dcc.Tab(label="\U0001F4CA GCR Environment", value="gcr",
                style=TAB_STYLE, selected_style=TAB_SELECTED),
        dcc.Tab(label="\U0001F4CB Dose Analysis", value="dose",
                style=TAB_STYLE, selected_style=TAB_SELECTED),
    ]),
    html.Div(style={"marginTop": "18px"}, children=[
        overview_panel, gcr_panel, dose_panel]),
])


# ----------------------------------------------------------------------
# Right column  (Dose Metrics + Design Parameters)
# ----------------------------------------------------------------------
right = html.Div(style={"width": "320px", "minWidth": "320px", "padding": "26px 22px",
                        "background": RAIL, "borderLeft": f"1px solid {BORDER}",
                        "height": "100vh", "overflowY": "auto", "boxSizing": "border-box"},
                 children=[
    html.Div("Dose Metrics", style={"color": INK, "fontSize": "18px",
                                    "fontWeight": 800, "marginBottom": "16px"}),
    html.Div(id="dose-metrics-body", children=PLACEHOLDER_METRICS),
    html.Div("Design Parameters", style={"color": INK, "fontSize": "16px",
                                         "fontWeight": 700, "margin": "22px 0 12px"}),
    html.Div(id="design-params", style=CARD),
])

app.layout = html.Div(style={"display": "flex", "background": BG}, children=[
    sidebar, centre, right,
    # job-store/report-store use SESSION storage so a browser refresh (or an
    # accidental tab reload) mid-run does not orphan the job: the run keeps
    # executing server-side, the jid survives in the tab's sessionStorage, and the
    # `boot` Interval below re-arms the poll to reconnect to it. (Memory storage --
    # the dcc.Store default -- is wiped on every refresh, which silently lost the
    # handle to a ~50-min run.)
    dcc.Store(id="job-store", data=None, storage_type="session"),
    dcc.Store(id="report-store", data=None, storage_type="session"),
    dcc.Store(id="dose-overlay", data=None),
    dcc.Interval(id="poll", interval=1500, disabled=True),
    # Fires exactly once, shortly after (re)load, to reconnect a still-live job.
    dcc.Interval(id="boot", interval=500, n_intervals=0, max_intervals=1),
])


# ----------------------------------------------------------------------
# Callbacks: tab switching
# ----------------------------------------------------------------------
@app.callback(
    Output("panel-overview", "style"), Output("panel-gcr", "style"),
    Output("panel-dose", "style"),
    Input("tabs", "value"))
def _switch_tab(tab):
    show, hide = {"display": "block"}, {"display": "none"}
    return (show if tab == "overview" else hide,
            show if tab == "gcr" else hide,
            show if tab == "dose" else hide)


# ----------------------------------------------------------------------
# Callbacks: exposure-scenario copy (GCR chronic vs acute SPE)
# ----------------------------------------------------------------------
# The scenario radio only changes WHICH job runs and how the result is judged;
# both use the same fixed statistics preset so the two verdicts stay comparable.
@app.callback(
    Output("scoring-conditions", "children"), Output("scenario-note", "children"),
    Input("scenario", "value"), Input("phi-select", "value"),
    Input("spe-select", "value"), Input("spe-sky", "value"),
    Input("horizon-select", "value"), Input("orbit-select", "value"))
def _scenario_conditions(scenario, phi, spe_event, spe_sky=None, horizon=None,
                         orbit=None):
    gcr_field = _phi_caption(phi)
    spe = _spe_scenario(spe_event, spe_sky, horizon, orbit)
    in_orbit = _orbit_block(orbit) is not None
    hz = (_kv("Location", _orbit_caption(orbit)) if in_orbit
          else _kv("Site horizon", _horizon_caption(horizon)))
    sky = ("full sphere, Moon not credited (1.0)" if in_orbit
           else "beamed, upper bound (1.0)" if spe.sky_fraction >= 1.0
           else f"isotropic ({spe.sky_fraction:g})")
    if scenario == "spe":
        short = "Total event dose vs the 30-day limit"
        note = ("A single solar proton event. The acute test. Scored as "
                "the TOTAL event dose against the 30-day blood-forming-organ limit, "
                "not a per-year rate.")
        rows = [
            _kv("Event", spe.name),
            _kv("Fluence", f"{spe.fluence_cm2:.1e} p/cm² (free space, 10 MeV–20 GeV)"),
            _kv("Spectrum", "Koldobskiy et al. 2021 GLE fit" if spe.spectrum == "k2021"
                else "legacy King exp-in-rigidity"),
            _kv("Sky", sky),
            hz,
            _kv("🔒 Limit", f"{DOSE_LIMITS_MSV['nasa_30day']:.0f} mGy-Eq (30-day BFO)"),
        ]
    elif scenario == "both":
        short = "Two separate gates, never summed"
        note = ("One run, both hazards: the chronic GCR field AND a solar "
                "event, judged as two SEPARATE pass/fail gates (annual/career limit vs "
                "the 30-day limit). The two doses are never summed. They reward "
                "different shielding, so a design must clear both. The default "
                "pairing (solar-minimum GCR + hardest event) is a conservative "
                "worst + worst envelope, not one solar epoch.")
        rows = [
            _kv("GCR field", gcr_field),
            _kv("SPE event", f"{spe.name} · sky {sky}"),
            hz,
            _kv("🔒 Gates", "career limit  +  30-day BFO limit"),
            _kv("🔒 Statistics", "converged Monte Carlo; thin walls use the "
                "precomputed kernel"),
        ]
    else:
        short = "Mission dose vs the annual / career limits"
        note = (f"The chronic galactic-cosmic-ray field ({gcr_field}), integrated "
                "over the whole mission and judged against the annual / career limits.")
        rows = [
            _kv("GCR field", gcr_field),
            hz,
            _kv("🔒 Mission", f"{SCORING_MISSION_DAYS} days"),
            _kv("🔒 Statistics", "converged Monte Carlo; thin walls use the "
                "precomputed kernel"),
        ]
    return rows, _hover_note(short, note)


def _hover_note(short, full):
    """One short line; the full explanation is the hover tooltip."""
    return html.Span(short + " ⓘ", title=full, style={
        "cursor": "help", "textDecoration": "underline dotted"})


# ----------------------------------------------------------------------
# Callbacks: wall-layer stack (add / remove / render)
# ----------------------------------------------------------------------
# The layer rows are a fixed pool baked into the layout, so their values are
# always sent to the back end. `active-rows` lists which pool slots are in the
# stack, innermost-first. Add appends the lowest free slot; remove drops the
# clicked slot from the list. Neither touches any row's value, so typing in a
# field is never overwritten by a "controlled value" re-render or steals focus.
@app.callback(
    Output("active-rows", "data"),
    Input("add-layer", "n_clicks"),
    Input({"type": "layer-remove", "index": ALL}, "n_clicks"),
    State("active-rows", "data"),
    prevent_initial_call=True)
def _manage_layers(add_n, remove_n, active):
    active = list(active or [0])
    trig = ctx.triggered_id

    if trig == "add-layer" and add_n:
        free = next((i for i in range(MAX_LAYERS) if i not in active), None)
        if free is None:
            return no_update                       # pool full
        return active + [free]

    if (isinstance(trig, dict) and trig.get("type") == "layer-remove"
            and any(remove_n) and len(active) > 1):
        return [i for i in active if i != trig["index"]]

    return no_update                               # mount/no-op


@app.callback(
    Output({"type": "layer-box", "index": ALL}, "style"),
    Output({"type": "layer-label", "index": ALL}, "children"),
    Output({"type": "layer-remove", "index": ALL}, "disabled"),
    Output({"type": "layer-remove", "index": ALL}, "style"),
    Input("active-rows", "data"))
def _render_layers(active):
    active = list(active or [0])
    boxes, labels, disabled, rm_styles = [], [], [], []
    for i in range(MAX_LAYERS):
        box, label, rm_disabled, rm_style = _layer_state(i, active)
        boxes.append(box)
        labels.append(label)
        disabled.append(rm_disabled)
        rm_styles.append(rm_style)
    return boxes, labels, disabled, rm_styles


# ----------------------------------------------------------------------
# Callbacks: live geometry / labels / subtitle / design parameters
# ----------------------------------------------------------------------
@app.callback(
    Output("length-field", "style"),
    Output("length-val", "children"),
    Output("burial-field", "style"),
    Output("burial-val", "children"),
    Output("layers-title", "children"),
    Output("layers-note", "children"),
    Input("shape", "value"), Input("length-slider", "value"),
    Input("burial-slider", "value"))
def _length_control(shape, length, burial):
    """Show the axial-length slider for the elongated shapes and the buried
    cylinder (all have an independent length); hide it for the dome. The burial-
    depth slider appears only for the buried shape, where the layer editor defines
    the CEILING stack (sides/floor are native regolith) -- relabel it to say so."""
    length_style = ({} if shape in ("cylinder", "quonset", "buried")
                    else {"display": "none"})
    burial_style = {} if shape == "buried" else {"display": "none"}
    if shape == "buried":
        title = "Ceiling Layers"
        note = ("Innermost first — this stack is the engineered CEILING only "
                "(sides and floor are native regolith). Regolith overburden above "
                "it is set by the burial-depth slider.")
    else:
        title = "Wall Layers"
        note = "Innermost first."
    return (length_style, f"{float(length or 6.0):.1f}",
            burial_style, f"{float(burial or 1.0):.1f}", title, note)


@app.callback(
    Output("geo-controls", "style"),
    Output("eva-fixed-note", "style"),
    Input("shape", "value"))
def _geo_controls_vis(shape):
    """The EVA preset is a fixed human-sized cylinder in a fixed suit wall, so it
    takes no geometry or layer input. Hide the whole radius+layers editor and show
    a short note in its place; every other shape keeps the editor."""
    if shape == "eva":
        return {"display": "none"}, {"display": "block"}
    return {"display": "block"}, {"display": "none"}


@app.callback(Output("cascade-note", "children"), Input("orbit-select", "value"),
              Input("shape", "value"))
def _cascade_note(orbit, shape=None):
    if shape == "eva":
        return CASCADE_NOTE_SUIT
    return CASCADE_NOTE_SURFACE if _orbit_block(orbit) is None else CASCADE_NOTE_ORBIT


@app.callback(
    Output("shape", "options"),
    Output("shape", "value", allow_duplicate=True),
    Output("orbit-note", "children"),
    Output("regolith-field", "style"),
    Output("horizon-section", "style"),
    Output("spe-sky-section", "style"),
    Output("station-preset-field", "style"),
    Output("station-preset", "value"),
    Input("orbit-select", "value"),
    State("shape", "value"),
    prevent_initial_call=True)
def _location_controls(orbit, shape):
    """Location drives what the rest of the sidebar offers. In orbit only the
    closed modules (cylinder default, sphere) are offered, and the surface-only
    controls -- regolith site, site horizon, SPE sky -- are hidden (they are
    ignored by an orbit run). Back on the surface every shape returns."""
    in_orbit = _orbit_block(orbit) is not None
    hide = {"display": "none"} if in_orbit else {}
    if in_orbit and shape not in ORBIT_SHAPE_LABELS:
        new_shape = ORBIT_SHAPE_DEFAULT
    else:
        new_shape = no_update
    # Station presets are orbit-only; back on the surface the selector resets to
    # custom so a stale preset name never sits over a hand-edited design.
    preset_style = {} if in_orbit else {"display": "none"}
    preset = no_update if in_orbit else STATION_PRESET_DEFAULT
    return (_shape_options(orbit), new_shape, _location_note(orbit),
            hide, hide, hide, preset_style, preset)


@app.callback(
    Output("station-preset-note", "children"),
    Output("shape", "value", allow_duplicate=True),
    Output("inner-r", "value", allow_duplicate=True),
    Output("length-slider", "value", allow_duplicate=True),
    Output("active-rows", "data", allow_duplicate=True),
    Output({"type": "layer-mat", "index": ALL}, "value", allow_duplicate=True),
    Output({"type": "layer-thk", "index": ALL}, "value", allow_duplicate=True),
    Input("station-preset", "value"),
    State({"type": "layer-mat", "index": ALL}, "value"),
    prevent_initial_call=True)
def _apply_station_preset(preset, mats_now):
    """Fill the editor from a station preset, once, when the selector changes.
    Like the design-file loader (the other writer of these values), it fires only
    on a one-shot change, so typing in a field afterwards is never fought. 'Custom'
    leaves the current design untouched."""
    note = _station_preset(preset)[1]
    fill = _station_preset_fill(preset, len(mats_now or []) or None)
    if fill is None:
        n = len(mats_now or [])
        return (note, no_update, no_update, no_update, no_update,
                [no_update] * n, [no_update] * n)
    shape, r, length, active, mats, thks = fill
    return note, shape, r, length, active, mats, thks


# EVA / spacesuit designs carry a pressure-garment laminate (the suit preset is ~0.28 g/cm^2). When a
# suit-calibrated thin-wall kernel is shipped the design folds against it and gets a
# CALIBRATED number (green banner); without one it falls back to the aluminium kernel
# and is flagged indicative (amber). Returns a banner Div, or "" when no suit layer.
def _eva_warning(spec):
    if not any(w.material in SUIT_MATERIALS for w in spec.walls):
        return ""
    if _gcr_thinwall_calibrated(spec):
        # Calibrated suit dose: the "suit-calibrated" reassurance lives in the GCR
        # results tab (see _thinwall_metric_cards), not on the always-visible design
        # screen -- only the uncalibrated caution needs to be up-front here.
        return ""
    return html.Div(style={
        "background": "#3a2a12", "border": "1px solid #e8b04a",
        "borderRadius": "8px", "padding": "10px 12px", "margin": "8px 0 0",
        "color": "#f0c469", "fontSize": "12px", "lineHeight": "1.5"}, children=[
        html.B("⚠ EVA / spacesuit regime — indicative only. "),
        f"This suit wall is {spec.areal_density_gcm2():.2g} g/cm² — far below the tool's "
        "validated thick-shield regime, where the thin-wall kernel is aluminium-"
        "calibrated and the heavy-ion Monte Carlo is Bragg-limited. Use this to "
        "compare suit-vs-bare shielding qualitatively, not as a career dose to "
        "plan against."])


@app.callback(
    Output("habitat-view", "figure"), Output("view-title", "children"),
    Output("subtitle", "children"), Output("design-params", "children"),
    Output("inner-r-val", "children"), Output("eva-warning", "children"),
    Input("shape", "value"), Input("inner-r", "value"),
    Input({"type": "layer-mat", "index": ALL}, "value"),
    Input({"type": "layer-thk", "index": ALL}, "value"),
    Input("view-mode", "value"),
    Input("dose-overlay", "data"),
    Input("length-slider", "value"),
    Input("burial-slider", "value"),
    Input("regolith-site", "value"),
    Input("phi-select", "value"),
    Input("orbit-select", "value"),
    Input("horizon-select", "value"),
    State({"type": "layer-mat", "index": ALL}, "id"),
    State("active-rows", "data"))
def _live(shape, inner_r, mats, thks, view_mode, overlay, length, burial, site, phi,
          orbit, horizon, ids, active):
    r_label = f"{float(inner_r or 2.5):.2f}"
    layers = _layers_from_components(mats, ids, thks, active)
    problem = _layer_problem(layers, shape)
    if problem:
        # Blank/zero/unusable thickness (e.g. mid-edit). Don't fabricate a fake wall
        # and show a misleading score -- say what's wrong.
        return no_update, no_update, problem, no_update, r_label, no_update
    try:
        spec = spec_from_inputs("design", shape, inner_r, layers, length, burial, site)
        spec.validate()
    except Exception:
        return (no_update, no_update, no_update, no_update, r_label, no_update)

    # Only overlay dose that was actually scored for THIS design and setting.
    sig = _spec_sig(spec, phi, _orbit_block(orbit), _horizon_deg(horizon))
    dose = overlay if (overlay and overlay.get("sig") == sig) else None
    stale = bool(overlay) and dose is None
    in_orbit = (_orbit_block(orbit) is not None
                and spec.shape in ORBIT_SHAPE_LABELS)
    label = (ORBIT_SHAPE_LABELS if in_orbit else SHAPE_LABELS)[spec.shape]
    fig = (wireframe_3d(spec, orbit=in_orbit) if view_mode == "wire"
           else cross_section(spec, dose, orbit=in_orbit))
    if view_mode == "wire":
        title = f"3-D {'Module' if in_orbit else 'Habitat'} Model — {label}"
    elif dose:
        title = f"Dose Cross-section — {label} · {dose.get('scenario', '')}"
    else:
        title = f"Shielding Cross-section — {label}"

    stack = " + ".join(f"{w.thickness_cm * 10:g} mm {w.material}" for w in spec.walls)
    if _is_suit(spec):
        subtitle = (f"EVA suit dose rate · {stack} · φ={int(round(float(phi)))} MV "
                    "· scored per hour suited")
    else:
        where = _orbit_short(orbit) if in_orbit else "lunar mission"
        subtitle = (f"Radiation protection score · {label} "
                    f"| {stack} · φ={int(round(float(phi)))} MV · "
                    f"{SCORING_MISSION_DAYS}-day {where}")
    if stale:
        subtitle = ("⚠ The doses shown are from the last run, before this change; "
                    "press Evaluate to update them · " + subtitle)

    params = [
        _kv("Inner radius", f"{spec.inner_radius_cm / 100:.2f} m"),
    ]
    if spec.shape in ("cylinder", "quonset", "buried"):
        axis = ("Tunnel length" if spec.shape == "quonset" else "Axial length")
        params.append(_kv(axis, f"{spec.effective_height_cm / 100:.2f} m"))
    if spec.shape == "buried":
        params.append(_kv("Burial depth", f"{spec.burial_depth_cm / 100:.2f} m regolith"))
    stack_label = "Ceiling stack" if spec.shape == "buried" else "Wall stack"
    params += [
        _kv(stack_label, stack),
        _kv("Areal density", f"{spec.areal_density_gcm2():.1f} g/cm²"),
    ]
    if spec.shape != "buried":
        params.append(_kv("Outer radius", f"{spec.outer_radius_cm / 100:.2f} m"))
    params += [
        _kv("Shell mass", f"{spec.shell_mass_kg(orbit=in_orbit) / 1000:.1f} t"),
        _kv("Mission", "rate per hour suited" if _is_suit(spec)
            else f"{SCORING_MISSION_DAYS} days"),
    ]
    return fig, title, subtitle, params, r_label, _eva_warning(spec)


# ----------------------------------------------------------------------
# Callbacks: particle-cascade visualisation (headless TOPAS -> Plotly)
# ----------------------------------------------------------------------
@app.callback(
    Output("cascade-view", "figure"), Output("cascade-dir", "data"),
    Output("cascade-status", "children"),
    Input("run-cascade", "n_clicks"), Input("cascade-colour", "value"),
    State("shape", "value"), State("inner-r", "value"),
    State({"type": "layer-mat", "index": ALL}, "value"),
    State({"type": "layer-mat", "index": ALL}, "id"),
    State({"type": "layer-thk", "index": ALL}, "value"),
    State("active-rows", "data"),
    State("length-slider", "value"),
    State("burial-slider", "value"),
    State("regolith-site", "value"),
    State("cascade-dir", "data"),
    State("horizon-select", "value"),
    State("orbit-select", "value"),
    State("phi-select", "value"),
    prevent_initial_call=True)
def _cascade(n, colour_by, shape, inner_r, mats, ids, thks, active, length, burial, site,
             cascade_dir, horizon=None, orbit=None, phi=None):
    layers = _layers_from_components(mats, ids, thks, active)
    spec = spec_from_inputs("habitat", shape, inner_r, layers, length, burial, site)
    trigger = ctx.triggered_id

    if trigger == "cascade-colour":
        # cheap re-render of the existing run in the new colour scheme
        if not cascade_dir:
            return no_update, no_update, no_update
        fig = build_figure(cascade_dir, spec=spec, colour_by=colour_by,
                           title=CASCADE_TITLE, orbit=_cascade_is_orbit(cascade_dir))
        return _style_cascade(fig), cascade_dir, no_update

    # button: run a fresh headless cascade for this design
    problem = _layer_problem(layers, shape)
    if problem:
        return no_update, no_update, html.Span(problem, style={"color": ACCENT})
    try:
        f = _orbit_block(orbit)
        html_path = run_cascade(spec, n_histories=cascade_histories(spec),
                                colour_by=colour_by,
                                horizon_deg=0.0 if f is not None else _horizon_deg(horizon),
                                orbit=f is not None, moon_block=f or 0.0,
                                phi_mv=float(phi or 400))
    except Exception as exc:
        return no_update, no_update, html.Span(
            f"cascade failed: {str(exc)[-200:]}", style={"color": ACCENT})
    run_dir = str(html_path.parent)
    fig = build_figure(run_dir, spec=spec, colour_by=colour_by,
                       title=CASCADE_TITLE, orbit=f is not None)
    n_tracks = len(fig.data) and sum(
        1 for tr in fig.data if getattr(tr, "mode", "") == "lines")
    status = (f"cascade for '{spec.name}' ({spec.areal_density_gcm2():.3g} g/cm² "
              f"shielding) — drag to orbit, scroll to zoom")
    return _style_cascade(fig), run_dir, status


def _cascade_is_orbit(run_dir) -> bool:
    """True when a cascade run was built for orbit (trajviz stamps ORBIT in its
    parameter-file header), so a colour re-render keeps the no-ground view."""
    try:
        return "ORBIT" in (Path(run_dir) / "cascade.txt").read_text()[:2000]
    except OSError:
        return False


# Short on purpose: a left-aligned title runs rightward into the modebar icons,
# and the status line under the plot already names the design and its g/cm2.
# trajviz keeps its own longer default for the standalone HTML export.
CASCADE_TITLE = "Habitat radiation cascade"


def _style_cascade(fig):
    """Match the cascade figure to the app theme and frame, keeping
    the true proportions and camera that trajviz.build_figure set."""
    # The legend gets its own RIGHT-HAND COLUMN, never the top margin. A
    # horizontal legend up top wraps to as many rows as there are entries and
    # grows UPWARD through the title -- and the entry count is data-dependent
    # (colour_by="family" emits one per particle family, several more than
    # "origin"), so no fixed top margin can be deep enough. Stacked vertically on
    # the right it grows downward into 560px of free height instead, and the
    # title owns the top band alone.
    fig.update_layout(
        paper_bgcolor=BG, height=560,
        margin=dict(l=0, r=190, t=44, b=0),
        title=dict(x=0, xanchor="left", y=1, yanchor="top",
                   font=dict(size=14), pad=dict(t=12, l=6)),
        scene=dict(bgcolor=BG),
        legend=dict(orientation="v", x=1.0, xanchor="left", y=1, yanchor="top",
                    font=dict(size=11), bgcolor="rgba(0,0,0,0)",
                    itemsizing="constant"))
    return fig


# ----------------------------------------------------------------------
# Callbacks: run / cancel / poll
# ----------------------------------------------------------------------
@app.callback(
    Output("job-store", "data"), Output("poll", "disabled"),
    Output("status-line", "children", allow_duplicate=True),
    Input("run", "n_clicks"),
    State("shape", "value"), State("inner-r", "value"),
    State({"type": "layer-mat", "index": ALL}, "value"),
    State({"type": "layer-mat", "index": ALL}, "id"),
    State({"type": "layer-thk", "index": ALL}, "value"),
    State("active-rows", "data"), State("scenario", "value"),
    State("length-slider", "value"),
    State("burial-slider", "value"),
    State("regolith-site", "value"),
    State("phi-select", "value"),
    State("spe-select", "value"),
    State("spe-sky", "value"),
    State("horizon-select", "value"),
    State("orbit-select", "value"),
    prevent_initial_call=True)
def _evaluate(n, shape, inner_r, mats, ids, thks, active, scenario, length, burial,
              site, phi, spe_event, spe_sky=None, horizon=None, orbit=None):
    layers = _layers_from_components(mats, ids, thks, active)
    problem = _layer_problem(layers, shape)
    if problem:
        # refuse rather than score a fabricated or silently shortened wall
        return no_update, True, problem
    spec = spec_from_inputs("habitat", shape, inner_r, layers, length, burial, site)
    try:
        spec.validate()
    except ValueError as exc:
        return no_update, True, f"⚠ {exc}"
    # Run the scoring preset at the chosen solar-cycle modulation. phi rides on the
    # RunTier, which both the MC source generation (bridge -> make_source --phi) and
    # every dosimetry fold read, so one override keeps the whole chain consistent.
    # The site horizon rides on the tier the same way (make_source --horizon and the
    # flood f_open normalisation) and on the SPE scenario (fold sky factor).
    tier = SCORING_TIER
    if float(phi) != tier.phi_mv:
        tier = _dc_replace(tier, phi_mv=float(phi))
    f_moon = _orbit_block(orbit)
    if f_moon is not None:
        # Free-flying module: no ground, full-sphere sky less the Moon's disc.
        # Closed modules only (geometry.check_orbit_shape: sphere or floored
        # cylinder). The site horizon is hidden in orbit and ignored here.
        try:
            check_orbit_shape(spec)
        except ValueError:
            return no_update, True, ("⚠ Orbit runs support the closed cylinder or "
                                     "sphere module only.")
        tier = _dc_replace(tier, orbit=True, moon_block=float(f_moon))
    elif _horizon_deg(horizon):
        tier = _dc_replace(tier, horizon_deg=_horizon_deg(horizon))
    spe = _spe_scenario(spe_event, spe_sky, horizon, orbit)
    if scenario == "spe":
        # One acute event: a single proton cone at the fixed event fluence.
        # Converge on the wall lining (the skin/BFO surface); no ion composition.
        jid = default_runner.submit(spec, tier=tier,
                                    target_rel_err=SCORING_TARGET_REL_ERR,
                                    max_batches=SCORING_MAX_BATCHES,
                                    converge_on="skin", composition=False,
                                    spe=spe)
    elif scenario == "gcr":
        # Chronic GCR: fixed scoring preset -- identical conditions for every team.
        jid = default_runner.submit(spec, tier=tier,
                                    target_rel_err=SCORING_TARGET_REL_ERR,
                                    max_batches=SCORING_MAX_BATCHES,
                                    converge_on=SCORING_CONVERGE_ON,
                                    phantom_slack=SCORING_PHANTOM_SLACK,
                                    min_batches=SCORING_MIN_BATCHES,
                                    composition=True)   # protons + heavy ions, summed
    else:
        # Workshop default: BOTH gates from one GCR run -- the chronic GCR field
        # (MC) plus the acute SPE gate (folded from job.result.spec, no MC of its
        # own), reported as two separate verdicts (never summed).
        jid = default_runner.submit(spec, tier=tier,
                                    target_rel_err=SCORING_TARGET_REL_ERR,
                                    max_batches=SCORING_MAX_BATCHES,
                                    converge_on=SCORING_CONVERGE_ON,
                                    phantom_slack=SCORING_PHANTOM_SLACK,
                                    min_batches=SCORING_MIN_BATCHES,
                                    composition=True, spe=spe,
                                    combined=True)
    return jid, False, no_update


@app.callback(Output("cancel", "n_clicks"), Input("cancel", "n_clicks"),
              State("job-store", "data"), prevent_initial_call=True)
def _cancel(n, jid):
    if jid:
        default_runner.cancel(jid)
    return no_update


@app.callback(
    Output("poll", "disabled", allow_duplicate=True),
    Input("boot", "n_intervals"),
    State("job-store", "data"),
    prevent_initial_call=True)
def _resume_after_reload(_n, jid):
    """Reconnect the UI to a run that outlived a browser refresh.

    On reload the layout is rebuilt fresh -- the poll Interval comes back
    disabled and the metrics panel resets to its placeholder -- but the jid
    persists in the tab's sessionStorage (job-store is storage_type="session").
    The job itself is still executing (or already finished) inside the
    server-side default_runner, so if that jid still resolves to a job we
    re-arm the poll: it will stream progress again, or render the final result
    on its next tick if the run completed while the page was gone. If the
    server process itself restarted the job is gone (get -> None) and we leave
    the poll disabled -- there is nothing to reconnect to."""
    if jid and default_runner.get(jid) is not None:
        return False
    return no_update


# The Run button is locked while a job is active so an impatient double-click (or
# a "looks stuck, hit it again" on a slow heavy-ion run) can't stack duplicate
# jobs on the single-slot queue -- extra clicks would each enqueue another full
# run and overwrite job-store, orphaning the earlier ones (still holding the
# queue, no longer cancellable from the UI). The button's locked state is exactly
# the inverse of poll.disabled: the poll runs iff a job is active, and _evaluate /
# _poll / _resume_after_reload already drive that flag, so we mirror it here rather
# than threading a run-disabled output through every one of their return paths.
@app.callback(
    Output("run", "disabled"), Output("run", "children"),
    Input("poll", "disabled"),
    prevent_initial_call=True)
def _lock_run_while_active(poll_disabled):
    if not poll_disabled:            # poll enabled -> a job is running/queued
        return True, "⏳  Running…"
    return False, "▶  Evaluate protection"


def _job_with_selected_spe(job, spe_event, spe_sky):
    """View of a finished job with the SPE event/sky the selectors show NOW.

    The SPE gate is a spec-only fold of the event spectrum against the shielded
    depth kernel (no SPE Monte Carlo), so switching the design event or sky after
    a run refolds instantly -- no rerun. The site horizon is kept from the job: it
    also shaped the GCR source, so changing it does need a rerun. GCR-only jobs
    (spe None) and selector values that are unset come back unchanged."""
    if getattr(job, "spe", None) is None or spe_event is None:
        return job
    if getattr(job.spe, "orbit", False):
        # orbit: the sky selector does not apply; only the event can change
        sc = spe_orbit_scenario(SPE_SCENARIOS.get(str(spe_event), WORST_CASE_SPE), 0.0)
    else:
        sc = _spe_scenario(spe_event, spe_sky)
        sc = _dc_replace(sc, horizon_deg=job.spe.horizon_deg)
    if sc == job.spe:
        return job
    return _dc_replace(job, spe=sc)


def _kernel_only(job) -> bool:
    """The job was answered from the precomputed folds alone (no Monte Carlo)."""
    return bool(getattr(getattr(job, "result", None), "kernel_only", False))


def _stats_line(job) -> str:
    """Report line describing what produced the numbers: MC statistics, or the
    kernel fold when no Monte Carlo ran (thin wall)."""
    if _kernel_only(job):
        what = "event" if _spe_only(job) else "thin-wall"
        return (f"- Engine: precomputed {what} kernel fold (Monte Carlo transport "
                "done offline; no run-time Monte Carlo)")
    r = job.result
    tail = (" (stopped early by the user, before the convergence target)"
            if _stopped_early(job) else "")
    return (f"- Statistics: {r.n_batches} batches, "
            f"{r.total_primaries:,} primaries, {r.wall_seconds:.0f}s{tail}")


def _spe_only(job) -> bool:
    return (getattr(job, "spe", None) is not None
            and not getattr(job, "combined", False))


def _stopped_early(job) -> bool:
    """Cancelled after at least one good batch: the dose is real but the run did not
    reach its convergence target."""
    return (getattr(job, "status", None) == JobStatus.DONE
            and getattr(job, "_cancel", False) is True and not _kernel_only(job))


def _no_dose(bar, status, msg):
    """_poll outputs for a run that ended without a dose: blank the cards, report and
    overlay so an earlier design's numbers cannot be read as this run's."""
    return bar, status, PLACEHOLDER_METRICS, [msg], True, None, None


def _spe_fold_or_error(result, scenario):
    """(assessment, None) or (None, why) when the event kernel cannot be read."""
    try:
        return assess_spe(result, scenario, skin=False), None    # headline = BFO
    except (OSError, ValueError, KeyError) as exc:
        return None, f"The solar-event kernel could not be used: {str(exc)[-200:]}"


@app.callback(
    Output("progress-bar", "style"), Output("status-line", "children"),
    Output("dose-metrics-body", "children"), Output("dose-analysis-body", "children"),
    Output("poll", "disabled", allow_duplicate=True),
    Output("report-store", "data"),
    Output("dose-overlay", "data"),
    Input("poll", "n_intervals"),
    Input("spe-select", "value"), Input("spe-sky", "value"),
    State("job-store", "data"),
    prevent_initial_call=True)
def _poll(_n, spe_event=None, spe_sky=None, jid=None):
    job = default_runner.get(jid) if jid else None
    if job is None:
        if not jid:
            return no_update, no_update, no_update, no_update, True, no_update, no_update
        # Jobs live in the GUI process's memory: a service restart drops them
        # (and stops their Monte Carlo). Say so instead of freezing the tab.
        return (no_update, f"[lost] run {jid} is no longer on the server — the GUI "
                "was restarted while it ran. Press Evaluate protection to start it "
                "again.",
                no_update, no_update, True, no_update, no_update)
    job = _job_with_selected_spe(job, spe_event, spe_sky)

    bar = {"background": ACCENT, "height": "100%", "transition": "width .3s",
           "width": f"{job.progress * 100:.0f}%"}
    err = _pm(job.rel_err, sep=" ±", unknown="")
    cap = job.progress_cap or job.max_batches
    if job.combined:
        kind = "SPE+GCR"          # one MC (GCR); the SPE gate is a fold, no phase
    else:
        kind = "SPE" if job.spe is not None else "GCR"
    label = ("EVA suit" if any(w.material in SUIT_MATERIALS for w in job.spec.walls)
             else job.spec.name)
    if _kernel_only(job):
        basis = ("precomputed event kernel fold" if _spe_only(job)
                 else "thin wall: precomputed kernel fold")
        status = (f"[{job.status.value}] {kind} · {label} — {basis}, "
                  f"no Monte Carlo needed — {job.elapsed:.1f}s")
    else:
        state = "stopped early" if _stopped_early(job) else job.status.value
        status = (f"[{state}] {kind} · {label} — batch "
                  f"{job.batches_done}/{cap}{err} — {job.elapsed:.0f}s")

    terminal = job.status in (JobStatus.DONE, JobStatus.ERROR, JobStatus.CANCELLED)
    if not terminal:
        return bar, status, no_update, no_update, False, no_update, no_update

    if job.status != JobStatus.DONE or not (job.result and job.result.ok):
        msg = html.Div(f"Run {job.status.value}: {(job.error or '')[-300:]}",
                       style={"color": ACCENT, "fontSize": "13px"})
        return _no_dose(bar, status, msg)

    # --- combined branch: BOTH gates from one run, stacked, never summed ----
    if job.combined:
        # The SPE gate folds the event spectrum against the shielded response
        # kernel; it reads only .spec, so the GCR composition result feeds it
        # (there is no separate SPE MC in a combined job any more). It is the
        # binding Gate 2 dose and is needed whichever way Gate 1 resolves.
        a_spe, why = _spe_fold_or_error(job.result, job.spe)   # headline = BFO (binding)
        if a_spe is None:
            msg = html.Div(why or "Combined run finished but the solar-event fold gave "
                           "no dose for this design. Please report it.",
                           style={"color": ACCENT, "fontSize": "13px"})
            return _no_dose(bar, status, msg)

        # Gate 1: below the ~19 g/cm2 crossover the flood normalisation over-counts
        # wall-bred secondaries, so serve the phantom-matched thin-wall kernel fold
        # (ICRP-60 Q(L)) instead. It is spec-only, so it does not depend on the flood
        # lining recording signal -- check it before touching the flood assessments.
        # Gate 2 (SPE) is unaffected. Thin-wall jobs no longer run the flood MC at
        # all (jobs.KernelOnlyResult), so nothing below may read MC dose fields here.
        a_tw = (assess_gcr_thinwall(job.spec, mission_days=SCORING_MISSION_DAYS,
                                    phi_MV=job.tier.phi_mv,
                                    horizon_deg=_job_horizon(job),
                                    **_job_orbit_kw(job))
                if _gcr_thinwall_applies(job.spec, orbit=_job_is_orbit(job)) else None)
        if a_tw is not None:
            calibrated = _gcr_thinwall_calibrated(job.spec, orbit=_job_is_orbit(job))
            g1_metrics = _thinwall_metric_cards(a_tw, job, calibrated)
            g1_analysis = _thinwall_analysis_body(a_tw, job, calibrated)
            g1_gcr = (None, a_tw, None)
            g1_skin, g1_phan = None, a_tw.annual_msv   # E: the body, not the lining
        elif _kernel_only(job):
            msg = html.Div("The thin-wall kernel fold returned no dose for this "
                           "design. Please report it.",
                           style={"color": ACCENT, "fontSize": "13px"})
            return _no_dose(bar, status, msg)
        else:
            a = _assess(job.result, skin=False)       # central phantom (noisy)
            a_skin = _assess(job.result, skin=True)   # habitat-wide lining, ICRP-60 Q
            a_skin_nasa = _assess(job.result, skin=True, qf="nasa")  # NASA Q (cross-check)
            primary = a_skin_nasa or a_skin or a
            if primary is None:
                msg = html.Div("Combined run finished but the GCR gate produced no "
                               "usable dose — a wall-lining scorer recorded no "
                               "signal. Try more batches.",
                               style={"color": ACCENT, "fontSize": "13px"})
                return _no_dose(bar, status, msg)
            calibrated = None
            s = primary.summary("career")
            g1_metrics = _metric_cards(a, a_skin, s, job, a_skin_nasa=a_skin_nasa)
            g1_analysis = _analysis_body(a, a_skin, s, job, a_skin_nasa=a_skin_nasa)
            g1_gcr = (a, a_skin, a_skin_nasa)
            # Overlay the ICRP-60 headline (a_skin) at the skin location, NOT the
            # NASA cross-check — otherwise the number annotated on the cross-section
            # would not match the headline protection score card.
            head = a_skin if a_skin is not None else a
            g1_skin, g1_phan = head.annual_msv, (a.annual_msv if a else None)

        g1_title = ("Gate 1 · Chronic GCR field (rate while suited)"
                    if _is_suit(job.spec) else "Gate 1 · Chronic GCR field (annual)")
        metrics = [_envelope_note(),
                   _gate_header(g1_title),
                   *g1_metrics,
                   _gate_header("Gate 2 · Solar particle event (acute)"),
                   *_spe_metric_cards(a_spe, job)]
        analysis = [_gate_header(g1_title),
                    *g1_analysis,
                    _gate_header("Gate 2 · Solar particle event (acute)"),
                    *_spe_analysis_body(a_spe, job)]
        report = _report_text(job, gcr=g1_gcr, spe=a_spe, thinwall=calibrated)
        # Overlay the chronic GCR field: it is the annual number the geometry is
        # mainly judged on, and the two gates are never summed.
        overlay = {"sig": _job_sig(job), "skin": g1_skin, "phantom": g1_phan,
                   "unit": "mSv/yr",
                   "scenario": ("GCR annual" if a_tw is None
                                else "GCR annual effective dose (body)")}
        if a_tw is not None and _is_suit(job.spec):
            overlay.update(phantom=_per_hour_msv(a_tw), unit="mSv/h",
                           scenario="GCR effective dose rate while suited")
        return (bar, status, metrics, analysis, True, report, overlay)

    # --- acute SPE branch: a single event dose vs the 30-day limit ----------
    if job.spe is not None:
        a_spe, why = _spe_fold_or_error(job.result, job.spe)   # headline = BFO (binding)
        if a_spe is None:
            msg = html.Div(why or "The solar-event fold gave no dose for this design. "
                           "Please report it.",
                           style={"color": ACCENT, "fontSize": "13px"})
            return _no_dose(bar, status, msg)
        report = _report_text(job, spe=a_spe)
        # SPE scores the lining only; there is no phantom event dose to show.
        # the lining position shows the SKIN dose; the BFO headline is on the card
        spe_overlay = {"sig": _job_sig(job), "skin": a_spe.skin_mgy_eq,
                       "phantom": None, "unit": "mGy-Eq/event",
                       "scenario": f"{a_spe.scenario_name} · skin, body average"}
        return (bar, status, _spe_metric_cards(a_spe, job),
                _spe_analysis_body(a_spe, job), True, report, spe_overlay)

    # --- chronic GCR branch -------------------------------------------------
    # Thin-wall (direct-transmission) regime: below the ~19 g/cm2 crossover the
    # flood normalisation over-counts wall-bred secondaries, so serve the
    # phantom-matched kernel fold instead. No flood MC runs for these designs
    # (jobs.KernelOnlyResult); the headline is the folded ICRP effective dose.
    if _gcr_thinwall_applies(job.spec, orbit=_job_is_orbit(job)):
        a_tw = assess_gcr_thinwall(job.spec, mission_days=SCORING_MISSION_DAYS,
                                   phi_MV=job.tier.phi_mv,
                                   horizon_deg=_job_horizon(job),
                                   **_job_orbit_kw(job))
        if a_tw is not None:
            calibrated = _gcr_thinwall_calibrated(job.spec, orbit=_job_is_orbit(job))
            report = _report_text(job, gcr=(None, a_tw, None), thinwall=calibrated)
            overlay = ({"sig": _job_sig(job), "skin": None,
                        "phantom": _per_hour_msv(a_tw), "unit": "mSv/h",
                        "scenario": "GCR effective dose rate while suited"}
                       if _is_suit(job.spec) else
                       {"sig": _job_sig(job), "skin": None,
                        "phantom": a_tw.annual_msv, "unit": "mSv/yr",
                        "scenario": "GCR annual effective dose (body)"})
            return (bar, status, _thinwall_metric_cards(a_tw, job, calibrated),
                    _thinwall_analysis_body(a_tw, job, calibrated), True, report, overlay)

    if _kernel_only(job):
        msg = html.Div("The thin-wall kernel fold returned no dose for this design. "
                       "Please report it.",
                       style={"color": ACCENT, "fontSize": "13px"})
        return _no_dose(bar, status, msg)
    a = _assess(job.result, skin=False)       # central phantom (noisy point dose)
    a_skin = _assess(job.result, skin=True)   # habitat-wide lining, ICRP-60 Q (headline)
    a_skin_nasa = _assess(job.result, skin=True, qf="nasa")  # NASA Q lining (cross-check)
    primary = a_skin_nasa or a_skin or a      # whichever assessment we actually have
    if primary is None:
        msg = html.Div("Run finished but produced no usable dose — no scorer "
                       "recorded any signal. Try more batches or a thinner design.",
                       style={"color": ACCENT, "fontSize": "13px"})
        return _no_dose(bar, status, msg)
    s = primary.summary("career")
    report = _report_text(job, gcr=(a, a_skin, a_skin_nasa))
    # Overlay the ICRP-60 headline (a_skin) at the skin location so the cross-section
    # number matches the headline protection score, not the NASA cross-check.
    head = a_skin if a_skin is not None else a
    return (bar, status, _metric_cards(a, a_skin, s, job, a_skin_nasa=a_skin_nasa),
            _analysis_body(a, a_skin, s, job, a_skin_nasa=a_skin_nasa), True, report,
            _overlay(job, head, a, "mSv/yr", "GCR annual"))


def _overlay(job, a_skin, a_phantom, unit, scenario):
    """Package the two scored doses for the cross-section, tagged with the design
    they were scored against."""
    return {"sig": _job_sig(job),
            "skin": a_skin.annual_msv if a_skin else None,
            "phantom": a_phantom.annual_msv if a_phantom else None,
            "unit": unit, "scenario": scenario}


def _gate_header(text):
    """A stacked-section banner separating the two gates in a combined run."""
    return html.Div(text, style={
        "color": ACCENT, "fontSize": "12px", "letterSpacing": "0.6px",
        "fontWeight": 800, "textTransform": "uppercase",
        "margin": "18px 0 6px", "paddingBottom": "4px",
        "borderBottom": f"1px solid {MUTED}"})


def _assess(result, skin, qf="icrp"):
    """Dispatch to the per-species composition assessment (protons + heavy ions
    summed) or the single-species path, depending on the result type. qf selects
    the quality-factor model behind the dose-equivalent: "icrp" (ICRP-60 Q(L)) or
    "nasa" (NASA/Cucinotta Q) -- both scored on the same transport, so the switch
    only re-reads a different Sv column."""
    if isinstance(result, ConvergedComposition):
        # normalise under the model the beam was generated under (carried on the
        # result), not whatever model is active when the poll renders it
        return assess_composition(result.species_results,
                                  mission_days=SCORING_MISSION_DAYS,
                                  phi_MV=result.tier.phi_mv, skin=skin, qf=qf,
                                  model=getattr(result, "model", None))
    return assess(result, mission_days=SCORING_MISSION_DAYS, skin=skin, qf=qf)


def _career_kv(a_icrp, a_nasa=None):
    """Analysis row: share of the NASA career limit on the NASA-Q basis."""
    ca, lbl = career_basis(a_icrp, a_nasa)
    if ca is None:
        return _kv("Fraction of NASA career limit", "n/a")
    return _kv("Fraction of NASA career limit",
               f"{ca.fraction_of('career') * 100:.1f} % · {ca.annual_msv:.1f} mSv/yr "
               f"on {lbl}")


def _standard_row(assessment, key, name, note):
    """One agency limit as a comparison row: name + limit, verdict pill, percent,
    and a capped progress bar. Reads assessment.fraction_of / .verdict, the same
    post-hoc comparison the single-standard card used -- no value feeds back into
    the physics."""
    verdict = assessment.verdict(key)
    colour = VERDICT_COLOUR.get(verdict, METRIC)
    frac = assessment.fraction_of(key) * 100.0
    limit = DOSE_LIMITS_MSV[key]
    sub = f"{limit:.0f} mSv" + (f" · {note}" if note else "")
    return html.Div(style={"marginTop": "12px"}, children=[
        html.Div(style={"display": "flex", "justifyContent": "space-between",
                        "alignItems": "center"}, children=[
            html.Div([
                html.Span(name, style={"color": INK, "fontSize": "12.5px",
                                       "fontWeight": 600}),
                html.Span(" " + sub, style={"color": MUTED, "fontSize": "10.5px"})]),
            html.Span(_PILL_LABEL.get(verdict, verdict), style={
                "fontSize": "10px", "fontWeight": 800, "letterSpacing": "0.5px",
                "padding": "2px 7px", "borderRadius": "20px",
                "background": _PILL_BG.get(verdict, "rgba(110,169,218,0.16)"),
                "color": colour})]),
        html.Div(f"{frac:.0f}%", style={
            "color": colour, "fontSize": "13px", "fontWeight": 700,
            "textAlign": "right", "marginTop": "4px"}),
        html.Div(style={"height": "5px", "borderRadius": "3px",
                        "background": "#0b0f15", "border": f"1px solid {BORDER}",
                        "overflow": "hidden", "marginTop": "4px"}, children=[
            html.Div(style={"width": f"{min(frac, 100.0):.1f}%", "height": "100%",
                            "borderRadius": "3px", "background": colour})]),
    ])


_ENGINE_SHORT = {ENGINE_TEXT["flood"]: "flood Monte Carlo",
                 ENGINE_TEXT["kernel"]: "thin-wall kernel fold"}
_FLAG_COLOUR = {"info": MUTED, "ok": "#3fb950", "warn": "#d29922", "alert": ACCENT}


def _context_strip(flags):
    """Render headline_context flags (engine / confidence / near-gate / Q fallback)
    as compact lines under the headline. Advisory only -- no dose is changed."""
    if not flags:
        return None
    by_key = {f["key"]: f for f in flags}
    lines = []
    # Engine + confidence are background: one short line, full text on hover.
    conf, eng = by_key.get("confidence"), by_key.get("engine")
    if conf or eng:
        parts, tip = [], []
        if conf:
            parts.append(conf["text"].split(" (")[0])        # "Confidence: HIGH"
            tip.append(conf["text"])
        if eng:
            parts.append(_ENGINE_SHORT.get(eng["text"], "engine"))
            tip.append(eng["text"])
        lvl = conf["level"] if conf else "info"
        lines.append(html.Div(
            ("● " if conf else "") + " · ".join(parts) + " ⓘ", title="\n\n".join(tip),
            style={"color": _FLAG_COLOUR.get(lvl, MUTED), "fontSize": "10.5px",
                   "cursor": "help", "textDecoration": "underline dotted",
                   "fontWeight": 400 if lvl in ("info", "ok") else 600}))
    # Near-gate / Q-fallback are actionable warnings: keep their full text.
    for f in flags:
        if f["key"] in ("engine", "confidence"):
            continue
        lines.append(html.Div("● " + f["text"], style={
            "color": _FLAG_COLOUR.get(f["level"], MUTED), "fontSize": "10.5px",
            "lineHeight": "1.35", "fontWeight": 600}))
    return html.Div(style={"marginTop": "10px", "display": "flex",
                           "flexDirection": "column", "gap": "4px"},
                    children=lines)


def _envelope_note():
    """Combined-run caveat: the two gates bound worst + worst, not one epoch."""
    return html.Div(_hover_note("Worst-case pairing, not one solar epoch",
                                COMBINED_ENVELOPE_NOTE),
                    style={"color": MUTED, "fontSize": "11px",
                           "marginBottom": "4px"})


def _band_tooltip(score, band):
    """Hover text for the score card's ±: the systematic model band and each term
    behind it (multipliers). The visible ± stays brief (MC (+) phi)."""
    rows = []
    for t in band["terms"]:
        rng = (f"×{t['lo']:.2f}–{t['hi']:.2f}" if t["kind"] == "sym" or t["lo"] < 1
               else f"+{_pct(t['hi'] - 1)} one-sided")
        rows.append(f"• {t['label']}: {rng}" + ("" if t["in_band"] else " (not in band)"))
    return (f"± = Monte Carlo statistics (+) solar-modulation φ.\n"
            f"Separate model spread — {band_text(score, band)} "
            f"(×{band['lo']:.2f}–{band['hi']:.2f}):\n" + "\n".join(rows))


def _score_card(score, rel_txt, assessment, qf_label=None, cmp_line=None,
                size_note=None, standards=SCORE_STANDARDS, context=None,
                band=None, quantity="annual dose equivalent", career_assess=None):
    """The headline the student records: the habitat's annual dose (`quantity` names
    it -- the thick-wall flood scores the habitat-lining dose equivalent H = Q.D, the
    thin-wall fold an organ-weighted effective dose), compared against several agency
    career limits rather than NASA's alone.

    The big number is neutral-coloured -- it is the model's physical result and
    carries no pass/fail. Verdict colour lives on the per-standard rows (see
    SCORE_STANDARDS), signalling "this is physics; the verdicts are policy".
    qf_label names the quality-factor model behind `score`. Both the flood headline
    and the thin-wall fold use ICRP-60 Q(L), so the Q CONVENTION does not flip at
    the ~19 g/cm2 crossover -- but the QUANTITY does: the flood scores lining H, the
    fold organ-weighted E (headline_context.GATE_STEP_ENGINE/_QUANTITY). cmp_line is accepted for signature compatibility but
    no longer rendered on the card.
    size_note, when present, is a (colour, text) advisory that the design is
    oversized and its dose extrapolates past the validated size envelope.
    band, when present (headline_context.systematic_band), is NOT printed on the
    card (kept tidy); it rides as the hover tooltip of the ± and is listed in the
    Dose Analysis tab and the downloadable report.
    career_assess (dosimetry.career_basis) is the NASA-Q assessment the "nasa"-basis
    rows (NASA career) are judged on; the big number stays `score` (ICRP-60)."""
    style = dict(CARD)
    style.update({"borderLeft": f"4px solid {METRIC}", "background": "#161d27",
                  "padding": "18px"})
    caption = quantity + (f" · {qf_label}" if qf_label else "")
    children = [
        html.Div("RADIATION PROTECTION SCORE", style={
            "color": MUTED, "fontSize": "11px", "letterSpacing": "0.8px",
            "fontWeight": 700, "marginBottom": "8px"}),
        html.Div(style={"display": "flex", "alignItems": "baseline", "gap": "8px"},
                 children=[
            html.Span(f"{score:.1f}", style={"color": INK, "fontSize": "42px",
                                             "fontWeight": 900, "lineHeight": "1"}),
            html.Span(f"mSv/yr{rel_txt}",
                      title=_band_tooltip(score, band) if band is not None else None,
                      style={"color": INK, "fontSize": "14px",
                             **({"cursor": "help", "textDecoration": "underline dotted"}
                                if band is not None else {})})]),
        html.Div(caption, style={
            "color": MUTED, "fontSize": "11px", "marginTop": "6px"}),
    ]
    strip = _context_strip(context)
    if strip is not None:
        children.append(strip)
    children += [_standard_row(career_assess if (basis == "nasa"
                                                 and career_assess is not None)
                               else assessment, k, n, note)
                 for k, n, note, basis in standards]
    if size_note:
        children.append(_card_note(size_note))
    return html.Div(style=style, children=children)


def _card_note(size_note):
    """Score-card advisory. (colour, text) prints the text; (colour, text, brief)
    prints only the brief tag, full text on hover (thin-wall caveats, kept short so
    the card stays uncluttered; the Dose Analysis tab carries the full caveat)."""
    colour, text = size_note[0], size_note[1]
    brief = size_note[2] if len(size_note) > 2 else None
    if brief:
        return html.Div("⚠ " + brief + " ⓘ", title=text, style={
            "color": colour, "fontSize": "10.5px", "fontWeight": 600,
            "marginTop": "8px", "cursor": "help",
            "textDecoration": "underline dotted"})
    return html.Div("⚠ " + text, style={
        "color": colour, "fontSize": "11px", "fontWeight": 600,
        "marginTop": "8px", "lineHeight": "1.35"})


def _size_note(spec):
    """(colour, text) advisory when a design is too big for the validated gauge
    envelope, else None. Keys off geometry only (gauge_corr) -- target-blind."""
    flag = gauge_size_flag(spec)
    if flag == "ok":
        return None
    gc = _gauge_corr(spec)
    pct = f"(gauge {gc:.2f}× — normalisation grew to enclose the design)"
    if flag == "mild":
        return ("#d29922",
                "Design exceeds the validated size envelope; absolute dose is a "
                f"mild extrapolation {pct}.")
    return (ACCENT,
            "Design is well beyond the validated size envelope; treat the absolute "
            f"dose as indicative and anchor it against a ≤6 m version {pct}.")


def _footprint_banner(spec):
    """Prominent full-width banner (NOT a hard block) shown when a design pokes past
    the 900 cm illuminated GCR footprint, so part of the wall receives no incident
    primaries and the crew dose is physically under-sampled. Returns an html.Div or
    None. Keys off geometry only (enclosing radius vs beam spot) -- target-blind.

    Distinct from _size_note: that flags NORMALISATION extrapolation (the 1/R^2 gauge
    correction still restores the anchor); this flags MISSING FLUX, which no
    correction can recover -- so it is the more serious, louder advisory."""
    flag = beam_footprint_flag(spec)
    if flag == "ok":
        return None
    enc = _enclosing_radius_cm(spec)
    spot_m = DEFAULT_BEAM_SPOT_CM / 100.0
    if flag == "marginal":
        colour, bg = "#d29922", "rgba(210,153,34,0.12)"
        head = "Design brushes the edge of the simulated field"
        body = (f"The habitat’s farthest corner ({enc/100:.1f} m) sits within "
                f"{DEFAULT_BEAM_SPOT_CM - enc:.0f} cm of the {spot_m:.0f} m illuminated "
                "GCR footprint. Grazing directions start to clip, so the dose reads "
                "slightly low — trust it as a lower bound, not an exact figure.")
    else:  # over
        colour, bg = ACCENT, "rgba(242,79,61,0.14)"
        head = "Design exceeds the simulated radiation field — dose under-sampled"
        body = (f"The habitat’s farthest corner ({enc/100:.1f} m) extends past the "
                f"{spot_m:.0f} m illuminated GCR footprint, so part of the outer wall "
                "receives no incident particles from low angles. The dose below is "
                "biased LOW and should be read only as a lower bound. For a trustworthy "
                "number, shrink the habitat below the footprint (or widen the source "
                "field and re-anchor). The run still completed — it was not blocked.")
    return html.Div(style={
        "background": bg, "border": f"1px solid {colour}",
        "borderLeft": f"5px solid {colour}", "borderRadius": "10px",
        "padding": "14px 16px", "marginBottom": "2px"}, children=[
        html.Div("⚠ " + head, style={
            "color": colour, "fontSize": "13px", "fontWeight": 800,
            "letterSpacing": "0.3px", "marginBottom": "5px"}),
        html.Div(body, style={
            "color": INK, "fontSize": "12px", "lineHeight": "1.45"}),
    ])


# Below this many batches the phantom's error bar is NOT REPORTED at all.
# SCORING_CONVERGE_ON = "both" should now keep the phantom above this floor on
# its own (10% takes ~4 rounds), so this is a backstop rather than the usual
# path -- it still fires when a run is CANCELLED early or caps out at
# SCORING_MAX_BATCHES on a design too noisy to reach target. It matters because
# an n=2 dose_rel_err is a standard error built from a TWO-SAMPLE standard
# deviation. Measured on the SHARC 6 m dome (147.5 g/cm2), same design,
# 2 rounds vs 5 -- i.e. what the old skin-only convergence used to report:
#     2 rounds:  phantom 511.4 mSv/yr, quoted +-3%     skin 292.1 +-1%
#     5 rounds:  phantom 418.2 mSv/yr, quoted +-7%     skin 285.8 +-0.7%
# The phantom moved 18% -- six times its own quoted bar -- while the skin moved
# 2%. An n=2 stdev has ~76% relative uncertainty and is skewed LOW, so two
# batches landing near each other mint a confident-looking bar around a wrong
# number. Widening via Student-t does not rescue it (n=2 gives only ~1.8x, 3% ->
# 5.5%, still far short of 18%): two samples cannot error-bar a quantity this
# heavy-tailed, so we state the batch count instead of inventing a precision.
# The point dose itself is still shown -- a useful diagnostic, just not one
# measured to 3%.
#
# Bound to SCORING_MIN_BATCHES on purpose: the display gate and the convergence
# floor answer the same question ("are there enough samples to believe this?"),
# so they must not drift apart. Raising the floor must never leave the card
# hiding a bar the run actually earned, and lowering it must never let the card
# show one it did not.
PHANTOM_MIN_BATCHES = SCORING_MIN_BATCHES


def _eq_rel(result, skin: bool):
    """Error bar for a dose-EQUIVALENT (mSv) number: the dose-equivalent batch
    error, which carries the Q-bar scatter, falling back to the absorbed one only
    for results that predate it. The convergence gate reads the same quantity
    (jobs._rel_err_of), so the bar shown is the error the run stopped on."""
    if result is None:
        return None
    if skin:
        return (getattr(result, "skin_doseeq_rel_err", None)
                if getattr(result, "skin_doseeq_rel_err", None) is not None
                else getattr(result, "skin_dose_rel_err", None))
    return (getattr(result, "phantom_doseeq_rel_err", None)
            if getattr(result, "phantom_doseeq_rel_err", None) is not None
            else getattr(result, "dose_rel_err", None))


def _phantom_err_text(result) -> str:
    """' ±N%' only when enough batches back it; otherwise a batch count."""
    rel = _eq_rel(result, skin=False)
    n = getattr(result, "phantom_batches", 0)
    if rel and n >= PHANTOM_MIN_BATCHES:
        return f" ±{rel:.0%}"
    if n:
        return f" ({n} batch{'es' if n != 1 else ''} — not converged, no error bar)"
    return " (not converged)"


def _metric_cards(a, a_skin, s, job, a_skin_nasa=None):
    # Absorbed-dose source: use the habitat-wide skin lining so this card and the
    # Dose-equivalent card below describe the SAME location -- their ratio is then
    # the real emergent skin Q. (Sourcing absorbed from the high-variance central
    # phantom while dose-eq comes from the skin invites a nonsense apparent-Q.)
    # Absorbed dose is quality-factor-independent, so both Q models share it.
    # Fall back to the phantom only if the lining scorer is unavailable.
    ab = a_skin if a_skin is not None else a
    # Headline dose-equivalent runs on the ICRP-60 Q(L) habitat-wide skin scorer,
    # the same Q CONVENTION as the below-gate thin-wall kernel, so the Q model does
    # not flip at the ~19 g/cm2 crossover. The QUANTITY does (lining H here, organ E
    # in the kernel); since the 2026-12-14 floor-lifted kernel the gate step is a
    # ~1.04 residual, unsplit (headline_context.GATE_STEP). The ICRP skin-lining headline is OLTARIS-validated in the thick
    # regime (~1.1x at 50 g/cm2, where final designs sit) and stays the
    # conservative, safe-erring choice through the messy middle band. The
    # NASA/Cucinotta Q twin is kept as a labelled conservative cross-check (it
    # over-reads ~1.5x at thick); older runs with no NASA CSV simply omit it.
    head = a_skin if a_skin is not None else a
    cmp_nasa = a_skin_nasa if (a_skin is not None and a_skin_nasa is not None) else None
    aeq = head if head is not None else a
    ratio = aeq.equiv_rate_msv_day / 0.70 if aeq.equiv_rate_msv_day else 0.0
    # The graded score uses the habitat-wide (wall-lining) scorer: it samples the
    # whole inner surface, so it is far lower-variance than the central crew
    # phantom and gives a number two teams can be compared on. Fall back to the
    # phantom only if the lining scorer is unavailable.
    if head is not None:
        card_assess = head
        score = head.annual_msv
        skin_rel = _eq_rel(job.result, skin=True)
        rel_txt = _gcr_pm(skin_rel, head, unknown="", brief=True) if skin_rel else ""
        qf_label = "ICRP-60 Q(L)"
        cmp_line = (f"NASA/Cucinotta Q conservative cross-check: "
                    f"{cmp_nasa.annual_msv:.1f} mSv/yr"
                    if cmp_nasa is not None else None)
    else:
        card_assess = ab
        score = ab.annual_msv
        rel_txt, qf_label, cmp_line = "", None, None
    eq_sub = (f"ISS baseline = 0.70 mSv/day | ratio: {ratio:.2f}×"
              + (f" | NASA-Q dose eq.: {cmp_nasa.equiv_rate_msv_day:.3f} mSv/day" if cmp_nasa is not None else ""))
    phantom_pt = (f"{a.annual_msv:.1f} mSv/year" if a is not None else "n/a")
    phantom_rel = _phantom_err_text(job.result)
    phantom_note = ("central self-shielded point — noisier diagnostic"
                    if not phantom_rel else
                    f"central self-shielded point{phantom_rel} — noisier diagnostic")
    size_note = _size_note(job.result.spec) if job.result is not None else None
    orbit_txt = _orbit_note_text(job, kernel=False)
    if orbit_txt:
        size_note = ("#d29922", (size_note[1] + " " if size_note else "") + orbit_txt,
                     "indicative")
    banner = _footprint_banner(job.result.spec) if job.result is not None else None
    context = headline_flags(job.spec.areal_density_gcm2(), "flood",
                             card_assess.quality_factor,
                             crossover_gcm2=_job_xover(job))
    if is_q_fallback(card_assess.quality_factor):
        qf_label = f"flat Q = {card_assess.quality_factor:g} (fallback)"
    return ([banner] if banner else []) + [
        _score_card(score, rel_txt, card_assess, qf_label=qf_label,
                    quantity="annual dose equivalent at the habitat lining "
                             "(effective-dose proxy)",
                    career_assess=career_basis(card_assess, cmp_nasa)[0],
                    cmp_line=cmp_line, size_note=size_note, context=context,
                    band=systematic_band(job.spec.areal_density_gcm2(), "flood",
                                    crossover_gcm2=_job_xover(job))),
        metric_card("Absorbed dose",
                    f"{ab.dose_rate_ugy_day / 1000:.3f} mGy/day",
                    f"= {ab.annual_mgy:.1f} mGy/year"),
        metric_card("Dose equivalent",
                    f"{aeq.equiv_rate_msv_day:.3f} mSv/day", eq_sub),
        metric_card("Crew-phantom point dose", phantom_pt, phantom_note),
    ]


def _analysis_body(a, a_skin, s, job, a_skin_nasa=None):
    skin_err = _eq_rel(job.result, skin=True)
    # Headline dose-equivalent runs on the ICRP-60 Q(L) skin scorer -- the same Q
    # convention as the below-gate kernel (the Q model does not flip at ~19 g/cm2;
    # the quantity does: lining H here vs organ E there, see GATE_STEP_QUANTITY). NASA/Cucinotta Q is the
    # labelled conservative cross-check. Absorbed-dose rows are Q-independent.
    head = a_skin if a_skin is not None else a
    cmp_nasa = a_skin_nasa if (a_skin is not None and a_skin_nasa is not None) else None
    aeq = head if head is not None else a
    ab = a if a is not None else a_skin       # absorbed-dose / flux fallback source
    seq = aeq.summary("career")
    head_qf = "ICRP-60 Q(L)"
    head_txt = (f"{head.annual_msv:.1f} mSv/year"
                f"{_gcr_pm(skin_err, head, unknown='') if skin_err else ''}"
                if head is not None else "n/a")
    phantom_pt = f"{a.annual_msv:.1f} mSv/year" if a is not None else "n/a"
    # mean quality factor: emergent H/D for each model present
    if cmp_nasa is not None:
        qf_txt = (f"{seq['quality_factor']:.2f} (ICRP-60) · "
                  f"{cmp_nasa.summary('career')['quality_factor']:.2f} (NASA)")
    else:
        qf_txt = f"{seq['quality_factor']:.2f}"
    rows = [
        _kv(f"◆ PROTECTION SCORE (habitat-wide, {head_qf})", head_txt)]
    if cmp_nasa is not None:
        rows.append(_kv("   NASA/Cucinotta Q cross-check (conservative)",
                        f"{cmp_nasa.annual_msv:.1f} mSv/year"))
    rows += [
        _band_kv(head.annual_msv if head is not None else None,
                 systematic_band(job.spec.areal_density_gcm2(), "flood",
                                    crossover_gcm2=_job_xover(job))),
        _kv("Crew-phantom dose (point, diagnostic)", phantom_pt),
        _kv("Absorbed dose rate", f"{s['dose_rate_uGy_per_day'] / 1000:.4f} mGy/day"),
        _kv("Dose-equivalent rate (H = Q·D)", f"{aeq.equiv_rate_msv_day:.3f} mSv/day"),
        _kv("Dose equivalent (mission)", f"{seq['mission_mSv']:.1f} mSv "
            f"over {int(seq['mission_days'])} days"),
        _career_kv(aeq, cmp_nasa),
        _kv("Quality factor (mean, LET-weighted)", qf_txt),
        _neutron_fraction_row(a_skin if a_skin is not None else head),
        _kv("Wall transmission", f"{job.result.transmission:.2f}"
            if job.result.transmission else "n/a"),
        _kv("GCR flux used", f"{ab.real_flux_cm2_s:.2f} /cm²/s"),
        _kv("Statistics", f"{job.result.n_batches} batches, "
            f"{job.result.total_primaries:,} primaries, {job.result.wall_seconds:.0f}s"),
        *_species_breakdown(a_skin),
        html.Div(f"Above ~{_job_xover(job):.0f} g/cm² the headline is the "
                 "geometry-aware flood wall-lining dose; below it, the thin-wall "
                 "kernel fold. The two engines hand off at that gate, the "
                 "least-certain point of the sweep. On the surface (gate ~19) the "
                 "flood reads ~9% above the kernel there; in orbit (gate 50) ~4% "
                 "below. The true value sits between them near the "
                 "gate. The systematic band (row above; hover the score-card ±) carries "
                 "this hand-off step plus the GCR-model, cross-code transport, "
                 "energy-ceiling and flood-normalisation spreads; the ± beside the "
                 "number is Monte Carlo statistics combined with the solar-modulation "
                 "φ uncertainty.",
                 style={"color": MUTED, "fontSize": "10px",
                        "marginTop": "12px", "fontStyle": "italic"}),
        html.Div("Dose is summed over the GCR ion composition (H, He, C, Si, Fe "
                 "groups), each transported separately and normalised to its real "
                 "flux. Equivalent dose is LET-weighted per step by a custom scorer "
                 "(the headline uses ICRP-60 Q(L); NASA/Cucinotta Q is shown "
                 "alongside as a conservative cross-check), so high-LET ions and "
                 "secondaries carry their own quality factor and the mean Q shown "
                 "above is the emergent H/D ratio.",
                 style={"color": MUTED, "fontSize": "10px",
                        "marginTop": "12px", "fontStyle": "italic"}),
    ]
    return rows


def _neutron_fraction_row(a):
    """Row: share of the crew dose-equivalent carried by wall-bred secondary
    (albedo) neutrons. Emitted only when the neutron-lineage scorer reported a
    fraction; renders nothing (empty Div) otherwise so older runs are unaffected."""
    f = getattr(a, "neutron_fraction", None) if a is not None else None
    if f is None:
        return html.Div()
    return _kv("↳ from secondary neutrons (albedo)", f"{f * 100:.0f}% of dose-equivalent")


def _species_breakdown(a_skin):
    """A small per-ion table of each GCR species' share of the absorbed dose --
    the visible proof that heavy ions (not just protons) drive the score."""
    contrib = getattr(a_skin, "contributions", None) if a_skin else None
    if not contrib:
        return []
    rows = []
    for c in contrib:
        q = c.get("quality_factor")
        qtxt = f", Q={q:.1f}" if q else ""
        rows.append(_kv(f"  {c['species']} ({c['group']})",
                        f"{c['dose_fraction'] * 100:.0f}% of dose{qtxt}"))
    return [html.Div("Dose share by GCR ion", style={
        "color": MUTED, "fontSize": "11px", "fontWeight": 700,
        "marginTop": "12px", "marginBottom": "4px"}), *rows]


# ----------------------------------------------------------------------
# Thin-wall (direct-transmission) GCR rendering
# ----------------------------------------------------------------------
# When the wall is too thin to build a full secondary shower, crew dose is
# direct primary transmission through the column above them, NOT the broad
# wall-bred field the flood normalisation assumes -- so the flood path grossly
# over-counts (a 7.5 mm Al dome reads ~3500 mSv/yr under flood, a spatial
# blackout artefact). Below the ~19 g/cm2 crossover we serve instead the
# phantom-matched kernel fold (dosimetry.fold_gcr_thinwall): a per-species,
# per-organ R(E) transported through aluminium and folded against the true
# free-field GCR flux -- no gauge, no 1/R^2, target-blind. The headline is the
# ICRP-60 whole-body effective dose; there is no NASA twin or neutron-lineage
# scorer in this kernel, and the phantom IS the score (no separate point dose).
def _job_horizon(job) -> float:
    return float(getattr(getattr(job, "tier", None), "horizon_deg", 0.0) or 0.0)


def _job_orbit_kw(job) -> dict:
    """assess_gcr_thinwall kwargs for an orbit job ({} on the surface)."""
    t = getattr(job, "tier", None)
    if not getattr(t, "orbit", False):
        return {}
    return {"orbit": True, "moon_block": float(getattr(t, "moon_block", 0.0) or 0.0)}


def _job_is_orbit(job) -> bool:
    return bool(_job_orbit_kw(job))


def _job_xover(job) -> float:
    """Kernel->flood hand-off for this job: 50 g/cm2 in orbit, ~19 on the surface."""
    return ORBIT_CROSSOVER_GCM2 if _job_is_orbit(job) else DEFAULT_CROSSOVER_GCM2


def _orbit_note_text(job, kernel):
    """Orbit caveat (None on the surface). Kernel: the no-ground (pre-floor) kernel
    x 2(1 - f) is exact for its spherical-shell geometry; it serves orbit designs up
    to 50 g/cm2. Flood (>= 50 g/cm2 in orbit): the PC orbit check (2026-12-18,
    pooled) put the flood at ~0.96x the kernel with CAL 1.0, flat with depth; low
    orbit has no lunar albedo."""
    kw = _job_orbit_kw(job)
    if not kw:
        return None
    f = kw["moon_block"]
    parts = [f"Orbit: full sky less the Moon's "
             f"{100 * f:.2g}%, dose ×{2 * (1 - f):.3f} of the surface hemisphere"]
    parts.append("; no-ground thin-wall kernel" if kernel else
                 "; flood ~4% below the kernel in orbit (measured, within noise)")
    if f > 0.05:
        parts.append("; lunar albedo (neutrons/protons off the Moon) not modelled")
    return "".join(parts) + "."


_HORIZON_KERNEL_NOTE = ("Site horizon on the thin-wall kernel: the dose is scaled "
                        "analytically by the open-sky fraction 1 − sin α, so it is "
                        "indicative. The kernel was transported under the open sky; "
                        "the factor matched the flood MC on domes, but has not been "
                        "tested on the kernel itself.")


# Reached only if a kernel without its own floor probe is installed (every shipped
# material kernel is "measured").
_FLOOR_TRANSFER_NOTE = ("Ground albedo on this wall is indicative: the regolith "
                        "backscatter lift was measured for aluminium walls and "
                        "transferred to this material.")

_FLOOR_METHOD_NOTE = {
    "measured": ("The kernel includes the lunar ground: albedo from a regolith floor "
                 "under the shell, measured with and without the floor and applied "
                 "node by node (+11–18% on E for 0–20 g/cm² Al at solar "
                 "minimum)."),
    "transferred": ("The ground albedo lift was measured for aluminium and "
                    "transferred to this material (indicative)."),
    None: "The kernel has no regolith floor (no ground albedo).",
}


def _thinwall_size_note(calibrated, horizon_deg=0.0, floor_lift=None, orbit_note=None):
    """Card note for the kernel path: None when calibrated on the open plain with a
    measured ground albedo, else the amber material / albedo / horizon / orbit
    caveat. In orbit there is no ground, so the albedo-transfer note is dropped."""
    parts = []
    if not calibrated:
        parts.append(_thinwall_note(False)[1])
    elif floor_lift == "transferred" and not orbit_note:
        parts.append(_FLOOR_TRANSFER_NOTE)
    if horizon_deg:
        parts.append(_HORIZON_KERNEL_NOTE)
    if orbit_note:
        parts.append(orbit_note)
    return ("#d29922", " ".join(parts)) if parts else None


def _brief(note, tag):
    """Attach a short card tag to a (colour, text) note (None passes through)."""
    return None if note is None else (note[0], note[1], tag)


def _thinwall_note(calibrated):
    """(colour, text) banner explaining the thin-wall regime; amber + 'indicative'
    when no shipped kernel covers the column (dosimetry._gcr_thinwall_calibrated)."""
    if calibrated:
        return ("#3fb950",
                "Thin-wall regime: dose is the phantom-matched direct-transmission "
                "fold (this wall material's kernel) folded against the free-field GCR flux — not "
                "the flood normalisation, which over-counts wall-bred secondaries when "
                "the wall is too thin to build a full shower.")
    return ("#d29922",
            "Thin-wall regime, uncalibrated wall: no shipped kernel covers this column "
            "(a mixed wall where no one material is ≥80% of the areal density, a buried "
            "overburden, a material without its own kernel, or an areal density beyond "
            "that kernel's grid), so it is folded on the aluminium transport kernel and "
            "the absolute dose is indicative — the regime is right, the material scaling "
            "approximate. For hydrogen-rich walls such as polyethylene the aluminium "
            "proxy is expected to overstate the dose by a few to ~20%.")


# The EVA-suit preset is judged as a RATE, not a habitat-year: nobody wears a suit
# 24 h/day for a year, so the annual figure would mislead. Headline = mSv/h (kept
# in mSv like every habitat number and limit, 3 sig figs since it is small); the
# per-EVA figures are plain rate × duration (no occupancy model, no extra physics).
EVA_DURATIONS_H = (4, 6, 8)


def _is_suit(spec):
    return any(w.material in SUIT_MATERIALS for w in spec.walls)


def _per_hour_msv(a):
    """Organ-weighted effective dose rate in mSv/h (from the folded mSv/day)."""
    return a.equiv_rate_msv_day / 24.0


def _per_eva_text(a, sep=" · "):
    r = _per_hour_msv(a)
    return sep.join(f"{h} h ≈ {r * h:.2f} mSv" for h in EVA_DURATIONS_H)


def _continuous_text(a):
    """The annual number, explicitly labelled as a continuous-wear reference only."""
    frac = career_basis(a)[0].annual_msv / DOSE_LIMITS_MSV["career"] * 100
    return (f"{a.annual_msv:.0f} mSv/yr if worn 24 h a day for a year "
            f"({frac:.0f}% of the {DOSE_LIMITS_MSV['career']:.0f} mSv NASA career "
            "limit, on NASA-Q) — reference only, not an EVA plan")


def _suit_score_card(a, rel_txt, context=None, size_note=None):
    """Headline for the EVA-suit preset: the effective dose RATE while suited."""
    style = dict(CARD)
    style.update({"borderLeft": f"4px solid {METRIC}", "background": "#161d27",
                  "padding": "18px"})
    children = [
        html.Div("EVA SUIT DOSE RATE", style={
            "color": MUTED, "fontSize": "11px", "letterSpacing": "0.8px",
            "fontWeight": 700, "marginBottom": "8px"}),
        html.Div(style={"display": "flex", "alignItems": "baseline", "gap": "8px"},
                 children=[
            html.Span(f"{_per_hour_msv(a):.3g}", style={
                "color": INK, "fontSize": "42px", "fontWeight": 900,
                "lineHeight": "1"}),
            html.Span(f"mSv/h{rel_txt}", style={"color": INK, "fontSize": "14px"})]),
        html.Div(f"effective dose rate while suited (organ-weighted; "
                 f"≈ {_per_hour_msv(a) * 1000:.0f} µSv/h) · ICRP-60 Q(L) "
                 "· thin-wall phantom-matched · GCR only", style={
            "color": MUTED, "fontSize": "11px", "marginTop": "6px"}),
        html.Div("Per EVA: " + _per_eva_text(a), style={
            "color": INK, "fontSize": "13px", "fontWeight": 600,
            "marginTop": "10px"}),
    ]
    strip = _context_strip(context)
    if strip is not None:
        children.append(strip)
    children.append(html.Div(_continuous_text(a), style={
        "color": MUTED, "fontSize": "11px", "marginTop": "8px",
        "lineHeight": "1.35"}))
    if size_note:
        children.append(_card_note(size_note))
    return html.Div(style=style, children=children)


def _suit_metric_cards(a, job, calibrated):
    size_note = _brief(_thinwall_size_note(calibrated, _job_horizon(job),
                                           gcr_floor_lift(job.spec),
                                           _orbit_note_text(job, kernel=True)),
                       "indicative")
    ad = job.spec.areal_density_gcm2()
    return [
        _suit_score_card(a, _gcr_pm(a.rel_err, a, brief=True),
                         context=headline_flags(ad, "kernel", a.quality_factor,
                                                crossover_gcm2=_job_xover(job)),
                         size_note=size_note),
        metric_card("Absorbed dose rate", f"{a.dose_rate_ugy_day / 24000:.3g} mGy/h",
                    f"= {a.dose_rate_ugy_day / 1000:.3f} mGy/day"),
        metric_card("Dose per 8-h EVA", f"{_per_hour_msv(a) * 8:.2f} mSv",
                    f"= {a.equiv_rate_msv_day:.3f} mSv per suited day (24 h)"),
        metric_card("Method", "kernel fold (phantom-matched)",
                    f"suit laminate {ad:.2f} g/cm² — direct-transmission regime"),
    ]


def _suit_analysis_body(a, job, calibrated):
    floor = gcr_floor_lift(job.spec)
    calib_note = ("" if calibrated else
                  "  ⚠ mixed/uncalibrated wall — folded on the Al kernel, indicative only")
    if calibrated and floor == "transferred" and not _job_orbit_kw(job):
        calib_note = "  ⚠ ground albedo transferred from Al, indicative"
    if _job_horizon(job) > 0:
        calib_note += "  ⚠ site horizon applied analytically, indicative"
    if _job_orbit_kw(job):
        calib_note += "  ⚠ orbit (no ground, full sky), indicative"
    return [
        _kv("◆ EVA SUIT DOSE RATE (organ-weighted effective, ICRP-60 Q(L))",
            f"{_per_hour_msv(a):.4f} mSv/h{_gcr_pm(a.rel_err, a)}"),
        *[_kv(f"Per {h}-h EVA", f"{_per_hour_msv(a) * h:.3f} mSv")
          for h in EVA_DURATIONS_H],
        _kv("Absorbed dose rate", f"{a.dose_rate_ugy_day / 24000:.4f} mGy/h"),
        _kv("Effective dose rate (per day suited)",
            f"{a.equiv_rate_msv_day:.3f} mSv/day"),
        _kv("Quality factor (mean, LET-weighted)", f"{a.quality_factor:.2f}"),
        _kv("Continuous-wear reference", _continuous_text(a)),
        _kv("Suit areal density", f"{job.spec.areal_density_gcm2():.2f} g/cm²"),
        _kv("GCR flux used (free-field)", f"{a.real_flux_cm2_s:.2f} /cm²/s"),
        _kv("Method", "phantom-matched kernel fold" + calib_note),
        *_species_breakdown(a),
        html.Div("The suit is scored as a dose RATE: time on EVA is a mission-"
                 "planning choice, so multiply the hourly rate by your EVA hours. "
                 "GCR only — a solar particle event is a separate per-event dose "
                 "(Solar event scenario) and is never added to this rate. The habitat "
                 "designs are scored separately, as an annual dose.",
                 style={"color": MUTED, "fontSize": "10px",
                        "marginTop": "12px", "fontStyle": "italic"}),
    ]


def _thinwall_metric_cards(a, job, calibrated):
    if _is_suit(job.spec):
        return _suit_metric_cards(a, job, calibrated)
    rel_txt = _gcr_pm(a.rel_err, a, brief=True)
    # No footprint banner: the kernel fold uses no illuminated spot, so a large
    # thin-walled module loses no flux.
    banner = None
    # The regime is explained in the Analysis footnote, so the card stays clean.
    # Only an uncalibrated wall gets a note here (the amber "indicative" caveat).
    size_note = _brief(_thinwall_size_note(calibrated, _job_horizon(job),
                                           gcr_floor_lift(job.spec),
                                           _orbit_note_text(job, kernel=True)),
                       "indicative")
    return ([banner] if banner else []) + [
        _score_card(a.annual_msv, rel_txt, a,
                    qf_label="ICRP-60 Q(L) · thin-wall phantom-matched",
                    quantity="annual effective dose (organ-weighted)",
                    cmp_line=None,
                    size_note=size_note,
                    context=headline_flags(job.spec.areal_density_gcm2(), "kernel",
                                           a.quality_factor,
                                           crossover_gcm2=_job_xover(job)),
                    band=systematic_band(job.spec.areal_density_gcm2(), "kernel",
                                    crossover_gcm2=_job_xover(job)),
                    career_assess=career_basis(a)[0]),
        metric_card("Absorbed dose", f"{a.dose_rate_ugy_day / 1000:.3f} mGy/day",
                    f"= {a.annual_mgy:.1f} mGy/year"),
        metric_card("Dose equivalent", f"{a.equiv_rate_msv_day:.3f} mSv/day",
                    f"ISS baseline = 0.70 mSv/day | ratio: "
                    f"{a.equiv_rate_msv_day / 0.70:.2f}×"),
        metric_card("Method", "kernel fold (phantom-matched)",
                    "direct-transmission thin-wall regime — no flood normalisation"),
    ]


def _thinwall_analysis_body(a, job, calibrated):
    if _is_suit(job.spec):
        return _suit_analysis_body(a, job, calibrated)
    s = a.summary("career")
    floor = gcr_floor_lift(job.spec)
    calib_note = ("" if calibrated else
                  "  ⚠ mixed/uncalibrated wall — folded on the Al kernel, indicative only")
    if calibrated and floor == "transferred" and not _job_orbit_kw(job):
        calib_note = "  ⚠ ground albedo transferred from Al, indicative"
    if _job_horizon(job) > 0:
        calib_note += "  ⚠ site horizon applied analytically, indicative"
    if _job_orbit_kw(job):
        calib_note += "  ⚠ orbit (no ground, full sky), indicative"
    return [
        _kv("◆ PROTECTION SCORE (organ-weighted effective dose, ICRP-60 Q(L))",
            f"{a.annual_msv:.1f} mSv/year{_gcr_pm(a.rel_err, a)}"),
        _band_kv(a.annual_msv, systematic_band(job.spec.areal_density_gcm2(), "kernel",
                                    crossover_gcm2=_job_xover(job))),
        _kv("Verdict (NASA career limit, NASA-Q)", career_basis(a)[0].verdict("career")),
        _kv("Absorbed dose rate", f"{a.dose_rate_ugy_day / 1000:.4f} mGy/day"),
        _kv("Effective dose rate (organ-weighted Q·D)", f"{a.equiv_rate_msv_day:.3f} mSv/day"),
        _kv("Effective dose (mission)", f"{s['mission_mSv']:.1f} mSv "
            f"over {int(s['mission_days'])} days"),
        _career_kv(a),
        _kv("Quality factor (mean, LET-weighted)", f"{s['quality_factor']:.2f}"),
        _kv("Wall areal density", f"{job.spec.areal_density_gcm2():.1f} g/cm²"),
        _kv("GCR flux used (free-field)", f"{a.real_flux_cm2_s:.2f} /cm²/s"),
        _kv("Method", "phantom-matched kernel fold" + calib_note),
        *_species_breakdown(a),
        html.Div(f"Below ~{_job_xover(job):.0f} g/cm² the wall is too thin to build a full secondary "
                 "shower, so crew dose is direct primary transmission — the flood "
                 "normalisation (right behind thick shielding) over-counts here. Dose "
                 "is instead folded from each GCR ion's spectrum against a precomputed "
                 "aluminium response kernel R(E) (per-organ shells, ICRP-60 Q baked "
                 "in) and normalised to the true free-field flux — no flood gauge, no "
                 "distance correction. Whole-body effective dose is the wₜ-weighted "
                 "organ sum. " + _FLOOR_METHOD_NOTE.get(floor, ""),
                 style={"color": MUTED, "fontSize": "10px",
                        "marginTop": "12px", "fontStyle": "italic"}),
    ]


# ----------------------------------------------------------------------
# SPE result rendering (acute single-event dose vs the 30-day limit)
# ----------------------------------------------------------------------
def _spe_score_card(a):
    """The acute headline: event BFO dose (mGy-Eq, RBE 1.5 x absorbed at ~5 cm) vs
    the NASA-STD-3001 30-day BFO limit; NASA-Q effective dose shown alongside."""
    verdict = a.verdict("nasa_30day")
    colour = VERDICT_COLOUR.get(verdict, METRIC)
    frac = a.fraction_of("nasa_30day") * 100
    rel = _spe_pm(a, brief=True)
    if a.calibrated:
        verdict_line = (f"{verdict} · {frac:.0f}% of the "
                        f"{DOSE_LIMITS_MSV['nasa_30day']:.0f} {a.unit} 30-day BFO limit")
    else:
        verdict_line = (f"NOT ASSESSED · {a.validity_note}. Shown for reference "
                        "only.")
    style = dict(CARD)
    style.update({"borderLeft": f"4px solid {colour}", "background": "#161d27",
                  "padding": "18px"})
    return html.Div(style=style, children=[
        html.Div("SOLAR EVENT DOSE (ACUTE)", style={
            "color": MUTED, "fontSize": "11px", "letterSpacing": "0.8px",
            "fontWeight": 700, "marginBottom": "8px"}),
        html.Div(style={"display": "flex", "alignItems": "baseline", "gap": "8px"},
                 children=[
            html.Span(f"{a.event_msv:.0f}", style={"color": colour, "fontSize": "42px",
                                                   "fontWeight": 900, "lineHeight": "1"}),
            html.Span(f"{a.unit} / event{rel}", style={"color": INK, "fontSize": "14px"})]),
        html.Div(verdict_line, style={
            "color": colour, "fontSize": "12px", "fontWeight": 700, "marginTop": "10px"}),
        *([html.Div("⚠ indicative ⓘ", title=a.validity_note, style={
            "color": "#d29922", "fontSize": "11px", "marginTop": "4px"})]
          if a.calibrated and a.material_indicative else []),
        # Skin and effective-dose detail lives in the Dose Analysis tab; the card
        # only keeps a skin line when the skin dose is OVER its 30-day limit.
        *_spe_skin_card_lines(a),
    ])


def _spe_skin_note(a):
    """(text, loud) note on the basis of the SPE skin headline (advisory)."""
    return spe_skin_note(a)


def _skin_ge(a):
    return "≥" if getattr(a, "skin_max_lower_bound", False) else ""


def _spe_skin_card_lines(a):
    """Score-card skin warning, shown ONLY when skin is over the 1500 mGy-Eq 30-day
    limit (most-exposed, with tooltip, then body average; body average alone where
    the most-exposed factor was not measured). Within the limit the card stays
    clean and the skin / effective-dose detail lives in the Dose Analysis tab."""
    if a.skin_mgy_eq is None:
        return []
    lim = DOSE_LIMITS_MSV["nasa_30day_skin"]
    frac = a.skin_fraction_of_limit()
    # In orbit (and other flagged cases) the most-exposed value is a lower bound, so
    # "within the limit" is not established close to it: say so from 80% up.
    near = bool(getattr(a, "skin_max_lower_bound", False))
    if frac is None or frac <= (0.8 if near else 1.0):
        return []                     # within the limit: detail in Dose Analysis only
    warn = "⚠ "
    st = {"color": MUTED, "fontSize": "11px", "marginTop": "4px"}
    tail = (" (lower bound: the true value may exceed the limit)"
            if near and frac <= 1.0 else "")
    if a.skin_max_mgy_eq is None:
        note, loud = _spe_skin_note(a)
        return [html.Div(f"{warn}skin, body average {a.skin_mgy_eq:.0f} mGy-Eq · "
                         f"{frac * 100:.0f}% of the {lim:.0f} mGy-Eq 30-day skin limit"
                         + (" · ⚠ most-exposed area not measured" if loud else ""),
                         title=note, style=st)]
    ge = _skin_ge(a)
    return [
        html.Div(f"{warn}{SKIN_MAX_LABEL.lower()} {ge}{a.skin_max_mgy_eq:.0f} mGy-Eq · "
                 f"{ge}{frac * 100:.0f}% of the {lim:.0f} mGy-Eq 30-day skin limit{tail} ⓘ",
                 title=SKIN_MAX_TOOLTIP,
                 style=dict(st, color=(ACCENT if warn else MUTED))),
        html.Div(f"skin, body average {a.skin_mgy_eq:.0f} mGy-Eq",
                 style=dict(st, marginTop="2px")),
    ]


def _spe_metric_cards(a, job):
    return [
        _spe_score_card(a),
        metric_card("Absorbed dose, BFO (event)", f"{a.event_mgy:.2f} mGy",
                    "3–6 cm (~5 cm) organ shell, folded behind the shield"),
        metric_card("RBE, BFO", f"{a.quality_factor:.2f}",
                    "proton RBE (NCRP-132 / NASA-STD-3001): mGy-Eq = RBE × mGy"),
        metric_card("30-day BFO limit",
                    f"{DOSE_LIMITS_MSV['nasa_30day']:.0f} {a.unit}",
                    f"event delivers {a.fraction_of('nasa_30day') * 100:.1f}% of it"),
    ]


def _spe_analysis_body(a, job):
    # The acute dose comes entirely from the response-kernel fold (dosimetry.
    # fold_spe); there is no SPE MC run to read statistics from.
    s = a.summary("nasa_30day")
    verdict = s["verdict"]
    skin_line = (f"{a.skin_mgy_eq:.0f} mGy-Eq · "
                 f"{a.skin_avg_fraction_of_limit() * 100:.1f}% of the 1500 mGy-Eq limit"
                 if a.skin_mgy_eq is not None else "n/a")
    note, loud = _spe_skin_note(a)
    if a.skin_max_mgy_eq is not None:
        ge = _skin_ge(a)
        max_row = [_kv(f"{SKIN_MAX_LABEL} (event, judged vs limit)",
                       f"{ge}{a.skin_max_mgy_eq:.0f} mGy-Eq · "
                       f"{ge}{a.skin_fraction_of_limit() * 100:.1f}% of the 1500 "
                       f"mGy-Eq limit{_spe_pm(a, 'skin_max')}  "
                       f"{'⚠ ' if loud else ''}{note}")]
    else:
        max_row = []
    calib_note = f"  ⚠ {a.validity_note}" if a.validity_note else ""
    skin_err = _spe_pm(a, "skin_rbe") if a.skin_mgy_eq is not None else ""
    return [
        _kv("◆ BFO EVENT DOSE", f"{a.event_msv:.0f} {a.unit}{_spe_pm(a)}"),
        _kv("Verdict (30-day BFO limit)", verdict),
        *max_row,
        _kv("Skin dose, body average (event)", skin_line + skin_err
            + ((f"  {spe_phantom_note('skin')}" if max_row else
                f"  {'⚠ ' if loud else ''}{note}; {spe_phantom_note('skin')}")
               if a.skin_mgy_eq is not None else "")),
        _kv("Skin dose-equivalent (event, NASA Q)",
            f"{a.skin_msv:.0f} mSv" if a.skin_msv is not None else "n/a"),
        _kv("Absorbed dose, BFO (event)",
            f"{a.event_mgy:.1f} mGy  ({spe_phantom_note('bfo')})"),
        _kv("RBE, BFO (NCRP-132 proton)", f"{a.quality_factor:.2f}"),
        _kv("Effective dose (event, NASA Q)",
            (f"{a.effective_msv:.0f} mSv"
             + f"  ({spe_phantom_note('E')})")
            if a.effective_msv is not None else "n/a"),
        _kv("Fraction of 30-day BFO limit", f"{s['fraction_of_limit'] * 100:.1f} %"),
        _kv("Event proton fluence (>30 MeV, free space)",
            f"{a.event_fluence_cm2:.1e} /cm²"),
        _kv("Fluence folded (10 MeV–20 GeV × sky)", f"{a.sim_fluence_cm2:.1e} /cm²"),
        _kv("Event spectrum", a.spectrum_label or a.spectrum),
        _kv("Event arrival", a.sky_label),
        *([_kv("Site horizon", a.horizon_label)] if a.horizon_label else []),
        _kv("Kernel depth", f"{a.kernel_wall_gcm2:.1f} g/cm²"
            f" ({_SPE_KERNEL_LABEL.get(getattr(a, 'kernel_material', 'aluminium'), 'Al kernel')})"
            if a.kernel_wall_gcm2 is not None else "n/a"),
        _kv("Scenario", a.scenario_name + calib_note),
        _kv("Method", "response-kernel fold (variance-reduced)"),
        html.Div("A single acute solar particle event delivers its whole proton "
                 "fluence over hours, so the dose is a one-off total judged against the "
                 "30-day blood-forming-organ limit, not an annual rate. Behind shielding "
                 "a direct phantom MC is rare-tail-starved, so the dose is instead "
                 "folded from the event's proton spectrum against a precomputed "
                 "depth-resolved response kernel R(E, depth) (proton energies "
                 "10 MeV–20 GeV, per-organ NASA/ICRP quality factors baked in), "
                 "interpolated to this wall's areal density. Aluminium, polyethylene "
                 "and water have their own kernels to 200 g/cm² and the EVA suit its "
                 "own to 2 g/cm². BFO is "
                 "the 3–6 cm shell (holds NASA's 5 cm point) as RBE 1.5 × absorbed "
                 "dose in mGy-Eq, the unit of the NASA-STD-3001 limit; skin is the "
                 "surface shell; the effective dose weights all five shells. An isotropic event "
                 "reaches the surface from half the sky (fraction 0.5); 'beamed' folds "
                 "the full free-space fluence (1.0) as an upper bound. "
                 "Limits of this estimate: each kernel is a shell in vacuum "
                 "(no regolith floor albedo); a wall with no kernel of its own (less "
                 "than 80% of the column in one kernel material) is folded on the "
                 "aluminium kernel; walls thicker than 200 g/cm² get no verdict; "
                 "event spectra are the Koldobskiy et al. 2021 neutron-monitor + "
                 "spacecraft Band fits to each event's GLEs, quoted to 13–27% and "
                 "reconstructed above 30 MeV only; below that the fit is extrapolated "
                 "(this matters for skin behind thin walls, not for BFO behind thick "
                 "ones). The ± is the spectrum-fit accuracy combined in quadrature "
                 "with the kernel's Monte-Carlo error. For a multi-GLE event each "
                 "GLE's quoted accuracy is weighted by its share of the dose at this "
                 "depth and the GLEs are added linearly (treated as fully correlated: "
                 "same neutron-monitor method), not averaged down. When ≥10% of a "
                 "dose comes from protons below 30 MeV the ± is marked '≥' — that "
                 "part has no quoted error. Phantom size: the 15 cm water-sphere phantom "
                 "puts its organ shells ~2 g/cm² shallower (wT-weighted) than the "
                 "ICRP reference phantoms (Matthiä, Berger & Reitz 2013). Rebuilding "
                 "the kernel in a 20 cm phantom with organs at ICRP depths changes "
                 "the effective dose by ×0.84–1.10, BFO by ×0.80–0.92 and skin by "
                 "×0.87–0.98, so the 15 cm phantom used here reads "
                 "up to ~20% high for BFO and skin and between 10% low and 20% high "
                 "for the effective dose. "
                 "The BFO tracks NASA's CAM model (Bier et al. 1998) and sits inside "
                 "the JAXA–NASA–RSA spread (Shavers et al. 2024). The skin limit "
                 "is judged on the most-exposed skin: the 50–100 µm layer on the top "
                 "30° of the body, transported as a ratio to the whole-body 0–5 mm "
                 "average (×1.6–6.3 on Al walls depending on event and depth, "
                 "largest behind thin walls; NASA/RSA "
                 "point skin, Shavers 2024, sits at ×2.7 / ×2.0 for Oct-89 at 5 / "
                 "20 g/cm², a check only). The body average (≈ JAXA organ skin) is "
                 "shown alongside. Water walls borrow the factor measured for "
                 "polyethylene; where no factor exists the body average is shown. Not in the ±: the missing "
                 "regolith floor albedo, phantom size, and the sky-fraction choice "
                 "above.",
                 style={"color": MUTED, "fontSize": "10px",
                        "marginTop": "12px", "fontStyle": "italic"}),
    ]


# ----------------------------------------------------------------------
# Design save / load  +  results report  (#2)
# ----------------------------------------------------------------------
def _horizon_report_lines(job, kernel):
    """Report lines for a masked site or an orbit run; none on the open plain."""
    ot = _orbit_note_text(job, kernel)
    if ot:
        return [f"- Location: {ot}"]
    h = _job_horizon(job)
    if not h:
        return []
    how = ("analytic ×(1 − sin α) on the thin-wall kernel, indicative" if kernel
           else "masked flood source, normalised by the open-sky fraction; a buried "
                "habitat reads up to ~2% low (gauge bookkeeping, measured)")
    return [f"- Site horizon: {_horizon_caption(str(int(h)) if h == int(h) else h)} "
            f"({how}; rim albedo not modelled)"]


def _report_text(job, gcr=None, spe=None, thinwall=None) -> str:
    """One-page markdown report of the completed run: design, verdict, breakdown.
    Built here (in the poll) while the assessments are in hand and stashed in the
    report-store, so the download button just serves the string.

    A combined run passes BOTH gcr and spe; the two hazards are reported as
    separate gates (never summed). The SPE gate is a fold (no MC of its own);
    job.result holds the GCR composition and supplies all reported statistics (or is a
    jobs.KernelOnlyResult for thin walls, where no Monte Carlo ran)."""
    spec = job.spec
    stack = " + ".join(f"{w.thickness_cm * 10:g} mm {w.material}" for w in spec.walls)
    stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    L = [f"# Lunar habitat radiation report — {spec.name}",
         f"_Generated {stamp}_", "",
         "## Design",
         f"- Shape: {(ORBIT_SHAPE_LABELS if _job_orbit_kw(job) else SHAPE_LABELS).get(spec.shape, spec.shape)}",
         f"- Inner radius: {spec.inner_radius_cm / 100:.2f} m",
         f"- Wall stack (innermost first): {stack}",
         f"- Areal density: {spec.areal_density_gcm2():.1f} g/cm²",
         f"- Shell mass: {spec.shell_mass_kg(orbit=bool(_job_orbit_kw(job))) / 1000:.1f} t",
         ""]

    if gcr is not None and spe is not None:
        L += ["> Two independent gates — the acute solar event and the chronic GCR "
              "field have different dose limits and clocks, so they are judged "
              "separately and never summed.",
              f"> {COMBINED_ENVELOPE_NOTE}", ""]

    combined = gcr is not None and spe is not None

    if gcr is not None:
        a, a_skin, *rest = gcr
        a_skin_nasa = rest[0] if rest else None
        # Headline runs on the ICRP-60 Q(L) skin scorer (same convention as the
        # below-gate kernel); NASA/Cucinotta Q is the conservative cross-check.
        head = a_skin if a_skin is not None else a
        cmp_nasa = a_skin_nasa if (a_skin is not None and a_skin_nasa is not None) else None
        head_qf = "ICRP-60 Q(L)"
        s = head.summary("career")
        if _is_suit(spec) and thinwall is not None:
            L += ["## Gate 1 — chronic GCR field (rate while suited)" if combined
                  else "## Scenario — chronic GCR field (rate while suited)",
                  f"- Solar modulation: {_phi_caption(job.tier.phi_mv)}",
                  *_horizon_report_lines(job, kernel=True),
                  f"- **EVA suit dose rate (organ-weighted, ICRP-60 Q(L)): "
                  f"{_per_hour_msv(head):.4f} mSv/h{_gcr_pm(head.rel_err, head)}** "
                  f"(≈ {_per_hour_msv(head) * 1000:.0f} µSv/h)",
                  "- Per EVA: " + _per_eva_text(head),
                  f"- Absorbed dose rate: {head.dose_rate_ugy_day / 24000:.4f} mGy/h",
                  f"- Mean quality factor: {head.quality_factor:.2f}",
                  f"- Continuous-wear reference: {_continuous_text(head)}",
                  "- Scored as a rate: multiply by planned EVA hours. GCR only; "
                  "the habitat is assessed separately."]
            if head.provenance:
                L.append(f"- Provenance: `{provenance_str(head.provenance)}`")
            L += ["- Regime: thin-wall phantom-matched fold (suit laminate)"
                  + ("" if thinwall else
                     "  ⚠ mixed/uncalibrated wall — folded on the Al kernel, indicative only"),
                  _stats_line(job), ""]
            gcr = None          # suit block done; skip the habitat-year block below
    if gcr is not None:
        a, a_skin, *rest = gcr
        a_skin_nasa = rest[0] if rest else None
        head = a_skin if a_skin is not None else a
        cmp_nasa = a_skin_nasa if (a_skin is not None and a_skin_nasa is not None) else None
        s = head.summary("career")
        L += ["## Gate 1 — chronic GCR field (annual)" if combined
              else "## Scenario — chronic GCR field (annual)",
              f"- Solar modulation: {_phi_caption(job.tier.phi_mv)}",
              *_horizon_report_lines(job, kernel=thinwall is not None),
              f"- Mission: {SCORING_MISSION_DAYS} days",
              f"- **Protection score (habitat-wide, {head_qf}): {head.annual_msv:.1f} mSv/yr"
              f"{_gcr_pm(head.rel_err if thinwall is not None else _eq_rel(job.result, skin=head is a_skin), head, unknown='')}**"]
        if cmp_nasa is not None:
            L.append(f"- NASA/Cucinotta Q conservative cross-check: "
                     f"{cmp_nasa.annual_msv:.1f} mSv/yr")
        if a is not None:
            L.append(f"- Crew-phantom point dose: {a.annual_msv:.1f} mSv/yr")
        qf_line = f"- Mean quality factor: {s['quality_factor']:.2f} ({head_qf})"
        if cmp_nasa is not None:
            qf_line += f" · {cmp_nasa.summary('career')['quality_factor']:.2f} (NASA)"
        ca, ca_lbl = career_basis(head, cmp_nasa)
        L += [f"- Absorbed dose: {head.annual_mgy:.1f} mGy/yr",
              qf_line,
              f"- NASA career limit: {DOSE_LIMITS_MSV['career']:.0f} mSv, judged on "
              f"{ca_lbl}: {ca.annual_msv:.1f} mSv/yr "
              f"({ca.fraction_of('career') * 100:.0f}% used)",
              f"- **Verdict (NASA career): {ca.verdict('career')}** · "
              f"ESA {DOSE_LIMITS_MSV['esa_career']:.0f} mSv (ICRP Q): "
              f"{head.fraction_of('esa_career') * 100:.0f}% used, "
              f"{head.verdict('esa_career')}"]
        engine = "kernel" if thinwall is not None else "flood"
        band = systematic_band(spec.areal_density_gcm2(), engine,
                               crossover_gcm2=_job_xover(job))
        L.append(f"- Systematic band: {band_text(head.annual_msv, band)} "
                 f"(×{band['lo']:.2f}–{band['hi']:.2f}; separate from the ±, which is MC ⊕ φ)")
        for t in band["terms"]:
            how = (f"×{t['lo']:.2f}–{t['hi']:.2f}" if t["kind"] == "sym" or t["lo"] < 1
                   else f"+{_pct(t['hi'] - 1)} one-sided")
            L.append(f"  - {t['label']}: {how}"
                     + ("" if t["in_band"] else " — reported, not in band"))
        if head.provenance:
            L.append(f"- Provenance: `{provenance_str(head.provenance)}`")
        for f in headline_flags(spec.areal_density_gcm2(), engine,
                                head.quality_factor,
                                crossover_gcm2=_job_xover(job)):
            mark = "⚠ " if f["level"] in ("warn", "alert") else ""
            L.append(f"- {mark}{f['text']}")
        if thinwall is not None:
            L += [f"- Regime: thin-wall phantom-matched fold (wall < ~{_job_xover(job):.0f} g/cm², below "
                  "the flood-normalisation crossover — direct primary transmission, "
                  "not the wall-bred secondary field)"
                  + ("" if thinwall else
                     "  ⚠ mixed/uncalibrated wall — folded on the Al kernel, indicative only")]
        elif a_skin is not None:
            L += [f"- Regime: geometry-aware flood wall-lining (wall ≥ ~{_job_xover(job):.0f} g/cm², above "
                  "the thin-wall crossover). Conservative/safe-erring through the "
                  "~19–30 g/cm² band. Transport codes (e.g. OLTARIS/HZETRN vs "
                  "Geant4) differ by 20–30% for the same shield; that spread is in "
                  "the systematic band above. The kernel→flood hand-off at the gate "
                  "is the least-certain point of the sweep."]
        contrib = getattr(a_skin, "contributions", None) if a_skin else None
        if contrib:
            L += ["", "### Dose share by GCR ion"]
            for c in contrib:
                q = c.get("quality_factor")
                qtxt = f", Q={q:.1f}" if q else ""
                L.append(f"- {c['species']} ({c['group']}): "
                         f"{c['dose_fraction'] * 100:.0f}% of dose{qtxt}")
        L += [_stats_line(job), ""]

    if spe is not None:
        s = spe.summary("nasa_30day")
        skin_txt = (f"{spe.skin_mgy_eq:.0f} mGy-Eq "
                    f"({spe.skin_avg_fraction_of_limit() * 100:.1f}% of the 1500 "
                    "mGy-Eq 30-day skin limit)"
                    if spe.skin_mgy_eq is not None else "n/a")
        if spe.skin_max_mgy_eq is not None:
            ge = _skin_ge(spe)
            skin_max_lines = [
                f"- **{SKIN_MAX_LABEL} (judged vs the 1500 mGy-Eq 30-day skin "
                f"limit): {ge}{spe.skin_max_mgy_eq:.0f} mGy-Eq "
                f"({ge}{spe.skin_fraction_of_limit() * 100:.1f}%)"
                f"{_spe_pm(spe, 'skin_max')}** — {_spe_skin_note(spe)[0]}"]
        else:
            skin_max_lines = []
        L += ["## Gate 2 — solar particle event (acute)" if combined
              else "## Scenario — solar particle event (acute)",
              f"- Event: {spe.scenario_name}",
              f"- Event proton fluence (>30 MeV, free space): {spe.event_fluence_cm2:.1e} /cm²",
              f"- Event spectrum: {spe.spectrum_label or spe.spectrum}",
              f"- Event arrival: {spe.sky_label}",
              *([f"- Site horizon: {spe.horizon_label}"] if spe.horizon_label else []),
              f"- Fluence folded (10 MeV–20 GeV × sky): {spe.sim_fluence_cm2:.1e} /cm²",
              f"- **BFO event dose: {spe.event_msv:.0f} {spe.unit}{_spe_pm(spe)}** "
              "(RBE 1.5 × absorbed, 3–6 cm shell)",
              f"- Effective dose (event, NASA Q): "
              + (f"{spe.effective_msv:.0f} mSv" if spe.effective_msv is not None
                 else "n/a")
              + (f" — {spe_phantom_note('E')}" if spe.effective_msv is not None
                 else ""),
              *skin_max_lines,
              f"- Skin event dose, body average (RBE 1.5 × absorbed, 0–0.5 cm "
              f"shell): {skin_txt}"
              + (_spe_pm(spe, "skin_rbe")
                 + ("" if skin_max_lines else f" — {_spe_skin_note(spe)[0]}")
                 if spe.skin_mgy_eq is not None else ""),
              f"- Skin event dose-equivalent (NASA Q, reference): "
              + (f"{spe.skin_msv:.0f} mSv" if spe.skin_msv is not None else "n/a"),
              f"- Absorbed dose (BFO): {spe.event_mgy:.2f} mGy",
              f"- RBE (BFO, NCRP-132 proton): {s['quality_factor']:.2f}",
              f"- 30-day BFO limit: {s['limit_mSv']:.0f} {spe.unit} "
              f"({s['fraction_of_limit'] * 100:.1f}% used)",
              f"- **Verdict: {s['verdict']}**",
              f"- Spectrum-fit uncertainty (K2021, per-GLE dose-weighted, GLEs "
              f"linear): "
              + (f"±{_pct(spe.spectrum_uncert)} BFO"
                 + (f" / ±{_pct(spe.skin_spectrum_uncert)} skin"
                    if spe.skin_spectrum_uncert else "")
                 + (f"; dose share below the 30 MeV fit range "
                    f"{(spe.below_fit_fraction or 0):.1%} BFO / "
                    f"{(spe.skin_below_fit_fraction or 0):.1%} skin")
                 if spe.spectrum_uncert else "n/a (legacy King spectrum)"),
              f"- MC error (kernel statistics only): "
              + _pm(spe.rel_err, sep="±", unknown="n/a"),
              "- Not in the ±: regolith floor albedo (kernel is a shell in vacuum), "
              "phantom size (20 cm ICRP-depth-organ phantom: E ×0.84–1.10, "
              "BFO ×0.80–0.92, skin ×0.87–0.98, measured), most-exposed skin below "
              "10 MeV where flagged ≥, sky-fraction choice",
              f"- Method: depth-resolved response-kernel fold (variance-reduced)"
              + (f"  ⚠ {spe.validity_note}" if spe.validity_note else "")]

    return "\n".join(L)


@app.callback(
    Output("download-design", "data"),
    Input("save-design", "n_clicks"),
    State("shape", "value"), State("inner-r", "value"),
    State({"type": "layer-mat", "index": ALL}, "value"),
    State({"type": "layer-mat", "index": ALL}, "id"),
    State({"type": "layer-thk", "index": ALL}, "value"),
    State("active-rows", "data"),
    State("length-slider", "value"),
    State("burial-slider", "value"),
    State("regolith-site", "value"),
    State("phi-select", "value"), State("orbit-select", "value"),
    State("horizon-select", "value"), State("spe-select", "value"),
    State("spe-sky", "value"), State("scenario", "value"),
    prevent_initial_call=True)
def _save_design(n, shape, inner_r, mats, ids, thks, active, length, burial, site,
                 phi=None, orbit=None, horizon=None, spe=None, sky=None, scenario=None):
    layers = _layers_from_components(mats, ids, thks, active)
    if _layer_problem(layers, shape):
        return no_update              # an unusable wall must not be saved as another
    spec = spec_from_inputs("habitat", shape, inner_r, layers, length, burial, site)
    data = spec.to_dict()
    # Evaluation settings ride along; HabitatSpec.from_dict ignores the extra key.
    data["gui"] = dict(preset="eva" if shape == "eva" else None, phi=phi, orbit=orbit,
                       horizon=horizon, spe=spe, sky=sky, scenario=scenario)
    return dict(content=json.dumps(data, indent=2), filename=f"{spec.name}.json")


# saved key -> the values its selector accepts
_SETTING_CHOICES = {
    "phi": lambda: [p[0] for p in PHI_PRESETS],
    "orbit": lambda: [p[0] for p in ORBIT_PRESETS],
    "horizon": lambda: [p[0] for p in HORIZON_PRESETS],
    "spe": lambda: [p[0] for p in SPE_PRESETS],
    "sky": lambda: [p[0] for p in SPE_SKY_PRESETS],
    "scenario": lambda: ["gcr", "spe", "both"],
}


def _loaded_settings(gui: dict) -> list:
    """Selector values from a design file; missing or unknown ones leave the
    current selection alone."""
    return [gui[k] if gui.get(k) in ok() else no_update
            for k, ok in _SETTING_CHOICES.items()]


@app.callback(
    Output("download-report", "data"),
    Output("design-file-note", "children", allow_duplicate=True),
    Input("save-report", "n_clicks"),
    State("report-store", "data"),
    prevent_initial_call=True)
def _save_report(n, report):
    if not report:
        return no_update, "Evaluate a design first — no results to report yet."
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M")
    return dict(content=report, filename=f"radiation-report-{stamp}.md"), ""


@app.callback(Output("regolith-example", "children"), Input("regolith-site", "value"))
def _regolith_example(site):
    """Example sites for the chosen regolith type, under the dropdown (kept out of
    the option labels so the dropdown stays short)."""
    return SITE_EXAMPLES.get(site, "")


# Import is a ONE-SHOT bulk set triggered by a file upload (never by a keystroke),
# so writing the layer widgets' values here is safe under the controlled-input
# rule that forbids fighting live typing. We fill the fixed pool innermost-first
# and set active-rows to match; unused slots keep a placeholder value but stay
# hidden. shape/inner-r are plain single outputs.
@app.callback(
    Output("shape", "value"), Output("inner-r", "value"),
    Output("length-slider", "value"),
    Output("burial-slider", "value"),
    Output("regolith-site", "value"),
    Output("active-rows", "data", allow_duplicate=True),
    Output({"type": "layer-mat", "index": ALL}, "value"),
    Output({"type": "layer-thk", "index": ALL}, "value"),
    Output("design-file-note", "children"),
    Output("phi-select", "value"), Output("orbit-select", "value"),
    Output("horizon-select", "value"), Output("spe-select", "value"),
    Output("spe-sky", "value"), Output("scenario", "value"),
    Input("load-design", "contents"),
    prevent_initial_call=True)
def _load_design(contents):
    if not contents:
        return (no_update,) * 15
    try:
        _, b64 = contents.split(",", 1)
        text = base64.b64decode(b64).decode("utf-8")
        spec = HabitatSpec.from_json(text)
        gui = json.loads(text).get("gui")
        gui = gui if isinstance(gui, dict) else {}
    except Exception as exc:
        return (no_update, no_update, no_update, no_update, no_update, no_update,
                no_update, no_update,
                html.Span(f"Load failed: {str(exc)[-120:]}", style={"color": ACCENT}),
                *[no_update] * 6)

    walls = spec.walls[:MAX_LAYERS]
    mats = [(walls[i].material if i < len(walls) else "aluminium")
            for i in range(MAX_LAYERS)]
    thks = [(f"{walls[i].thickness_cm * 10:g}" if i < len(walls) else "0")
            for i in range(MAX_LAYERS)]
    active = list(range(len(walls)))
    # Reflect the loaded axial length on the slider (clamped to its range); the
    # field itself stays hidden for a dome. effective_height_cm resolves the
    # radius-driven default when the saved design left height_cm unset.
    length = max(2.0, min(12.0, spec.effective_height_cm / 100.0))
    # Reflect the loaded overburden on the burial slider (clamped to its range);
    # the field itself stays hidden for a non-buried shape.
    burial = max(0.1, min(5.0, spec.burial_depth_cm / 100.0))
    radius = max(INNER_R_MIN_M, min(INNER_R_MAX_M, spec.inner_radius_cm / 100.0))
    eva = gui.get("preset") == "eva"
    changed = []
    if not eva:
        if abs(radius * 100 - spec.inner_radius_cm) > 0.5:
            changed.append(f"radius {spec.inner_radius_cm / 100:g} → {radius:g} m")
        if spec.shape != "dome" and abs(length * 100 - spec.effective_height_cm) > 0.5:
            changed.append(f"length {spec.effective_height_cm / 100:g} → {length:g} m")
        if spec.shape == "buried" and abs(burial * 100 - spec.burial_depth_cm) > 0.5:
            changed.append(f"burial {spec.burial_depth_cm / 100:g} → {burial:g} m")
        if len(spec.walls) > MAX_LAYERS:
            changed.append(f"only the inner {MAX_LAYERS} of {len(spec.walls)} "
                           "layers kept")
    if changed:
        note = html.Span(f"⚠ Loaded '{spec.name}' with changes to fit the editor: "
                         + "; ".join(changed) + ".", style={"color": "#d29922"})
    else:
        note = html.Span(f"Loaded '{spec.name}'.", style={"color": "#3fb950"})
    # A design file without a saved location is a surface design; a surface-only
    # shape must not land in an orbit session that does not offer it.
    if "orbit" not in gui and spec.shape not in ORBIT_SHAPE_LABELS:
        gui = dict(gui, orbit="surface")
    return ("eva" if eva else spec.shape, radius, length, burial,
            spec.regolith_site, active, mats, thks, note, *_loaded_settings(gui))


def main_entry():
    app.run(debug=False, host="127.0.0.1", port=8050)


if __name__ == "__main__":
    main_entry()
