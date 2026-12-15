"""HabitatSpec — the single contract between the GUI and the TOPAS backend.

A student's design (shape, size, wall layers, materials) is captured here as a
plain dataclass. Every evaluation engine (analytical preview, full TOPAS run)
consumes a HabitatSpec; the GUI only ever produces one. Keeping this the sole
boundary is what lets the front end and the simulation back end evolve
independently.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from typing import Optional

# ----------------------------------------------------------------------
# Material library
# ----------------------------------------------------------------------
# Maps a friendly GUI label -> (TOPAS material name, density g/cm3, hex colour).
# Density is carried here so we can compute habitat mass (the dose-vs-mass
# trade-off is the pedagogical core of the workshop) without a TOPAS run.
# "regolith" reuses the LunarReg178 material defined in lunar_environment.txt.
MATERIALS: dict[str, dict] = {
    "aluminium":    {"topas": "G4_Al",            "density": 2.70, "colour": "#9aa7b3"},
    "polyethylene": {"topas": "G4_POLYETHYLENE",  "density": 0.94, "colour": "#d9e3a0"},
    "water":        {"topas": "G4_WATER",         "density": 1.00, "colour": "#6fb3ff"},
    "concrete":     {"topas": "G4_CONCRETE",      "density": 2.30, "colour": "#b0b0a0"},
    "regolith":     {"topas": "LunarReg178",      "density": 1.78, "colour": "#8a6a4a"},
    "titanium":     {"topas": "G4_Ti",            "density": 4.51, "colour": "#c0c4c8"},
    # NIST built-in Fe-Cr-Ni stainless (G4_STAINLESS-STEEL, rho 8.0). Dense, so a
    # useful high-mass foil for the dose-vs-mass trade-off; no custom TOPAS
    # definition needed (Geant4 resolves the NIST name directly).
    "stainless_steel": {"topas": "G4_STAINLESS-STEEL", "density": 8.00, "colour": "#7f8792"},
    # EVA pressure-garment layers (see lunar_environment.txt). Densities MUST
    # match the TOPAS materials there so areal density and transport agree. These
    # are NOT offered as free-standing wall materials -- they are consumed only by
    # the fixed EVA-suit preset (see eva_suit_spec / SUIT_MATERIALS below), which
    # sits below the tool's validated shielding regime, so the GUI raises an
    # explicit EVA warning whenever either is present.
    "lcvg":         {"topas": "LCVG",             "density": 0.5133, "colour": "#7fd0e8"},
    "evasuit":      {"topas": "EVASuit",          "density": 0.252,  "colour": "#e8b04a"},
}

SHAPES = ("dome", "cylinder", "quonset", "buried")

# Scorer volumes that geometry.py places INSIDE the wall, as siblings of the phantom
# in World (Geant4 does not check sibling overlaps, so an overlap would silently
# corrupt the phantom and gauge tallies). The innermost face is the InnerShell air
# fluence gauge at r = inner - 5 cm (CrewSkin lining is r = [inner-2, inner]); the
# flat-roof / bulkhead water discs are 2 cm thick, flush under the inner face.
# test_spec_phantom_clearance checks these against the emitted geometry.
INNER_SCORER_CLEARANCE_CM = 5.0
ROOF_LINING_CM = 2.0

# ----------------------------------------------------------------------
# Regolith site: which lunar terrain the surface/overburden regolith is.
# ----------------------------------------------------------------------
# A composition-only choice (density profile is identical between sites,
# see lunar_environment.txt / paper/regolith_composition.py). "mare" is the
# DEFAULT -- every shipped anchor (OLTARIS/LND/CRaTER) is mare-surface, so
# leaving this unset reproduces all existing results exactly. Each site maps
# to the three TOPAS material names for the REDMoon density layers; bridge
# writes these into the run file's Ge/RegolithMat/Layer* selectors and both
# the environment slabs and any buried berm/overburden link to them.
REGOLITH_SITES = ("mare", "highland")
_REGOLITH_MATERIALS: dict[str, tuple[str, str, str]] = {
    "mare":     ("LunarReg176",  "LunarReg211",  "LunarReg178"),
    "highland": ("LunarHigh176", "LunarHigh211", "LunarHigh178"),
}


def regolith_layer_materials(site: str) -> tuple[str, str, str]:
    """The (Layer1, Layer2, Layer3) TOPAS material names for a site."""
    try:
        return _REGOLITH_MATERIALS[site]
    except KeyError:
        raise ValueError(
            f"unknown regolith_site {site!r}; choose from {REGOLITH_SITES}")


def wall_topas_material(material: str, site: str) -> str:
    """TOPAS material name for an engineered WALL layer.

    Identical to MATERIALS[material]["topas"] for every built-in material, with
    one exception: a "regolith" wall is in-situ construction (sandbags / sintered
    ISRU block) made from the LOCAL soil, so it follows the surrounding-terrain
    choice rather than a fixed composition -- a highland site builds highland
    blocks, not mare basalt. Both resolve to the 1.78 g/cm3 layer (LunarReg178 /
    LunarHigh178), so MATERIALS["regolith"]["density"] still holds and the swap is
    mass-neutral (no areal-density move, no anchor/CAL shift).
    """
    if material == "regolith":
        return regolith_layer_materials(site)[2]
    return MATERIALS[material]["topas"]

# The two EVA pressure-garment layers above are preset-only: the GUI hides them
# from the free wall-material dropdown and drives them solely through the fixed
# EVA-suit shape. Anything in this set triggers the indicative-regime warning.
SUIT_MATERIALS = ("lcvg", "evasuit")


@dataclass
class WallLayer:
    """One concentric shielding layer. Order in HabitatSpec.walls is
    innermost-first, so layer 0 is against the habitable volume."""
    material: str = "aluminium"
    thickness_cm: float = 5.0

    def validate(self) -> None:
        if self.material not in MATERIALS:
            raise ValueError(
                f"unknown material {self.material!r}; "
                f"choose from {sorted(MATERIALS)}")
        if self.thickness_cm <= 0:
            raise ValueError("wall thickness must be > 0 cm")


@dataclass
class HabitatSpec:
    """A complete, self-contained description of a student's habitat design."""
    name: str = "habitat"
    shape: str = "dome"                      # dome | cylinder | quonset | buried
    inner_radius_cm: float = 400.0           # interior radius
    height_cm: Optional[float] = None        # axial length (cylinder/quonset/buried); None = use radius
    walls: list[WallLayer] = field(default_factory=lambda: [WallLayer()])
    # Regolith overburden ABOVE the engineered ceiling (buried shape only). The
    # vertical cylinder is sunk into the surface: sides and floor are native
    # regolith, only the flat ceiling takes the user's wall stack, and this depth
    # of loose regolith is heaped on top of that ceiling. Deeper -> more shielding.
    burial_depth_cm: float = 100.0
    phantom_radius_cm: float = 20.0          # tissue-equivalent crew proxy
    # Height of the phantom CENTRE above the floor (z=0). A standing adult's
    # trunk/BFO centre, which is what the dose limits are written against. Fixed,
    # NOT scaled with the habitat: crew do not get taller in a bigger dome.
    crew_height_cm: float = 100.0
    # Lunar terrain whose regolith surrounds/overburdens the habitat. Composition
    # only (mare basalt vs feldspathic highland); density is identical, so this
    # never changes habitat mass or areal density. "mare" reproduces every
    # existing anchor. See REGOLITH_SITES / lunar_environment.txt.
    regolith_site: str = "mare"

    # ---- validation -------------------------------------------------
    def validate(self) -> None:
        if self.shape not in SHAPES:
            raise ValueError(f"shape must be one of {SHAPES}, got {self.shape!r}")
        if self.regolith_site not in REGOLITH_SITES:
            raise ValueError(
                f"regolith_site must be one of {REGOLITH_SITES}, "
                f"got {self.regolith_site!r}")
        if self.inner_radius_cm <= 0:
            raise ValueError("inner_radius_cm must be > 0")
        if not self.walls:
            raise ValueError("a habitat needs at least one wall layer")
        for w in self.walls:
            w.validate()
        if self.phantom_radius_cm >= self.inner_radius_cm:
            raise ValueError("phantom must fit inside the habitat")
        # The phantom sits OFF the origin, so "radius < inner_radius" is not
        # sufficient -- check the lifted sphere actually clears floor and shell.
        if self.crew_height_cm - self.phantom_radius_cm < 0:
            raise ValueError("crew phantom would sink below the floor: "
                             f"crew_height_cm ({self.crew_height_cm:g}) must be "
                             f">= phantom_radius_cm ({self.phantom_radius_cm:g})")
        if self.shape == "buried" and self.burial_depth_cm <= 0:
            raise ValueError("burial_depth_cm must be > 0 for a buried habitat")
        # Clear the in-wall scorer volumes, not just the wall (see
        # INNER_SCORER_CLEARANCE_CM): the phantom is on the axis, so its radial
        # reach is phantom_radius_cm for barrels and crew_height+radius for the
        # dome / quonset circular section centred on the floor origin.
        r_free = self.inner_radius_cm - INNER_SCORER_CLEARANCE_CM
        if self.shape in ("cylinder", "buried"):
            # flat roof lined by the 2 cm CrewRoof disc; the barrel is the radial limit
            headroom = self.effective_height_cm - ROOF_LINING_CM
            if self.phantom_radius_cm > r_free:
                raise ValueError(
                    f"crew phantom radius {self.phantom_radius_cm:g} cm overlaps the "
                    f"inner fluence gauge (r >= {r_free:g} cm). Increase the habitat "
                    "radius or shrink the phantom.")
        else:
            headroom = r_free
        if self.shape == "quonset":
            # bulkhead water discs: inner face at +/-(half-length - 2 cm)
            if self.phantom_radius_cm > self.effective_height_cm / 2.0 - ROOF_LINING_CM:
                raise ValueError("crew phantom overlaps the quonset end-wall lining: "
                                 "lengthen the habitat or shrink the phantom.")
        if self.crew_height_cm + self.phantom_radius_cm > headroom:
            raise ValueError(
                f"crew phantom does not fit: centre {self.crew_height_cm:g} cm + "
                f"radius {self.phantom_radius_cm:g} cm exceeds the {headroom:g} cm "
                "free interior (inside the wall-lining scorers). Increase the habitat "
                "size or lower crew_height_cm.")

    # ---- derived geometry ------------------------------------------
    @property
    def safe_name(self) -> str:
        """Filesystem/TOPAS-safe form of `name`, for run directories and the
        generated run.txt. `name` is free text -- it can arrive from an imported
        design file carrying spaces, slashes, punctuation, or (worst) a newline,
        any of which would crash tempfile.mkdtemp or corrupt the parameter file.
        Use this anywhere the name becomes a path segment or a .txt token; keep
        `name` for anything the user reads."""
        s = re.sub(r"[^A-Za-z0-9._-]+", "_", (self.name or "").strip())
        s = s.strip("._")[:48]
        return s or "habitat"

    @property
    def total_wall_cm(self) -> float:
        return sum(w.thickness_cm for w in self.walls)

    @property
    def outer_radius_cm(self) -> float:
        return self.inner_radius_cm + self.total_wall_cm

    @property
    def effective_height_cm(self) -> float:
        if self.height_cm is not None:
            return self.height_cm
        if self.shape == "quonset":
            # a half-cylinder should read as a *lying* cylinder -- clearly longer
            # than its diameter (2*r), not a stubby hut. Cap the length so the
            # ends stay well inside the ~9 m GCR source dome (uniform flux).
            return min(self.inner_radius_cm * 3.0, 1200.0)
        return self.inner_radius_cm

    def layer_radii_cm(self) -> list[tuple[float, float]]:
        """(inner, outer) radius of each wall layer, innermost first."""
        r = self.inner_radius_cm
        out = []
        for w in self.walls:
            out.append((r, r + w.thickness_cm))
            r += w.thickness_cm
        return out

    # ---- areal density: the primary shielding figure of merit -------
    def areal_density_gcm2(self) -> float:
        """Total mass per unit frontal area through the wall stack (g/cm^2).
        This is what GCR dose-depth attenuation actually scales with, so it
        is the right quantity to label designs by and to key any cache on.
        For a buried habitat the regolith overburden heaped on the ceiling
        adds to the engineered-wall column (it is the dominant shield)."""
        wall = sum(MATERIALS[w.material]["density"] * w.thickness_cm for w in self.walls)
        if self.shape == "buried":
            wall += MATERIALS["regolith"]["density"] * self.burial_depth_cm
        return wall

    # ---- mass estimate (for the dose-vs-mass trade-off) -------------
    def shell_mass_kg(self, orbit: bool = False) -> float:
        """Mass of the wall stack only (crude shell-volume estimate, kg).
        Dome = hemispherical shell; cylinder/quonset = barrel + caps approx.
        orbit=True: the closed free-flying module (geometry orbit builders) --
        the dome becomes a full sphere (x2) and the cylinder gains a floor that
        mirrors its roof (one more cap term)."""
        import math
        mass = 0.0
        h = self.effective_height_cm
        if self.shape == "buried":
            # Only the engineered ceiling is launched mass -- the regolith sides,
            # floor and overburden are in situ and cost nothing to lift. Ceiling is
            # a flat disc stack spanning the full interior radius (r <= inner).
            for w in self.walls:
                rho = MATERIALS[w.material]["density"]
                mass += rho * math.pi * self.inner_radius_cm**2 * w.thickness_cm
            return mass / 1000.0
        for (ri, ro), w in zip(self.layer_radii_cm(), self.walls):
            rho = MATERIALS[w.material]["density"]          # g/cm^3
            cap = (2.0 / 3.0) * math.pi * (ro**3 - ri**3)
            if self.shape == "dome":
                vol = cap * (2.0 if orbit else 1.0)          # half (orbit: full) sphere shell
            elif self.shape == "cylinder":
                vol = math.pi * (ro**2 - ri**2) * h + cap * (2.0 if orbit else 1.0)
            else:  # quonset: half-cylinder arch + two semicircular end walls
                vol = 0.5 * math.pi * (ro**2 - ri**2) * h + (2.0/3.0)*math.pi*(ro**3 - ri**3)
            mass += rho * vol            # g
        return mass / 1000.0             # -> kg

    def copy(self, **changes) -> "HabitatSpec":
        return replace(self, **changes)

    # ---- serialisation (design save / load) -------------------------
    # A design is one plain dict so it round-trips through JSON with no custom
    # decoder
    SCHEMA_VERSION = 1

    def to_dict(self) -> dict:
        return {
            "schema": self.SCHEMA_VERSION,
            "name": self.name,
            "shape": self.shape,
            "inner_radius_cm": self.inner_radius_cm,
            "height_cm": self.height_cm,
            "burial_depth_cm": self.burial_depth_cm,
            "phantom_radius_cm": self.phantom_radius_cm,
            "crew_height_cm": self.crew_height_cm,
            "regolith_site": self.regolith_site,
            "walls": [{"material": w.material, "thickness_cm": w.thickness_cm}
                      for w in self.walls],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict) -> "HabitatSpec":
        if not isinstance(data, dict):
            raise ValueError("design file must be a JSON object")
        walls = [WallLayer(material=w.get("material", "aluminium"),
                           thickness_cm=float(w.get("thickness_cm", 0.0)))
                 for w in data.get("walls", [])]
        if not walls:
            raise ValueError("design file has no wall layers")
        spec = cls(
            name=str(data.get("name", "habitat")),
            shape=str(data.get("shape", "dome")),
            inner_radius_cm=float(data.get("inner_radius_cm", 400.0)),
            height_cm=(None if data.get("height_cm") is None
                       else float(data["height_cm"])),
            burial_depth_cm=float(data.get("burial_depth_cm", 100.0)),
            walls=walls,
            phantom_radius_cm=float(data.get("phantom_radius_cm", 20.0)),
            crew_height_cm=float(data.get("crew_height_cm", 100.0)),
            regolith_site=str(data.get("regolith_site", "mare")),
        )
        spec.validate()
        return spec

    @classmethod
    def from_json(cls, text: str) -> "HabitatSpec":
        return cls.from_dict(json.loads(text))


def eva_suit_spec(name: str = "eva") -> HabitatSpec:
    """A single crew member on an EVA, modelled as a fixed human-sized cylinder
    wearing the two-layer pressure garment: the LCVG against the skin, then the
    outer suit laminate. Geometry and wall are fixed -- the GUI exposes this as a
    one-click shape with no further selection. Total areal density ~0.28 g/cm^2
    sits far below the tool's validated thick-shield regime, so the result is
    INDICATIVE only (the GUI shows an EVA warning whenever a suit layer is used).

    Stored as shape='cylinder' so the whole geometry/scoring/fold pipeline treats
    it as an ordinary (small) barrel; 'EVA' is purely the GUI-side preset."""
    return HabitatSpec(
        name=name or "eva",
        shape="cylinder",
        inner_radius_cm=25.0,      # ~50 cm across: a standing adult torso
        height_cm=175.0,           # standing height
        walls=[WallLayer("lcvg", 0.3),      # 3 mm inner liquid-cooling garment
               WallLayer("evasuit", 0.5)],  # 5 mm outer pressure-suit laminate
        phantom_radius_cm=15.0,    # crew proxy inside the suit
        crew_height_cm=100.0,      # torso / BFO centre above the floor
    )


def default_spec() -> HabitatSpec:
    """The dome design the GUI opens on (mirrors lunar_habitat.txt)."""
    return HabitatSpec(
        name="dome_default",
        shape="dome",
        inner_radius_cm=400.0,
        walls=[WallLayer("polyethylene", 5.0)],
    )
