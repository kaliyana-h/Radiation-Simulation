"""Headless particle-cascade visualisation for lunar-habitat designs.

The live OpenGL/Qt viewers are unusable on WSL2 (GLX context creation fails on
WSLg; Qt segfaults). Instead we capture particle crossings with TOPAS's built-in
PhaseSpace scorer on a set of concentric tracking shells, reconstruct each track
as a polyline (grouped by event+track, ordered by time of flight), and draw the habitat +
tracks with Plotly. The result is an interactive HTML file the student opens in a
browser -- no X server, no Qt, no rebuild -- and the same figure embeds in the
Dash GUI.

The primaries come from the SAME inward sky source the dose runs use
(make_source.gcr_block: an upper hemisphere of parallel-ray discs aimed at the
habitat, solid-angle ring weights, optional site horizon), here with GCR protons
only and a disc sized to the habitat so most of the few drawn rays hit it.

Pipeline:  spec -> build_cascade_run -> TOPAS (headless) -> ps_*.phsp
           -> load_tracks -> build_figure -> HTML / Dash.
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import importlib.util
from glob import glob
from pathlib import Path
from dataclasses import dataclass, field

# PDG -> (family label, colour).  Neutrinos are dropped (invisible, clutter).
_PDG = {
    2212: ("proton", "#e8443a"),
    2112: ("neutron", "#39b54a"),
    22:   ("gamma", "#f2c500"),
    11:   ("e-", "#2bb8d6"),
    -11:  ("e+", "#d23bd2"),
    211:  ("pi+", "#ff8c00"),
    -211: ("pi-", "#ff8c00"),
    111:  ("pi0", "#ff8c00"),
    13:   ("mu-", "#9b8cff"),
    -13:  ("mu+", "#9b8cff"),
}
_NEUTRINOS = {12, -12, 14, -14, 16, -16}


def _classify(pdg: int) -> tuple[str, str]:
    if pdg in _PDG:
        return _PDG[pdg]
    if pdg > 1_000_000_000:            # nuclear ion code 100ZZZAAAI
        return ("ion", "#3a6ee8")
    return ("other", "#888888")


@dataclass
class Track:
    particle: str
    colour: str
    pdg: int
    parent: int
    energy0: float                      # KE [MeV] at the first crossing
    pts: list = field(default_factory=list)   # [(x, y, z, r)] in flight order


# 0-based column of each optional field, keyed by the .header label. Without a
# header we assume the pre-TOF layout (Event/Track/Parent at 10/11/12).
_OPTIONAL_COLS = {"Time of Flight": "tof", "Event ID": "event",
                  "Track ID": "track", "Parent ID": "parent"}
_LEGACY_COLS = {"event": 10, "track": 11, "parent": 12}


def phsp_columns(path) -> dict:
    """Optional-column positions from the TOPAS .header next to an ASCII phsp.

    TOPAS documents WHICH optional columns exist but not their order, so read the
    header TOPAS writes (" 11: Time of Flight [ns]" ...) instead of hard-coding
    it. Falls back to the Event/Track/Parent-only layout when there is no header."""
    hdr = Path(path).with_suffix(".header")
    cols = {}
    try:
        text = hdr.read_text()
    except OSError:
        return dict(_LEGACY_COLS)
    for line in text.splitlines():
        num, _, label = line.strip().partition(":")
        if not num.isdigit():
            continue
        for key, name in _OPTIONAL_COLS.items():
            if label.strip().startswith(key):
                cols[name] = int(num) - 1
    return cols if {"event", "track", "parent"} <= cols.keys() else dict(_LEGACY_COLS)


def parse_phsp(path: Path):
    """Yield (x, y, z, energy, pdg, event, track, parent, tof) from a TOPAS ASCII
    phsp; tof [ns] is None when the file has no Time-of-Flight column."""
    cols = phsp_columns(path)
    need = max(cols.values()) + 1
    it = cols.get("tof")
    ie, itr, ip = cols["event"], cols["track"], cols["parent"]
    with open(path) as fh:
        for line in fh:
            c = line.split()
            if len(c) < need:
                continue
            try:
                x, y, z = float(c[0]), float(c[1]), float(c[2])
                energy = float(c[5])
                pdg = int(c[7])
                event, track, parent = int(c[ie]), int(c[itr]), int(c[ip])
                tof = float(c[it]) if it is not None else None
            except ValueError:
                continue
            yield x, y, z, energy, pdg, event, track, parent, tof


def load_tracks(run_dir, pattern="ps_*.phsp",
                min_energy_mev: float = 1.0,
                drop_neutrinos: bool = True) -> list[Track]:
    """Merge every phsp in run_dir into reconstructed Track polylines.

    Track IDs are unique within a Geant4 event and TOPAS fires one primary from
    every source in the same event (measured: two Beam sources -> event 0 holds
    both, TrackIDs 1 and 2), so (event, track) identifies a track even with the
    40-disc sky source. Points are ordered by time of flight: an inward slant ray
    crosses a hemisphere shell twice (in and out), so radius is no order. Files
    without a TOF column fall back to the old outside-in radius order."""
    run_dir = Path(run_dir)
    raw: dict[tuple[int, int], dict] = {}
    for f in sorted(glob(str(run_dir / pattern))):
        for x, y, z, energy, pdg, event, track, parent, tof in parse_phsp(f):
            if drop_neutrinos and pdg in _NEUTRINOS:
                continue
            key = (event, track)
            r = math.sqrt(x * x + y * y + z * z)
            d = raw.setdefault(key, {"pdg": pdg, "parent": parent, "pts": []})
            d["pts"].append((x, y, z, r, energy, tof))

    tracks: list[Track] = []
    for (event, track), d in raw.items():
        if all(p[5] is not None for p in d["pts"]):
            pts = sorted(d["pts"], key=lambda p: p[5])  # flight order
        else:
            pts = sorted(d["pts"], key=lambda p: -p[3])  # legacy: outside-in
        # a layer interface is scored by both layers' AnySurface: drop the twin
        pts = [p for i, p in enumerate(pts) if i == 0 or p[:3] != pts[i - 1][:3]]
        e0 = pts[0][4]                                  # energy at first crossing
        if e0 < min_energy_mev:
            continue
        label, colour = _classify(d["pdg"])
        tracks.append(Track(
            particle=label, colour=colour, pdg=d["pdg"], parent=d["parent"],
            energy0=e0, pts=[(x, y, z, r) for (x, y, z, r, _e, _t) in pts]))
    return tracks


def _rgba(hex_colour: str, alpha: float) -> str:
    """'#rrggbb' -> 'rgba(r,g,b,alpha)' for translucent Plotly lines."""
    h = hex_colour.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _polyline(tracks):
    """Concatenate tracks into one x/y/z polyline list with None breaks."""
    xs, ys, zs = [], [], []
    for t in tracks:
        if len(t.pts) < 2:
            continue
        for (x, y, z, _r) in t.pts:
            xs.append(x); ys.append(y); zs.append(z)
        xs.append(None); ys.append(None); zs.append(None)
    return xs, ys, zs


# primaries = GCR rays from the inward sky (ParentID 0); secondaries = shower born in walls or ground
_PRIMARY_HEX = "#ff5544"
_SECONDARY_HEX = "#5aa9e6"


def build_figure(run_dir, spec=None, max_tracks: int = 4000,
                 title: str | None = None, colour_by: str = "family",
                 show: str = "all", orbit: bool = False):
    """Plotly 3-D figure: habitat wall shells (in the design's shape) +
    reconstructed particle tracks. orbit=True draws the closed module (sphere, or
    cylinder with its floor) and no regolith planes.

    colour_by : "family" colours by particle type (proton/neutron/...), with
                primaries drawn bold/solid and secondaries thin/translucent.
                "origin" colours by where the track came from -- red = sky
                GCR primary, blue = secondary created in the shielding.
    show      : "all" | "primary" | "secondary" -- which tracks to draw.
    """
    import plotly.graph_objects as go

    tracks = load_tracks(run_dir)
    # draw longest / most-energetic tracks first if we have to cap
    tracks.sort(key=lambda t: (len(t.pts), t.energy0), reverse=True)
    tracks = tracks[:max_tracks]
    if show == "primary":
        tracks = [t for t in tracks if t.parent == 0]
    elif show == "secondary":
        tracks = [t for t in tracks if t.parent != 0]

    fig = go.Figure()

    # --- habitat walls as translucent shells in the design's own shape ---
    if spec is not None:
        _add_habitat(fig, go, spec, orbit)
        # phantom marker at crew height (matches geometry.py)
        cz = spec.crew_height_cm
        fig.add_trace(go.Scatter3d(
            x=[0], y=[0], z=[cz], mode="markers",
            marker=dict(size=11, color="#ffd23f", symbol="circle"),
            name="crew phantom", hoverinfo="name"))

    is_primary = lambda t: t.parent == 0

    if colour_by == "origin":
        # two legend entries: incoming GCR vs shielding-born secondaries
        groups = [("GCR primary (from sky)", _PRIMARY_HEX, 5, 1.0,
                   [t for t in tracks if is_primary(t)]),
                  ("secondary (born in the module walls)" if orbit else
                   "secondary (born in shield or ground)", _SECONDARY_HEX, 1, 0.4,
                   [t for t in tracks if not is_primary(t)])]
        for name, hexc, width, alpha, grp in groups:
            if not grp:
                continue
            x, y, z = _polyline(grp)
            fig.add_trace(go.Scatter3d(
                x=x, y=y, z=z, mode="lines",
                line=dict(color=_rgba(hexc, alpha), width=width),
                name=name, connectgaps=False))
    else:
        # colour by particle family; primaries bold/solid, secondaries thin/faint.
        # one legend entry per family (legendgroup keeps the two styles linked).
        order = ["proton", "neutron", "gamma", "e-", "e+", "pi+", "pi-",
                 "mu-", "mu+", "ion", "other"]
        fams = sorted({t.particle for t in tracks},
                      key=lambda f: order.index(f) if f in order else 99)
        for fam in fams:
            fam_tracks = [t for t in tracks if t.particle == fam]
            colour = fam_tracks[0].colour
            prim = [t for t in fam_tracks if is_primary(t)]
            sec = [t for t in fam_tracks if not is_primary(t)]
            shown_legend = False
            # secondaries first (thin/faint), then primaries on top (bold/solid)
            for grp, width, alpha in ((sec, 1, 0.35), (prim, 5, 1.0)):
                if not grp:
                    continue
                x, y, z = _polyline(grp)
                fig.add_trace(go.Scatter3d(
                    x=x, y=y, z=z, mode="lines",
                    line=dict(color=_rgba(colour, alpha), width=width),
                    name=fam, legendgroup=fam,
                    showlegend=not shown_legend, connectgaps=False))
                shown_legend = True

    # view box sized to the design's real extent (a 6 m module must fit, not
    # just its 2 m radius); dome views are unchanged (1.15 x outer radius)
    if spec is not None:
        xy_half, zbot, ztop = _habitat_extent(spec, orbit)
    else:
        xy_half, zbot, ztop = 435.0, (-435.0 if orbit else 0.0), 435.0
    margin = 0.15 * max(xy_half, ztop)
    rng = xy_half + margin
    floor = zbot - margin if orbit else -_GROUND_VIEW_FRAC * rng
    for z, name in (() if orbit else _REGOLITH_PLANES):
        if z >= floor:
            _add_ground_plane(fig, go, z, rng, name)
    # without these Plotly's default template paints pale axis walls, which wash
    # out the translucent shell on the dark page
    axis = dict(showbackground=False, gridcolor="#33363c", zerolinecolor="#4a4e55")
    fig.update_layout(
        title=title or "Habitat radiation cascade (GCR primaries + secondaries)",
        scene=dict(
            xaxis=dict(title="x [cm]", range=[-rng, rng], **axis),
            yaxis=dict(title="y [cm]", range=[-rng, rng], **axis),
            zaxis=dict(title="z [cm]", range=[floor, ztop + margin], **axis),
            # true proportions of the view box. NOT aspectmode="data": that sizes
            # the box from the tracks, which run metres outside it, and squashed
            # the EVA suit to a drum
            aspectmode="manual",
            aspectratio=_aspect_ratio(2 * rng, 2 * rng, ztop + margin - floor),
            camera=dict(eye=dict(x=1.7, y=1.7, z=1.1)),  # pulled back so it fits
            bgcolor="#0d0d0f"),
        paper_bgcolor="#0d0d0f", font_color="#dddddd",
        legend=dict(itemsizing="constant"))
    return fig


def _aspect_ratio(dx: float, dy: float, dz: float) -> dict:
    """Plotly aspectratio giving 1 cm the same length on all three axes."""
    g = (dx * dy * dz) ** (1.0 / 3.0)
    return dict(x=dx / g, y=dy / g, z=dz / g)


# Regolith layer boundaries in lunar_environment.txt (z of each top face, cm);
# the cascade scores crossings there, so ground tracks are polylines through them.
_REGOLITH_PLANES = ((0.0, "regolith surface"), (-22.0, "regolith 22 cm"),
                    (-71.0, "regolith 71 cm"), (-300.0, "regolith 300 cm"))
_GROUND_VIEW_FRAC = 0.5          # view extends this fraction of the range below z=0


def _add_ground_plane(fig, go, z: float, half: float, name: str):
    """Faint square at a regolith layer boundary (one legend entry for all)."""
    fig.add_trace(go.Mesh3d(
        x=[-half, half, half, -half], y=[-half, -half, half, half], z=[z] * 4,
        i=[0, 0], j=[1, 2], k=[2, 3], opacity=0.12 if z == 0 else 0.06,
        color="#b08a5a", name="regolith layers", legendgroup="regolith",
        showlegend=(z == 0.0), hovertext=name, hoverinfo="text"))


def _add_outline(fig, go, lines, name: str, colour: str = "#e3e7ec"):
    """Light wireframe of a shell: a translucent grey mesh alone disappears on the
    dark page behind the tracks. Carries the legend entry for its mesh."""
    xs, ys, zs = [], [], []
    for line in lines:
        for x, y, z in line:
            xs.append(x); ys.append(y); zs.append(z)
        xs.append(None); ys.append(None); zs.append(None)
    fig.add_trace(go.Scatter3d(
        x=xs, y=ys, z=zs, mode="lines", line=dict(color=colour, width=4),
        name=name, legendgroup="wall " + name, connectgaps=False, hoverinfo="name"))


def _sphere_lines(radius: float, full: bool = False, n: int = 48):
    """Latitude rings every 30 deg and eight meridians of a (hemi)sphere."""
    top = 180 if full else 90
    def at(u, v):
        return (radius * math.sin(u) * math.cos(v),
                radius * math.sin(u) * math.sin(v), radius * math.cos(u))
    rings = [[at(math.radians(d), 2 * math.pi * j / n) for j in range(n + 1)]
             for d in range(30, top + 1, 30) if d < 180]
    arcs = [[at(math.radians(top) * j / n, k * math.pi / 4) for j in range(n + 1)]
            for k in range(8)]
    return rings + arcs


def _cyl_lines(xs, ys, zs):
    """Both rims of _cyl_points plus nine lines joining them."""
    pts = list(zip(xs, ys, zs))
    m = len(pts) // 2
    a, b = pts[:m], pts[m:]
    return [a, b] + [[a[j], b[j]] for j in range(0, m, (m - 1) // 8)]


def _add_hemisphere(fig, go, radius: float, name: str, n: int = 24,
                    full: bool = False):
    """Translucent upper hemisphere (full=True: whole sphere) mesh at the given
    outer radius."""
    top = math.pi if full else math.pi / 2
    m = 2 * n if full else n
    us = [i * top / m for i in range(m + 1)]              # polar 0..90 (or 180)
    vs = [j * 2 * math.pi / (2 * n) for j in range(2 * n + 1)]  # azimuth
    xs, ys, zs = [], [], []
    for u in us:
        for v in vs:
            xs.append(radius * math.sin(u) * math.cos(v))
            ys.append(radius * math.sin(u) * math.sin(v))
            zs.append(radius * math.cos(u))
    fig.add_trace(go.Mesh3d(
        x=xs, y=ys, z=zs, alphahull=0, opacity=0.18,
        color="#9aa0a6", name=name, legendgroup="wall " + name, showlegend=False,
        hoverinfo="name"))
    _add_outline(fig, go, _sphere_lines(radius, full), name)


def _habitat_extent(spec, orbit: bool = False) -> tuple[float, float, float]:
    """(xy half-width, z bottom, z top) [cm] of the solid design, matching the
    geometry.py placement of each shape (cylinder/buried barrels stand on z=0 and
    stack their roof upward; the orbit cylinder adds a mirrored floor below 0)."""
    outer, inner = spec.outer_radius_cm, spec.inner_radius_cm
    wall = outer - inner
    H = spec.effective_height_cm
    if spec.shape == "cylinder":
        return outer, (-wall if orbit else 0.0), H + wall
    if spec.shape == "quonset":
        return max(outer, H / 2.0 + wall), 0.0, outer
    if spec.shape == "buried":
        from . import geometry
        r = inner + geometry._buried_side_cm(spec)
        return r, 0.0, H + wall + spec.burial_depth_cm
    return outer, (-outer if orbit else 0.0), outer       # dome / orbit sphere


def _add_hull(fig, go, xs, ys, zs, name: str, colour: str = "#9aa0a6",
              opacity: float = 0.18):
    """Translucent convex-hull mesh through the given points."""
    fig.add_trace(go.Mesh3d(x=xs, y=ys, z=zs, alphahull=0, opacity=opacity,
                            color=colour, name=name, legendgroup="wall " + name,
                            showlegend=False, hoverinfo="name"))
    _add_outline(fig, go, _cyl_lines(xs, ys, zs), name,
                 "#e3e7ec" if colour == "#9aa0a6" else colour)


def _cyl_points(radius, z0, z1, n=48, half=False, axis_y=False):
    """Rim points of a (half-)cylinder; axis z (or y for the lying quonset)."""
    top = math.pi if half else 2 * math.pi
    xs, ys, zs = [], [], []
    for a in (z0, z1):
        for j in range(n + 1):
            v = j * top / n
            c, s_ = radius * math.cos(v), radius * math.sin(v)
            if axis_y:      # arch over the ground: x across, z up, y along the axis
                xs.append(c); ys.append(a); zs.append(s_)
            else:
                xs.append(c); ys.append(s_); zs.append(a)
    return xs, ys, zs


def _add_habitat(fig, go, spec, orbit: bool = False):
    """Draw each wall layer in the design's own shape (one hull per layer)."""
    inner, H = spec.inner_radius_cm, spec.effective_height_cm
    if spec.shape == "dome":
        for (_ri, ro), layer in zip(spec.layer_radii_cm(), spec.walls):
            _add_hemisphere(fig, go, ro, layer.material, full=orbit)
        return
    if spec.shape == "cylinder":
        for (_ri, ro), layer in zip(spec.layer_radii_cm(), spec.walls):
            t = ro - inner                       # caps stack out by the same amount
            _add_hull(fig, go, *_cyl_points(ro, -t if orbit else 0.0, H + t),
                      layer.material)
        return
    if spec.shape == "quonset":
        for (_ri, ro), layer in zip(spec.layer_radii_cm(), spec.walls):
            hl = H / 2.0 + (ro - inner)
            _add_hull(fig, go, *_cyl_points(ro, -hl, hl, half=True, axis_y=True),
                      layer.material)
        return
    if spec.shape == "buried":
        from . import geometry
        wall = spec.total_wall_cm
        _add_hull(fig, go, *_cyl_points(inner, 0.0, H + wall), "crew volume + ceiling")
        _add_hull(fig, go, *_cyl_points(inner + geometry._buried_side_cm(spec), 0.0,
                                        H + wall + spec.burial_depth_cm),
                  "regolith berm + overburden", colour="#b08a5a", opacity=0.08)
        return
    raise ValueError(f"unknown shape {spec.shape!r}")


def write_html(run_dir, out=None, spec=None, title=None,
               colour_by: str = "family", show: str = "all",
               orbit: bool = False) -> Path:
    """Render the cascade to a standalone HTML file (open in any browser)."""
    run_dir = Path(run_dir)
    if out is None:
        out = run_dir / "cascade.html"
    fig = build_figure(run_dir, spec=spec, title=title,
                       colour_by=colour_by, show=show, orbit=orbit)
    fig.write_html(str(out), include_plotlyjs="cdn")
    return Path(out)


# ----------------------------------------------------------------------
# Run generation:  spec -> headless PhaseSpace cascade run
# ----------------------------------------------------------------------
# The live OpenGL/Qt viewers are dead on WSL2, so we capture the cascade with
# PhaseSpace scorers on concentric tracking shells. The primaries come from the
# dose runs' own inward sky (make_source.gcr_block); before 2026-12-04 this was a
# TOPAS "Isotropic" source, which emits from the CENTRE of its component -- a
# point at the origin firing outward -- so the "incoming" rays were not.

# Cascade sky: VIS_TIER's 5 rings x 8 azimuths, on the dose runs' 14 m sky dome
# (or farther for a large design). The disc is the habitat's enclosing radius
# plus 15%: the dose run's 9 m disc exists for lateral regolith equilibrium, but
# with ~100 drawn primaries it would put most of them into bare ground.
_CASCADE_RINGS, _CASCADE_AZIMUTH = 5, 8
_CASCADE_BEAM_RADIUS = 1400.0
_CASCADE_SPOT_FACTOR, _CASCADE_SPOT_MIN = 1.15, 150.0


def _cascade_beam(spec) -> tuple[float, float]:
    """(beam_radius, beam_spot) [cm] of the cascade sky. The disc start points sit
    at >= beam_radius from the origin, so keeping beam_radius past both the design
    and the regolith slab's corners (~990 cm) keeps every start in vacuum."""
    from . import geometry
    enclose = geometry._enclosing_radius_cm(spec)
    spot = max(_CASCADE_SPOT_MIN, _CASCADE_SPOT_FACTOR * enclose)
    radius = max(_CASCADE_BEAM_RADIUS, 1.3 * enclose + 200.0)
    return radius, spot


# A slender upright design (the EVA suit) covers only ~8% of a disc centred on the
# ground below it, so ~6 of 80 rays would touch it. For those, most rays start in
# the design's own shadow circle (gcr_block's position bias, as in the dose runs)
# and a few more are fired. Directions and spectrum are unchanged; the weights are not
# drawn, so the picture over-represents hits -- it is an illustration, not a dose.
_CASCADE_SLENDER = 2.0           # height / outer diameter above which this applies
_CASCADE_AIM_FRACTION = 0.9
CASCADE_HISTORIES, CASCADE_HISTORIES_SLENDER = 100, 120


def _cascade_aim(spec):
    """gcr_block bias (target z, radius, fraction) for a slender design, else None."""
    if spec.shape != "cylinder":
        return None
    height = spec.effective_height_cm + spec.total_wall_cm
    if height <= _CASCADE_SLENDER * 2.0 * spec.outer_radius_cm:
        return None
    return (height / 2.0, math.hypot(height / 2.0, spec.outer_radius_cm),
            _CASCADE_AIM_FRACTION)


def cascade_histories(spec) -> int:
    """Default number of sky primaries for a cascade picture of `spec`."""
    return CASCADE_HISTORIES if _cascade_aim(spec) is None else CASCADE_HISTORIES_SLENDER


def _make_source_module():
    """Import make_source.py (sits at TOPAS_ROOT) for its GCR spectrum."""
    from .bridge import MAKE_SOURCE
    spec = importlib.util.spec_from_file_location("make_source", str(MAKE_SOURCE))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _shell(name: str, r: float, half_thick: float = 0.5,
           dtheta: float = 90.0) -> str:
    return (f's:Ge/{name}/Type = "TsSphere"\n'
            f's:Ge/{name}/Parent = "World"\n'
            f's:Ge/{name}/Material = "Vacuum"\n'
            f'd:Ge/{name}/RMin = {r - half_thick:.3f} cm\n'
            f'd:Ge/{name}/RMax = {r + half_thick:.3f} cm\n'
            f'd:Ge/{name}/DPhi = 360.0 deg\n'
            f'd:Ge/{name}/DTheta = {dtheta:.1f} deg\n'
            f'b:Ge/{name}/Invisible = "true"\n')


def _phasespace(tag: str, surface: str) -> str:
    return (f's:Sc/{tag}/Quantity = "PhaseSpace"\n'
            f's:Sc/{tag}/Surface = "{surface}"\n'
            f's:Sc/{tag}/OutputType = "ASCII"\n'
            f's:Sc/{tag}/OutputFile = "ps_{tag}"\n'
            f'b:Sc/{tag}/IncludeEventID = "true"\n'
            f'b:Sc/{tag}/IncludeTrackID = "true"\n'
            f'b:Sc/{tag}/IncludeParentID = "true"\n'
            f'b:Sc/{tag}/IncludeTimeOfFlight = "true"\n'
            f's:Sc/{tag}/IfOutputFileAlreadyExists = "Overwrite"\n')


def _tracking_radii(spec) -> list[float]:
    """Concentric sampling radii: a few inside, a few outside, skipping the
    phantom band so a tracking shell never overlaps the crew sphere.

    The OUTER shells are placed beyond the design's full enclosing radius -- the
    farthest solid corner of the whole structure -- not merely past the thin inner
    wall (`outer_radius_cm`). This matters for the buried shape, whose thick regolith
    side berm + overburden fill the space out to ~8 m: a shell sized off the 3.5 cm
    ceiling alone would land INSIDE that regolith and TOPAS aborts on the overlap.
    Sizing off the enclosing radius (the same invariant the outer dose gauge already
    respects) keeps every outer shell in vacuum for all shapes. For a dome the
    enclosing radius IS outer_radius_cm, so dome behaviour is unchanged.

    The INNER shells are fractions of the smallest interior half-extent (radius, or
    the height / half-length when that is shorter) and must stay inside the 5 cm air
    gauge and the 2 cm roof / end linings; one that does not fit is dropped (the
    20 cm shell of the 25 cm EVA suit). An outer shell that would cut the outer
    fluence gauge moves just beyond it."""
    from . import geometry
    clear = 1.0                                     # shell half-thickness + margin
    half = {"dome": math.inf, "quonset": spec.effective_height_cm / 2.0}.get(
        spec.shape, spec.effective_height_cm)
    inner = min(spec.inner_radius_cm, half)
    r_max = min(spec.inner_radius_cm - 5.0, half - 2.0) - clear
    enclose = geometry._enclosing_radius_cm(spec)   # full solid extent, not thin wall
    pz, pr = spec.crew_height_cm, spec.phantom_radius_cm + 15.0
    radii: list[float] = []
    for frac in (0.30, 0.55, 0.80):
        r = frac * inner
        if abs(r - pz) > pr and r <= r_max:  # clear of the phantom and linings
            radii.append(r)
    sky = _cascade_sky_radius(spec)
    gauge = geometry._outer_gauge_radius(spec)      # 2 cm thick
    for frac in (0.07, 0.45, 0.85):          # outer: just past the solid -> near sky
        r = enclose + frac * (sky - enclose)
        if gauge - clear < r < gauge + 2.0 + clear:
            r = gauge + 2.0 + clear
        radii.append(r)
    return radii


def _cascade_sky_radius(spec) -> float:
    """Outer reach of the tracking shells: past the design's full enclosing extent
    (so no shell intersects a buried structure) and inside the sky-source dome."""
    from . import geometry
    enclose = geometry._enclosing_radius_cm(spec)
    beam_radius, _ = _cascade_beam(spec)
    return min(max(900.0, enclose * 2.0), beam_radius - 100.0)


def build_cascade_run(spec, run_dir, n_histories: int = 120,
                      phi_mv: float = 400.0, seed: int = 1,
                      horizon_deg: float = 0.0, orbit: bool = False,
                      moon_block: float = 0.0) -> Path:
    """Write a self-contained headless PhaseSpace cascade run for `spec`.

    Reuses geometry.build_geometry (walls + phantom), adds concentric vacuum
    tracking shells, the dose runs' inward GCR proton sky (gcr_block: parallel-ray
    discs over the upper hemisphere, solid-angle ring weights, optional horizon
    mask), and a PhaseSpace scorer on every tracking shell and wall layer.
    n_histories is the approximate total (spread over the 40 discs).
    orbit=True: the closed spherical module of the orbit dose runs -- no regolith
    (environment stripped by bridge.orbit_environment_text), a 4pi sky minus the
    Moon cone (gcr_block sky="full"), full-sphere tracking shells, no ground
    scorers. Sphere (closed dome) or floored cylinder; not combinable with a
    horizon.
    Returns the cascade.txt path.
    """
    from . import geometry
    from .bridge import ENV_INCLUDE, _world_half_cm
    from .spec import regolith_layer_materials
    spec.validate()
    if orbit:
        if horizon_deg:
            raise ValueError("a horizon mask is a surface option; not in orbit")
        geometry.check_orbit_shape(spec)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if orbit:
        from .bridge import orbit_environment_text
        (run_dir / "lunar_environment.txt").write_text(
            orbit_environment_text(ENV_INCLUDE.read_text()))
    else:
        shutil.copy(ENV_INCLUDE, run_dir / "lunar_environment.txt")

    ms = _make_source_module()
    beam_radius, beam_spot = _cascade_beam(spec)
    n_src = _CASCADE_RINGS * _CASCADE_AZIMUTH
    per_source = max(1, round(n_histories / n_src))
    sky_src = ms.gcr_block(_CASCADE_RINGS, _CASCADE_AZIMUTH, phi_mv, per_source,
                           particle="proton", beam_radius=beam_radius,
                           beam_spot=beam_spot, ring_weights="solidangle",
                           horizon_deg=float(horizon_deg or 0.0),
                           bias=_cascade_aim(spec),
                           **({"sky": "full", "moon_block": float(moon_block or 0.0)}
                              if orbit else {}))
    world_hl = _world_half_cm(spec, beam_radius, beam_spot)
    radii = _tracking_radii(spec)

    parts: list[str] = [
        f"# Headless PhaseSpace cascade run -- design: {spec.name}",
        f"# walls={[(w.material, w.thickness_cm) for w in spec.walls]}  "
        f"phi={phi_mv} MV  histories~{per_source * n_src}  horizon={horizon_deg or 0:g} deg"
        + (f"  ORBIT moon_block={moon_block:g}" if orbit else ""),
        "",
        f"i:Ts/Seed = {seed}",
        "i:Ts/NumberOfThreads = 1",
        'b:Ts/PauseBeforeQuit = "false"',
        'b:Ts/UseQt = "false"',
        's:Ph/Default/Type = "FTFP_BERT_HP"',
        "",
        's:Ge/World/Type = "TsBox"',
        's:Ge/World/Material = "Vacuum"',
        f"d:Ge/World/HLX = {world_hl:.1f} cm",
        f"d:Ge/World/HLY = {world_hl:.1f} cm",
        f"d:Ge/World/HLZ = {world_hl:.1f} cm",
        'b:Ge/World/Invisible = "true"',
        "",
    ]
    if orbit:
        parts += ["# ORBIT: free-flying closed module, no lunar ground", ""]
    else:
        # Regolith site: the environment include leaves RegolithL*/Material unset
        # (TOPAS 3.9 has no string-to-string links), so every run must assign
        # them before the include, exactly as bridge.build_run does.
        parts += [f"# Regolith site ({spec.regolith_site})",
                  *(f's:Ge/RegolithL{i}/Material = "{m}"'
                    for i, m in enumerate(regolith_layer_materials(spec.regolith_site), 1)),
                  ""]
    parts += [
        geometry.build_geometry(spec, orbit=orbit),
        "",
        "# --- concentric vacuum tracking shells ---",
    ]
    # orbit: outer shells close into full spheres; inner shells do too inside the
    # closed sphere, but stay upper hemispheres in the orbit cylinder (a full
    # inner sphere would cut through its Floor{i} caps below z=0)
    n_inner = len(radii) - 3
    for i, r in enumerate(radii):
        full = orbit and (i >= n_inner or spec.shape == "dome")
        parts.append(_shell(f"T{i}", r, dtheta=180.0 if full else 90.0))
    parts.append("\n# --- inward GCR proton sky (the dose runs' gcr_block) ---")
    parts.append(sky_src)
    parts.append("\n# --- PhaseSpace scorers (tracking shells + wall layers) ---")
    for i in range(len(radii)):
        parts.append(_phasespace(f"T{i}", f"T{i}/AnySurface"))
    for i, wname in enumerate(geometry.wall_component_names(spec, orbit=orbit)):
        parts.append(_phasespace(f"W{i}", f"{wname}/AnySurface"))
    # ground part of the shower: crossings of the regolith layer boundaries
    # (z = 0, -22, -71, -300 cm; the component boxes come from the include)
    for i in ((1, 2, 3) if not orbit else ()):
        parts.append(_phasespace(f"G{i}", f"RegolithL{i}/AnySurface"))
    parts.append("\nincludeFile = lunar_environment.txt\n")

    param_file = run_dir / "cascade.txt"
    param_file.write_text("\n".join(parts))
    return param_file


CASCADE_TIMEOUT_S = 900


def run_cascade(spec, run_dir=None, n_histories: int = 120, phi_mv: float = 400.0,
                seed: int = 1, open_html: bool = False,
                colour_by: str = "family", show: str = "all",
                horizon_deg: float = 0.0, orbit: bool = False,
                moon_block: float = 0.0) -> Path:
    """End-to-end: build + run (headless) + render the cascade HTML for `spec`.

    Returns the path to cascade.html (open it in a browser; also embeds in Dash
    via build_figure). No X server / Qt / rebuild required.
    """
    from .bridge import TOPAS_BIN, TOPAS_ROOT
    G4 = os.environ.get("TOPAS_G4_DATA_DIR", str(Path.home() / "G4Data"))
    if run_dir is None:
        run_dir = TOPAS_ROOT / f"cascade_{spec.name}"
    run_dir = Path(run_dir)
    param_file = build_cascade_run(spec, run_dir, n_histories, phi_mv, seed,
                                   horizon_deg=horizon_deg, orbit=orbit,
                                   moon_block=moon_block)

    env = dict(os.environ, TOPAS_G4_DATA_DIR=G4)
    try:
        proc = subprocess.run([str(TOPAS_BIN), param_file.name], cwd=run_dir,
                              env=env, capture_output=True, text=True,
                              timeout=CASCADE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise RuntimeError("the cascade run was stopped after "
                           f"{CASCADE_TIMEOUT_S // 60} minutes") from None
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-20:])
        raise RuntimeError(f"TOPAS cascade run failed (rc={proc.returncode}):\n{tail}")

    html = write_html(run_dir, spec=spec, colour_by=colour_by, show=show,
                      orbit=orbit,
                      title=f"{spec.name}: GCR radiation cascade "
                            f"({spec.areal_density_gcm2():.3g} g/cm2 shielding)")
    if open_html:
        import webbrowser
        webbrowser.open(html.as_uri())
    return html


if __name__ == "__main__":
    import argparse
    from collections import Counter
    from .spec import default_spec

    p = argparse.ArgumentParser(
        description="Run a headless GCR cascade for a habitat and render an "
                    "interactive Plotly HTML (no X server / Qt / rebuild).")
    p.add_argument("--name", default="dome", help="design name (output dir suffix)")
    p.add_argument("--radius", type=float, default=400.0,
                   help="inner radius [cm] (default dome design)")
    p.add_argument("--histories", type=int, default=120,
                   help="sky primaries to launch (more = denser cascade, slower)")
    p.add_argument("--phi", type=float, default=400.0, help="solar modulation [MV]")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--horizon", type=float, default=0.0,
                   help="horizon-mask elevation [deg] (sky below it is blocked)")
    p.add_argument("--colour-by", choices=("family", "origin"), default="family",
                   help="family = colour by particle (primaries bold, secondaries "
                        "faint); origin = red sky GCR vs blue secondaries")
    p.add_argument("--show", choices=("all", "primary", "secondary"), default="all",
                   help="draw all tracks, only sky primaries, or only the shower")
    p.add_argument("--open", action="store_true",
                   help="open the HTML in a browser when done")
    p.add_argument("--no-run", action="store_true",
                   help="re-render an existing cascade_<name> dir (apply a new "
                        "--colour-by/--show) without re-running TOPAS")
    p.add_argument("--inspect", metavar="RUN_DIR",
                   help="don't run; just count tracks in an existing run dir")
    args = p.parse_args()

    if args.inspect:
        ts = load_tracks(args.inspect)
        print(f"{len(ts)} drawable tracks from {args.inspect}")
        print(Counter(t.particle for t in ts))
    else:
        from .bridge import TOPAS_ROOT
        spec = default_spec()
        spec.name = args.name
        spec.inner_radius_cm = args.radius
        if args.no_run:
            run_dir = TOPAS_ROOT / f"cascade_{spec.name}"
            print(f"Re-rendering {run_dir} "
                  f"(colour_by={args.colour_by}, show={args.show})...")
            html = write_html(run_dir, spec=spec, colour_by=args.colour_by,
                              show=args.show,
                              title=f"{spec.name}: GCR radiation cascade "
                                    f"({spec.areal_density_gcm2():.3g} g/cm2 shielding)")
        else:
            print(f"Running cascade for '{spec.name}' "
                  f"(r={spec.inner_radius_cm:.0f} cm, {args.histories} primaries)...")
            html = run_cascade(spec, n_histories=args.histories, phi_mv=args.phi,
                               seed=args.seed, open_html=args.open,
                               colour_by=args.colour_by, show=args.show,
                               horizon_deg=args.horizon)
        ts = load_tracks(html.parent)
        print(f"\nDONE -> {html}")
        print(f"  {len(ts)} tracks: {dict(Counter(t.particle for t in ts))}")
        print(f"  open it in your Windows browser, e.g.:  explorer.exe "
              f"$(wslpath -w {html})")
