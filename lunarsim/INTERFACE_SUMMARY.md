# lunarsim — method summary

Last updated 2026-12-27. This page explains what the tool is, how it is put
together and why its numbers mean what they do. For instructions, the uncertainty
band, current validation results and environment variables, see
[README.md](README.md). For setting up the PC, see [STAFF_RUNBOOK.md](STAFF_RUNBOOK.md).

## 1. What it is

A Monte Carlo tool for the preliminary evaluation of lunar habitat concepts. The
user describes a habitat in a browser form, and the tool returns the galactic
cosmic ray (GCR) dose rate, the dose from a design solar particle event (SPE), and
the uncertainty on each. It uses TOPAS/Geant4 with the `FTFP_BERT_HP` hadronic
physics.

Two rules govern the design:

- **Target-blind.** No dose limit or published result feeds the physics. Literature
  values are used only as checks. The flood normalisation is geometric
  (`OUTER_GAUGE_ANCHOR_CAL` = 1.0) and is not fitted.
- **Honest uncertainty.** Each dose is shown with its statistical error, and the GCR
  headline also carries a separate systematic band.

## 2. Architecture

```
gui.py ─► HabitatSpec (spec.py) ─► geometry.py + make_source.py ─► bridge.py ─► TOPAS
                                                                       │
       report / cards ◄─ headline_context.py ◄─ dosimetry.py ◄─ jobs.py ◄┘
```

- `HabitatSpec` is the only contract between the interface and the engines.
- `make_source.py` (repository root) writes the particle source.
- `jobs.py` repeats batches until the error target is met.
- `dosimetry.py` normalises the results and folds the precomputed kernels.
- `trajviz.py` draws the particle cascade. It is for display only.

The GUI is a Dash app, by default at `127.0.0.1:8050`.

## 3. What can be modelled

| | |
|---|---|
| Location | Lunar surface, near-rectilinear halo orbit (NRHO), or 100 km low lunar orbit |
| Shapes | Surface: dome, vertical cylinder, half-cylinder (quonset), buried. Orbit: closed cylinder, sphere |
| Walls | Up to 8 concentric layers of aluminium, polyethylene, water, concrete, regolith, titanium or stainless steel. The EVA-suit laminates are available through the suit preset. |
| Terrain | Mare (default) or highland regolith |
| Horizon | 0°, 10° or 20° of raised horizon, which removes part of the sky |
| Solar phase | φ = 400 (default, solar minimum), 650 or 1100 MV |
| SPE | Feb-1956 (default), Oct-1989 or Aug-1972 |

## 4. How the dose is calculated

**GCR** uses one of two engines, chosen by the wall's areal density:

| | Thin-wall kernel fold | Flood Monte Carlo |
|---|---|---|
| Range | Below 19 g/cm² (surface) or 50 g/cm² (orbit) | At or above it |
| Transport | Precomputed response, 10 ions, up to 20 GeV/n | The design itself, 5 ions |
| Phantom | 15 cm radius water sphere in five organ shells | 20 cm radius water sphere, whole-body mean |
| Headline | Effective dose of the phantom | Dose equivalent in the 2 cm wall lining |

Because the headline quantity changes at the hand-off, the systematic band includes
a term for the step (up to ×1.09).

The flood runs 4 to 12 batches. It stops when the relative error is within 5% on
the lining and 10% on the phantom. The full tier uses 6 zenith rings × 12 azimuth
sectors × 140 histories per batch; the quick look uses 5 × 8 × 25.

**SPE** is always a kernel fold, whatever the wall thickness. The spectra are the
event-integrated fits of Koldobskiy et al. (2021). The blood-forming-organ (BFO)
dose is 1.5 × the absorbed dose at 3–6 cm depth, compared with the 30-day limit of
250 mGy-Eq. The skin limit is 1500 mGy-Eq.

GCR and SPE doses are never added together, because one is a chronic rate and the
other a single event.

**Quality factor.** Doses use the ICRP-60 Q(L). A second scorer applies the NASA
quality factor to the same transport, and the NASA career comparison uses it.

**Neutrons.** A twin scorer records the share of dose equivalent that descends from
neutrons. For a thin (1.35 g/cm²) wall it is about 0.11 in a 3 m dome. In a 30 cm
dome it is about 0.27, with runs ranging from 0.22 to 0.32.

### 4.1 Why the two dose numbers differ — cavity theory

A flood run scores dose in two water volumes: the lining on the inner wall and the
crew phantom. The phantom usually reads higher. This follows from their geometry
and is not an error.

**Particles that pass through give the same dose to both.** In a uniform isotropic
field the total track length inside a convex volume is Φ·V, so the energy imparted
is Φ·V·(dE/dx) while the mass is ρ·V. The volume cancels:

> D = (Φ / ρ) · dE/dx

Neither mass nor size matters for these particles.

**Particles that stop do not.** A stopping particle leaves all its remaining energy
in the volume that contains it, at a steeply rising stopping power. A larger volume
contains more of these tracks:

| Scorer | Mean chord (4V/S) | Stops protons up to |
|---|---|---|
| Flood phantom (20 cm radius sphere) | 26.7 cm | ~203 MeV |
| Wall lining (2 cm shell) | ~4 cm | ~69 MeV |

The energies come from the Bragg–Kleeman relation R = αE^p with α = 0.0022 cm and
p = 1.77 for water. A thick shield produces many degraded protons between these two
energies. The phantom stops them and the lining does not.

**How to use them.** The lining is a good measure for comparing shields, because it
converges quickly and samples the whole wall. The phantom is closer to a person. The
flood therefore converges both, with a looser target for the slower phantom.

## 5. The source — `make_source.py`

### 5.1 GCR spectrum

The input is a local interstellar spectrum modulated to the chosen φ with the
force-field approximation. The kernel uses the rigidity form with ten ions. The flood
uses the energy form with five ions and the `matthia2013` composition. The active
model is held in `GcrModel` and written into the provenance stamp of every result.

### 5.2 Angular distribution

- The surface field is isotropic over the upper hemisphere, because the ground
  blocks the lower half (Dobynde & Guo 2021). In orbit the sky is a full sphere,
  less the part hidden by the Moon.
- The sky is divided into zenith rings × azimuth sectors. Each is a parallel disc
  beam aimed inward at the habitat.
- Ring edges are equally spaced in sin²θ, and each ring's zenith angle is the band
  midpoint in sin²θ.
- Histories are shared in proportion to each band's solid angle,
  ΔΩ/2π = cos θ₁ − cos θ₂ (Dobynde & Guo 2021, Eq. 1–2). Each disc is perpendicular
  to its own beam, so its fluence is N/area, and an isotropic sky needs N ∝ ΔΩ.
- This has been the default since 2026-11-15
  (`LUNARSIM_GCR_RING_WEIGHTS=solidangle`). The earlier `equal` setting gave every
  ring the same histories, which over-weights steep rays. It made no measurable
  difference for uniform domes but over-read a buried habitat by about 1.19×.
- In TOPAS each source is a nested group: RotZ (azimuth), RotY (zenith), then a
  translation to the sky radius with RotX = 180° so that it fires inward.

### 5.3 SPE source

`make_source.py` can also write a directional cone source for a solar event. The
production SPE doses do not use it; they come from the depth kernels in section 4.
The sky option there is isotropic (factor 0.5, the default) or beamed (1.0).

## 6. Main limitations

- Mean Q falls faster with depth than the measurements and models it is compared with.
- The phantoms are spheres. The kernel phantom's organs sit shallower than in the
  ICRP reference body.
- Wall materials without their own kernel are folded on the aluminium kernel and
  marked *indicative*.
- The horizon option removes sky but does not add scatter from the raised terrain.
- Aug-1972 doses behind 100–200 g/cm² of water have large statistical errors.
- The tool supports concept comparison. It is not a flight certification tool.

## References

Check volume and page numbers before quoting these in a publication.

- F.H. Attix, *Introduction to Radiological Physics and Radiation Dosimetry*, Wiley
  (1986): cavity theory.
- ICRU Report 36, *Microdosimetry* (1983): mean chord 4V/S.
- T. Bortfeld, *Medical Physics* **24** (1997) 2024–2033: range–energy fit for water.
- ICRP Publication 60 (1991): Q(L).
- M.I. Dobynde & J. Guo (2021): lunar surface sky and ring weighting.
- D. Matthiä et al. (2013): GCR composition.
- S. Koldobskiy et al. (2021): SPE event spectra.
- S. Zhang et al., *Science Advances* **6** (2020) eaaz1334: Chang'E-4 LND.
