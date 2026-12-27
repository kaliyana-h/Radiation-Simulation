# lunarsim — lunar radiation dose tool

`lunarsim` estimates the radiation dose to a crew inside a lunar habitat from the
design's shape, size and wall stack. The habitat can be on the lunar surface or in
lunar orbit (NRHO or low lunar orbit). The tool is for theoretical and planned
missions and for early concept-design comparisons. Galactic cosmic rays (GCR) are
transported with Geant4 (through TOPAS) behind thick walls, and folded through
precomputed Geant4 response kernels behind thin ones. A solar particle event (SPE)
is always folded through kernels. The tool reports:

- annual GCR dose in mSv/yr (organ-weighted effective dose for thin walls; habitat-lining dose equivalent H = Q·D, an effective-dose proxy, behind thick shielding)
- the acute dose from an SPE
- the uncertainty of each number

Lower dose is more protective.

The dose is computed **target-blind**: no dose value or dose limit is fed back
into the physics. Limits are used only to colour a verdict after the dose has
been computed.

---

## Part 1 — Using the tool

### Launching the GUI

```bash
export TOPAS_G4_DATA_DIR=~/G4Data        # required every session
cd ~/topas
python3 -m lunarsim.gui                  # serves http://127.0.0.1:8050
```

The GUI runs with `debug=False`, so it does not reload when the code changes;
restart it after editing. On the shared PC it runs as the `lunarsim-gui` systemd
service. After a pull or a data change, run `sudo systemctl restart lunarsim-gui`
(see `STAFF_RUNBOOK.md`).

### Inputs

| Input | Meaning |
|---|---|
| Location | Lunar surface, NRHO, or low lunar orbit (100 km). In orbit the shape is a closed cylinder or a sphere. |
| Shape (surface) | Dome (half-sphere), vertical cylinder, half-cylinder (quonset), or buried. |
| Inner radius / length | Size of the habitable volume. |
| Wall layers | Concentric layers, innermost first, each a material and a thickness. The available materials are aluminium, polyethylene, water, concrete, regolith, titanium, stainless steel and the EVA-suit laminates. |
| Burial / regolith site | Regolith cover, and the composition of the terrain beneath the habitat. Mare is the default; highland is the alternative. |
| Site horizon | Local horizon elevation of 0°, 10° or 20° (a crater wall or ridge). It removes part of the sky. |
| Scenario | Chronic GCR, the acute SPE, or both. Both is reported as two separate gates that are never summed. |
| Solar-cycle phase | GCR modulation φ. 400 MV is solar minimum and the default worst case; 650 and 1100 MV are the other phases. |
| SPE design event | Feb-1956 (hard; the default because it is the worst case behind shielding), Oct-1989, or Aug-1972. |
| SPE sky | Isotropic (factor 0.5, the default) or beamed (1.0, not reduced by the horizon). |

A design file saves the wall stack together with these settings, and loading it
restores both.

### Reading the result

The headline card shows these numbers:

```
RADIATION PROTECTION SCORE
   230.2 mSv/yr          (10 g/cm² Al, φ = 400 MV, kernel fold)
   systematic 178–303 mSv/yr
```

- **The number** uses the ICRP-60 Q(L). For the kernel it is the phantom effective
  dose; for the flood it is the dose equivalent in the wall lining.
- **The ±** on a GCR dose combines the Monte Carlo error with the uncertainty of
  the solar modulation φ. On an SPE dose it combines the Monte Carlo error with the
  fit uncertainty of the event spectrum.
- **The systematic band** is the spread allowed by the models. More histories do
  not shrink it. Hover over the band to see each term. `headline_context.systematic_band`
  defines the terms:

  | Term | Size | In band |
  |---|---|---|
  | GCR input spectrum (Matthiä vs PAMELA/BON2020) | ×/÷ 1.15 | yes (quadrature) |
  | Transport code (Geant4 vs HZETRN/OLTARIS) | ×/÷ 1.25 | yes (quadrature) |
  | Geant4 physics list | ±7% | no; contained in the transport term |
  | Energy above the 20 GeV/n source ceiling (neither engine; estimated) | +1.5% at the surface → +4% at 50 g/cm² | yes (one-sided) |
  | Flood normalisation (geometric) | ±2.6% | yes, flood only |
  | Engine hand-off near 19 g/cm² | up to ×1.09, fading to zero at ±20% | yes (one-sided) |
  | Q convention (NASA/Cucinotta vs ICRP) | +20% | no; reported as a cross-check |
  | Delta-ray treatment in Q | +0.3% to +1.8% | no |
  | Phantom organ depth (kernel) | capped at ±10% | no |

  When comparing two designs, a difference smaller than the band is not a
  meaningful difference.

- **Verdicts** compare the mission dose with several agencies' career limits. The
  NASA career comparison uses the NASA quality factor, not ICRP-60.
  The verdict is policy layered on the physics; it is not a physics output.
- **Context flags** name the engine that produced the number and give a
  confidence level for the areal density. They also warn when a design sits near
  the engine hand-off.
- The downloadable report adds a **provenance stamp**, for example:

  ```
  git=464c034 engine=kernel lis_form=rigidity perelement=perelement emax_per_nuc=20000 shape=pernuc cal=1 date=… kernel=gcr_thinwall_kernel_perelem.json kernel_sha=e39951449c
  ```

  It records the code version, GCR model and calibration behind the number.

### Two engines

GCR dose is computed by one of two engines, chosen by the wall's areal density.
The hand-off is at **19 g/cm²** on the surface and **50 g/cm²** in orbit.

| Wall | Engine | Why |
|---|---|---|
| Below the hand-off | **Thin-wall kernel fold** (`dosimetry.fold_gcr_thinwall`). A precomputed per-element (10-ion), per-organ response R(E) is folded against the free-field GCR flux. This uses the rigidity LIS. The surface kernels include a measured correction for the regolith floor. | In this regime a thin wall does not build up a secondary shower, so the flood normalisation over-counts. The fold is fast, and the job skips the Monte Carlo (set `LUNARSIM_THINWALL_MC=1` to run it anyway). |
| At or above it | **Flood Monte Carlo** (`jobs.run_composition`). The design itself is transported in Geant4: 5 ions, energy LIS, the matthia2013 composition, converged on the wall lining and on the phantom. | At these thicknesses the field is dominated by wall-bred secondaries, so the design has to be transported. |

The step between the two engines is carried in the systematic band. It includes a
change of quantity (effective dose to lining dose equivalent) as well as a change
of engine.

Aluminium, polyethylene, water and the EVA laminate have their own GCR kernels.
The same materials have SPE depth kernels: 0–200 g/cm² for aluminium, polyethylene
and water, and 0–2 g/cm² for the EVA laminate. A kernel other than aluminium is
used when its material makes up at least 80% of the column. Any other wall is
folded on the aluminium kernel and flagged *indicative*.

### Validation status (summary)

The current reference is benchmark run `v4_mare17a` (2026-12-24).

- **Chang'E-4 LND, charged component.** A thin-Si detector analogue gives
  0.86–0.92× the measured dose across runs (0.89× in the reference run, z ≈ −1.1)
  and ⟨Q⟩ 3.85 against 4.3 ± 0.7. The neutral component is reported but not used as
  a test, because the measurement may include secondaries from the lander.
- **Absorbed dose behind aluminium.** The flood gives 0.260 mGy/day for a 3 m dome
  of 54 g/cm², 0.88× the OLTARIS lunar-surface total (0.296). The kernel at
  50 g/cm² gives 0.251 mGy/day (0.85×). The lining mean Q is 2.27 against 2.16.
- **Solar cycle.** The skin dose equivalent behind 54 g/cm² falls by 1.86× from
  φ = 400 to 1100 MV (215 to 116 mSv/yr).
- **Mean Q against depth.** ⟨Q⟩ is 0.89× the published Geant4 model in free space
  and 0.73× the TGO measurement near 20 g/cm², so it falls too fast with depth.
- **Normalisation** is geometric: `OUTER_GAUGE_ANCHOR_CAL` = 1.0 since 2026-12-19.
  Results stamped `cal=0.949…` are older, and their flood doses are 5.3% lower.

Rerun with `python -m paper.validation_suite plan|run|report`, and compare with
`--against runs/validation/v4_mare17a`.

---

## Part 2 — Maintainer guide

### Pipeline

```
HabitatSpec ─► geometry ─► bridge ─► jobs ─► dosimetry ─► headline_context ─► gui
```

| Module | Responsibility |
|---|---|
| `spec.py` | `HabitatSpec` / `WallLayer`: the single contract between the GUI and the engines. Also holds the materials library, the radii and the areal-density/mass figures of merit. |
| `geometry.py` | Emits TOPAS geometry and scorers: nested wall shells, the fluence gauges, the central organ phantom and the habitat-wide CrewSkin lining. |
| `bridge.py` | Builds the runnable parameter file, generates the source via `make_source.py` (in a subprocess that is passed the active model's env explicitly), runs `topas` and parses the CSVs into a `RunResult`. |
| `jobs.py` | Converge-by-error batch loops (`run_converged`, `run_composition`, with a χ² upper-bound gate) and the background `LocalThreadRunner`. |
| `dosimetry.py` | Flux normalisation, assessments (`assess_composition`, `assess_gcr_thinwall`, `fold_spe`), the kernel folds, `GcrModel` and provenance. |
| `headline_context.py` | Dash-free advisory flags plus `systematic_band`. These are labels only and never change a dose. |
| `gui.py` | Dash app: design editor, previews, evaluate → poll → cards, and the report. |
| `kernel_gen/` | PC-side kernel regeneration (`generate.py`, `tail.py`). Output JSON is provenance-stamped. |
| `trajviz.py` | Particle-cascade viewer: a short, separate TOPAS run used only for display. |
| `data/` | Shipped kernels. GCR: `gcr_thinwall_kernel_perelem*.json` (aluminium has no suffix; `_poly`, `_water`, `_eva`), up to 20 GeV/n. SPE: `spe_proton_kernel_depth*.json`, with the same suffixes. Files ending in `_prefloor`, `_transferred`, `_pre20`, `_pretail`, `_spot22`, `_pre_ext`, `_pass…` or `_candidate` are backups or candidates, not used for production doses. |

### The GCR model is an explicit value

`dosimetry.GcrModel` is a frozen dataclass with four fields: `lis_form`,
`perelement`, `emax_per_nuc` and `shape`. The `LUNARSIM_GCR_*` env vars only
seed the default (`GcrModel.from_env()`). Code that needs a different model
scopes it rather than mutating the env:

```python
from dataclasses import replace
from lunarsim import dosimetry
with dosimetry.use_model(replace(dosimetry.current_model(), lis_form="energy")):
    ...   # make_source, calibration, flux integrals all see this model
```

- `use_model` is thread-local, and `make_source` is cached per model.
- The thin-wall fold scopes `KERNEL_LIS_FORM`, and the flood scopes
  `current_model().flood()`. Neither one can leak into the other.
- `assess_composition(..., model=comp.model)` reuses the model the Monte Carlo
  actually ran.
- Every assessment carries a `provenance` dict; `provenance_str` gives its
  one-line form. Harnesses write it into their CSVs, and
  `provenance_mismatch` flags rows that are stale or unstamped.

### Stratified flood sampling (opt-in)

`run_composition(..., sampling="stratified", strata=4)`, or
`LUNARSIM_FLOOD_SAMPLING=stratified`, splits each species' primary spectrum into
K log-energy bands. Each band is a separate TOPAS run (`make_source --strata K
--stratum k`). Every round, the bands recombine into one virtual run,
`X = N_ref · Σ p_k X_k / N_k`. This estimator is unbiased for any allocation, so
the existing χ² gate and `assess_composition` are reused unchanged. Two pilot
rounds run with proportional histories; after that the allocation is frozen at a
cost-weighted Neyman mix with a 25% proportional share. The goal is to bring down
the phantom error. In the comparison run (2026-11-06) both modes agreed, but
stratified was less efficient (0.30× the figure of merit), so the default stays
`continuous`.

### Position-biased GCR source (default up to 100 g/cm²)

The GUI and the background runner use `SourceBias(fraction=0.2, margin_cm=40)`
(`DEFAULT_SOURCE_BIAS`) for designs up to 100 g/cm². Set `LUNARSIM_SOURCE_BIAS=off`
to turn it off. It swaps each of the 40 parallel GCR discs from TOPAS `Beam` to the `WeightedDiscBeam`
extension (`extensions/WeightedDiscBeam.cc`; `make_source --bias-fraction F
--bias-target-z Z --bias-radius RB`). A fraction F of histories start inside the
phantom's shadow circle on each disc (radius = phantom radius + margin), and the
rest start uniformly over the disc. Every primary carries the weight
`w = 1/((1-F) + F·(R/r_b)²)` inside the circle and `1/(1-F)` outside it, so the
estimate is unbiased: the field, the gauges and CAL are unchanged, and only the
phantom variance drops. The bias uses only the phantom's position and size, so it
stays target-blind. It works with continuous sampling only, and not with SPE.
`SourceBias(fraction=0)` runs the new generator with no bias, as a code-path
check. Scorers have to multiply by the track weight. `LETSpectrumWater` does
not, so do not use it with biased runs.

Build on the PC: `cp extensions/WeightedDiscBeam.* ~/topas_extensions/`, then
`cmake -DTOPAS_EXTENSIONS_DIR=~/topas_extensions` and `make`. CMake deletes and
recopies the in-tree extension files, so the copy has to happen first.

### Invariants

- **Target-blind.** No dose, reference value or limit feeds back into the
  physics.
- **Calibration is not refit.** `OUTER_GAUGE_ANCHOR_CAL` is 1.0, from geometry; when a number
  is wrong, fix the root cause rather than re-tuning the calibration.
- Converge on the quantity you display. `SCORING_CONVERGE_ON = "both"` converges
  both the lining and the phantom.

### Tests

These tests run without TOPAS. The GUI tests also need `dash`.

```bash
.venv/bin/python -m unittest discover -s lunarsim/tests
```

### Environment

| Variable | Purpose |
|---|---|
| `TOPAS_G4_DATA_DIR` | Geant4 data (required). |
| `TOPAS_ROOT`, `TOPAS_BIN` | Engine location (default `~/topas`). |
| `LUNARSIM_THREADS` | TOPAS threads per run. |
| `LUNARSIM_GCR_LIS` / `_PERELEMENT` / `_EMAX_PER_NUC` / `_SHAPE` | Seed the default `GcrModel`. The per-element kernel needs `perelement`, which is the default. |
| `LUNARSIM_SI_DETECTOR_UM` | Adds a thin-Si detector, used for the LND validation. |
| `LUNARSIM_FLOOD_SAMPLING` | Flood primary-energy sampling: `continuous` (default) or `stratified` (opt-in). |
| `LUNARSIM_SOURCE_BIAS` | `off` disables the position-biased GCR source. |
| `LUNARSIM_THINWALL_MC` | `1` runs the flood Monte Carlo for thin walls too. |
| `LUNARSIM_GCR_RING_WEIGHTS` | Sky-ring weighting: `solidangle` (default) or `equal` (legacy). |

### Programmatic use

```python
from lunarsim import HabitatSpec, WallLayer, run_composition, assess_composition
from lunarsim import dosimetry
from lunarsim.bridge import FULL_RUN

spec = HabitatSpec(name="d", shape="dome", inner_radius_cm=300.0,
                   walls=[WallLayer("aluminium", 0.6), WallLayer("regolith", 50.0)])
if spec.areal_density_gcm2() < 19.0:                               # surface hand-off
    a = dosimetry.assess_gcr_thinwall(spec, phi_MV=400.0)          # kernel fold
else:
    comp = run_composition(spec, tier=FULL_RUN, converge_on="both")
    a = assess_composition(comp.species_results, phi_MV=400.0, skin=True,
                           model=comp.model)                        # flood MC
print(f"{a.annual_msv:.1f} mSv/yr", dosimetry.provenance_str(a.provenance))
```
