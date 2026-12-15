# NRHO / free-space reference values (collected 2026-12-15)

Working reference table for the orbital (Gateway NRHO) scenario. Target-blind:
these are comparison values, never fit targets. Status: LIT = quoted from source
text with page; CALC = our own arithmetic; UNVERIFIED = not checked against text.
New PDFs are in `paper/Resources/_incoming_nrho/` pending user vetting.

## 1. Orbit geometry

| Item | Value | Source |
|---|---|---|
| Orbit | L2 southern 9:2 synodic-resonant NRHO, period ~6.56 d | LIT Lee 2019 p.2/4 (NTRS 20190030294) |
| Perilune radius | 3150–3557 km depending on source (Lee avg 3366, range 3196–3557) | LIT Lee 2019, Davis 2017/2022, Zimovan-Spreen 2020 |
| Apolune radius | ~71,000 km | LIT Davis 2022 p.2 |
| Moon-blocked fraction of 4π, f(r) = (1 − √(1 − (R/r)²))/2 | perilune 0.078, apolune 0.00015 | CALC |
| Orbit-averaged blocked fraction | **0.0015** (CR3BP); 0.0013–0.0014 Kepler | CALC (scratchpad nrho.py) |
| Time at r < 10,000 km | 3.4% of the orbit | CALC |
| Low lunar orbit 100 km, for comparison | blocked 0.337 | CALC |

=> For dose, the NRHO is free space (4π) to 0.15%. Lunar albedo at NRHO is negligible.

## 2. Free-space / surface factor

| Item | Value | Source |
|---|---|---|
| Lunar surface = ½ free space (SPE, HZETRN) | factor 2 | LIT Wilson SAE 1999-01-2173 p.2, Tables 6/7 |
| CRaTER near free space vs projected surface | 16.5 vs 8.3 cGy/yr Si (~2.0×) | LIT Schwadron 2012 |
| CRaTER orbital → surface | × 1/[1 + √(1 − (R/r)²)] | LIT Schwadron 2012 (checked = 4π(1−f) vs 2π, CALC) |
| Shavers 2024 E, free space / surface, GCR, 5 and 20 g/cm² Al | RSA (Geant4 + Matthiä 2013) **2.01 / 1.99**; JAXA 1.50 / 1.52; NASA ~1.4 | LIT Shavers 2024 Tables 3 and 5 (CALC ratio) |

## 3. Measured deep-space doses (GCR)

| Mission | Shielding | D | ⟨Q⟩ | H | Source |
|---|---|---|---|---|---|
| Artemis I, Orion HPU | median 40.5–45 g/cm² | 0.42 mGy/d water | 2.3 | 0.96 mSv/d | LIT George et al. 2024, Nature 634, 48 (published PDF checked 2026-12-15: ⟨Q⟩ 2.30/2.63/3.06, H 0.96–1.24 mSv/d p.4; medians 25 HSU2 / 45 HPU p.4) |
| Artemis I, HSU1 (storm shelter) | median 35.1 | 0.41 | 2.6 | 1.06 | LIT George 2024 |
| Artemis I, HSU2 (cabin) | median 25 | 0.40 | 3.1 | 1.24 | LIT George 2024 |
| BioSentinel | median 8.9 (min 1.4) | 0.276 mGy/d Si (HZETRN 0.287) | – | – | LIT Slaba et al. 2025, npj Microgravity 11:6, Table p.4–5 (same table: Orion HPU/HSU1/HSU2 0.336/0.328/0.320 mGy/d Si, model +3–4%) |
| MSL/RAD cruise, Dec 2011 – Jul 2012 | mean ~16 g/cm² (30% <5) | 0.332 mGy/d Si; 0.458 water | 3.82 | 1.75 ± 0.30 mSv/d | LIT Guo 2015 (citing Zeitlin 2013) |
| MSL/RAD cruise, quiet GCR | as above | 0.461 ± 0.092 mGy/d plastic; ~0.481 tissue | 3.82 ± 0.25 | 1.84 mSv/d | LIT Guo et al. 2015, Radiat. Prot. Dosim. 166, 290, p.2–3 (different averaging from the row above; same mission) |
| Low lunar orbit (CRaTER) | – | – | – | 1.55 mSv/d | LIT George 2024 p.5 table, citing Schwadron et al. 2018 Space Weather 16 ("Update on the worsening particle radiation environment observed by CRaTER"); time frame of the 1.55 not checked in Schwadron itself |
| CRaTER near free space, 2009 min | 0.22 g/cm² | 16.5 cGy/yr Si | – | – | LIT Schwadron 2012 |

Si→water factors differ by paper (Artemis 1.24, CRaTER 1.33, RAD ~1.38): compare
in each paper's own quantity. Absorbed D is the clean gate (flat with shielding);
H/⟨Q⟩ need the vehicle's shielding distribution, not a slab.

## 4. Model free-space doses vs Al depth (GCR)

| Source | Conditions | 5 g/cm² | 20 g/cm² |
|---|---|---|---|
| **Shavers 2024 Table 3 (RSA)** | Geant4 10.5 + Matthiä 2013, SSN 48.3 (Jan 2013), ICRP60, per 30 d | E 31.7 mSv | E 27.5 mSv |
| Shavers 2024 Table 3 (JAXA m/f, NASA m/f) | PHITS W 48.6 / HZETRN BON | E 28.7, 20.8/23.5 | E 25.6, 18.8/20.4 |
| Cucinotta TP-2013 Table 2.8 | solar min annual, male; Q/φ UNVERIFIED | E 611 mSv/yr; BFO D 186 mGy/yr | E 492; BFO D 182 |
| Slaba & Whitman 2020 Fig. 16 (graph-read ±5–10) | BON2020, 2009–10 min, female E mSv/yr | ~478 | ~388 (50: ~357) |

RSA is the closest benchmark for our engine (same code family and GCR model; aluminium
sphere 5 or 20 g/cm², free space with no Earth/Moon shadow, 30 days — Shavers 2024
p. 2–3), but its **E is not our E**. Table 3 footnote 3: "Mean tissue dose is given as
an upper limit for effective dose", from ICRP60 fluence-to-dose conversion
coefficients, not wT-weighted organ shells in a water sphere. Solar modulation is
matched: RSA used Matthiä 2013 with "sunspot number 48.3" (p. 7; JAXA W = 48.6 for
Jan 2013, p. 5), and Matthiä 2013 p. 3 treats W as a fitted parameter numerically
≈ sunspot number; the tool's matthia_W_for_phi(565 MV) = 48.

RSA absorbed doses per 30 d at 5 / 20 g/cm² (Table 3): BFO D 10.5 / 11.5 mGy, skin D
10.6 / 11.7 mGy; BFO H 29.8 / 26.6, skin H 38.4 / 31.3 mSv. Absorbed organ dose is the
cleaner gate.

Tool, 2026-12-15, thin-wall orbit kernel (prefloor × 2, f = 0) at φ565: E 27.5 / 22.6
mSv per 30 d = 0.87× / 0.82× RSA's mean-tissue upper limit, inside the inter-agency
E spread at 5 g/cm² (NASA 18.8–20.8 … RSA 31.7). State it as "within the inter-agency
spread", not as agreement with RSA. Absorbed dose (same fold, per 30 d, mGy): skin
shell 10.1 / 11.2 vs RSA skin D 10.6 / 11.7 = 0.95× / 0.96×; BFO ("mid" shell, the
tool's SPE BFO proxy) 9.3 / 10.9 vs RSA BFO D 10.5 / 11.5 = 0.88× / 0.95×. Absorbed
agrees to ~5% (skin); the larger E gap is quality factor / E definition, not transport. 20 g/cm² is above the 19 g/cm² crossover, so the GUI would use the
flood there; the 22.6 is the kernel anchor value.

## 5. SPE design events in free space

| Source | Event | Al: suit / 1 / 5 / 10 g/cm² | Notes |
|---|---|---|---|
| Wilson SAE 1999-01-2173 Table 6 | "worst case" = 10× Sep-1989 (NOT Feb-56 K2021) | BFO H 421 / 352 / 193 / 126 cSv; skin 29,510 / 6,440 / 648 / 262 | ICRP60, CAM, HZETRN |
| Wilson et al. NTRS 20040100724 Table 3 | Aug-1972 (King) | BFO 217 / 180 / 65 / 24 cSv (157 / 130 / 47 / 17 cGy) | suit 0.4, shelter 10; Q UNVERIFIED |
| Shavers 2024 Table 4 (GCR+SPE, minus Table 3) | Oct-1989 | RSA E 655 @5, 189 @20 mSv (5 g/cm² flagged anomalous) | per 30 d |
| Cucinotta TP-2013 Table 2.8 | King Aug-72 | BFO G 462 @5, 36 @20 mGy-Eq | free space UNVERIFIED |

## 6. Gateway design facts

- No published HALO / I-Hab / ESPRIT wall areal density or NRHO crew-dose
  analysis was found. Station presets must be generic and labelled as such.
- Gateway SPE requirement (proposed): BFO ≤ 250 mGy-Eq for the sum of the
  Oct 19/22/24 1989 events (~90th-percentile 1-yr event). LIT Ewert et al. NTRS 20170007947 p.7.
- Orion requirement: E ≤ 150 mSv for King Aug-72. LIT same, p.7.
- MPLM-like 30-day habitat: a 5 g/cm² shelter keeps BFO ≤ 180 mGy-Eq. LIT same, p.9–10.
- GCR: 20–40 g/cm² cuts E by ~30–50%; little gain beyond 40. LIT same, p.10.
- Spacecraft shielding regions (Al-equivalent): pressure vessel 1, equipped
  room 5, storm shelter 10 g/cm²; equal-mass polyethylene / water / food
  better than Al. LIT Wilson et al. NTRS 20040100724 p.2, p.6; NTRS 20040087145 p.2.
- GUI station presets (gui.py STATION_PRESETS, 2026-12-15), generic:
  - "Pressurised module": Al cylinder 18.5 mm = 5.0 g/cm² (Wilson equipped room).
  - "Storm shelter": 50 mm water + 18.5 mm Al = 10 g/cm² (Wilson shelter, water
    wall as Ewert 2017). Mixed wall → folds as Al, flagged indicative.
  - Radius/length notional (2.0 m × 6 m; 1.5 m × 2 m): NOT sourced; the
    thin-wall kernel does not depend on them.
  - "Custom module" (default) leaves the editor alone.

## Traps

- 4π vs 2π (factor ~2); per 30 d vs per year vs per day.
- Q_NASA vs ICRP60; E vs organ H vs point H vs D vs G.
- Slab point-H curves (NTRS 20170005580) are not 4π-sphere values.
- Wilson's "Feb 1956" is a 10× Sep-89 proxy; Townsend 2006 is Carrington-normalised.
- Shavers Table 4 is GCR+SPE combined.

## UNVERIFIED

NRHO inclination; Slaba Fig. 16 geometry and Q; Cucinotta Table 2.8 φ and Q;
NTRS 20040100724 Q and year; ERSA/IDA placement; Liulin-MO TGO; Schwadron 2018
LLO 1.55 mSv/d time frame (value itself LIT via George 2024); all graph-read values.
Zeitlin et al. 2013 Science 340, 1080 (RAD cruise original) not in Resources: quoted via Guo 2015.
