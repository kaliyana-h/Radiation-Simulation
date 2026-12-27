"""Job runner: non-blocking, converge-by-error evaluation of habitat designs.

The GUI must stay responsive while TOPAS grinds, and a single short run is too
noisy to put a safety verdict on. This module solves both:

  * Each submitted design runs in a background thread (the GUI polls a Job).
  * Statistics are built by *batching*: independent-seed runs are accumulated and
    the dose mean +/- standard error tracked after each batch. Batches stop when
    the relative error drops below a target (converged) or a batch cap is hit.
    This is the cheap, embarrassingly-parallel route to a trustworthy number and
    gives a natural progress signal (batches done / cap).

`JobRunner` is an abstract interface; `LocalThreadRunner` is the in-process
implementation (thread pool + lock). A future shared-server deployment can
implement the same interface over a real queue (Celery/RQ) without touching the
GUI or the dosimetry.
"""
from __future__ import annotations

import os
import statistics
import threading
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Callable, Optional

from .spec import HabitatSpec
from .bridge import RunTier, RunResult, QUICK_LOOK, run_design, SPEScenario, SourceBias
from .dosimetry import (assess_composition, GCR_COMPOSITION, GcrModel,
                        current_model, use_model, provenance,
                        FLOOD_LIS_FORM, active_composition, _load_make_source,
                        horizon_stamp, _gcr_thinwall_applies)


# ----------------------------------------------------------------------
# Converged result (duck-types as a RunResult for dosimetry.assess)
# ----------------------------------------------------------------------
@dataclass
class ConvergedResult:
    """Batch-combined estimate. Exposes .dose_gy / .fluence_outside / .tier so it
    drops straight into dosimetry.assess() like a single RunResult."""
    spec: HabitatSpec
    tier: RunTier
    n_batches: int
    total_primaries: int
    wall_seconds: float
    dose_gy: Optional[float] = None
    phantom_doseeq_sv: Optional[float] = None   # central phantom, LET-weighted (ICRP-60 Q)
    phantom_doseeq_nasa_sv: Optional[float] = None  # same phantom, NASA/Cucinotta Q twin
    skin_dose_gy: Optional[float] = None        # habitat-wide inner-wall lining
    skin_doseeq_sv: Optional[float] = None      # same lining, LET-weighted (ICRP-60 Q)
    skin_doseeq_nasa_sv: Optional[float] = None  # same lining, NASA/Cucinotta Q twin
    neutron_doseeq_fraction: Optional[float] = None  # H_neutron / H_total on the skin lining
    neutral_dose_fraction: Optional[float] = None    # D_neutral-entry / D_total, skin
    neutron_abs_fraction: Optional[float] = None     # D_neutron-entry / D_total, skin
    si_to_skin_ratio: Optional[float] = None          # D_Si / D_skin (thin Si detector)
    si_charged_to_skin_ratio: Optional[float] = None  # D_Si,charged-entry / D_skin
    si_neutral_to_skin_ratio: Optional[float] = None  # D_Si,neutral-entry / D_skin
    si_neutron_to_skin_ratio: Optional[float] = None  # D_Si,neutron-entry / D_skin
    si_gamma_to_skin_ratio: Optional[float] = None    # D_Si,gamma-entry / D_skin
    si_doseeq_charged_to_skin_ratio: Optional[float] = None  # H_Si,charged / D_skin
    si_charged_let_ratios: Optional[tuple] = None     # per water-LET bin D_Si,charged / D_skin
    dose_rel_err: Optional[float] = None        # standard error / mean
    skin_dose_rel_err: Optional[float] = None   # standard error / mean (skin)
    si_charged_rel_err: Optional[float] = None  # standard error / mean (Si charged dose)
    si_neutral_rel_err: Optional[float] = None  # standard error / mean (Si neutral dose)
    si_doseeq_charged_rel_err: Optional[float] = None  # standard error / mean (Si charged H)
    # Batch standard error / mean of the dose-equivalent tallies themselves. The
    # absorbed errors above miss the quality-factor scatter: one rare high-LET track
    # through the small phantom moves H far more than D (measured al19 full tier,
    # 2026-11-08: phantom Q-bar 1.7-3.2 across plain-source runs).
    phantom_doseeq_rel_err: Optional[float] = None
    phantom_doseeq_nasa_rel_err: Optional[float] = None
    skin_doseeq_rel_err: Optional[float] = None
    skin_doseeq_nasa_rel_err: Optional[float] = None
    fluence_inside: Optional[float] = None
    fluence_outside: Optional[float] = None
    per_batch_dose: list[float] = field(default_factory=list)
    # per-batch phantom dose equivalent (Sv per batch), kept so a heavy-tailed
    # estimator can be diagnosed (largest-batch share) after the run
    per_batch_phantom_doseeq: list[float] = field(default_factory=list)
    returncode: int = 0
    log_tail: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and self.dose_gy is not None

    @property
    def transmission(self) -> Optional[float]:
        if self.fluence_inside is None or not self.fluence_outside:
            return None
        return self.fluence_inside / self.fluence_outside

    @property
    def phantom_batches(self) -> int:
        """How many batches dose_rel_err was actually estimated from. Callers
        must not quote the error bar without checking this: a stdev from 2
        samples is not an error estimate (see PHANTOM_MIN_BATCHES in gui.py)."""
        return len(self.per_batch_dose)


@dataclass
class KernelOnlyResult:
    """Stands in for a Monte Carlo result when no Monte Carlo was run: a GCR job
    whose wall is below the thin-wall crossover (dosimetry._gcr_thinwall_applies),
    or a solar-particle-event-only job at any wall thickness.
    There the headline is the precomputed thin-wall kernel fold and the SPE gate is
    the precomputed SPE fold; both read only the design, so the flood run that used
    to be launched first (5-10 min) was discarded unread (review 2026-12-08 #4).
    Carries the design and tier so the GUI and report can treat it like a finished
    result; dose fields are absent on purpose, so any flood-only code path reached by
    mistake fails loudly rather than reporting a number nobody computed."""
    spec: HabitatSpec
    tier: RunTier
    n_batches: int = 0
    total_primaries: int = 0
    wall_seconds: float = 0.0
    kernel_only: bool = True
    returncode: int = 0
    log_tail: str = ""

    @property
    def ok(self) -> bool:
        return True

    @property
    def transmission(self) -> Optional[float]:
        return None


def kernel_only_applies(job: "Job") -> bool:
    """True when a job can be answered from precomputed kernels alone, with no run-time
    Monte Carlo: any SPE-only job (assess_spe folds the event kernel at every depth and
    reads nothing but the design), or a GCR job below the thin-wall crossover. LUNARSIM_THINWALL_MC=1 restores the old behaviour (flood run
    first) for diagnostics."""
    if os.environ.get("LUNARSIM_THINWALL_MC", "").strip() in ("1", "true", "yes"):
        return False
    if job.spe is not None and not job.combined:
        return True
    if not (job.combined or job.composition):
        return False
    try:
        return bool(_gcr_thinwall_applies(
            job.spec, orbit=bool(getattr(job.tier, "orbit", False))))
    except Exception:                     # kernel missing/unreadable: run the MC
        return False


def _combine(spec: HabitatSpec, tier: RunTier,
             batches: list[RunResult]) -> ConvergedResult:
    doses = [b.dose_gy for b in batches if b.dose_gy is not None]
    phaneq = [b.phantom_doseeq_sv for b in batches if b.phantom_doseeq_sv is not None]
    phaneq_n = [b.phantom_doseeq_nasa_sv for b in batches if b.phantom_doseeq_nasa_sv is not None]
    skin = [b.skin_dose_gy for b in batches if b.skin_dose_gy is not None]
    skineq = [b.skin_doseeq_sv for b in batches if b.skin_doseeq_sv is not None]
    skineq_n = [b.skin_doseeq_nasa_sv for b in batches if b.skin_doseeq_nasa_sv is not None]
    neu_frac = [b.neutron_doseeq_fraction for b in batches if b.neutron_doseeq_fraction is not None]
    ntl_frac = [b.neutral_dose_fraction for b in batches if b.neutral_dose_fraction is not None]
    nab_frac = [b.neutron_abs_fraction for b in batches if b.neutron_abs_fraction is not None]
    si_ratios = {}
    for key in ("si_to_skin_ratio", "si_charged_to_skin_ratio", "si_neutral_to_skin_ratio",
                "si_neutron_to_skin_ratio", "si_gamma_to_skin_ratio",
                "si_doseeq_charged_to_skin_ratio"):
        vals = [getattr(b, key, None) for b in batches if getattr(b, key, None) is not None]
        si_ratios[key] = statistics.fmean(vals) if vals else None
    # LET spectrum: bin-wise mean, only when every batch carries a full spectrum
    let = [getattr(b, "si_charged_let_ratios", None) for b in batches]
    si_ratios["si_charged_let_ratios"] = (
        tuple(statistics.fmean(col) for col in zip(*let))
        if let and all(t is not None for t in let) else None)
    fin = [b.fluence_inside for b in batches if b.fluence_inside is not None]
    fout = [b.fluence_outside for b in batches if b.fluence_outside is not None]
    n = len(doses)
    mean = statistics.fmean(doses) if doses else None
    rel = None
    if n >= 2 and mean:
        sem = statistics.stdev(doses) / (n ** 0.5)     # standard error of mean
        rel = sem / mean
    skin_mean = statistics.fmean(skin) if skin else None
    skin_rel = None
    if len(skin) >= 2 and skin_mean:
        skin_rel = statistics.stdev(skin) / (len(skin) ** 0.5) / skin_mean
    # The thin Si detector's own scatter: per-batch Si channel dose (skin x ratio,
    # so the skin/Si correlation is kept), not the skin's error borrowed.
    def si_rel(key):
        dose = [b.skin_dose_gy * getattr(b, key, None) for b in batches
                if b.skin_dose_gy is not None and getattr(b, key, None) is not None]
        m = statistics.fmean(dose) if dose else None
        if len(dose) >= 2 and m:
            return statistics.stdev(dose) / (len(dose) ** 0.5) / m
        return None
    def sem_rel(vals):
        m = statistics.fmean(vals) if vals else None
        if len(vals) >= 2 and m:
            return statistics.stdev(vals) / (len(vals) ** 0.5) / m
        return None
    return ConvergedResult(
        spec=spec, tier=tier, n_batches=len(batches),
        total_primaries=tier.total_primaries * len(batches),
        wall_seconds=sum(b.wall_seconds for b in batches),
        dose_gy=mean, dose_rel_err=rel,
        phantom_doseeq_sv=statistics.fmean(phaneq) if phaneq else None,
        phantom_doseeq_nasa_sv=statistics.fmean(phaneq_n) if phaneq_n else None,
        skin_dose_gy=skin_mean, skin_dose_rel_err=skin_rel,
        skin_doseeq_sv=statistics.fmean(skineq) if skineq else None,
        skin_doseeq_nasa_sv=statistics.fmean(skineq_n) if skineq_n else None,
        # a stable per-species ratio across batches -- a plain mean is fine
        neutron_doseeq_fraction=statistics.fmean(neu_frac) if neu_frac else None,
        neutral_dose_fraction=statistics.fmean(ntl_frac) if ntl_frac else None,
        neutron_abs_fraction=statistics.fmean(nab_frac) if nab_frac else None,
        **si_ratios,
        si_charged_rel_err=si_rel("si_charged_to_skin_ratio"),
        si_neutral_rel_err=si_rel("si_neutral_to_skin_ratio"),
        si_doseeq_charged_rel_err=si_rel("si_doseeq_charged_to_skin_ratio"),
        phantom_doseeq_rel_err=sem_rel(phaneq),
        phantom_doseeq_nasa_rel_err=sem_rel(phaneq_n),
        skin_doseeq_rel_err=sem_rel(skineq),
        skin_doseeq_nasa_rel_err=sem_rel(skineq_n),
        fluence_inside=statistics.fmean(fin) if fin else None,
        fluence_outside=statistics.fmean(fout) if fout else None,
        per_batch_dose=doses,
        per_batch_phantom_doseeq=phaneq,
        returncode=0 if batches and all(b.returncode == 0 for b in batches) else 1,
        log_tail=batches[-1].log_tail if batches else "",
    )


# ----------------------------------------------------------------------
# Converge-by-error driver (blocking; the runner calls this in a thread)
# ----------------------------------------------------------------------
# Small-sample upper-confidence inflation for the STOPPING decision only.
#
# A relative error is sem/mean with sem = s/sqrt(n); the sample stdev s is itself
# a random variable that, for the small n a batch loop reaches (2-12), sits BELOW
# the true sigma more often than above it -- (n-1)s^2/sigma^2 ~ chi^2_{n-1}, a
# right-skewed law whose median is below its mean. So the point-estimate rel_err
# is skewed LOW and the loop can stop on a lucky draw that merely LOOKS converged
# (the measured 326->212 phantom collapse: a run that floor-stopped on a small
# n=4 SE, then fell by a third once forced to 12 batches). The cure is to stop not
# when the point estimate is within target but when its one-sided upper confidence
# bound is: multiply the rel_err by sqrt((n-1)/chi^2_{n-1,alpha}), the 84% (one-
# sigma) upper bound on sigma. The factor is huge at n=2-3 (a stop is essentially
# forbidden until s means something) and relaxes to ~1 as n grows, so run length
# adapts to when the error estimate is trustworthy instead of a fixed floor. It
# gates ONLY the stop test; the REPORTED error bars stay the raw sem/mean.
#
# Frozen table (Wilson-Hilferty chi^2 quantile, one-sided 84%), n = 2..MAX_BATCHES.
_GATE_CONF_FACTOR = {2: 5.822, 3: 2.403, 4: 1.885, 5: 1.671, 6: 1.552,
                     7: 1.475, 8: 1.421, 9: 1.381, 10: 1.349, 11: 1.324,
                     12: 1.303}


def _gate_inflation(n: Optional[int]) -> float:
    """Upper-confidence multiplier applied to a rel_err in a STOP decision only.

    n is the number of independent batches the error estimate was built from (for
    the round-robin composition loop every species shares the same n = rounds, so
    one factor inflates the flux-weighted combined error correctly). Returns 1.0
    when n is unknown or already large enough that s is trustworthy; clamps to the
    smallest tabulated inflation above the table (n > MAX_BATCHES should not occur)."""
    if n is None or n < 2:
        return 1.0
    if n in _GATE_CONF_FACTOR:
        return _GATE_CONF_FACTOR[n]
    return _GATE_CONF_FACTOR[max(_GATE_CONF_FACTOR)]  # n beyond the loop cap


def _pick_rel(skin: Optional[float], phantom: Optional[float],
              converge_on: str, phantom_slack: float = 1.0) -> Optional[float]:
    """Pick the relative error a convergence loop watches from a (skin, phantom)
    pair.

    "skin"    the habitat-wide inner-wall lining -- the workshop headline score.
    "phantom" the central crew point dose -- the crew-representative geometry,
              but ~135x less scoring mass and correspondingly noisier.
    "both"    require BOTH below target; the binding (larger) error drives the
              loop, so neither number is reported converged while it is still
              imprecise. Returns None until both have an error estimate
              (>=2 batches), so the loop never stops on a half-measured pair.

    phantom_slack gives the phantom its OWN, looser target without needing a
    second target argument threaded through every caller: its error is divided
    by the slack before the comparison, so slack=2.0 holds the phantom to 2x
    target_rel_err while the skin stays at target. This matters because the two
    converge at wildly different rates -- the skin is done in ~2 rounds and never
    improves, the phantom is a 1/sqrt(N) grind -- so a single shared target makes
    the phantom set the entire run length (measured: 12 rounds / ~17 h to reach
    4.9%, vs ~4 rounds to reach 10%).

    NOTE: with slack != 1 the return value is a TARGET-NORMALISED error, not a
    raw one -- it is only meaningful against target_rel_err. Never display it as
    an error bar; the reported bars come from the dose-equivalent rel_errs
    (skin_doseeq_rel_err / phantom_doseeq_rel_err, absorbed fallback)."""
    if converge_on == "skin":
        return skin
    if converge_on == "phantom":
        return None if phantom is None else phantom / phantom_slack
    if skin is None or phantom is None:
        return None
    return max(skin, phantom / phantom_slack)


def _eq_first(eq: Optional[float], absorbed: Optional[float]) -> Optional[float]:
    """The error of the REPORTED quantity. Every headline is a dose equivalent
    (mSv), whose batch scatter carries the Q-bar scatter on top of the absorbed
    scatter (phantom Q-bar spans ~1.7-3.2 across runs), so the gate and the error
    bars use the dose-equivalent rel_err. Falls back to the absorbed one only when
    no dose-equivalent error exists (a scorer CSV missing, or an old result)."""
    return eq if eq is not None else absorbed


def _assess_rel(a) -> Optional[float]:
    """_eq_first for a DoseAssessment (None-safe)."""
    return None if a is None else _eq_first(a.eq_rel_err, a.rel_err)


def _rel_err_of(combined, converge_on: str,
                phantom_slack: float = 1.0) -> Optional[float]:
    """_pick_rel for a ConvergedResult or ConvergedComposition, on the
    dose-equivalent errors where present (see _eq_first)."""
    return _pick_rel(
        _eq_first(getattr(combined, "skin_doseeq_rel_err", None),
                  combined.skin_dose_rel_err),
        _eq_first(getattr(combined, "phantom_doseeq_rel_err", None),
                  combined.dose_rel_err),
        converge_on, phantom_slack)


def run_converged(spec: HabitatSpec, tier: RunTier = QUICK_LOOK,
                  target_rel_err: float = 0.10,
                  min_batches: int = 2, max_batches: int = 8,
                  converge_on: str = "phantom", phantom_slack: float = 1.0,
                  particle: str = "proton", ion_z: int = 1, ion_a: int = 1,
                  spe: Optional[SPEScenario] = None,
                  progress_cb: Optional[Callable[[int, int, Optional[float]], None]] = None,
                  cancel_cb: Optional[Callable[[], bool]] = None) -> ConvergedResult:
    """Run independent-seed batches until the chosen dose relative error <= target.

    converge_on selects which quantity must converge: "phantom" (central crew
    point dose, default), "skin" (habitat-wide inner-wall lining) or "both";
    phantom_slack lets the phantom run to a looser target than the skin (see
    _pick_rel). particle/ion_z/ion_a select the GCR species (default
    protons); passing `spe` instead runs the design under a solar-particle-event
    cone source (protons) and the result is scored with dosimetry.assess_spe.
    progress_cb(done, cap, rel_err) reports that same quantity. cancel_cb() ->
    True stops cleanly between batches."""
    batches: list[RunResult] = []
    for i in range(max_batches):
        if cancel_cb and cancel_cb():
            break
        res = run_design(spec, tier, seed=i + 1, keep=False,
                         particle=particle, ion_z=ion_z, ion_a=ion_a, spe=spe,
                         cancel_cb=cancel_cb)
        if not res.ok:
            # surface the failure immediately rather than averaging garbage
            cr = _combine(spec, tier, batches)
            cr.returncode = res.returncode or 1
            cr.log_tail = res.log_tail
            return cr
        batches.append(res)
        combined = _combine(spec, tier, batches)
        rel = _rel_err_of(combined, converge_on, phantom_slack)
        if progress_cb:
            progress_cb(len(batches), max_batches, rel)
        # Stop on the upper-confidence bound, not the (skew-low) point estimate.
        if len(batches) >= min_batches and rel is not None \
                and rel * _gate_inflation(len(batches)) <= target_rel_err:
            break
    return _combine(spec, tier, batches)


# ----------------------------------------------------------------------
# Multi-species GCR composition (protons + heavy ions, summed)
# ----------------------------------------------------------------------
# Heavy ions (alpha + HZE) carry a large share of the GCR dose despite being a
# small fraction by number, so a proton-only run underestimates the absolute
# scale. We transport each species in its OWN converged run (so the wall's
# species-dependent shielding/fragmentation is real) and sum the per-species
# normalised dose rates in dosimetry.assess_composition.
#
# HISTORICAL: minor HZE species (C/Si/Fe) used to be capped at 2 batches
# (_MINOR_MAX_BATCHES below) to save wall-time; the cap was then lifted so every
# species got the full max_batches, because the SOLID central phantom catches
# rare heavy-ion Bragg-peak stops and its PER-SPECIES dose only converges with a
# full budget. Both schemes asked the wrong question: neither a fixed cap nor
# per-species convergence tracks the error on the SUMMED dose, which is the only
# number the student ever sees. run_composition now converges that sum directly
# (see its docstring), which makes both constants moot. Retained for reference /
# a future cheap tier.
_DOMINANT_ABUNDANCE = 0.05      # (retired) abundance threshold for the full budget
_MINOR_MAX_BATCHES = 2          # (retired) former cap for the rare HZE species

# Per-primary TOPAS cost scales ~ with total beam energy = T_per_nuc * A, so a
# heavy ion is ~A times costlier than a proton of the same per-nucleon energy.
# Heavy species are also MINOR dose contributors (C ~6%, Si ~2%, Fe ~0.4%), so
# their statistical noise barely moves the summed score (a 2% contributor at 20%
# rel-err adds 0.4% to the combined error). We therefore scale each species'
# histories by ~1/A (referenced to He, A=4, so the dominant H/He keep full
# statistics), which equalises per-batch wall-time across species instead of
# letting Si/Fe batches run ~A times longer. Floored so the rarest ions still
# get a usable sample.
_COST_REF_A = 4                 # reference mass (He) for equal-cost history scaling
_MIN_HISTORIES = 8              # floor so heavy ions keep a usable sample


def _species_tier(tier: RunTier, a: int) -> RunTier:
    """Clone `tier` with histories scaled ~1/A so each species' batch costs about
    the same wall-time. Ions up to He (A<=4) are unscaled."""
    scale = min(1.0, _COST_REF_A / a)
    hist = max(_MIN_HISTORIES, round(tier.histories * scale))
    return replace(tier, histories=hist)


@dataclass
class ConvergedComposition:
    """Batch-combined estimate over a GCR composition. Holds one ConvergedResult
    per species and the combined statistics. Duck-types the attributes the GUI
    reads off a ConvergedResult; the dose itself is produced by
    dosimetry.assess_composition(self.species_results, ...)."""
    spec: HabitatSpec
    tier: RunTier
    species_results: list           # list[(species_tuple, ConvergedResult)]
    n_batches: int = 0
    total_primaries: int = 0
    wall_seconds: float = 0.0
    dose_rel_err: Optional[float] = None        # combined (central phantom)
    skin_dose_rel_err: Optional[float] = None   # combined (habitat-wide skin)
    # combined ICRP dose-equivalent errors -- what the gate and the GUI bars use
    # (the absorbed ones above stay for absorbed-dose rows; see _eq_first)
    phantom_doseeq_rel_err: Optional[float] = None
    skin_doseeq_rel_err: Optional[float] = None
    returncode: int = 0
    log_tail: str = ""
    # the GCR model the beam was generated under -- pass it back to
    # assess_composition(model=...) so the flux normalisation matches the beam
    model: Optional[GcrModel] = None
    provenance: Optional[dict] = None
    # flood primary-energy sampling ("continuous" | "stratified") and its bands;
    # stratified also records the per-species band probabilities and the
    # histories/source each band ran at in its final round (diagnostics only)
    sampling: str = "continuous"
    strata: int = 1
    band_fractions: Optional[dict] = None
    band_histories: Optional[dict] = None

    @property
    def ok(self) -> bool:
        return (self.returncode == 0 and bool(self.species_results)
                and all(r.ok for _, r in self.species_results))

    @property
    def transmission(self) -> Optional[float]:
        # report the proton (first / dominant) species as representative
        return self.species_results[0][1].transmission if self.species_results else None

    @property
    def phantom_batches(self) -> int:
        """Batches behind the combined phantom error -- the MINIMUM over species,
        not the total. The combined estimate is only as sound as its weakest
        species, and n_batches (rounds x species) flatters it badly: 5 species x
        2 rounds reads as 10 but is still a 2-sample stdev per species."""
        if not self.species_results:
            return 0
        return min(r.phantom_batches for _, r in self.species_results)


# ----------------------------------------------------------------------
# Energy-stratified flood (opt-in; LUNARSIM_FLOOD_SAMPLING=stratified)
# ----------------------------------------------------------------------
# The phantom's relative error stalls at ~9-16% at the 12-round cap because its
# dose is carried by rare high-energy primaries (dose is tail-dominated), which a
# continuous run samples in proportion to their (small) flux. Stratifying the
# primary ENERGY fixes the band populations instead of leaving them to chance and,
# after a pilot, lets the high-variance bands take more histories (Neyman).
#
# Estimator (combined ratio, unbiased for any allocation): the spectrum is cut
# into K log-energy bands (make_source.stratum_spectrum, shared edges + guard
# point); band k has TOPAS probability p_k (sums to 1). Each round runs every band
# once with N_k primaries; its extensive tallies X (doses, fluences) recombine to
#     X_virtual = N_ref * sum_k p_k * X_k / N_k ,   N_ref = the species tier's N,
# i.e. exactly what one continuous run of N_ref primaries estimates. Ratio tallies
# (skin fractions, Si ratios) recombine weighted by their denominator's virtual
# share. Each round's virtual result is an ordinary RunResult, so _combine, the
# chi^2 gate (n = rounds) and assess_composition are reused unchanged -- the
# fluence normalisation divides virtual dose by virtual fluence, both stratified.
#
# Cost caveat: TOPAS has no primary-energy filter, so each band is its own run
# (its own init). Whether stratification wins at MATCHED WALLTIME is what the PC
# comparison (paper/stratified_flood_compare.py) decides; the default stays
# continuous until the user adopts it.
FLOOD_SAMPLING_ENV = "LUNARSIM_FLOOD_SAMPLING"
SAMPLING_MODES = ("continuous", "stratified")
DEFAULT_STRATA = 4
STRAT_PILOT_ROUNDS = 2          # proportional allocation; then frozen Neyman
STRAT_DEFENSIVE = 0.25          # proportional share kept in the Neyman mix

_EXTENSIVE_FIELDS = ("dose_gy", "phantom_doseeq_sv", "phantom_doseeq_nasa_sv",
                     "skin_dose_gy", "skin_doseeq_sv", "skin_doseeq_nasa_sv",
                     "fluence_inside", "fluence_outside")
# ratio tally -> the extensive tally it is a fraction of
_RATIO_BASE = {
    "neutron_doseeq_fraction": "skin_doseeq_sv",
    "neutral_dose_fraction": "skin_dose_gy",
    "neutron_abs_fraction": "skin_dose_gy",
    "si_to_skin_ratio": "skin_dose_gy",
    "si_charged_to_skin_ratio": "skin_dose_gy",
    "si_neutral_to_skin_ratio": "skin_dose_gy",
    "si_neutron_to_skin_ratio": "skin_dose_gy",
    "si_gamma_to_skin_ratio": "skin_dose_gy",
    "si_doseeq_charged_to_skin_ratio": "skin_dose_gy",
}


def default_flood_sampling() -> str:
    """LUNARSIM_FLOOD_SAMPLING, default "continuous" (the validated path)."""
    v = os.environ.get(FLOOD_SAMPLING_ENV, "").strip().lower() or "continuous"
    if v not in SAMPLING_MODES:
        raise ValueError(f"{FLOOD_SAMPLING_ENV}={v!r}; expected one of {SAMPLING_MODES}")
    return v


def band_fractions(phi_mv: float, z: int, a: int, strata: int) -> list[float]:
    """p_k of one species under the ACTIVE model -- the same make_source instance
    (and so the same spectrum) the band beams are generated from."""
    ms = _load_make_source()
    e, w = ms.gcr_spectrum(phi_mv, z=z, a=a)
    return ms.stratum_fractions(e, w, strata)


def _stratified_virtual(sp_tier: RunTier, bands: list, p: list) -> RunResult:
    """One round's band runs -> the RunResult a continuous run of sp_tier would
    estimate (see the block comment above). A tally missing from any band with
    p_k > 0 is None in the result."""
    n_ref = sp_tier.total_primaries
    live = [(pk, b) for pk, b in zip(p, bands) if pk > 0]
    out = {}
    for f in _EXTENSIVE_FIELDS:
        vals = [getattr(b, f) for _, b in live]
        out[f] = (None if any(v is None for v in vals) else
                  n_ref * sum(pk * v / b.tier.total_primaries
                              for (pk, b), v in zip(live, vals)))

    def weights(base):
        w = []
        for pk, b in live:
            x = getattr(b, base)
            w.append(None if x is None else pk * x / b.tier.total_primaries)
        return w

    for f, base in _RATIO_BASE.items():
        w, vals = weights(base), [getattr(b, f) for _, b in live]
        if any(v is None for v in vals) or any(x is None for x in w) or not sum(w):
            out[f] = None
        else:
            out[f] = sum(x * v for x, v in zip(w, vals)) / sum(w)
    lets = [b.si_charged_let_ratios for _, b in live]
    w = weights("skin_dose_gy")
    if lets and all(t is not None for t in lets) and all(x is not None for x in w) \
            and sum(w) and len({len(t) for t in lets}) == 1:
        out["si_charged_let_ratios"] = tuple(
            sum(x * col[i] for x, col in zip(w, lets)) / sum(w)
            for i in range(len(lets[0])))
    else:
        out["si_charged_let_ratios"] = None
    return RunResult(spec=bands[0].spec, tier=sp_tier, run_dir=bands[0].run_dir,
                     returncode=max(b.returncode for b in bands),
                     wall_seconds=sum(b.wall_seconds for b in bands),
                     log_tail=bands[-1].log_tail, **out)


def _proportional_histories(p: list, sp_tier: RunTier) -> list[int]:
    """Pilot allocation N_k = p_k * N_ref, as histories per source (floor 1)."""
    return [max(1, round(pk * sp_tier.histories)) for pk in p]


def _neyman_histories(p: list, sigma: list, cost: list, budget_s: float,
                      sources: int, alpha: float = STRAT_DEFENSIVE) -> list[int]:
    """Histories/source per band for one round of `budget_s` wall-seconds.

    Neyman with cost: N_k ~ p_k sigma_k / sqrt(c_k), mixed (1-alpha):alpha with the
    proportional N_k ~ p_k at the SAME budget (defensive: a band whose pilot
    variance read ~0 keeps a share), then floored at 1 history/source. sigma is the
    per-primary stdev of the phantom dose, cost the wall-seconds per primary. The
    allocation only affects efficiency -- the estimator is unbiased for any N_k."""
    if budget_s <= 0 or any(c <= 0 for c in cost):
        raise ValueError("budget and per-primary costs must be positive")
    prop = [pk for pk in p]
    s_prop = sum(c * x for c, x in zip(cost, prop))
    n_prop = [budget_s * x / s_prop for x in prop]
    ney = [pk * sk / c ** 0.5 for pk, sk, c in zip(p, sigma, cost)]
    s_ney = sum(c * x for c, x in zip(cost, ney))
    if s_ney > 0:
        n_ney = [budget_s * x / s_ney for x in ney]
        n = [(1 - alpha) * a + alpha * b for a, b in zip(n_ney, n_prop)]
    else:                       # no variance information at all -> proportional
        n = n_prop
    return [max(1, round(x / sources)) for x in n]


# ----------------------------------------------------------------------
# Production default for the weighted disc source (GUI / Runner jobs only)
# ----------------------------------------------------------------------
SOURCE_BIAS_ENV = "LUNARSIM_SOURCE_BIAS"     # "auto" (default) | "off"
DEFAULT_SOURCE_BIAS = SourceBias(fraction=0.2, margin_cm=40.0)
# Above this overhead areal density the bias buys nothing: the measured phantom
# figure of merit is 11-18x at 19 and 54 g/cm2 but ~1x at the 150 g/cm2 buried
# habitat (+13% wall time), where the secondary field has lost the memory of
# where the primary entered. The weights are unbiased at all three depths, so
# the threshold trades efficiency only, never the answer.
BIAS_MAX_GCM2 = 100.0


def default_source_bias(spec: HabitatSpec) -> Optional[SourceBias]:
    """The source bias a production (Runner) GCR job should use, or None for the
    plain Beam source.

    Generator-level importance sampling with per-primary weights p/q (Allison et
    al. 2016, NIM A 835, sec. 5.1) leaves every weight-honouring tally unbiased;
    validated against the plain beam at al19 / al54 / buried150 for protons,
    ions and full composition (weighted_source_fom.py). Uses only the phantom's
    position and size, so it is target-blind. Set LUNARSIM_SOURCE_BIAS=off to
    get the plain beam everywhere. Paper harnesses pass source_bias explicitly
    and are not affected; run_composition's own default stays None."""
    mode = os.environ.get(SOURCE_BIAS_ENV, "auto").strip().lower()
    if mode in ("off", "0", "none", "false", "no"):
        return None
    if mode not in ("auto", "on", "1", "true", "yes", ""):
        raise ValueError(f"{SOURCE_BIAS_ENV}={mode!r}: expected 'auto' or 'off'")
    if spec.areal_density_gcm2() > BIAS_MAX_GCM2:
        return None
    return DEFAULT_SOURCE_BIAS


def run_composition(spec: HabitatSpec, tier: RunTier = QUICK_LOOK,
                    target_rel_err: float = 0.05,
                    min_batches: int = 2, max_batches: int = 12,
                    converge_on: str = "both", phantom_slack: float = 1.0,
                    composition: Optional[list] = None,
                    lis: Optional[str] = None,
                    progress_cb: Optional[Callable[[int, int, Optional[float]], None]] = None,
                    cancel_cb: Optional[Callable[[], bool]] = None,
                    sampling: Optional[str] = None,
                    strata: int = DEFAULT_STRATA,
                    source_bias=None,
                    seed_offset: int = 0) -> ConvergedComposition:
    """Flood (deep) MC driver -- see _run_composition for the full contract.

    The whole driver runs under the flood's GCR model, scoped to this thread
    (dosimetry.use_model): the active configuration's .flood() -- energy LIS form
    (or `lis` if given) and the coherent 5-ion matthia2013 group model in place of
    the 'perelement' thin-kernel model -- for BOTH the make_source beam
    subprocesses spawned here (bridge passes the model env explicitly) AND the
    in-process flux normalization. Nothing global is mutated, so a thin-wall fold
    rendered concurrently in another GUI thread cannot change this run's model.
    The result carries the model (and a provenance stamp) for assess_composition.

    sampling selects how each species' primary ENERGY is sampled:
      "continuous" (default) -- one run per species per round over the full
                     spectrum; the validated production path.
      "stratified" -- the spectrum is cut into `strata` log-energy bands, each run
                     separately and recombined with the band probabilities
                     (_run_composition_stratified). Same expectation, lower
                     phantom variance per wall-second; opt-in until the PC
                     paired comparison (paper/stratified_flood_compare.py).
    None reads LUNARSIM_FLOOD_SAMPLING (default "continuous").

    source_bias=bridge.SourceBias(...) runs every species' GCR discs as the
    weighted phantom-biased WeightedDiscBeam source (continuous sampling only;
    needs the extension build). None (default) = plain Beam, unchanged.

    seed_offset shifts every batch seed (round r uses seed r + 1 + seed_offset;
    continuous sampling only). 0 (default) = the historical seeds 1..N, so a rerun
    REPLAYS the same sample; a non-zero offset draws an independent one."""
    sampling = sampling or default_flood_sampling()
    if sampling not in SAMPLING_MODES:
        raise ValueError(f"sampling must be one of {SAMPLING_MODES}, got {sampling!r}")
    if source_bias is not None and sampling != "continuous":
        raise ValueError("source_bias is only supported with continuous sampling")
    if seed_offset and sampling != "continuous":
        raise ValueError("seed_offset is only supported with continuous sampling")
    model = current_model().flood()
    if lis:
        model = replace(model, lis_form=lis)
    with use_model(model):
        if sampling == "stratified":
            comp = _run_composition_stratified(
                spec, tier, target_rel_err, min_batches, max_batches, converge_on,
                phantom_slack, composition, model, progress_cb, cancel_cb, strata)
        else:
            comp = _run_composition(
                spec, tier, target_rel_err, min_batches, max_batches, converge_on,
                phantom_slack, composition, model, progress_cb, cancel_cb,
                source_bias=source_bias, seed_offset=seed_offset)
    comp.model = model
    extra = {} if sampling == "continuous" else {"sampling": sampling,
                                                  "strata": comp.strata}
    if source_bias is not None:
        extra["source_bias_f"] = float(source_bias.fraction)
        extra["source_bias_margin_cm"] = float(source_bias.margin_cm)
    comp.provenance = provenance(model, engine="flood", **extra,
                                 **horizon_stamp(tier))
    return comp


def _run_composition(spec: HabitatSpec, tier: RunTier = QUICK_LOOK,
                     target_rel_err: float = 0.05,
                     min_batches: int = 2, max_batches: int = 12,
                     converge_on: str = "both", phantom_slack: float = 1.0,
                     composition: Optional[list] = None,
                     model: Optional[GcrModel] = None,
                     progress_cb: Optional[Callable[[int, int, Optional[float]], None]] = None,
                     cancel_cb: Optional[Callable[[], bool]] = None,
                     source_bias=None, seed_offset: int = 0) -> ConvergedComposition:
    """Run every GCR species round-robin and converge on the COMBINED dose.

    Each species is transported with its own ion/spectrum. One batch of every
    species is run per round; after each round the flux-weighted combined error
    (dosimetry.assess_composition) is tested against target_rel_err on
    `converge_on` (default "both": the habitat-wide skin lining AND the central
    crew phantom), with the phantom allowed phantom_slack x target (see
    _pick_rel -- the two quantities converge at very different rates).

    Converging the SUM rather than each species separately is what makes this
    affordable. The minor HZE species enter the sum weighted by their small real
    abundance (C ~6%, Si ~2%, Fe ~0.4%), so their own statistical noise barely
    propagates into it -- a 2% contributor at 20% rel-err adds 0.4% to the
    combined error. Converging each species to +-5% in its own right therefore
    buys precision the flux weighting immediately discards. Measured on a 3 m
    dome (5 cm Al + 30 cm regolith), the old per-species scheme ran 4 h 21 min
    and C/Si/Fe still never reached +-5% individually (0.097/0.175/0.140, all
    three capped out) -- while the combined skin error was already 0.007, seven
    times better than the target it was being held to.

    progress_cb(rounds_done, max_batches, rel) reports completed rounds; a round
    is one batch of every species, so the denominator is the round budget, not
    the summed batch count.

    `model` is the GCR model for BOTH the beam generation (make_source subprocess)
    and the in-process flux normalisation, so they cannot drift apart. The caller
    (run_composition) scopes it with use_model and defaults it to the flood model:
    FLOOD_LIS_FORM ("energy") -- the form the flood CAL and the 0.310 mGy/day /
    Chang'E-4 / OLTARIS-Total anchors were validated on. Diagnostics that compare
    forms (anchor_crosscheck) pass run_composition an explicit `lis`."""
    model = model or current_model()
    # None -> the composition dictated by the active per-element model (Matthiae
    # abundances under matthia2013, else the shipped GCR_COMPOSITION). An explicit
    # composition always wins. Resolved under the scoped model so the abundance
    # integrals read its LIS form.
    if composition is None:
        composition = active_composition(tier.phi_mv)
    sp_tiers = [(sp, _species_tier(tier, sp[3])) for sp in composition]
    batches: dict[str, list] = {sp[0]: [] for sp in composition}

    def snapshot() -> list:
        """Per-species ConvergedResults from the batches banked so far. Species
        with no batches yet are omitted, so this is only a valid summand after a
        complete round."""
        out = []
        for sp, sp_tier in sp_tiers:
            if batches[sp[0]]:
                out.append((sp, _combine(spec, sp_tier, batches[sp[0]])))
        return out

    rounds = 0
    cancelled = False
    for rnd in range(max_batches):
        for sp, sp_tier in sp_tiers:
            name, particle, z, a, abundance, group = sp
            if cancel_cb and cancel_cb():
                cancelled = True
                break
            res = run_design(spec, sp_tier, seed=rnd + 1 + seed_offset, keep=False,
                             particle=particle, ion_z=z, ion_a=a,
                             cancel_cb=cancel_cb, source_bias=source_bias)
            if not res.ok:
                # a species failed -- surface immediately rather than a partial sum
                return ConvergedComposition(spec=spec, tier=tier,
                                            species_results=snapshot(),
                                            returncode=res.returncode or 1,
                                            log_tail=res.log_tail)
            batches[name].append(res)
        if cancelled:
            # drop the half-finished round so the sum stays balanced across species
            for bl in batches.values():
                del bl[rounds:]
            break
        rounds = rnd + 1

        species_results = snapshot()
        a_skin = assess_composition(species_results, phi_MV=tier.phi_mv, skin=True,
                                    model=model)
        a_phan = assess_composition(species_results, phi_MV=tier.phi_mv, skin=False,
                                    model=model)
        rel = _pick_rel(_assess_rel(a_skin), _assess_rel(a_phan),
                        converge_on, phantom_slack)
        if progress_cb:
            progress_cb(rounds, max_batches, rel)
        # Stop on the upper-confidence bound, not the (skew-low) point estimate:
        # every species shares n = rounds, so one factor inflates the combined err.
        if rounds >= min_batches and rel is not None \
                and rel * _gate_inflation(rounds) <= target_rel_err:
            break

    return _finalize(spec, tier, snapshot(), model)


def _finalize(spec: HabitatSpec, tier: RunTier, species_results: list,
              model: GcrModel) -> ConvergedComposition:
    comp = ConvergedComposition(
        spec=spec, tier=tier, species_results=species_results,
        n_batches=sum(r.n_batches for _, r in species_results),
        total_primaries=sum(r.total_primaries for _, r in species_results),
        wall_seconds=sum(r.wall_seconds for _, r in species_results),
        returncode=0 if species_results and all(r.returncode == 0 for _, r in species_results) else 1,
        log_tail=species_results[-1][1].log_tail if species_results else "",
    )
    # combined statistical error of the summed dose (flux-weighted, in quadrature)
    a_skin = (assess_composition(species_results, phi_MV=tier.phi_mv, skin=True,
                                 model=model) if species_results else None)
    a_phan = (assess_composition(species_results, phi_MV=tier.phi_mv, skin=False,
                                 model=model) if species_results else None)
    comp.skin_dose_rel_err = a_skin.rel_err if a_skin else None
    comp.dose_rel_err = a_phan.rel_err if a_phan else None
    comp.skin_doseeq_rel_err = a_skin.eq_rel_err if a_skin else None
    comp.phantom_doseeq_rel_err = a_phan.eq_rel_err if a_phan else None
    return comp


def _run_composition_stratified(
        spec: HabitatSpec, tier: RunTier = QUICK_LOOK,
        target_rel_err: float = 0.05,
        min_batches: int = 2, max_batches: int = 12,
        converge_on: str = "both", phantom_slack: float = 1.0,
        composition: Optional[list] = None,
        model: Optional[GcrModel] = None,
        progress_cb: Optional[Callable[[int, int, Optional[float]], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
        strata: int = DEFAULT_STRATA) -> ConvergedComposition:
    """_run_composition with every species' primary energy stratified into
    `strata` bands. Same round-robin, same combined-sum chi^2 gate on n = rounds;
    each round of a species is the virtual (recombined) result of one run per band.

    Allocation: rounds 1..STRAT_PILOT_ROUNDS are proportional (N_k = p_k N_ref);
    the allocation is then frozen at the cost-weighted Neyman mix for the rest of
    the run, with the per-round wall budget equal to the pilot's mean round, so
    each round costs about what a pilot round did. Must be called under
    use_model(model) (run_composition does) so p_k and the beams share a spectrum."""
    model = model or current_model()
    if composition is None:
        composition = active_composition(tier.phi_mv)
    sp_tiers = [(sp, _species_tier(tier, sp[3])) for sp in composition]
    fracs = {sp[0]: band_fractions(tier.phi_mv, sp[2], sp[3], strata)
             for sp in composition}
    hist = {sp[0]: _proportional_histories(fracs[sp[0]], st) for sp, st in sp_tiers}
    virtual: dict[str, list] = {sp[0]: [] for sp in composition}
    pilot: dict[str, list] = {sp[0]: [] for sp in composition}   # [round][band] RunResult

    def snapshot() -> list:
        return [(sp, _combine(spec, st, virtual[sp[0]]))
                for sp, st in sp_tiers if virtual[sp[0]]]

    def fail(res) -> ConvergedComposition:
        c = ConvergedComposition(spec=spec, tier=tier, species_results=snapshot(),
                                 returncode=res.returncode or 1, log_tail=res.log_tail,
                                 sampling="stratified", strata=strata,
                                 band_fractions=fracs, band_histories=hist)
        return c

    launched = 0
    rounds = 0
    cancelled = False
    for rnd in range(max_batches):
        for sp, sp_tier in sp_tiers:
            name, particle, z, a, abundance, group = sp
            bands = []
            for k in range(strata):
                if cancel_cb and cancel_cb():
                    cancelled = True
                    break
                bt = replace(sp_tier, histories=hist[name][k])
                res = run_design(spec, bt, seed=rnd * strata + k + 1, keep=False,
                                 particle=particle, ion_z=z, ion_a=a,
                                 cancel_cb=cancel_cb, strata=strata, stratum=k)
                if not res.ok:
                    return fail(res)
                bands.append(res)
                launched += bt.total_primaries
            if cancelled:
                break
            virtual[name].append(_stratified_virtual(sp_tier, bands, fracs[name]))
            if rnd < STRAT_PILOT_ROUNDS:
                pilot[name].append(bands)
        if cancelled:
            for bl in virtual.values():
                del bl[rounds:]
            break
        rounds = rnd + 1

        if rounds == STRAT_PILOT_ROUNDS:
            for sp, sp_tier in sp_tiers:
                hist[sp[0]] = _freeze_neyman(pilot[sp[0]], fracs[sp[0]], sp_tier)

        species_results = snapshot()
        a_skin = assess_composition(species_results, phi_MV=tier.phi_mv, skin=True,
                                    model=model)
        a_phan = assess_composition(species_results, phi_MV=tier.phi_mv, skin=False,
                                    model=model)
        rel = _pick_rel(_assess_rel(a_skin), _assess_rel(a_phan),
                        converge_on, phantom_slack)
        if progress_cb:
            progress_cb(rounds, max_batches, rel)
        if rounds >= min_batches and rel is not None \
                and rel * _gate_inflation(rounds) <= target_rel_err:
            break

    comp = _finalize(spec, tier, snapshot(), model)
    comp.total_primaries = launched     # primaries actually transported (all bands)
    comp.sampling, comp.strata = "stratified", strata
    comp.band_fractions, comp.band_histories = fracs, hist
    return comp


def _freeze_neyman(pilot_rounds: list, p: list, sp_tier: RunTier) -> list[int]:
    """Neyman histories/source from the pilot band runs of one species: sigma_k is
    the per-primary stdev of the phantom dose across pilot rounds, c_k the wall
    per primary (incl. TOPAS init, so tiny bands look dear -- conservative), and
    the budget the mean pilot round's wall."""
    strata = len(p)
    sources = sp_tier.rings * sp_tier.azimuth
    sigma, cost = [], []
    for k in range(strata):
        runs = [r[k] for r in pilot_rounds]
        n = runs[0].tier.total_primaries
        per = [(r.dose_gy or 0.0) / r.tier.total_primaries for r in runs]
        sigma.append(statistics.stdev(per) * n ** 0.5 if len(per) >= 2 else 0.0)
        cost.append(max(statistics.fmean(r.wall_seconds for r in runs), 1e-9) / n)
    budget = statistics.fmean(sum(b.wall_seconds for b in r) for r in pilot_rounds)
    if budget <= 0:
        return _proportional_histories(p, sp_tier)
    return _neyman_histories(p, sigma, cost, budget, sources)


# ----------------------------------------------------------------------
# Job state
# ----------------------------------------------------------------------
class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    ERROR = "error"
    CANCELLED = "cancelled"


@dataclass
class Job:
    id: str
    spec: HabitatSpec
    tier: RunTier
    target_rel_err: float
    max_batches: int
    converge_on: str = "phantom"
    phantom_slack: float = 1.0              # phantom target = slack x target_rel_err
    min_batches: int = 2                    # floor before ANY convergence stop
    composition: bool = False
    spe: Optional[SPEScenario] = None       # set -> single-event SPE run (protons)
    combined: bool = False                  # set -> BOTH gates: GCR MC + instant SPE fold
    status: JobStatus = JobStatus.QUEUED
    phase: str = ""                         # combined run: "gcr" (the only MC phase)
    batches_done: int = 0
    progress_cap: Optional[int] = None      # progress denominator (composition: summed)
    rel_err: Optional[float] = None
    result: Optional[object] = None         # ConvergedResult or ConvergedComposition
    error: Optional[str] = None
    submitted_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    _cancel: bool = False

    @property
    def progress(self) -> float:
        """0..1. Reaches 1 when finished; otherwise batches/cap."""
        if self.status in (JobStatus.DONE, JobStatus.ERROR, JobStatus.CANCELLED):
            return 1.0
        denom = self.progress_cap or self.max_batches
        if denom <= 0:
            return 0.0
        return min(self.batches_done / denom, 0.99)

    @property
    def elapsed(self) -> float:
        end = self.finished_at or time.time()
        return end - (self.started_at or self.submitted_at)


# ----------------------------------------------------------------------
# Runner interface + local implementation
# ----------------------------------------------------------------------
class JobRunner(ABC):
    @abstractmethod
    def submit(self, spec: HabitatSpec, tier: RunTier = QUICK_LOOK,
               target_rel_err: float = 0.10, max_batches: int = 8,
               converge_on: str = "phantom", phantom_slack: float = 1.0,
               min_batches: int = 2, composition: bool = False,
               spe: Optional[SPEScenario] = None, combined: bool = False) -> str: ...

    @abstractmethod
    def get(self, job_id: str) -> Optional[Job]: ...

    @abstractmethod
    def list(self) -> list[Job]: ...

    @abstractmethod
    def cancel(self, job_id: str) -> bool: ...


class LocalThreadRunner(JobRunner):
    """In-process runner. A semaphore caps concurrent TOPAS runs; default 1 runs
    designs strictly serially. Per-run core use is set by $LUNARSIM_THREADS
    (bridge._scoring_threads): 0 = ALL cores (TOPAS auto-detects the full count),
    -n = cores-minus-n. At the workshop volume (a few runs/day) leave
    max_parallel=1 so each design gets the whole box and turns around as fast as
    possible; LUNARSIM_THREADS=-2 gives it all-but-two cores, leaving headroom for
    the OS and the Dash server. Raise max_parallel only if you instead want
    concurrent designs, in which case divide threads-per-run to avoid
    oversubscription."""

    def __init__(self, max_parallel: int = 1):
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._slots = threading.Semaphore(max_parallel)

    # -- interface ----------------------------------------------------
    def submit(self, spec: HabitatSpec, tier: RunTier = QUICK_LOOK,
               target_rel_err: float = 0.10, max_batches: int = 8,
               converge_on: str = "phantom", phantom_slack: float = 1.0,
               min_batches: int = 2, composition: bool = False,
               spe: Optional[SPEScenario] = None, combined: bool = False) -> str:
        spec.validate()
        job = Job(id=uuid.uuid4().hex[:8], spec=spec, tier=tier,
                  target_rel_err=target_rel_err, max_batches=max_batches,
                  converge_on=converge_on, phantom_slack=phantom_slack,
                  min_batches=min_batches, composition=composition, spe=spe,
                  combined=combined)
        with self._lock:
            self._jobs[job.id] = job
        threading.Thread(target=self._worker, args=(job,), daemon=True).start()
        return job.id

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.submitted_at)

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job and job.status in (JobStatus.QUEUED, JobStatus.RUNNING):
                job._cancel = True
                return True
        return False

    # -- worker -------------------------------------------------------
    def _worker(self, job: Job) -> None:
        # Thin-wall kernel folds need no Monte Carlo, so they do not take a slot:
        # they finish at once even while a long MC job holds the only slot.
        if kernel_only_applies(job):
            with self._lock:
                job.status = JobStatus.RUNNING
                job.started_at = time.time()
                job.phase = "kernel"
                job.result = KernelOnlyResult(spec=job.spec, tier=job.tier)
                job.batches_done = job.progress_cap = 0
                job.rel_err = None
            self._finish(job, JobStatus.DONE)
            return
        with self._slots:                       # blocks here while queued
            if job._cancel:
                self._finish(job, JobStatus.CANCELLED)
                return
            with self._lock:
                job.status = JobStatus.RUNNING
                job.started_at = time.time()

            def progress_cb(done: int, cap: int, rel: Optional[float]) -> None:
                with self._lock:
                    job.batches_done = done
                    job.progress_cap = cap
                    job.rel_err = rel

            try:
                if job.combined:
                    # BOTH gates in one job, but only the GCR gate needs an MC.
                    # The acute-SPE verdict now comes from dosimetry.assess_spe,
                    # which FOLDS the event's proton spectrum against a precomputed
                    # shielded response kernel (fold_spe) and reads nothing but
                    # job.spec. A direct SPE MC behind thick regolith is rare-tail-
                    # starved -- only a few percent of even the hardest event
                    # penetrates the wall, so its deep-organ dose fluctuated wildly
                    # and was discarded in favour of the fold. We therefore skip it
                    # entirely: the ~40-min SPE phase is gone, the SPE gate is
                    # instant, and it can no longer veto a GCR result it never fed.
                    with self._lock:
                        job.phase = "gcr"
                    result = run_composition(
                        job.spec, job.tier,
                        target_rel_err=job.target_rel_err,
                        max_batches=job.max_batches,
                        converge_on=job.converge_on,
                        phantom_slack=job.phantom_slack,
                        min_batches=job.min_batches,
                        progress_cb=progress_cb,
                        cancel_cb=lambda: job._cancel,
                        source_bias=default_source_bias(job.spec),
                    )
                elif job.spe is not None:
                    # a single acute event: one converged proton run under the
                    # SPE cone source (no GCR composition sum)
                    result = run_converged(
                        job.spec, job.tier,
                        target_rel_err=job.target_rel_err,
                        max_batches=job.max_batches,
                        converge_on=job.converge_on,
                        spe=job.spe,
                        progress_cb=progress_cb,
                        cancel_cb=lambda: job._cancel,
                    )
                elif job.composition:
                    result = run_composition(
                        job.spec, job.tier,
                        target_rel_err=job.target_rel_err,
                        max_batches=job.max_batches,
                        converge_on=job.converge_on,
                        phantom_slack=job.phantom_slack,
                        min_batches=job.min_batches,
                        progress_cb=progress_cb,
                        cancel_cb=lambda: job._cancel,
                        source_bias=default_source_bias(job.spec),
                    )
                else:
                    result = run_converged(
                        job.spec, job.tier,
                        target_rel_err=job.target_rel_err,
                        max_batches=job.max_batches,
                        converge_on=job.converge_on,
                        phantom_slack=job.phantom_slack,
                        min_batches=job.min_batches,
                        progress_cb=progress_cb,
                        cancel_cb=lambda: job._cancel,
                    )
            except Exception as exc:            # pragma: no cover - defensive
                with self._lock:
                    job.error = f"{type(exc).__name__}: {exc}"
                self._finish(job, JobStatus.ERROR)
                return

            if job._cancel and not result.ok:
                self._finish(job, JobStatus.CANCELLED)
                return
            if not result.ok:
                with self._lock:
                    job.error = result.log_tail or "TOPAS run failed"
                    job.result = result
                self._finish(job, JobStatus.ERROR)
                return
            with self._lock:
                job.result = result
                job.rel_err = _rel_err_of(result, job.converge_on)
            self._finish(job, JobStatus.DONE)

    def _finish(self, job: Job, status: JobStatus) -> None:
        with self._lock:
            job.status = status
            job.finished_at = time.time()


# module-level default runner the GUI can import directly
default_runner = LocalThreadRunner(max_parallel=1)


if __name__ == "__main__":
    import os
    os.environ.setdefault("TOPAS_G4_DATA_DIR", os.path.expanduser("~/G4Data"))
    from .spec import HabitatSpec, WallLayer
    from .dosimetry import assess

    runner = LocalThreadRunner()
    spec = HabitatSpec(name="job_test", shape="dome", inner_radius_cm=300.0,
                       walls=[WallLayer("aluminium", 2.0), WallLayer("regolith", 40.0)])
    jid = runner.submit(spec, target_rel_err=0.15, max_batches=4)
    print(f"submitted job {jid}")
    while True:
        job = runner.get(jid)
        print(f"  [{job.status.value}] batches={job.batches_done}/{job.max_batches} "
              f"rel_err={job.rel_err} progress={job.progress:.0%} elapsed={job.elapsed:.0f}s")
        if job.status in (JobStatus.DONE, JobStatus.ERROR, JobStatus.CANCELLED):
            break
        time.sleep(3)
    if job.result and job.result.ok:
        a = assess(job.result, mission_days=365)
        print(f"converged: dose={job.result.dose_gy:.3e} Gy "
              f"+/-{job.result.dose_rel_err:.0%} over {job.result.n_batches} batches "
              f"({job.result.total_primaries} primaries)")
        from .dosimetry import career_basis
        ca, lbl = career_basis(a)
        print(f"crew dose: {a.mission_msv:.0f} mSv/yr (ICRP-60) -> NASA career on "
              f"{lbl}: {ca.mission_msv:.0f} mSv -> {ca.verdict()}")
    else:
        print("job failed:", job.error)
