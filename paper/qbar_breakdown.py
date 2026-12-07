"""Q-bar breakdown: where does the kernel lose high-Q dose at depth?

Validation v1 (2026-12-05): at ~50 g/cm2 Al the thin-wall kernel and the flood
(full MC) agree on ABSORBED dose to ~1% but the kernel Q-bar is 1.81 against the
flood's 2.34 (CRaTER water point at 20 g/cm2 shows the same undershoot, 0.73x).
This harness splits that gap. It changes no physics and fits nothing.

Like-for-like first
-------------------
The kernel's headline Q-bar is the wT-weighted ORGAN effective value (E/D_eff
over the 5 shells of a 15 cm water sphere: skin 0.01, shallow 0.18, mid 0.21,
deep 0.28, core 0.32). The flood Q-bar the validation suite reports is the SKIN
LINING (assess_composition(skin=True)). Q falls with tissue depth, since
short-range high-LET fragments stop in the outer tissue, so part of the 1.81 vs
2.34 gap is a choice of target, not physics. The breakdown therefore compares
three pairs:

  skin    kernel skin shell (14.5-15 cm)   vs  flood skin lining
  sphere  kernel volume-weighted sphere    vs  flood central phantom (20 cm sphere)
  eff     kernel organ effective (headline) vs  flood skin lining (the suite row)

Decomposition (exact identity, per pair)
----------------------------------------
Q-bar = sum_i f_i Q_i, where f_i is band i's share of the absorbed dose and
Q_i = H_i/D_i. The gap Q_fl - Q_k splits into:
  mixture term     sum_i (f_i,fl - f_i,k) Q_i,k    (dose shares differ)
  per-species Q    sum_i f_i,fl (Q_i,fl - Q_i,k)  (same band, different Q)
The kernel's 10 ions fold into the flood's 5 bands: H | He | C,N,O -> C (Z 3-9) |
Ne,Mg,Si,Ca -> Si (Z 10-20) | Fe. The edges differ slightly (the kernel's He
carries Li, its Ne carries F, its Ca carries Z 21-22): these are percent-level
effects on the minor bands. The flood also reports the neutron-lineage share of
skin H (neutron_fraction). The kernel has no neutron twin, so a large
flood neutron share at depth points to albedo or neutron build-up that the kernel
geometry (shell wall, no regolith floor) cannot carry.

Usage (repo root)
-----------------
  .venv/bin/python -m paper.qbar_breakdown kernel                 # laptop, instant
  .venv/bin/python -m paper.qbar_breakdown run --out runs/qbar_breakdown/v1 | tee runs/qbar_breakdown_v1.log
  .venv/bin/python -m paper.qbar_breakdown compare runs/qbar_breakdown/v1
The flood runs on the dome the kernel fold is evaluated on (R 400 cm, one Al wall
of ad/2.7 cm, mare regolith; paper/crossover_coherence._make_al_spec) with the
production source bias. "run" skips finished depths (--force to redo).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Optional

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / "paper"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

OUT_ROOT = _REPO / "runs" / "qbar_breakdown"
AL_DENSITY = 2.7
SEC_YR = 365.0 * 86400.0

# kernel ion -> flood band (jobs.active_composition representative names)
BAND_OF = {"H": "H", "He": "He", "C": "C", "N": "C", "O": "C",
           "Ne": "Si", "Mg": "Si", "Si": "Si", "Ca": "Si", "Fe": "Fe"}
BANDS = ("H", "He", "C", "Si", "Fe")
PAIRS = (("skin", "skin", "skin"),          # (label, kernel target, flood target)
         ("sphere", "sphere", "phantom"),
         ("eff", "eff", "skin"))


def al_dome(ad_gcm2: float, r_cm: float = 400.0):
    """The dome the kernel fold is evaluated on (crossover_coherence._make_al_spec)."""
    from lunarsim.spec import HabitatSpec, WallLayer
    return HabitatSpec(name=f"qbar_al{ad_gcm2:g}", shape="dome", inner_radius_cm=r_cm,
                       walls=[WallLayer(material="aluminium",
                                        thickness_cm=ad_gcm2 / AL_DENSITY)])


# ---------------------------------------------------------------------------
# Pure arithmetic
# ---------------------------------------------------------------------------
def shell_volume_weights(shells_cm) -> dict:
    """Mass (= volume, water) weight of each [name, r_in, r_out] shell."""
    v = {k: r2 ** 3 - r1 ** 3 for k, r1, r2 in shells_cm}
    tot = sum(v.values())
    return {k: x / tot for k, x in v.items()}


def combine(dh: dict, weights: dict) -> dict:
    """dh: {shell: {"D":, "H":}} -> weighted {"D", "H"} (weights need not sum to 1)."""
    return {"D": sum(w * dh[k]["D"] for k, w in weights.items()),
            "H": sum(w * dh[k]["H"] for k, w in weights.items())}


def to_bands(per_species: dict) -> dict:
    """{species: {"D", "H"}} (kernel names or flood names) -> {band: {"D", "H"}}."""
    out = {b: {"D": 0.0, "H": 0.0} for b in BANDS}
    for name, v in per_species.items():
        b = BAND_OF[name]
        out[b]["D"] += v["D"]
        out[b]["H"] += v["H"]
    return out


def qbar(bands: dict) -> float:
    D = sum(v["D"] for v in bands.values())
    return sum(v["H"] for v in bands.values()) / D if D else float("nan")


def decompose(k: dict, f: dict) -> dict:
    """Exact split of Q_f - Q_k into mixture + per-species-Q terms, per band.
    k, f: {band: {"D", "H"}} (absolute rates; only ratios are used)."""
    Dk = sum(v["D"] for v in k.values())
    Df = sum(v["D"] for v in f.values())
    rows, mix, qterm = {}, 0.0, 0.0
    for b in BANDS:
        fk = k[b]["D"] / Dk if Dk else 0.0
        ff = f[b]["D"] / Df if Df else 0.0
        qk = k[b]["H"] / k[b]["D"] if k[b]["D"] else 0.0
        qf = f[b]["H"] / f[b]["D"] if f[b]["D"] else 0.0
        m, q = (ff - fk) * qk, ff * (qf - qk)
        mix += m
        qterm += q
        rows[b] = {"f_k": fk, "f_f": ff, "Q_k": qk, "Q_f": qf, "mix": m, "qterm": q,
                   "D_ratio": (f[b]["D"] / k[b]["D"]) if k[b]["D"] else None,
                   "H_ratio": (f[b]["H"] / k[b]["H"]) if k[b]["H"] else None}
    return {"Q_k": qbar(k), "Q_f": qbar(f), "gap": qbar(f) - qbar(k),
            "mix": mix, "qterm": qterm, "bands": rows,
            "D_ratio": Df / Dk if Dk else None}


# ---------------------------------------------------------------------------
# Kernel side (deterministic fold)
# ---------------------------------------------------------------------------
def kernel_breakdown(ad_gcm2: float, phi_MV: float = 400.0) -> dict:
    """Per-species, per-shell kernel D/H at ad_gcm2, with the same anchor choice and
    log-log interpolation as dosimetry.fold_gcr_thinwall. Every species is folded
    alone through dosimetry._thinwall_fold_point, so the per-species numbers come
    from the production arithmetic. At an anchor the species sum reproduces the
    fold's shell rows exactly; between anchors interpolating per species is not
    the same as interpolating the sum (closure is reported)."""
    from lunarsim import dosimetry as D
    spec = al_dome(ad_gcm2)
    f = D.fold_gcr_thinwall(spec, phi_MV)
    K = json.loads(Path(f["kernel_path"]).read_text())
    organs = K["meta"]["organs"]
    pts = sorted(K["points"], key=lambda p: p["wall_gcm2"])
    grid = [p["wall_gcm2"] for p in pts]
    ad = spec.areal_density_gcm2()
    if ad <= grid[0]:
        lo = hi = 0; t = 0.0
    elif ad >= grid[-1]:
        lo = hi = len(grid) - 1; t = 0.0
    else:
        hi = next(j for j in range(len(grid)) if grid[j] >= ad)
        lo = hi - 1
        t = ((math.log(ad) - math.log(grid[lo])) / (math.log(grid[hi]) - math.log(grid[lo]))
             if grid[lo] > 0.0 else (ad - grid[lo]) / (grid[hi] - grid[lo]))

    def ip(a, b):
        return a * (b / a) ** t if a > 0.0 and b > 0.0 else a + t * (b - a)

    species = {}
    with D.use_model(f["model"]):
        for name in pts[lo]["species"]:
            r = []
            for j in (lo, hi):
                p = dict(pts[j], species={name: pts[j]["species"][name]})
                r.append(D._thinwall_fold_point(p, phi_MV, organs))
            species[name] = {k: {"D": ip(r[0]["HD"][k], r[1]["HD"][k]),
                                 "H": ip(r[0]["HI"][k], r[1]["HI"][k])}
                             for k, _w in organs}
    shells = {row["shell"]: {"D": row["absorbed_gy_s"], "H": row["doseeq_sv_s"]}
              for row in f["rows"]}
    closure = {k: sum(s[k]["D"] for s in species.values()) / shells[k]["D"]
               for k in shells}
    wT = {k: w for k, w in organs}
    wV = shell_volume_weights(K["meta"]["phantom_shells_cm"])
    targets = {"skin": {"skin": 1.0}, "sphere": wV, "eff": wT}
    per_target = {}
    for tgt, w in targets.items():
        per_target[tgt] = to_bands({n: combine(s, w) for n, s in species.items()})
    return {"ad_gcm2": ad, "phi_MV": phi_MV, "kernel": Path(f["kernel_path"]).name,
            "anchors": [grid[lo], grid[hi]], "t": t,
            "shells": shells, "closure_D": closure,
            "Q_eff_fold": f["E_sv_s"] / f["D_eff_gy_s"],
            "species_shells": species, "bands": per_target,
            "volume_weights": wV}


# ---------------------------------------------------------------------------
# Flood side (PC MC)
# ---------------------------------------------------------------------------
def flood_bands(a_skin, a_phantom, species_results=None) -> dict:
    """Two assess_composition results (skin=True / skin=False) -> per-band D/H for
    the skin lining and the central phantom, plus per-species neutron shares and
    the errors needed to judge each band's Q."""
    out = {}
    for tgt, a in (("skin", a_skin), ("phantom", a_phantom)):
        sp = {c["species"]: {"D": c["dose_rate_gy_s"], "H": c["doseeq_rate_sv_s"] or 0.0}
              for c in a.contributions}
        out[tgt] = to_bands(sp)
    err = {}
    for sp_t, r in (species_results or []):
        err[sp_t[0]] = {
            "skin_D_rel": r.skin_dose_rel_err, "skin_H_rel": r.skin_doseeq_rel_err,
            "phantom_D_rel": r.dose_rel_err, "phantom_H_rel": r.phantom_doseeq_rel_err,
            "neutron_H_frac_skin": r.neutron_doseeq_fraction,
            "neutral_D_frac_skin": r.neutral_dose_fraction,
            "n_batches": r.n_batches}
    return {"bands": out, "species_err": err,
            "skin": {"Q": a_skin.quality_factor, "D_gy_s": a_skin.dose_rate_gy_s,
                     "rel_err": a_skin.rel_err, "eq_rel_err": a_skin.eq_rel_err,
                     "neutron_fraction": a_skin.neutron_fraction,
                     "neutral_dose_fraction": a_skin.neutral_dose_fraction},
            "phantom": {"Q": a_phantom.quality_factor, "D_gy_s": a_phantom.dose_rate_gy_s,
                        "rel_err": a_phantom.rel_err, "eq_rel_err": a_phantom.eq_rel_err}}


def run_flood(ad_gcm2: float, args) -> dict:
    from dataclasses import replace as _dc_replace
    from lunarsim import dosimetry as D, jobs
    from lunarsim.bridge import FULL_RUN
    spec = al_dome(ad_gcm2)
    sb = None if args.source == "plain" else jobs.default_source_bias(spec)
    t0 = time.time()

    def cb(done, total, rel):
        r = f"{rel:.3f}" if rel is not None else "-"
        print(f"    [al{ad_gcm2:g}] batch {done}/{total}  rel {r}", flush=True)
    cc = jobs.run_composition(spec, tier=_dc_replace(FULL_RUN, phi_mv=args.phi),
                              target_rel_err=args.rel_err, min_batches=args.min_batches,
                              max_batches=args.max_batches, converge_on="both",
                              phantom_slack=2.0, source_bias=sb,
                              seed_offset=args.seed_offset, progress_cb=cb)
    if not cc.ok:
        raise RuntimeError(f"al{ad_gcm2:g}: run failed rc={cc.returncode}\n"
                           f"{cc.log_tail[-2000:]}")
    model = getattr(cc, "model", None)
    a_s = D.assess_composition(cc.species_results, phi_MV=args.phi, skin=True, model=model)
    a_p = D.assess_composition(cc.species_results, phi_MV=args.phi, skin=False, model=model)
    fl = flood_bands(a_s, a_p, cc.species_results)
    fl.update({"ad_gcm2": ad_gcm2, "phi_MV": args.phi,
               "source_bias": None if sb is None else [sb.fraction, sb.margin_cm],
               "seed_offset": args.seed_offset, "wall_s": round(time.time() - t0, 1),
               "provenance": D.provenance_str(a_s.provenance)})
    return fl


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def _q_sigma(flood: dict, tgt: str, band_names) -> dict:
    """Approximate 1-sigma on each flood band Q from the members' dose-eq errors
    (H dominates the Q scatter; D/H correlation ignored, so slightly conservative)."""
    out = {}
    err = flood.get("species_err", {})
    key = "skin_H_rel" if tgt == "skin" else "phantom_H_rel"
    for b in band_names:
        rels = [err[n][key] for n in err if BAND_OF.get(n) == b and err[n].get(key)]
        out[b] = max(rels) if rels else None
    return out


def print_kernel(kbs: list) -> None:
    print("KERNEL (deterministic fold, phi %g MV, %s)" % (kbs[0]["phi_MV"], kbs[0]["kernel"]))
    print("  per-shell Q (D uGy/d):")
    for kb in kbs:
        s = "  ".join(f"{k} {v['H'] / v['D']:.3f}({v['D'] * 86400e6:.0f})"
                      for k, v in kb["shells"].items())
        cl = max(abs(c - 1) for c in kb["closure_D"].values())
        print(f"   {kb['ad_gcm2']:5.1f} g/cm2  Qeff {kb['Q_eff_fold']:.3f}   {s}"
              f"   [species closure {cl:.1e}]")
    for tgt in ("skin", "sphere", "eff"):
        print(f"  band dose share f / Q   target={tgt}")
        print("   depth   Qbar   " + "  ".join(f"{b:>11s}" for b in BANDS))
        for kb in kbs:
            bd = kb["bands"][tgt]
            Dt = sum(v["D"] for v in bd.values())
            cells = "  ".join(f"{bd[b]['D'] / Dt:5.3f}/{bd[b]['H'] / bd[b]['D']:4.2f}"
                              if bd[b]["D"] else f"{'-':>11s}" for b in BANDS)
            print(f"   {kb['ad_gcm2']:5.1f}  {qbar(bd):5.3f}   {cells}")


def print_compare(kb: dict, fl: dict) -> None:
    print(f"\n== {kb['ad_gcm2']:g} g/cm2 Al, phi {kb['phi_MV']:g}  (flood: "
          f"{fl.get('provenance', '')}; source_bias {fl.get('source_bias')})")
    sk = fl["skin"]
    nf = sk.get("neutron_fraction")
    ndf = sk.get("neutral_dose_fraction")
    print(f"   flood skin  Q {sk['Q']:.3f} (eq_rel {sk.get('eq_rel_err') or float('nan'):.3f})"
          f"  neutron share of H {'-' if nf is None else f'{nf:.3f}'}"
          f"  neutral-entry share of D {'-' if ndf is None else f'{ndf:.3f}'}")
    ph = fl["phantom"]
    print(f"   flood phant Q {ph['Q']:.3f} (eq_rel {ph.get('eq_rel_err') or float('nan'):.3f})")
    if 0.0 < kb.get("t", 0.0) < 1.0:
        sh = kb["shells"]["skin"]
        print(f"   NOTE kernel between anchors {kb['anchors']}: bands are interpolated PER "
              f"SPECIES (skin Q {qbar(kb['bands']['skin']):.3f}); the production fold "
              f"interpolates the shell SUM (skin Q {sh['H'] / sh['D']:.3f}). The difference "
              f"is interpolation ambiguity, not physics; only an anchor here settles it.")
    for label, kt, ft in PAIRS:
        d = decompose(kb["bands"][kt], fl["bands"][ft])
        qs = _q_sigma(fl, ft, BANDS)
        print(f"  [{label}] kernel {kt} vs flood {ft}: Q_k {d['Q_k']:.3f}  Q_f {d['Q_f']:.3f}"
              f"  ratio {d['Q_k'] / d['Q_f']:.3f}  gap {d['gap']:+.3f} = mixture "
              f"{d['mix']:+.3f} + per-species-Q {d['qterm']:+.3f}   D_f/D_k {d['D_ratio']:.3f}")
        print("     band   f_k    f_f    Q_k    Q_f(+-)        mix     qterm   D_f/D_k  H_f/H_k")
        for b in BANDS:
            r = d["bands"][b]
            sq = qs.get(b)
            qf = f"{r['Q_f']:.2f}" + (f"+-{r['Q_f'] * sq:.2f}" if sq else "      ")
            dr = "-" if r["D_ratio"] is None else f"{r['D_ratio']:.3f}"
            hr = "-" if r["H_ratio"] is None else f"{r['H_ratio']:.3f}"
            print(f"     {b:4s} {r['f_k']:6.3f} {r['f_f']:6.3f} {r['Q_k']:6.2f} {qf:13s}"
                  f" {r['mix']:+7.3f} {r['qterm']:+7.3f}   {dr:>6s}  {hr:>6s}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def cmd_kernel(args) -> int:
    print_kernel([kernel_breakdown(ad, args.phi) for ad in args.depths])
    return 0


def cmd_run(args) -> int:
    from lunarsim import dosimetry as D
    d = Path(args.out) if args.out else OUT_ROOT / time.strftime("%Y%m%dT%H%MZ", time.gmtime())
    d.mkdir(parents=True, exist_ok=True)
    print(f"out {d}", flush=True)
    for ad in args.depths:
        p = d / f"al{ad:g}.json"
        if p.exists() and not args.force:
            print(f"  al{ad:g}: done, skipped", flush=True)
            continue
        print(f"== al{ad:g}", flush=True)
        fl = run_flood(ad, args)
        kb = kernel_breakdown(ad, args.phi)
        p.write_text(json.dumps({"kernel": kb, "flood": fl, "git": D._git_state(),
                                 "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                                indent=2, default=str))
        print_compare(kb, fl)
    return cmd_compare(argparse.Namespace(dir=str(d)))


def cmd_compare(args) -> int:
    d = Path(args.dir)
    files = sorted(d.glob("al*.json"), key=lambda p: float(p.stem[2:]))
    if not files:
        print(f"no al*.json in {d}")
        return 1
    docs = [json.loads(p.read_text()) for p in files]
    print_kernel([doc["kernel"] for doc in docs])
    for doc in docs:
        print_compare(doc["kernel"], doc["flood"])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("kernel")
    k.add_argument("--depths", nargs="*", type=float, default=[2.025, 10.0, 19.0, 30.0, 50.0])
    k.add_argument("--phi", type=float, default=400.0)
    r = sub.add_parser("run")
    r.add_argument("--depths", nargs="*", type=float, default=[19.0, 50.0])
    r.add_argument("--phi", type=float, default=400.0)
    r.add_argument("--source", choices=("production", "plain"), default="production")
    r.add_argument("--seed-offset", type=int, default=0)
    r.add_argument("--rel-err", type=float, default=0.05)
    r.add_argument("--min-batches", type=int, default=4)
    r.add_argument("--max-batches", type=int, default=12)
    r.add_argument("--out", default=None)
    r.add_argument("--force", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("dir")
    args = ap.parse_args(argv)
    return {"kernel": cmd_kernel, "run": cmd_run, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
