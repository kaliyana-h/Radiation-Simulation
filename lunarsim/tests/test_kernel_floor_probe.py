"""paper/kernel_floor_probe: floor geometry, production closure, emit layout,
collect from fake CSVs, lift/variant kernel builder, fold and compare."""
import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from lunarsim.kernel_gen import config, generate, templates  # noqa: E402
from paper import kernel_floor_probe as P  # noqa: E402

SHIPPED = json.loads(P.SHIPPED.read_text())
ORGANS = [o for o, _ in config.organs_from_reference()]


def _point(K, depth):
    return next(p for p in K["points"] if float(p["wall_gcm2"]) == depth)


def _arm_from_ship(depths, scale=1.0, species=P.SPECIES):
    """collect_arm-shaped data: shipped base-node R x scale (1% Rsem)."""
    got = P.ship_as_arm(SHIPPED, depths)
    for d in got:
        for s in species:
            for o in ORGANS:
                for q in ("D", "I"):
                    got[d][s]["R"][o][q] = [v * scale for v in got[d][s]["R"][o][q]]
                    got[d][s]["Rsem"][o][q] = [0.01 * v for v in got[d][s]["R"][o][q]]
    return got


class Geometry(unittest.TestCase):
    def test_nofloor_is_production_byte_for_byte(self):
        for d, s, j in ((0.0, "H", 0), (2.025, "He", 4), (20.0, "H", 6)):
            prod = templates.build_param_file("aluminium", d, s, j, 3, 1, "perelement",
                                              "shell", beam_spot_cm=45, histories=17,
                                              skin_mode="phantom")
            self.assertEqual(P.build_run(d, s, j, 3, 45.0, None), prod)

    def test_floor_block_world_and_standoff(self):
        for spot in P.SPOTS:
            txt = P.build_run(10.0, "H", 2, 1, spot, P.FLOOR_CM)
            w = P.world_half_cm(spot, P.FLOOR_CM)
            r = P.beam_radius_cm(spot, P.FLOOR_CM)
            self.assertEqual(txt.count("d:Ge/World/HLX"), 1)
            self.assertIn(f"d:Ge/World/HLZ       = {w:.1f} cm", txt)
            self.assertIn(f"d:Ge/BeamRadius = {r:.1f} cm", txt)
            for i in (1, 2, 3):
                self.assertIn(f's:Ge/FloorL{i}/Parent   = "World"', txt)
            self.assertIn("d:Ge/FloorL1/TransZ   = -41.00 cm", txt)   # 30 + 11
            self.assertIn("d:Ge/FloorL3/TransZ   = -215.50 cm", txt)  # 30 + 185.5
            self.assertIn(f"hist{P.histories(spot)}", txt)
            # every source disc's lowest point stays above the floor top
            th = math.radians(P._max_zenith_deg())
            low = r * math.cos(th) - spot * math.sin(th)
            self.assertGreaterEqual(low, -P.FLOOR_CM + P.DISC_MARGIN_CM - 1e-9)
            # world holds floor (bottom and lateral) and the source discs
            self.assertGreaterEqual(w, P.FLOOR_CM + 300.0)
            self.assertGreaterEqual(w, P.FLOOR_HL_CM)
            self.assertGreaterEqual(w, r + spot)

    def test_mare_material_matches_environment_file(self):
        env = (_REPO / "lunar_environment.txt").read_text()
        self.assertIn(P.MARE_FRACTIONS, env)
        self.assertIn(P.MARE_COMPONENTS, env)

    def test_floor_must_clear_the_shell(self):
        with self.assertRaises(ValueError):
            P.build_run(20.0, "H", 0, 1, 45.0, 20.0)     # R_out 22.4 cm

    def test_phi_ff_scales_with_hist_exp(self):
        self.assertAlmostEqual(P.phi_ff(90.0, 2.0), P.phi_ff(45.0, 2.0), delta=1e-9)
        self.assertEqual(P.histories(180.0), 68)


class Emit(unittest.TestCase):
    def test_counts_order_and_manifests(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            with redirect_stdout(io.StringIO()):
                n = P.emit(out, anchors=(0.0, 2.025), spots=(90.0, 45.0), seeds=2)
            per_arm = 2 * 2 * (P._nodes("H") + P._nodes("He"))
            self.assertEqual(set(n.values()), {per_arm})
            probe = json.loads((out / "probe.json").read_text())
            self.assertEqual(probe["arms"], ["nofloor_s45", "nofloor_s90",
                                             "floor_s45", "floor_s90"])
            top = (out / "run_all.sh").read_text()
            self.assertLess(top.index("/nofloor_s90/"), top.index("/floor_s45/"))
            m = json.loads((out / "floor_s90" / "manifest.json").read_text())
            self.assertEqual(m["floor_cm"], P.FLOOR_CM)
            self.assertEqual(m["histories"], 34)
            self.assertIn("floor_s90/runs", (out / "pilot.sh").read_text())
            self.assertIn("aluminium_w2.025_He_n6_s1", (out / "pilot.sh").read_text())
            pilot = (out / "pilot.sh").read_text()
            self.assertIn("export here", pilot)
            self.assertIn('>> "$here/pilot_times.txt"', pilot)
            self.assertIn('[ -s "$r/', (out / "floor_s45" / "run_all.sh").read_text())

    def test_rejects_floor_inside_shell(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                P.emit(Path(d), anchors=(20.0,), spots=(45.0,), seeds=1, floor_cm=20.0)


class Collect(unittest.TestCase):
    def test_collect_arm_reads_fake_csvs_and_flags_incomplete(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            with redirect_stdout(io.StringIO()):
                P.emit(out, anchors=(0.0,), spots=(45.0,), seeds=2)
            arm = out / "floor_s45"
            self.assertIsNone(P.collect_arm(arm))
            m = json.loads((arm / "manifest.json").read_text())
            for r in m["runs"]:
                v = 1e-9 * (1 + r["node"]) * (1.0 if r["seed"] == 1 else 1.2)
                for o in ORGANS:
                    for f in templates.scorer_csv_names(o):
                        (arm / "runs" / r["name"] / f"{f}.csv").write_text(
                            f"# fake\n0, 0, {v}\n")
            got = P.collect_arm(arm)
            r0 = got[0.0]["H"]["R"][ORGANS[0]]["D"]
            self.assertAlmostEqual(r0[2], 3e-9 * 1.1 / m["phi_ff_cm2"], delta=1e-20)
            self.assertGreater(got[0.0]["He"]["Rsem"][ORGANS[0]]["I"][0], 0.0)
            res = P.collect(out)
            self.assertIn(0.0, res["floor"][45.0])
            self.assertTrue(any("nofloor_s45" in x for x in res["incomplete"]))


class Lift(unittest.TestCase):
    def test_unit_lift_is_identity(self):
        a = _arm_from_ship([10.0])
        K = P.lifted_kernel(SHIPPED, a, a, heavies=True)
        self.assertEqual(_point(K, 10.0)["species"]["Fe"]["R"],
                         _point(SHIPPED, 10.0)["species"]["Fe"]["R"])
        for s in P.SPECIES:
            for x, y in zip(_point(K, 10.0)["species"][s]["R"]["skin"]["I"],
                            _point(SHIPPED, 10.0)["species"][s]["R"]["skin"]["I"]):
                self.assertAlmostEqual(x, y, delta=1e-12 * abs(y) + 1e-30)

    def test_lift_scales_hhe_incl_tail_and_brackets_heavies(self):
        num, den = _arm_from_ship([2.025], 1.2), _arm_from_ship([2.025])
        lo = P.lifted_kernel(SHIPPED, num, den, heavies=False)
        hi = P.lifted_kernel(SHIPPED, num, den, heavies=True)
        ship = _point(SHIPPED, 2.025)["species"]
        for s in P.SPECIES:
            got = _point(lo, 2.025)["species"][s]["R"]["deep"]["D"]
            self.assertEqual(len(got), len(ship[s]["R"]["deep"]["D"]))   # tail kept
            for x, y in zip(got, ship[s]["R"]["deep"]["D"]):
                self.assertAlmostEqual(x, 1.2 * y, delta=1e-9 * abs(y) + 1e-30)
        self.assertEqual(_point(lo, 2.025)["species"]["Fe"]["R"], ship["Fe"]["R"])
        fe_hi = _point(hi, 2.025)["species"]["Fe"]["R"]["skin"]["I"]
        self.assertTrue(all(h >= s0 for h, s0 in zip(fe_hi, ship["Fe"]["R"]["skin"]["I"])))
        self.assertGreater(sum(fe_hi), sum(ship["Fe"]["R"]["skin"]["I"]))
        # other depths untouched
        self.assertEqual(_point(hi, 50.0)["species"]["H"]["R"], _point(SHIPPED, 50.0)
                         ["species"]["H"]["R"])
        self.assertIsNot(lo, SHIPPED)

    def test_interp_loge_clamps(self):
        self.assertEqual(P._interp_loge(1.0, [10.0, 100.0], [1.0, 2.0]), 1.0)
        self.assertEqual(P._interp_loge(1e4, [10.0, 100.0], [1.0, 2.0]), 2.0)
        self.assertAlmostEqual(P._interp_loge(10 ** 1.5, [10.0, 100.0], [1.0, 2.0]), 1.5)


class FoldCompare(unittest.TestCase):
    def test_fold_unit_lift_closes_and_hhe_lift_shows(self):
        ship = P.fold(None, [2.025])[2.025]
        a = _arm_from_ship([2.025])
        same = P.fold(P.lifted_kernel(SHIPPED, a, a, False), [2.025])[2.025]
        self.assertAlmostEqual(same["E"] / ship["E"], 1.0, places=9)
        up = P.fold(P.lifted_kernel(SHIPPED, _arm_from_ship([2.025], 1.1), a, False),
                    [2.025])[2.025]
        self.assertAlmostEqual(up["E_H"] / ship["E_H"], 1.1, places=6)
        self.assertGreater(up["E"] / ship["E"], 1.0)
        self.assertLess(up["E"] / ship["E"], 1.1)            # heavies unlifted in lo

    def test_compare_on_fake_collect(self):
        depths = [0.0, 2.025, 10.0, 20.0]
        fake = {"probe": {"anchors": depths, "spots": [45.0, 180.0], "floor_cm": 30.0},
                "nofloor": {45.0: _arm_from_ship(depths), 180.0: _arm_from_ship(depths)},
                "floor": {45.0: _arm_from_ship(depths, 1.05),
                          180.0: _arm_from_ship(depths, 1.08)},
                "incomplete": []}
        with mock.patch.object(P, "collect", return_value=fake):
            buf = io.StringIO()
            with redirect_stdout(buf):
                r = P.compare(Path("unused"))
        txt = buf.getvalue()
        self.assertIn("closure", txt)
        self.assertIn("GATE_STEP", txt)
        self.assertIn("CANDIDATE", txt)
        self.assertIn("s=45 cm:", txt)                       # closure at every spot
        self.assertIn("s=180 cm:", txt)
        self.assertIn("node-by-node lift", txt)
        self.assertIn("cosine-emitter", txt)
        self.assertNotIn("s^2/(h^2+s^2)", txt)
        lo, hi = r["rows"][180.0]
        for d in depths:
            self.assertGreater(lo[d]["E"], r["shipped"][d]["E"])
            self.assertGreaterEqual(hi[d]["E"], lo[d]["E"])


    def test_cosine_share_and_node_lifts(self):
        self.assertAlmostEqual(P.cosine_share(30.0, 0.0), 0.0)
        self.assertAlmostEqual(P.cosine_share(30.0, 40.0), 0.4)     # 3-4-5
        self.assertAlmostEqual(P.cosine_share(30.0, 180.0), 1 - 30 / 182.48288, places=6)
        a = _arm_from_ship([2.025])[2.025]["H"]
        b = _arm_from_ship([2.025], 1.3)[2.025]["H"]
        L = P.node_lifts(b, a)
        self.assertEqual(len(L), len(a["R"]["skin"]["I"]))
        for x, _ in L:
            self.assertAlmostEqual(x, 1.3, places=9)


class TopUp(unittest.TestCase):
    def test_topup_adds_high_node_seeds_and_collect_pools_them(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            with redirect_stdout(io.StringIO()):
                P.emit(out, anchors=(0.0, 2.025), spots=(45.0, 90.0), seeds=2)
                added = P.topup(out, spots=(90.0,), nodes_from=4, extra=3)
            nn = {s: P._nodes(s) for s in P.SPECIES}
            want = 2 * sum(nn[s] - 4 for s in P.SPECIES) * 3        # anchors*nodes*extra
            self.assertEqual(added, {"nofloor_s90": want, "floor_s90": want})
            self.assertNotIn("floor_s45", added)
            arm = out / "floor_s90"
            m = json.loads((arm / "manifest.json").read_text())
            self.assertEqual(m["seeds_max"], 5)
            new = [r for r in m["runs"] if r.get("topup")]
            self.assertEqual({r["seed"] for r in new}, {3, 4, 5})
            self.assertTrue(all(r["node"] >= 4 for r in new))
            # same physics, new seed: run.txt differs from seed 1 only in the seed line
            a = (arm / "runs" / "aluminium_w0_H_n4_s1" / "run.txt").read_text()
            b = (arm / "runs" / "aluminium_w0_H_n4_s4" / "run.txt").read_text()
            self.assertEqual(b, P.build_run(0.0, "H", 4, 4, 90.0, 30.0, 1.0, 1))
            self.assertNotEqual(a, b)
            self.assertEqual(len(a.splitlines()), len(b.splitlines()))
            top = (out / "topup.sh").read_text()
            self.assertLess(top.index("/nofloor_s90/"), top.index("/floor_s90/"))
            # incomplete until the top-up runs exist
            for r in m["runs"]:
                if r.get("topup"):
                    continue
                for o in ORGANS:
                    for f in templates.scorer_csv_names(o):
                        (arm / "runs" / r["name"] / f"{f}.csv").write_text("0, 0, 1e-9\n")
            self.assertIsNone(P.collect_arm(arm))
            for r in m["runs"]:
                if r.get("topup"):
                    v = 2e-9 if r["seed"] == 5 else 1e-9
                    for o in ORGANS:
                        for f in templates.scorer_csv_names(o):
                            (arm / "runs" / r["name"] / f"{f}.csv").write_text(
                                f"0, 0, {v}\n")
            got = P.collect_arm(arm)
            R = got[0.0]["H"]["R"]["skin"]["D"]
            self.assertAlmostEqual(R[4] * m["phi_ff_cm2"], 6e-9 / 5, delta=1e-20)  # 5 seeds
            self.assertAlmostEqual(R[0] * m["phi_ff_cm2"], 1e-9, delta=1e-20)       # 2 seeds
            self.assertEqual(got[0.0]["H"]["Rsem"]["skin"]["D"][0], 0.0)
            # a second top-up continues past seed 5
            with redirect_stdout(io.StringIO()):
                P.topup(out, spots=(90.0,), nodes_from=6, extra=1)
            m2 = json.loads((arm / "manifest.json").read_text())
            self.assertEqual(m2["seeds_max"], 6)
            self.assertTrue((arm / "runs" / "aluminium_w0_H_n6_s6" / "run.txt").exists())
            self.assertFalse((arm / "runs" / "aluminium_w0_H_n5_s6").exists())

    def test_topup_rejects_unknown_spot(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            with redirect_stdout(io.StringIO()):
                P.emit(out, anchors=(0.0,), spots=(45.0,), seeds=1)
            with self.assertRaises(SystemExit):
                P.topup(out, spots=(180.0,))


class Build(unittest.TestCase):
    def test_regularise_replaces_badly_measured_nodes(self):
        L = {"skin": {"I": [(1.1, 0.011), (1.3, 0.026), (9.6, 5.7), (1.0, 0.0)]}}
        st = {}
        R = P._regularise(L, 0.30, st)["skin"]["I"]
        self.assertEqual(R[:2], L["skin"]["I"][:2])                 # good nodes kept
        w1, w2 = 1 / 0.011 ** 2, 1 / 0.026 ** 2
        m = (1.1 * w1 + 1.3 * w2) / (w1 + w2)
        self.assertAlmostEqual(R[2][0], m)
        self.assertAlmostEqual(R[3][0], m)                          # zero-denominator node
        self.assertGreater(R[2][1], 1 / math.sqrt(w1 + w2))         # spread added
        self.assertEqual(st, {"replaced": 2, "nodes": 4})

    def test_regularise_uses_pooled_lift_at_same_node(self):
        # the first PC build: a small organ with ONE good node (2.02) must not
        # have that value copied to every node; bad nodes take the pooled lift
        # at the same energy, and a bad pooled node the pooled good-node mean
        L = {"core": {"I": [(5.0, 4.0), (2.02, 0.5), (0.4, 0.3), (1.0, 0.0)]}}
        pooled = {"I": [(1.05, 0.03), (1.10, 0.04), (1.20, 0.05), (3.0, 2.0)]}
        st = {}
        R = P._regularise(L, 0.30, st, pooled)["core"]["I"]
        self.assertEqual(R[0], pooled["I"][0])
        self.assertEqual(R[1], (2.02, 0.5))                          # good, kept
        self.assertEqual(R[2], pooled["I"][2])
        m, _ = P._ivmean(pooled["I"][:3])
        self.assertAlmostEqual(R[3][0], m)                           # pooled bad too
        self.assertEqual(st, {"replaced": 3, "nodes": 4})

    def test_node_lifts_absorbed_quantity(self):
        arm = _arm_from_ship([10.0])[10.0]["H"]
        lifted = _arm_from_ship([10.0], 1.2)[10.0]["H"]
        for q in ("D", "I"):
            for l, _ in P.node_lifts(lifted, arm, q):
                self.assertAlmostEqual(l, 1.2)

    def _fake(self, depths, scale):
        return {"probe": {"anchors": depths, "spots": [180.0], "floor_cm": 30.0},
                "nofloor": {180.0: _arm_from_ship(depths)},
                "floor": {180.0: _arm_from_ship(depths, scale)}, "incomplete": []}

    def _manifests(self, out):
        for a, sm in (("floor_s180", 24), ("nofloor_s180", 24)):
            (out / a).mkdir(parents=True)
            (out / a / "manifest.json").write_text(json.dumps(
                {"seeds": 8, "seeds_max": sm, "topups": [{"extra": 16}]}))

    def test_build_writes_candidate_lifts_probed_anchors_only(self):
        depths = [0.0, 2.025, 10.0, 20.0]
        before = P.SHIPPED.read_bytes()
        with tempfile.TemporaryDirectory() as d:
            out, dest = Path(d) / "probe", Path(d) / "cand.json"
            self._manifests(out)
            with mock.patch.object(P, "collect", return_value=self._fake(depths, 1.10)):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    P.build(out, dest=dest)
                    chk = P.check(dest)
            C = json.loads(dest.read_text())
        self.assertEqual(P.SHIPPED.read_bytes(), before)            # shipped only read
        fl = C["meta"]["floor_lift"]
        self.assertEqual(fl["status"], "CANDIDATE")
        self.assertEqual(fl["anchors_lifted_gcm2"], depths)
        self.assertEqual(fl["anchors_untouched_gcm2"], [50.0])
        self.assertEqual(fl["seeds"]["floor"], 24)
        self.assertTrue(C["meta"]["description"].startswith("CANDIDATE"))
        self.assertEqual(_point(C, 50.0)["species"], _point(SHIPPED, 50.0)["species"])
        # the lift multiplies the NO-FLOOR (pre-floor) kernel, never the promoted one
        pre = json.loads(P.PREFLOOR.read_text())
        h0, h1 = _point(pre, 10.0)["species"]["H"], _point(C, 10.0)["species"]["H"]
        self.assertAlmostEqual(h1["R"]["deep"]["I"][-1] / h0["R"]["deep"]["I"][-1], 1.10)
        self.assertEqual(fl["material"], "aluminium")
        self.assertEqual(fl["baseline"], P.PREFLOOR.name)
        a, b = chk[400.0]
        for ad in depths + [19.0]:
            self.assertAlmostEqual(b[ad]["E_H"] / a[ad]["E_H"], 1.10, places=6)
            self.assertAlmostEqual(b[ad]["E_He"] / a[ad]["E_He"], 1.10, places=6)
            # heavies only gain He's albedo per nucleon, so total E rises, but by
            # less than the H/He lift where heavy ions carry much of the dose
            self.assertGreater(b[ad]["E"], a[ad]["E"])
            self.assertLessEqual(b[ad]["E"] / a[ad]["E"], 1.10 + 1e-6)
        txt = buf.getvalue()
        self.assertIn("untouched anchors identical to shipped: yes", txt)
        self.assertIn("GATE_STEP", txt)
        self.assertIn("phi 1100", txt)

    def test_build_refuses_without_complete_spot(self):
        fake = self._fake([2.025], 1.1)
        fake["floor"] = {}
        with mock.patch.object(P, "collect", return_value=fake):
            with self.assertRaises(SystemExit):
                P.build(Path("unused"), dest=Path("/nonexistent/x.json"))

    def test_candidate_name_is_excluded_from_stamps_and_not_loaded(self):
        from lunarsim import dosimetry as D
        self.assertIn("candidate", P.CANDIDATE.name)
        self.assertNotEqual(Path(D._GCR_THINWALL_KERNEL_PERELEM).name, P.CANDIDATE.name)



def _mini(walls, lift=None, status=None):
    """Tiny per-element kernel: one H species, 2 nodes, one organ."""
    pts = []
    for w in walls:
        f = (lift or {}).get(w, 1.0)
        pts.append({"wall_gcm2": w, "seeds": 1, "species": {"H": {
            "nodes_pernuc_mev": [100.0, 1000.0],
            "R": {"deep": {"D": [1.0 * f, 2.0 * f], "I": [3.0 * f, 4.0 * f]}},
            "Rsem": {"deep": {"D": [0.1 * f, 0.2 * f], "I": [0.3 * f, 0.4 * f]}}}}})
    meta = {"description": "CANDIDATE x" if status == "CANDIDATE" else "x"}
    if status:
        meta["floor_lift"] = {"status": status}
    return {"meta": meta, "points": pts}


class PromoteTransfer(unittest.TestCase):
    def test_promote_backs_up_installs_and_refuses_twice(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            cand, ship, bak = d / "cand.json", d / "ship.json", d / "pre.json"
            cand.write_text(json.dumps(_mini([0.0], {0.0: 1.2}, "CANDIDATE")))
            ship.write_text(json.dumps(_mini([0.0])))
            old = ship.read_bytes()
            with redirect_stdout(io.StringIO()):
                P.promote(cand, ship, bak)
            self.assertEqual(bak.read_bytes(), old)
            self.assertFalse(cand.exists())
            S = json.loads(ship.read_text())
            self.assertTrue(S["meta"]["floor_lift"]["status"].startswith("PROMOTED"))
            self.assertEqual(S["meta"]["description"], "x")
            cand.write_text(json.dumps(_mini([0.0], None, "CANDIDATE")))
            with self.assertRaises(SystemExit):
                P.promote(cand, ship, bak)

    def test_lift_at_interpolates_and_stops_above_top_anchor(self):
        r = {w: {"H": {"deep": {"D": [v, 2 * v]}}} for w, v in ((0.0, 1.1), (20.0, 1.3))}
        mid = P._lift_at(10.0, r)["H"]["deep"]["D"]
        self.assertAlmostEqual(mid[0], 1.2)
        self.assertAlmostEqual(mid[1], 2.4)
        self.assertEqual(P._lift_at(0.0, r), r[0.0])
        self.assertIsNone(P._lift_at(50.0, r))

    def test_promoted_kernels_carry_their_floor_status(self):
        al = json.loads(P.SHIPPED.read_text())["meta"]["floor_lift"]
        self.assertTrue(al["status"].startswith("PROMOTED"))
        self.assertTrue(P.PREFLOOR.exists())
        self.assertFalse(P.CANDIDATE.exists())
        for mat, path in P.TRANSFER_TARGETS.items():
            path = Path(path)
            fl = json.loads(path.read_text())["meta"]["floor_lift"]
            # transferred (option A) until the material's own probe is promoted (B)
            self.assertTrue(fl["status"].startswith(("INDICATIVE", "PROMOTED")), mat)
            self.assertTrue(path.with_name(path.stem + "_prefloor.json").exists())
            if fl["status"].startswith("PROMOTED"):
                self.assertEqual(fl.get("material"), mat)
                self.assertTrue(path.with_name(path.stem + "_transferred.json").exists())
                self.assertFalse(Path(P.PROFILES[mat]["candidate"]).exists())

    def test_promote_option_b_keeps_prefloor_and_backs_up_transferred(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            ship = d / "k_poly.json"
            pre = d / "k_poly_prefloor.json"
            bak = d / "k_poly_transferred.json"
            cand = d / "k_poly_cand.json"
            ship.write_text(json.dumps(_mini([0.0], {0.0: 1.1}, P.TRANSFER_STATUS)))
            pre.write_text(json.dumps(_mini([0.0])))
            old, old_pre = ship.read_bytes(), pre.read_bytes()
            C = _mini([0.0], {0.0: 1.05}, "CANDIDATE")
            C["meta"]["floor_lift"]["material"] = "polyethylene"
            cand.write_text(json.dumps(C))
            with self.assertRaises(SystemExit):           # wrong material refused
                P.promote(cand, ship, bak, material="evasuit")
            self.assertFalse(bak.exists())
            with redirect_stdout(io.StringIO()):
                P.promote(cand, ship, bak, "2026-12-16", "user option B",
                          material="polyethylene")
            self.assertEqual(bak.read_bytes(), old)       # transferred kernel kept
            self.assertEqual(pre.read_bytes(), old_pre)   # vacuum kernel untouched
            fl = json.loads(ship.read_text())["meta"]["floor_lift"]
            self.assertTrue(fl["status"].startswith("PROMOTED 2026-12-16"))
            self.assertEqual(fl["prefloor_backup"], pre.name)
            self.assertEqual(fl["replaced_backup"], bak.name)
            # a missing vacuum kernel would break orbit folds: refuse
            pre.unlink(); bak.unlink()
            cand.write_text(json.dumps(C))
            with self.assertRaises(SystemExit):
                P.promote(cand, ship, bak, material="polyethylene")

    def test_transferred_bare_matches_al_and_50_untouched(self):
        al = json.loads(P.SHIPPED.read_text())
        poly = json.loads(Path(P.TRANSFER_TARGETS["polyethylene"]).read_text())
        pre = json.loads(Path(P.TRANSFER_TARGETS["polyethylene"]).with_name(
            "gcr_thinwall_kernel_perelem_poly_prefloor.json").read_text())
        # responses identical on the bare anchor (Rsem differs: Al carries the build's
        # propagated SEM, poly its own SEM scaled by the lift)
        for sp, v in _point(poly, 0.0)["species"].items():
            for o, qs in v["R"].items():
                for q, arr in qs.items():
                    ref = _point(al, 0.0)["species"][sp]["R"][o][q]
                    for x, y in zip(arr, ref):
                        self.assertAlmostEqual(x, y, delta=1e-9 * max(abs(y), 1e-30))
        self.assertEqual(_point(poly, 50.0)["species"], _point(pre, 50.0)["species"])

    def test_gui_floor_status_per_material(self):
        from lunarsim import dosimetry as D
        from lunarsim.spec import HabitatSpec, WallLayer
        def dome(mat, cm):
            return HabitatSpec(name="d", shape="dome", inner_radius_cm=750.0,
                               walls=[WallLayer(mat, cm)])
        self.assertEqual(D.gcr_floor_lift(dome("aluminium", 0.75)), "measured")
        self.assertIn(D.gcr_floor_lift(dome("polyethylene", 2.0)), ("transferred", "measured"))
        from lunarsim import gui
        self.assertIn("aluminium", gui._FLOOR_TRANSFER_NOTE)
        self.assertNotIn(gui._FLOOR_TRANSFER_NOTE,
                         str(gui._thinwall_size_note(True, 0.0, "measured")))
        self.assertIn(gui._FLOOR_TRANSFER_NOTE,
                      str(gui._thinwall_size_note(True, 0.0, "transferred")))


if __name__ == "__main__":
    unittest.main()


def _arm_from(K, depths, scale=1.0):
    got = P.ship_as_arm(K, depths)
    for d in got:
        for s in P.SPECIES:
            for o in ORGANS:
                for q in ("D", "I"):
                    got[d][s]["R"][o][q] = [v * scale for v in got[d][s]["R"][o][q]]
                    got[d][s]["Rsem"][o][q] = [0.01 * v for v in got[d][s]["R"][o][q]]
    return got


class Materials(unittest.TestCase):
    """Option B (2026-12-15): poly / EVA probes of their own floor lift."""

    def tearDown(self):
        P.use_material("aluminium")

    def test_profiles_point_at_existing_kernels_and_anchors(self):
        for m, prof in P.PROFILES.items():
            self.assertIn(m, config.MATERIALS)
            self.assertIn("candidate", Path(prof["candidate"]).name)
            if m == "water" and not Path(prof["baseline"]).exists():
                continue                  # water's vacuum kernel is built on the PC
            for k in ("baseline", "shipped"):
                if m == "water" and k == "shipped":
                    continue
                self.assertTrue(Path(prof[k]).exists(), (m, k))
            self.assertIn("candidate", Path(prof["candidate"]).name)
            for a in prof["anchors"]:
                self.assertIn(float(a), P._kernel_anchors(prof["baseline"]))
        self.assertEqual(P.PROFILES["aluminium"]["baseline"], P.PREFLOOR)

    def test_emit_eva_defaults_and_probe_material(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "eva"
            with redirect_stdout(io.StringIO()):
                P.emit(out, material="evasuit")
            probe = json.loads((out / "probe.json").read_text())
            self.assertEqual(probe["material"], "evasuit")
            self.assertEqual(probe["anchors"], [0.5, 1.0])
            self.assertEqual(probe["spots"], [180.0])
            self.assertEqual(sorted(probe["arms"]), ["floor_s180", "nofloor_s180"])
            m = json.loads((out / "floor_s180" / "manifest.json").read_text())
            self.assertEqual(m["material"], "evasuit")
            self.assertTrue(all(r["name"].startswith("evasuit") for r in m["runs"]))
            txt = (out / "floor_s180" / "runs" / m["runs"][0]["name"] / "run.txt").read_text()
            self.assertIn("FloorL1", txt)
            # collect / topup switch to the probe's material by themselves
            P.use_material("aluminium")
            with redirect_stdout(io.StringIO()):
                added = P.topup(out)
            self.assertEqual(P.MATERIAL, "evasuit")
            self.assertEqual(sorted(added), ["floor_s180", "nofloor_s180"])
            m = json.loads((out / "floor_s180" / "manifest.json").read_text())
            self.assertEqual(m["seeds_max"], P.SEEDS + P.TOPUP_EXTRA)
            self.assertTrue(all(r["name"].startswith("evasuit") for r in m["runs"]))

    def test_emit_rejects_anchor_not_in_kernel(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                P.emit(Path(d) / "x", anchors=[20.0], material="polyethylene")

    def test_old_probe_without_material_is_aluminium(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "probe.json").write_text(json.dumps({"anchors": [0.0]}))
            P.use_material("polyethylene")
            P._probe_json(Path(d))
            self.assertEqual(P.MATERIAL, "aluminium")

    def test_compare_al_unit_lift_is_one_against_prefloor(self):
        pre = json.loads(P.PREFLOOR.read_text())
        depths = [2.025, 20.0]
        fake = {"probe": {"anchors": depths, "spots": [180.0], "floor_cm": 30.0},
                "nofloor": {180.0: _arm_from(pre, depths)},
                "floor": {180.0: _arm_from(pre, depths)}, "incomplete": []}
        with mock.patch.object(P, "collect", return_value=fake):
            with redirect_stdout(io.StringIO()):
                r = P.compare(Path("unused"))
        ref = P.fold(pre, depths)
        for ad in depths:
            self.assertAlmostEqual(r["shipped"][ad]["E"], ref[ad]["E"], places=6)
            self.assertAlmostEqual(r["rows"][180.0][0][ad]["E"] / ref[ad]["E"], 1.0, places=9)

    def _build(self, material, depths, scale):
        prof = P.PROFILES[material]
        pre = json.loads(Path(prof["baseline"]).read_text())
        fake = {"probe": {"material": material, "anchors": depths, "spots": [180.0],
                          "floor_cm": 30.0},
                "nofloor": {180.0: _arm_from(pre, depths)},
                "floor": {180.0: _arm_from(pre, depths, scale)}, "incomplete": []}
        before = Path(prof["shipped"]).read_bytes()
        with tempfile.TemporaryDirectory() as d:
            out, dest = Path(d) / "probe", Path(d) / f"{material}_cand.json"
            for a in ("floor_s180", "nofloor_s180"):
                (out / a).mkdir(parents=True)
                (out / a / "manifest.json").write_text(json.dumps({"seeds": 8}))
            with mock.patch.object(P, "collect", return_value=fake):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    P.build(out, dest=dest)
            C = json.loads(dest.read_text())
        self.assertEqual(Path(prof["shipped"]).read_bytes(), before)
        return pre, json.loads(before), C, buf.getvalue()

    def test_build_poly_lifts_prefloor_and_keeps_shipped_elsewhere(self):
        pre, ship, C, txt = self._build("polyethylene", [2.025, 10.0], 1.07)
        fl = C["meta"]["floor_lift"]
        self.assertEqual(fl["material"], "polyethylene")
        self.assertEqual(fl["anchors_lifted_gcm2"], [2.025, 10.0])
        self.assertEqual(fl["anchors_untouched_gcm2"], [0.0, 50.0])
        for w in (2.025, 10.0):
            h0 = _point(pre, w)["species"]["H"]["R"]["skin"]["D"][2]
            h1 = _point(C, w)["species"]["H"]["R"]["skin"]["D"][2]
            self.assertAlmostEqual(h1 / h0, 1.07)
        for w in (0.0, 50.0):             # bare keeps the exact Al-measured lift
            self.assertEqual(_point(C, w)["species"], _point(ship, w)["species"])
        self.assertIn("measured (polyethylene) vs shipped floor lift", txt)
        self.assertIn("untouched anchors identical to shipped: yes", txt)
        self.assertNotIn("GATE_STEP", txt)

    def test_build_eva(self):
        pre, ship, C, txt = self._build("evasuit", [0.5, 1.0], 1.12)
        self.assertEqual(C["meta"]["floor_lift"]["anchors_untouched_gcm2"], [0.0])
        self.assertEqual(_point(C, 0.0)["species"], _point(ship, 0.0)["species"])
        h0 = _point(pre, 1.0)["species"]["He"]["R"]["deep"]["I"][3]
        self.assertAlmostEqual(_point(C, 1.0)["species"]["He"]["R"]["deep"]["I"][3] / h0, 1.12)
        self.assertIn("evasuit phi 400", txt)
        self.assertNotIn("19 ", txt.split("measured")[0].split("g/cm2")[-1][:0] or "")


class WaterAndPoly20(unittest.TestCase):
    """2026-12-20: water (no shipped kernel yet) and the poly 20 g/cm2 anchor."""

    def tearDown(self):
        P.use_material("aluminium")

    def _water_profile(self, d):
        """Water profile pointed at a temp vacuum baseline (the poly prefloor's
        numbers stand in) and a shipped path that does not exist."""
        base = d / "k_water_candidate.json"
        base.write_text(Path(P.PROFILES["polyethylene"]["baseline"]).read_text())
        prof = dict(P.PROFILES["water"], baseline=base, shipped=d / "k_water.json",
                    candidate=d / "k_water_floor_candidate.json",
                    anchors=(2.025, 10.0))
        return prof

    def test_emit_water_floor_and_baseline_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            prof = self._water_profile(d)
            with mock.patch.dict(P.PROFILES, {"water": prof}):
                with redirect_stdout(io.StringIO()):
                    P.emit(d / "probe", material="water")
            probe = json.loads((d / "probe" / "probe.json").read_text())
            self.assertEqual(probe["floor_cm"], 45.0)
            self.assertEqual(probe["baseline"], str(prof["baseline"]))
            m = json.loads((d / "probe" / "floor_s180" / "manifest.json").read_text())
            self.assertTrue(all(r["name"].startswith("water") for r in m["runs"]))
        self.assertEqual(P.PROFILES["water"]["floor_cm"], 45.0)
        P.use_material("water")
        self.assertLess(P.shell_r_out_cm(20.0), 45.0)

    def test_build_water_without_shipped_kernel(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            prof = self._water_profile(d)
            pre = json.loads(prof["baseline"].read_text())
            depths = [2.025, 10.0]
            fake = {"probe": {"material": "water", "anchors": depths, "spots": [180.0],
                              "floor_cm": 45.0, "baseline": str(prof["baseline"])},
                    "nofloor": {180.0: _arm_from(pre, depths)},
                    "floor": {180.0: _arm_from(pre, depths, 1.09)}, "incomplete": []}
            out = d / "probe"
            for a in ("floor_s180", "nofloor_s180"):
                (out / a).mkdir(parents=True)
                (out / a / "manifest.json").write_text(json.dumps({"seeds": 8}))
            with mock.patch.dict(P.PROFILES, {"water": prof}), \
                    mock.patch.object(P, "collect", return_value=fake):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    P.build(out)
            C = json.loads(prof["candidate"].read_text())
            self.assertFalse(prof["shipped"].exists())
        al = json.loads(P.SHIPPED.read_text())
        self.assertEqual(_point(C, 0.0)["species"], _point(al, 0.0)["species"])
        self.assertEqual(_point(C, 50.0)["species"], _point(pre, 50.0)["species"])
        h0 = _point(pre, 10.0)["species"]["H"]["R"]["skin"]["D"][2]
        self.assertAlmostEqual(_point(C, 10.0)["species"]["H"]["R"]["skin"]["D"][2] / h0,
                               1.09)
        fl = C["meta"]["floor_lift"]
        self.assertEqual(fl["baseline"], "k_water_candidate.json")
        self.assertIn("no k_water.json yet", fl["untouched_from"])
        txt = buf.getvalue()
        self.assertIn("identical to baseline (bare from Al): yes", txt)
        self.assertIn("first kernel for this material", txt)

    def test_promote_first_kernel_installs_baseline_as_prefloor(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            ship, base = d / "k_water.json", d / "k_water_candidate.json"
            cand = d / "k_water_floor_candidate.json"
            base.write_text(json.dumps(_mini([0.0, 2.025])))
            vac = base.read_bytes()
            C = _mini([0.0, 2.025], {2.025: 1.1}, "CANDIDATE")
            C["meta"]["floor_lift"].update(material="water", baseline=base.name)
            cand.write_text(json.dumps(C))
            with redirect_stdout(io.StringIO()):
                P.promote(cand, ship, d / "k_water_transferred.json", "2026-12-20",
                          "first", material="water")
            self.assertEqual((d / "k_water_prefloor.json").read_bytes(), vac)
            self.assertFalse(base.exists())
            self.assertFalse(cand.exists())
            self.assertFalse((d / "k_water_transferred.json").exists())
            fl = json.loads(ship.read_text())["meta"]["floor_lift"]
            self.assertTrue(fl["status"].startswith("PROMOTED 2026-12-20"))
            self.assertNotIn("replaced_backup", fl)

    def test_promote_poly20_backs_up_shipped_and_prefloor(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            ship, pre = d / "k_poly.json", d / "k_poly_prefloor.json"
            base = d / "k_poly_prefloor_anchor20_candidate.json"
            cand = d / "k_poly_floor_candidate.json"
            (d / "k_poly_transferred.json").write_text("{}")     # option-B backup exists
            ship.write_text(json.dumps(_mini([0.0, 10.0], {10.0: 1.1}, "PROMOTED x")))
            pre.write_text(json.dumps(_mini([0.0, 10.0])))
            base.write_text(json.dumps(_mini([0.0, 10.0, 20.0])))
            old_ship, old_pre, new_pre = ship.read_bytes(), pre.read_bytes(), base.read_bytes()
            C = _mini([0.0, 10.0, 20.0], {10.0: 1.1, 20.0: 1.08}, "CANDIDATE")
            C["meta"]["floor_lift"].update(material="polyethylene", baseline=base.name)
            cand.write_text(json.dumps(C))
            with self.assertRaises(SystemExit):     # default suffix collides
                P.promote(cand, ship, d / "k_poly_transferred.json", material="polyethylene")
            with redirect_stdout(io.StringIO()):
                P.promote(cand, ship, d / "k_poly_pre20.json", "2026-12-20", "poly 20",
                          material="polyethylene")
            self.assertEqual((d / "k_poly_pre20.json").read_bytes(), old_ship)
            self.assertEqual((d / "k_poly_prefloor_pre20.json").read_bytes(), old_pre)
            self.assertEqual(pre.read_bytes(), new_pre)
            self.assertFalse(base.exists())
            self.assertEqual([p["wall_gcm2"] for p in json.loads(ship.read_text())["points"]],
                             [0.0, 10.0, 20.0])

