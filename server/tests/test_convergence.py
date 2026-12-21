"""Dual one-way carriageways converging into a two-way road (MYE-184): geometry re-centering at the decode
(oneway_joins.convergence) and convergence taper rows (roads.road_tapers, TaperRow, taper_median_cut), both stages
(classic 3-arm convergence and the multi-pair/T-end extension), left-hand traffic, median suppression, tapered tile
cuts, built-spec fixtures (MYE-188), negative cases, seams and determinism.

Properties asserted, not one chosen number: the two arms sit on opposite flanks of the continuation, their ribbons do
not overlap each other or the continuation beyond a tolerance, they never cross, the width easing is monotone, no
median band continues into the transition, geometry/output beyond the taper span is unchanged."""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oneway_joins  # noqa: E402
import roads  # noqa: E402
from test_roads import features, rules, M_LON, M_LAT, LAT, LON  # noqa: E402

DEG = math.pi / 180.0


def ray(deg, length, step=2.5, origin=(0.0, 0.0)):
    """A straight arm from origin at compass bearing deg (0 north, 90 east): ENU points out to length m."""
    ux, uy = math.sin(deg * DEG), math.cos(deg * DEG)
    n = max(2, int(round(length / step)) + 1)
    return [(origin[0] + ux * t, origin[1] + uy * t) for t in np.linspace(0.0, length, n)]


def make_road(lines, classes, widths, names, ones, lanes, ids=None, ow_attr=None):
    """Features with widths rules (the built specs' widths), names, OSM one-way/lane tags and the oneway rules
    (value +1/-1 = travel along / against geometry; absent = two-way)."""
    n = len(lines)
    f = features(lines, classes, widths=[(i, float(w)) for i, w in enumerate(widths)],
                 ids=ids or [f"r{i}" for i in range(n)])
    f.attrs["name"] = np.array(list(names), object)
    f.attrs["osm_oneway"] = np.array(list(ow_attr if ow_attr is not None else
                                          [("yes" if v > 0 else "-1" if v < 0 else "") for v in ones]), object)
    f.attrs["osm_lanes"] = np.array([float(x) if x is not None else np.nan for x in lanes], np.float64)
    ow = [(i, float(v)) for i, v in enumerate(ones) if v]
    f.rules["oneway"] = rules(ow, "float")
    return f


def cluster(v_deg, wi, wj, wc, left_hand=False, step=2.5, lengths=(95.0, 95.0, 120.0)):
    """A classic 3-arm convergence: two opposing one-way arms out of the node (bearings +V/2 and -V/2 about east)
    into a same-name two-way continuation leaving west (the opposite bisector). The travel directions match the
    handedness (the north arm arrives on the right-hand-drive layout, leaves on the left-hand one), so the flanks
    selected by the drive side are the arms' own physical sides."""
    th = v_deg / 2.0
    an = ray(90.0 + th, lengths[0], step)                     # north arm, starts at the node
    as_ = ray(90.0 - th, lengths[1], step)                    # south arm, starts at the node
    cont = ray(270.0, lengths[2], step)                       # continuation leaves west
    # travel tags match the handedness so each arm's drive-side flank is its own geometric side
    t_n = travel_ones(270.0, 90.0 + th, left_hand)
    t_s = travel_ones(270.0, 90.0 - th, left_hand)
    # lane tags chosen so the decode's tag width estimate matches the built width rules (est_width: tertiary lane 3.1)
    f = make_road([cont, an, as_], ["tertiary", "tertiary", "tertiary"], [wc, wi, wj],
                  ["Convergence Road"] * 3, [0.0, t_n, t_s], [wc / 3.1, wi / 3.1, wj / 3.1],
                  ids=["cont", "n", "s"])
    return f


def node_enu(f, i=0, end=0):
    a = int(f.coord_off[f.ring_off[f.part_off[i]]])
    b = int(f.coord_off[f.ring_off[f.part_off[i] + 1]]) - 1
    ll = f.lonlat[a if end == 0 else b]
    return np.array([(ll[0] - LON) * M_LON, (ll[1] - LAT) * M_LAT])


def road_geometry(f, rows=None):
    """Per feature: (xy ENU (k, 2), widths (k,)) from the specs and taper rows (road_tapers when rows None)."""
    specs = roads.road_specs(f)
    rows = roads.road_tapers(f) if rows is None else rows
    ll = f.lonlat
    out = []
    for i in range(len(f)):
        a = int(f.coord_off[f.ring_off[f.part_off[i]]])
        b = int(f.coord_off[f.ring_off[f.part_off[i] + 1]])
        xy = (ll[a:b] - np.array([LON, LAT])) * np.array([M_LON, M_LAT])
        sp = specs[i]
        tp = rows[i]
        ws = roads.taper_widths(sp.width, tp, ll[a:b, 0], ll[a:b, 1]) if tp else None
        w = np.full(len(xy), float(sp.width)) if ws is None else np.asarray(ws, np.float64)
        out.append((xy, w))
    return out


def _inside_ribbon(P, xy, w, margin=0.2, inset=0.08):
    """Whether points P (N, 2) lie in the ribbon (union of segment rectangles, flat caps, per-point widths) of xy, w,
    by more than margin m along a segment and inset m inside its edge."""
    a, b = xy[:-1], xy[1:]
    ab = b - a
    l2 = np.maximum((ab * ab).sum(1), 1e-12)
    rel = P[:, None, :] - a[None]
    t = (rel * ab[None]).sum(2) / l2[None]
    perp = np.abs(rel[..., 0] * ab[None, :, 1] - rel[..., 1] * ab[None, :, 0]) / np.sqrt(l2)[None]
    wmid = (w[:-1] + w[1:]) / 2.0
    along = t * np.sqrt(l2)[None]
    return (along >= margin) & (t <= 1.0) & (perp <= wmid[None] * 0.5 - inset)


def ribbon_overlap(f, i, j, rows=None, margin=0.2):
    """True when ribbons i and j overlap by more than the tolerance: samples along each centreline and its +/-45 %
    lateral lines are inside the other ribbon (interior, junction edge contact allowed; margin: how far inside along
    the other road's segment a sample must be to count)."""
    g = road_geometry(f, rows)
    for (pa, pb) in ((i, j), (j, i)):
        xy, w = g[pa]
        oxy, ow = g[pb]
        # centerline and lateral offset lines at +/- 45 % of the half width
        dx = np.diff(xy, axis=0)
        seg = np.hypot(dx[:, 0], dx[:, 1])
        tang = np.vstack([dx / np.maximum(seg[:, None], 1e-12)])
        tang = np.vstack([tang[:1], tang])
        normals = np.c_[-tang[:, 1], tang[:, 0]]
        for frac in (0.0, 0.45, -0.45):
            P = xy + normals * (frac * w / 2.0)[:, None]
            if _inside_ribbon(P, oxy, ow, margin=margin).any():
                return True
    return False


def travel_ones(cont_deg, arm_deg, left_hand=False):
    """The oneway rule value (travel along geometry) for an arm ray leaving the node at arm_deg that makes the
    drive-side flank its own geometric side (RHD: leaving arm side = hand * cross(u_cont, u_arm) sign matching;
    here computed from geometry so the fixture is a valid road layout in either handedness)."""
    # continuation axis leaves the node at cont_deg; n_left = (dx, dy) rotated +90 CCW in ENU = (-uy, ux)
    uc = (math.sin(cont_deg * DEG), math.cos(cont_deg * DEG))
    ua = (math.sin(arm_deg * DEG), math.cos(arm_deg * DEG))
    n = (-uc[1], uc[0])
    side = 1.0 if ua[0] * n[0] + ua[1] * n[1] > 0 else -1.0       # geometric side along left normal of continuation
    # side = travel_out * (-1 if left_hand else 1); travel_out = oneway rule (geometry leaves the node)
    return side * (-1.0 if left_hand else 1.0)


class ConvergenceGeometryTest(unittest.TestCase):
    def test_grid_arms_move_to_opposite_flanks_and_never_cross(self):
        """Synthetic grid: V 8/28/53 deg, arm widths 3-12 m, continuation 7-14 m, both handednesses. After the decode
        pass the two arms end on opposite sides of the continuation's axis, stay on their own side through the blend,
        do not cross, and their displacement fades monotonically to zero; geometry beyond the taper span is bit-identical."""
        cases_w = [(3.1, 3.1), (6.5, 9.8), (12.0, 4.0), (9.7, 9.8)]
        cases_c = [7.0, 10.2, 12.4, 14.0]
        for v_deg in (8.0, 28.0, 53.0):
            for wi, wj in cases_w:
                for wc in cases_c:
                    for lh in (False, True):
                        with self.subTest(v=v_deg, wi=wi, wj=wj, wc=wc, left_hand=lh):
                            f = cluster(v_deg, wi, wj, wc, lh)
                            orig = f.lonlat.copy()
                            # build the fixture with travel tags consistent with the handedness (cluster does)
                            # rows first (same geometry, before the move) are not needed: apply then read rows
                            moved = oneway_joins.apply(f, lh)
                            meta = f.__dict__.get("_oneway_conv")
                            self.assertIsNotNone(meta, "the decode pass must record the convergence (MYE-184)")
                            self.assertGreater(moved, 0, "the converging arms must move at the decode")
                            self.assertEqual(set(meta), {"n", "s"})
                            rows = roads.road_tapers(f)
                            self.assertTrue(rows[1] and rows[2], "both arms must get convergence taper rows")
                            self.assertEqual(rows[0], (), "the continuation keeps its own width")
                            node = node_enu(f, 0, 0)            # continuation end untouched at the node
                            uc = np.array([-1.0, 0.0])           # continuation outward axis (west)
                            nleft = np.array([0.0, -1.0])        # left normal of west = south
                            pp = {}
                            for k, name, idx in ((1, "n", 1), (2, "s", 2)):
                                a = int(f.coord_off[f.ring_off[f.part_off[idx]]])
                                end = np.array([(f.lonlat[a, 0] - LON) * M_LON, (f.lonlat[a, 1] - LAT) * M_LAT])
                                self.assertGreater(float(np.hypot(*(end - node))), 0.3,
                                                   f"arm {name} must end off the shared node, on its flank")
                                lateral = float((end - node) @ nleft)
                                pp[name] = lateral
                                # geometry through the blend stays on this arm's side of the continuation axis
                                xy, _w = road_geometry(f, rows)[idx]
                                lat = (xy - node) @ nleft
                                self.assertTrue(np.all(lat * np.sign(lateral) >= -0.05),
                                                f"arm {name} crosses the continuation axis")
                                # displacement fades monotonically from the endpoint outward
                                a0 = int(f.coord_off[f.ring_off[f.part_off[idx]]])
                                b0 = int(f.coord_off[f.ring_off[f.part_off[idx] + 1]])
                                disp = np.hypot((f.lonlat[a0:b0, 0] - orig[a0:b0, 0]) * M_LON,
                                                (f.lonlat[a0:b0, 1] - orig[a0:b0, 1]) * M_LAT)
                                dnode = np.hypot((orig[a0:b0, 0] - orig[0, 0]) * M_LON,
                                                 (orig[a0:b0, 1] - orig[0, 1]) * M_LAT)
                                order = np.argsort(dnode)
                                self.assertTrue(np.all(np.diff(disp[order]) <= 1e-6),
                                                "the lateral move must fade monotonically along the arm")
                                # beyond the taper span: bit-identical to before
                                span = rows[idx][0][3]
                                far = dnode > span + 1e-6
                                if far.any():
                                    self.assertEqual(f.lonlat[a0:b0][far].tobytes(), orig[a0:b0][far].tobytes(),
                                                     "output beyond the taper span must be unchanged")
                            self.assertLess(pp["n"] * pp["s"], 0.0,
                                            f"arms must be on opposite sides of the continuation, got {pp}")
                            # no pairwise ribbon overlap beyond tolerance (the continuation/arm junction mouth may
                            # share its corner: a sample must lie > 0.8 m inside the other ribbon there)
                            self.assertFalse(ribbon_overlap(f, 0, 1, margin=0.8), "continuation/north arm overlap")
                            self.assertFalse(ribbon_overlap(f, 0, 2, margin=0.8), "continuation/south arm overlap")
                            self.assertFalse(ribbon_overlap(f, 1, 2), "the two arms overlap")

    def test_ninety_degrees_is_not_a_convergence(self):
        f = cluster(90.0, 6.5, 6.5, 10.0)
        orig = f.lonlat.copy()
        cmoved, meta = (oneway_joins.convergence(f, False) if hasattr(oneway_joins, "convergence")
                        else (oneway_joins.apply(f, False), {}))
        self.assertEqual(meta, {}, "V 90 deg is over the 60 deg gate: no convergence")
        self.assertEqual(cmoved, 0)
        self.assertEqual(f.lonlat.tobytes(), orig.tobytes(), "nothing moves at V 90 deg")
        self.assertFalse(any(getattr(r, "suppress_median", False) for rr in roads.road_tapers(f) for r in rr))

    def test_left_hand_mirrors_the_flank_by_travel_side(self):
        """The same physical arms with the travel directions of a left-hand road go to their own (mirrored) flanks;
        with the right-hand travel tags and left_hand=True the chosen flanks mirror."""
        for v_deg in (8.0, 28.0, 53.0):
            fr = cluster(v_deg, 6.5, 9.8, 12.4, left_hand=False)
            fl = cluster(v_deg, 6.5, 9.8, 12.4, left_hand=True)
            oneway_joins.apply(fr, False)
            oneway_joins.apply(fl, True)
            # the two layouts are mirror images in travel tags, so the physical flanks are the same
            nr = node_enu(fr, 1, 0)
            ns_ = node_enu(fr, 2, 0)
            nl = node_enu(fl, 1, 0)
            nsl = node_enu(fl, 2, 0)
            self.assertEqual(np.sign(nr[1]), np.sign(nl[1]))
            self.assertEqual(np.sign(ns_[1]), np.sign(nsl[1]))
            # and with the same tags, flipping left_hand mirrors each chosen side
            f2 = cluster(v_deg, 6.5, 9.8, 12.4, left_hand=False)
            oneway_joins.apply(f2, True)
            n2 = node_enu(f2, 1, 0)
            self.assertAlmostEqual(float(n2[1]), -float(nr[1]), delta=0.15,
                                   msg="left_hand must be read: the same tags choose the mirrored flank")
            self.assertNotEqual(np.sign(nr[1]), np.sign(n2[1]))

    def test_taper_rows_property_grid(self):
        """road_tapers on the unmoved convergence grid (no decode metadata): one convergence row per arm at the node,
        target widths sum to the continuation width and respect DUAL_MIN_W, the easing is monotone from the target at
        the node back to the built width at the span, and the median cut is <= 0 inside the span, > 0 outside."""
        for v_deg in (8.0, 28.0, 53.0):
            for wi, wj in [(3.1, 3.1), (6.5, 9.8), (12.0, 4.0)]:
                for wc in (7.0, 10.2, 12.4, 14.0):
                    for lh in (False, True):
                        with self.subTest(v=v_deg, wi=wi, wj=wj, wc=wc, lh=lh):
                            f = cluster(v_deg, wi, wj, wc, lh)
                            rows = roads.road_tapers(f)
                            rn, rs = rows[1], rows[2]
                            self.assertEqual(len(rn), 1, "north arm: one convergence row")
                            self.assertEqual(len(rs), 1, "south arm: one convergence row")
                            self.assertEqual(rows[0], ())
                            t_n, t_s = rn[0][2], rs[0][2]
                            self.assertAlmostEqual(t_n + t_s, wc, delta=0.05,
                                                   msg="the arms' target widths fill the continuation width")
                            for t in (t_n, t_s):
                                self.assertGreaterEqual(t, roads.DUAL_MIN_W - 1e-4)
                                self.assertLessEqual(t, wc - roads.DUAL_MIN_W + 1e-4)
                            for idx, row, base in ((1, rn[0], wi), (2, rs[0], wj)):
                                self.assertTrue(getattr(row, "suppress_median", False))
                                node = node_enu(f, 0, 0)
                                rxy = np.array([(row[0] - LON) * M_LON, (row[1] - LAT) * M_LAT])
                                self.assertLess(float(np.hypot(*(rxy - node))), 0.05, "row at the joint node")
                                a = int(f.coord_off[f.ring_off[f.part_off[idx]]])
                                b = int(f.coord_off[f.ring_off[f.part_off[idx] + 1]])
                                ll = f.lonlat[a:b]
                                ws = roads.taper_widths(base, rows[idx], ll[:, 0], ll[:, 1])
                                self.assertIsNotNone(ws)
                                self.assertAlmostEqual(float(ws[0]), row[2], delta=0.03,
                                                       msg="the target width is reached at the node end")
                                d = np.hypot((ll[:, 0] - row[0]) * M_LON, (ll[:, 1] - row[1]) * M_LAT)
                                order = np.argsort(d)
                                diffs = np.diff(ws[order][d[order] <= row[3] + 1e-9])
                                # monotone from target to base (increasing if target narrower, decreasing if wider)
                                if row[2] <= base:
                                    self.assertTrue(np.all(diffs >= -1e-4), "monotone easing to the base width")
                                else:
                                    self.assertTrue(np.all(diffs <= 1e-4), "monotone easing to the base width")
                                far = d > row[3] + 0.5
                                if far.any():
                                    self.assertTrue(np.allclose(ws[far], base, atol=1e-4),
                                                    "unchanged beyond the span")
                                if not hasattr(roads, "taper_median_cut"):
                                    self.fail("roads.taper_median_cut must exist (MYE-184)")
                                cut = roads.taper_median_cut(rows[idx], ll[:, 0], ll[:, 1])
                                self.assertTrue(np.all(cut[d <= row[3] - 0.5] <= 0.0),
                                                "median suppressed inside the transition")
                                self.assertTrue(np.all(cut[d > row[3] + 0.5] > 0.0),
                                                "median kept outside the transition")
                                # whole point arrays beyond the span: taper_widths returns None
                                if far.any():
                                    self.assertIsNone(roads.taper_widths(base, rows[idx], ll[far, 0], ll[far, 1]))


class MedianAndBandTest(unittest.TestCase):
    def test_no_median_band_inside_transition(self):
        if not hasattr(roads, "TaperRow"):
            self.fail("roads.TaperRow must exist (MYE-184)")
        # one arm, endpoint at the node, median band on its inner side (New River-like built spec)
        sp = roads.Spec(9.937, "paved", True, "primary", True, 2.5, 1, None, None, 11.437)
        pts_xy = np.array([(t, 0.0, 10.0) for t in np.linspace(0.0, 80.0, 81)])
        la, lo = LAT + pts_xy[:, 1] / M_LAT, LON + pts_xy[:, 0] / M_LON
        row = roads.TaperRow(LON, LAT, 6.18, 20.0, suppress_median=True, anchor=(LON, LAT))
        cut = roads.taper_median_cut((row,), lo, la)
        self.assertIsNotNone(cut)
        ex = roads.extras(sp, pts_xy, LON, left_hand=False, country="US", median_cut=cut)
        med = [line for look, _w, line in ex if look.get("median")]
        self.assertTrue(med, "the median band exists beyond the transition")
        for line in med:
            d = np.hypot((line[:, 0] - 0.0) * 1.0, line[:, 1] * 0.0)
            self.assertTrue(np.all(d >= 20.0 - 1e-6),
                            "the median band (and its lines) must stop at the transition boundary")
        # without a convergence cut the band runs from the node (control)
        ex0 = roads.extras(sp, pts_xy, LON, left_hand=False, country="US")
        med0 = [line for look, _w, line in ex0 if look.get("median")]
        self.assertTrue(any(float(np.min(np.abs(line[:, 0]))) < 1e-6 for line in med0))

    def test_no_median_lawn_inside_transition(self):
        """surface.paint_roads: the median lawn stops at the convergence transition's boundary (MYE-184), kept beyond
        it. A wide edited median (lawn when median_width > MEDIAN_SLAB_M 6 m); the tapers mocked at one end."""
        import surface as sf
        from unittest import mock
        n = 128
        rows_i = np.arange(n)[:, None]
        cols = np.arange(n)[None, :]
        lat = LAT + (n / 2 - rows_i) * 2 / M_LAT + np.zeros((1, n))
        lon = LON + (cols - n / 2) * 2 / M_LON + np.zeros((n, 1))
        f = features([[(-200, 0), (200, 0)], [(200, 22), (-200, 22)]], ["secondary", "secondary"])
        f.attrs["name"] = np.array(["Boston Street", "Boston Street"], object)
        if not hasattr(roads, "TaperRow"):
            self.fail("roads.TaperRow must exist (MYE-184)")
        joint = (LON - 100.0 / M_LON, LAT)
        rows = [[roads.TaperRow(joint[0], joint[1], 6.5, 80.0, suppress_median=True)],
                [roads.TaperRow(joint[0], joint[1], 6.5, 80.0, suppress_median=True)]]
        with mock.patch.object(roads, "road_tapers", side_effect=lambda *a, **k: [tuple(r) for r in rows]):
            out = sf.paint_roads(np.full(lat.shape, sf.GRASS, np.uint8), lat, lon, [f], 2.0)
        # sample at y~10 m between the carriageways: x=-100 m (inside the 80 m span from -100) has no lawn; x=0
        # (outside the span) keeps it
        col_in = int(round(64 + (-100.0) / 2.0))
        self.assertNotEqual(int(out[64 - 5, col_in]), sf.LAWN,
                            "no phantom median lawn inside the convergence transition")
        self.assertEqual(int(out[64 - 5, 64]), sf.LAWN, "the lawn beyond the transition is unchanged")

    def test_extras_without_cut_is_unchanged(self):
        sp = roads.Spec(9.937, "paved", True, "primary", True, 2.5, 1, None, None, 11.437)
        pts_xy = np.array([(t, 0.0, 10.0) for t in np.linspace(0.0, 60.0, 61)])
        a = roads.extras(sp, pts_xy, LON, left_hand=False, country="US")
        b = roads.extras(sp, pts_xy, LON, left_hand=False, country="US", median_cut=None)
        self.assertEqual(len(a), len(b))
        for (la_, wa, pa), (lb_, wb, pb) in zip(a, b):
            self.assertEqual(la_, lb_)
            self.assertEqual(wa, wb)
            np.testing.assert_array_equal(pa, pb)


class SpotFixturesTest(unittest.TestCase):
    @staticmethod
    def spot_b(widths=(3.1, 3.1, 7.7), names=("Esperanza Road",) * 3, lanes=(1.0, 1.0, 1.0),
               classes=("tertiary",) * 3):
        # built/MYE-188 bearings: continuation 240.5 deg, arms 57.0 and 65.6 deg
        lines = [ray(240.5, 120.0), ray(57.0, 70.0), ray(65.6, 70.0)]
        ones = [0.0, travel_ones(240.5, 57.0), travel_ones(240.5, 65.6)]
        return make_road(lines, list(classes), list(widths), list(names), ones, list(lanes),
                         ids=["cont", "c1", "c2"])

    @staticmethod
    def spot_a(raw=False):
        """Spot A five ends (built MYE-188 bearings/widths): continuation 70.6 deg, Esperanza arms 261.4 and 233.4
        (primary), New River arms 307.0 and 0.5 (primary); Esperanza is Stage 1, New River Stage 2."""
        if raw:
            wc, e1, e2, n1, n2 = 12.4, 9.9, 6.6, 9.44, 10.38
        else:
            wc, e1, e2, n1, n2 = 12.4, 9.721, 9.834, 9.937, 9.999
        lines = [ray(70.6, 130.0), ray(261.4, 90.0), ray(233.4, 90.0), ray(307.0, 90.0), ray(0.5, 90.0)]
        classes = ["tertiary", "primary", "primary", "primary", "primary"]
        names = ["Esperanza Road", "Esperanza Road", "Esperanza Road", "New River Road", "New River Road"]
        widths = [wc, e1, e2, n1, n2]
        lanes = ([4.0, 3.0, 2.0, n1 / 3.3, n2 / 3.3] if raw else [4.0, 2.0, 2.0, 2.0, 2.0])
        # travel directions consistent with the physical sides (continuation axis 70.6; arms outward bearings)
        def tw(arm_deg, cont_deg=70.6):
            return int(round(travel_ones(cont_deg, arm_deg)))
        ones = [0, tw(261.4), tw(233.4), 0, 0]
        # New River pair: pair bisector ~333.75 deg; geometric side relative the pair's normal decides travel_out
        for k, arm_deg in ((3, 307.0), (4, 0.5)):
            b = (math.sin(333.75 * DEG), math.cos(333.75 * DEG))
            u = (math.sin(arm_deg * DEG), math.cos(arm_deg * DEG))
            n = (-b[1], b[0])
            side = 1.0 if u[0] * n[0] + u[1] * n[1] > 0 else -1.0
            ones[k] = int(round(side))
        return make_road(lines, classes, widths, names, ones, lanes,
                         ids=["cont", "esp1", "esp2", "nr1", "nr2"])

    def test_spot_b_built_fixture(self):
        f = self.spot_b(widths=(7.7, 3.1, 3.1))
        oneway_joins.apply(f, False)
        meta = f.__dict__.get("_oneway_conv")
        self.assertIsNotNone(meta, "the decode pass must record the convergence (MYE-184)")
        self.assertEqual(set(meta), {"c1", "c2"})
        self.assertEqual(meta["c1"][0]["stage"], 1)
        rows = roads.road_tapers(f)
        self.assertTrue(rows[1] and rows[2], "Spot B connectors get convergence taper rows")
        self.assertEqual(rows[0], ())
        self.assertAlmostEqual(rows[1][0][2] + rows[2][0][2], 7.7, delta=0.05)
        for idx in (1, 2):
            self.assertGreater(rows[idx][0][3], 24.0, "the 8.6 deg wedge needs a longer blend than 20 m")
            self.assertLess(rows[idx][0][3], 40.0)
        self.assertFalse(ribbon_overlap(f, 0, 1))
        self.assertFalse(ribbon_overlap(f, 0, 2))
        self.assertFalse(ribbon_overlap(f, 1, 2))

    def test_spot_b_raw_osm_variant(self):
        f = self.spot_b(widths=(10.20, 4.674, 4.747), lanes=(2.0, 1.0, 1.0))
        oneway_joins.apply(f, False)
        rows = roads.road_tapers(f)
        self.assertTrue(rows[1] and rows[2])
        self.assertAlmostEqual(rows[1][0][2] + rows[2][0][2], 10.20, delta=0.05)
        self.assertFalse(ribbon_overlap(f, 0, 1))
        self.assertFalse(ribbon_overlap(f, 0, 2))
        self.assertFalse(ribbon_overlap(f, 1, 2))

    def test_spot_a_built_both_stages(self):
        f = self.spot_a()
        oneway_joins.apply(f, False)
        meta = f.__dict__.get("_oneway_conv")
        self.assertIsNotNone(meta, "the decode pass must record the convergence (MYE-184)")
        self.assertEqual(set(meta), {"esp1", "esp2", "nr1", "nr2"})
        self.assertEqual(meta["esp1"][0]["stage"], 1)
        self.assertEqual(meta["esp2"][0]["stage"], 1)
        self.assertEqual(meta["nr1"][0]["stage"], 2)
        self.assertEqual(meta["nr2"][0]["stage"], 2)
        rows = roads.road_tapers(f)
        self.assertEqual(rows[0], ())
        self.assertAlmostEqual(rows[1][0][2] + rows[2][0][2], 12.4, delta=0.05)
        self.assertAlmostEqual(rows[3][0][2] + rows[4][0][2], 12.4, delta=0.05)
        for i in (1, 2, 3, 4):
            self.assertTrue(rows[i])
        for i in range(5):
            for j in range(i + 1, 5):
                self.assertFalse(ribbon_overlap(f, i, j), f"Spot A ribbons {i} and {j} overlap")
        # the T-end pair's two mouths both sit on the cross street's flank on the pair's side, parted along it
        g = road_geometry(f, rows)
        uc = np.array([math.sin(70.6 * DEG), math.cos(70.6 * DEG)])
        nc = np.array([-uc[1], uc[0]])
        e_nr = [g[3][0][0], g[4][0][0]]
        flank = [float(e @ nc) for e in e_nr]
        along = [float(e @ uc) for e in e_nr]
        self.assertGreater(flank[0] * flank[1], 0.0, "the two mouths lie on the same cross-street flank")
        self.assertGreater(min(abs(x) for x in flank), 4.0, "the mouths stand at the cross street's edge, not its centre")
        self.assertGreater(abs(along[0] - along[1]), 4.0, "the two mouths are parted along the cross street")
        self.assertFalse(ribbon_overlap(f, 3, 4), "the two New River mouths overlap")

    def test_spot_a_raw_variant(self):
        f = self.spot_a(raw=True)
        oneway_joins.apply(f, False)
        rows = roads.road_tapers(f)
        for i in (1, 2, 3, 4):
            self.assertTrue(rows[i])
        for i in range(5):
            for j in range(i + 1, 5):
                self.assertFalse(ribbon_overlap(f, i, j), f"raw Spot A ribbons {i} and {j} overlap")


class OnewayRuleTest(unittest.TestCase):
    """Convergence reads the one-way sense from the layer's built oneway rule (Overture access restrictions, the source
    of Spec.oneway / dir), not only the per-cell osm_oneway tag column: a merged feature's tag can be empty in one
    cell copy (the joined tag came from another of its ways) while the carriageway is one-way in every cell."""

    def test_convergence_reads_built_oneway_rule_when_tag_column_is_empty(self):
        a = cluster(28.0, 6.5, 9.8, 12.4)
        oneway_joins.apply(a, False)
        b = cluster(28.0, 6.5, 9.8, 12.4)
        ow = b.attrs["osm_oneway"].copy()
        ow[1] = ""
        b.attrs["osm_oneway"] = ow
        oneway_joins.apply(b, False)
        self.assertIsNotNone(b.__dict__.get("_oneway_conv"),
                             "an arm whose osm_oneway tag is empty is still one-way by its built oneway rule")
        self.assertEqual(a.lonlat.tobytes(), b.lonlat.tobytes(),
                         "same geometry whether the tag column or the rule carries the one-way sense")
        ra, rb = roads.road_tapers(a), roads.road_tapers(b)
        self.assertEqual([tuple(r[:4]) for r in ra[1]], [tuple(r[:4]) for r in rb[1]])
        self.assertAlmostEqual(rb[1][0][2] + rb[2][0][2], 12.4, delta=0.05,
                               msg="the arms' targets still fill the continuation width")
        for i in range(3):
            for j in range(i + 1, 3):
                self.assertFalse(ribbon_overlap(b, i, j), f"ribbons {i} and {j} overlap")

    def test_multi_pair_cell_without_continuation_does_not_mispair_a_oneway_carriageway(self):
        # a neighbour cell copy of a multi-pair/T-end node (Spot A-like): both pairs' arms, no aligned continuation
        # in this cell, and one New River carriageway's osm_oneway tag column empty while its built oneway rule says
        # one-way. It must not be taken for a two-way cross street (Stage 2) and drag the Esperanza pair onto it.
        lines = [ray(261.4, 90.0), ray(233.4, 90.0), ray(307.0, 90.0), ray(0.5, 90.0)]
        f = make_road(lines, ["primary"] * 4, [9.285, 9.917, 9.946, 9.999],
                      ["Esperanza Road"] * 2 + ["New River Road"] * 2,
                      [1.0, -1.0, 1.0, -1.0], [2.0] * 4, ids=["e1", "e2", "n1", "n2"])
        f.attrs["osm_oneway"] = np.array(["yes", "-1", "yes", ""], object)
        orig = f.lonlat.copy()
        moved, meta = oneway_joins.convergence(f, False)
        self.assertEqual(meta, {}, "no two-way road at this node: no convergence and no Stage 2 mispairing")
        self.assertEqual(moved, 0)
        self.assertEqual(f.lonlat.tobytes(), orig.tobytes(), "nothing moves")
        self.assertFalse(any(getattr(r, "suppress_median", False) for rr in roads.road_tapers(f) for r in rr),
                         "no convergence taper rows in this cell copy")


class NegativeCasesTest(unittest.TestCase):
    def test_switch_off_keeps_the_old_output(self):
        from unittest import mock
        f = cluster(28.0, 6.5, 9.8, 12.4)
        orig = f.lonlat.copy()
        with mock.patch.object(oneway_joins, "ON", False):
            oneway_joins.apply(f, False)
            self.assertEqual(f.lonlat.tobytes(), orig.tobytes(), "BNGE_ONEWAY_JOINS=0: no decode move")
            self.assertFalse(any(getattr(r, "suppress_median", False) for rr in roads.road_tapers(f) for r in rr),
                             "BNGE_ONEWAY_JOINS=0: no convergence taper rows")

    def test_parallel_divided_roads_untouched(self):
        # two parallel one-way carriageways same name/class, 20 m apart, no convergence node
        f = make_road([ray(90.0, 0.01, 2) and [(0, 10), (100, 10)], [(0, -10), (100, -10)]],
                      ["primary", "primary"], [7.0, 7.0], ["Boston Street", "Boston Street"], [1.0, -1.0],
                      [2.0, 2.0], ids=["a", "b"])
        orig = f.lonlat.copy()
        if hasattr(oneway_joins, "convergence"):
            moved, meta = oneway_joins.convergence(f, False)
            self.assertEqual(meta, {})
            self.assertEqual(moved, 0)
            self.assertEqual(f.lonlat.tobytes(), orig.tobytes())
        self.assertFalse(any(getattr(r, "suppress_median", False) for rr in roads.road_tapers(f) for r in rr))

    def test_single_oneway_join_still_moves_to_its_lane(self):
        f = features([[(-100, 0), (0, 0), (100, 0)], [(0, -60), (0, -30), (0, 0)], [(0, -60), (40, -60)]],
                     ["secondary", "residential", "residential"])
        f.attrs["osm_oneway"] = np.array(["", "yes", "yes"])
        f.attrs["osm_lanes"] = np.array([4.0, np.nan, np.nan])
        x0 = f.lonlat[:, 0].copy()
        self.assertEqual(oneway_joins.apply(f), 1, "the lone one-way end still moves as before")
        dx = (f.lonlat[:, 0] - x0) * M_LON
        self.assertAlmostEqual(dx[5], min(4 * oneway_joins.LANE_M / 4, oneway_joins.MAX_SHIFT_M), places=3)
        self.assertNotIn("_oneway_conv", f.__dict__)

    def test_head_to_tail_v180_not_convergence(self):
        # two opposing one-ways pointing head-to-tail at a node: arms along the same line opposite directions (V 180)
        f = make_road([[(0, 0), (-100, 0)], [(0, 0), (100, 0)], [(0, 0), (0, -100)]],
                      ["primary", "primary", "tertiary"], [6.5, 6.5, 10.0],
                      ["Road", "Road", "Road"], [1.0, -1.0, 0.0], [2.0, 2.0, 3.0], ids=["a", "b", "c"])
        orig = f.lonlat.copy()
        if hasattr(oneway_joins, "convergence"):
            moved, meta = oneway_joins.convergence(f, False)
            self.assertEqual(meta, {}, "V ~180 deg is not a convergence")
            self.assertEqual(f.lonlat.tobytes(), orig.tobytes())
        self.assertFalse(any(getattr(r, "suppress_median", False) for rr in roads.road_tapers(f) for r in rr))

    def test_residential_hidden_hills_pair_untouched(self):
        # residential one-ways are not in DUAL_CLASSES (out of scope): widths 5.5 / 7.7 stay unpaired and untrimmed
        f = make_road([ray(270.0, 90.0), ray(90.0 + 4.3, 90.0), ray(90.0 - 4.3, 90.0)],
                      ["tertiary", "residential", "residential"], [7.7, 5.5, 7.7],
                      ["Hidden Hills Road"] * 3, [0.0, -1.0, 1.0], [1.0, None, None],
                      ids=["hidden_cont", "hh1", "hh2"])
        # (the continuation is tertiary Esperanza; the residential arms are Hidden Hills, not paired by convergence)
        orig = f.lonlat.copy()
        if hasattr(oneway_joins, "convergence"):
            moved, meta = oneway_joins.convergence(f, False)
            self.assertEqual(meta, {}, "residential arms are outside DUAL_CLASSES")
            self.assertEqual(f.lonlat.tobytes(), orig.tobytes())
        self.assertFalse(any(getattr(r, "suppress_median", False) for rr in roads.road_tapers(f) for r in rr))
        specs = roads.road_specs(f)
        self.assertAlmostEqual(float(specs[1].width), 5.5, delta=0.01)
        self.assertAlmostEqual(float(specs[2].width), 7.7, delta=0.01)

    def test_divergent_split_not_convergence(self):
        # both arms leave the node (same travel sense): a split, not a convergence
        f = cluster(28.0, 6.5, 6.5, 10.0)
        # make both arms travel away from the node (+1)
        f.rules["oneway"] = rules([(1, 1.0), (2, 1.0)], "float")
        f.attrs["osm_oneway"] = np.array(["", "yes", "yes"], object)
        orig = f.lonlat.copy()
        if hasattr(oneway_joins, "convergence"):
            moved, meta = oneway_joins.convergence(f, False)
            self.assertEqual(meta, {})
            self.assertEqual(f.lonlat.tobytes(), orig.tobytes())
        self.assertFalse(any(getattr(r, "suppress_median", False) for rr in roads.road_tapers(f) for r in rr))

    def test_no_continuation_t_end_not_convergence(self):
        # opposing one-way pair meeting at a node with no two-way arm at all: Stage 2 requires a cross two-way road
        f = make_road([ray(90.0 + 14.0, 90.0), ray(90.0 - 14.0, 90.0)],
                      ["primary", "primary"], [6.5, 6.5], ["Road", "Road"], [-1.0, 1.0],
                      [2.0, 2.0], ids=["n", "s"])
        orig = f.lonlat.copy()
        if hasattr(oneway_joins, "convergence"):
            moved, meta = oneway_joins.convergence(f, False)
            self.assertEqual(meta, {})
            self.assertEqual(f.lonlat.tobytes(), orig.tobytes())
        self.assertFalse(any(getattr(r, "suppress_median", False) for rr in roads.road_tapers(f) for r in rr))


class TileCutsAndSeamsTest(unittest.TestCase):
    def test_tapered_tile_road_cuts(self):
        """_TileRoads accepts per-point half widths and lateral shifts (MYE-184): the packed blockers follow the
        tapered width and the shift, so markings/sidewalk cuts use the drawn edge."""
        class Sp:
            width = 8.0
        pts = np.c_[np.linspace(0.0, 40.0, 5), np.zeros(5), np.zeros(5)]
        rl = [("r0", Sp(), pts, None)]
        try:
            tr = roads._TileRoads(rl, [(np.array([4.0, 4.0, 8.0, 8.0, 8.0]), np.array([0.0, 0.0, 1.0, 1.0, 1.0]))])
        except TypeError as e:
            self.fail(f"_TileRoads must accept tapered half widths / shifts (MYE-184): {e}")
        # widths 4..8: the first segment has half 2.0 (4 m wide), the later ones half 4.0
        self.assertTrue(len(tr.half) >= 2)
        self.assertAlmostEqual(float(tr.half.min()), 2.0, delta=1e-3)
        self.assertAlmostEqual(float(tr.half.max()), 4.0, delta=1e-3)
        # shifted later part: the packed blocker's lateral (y) position moved by the shift
        far_y = max(float(np.max(np.abs(ln[:, 1]))) for ln in tr.lines)
        self.assertGreater(far_y, 0.9, "the lateral shift moves the packed blocker")

    def test_topology_readers_keep_the_junction_node(self):
        """The drawn arms end on the continuation's flanks, but the topology readers (junctions.find's corners and
        crosswalks, furniture's signal arms) see each arm's moved end snapped back to the joint node, so the junction
        stays one node (MYE-184)."""
        f = cluster(28.0, 6.5, 9.8, 12.4)
        oneway_joins.apply(f, False)
        specs = roads.road_specs(f)
        import geodesy
        from test_roads import FRAME, LAT as _LAT, LON as _LON, M_LAT as _MLAT, M_LON as _MLON
        roads_list = []
        seen = {}
        for i in range(len(f)):
            a = int(f.coord_off[f.ring_off[f.part_off[i]]])
            b = int(f.coord_off[f.ring_off[f.part_off[i] + 1]])
            xy = (f.lonlat[a:b] - np.array([_LON, _LAT])) * np.array([_MLON, _MLAT])
            pts = np.c_[xy, np.zeros(len(xy))]
            fid = str(f.ids[i])
            roads_list.append((fid, specs[i], pts, float(np.mean(f.lonlat[a:b, 0]))))
            seen[fid] = (f, i, specs[i])
        fn = getattr(roads, "_topology_roads", None)
        self.assertIsNotNone(fn, "roads._topology_roads must exist (MYE-184)")
        jr = fn(FRAME, roads_list, seen)
        # the drawn arm ends are off the node (on the flanks), the topology view's arms end at the node
        for i in (1, 2):
            self.assertGreater(float(np.hypot(*(roads_list[i][2][0, :2] - roads_list[0][2][0, :2]))), 0.5)
            self.assertLess(float(np.hypot(*(jr[i][2][0, :2] - jr[0][2][0, :2]))), 0.05)
        import furniture
        arms = furniture._arms(jr)
        self.assertTrue(any(len(v) >= 3 for v in arms.values()),
                        "furniture._arms must see all three arms at one junction node")

    def test_joint_desc_preserves_convergence_rows_and_seams(self):
        if not hasattr(oneway_joins, "convergence"):
            self.fail("oneway_joins.convergence must exist (MYE-184)")
        f = cluster(28.0, 6.5, 9.8, 12.4)
        oneway_joins.apply(f, False)
        rows = roads.road_tapers(f)
        # two copies in different cells: joint_desc keeps the owning cell's rows, same order and attributes
        g = make_road([ray(270.0, 120.0), ray(90.0 + 14.0, 95.0), ray(90.0 - 14.0, 95.0)],
                      ["tertiary", "primary", "primary"], [12.4, 6.5, 9.8],
                      ["Convergence Road"] * 3, [0.0, -1.0, 1.0], [4.0, 2.0, 2.0], ids=["cont", "n", "s"])
        g.__dict__["_oneway_conv"] = f.__dict__.get("_oneway_conv")
        g.lonlat[:] = f.lonlat
        c1 = "14/2833/6551"
        c2 = "14/2832/6551"
        f.__dict__["_bnge_cell"] = c1
        g.__dict__["_bnge_cell"] = c2
        jd = roads.joint_desc([(f, 1), (g, 1)], lambda h: roads.road_tapers(h))
        self.assertEqual(len(jd), 1)
        self.assertEqual(tuple(jd[0][:4]), tuple(rows[1][0][:4]))
        self.assertTrue(getattr(jd[0], "suppress_median", False))
        self.assertIsNotNone(getattr(jd[0], "anchor", None))
        # deterministic: fresh copies give the same bits and rows
        f2 = cluster(28.0, 6.5, 9.8, 12.4)
        oneway_joins.apply(f2, False)
        self.assertEqual(f2.lonlat.tobytes(), f.lonlat.tobytes())
        r2 = roads.road_tapers(f2)
        self.assertEqual([tuple(x[:4]) for x in r2[1]], [tuple(x[:4]) for x in rows[1]])
        self.assertEqual([getattr(x, "anchor", None) for x in r2[1]], [getattr(x, "anchor", None) for x in rows[1]])

    def test_baked_formats_bumped(self):
        import plancache
        self.assertGreater(roads.FACTS_FORMAT, 35)
        self.assertGreater(plancache.PLANS_FORMAT, 114)
        import mapdata
        self.assertGreaterEqual(mapdata.LAYER_VERSIONS["roads"], 11)


if __name__ == "__main__":
    unittest.main()
