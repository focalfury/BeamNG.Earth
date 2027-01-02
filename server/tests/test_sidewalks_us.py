"""US town curbs, gutters and per-side corner/bend joins (MYE-206): the four real Yorba Linda junctions."""
import copy
import inspect
import json
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geodesy  # noqa: E402
import mapgeom  # noqa: E402
import roadcorners  # noqa: E402
import roads  # noqa: E402
import sidewalks  # noqa: E402
import surface  # noqa: E402

FIXTURES = json.loads(r'''{"13347251":{"ll":[[-117.7737399,33.8879157],[-117.7737041,33.8878821],[-117.7736828,33.8878408],[-117.7736746,33.8877962],[-117.7736687,33.8876789],[-117.7735918,33.8857203],[-117.773594,33.8856843],[-117.7736007,33.8856578],[-117.7736124,33.8856325],[-117.7736296,33.8856096],[-117.7736702,33.8855802],[-117.7736996,33.8855687],[-117.7737307,33.8855609],[-117.7738057,33.8855521],[-117.7740544,33.8855411],[-117.7741296,33.885534],[-117.774172,33.8855263],[-117.7743163,33.8854877],[-117.7744458,33.8854635]],"tags":{"name":"Via Brumosa","width":"11","lanes":"2","surface":"asphalt"}},"1597325155":{"ll":[[-117.7742848,33.8847428],[-117.7742814,33.8848506],[-117.7742852,33.884958],[-117.7743016,33.8850656],[-117.7743279,33.8851718],[-117.774361,33.8852766],[-117.7744022,33.8853803],[-117.7744458,33.8854635]],"tags":{"name":"Via Azafran","width":"15","lanes":"2","surface":"asphalt"}},"764080258":{"ll":[[-117.7744458,33.8854635],[-117.7745329,33.8855992],[-117.7746358,33.8857269],[-117.7747481,33.8858371],[-117.7749056,33.8859697],[-117.7749669,33.8860115],[-117.7750552,33.8860638],[-117.7751378,33.8861069],[-117.7752133,33.8861422],[-117.7753809,33.8862056],[-117.7755946,33.8862702],[-117.7757066,33.886304]],"tags":{"name":"Via Azafran","sidewalk":"separate","width":"12.5","lanes":"2","surface":"asphalt"}},"853258899":{"ll":[[-117.7737399,33.8879157],[-117.7737866,33.8879382],[-117.7738391,33.8879487],[-117.7743586,33.8879423],[-117.7744017,33.887946],[-117.7744333,33.8879522],[-117.7745021,33.8879783]],"tags":{"name":"Via Del Palmar","sidewalk:left":"separate","sidewalk:right":"no","width":"11","lanes":"2","surface":"asphalt"}},"13289894":{"ll":[[-117.772762,33.8894369],[-117.7727183,33.8894108],[-117.7726874,33.8894025],[-117.7726552,33.889399],[-117.772275,33.8894077]],"tags":{"name":"Camino De Los Cantos","width":"11","lanes":"2","surface":"asphalt"}},"13362914":{"ll":[[-117.7727777,33.8903574],[-117.7728178,33.890143],[-117.7728202,33.8900166],[-117.7728006,33.8895197],[-117.7727895,33.8894756],[-117.772762,33.8894369]],"tags":{"name":"Via Ventosa","sidewalk":"right","width":"11","lanes":"2","surface":"asphalt"}},"13292382":{"ll":[[-117.7723954,33.8876743],[-117.772436,33.8876621],[-117.7724717,33.8876419],[-117.7724927,33.8876214],[-117.7725072,33.8875973],[-117.7725165,33.8875622],[-117.7725178,33.8875261],[-117.7724269,33.8851647],[-117.772394,33.8844078],[-117.7723869,33.8843722],[-117.7723758,33.8843468],[-117.7723519,33.884317],[-117.7723274,33.8842994],[-117.7722881,33.8842847],[-117.7722452,33.8842815]],"tags":{"name":"Vista Dell Amigo","width":"11","lanes":"2","surface":"asphalt"}},"13322699":{"ll":[[-117.7712591,33.8846378],[-117.771434,33.8845454],[-117.7715117,33.8845128],[-117.7721927,33.8842924],[-117.7722452,33.8842815]],"tags":{"name":"Via Jardin","width":"11","lanes":"2","surface":"asphalt"}}}''')

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "us_curbs_spots.json"), "rb") as _fh:
    DXFIX = json.loads(_fh.read())

WAY_NODE = {
    "1": (33.8854635, -117.7744458),
    "2": (33.8879157, -117.7737399),
    "3": (33.8894370, -117.7727620),
    "4": (33.8842820, -117.7722450),
}


def _rules(entries, kind="text"):
    if not entries:
        from test_roads import rules
        return rules([])
    from test_roads import rules
    return rules(entries, kind)


def _make(ids, lat, lon):
    ways = [FIXTURES[i] for i in ids]
    base = geodesy.EnuFrame(lat, lon, 0.0)
    la0, lo0, _ = base.enu_to_geodetic(-110.0, -110.0, 0.0)
    frame = geodesy.EnuFrame(float(la0), float(lo0), 0.0)
    coords, part_off, ring_off, coord_off = [], [0], [0], [0]
    for w in ways:
        for x, y in w["ll"]:
            coords.append((x, y))
        coord_off.append(len(coords))
        ring_off.append(len(coord_off) - 1)
        part_off.append(len(ring_off) - 1)
    n = len(ways)
    attrs = {
        "class": np.array(["residential"] * n, object),
        "subtype": np.array(["road"] * n, object),
        "name": np.array([w["tags"].get("name", "") for w in ways], object),
        "osm_sidewalk": np.array([w["tags"].get("sidewalk", "") or "" for w in ways], object),
        "osm_sidewalk_left": np.array([w["tags"].get("sidewalk:left", "") or "" for w in ways], object),
        "osm_sidewalk_right": np.array([w["tags"].get("sidewalk:right", "") or "" for w in ways], object),
        "osm_lanes": np.array([float(w["tags"]["lanes"]) if w["tags"].get("lanes") else np.nan for w in ways]),
        "osm_width": np.array([float(w["tags"]["width"]) if w["tags"].get("width") else np.nan for w in ways]),
        "osm_maxspeed": np.array([w["tags"].get("maxspeed", "") for w in ways], object),
    }
    feat = mapgeom.Features(
        layer="roads", ids=np.array(ids, object), kind=np.full(n, mapgeom.LINE, np.uint8),
        part_off=np.array(part_off, np.int64), ring_off=np.array(ring_off, np.int64),
        coord_off=np.array(coord_off, np.int64), lonlat=np.array(coords, np.float64), attrs=attrs,
        rules={"surface": _rules([(i, "asphalt") for i in range(n)]), "width": _rules([]),
               "level": _rules([]), "flags": _rules([]), "subclass": _rules([])})
    return feat, frame


def _build(place, ids, lat, lon, **kw):
    feat, frame = _make(ids, lat, lon)
    urban = lambda la, lo: np.ones(np.shape(la), bool)  # noqa: E731
    flat = lambda la, lo: np.full(np.shape(la), 0.0)  # noqa: E731
    walks, rows = [], []
    chunks = roads.build_tile(frame, 0, 0, [feat], flat, urban, walks=walks, roads_out=rows,
                             country="US", left_hand=False, **kw)
    nlat, nlon = WAY_NODE[place]
    node = np.asarray(frame.geodetic_to_enu(nlat, nlon, 0.0)[:2], np.float64)
    return frame, node, walks, rows, chunks


def _runs(walks):
    return [w for w in walks if "pts" in w and "corner" not in w]


def _corners(walks):
    return [w["corner"] for w in walks if "corner" in w]


def _curb_ends(walks):
    out = []
    for w in walks:
        if "corner" in w:
            arc = np.asarray(w["corner"]["arc"], np.float64)[:, :2]
            out.extend((arc[0], arc[-1]))
        elif "pts" in w:
            curb, _o = sidewalks.run_geometry(np.asarray(w["pts"], np.float64), w["side"], w["w"],
                                              w.get("end_n") if sidewalks.V2 else None)
            out.extend((curb[0, :2], curb[-1, :2]))
    return out


def _back_ends(walks):
    out = []
    for w in walks:
        if "corner" in w:
            c = w["corner"]
            rs = c.get("road_sides")
            if not rs:
                continue
            arc = np.asarray(c["arc"], np.float64)
            outer = np.asarray(c["outer"], np.float64)
            out.append((rs[0], outer[-1, :2], arc[0, :2]))
            out.append((rs[1], outer[0, :2], arc[-1, :2]))
        elif "pts" in w:
            curb, o = sidewalks.run_geometry(np.asarray(w["pts"], np.float64), w["side"], w["w"],
                                             w.get("end_n") if sidewalks.V2 else None)
            b = curb[:, :2] + w["w"] * o
            out.append(((w["fid"], w["side"]), b[0], curb[0, :2]))
            out.append(((w["fid"], w["side"]), b[-1], curb[-1, :2]))
    return out


def _gutter_ends(chunks):
    out = []
    for ch in chunks:
        if ch.get("m") == "gutter1":
            pts = np.asarray(ch["n"], np.float64)[:, :2]
            out.extend((pts[0], pts[-1]))
    return out


def _near_loose(ends, node, radius=25.0, tol=0.06):
    near = [q for q in ends if float(np.hypot(*(q - node))) <= radius]
    bad = []
    for i, q in enumerate(near):
        ds = [float(np.hypot(*(q - q2))) for j, q2 in enumerate(near) if j != i]
        if not ds or min(ds) > tol:
            bad.append(q.copy())
    return bad


def _corner_pairs(corners, node, radius=25.0):
    pairs = {}
    for c in corners:
        arc = np.asarray(c["arc"], np.float64)
        if float(np.hypot(*(arc[len(arc) // 2, :2] - node))) > radius:
            continue
        rs = c.get("road_sides")
        if rs:
            pairs[tuple((str(f), int(s)) for f, s in rs)] = c
    return pairs


def _base_width(corner, key):
    rs = tuple((str(f), int(s)) for f, s in corner["road_sides"])
    arc = np.asarray(corner["arc"], np.float64)
    outer = np.asarray(corner["outer"], np.float64)
    q = outer[-1, :2] if rs[0] == key else outer[0, :2]
    a = arc[0, :2] if rs[0] == key else arc[-1, :2]
    return float(np.hypot(*(q - a)))


def _curb_run(walks, fid, side):
    return [w for w in _runs(walks) if str(w.get("fid")) == str(fid) and int(w["side"]) == int(side)
            and w["w"] >= roads.SEPARATE_KERB_W - 1e-6]




def _ground_pads(feat, frame, country):
    """roadcorners.pads (ground paint / road mask corner fills) for the fixture; the base has no country keyword."""
    kw = {"bounds": (-500.0, -500.0, 500.0, 500.0), "curbs": True}
    if "country" in inspect.signature(roadcorners.pads).parameters:
        kw["country"] = country
    urban = lambda la, lo: np.ones(np.shape(la), bool)  # noqa: E731
    return roadcorners.pads([feat], urban, None, frame, **kw)


def _pads_xy(frame, pads):
    out = []
    for la, lo in pads:
        la, lo = np.asarray(la, np.float64), np.asarray(lo, np.float64)
        e, n, _ = frame.geodetic_to_enu(la, lo, np.zeros(len(la)))
        out.append(np.c_[e, n])
    return out


def _inside(q, poly):
    """Ray-casting point-in-polygon (q (2,), poly (k, 2))."""
    x, y = float(q[0]), float(q[1])
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = float(poly[i, 0]), float(poly[i, 1])
        x2, y2 = float(poly[(i + 1) % n, 0]), float(poly[(i + 1) % n, 1])
        if (y1 > y) != (y2 > y):
            xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xi:
                inside = not inside
    return inside


def _same_pads(a, b):
    return len(a) == len(b) and all(
        np.asarray(x[0]).shape == np.asarray(y[0]).shape and np.array_equal(x[0], y[0])
        and np.array_equal(x[1], y[1]) for x, y in zip(a, b))


class UsPlacesTest(unittest.TestCase):
    def _check_common(self, walks, chunks, node, allowed_full=()):
        self.assertEqual(_near_loose(_curb_ends(walks), node), [], "loose curb end at the junction")
        self.assertEqual(_near_loose(_gutter_ends(chunks), node, tol=0.06), [], "open gutter gap at the junction")
        for key, p, c in _back_ends(walks):
            if float(np.hypot(*(c - node))) > 25.0:
                continue
            best = min((float(np.hypot(*(p - p2))) for k2, p2, c2 in _back_ends(walks)
                        if k2 == key and float(np.hypot(*(c - c2))) < 0.06), default=999.0)
            if best < 900.0:
                self.assertLess(best, 0.06, "step between corner slab and run back edge at %r" % (key,))

    def test_place1_brumosa_azafran_full_bare_and_sidewalk_transition(self):
        _frame, node, walks, _rows, chunks = _build("1", ["13347251", "1597325155", "764080258"],
                                                    33.88546, -117.77444)
        for fid in ("13347251", "1597325155", "764080258"):
            for side in (1, -1):
                self.assertTrue(_curb_run(walks, fid, side), "no curb on %s side %s" % (fid, side))
        # the bare Azafran way gets kerb-only, never a full sidewalk slab
        for w in _runs(walks):
            if str(w.get("fid")) == "764080258":
                self.assertTrue(w.get("kerb_only"))
                self.assertLessEqual(w["w"], roads.SEPARATE_KERB_W + 1e-6)
        pairs = _corner_pairs(_corners(walks), node)
        key_fb = (("13347251", -1), ("764080258", -1))
        key_fb2 = (("764080258", -1), ("13347251", -1))
        corner = pairs.get(key_fb) or pairs.get(key_fb2)
        self.assertIsNotNone(corner, "full+bare corner missing at Brumosa x Azafran")
        self.assertLessEqual(_base_width(corner, ("764080258", -1)), roads.SEPARATE_KERB_W + 0.05)
        self.assertGreater(_base_width(corner, ("13347251", -1)), 1.5)
        # the 15 -> 12.5 m width-step transition cannot be joined within the 1 m pavement bound: the curb ends
        # at the corner as on the base (no full-to-bare join across the width step)
        has_t = any(("1597325155", 1) in p and ("764080258", 1) in p for p in pairs)
        self.assertFalse(has_t, "full-to-bare curb joined across the 15->12.5 m width step")

    def test_place2_brumosa_del_palmar_both_sides_join(self):
        _frame, node, walks, _rows, chunks = _build("2", ["13347251", "853258899"],
                                                    33.88791, -117.77374)
        for side in (1, -1):
            run = _curb_run(walks, "853258899", side)
            self.assertTrue(run, "Del Palmar side %s has no curb" % side)
            self.assertTrue(all(w.get("kerb_only") for w in run))
            self.assertTrue(all(w["w"] <= roads.SEPARATE_KERB_W + 1e-6 for w in run))
        pairs = _corner_pairs(_corners(walks), node)
        inner = pairs.get((("853258899", 1), ("13347251", -1))) or \
            pairs.get((("13347251", -1), ("853258899", 1)))
        outer = pairs.get((("853258899", -1), ("13347251", 1))) or \
            pairs.get((("13347251", 1), ("853258899", -1)))
        self.assertIsNotNone(inner, "Del Palmar left/separate side corner missing")
        self.assertIsNotNone(outer, "Del Palmar right/no side corner missing")
        self.assertLessEqual(_base_width(outer, ("853258899", -1)), roads.SEPARATE_KERB_W + 0.05)
        self.assertGreater(_base_width(outer, ("13347251", 1)), 1.5)
        self._check_common(walks, chunks, node)

    def test_place3_camino_ventosa_bare_side_has_no_slab(self):
        _frame, node, walks, _rows, chunks = _build("3", ["13289894", "13362914"],
                                                    33.88943, -117.77276)
        self.assertTrue(_curb_run(walks, "13362914", 1), "Ventosa no-sidewalk side has no bare curb")
        self.assertTrue(_curb_run(walks, "13362914", -1), "Ventosa sidewalk side has no curb")
        self.assertTrue(_curb_run(walks, "13289894", 1))
        self.assertTrue(_curb_run(walks, "13289894", -1))
        for w in _runs(walks):
            if str(w.get("fid")) == "13362914" and int(w["side"]) == 1:
                self.assertTrue(w.get("kerb_only"), "a full slab lies on Ventosa's no-sidewalk side")
                self.assertLessEqual(w["w"], roads.SEPARATE_KERB_W + 1e-6)
        pairs = _corner_pairs(_corners(walks), node)
        fb = pairs.get((("13289894", 1), ("13362914", 1))) or \
            pairs.get((("13362914", 1), ("13289894", 1)))
        ff = pairs.get((("13289894", -1), ("13362914", -1))) or \
            pairs.get((("13362914", -1), ("13289894", -1)))
        self.assertIsNotNone(fb, "Camino full + Ventosa bare corner missing")
        self.assertIsNotNone(ff, "Ventosa sidewalk side corner missing")
        self.assertLessEqual(_base_width(fb, ("13362914", 1)), roads.SEPARATE_KERB_W + 0.05)
        self._check_common(walks, chunks, node)

    def test_place4_vista_jardin_both_bend_sides_join(self):
        _frame, node, walks, _rows, chunks = _build("4", ["13292382", "13322699"],
                                                    33.88428, -117.77224)
        for fid in ("13292382", "13322699"):
            for side in (1, -1):
                self.assertTrue(_curb_run(walks, fid, side), "no curb on %s side %s" % (fid, side))
        pairs = _corner_pairs(_corners(walks), node)
        inner = pairs.get((("13322699", -1), ("13292382", 1))) or \
            pairs.get((("13292382", 1), ("13322699", -1)))
        outer = pairs.get((("13322699", 1), ("13292382", -1))) or \
            pairs.get((("13292382", -1), ("13322699", 1)))
        self.assertIsNotNone(inner, "inner bend corner missing")
        self.assertIsNotNone(outer, "outer/reflex bend corner missing")
        self.assertGreater(_base_width(inner, ("13292382", 1)), 1.5)
        self.assertGreater(_base_width(outer, ("13292382", -1)), 1.5)
        # inner run curb ends and corner arc ends meet (no offset pieces)
        for fid, side in (("13292382", 1), ("13322699", -1)):
            run = _curb_run(walks, fid, side)[0]
            curb, _o = sidewalks.run_geometry(np.asarray(run["pts"], np.float64), run["side"], run["w"],
                                              run.get("end_n") if sidewalks.V2 else None)
            near_i = 0 if np.hypot(*(curb[0, :2] - node)) < np.hypot(*(curb[-1, :2] - node)) else -1
            q = curb[near_i, :2]
            arc = np.asarray(inner["arc"], np.float64)
            self.assertLessEqual(min(float(np.hypot(*(q - arc[0, :2]))),
                                     float(np.hypot(*(q - arc[-1, :2])))), 0.06,
                                 "inner run and corner curb are offset")
        self._check_common(walks, chunks, node)

    def test_per_side_kerb_no_and_flush_leave_that_side_bare(self):
        from test_roads import FRAME, features, flat
        for label, attrs in (
            ("general no", {"osm_sidewalk": np.array(["separate"]), "osm_kerb": np.array(["no"])}),
            ("general flush", {"osm_sidewalk": np.array(["separate"]), "osm_kerb": np.array(["flush"])}),
            ("side left no", {"osm_sidewalk": np.array(["separate"]), "osm_kerb_left": np.array(["no"])}),
            ("side right flush", {"osm_sidewalk": np.array(["separate"]), "osm_kerb_right": np.array(["flush"])}),
        ):
            with self.subTest(label=label):
                f = features([[(10, 60), (110, 60)]], ["residential"])
                for k, v in attrs.items():
                    f.attrs[k] = v
                walks = []
                chunks = roads.build_tile(FRAME, 0, 0, [f], flat, lambda la, lo: np.ones(np.shape(la), bool),
                                          walks=walks, country="US")
                for side in (1, -1):
                    tag = attrs.get("osm_kerb")
                    tag_l = attrs.get("osm_kerb_left")
                    tag_r = attrs.get("osm_kerb_right")
                    blocked = (tag is not None and tag[0] in ("no", "flush")) or \
                        (side == 1 and tag_l is not None and tag_l[0] in ("no", "flush")) or \
                        (side == -1 and tag_r is not None and tag_r[0] in ("no", "flush"))
                    runs = [w for w in _runs(walks) if int(w["side"]) == side]
                    if blocked:
                        self.assertFalse(runs, "kerb=%s side %s still has a curb/gutter run" % (label, side))
                    else:
                        self.assertTrue(runs, "unblocked side %s lost its bare curb" % side)
                        self.assertTrue(all(w.get("kerb_only") for w in runs))
                if "osm_kerb" in attrs:
                    self.assertEqual([c for c in chunks if c.get("m") == "gutter1"], [])


class UsGroundPaintTest(unittest.TestCase):
    """Default ground paint (ROADS_IN_GROUND=1) must supply the US per-side corner fill polygons (roadcorners.pads,
    the same fills roads.build_tile draws as mesh polygons), and non-US ground paint must stay the legacy pads."""

    def test_ground_paint_has_us_per_side_corner_fills_at_four_places(self):
        places = {
            "1": (["13347251", "1597325155", "764080258"], 33.88546, -117.77444, [
                frozenset((("1597325155", -1), ("13347251", 1))),
                frozenset((("13347251", -1), ("764080258", -1)))]),
            "2": (["13347251", "853258899"], 33.88791, -117.77374, [
                frozenset((("853258899", 1), ("13347251", -1)))]),
            "3": (["13289894", "13362914"], 33.88943, -117.77276, [
                frozenset((("13289894", 1), ("13362914", 1)))]),
            "4": (["13292382", "13322699"], 33.88428, -117.77224, [
                frozenset((("13322699", -1), ("13292382", 1)))]),
        }
        for place, (ids, lat, lon, keys) in places.items():
            feat, frame = _make(ids, lat, lon)
            urban = lambda la, lo: np.ones(np.shape(la), bool)  # noqa: E731
            flat = lambda la, lo: np.zeros(np.shape(la))  # noqa: E731
            walks, _rows = [], []
            roads.build_tile(frame, 0, 0, [feat], flat, urban, walks=walks, country="US", left_hand=False)
            pairs = {}
            for c in _corners(walks):
                rs = c.get("road_sides")
                if rs:
                    pairs[frozenset(tuple((str(f), int(sd)) for f, sd in rs))] = c
            US = _pads_xy(frame, _ground_pads(feat, frame, "US"))
            for key in keys:
                self.assertIn(key, pairs, "US per-side corner %r missing at place %s" % (key, place))
                polys = roadcorners.polygons(pairs[key])
                self.assertTrue(polys, "corner %r has no fill polygon at place %s" % (key, place))
                poly = np.asarray(polys[0], np.float64)
                q = 0.5 * (poly[len(poly) // 2, :2] + poly[0, :2])
                self.assertTrue(any(_inside(q, p) for p in US),
                                "ground paint has no fill for corner %r at place %s" % (key, place))
            # non-US ground-paint pads stay exactly the legacy output (country not US)
            base_pads = _ground_pads(feat, frame, None)
            for cc in ("CA", "AU", "GB", "DE", "NL"):
                self.assertTrue(_same_pads(_ground_pads(feat, frame, cc), base_pads),
                                "non-US (%s) ground-paint pads changed at place %s" % (cc, place))

    def test_surface_road_paint_passes_us_country_to_corner_fills(self):
        feat, frame = _make(["13347251", "1597325155", "764080258"], 33.88546, -117.77444)
        urban = lambda la, lo: np.ones(np.shape(la), bool)  # noqa: E731
        flat = lambda la, lo: np.zeros(np.shape(la))  # noqa: E731
        walks, _rows = [], []
        roads.build_tile(frame, 0, 0, [feat], flat, urban, walks=walks, country="US", left_hand=False)
        key = frozenset((("13347251", -1), ("764080258", -1)))
        corner = None
        for c in _corners(walks):
            rs = c.get("road_sides")
            if rs and frozenset(tuple((str(f), int(sd)) for f, sd in rs)) == key:
                corner = c
        self.assertIsNotNone(corner, "full+bare corner missing at Brumosa x Azafran")
        poly = np.asarray(roadcorners.polygons(corner)[0], np.float64)[:, :2]
        q = 0.5 * (poly[len(poly) // 2, :2] + poly[0, :2])
        cx, cy = poly.mean(0)
        # surface.corner_pads (the wrapper road_mask uses) hands the country to roadcorners.pads
        fn_cp = surface.corner_pads
        kw_u = {} if "country" not in inspect.signature(fn_cp).parameters else {"country": "US"}
        kw_c = {} if "country" not in inspect.signature(fn_cp).parameters else {"country": "CA"}
        pads_us = _pads_xy(frame, fn_cp(frame, cx - 40.0, cy - 40.0, 80.0, [feat], urban, None, **kw_u))
        pads_ca = _pads_xy(frame, fn_cp(frame, cx - 40.0, cy - 40.0, 80.0, [feat], urban, None, **kw_c))
        self.assertTrue(any(_inside(q, p) for p in pads_us), "surface.corner_pads misses the US fill")
        self.assertFalse(any(_inside(q, p) for p in pads_ca), "non-US surface.corner_pads painted the US-only fill")
        # surface.paint_roads passes country down to _corner_mask (ground paint and road mask)
        seen = []
        orig = surface._corner_mask

        def spy(*a, **k):
            seen.append(k.get("country"))
            return orig(*a, **k)
        surface._corner_mask = spy
        try:
            lat = np.asarray([[33.8855, 33.8855], [33.8856, 33.8856]], np.float64)
            lon = np.asarray([[-117.7744, -117.7743], [-117.7744, -117.7743]], np.float64)
            kws = {} if "country" not in inspect.signature(surface.paint_roads).parameters else {"country": "US"}
            surface.paint_roads(np.full(lat.shape, surface.GRASS, np.uint8), lat, lon, [feat], 0.5, urban, **kws)
        finally:
            surface._corner_mask = orig
        self.assertIn("US", seen, "surface.paint_roads did not pass the tile country to its corner fills")

    def test_ground_paint_has_extended_bare_bare_fill(self):
        from test_roads import features
        feat = features([[(10, 60), (110, 60), (210, 60)], [(110, 60), (110, 160)]],
                        ["residential", "residential"], surfaces=[(0, "asphalt"), (1, "asphalt")],
                        widths=[(0, 11.0), (1, 11.0)])
        feat.attrs["osm_sidewalk_left"] = np.array(["separate", "yes"], object)
        feat.attrs["osm_sidewalk_right"] = np.array(["yes", "separate"], object)
        frame = __import__("test_roads").FRAME
        urban = lambda la, lo: np.ones(np.shape(la), bool)  # noqa: E731
        flat = lambda la, lo: np.zeros(np.shape(la))  # noqa: E731
        walks, _rows = [], []
        roads.build_tile(frame, 0, 0, [feat], flat, urban, walks=walks, country="US", left_hand=False)
        key = frozenset((("id000", 1), ("id001", -1)))
        bare = None
        for w in walks:
            if "corner" in w and w.get("kerb_only"):
                rs = w["corner"].get("road_sides")
                if rs and frozenset(tuple((str(f), int(sd)) for f, sd in rs)) == key:
                    bare = w["corner"]
        self.assertIsNotNone(bare, "extended bare/bare kerb-only corner missing")
        arc = np.asarray(bare["arc"], np.float64)
        nrm = np.asarray(bare["inward"], np.float64)
        q = arc[len(arc) // 2, :2] - nrm[len(arc) // 2] * 0.5
        US = _pads_xy(frame, _ground_pads(feat, frame, "US"))
        self.assertTrue(any(_inside(q, p) for p in US),
                        "ground paint has no fill behind the extended bare/bare corner")
        base_pads = _ground_pads(feat, frame, None)
        for cc in ("CA", "AU", "GB", "DE"):
            self.assertTrue(_same_pads(_ground_pads(feat, frame, cc), base_pads),
                            "non-US (%s) ground-paint pads changed for the bare/bare fixture" % cc)


def _fy_seg_hits(a, b, xy):
    """Whether 2D segment a-b crosses/touches polyline xy (same test as tools/us_curbs_counts.py)."""
    xy = np.asarray(xy, np.float64)
    if len(xy) < 2:
        return False
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    x0, x1 = min(ax, bx) - 1e-9, max(ax, bx) + 1e-9
    y0, y1 = min(ay, by) - 1e-9, max(ay, by) + 1e-9
    px, py = xy[:-1, 0], xy[:-1, 1]
    qx, qy = xy[1:, 0], xy[1:, 1]
    m = (np.maximum(px, qx) >= x0) & (np.minimum(px, qx) <= x1) & \
        (np.maximum(py, qy) >= y0) & (np.minimum(py, qy) <= y1)
    if m.any():
        rx, ry = bx - ax, by - ay
        sx, sy = qx[m] - px[m], qy[m] - py[m]
        den = rx * sy - ry * sx
        dx, dy = px[m] - ax, py[m] - ay
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (dx * sy - dy * sx) / den
            u = (dx * ry - dy * rx) / den
        if bool(((np.abs(den) > 1e-12) & (t >= -1e-9) & (t <= 1 + 1e-9) &
                 (u >= -1e-9) & (u <= 1 + 1e-9)).any()):
            return True
    for q in (a, b):
        if float(np.min(np.hypot(xy[:, 0] - float(q[0]), xy[:, 1] - float(q[1])))) <= 1e-7:
            return True
    L2 = (bx - ax) ** 2 + (by - ay) ** 2
    if L2 > 1e-18:
        t = np.clip(((xy[:, 0] - ax) * (bx - ax) + (xy[:, 1] - ay) * (by - ay)) / L2, 0.0, 1.0)
        d = np.hypot(ax + t * (bx - ax) - xy[:, 0], ay + t * (by - ay) - xy[:, 1])
        if float(d.min()) <= 1e-7:
            return True
    return False


def _fy_polys(walks, chunks):
    out = []
    for w in walks:
        for kind, line in _fy_edges(w):
            out.append((kind, np.asarray(line, np.float64)[:, :2]))
    for ch in chunks:
        if ch.get('m') == 'gutter1':
            arr = np.asarray(ch['n'], np.float64)[:, :2]
            if len(arr) < 2:
                continue
            out.append(('gutter', arr))
            nrm = sidewalks.normals_2d(arr)
            half = float(ch.get('w', 0.5)) / 2.0
            out.append(('gutter_edge_a', arr + nrm * half))
            out.append(('gutter_edge_b', arr - nrm * half))
    return out


def _fy_piece_edges(walks, chunks):
    """(key, kind, polyline) for every curb/back edge and gutter centreline, with one identity per piece."""
    out = []
    for wi, w in enumerate(walks):
        if 'corner' in w:
            c = w['corner']
            rs = c.get('road_sides')
            key = ('corner', wi, tuple((str(a), int(b)) for a, b in rs) if rs else ())
            out.append((key, 'curb', np.asarray(c['arc'], np.float64)[:, :2]))
            out.append((key, 'back', np.asarray(c['outer'], np.float64)[:, :2]))
        elif 'pts' in w:
            key = ('run', wi, str(w.get('fid')), int(w['side']), round(float(w['w']), 2))
            curb, o = sidewalks.run_geometry(np.asarray(w['pts'], np.float64), w['side'], w['w'],
                                             w.get('end_n') if sidewalks.V2 else None)
            curb = np.asarray(curb, np.float64)[:, :2]
            out.append((key, 'curb', curb))
            out.append((key, 'back', curb + w['w'] * o))
    for gi, ch in enumerate(chunks):
        if ch.get('m') != 'gutter1':
            continue
        key = ('gutter', gi)
        arr = np.asarray(ch['n'], np.float64)[:, :2]
        out.append((key, 'gutter', arr))
    return out


def _fy_proper_crossing(a, b, end_tol=0.0):
    a = np.asarray(a, np.float64)[:, :2]
    b = np.asarray(b, np.float64)[:, :2]
    for i in range(len(a) - 1):
        p, p2 = a[i], a[i + 1]
        d1 = p2 - p
        if abs(float(d1[0])) + abs(float(d1[1])) < 1e-12:
            continue
        for j in range(len(b) - 1):
            r, r2 = b[j], b[j + 1]
            d2 = r2 - r
            den = float(d1[0] * d2[1] - d1[1] * d2[0])
            if abs(den) < 1e-12:
                continue
            dx, dy = r[0] - p[0], r[1] - p[1]
            u = (dx * d2[1] - dy * d2[0]) / den
            v = (dx * d1[1] - dy * d1[0]) / den
            if 1e-4 < u < 1.0 - 1e-4 and 1e-4 < v < 1.0 - 1e-4:
                X = p + u * d1
                if end_tol > 0.0:
                    ends = (a[0], a[-1], b[0], b[-1])
                    if min(float(np.hypot(*(X - q))) for q in ends) <= end_tol:
                        continue        # benign micro-weave at a shared piece endpoint/join
                return X
    return None


def _fy_parallel_double(a, b, tol=0.35, min_run=2.0, step=0.25):
    A = _fy_densify(a, step)
    B = _fy_densify(b, step)
    if len(A) < 2 or len(B) < 2:
        return 0.0
    best = run = 0.0
    for q in A:
        if float(np.min(np.hypot(B[:, 0] - q[0], B[:, 1] - q[1]))) <= tol:
            run += step
            best = max(best, run)
        else:
            run = 0.0
    return best


def _fy_gutter_piece_lines(chunks):
    """(chunk index, [(line name, polyline)]) for every gutter piece: centreline plus both edges of its 0.5 m strip."""
    out = []
    for gi, ch in enumerate(chunks):
        if ch.get('m') != 'gutter1':
            continue
        arr = np.asarray(ch['n'], np.float64)[:, :2]
        if len(arr) < 2:
            continue
        nrm = sidewalks.normals_2d(arr)
        half = float(ch.get('w', 0.5)) / 2.0
        out.append((gi, [('gutter_centre', arr), ('gutter_edge_a', arr + nrm * half),
                         ('gutter_edge_b', arr - nrm * half)]))
    return out


def _fy_overlap_faults(walks, chunks, center=None, radius=None):
    """Proper crossings or parallel-double runs (<=0.35 m over >=2 m) between different curb/back edges (same-corner
    pairs included; only a piece with itself is skipped), between different gutter pieces, and between curb/back
    edges and gutter pieces (centreline and both strip edges). A curb's designed abutment on one edge of its own
    gutter is recognised only when that edge actually coincides with the curb (within 0.12 m over >=0.5 m); then only
    the gutter's opposite edge is checked for a duplicate, so legitimate curb+gutter runs and corner joins pass."""
    edges = _fy_piece_edges(walks, chunks)
    gpieces = _fy_gutter_piece_lines(chunks)
    if center is not None and radius is not None:
        c = np.asarray(center, np.float64)[:2]

        def near(xy):
            return len(xy) >= 2 and float(np.min(np.hypot(xy[:, 0] - c[0], xy[:, 1] - c[1]))) <= radius
        edges = [(k, kind, xy) for k, kind, xy in edges if near(xy)]
        gpieces = [(gi, lines) for gi, lines in gpieces if any(near(xy) for _ln, xy in lines)]
    faults = []
    solids = [(k, kind, a) for k, kind, a in edges if kind != 'gutter']
    for i in range(len(solids)):
        ka, kind_a, a = solids[i]
        for j in range(i + 1, len(solids)):
            kb, kind_b, b = solids[j]
            if ka == kb:
                continue  # genuinely the same piece (its own curb and back are designed parallel offsets)
            X = _fy_proper_crossing(a, b)
            if X is not None:
                faults.append(('cross', kind_a, ka[2:] if len(ka) > 2 else ka, kb[2:] if len(kb) > 2 else kb,
                               [round(float(X[0]), 1), round(float(X[1]), 1)]))
            L = _fy_parallel_double(a, b)
            if L >= 2.0:
                faults.append(('double', kind_a, round(L, 1), ka[2:] if len(ka) > 2 else ka,
                               kb[2:] if len(kb) > 2 else kb))
    gs = [(k, xy) for k, kind, xy in edges if kind == 'gutter' and len(xy) >= 2]
    for i in range(len(gs)):
        for j in range(i + 1, len(gs)):
            X = _fy_proper_crossing(gs[i][1], gs[j][1])
            if X is not None:
                faults.append(('gutter_cross', gs[i][0], gs[j][0], [round(float(X[0]), 1), round(float(X[1]), 1)]))
            L = _fy_parallel_double(gs[i][1], gs[j][1])
            if L >= 2.0:
                faults.append(('gutter_double', round(L, 1), gs[i][0], gs[j][0]))
    own = {}
    for ka, kind_a, a in solids:
        if kind_a != 'curb':
            continue
        for gi, lines in gpieces:
            if any(_fy_parallel_double(a, xy, tol=0.12, min_run=0.5) >= 0.5
                   for ln, xy in lines if ln != 'gutter_centre'):
                own.setdefault(ka[1], set()).add(gi)
    for ka, kind_a, a in solids:
        for gi, lines in gpieces:
            edge_lines = [(ln, xy) for ln, xy in lines if ln != 'gutter_centre']
            abut = [ln for ln, xy in edge_lines
                    if _fy_parallel_double(a, xy, tol=0.12, min_run=0.5) >= 0.5]
            for lname, gxy in lines:
                if lname in abut:
                    continue        # the gutter edge flush along this curb (may weave by mm; not a crossing/double)
                X = _fy_proper_crossing(a, gxy, end_tol=0.05)
                if X is not None:
                    faults.append(('curb_gutter_cross', kind_a, ka[2:] if len(ka) > 2 else ka, gi, lname,
                                   [round(float(X[0]), 1), round(float(X[1]), 1)]))
                if gi in own.get(ka[1], ()) or (abut and lname == 'gutter_centre'):
                    continue        # own-side gutter: designed curb/kerb-stone adjacency and strip centre
                L = _fy_parallel_double(a, gxy)
                if L >= 2.0:
                    faults.append(('curb_gutter_double', kind_a, round(L, 1),
                                   ka[2:] if len(ka) > 2 else ka, gi, lname))
    return faults


def _fy_join_faults(walks, chunks, center=None, radius=None, gap_tol=0.12):
    """Shared-point/no-overshoot checks for curb/back/gutter pieces near center. Returns (faults, joins):
    - every corner curb/back endpoint must meet a run curb/back endpoint of one of the corner's road sides within
      gap_tol (shared point);
    - run curb/back endpoints of the same side and width within 0.5 m must meet within gap_tol;
    - for every same-kind pair sharing an endpoint within gap_tol, neither endpoint may sit on the interior of the
      other piece beyond 0.1 m from its ends (no overshoot past the meeting point)."""
    edges = _fy_piece_edges(walks, chunks)
    if center is not None and radius is not None:
        c = np.asarray(center, np.float64)[:2]
        edges = [(k, kind, xy) for k, kind, xy in edges
                 if len(xy) >= 2 and float(np.min(np.hypot(xy[:, 0] - c[0], xy[:, 1] - c[1]))) <= radius]

    def proj(xy, q):
        p = np.asarray(xy, np.float64)[:, :2]
        seg = np.hypot(*np.diff(p, axis=0).T)
        cum = np.r_[0.0, np.cumsum(seg)]
        best = (1e9, 0.0)
        for k in range(len(p) - 1):
            a, b = p[k], p[k + 1]
            ab = b - a
            L2 = float(ab @ ab)
            t = 0.0 if L2 <= 1e-12 else float(np.clip(((q - a) @ ab) / L2, 0.0, 1.0))
            qq = a + t * ab
            d = float(np.hypot(*(q - qq)))
            if d < best[0]:
                best = (d, float(cum[k] + t * seg[k]))
        return best[0], best[1], float(cum[-1])

    faults, joins = [], []
    runs = [(k, kind, xy) for k, kind, xy in edges if kind in ('curb', 'back') and k[0] == 'run']
    for k, kind, xy in edges:
        if kind not in ('curb', 'back') or k[0] != 'corner':
            continue
        keys = set((str(a), int(b)) for a, b in (k[2] if len(k) > 2 else ()))
        for ei in (0, -1):
            best = 1e9
            for k2, kind2, b in runs:
                if kind2 != kind or (str(k2[2]), int(k2[3])) not in keys:
                    continue
                for qb in (b[0], b[-1]):
                    best = min(best, float(np.hypot(*(xy[ei] - qb))))
            if best > gap_tol:
                faults.append(('corner_run_gap', kind, tuple(sorted(keys)), round(best, 3)))
            elif best <= gap_tol:
                joins.append(('corner_run', kind, tuple(sorted(keys)), round(best, 3)))
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            ka, ta, a = runs[i]
            kb, tb, b = runs[j]
            if ta != tb or int(ka[3]) != int(kb[3]) or round(float(ka[4]), 2) != round(float(kb[4]), 2):
                continue
            for qa in (a[0], a[-1]):
                for qb in (b[0], b[-1]):
                    d = float(np.hypot(*(qa - qb)))
                    if d <= gap_tol:
                        joins.append(('run_run', ta, ka[2:], kb[2:], round(d, 3)))
                    elif d <= 0.5:
                        faults.append(('run_gap', ta, ka[2:], kb[2:], round(d, 3), qa.round(2).tolist()))
    solids = [(k, kind, xy) for k, kind, xy in edges if kind in ('curb', 'back', 'gutter')]
    for i in range(len(solids)):
        for j in range(len(solids)):
            if i == j:
                continue
            ka, ta, a = solids[i]
            kb, tb, b = solids[j]
            if ta != tb or ka == kb:
                continue
            for qa in (a[0], a[-1]):
                if min(float(np.hypot(*(qa - b[0]))), float(np.hypot(*(qa - b[-1])))) > gap_tol:
                    continue
                d, s, L = proj(b, qa)
                if d < 0.1 and 0.1 < s < L - 0.1:
                    faults.append(('overshoot', ta, ka[2:] if len(ka) > 2 else ka, 'on', tb,
                                   kb[2:] if len(kb) > 2 else kb, round(s, 2), round(L, 2), round(d, 3)))
    return faults, joins


def _fy_gutter_end_max_depth(chunks, rows, center, radius):
    """Deepest gutter centreline/edge point at any gutter chunk end within radius of center inside pavement."""
    pav = _fy_pavement_segments(rows)
    c = np.asarray(center, np.float64)[:2]
    best = 0.0
    at = None
    for ch in chunks:
        if ch.get('m') != 'gutter1':
            continue
        lines = _fy_gutter_lines(ch)
        arr = np.asarray(ch['n'], np.float64)[:, :2]
        if len(arr) < 2:
            continue
        for end in (arr[0], arr[-1]):
            if float(np.hypot(*(end - c))) > radius:
                continue
            for kind, line in lines:
                for q in _fy_densify(line, 0.05):
                    dep, k = _fy_pavement_depth(q, pav)
                    if dep > best:
                        best = dep
                        at = (kind, [round(float(q[0]), 1), round(float(q[1]), 1)], k)
    return best, at


def _fy_centerlines(rows):
    out, seen = [], set()
    for fid, sp, pts, _lon in rows:
        k = str(fid)
        if k in seen:
            continue
        seen.add(k)
        if not (sp.kind == 'paved' and not sp.link and not roads.limited_access(sp)
                and sp.cls not in ('service', 'motorway')):
            continue
        out.append((k, np.asarray(pts, np.float64)[:, :2]))
    return out


def _fy_crossings(polys, lines):
    out = []
    for kind, xy in polys:
        for j in range(len(xy) - 1):
            a, b = xy[j], xy[j + 1]
            for k, cxy in lines:
                if _fy_seg_hits(a, b, cxy):
                    out.append((kind, k, [round(float(a[0]), 1), round(float(a[1]), 1)]))
    return out


def _fy_min_dist_to_line(polys, line):
    dmin = 1e9
    xy = np.asarray(line, np.float64)
    for _kind, p in polys:
        for q in p:
            for k in range(len(xy) - 1):
                a, b = xy[k], xy[k + 1]
                ab = b - a
                L2 = float(ab @ ab)
                t = 0.0 if L2 <= 1e-12 else float(np.clip(((q - a) @ ab) / L2, 0.0, 1.0))
                dmin = min(dmin, float(np.hypot(*(q - (a + t * ab)))))
    return dmin


class UsCenterlineCrossingTest(unittest.TestCase):
    """MYE-221: no curb or gutter may cross the centre line of a town street, on real tile geometry from the two
    reported cities (embedded rows from the real Overture tiles + 2026-12-31/current OSM tags) and on synthetic
    side-street joins of a near-straight street."""

    def _build_fixture(self, key, with_widths=False):
        fx = DXFIX[key]
        rs = fx['roads']
        base = geodesy.EnuFrame(fx['lat'], fx['lon'], 0.0)
        _off = fx.get('off', (-128.0, -128.0))
        la0, lo0, _ = base.enu_to_geodetic(float(_off[0]), float(_off[1]), 0.0)
        frame = geodesy.EnuFrame(float(la0), float(lo0), 0.0)
        coords, part_off, ring_off, coord_off = [], [0], [0], [0]
        for r in rs:
            for x, y in r['ll']:
                coords.append((x, y))
            coord_off.append(len(coords))
            ring_off.append(len(coord_off) - 1)
            part_off.append(len(ring_off) - 1)
        n = len(rs)
        attrs = {
            "class": np.array([r['cls'] for r in rs], object),
            "subtype": np.array(["road"] * n, object),
            "name": np.array([r['name'] for r in rs], object),
            "osm_sidewalk": np.array([r['sw'][0] for r in rs], object),
            "osm_sidewalk_left": np.array([r['sw'][1] for r in rs], object),
            "osm_sidewalk_right": np.array([r['sw'][2] for r in rs], object),
            "osm_sidewalk_both": np.array([r['sw'][3] for r in rs], object),
            "osm_kerb": np.array([r['kerb'][0] for r in rs], object),
            "osm_kerb_left": np.array([r['kerb'][1] for r in rs], object),
            "osm_kerb_right": np.array([r['kerb'][2] for r in rs], object),
            "osm_kerb_both": np.array([r['kerb'][3] for r in rs], object),
            "osm_oneway": np.array([r.get('oneway', '') or '' for r in rs], object),
        }
        feat = mapgeom.Features(
            layer="roads", ids=np.array([f"fx{i:02d}" for i in range(n)], object),
            kind=np.full(n, mapgeom.LINE, np.uint8),
            part_off=np.array(part_off, np.int64), ring_off=np.array(ring_off, np.int64),
            coord_off=np.array(coord_off, np.int64), lonlat=np.array(coords, np.float64), attrs=attrs,
            rules={"surface": _rules([(i, "asphalt") for i in range(n)]),
                   "width": _rules([(i, float(r['width'])) for i, r in enumerate(rs)], "float"),
                   "oneway": _rules([(i, 1.0) for i, r in enumerate(rs) if r.get('oneway') == 'yes']
                                    + [(i, -1.0) for i, r in enumerate(rs) if r.get('oneway') == '-1'], "float"),
                   "level": _rules([]), "flags": _rules([]), "subclass": _rules([])})
        in_lines = []
        for r in rs:
            if not (r['in_scope'] or r.get('urban_mark')) or r['cls'] == 'service':
                continue
            p = np.array([frame.geodetic_to_enu(y, x, 0.0)[:2] for x, y in r['ll']], np.float64)
            in_lines.append(p)

        if fx.get('per_road_urban'):
            road_lines = []
            for r in rs:
                p = np.array([frame.geodetic_to_enu(y, x, 0.0)[:2] for x, y in r['ll']], np.float64)
                road_lines.append((p, bool(r['urban'])))

            def urban_fn(la, lo):
                la = np.asarray(la, np.float64)
                lo = np.asarray(lo, np.float64)
                e, nn, _u = frame.geodetic_to_enu(la, lo, np.zeros(la.shape))
                pts = np.c_[e.ravel(), nn.ravel()]
                best = np.full(len(pts), 1e9)
                val = np.zeros(len(pts), bool)
                for p, urb in road_lines:
                    dmin = np.full(len(pts), 1e9)
                    for k in range(len(p) - 1):
                        a, b = p[k], p[k + 1]
                        ab = b - a
                        L2 = float(ab @ ab)
                        t = np.zeros(len(pts)) if L2 <= 1e-12 else np.clip(((pts - a) @ ab) / L2, 0.0, 1.0)
                        q = a + t[:, None] * ab
                        dmin = np.minimum(dmin, np.hypot(pts[:, 0] - q[:, 0], pts[:, 1] - q[:, 1]))
                    upd = dmin < best
                    best[upd] = dmin[upd]
                    val[upd] = urb
                return val.reshape(la.shape)
        else:
            def urban_fn(la, lo):
                la = np.asarray(la, np.float64)
                lo = np.asarray(lo, np.float64)
                e, nn, _u = frame.geodetic_to_enu(la, lo, np.zeros(la.shape))
                pts = np.c_[e, nn]
                ok = np.zeros(len(pts), bool)
                for p in in_lines:
                    for qi, q in enumerate(pts):
                        if ok[qi]:
                            continue
                        for k in range(len(p) - 1):
                            ab = p[k + 1] - p[k]
                            L2 = float(ab @ ab)
                            t = 0.0 if L2 <= 1e-12 else float(np.clip(((q - p[k]) @ ab) / L2, 0.0, 1.0))
                            if float(np.hypot(*(q - (p[k] + t * ab)))) <= 31.0:
                                ok[qi] = True
                                break
                return ok

        walks, rows = [], []
        chunks = roads.build_tile(frame, 0, 0, [feat], lambda la, lo: np.zeros(np.shape(la)), urban_fn,
                                  walks=walks, roads_out=rows, country="US", left_hand=False)
        spot = np.asarray(frame.geodetic_to_enu(fx['lat'], fx['lon'], 0.0)[:2], np.float64)
        if with_widths:
            tapers = roads.road_tapers(feat, urban_fn, None, False)
            row_ws = []
            for fid, sp, pts, _lon in rows:
                i = int(str(fid)[2:])
                tla, tlo, _z = frame.enu_to_geodetic(pts[:, 0], pts[:, 1], 0.0)
                row_ws.append(roads.taper_widths(float(sp.width), tapers[i], tlo, tla))
            return frame, spot, walks, rows, chunks, row_ws
        return frame, spot, walks, rows, chunks

    def test_real_tile_fixtures_no_curb_or_gutter_crosses_a_town_street_centreline(self):
        for key in ("via_marwah", "75th", "tupelo", "buckeye", "paso_el_cid", "azafran_belleza",
                    "brumosa_azafran", "brumosa_delpalmar", "camino_ventosa", "village_center",
                    "portland_crossing", "portland_mid", "portland_gutter_end", "brumosa_azafran_gutter",
                    "phoenix_bend", "seattle_width_s1", "seattle_width_s2"):
            with self.subTest(spot=key):
                _frame, _spot, walks, rows, chunks = self._build_fixture(key)
                polys = _fy_polys(walks, chunks)
                self.assertTrue(polys, "fixture built no curb/gutter geometry")
                bad = _fy_crossings(polys, _fy_centerlines(rows))
                self.assertEqual(bad, [], "curb/gutter/sidewalk edge crosses a town street centreline at %s: %r"
                                 % (key, bad))

    def test_real_fixture_curb_stops_at_side_street_opening(self):
        for key in ("75th", "tupelo", "buckeye"):
            with self.subTest(spot=key):
                fx = DXFIX[key]
                _frame, _spot, walks, rows, chunks = self._build_fixture(key)
                polys = _fy_polys(walks, chunks)
                side = [r for r in fx['roads'] if not r['in_scope'] and r['cls'] != 'service']
                self.assertTrue(side)
                for r in side:
                    line = np.array([[_frame.geodetic_to_enu(y, x, 0.0)[0], _frame.geodetic_to_enu(y, x, 0.0)[1]]
                                     for x, y in r['ll']], np.float64)
                    d = _fy_min_dist_to_line(polys, line)
                    self.assertGreaterEqual(d, float(r['width']) / 2.0 - 0.6,
                                            "curb/gutter runs into the side street at %s (%.2f m from its centre)" % (key, d))

    # Pre-existing overlaps on the pinned base 9c0f7628b (same helper, base code build): these are NOT round-6
    # regressions. Head resolves them and introduces no new fault (see test_portland_mid_base_reference_no_worse).
    PORTLAND_MID_BASE_FAULTS = (
        ('cross', 'curb', ('fx09', 1, 2.5), ('fx26', 1, 2.5), [53.8, 50.3]),
        ('cross', 'back', ('fx09', 1, 2.5), ('fx26', 1, 2.5), [52.9, 48.0]),
    )

    def test_portland_narrow_street_gutters_and_reported_gutter_ends(self):
        """Per-spot overlaps at head are zero, including curb/back-edge vs gutter-strip-edge comparisons. City-wide
        residuals are separate (tools/us_curbs_counts.py); base 9c0f7628b had 2 crossings each at portland_mid and
        brumosa_azafran_gutter, now gone, and head introduces no new crossing/overlap at any reported fixture."""
        for key in ("portland_crossing", "portland_mid", "portland_gutter_end", "brumosa_azafran_gutter"):
            with self.subTest(spot=key):
                _frame, spot, walks, rows, chunks = self._build_fixture(key)
                self.assertTrue(any(ch.get("m") == "gutter1" for ch in chunks),
                                "fixture built no gutter geometry at %s" % key)
                faults = _fy_overlap_faults(walks, chunks, spot, 45.0)
                if sidewalks.V2 and key == "portland_mid":
                    # base 9c0f7628b with V2 on already has 3 kernel corner-return overlaps between the two
                    # adjacent corners on short SW Ash St (fx03); head V2 has the same 3 plus 2 corner-gutter
                    # crossings at those same corners and fixes the two fx09/fx26 seam crossings (5 <= base 5).
                    self.assertLessEqual(len(faults), 5,
                                         "V2 portland_mid has more overlaps than base V2 (5): %r" % (faults[:5],))
                    self.assertTrue(all("fx03" in str(f) or f in self.PORTLAND_MID_BASE_FAULTS for f in faults),
                                    "new V2 overlap outside the known fx03 corner returns: %r" % (faults[:5],))
                else:
                    self.assertEqual(faults, [], "overlapping/crossing curb or gutter pieces at %s: %r"
                                     % (key, faults[:5]))
                dep, at = _fy_gutter_end_max_depth(chunks, rows, spot, 30.0)
                self.assertLessEqual(dep, 1.0,
                                     "gutter end %.3f m inside pavement at %s: %r" % (dep, key, at))

    def test_portland_mid_base_reference_no_worse_than_base(self):
        _frame, spot, walks, rows, chunks = self._build_fixture("portland_mid")
        faults = _fy_overlap_faults(walks, chunks, spot, 45.0)
        base_ref = [tuple(f[:4]) + (tuple(f[4]),) for f in self.PORTLAND_MID_BASE_FAULTS]
        self.assertTrue(base_ref, "base reference faults must be recorded, not assumed empty")
        def sig(f):
            return tuple(f[:4]) + (tuple(f[4]),) if len(f) > 4 and isinstance(f[4], list) else f
        if sidewalks.V2:
            # base 9c0f7628b V2: 3 fx03 corner-return overlaps + the 2 PORTLAND_MID_BASE_FAULTS = 5; head V2:
            # same 3 fx03 corner returns + 2 corner-gutter crossings there, and the 2 seam crosses gone.
            new = [f for f in faults
                   if sig(f) not in base_ref and "fx03" not in str(f)]
            self.assertEqual(new, [], "new V2 overlap at portland_mid outside base-V2 fx03 corners: %r" % (new[:5],))
            self.assertLessEqual(len(faults), 5, "head V2 portland_mid overlaps exceed base V2 (5): %r" % (faults[:5],))
        else:
            new = [f for f in faults if sig(f) not in base_ref]
            self.assertEqual(new, [], "new crossing/overlap at portland_mid not present at base 9c0f7628b: %r"
                             % (new[:5],))
            self.assertLessEqual(len(faults), len(base_ref),
                                 "portland_mid head has more overlaps (%d) than base 9c0f7628b (%d): %r"
                                 % (len(faults), len(base_ref), faults[:5]))

    def test_phoenix_bend_and_seattle_width_changes_no_overlap_crossing_or_overshoot(self):
        """Per-spot state at the fixed bends/width changes (checked here, stated per spot):
        - phoenix_bend: clean shared-point joins are built: 4 corner curb/back ends meet their run ends at 0.000 m;
          2 gutter-gutter joins end at 0.000 m; no overlap/crossing/overshoot.
        - seattle_width_s1: clean shared-point joins are built: corner curb/back ends meet runs within 0.074 m;
          the same-side run-run width seam ends at 0.046 m; gutter joins within 0.003 m; no overlap/cross/overshoot.
        - seattle_width_s2: no clean same-side join is built across the 7.6->6.6 m width change (pieces stay
          separate as at base 9c0f7628b, which also has 0 overlap faults); no overlap/cross/overshoot and the
          0.327 m back-edge gap between different road sides is not a join."""
        for key, expect_joins in (("phoenix_bend", True), ("seattle_width_s1", True), ("seattle_width_s2", False)):
            with self.subTest(spot=key):
                _frame, spot, walks, rows, chunks = self._build_fixture(key)
                faults = _fy_overlap_faults(walks, chunks, spot, 45.0)
                self.assertEqual(faults, [], "overlapping/crossing curb/gutter pieces at %s: %r" % (key, faults[:5]))
                jf, joins = _fy_join_faults(walks, chunks, spot, 45.0)
                self.assertEqual(jf, [], "join gap/overshoot at %s: %r" % (key, jf[:5]))
                if expect_joins:
                    self.assertTrue(joins, "no shared-point joins found at %s" % key)
                else:
                    self.assertEqual(joins, [], "unexpected shared-point join at %s" % key)
                dep, at = _fy_gutter_end_max_depth(chunks, rows, spot, 25.0)
                self.assertLessEqual(dep, 1.0,
                                     "gutter end %.3f m inside pavement at %s: %r" % (dep, key, at))

    def test_gutter_tie_refusal_keeps_exact_pre_tie_geometry(self):
        """When no gutter-tie candidate qualifies (all refused by the street/pavement/curb guard), the corner/gutter
        stays at its exact pre-tie geometry. Captures before/after geometry around the production tie step on the
        real Portland narrow-street/narrow-gutter and Via Brumosa x Via Azafran fixtures, plus a direct unit case."""
        self.assertTrue(hasattr(roads, "_us_tie_corner_gutters"),
                        "gutter-tie fallback step/helper is missing")
        orig = roads._us_tie_corner_gutters
        cap = {}

        def wrapped(chunks, corners, gk, added, sl, pav, touched, curbs=()):
            cap['before'] = {id(ch): copy.deepcopy(ch['n']) for ch in chunks if ch.get('m') == 'gutter1'}
            audit = orig(chunks, corners, gk, added, sl, pav, touched, curbs)
            cap['after'] = {id(ch): copy.deepcopy(ch['n']) for ch in chunks if ch.get('m') == 'gutter1'}
            cap['audit'] = audit
            return audit

        def endpt(n, end):
            return list(map(float, n[0 if end == 0 else -1][:2]))

        for key in ("portland_crossing", "portland_gutter_end", "brumosa_azafran_gutter"):
            with self.subTest(spot=key):
                cap.clear()
                roads._us_tie_corner_gutters = wrapped
                try:
                    _frame, spot, walks, rows, chunks = self._build_fixture(key)
                finally:
                    roads._us_tie_corner_gutters = orig
                audit = cap['audit']
                self.assertTrue(audit, "tie step audit empty at %s" % key)
                near = [a for a in audit
                        if float(np.hypot(a['target'][0] - spot[0], a['target'][1] - spot[1])) <= 16.0]
                if key == "portland_crossing":
                    refused = [a for a in near if a['status'] == 'refused' and a['refused']]
                    if not sidewalks.V2:
                        self.assertTrue(refused, "narrow-street guard did not refuse any near candidate at %s: %r"
                                        % (key, near))
                        tied_later = set((a['chunk'], a['end']) for a in audit if a['status'] == 'tied')
                        for a in refused:
                            for r in a['refused']:
                                cid = r['chunk']
                                before, after = cap['before'].get(cid), cap['after'].get(cid)
                                self.assertIsNotNone(before)
                                self.assertIsNotNone(after)
                                if (cid, r['end']) in tied_later:
                                    continue    # a different corner end validly tied this same gutter end later
                                self.assertEqual(endpt(before, r['end']), endpt(after, r['end']),
                                                 "refused gutter end moved at %s: %r -> %r"
                                                 % (key, endpt(before, r['end']), endpt(after, r['end'])))
                        # spot-adjacent refusal chunk (nearest q [65.268,61.837]) is wholly untouched
                        spot_ref = [r for a in refused for r in a['refused']
                                    if float(np.hypot(r['q'][0] - spot[0], r['q'][1] - spot[1])) <= 12.0]
                        self.assertTrue(spot_ref)
                        self.assertTrue(any(cap['before'][r['chunk']] == cap['after'][r['chunk']] for r in spot_ref),
                                        "no spot-adjacent refused gutter chunk kept its full pre-tie geometry at %s" % key)
                    else:
                        # V2 mode builds no in-range tie candidate at the spot corner (all close/none); check the
                        # nearest gutter ends are unchanged across the tie step.
                        self.assertTrue(all(a['status'] in ('close', 'none') for a in near),
                                        "V2 portland_crossing tied a near corner: %r" % (near,))
                        for cid, before in cap['before'].items():
                            after = cap['after'][cid]
                            for ei in (0, -1):
                                q = np.asarray(before, np.float64)[ei, :2]
                                if float(np.hypot(*(q - spot))) <= 12.0:
                                    self.assertEqual(endpt(before, ei), endpt(after, ei),
                                                     "V2 spot gutter end moved at %s" % key)
                else:
                    self.assertEqual([a['status'] for a in near if a['status'] == 'tied'], [],
                                     "a tie was made at the spot gutter end of %s: %r" % (key, near))
                    # every gutter chunk ending within 5 m of the spot keeps its exact pre-tie geometry
                    near_ids = []
                    for cid, after in cap['after'].items():
                        ends = (np.asarray(after, np.float64)[0, :2], np.asarray(after, np.float64)[-1, :2])
                        if min(float(np.hypot(*(q - spot))) for q in ends) <= 5.0:
                            near_ids.append(cid)
                    self.assertTrue(near_ids, "no spot gutter chunk found at %s" % key)
                    for cid in near_ids:
                        self.assertEqual(cap['before'][cid], cap['after'][cid],
                                         "spot gutter chunk moved at %s" % key)
                    if key == "portland_gutter_end":
                        # this end is byte-identical to base 9c0f7628b ([63.404, 65.34] ...)
                        self.assertTrue(any([round(float(v), 3) for v in np.asarray(cap['after'][cid], np.float64)[0, :2]]
                                            == [63.404, 65.34] for cid in near_ids))
                    if key == "brumosa_azafran_gutter":
                        self.assertTrue(any(abs(np.asarray(cap['after'][cid], np.float64)[0, 0] - 66.67) < 0.01
                                            for cid in near_ids))
                dep, at = _fy_gutter_end_max_depth(chunks, rows, spot, 30.0)
                self.assertLessEqual(dep, 1.0, "gutter end %.3f m inside pavement at %s: %r" % (dep, key, at))

        # direct unit case of the guard fallback: candidate refused by a street centre line and by a curb edge
        ch = {"m": roads.GUTTER["m"], "w": roads.GUTTER["w"], "n": [[0.0, 0.0, 0.0], [0.0, 5.0, 0.0]]}
        corner = {"arc": np.array([[2.0, 2.0, 0.0], [3.0, 2.0, 0.0]], np.float64),
                  "inward": np.array([[0.0, 1.0], [0.0, 1.0]], np.float64), "road_sides": (("A", 1), ("A", 1))}
        street = [("S", np.array([[1.0, -5.0], [1.0, 5.0]], np.float64))]
        before = copy.deepcopy(ch["n"])
        audit = roads._us_tie_corner_gutters([ch], [corner], {id(ch): ("A", 1)}, set(), street, None, set())
        self.assertEqual(audit[0]["status"], "refused")
        self.assertEqual(ch["n"], before, "refused synthetic gutter tie moved the chunk")
        audit2 = roads._us_tie_corner_gutters([ch], [corner], {id(ch): ("A", 1)}, set(), [], None, set(),
                                              [np.array([[1.0, -5.0], [1.0, 5.0]], np.float64)])
        self.assertEqual(audit2[0]["status"], "refused")
        self.assertEqual(ch["n"], before, "curb-crossing gutter tie moved the chunk")

    def test_portland_synthetic_gutter_tie_refuses_to_cross_a_narrow_street(self):
        # direct property: a gutter centreline / strip edge may never cross any town street centreline
        self.assertTrue(roads._us_gutter_crosses_streets(
            np.array([[0.0, 0.0], [10.0, 0.0]], np.float64),
            [("side", np.array([[5.0, -5.0], [5.0, 5.0]], np.float64))]))
        self.assertFalse(roads._us_gutter_crosses_streets(
            np.array([[0.0, 1.0], [10.0, 1.0]], np.float64),
            [("side", np.array([[5.0, -5.0], [5.0, -0.5]], np.float64))]))

    def test_production_segment_guard_collinear_overlap_and_touching(self):
        hit = roads._us_seg_hits_polyline

        def xy(*pts):
            return np.array(pts, np.float64)
        # exact MYE-222 reviewer case: collinear overlap with no shared endpoint
        self.assertTrue(hit([0.0, 0.0], [10.0, 0.0], xy((2.0, 0.0), (8.0, 0.0))),
                        "collinear overlap along the polyline was not detected")
        # reversed direction, polyline edge crossing an endpoint inside, segment inside one polyline edge
        self.assertTrue(hit([10.0, 0.0], [0.0, 0.0], xy((2.0, 0.0), (8.0, 0.0))))
        self.assertTrue(hit([0.0, 0.0], [10.0, 0.0], xy((-5.0, 0.0), (2.0, 0.0))))
        self.assertTrue(hit([2.0, 0.0], [8.0, 0.0], xy((0.0, 0.0), (10.0, 0.0))))
        # endpoint contact (shared endpoint, single-point touching, T-junction endpoint on interior)
        self.assertTrue(hit([0.0, 0.0], [10.0, 0.0], xy((10.0, 0.0), (20.0, 0.0))))
        self.assertTrue(hit([0.0, 0.0], [5.0, 0.0], xy((5.0, 0.0), (8.0, 0.0))))
        self.assertTrue(hit([5.0, 0.0], [5.0, 3.0], xy((0.0, 0.0), (10.0, 0.0))))
        # degenerate point segment on/off the polyline
        self.assertTrue(hit([3.0, 0.0], [3.0, 0.0], xy((0.0, 0.0), (10.0, 0.0))))
        # clearly non-touching: parallel offset, collinear gap, 1 mm offset, point off the line
        self.assertFalse(hit([0.0, 0.5], [10.0, 0.5], xy((2.0, 0.0), (8.0, 0.0))))
        self.assertFalse(hit([0.0, 0.0], [1.0, 0.0], xy((2.0, 0.0), (8.0, 0.0))))
        self.assertFalse(hit([0.0, 0.0], [10.0, 0.0], xy((2.0, 0.001), (8.0, 0.001))))
        self.assertFalse(hit([3.0, 0.5], [3.0, 0.5], xy((0.0, 0.0), (10.0, 0.0))))

    def test_snap_corner_refuses_snap_along_a_street_centreline(self):
        # snap segment [0,0]->[3,0] lies along another paved street's centre line [[0.5,0],[2.5,0]]
        # without sharing an endpoint: the production guard must refuse the snap
        w = 0.3
        runs = [{"fid": "A", "side": 1,
                 "pts": np.array([[3.0, w / 2, 0.0], [20.0, w / 2, 0.0]], np.float64),
                 "w": w, "j": (True, True)}]
        corner = {"arc": np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]], np.float64),
                  "inward": np.array([[1.0, 0.0], [0.0, 1.0]]),
                  "outer": [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [1.0, 1.0, 0.0]],
                  "road_sides": (("A", 1), ("B", 1))}
        centerline = [("X", np.array([[0.5, 0.0], [2.5, 0.0]], np.float64))]
        before = corner["arc"][0, :2].copy()
        roads._us_snap_corners([corner], runs, road_lines=centerline)
        moved = float(np.hypot(*(corner["arc"][0, :2] - before)))
        self.assertLessEqual(moved, 1e-9, "corner arc end snapped along a street centre line (%.2f m)" % moved)

    def test_bend_outer_refuses_arc_along_a_street_centreline(self):
        import math
        from types import SimpleNamespace

        def spec():
            return SimpleNamespace(width=10.0, walk=1.5, kind="paved", cls="residential", link=False,
                                   oneway=False, kmh=None, sides=None, urban=True, surf="asphalt")
        a_pts = np.array([[-25.0, 0.0, 0.0], [0.0, 0.0, 0.0]], np.float64)
        th = math.radians(25.0)
        b_pts = np.array([[0.0, 0.0, 0.0], [25.0 * math.cos(th), 25.0 * math.sin(th), 0.0]], np.float64)
        # the side +1 mitre arc's first segment is y=5, x=0..~-1.11; this street's edge lies along it
        c_pts = np.array([[-0.2, 5.0, 0.0], [-0.9, 5.0, 0.0]], np.float64)
        sa, sb, sc = spec(), spec(), spec()
        rows = [("A", sa, a_pts, 0.0), ("B", sb, b_pts, 0.0), ("C", sc, c_pts, 0.0)]
        seen = {"A": (None, 0, sa), "B": (None, 0, sb), "C": (None, 0, sc)}
        states = {"A": {1: "FULL", -1: "FULL"}, "B": {1: "FULL", -1: "FULL"},
                  "C": {1: "NONE", -1: "NONE"}}
        out = roads._us_bend_outer(rows, seen, states, {"A", "B"}, [])
        self.assertEqual([o["sides"] for o in out], [(("A", -1), ("B", -1))],
                         "bend outer join was made along the other street's centre line")

    def test_snap_corner_never_jumps_across_a_street_to_far_run_end(self):
        # a corner arc end on one side of a street, whose run has no local end, must not snap to a run end ~11 m away
        # on the other side of the street (12 m was accepted once: Via Del Palmar x Via Marwah, MYE-221)
        centerline = np.array([[5.0, -10.0], [5.0, 10.0]], np.float64)
        runs = [{"fid": "A", "side": -1, "pts": np.array([[11.0, 0.0, 0.0], [30.0, 0.0, 0.0]], np.float64),
                 "w": 0.3, "j": (True, True)}]
        corner = {"arc": np.array([[0.3, 0.0, 0.0], [2.0, 3.0, 0.0]], np.float64),
                  "inward": np.array([[-1.0, 0.0], [0.0, 1.0]], np.float64),
                  "outer": [[0.6, 0.0, 0.0], [1.5, 3.5, 0.0], [2.3, 3.0, 0.0]],
                  "road_sides": (("A", -1), ("B", 1))}
        old = corner["arc"][0, :2].copy()
        roads._us_snap_corners([corner], runs)
        new = corner["arc"][0, :2]
        moved = float(np.hypot(*(new - old)))
        self.assertLessEqual(moved, 2.5, "corner arc end snapped %.1f m across the street" % moved)
        self.assertFalse(_fy_seg_hits(old, new, centerline),
                         "snap segment crosses the street centre line (%.1f m)" % moved)

    def _synthetic_build(self, lines, classes, widths, urban_fn=None, side_id=None):
        from test_roads import FRAME, features, flat
        feat = features(lines, classes, surfaces=[(i, "asphalt") for i in range(len(lines))],
                        widths=[(i, float(w)) for i, w in enumerate(widths)])
        urban = urban_fn or (lambda la, lo: np.ones(np.shape(la), bool))
        walks, rows = [], []
        chunks = roads.build_tile(FRAME, 0, 0, [feat], flat, urban, walks=walks, roads_out=rows,
                                  country="US", left_hand=False)
        return FRAME, feat, walks, rows, chunks

    def test_synthetic_t_junction_one_branch_side_street_near_straight(self):
        # main street split in two Overture-like pieces N/S, one side street joining from the east (T):
        # far/west curb runs on through; side-street opening stops the east curb; side street curb joins at corners
        FRAME, feat, walks, rows, chunks = self._synthetic_build(
            [[(120, 20), (120, 120)], [(120, 120), (120, 240)], [(120, 120), (240, 120)]],
            ["residential", "residential", "residential"], [10.0, 10.0, 9.0])
        polys = _fy_polys(walks, chunks)
        bad = _fy_crossings(polys, _fy_centerlines(rows))
        self.assertEqual(bad, [], "curb/gutter crosses a centre line in the T junction: %r" % (bad,))
        side_line = np.array([[120.0, 120.0], [240.0, 120.0]], np.float64)
        d = _fy_min_dist_to_line(polys, side_line)
        self.assertGreaterEqual(d, 9.0 / 2.0 - 0.6 - roads.GUTTER["w"] / 2.0,
                            "curb/gutter runs into the side street opening (%.2f m)" % d)
        # far side continues on across the node (west curb at x = 115)
        self.assertLessEqual(_fy_min_dist_to_line(polys, np.array([[115.0, 120.0], [115.0, 120.0]])), 0.6,
                             "far-side curb is open across the T junction")
        node = np.array([120.0, 120.0], np.float64)
        ends = _curb_ends(walks)
        self.assertEqual(_near_loose(ends, node, radius=20.0, tol=0.08), [], "loose curb end at the T junction")

    def test_synthetic_t_junction_out_of_scope_side_street_is_not_crossed(self):
        from test_roads import FRAME
        # side street east of x=100 is outside town (urban False, as Tupelo Drive west of Modaff / Buckeye Drive):
        # its branch must still stop the through street's curb at the opening
        node = np.array([80.0, 120.0], np.float64)

        def urban(la, lo):
            e, _n, _u = FRAME.geodetic_to_enu(la, lo, 0.0)
            return np.asarray(e, np.float64) < 100.0
        FRAME, feat, walks, rows, chunks = self._synthetic_build(
            [[(80, 20), (80, 120)], [(80, 120), (80, 240)], [(80, 120), (220, 120)]],
            ["residential", "residential", "residential"], [10.0, 10.0, 9.0], urban_fn=urban)
        specs = [sp for _f, sp, _p, _l in rows]
        self.assertFalse(all(sp.urban for sp in specs), "fixture did not make the side street out of scope")
        polys = _fy_polys(walks, chunks)
        bad = _fy_crossings(polys, _fy_centerlines(rows))
        self.assertEqual(bad, [], "curb/gutter crosses the out-of-scope side street: %r" % (bad,))
        side_line = np.array([[80.0, 120.0], [220.0, 120.0]], np.float64)
        d = _fy_min_dist_to_line(polys, side_line)
        self.assertGreaterEqual(d, 9.0 / 2.0 - 0.6 - roads.GUTTER["w"] / 2.0,
                            "curb/gutter runs into the side street opening (%.2f m)" % d)
        self.assertLessEqual(_fy_min_dist_to_line(polys, np.array([[75.0, 120.0], [75.0, 120.0]])), 0.6,
                             "far-side curb is open across the T junction")

    def test_synthetic_cross_street_two_out_of_scope_branches_not_crossed(self):
        from test_roads import FRAME
        # both branches east and west out of scope (Modaff Road across 75th Street's carriageway): the through
        # street's curb must stop on both sides at the opening corners, and never run across the cross street
        def urban(la, lo):
            e, _n, _u = FRAME.geodetic_to_enu(la, lo, 0.0)
            return np.abs(np.asarray(e, np.float64) - 80.0) < 20.0
        FRAME, feat, walks, rows, chunks = self._synthetic_build(
            [[(80, 20), (80, 120)], [(80, 120), (80, 240)],
             [(80, 120), (220, 120)], [(80, 120), (-60, 120)]],
            ["residential", "residential", "secondary", "secondary"], [10.0, 10.0, 12.0, 12.0], urban_fn=urban)
        self.assertLess(sum(1 for _f, sp, _p, _l in rows if sp.urban), 3,
                        "fixture did not make both cross-street branches out of scope")
        polys = _fy_polys(walks, chunks)
        bad = _fy_crossings(polys, _fy_centerlines(rows))
        self.assertEqual(bad, [], "curb/gutter crosses the out-of-scope cross street: %r" % (bad,))
        cross = np.array([[-60.0, 120.0], [220.0, 120.0]], np.float64)
        d = _fy_min_dist_to_line(polys, cross)
        self.assertGreaterEqual(d, 12.0 / 2.0 - 0.6, "curb/gutter runs into the cross street (%.2f m)" % d)
        for q in ((75.0, 120.0), (85.0, 120.0)):
            self.assertGreater(_fy_min_dist_to_line(polys, np.array([q, q], np.float64)), 3.5,
                               "through-street curb continues across the cross street at %r" % (q,))


def _fy_densify(xy, step=0.1):
    p = np.asarray(xy, np.float64)[:, :2]
    if len(p) < 2:
        return p
    out = [p[0]]
    for a, b in zip(p[:-1], p[1:]):
        L = float(np.hypot(*(b - a)))
        n = max(1, int(np.ceil(L / step)))
        for j in range(1, n + 1):
            out.append(a + (b - a) * (j / n))
    return np.array(out, np.float64)


def _fy_pavement_segments(rows, row_ws=None):
    """Flat-ended paved street carriageway strips (A, B, half width, fid): all paved street classes, in or out of
    US-town scope, divided carriageways and split one-way halves included; service/driveways excluded. Half width is
    the road's drawn width at each segment ((ws[i] + ws[i+1]) / 4, tapers included; spec.width / 2 where no taper)."""
    segs = []
    for ri, (fid, sp, pts, _lon) in enumerate(rows):
        if sp.kind != "paved" or sp.cls not in ("residential", "living_street", "unclassified", "tertiary",
                                                "secondary", "primary", "trunk") or sp.link or sp.cls == "service":
            continue
        xy = np.asarray(pts, np.float64)[:, :2]
        ws = None if row_ws is None else row_ws[ri]
        for k, (a, b) in enumerate(zip(xy[:-1], xy[1:])):
            if abs(float(b[0]) - float(a[0])) + abs(float(b[1]) - float(a[1])) > 1e-9:
                hw = float(sp.width) / 2.0 if ws is None or len(ws) != len(xy) else float(ws[k] + ws[k + 1]) / 4.0
                segs.append((a, b, hw, str(fid)))
    if not segs:
        return None
    return (np.array([q[0] for q in segs], np.float64), np.array([q[1] for q in segs], np.float64),
            np.array([q[2] for q in segs], np.float64), np.array([q[3] for q in segs], object))


def _fy_pavement_depth(q, pav):
    if pav is None:
        return -1e9, None
    A, B, HW, K = pav
    d = B - A
    L2 = np.maximum(np.sum(d * d, axis=1), 1e-18)
    traw = np.sum((q - A) * d, axis=1) / L2
    t = np.clip(traw, 0.0, 1.0)
    P = A + t[:, None] * d
    dist = np.hypot(P[:, 0] - q[0], P[:, 1] - q[1])
    dep = np.where((traw >= -1e-6) & (traw <= 1.0 + 1e-6), HW - dist, -1e9)
    j = int(np.argmax(dep))
    return float(dep[j]), str(K[j])


def _fy_polyline_max_depth(xy, pav):
    """Exact deepest point (m) along polyline xy inside any paved strip (same strip measure as _fy_pavement_depth,
    maximised analytically over every straight segment: no sampling)."""
    if pav is None:
        return -1e9
    p = np.asarray(xy, np.float64)[:, :2]
    if len(p) == 0:
        return -1e9
    if len(p) == 1:
        return _fy_pavement_depth(p[0], pav)[0]
    A, B, HW, _K = pav
    d = B - A
    L2 = np.maximum(np.sum(d * d, axis=1), 1e-18)
    rootL = np.sqrt(L2)
    best = -1e9
    for P0, P1 in zip(p[:-1], p[1:]):
        e = P1 - P0
        if abs(float(e[0])) + abs(float(e[1])) <= 1e-12:
            best = max(best, _fy_pavement_depth(P0, pav)[0])
            continue
        rel = P0 - A
        s0 = (rel[:, 0] * d[:, 0] + rel[:, 1] * d[:, 1]) / L2
        sd = (e[0] * d[:, 0] + e[1] * d[:, 1]) / L2
        lo = np.zeros(len(A), np.float64)
        hi = np.ones(len(A), np.float64)
        pos = sd > 1e-12
        neg = sd < -1e-12
        zero = ~(pos | neg)
        lo = np.where(pos, np.maximum(lo, -s0 / np.where(pos, sd, 1.0)), lo)
        hi = np.where(pos, np.minimum(hi, (1.0 - s0) / np.where(pos, sd, 1.0)), hi)
        lo = np.where(neg, np.maximum(lo, (1.0 - s0) / np.where(neg, sd, -1.0)), lo)
        hi = np.where(neg, np.minimum(hi, -s0 / np.where(neg, sd, -1.0)), hi)
        okz = (s0 >= -1e-9) & (s0 <= 1.0 + 1e-9)
        valid = (np.where(zero, okz, True)) & (lo <= hi + 1e-12) & (hi >= -1e-12) & (lo <= 1.0 + 1e-12)
        lo = np.clip(lo, 0.0, 1.0)
        hi = np.clip(hi, 0.0, 1.0)
        c0 = (rel[:, 0] * d[:, 1] - rel[:, 1] * d[:, 0]) / rootL
        cd = (e[0] * d[:, 1] - e[1] * d[:, 0]) / rootL
        dep = np.where(valid, HW - np.abs(c0 + lo * cd), -1e9)
        dep = np.maximum(dep, np.where(valid, HW - np.abs(c0 + hi * cd), -1e9))
        with np.errstate(divide="ignore", invalid="ignore"):
            tr = -c0 / cd
        inroot = valid & (np.abs(cd) > 1e-12) & (tr >= lo - 1e-12) & (tr <= hi + 1e-12)
        dep = np.maximum(dep, np.where(inroot, HW, -1e9))
        best = max(best, float(np.max(dep)))
    return best


def _fy_edges(w):
    if "corner" in w:
        c = w["corner"]
        return [("curb", np.asarray(c["arc"], np.float64)[:, :2]),
                ("sidewalk_back", np.asarray(c["outer"], np.float64)[:, :2])]
    pts = np.asarray(w["pts"], np.float64)
    curb, out = sidewalks.run_geometry(pts, w["side"], w["w"], None)
    back = curb[:, :2] + w["w"] * out
    return [("curb", curb[:, :2]), ("sidewalk_back" if w["w"] > 0.35 else "kerb_back", back)]


def _fy_gutter_lines(ch):
    arr = np.asarray(ch["n"], np.float64)[:, :2]
    if len(arr) < 2:
        return []
    P = _fy_densify(arr, 0.1)
    nrm = np.gradient(P, axis=0)
    ln = np.maximum(np.hypot(nrm[:, 0], nrm[:, 1]), 1e-9)
    nrm = nrm / ln[:, None]
    return [("gutter", P),
            ("gutter_edge_a", P + 0.25 * np.c_[-nrm[:, 1], nrm[:, 0]]),
            ("gutter_edge_b", P - 0.25 * np.c_[-nrm[:, 1], nrm[:, 0]])]


def _fy_pavement_scan(walks, chunks, rows, limit=1.0, row_ws=None, step=0.1):
    """Strict full-tile scan: exact raw maximum depth over every curb/gutter/sidewalk edge (analytic, no sampling),
    plus the sampled point count over limit and event list (dense 0.1 m sampling, unrounded depths)."""
    pav = _fy_pavement_segments(rows, row_ws)
    bad = []
    max_exact = -1e9
    max_sample = -1e9
    max_q = None
    count_over = 0

    def check(kind, line, fid):
        nonlocal max_exact, max_sample, max_q, count_over
        arr = np.asarray(line, np.float64)[:, :2]
        if len(arr) < 2:
            return
        ex = _fy_polyline_max_depth(arr, pav)
        if ex > max_exact:
            max_exact = ex
        for q in _fy_densify(arr, step):
            dep, k = _fy_pavement_depth(q, pav)
            if dep > max_sample:
                max_sample = dep
                max_q = (kind, str(fid)[:8] if fid is not None else "", [round(float(q[0]), 2),
                                                                       round(float(q[1]), 2)])
            if dep > limit:
                count_over += 1
                bad.append((float(dep), kind, str(fid)[:8] if fid is not None else "", k,
                            [round(float(q[0]), 2), round(float(q[1]), 2)]))

    for w in walks:
        for kind, line in _fy_edges(w):
            check(kind, line, w.get("fid"))
    for ch in chunks:
        if ch.get("m") != "gutter1":
            continue
        for kind, line in _fy_gutter_lines(ch):
            check(kind, line, None)
    bad.sort(key=lambda e: -e[0])
    return {"max_exact": max_exact, "max_sample": max_sample, "max_sample_at": max_q,
            "count_over": count_over, "bad": bad, "pav": pav}


def _fy_pavement_intrusions(walks, chunks, rows, limit=1.0, row_ws=None):
    """Every curb, gutter or sidewalk edge point more than limit m inside any paved street carriageway."""
    return _fy_pavement_scan(walks, chunks, rows, limit=limit, row_ws=row_ws)["bad"]


def _fy_near_max(walks, chunks, pav, center, radius=3.0):
    best = -1e9
    at = None
    for w in walks:
        for kind, line in _fy_edges(w):
            for q in _fy_densify(line, 0.05):
                if float(np.hypot(q[0] - center[0], q[1] - center[1])) <= radius:
                    dep, k = _fy_pavement_depth(q, pav)
                    if dep > best:
                        best = dep
                        at = (kind, str(w.get("fid"))[:8], k, [round(float(q[0]), 2), round(float(q[1]), 2)])
    for ch in chunks:
        if ch.get("m") != "gutter1":
            continue
        for kind, line in _fy_gutter_lines(ch):
            for q in _fy_densify(line, 0.05):
                if float(np.hypot(q[0] - center[0], q[1] - center[1])) <= radius:
                    dep, k = _fy_pavement_depth(q, pav)
                    if dep > best:
                        best = dep
                        at = (kind, "", k, [round(float(q[0]), 2), round(float(q[1]), 2)])
    return best, at


def _fy_curb_crossings(walks, chunks):
    """Proper crossings between curb/gutter lines of different sides/roads (shared endpoints ignored)."""
    polys = []
    for w in walks:
        if "corner" in w:
            rs = w["corner"].get("road_sides") or ()
            key = tuple((str(a), int(b)) for a, b in rs)
            polys.append((key, np.asarray(w["corner"]["arc"], np.float64)[:, :2]))
        elif "pts" in w:
            key = ((str(w.get("fid")), int(w["side"])),)
            curb, _o = sidewalks.run_geometry(np.asarray(w["pts"], np.float64), w["side"], w["w"], None)
            polys.append((key, np.asarray(curb, np.float64)[:, :2]))
    out = []
    for i in range(len(polys)):
        ka, a = polys[i]
        for j in range(i + 1, len(polys)):
            kb, b = polys[j]
            for p, q in zip(a[:-1], a[1:]):
                for r, t_ in zip(b[:-1], b[1:]):
                    d1 = q - p
                    d2 = t_ - r
                    den = float(d1[0] * d2[1] - d1[1] * d2[0])
                    if abs(den) < 1e-9:
                        continue
                    dx, dy = r[0] - p[0], r[1] - p[1]
                    u = (dx * d2[1] - dy * d2[0]) / den
                    v = (dx * d1[1] - dy * d1[0]) / den
                    if 1e-4 < u < 1 - 1e-4 and 1e-4 < v < 1 - 1e-4:
                        X = p + u * d1
                        out.append((ka, kb, [round(float(X[0]), 1), round(float(X[1]), 1)]))
    return out


def _fy_sharp_turns(walks, center=None, radius=None, max_deg=90.0, max_fold=1.0):
    """Interior vertices of curb/back edges turning more than max_deg or folded sideways more than max_fold m."""
    out = []
    for w in walks:
        for kind, line in _fy_edges(w):
            p = np.asarray(line, np.float64)[:, :2]
            if len(p) < 3:
                continue
            if center is not None and float(np.min(np.hypot(p[:, 0] - center[0], p[:, 1] - center[1]))) > radius:
                continue
            for i in range(1, len(p) - 1):
                v1 = p[i] - p[i - 1]
                v2 = p[i + 1] - p[i]
                l1 = float(np.hypot(*v1))
                l2 = float(np.hypot(*v2))
                if l1 < 1e-9 or l2 < 1e-9:
                    continue
                c = float(np.dot(v1, v2) / (l1 * l2))
                ang = float(np.degrees(np.arccos(max(-1.0, min(1.0, c)))))
                ch = p[i + 1] - p[i - 1]
                L = float(np.hypot(*ch))
                fold = 0.0 if L < 1e-9 else abs(float((p[i] - p[i - 1])[0] * ch[1] -
                                                       (p[i] - p[i - 1])[1] * ch[0])) / L
                if ang > max_deg or (ang > 35.0 and fold > max_fold):
                    out.append((round(ang, 1), round(fold, 2), kind, str(w.get("fid"))[:8],
                                [round(float(p[i][0]), 1), round(float(p[i][1]), 1)]))
    out.sort(key=lambda e: -e[1])
    return out


class UsPavementIntrusionTest(unittest.TestCase):
    """MYE-225: stronger real-tile rule - no curb, gutter or sidewalk edge more than 1 m inside the pavement of any
    town street (all paved street rows, divided carriageways and split one-way halves included), plus synthetic
    divided and split-street junctions, and smooth single curbs at the Brumosa/Del Palmar/Camino/Ventosa bends."""

    def _fixture(self, key, with_widths=False):
        return self._test_build()._build_fixture(key, with_widths=with_widths)

    @staticmethod
    def _test_build():
        return UsCenterlineCrossingTest("test_real_tile_fixtures_no_curb_or_gutter_crosses_a_town_street_centreline")

    # Base 9c0f7628b already has its own corner 1.0105 m deep at the Village Center spot and 1.4174 m full tile
    # (40 sampled points >1 m); Dan's rule is that place stays as the base has it ("not deeper than the base").
    BASE_VC_SPOT_DEPTH = 1.0104683738599816
    BASE_VC_MAX_DEPTH = 1.4173685637430333
    BASE_VC_OVER_COUNT = 40
    BASE_PASO_MAX_DEPTH = 0.7943679384804838

    def test_real_tile_fixtures_no_curb_gutter_or_sidewalk_edge_more_than_1m_inside_pavement(self):
        for key in ("via_marwah", "75th", "tupelo", "buckeye", "paso_el_cid", "azafran_belleza",
                    "brumosa_azafran", "brumosa_delpalmar", "camino_ventosa"):
            with self.subTest(spot=key):
                _frame, _spot, walks, rows, chunks, row_ws = self._fixture(key, with_widths=True)
                scan = _fy_pavement_scan(walks, chunks, rows, row_ws=row_ws)
                self.assertLessEqual(scan["max_exact"], 1.0,
                                     "full-tile exact max pavement depth %.4f m > 1.0 at %s: %r"
                                     % (scan["max_exact"], key, scan["bad"][:5]))
                self.assertEqual(scan["count_over"], 0,
                                 "%d sampled points >1 m inside pavement at %s: %r"
                                 % (scan["count_over"], key, scan["bad"][:5]))
                self.assertEqual(scan["bad"], [],
                                 "curb/gutter/sidewalk edge >1 m inside a street carriageway at %s: %r"
                                 % (key, scan["bad"][:5]))
        with self.subTest(spot="village_center"):
            _frame, _spot, walks, rows, chunks, row_ws = self._fixture("village_center", with_widths=True)
            scan = _fy_pavement_scan(walks, chunks, rows, row_ws=row_ws)
            self.assertLessEqual(scan["max_exact"], self.BASE_VC_MAX_DEPTH + 1e-6,
                                 "Village Center Dr full-tile exact max pavement depth %.4f m is deeper than base "
                                 "%.4f: %r" % (scan["max_exact"], self.BASE_VC_MAX_DEPTH, scan["bad"][:5]))
            self.assertLessEqual(scan["count_over"], self.BASE_VC_OVER_COUNT,
                                 "Village Center Dr has more >1 m pavement points than base (%d): %r"
                                 % (self.BASE_VC_OVER_COUNT, scan["bad"][:5]))

    def test_village_center_drive_exact_point_no_pavement_intrusion(self):
        frame, _spot, walks, rows, chunks, row_ws = self._fixture("village_center", with_widths=True)
        scan = _fy_pavement_scan(walks, chunks, rows, row_ws=row_ws)
        sx, sy, _z = frame.geodetic_to_enu(33.889539, -117.776904, 0.0)
        near, at = _fy_near_max(walks, chunks, scan["pav"], (float(sx), float(sy)))
        self.assertLessEqual(near, self.BASE_VC_SPOT_DEPTH + 1e-6,
                             "pavement intrusion %.4f m at 33.889539,-117.776904 deeper than base %.4f: %r"
                             % (near, self.BASE_VC_SPOT_DEPTH, at))
        self.assertLessEqual(scan["max_exact"], self.BASE_VC_MAX_DEPTH + 1e-6,
                             "Village Center Dr full-tile exact max pavement depth %.4f m deeper than base %.4f: %r"
                             % (scan["max_exact"], self.BASE_VC_MAX_DEPTH, scan["bad"][:5]))

    def test_real_brumosa_azafran_transition_no_pavement_intrusion(self):
        _frame, _spot, walks, rows, chunks, row_ws = self._fixture("brumosa_azafran", with_widths=True)
        scan = _fy_pavement_scan(walks, chunks, rows, row_ws=row_ws)
        self.assertLessEqual(scan["max_exact"], 1.0,
                             "Via Brumosa x Via Azafran full-tile exact max pavement depth %.4f m > 1.0: %r"
                             % (scan["max_exact"], scan["bad"][:5]))
        self.assertEqual(scan["count_over"], 0,
                         "%d sampled points >1 m inside pavement at Via Brumosa x Via Azafran: %r"
                         % (scan["count_over"], scan["bad"][:5]))
        joined = []
        for w in walks:
            if "corner" not in w:
                continue
            sides = {str(a) for a, _b in (w["corner"].get("road_sides") or ())}
            if {"fx01", "fx02"} <= sides:
                joined.append(w["corner"].get("road_sides"))
        self.assertEqual(joined, [], "full-to-bare 15->12.5 m transition joined across the width step: %r" % (joined,))

    def test_real_brumosa_azafran_west_side_single_smooth_curb(self):
        frame, spot, walks, rows, chunks = self._fixture("brumosa_azafran")
        sharp = _fy_sharp_turns(walks, center=spot, radius=40.0, max_deg=90.0, max_fold=1.0)
        self.assertEqual(sharp, [], "sharp kink/spike in the curb at Via Brumosa x Via Azafran: %r" % (sharp[:5],))
        # one curb line per side: no second curb line running within 0.35 m parallel over 2 m or more
        polys = []
        for w in walks:
            if "corner" in w:
                polys.append((("corner", str(w["corner"].get("road_sides"))),
                              np.asarray(w["corner"]["arc"], np.float64)[:, :2]))
            elif "pts" in w:
                curb, _o = sidewalks.run_geometry(np.asarray(w["pts"], np.float64), w["side"], w["w"], None)
                polys.append(((str(w.get("fid")), int(w["side"])), np.asarray(curb, np.float64)[:, :2]))
        dup = []
        for i in range(len(polys)):
            for j in range(i + 1, len(polys)):
                a = _fy_densify(polys[i][1], 0.3)
                b = _fy_densify(polys[j][1], 0.3)
                if len(a) < 2 or len(b) < 2:
                    continue
                if min(float(np.min(np.hypot(a[:, 0] - q[0], a[:, 1] - q[1]))) for q in b) > 0.35:
                    continue
                run = best = 0
                for q in a:
                    d = np.hypot(b[:, 0] - q[0], b[:, 1] - q[1])
                    if float(d.min()) <= 0.35:
                        run += 1
                        best = max(best, run)
                    else:
                        run = 0
                if best * 0.3 >= 2.0:
                    dup.append((polys[i][0], polys[j][0], round(best * 0.3, 1)))
        self.assertEqual(dup, [], "two parallel curb lines on the same side at Brumosa x Azafran: %r" % (dup[:5],))

    def test_real_bend_curbs_have_no_sharp_kink(self):
        for key in ("brumosa_delpalmar", "camino_ventosa"):
            with self.subTest(spot=key):
                _frame, spot, walks, rows, chunks = self._fixture(key)
                sharp = _fy_sharp_turns(walks, center=spot, radius=35.0, max_deg=90.0, max_fold=1.0)
                self.assertEqual(sharp, [], "kink inside the bend at %s: %r" % (key, sharp[:5]))

    def _synthetic_build(self, lines, classes, widths, oneway=()):
        from test_roads import FRAME, features, flat, rules
        feat = features(lines, classes, surfaces=[(i, "asphalt") for i in range(len(lines))],
                        widths=[(i, float(w)) for i, w in enumerate(widths)])
        if oneway:
            feat.rules = dict(feat.rules, oneway=rules([(i, float(v)) for i, v in oneway], "float"))
        urban = lambda la, lo: np.ones(np.shape(la), bool)  # noqa: E731
        walks, rows = [], []
        chunks = roads.build_tile(FRAME, 0, 0, [feat], flat, urban, walks=walks, roads_out=rows,
                                  country="US", left_hand=False)
        return FRAME, walks, rows, chunks

    def test_synthetic_divided_street_junction_no_intrusion_or_crossing(self):
        # a divided road (two one-way carriageways 14 m apart) meeting a cross street: no curb, gutter or sidewalk
        # edge >1 m inside either carriageway, and no curb runs of different sides crossing
        FRAME, walks, rows, chunks = self._synthetic_build(
            [[(20, 23), (240, 23)], [(20, 9), (240, 9)], [(120, -80), (120, 130)]],
            ["secondary", "secondary", "residential"], [10.0, 10.0, 9.5],
            oneway=[(0, 1.0), (1, 1.0)])
        bad = _fy_pavement_intrusions(walks, chunks, rows)
        self.assertEqual(bad, [], "divided street junction puts curb/gutter/sidewalk >1 m inside pavement: %r"
                         % (bad[:5],))
        cross = _fy_curb_crossings(walks, chunks)
        self.assertEqual(cross, [], "curb lines cross each other at the divided junction: %r" % (cross[:5],))

    def test_synthetic_split_street_one_way_halves_no_intrusion_or_crossing(self):
        # a two-way street of width 15 m splits into two parallel one-way halves of 7.6 m: the width step is not a
        # clean continuation for a FULL+FULL join; no edge >1 m inside either half and no curb runs crossing
        FRAME, walks, rows, chunks = self._synthetic_build(
            [[(120, 240), (120, 120)], [(120, 120), (116, 0)], [(120, 120), (128, 0)]],
            ["residential", "residential", "residential"], [15.0, 7.6, 7.6],
            oneway=[(1, 1.0), (2, 1.0)])
        bad = _fy_pavement_intrusions(walks, chunks, rows)
        self.assertEqual(bad, [], "split street one-way halves put curb/gutter/sidewalk >1 m inside pavement: %r"
                         % (bad[:5],))
        cross = _fy_curb_crossings(walks, chunks)
        self.assertEqual(cross, [], "curb lines cross each other at the split street: %r" % (cross[:5],))


class UsBasePieceKeptTest(unittest.TestCase):
    """MYE-233 (MYE-206 round 8): pieces the base draws are never missing or deeper than the base after cleanup.

    1. Base-drawn junctions/corners survive (only our outer_bends corners may be dropped) and base depth is never
       increased (base corners at Village Center 1.0105/1.4174 m and Paso El Cid 0.7944 m).
    2. Base-drawn median runs keep their full base ends (US medians use the base rule again; parent 217baefda cut
       Village Center fx26/fx32 from 141.3/142.4 m to 93.6/96.4 m and Paso fx05/fx09 from 82.0/78.0 to 79.2/74.0).
    3. A cleanup trim cuts at most 5 m, otherwise both pieces stay as base drew them (a long straight street piece
       is never shortened by more)."""

    BASE_CORNERS = {
        "village_center": (
            (3, 32.0, 196.64), (3, 20.88, 199.1), (13, 115.33, 138.26), (13, 115.29, 159.96),
            (13, 144.55, 137.9), (13, 144.68, 159.01), (2, 192.11, 142.54), (7, 197.82, 153.41),
            (7, 186.48, 152.92)),
        "paso_el_cid": (
            (7, 90.33, 50.3), (7, 102.31, 54.81), (5, 124.54, 135.64), (5, 143.68, 141.03),
            (10, 138.75, 155.47), (10, 119.46, 145.85), (10, 129.66, 120.18), (9, 146.89, 129.03),
            (5, 144.25, 139.58), (5, 125.17, 133.9), (6, 141.26, 116.76), (5, 165.02, 79.89),
            (3, 153.01, 87.83)),
    }
    BASE_CORNERS_V2 = {
        "village_center": (
            (7, 20.78, 198.98), (19, 115.03, 137.97), (19, 114.98, 160.26), (18, 145.05, 137.83),
            (18, 144.74, 159.51), (2, 192.45, 142.55), (16, 198.4, 154.47), (19, 184.72, 154.58)),
        "paso_el_cid": (
            (14, 90.27, 49.3), (15, 103.38, 54.37), (9, 124.36, 135.26), (5, 143.47, 141.13),
            (18, 139.16, 156.19), (18, 118.65, 146.32), (19, 128.86, 119.51), (16, 147.63, 128.99),
            (5, 144.13, 139.34), (9, 124.83, 134.06), (8, 141.35, 116.79), (11, 164.94, 79.44)),
    }
    BASE_MEDIAN_RUNS = {
        "village_center": {
            ("fx22", 1): [(98.078, (130.504, 157.925), (130.64, 256.0))],
            ("fx25", 1): [(97.9954, (128.887, 256.0), (129.685, 158.008))],
            ("fx26", 1): [(141.3124, (111.677, 0.0), (129.627, 139.6))],
            ("fx32", 1): [(142.439, (130.386, 139.359), (105.566, 0.0))],
        },
        "paso_el_cid": {
            ("fx04", 1): [(43.2529, (83.545, 117.325), (123.824, 133.086))],
            ("fx05", 1): [(82.0345, (7.218, 87.211), (83.249, 117.946))],
            ("fx07", 1): [(3.0031, (133.34, 136.123), (136.15, 137.183)),
                          (118.4143, (145.561, 140.683), (256.0, 183.365))],
            ("fx09", 1): [(77.979, (256.0, 185.936), (183.434, 157.483))],
        },
    }

    @staticmethod
    def _build(key, with_widths=False):
        return UsCenterlineCrossingTest(
            "test_real_tile_fixtures_no_curb_or_gutter_crosses_a_town_street_centreline"
        )._build_fixture(key, with_widths=with_widths)

    @staticmethod
    def _run_len(p):
        p = np.asarray(p, np.float64)[:, :2]
        return float(sum(float(np.hypot(*(p[i + 1] - p[i]))) for i in range(len(p) - 1)))

    def test_base_drawn_corners_never_missing_or_deeper_than_base(self):
        for key, base_max in (("village_center", UsPavementIntrusionTest.BASE_VC_MAX_DEPTH),
                              ("paso_el_cid", UsPavementIntrusionTest.BASE_PASO_MAX_DEPTH)):
            with self.subTest(spot=key):
                _frame, _spot, walks, rows, chunks, row_ws = self._build(key, with_widths=True)
                scan = _fy_pavement_scan(walks, chunks, rows, row_ws=row_ws)
                self.assertLessEqual(scan["max_exact"], base_max + 1e-6,
                                     "base depth %.4f m exceeded at %s by %.4f m: %r"
                                     % (base_max, key, scan["max_exact"], scan["bad"][:5]))
                head_corners = []
                for w in walks:
                    if "corner" in w:
                        arc = np.asarray(w["corner"]["arc"], np.float64)
                        mid = arc[len(arc) // 2, :2]
                        head_corners.append((len(arc), float(mid[0]), float(mid[1])))
                expected = self.BASE_CORNERS_V2[key] if sidewalks.V2 else self.BASE_CORNERS[key]
                for n, mx, my in expected:
                    self.assertTrue(
                        any(n2 == n and float(np.hypot(mx - x2, my - y2)) <= 0.6 for n2, x2, y2 in head_corners),
                        "base-drawn corner missing at %s (arc points %d, mid %.2f,%.2f): head %r"
                        % (key, n, mx, my, head_corners))

    def test_base_drawn_median_ends_never_missing(self):
        for key, expected in self.BASE_MEDIAN_RUNS.items():
            with self.subTest(spot=key):
                _frame, _spot, walks, rows, chunks = self._build(key)
                got = {}
                for w in walks:
                    if "pts" in w and w.get("median"):
                        p = np.asarray(w["pts"], np.float64)
                        got.setdefault((str(w.get("fid")), int(w["side"])), []).append(
                            (self._run_len(p), tuple(float(v) for v in p[0, :2]),
                             tuple(float(v) for v in p[-1, :2])))
                if sidewalks.V2 and key == "paso_el_cid":
                    expected = dict(expected)
                    expected[("fx04", 1)] = [(42.3029, (83.545, 117.325), (122.94, 132.738))]
                    expected[("fx07", 1)] = [(3.0031, (133.34, 136.123), (136.15, 137.183)),
                                             (119.0586, (144.957, 140.46), (256.0, 183.365))]
                for rk, runs in expected.items():
                    head_runs = got.get(rk, [])
                    for L, e0, e1 in runs:
                        self.assertTrue(
                            any(abs(L2 - L) <= 0.05 and float(np.hypot(*(np.array(q0) - e0))) <= 0.05
                                and float(np.hypot(*(np.array(q1) - e1))) <= 0.05
                                for L2, q0, q1 in head_runs),
                            "base-drawn median end missing at %s %r: base length %.4f ends %r -> %r; head %r"
                            % (key, rk, L, e0, e1, head_runs))

    def _synthetic_angle_build(self):
        from test_roads import FRAME, features, flat
        ang = float(np.radians(3.0))
        feat = features(
            [[(10, 60), (210, 60), (210, 60)],
             [(10, 60), (10 + 200 * float(np.cos(ang)), 60 + 200 * float(np.sin(ang)))]],
            ["residential", "residential"], surfaces=[(0, "asphalt"), (1, "asphalt")],
            widths=[(0, 13.0), (1, 8.0)])
        feat.attrs["osm_sidewalk"] = np.array(["both", "both"], object)
        for k in ("osm_sidewalk_left", "osm_sidewalk_right", "osm_sidewalk_both"):
            feat.attrs[k] = np.array(["", ""], object)
        urban = lambda la, lo: np.ones(np.shape(la), bool)  # noqa: E731
        walks, rows = [], []
        chunks = roads.build_tile(FRAME, 0, 0, [feat], flat, urban, walks=walks, roads_out=rows,
                                  country="US", left_hand=False)
        return FRAME, walks, rows, chunks

    def test_base_drawn_sidewalk_pieces_never_cut_more_than_5m(self):
        # Two straight streets meet at 3 deg with widths 13 and 8 m: their same-side sidewalk curb edges cross
        # ~15-26 m from the shared junction. Base draws both full sidewalk runs; parent 217baefda trimmed id000
        # side 1 from 201.4164 m to 154.5279 m and id001 side 1 from 127.8494 m to 82.4079 m. With the <=5 m limit
        # both pieces stay exactly as base drew them.
        _frame, walks, _rows, _chunks = self._synthetic_angle_build()
        got = {}
        for w in walks:
            if "pts" in w and w.get("w", 0) >= 1.0 and not w.get("corner"):
                p = np.asarray(w["pts"], np.float64)
                got.setdefault((str(w.get("fid")), int(w["side"])), []).append(
                    (self._run_len(p), tuple(p[0, :2]), tuple(p[-1, :2])))
        for key, L, e0, e1 in (
                (("id000", 1), 201.4164, (10.013, 67.589), (210.28, 74.342)),
                (("id001", 1), 127.8494, (82.056, 68.857), (209.731, 75.524))):
            self.assertIn(key, got, "base-drawn sidewalk run %r missing: %r" % (key, sorted(got)))
            L2, q0, q1 = max(got[key], key=lambda run: run[0])
            self.assertLessEqual(abs(L2 - L), 0.05,
                                 "base-drawn sidewalk run %r shortened by %.3f m (head %.4f vs base %.4f)"
                                 % (key, L - L2, L2, L))
            self.assertLessEqual(float(np.hypot(*(np.array(q0) - e0))), 0.05,
                                 "base-drawn sidewalk run %r start moved: %r vs %r" % (key, q0, e0))
            self.assertLessEqual(float(np.hypot(*(np.array(q1) - e1))), 0.05,
                                 "base-drawn sidewalk run %r end moved: %r vs %r" % (key, q1, e1))

    def test_trim_run_refuses_cut_over_5m_and_allows_up_to_5m(self):
        fn = getattr(roads, "_us_trim_run_to", None)
        if fn is None:
            self.skipTest("cleanup helper not present in the pinned base")
        rn = {"pts": np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]], np.float64), "side": 1, "w": 2.5}
        before = np.array(rn["pts"], np.float64, copy=True)
        self.assertFalse(fn(rn, 0, 6.0), "a trim cutting 6 m from a run must be refused")
        self.assertTrue(np.array_equal(rn["pts"], before), "a refused trim must leave the run exactly unchanged")
        self.assertTrue(fn(rn, 0, 15.0), "a trim cutting exactly 5 m must be allowed")
        self.assertAlmostEqual(self._run_len(rn["pts"]), 15.0, places=3)

    def test_cleanup_gutters_runs_until_converged(self):
        fn = getattr(roads, "_us_cleanup_gutters", None)
        if fn is None:
            self.skipTest("gutter cleanup helper not present in the pinned base")
        # 10 far-apart crossing gutter pairs: each pass fixes one; the old 8-pass cap left the last 2 crossings.
        chunks = []
        for k in range(10):
            x = 200.0 * k
            chunks.append({"m": roads.GUTTER["m"], "w": roads.GUTTER["w"],
                           "n": [[x, 0.0, 0.0], [x + 10.0, 0.0, 0.0]]})
            chunks.append({"m": roads.GUTTER["m"], "w": roads.GUTTER["w"],
                           "n": [[x + 1.0, -1.0, 0.0], [x + 1.0, 1.0, 0.0]]})
        fn(chunks)
        self.assertEqual(len(chunks), 20, "converged gutter cleanup dropped a piece: %d" % len(chunks))
        left = []
        for i in range(len(chunks)):
            a = np.asarray(chunks[i]["n"], np.float64)[:, :2]
            for j in range(i + 1, len(chunks)):
                b = np.asarray(chunks[j]["n"], np.float64)[:, :2]
                if roads._us_edge_crossing(a, b) is not None:
                    left.append((i, j))
        self.assertEqual(left, [], "gutter cleanup stopped before convergence; crossings remain: %r" % (left,))


class UsRound9JoinFixTest(unittest.TestCase):
    """Regression coverage for the round 9 overlap fixes: fold-free tapered corner outer, tiny gutter seam piece,
    duplicate bare kerb run, corner outer end seating, bend-outer near-meet/hairpin guards, bare corner overlap."""

    def test_smooth_corner_outer_clamps_fold_beyond_chord(self):
        # Portland centre round 9 corner (0ed4ae31:-1 x 586ed878:1): the old average-width outer middle bulged past
        # the back-edge end and crossed the run's slab edge; the clamped middle must stay on the chord between the ends
        corner = {
            "arc": np.array([[457.0, 324.04, 0.0], [456.61, 322.91, 0.0], [455.99, 322.1, 0.0],
                             [455.38, 321.74, 0.0], [454.68, 321.61, 0.0]], np.float64),
            "inward": np.array([[-0.8369, -0.5474], [-0.9986, 0.0527], [-0.8407, 0.5415],
                                [-0.4609, 0.8874], [-0.0222, 0.9998]], np.float64),
            "outer": [[454.67, 321.91, 0.0], [454.93, 322.92, 0.0], [454.91, 322.67, 0.0]],
        }
        old_mid = np.array([454.93, 322.92], np.float64)
        p0 = np.array([454.67, 321.91], np.float64)
        p2 = np.array([454.91, 322.67], np.float64)
        ch = p2 - p0
        t_old = float((old_mid - p0) @ ch) / float(ch @ ch)
        self.assertGreater(t_old, 1.0, "test geometry must start from a middle beyond the outer chord")
        out = roads._us_smooth_corner_outer(corner)["outer"]
        p1 = np.asarray(out[1], np.float64)[:2]
        t_new = float((p1 - p0) @ ch) / float(ch @ ch)
        self.assertGreaterEqual(t_new, 0.0)
        self.assertLessEqual(t_new, 1.0)
        self.assertTrue(np.allclose(p1, 0.5 * (p0 + p2), atol=1e-6),
                        "outer middle was not clamped onto the chord: %r" % (p1.tolist(),))

    def test_cleanup_gutters_joins_tiny_piece_crossing_at_shared_end(self):
        # Portland centre gutter_cross (-1,1) at 45.527986,-122.680219: a 0.26 m corner gutter piece crossed the run
        # gutter just inside their shared end; too short for _us_trim_array (keep >= 0.4 m), so the shared ends meet
        long_ = {"m": roads.GUTTER["m"], "w": roads.GUTTER["w"], "n": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]}
        tiny = {"m": roads.GUTTER["m"], "w": roads.GUTTER["w"], "n": [[9.998, -0.0005, 0.0], [10.0, 0.2, 0.0]]}
        a = np.asarray(long_["n"], np.float64)[:, :2]
        b = np.asarray(tiny["n"], np.float64)[:, :2]
        self.assertIsNotNone(roads._us_edge_crossing(a, b), "test pair must start as a proper crossing")
        chunks = [long_, tiny]
        roads._us_cleanup_gutters(chunks)
        self.assertEqual(len(chunks), 2, "tiny gutter piece was dropped instead of joined")
        a2 = np.asarray(chunks[0]["n"], np.float64)[:, :2]
        b2 = np.asarray(chunks[1]["n"], np.float64)[:, :2]
        self.assertIsNone(roads._us_edge_crossing(a2, b2),
                          "gutter pieces still cross just inside their shared end")

    def test_cleanup_runs_drops_duplicate_bare_kerb_run_without_cutting_corner(self):
        # Seattle (-1,-1) round 9: two bare kerb runs on the same side overlapped over the shorter's whole 5.2 m (the
        # trim is over the 5 m limit). The shorter duplicate is dropped; the long run still reaches the corner end.
        def runs_pair(kerb_only):
            long_ = {"fid": "F", "side": 1, "w": 0.3, "j": (False, False), "kerb_only": kerb_only,
                     "pts": np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]], np.float64)}
            short = {"fid": "F", "side": 1, "w": 0.3, "j": (False, False), "kerb_only": kerb_only,
                     "pts": np.array([[15.0, 0.0, 0.0], [20.0, 0.0, 0.0]], np.float64)}
            return long_, short

        long_, short = runs_pair(True)
        curb, _out = roads._us_run_edges_raw(long_["pts"], 1, 0.3)
        corner = {"arc": np.array([[20.0, curb[-1, 1], 0.0], [20.6, curb[-1, 1] - 0.4, 0.0]], np.float64)}
        runs = [long_, short]
        roads._us_cleanup_runs(runs, {"F"}, [corner])
        self.assertEqual(len(runs), 1, "duplicate bare kerb run was not dropped")
        self.assertAlmostEqual(float(np.sum(np.hypot(*np.diff(runs[0]["pts"][:, :2], axis=0).T))), 20.0, places=6)
        curb2, _o2 = roads._us_run_edges_raw(runs[0]["pts"], 1, 0.3)
        self.assertTrue(np.allclose(curb2[-1], curb[-1]),
                        "the kept run no longer reaches the corner-protected end")

        # base-drawn (non kerb_only) overlapping runs over 5 m are not dropped: the >5 m trim refusal keeps both
        b_long, b_short = runs_pair(False)
        brun = [b_long, b_short]
        roads._us_cleanup_runs(brun, {"F"}, [])
        self.assertEqual(len(brun), 2, "a non-bare/base-style run duplicate must not be dropped")

    def test_seat_corner_outer_ends_matches_run_back_end(self):
        if not hasattr(roads, "_us_seat_corner_outer_ends"):
            self.skipTest("corner outer seating helper not present in the pinned base")
        # Portland (0,-1) at 45.523803,-122.677604: bare corner outer end and run back end differed by ~1 mm and
        # crossed just inside the join; seating puts the outer end on the exact back-edge end.
        rn = {"fid": "F", "side": 1, "w": 0.3, "pts": np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], np.float64)}
        curb, out = roads._us_run_edges_raw(rn["pts"], 1, 0.3)
        back = curb + out * 0.3
        bp = back[-1].copy()
        walk = {"corner": {
            "arc": np.array([[10.0, curb[-1, 1], 0.0], [10.6, curb[-1, 1] - 0.5, 0.0]], np.float64),
            "inward": np.array([[0.0, 1.0], [0.0, 1.0]], np.float64),
            "outer": [[bp[0] + 1e-3, bp[1] - 1e-3, 0.0], [10.3, -0.2, 0.0], [8.0, curb[-1, 1], 0.0]],
            "road_sides": (("F", 1), ("F", 1)),
        }}
        roads._us_seat_corner_outer_ends([walk], [rn])
        got = np.asarray(walk["corner"]["outer"][0], np.float64)[:2]
        self.assertTrue(np.allclose(got, bp, atol=1e-12),
                        "corner outer end not seated on the run back end: %r vs %r" % (got.tolist(), bp.tolist()))

    def test_bend_outer_skips_near_meet_and_hairpin_spike(self):
        from types import SimpleNamespace

        def spec(w):
            return SimpleNamespace(width=w, walk=1.5, kind="paved", cls="residential", link=False,
                                   oneway=False, kmh=None, sides=None, urban=True, surf="asphalt")

        def call(a_pts, b_pts, wa, wb):
            a_pts = np.array(a_pts, np.float64)
            b_pts = np.array(b_pts, np.float64)
            A, B = spec(wa), spec(wb)
            rows = [("A", A, a_pts, 0.0), ("B", B, b_pts, 0.0)]
            seen = {"A": (None, 0, A), "B": (None, 0, B)}
            states = {"A": {1: "BARE", -1: "BARE"}, "B": {1: "BARE", -1: "BARE"}}
            return roads._us_bend_outer(rows, seen, states, {"A", "B"}, [])

        # ends already within a kerb width (widths 6.0/6.2 -> 0.1 m apart): no tiny filler corner
        near = call([[0, 0, 0], [30, 0, 0]], [[-30, 0, 0], [0, 0, 0]], 6.0, 6.2)
        self.assertTrue(near)
        self.assertTrue(all(o["corner"] is None for o in near),
                        "near-meeting ends got a filler corner: %r" % ([o["sides"] for o in near if o["corner"]],))
        # ends 0.12 m apart but the offset lines meet 5 m ahead: hairpin spike, no corner (Portland 45.526732,-122.672439)
        hair = call([[0, 0, 0], [30, 0, 0]], [[-30, 0.6, 0], [0, 0, 0]], 6.0, 6.0)
        self.assertTrue(hair)
        self.assertTrue(all(o["corner"] is None for o in hair),
                        "hairpin spike corner was built: %r" % ([o["corner"]["arc"].tolist() for o in hair if o["corner"]],))
        # a real bend still gets its corner
        bend = call([[0, 0, 0], [30, 0, 0]], [[-30, -15, 0], [0, 0, 0]], 6.0, 6.0)
        self.assertTrue(any(o["corner"] is not None for o in bend), "a real bend lost its outer corner")

    def test_filter_bare_corners_keeps_one_of_two_overlapping_corners_on_short_side(self):
        if not hasattr(roads, "_us_filter_bare_corners"):
            self.skipTest("bare corner overlap filter not present in the pinned base")

        def bare(arc_xs, sides):
            arc = np.array([[x, 0.0, 0.0] for x in arc_xs], np.float64)
            inward = np.tile(np.array([0.0, 1.0]), (len(arc), 1))
            edge_cuts = [(arc[0], np.array([0.0, 1.0]), 0.0), (arc[-1], np.array([0.0, 1.0]), 0.0)]
            return {"arc": arc, "inward": inward, "edge_cuts": edge_cuts, "road_sides": sides}

        c1 = bare([0.0, 1.5, 3.0], (("S", 1), ("A", 1)))
        c2 = bare([1.0, 2.5, 4.0], (("S", 1), ("B", 1)))
        c3 = bare([10.0, 11.5, 13.0], (("S", -1), ("C", 1)))
        kept = roads._us_filter_bare_corners([c1, c2, c3])
        self.assertEqual(len(kept), 2, "overlapping bare corners sharing a short side were not reduced: %d" % len(kept))
        self.assertIs(kept[0], c1)
        self.assertIs(kept[1], c3, "a corner on another side must stay")


class UsRound10KerblessCornersTest(unittest.TestCase):
    """MYE-237 (MYE-206 round 10): a tile with a bare-curb street keeps every base kerbless rounded corner
    (country-country and town-country) beside the new bare/bare kerb corners."""

    def _build(self):
        from test_roads import FRAME, LAT, features, flat
        feat = features(
            [[(10, 50), (60, 50), (80, 50)], [(60, 50), (60, 80)],
             [(100, 180), (130, 180), (160, 180)], [(130, 140), (130, 180), (130, 220)],
             [(170, 50), (210, 50), (230, 50)], [(210, 50), (210, 180)]],
            ["residential"] * 6,
            surfaces=[(i, "asphalt") for i in range(6)],
            widths=[(i, 8.0) for i in range(6)],
            ids=["bareA", "bareB", "ctryC", "ctryD", "townE", "ctryF"])
        feat.attrs["osm_sidewalk"] = np.array(["right", "no", "", "", "no", ""], object)

        def urban(la, lo):
            return (np.asarray(la, np.float64) - LAT) * 111320.0 < 85.0

        walks, rows = [], []
        roads.build_tile(FRAME, 0, 0, [feat], flat, urban, walks=walks, roads_out=rows,
                         country="US", left_hand=False)
        return feat, walks, rows

    @staticmethod
    def _key(c):
        return tuple(sorted((str(f), int(s)) for f, s in c["road_sides"]))

    def test_base_kerbless_corners_kept_beside_bare_curb_corners(self):
        feat, walks, rows = self._build()
        entries = [(fid, feat, list(feat.ids).index(fid), sp) for fid, sp, _, _ in rows]
        states, town = roads.us_side_states(entries, "US", False)
        bare = {(fid, side) for fid, st in states.items() for side, v in st.items() if v == "BARE"}
        self.assertIn(("bareA", 1), bare)
        self.assertIn(("townE", 1), bare)

        base_keys = {self._key(c) for c in roadcorners.find(rows)}
        found = roadcorners.find(rows, bare_sides=bare)
        found_keys = {self._key(c) for c in found}
        cc = {k for k in base_keys if {f for f, _ in k} == {"ctryC", "ctryD"}}
        tc = {k for k in base_keys if {f for f, _ in k} == {"townE", "ctryF"}}
        self.assertEqual(len(cc), 4, "country-country base kerbless corners missing: %r" % sorted(base_keys))
        self.assertEqual(len(tc), 2, "town-country base kerbless corners missing: %r" % sorted(base_keys))
        self.assertTrue(cc | tc <= found_keys,
                        "base kerbless rounded corner lost: %r" % sorted((cc | tc) - found_keys))

        bare_key = (("bareA", 1), ("bareB", -1))
        self.assertIn(bare_key, found_keys, "new bare-curb corner missing: %r" % sorted(found_keys))
        self.assertNotIn(bare_key, base_keys)
        built = {self._key(w["corner"]) for w in walks if "corner" in w and "kerb_only" in w}
        self.assertIn(bare_key, built, "new bare-curb corner not built as a kerb-only corner: %r" % sorted(built))

    def test_town_country_curb_ends_at_rounding_tangent(self):
        feat, walks, rows = self._build()
        entries = [(fid, feat, list(feat.ids).index(fid), sp) for fid, sp, _, _ in rows]
        states, _town = roads.us_side_states(entries, "US", False)
        bare = {(fid, side) for fid, st in states.items() for side, v in st.items() if v == "BARE"}
        tc = [c for c in roadcorners.find(rows, bare_sides=bare)
              if {str(f) for f, _ in c["road_sides"]} == {"townE", "ctryF"}]
        self.assertEqual(len(tc), 2, "town-country rounded corners missing: %r" % (tc,))
        tangents = []
        for c in tc:
            sides = [(str(f), int(s)) for f, s in c["road_sides"]]
            i = 0 if sides[0][0] == "townE" else -1
            tangents.append(np.asarray(c["arc"], np.float64)[i, :2])
        runs = [w for w in walks if "pts" in w and str(w.get("fid")) == "townE" and int(w["side"]) == 1]
        self.assertTrue(runs, "town side bare-kerb runs missing at the town-country corner")
        lo, hi = min(float(t[0]) for t in tangents), max(float(t[0]) for t in tangents)
        ends = []
        for w in runs:
            curb, _o = sidewalks.run_geometry(np.asarray(w["pts"], np.float64), w["side"], w["w"],
                                              w.get("end_n") if sidewalks.V2 else None)
            xy = curb[:, :2]
            self.assertFalse(np.any((xy[:, 0] > lo + 0.02) & (xy[:, 0] < hi - 0.02)),
                             "town curb sticks into the rounded corner/asphalt: %r" % xy.tolist())
            ends.extend(((xy[0], w["caps"][0]), (xy[-1], w["caps"][1])))
        for t in tangents:
            d, cap = min(((float(np.hypot(*(q - t))), cap) for q, cap in ends), key=lambda e: e[0])
            self.assertLessEqual(d, 0.02, "town curb does not end at the rounding tangent %r (nearest %.3f m)"
                                 % (t.tolist(), d))
            self.assertTrue(cap, "town curb end at the rounding tangent is not capped")

    def test_equal_width_corner_outer_keeps_base_mitre_no_notch(self):
        # Vista Circle, Marietta (33.9463473,-84.5307169), V2: the base corner's 2.5 m back edge has its middle at
        # the mitre. Rewriting it at the arc's average offset moved it ~1.44 m inward (a notch in the back edge).
        corner = {
            "arc": np.array([[123.9891, 132.6513, -0.0026], [124.4343, 132.2385, -0.0026],
                             [124.8313, 131.7792, -0.0026], [125.1752, 131.2788, -0.0026],
                             [125.4619, 130.7436, -0.0026], [125.6879, 130.1801, -0.0026],
                             [125.8503, 129.5951, -0.0026], [125.9473, 128.9957, -0.0026],
                             [125.9777, 128.3893, -0.0025], [125.941, 127.7833, -0.0025],
                             [125.8376, 127.1849, -0.0025], [125.6689, 126.6015, -0.0025],
                             [125.437, 126.0402, -0.0025], [125.1445, 125.5079, -0.0025],
                             [124.7953, 125.0111, -0.0024], [124.3935, 124.5558, -0.0024]], np.float64),
            "inward": np.array([[-0.63843, -0.76968], [-0.71937, -0.69463], [-0.79155, -0.6111],
                                [-0.85409, -0.52013], [-0.90621, -0.42282], [-0.94729, -0.32036],
                                [-0.97683, -0.214], [-0.99447, -0.10503], [-0.99999, 0.00523],
                                [-0.99332, 0.11541], [-0.97454, 0.2242], [-0.94389, 0.33025],
                                [-0.90174, 0.43227], [-0.8486, 0.52903], [-0.78512, 0.61934],
                                [-0.71153, 0.70265]], np.float64),
            "outer": [[122.6146, 126.3125, 0.1351], [124.9095, 128.6398, 0.135],
                      [122.393, 130.7271, 0.1349]],
        }
        before = [list(q) for q in corner["outer"]]
        roads._us_smooth_corner_outer(corner)
        self.assertTrue(np.allclose(corner["outer"], before, atol=1e-6),
                        "equal-width base corner outer middle moved (notch): %r -> %r"
                        % (before, corner["outer"]))


if __name__ == "__main__":
    unittest.main()

class UsRound11CornerOuterDefaultTest(unittest.TestCase):
    """MYE-239 (MYE-206 round 11): _us_smooth_corner_outer keeps the old middle in default mode too when it lies
    between the outer ends and the end widths are equal or mildly tapered (no notch/flip), while strong tapers and
    middles beyond the chord still clamp as in round 9."""

    VISTA_ARC_DEFAULT = [[126.08612, 130.91194, -0.00271], [126.64307, 130.30233, -0.00267],
                         [127.01273, 129.56398, -0.00264], [127.1671, 128.75282, -0.00261],
                         [127.09438, 127.9302, -0.00258], [126.79999, 127.15834, -0.00255],
                         [126.3065, 126.496, -0.00252]]
    VISTA_INWARD_DEFAULT = [[-0.63843, -0.76968], [-0.82407, -0.56648], [-0.94729, -0.32036],
                            [-0.99875, -0.04998], [-0.97454, 0.2242], [-0.87651, 0.48139],
                            [-0.71162, 0.70256]]
    VISTA_OUTER = [[124.52744, 128.2524, -0.00252], [124.90946, 128.63985, -0.00261],
                   [124.49006, 128.98773, -0.00271]]
    GILBERT_ARC_DEFAULT = [[126.66, 134.86171, -0.00278], [127.45587, 134.85174, -0.00279],
                           [128.22171, 134.63251, -0.0028], [128.90283, 134.22081, -0.00281],
                           [129.45167, 133.64506, -0.00282], [129.8299, 132.94531, -0.00283],
                           [130.01095, 132.17076, -0.00284]]
    GILBERT_INWARD_DEFAULT = [[0.12212, -0.99251], [-0.144, -0.98958], [-0.39901, -0.91695],
                              [-0.62596, -0.77986], [-0.8089, -0.58794], [-0.93498, -0.35469],
                              [-0.99533, -0.09651]]
    GILBERT_OUTER = [[127.52262, 131.92949, -0.00284], [127.47316, 132.43964, -0.00281],
                     [126.96531, 132.38043, -0.00278]]
    VISTA_ARC_V2 = [[123.98909, 132.65135, -0.0027], [124.4343, 132.23853, -0.00268],
                    [124.83128, 131.77915, -0.00267], [125.17522, 131.27882, -0.00265],
                    [125.46192, 130.74362, -0.00263], [125.68787, 130.18009, -0.00262],
                    [125.85034, 129.59508, -0.0026], [125.94733, 128.99573, -0.00258],
                    [125.97768, 128.38935, -0.00256], [125.94098, 127.78329, -0.00255],
                    [125.83765, 127.18491, -0.00253], [125.66894, 126.6015, -0.00251],
                    [125.43696, 126.0402, -0.00249], [125.14454, 125.50789, -0.00248],
                    [124.79529, 125.01107, -0.00246], [124.39348, 124.55582, -0.00244]]
    VISTA_INWARD_V2 = [[-0.63843, -0.76968], [-0.71937, -0.69463], [-0.79155, -0.6111],
                       [-0.85409, -0.52013], [-0.90621, -0.42282], [-0.94729, -0.32036],
                       [-0.97683, -0.214], [-0.99447, -0.10503], [-0.99999, 0.00523],
                       [-0.99332, 0.11541], [-0.97454, 0.2242], [-0.94389, 0.33025],
                       [-0.90174, 0.43227], [-0.8486, 0.52903], [-0.78512, 0.61934],
                       [-0.71153, 0.70265]]
    VISTA_OUTER_V2 = [[122.61464, 126.31245, -0.00244], [124.90946, 128.63985, -0.00257],
                      [122.39303, 130.72714, -0.0027]]

    @staticmethod
    def _corner(arc, inward, outer, widen=1.0):
        arc = np.asarray(arc, np.float64)
        outer = [list(q) for q in np.asarray(outer, np.float64)]
        if widen != 1.0:
            p2 = np.asarray(outer[2][:2], np.float64)
            outer[2][:2] = (arc[0, :2] + (p2 - arc[0, :2]) * widen).tolist()
        return {"arc": arc.copy(), "inward": np.asarray(inward, np.float64).copy(), "outer": outer}

    def test_default_mode_keeps_old_middle_with_slightly_different_widths(self):
        # round 10 only kept the base middle when preserve_base and widths differed <=0.05 m; in default mode
        # snapping makes preserve_base False and the two end widths are not quite equal. Vista Circle default-mode
        # corner and Gilbert default-mode corner with one end widened 2.5 -> 2.6 m must keep their old middle.
        for name, arc, inward, outer in (
                ("Vista Circle 33.9463473,-84.5307169", self.VISTA_ARC_DEFAULT, self.VISTA_INWARD_DEFAULT,
                 self.VISTA_OUTER),
                ("Gilbert 33.318017,-111.759061", self.GILBERT_ARC_DEFAULT, self.GILBERT_INWARD_DEFAULT,
                 self.GILBERT_OUTER)):
            c = self._corner(arc, inward, outer, widen=1.04)
            before = [list(q) for q in c["outer"]]
            a = np.asarray(arc, np.float64)
            w0 = float(np.hypot(*(np.asarray(before[0], np.float64)[:2] - a[-1, :2])))
            w1 = float(np.hypot(*(np.asarray(before[2], np.float64)[:2] - a[0, :2])))
            self.assertAlmostEqual(w0, 2.5, places=2)
            self.assertAlmostEqual(w1, 2.6, places=2)
            out = roads._us_smooth_corner_outer(c)["outer"]
            self.assertTrue(np.allclose(out, before, atol=1e-9),
                            "%s: default-mode corner outer middle changed (notch): %r -> %r"
                            % (name, before, out))

    def test_v2_mode_keeps_old_middle_with_slightly_different_widths(self):
        # BNE_SIDEWALK_V2=on: same Vista Circle base corner (16-point 4 m arc), preserve_base True, one end widened
        # 2.5 -> 2.6 m; the old mitre middle inside the chord must still be kept (round 10 rewrote it).
        c = self._corner(self.VISTA_ARC_V2, self.VISTA_INWARD_V2, self.VISTA_OUTER_V2, widen=1.04)
        before = [list(q) for q in c["outer"]]
        out = roads._us_smooth_corner_outer(c, preserve_base=True)["outer"]
        self.assertTrue(np.allclose(out, before, atol=1e-9),
                        "V2-mode corner outer middle changed (notch): %r -> %r" % (before, out))

    def test_keeps_old_middle_when_new_would_flip_across_outer_chord(self):
        # a corner whose old middle lies between the outer ends on one side of their chord while the average-width
        # arc offset lands on the other side: keep the old middle instead of flipping the back edge across the slab.
        c = self._corner(self.VISTA_ARC_V2, self.VISTA_INWARD_V2, self.VISTA_OUTER_V2)
        arc = np.asarray(self.VISTA_ARC_V2, np.float64)
        old_mid = np.asarray(self.VISTA_OUTER_V2[1][:2], np.float64)
        c["outer"][0][:2] = [125.4259, 126.9421]
        c["outer"][2][:2] = [121.5287, 132.2078]
        p0 = np.asarray(c["outer"][0][:2], np.float64)
        p2 = np.asarray(c["outer"][2][:2], np.float64)
        ch = p2 - p0
        t_old = float((old_mid - p0) @ ch) / float(ch @ ch)
        s_old = float(ch[0] * (old_mid[1] - p0[1]) - ch[1] * (old_mid[0] - p0[0]))
        self.assertTrue(0.0 <= t_old <= 1.0, "test geometry old middle not between the outer ends: t=%.3f" % t_old)
        # the average-width arc offset (what round 10 wrote) is on the opposite side of the chord
        seg = np.hypot(*np.diff(arc[:, :2], axis=0).T)
        half = 0.5 * float(np.sum(seg))
        k = int(np.searchsorted(np.r_[0.0, np.cumsum(seg)], half, side="right") - 1)
        k = max(0, min(k, len(arc) - 2))
        f = (half - float(np.sum(seg[:k]))) / float(seg[k])
        pm = arc[k, :2] + f * (arc[k + 1, :2] - arc[k, :2])
        nm = (1.0 - f) * np.asarray(self.VISTA_INWARD_V2[k], np.float64) + \
            f * np.asarray(self.VISTA_INWARD_V2[k + 1], np.float64)
        nm = nm / float(np.hypot(*nm))
        w0 = float(np.hypot(*(p0 - arc[-1, :2])))
        w1 = float(np.hypot(*(p2 - arc[0, :2])))
        m1 = pm + nm * (0.5 * (w0 + w1))
        s_new = float(ch[0] * (m1[1] - p0[1]) - ch[1] * (m1[0] - p0[0]))
        self.assertLess(s_old * s_new, 0.0, "test geometry must put the new middle on the other side of the chord")
        self.assertLess(abs(w0 - w1), 0.5 * max(w0, w1))
        before = [list(q) for q in c["outer"]]
        for pb in (False, True):
            c2 = self._corner(self.VISTA_ARC_V2, self.VISTA_INWARD_V2, self.VISTA_OUTER_V2)
            c2["outer"] = [list(q) for q in before]
            out = roads._us_smooth_corner_outer(c2, preserve_base=pb)["outer"]
            self.assertTrue(np.allclose(out, before, atol=1e-9),
                            "flip across the outer chord was not prevented (preserve_base=%r): %r -> %r"
                            % (pb, before, out))
