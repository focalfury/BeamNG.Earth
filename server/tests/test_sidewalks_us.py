"""US sidewalks: a standalone footway=sidewalk way beside a `sidewalk=separate` carriageway is drawn at its own
geometry and restores the carriageway's junction corners/crosswalks (sidewalk_diagnosis §5/§6; the Naperville
"Sidewalks missing" report). The European path (europewalks.mapped_walks, BNE_EU_ROAD_DETAILS) is untouched."""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import europewalks  # noqa: E402
import geodesy  # noqa: E402
import mapgeom  # noqa: E402
import roads  # noqa: E402
import surface  # noqa: E402
import test_roads  # noqa: E402

LAT, LON = test_roads.LAT, test_roads.LON

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "sidewalks_us_naperville.json"
CORNER_OFFSET_M = 256.0     # place a corner's junction at the middle of tile (0, 0), so its ways are all near it


def town(lat, lon):
    return np.ones(np.shape(lat), bool)


def corner_features(data, corner):
    """mapgeom.Features of one corner's real OSM ways (the saved fixture; not fetched live). Each way's class is
    its highway value; sidewalk / footway / name tags ride in the attrs roads.road_specs and
    europewalks.sidewalk_lines read."""
    ways = data[corner]["ways"]
    ids, classes, coords = [], [], []
    part_off, ring_off, coord_off = [0], [0], [0]
    osm_sidewalk, osm_footway, names = [], [], []
    for w in ways:
        tags = w["tags"]
        ids.append(w["id"])
        classes.append(w["highway"])
        osm_sidewalk.append(tags.get("sidewalk", ""))
        osm_footway.append(tags.get("footway", ""))
        names.append(tags.get("name", ""))
        for lat, lon in w["coords"]:
            coords.append((lon, lat))
        coord_off.append(len(coords))
        ring_off.append(len(coord_off) - 1)
        part_off.append(len(ring_off) - 1)
    n = len(ids)
    return mapgeom.Features(
        layer="roads", ids=np.array(ids), kind=np.full(n, mapgeom.LINE, np.uint8),
        part_off=np.array(part_off, np.int64), ring_off=np.array(ring_off, np.int64),
        coord_off=np.array(coord_off, np.int64), lonlat=np.array(coords, np.float64),
        attrs={"class": np.array(classes), "subtype": np.array(["road"] * n),
               "osm_sidewalk": np.array(osm_sidewalk), "osm_footway": np.array(osm_footway),
               "name": np.array(names)}, rules={})


def corner_frame(data, corner):
    """An EnuFrame with the corner's junction at (CORNER_OFFSET_M, CORNER_OFFSET_M) of tile (0, 0)."""
    lat, lon = data[corner]["lat"], data[corner]["lon"]
    dlat = CORNER_OFFSET_M / test_roads.M_LAT
    dlon = CORNER_OFFSET_M / (test_roads.M_LAT * np.cos(np.radians(lat)))
    return geodesy.EnuFrame(lat - dlat, lon - dlon)


class SidewalksUsTest(unittest.TestCase):
    def build(self, feats):
        walks, park, carriageways = [], [], []
        roads.build_tile(geodesy.EnuFrame(LAT, LON), 0, 0, [feats], test_roads.flat, urban_fn=town,
                         walks=walks, park=park, roads_out=carriageways, left_hand=True)
        return walks, carriageways

    @staticmethod
    def spec_of(carriageways, fid):
        return next(sp for f, sp, _p, _l in carriageways if f == fid)

    def test_us_mapped_footway_associates_and_emits_mapped_geometry(self):
        feats = test_roads.features([[(20, 100), (175, 100)], [(20, 103), (175, 103)]],
                                    ["residential", "footway"], surfaces=[(1, "concrete")],
                                    widths=[(0, 4.), (1, 1.5)])
        feats.attrs["osm_sidewalk"] = np.array(["separate", ""])
        feats.attrs["osm_footway"] = np.array(["", "sidewalk"])
        walks, carriageways = self.build(feats)
        spec = self.spec_of(carriageways, "id000")
        self.assertTrue(roads.has_sidewalks(spec), "the carriageway gets the mapped sidewalk's side")
        self.assertEqual(roads.walk_sides(spec), (1,))
        road = next(pts for f, _sp, pts, _l in carriageways if f == "id000")
        beside = [w for w in walks if w.get("mapped") and w.get("fid") == "id001"]
        self.assertTrue(beside, "the mapped footway line is drawn")
        for w in beside:
            self.assertAlmostEqual(float(w["w"]), 1.5)
            self.assertEqual(w["surface"], "concrete")
            gap = float(np.median(w["pts"][:, 1])) - float(np.median(road[:, 1]))
            self.assertAlmostEqual(gap, 3.0, delta=0.2, msg="on the mapped line, not a centreline offset")

    def test_us_mapped_footway_dedupes(self):
        feats = test_roads.features([[(20, 100), (175, 100)], [(20, 103), (175, 103)]],
                                    ["residential", "footway"], surfaces=[(1, "concrete")],
                                    widths=[(0, 4.), (1, 1.5)])
        feats.attrs["osm_sidewalk"] = np.array(["separate", ""])
        feats.attrs["osm_footway"] = np.array(["", "sidewalk"])
        walks, _c = self.build(feats)
        side = [w for w in walks if w.get("side") == 1 and not w.get("median")
                and not w.get("kerb") and "pts" in w]
        self.assertEqual(len(side), 1, "the mapped line replaces the inferred centreline walk")
        self.assertTrue(side[0].get("mapped"))

    def test_us_mapped_footway_far_is_standalone(self):
        feats = test_roads.features([[(20, 100), (175, 100)], [(20, 130), (175, 130)]],
                                    ["residential", "footway"], surfaces=[(1, "concrete")], widths=[(1, 1.5)])
        feats.attrs["osm_sidewalk"] = np.array(["separate", ""])
        feats.attrs["osm_footway"] = np.array(["", "sidewalk"])
        walks, carriageways = self.build(feats)
        self.assertFalse(roads.has_sidewalks(self.spec_of(carriageways, "id000")),
                         "beyond ASSOC_M: no curb is forced on the carriageway")
        self.assertTrue([w for w in walks if w.get("mapped")], "the far footway is still drawn standalone")

    def test_us_mapped_footway_ambiguous_not_attached(self):
        feats = test_roads.features([[(20, 100), (175, 100)], [(20, 106), (175, 106)], [(20, 103), (175, 103)]],
                                    ["residential", "residential", "footway"],
                                    surfaces=[(2, "concrete")], widths=[(0, 4.), (1, 4.), (2, 1.5)])
        feats.attrs["osm_sidewalk"] = np.array(["separate", "separate", ""])
        feats.attrs["osm_footway"] = np.array(["", "", "sidewalk"])
        walks, carriageways = self.build(feats)
        for fid in ("id000", "id001"):
            self.assertFalse(roads.has_sidewalks(self.spec_of(carriageways, fid)),
                             "two unnamed parallel roads within ASSOC_M: ambiguous, neither attached")
        self.assertTrue([w for w in walks if w.get("mapped")], "the ambiguous footway is still drawn standalone")

    def test_us_sidewalk_restores_junction_crosswalks(self):
        feats = test_roads.features([[(0, 100), (100, 100), (200, 100)], [(20, 103), (175, 103)],
                                     [(100, 60), (100, 100), (100, 140)]],
                                    ["residential", "footway", "residential"],
                                    surfaces=[(1, "concrete")], widths=[(0, 4.), (1, 1.5), (2, 4.)])
        feats.attrs["osm_sidewalk"] = np.array(["separate", "", ""])
        feats.attrs["osm_footway"] = np.array(["", "sidewalk", ""])
        walks, carriageways = self.build(feats)
        self.assertTrue(roads.has_sidewalks(self.spec_of(carriageways, "id000")))
        self.assertTrue(any("corner" in w for w in walks),
                        "the attached sidewalk restores the junction's corners/crosswalks")

    def test_us_mapped_footway_name_match_wins(self):
        """§2.2 rule 4: two equidistant parallel carriageways within ASSOC_M; the footway's exact non-empty name
        matches exactly one of them, so it is chosen even though the margin rule (rule 5) would call it ambiguous."""
        feats = test_roads.features([[(20, 100), (175, 100)], [(20, 106), (175, 106)], [(20, 103), (175, 103)]],
                                    ["residential", "residential", "footway"],
                                    surfaces=[(2, "concrete")], widths=[(0, 4.), (1, 4.), (2, 1.5)])
        feats.attrs["osm_sidewalk"] = np.array(["separate", "separate", ""])
        feats.attrs["osm_footway"] = np.array(["", "", "sidewalk"])
        feats.attrs["name"] = np.array(["Champion Road", "Other Road", "Champion Road"])
        walks, carriageways = self.build(feats)
        self.assertTrue(roads.has_sidewalks(self.spec_of(carriageways, "id000")),
                        "the footway attaches to the carriageway of the same name")
        self.assertFalse(roads.has_sidewalks(self.spec_of(carriageways, "id001")),
                         "the other equidistant carriageway is not touched")
        self.assertTrue([w for w in walks if w.get("mapped") and w.get("fid") == "id002"])

    def test_us_mapped_footway_junction_clearance_ambiguous(self):
        """§2.2 rule 6: a footway whose nearest sample lies within JUNCTION_CLEAR_M of a >= 3-arm node is
        treated as AMBIGUOUS — drawn standalone, with no carriageway attached — even though the margin rule
        (rule 5) alone would attach it to the nearer road."""
        feats = test_roads.features([[(0, 100), (100, 100), (200, 100)], [(100, 100), (100, 200)],
                                     [(100, 103), (140, 104)]],
                                    ["residential", "residential", "footway"],
                                    surfaces=[(2, "concrete")], widths=[(0, 4.), (1, 4.), (2, 1.5)])
        feats.attrs["osm_sidewalk"] = np.array(["separate", "separate", ""])
        feats.attrs["osm_footway"] = np.array(["", "", "sidewalk"])
        walks, carriageways = self.build(feats)
        self.assertFalse(roads.has_sidewalks(self.spec_of(carriageways, "id000")),
                         "within JUNCTION_CLEAR_M of the T-junction: ambiguous, the road is not attached")
        self.assertFalse(roads.has_sidewalks(self.spec_of(carriageways, "id001")))
        self.assertTrue([w for w in walks if w.get("mapped")], "the footway is still drawn standalone")

    def test_us_named_footway_junction_clearance_ambiguous(self):
        """§2.2 rule 6 applies to a uniquely name-matched footway too (review fix 1): even though the footway's
        name matches id000 exactly, its nearest sample lies within JUNCTION_CLEAR_M of the >= 3-arm node, so it
        is AMBIGUOUS — drawn standalone with neither carriageway attached."""
        feats = test_roads.features([[(0, 100), (100, 100), (200, 100)], [(100, 100), (100, 200)],
                                     [(100, 103), (140, 104)]],
                                    ["residential", "residential", "footway"],
                                    surfaces=[(2, "concrete")], widths=[(0, 4.), (1, 4.), (2, 1.5)])
        feats.attrs["osm_sidewalk"] = np.array(["separate", "separate", ""])
        feats.attrs["osm_footway"] = np.array(["", "", "sidewalk"])
        feats.attrs["name"] = np.array(["Champion Road", "Other Road", "Champion Road"])
        walks, carriageways = self.build(feats)
        self.assertFalse(roads.has_sidewalks(self.spec_of(carriageways, "id000")),
                         "a name match inside JUNCTION_CLEAR_M is still ambiguous")
        self.assertFalse(roads.has_sidewalks(self.spec_of(carriageways, "id001")))
        self.assertTrue([w for w in walks if w.get("mapped")], "the footway is still drawn standalone")

    def test_us_nonparallel_name_match_falls_back(self):
        """§2.2 rules 2/4 (review fix 2): the footway's name matches id000, but id000 is not parallel to the
        footway, so the name match is rejected and the footway falls back to the best eligible fit — the nearer,
        parallel id001 — instead of being left standalone."""
        feats = test_roads.features([[(105, 118), (105, 130)], [(100, 100), (110, 100)],
                                     [(100, 103), (110, 103)]],
                                    ["residential", "residential", "footway"],
                                    surfaces=[(2, "concrete")], widths=[(0, 4.), (1, 4.), (2, 1.5)])
        feats.attrs["osm_sidewalk"] = np.array(["separate", "separate", ""])
        feats.attrs["osm_footway"] = np.array(["", "", "sidewalk"])
        feats.attrs["name"] = np.array(["Champion Road", "Other Road", "Champion Road"])
        walks, carriageways = self.build(feats)
        self.assertTrue(roads.has_sidewalks(self.spec_of(carriageways, "id001")),
                        "the non-parallel name match is rejected; the parallel fit id001 attaches")
        self.assertFalse(roads.has_sidewalks(self.spec_of(carriageways, "id000")),
                         "the non-parallel same-named road is not attached")
        self.assertTrue([w for w in walks if w.get("mapped") and w.get("fid") == "id002"])

    def test_us_mapped_footway_reversed_still_parallel(self):
        """Fix 1: a footway drawn opposite to its road (about 180 deg) is anti-parallel, not non-parallel. The
        basic association case with the footway's points reversed still attaches and draws its mapped line."""
        feats = test_roads.features([[(20, 100), (175, 100)], [(175, 103), (20, 103)]],
                                    ["residential", "footway"], surfaces=[(1, "concrete")],
                                    widths=[(0, 4.), (1, 1.5)])
        feats.attrs["osm_sidewalk"] = np.array(["separate", ""])
        feats.attrs["osm_footway"] = np.array(["", "sidewalk"])
        walks, carriageways = self.build(feats)
        spec = self.spec_of(carriageways, "id000")
        self.assertTrue(roads.has_sidewalks(spec), "the anti-parallel footway is parallel after all")
        self.assertEqual(roads.walk_sides(spec), (1,))
        self.assertTrue([w for w in walks if w.get("mapped") and w.get("fid") == "id001"],
                        "the reversed footway's mapped line is still drawn")

    def test_us_mapped_footway_entering_a_carriageway_is_trimmed(self):
        """Fix 2: the lines attach_mapped_footways returns are trimmed outside the carriageways' clearance (as the
        European path does): a footway crossing a road is not drawn inside the road's width."""
        feats = test_roads.features([[(0, 100), (180, 100)], [(50, 88), (50, 112)]],
                                    ["residential", "footway"], surfaces=[(1, "concrete")],
                                    widths=[(0, 6.), (1, 1.5)])
        feats.attrs["osm_sidewalk"] = np.array(["separate", ""])
        feats.attrs["osm_footway"] = np.array(["", "sidewalk"])
        walks, carriageways = self.build(feats)
        road = next(np.asarray(pts, np.float64) for f, sp, pts, _ in carriageways if f == "id000")
        half = self.spec_of(carriageways, "id000").width / 2.
        drawn = [w for w in walks if w.get("mapped") and w.get("fid") == "id001"]
        self.assertTrue(drawn, "the footway's outside pieces are still drawn")
        for w in drawn:
            d = test_roads._seg_dist(np.asarray(w["pts"], np.float64)[:, :2], road[:, :2])
            self.assertGreaterEqual(float(d.min()), half - 0.05, "no drawn point lies inside the road's width")

    def test_us_path_is_outside_europe_only(self):
        """Fix 3: the new path runs only where europewalks.country_for is None: a footway at a European location
        with BNE_EU_ROAD_DETAILS off is not attached, so the European default is unchanged."""
        feats = test_roads.features([[(20, 100), (175, 100)], [(20, 103), (175, 103)]],
                                    ["residential", "footway"], surfaces=[(1, "concrete")],
                                    widths=[(0, 6.), (1, 1.5)])
        feats.attrs["osm_sidewalk"] = np.array(["separate", ""])
        feats.attrs["osm_footway"] = np.array(["", "sidewalk"])
        with mock.patch.dict(os.environ, {"BNE_EU_ROAD_DETAILS": "off"}), \
                mock.patch.object(europewalks, "country_for", lambda lon, lat: "FR"):
            walks, carriageways = self.build(feats)
        self.assertFalse(roads.has_sidewalks(self.spec_of(carriageways, "id000")),
                         "a European tile is left to the European path")
        self.assertFalse([w for w in walks if w.get("mapped")], "no US mapped footway is drawn in Europe")

    def test_us_mapped_footway_inside_road_clearance_keeps_a_sidewalk(self):
        """A footway mapped inside its carriageway's clearance is attached (its side is inferred), then the
        carriageway trim cuts the footway away entirely. That side must still get a sidewalk — from the trimmed
        footway or a generated one — never nothing."""
        feats = test_roads.features([[(20, 100), (175, 100)], [(20, 100.5), (175, 100.5)]],
                                    ["residential", "footway"], surfaces=[(1, "concrete")],
                                    widths=[(0, 6.), (1, 1.5)])
        feats.attrs["osm_sidewalk"] = np.array(["separate", ""])
        feats.attrs["osm_footway"] = np.array(["", "sidewalk"])
        walks, carriageways = self.build(feats)
        spec = self.spec_of(carriageways, "id000")
        self.assertTrue(roads.has_sidewalks(spec), "the footway is still associated with the carriageway")
        self.assertEqual(roads.walk_sides(spec), (1,))
        self.assertFalse([w for w in walks if w.get("mapped") and w.get("fid") == "id001"],
                         "the footway inside the carriageway's clearance is trimmed away")
        generated = [w for w in walks if w.get("fid") == "id000" and w.get("side") == 1 and not w.get("median")]
        self.assertTrue(generated, "the side still gets a sidewalk from the generated walk")


class SidewalksUsCornerTest(unittest.TestCase):
    """The two real Naperville corners saved in tests/fixtures/sidewalks_us_naperville.json (MYE-75): the mapped
    footways there must win over the curb sidewalk, keep the kerb and gutter, lie flush (no grass) and join where
    they meet. The ways are the real OSM ones, saved in the repo; nothing is fetched live."""

    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(FIXTURE.read_text())

    def build(self, corner, **kw):
        feats = corner_features(self.data, corner)
        frame = corner_frame(self.data, corner)
        walks, park, carriageways = [], [], []
        chunks = roads.build_tile(frame, 0, 0, [feats], test_roads.flat, urban_fn=town,
                                  walks=walks, park=park, roads_out=carriageways, left_hand=True, **kw)
        return frame, feats, walks, chunks, carriageways

    def test_us_corner_mapped_footway_wins_over_curb_sidewalk(self):
        """Fix 1 (MYE-75): a mapped footway that does not attach to its street (it curves round a corner, or
        the street is also tagged sidewalk=both) still wins over the curb sidewalk: the inferred centreline walk
        on the side it lies on is suppressed. Footways 986506854 and 986506866 are the two on this corner that
        the base association leaves standalone (too close to both roads / not parallel); with the fix they
        suppress the side they lie beside."""
        captured = {}
        original = roads.attach_mapped_footways

        def recording(*args, **kwargs):
            result = original(*args, **kwargs)
            captured["mapped"], captured["attached"], captured["attach_of"] = result
            return result

        with mock.patch.object(roads, "attach_mapped_footways", side_effect=recording):
            self.build("champion")
        attach_of = captured["attach_of"]
        self.assertTrue(captured["mapped"], "the corner has mapped footways")
        for fid in ("986506854", "986506866"):
            self.assertIn(fid, attach_of,
                          "a mapped footway that does not attach still suppresses the curb sidewalk it lies beside")

    def test_us_corner_keeps_kerb_and_gutter(self):
        """Fix 2 (MYE-75): a side whose slab a mapped footway replaces keeps its kerb and gutter. The gutter is
        the GUTTER decal at the carriageway edge; the kerb is a narrow sidewalk run of MAPPED_KERB_W there."""
        _frame, _feats, walks, chunks, _carriageways = self.build("champion")
        materials = {c.get("m") for c in chunks}
        self.assertIn(roads.GUTTER["m"], materials, "the gutter decal stays on the replaced side")
        kerbs = [w for w in walks if w.get("kerb")]
        self.assertTrue(kerbs, "a narrow kerb run stays at the carriageway edge")
        for w in kerbs:
            self.assertAlmostEqual(float(w["w"]), roads.MAPPED_KERB_W)

    def test_us_corner_mapped_footway_flush_joined_and_paved(self):
        """Fix 3 (MYE-75): mapped footways lie flush with the ground (no raised slab with tall dark sides), are
        paved (no grass growing on them), and join where they meet: the corner slab does not cut footway
        986957926 in two."""
        frame, feats, walks, _chunks, _carriageways = self.build("champion")
        mapped = [w for w in walks if w.get("mapped") and "pts" in w]
        self.assertTrue(mapped, "the corner draws mapped footways")
        for w in mapped:
            self.assertEqual(float(w["height"]), 0.0, "a mapped footway lies flush with the ground")
        joined = [w for w in mapped if w.get("fid") == "986957926"]
        self.assertEqual(len(joined), 1, "the footway is joined, not cut in two where it meets the corner")
        # the ground under a mapped footway is painted pavement, not grass: sample the paint on footway 986506856
        way = next(w for w in self.data["champion"]["ways"] if w["id"] == "986506856")
        mid = way["coords"][len(way["coords"]) // 2]
        n, sq = 96, 1.0
        rows = np.arange(n)[:, None]
        cols = np.arange(n)[None, :]
        lat = mid[0] + (n / 2 - rows) * sq / test_roads.M_LAT + np.zeros((1, n))
        lon = mid[1] + (cols - n / 2) * sq / (test_roads.M_LAT * np.cos(np.radians(mid[0]))) + np.zeros((n, 1))
        painted = surface.paint_roads(np.full(lat.shape, surface.GRASS, np.uint8), lat, lon, [feats], sq, town)
        self.assertEqual(int(painted[n // 2, n // 2]), surface.ROAD_MATERIAL["paved"],
                         "the mapped footway's ground is paved, not grass")


if __name__ == "__main__":
    unittest.main()
