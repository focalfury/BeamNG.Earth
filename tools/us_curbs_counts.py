import argparse, json, math, os, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--code', required=True)
ap.add_argument('--cache', required=True)
ap.add_argument('--json', required=True)
ap.add_argument('--offline', action='store_true')
a = ap.parse_args()
sys.path.insert(0, os.path.join(os.path.abspath(a.code), 'server'))
import mapdata, netfetch, mapcells, geodesy, roads, surface, sidewalks, islands

US_KERB_CLASSES = {"residential", "living_street", "unclassified", "tertiary", "secondary", "primary"}

def in_scope(sp, feat, i):
    return (sp.urban and sp.kind == "paved" and not roads.has_median(sp) and not sp.link
            and not roads.limited_access(sp) and not roads.is_ring(feat, i)
            and (sp.cls in US_KERB_CLASSES or (sp.cls == "trunk" and (not sp.oneway or roads._arterial(sp)))))

def tile_center_frame(lat, lon):
    base = geodesy.EnuFrame(lat, lon, 0.0)
    la0, lo0, _ = base.enu_to_geodetic(-128.0, -128.0, 0.0)
    return geodesy.EnuFrame(float(la0), float(lo0), 0.0)

def tile_keys(frame, tx, ty, margin=0):
    return roads.cells_of_tile(frame, tx, ty, roads.OVERLAP + margin)

CITIES = [
    ('yorba-linda', 33.8850, -117.7735, [(-1, 0), (0, 0), (-1, 1), (0, 1), (-1, 2), (0, 2)]),
    ('naperville', 41.762917, -88.144418, [(-1, 0), (0, 0), (-1, 1), (0, 1)]),
]

def junctions_from_rows(rows):
    pts = []
    seen = set()
    for fid, sp, p, lon in rows:
        key = str(fid)
        if key in seen:
            continue
        seen.add(key)
        xy = np.asarray(p, np.float64)[:, :2]
        for q in xy:
            pts.append((float(q[0]), float(q[1]), key))
    buckets = {}
    cell = 4.0
    for x, y, fid in pts:
        buckets.setdefault((int(math.floor(x / cell)), int(math.floor(y / cell))), []).append((x, y, fid))
    nodes = []
    for (i, j), lst in buckets.items():
        near = []
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                near.extend(buckets.get((i + di, j + dj), ()))
        for x, y, fid in lst:
            for x2, y2, f2 in near:
                if f2 != fid and (x2 - x) ** 2 + (y2 - y) ** 2 <= 9.0:
                    nodes.append((0.5 * (x + x2), 0.5 * (y + y2)))
    # dedupe within 3 m
    out = []
    for q in nodes:
        if not any((q[0] - r[0]) ** 2 + (q[1] - r[1]) ** 2 < 9.0 for r in out):
            out.append(q)
    return np.array(out, np.float64) if out else np.zeros((0, 2))

def build_city(name, lat, lon, tiles, md, surf):
    frame = tile_center_frame(lat, lon)
    rows_all, walks_all, chunks_all, boxes = [], [], [], []
    for tx, ty in tiles:
        keys = tile_keys(frame, tx, ty)
        lkeys = tile_keys(frame, tx, ty, margin=220)
        cells = []
        for k in keys:
            try:
                cells.append(md.cell(k, layers=('roads',), kind='demand').layers.get('roads'))
            except Exception:
                cells.append(None)
        for k in lkeys:
            try:
                md.cell(k, layers=('landcover',), kind='demand')
            except Exception:
                pass
        walks = []
        rows = []
        chunks = roads.build_tile(frame, tx, ty, cells, lambda la, lo: np.zeros(np.shape(la)), surf.urban,
                                  walks=walks, roads_out=rows, country='US', left_hand=False)
        box = roads.tile_bbox(tx, ty)
        rows_all.append((tx, ty, box, rows, cells))
        walks_all.append((tx, ty, box, walks))
        chunks_all.append((tx, ty, box, chunks))
    return frame, rows_all, walks_all, chunks_all

def count_city(name, lat, lon, tiles, md, surf):
    t0 = time.time()
    frame, rows_all, walks_all, chunks_all = build_city(name, lat, lon, tiles, md, surf)
    feat_of = {}
    for tx, ty, box, rows, cells in rows_all:
        for f in cells:
            if f is None:
                continue
            for i, fid in enumerate(f.ids.tolist()):
                feat_of[str(fid)] = (f, i)
    # curb polyline points for coverage (densified: runs' curb lines + corner arcs)
    curb_pts = []
    for tx, ty, box, walks in walks_all:
        for w in walks:
            if 'corner' in w:
                arc = np.asarray(w['corner']['arc'], np.float64)[:, :2]
                if len(arc) >= 2:
                    curb_pts.append(roads.densify(np.c_[arc, np.zeros(len(arc))], 0.5)[:, :2])
            elif 'pts' in w:
                curb, _o = sidewalks.run_geometry(np.asarray(w['pts'], np.float64), w['side'], w['w'],
                                                   w.get('end_n') if sidewalks.V2 else None)
                curb_pts.append(roads.densify(np.c_[curb[:, :2], np.zeros(len(curb))], 0.5)[:, :2])
    C = np.concatenate(curb_pts) if curb_pts else np.zeros((0, 2))
    grid = {}
    for x, y in C:
        grid.setdefault((int(math.floor(x / 2.0)), int(math.floor(y / 2.0))), []).append((x, y))
    def near_curb(q, tol=0.35):
        gx, gy = int(math.floor(q[0] / 2.0)), int(math.floor(q[1] / 2.0))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for x, y in grid.get((gx + dx, gy + dy), ()):
                    if (x - q[0]) ** 2 + (y - q[1]) ** 2 <= tol * tol:
                        return True
        return False
    inner_sides = set()
    for tx, ty, box, rows, cells in rows_all:
        try:
            isl = islands.find(rows)
            inner_sides |= set(islands.inner_sides(isl))
        except Exception:
            pass
    total_sides = no_curb = 0
    seen_side = set()
    row_info = []
    in_scope_fids = set()
    for tx, ty, box, rows, cells in rows_all:
        for fid, sp, pts, lon in rows:
            key = str(fid)
            f_i = feat_of.get(key)
            if f_i is None:
                continue
            feat, i = f_i
            if not in_scope(sp, feat, i):
                continue
            in_scope_fids.add(key)
            row_info.append((key, sp, np.asarray(pts, np.float64), lon, feat, i))
    for key, sp, pts, lon, feat, i in row_info:
        xy = pts[:, :2]
        dens = roads.densify(np.c_[xy, np.zeros(len(xy))], 1.0)[:, :2]
        for side in roads.raised_kerb_sides(feat, i):
            if (key, side) in inner_sides:
                continue
            if (key, side) in seen_side:
                continue
            # sample the curb line at w/2 offset (approximate via road normals)
            nrm = sidewalks.normals_2d(dens)
            curb_xy = dens + (side * sp.width / 2.0) * nrm
            samples = []
            for q in curb_xy:
                inside = any((q[0] >= b[0] and q[0] < b[2] and q[1] >= b[1] and q[1] < b[3])
                             for tx, ty, b, rows2, cells2 in rows_all)
                if inside:
                    samples.append(q)
            if len(samples) < 30:
                continue
            seen_side.add((key, side))
            total_sides += 1
            hit = sum(1 for q in samples if near_curb(q))
            if hit < 0.5 * len(samples):
                no_curb += 1
    uniq = {}
    for tx, ty, box, rows, cells in rows_all:
        for fid, sp, pts, lon in rows:
            if str(fid) in in_scope_fids:
                uniq.setdefault(str(fid), pts)
    rows_u = [(fid, None, pts, None) for fid, pts in uniq.items()]
    jnodes = junctions_from_rows(rows_u)
    def near_junction(q):
        if not len(jnodes):
            return False
        return float(np.min(np.hypot(jnodes[:, 0] - q[0], jnodes[:, 1] - q[1]))) <= 15.0
    def on_border(q, box):
        x0, y0, x1, y1 = box
        if q[0] < x0 - 0.6 or q[0] > x1 + 0.6 or q[1] < y0 - 0.6 or q[1] > y1 + 0.6:
            return True
        return min(abs(q[0] - x0), abs(q[0] - x1), abs(q[1] - y0), abs(q[1] - y1)) < 0.6
    curb_ends, gutter_ends = [], []
    for tx, ty, box, walks in walks_all:
        for w in walks:
            if 'corner' in w:
                rs = w['corner'].get('road_sides')
                if not rs or any(str(f) not in in_scope_fids for f, s in rs):
                    continue
                arc = np.asarray(w['corner']['arc'], np.float64)[:, :2]
                ends = [arc[0], arc[-1]]
            elif 'pts' in w:
                if str(w.get('fid')) not in in_scope_fids:
                    continue
                curb, _o = sidewalks.run_geometry(np.asarray(w['pts'], np.float64), w['side'], w['w'],
                                                   w.get('end_n') if sidewalks.V2 else None)
                ends = [curb[0, :2], curb[-1, :2]]
            else:
                continue
            for q in ends:
                if not on_border(q, box):
                    curb_ends.append((q, tx, ty, box))
    for tx, ty, box, chunks in chunks_all:
        for ch in chunks:
            if ch.get('m') != 'gutter1':
                continue
            arr = np.asarray(ch['n'], np.float64)[:, :2]
            for q in (arr[0], arr[-1]):
                if not on_border(q, box):
                    gutter_ends.append((q, tx, ty, box))
    def loose(ends, tol=0.15):
        P = np.array([e[0] for e in ends]) if ends else np.zeros((0, 2))
        cnt = 0
        detail = []
        for i, (q, tx, ty, box) in enumerate(ends):
            if not near_junction(q):
                continue
            if len(P) > 1:
                d = np.hypot(P[:, 0] - q[0], P[:, 1] - q[1])
                d[i] = 1e9
                if float(d.min()) <= tol:
                    continue
            cnt += 1
            detail.append([round(float(q[0]), 2), round(float(q[1]), 2)])
        return cnt, detail[:10]
    curb_loose, curb_det = loose(curb_ends)
    gutter_loose, gutter_det = loose(gutter_ends)
    res = {'city': name, 'tiles': tiles, 'junction_nodes': int(len(jnodes)),
           'in_scope_sides': total_sides, 'sides_no_curb': no_curb,
           'curb_ends_compared': len(curb_ends), 'loose_curb_ends_at_corners': curb_loose,
           'gutter_ends_compared': len(gutter_ends), 'loose_gutter_ends_at_corners': gutter_loose,
           'curb_loose_sample': curb_det, 'gutter_loose_sample': gutter_det,
           'seconds': round(time.time() - t0, 1)}
    print(json.dumps(res), flush=True)
    return res

def main():
    cache = os.path.abspath(a.cache)
    os.makedirs(cache, exist_ok=True)
    f = netfetch.Fetcher(stats_dir=os.path.join(cache, 'netstats'), offline=a.offline)
    md = mapdata.MapData(cache, f)
    surf = surface.Surface(md)
    out = {'release': None, 'osm_tags_build': None, 'v2': sidewalks.V2, 'cities': []}
    try:
        import overture
        out['release'] = overture.effective()
    except Exception:
        pass
    try:
        out['osm_tags_build'] = md.osm_tags_build()
    except Exception:
        pass
    try:
        for name, lat, lon, tiles in CITIES:
            out['cities'].append(count_city(name, lat, lon, tiles, md, surf))
    finally:
        try: surf.close()
        except Exception: pass
        md.close(); f.close()
    with open(a.json, 'w') as fh:
        json.dump(out, fh, indent=1)
    print('WROTE', a.json)
main()
