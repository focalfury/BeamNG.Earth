import argparse, json, math, os, re, sys, time
import xml.etree.ElementTree as ET
import urllib.request
import datetime
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--code', required=True)
ap.add_argument('--cache', required=True)
ap.add_argument('--json', required=True)
ap.add_argument('--offline', action='store_true')
ap.add_argument('--live-tags', action='store_true')
ap.add_argument('--live-osm-xml', default=None)
ap.add_argument('--live-osm-fetched-utc', default=None)
ap.add_argument('--live-osm-bbox', default='-117.778,33.882,-117.770,33.891')
ap.add_argument('--only', default=None, help='comma-separated city names to run (default all)')
ap.add_argument('--compare-base-json', default=None, help='base-run JSON to add base-vs-head city-wide/spot comparison')
a = ap.parse_args()
sys.path.insert(0, os.path.join(os.path.abspath(a.code), 'server'))
import mapdata, netfetch, mapcells, geodesy, roads, surface, sidewalks, islands

US_KERB_CLASSES = {"residential", "living_street", "unclassified", "tertiary", "secondary", "primary"}

def in_scope(sp, feat, i):
    return (sp.urban and sp.kind == "paved" and not roads.has_median(sp) and not sp.link
            and not roads.limited_access(sp) and not roads.is_ring(feat, i)
            and (sp.cls in US_KERB_CLASSES or (sp.cls == "trunk" and (not sp.oneway or roads._arterial(sp)))))

LIVE_TAG_ATTRS = {
    'sidewalk': 'osm_sidewalk', 'sidewalk:left': 'osm_sidewalk_left', 'sidewalk:right': 'osm_sidewalk_right',
    'sidewalk:both': 'osm_sidewalk_both', 'kerb': 'osm_kerb', 'kerb:left': 'osm_kerb_left',
    'kerb:right': 'osm_kerb_right', 'kerb:both': 'osm_kerb_both',
}

def load_live_ways(path=None, bbox=None):
    """{way id: {version, timestamp, changeset, tags}} + provenance from the OSM API map response."""
    import hashlib
    box = bbox or a.live_osm_bbox
    if path:
        with open(path, 'rb') as fh:
            data = fh.read()
        src = {'xml': os.path.abspath(path), 'file': os.path.basename(path), 'bbox': box}
        if a.live_osm_fetched_utc:
            src['fetched_utc'] = a.live_osm_fetched_utc
        else:
            src['fetched_utc'] = datetime.datetime.fromtimestamp(os.path.getmtime(path), datetime.timezone.utc).isoformat()
        src['url'] = 'https://api.openstreetmap.org/api/0.6/map?bbox=' + box
        src['bytes'] = len(data)
        src['sha256'] = hashlib.sha256(data).hexdigest()
    else:
        src = {'url': 'https://api.openstreetmap.org/api/0.6/map?bbox=' + box, 'bbox': box}
        src['fetched_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        req = urllib.request.Request(src['url'], headers={'User-Agent': 'BeamNG.Earth us_curbs_counts (MYE-231)'})
        with urllib.request.urlopen(req, timeout=180) as r:
            data = r.read()
        src['bytes'] = len(data)
        src['sha256'] = hashlib.sha256(data).hexdigest()
    root = ET.fromstring(data)
    ways = {}
    for w in root.findall('way'):
        tags = {t.attrib['k']: t.attrib['v'] for t in w.findall('tag')}
        ways[w.attrib['id']] = {'version': int(w.attrib['version']), 'timestamp': w.attrib.get('timestamp'),
                                'changeset': w.attrib.get('changeset'), 'tags': tags}
    src['ways_in_bbox'] = len(ways)
    return ways, src

def feat_way_ids(feat, i):
    ids = set()
    for key in ('lane_osm_way',):
        col = feat.attrs.get(key)
        if col is not None:
            v = str(col[i]).strip()
            if v and v.lower() not in ('nan', 'none'):
                for part in re.split(r'[;,]', v):
                    part = part.strip()
                    if part.isdigit():
                        ids.add(part)
    col = feat.attrs.get('src_record')
    if col is not None:
        for m in re.finditer(r'\bw(\d+)@', str(col[i])):
            ids.add(m.group(1))
    return ids

def overlay_live(ways, feats_list, applied, seen_feats):
    """Overlay live OSM sidewalk/kerb tags onto cached Overture features matched by lane_osm_way / src_record."""
    for feat in feats_list:
        if feat is None or not len(feat) or id(feat) in seen_feats:
            continue
        seen_feats.add(id(feat))
        match = []
        for i in range(len(feat)):
            hit = sorted(feat_way_ids(feat, i) & set(ways))
            match.append(hit[0] if hit else None)
        if not any(match):
            continue
        n = len(feat)
        vals = {attr: [''] * n for attr in LIVE_TAG_ATTRS.values()}
        old = {}
        for attr in LIVE_TAG_ATTRS.values():
            col = feat.attrs.get(attr)
            old[attr] = [str(col[i]).strip() if col is not None and i < len(col) and col[i] is not None else '' for i in range(n)]
        for i, wid in enumerate(match):
            if wid is None:
                continue
            tags = ways[wid]['tags']
            used = {}
            for tag, attr in LIVE_TAG_ATTRS.items():
                v = tags.get(tag, '')
                vals[attr][i] = v
                if v:
                    used[tag] = v
            if not used:
                continue
            rec = applied.setdefault(wid, {
                'version': ways[wid]['version'], 'timestamp': ways[wid]['timestamp'],
                'changeset': ways[wid]['changeset'], 'tags': used, 'features': 0,
                'replaced': {k: sorted(set(old[k][i] for i in range(n) if match[i] == wid and old[k][i])) for k in
                             ('osm_sidewalk', 'osm_sidewalk_left', 'osm_sidewalk_right') if
                             any(old[k][i] for i in range(n) if match[i] == wid)},
            })
            rec['features'] += 1
        for attr, arr in vals.items():
            feat.attrs[attr] = np.array(arr, object)

def tile_center_frame(lat, lon):
    base = geodesy.EnuFrame(lat, lon, 0.0)
    la0, lo0, _ = base.enu_to_geodetic(-128.0, -128.0, 0.0)
    return geodesy.EnuFrame(float(la0), float(lo0), 0.0)

def tile_keys(frame, tx, ty, margin=0):
    return roads.cells_of_tile(frame, tx, ty, roads.OVERLAP + margin)

CITIES = [
    ('yorba-linda', 33.8850, -117.7735, [(-1, -1), (0, -1), (-1, 0), (0, 0), (-1, 1), (0, 1), (-1, 2), (0, 2)]),
    ('yorba-village-center', 33.889539, -117.776904, [(0, 0)]),
    ('naperville', 41.762917, -88.144418, [(-1, 0), (0, 0), (-1, 1), (0, 1)]),
    ('naperville-modaff', 41.74875, -88.14774, [(-1, -1), (0, -1), (-1, 0), (0, 0), (-1, 1), (0, 1)]),
    ('portland', 45.5250, -122.6760, [(-1, 0), (0, 0), (-1, 1), (0, 1), (1, 1), (0, -1), (1, -1), (1, 0)]),
    ('seattle', 47.6563, -122.3193, [(-1, -1), (-1, 0), (0, -1), (0, 0),
                                     (1, 0), (1, 1), (0, 1), (2, 1)]),
    ('phoenix', 33.497820, -112.102086, [(0, 0)]),
]

PAVE_CLASSES = {"residential", "living_street", "unclassified", "tertiary", "secondary", "primary", "trunk"}

# MYE-225 reported pavement-intrusion / double-curb / bend spots for the per-spot counts.
ROUND4_SPOTS = [
    ('Paseo de Las Palomas at Avenida El Cid / Via Azafran A', 33.88292, -117.77446),
    ('Paseo de Las Palomas at Avenida El Cid / Via Azafran B', 33.88309, -117.77432),
    ('Via Azafran at Via Belleza', 33.88475, -117.77432),
    ('Via Brumosa at Via Azafran (west side)', 33.885452, -117.774387),
    ('Via Brumosa at Via Del Palmar', 33.887897, -117.773737),
    ('Camino De Los Cantos at Via Ventosa', 33.889437, -117.772678),
    ('Village Center Dr (33.889539,-117.776904)', 33.889539, -117.776904),
    ('Portland Ankeny narrow street A', 45.524401, -122.678514),
    ('Portland Ankeny narrow street B', 45.524509, -122.678518),
    ('Portland SW Ankeny at SW 4th', 45.522553, -122.674011),
    ('Portland NW 4th / NW Hoyt gutter end', 45.527405, -122.674546),
    ('Via Brumosa x Via Azafran gutter end', 33.885438, -117.774504),
    ('Phoenix N 20th Ave / W Heatherbrae bend', 33.497820, -112.102086),
    ('Seattle Pasadena Place width change', 47.654901, -122.321975),
    ('Seattle 11th Ave / Eastlake width change', 47.657730, -122.316630),
]

# Dan's reported curb-across-roadway spots (MYE-221), for the per-spot regression count.
REPORTED_SPOTS = [
    ('Via Del Palmar at Via Marwah', 33.887977, -117.774510),
    ('Modaff Road at 75th Street (north carriageway)', 41.74806, -88.14775),
    ('Modaff Road at 75th Street (south carriageway)', 41.74791, -88.14775),
    ('Modaff Road at Tupelo Drive', 41.74875, -88.14774),
    ('Modaff Road at Buckeye Drive', 41.74966, -88.14772),
    ('Village Center Dr (33.889539,-117.776904)', 33.889539, -117.776904),
    ('Portland Ankeny narrow street A', 45.524401, -122.678514),
    ('Portland Ankeny narrow street B', 45.524509, -122.678518),
    ('Portland SW Ankeny at SW 4th', 45.522553, -122.674011),
    ('Portland NW 4th / NW Hoyt gutter end', 45.527405, -122.674546),
    ('Via Brumosa x Via Azafran gutter end', 33.885438, -117.774504),
    ('Phoenix N 20th Ave / W Heatherbrae bend', 33.497820, -112.102086),
    ('Seattle Pasadena Place width change', 47.654901, -122.321975),
    ('Seattle 11th Ave / Eastlake width change', 47.657730, -122.316630),
]

GUTTER_SPOTS = [
    ('Portland Ankeny narrow street A', 45.524401, -122.678514),
    ('Portland Ankeny narrow street B', 45.524509, -122.678518),
    ('Portland SW Ankeny at SW 4th', 45.522553, -122.674011),
    ('Portland NW 4th / NW Hoyt gutter end', 45.527405, -122.674546),
    ('Via Brumosa x Via Azafran gutter end', 33.885438, -117.774504),
    ('Phoenix N 20th Ave / W Heatherbrae bend', 33.497820, -112.102086),
    ('Seattle Pasadena Place width change', 47.654901, -122.321975),
    ('Seattle 11th Ave / Eastlake width change', 47.657730, -122.316630),
]


def seg_hit_polyline(a, b, xy):
    """(hit, point) where the 2D segment a-b crosses/touches polyline xy."""
    xy = np.asarray(xy, np.float64)
    if len(xy) < 2:
        return False, None
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    x0, x1 = min(ax, bx) - 1e-9, max(ax, bx) + 1e-9
    y0, y1 = min(ay, by) - 1e-9, max(ay, by) + 1e-9
    px, py = xy[:-1, 0], xy[:-1, 1]
    qx, qy = xy[1:, 0], xy[1:, 1]
    m = (np.maximum(px, qx) >= x0) & (np.minimum(px, qx) <= x1) & \
        (np.maximum(py, qy) >= y0) & (np.minimum(py, qy) <= y1)
    if not m.any():
        return False, None
    rx, ry = bx - ax, by - ay
    sx, sy = qx[m] - px[m], qy[m] - py[m]
    den = rx * sy - ry * sx
    dx, dy = px[m] - ax, py[m] - ay
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (dx * sy - dy * sx) / den
        u = (dx * ry - dy * rx) / den
    hit = (np.abs(den) > 1e-12) & (t >= -1e-9) & (t <= 1 + 1e-9) & (u >= -1e-9) & (u <= 1 + 1e-9)
    if hit.any():
        k = int(np.flatnonzero(hit)[0])
        tt = float(np.clip(t[k], 0.0, 1.0))
        return True, np.array([ax + tt * rx, ay + tt * ry], np.float64)
    # touching: segment endpoint on polyline, or polyline vertex on segment
    for q in (a, b):
        if float(np.min(np.hypot(xy[:, 0] - float(q[0]), xy[:, 1] - float(q[1])))) <= 1e-7:
            return True, np.asarray(q, np.float64)
    L2 = rx * rx + ry * ry
    if L2 > 1e-18:
        t = np.clip(((xy[:, 0] - ax) * rx + (xy[:, 1] - ay) * ry) / L2, 0.0, 1.0)
        d = np.hypot(ax + t * rx - xy[:, 0], ay + t * ry - xy[:, 1])
        k = int(np.argmin(d))
        if float(d[k]) <= 1e-7:
            return True, np.array([ax + t[k] * rx, ay + t[k] * ry], np.float64)
    return False, None


def count_centerline_crossings(frame, walks_all, chunks_all, rows_all, in_scope_fids):
    """Count curb/gutter segments crossing any paved through-street centre line (driveways/service excluded)."""
    clines = {}
    for tx, ty, box, rows, cells in rows_all:
        for fid, sp, pts, lon in rows:
            key = str(fid)
            if not (sp.kind == 'paved' and not sp.link and not roads.limited_access(sp)
                    and sp.cls not in ('service', 'motorway')):
                continue
            p = np.asarray(pts, np.float64)[:, :2]
            prev = clines.get(key)
            if prev is None or len(p) > len(prev[1]):
                clines[key] = (sp, p)
    clines = [(k, sp, p) for k, (sp, p) in clines.items()]
    polys = []
    for tx, ty, box, walks in walks_all:
        for w in walks:
            if 'corner' in w:
                c = w['corner']
                rs = c.get('road_sides')
                if not rs:
                    continue
                if any(str(f) not in in_scope_fids for f, s in rs):
                    continue
                meta = {'kind': 'corner', 'sides': [str(f) + ':' + str(int(s)) for f, s in rs],
                        'tile': [tx, ty]}
                polys.append(('curb', meta, np.asarray(c['arc'], np.float64)[:, :2]))
                polys.append(('sidewalk_back', meta, np.asarray(c['outer'], np.float64)[:, :2]))
            elif 'pts' in w:
                if str(w.get('fid')) not in in_scope_fids:
                    continue
                curb, o = sidewalks.run_geometry(np.asarray(w['pts'], np.float64), w['side'], w['w'],
                                                 w.get('end_n') if sidewalks.V2 else None)
                meta = {'kind': 'run', 'sides': [str(w.get('fid')) + ':' + str(int(w['side']))],
                        'w': w.get('w'), 'kerb_only': bool(w.get('kerb_only')), 'tile': [tx, ty]}
                curb = np.asarray(curb, np.float64)[:, :2]
                polys.append(('curb', meta, curb))
                polys.append(('sidewalk_back', meta, curb + w['w'] * o))
    for tx, ty, box, chunks in chunks_all:
        for ch in chunks:
            if ch.get('m') != 'gutter1':
                continue
            arr = np.asarray(ch['n'], np.float64)[:, :2]
            if len(arr) < 2:
                continue
            meta = {'kind': 'gutter', 'tile': [tx, ty]}
            polys.append(('gutter', meta, arr))
            nrm = sidewalks.normals_2d(arr)
            half = float(ch.get('w', 0.5)) / 2.0
            polys.append(('gutter_edge_a', meta, arr + nrm * half))
            polys.append(('gutter_edge_b', meta, arr - nrm * half))
    events, seen = [], set()
    for kind, meta, xy in polys:
        for j in range(len(xy) - 1):
            a, b = xy[j], xy[j + 1]
            if float(np.hypot(*(b - a))) < 1e-9:
                continue
            for k, sp, cxy in clines:
                hit, pt = seg_hit_polyline(a, b, cxy)
                if not hit:
                    continue
                sig = (kind, round(float(pt[0]), 2), round(float(pt[1]), 2), k, tuple(meta.get('sides', ())))
                if sig in seen:
                    continue
                seen.add(sig)
                la, lo, _ = frame.enu_to_geodetic(float(pt[0]), float(pt[1]), 0.0)
                events.append({**meta, 'road_fid': k, 'road_cls': sp.cls, 'road_urban': bool(sp.urban),
                               'point': [round(float(pt[0]), 2), round(float(pt[1]), 2)],
                               'lat': round(float(la), 6), 'lon': round(float(lo), 6)})
    spots = []
    for name, sla, slo in REPORTED_SPOTS:
        sx, sy, _ = frame.geodetic_to_enu(sla, slo, 0.0)
        inside = any(box[0] <= sx <= box[2] and box[1] <= sy <= box[3] for _tx, _ty, box, _rows, _cells in rows_all)
        if not inside:
            continue
        near = [e for e in events if float(np.hypot(e['point'][0] - sx, e['point'][1] - sy)) <= 30.0]
        spots.append({'name': name, 'lat': sla, 'lon': slo, 'crossings_within_30m': len(near)})
    return {'centerline_crossings': len(events), 'centerline_crossing_events': events,
            'reported_spot_crossings': spots}



def _proper_cross_count(a, b):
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
                return p + u * d1
    return None


def _dens_edge(xy, step=0.25):
    p = np.asarray(xy, np.float64)[:, :2]
    out = [p[0]]
    for a, b in zip(p[:-1], p[1:]):
        L = float(np.hypot(*(b - a)))
        n = max(1, int(np.ceil(L / step)))
        for k in range(1, n + 1):
            out.append(a + (b - a) * (k / n))
    return np.array(out, np.float64)


def _double_len(a, b, tol=0.35, min_run=2.0, step=0.25):
    A = _dens_edge(a, step)
    B = _dens_edge(b, step)
    best = run = 0.0
    for q in A:
        if float(np.min(np.hypot(B[:, 0] - q[0], B[:, 1] - q[1]))) <= tol:
            run += step
            best = max(best, run)
        else:
            run = 0.0
    return best


def count_overlap_faults(frame, walks_all, chunks_all, in_scope_fids):
    """Crossing or parallel-double (<=0.35 m over >=2 m) curb/back pieces and gutter pieces near joins."""
    cbs = []
    for tx, ty, box, walks in walks_all:
        for wi, w in enumerate(walks):
            if 'corner' in w:
                c = w['corner']
                rs = c.get('road_sides')
                if not rs or any(str(f) not in in_scope_fids for f, s in rs):
                    continue
                meta = {'kind': 'corner', 'sides': [str(f) + ':' + str(int(s)) for f, s in rs], 'tile': [tx, ty],
                        'id': [tx, ty, wi]}
                cbs.append(('curb', meta, np.asarray(c['arc'], np.float64)[:, :2]))
                cbs.append(('sidewalk_back', meta, np.asarray(c['outer'], np.float64)[:, :2]))
            elif 'pts' in w:
                if str(w.get('fid')) not in in_scope_fids:
                    continue
                curb, o = sidewalks.run_geometry(np.asarray(w['pts'], np.float64), w['side'], w['w'],
                                                 w.get('end_n') if sidewalks.V2 else None)
                meta = {'kind': 'run', 'sides': [str(w.get('fid')) + ':' + str(int(w['side']))],
                        'w': w.get('w'), 'kerb_only': bool(w.get('kerb_only')), 'tile': [tx, ty],
                        'id': [tx, ty, wi]}
                curb = np.asarray(curb, np.float64)[:, :2]
                cbs.append(('curb', meta, curb))
                cbs.append(('sidewalk_back', meta, curb + w['w'] * o))
    gs = []
    for tx, ty, box, chunks in chunks_all:
        for ci, ch in enumerate(chunks):
            if ch.get('m') != 'gutter1':
                continue
            arr = np.asarray(ch['n'], np.float64)[:, :2]
            if len(arr) >= 2:
                gs.append(({'kind': 'gutter', 'tile': [tx, ty], 'id': [tx, ty, ci]}, arr))
    events = []

    def add_ev(kind, meta, point, extra=None):
        la, lo, _ = frame.enu_to_geodetic(float(point[0]), float(point[1]), 0.0)
        ev = {**meta, 'fault': kind, 'point': [round(float(point[0]), 2), round(float(point[1]), 2)],
              'lat': round(float(la), 6), 'lon': round(float(lo), 6)}
        if extra:
            ev.update(extra)
        events.append(ev)

    def ep_gap(a, b):
        return min(float(np.hypot(*(p - q))) for p in (a[0], a[-1]) for q in (b[0], b[-1]))

    for i in range(len(cbs)):
        ki, mi, a = cbs[i]
        for j in range(i + 1, len(cbs)):
            kj, mj, b = cbs[j]
            if kj != ki or mi['id'] == mj['id'] or mi['tile'] != mj['tile']:
                continue
            if ep_gap(a, b) > 3.0:
                continue
            X = _proper_cross_count(a, b)
            if X is not None:
                eg = min(float(np.hypot(*(X - q))) for q in (a[0], a[-1], b[0], b[-1]))
                add_ev('cross', mi, X, {'other_kind': mj['kind'], 'other_sides': mj.get('sides'),
                                        'end_gap_m': round(eg, 3)})
            L = _double_len(a, b)
            if L >= 2.0:
                mid = a[len(a) // 2]
                add_ev('double', mi, mid, {'other_kind': mj['kind'], 'other_sides': mj.get('sides'),
                                           'run_m': round(L, 1)})
    for i in range(len(gs)):
        mi, a = gs[i]
        for j in range(i + 1, len(gs)):
            mj, b = gs[j]
            if mi['tile'] != mj['tile'] or ep_gap(a, b) > 3.0:
                continue
            X = _proper_cross_count(a, b)
            if X is not None:
                eg = min(float(np.hypot(*(X - q))) for q in (a[0], a[-1], b[0], b[-1]))
                add_ev('gutter_cross', mi, X, {'end_gap_m': round(eg, 3)})
            L = _double_len(a, b)
            if L >= 2.0:
                mid = a[len(a) // 2]
                add_ev('gutter_double', mi, mid, {'run_m': round(L, 1)})
    spots = []
    for name, sla, slo in REPORTED_SPOTS:
        sx, sy, _z = frame.geodetic_to_enu(sla, slo, 0.0)
        inside = any(b[0] <= sx <= b[2] and b[1] <= sy <= b[3] for _tx, _ty, b, _w in walks_all)
        if not inside:
            continue
        near = [e for e in events if float(np.hypot(e['point'][0] - sx, e['point'][1] - sy)) <= 30.0]
        spots.append({'name': name, 'lat': sla, 'lon': slo, 'overlap_faults_within_30m': len(near)})
    return {'overlap_faults': len(events), 'overlap_fault_events': events,
            'reported_spot_overlaps': spots}


def _row_taper_widths(frame, rows_all, surf):
    """{fid: tapered width array or None} for every row: the same road_tapers/taper_widths build_tile uses (with
    the copies of a road across cells, joint_desc, as build_tile does), so the check uses the drawn half width."""
    copies, tapers = {}, {}
    for _tx, _ty, _box, rows, cells in rows_all:
        for f in cells:
            if f is None:
                continue
            if id(f) not in tapers:
                try:
                    tapers[id(f)] = roads.road_tapers(f, surf.urban, None, False)
                except Exception:
                    tapers[id(f)] = None
            for i, fid in enumerate(f.ids.tolist()):
                copies.setdefault(str(fid), []).append((f, i))
    out = {}
    for _tx, _ty, _box, rows, _cells in rows_all:
        for fid, sp, pts, _lon in rows:
            k = str(fid)
            if k in out:
                continue
            ws = None
            cs = copies.get(k)
            if cs:
                try:
                    uniq, seen = [], set()
                    for f, i in cs:
                        key = (id(f), i)
                        if key not in seen:
                            seen.add(key)
                            uniq.append((f, i))
                    tp = roads.joint_desc(uniq, lambda f: roads.road_tapers(f, surf.urban, None, False))
                    if tp:
                        tla, tlo, _z = frame.enu_to_geodetic(pts[:, 0], pts[:, 1], 0.0)
                        ws = roads.taper_widths(float(sp.width), tp, tlo, tla)
                except Exception:
                    ws = None
            out[k] = ws
    return out

def _pavement_arrays(rows_all, ws_map):
    """Unique paved street rows -> flat-ended segment arrays (A, B, half width, fid). All paved street classes,
    in or out of US-town scope (divided carriageways and split one-way halves included; service/driveways excluded)."""
    rows = {}
    for _tx, _ty, _box, rs, _cells in rows_all:
        for fid, sp, pts, _lon in rs:
            if not (sp.kind == 'paved' and sp.cls in PAVE_CLASSES and not sp.link and sp.cls != 'service'):
                continue
            k = str(fid)
            p = np.asarray(pts, np.float64)[:, :2]
            if k not in rows or len(p) > len(rows[k][1]):
                rows[k] = (sp, p)
    A, B, HW, K = [], [], [], []
    for k, (sp, p) in rows.items():
        ws = ws_map.get(k)
        if ws is not None and len(ws) != len(p):
            ws = None
        for j, (a, b) in enumerate(zip(p[:-1], p[1:])):
            if abs(float(b[0]) - float(a[0])) + abs(float(b[1]) - float(a[1])) <= 1e-9:
                continue
            hw = float(sp.width) / 2.0 if ws is None else float(ws[j] + ws[j + 1]) / 4.0
            A.append(a); B.append(b); HW.append(hw); K.append(k)
    if not A:
        return None
    return (np.array(A, np.float64), np.array(B, np.float64), np.array(HW, np.float64), np.array(K, object))


def _pavement_depths(P, pav):
    """(depth, fid) of deepest pavement at each point P (flat-ended carriageway strips; negative outside)."""
    if pav is None or len(P) == 0:
        return np.full(len(P), -1e9), np.full(len(P), '', object)
    A, B, HW, K = pav
    d = B - A
    L2 = np.maximum(np.sum(d * d, axis=1), 1e-18)
    dep_out = np.empty(len(P), np.float64)
    fid_out = np.empty(len(P), object)
    for k in range(0, len(P), 128):
        Q = P[k:k + 128]
        traw = np.sum((Q[:, None, :] - A[None, :, :]) * d[None, :, :], axis=2) / L2[None, :]
        t = np.clip(traw, 0.0, 1.0)
        Pr = A[None, :, :] + t[:, :, None] * d[None, :, :]
        dist = np.hypot(Pr[:, :, 0] - Q[:, None, 0], Pr[:, :, 1] - Q[:, None, 1])
        dep = np.where((traw >= -1e-6) & (traw <= 1.0 + 1e-6), HW[None, :] - dist, -1e9)
        j = np.argmax(dep, axis=1)
        dep_out[k:k + len(Q)] = dep[np.arange(len(Q)), j]
        fid_out[k:k + len(Q)] = K[j]
    return dep_out, fid_out


def _dens_poly(xy, step=0.1):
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


def _pavement_max_exact_line(xy, pav):
    """Exact deepest point (m) along polyline xy inside any paved strip (same strip measure as _pavement_depths,
    maximised analytically over every straight segment; no sampling)."""
    if pav is None:
        return -1e9
    p = np.asarray(xy, np.float64)[:, :2]
    if len(p) == 0:
        return -1e9
    if len(p) == 1:
        return float(_pavement_depths(p, pav)[0][0])
    A, B, HW, _K = pav
    d = B - A
    L2 = np.maximum(np.sum(d * d, axis=1), 1e-18)
    rootL = np.sqrt(L2)
    best = -1e9
    for P0, P1 in zip(p[:-1], p[1:]):
        e = P1 - P0
        if abs(float(e[0])) + abs(float(e[1])) <= 1e-12:
            best = max(best, float(_pavement_depths(np.array([P0]), pav)[0][0]))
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
        valid = np.where(zero, okz, True) & (lo <= hi + 1e-12) & (hi >= -1e-12) & (lo <= 1.0 + 1e-12)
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


def count_pavement_intrusions(frame, walks_all, chunks_all, rows_all, surf):
    """Curb, gutter and sidewalk edge points more than 1 m inside any paved street carriageway (pavement =
    road centreline + drawn half width, flat-ended at road ends, all PAVE_CLASSES rows in/out of scope, tapers
    included). Also per reported spot counts within 30 m and exact max depth near each spot."""
    ws_map = _row_taper_widths(frame, rows_all, surf)
    pav = _pavement_arrays(rows_all, ws_map)
    events, seen = [], set()
    max_seen = [0.0, None]          # deepest sampled point (location)
    max_exact_seen = [-1e9, None]   # raw exact maximum depth along every edge segment
    n_over = 0
    for _tx, _ty, _box, walks in walks_all:
        for w in walks:
            edges = []
            if 'corner' in w:
                c = w['corner']
                edges.append(('curb', np.asarray(c['arc'], np.float64)[:, :2], None))
                edges.append(('sidewalk_back', np.asarray(c['outer'], np.float64)[:, :2], None))
            elif 'pts' in w:
                curb, out = sidewalks.run_geometry(np.asarray(w['pts'], np.float64), w['side'], w['w'],
                                                   w.get('end_n') if sidewalks.V2 else None)
                edges.append(('curb', curb[:, :2], None))
                edges.append(('sidewalk_back' if w['w'] > 0.35 else 'kerb_back', curb[:, :2] + w['w'] * out, None))
            for kind, line, _h in edges:
                arr = np.asarray(line, np.float64)[:, :2]
                ex = _pavement_max_exact_line(arr, pav)
                if ex > max_exact_seen[0]:
                    max_exact_seen = [float(ex), {'kind': kind, 'fid': w.get('fid'),
                                                  'sides': w['corner'].get('road_sides') if 'corner' in w else None}]
                P = _dens_poly(arr)
                dep, kk = _pavement_depths(P, pav)
                if len(dep) == 0:
                    continue
                jmax = int(np.argmax(dep))
                if float(dep[jmax]) > max_seen[0]:
                    la, lo, _z = frame.enu_to_geodetic(float(P[jmax, 0]), float(P[jmax, 1]), 0.0)
                    max_seen = [float(dep[jmax]), {'kind': kind, 'fid': w.get('fid'),
                                                    'sides': w['corner'].get('road_sides') if 'corner' in w else None,
                                                    'road': str(kk[jmax]), 'lat': round(float(la), 6),
                                                    'lon': round(float(lo), 6)}]
                n_over += int(np.sum(dep > 1.0))
                for j in np.flatnonzero(dep > 1.0):
                    q = P[j]
                    sig = (kind, str(w.get('fid')), round(float(q[0]), 2), round(float(q[1]), 2), str(kk[j]))
                    if sig in seen:
                        continue
                    seen.add(sig)
                    la, lo, _z = frame.enu_to_geodetic(float(q[0]), float(q[1]), 0.0)
                    events.append({'kind': kind, 'fid': w.get('fid'),
                                   'sides': [str(a) + ':' + str(int(b)) for a, b in (w['corner'].get('road_sides') or ())]
                                   if 'corner' in w else [str(w.get('fid')) + ':' + str(int(w.get('side', 0)))],
                                   'road_fid': str(kk[j]), 'depth_m': round(float(dep[j]), 4),
                                   'point': [round(float(q[0]), 2), round(float(q[1]), 2)],
                                   'lat': round(float(la), 6), 'lon': round(float(lo), 6)})
    for _tx, _ty, _box, chunks in chunks_all:
        for ch in chunks:
            if ch.get('m') != 'gutter1':
                continue
            arr = np.asarray(ch['n'], np.float64)[:, :2]
            if len(arr) < 2:
                continue
            P = _dens_poly(arr)
            # both gutter strip edges (chunk w=0.5, 0.25 m each side of n) and its centreline
            nrm = np.gradient(P, axis=0)
            ln = np.maximum(np.hypot(nrm[:, 0], nrm[:, 1]), 1e-9)
            nrm = nrm / ln[:, None]
            test = [P, P + 0.25 * np.c_[-nrm[:, 1], nrm[:, 0]], P - 0.25 * np.c_[-nrm[:, 1], nrm[:, 0]]]
            for PP in test:
                ex = _pavement_max_exact_line(PP, pav)
                if ex > max_exact_seen[0]:
                    max_exact_seen = [float(ex), {'kind': 'gutter'}]
                dep, kk = _pavement_depths(PP, pav)
                if len(dep) == 0:
                    continue
                jmax = int(np.argmax(dep))
                if float(dep[jmax]) > max_seen[0]:
                    la, lo, _z = frame.enu_to_geodetic(float(PP[jmax, 0]), float(PP[jmax, 1]), 0.0)
                    max_seen = [float(dep[jmax]), {'kind': 'gutter', 'road': str(kk[jmax]),
                                                    'lat': round(float(la), 6), 'lon': round(float(lo), 6)}]
                n_over += int(np.sum(dep > 1.0))
                for j in np.flatnonzero(dep > 1.0):
                    q = PP[j]
                    sig = ('gutter', '', round(float(q[0]), 2), round(float(q[1]), 2), str(kk[j]))
                    if sig in seen:
                        continue
                    seen.add(sig)
                    la, lo, _z = frame.enu_to_geodetic(float(q[0]), float(q[1]), 0.0)
                    events.append({'kind': 'gutter', 'fid': None, 'sides': [], 'road_fid': str(kk[j]),
                                   'depth_m': round(float(dep[j]), 4),
                                   'point': [round(float(q[0]), 2), round(float(q[1]), 2)],
                                   'lat': round(float(la), 6), 'lon': round(float(lo), 6)})
    events.sort(key=lambda e: -e['depth_m'])
    spots = []
    for name, sla, slo in ROUND4_SPOTS:
        sx, sy, _z = frame.geodetic_to_enu(sla, slo, 0.0)
        inside = any(box[0] <= sx <= box[2] and box[1] <= sy <= box[3] for _tx, _ty, box, _rs, _c in rows_all)
        if not inside:
            continue
        near = [e for e in events if float(np.hypot(e['point'][0] - sx, e['point'][1] - sy)) <= 30.0]
        spots.append({'name': name, 'lat': sla, 'lon': slo, 'intrusion_points_within_30m': len(near),
                      'max_depth_m': max([e['depth_m'] for e in near], default=0.0)})
    gutter_spots = []
    for name, sla, slo in GUTTER_SPOTS:
        sx, sy, _z = frame.geodetic_to_enu(sla, slo, 0.0)
        inside = any(box[0] <= sx <= box[2] and box[1] <= sy <= box[3] for _tx, _ty, box, _rs, _c in rows_all)
        if not inside:
            continue
        pieces = 0
        worst = 0.0
        worst_at = None
        over = 0
        for _tx, _ty, _box, chunks in chunks_all:
            for ch in chunks:
                if ch.get('m') != 'gutter1':
                    continue
                arr = np.asarray(ch['n'], np.float64)[:, :2]
                if len(arr) < 2:
                    continue
                if float(np.min(np.hypot(arr[:, 0] - sx, arr[:, 1] - sy))) > 30.0:
                    continue
                pieces += 1
                nrm = sidewalks.normals_2d(arr)
                pts = []
                for ei in (0, -1):
                    q = arr[ei]
                    n = nrm[ei]
                    pts.extend([q, q + 0.25 * n, q - 0.25 * n])
                P = np.array(pts, np.float64)
                dep, _kk = _pavement_depths(P, pav)
                if len(dep) and float(dep.max()) > worst:
                    worst = float(dep.max())
                    la, lo, _z = frame.enu_to_geodetic(float(P[int(np.argmax(dep)), 0]),
                                                       float(P[int(np.argmax(dep)), 1]), 0.0)
                    worst_at = [round(float(la), 6), round(float(lo), 6)]
                over += int(np.sum(dep > 1.0))
        gutter_spots.append({'name': name, 'lat': sla, 'lon': slo, 'gutter_pieces_within_30m': pieces,
                             'gutter_end_max_depth_m': round(worst, 4), 'gutter_end_at': worst_at,
                             'gutter_end_points_over_1m': over})
    return {'pavement_intrusions': len(events), 'pavement_intrusion_events': events,
            'pavement_intrusion_points_over_1m': n_over,
            'pavement_intrusion_max_exact': max_exact_seen[0] if max_exact_seen[0] > -1e8 else -1e9,
            'pavement_intrusion_max_exact_at': max_exact_seen[1],
            'pavement_intrusion_max': round(max_seen[0], 4) if max_seen[0] > -1e8 else 0.0,
            'pavement_intrusion_max_at': max_seen[1],
            'pavement_intrusion_spots': spots,
            'gutter_at_spots': gutter_spots}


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

def build_city(name, lat, lon, tiles, md, surf, live_ways=None, live_applied=None, seen_feats=None):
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
        if live_ways is not None:
            overlay_live(live_ways, cells, live_applied, seen_feats)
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

def count_city(name, lat, lon, tiles, md, surf, live_ways=None, live_applied=None, seen_feats=None):
    t0 = time.time()
    frame, rows_all, walks_all, chunks_all = build_city(name, lat, lon, tiles, md, surf, live_ways, live_applied, seen_feats)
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
    all_fid = {}
    for tx, ty, box, rows, cells in rows_all:
        for fid, sp, pts, lon in rows:
            key = str(fid)
            if key in in_scope_fids:
                uniq.setdefault(key, pts)
            if key not in all_fid:
                fi = feat_of.get(key)
                all_fid[key] = {'sp': sp, 'pts': np.asarray(pts, np.float64)[:, :2], 'in_scope': key in in_scope_fids,
                                'feat': fi[0] if fi else None, 'i': fi[1] if fi else None}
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
    def plen(p):
        return float(np.sum(np.hypot(*np.diff(p, axis=0).T))) if len(p) > 1 else 0.0
    curb_ends, gutter_ends = [], []
    for tx, ty, box, walks in walks_all:
        for w in walks:
            if 'corner' in w:
                rs = w['corner'].get('road_sides')
                if not rs or any(str(f) not in in_scope_fids for f, s in rs):
                    continue
                arc = np.asarray(w['corner']['arc'], np.float64)[:, :2]
                ends = [arc[0], arc[-1]]
                meta = {'kind': 'corner', 'fid': [str(f) for f, s in rs], 'side': [int(s) for f, s in rs],
                        'sides': [str(f) + ':' + str(int(s)) for f, s in rs], 'piece_m': round(plen(arc), 2),
                        'kerb_only': bool(w.get('kerb_only')), 'w': w.get('w')}
            elif 'pts' in w:
                if str(w.get('fid')) not in in_scope_fids:
                    continue
                curb, _o = sidewalks.run_geometry(np.asarray(w['pts'], np.float64), w['side'], w['w'],
                                                   w.get('end_n') if sidewalks.V2 else None)
                ends = [curb[0, :2], curb[-1, :2]]
                meta = {'kind': 'run', 'fid': [str(w.get('fid'))], 'side': [int(w['side'])],
                        'sides': [str(w.get('fid')) + ':' + str(int(w['side']))], 'piece_m': round(plen(curb[:, :2]), 2),
                        'kerb_only': bool(w.get('kerb_only')), 'w': w.get('w')}
            else:
                continue
            for qi, q in enumerate(ends):
                if not on_border(q, box):
                    curb_ends.append((q, tx, ty, box, {**meta, 'end': qi}))
    for tx, ty, box, chunks in chunks_all:
        for ch in chunks:
            if ch.get('m') != 'gutter1':
                continue
            arr = np.asarray(ch['n'], np.float64)[:, :2]
            for qi, q in enumerate((arr[0], arr[-1])):
                if not on_border(q, box):
                    gutter_ends.append((q, tx, ty, box, {'kind': 'gutter', 'piece_m': round(plen(arr), 2),
                                                         'end': qi}))
    def road_reason(key, q):
        r = all_fid[key]
        sp = r['sp']
        if not r['in_scope']:
            feat, i = r['feat'], r['i']
            if sp.cls == 'service':
                return 'service'
            if sp.cls in ('motorway', 'trunk') or sp.link or roads.limited_access(sp):
                return 'motorway/link'
            if not sp.urban or not sp.kind == 'paved':
                return 'non-town/rural'
            if roads.has_median(sp):
                return 'median'
            try:
                if roads.is_ring(feat, i):
                    return 'ring'
            except Exception:
                pass
            return 'out-of-scope:' + str(sp.cls)
        return 'in-scope'
    tileset = set(tuple(t) for t in tiles)
    def border_dist(q, tx, ty):
        x0, y0, x1, y1 = roads.tile_bbox(tx, ty)
        d = 1e9
        # distance to each edge whose neighbour tile is not in tileset
        qx, qy = float(q[0]), float(q[1])
        if (tx - 1, ty) not in tileset:
            d = min(d, abs(qx - x0))
        if (tx + 1, ty) not in tileset:
            d = min(d, abs(qx - x1))
        if (tx, ty - 1) not in tileset:
            d = min(d, abs(qy - y0))
        if (tx, ty + 1) not in tileset:
            d = min(d, abs(qy - y1))
        return d
    def classify(q, meta, P, idx, ends, tx, ty):
        dnode = float(np.min(np.hypot(jnodes[:, 0] - q[0], jnodes[:, 1] - q[1]))) if len(jnodes) else 999.0
        ni = int(np.argmin(np.hypot(jnodes[:, 0] - q[0], jnodes[:, 1] - q[1]))) if len(jnodes) else -1
        node = jnodes[ni] if ni >= 0 else None
        near_end_m = None
        near_end_meta = None
        if len(P) > 1:
            ds = np.hypot(P[:, 0] - q[0], P[:, 1] - q[1])
            ds[idx] = 1e9
            j = int(np.argmin(ds))
            near_end_m = round(float(ds[j]), 3)
            near_end_meta = ends[j][4]
        incident = []
        if node is not None:
            for key, r in all_fid.items():
                if float(np.min(np.hypot(r['pts'][:, 0] - node[0], r['pts'][:, 1] - node[1]))) <= 4.5:
                    incident.append((key, road_reason(key, node), str(r['sp'].cls), bool(r['in_scope'])))
        reasons = sorted(set(x[1] for x in incident if not x[3]))
        near_roads = []
        for key, r in all_fid.items():
            dd = float(np.min(np.hypot(r['pts'][:, 0] - q[0], r['pts'][:, 1] - q[1])))
            if dd <= 3.0:
                near_roads.append((key, road_reason(key, q), round(dd, 2)))
        # endpoint piece close to another endpoint of the same curb/gutter side? short fragment of a cut?
        bd = round(float(border_dist(q, tx, ty)), 2)
        if bd < 3.0:
            cat = 'tile_border'
        elif reasons:
            cat = 'out_of_scope:' + '+'.join(reasons)
        elif (near_end_m is not None and near_end_m <= 8.0) or meta.get('piece_m', 1e9) <= 15.0:
            cat = 'short_fragment'         # (a cut piece or seam within the 8 m corner/gutter healing reach)
        else:
            cat = 'in_scope_town_junction'
        return {
            'q': [round(float(q[0]), 2), round(float(q[1]), 2)], 'dnode_m': round(dnode, 2),
            'node': [round(float(node[0]), 2), round(float(node[1]), 2)] if node is not None else None,
            'tile': [int(tx), int(ty)], 'border_m': bd, 'category': cat,
            'incident': [[k, rsn, cls, ins] for k, rsn, cls, ins in incident],
            'out_of_scope': reasons,
            'near_roads': [[k, rsn, dd] for k, rsn, dd in near_roads],
            'nearest_end_m': near_end_m, 'nearest_end_kind': near_end_meta.get('kind') if near_end_meta else None,
            'nearest_end_sides': near_end_meta.get('sides') if near_end_meta else None,
            **meta,
        }
    def loose(ends, tol=0.15):
        P = np.array([e[0] for e in ends]) if ends else np.zeros((0, 2))
        details = []
        for i, (q, tx, ty, box, meta) in enumerate(ends):
            if not near_junction(q):
                continue
            if len(P) > 1:
                d = np.hypot(P[:, 0] - q[0], P[:, 1] - q[1])
                d[i] = 1e9
                if float(d.min()) <= tol:
                    continue
            details.append(classify(q, meta, P, i, ends, tx, ty))
        return len(details), details
    curb_loose, curb_det = loose(curb_ends)
    gutter_loose, gutter_det = loose(gutter_ends)
    def summary(det):
        from collections import Counter
        return dict(sorted(Counter(d['category'] for d in det).items()))
    cross = count_centerline_crossings(frame, walks_all, chunks_all, rows_all, in_scope_fids)
    pave = count_pavement_intrusions(frame, walks_all, chunks_all, rows_all, surf)
    ov = count_overlap_faults(frame, walks_all, chunks_all, in_scope_fids)
    spot_cross = sum(s['crossings_within_30m'] for s in cross['reported_spot_crossings'])
    spot_ov = sum(s['overlap_faults_within_30m'] for s in ov['reported_spot_overlaps'])
    spot_pave = sum(s['intrusion_points_within_30m'] for s in pave['pavement_intrusion_spots'])
    spot_gut_over = sum(s['gutter_end_points_over_1m'] for s in pave['gutter_at_spots'])
    spot_pave_max = max([float(s['max_depth_m']) for s in pave['pavement_intrusion_spots']] or [0.0])
    counts_summary = {
        'city_wide': {
            'centerline_crossings': cross['centerline_crossings'],
            'overlap_faults': ov['overlap_faults'],
            'pavement_intrusion_points_over_1m': pave['pavement_intrusion_points_over_1m'],
            'pavement_intrusion_max_exact_m': round(float(pave['pavement_intrusion_max_exact']), 4),
            'in_scope_sides': total_sides,
            'sides_no_curb': no_curb,
            'overlap_faults_by_fault': dict(sorted(__import__('collections').Counter(
                e.get('fault') for e in ov.get('overlap_fault_events', [])).items())),
            'overlap_faults_by_piece_kind': dict(sorted(__import__('collections').Counter(
                e.get('kind') for e in ov.get('overlap_fault_events', [])).items())),
        },
        'reported_spots': {
            'centerline_crossings': spot_cross,
            'overlap_faults': spot_ov,
            'pavement_intrusion_points_over_1m': spot_pave,
            'pavement_intrusion_max_depth_m': round(spot_pave_max, 4),
            'gutter_end_points_over_1m': spot_gut_over,
        },
        'note': ('reporting reported-spot values separately from city-wide totals: a per-spot zero does not imply '
                 'zero city-wide overlap/intrusion residuals; compare head vs base with --compare-base-json'),
    }
    res = {'city': name, 'tiles': tiles, 'junction_nodes': int(len(jnodes)),
           'in_scope_sides': total_sides, 'sides_no_curb': no_curb,
           'curb_ends_compared': len(curb_ends), 'loose_curb_ends_at_corners': curb_loose,
           'gutter_ends_compared': len(gutter_ends), 'loose_gutter_ends_at_corners': gutter_loose,
           'curb_loose_summary': summary(curb_det), 'gutter_loose_summary': summary(gutter_det),
           'curb_loose_sample': [d['q'] for d in curb_det[:10]],
           'gutter_loose_sample': [d['q'] for d in gutter_det[:10]],
           'curb_loose_all': curb_det, 'gutter_loose_all': gutter_det,
           **cross, **pave, **ov, 'summary': counts_summary,
           'seconds': round(time.time() - t0, 1)}
    print(json.dumps(res), flush=True)
    return res

def main():
    cache = os.path.abspath(a.cache)
    os.makedirs(cache, exist_ok=True)
    f = netfetch.Fetcher(stats_dir=os.path.join(cache, 'netstats'), offline=a.offline)
    md = mapdata.MapData(cache, f)
    surf = surface.Surface(md)
    out = {'code': os.path.abspath(a.code), 'release': None, 'osm_tags_build': None, 'v2': sidewalks.V2, 'live_tags': bool(a.live_tags), 'cities': []}
    live_ways = live_src = None
    live_applied, seen_feats = {}, set()
    if a.live_tags:
        live_ways, live_src = load_live_ways(a.live_osm_xml, a.live_osm_bbox)
        out['osm_live'] = live_src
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
        only = set(x.strip() for x in a.only.split(',')) if a.only else None
        for name, lat, lon, tiles in CITIES:
            if only is not None and name not in only:
                continue
            out['cities'].append(count_city(name, lat, lon, tiles, md, surf, live_ways, live_applied, seen_feats))
        if live_ways is not None:
            out['osm_live_ways_applied'] = live_applied
    finally:
        try: surf.close()
        except Exception: pass
        md.close(); f.close()
    out['reporting_note'] = ('Per-spot zeros and city-wide residual totals are separate; city-wide overlap/intrusion '
                             'counts are residual (not zero-total) and must be compared base vs head '
                             '(--compare-base-json).')
    if a.compare_base_json:
        with open(a.compare_base_json) as fh:
            bj = json.load(fh)
        bmap = {c['city']: c for c in bj.get('cities', [])}
        cmp = {}
        for c in out['cities']:
            b = bmap.get(c['city'])
            if b is None:
                continue
            hs, bs = c['summary'], b.get('summary')
            if bs is None:
                bs = {
                    'city_wide': {
                        'centerline_crossings': b.get('centerline_crossings'),
                        'overlap_faults': b.get('overlap_faults'),
                        'pavement_intrusion_points_over_1m': b.get('pavement_intrusion_points_over_1m'),
                        'pavement_intrusion_max_exact_m': b.get('pavement_intrusion_max_exact'),
                        'in_scope_sides': b.get('in_scope_sides'),
                        'sides_no_curb': b.get('sides_no_curb'),
                    },
                    'reported_spots': {
                        'centerline_crossings': sum(s['crossings_within_30m'] for s in b.get('reported_spot_crossings', [])),
                        'overlap_faults': sum(s['overlap_faults_within_30m'] for s in b.get('reported_spot_overlaps', [])),
                        'pavement_intrusion_points_over_1m': sum(s['intrusion_points_within_30m'] for s in b.get('pavement_intrusion_spots', [])),
                        'pavement_intrusion_max_depth_m': max([float(s['max_depth_m']) for s in b.get('pavement_intrusion_spots', [])] or [0.0]),
                        'gutter_end_points_over_1m': sum(s['gutter_end_points_over_1m'] for s in b.get('gutter_at_spots', [])),
                    },
                }
            checks = {}
            no_worse = True
            for scope in ('city_wide', 'reported_spots'):
                checks[scope] = {}
                for key in ('centerline_crossings', 'overlap_faults', 'pavement_intrusion_points_over_1m',
                            'gutter_end_points_over_1m'):
                    h = hs[scope].get(key)
                    bv = bs[scope].get(key)
                    if h is None or bv is None:
                        continue
                    ok = float(h) <= float(bv)
                    no_worse = no_worse and ok
                    checks[scope][key] = {'base': bv, 'head': h, 'head_no_worse': ok}
            cmp[c['city']] = {'base_code': bj.get('code'), 'base_release': bj.get('release'),
                              'base_osm_tags_build': bj.get('osm_tags_build'),
                              'human_review': 'Keep per-spot zeros separate from city-wide residuals.',
                              'goal': 'nothing new/worse than base on every count', 'checks': checks,
                              'head_no_worse_than_base': no_worse}
        out['comparison'] = {'base_json': os.path.abspath(a.compare_base_json), 'cities': cmp}
        print('COMPARED', json.dumps(cmp))
    with open(a.json, 'w') as fh:
        json.dump(out, fh, indent=1)
    print('WROTE', a.json)
main()
