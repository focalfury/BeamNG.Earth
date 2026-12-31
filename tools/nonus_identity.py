import argparse, hashlib, json, os, sys
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('--code', required=True)
ap.add_argument('--cache', required=True)
ap.add_argument('--json', required=True)
a = ap.parse_args()
CODE = os.path.abspath(a.code)
sys.path.insert(0, os.path.join(CODE, 'server'))
sys.path.insert(0, os.path.join(CODE, 'server', 'tests'))
import mapdata, netfetch, mapcells, geodesy, roads, surface, sidewalks, mapgeom
import test_roads as T

def canon(o):
    if isinstance(o, np.ndarray):
        return canon(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        if f != f or abs(f) == float('inf'):
            return str(f)
        return round(f, 6)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, dict):
        return {str(k): canon(v) for k, v in sorted(o.items()) if not str(k).startswith('_')}
    if isinstance(o, (list, tuple)):
        return [canon(x) for x in o]
    if hasattr(o, '_asdict'):
        return canon(o._asdict())
    if isinstance(o, (str, bool)) or o is None:
        return o
    return str(o)

def digest(out):
    b = json.dumps(canon(out), sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(b).hexdigest(), len(b)

def build_feat(label, lines, classes, tags=None, subclasses=()):
    f = T.features(lines, classes, subclasses=subclasses)
    n = len(lines)
    for k, v in (tags or {}).items():
        f.attrs[k] = np.array(v if isinstance(v, list) else [v] * n, object)
    walks, rows = [], []
    return f, walks, rows

def out_of(f, walks, rows, chunks):
    return {'rows': [(r[0], r[1], r[2], r[3]) for r in rows], 'walks': walks, 'chunks': chunks}

def run_one(label, frame, feat, country, urban, left_hand=False):
    walks, rows = [], []
    flat = lambda la, lo: np.zeros(np.shape(la))
    chunks = roads.build_tile(frame, 0, 0, [feat], flat,
                              (lambda la, lo: np.ones(np.shape(la), bool)) if urban else (lambda la, lo: np.zeros(np.shape(la), bool)),
                              walks=walks, roads_out=rows, country=country, left_hand=left_hand)
    return out_of(label, walks, rows, chunks)

def synthetic():
    out = {}
    FL = T.FRAME
    # AU: kerb-only, heights, gravel suppression, side tags, flush/no
    for k, tags in (
        ('au_res_sep', {'osm_sidewalk': 'separate'}),
        ('au_res_no', {'osm_sidewalk': 'no'}),
        ('au_res_flush', {'osm_sidewalk': 'separate', 'osm_kerb_right': 'flush'}),
        ('au_unc_sep_left', {'osm_sidewalk_left': 'separate'}),
        ('au_tertiary_sep', {'osm_sidewalk': 'separate'}),
    ):
        cls = 'unclassified' if k.startswith('au_unc') else ('tertiary' if 'tertiary' in k else 'residential')
        f, w, r = build_feat(k, [[(10, 60), (110, 60), (210, 60)]], [cls], tags)
        out[k] = run_one(k, FL, f, 'AU', True, True)
    # CA: old separate/no behaviour with kerb tags
    for k, tags in (
        ('ca_res_sep_no', {'osm_sidewalk_left': 'separate', 'osm_sidewalk_right': 'no'}),
        ('ca_res_flush', {'osm_sidewalk': 'separate', 'osm_kerb': 'flush'}),
    ):
        f, w, r = build_feat(k, [[(10, 60), (110, 60), (210, 60)]], ['residential'], tags)
        out[k] = run_one(k, FL, f, 'CA', True, False)
    # US non-town / excluded branches: rural, motorway, ramp, link, median, service driveway/aisle, kerb tags
    for k, cls, tags, sub, urban in (
        ('us_rural_res_sep_no', 'residential', {'osm_sidewalk_left': 'separate', 'osm_sidewalk_right': 'no'}, (), False),
        ('us_motorway', 'motorway', {'osm_sidewalk': 'separate'}, (), True),
        ('us_res_link', 'residential', {'osm_sidewalk': 'separate'}, (), True),
        ('us_service_driveway', 'service', {'osm_sidewalk': 'separate'}, [(0, 'driveway')], True),
        ('us_service_aisle', 'service', {'osm_sidewalk': 'separate'}, [(0, 'parking_aisle')], True),
        ('us_res_kerb_no', 'residential', {'osm_sidewalk': 'separate', 'osm_kerb': 'no'}, (), True),
        ('us_res_kerb_flush', 'residential', {'osm_sidewalk': 'separate', 'osm_kerb_left': 'flush'}, (), True),
    ):
        lines = [[(10, 60), (110, 60), (210, 60)]]
        if k == 'us_res_link':
            # link flag comes from osm_highway link tag through rules? use subclass/attrs unavailable: skip link via motorway_link class
            cls = 'motorway'
            lines = [[(10, 60), (110, 60), (210, 60)]]
        f, w, r = build_feat(k, lines, [cls], tags, sub)
        if k == 'us_res_link':
            f.attrs['osm_highway'] = np.array(['motorway_link'], object)
        out[k] = run_one(k, FL, f, 'US', urban, False)
    # US town tee & bend (touched branches; should differ? these are US, not identity; include for diagnostics not non-US)
    # GB / DE / EU street-profile-like synthetic at real European coords
    for label, lat, lon, cc, lh in (('gb_york_synth', 53.96, -1.08, 'GB', True),
                                     ('de_munich_synth', 48.137, 11.575, 'DE', False),
                                     ('nl_ams_synth', 52.367, 4.904, 'NL', False)):
        base = geodesy.EnuFrame(lat, lon, 0.0)
        la0, lo0, _ = base.enu_to_geodetic(-110.0, -110.0, 0.0)
        fr = geodesy.EnuFrame(float(la0), float(lo0), 0.0)
        MLAT, MLON = 111320.0, 111320.0 * np.cos(np.radians(lat))
        def ll_line(pts):
            return [(lon + e / MLON, lat + n / MLAT) for e, n in pts]
        ways = [ll_line([(20, 100), (120, 100), (220, 100)]), ll_line([(120, 100), (120, 210)])]
        lines_ll = [[(lon + e / MLON, lat + n / MLAT) for e, n in ln] for ln in ([(20, 100), (120, 100), (220, 100)], [(120, 100), (120, 210)])]
        coords, part_off, ring_off, coord_off = [], [0], [0], [0]
        for ln in lines_ll:
            coords.extend(ln); coord_off.append(len(coords)); ring_off.append(len(coord_off) - 1); part_off.append(len(ring_off) - 1)
        f = mapgeom.Features(layer='roads', ids=np.array(['a', 'b'], object), kind=np.full(2, mapgeom.LINE, np.uint8),
                             part_off=np.array(part_off, np.int64), ring_off=np.array(ring_off, np.int64),
                             coord_off=np.array(coord_off, np.int64), lonlat=np.array(coords, np.float64),
                             attrs={'class': np.array(['residential', 'residential'], object),
                                    'subtype': np.array(['road', 'road'], object),
                                    'osm_sidewalk': np.array(['separate', ''], object),
                                    'osm_kerb': np.array(['flush', ''], object)},
                             rules={'surface': T.rules([(0, 'asphalt'), (1, 'asphalt')]),
                                    'width': T.rules([]), 'level': T.rules([]), 'flags': T.rules([]), 'subclass': T.rules([])})
        out[label] = run_one(label, fr, f, cc, True, lh)
    return out

REAL = [('au_kardinya', -32.08, 115.79, 'AU', True), ('gb_york', 53.960, -1.080, 'GB', True),
        ('de_munich', 48.137, 11.575, 'DE', False), ('nl_amsterdam', 52.367, 4.904, 'NL', False),
        ('ca_toronto', 43.653, -79.383, 'CA', False)]

def real_cells(md, surf, cache):
    out = {}
    for name, lat, lon, cc, lh in REAL:
        base = geodesy.EnuFrame(lat, lon, 0.0)
        la0, lo0, _ = base.enu_to_geodetic(-128.0, -128.0, 0.0)
        fr = geodesy.EnuFrame(float(la0), float(lo0), 0.0)
        keys = roads.cells_of_tile(fr, 0, 0)
        lkeys = roads.cells_of_tile(fr, 0, 0, 220)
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
        walks, rows = [], []
        flat = lambda la, lo: np.zeros(np.shape(la))
        try:
            chunks = roads.build_tile(fr, 0, 0, cells, flat, surf.urban, walks=walks, roads_out=rows, country=cc, left_hand=lh)
            out[name] = {'cells': [str(k) for k in keys], 'out': out_of(name, walks, rows, chunks)}
        except Exception as e:
            out[name] = {'error': f'{type(e).__name__}: {e}', 'cells': [str(k) for k in keys]}
    return out

def main():
    cache = os.path.abspath(a.cache); os.makedirs(cache, exist_ok=True)
    f = netfetch.Fetcher(stats_dir=os.path.join(cache, 'netstats'))
    md = mapdata.MapData(cache, f); surf = surface.Surface(md)
    res = {'synthetic': {}, 'real': {}}
    try:
        syn = synthetic()
        for k, v in syn.items():
            res['synthetic'][k] = {'sha256': digest(v)[0], 'bytes': digest(v)[1]}
        r = real_cells(md, surf, cache)
        for k, v in r.items():
            if 'error' in v:
                res['real'][k] = v
            else:
                res['real'][k] = {'cells': v['cells'], 'sha256': digest(v['out'])[0], 'bytes': digest(v['out'])[1]}
    finally:
        try: surf.close()
        except Exception: pass
        md.close(); f.close()
    with open(a.json, 'w') as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
    print(json.dumps(res, sort_keys=True))
main()
