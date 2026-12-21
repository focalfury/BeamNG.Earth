"""One-way roads meet a two-way road at their own lane, not its centre line (the user, 2026-10-25: one-way pairs ended in
the middle of the two-way road they join, and the reverse).

Overture (and OSM) join a one-way to a two-way at the two-way's centre line, so the one-way's carriageway, drawn about
its own centre, lands across the two-way's middle. Here each such end moves to the side of the two-way where traffic
goes the one-way's way: right of its direction of travel (left in left-hand countries), by a quarter of the two-way's
width, and the move fades out along the one-way over BLEND_M. Applied once to the roads layer when a cell is built
(mapdata), so the meshes, the grading and the AI graph all see the same lines.

Where two opposing one-way carriageways of a divided road (same name and class, V angle at most CONV_MAX_V_DEG, one
aligned two-way continuation of the same name: MYE-184 Stage 1; or a T-end pair against a cross street: Stage 2) meet
at one node, both ends move onto their own flank of that road, the lateral move fading over a blend long enough that
the two carriageways never cross (CONV_BLEND_FACTOR). The two carriageway ribbons then fill the two halves of the
continuation's width. The built road layer adds the matching convergence taper rows (roads.road_tapers), and the
position of the moved ends is recorded on the layer for them (_oneway_conv, keyed by feature id). The one-way sense
of an end is the layer's built `oneway` rule (Overture access restrictions, what road_specs gives Spec.oneway / dir),
falling back to the osm_oneway tag column: a merged feature's tag column can be empty in one cell copy while the
carriageway is one-way in every cell (MYE-197: a one-way carriageway must never be taken for a two-way cross street).

BNGE_ONEWAY_JOINS=0 turns it off.
"""
import math
import os

import numpy as np

import dmath

ON = os.environ.get("BNGE_ONEWAY_JOINS", "1") != "0"
VERSION = 3                 # 3: convergence reads the built oneway rule, not the per-cell osm_oneway tag column (MYE-197); 2: dual one-way convergence re-centering (MYE-184, Stage 1 + Stage 2)
BLEND_M = 20.0
TWO_WAY_W_M = 8.0         # a two-way's width when OpenStreetMap gives no lane count
LANE_M = 3.3
MAX_SHIFT_M = 5.0
KEY_DEG = 1e-6

# Convergence re-centering (MYE-184). Widths at decode time are estimated from the map's tags, the built specs later
# give the taper rows their real widths (roads.road_tapers); the geometry only needs the flanks in the right order.
CONV_MAX_V_DEG = 60.0     # V angle of the pair (15 m chords from the node)
CONV_CHORD_M = 15.0       # the chord whose bearings measure the V angle
CONV_BLEND_M = 8.0        # shortest convergence blend (shorter roads may merge faster than the old BLEND_M)
CONV_BLEND_FACTOR = 1.25  # the blend is this much longer than the minimum that keeps a carriageway from crossing its flank
CONV_DUAL_CLASSES = {"motorway", "trunk", "primary", "secondary", "tertiary"}
CONV_DUAL_MIN_W = 3.5     # roads.DUAL_MIN_W
# The built width model as the tags alone give it (roads.STYLE / ONEWAY_STYLE / LANE_W / PARKING_*): used only to place
# the ends; the taper rows use the specs road_specs made with land cover and walls.
_CONV_STYLE = {"motorway": 11.0, "trunk": 9.0, "primary": 8.0, "secondary": 7.5, "tertiary": 6.5,
               "residential": 6.0, "living_street": 5.0, "unclassified": 5.5, "service": 4.0, "track": 3.5,
               "unknown": 5.0}
_CONV_ONEWAY = {"primary": 6.5, "secondary": 6.5, "tertiary": 4.0, "residential": 3.5, "living_street": 3.5,
                "unclassified": 3.5, "service": 3.5, "unknown": 3.5}
_CONV_LANE_W = {"motorway": 4.0, "trunk": 3.8, "primary": 3.3, "secondary": 3.3, "tertiary": 3.1}
_CONV_LANE_W_DEFAULT = 3.0
_CONV_PARKING = {"residential", "tertiary", "secondary", "unclassified", "living_street"}
CONV_PARKING_M = 2.3      # roads.PARKING_M


def _onewayval(v):
    """1 one-way along the geometry, -1 against it, 0 two-way (earthfast onewayjoin's osmtags oneway column)."""
    if v is None:
        return 0
    s = str(v)
    return 1 if s in ("yes", "1", "true") else -1 if s == "-1" else 0


def left_hand_at(lat, lon):
    """Whether traffic drives on the left at (lat, lon): the cell's country from the regional border data
    (countrybounds, its bundled build), in navgraph / europeinfra's left-hand countries; False where the border data is
    absent (as before: right-hand) or the position is in no country. Used by mapdata's decode so the one-way moves
    (the lone end and the convergence flanks) follow the drive side, not an assumed right-hand traffic."""
    try:
        import countrybounds
        c = countrybounds.bundled().at(lat, lon)
        if not c:
            return False
        c = str(c).upper()
        import europeinfra
        if c in europeinfra.LEFT_HAND:
            return True
        import navgraph
        return c in navgraph.LEFT_HAND
    except Exception:       # noqa: BLE001 (no border data: as before, right-hand)
        return False


def _txt(col, i):
    if col is None:
        return ""
    v = col[i]
    if v is None:
        return ""
    if isinstance(v, float) and math.isnan(v):
        return ""
    return str(v)


def _lanes(lanes, i):
    if lanes is None or i >= len(lanes):
        return None
    try:
        v = float(lanes[i])
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and 1.0 <= v <= 12.0 else None


def est_width(cls, oneway, lanes):
    """The road's width in metres from the map's class, one-way sense and lane count, as the decoded tags give it: the
    built width formula without land cover (a two-way town street of at most two lanes carries its parking lanes, a
    wider one does not). For placing one-way ends on a continuation's flanks; road_tapers uses the built specs."""
    lw = _CONV_LANE_W.get(cls, _CONV_LANE_W_DEFAULT)
    if lanes is not None:
        w = lanes * lw
    elif oneway:
        w = _CONV_ONEWAY.get(cls, _CONV_STYLE.get(cls, 5.0))
    else:
        w = _CONV_STYLE.get(cls, 5.0)
    if not oneway and cls in _CONV_PARKING and (lanes is None or lanes <= 2):
        w += 2.0 * CONV_PARKING_M
    return max(float(w), 0.5)


def conv_targets(wi, wj, wc, min_w=CONV_DUAL_MIN_W):
    """(width of arm i, width of arm j) at the convergence node: wc split in proportion to the arms' widths, each at
    least min_w and leaving the other at least min_w (DUAL_MIN_W: a carriageway keeps one lane). The two sum to wc."""
    wi, wj, wc = max(float(wi), 0.0), max(float(wj), 0.0), max(float(wc), 2.0 * min_w)
    s = wi + wj
    ti = wc * (wi / s if s > 0 else 0.5)
    ti = min(max(ti, min_w), wc - min_w)
    return ti, wc - ti


def conv_span(wc, a_sum, arm_sum=None, blend_m=None, factor=None):
    """Blend length (m) at a convergence joint: long enough that each carriageway's lateral edge stays on its own side
    as it moves outward (o_i / sin(theta_i)) and that a width easing back out to arms wider than the continuation
    never outgrows the separation between the arms (1 + 1.5 (arm_sum - wc) / wc for the smootherstep's 1.5 peak
    slope), at least CONV_BLEND_M. a_sum: the pair's lateral separation rate along the spread axis; arm_sum: the two
    arms' widths before the taper (None: no width-growth term)."""
    blend = CONV_BLEND_M if blend_m is None else float(blend_m)
    fac = CONV_BLEND_FACTOR if factor is None else float(factor)
    if arm_sum is not None and wc > 0:
        fac = max(fac, 1.0 + 1.5 * max(0.0, float(arm_sum) - float(wc)) / float(wc))
    if a_sum <= 1e-9:
        return blend
    return max(blend, fac * (float(wc) / 2.0) / float(a_sum))


def _angle(u, v):
    """Angle (degrees, 0..180) between two unit vectors (east, north)."""
    d = u[0] * v[0] + u[1] * v[1]
    c = u[0] * v[1] - u[1] * v[0]
    return abs(math.degrees(dmath.atan2(c, d)))


def _unit(dx, dy):
    l = math.hypot(dx, dy)
    return (dx / l, dy / l) if l > 1e-12 else None


def _chord(feats, i, start, stop, step, mx, my):
    """(unit vector east/north, length available) from point start outward along the ring toward stop, at most step m
    from the endpoint's chord (land at most at the last point). None when the line has no length there."""
    ll = feats.lonlat
    p0 = ll[start]
    cum = 0.0
    prev = start
    sgn = 1 if stop > start else -1
    j = start
    while j != stop:
        j += sgn
        q = ll[j]
        seg = math.hypot((float(q[0]) - float(ll[prev][0])) * mx, (float(q[1]) - float(ll[prev][1])) * my)
        if cum + seg >= step:
            t = (step - cum) / seg if seg > 1e-12 else 1.0
            px = ll[prev][0] + t * (q[0] - ll[prev][0])
            py = ll[prev][1] + t * (q[1] - ll[prev][1])
            return _unit((float(px) - float(p0[0])) * mx, (float(py) - float(p0[1])) * my), step
        cum += seg
        prev = j
    return _unit((float(ll[j][0]) - float(p0[0])) * mx, (float(ll[j][1]) - float(p0[1])) * my), cum


def _oneway_rule(feats, i):
    """Feature i's one-way sense from the layer's built 'oneway' rule (+1 along the geometry, -1 against, 0 two-way or
    no rule): Overture's access restrictions, the source road_specs gives the built Spec.oneway / dir. A merged
    feature's osm_oneway tag column can be empty in one cell copy (the joined tag came from another of its ways) while
    the rule still has the carriageway one-way in every cell: convergence must read the same sense as the built road."""
    rules = getattr(feats, "rules", None)
    t = None if not rules else rules.get("oneway")
    if t is None or len(t.feature) == 0:
        return 0
    try:
        j = t.major(i)
        v = float(t.value[j]) if j is not None and j >= 0 else 0.0
    except (AttributeError, IndexError, TypeError, ValueError):
        return 0
    if not math.isfinite(v) or v == 0.0:
        return 0
    return 1 if v > 0 else -1


def _ends(feats, cls_col, ow_col, lanes_col, need=None):
    """Every road end of feats' first rings: dicts {i, a, b, end, sgn, lon, lat, ow, cls, name, lanes, width,
    travel_out}. One-way and two-way ends alike; need: only classes in this set."""
    out = []
    ll = feats.lonlat
    n = len(feats)
    for i in range(n):
        cls = _txt(cls_col, i)
        if need is not None and cls not in need:
            continue
        try:
            p0 = int(feats.part_off[i])
            r = int(feats.ring_off[p0])
            a = int(feats.coord_off[r])
            b = int(feats.coord_off[r + 1]) - 1
        except (IndexError, ValueError):
            continue
        if b <= a:
            continue
        ow = _oneway_rule(feats, i)
        if ow == 0:
            ow = _onewayval(ow_col[i]) if ow_col is not None else 0
        ln = _lanes(lanes_col, i)
        name = _txt(feats.attrs.get("name"), i)
        w = est_width(cls, ow != 0, ln)
        for end, sgn in ((a, 1), (b, -1)):
            out.append({"i": i, "a": a, "b": b, "end": end, "sgn": sgn, "lon": float(ll[end, 0]),
                        "lat": float(ll[end, 1]), "ow": ow, "cls": cls, "name": name, "lanes": ln,
                        "width": w, "travel_out": ow * sgn})
    return out


def _left(u):
    return (-u[1], u[0])


def _find_pairs(arms):
    """Valid opposing one-way pairs among arms at one node, each arm used once: ((p, q, V angle), ...)."""
    cands = []
    for x in range(len(arms)):
        for y in range(x + 1, len(arms)):
            p, q = arms[x], arms[y]
            if p["name"] == "" or p["name"] != q["name"] or p["cls"] != q["cls"]:
                continue
            if p["travel_out"] * q["travel_out"] >= 0:
                continue
            vp, vq = p.get("v"), q.get("v")
            if vp is None or vq is None:
                continue
            ang = _angle(vp, vq)
            if ang > CONV_MAX_V_DEG:
                continue
            if p["width"] + q["width"] <= 0:
                continue
            cands.append((ang, x, y))
    cands.sort(key=lambda t: (t[0], t[1], t[2]))
    used, out = set(), []
    for ang, x, y in cands:
        if x in used or y in used:
            continue
        used.update((x, y))
        out.append((arms[x], arms[y], ang))
    return out


def _sides_vs(p, q, axis):
    """(+1/-1 for p, +1/-1 for q) on the left/right of axis (left = _left(axis)): the arms' own sides when they are
    opposite; when both lie on one side (an off-bisector continuation) the one farther from the axis keeps its side."""
    n = _left(axis)
    lp = p["u"][0] * n[0] + p["u"][1] * n[1]
    lq = q["u"][0] * n[0] + q["u"][1] * n[1]
    sp = 1 if lp >= 0 else -1
    sq = 1 if lq >= 0 else -1
    if sp != sq and abs(lp) > 1e-9 and abs(lq) > 1e-9:
        return sp, sq
    if lp * lq > 0:
        if sp > 0:
            return (1, -1) if abs(lp) >= abs(lq) else (-1, 1)
        return (-1, 1) if abs(lp) >= abs(lq) else (1, -1)
    return (1, -1) if abs(lp) >= abs(lq) else (-1, 1)


def _move_arm(ll, arm, delta_x, delta_y, mx, my, span):
    """Move first-ring points of arm within span m (radial from its endpoint) by (delta_x, delta_y) m, fading linearly
    to zero at span; returns whether any point moved."""
    lon0, lat0 = arm["lon"], arm["lat"]
    moved = False
    step = arm["sgn"]
    j = arm["end"]
    stop = arm["b"] if step > 0 else arm["a"]
    while True:
        d = math.hypot((float(ll[j, 0]) - lon0) * mx, (float(ll[j, 1]) - lat0) * my)
        t = 1.0 - d / span if span > 0 else 0.0
        if t <= 0.0:
            break
        ll[j, 0] += delta_x * t / mx
        ll[j, 1] += delta_y * t / my
        moved = True
        if j == stop:
            break
        j += step
    return moved


def convergence(feats, left_hand=False):
    """The dual one-way convergence re-centering in place: returns (number of arms moved, metadata {fid: [entry]})."""
    if len(feats) == 0:
        return 0, {}
    name_col = feats.attrs.get("name")
    cls_col = feats.attrs.get("class")
    ow_col = feats.attrs.get("osm_oneway")
    if name_col is None or cls_col is None or ow_col is None:
        return 0, {}
    lanes_col = feats.attrs.get("osm_lanes")
    ends = _ends(feats, cls_col, ow_col, lanes_col, need=CONV_DUAL_CLASSES)
    if not ends:
        return 0, {}
    ll = feats.lonlat
    at = {}
    for e in ends:
        key = (round(e["lon"] / KEY_DEG), round(e["lat"] / KEY_DEG))
        at.setdefault(key, []).append(e)
    moved, meta = 0, {}
    for key in sorted(at):
        group = at[key]
        arms0 = [e for e in group if e["ow"] != 0]
        if len(arms0) < 2:
            continue
        twos = [e for e in group if e["ow"] == 0]
        if not twos:
            continue
        e0 = group[0]
        mx = 111320.0 * dmath.cos(math.radians(e0["lat"]))
        my = 110540.0
        for e in group:
            c = _chord(feats, e["i"], e["end"], e["b"] if e["end"] == e["a"] else e["a"], CONV_CHORD_M, mx, my)
            if c is not None and c[0] is not None:
                e["u"] = e["v"] = c[0]
            else:
                e["u"] = e["v"] = None
        arms = [e for e in arms0 if e.get("u") is not None]
        pairs = _find_pairs(arms)
        for p, q, _ang in pairs:
            b = _unit(p["u"][0] + q["u"][0], p["u"][1] + q["u"][1])
            if b is None:
                continue
            opp = (-b[0], -b[1])
            # Stage 1: one aligned same-name two-way continuation within CONV_MAX_V_DEG of the opposite bisector
            cont, best = None, CONV_MAX_V_DEG + 1e-9
            for c in twos:
                if c.get("u") is None or c["name"] == "" or c["name"] != p["name"]:
                    continue
                a = _angle(c["u"], opp)
                if a <= CONV_MAX_V_DEG and (a < best - 1e-9 or (abs(a - best) <= 1e-9
                                                                and c["i"] < (cont["i"] if cont else 10 ** 9))):
                    cont, best = c, a
            stage = 1 if cont is not None else 0
            if cont is None:
                # Stage 2: divided T-end pair against a cross two-way road: a two-way end at the node roughly across
                # the pair's stem (60..120 deg from the opposite bisector), not an aligned continuation.
                near = None
                for c in twos:
                    if c.get("u") is None:
                        continue
                    a = _angle(c["u"], opp)
                    if a <= CONV_MAX_V_DEG or a > 120.0:
                        continue
                    score = abs(a - 90.0)
                    if near is None or score < near[0] - 1e-9 or (abs(score - near[0]) <= 1e-9 and c["i"] < near[1]["i"]):
                        near = (score, c)
                if near is None:
                    continue
                cont = near[1]
                stage = 2
            cw = est_width(cont["cls"], False, cont["lanes"])
            ti, tj = conv_targets(p["width"], q["width"], cw)
            oi, oj = (cw - ti) / 2.0, (cw - tj) / 2.0
            flank = 0.0
            flank_side = 0.0
            flank_n = (0.0, 0.0)
            sep = None
            if stage == 1:
                n = _left(cont["u"])
                # each carriageway takes the continuation's lane on its side of travel: the one leaving the node on
                # the right-hand side of the continuation's travel (left-hand countries: on its left)
                sgn_hand = -1.0 if left_hand else 1.0
                si, sj = sgn_hand * p["travel_out"], sgn_hand * q["travel_out"]
                ai = abs(p["u"][0] * n[0] + p["u"][1] * n[1])
                aj = abs(q["u"][0] * n[0] + q["u"][1] * n[1])
                sep = n
            else:
                # Stage 2: the cross street's flank on the pair's side (the carriageways stop at its edge, not at its
                # centre line), and the two mouths part along the cross street on its continuation's side of the node
                n = _left(b)
                ai = abs(p["u"][0] * n[0] + p["u"][1] * n[1])
                aj = abs(q["u"][0] * n[0] + q["u"][1] * n[1])
                nc = _left(cont["u"])
                side_c = 1.0 if (b[0] * nc[0] + b[1] * nc[1]) >= 0 else -1.0
                flank = cw / 2.0            # the cross street's edge; each arm's own half width is added below
                flank_side = side_c
                flank_n = nc
                sep = cont["u"]
                si = sj = 0.0
            asum = ai + aj
            if asum <= 1e-6:
                continue
            clon, clat = cont["lon"], cont["lat"]
            mx_c = 111320.0 * dmath.cos(math.radians(clat))
            my_c = 110540.0
            if stage == 2:
                # both mouths on the cross street's flank, the arm that points farther along it farther along it:
                # the two stay ordered (never cross) and the mouths sit on the continuation's side of the node
                d = oi + oj
                pj = p["u"][0] * sep[0] + p["u"][1] * sep[1]
                qj = q["u"][0] * sep[0] + q["u"][1] * sep[1]
                lo_t, hi_t = 0.5 * d, 1.5 * d
                if pj > qj or (abs(pj - qj) <= 1e-9 and str(feats.ids[p["i"]]) < str(feats.ids[q["i"]])):
                    pi_t, qi_t = hi_t, lo_t
                else:
                    pi_t, qi_t = lo_t, hi_t
                arms_off = ((p, q, si, pi_t, oi, ti), (q, p, sj, qi_t, oj, tj))
            else:
                arms_off = ((p, q, si, oi, 0.0, 0.0), (q, p, sj, oj, 0.0, 0.0))
            targets = []
            for arm, other, s, off, _o_arm, t_arm in arms_off:
                if stage == 2:
                    # the arm's ribbon ends flush with the cross street's edge (centre half its own target width out)
                    fo = flank_side * (flank + t_arm / 2.0)
                    tx = clon * mx_c + fo * flank_n[0] + off * sep[0]
                    ty = clat * my_c + fo * flank_n[1] + off * sep[1]
                else:
                    # P = C + s * off * n (east/north metres), delta from the arm's own end
                    tx = clon * mx_c + s * off * sep[0]
                    ty = clat * my_c + s * off * sep[1]
                dx, dy = tx - arm["lon"] * mx_c, ty - arm["lat"] * my_c
                targets.append((arm, other, s, tx, ty, dx, dy, math.hypot(dx, dy)))
            # the blend is long enough for the widest move to fade smoothly too (a mouth shifted back along the cross
            # street's flank must not fold its arm's first points)
            span = max(conv_span(cw, asum, p["width"] + q["width"]),
                       2.0 * max(t[-1] for t in targets))
            for arm, other, s, _tx, _ty, dx, dy, d0 in targets:
                if d0 <= 1e-9:
                    continue
                mx_a = 111320.0 * dmath.cos(math.radians(arm["lat"]))
                if _move_arm(ll, arm, dx, dy, mx_a, my_c, span):
                    moved += 1
                    fid = str(feats.ids[arm["i"]])
                    meta.setdefault(fid, []).append({
                        "joint": (float(clon), float(clat)),
                        "end": (float(ll[arm["end"], 0]), float(ll[arm["end"], 1])),
                        "axis": (float(n[0]), float(n[1])),
                        "side": int(s), "u": (float(arm["u"][0]), float(arm["u"][1])), "a_sum": float(asum),
                        "stage": stage, "cont": str(feats.ids[cont["i"]]), "sib": str(feats.ids[other["i"]]),
                        "w0": (float(arm["width"]), float(other["width"])), "cw0": float(cw),
                        "span": float(span)})
    return moved, meta


def apply(feats, left_hand=False):
    """Moves one-way ends in place (feats.lonlat): the lone one-way end rule (earthfast onewayjoin::oneway_join_ends)
    and the dual one-way convergence re-centering (convergence, MYE-184). Returns the number of ends moved.
    Input contract (R2a): feats.lonlat an exact C-contiguous float64 numpy array of 2+ columns (a read-only one is
    refused at the first move, as numpy refused the write), int64 offsets, osm_oneway a column of the contract,
    osm_lanes None, an int64 array (passed as float64) or a float64 array; anything else TypeError."""
    if not ON or len(feats) == 0 or "osm_oneway" not in feats.attrs:
        return 0
    import fast
    fast.require(452, "oneway_join_ends")
    # (convergence runs on the shared ends as the map gives them, before the lone-end move: at a convergence node the
    # lone-end rule skipped every end because another one-way touched the node)
    cmoved, cmeta = convergence(feats, left_hand)
    if cmeta:
        feats.__dict__["_oneway_conv"] = cmeta
    lanes = feats.attrs.get("osm_lanes")
    if lanes is not None and getattr(lanes, "dtype", None) is not None and lanes.dtype.kind in "iu":
        # (osmtags.join makes an int64 column when every road has a lane count, as numpy did before the port; the
        # removed Python read float(lanes[j]): exact for any lane count, so the same widths; Codex on d4bd7eb4)
        lanes = lanes.astype(np.float64)
    return cmoved + fast._ef.oneway_join_ends(feats.lonlat, feats.part_off, feats.ring_off, feats.coord_off,
                                              feats.attrs.get("osm_oneway"), lanes, bool(left_hand),
                                              len(feats))
