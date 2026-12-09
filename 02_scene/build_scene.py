"""I-5 corridor scene from OpenStreetMap: freeway carriageways, nearby buildings, overpass decks, ground.

Outputs (local metres, origin at the corridor window centre, x east / y north):
  02_scene/sd/meshes/{buildings,overpasses,ground}.ply, vehicle meshes car/van/truck.ply (unit placement at origin)
  02_scene/sd/sd.xml          Mitsuba scene for Sionna RT
  02_scene/sd/corridor.json   two carriageway polylines (northbound / southbound), RSU sites, chainage
  02_scene/sd/buildings.geojson, scene_meta.json

Heights: OSM height, else building:levels x 3.5 m, else 12 m (recorded per building). Overpasses: OSM bridges
crossing the freeway, flat decks at ~7 m (approximate). The freeway itself is modelled at ground level.
Run:  python 02_scene/build_scene.py
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import osmnx as ox
import trimesh
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box
from shapely.ops import linemerge, substring, unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.cfg import load_config, p, save_json  # noqa: E402


def parse_len(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).lower().replace("m", "").strip()
    try:
        if "'" in s or "ft" in s:
            return float(s.replace("ft", "").replace("'", "").strip()) * 0.3048
        return float(s.split(";")[0])
    except ValueError:
        return None


def polys(g):
    if g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    return [q for q in getattr(g, "geoms", []) if isinstance(q, Polygon)]


def flat(poly_geom, z=0.0):
    ms = []
    for q in polys(poly_geom):
        v2, f = trimesh.creation.triangulate_polygon(q)
        ms.append(trimesh.Trimesh(np.column_stack([v2, np.full(len(v2), z)]), f))
    m = trimesh.util.concatenate(ms)
    flip = m.face_normals[:, 2] < 0
    if flip.any():
        fc = m.faces.copy(); fc[flip] = fc[flip][:, ::-1]
        m = trimesh.Trimesh(m.vertices, fc)
    return m


def vehicle_mesh(L, W, H):
    """Rounded-ish vehicle body: lower box + cabin (cars/vans) or a box (trucks), centred at x=y=0, z from 0."""
    body = trimesh.creation.box((L, W, H * 0.62))
    body.apply_translation((0, 0, 0.25 + H * 0.31))
    if L > 8:     # truck: tractor + trailer box
        trailer = trimesh.creation.box((L * 0.78, W, H - 0.9)); trailer.apply_translation((-L * 0.11, 0, 0.9 + (H - 0.9) / 2))
        cab = trimesh.creation.box((L * 0.2, W * 0.95, H * 0.75)); cab.apply_translation((L * 0.39, 0, 0.5 + H * 0.375))
        return trimesh.util.concatenate([trailer, cab])
    cabin = trimesh.creation.box((L * 0.55, W * 0.9, H * 0.38)); cabin.apply_translation((-L * 0.05, 0, 0.25 + H * 0.62 + H * 0.19))
    return trimesh.util.concatenate([body, cabin])


def main():
    cfg = load_config()
    a = cfg["area"]
    out = p(cfg["scene"]["dir"])
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(p("02_scene/osm_cache"))
    bbox = tuple(a["bbox"])
    print("Downloading OSM motorways / bridges / buildings ...", flush=True)
    roads = ox.features.features_from_bbox(bbox, tags={"highway": ["motorway", "motorway_link", "trunk", "primary",
                                                                    "secondary", "tertiary", "residential"]})
    blds = ox.features.features_from_bbox(bbox, tags={"building": True})
    crs = blds.estimate_utm_crs()
    roads, blds = roads.to_crs(crs), blds.to_crs(crs)
    roads = roads[roads.geometry.geom_type.isin(["LineString", "MultiLineString"])]
    ref = roads.get("ref").astype(str) if "ref" in roads else gpd.pd.Series("", index=roads.index)
    i5 = roads[(roads["highway"] == "motorway") & ref.str.contains(r"I 5\b", regex=True)]
    # one carriageway per direction: merge the I-5 ways, group by heading (north- vs southbound)
    merged = linemerge(unary_union(list(i5.geometry)))
    lines = list(merged.geoms) if isinstance(merged, MultiLineString) else [merged]
    focus = gpd.GeoSeries([Point(a["focus_latlon"][1], a["focus_latlon"][0])], crs="EPSG:4326").to_crs(crs).iloc[0]
    by_dir = {"nb": [], "sb": []}
    for ln in lines:
        c = np.asarray(ln.coords)
        by_dir["nb" if c[-1, 1] > c[0, 1] else "sb"].append(ln)
    car = {}
    for k, ls in by_dir.items():
        best = min(ls, key=lambda l: l.distance(focus) - 1e-3 * l.length)   # closest long line to the focus
        s0 = best.project(focus)
        half = a["corridor_length_m"] / 2
        lo, hi = max(0, s0 - half), min(best.length, s0 + half)
        car[k] = substring(best, lo, hi)
        print(f"{k}: carriageway {car[k].length:.0f} m (source line {best.length:.0f} m)")
    centre_line = car["nb"]
    c0 = np.asarray(centre_line.interpolate(0.5, normalized=True).coords)[0]
    ox0, oy0 = float(c0[0]), float(c0[1])
    shift = lambda g: __import__("shapely.affinity", fromlist=["translate"]).translate(g, -ox0, -oy0)  # noqa: E731
    car = {k: shift(v) for k, v in car.items()}
    corridor = unary_union([v.buffer(18) for v in car.values()])
    near = unary_union([v.buffer(a["building_buffer_m"]) for v in car.values()])
    # buildings
    blds = blds[blds.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
    rows = []
    for _, r in blds.iterrows():
        g = shift(r.geometry.buffer(0)).intersection(near).difference(corridor.buffer(4))
        h, src = parse_len(r.get("height")), "osm_height"
        if h is None:
            lv = parse_len(r.get("building:levels"))
            h, src = (lv * a["level_height_m"], "osm_levels") if lv else (a["default_building_height_m"], "default")
        h = max(h, a["min_building_height_m"])
        for q in polys(g.simplify(0.3)):
            if q.area > 12:
                rows.append({"geometry": q, "height_m": h, "height_src": src})
    B = gpd.GeoDataFrame(rows, crs=None)
    meshes = [trimesh.creation.extrude_polygon(r.geometry, r.height_m) for _, r in B.iterrows()]
    bm = trimesh.util.concatenate(meshes)
    bm.export(out / "meshes/buildings.ply")
    # overpasses: non-motorway bridges that cross the corridor
    br = roads[(roads.get("bridge").astype(str) == "yes") & (roads["highway"] != "motorway")] if "bridge" in roads else roads.iloc[:0]
    decks = []
    for _, r in br.iterrows():
        g = shift(r.geometry)
        if not g.intersects(corridor):
            continue
        d = g.buffer(7.0, cap_style=2).intersection(corridor.buffer(10))
        for q in polys(d):
            if q.area > 30:
                m = trimesh.creation.extrude_polygon(q, a["overpass_deck_thickness_m"])
                m.apply_translation((0, 0, a["overpass_deck_z_m"]))
                decks.append(m)
    has_decks = len(decks) > 0
    if has_decks:
        trimesh.util.concatenate(decks).export(out / "meshes/overpasses.ply")
    ext = near.buffer(20).bounds
    flat(box(*ext)).export(out / "meshes/ground.ply")
    for name, v in cfg["traffic"]["vehicles"].items():
        vehicle_mesh(v["length"], v["width"], v["height"]).export(out / f"meshes/veh_{name}.ply")
    # RSU sites: every spacing along the NB carriageway, alternating sides, sectors along the road
    rs = cfg["rsu"]
    L = car["nb"].length
    sites = []
    for k, s in enumerate(np.arange(rs["spacing_m"] / 2, L, rs["spacing_m"])):
        pt = np.asarray(car["nb"].interpolate(s).coords)[0]
        p2 = np.asarray(car["nb"].interpolate(min(L, s + 5)).coords)[0]
        p1 = np.asarray(car["nb"].interpolate(max(0, s - 5)).coords)[0]
        t = (p2 - p1) / np.linalg.norm(p2 - p1)
        nrm = np.array([-t[1], t[0]])
        # alternate sides; the SB carriageway lies on one side of NB, so the offset is from the median midpoint
        sb_pt = np.asarray(car["sb"].interpolate(car["sb"].project(Point(*pt))).coords)[0]
        mid = (pt + sb_pt) / 2
        side = 1 if k % 2 == 0 else -1
        pos = mid + side * nrm * (rs["side_offset_m"] + np.linalg.norm(pt - sb_pt) / 2)
        head = np.degrees(np.arctan2(t[1], t[0]))
        toe = rs["sector_toe_in_deg"] * (-side)
        sites.append({"id": k, "x": float(pos[0]), "y": float(pos[1]), "z": rs["height_m"], "chainage_m": float(s),
                      "sectors_yaw_deg": [float(head + toe), float(head + 180 - toe)]})
    sc = cfg["scene"]
    shapes = [("buildings", sc["building_material"]), ("ground", sc["ground_material"])] + \
             ([("overpasses", "concrete")] if has_decks else [])
    xml = '<scene version="2.1.0">\n'
    for mtype in sorted({m for _, m in shapes}):
        xml += (f'    <bsdf type="itu-radio-material" id="itu_{mtype}">\n        <string name="type" value="{mtype}"/>\n'
                f'        <float name="thickness" value="0.3"/>\n    </bsdf>\n')
    for name, mtype in shapes:
        xml += (f'    <shape type="ply" id="mesh-{name}">\n        <string name="filename" value="meshes/{name}.ply"/>\n'
                f'        <boolean name="face_normals" value="true"/>\n        <ref id="itu_{mtype}" name="bsdf"/>\n    </shape>\n')
    xml += "</scene>\n"
    (out / "sd.xml").write_text(xml, encoding="utf-8")
    json.dump({"nb": np.asarray(car["nb"].coords)[:, :2].tolist(), "sb": np.asarray(car["sb"].coords)[:, :2].tolist(),
               "sites": sites, "origin_utm": [ox0, oy0], "crs": str(crs)}, open(out / "corridor.json", "w"))
    B.to_file(out / "buildings.geojson", driver="GeoJSON")
    save_json({"area": a["name"], "crs": str(crs), "origin_utm": [ox0, oy0], "corridor_m": {k: v.length for k, v in car.items()},
               "num_buildings": int(len(B)), "num_triangles": int(len(bm.faces)), "overpass_decks": len(decks),
               "height_sources": B["height_src"].value_counts().to_dict(), "rsu_sites": len(sites),
               "data": ["(c) OpenStreetMap contributors, ODbL"]}, f"{sc['dir']}/scene_meta.json")
    print(f"{len(B)} buildings, {len(decks)} overpass decks, {len(sites)} RSU sites; heights:",
          B["height_src"].value_counts().to_dict())


if __name__ == "__main__":
    main()
