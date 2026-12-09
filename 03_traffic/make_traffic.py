"""SUMO traffic on the two I-5 carriageways (4 lanes each), 10 Hz trajectories for each scenario.

Network: one edge per direction following the OSM carriageway shape (local metres). Flows of cars / vans / trucks
(SUMO default car-following and lane changing). Free flow, a 25 % truck scenario, and a congested scenario.
Output: 03_traffic/traj_<scenario>.npz with per-step arrays (after warm-up) of vehicle id, type, centre x/y,
heading (rad, math convention), speed, direction (0 nb, 1 sb); 'connected' marks receiving cars.

Run:  python 03_traffic/make_traffic.py
"""
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.cfg import load_config, p  # noqa: E402

import sumo  # noqa: E402

BIN = Path(sumo.SUMO_HOME) / "bin"
OUT = ROOT / "03_traffic"
TYPES = {"car": 0, "van": 1, "truck": 2}


def write_net(cfg, cor):
    tc = cfg["traffic"]
    nod = ['<nodes>']
    edg = ['<edges>']
    for d in ("nb", "sb"):
        pts = np.asarray(cor[d])
        nod.append(f'  <node id="{d}0" x="{pts[0, 0]:.2f}" y="{pts[0, 1]:.2f}"/>')
        nod.append(f'  <node id="{d}1" x="{pts[-1, 0]:.2f}" y="{pts[-1, 1]:.2f}"/>')
        shape = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        edg.append(f'  <edge id="{d}" from="{d}0" to="{d}1" numLanes="{tc["lanes_per_direction"]}" '
                   f'speed="{tc["speed_limit_mps"]}" shape="{shape}"/>')
    (OUT / "i5.nod.xml").write_text("\n".join(nod + ["</nodes>"]))
    (OUT / "i5.edg.xml").write_text("\n".join(edg + ["</edges>"]))
    subprocess.run([str(BIN / "netconvert"), "-n", str(OUT / "i5.nod.xml"), "-e", str(OUT / "i5.edg.xml"),
                    "-o", str(OUT / "i5.net.xml"), "--offset.disable-normalization", "true",
                    "--no-turnarounds", "true"], check=True)


def write_routes(cfg, name, sc):
    tc = cfg["traffic"]
    v = tc["vehicles"]
    end = tc["warmup_s"] + tc["duration_s"]
    sf = sc["speed_factor"]
    r = ['<routes>',
         f'  <vType id="car" vClass="passenger" length="{v["car"]["length"]}" width="{v["car"]["width"]}" maxSpeed="36" speedFactor="{sf}" speedDev="0.1"/>',
         f'  <vType id="van" vClass="delivery" length="{v["van"]["length"]}" width="{v["van"]["width"]}" maxSpeed="33" speedFactor="{sf}" speedDev="0.1"/>',
         f'  <vType id="truck" vClass="truck" length="{v["truck"]["length"]}" width="{v["truck"]["width"]}" maxSpeed="27" speedFactor="{min(sf, 0.9)}" speedDev="0.05" accel="1.0" decel="3.5"/>']
    share = {"truck": sc["truck_share"]}
    for k, s in tc["mix_non_truck"].items():
        share[k] = (1 - sc["truck_share"]) * s
    for d in ("nb", "sb"):
        r.append(f'  <route id="r_{d}" edges="{d}"/>')
        for k, s in share.items():
            r.append(f'  <flow id="{d}_{k}" type="{k}" route="r_{d}" begin="0" end="{end}" '
                     f'vehsPerHour="{sc["flow_vph_per_dir"] * s:.0f}" departLane="random" departSpeed="desired"/>')
    r.append('</routes>')
    (OUT / f"{name}.rou.xml").write_text("\n".join(r))


def run(cfg, name, seed):
    tc = cfg["traffic"]
    end = tc["warmup_s"] + tc["duration_s"]
    fcd = OUT / f"{name}.fcd.xml"
    subprocess.run([str(BIN / "sumo"), "-n", str(OUT / "i5.net.xml"), "-r", str(OUT / f"{name}.rou.xml"),
                    "--step-length", str(tc["step_s"]), "--begin", "0", "--end", str(end), "--seed", str(seed),
                    "--fcd-output", str(fcd), "--fcd-output.attributes", "x,y,angle,type,speed,lane",
                    "--no-step-log", "true", "--no-warnings", "true", "--lanechange.duration", "2"], check=True)
    return fcd


def parse(cfg, fcd, seed):
    tc = cfg["traffic"]
    rng = np.random.default_rng(seed)
    conn = {}
    steps = []
    for _, el in ET.iterparse(fcd, events=("end",)):
        if el.tag != "timestep":
            continue
        t = float(el.get("time"))
        if t + 1e-6 < tc["warmup_s"]:
            el.clear(); continue
        rows = []
        for v in el.findall("vehicle"):
            vid, typ = v.get("id"), v.get("type")
            ang = np.deg2rad(90 - float(v.get("angle")))       # SUMO: degrees clockwise from north
            L = tc["vehicles"][typ]["length"]
            x = float(v.get("x")) - np.cos(ang) * L / 2            # SUMO position = front bumper
            y = float(v.get("y")) - np.sin(ang) * L / 2
            if vid not in conn:
                conn[vid] = typ != "truck" and rng.random() < tc["connected_fraction"]
            rows.append((vid, TYPES[typ], x, y, ang, float(v.get("speed")), 0 if vid.startswith("nb") else 1, conn[vid]))
        steps.append((t - tc["warmup_s"], rows))
        el.clear()
    ids = sorted({r[0] for _, rows in steps for r in rows})
    idx = {k: i for i, k in enumerate(ids)}
    T, V = len(steps), len(ids)
    A = {k: np.full((T, V), np.nan, np.float32) for k in ("x", "y", "heading", "speed")}
    present = np.zeros((T, V), bool)
    typ = np.zeros(V, np.int8); dirn = np.zeros(V, np.int8); con = np.zeros(V, bool)
    for ti, (_, rows) in enumerate(steps):
        for vid, ty, x, y, h, s, d, c in rows:
            j = idx[vid]
            present[ti, j] = True
            A["x"][ti, j], A["y"][ti, j], A["heading"][ti, j], A["speed"][ti, j] = x, y, h, s
            typ[j], dirn[j], con[j] = ty, d, c
    return {"t": np.array([s[0] for s in steps], np.float32), "ids": np.array(ids), "type": typ, "dir": dirn,
            "connected": con, "present": present, **A}


def main():
    cfg = load_config()
    cor = json.load(open(p(cfg["scene"]["dir"]) / "corridor.json"))
    os.environ.setdefault("SUMO_HOME", str(sumo.SUMO_HOME))
    write_net(cfg, cor)
    for k, (name, sc) in enumerate(cfg["traffic"]["scenarios"].items()):
        write_routes(cfg, name, sc)
        fcd = run(cfg, name, cfg["seed"] + k)
        tr = parse(cfg, fcd, cfg["seed"] + k)
        np.savez_compressed(OUT / f"traj_{name}.npz", **tr)
        n_t = tr["present"].sum(1)
        print(f"{name}: {len(tr['ids'])} vehicles ({(tr['type'] == 2).sum()} trucks, {tr['connected'].sum()} connected), "
              f"{n_t.mean():.0f} on the corridor at a time, mean speed {np.nanmean(tr['speed']):.1f} m/s", flush=True)
        fcd.unlink()


if __name__ == "__main__":
    main()
