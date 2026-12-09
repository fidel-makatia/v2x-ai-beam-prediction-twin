"""Time-series 28 GHz channels on the I-5 corridor: every 100 ms, move all vehicles (metal meshes) to their SUMO
positions, put receivers on the roofs of the connected cars, ray-trace, and store per-beam received power for every
RSU sector (64-beam grid codebook on an 8x8 TR 38.901 panel; isotropic car antenna).

Output 04_channels/ch_<scenario>.npz:
  rx_vid (T, R) vehicle index or -1 | pa (T, R, S, 64) float16 dBm | los (T, R, S) | vblock (T, R, S) LOS path
  blocked by a vehicle body (geometric check) | rx_xyz (T, R, 3) | rx_speed, rx_heading (T, R)
Run:  python 04_channels/make_channels.py [--steps 20] [--scenario free]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mitsuba as mi  # noqa: E402
import sionna.rt as rt  # noqa: E402
from sionna.rt import ITURadioMaterial, PathSolver, PlanarArray, Receiver, SceneObject, Transmitter  # noqa: E402

from common.cfg import load_config, p, seed_everything  # noqa: E402

C0 = 299_792_458.0
PARK = (0.0, 0.0, -500.0)       # unused vehicles / receivers are parked far below the ground
TYPES = ["car", "van", "truck"]


def codebook(cfg, lam):
    r = cfg["radio"]
    arr = PlanarArray(num_rows=r["array"]["rows"], num_cols=r["array"]["cols"], vertical_spacing=0.5,
                      horizontal_spacing=0.5, pattern="iso", polarization="V")
    ps = arr.positions(lam)
    pos = np.stack([np.array(ps.x), np.array(ps.y), np.array(ps.z)], -1)
    c = r["codebook"]
    u_az = np.linspace(-np.sin(np.radians(c["az_max_deg"])), np.sin(np.radians(c["az_max_deg"])), c["n_az"])
    u_el = np.linspace(np.sin(np.radians(c["el_lo_deg"])), np.sin(np.radians(c["el_hi_deg"])), c["n_el"])
    el, az = np.meshgrid(np.arcsin(u_el), np.arcsin(u_az), indexing="ij")
    d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1).reshape(-1, 3)
    w = np.conj(np.exp(1j * 2 * np.pi / lam * d @ pos.T))
    return (w / np.linalg.norm(w, axis=1, keepdims=True)).astype(np.complex64), np.degrees(az.ravel()), np.degrees(el.ravel())


def seg_hits_box(p0, p1, c, h, L, W, H):
    """Does segment p0->p1 (N, 3) pass through an oriented box (centre c xy, heading h, size L W, height 0..H)?"""
    ch, sh = np.cos(h), np.sin(h)

    def local(q):
        dx, dy = q[..., 0] - c[0], q[..., 1] - c[1]
        return np.stack([ch * dx + sh * dy, -sh * dx + ch * dy, q[..., 2]], -1)
    a, b = local(p0), local(p1)
    d = b - a
    lo = np.array([-L / 2, -W / 2, 0.0]); hi = np.array([L / 2, W / 2, H])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - a) / d, (hi - a) / d
    tmin = np.nanmax(np.minimum(t1, t2), -1); tmax = np.nanmin(np.maximum(t1, t2), -1)
    return (tmax >= np.maximum(tmin, 0)) & (tmin <= 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--scenario", default=None)
    args = ap.parse_args()
    cfg = load_config()
    seed_everything(cfg["seed"])
    r = cfg["radio"]
    lam = C0 / r["frequency_hz"]
    W, az_b, el_b = codebook(cfg, lam)
    cor = json.load(open(p(cfg["scene"]["dir"]) / "corridor.json"))
    vcfg = cfg["traffic"]["vehicles"]
    freqs = np.linspace(-r["bandwidth_hz"] / 2, r["bandwidth_hz"] / 2, r["num_subcarriers"]).astype(np.float32)
    p_mw = 10 ** (r["tx_power_dbm"] / 10)
    scen = [args.scenario] if args.scenario else list(cfg["traffic"]["scenarios"])
    for name in scen:
        tr = dict(np.load(p(f"03_traffic/traj_{name}.npz")))
        T = len(tr["t"]) if not args.steps else min(args.steps, len(tr["t"]))
        scene = rt.load_scene(str(p(cfg["scene"]["dir"]) / "sd.xml"))
        scene.frequency = r["frequency_hz"]
        scene.tx_array = PlanarArray(num_rows=r["array"]["rows"], num_cols=r["array"]["cols"], vertical_spacing=0.5,
                                     horizontal_spacing=0.5, pattern=r["array"]["pattern"], polarization="V")
        scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
        sec = []
        for s in cor["sites"]:
            for k, yaw in enumerate(s["sectors_yaw_deg"]):
                nm = f"rsu{s['id']}_{k}"
                scene.add(Transmitter(name=nm, position=[s["x"], s["y"], s["z"]],
                                      orientation=[float(np.radians(yaw)), float(np.radians(cfg["rsu"]["downtilt_deg"])), 0.0],
                                      power_dbm=r["tx_power_dbm"]))
                sec.append([s["x"], s["y"], s["z"]])
        sec = np.array(sec)
        # vehicle pools (one SceneObject per simultaneous vehicle of each type)
        metal = ITURadioMaterial(name="veh_metal", itu_type=cfg["scene"]["vehicle_material"], thickness=0.002)
        pools, objs = {}, []
        for ti, ty in enumerate(TYPES):
            n = int((tr["present"][:T] & (tr["type"][None] == ti)).sum(1).max())
            pools[ti] = [SceneObject(fname=str(p(cfg["scene"]["dir"]) / f"meshes/veh_{ty}.ply"), name=f"v_{ty}_{k}",
                                     radio_material=metal) for k in range(n)]
            objs += pools[ti]
        scene.edit(add=objs)
        params = scene.mi_scene_params
        key = {o.name: o._mi_mesh.id() + ".vertex_positions" for o in objs}
        base = {o.name: np.array(params[key[o.name]]).reshape(-1, 3) for o in objs}     # meshes start at the origin
        base = {k: v - np.r_[v[:, :2].mean(0), 0.0] for k, v in base.items()}

        def place(o, x, y, h):
            """Batched move: set vertex positions directly; one scene update per step (see update_geometry)."""
            c, s = np.cos(h), np.sin(h)
            v = base[o.name]
            w = np.stack([c * v[:, 0] - s * v[:, 1] + x, s * v[:, 0] + c * v[:, 1] + y, v[:, 2]], -1)
            params[key[o.name]] = mi.Float(np.ascontiguousarray(w, dtype=np.float32).ravel())

        def update_geometry():
            params.update()
            scene.scene_geometry_updated()
        for o in objs:
            place(o, PARK[0], PARK[1], 0.0)
            params[key[o.name]] = mi.Float(np.ascontiguousarray(base[o.name] + np.array(PARK), dtype=np.float32).ravel())
        update_geometry()
        R = cfg["traffic"]["max_receivers"]
        rxs = [Receiver(name=f"rx{k}", position=list(PARK)) for k in range(R)]
        for x in rxs:
            scene.add(x)
        solver = PathSolver()
        rtc = cfg["ray_tracing"]
        out = {"rx_vid": np.full((T, R), -1, np.int32), "pa": np.full((T, R, len(sec), W.shape[0]), -200, np.float16),
               "los": np.zeros((T, R, len(sec)), bool), "vblock": np.zeros((T, R, len(sec)), bool),
               "rx_xyz": np.full((T, R, 3), np.nan, np.float32), "rx_speed": np.full((T, R), np.nan, np.float32),
               "rx_heading": np.full((T, R), np.nan, np.float32)}
        slot_of = {ti: {} for ti in pools}
        rx_of = {}
        t0 = time.time()
        for t in range(T):
            pres = np.where(tr["present"][t])[0]
            # vehicles -> pool slots (stable while the vehicle is on the corridor)
            for ti, pool in pools.items():
                cur = set(pres[tr["type"][pres] == ti])
                for v in [v for v in slot_of[ti] if v not in cur]:
                    k = slot_of[ti].pop(v)
                    params[key[pool[k].name]] = mi.Float(np.ascontiguousarray(base[pool[k].name] + np.array(PARK), dtype=np.float32).ravel())
                free = [k for k in range(len(pool)) if k not in slot_of[ti].values()]
                for v in sorted(cur - set(slot_of[ti])):
                    slot_of[ti][v] = free.pop(0)
                for v, k in slot_of[ti].items():
                    place(pool[k], float(tr["x"][t, v]), float(tr["y"][t, v]), float(tr["heading"][t, v]))
            update_geometry()
            # receivers on connected cars
            conn = set(pres[tr["connected"][pres]])
            for v in [v for v in rx_of if v not in conn]:
                rxs[rx_of.pop(v)].position = mi.Point3f(*PARK)
            free = [k for k in range(R) if k not in rx_of.values()]
            for v in sorted(conn - set(rx_of)):
                if free:
                    rx_of[v] = free.pop(0)
            for v, k in rx_of.items():
                hgt = vcfg[TYPES[tr["type"][v]]]["height"] + 0.4
                xyz = (float(tr["x"][t, v]), float(tr["y"][t, v]), hgt)
                rxs[k].position = mi.Point3f(*xyz)
                out["rx_vid"][t, k] = v
                out["rx_xyz"][t, k] = xyz
                out["rx_speed"][t, k] = tr["speed"][t, v]
                out["rx_heading"][t, k] = tr["heading"][t, v]
            paths = solver(scene, max_depth=rtc["max_depth"], samples_per_src=rtc["samples_per_src"],
                           max_num_paths_per_src=int(1e6), diffraction=rtc["diffraction"],
                           refraction=rtc["refraction"], synthetic_array=True, seed=cfg["seed"] + t)
            h = paths.cfr(frequencies=freqs, normalize_delays=True, out_type="numpy")[:, 0, :, :, 0, :]   # (R, S, N, F)
            pw = p_mw * np.mean(np.abs(np.einsum("rsnf,bn->rsbf", h, W)) ** 2, -1)
            out["pa"][t] = (10 * np.log10(pw + 1e-25)).astype(np.float16)
            inter = np.array(paths.interactions); valid = np.array(paths.valid)
            out["los"][t] = np.any(valid & np.all(inter == 0, axis=0), -1)
            # geometric vehicle blockage of the direct ray (ignores the receiving car itself)
            act = [k for k in range(R) if out["rx_vid"][t, k] >= 0]
            if act:
                P1 = out["rx_xyz"][t, act]
                for ti, pool in pools.items():
                    vc = vcfg[TYPES[ti]]
                    for v in slot_of[ti]:
                        c = (tr["x"][t, v], tr["y"][t, v]); hd = tr["heading"][t, v]
                        if np.hypot(P1[:, 0] - c[0], P1[:, 1] - c[1]).min() > 400:
                            continue
                        for j, k in enumerate(act):
                            if out["rx_vid"][t, k] == v:
                                continue
                            hit = seg_hits_box(np.repeat(P1[j:j + 1], len(sec), 0), sec, c, hd,
                                               vc["length"], vc["width"], vc["height"])
                            out["vblock"][t, k] |= hit
            if t % 50 == 0 or t == T - 1:
                print(f"  [{name}] step {t + 1}/{T}, {len(rx_of)} receivers, {len(pres)} vehicles, "
                      f"{(time.time() - t0) / (t + 1):.2f} s/step", flush=True)
        np.savez_compressed(p(f"04_channels/ch_{name}{'_test' if args.steps else ''}.npz"), az_b=az_b, el_b=el_b,
                            sec_xyz=sec, **out)
        a = out["rx_vid"] >= 0
        print(f"{name}: {a.sum()} receiver-steps; LOS to best sector "
              f"{100 * out['los'][a].any(-1).mean():.1f} %; vehicle-blocked links {100 * out['vblock'][a].mean():.1f} %",
              flush=True)


if __name__ == "__main__":
    main()
