"""Data for the P4 video (all from the simulation, nothing staged by hand):
  * 60 s of SUMO trajectories (scenario trucks25) for every vehicle on the corridor
  * a hero connected car on the held-out southern segment where the reactive beam (last measured best beam)
    loses the link to a truck and the AI's predicted beam does not -- chosen automatically by score
  * beam tracks (sector position, world direction, length) for the AI choice and the reactive choice
  * measured best beams of nearby connected cars for the overview shot
Output: 10_video/video_data.json

Run:  python 10_video/prep_video_data.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.cfg import load_config, p  # noqa: E402

SCEN = "trucks25"
NV = 600                       # video steps (60 s at 100 ms)
EVENT_AT = 300                 # video step at which the blockage happens (section C)
rng = np.random.default_rng(5)


def r(x, n=2):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def fill(a, on):
    """Nearest-valid fill (so hidden vehicles never slide in the interpolation)."""
    a = a.copy()
    idx = np.where(on)[0]
    if len(idx) == 0:
        return np.zeros_like(a)
    pos = np.searchsorted(idx, np.arange(len(a))).clip(0, len(idx) - 1)
    prev = np.clip(pos - 1, 0, len(idx) - 1)
    near = np.where(np.abs(idx[pos] - np.arange(len(a))) < np.abs(idx[prev] - np.arange(len(a))), idx[pos], idx[prev])
    return np.where(on, a, a[near])


def main():
    cfg = load_config()
    cor = json.load(open(p(cfg["scene"]["dir"]) / "corridor.json"))
    tr = dict(np.load(p(f"03_traffic/traj_{SCEN}.npz")))
    ch = dict(np.load(p(f"04_channels/ch_{SCEN}.npz")))
    pr = dict(np.load(p(f"06_ai/pred_test_{SCEN}.npz")))
    res = json.load(open(p("06_ai/results.json")))
    nz = -174 + 10 * np.log10(float(cfg["radio"]["bandwidth_hz"])) + cfg["radio"]["noise_figure_db"]
    T, R, S, B = ch["pa"].shape
    snr = ch["pa"].reshape(T, R, S * B).astype(np.float32) - nz
    yaws = np.radians([y for s in cor["sites"] for y in s["sectors_yaw_deg"]])
    tilt = np.radians(cfg["rsu"]["downtilt_deg"])
    sec = ch["sec_xyz"]
    az_b, el_b = np.radians(ch["az_b"]), np.radians(ch["el_b"])

    def beam_dir(j):
        s, b = divmod(int(j), B)
        a, e = yaws[s] + az_b[b], el_b[b] - tilt
        return s, [r(np.cos(e) * np.cos(a), 4), r(np.cos(e) * np.sin(a), 4), r(np.sin(e), 4)]

    def slot_of(vid, t):
        k = np.where(ch["rx_vid"][t] == vid)[0]
        return int(k[0]) if len(k) else None

    # ---- hero: most steps where the reactive beam loses > 6 dB while the AI beam is within 2 dB
    key = {(int(v), int(t)): i for i, (v, t) in enumerate(zip(pr["vid"], pr["t"]))}
    score = {}
    loss_r, loss_a = np.full(len(pr["t"]), np.nan), np.full(len(pr["t"]), np.nan)
    for i, (v, t) in enumerate(zip(pr["vid"], pr["t"])):
        k = slot_of(v, t + 1) if t + 1 < T else None
        if k is None:
            continue
        sv = snr[t + 1, k]
        loss_r[i] = sv.max() - sv[pr["last"][i]]
        loss_a[i] = sv.max() - sv[pr["top3_100ms"][i, 0]]
        if loss_r[i] > 6 and loss_a[i] < 2:
            score[int(v)] = score.get(int(v), 0) + 1
    assert score, "no step where the AI beats the reactive beam by > 4 dB"
    pres = tr["present"]

    def rank(v):
        ev_i = [i for i in np.where(pr["vid"] == v)[0] if loss_r[i] > 6 and loss_a[i] < 2]
        ev = int(pr["t"][max(ev_i, key=lambda i: loss_r[i])])
        before = pres[max(0, ev - 220):ev, v].sum()
        return (score[v] >= 3) * 1000 + min(before, 220) + score[v], ev
    cand = sorted(score, key=lambda v: -rank(v)[0])[:20]
    hero = cand[0]
    ev = rank(hero)[1] + 1
    g0 = int(np.clip(ev - EVENT_AT, 0, T - NV))
    G = np.arange(g0, g0 + NV)
    print(f"hero vehicle {hero} ({'SB' if tr['dir'][hero] else 'NB'}), {score[hero]} steps reactive>6 dB & AI<2 dB; "
          f"event at global step {ev}, video window {g0}..{g0 + NV}")

    # ---- vehicles
    paints_n = 7
    veh = []
    for v in np.where(pres[G].any(0))[0]:
        on = pres[G, v]
        paint = 3 if v == hero else int(rng.choice([0, 0, 1, 1, 2, 2, 4, 5, 6]))
        veh.append({"id": int(v), "type": int(tr["type"][v]), "paint": paint % paints_n, "on": on.astype(int).tolist(),
                    "x": [r(x) for x in fill(tr["x"][G, v], on)], "y": [r(x) for x in fill(tr["y"][G, v], on)],
                    "h": [r(x, 4) for x in fill(tr["heading"][G, v], on)]})

    def track_xy(v):
        on = pres[G, v]
        return {"on": on.astype(int).tolist(), "x": [r(x) for x in fill(tr["x"][G, v], on)],
                "y": [r(x) for x in fill(tr["y"][G, v], on)], "h": [r(x, 4) for x in fill(tr["heading"][G, v], on)]}

    # ---- hero beams: decision for step s uses the window ending at s - 1
    def beam_track(choose):
        out = {"src": [], "dir": [], "len": [], "beam": [], "loss_db": [], "snr_db": []}
        for s in G:
            i = key.get((hero, int(s) - 1))
            k = slot_of(hero, s) if pres[s, hero] else None
            if i is None or k is None:
                for kk in out:
                    out[kk].append(None)
                continue
            j = choose(i)
            sc_, d = beam_dir(j)
            hxyz = ch["rx_xyz"][s, k]
            out["src"].append([r(x) for x in sec[sc_]]); out["dir"].append(d)
            out["len"].append(r(np.linalg.norm(hxyz - sec[sc_]), 1)); out["beam"].append(int(j))
            out["loss_db"].append(r(snr[s, k].max() - snr[s, k, j], 1)); out["snr_db"].append(r(snr[s, k, j], 1))
        return out
    H = track_xy(hero)
    H["ai"] = beam_track(lambda i: pr["top3_100ms"][i, 0])
    H["reactive"] = beam_track(lambda i: pr["last"][i])
    H["p_block"] = [r(pr["p_block"][key[(hero, int(s) - 1)]], 3) if (hero, int(s) - 1) in key else None for s in G]
    H["ai"]["show"] = [241, 1141]
    H["reactive"]["show"] = [661, 1141]

    # ---- blocker: truck closest to the segment serving sector -> hero at the event
    k = slot_of(hero, ev)
    sc_ = int(pr["last"][key[(hero, ev - 1)]]) // B
    a3, b3 = sec[sc_][:2], ch["rx_xyz"][ev, k][:2]
    best, blk = 1e9, None
    for v in np.where(pres[ev] & (tr["type"] == 2))[0]:
        q = np.array([tr["x"][ev, v], tr["y"][ev, v]])
        u = np.clip(np.dot(q - a3, b3 - a3) / np.dot(b3 - a3, b3 - a3), 0, 1)
        dd = np.linalg.norm(a3 + u * (b3 - a3) - q)
        if dd < best:
            best, blk = dd, int(v)
    print(f"blocking truck {blk}, {best:.1f} m from the serving link at the event")

    # ---- other connected cars near the hero in the overview (their ray-traced best beam)
    mid = g0 + 450
    hxy = np.array([tr["x"][mid, hero], tr["y"][mid, hero]]) if pres[mid, hero] else np.array(cor["nb"][len(cor["nb"]) // 2])
    act = [(int(v), kk) for kk, v in enumerate(ch["rx_vid"][mid]) if v >= 0 and v != hero]
    act.sort(key=lambda a: np.hypot(tr["x"][mid, a[0]] - hxy[0], tr["y"][mid, a[0]] - hxy[1]))
    others = []
    for v, _ in act[:8]:
        o = {"src": [], "dir": [], "len": []}
        for s in G:
            kk = slot_of(v, s) if pres[s, v] else None
            if kk is None or snr[s, kk].max() < -5:
                o["src"].append(None); o["dir"].append(None); o["len"].append(None); continue
            j = int(snr[s, kk].argmax())
            sc2, d = beam_dir(j)
            o["src"].append([r(x) for x in sec[sc2]]); o["dir"].append(d)
            o["len"].append(r(np.linalg.norm(ch["rx_xyz"][s, kk] - sec[sc2]), 1))
        o["show"] = [1141, 1561]
        others.append(o)

    # ---- overpass pillars: one per deck, in the median
    pillars = []
    op = p(cfg["scene"]["dir"]) / "meshes/overpasses.ply"
    if op.exists():
        nb, sb = np.array(cor["nb"]), np.array(cor["sb"])
        for comp in trimesh.load(op).split(only_watertight=False):
            c = comp.centroid[:2]
            pn = nb[np.argmin(np.linalg.norm(nb - c, axis=1))]
            ps = sb[np.argmin(np.linalg.norm(sb - c, axis=1))]
            pillars.append([r(x) for x in (pn + ps) / 2])

    t_ = res["test"][SCEN]
    hz = "100ms"
    stats = {m: {"acc": 100 * np.mean([x[hz][m]["acc"] for x in t_]), "loss": np.mean([x[hz][m]["mean_loss_db"] for x in t_]),
                 "p95": np.mean([x[hz][m]["p95_loss_db"] for x in t_]), "outage": np.mean([x[hz][m]["outage_pct"] for x in t_])}
             for m in ("last_beam", "geometric", "ai_top1", "ai_top3")}
    stats["blockage_auc"] = float(np.mean([x["blockage"]["auc"] or np.nan for x in t_]))
    stats["latency_ms"] = res["latency_ms_pytorch"]
    out = {"scenario": SCEN, "g0": g0, "event_video_step": int(ev - g0), "nb": cor["nb"], "sb": cor["sb"],
           "sites": cor["sites"], "centre": [r(x) for x in np.mean(cor["nb"], 0)], "pillars": pillars,
           "deck_z": cfg["area"]["overpass_deck_z_m"], "vehicles": veh, "hero": H, "blocker": track_xy(blk) if blk is not None else None,
           "others": others, "stats": stats, "results_all": {n: {m: 100 * np.mean([x[hz][m]["acc"] for x in res["test"][n]])
                                                                     for m in ("last_beam", "geometric", "ai_top1", "ai_top3")}
                                                                 for n in res["test"]}}
    json.dump(out, open(p("10_video/video_data.json"), "w"))
    ai_l = [x for x in H["ai"]["loss_db"] if x is not None]
    re_l = [x for x in H["reactive"]["loss_db"] if x is not None]
    print(f"{len(veh)} vehicles; hero beam steps {len(ai_l)}; hero mean loss AI {np.mean(ai_l):.2f} dB vs reactive {np.mean(re_l):.2f} dB")


if __name__ == "__main__":
    main()
