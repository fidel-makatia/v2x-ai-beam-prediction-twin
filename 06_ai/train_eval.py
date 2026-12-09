"""P4: predict the best RSU beam 100-500 ms ahead and warn of blockage, vs reactive and geometric baselines.

Data: 04_channels/ch_<scenario>.npz (per 100 ms step, per connected car: power of every beam of every RSU sector).
Joint beam index = sector * 64 + beam (10 sectors x 64 beams). SNR = power - thermal noise (200 MHz, NF 9 dB).

Methods (decision for time t + h, using information up to t):
  last-beam   keep the best beam measured at t (reactive beam management with a 100 ms+ old report)
  geometric   GPS dead-reckoning to t + h, steer the sector/beam closest to the line-of-sight direction
  AI          candidate-beam scoring network. The car's beam reports (the 4 strongest beams per 100 ms step, as in
              3GPP L1-RSRP reporting) over the last 1.2 s, plus GPS geometry, are turned into features *per candidate
              beam*: its report history, how well it points at the car now and at the dead-reckoned position
              h ahead, and the distance to its RSU. A shared MLP with set pooling scores every candidate for each
              horizon (100/200/300/500 ms) and outputs P(serving link drops > 10 dB within 300 ms).
              Candidates = beams reported in the last 3 steps + the 6 beams best aligned with the car's predicted
              position in each of the 3 nearest sectors. Features never use a beam's index, so the model transfers to
              RSUs it was not trained on (an earlier version classified the 640 joint indices directly and failed on
              the held-out southern RSUs, whose indices never occur in training).
Split by road segment: train on the northern 60 % of the corridor, test on the southern 40 % (all scenarios);
plus a generalisation test: train on free-flow only, test on the 25 %-truck scenario.

Run:  python 06_ai/train_eval.py   -> 06_ai/results.json, model.pt, pred_test_<scenario>.npz
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.cfg import load_config, p, save_json, seed_everything  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
N_REPORT = 4          # beams reported per step
N_CAND = 32           # candidate slots per decision
N_GEO_SEC, N_GEO_BEAM = 3, 6
FLOOR_DB = -10.0      # below this a report is treated as "not heard"


def noise_dbm(cfg):
    return -174 + 10 * np.log10(cfg["radio"]["bandwidth_hz"]) + cfg["radio"]["noise_figure_db"]


class Geometry:
    """Beam pointing vs line-of-sight direction from each RSU sector to a position."""

    def __init__(self, cfg, d):
        cor = json.load(open(p(cfg["scene"]["dir"]) / "corridor.json"))
        self.sec = d["sec_xyz"].astype(np.float64)                                       # (S, 3)
        self.yaw = np.radians([y for s in cor["sites"] for y in s["sectors_yaw_deg"]])  # (S,)
        self.tilt = np.radians(cfg["rsu"]["downtilt_deg"])
        self.saz, self.sel = np.sin(np.radians(d["az_b"])), np.sin(np.radians(d["el_b"]))  # (B,)
        self.S, self.B = len(self.sec), len(self.saz)

    def angles(self, q):
        """q (N, 3) -> az, el (N, S) in each sector's frame, log-distance (N, S)."""
        v = q[:, None, :] - self.sec[None]
        dist = np.linalg.norm(v, axis=-1) + 1e-6
        az = np.arctan2(v[..., 1], v[..., 0]) - self.yaw[None]
        az = (az + np.pi) % (2 * np.pi) - np.pi
        el = np.arcsin(np.clip(v[..., 2] / dist, -1, 1)) + self.tilt
        return az, el, dist

    def misalign(self, q, cand):
        """Pointing error (sine-space distance) of candidate joint beams cand (N, K) toward q (N, 3);
        plus in-view flag and log10 distance of the candidate's sector."""
        az, el, dist = self.angles(q)
        s, b = cand // self.B, cand % self.B
        n = np.arange(len(q))[:, None]
        a, e = az[n, s], el[n, s]
        mis = np.sqrt((self.saz[b] - np.sin(a)) ** 2 + (self.sel[b] - np.sin(e)) ** 2)
        return mis, (np.abs(a) < np.radians(60)).astype(np.float32), np.log10(dist[n, s]) / 3

    def best_aligned(self, q):
        """Per position: for the N_GEO_SEC nearest in-view sectors, the N_GEO_BEAM best-aligned beams (N, 18);
        and the single geometric choice (closest in-view sector, best-aligned beam) (N,)."""
        az, el, dist = self.angles(q)
        ok = np.abs(az) < np.radians(60)
        score = np.where(ok, dist, np.inf)
        secs = np.argsort(score, 1)[:, :N_GEO_SEC]                                        # (N, 3)
        n = np.arange(len(q))[:, None]
        a, e = az[n, secs], el[n, secs]                                                   # (N, 3)
        mis = (self.saz[None, None] - np.sin(a)[..., None]) ** 2 + (self.sel[None, None] - np.sin(e)[..., None]) ** 2
        beams = np.argsort(mis, -1)[..., :N_GEO_BEAM]                                     # (N, 3, 6)
        cand = (secs[..., None] * self.B + beams).reshape(len(q), -1)
        return cand, secs[:, 0] * self.B + beams[:, 0, 0]


def sequences(cfg, name):
    d = dict(np.load(p(f"04_channels/ch_{name}.npz")))
    T, R, S, B = d["pa"].shape
    pa = d["pa"].reshape(T, R, S * B).astype(np.float32)
    nz = noise_dbm(cfg)
    seqs = []
    for k in range(R):
        v = d["rx_vid"][:, k]
        t = 0
        while t < T:
            if v[t] < 0:
                t += 1; continue
            t1 = t
            while t1 < T and v[t1] == v[t]:
                t1 += 1
            snr = pa[t:t1, k] - nz
            rep = np.argsort(-snr, 1)[:, :N_REPORT]
            seqs.append({"vid": int(v[t]), "t0": int(t), "slot": int(k), "snr": snr.astype(np.float16),
                         "best": snr.argmax(1), "rep": rep, "rep_snr": np.take_along_axis(snr, rep, 1),
                         "xyz": d["rx_xyz"][t:t1, k].astype(np.float64), "speed": d["rx_speed"][t:t1, k],
                         "heading": d["rx_heading"][t:t1, k], "los": d["los"][t:t1, k]})
            t = t1
    return seqs, d


def windows(cfg, seqs, geo, y_split, north):
    """Candidate sets, per-candidate features, labels (candidate slot of the best beam at t + h)."""
    P = cfg["prediction"]
    dt = cfg["traffic"]["step_s"]
    Hs = [int(round(h / dt)) for h in P["horizons_s"]]
    L = P["history_steps"]
    bw = int(round(P["blockage_window_s"] / dt))
    rows = []                                     # (seq, t)
    for si, s in enumerate(seqs):
        n = len(s["best"])
        for t in range(L - 1, n - max(Hs)):
            if s["rep_snr"][t, 0] < FLOOR_DB:   # out of coverage at decision time
                continue
            if (s["xyz"][t, 1] >= y_split) != north:
                continue
            rows.append((si, t))
    N = len(rows)
    if N == 0:
        return None
    si = np.array([r[0] for r in rows]); ti = np.array([r[1] for r in rows])
    xyz = np.stack([seqs[a]["xyz"][b] for a, b in rows])
    sp = np.array([seqs[a]["speed"][b] for a, b in rows], np.float64)
    hd = np.array([seqs[a]["heading"][b] for a, b in rows], np.float64)
    fwd = np.stack([np.cos(hd), np.sin(hd), np.zeros_like(hd)], -1)
    fut = {h: xyz + fwd * (sp * h * dt)[:, None] for h in Hs}

    # candidate sets: reported in the last 3 steps, then geometric (predicted 300 ms position)
    geo_c, geo1 = geo.best_aligned(fut[Hs[min(2, len(Hs) - 1)]])
    cand = np.full((N, N_CAND), -1, np.int64)
    for i, (a, b) in enumerate(rows):
        r = seqs[a]["rep"]
        seen, out = set(), []
        for c in list(r[b]) + list(r[b - 1]) + list(r[b - 2]) + list(geo_c[i]):
            if c not in seen:
                seen.add(c); out.append(c)
            if len(out) == N_CAND:
                break
        cand[i, :len(out)] = out
    valid = cand >= 0
    cs = np.where(valid, cand, 0)

    # per-candidate report history (L steps): SNR/30 if reported that step, plus a reported flag
    hist = np.zeros((N, N_CAND, L, 2), np.float32)
    for i, (a, b) in enumerate(rows):
        rep = seqs[a]["rep"][b - L + 1:b + 1]                     # (L, 4)
        rsn = seqs[a]["rep_snr"][b - L + 1:b + 1]
        m = cs[i][:, None, None] == rep[None]                      # (K, L, 4)
        hit = m.any(-1)
        val = (m * rsn[None]).sum(-1)
        hist[i, :, :, 0] = np.where(hit, np.maximum(val, FLOOR_DB) / 30, 0)
        hist[i, :, :, 1] = hit
    feats = [hist.reshape(N, N_CAND, 2 * L)]
    for q in [xyz] + [fut[h] for h in Hs]:
        mis, inview, ld = geo.misalign(q, cs)
        feats += [mis[..., None], inview[..., None], ld[..., None]]
    best_t = np.array([seqs[a]["best"][b] for a, b in rows])
    feats.append((cs == best_t[:, None])[..., None].astype(np.float32))
    feats.append((cs // geo.B == (best_t // geo.B)[:, None])[..., None].astype(np.float32))
    feats.append(np.broadcast_to((sp / 30)[:, None, None], (N, N_CAND, 1)))
    F = np.concatenate([f.astype(np.float32) for f in feats], -1) * valid[..., None]

    # labels: candidate slot with the highest true SNR at t + h; true SNR of every candidate for evaluation
    snr_fut = {h: np.stack([seqs[a]["snr"][b + h] for a, b in rows]) for h in Hs}   # (N, C) float16
    Y = np.zeros((N, len(Hs)), np.int64)
    for k, h in enumerate(Hs):
        cv = np.where(valid, np.take_along_axis(snr_fut[h], cs, 1).astype(np.float32), -1e9)
        Y[:, k] = cv.argmax(1)
    cur = best_t
    BL = np.array([float(seqs[a]["snr"][b + 1:b + 1 + bw, c].astype(np.float32).min()
                         < seqs[a]["rep_snr"][b, 0] - P["blockage_drop_db"]) for (a, b), c in zip(rows, cur)],
                  np.float32)
    los = {h: np.array([seqs[a]["los"][b + h].any() for a, b in rows]) for h in Hs}
    return {"F": F, "valid": valid, "cand": cs, "Y": Y, "BL": BL, "si": si, "ti": ti, "snr_fut": snr_fut,
            "last": best_t, "geo1": {h: geo.best_aligned(fut[h])[1] for h in Hs}, "los": los, "Hs": Hs}


class CandNet(nn.Module):
    def __init__(self, n_feat, n_h=4, hid=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_feat, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU())
        self.score = nn.Sequential(nn.Linear(2 * hid, hid), nn.ReLU(), nn.Linear(hid, n_h))
        self.block = nn.Sequential(nn.Linear(2 * hid, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, F, valid, cur_slot):
        h = self.enc(F)                                                        # (N, K, hid)
        m = valid.unsqueeze(-1).float()
        ctx = (h * m).sum(1) / m.sum(1).clamp(min=1)                           # (N, hid)
        z = torch.cat([h, ctx.unsqueeze(1).expand_as(h)], -1)
        s = self.score(z).masked_fill(~valid.unsqueeze(-1), -1e4)              # (N, K, H)
        hc = h[torch.arange(len(h), device=h.device), cur_slot]
        return s.transpose(1, 2), self.block(torch.cat([hc, ctx], -1)).squeeze(-1)   # (N, H, K), (N,)


def cur_slots(w):
    return (w["cand"] == w["last"][:, None]).argmax(1)


def fit(ws, seed, epochs=30):
    torch.manual_seed(seed)
    F = np.concatenate([w["F"] for w in ws]); V = np.concatenate([w["valid"] for w in ws])
    Y = np.concatenate([w["Y"] for w in ws]); BL = np.concatenate([w["BL"] for w in ws])
    C = np.concatenate([cur_slots(w) for w in ws])
    m = CandNet(F.shape[-1], Y.shape[1]).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    bs = 512
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * (len(F) // bs + 1))
    tF, tV, tY, tB, tC = (torch.tensor(a, device=DEV) for a in (F, V, Y, BL, C))
    pw = torch.tensor((1 - BL.mean()) / max(BL.mean(), 1e-3), device=DEV)
    for _ in range(epochs):
        perm = torch.randperm(len(tF), device=DEV)
        for i in range(0, len(tF), bs):
            j = perm[i:i + bs]
            s, bl = m(tF[j], tV[j], tC[j])
            loss = sum(nn.functional.cross_entropy(s[:, k], tY[j, k]) for k in range(s.shape[1])) / s.shape[1]
            loss = loss + 0.5 * nn.functional.binary_cross_entropy_with_logits(bl, tB[j], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return m.eval()


def predict(m, w):
    outs, bls = [], []
    C = cur_slots(w)
    with torch.no_grad():
        for i in range(0, len(w["F"]), 4096):
            sl = slice(i, i + 4096)
            s, b = m(torch.tensor(w["F"][sl], device=DEV), torch.tensor(w["valid"][sl], device=DEV),
                     torch.tensor(C[sl], device=DEV))
            outs.append(s.cpu().numpy()); bls.append(torch.sigmoid(b).cpu().numpy())
    return np.concatenate(outs), np.concatenate(bls)          # (N, H, K), (N,)


def evaluate(m, w):
    from sklearn.metrics import roc_auc_score
    sc, pb = predict(m, w)
    out, n = {}, np.arange(len(w["Y"]))
    for k, h in enumerate(w["Hs"]):
        snr_f = w["snr_fut"][h].astype(np.float32)
        best = snr_f.max(1)
        gbest = snr_f.argmax(1)
        order = np.argsort(-sc[:, k], 1)[:, :3]
        top = np.take_along_axis(w["cand"], order, 1)                          # global beam indices
        r = {}
        for mname, choice in (("last_beam", w["last"][:, None]), ("geometric", w["geo1"][h][:, None]),
                              ("ai_top1", top[:, :1]), ("ai_top3", top)):
            got = snr_f[n[:, None], choice].max(1)
            loss = best - got
            hit = (choice == gbest[:, None]).any(1)
            r[mname] = {"acc": float(hit.mean()), "mean_loss_db": float(loss.mean()),
                        "p95_loss_db": float(np.percentile(loss, 95)), "outage_pct": float(100 * (got < -5).mean()),
                        "acc_los": float(hit[w["los"][h]].mean()),
                        "acc_nlos": float(hit[~w["los"][h]].mean()) if (~w["los"][h]).any() else None,
                        "beams_measured_per_decision": int(choice.shape[1])}
        cand_best = np.where(w["valid"], np.take_along_axis(snr_f, w["cand"], 1), -1e9).max(1)
        r["candidate_set_contains_best_pct"] = float(100 * (cand_best >= best - 1e-3).mean())
        r["optimal_outage_pct"] = float(100 * (best < -5).mean())
        out[f"{int(round(h * 100))}ms"] = r
    BL = w["BL"]; pred = pb > 0.5
    out["blockage"] = {"auc": float(roc_auc_score(BL, pb)) if 0 < BL.mean() < 1 else None,
                       "event_rate": float(BL.mean()), "recall": float(pred[BL == 1].mean()) if BL.sum() else None,
                       "precision": float(BL[pred].mean()) if pred.any() else None}
    return out, sc, pb


def main():
    cfg = load_config()
    seed_everything(cfg["seed"])
    P = cfg["prediction"]
    cor = json.load(open(p(cfg["scene"]["dir"]) / "corridor.json"))
    ys = np.array(cor["nb"])[:, 1]
    y_split = ys.min() + (1 - P["train_fraction_north"]) * (ys.max() - ys.min())
    data = {}
    t0 = time.time()
    for name in cfg["traffic"]["scenarios"]:
        seqs, d = sequences(cfg, name)
        geo = Geometry(cfg, d)
        tr, te = windows(cfg, seqs, geo, y_split, True), windows(cfg, seqs, geo, y_split, False)
        data[name] = {"seqs": seqs, "tr": tr, "te": te}
        print(f"{name}: {len(seqs)} vehicle tracks, train windows {len(tr['Y'])}, test windows {len(te['Y'])}, "
              f"blockage-event rate {100 * te['BL'].mean():.1f} %  ({time.time() - t0:.0f} s)", flush=True)
    res = {"split": "train on the northern 60 % of the corridor, test on the southern 40 % (different RSUs)",
           "horizons_ms": [int(1000 * h) for h in P["horizons_s"]], "noise_dbm": noise_dbm(cfg),
           "ai": f"candidate-beam scoring, {N_CAND} candidates, {N_REPORT} reported beams per 100 ms step"}
    t1 = time.time()
    seeds = [0, 1, 2]
    models = [fit([data[n]["tr"] for n in data], s) for s in seeds]
    res["params_M"] = sum(x.numel() for x in models[0].parameters()) / 1e6
    print(f"trained {len(seeds)} seeds in {time.time() - t1:.0f} s ({res['params_M']:.2f} M params)", flush=True)
    res["test"] = {name: [evaluate(m, data[name]["te"])[0] for m in models] for name in data}
    mg = fit([data["free"]["tr"]], 0)
    res["generalisation_free_to_trucks25"] = evaluate(mg, data["trucks25"]["te"])[0]
    torch.save(models[0].state_dict(), p("06_ai/model.pt"))
    for name, dd in data.items():
        w = dd["te"]
        _, sc, pb = evaluate(models[0], w)
        top3 = np.take_along_axis(w["cand"], np.argsort(-sc[:, 0], 1)[:, :3], 1)
        top1_300 = np.take_along_axis(w["cand"], sc[:, 2].argmax(1)[:, None], 1)[:, 0]
        Yg = np.stack([w["snr_fut"][h].astype(np.float32).argmax(1) for h in w["Hs"]], 1)
        np.savez_compressed(p(f"06_ai/pred_test_{name}.npz"),
                            vid=np.array([dd["seqs"][a]["vid"] for a in w["si"]]),
                            t=np.array([dd["seqs"][a]["t0"] + b for a, b in zip(w["si"], w["ti"])]),
                            top3_100ms=top3, top1_300ms=top1_300, p_block=pb, block_label=w["BL"], last=w["last"], y=Yg)
    # inference latency (PyTorch FP32, this GPU), 1 / 64 / 512 cars per call
    lat, m = {}, models[0]
    nf = data["free"]["te"]["F"].shape[-1]
    for bs in (1, 64, 512):
        F = torch.randn(bs, N_CAND, nf, device=DEV); V = torch.ones(bs, N_CAND, dtype=torch.bool, device=DEV)
        C = torch.zeros(bs, dtype=torch.long, device=DEV)
        with torch.no_grad():
            for _ in range(10):
                m(F, V, C)
            if DEV == "cuda":
                torch.cuda.synchronize()
            ta = time.perf_counter()
            for _ in range(100):
                m(F, V, C)
            if DEV == "cuda":
                torch.cuda.synchronize()
        lat[bs] = 1000 * (time.perf_counter() - ta) / 100
    res["latency_ms_pytorch"] = {"device": torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu",
                                 **{str(k): v for k, v in lat.items()}}
    save_json(res, "06_ai/results.json")
    for name in data:
        rr = res["test"][name]
        for hk in ("100ms", "300ms", "500ms"):
            line = " | ".join(f"{mn} {100 * np.mean([x[hk][mn]['acc'] for x in rr]):.1f}% / "
                              f"{np.mean([x[hk][mn]['mean_loss_db'] for x in rr]):.2f} dB"
                              for mn in ("last_beam", "geometric", "ai_top1", "ai_top3"))
            print(f"{name:9s} {hk}: {line} | best in candidates {rr[0][hk]['candidate_set_contains_best_pct']:.0f}%")
        print(f"{name:9s} blockage AUC {np.mean([x['blockage']['auc'] or np.nan for x in rr]):.3f}")
    g = res["generalisation_free_to_trucks25"]
    print("free -> trucks25 300ms:", {k: round(100 * g['300ms'][k]['acc'], 1) for k in ("last_beam", "geometric", "ai_top1", "ai_top3")})
    print("latency ms:", res["latency_ms_pytorch"])


if __name__ == "__main__":
    main()
