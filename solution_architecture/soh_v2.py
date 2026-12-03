"""
soh_v2.py - compact compress-then-fuse SOH estimator (pure deep learning, no Kalman / physics)
=============================================================================================
Per charging window, three views are COMPRESSED separately, kept separate through their own causal
history encoders, and fused LATE:

  A  curve view   1D-CNN over I, T, t resampled on a 3.90-4.05 V grid (+ validity mask)      -> 16-d token
  B  cell view    Perceiver-style set encoder (96 cells, per-index embedding, 4 latent tokens) -> 16-d token
                  + masked-cell reconstruction decoder  -> 96 cell health scores (no labels needed)
  C  context view selected scalars x learned sparse gates (L1)                                 -> 16-d token
  interactions    FiLM from C onto A,B + SPARSEMAX cross-view attention (exact zeros = pruned interactions)
  D1-D3           one strictly-causal temporal encoder per view, attention decays with calendar days
  late fusion     SOH query attends over the 3 streams (the weights are an output), then 2 heads:
                  mu (SOH fraction) and aleatoric log-variance.
  ensemble        M members -> epistemic = spread of mu; total sigma^2 = mean aleatoric + epistemic
  calibration     split-conformal on held-out CALIBRATION vehicles -> interval for the label

Inputs never include soc_in / soc_out / dSOC / dQ / capacity / label.  Split is by VEHICLE.
Normalisation statistics come from TRAIN vehicles only.  A causality unit test runs before training.

  python soh_v2.py --data <parquet> --out runs\\m1                       (defaults: 5 members, 25 epochs)
  python soh_v2.py --data <parquet> --out runs\\m1 --drop gap            (ablation without log_gap_km)
  python soh_v2.py --data <parquet> --out runs\\m1 --members 1 --epochs 3  (smoke test)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import select_features as sf

DEFAULT_FEATURES = ["mileage_1e5", "i_taper", "log_gap_km", "age_days", "cell_max_dev", "dvdt_mv_s",
                    "log_i_max", "i_std_rel", "log_i_mean", "log_dq_proxy", "t_min"]
DROP_GROUPS = {"gap": ["log_gap_km", "log_gap_days"], "time": ["mileage_1e5", "age_days", "log_gap_km", "log_gap_days"]}
GRID, VLO, VHI, NCELL = 32, 3.90, 4.05, 96


# ============================================================================= data
def build_curves(df):
    """[N,4,GRID]: |I|/100, (T-25)/15, log1p(t)/8, valid-mask on the voltage grid.  has_curve[N]."""
    I = np.abs(sf.parse_block(df.seq_current_a, 50))
    V = sf.parse_block(df.seq_voltage_v, 50)
    T = sf.parse_block(df.seq_temp_c, 50)
    dur = df.duration_s.astype(float).values
    grid = np.linspace(VLO, VHI, GRID)
    out = np.zeros((len(df), 4, GRID), np.float32)
    has = np.zeros(len(df), bool)
    pos = np.arange(50)
    for i in range(len(df)):
        ok = np.isfinite(V[i]) & np.isfinite(I[i]) & np.isfinite(T[i])
        if ok.sum() < 4:
            continue
        n_len = pos[np.isfinite(V[i])].max() + 1
        tt = pos[ok] / max(n_len - 1, 1) * dur[i]
        v = np.maximum.accumulate(V[i][ok])
        inside = (grid >= v[0]) & (grid <= v[-1])
        if inside.sum() < 3:
            continue
        out[i, 0] = np.interp(grid, v, I[i][ok]) / 100.0
        out[i, 1] = (np.interp(grid, v, T[i][ok]) - 25.0) / 15.0
        out[i, 2] = np.log1p(np.interp(grid, v, tt)) / 8.0
        out[i, 3] = inside
        out[i] *= inside                      # zero outside the observed voltage range
        out[i, 3] = inside
        has[i] = True
    return np.nan_to_num(out), has


def build_cells(df):
    C = sf.parse_block(df.cell_voltages_mid, NCELL)
    n_ok = np.isfinite(C).sum(1)
    C[n_ok < 48] = np.nan
    dev = (C - np.nanmedian(np.where(np.isfinite(C), C, np.nan), 1, keepdims=True)) * 1000.0
    return dev.astype(np.float32), np.isfinite(dev)


class Data:
    pass


def prepare(args):
    df = sf.add_time_features(sf.load(args.data)).reset_index(drop=True)
    feats = list(DEFAULT_FEATURES) if not args.features else args.features.split(",")
    if args.drop:
        bad = set(DROP_GROUPS.get(args.drop, args.drop.split(",")))
        feats = [f for f in feats if f not in bad]
    X = sf.build_features(df)[feats].values.astype(np.float32)
    curve, has_curve = build_curves(df)
    cell, cmask = build_cells(df)
    d = Data()
    d.df, d.feats = df, feats
    d.y = (df.SOH_pct.values / 100.0).astype(np.float32)
    d.t_days = (df.start_time_s.values / 86400.0).astype(np.float64)
    d.vin = df.vin.values
    d.keep = ((df.dSOC.values >= 5) & (df.capacity_Ah.values >= 80) & (df.capacity_Ah.values <= 180)) \
        if "capacity_Ah" in df else np.ones(len(df), bool)
    d.n_pts = np.isfinite(sf.parse_block(df.seq_current_a, 50)).sum(1)
    # vehicle split
    vins = np.array(sorted(df.vin.unique()))
    rng = np.random.default_rng(args.seed)
    if os.path.exists(args.split):
        sp = json.load(open(args.split))
        test = [v for v in sp["test"] if v in set(vins)]
        dev = [v for v in vins if v not in set(test)]
        print(f"[split] test vehicles from {args.split}: {len(test)}")
    else:
        p = rng.permutation(vins)
        n_t = max(1, int(round(0.15 * len(vins))))
        test, dev = list(p[:n_t]), list(p[n_t:])
    dev = list(rng.permutation(dev))
    n_val, n_cal = max(1, int(0.10 * len(dev))), max(2, int(0.15 * len(dev)))
    d.val, d.cal, d.train, d.test = dev[:n_val], dev[n_val:n_val + n_cal], dev[n_val + n_cal:], test
    print(f"[split] vehicles: train {len(d.train)} | val {len(d.val)} | calibration {len(d.cal)} | test {len(d.test)}")
    tr_rows = np.isin(d.vin, d.train)
    # train-only robust normalisation
    med = np.nanmedian(X[tr_rows], 0)
    sc = np.maximum((np.nanpercentile(X[tr_rows], 75, 0) - np.nanpercentile(X[tr_rows], 25, 0)) / 1.349, 1e-6)
    Xn = np.nan_to_num(np.clip((X - med) / sc, -5, 5))
    cs = float(max(1.4826 * np.nanmedian(np.abs(cell[tr_rows & cmask.any(1)][cmask[tr_rows & cmask.any(1)]])), 1e-3))
    celln = np.nan_to_num(np.clip(cell / cs, -8, 8))
    d.cell_scale = cs
    d.ctx = torch.tensor(Xn)
    d.curve = torch.tensor(curve)
    d.has_curve = torch.tensor(has_curve)
    d.cell = torch.tensor(celln)
    d.cmask = torch.tensor(cmask)
    d.has_cells = torch.tensor(cmask.sum(1) >= 48)
    d.yt = torch.tensor(d.y)
    d.tt = torch.tensor(d.t_days - d.t_days.min(), dtype=torch.float32)  # only differences matter
    d.slices = {}
    for v, g in df.groupby("vin", sort=False).indices.items():
        d.slices[v] = np.sort(g)
    for k in ["ctx", "curve", "cell"]:
        assert torch.isfinite(getattr(d, k)).all(), f"non-finite {k}"
    print(f"[data] {len(df)} windows | {len(feats)} scalars: {feats} | curves ok {has_curve.mean():.1%} | cells ok {d.has_cells.float().mean():.1%}")
    return d


def make_batch(d, idx_list, dev):
    L = max(len(i) for i in idx_list)
    B = len(idx_list)
    idx = np.zeros((B, L), np.int64)
    valid = np.zeros((B, L), bool)
    for b, ii in enumerate(idx_list):
        idx[b, :len(ii)] = ii
        valid[b, :len(ii)] = True
    it = torch.tensor(idx)
    out = {"ctx": d.ctx[it], "curve": d.curve[it], "has_curve": d.has_curve[it], "cell": d.cell[it],
           "cmask": d.cmask[it], "has_cells": d.has_cells[it], "y": d.yt[it], "t": d.tt[it],
           "valid": torch.tensor(valid), "idx": it}
    return {k: v.to(dev) for k, v in out.items()}


# ============================================================================= model
def sparsemax(z):
    zs, _ = torch.sort(z, dim=-1, descending=True)
    k = torch.arange(1, z.size(-1) + 1, device=z.device, dtype=z.dtype)
    cs = zs.cumsum(-1)
    sup = (1 + k * zs) > cs
    ks = sup.sum(-1, keepdim=True).clamp(min=1)
    tau = (cs.gather(-1, ks - 1) - 1) / ks.to(z.dtype)
    return torch.clamp(z - tau, min=0)


class CausalDecay(nn.Module):
    """Strictly causal single-head attention over the vehicle's own past windows (band W), with a learned
    exponential decay in calendar time:  score_ij = q_i.k_j/sqrt(d) - softplus(rho) * (t_i - t_j)/30."""

    def __init__(s, d, W):
        super().__init__()
        s.q, s.k, s.v, s.o = (nn.Linear(d, d) for _ in range(4))
        s.rho = nn.Parameter(torch.tensor(-1.0))
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        s.W, s.d = W, d

    def forward(s, x, t, valid):
        B, L, _ = x.shape
        att = s.q(x) @ s.k(x).transpose(1, 2) / math.sqrt(s.d)
        dt = (t[:, :, None] - t[:, None, :]).clamp(min=0)
        att = att - F.softplus(s.rho) * dt / 30.0
        i = torch.arange(L, device=x.device)
        diff = i[:, None] - i[None, :]
        mask = (diff >= 0) & (diff < s.W)
        mask = mask[None] & valid[:, None, :]
        att = att.masked_fill(~mask, -1e4)
        h = x + s.o(torch.softmax(att, -1) @ s.v(x))
        h = s.ln1(h)
        return s.ln2(h + s.ff(h))


class Net(nn.Module):
    def __init__(s, nf, d=16, W=64, n_lat=4):
        super().__init__()
        s.d, s.nf = d, nf
        s.gate = nn.Parameter(torch.full((nf,), 2.0))
        s.ctx = nn.Sequential(nn.Linear(nf, 32), nn.GELU(), nn.Linear(32, d))
        s.cnn = nn.Sequential(nn.Conv1d(4, 16, 5, padding=2), nn.GELU(),
                              nn.Conv1d(16, 16, 5, stride=2, padding=2), nn.GELU(),
                              nn.Conv1d(16, 16, 3, padding=1), nn.GELU(), nn.AdaptiveAvgPool1d(4))
        s.cproj = nn.Linear(64, d)
        s.val, s.idx = nn.Linear(1, d), nn.Embedding(NCELL, d)
        s.lat = nn.Parameter(torch.randn(n_lat, d) * 0.1)
        s.enc_att = nn.MultiheadAttention(d, 2, batch_first=True)
        s.enc_ln = nn.LayerNorm(d)
        s.lat_out = nn.Linear(n_lat * d, d)
        s.dec_att = nn.MultiheadAttention(d, 2, batch_first=True)
        s.dec_out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        s.miss_curve, s.miss_cell = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.zeros(d))
        s.film = nn.Linear(d, 4 * d)
        s.cq, s.ck, s.cv = (nn.Linear(d, d) for _ in range(3))
        s.cln = nn.LayerNorm(d)
        s.T = nn.ModuleList([CausalDecay(d, W) for _ in range(3)])
        s.fq = nn.Parameter(torch.randn(d) * 0.1)
        s.fk, s.fv = nn.Linear(d, d), nn.Linear(d, d)
        s.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))

    def enc_cells(s, cell, cm, hide=None):
        N = cell.shape[0]
        keep = cm if hide is None else (cm & ~hide)
        keep = keep.clone()
        keep[~keep.any(1), 0] = True                         # never an all-masked row (no NaN in attention)
        x = s.val(cell.unsqueeze(-1)) + s.idx.weight[None]
        lat, _ = s.enc_att(s.lat[None].expand(N, -1, -1), x, x, key_padding_mask=~keep)
        lat = s.enc_ln(s.lat[None] + lat)
        return s.lat_out(lat.flatten(1)), lat

    def dec_cells(s, lat):
        q = s.idx.weight[None].expand(lat.shape[0], -1, -1)
        o, _ = s.dec_att(q, lat, lat)
        return s.dec_out(o + q).squeeze(-1)

    def forward(s, b, train=False, hide_override=None):
        B, L = b["y"].shape
        N = B * L
        g = torch.sigmoid(s.gate)
        tx = s.ctx(b["ctx"].reshape(N, -1) * g)
        tc = s.cproj(s.cnn(b["curve"].reshape(N, 4, GRID)).flatten(1))
        tc = torch.where(b["has_curve"].reshape(N, 1), tc, s.miss_curve.expand(N, -1))
        cell, cm = b["cell"].reshape(N, NCELL), b["cmask"].reshape(N, NCELL)
        hide = None
        if hide_override is not None:
            hide = hide_override
        elif train:
            hide = (torch.rand_like(cell) < 0.15) & cm
        tl, lat = s.enc_cells(cell, cm, hide)
        hc = b["has_cells"].reshape(N, 1)
        tl = torch.where(hc, tl, s.miss_cell.expand(N, -1))
        gb = s.film(tx).view(N, 4, s.d)
        tc = tc * (1 + torch.tanh(gb[:, 0])) + gb[:, 1]
        tl = tl * (1 + torch.tanh(gb[:, 2])) + gb[:, 3]
        S = torch.stack([tc, tl, tx], 1)                                  # N,3,d
        A = sparsemax(s.cq(S) @ s.ck(S).transpose(1, 2) / math.sqrt(s.d))  # N,3,3 (exact zeros)
        S = s.cln(S + A @ s.cv(S)).view(B, L, 3, s.d)
        H = torch.stack([s.T[i](S[:, :, i], b["t"], b["valid"]) for i in range(3)], 2)
        w = torch.softmax((s.fk(H) * s.fq).sum(-1) / math.sqrt(s.d), -1)  # B,L,3  view weights
        f = (w.unsqueeze(-1) * s.fv(H)).sum(2)
        o = s.head(f)
        out = {"mu": 0.9 + 0.3 * torch.tanh(o[..., 0]), "lv": -12.0 + 9.0 * torch.sigmoid(o[..., 1]),
               "w": w, "A": A.view(B, L, 3, 3), "gate": g}
        if train or hide_override is not None:
            out["rec"], out["hide"], out["tgt"] = s.dec_cells(lat), hide, cell
        return out


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ============================================================================= training
def huber_nll(mu, lv, y, delta=0.05):
    r = (y - mu).abs()
    h = torch.where(r <= delta, r * r, delta * (2 * r - delta))
    return 0.5 * (torch.exp(-lv) * h + lv)


@torch.no_grad()
def predict(model, d, vins, dev, cells=False):
    model.eval()
    res = {k: [] for k in ["mu", "lv", "w", "idx"]}
    for v in vins:
        b = make_batch(d, [d.slices[v]], dev)
        o = model(b)
        n = b["valid"].sum().item()
        res["mu"].append(o["mu"][0, :n].cpu().numpy())
        res["lv"].append(o["lv"][0, :n].cpu().numpy())
        res["w"].append(o["w"][0, :n].cpu().numpy())
        res["idx"].append(d.slices[v])
    return {k: np.concatenate(x) for k, x in res.items()}


def train_member(d, args, seed, dev, log):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = Net(len(d.feats), args.d, args.window).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_ep = None
    best, best_state, bad = 1e9, None, 0
    sched_total = None
    for ep in range(args.epochs):
        m.train()
        chunks = []
        for v in d.train:
            sl = d.slices[v]
            o = int(rng.integers(0, args.chunk))
            for a in range(-o, len(sl), args.chunk):
                c = sl[max(0, a):min(len(sl), a + args.chunk)]
                if len(c) >= 4:
                    chunks.append(c)
        rng.shuffle(chunks)
        nb = math.ceil(len(chunks) / args.bs)
        if sched_total is None:
            sched_total = nb * args.epochs
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=sched_total + 5, pct_start=0.15)
        tot, cnt, skipped = 0.0, 0, 0
        for bi in range(nb):
            b = make_batch(d, chunks[bi * args.bs:(bi + 1) * args.bs], dev)
            o = m(b, train=True)
            vm = b["valid"]
            nll = huber_nll(o["mu"], o["lv"], b["y"])[vm].mean()
            hm = o["hide"].view_as(o["rec"]) & vm.reshape(-1, 1).expand(-1, NCELL).reshape(o["rec"].shape)
            rec = F.huber_loss(o["rec"][hm], o["tgt"][hm], delta=1.0) if hm.any() else 0.0 * nll
            loss = nll + args.w_rec * rec + args.w_gate * o["gate"].sum()
            if not torch.isfinite(loss):
                skipped += 1
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * vm.sum().item()
            cnt += vm.sum().item()
        p = predict(m, d, d.val, dev)
        vmae = 100 * np.abs(d.y[p["idx"]] - p["mu"]).mean()
        log(f"  ep {ep+1:2d}/{args.epochs}  train loss {tot/max(cnt,1):+.3f}  val MAE {vmae:.3f} pts"
            f"{'  (skipped %d non-finite batches)' % skipped if skipped else ''}")
        if vmae < best - 1e-4:
            best, bad = vmae, 0
            best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    m.load_state_dict(best_state)
    return m, best


def causality_test(d, args, dev):
    """Outputs at window <= k must not change when windows > k are altered."""
    m = Net(len(d.feats), args.d, args.window).to(dev).eval()
    v = max(d.slices, key=lambda x: len(d.slices[x]))
    sl = d.slices[v][:200]
    k = len(sl) // 2
    b1 = make_batch(d, [sl], dev)
    b2 = {kk: vv.clone() for kk, vv in b1.items()}
    for key in ["ctx", "curve", "cell"]:
        b2[key][:, k + 1:] += torch.randn_like(b2[key][:, k + 1:])
    b2["t"][:, k + 1:] += 500.0
    with torch.no_grad():
        o1, o2 = m(b1), m(b2)
    diff = (o1["mu"][:, :k + 1] - o2["mu"][:, :k + 1]).abs().max().item()
    fut = (o1["mu"][:, k + 1:] - o2["mu"][:, k + 1:]).abs().max().item()
    assert diff < 1e-5, f"CAUSALITY VIOLATED: past outputs changed by {diff}"
    print(f"[causality test] past outputs changed by {diff:.2e} (must be ~0); future outputs changed by {fut:.2e} (should be > 0)")


# ============================================================================= evaluation
def roll_med(x, k=20):
    return pd.Series(x).rolling(k, min_periods=5).median().values


def report(d, rows, mu, y, sig, q, name):
    keep = d.keep[rows]
    e = np.abs(y - mu) * 100
    print(f"  [{name}] windows {len(rows)} | MAE all {e.mean():.3f} | MAE filtered(dSOC>=5, 80-180Ah) {e[keep].mean():.3f}"
          f" | RMSE {100*np.sqrt(np.mean((y-mu)**2)):.3f}")
    vm = []
    for v in np.unique(d.vin[rows]):
        mk = d.vin[rows] == v
        a, b = roll_med(mu[mk]), roll_med(y[mk])
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.any():
            vm.append(np.abs(a[ok] - b[ok]).mean() * 100)
    print(f"  [{name}] vehicle-level (rolling median of 20 windows) MAE {np.mean(vm):.3f} over {len(vm)} vehicles")
    z = np.abs(y - mu) / sig
    print(f"  [{name}] interval coverage (label inside mu +- k*sigma): nominal-90% Gaussian {np.mean(z<=1.645):.3f} | "
          f"conformal q={q:.2f} -> {np.mean(z<=q):.3f} | mean half-width {100*q*sig.mean():.2f} pts")
    return e.mean()


def cell_health(model, d, vins, dev, last=20, seed=0):
    """Hide 1/6 of the cells at a time (6 passes), reconstruct them from the rest, robust z of the residual."""
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = []
    for v in vins:
        sl = d.slices[v][-last:]
        b = make_batch(d, [sl], dev)
        N = len(sl)
        cell, cm = b["cell"].reshape(N, NCELL), b["cmask"].reshape(N, NCELL)
        grp = torch.randint(0, 6, (N, NCELL), generator=g).to(dev)
        res = torch.zeros(N, NCELL, device=dev)
        for k in range(6):
            hide = (grp == k) & cm
            with torch.no_grad():
                o = model(b, hide_override=hide)
            res = torch.where(hide, o["tgt"] - o["rec"], res)
        res = res.cpu().numpy()
        cmn = cm.cpu().numpy()
        ok = cmn.any(1)
        if not ok.any():
            continue
        r = np.where(cmn, res, np.nan)[ok]
        med = np.nanmedian(r, 1, keepdims=True)
        mad = np.maximum(1.4826 * np.nanmedian(np.abs(r - med), 1, keepdims=True), 1e-3)
        z = np.nanmean((r - med) / mad, 0)                    # positive = voltage above what the other cells predict
        h = 100 * np.exp(-np.maximum(z, 0) / 3.0)
        out.append({"vin": v, **{f"cell_{i+1}": float(h[i]) for i in range(NCELL)}})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=sf.PARQUET_PATH)
    ap.add_argument("--out", default="runs/m1")
    ap.add_argument("--split", default="runs/fs/split.json")
    ap.add_argument("--features", default="")
    ap.add_argument("--drop", default="", help="'gap', 'time' or comma list of features to remove")
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--bs", type=int, default=8, help="chunks per batch")
    ap.add_argument("--chunk", type=int, default=128, help="windows per training chunk")
    ap.add_argument("--window", type=int, default=64, help="causal attention band (past windows)")
    ap.add_argument("--d", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--w_rec", type=float, default=0.3)
    ap.add_argument("--w_gate", type=float, default=1e-3)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    logf = open(os.path.join(args.out, "log.txt"), "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    t0 = time.time()
    d = prepare(args)
    causality_test(d, args, dev)
    print(f"[model] {n_params(Net(len(d.feats), args.d, args.window)):,} parameters per member | device {dev}")

    members = []
    for k in range(args.members):
        log(f"[member {k+1}/{args.members}]")
        m, best = train_member(d, args, args.seed + 1000 * k, dev, log)
        members.append(m)
        torch.save(m.state_dict(), os.path.join(args.out, f"member{k}.pt"))
        log(f"  best val MAE {best:.3f} pts  ({time.time()-t0:.0f}s elapsed)")

    def ens(vins):
        P = [predict(m, d, vins, dev) for m in members]
        mu_all = np.stack([p["mu"] for p in P])
        alea = np.mean([np.exp(p["lv"]) for p in P], 0)
        epi = mu_all.var(0)
        return P[0]["idx"], mu_all.mean(0), np.sqrt(alea + epi), np.sqrt(alea), np.sqrt(epi), np.mean([p["w"] for p in P], 0)

    rc, mc, sc, _, _, _ = ens(d.cal)
    yc = d.y[rc]
    z = np.sort(np.abs(yc - mc) / sc)
    q = float(z[min(len(z) - 1, math.ceil((len(z) + 1) * (1 - args.alpha)) - 1)])
    print("\n" + "=" * 90 + f"\nRESULTS  (members={args.members}, {n_params(members[0]):,} params each)\n" + "=" * 90)
    report(d, rc, mc, yc, sc, q, "calibration vehicles")
    rt, mt, st, sa, se_, wt = ens(d.test)
    yt = d.y[rt]
    report(d, rt, mt, yt, st, q, "TEST vehicles")
    print(f"  mean aleatoric sigma {100*sa.mean():.2f} pts | mean epistemic sigma {100*se_.mean():.2f} pts"
          f" (epistemic is small when members agree)")
    short = d.n_pts[rt] < np.median(d.n_pts[rt])
    print(f"  interval half-width, short charges {100*q*st[short].mean():.2f} pts vs long charges {100*q*st[~short].mean():.2f} pts")
    print(f"  view weights (curve, cells, context) on test: {np.round(wt.mean(0), 3)}")
    print(f"  input gates (sigmoid): " + ", ".join(f"{f}={g:.2f}" for f, g in
          zip(d.feats, torch.sigmoid(members[0].gate).detach().cpu().numpy())))
    with torch.no_grad():
        A = []
        for v in d.test[:10]:
            A.append(members[0](make_batch(d, [d.slices[v]], dev))["A"][0].mean((0,)).cpu().numpy())
    print("  mean sparsemax cross-view weights (rows=query curve/cells/context, cols=key):\n", np.round(np.mean(A, 0), 3))
    pd.DataFrame({"vin": d.vin[rt], "start_time_s": d.df.start_time_s.values[rt], "soh_true_label": 100 * yt,
                  "soh_pred": 100 * mt, "ci_lo": 100 * (mt - q * st), "ci_hi": 100 * (mt + q * st),
                  "sigma_aleatoric": 100 * sa, "sigma_epistemic": 100 * se_}).to_csv(
        os.path.join(args.out, "test_predictions.csv"), index=False)
    hs = pd.concat([cell_health(m, d, d.test, dev) for m in members[:1]])
    hs.to_csv(os.path.join(args.out, "cell_health_test.csv"), index=False)
    if len(hs):
        low = hs.drop(columns="vin").min(axis=1).describe()
        print(f"  cell health (0-100, last 20 windows, test vehicles): min per vehicle median {low['50%']:.1f}; "
              f"worst cell per vehicle e.g. {hs.iloc[0].drop('vin').astype(float).idxmin()} ")
    json.dump({"features": d.feats, "q_conformal": q, "alpha": args.alpha, "cell_scale": d.cell_scale,
               "args": vars(args)}, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    print(f"\nsaved to {args.out}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()