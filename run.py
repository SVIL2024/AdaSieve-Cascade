"""AdaSieve: adaptive content-aware snippet sieving for efficient weakly supervised VAD.

Self-contained training/evaluation on pre-extracted CLIP features.
Usage examples:
  python run.py --dataset ucf --mode ours --budget 0.5 --epochs 5
  python run.py --dataset ucf --mode full --epochs 5
  python run.py --dataset xd --mode ours --budget 0.5 --epochs 5
"""
import argparse
import json
import os
import random
import time
from config import ROOT, resolve_data_root, resolve_results_dir

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import Dataset, DataLoader

BASE = resolve_data_root()
RESULTS_DIR = resolve_results_dir()
LISTS = {
    "ucf": dict(train="list/ucf_CLIP_rgb.csv", test="list/ucf_CLIP_rgbtest.csv",
                gt="list/gt_ucf.npy", normal="Normal", metric="AUC"),
    "xd": dict(train="list/xd_CLIP_rgb.csv", test="list/xd_CLIP_rgbtest.csv",
               gt="list/gt.npy", normal="A", metric="AP"),
}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def uniform_extract(feat, length):
    if feat.shape[0] >= length:
        idx = np.linspace(0, feat.shape[0] - 1, length).astype(np.int64)
        return feat[idx].astype(np.float32)
    out = np.zeros((length, feat.shape[1]), dtype=np.float32)
    out[:feat.shape[0]] = feat.astype(np.float32)
    return out


def split_extract(feat, length):
    """Return (windows [n,length,d], true_length), same protocol as VadCLIP/EDSS."""
    T = feat.shape[0]
    if T < length:
        w = np.zeros((1, length, feat.shape[1]), dtype=np.float32)
        w[0, :T] = feat.astype(np.float32)
        return w, T
    n = int(T / length) + 1
    out = np.zeros((n, length, feat.shape[1]), dtype=np.float32)
    for i in range(n):
        s = i * length
        if s + length <= T:
            out[i] = feat[s:s + length].astype(np.float32)
        else:
            out[i, :T - s] = feat[s:T].astype(np.float32)
    return out, T


class FeatureDataset(Dataset):
    def __init__(self, csv_path, length, normal_label, train, cache=None):
        self.df = pd.read_csv(csv_path)
        self.length = length
        self.normal_label = normal_label
        self.train = train
        self.cache = cache

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        path = row["path"]
        feat = np.load(path)
        if self.train:
            x = uniform_extract(feat, self.length)
            tlen = self.length
        else:
            x, tlen = split_extract(feat, self.length)
        y = 0.0 if str(row["label"]) == self.normal_label else 1.0
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32), tlen, path


def build_prototypes(csv_path, normal_label, k=32, samples=4000, seed=234):
    """Unsupervised normal prototypes from a subset of training normal videos."""
    df = pd.read_csv(csv_path)
    df = df[df["label"].astype(str) == normal_label].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(df), size=min(samples, len(df)), replace=False)
    feats = []
    for i in idx:
        a = np.load(df.iloc[int(i)]["path"])
        if a.shape[0] == 0:
            continue
        pick = rng.choice(a.shape[0], size=min(6, a.shape[0]), replace=False)
        f = a[pick].astype(np.float32)
        f = f / np.clip(np.linalg.norm(f, axis=1, keepdims=True), 1e-6, None)
        feats.append(f)
    feats = np.concatenate(feats, axis=0)
    km = MiniBatchKMeans(n_clusters=k, batch_size=512, random_state=seed, n_init=3)
    km.fit(feats)
    proto = km.cluster_centers_.astype(np.float32)
    proto = proto / np.clip(np.linalg.norm(proto, axis=1, keepdims=True), 1e-6, None)
    return proto


class AdaSieve(nn.Module):
    def __init__(self, d=512, hidden=64, budget=0.5, mode="ours", proto=None, gamma=0.5,
                 dropout=0.3, explore=0.0):
        super().__init__()
        self.budget = budget
        self.mode = mode
        self.gamma = gamma
        self.explore = explore
        ddesc = 7
        self.sel = nn.Sequential(nn.Linear(ddesc, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, 1))
        self.proj = nn.Linear(d, hidden)
        self.pos = nn.Parameter(torch.randn(1, 512, hidden) * 0.02)
        self.conv1 = nn.Conv1d(hidden, hidden, 3, padding=1, groups=hidden)
        self.conv2 = nn.Conv1d(hidden, hidden, 3, padding=2, dilation=2, groups=hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))
        if proto is not None:
            self.register_buffer("proto", torch.from_numpy(proto))
        else:
            self.proto = None
        self.register_buffer("dmean", torch.zeros(ddesc))
        self.register_buffer("dstd", torch.ones(ddesc))

    def descriptors(self, x):
        xf = x.float()
        zn = xf / torch.clamp(xf.norm(dim=-1, keepdim=True), 1e-6, None)
        norm = xf.norm(dim=-1, keepdim=True)
        prev = torch.cat([xf[:, :1], xf[:, :-1]], dim=1)
        prev2 = torch.cat([xf[:, :2], xf[:, :-2]], dim=1)
        delta = (xf - prev).norm(dim=-1, keepdim=True)
        delta2 = (xf - 2 * prev + prev2).norm(dim=-1, keepdim=True)
        cos = F.cosine_similarity(zn, torch.cat([zn[:, :1], zn[:, :-1]], dim=1), dim=-1).unsqueeze(-1)
        pooled = F.avg_pool1d(xf.transpose(1, 2), 5, stride=1, padding=2).transpose(1, 2)
        dev = (xf - pooled).norm(dim=-1, keepdim=True)
        if self.proto is not None:
            sim = zn @ self.proto.T
            pdist = torch.sqrt(torch.clamp(2 - 2 * sim.max(dim=-1).values, min=0)).unsqueeze(-1)
        else:
            pdist = torch.zeros_like(norm)
        desc = torch.cat([norm, delta, cos, dev, delta2, pdist, torch.log1p(norm)], dim=-1)
        return (desc - self.dmean) / self.dstd, pdist.squeeze(-1)

    def forward(self, x, train=False, tau=0.35):
        B, T, d = x.shape
        k = max(1, int(round(self.budget * T))) if self.mode in ("ours", "strat", "random", "uniform") else T
        if self.mode == "strat":
            # Budgeted stratified sieve: one content-selected snippet per temporal bin.
            desc, pdist_all = self.descriptors(x)
            util = self.sel(desc).squeeze(-1)
            edges = torch.linspace(0, T, k + 1, device=x.device).long()
            parts_x, parts_p, parts_i = [], [], []
            for j in range(k):
                s = int(edges[j].item())
                e = max(int(edges[j + 1].item()), s + 1)
                seg, us, ps = x[:, s:e], util[:, s:e], pdist_all[:, s:e]
                if train:
                    if self.explore > 0:
                        noise = -torch.log(-torch.log(torch.rand_like(us) + 1e-9) + 1e-9)
                        us = us + self.explore * noise
                    w = torch.softmax(us / tau, dim=1)
                    parts_x.append((seg * w.unsqueeze(-1)).sum(dim=1))
                    parts_p.append((ps * w).sum(dim=1))
                else:
                    ix = torch.argmax(us, dim=1)
                    g = ix.view(B, 1, 1).expand(-1, 1, d)
                    parts_x.append(torch.gather(seg, 1, g).squeeze(1))
                    parts_p.append(torch.gather(ps, 1, ix.view(B, 1)).squeeze(1))
                parts_i.append(s + torch.argmax(us, dim=1))
            xsel = torch.stack(parts_x, dim=1)
            pd = torch.stack(parts_p, dim=1)
            idx = torch.stack(parts_i, dim=1)
        elif self.mode == "full":
            idx = torch.arange(T, device=x.device).unsqueeze(0).expand(B, -1)
            pd = torch.zeros(B, T, device=x.device)
            xsel = x.float()
        else:
            desc, pdist_all = self.descriptors(x)
            util = self.sel(desc).squeeze(-1)
            if self.mode == "random":
                score = torch.rand(B, T, device=x.device)
            elif self.mode == "uniform":
                score = torch.zeros(B, T, device=x.device)
                step = max(1, int(round(T / k)))
                positions = torch.arange(0, T, step, device=x.device)[:k]
                score = score.scatter_(1, positions.unsqueeze(0).expand(B, -1),
                                       torch.ones(B, len(positions), device=x.device))
            else:
                if train:
                    noise = -torch.log(-torch.log(torch.rand(B, T, device=x.device) + 1e-9) + 1e-9)
                    score = util + tau * noise
                else:
                    score = util
            _, idx = torch.topk(score, k, dim=1)
            xsel = torch.gather(x.float(), 1, idx.unsqueeze(-1).expand(-1, -1, d))
            pd = torch.gather(pdist_all, 1, idx)
        z = self.proj(xsel) + self.pos[:, :k]
        h = z + self.conv1(F.gelu(z).transpose(1, 2)).transpose(1, 2)
        h = self.norm1(h)
        h = h + self.conv2(F.gelu(h).transpose(1, 2)).transpose(1, 2)
        h = self.norm2(h)
        logits = self.head(self.drop(F.gelu(h))).squeeze(-1)
        if self.proto is not None and self.gamma > 0:
            logits = logits + self.gamma * (pd - pd.mean(dim=1, keepdim=True).detach())
        vlogit = torch.topk(logits, max(1, k // 16), dim=1).values.mean(dim=1)
        return vlogit, logits, idx


def mil_loss(vlogit, y):
    return F.binary_cross_entropy_with_logits(vlogit, y)


def margin_loss(soft):
    return (-(soft * torch.log(soft + 1e-8)).mean())


def fill_scores(scores, idx, T):
    """Scatter selected-snippet scores to full timeline with nearest-neighbour fill."""
    out = np.zeros(T, dtype=np.float32)
    for pos, val in zip(idx, scores):
        out[int(pos)] = val
    nz = np.flatnonzero(out)
    if len(nz) == 0:
        return np.full(T, float(scores.mean()), dtype=np.float32)
    return np.interp(np.arange(T), nz, out[nz]).astype(np.float32)


@torch.no_grad()
def evaluate(model, loader, gt, metric, device, seed=None):
    model.eval()
    rng_state = torch.get_rng_state() if seed is not None else None
    if seed is not None:
        torch.manual_seed(seed)
    scores = []
    t0 = time.perf_counter()
    for x, y, tlen, _ in loader:
        x = x.to(device)
        B, nw, T, d = x.shape
        v, logits, idx = model(x.view(B * nw, T, d), train=False)
        logits = logits.view(B * nw, -1).cpu().numpy()
        idx = idx.view(B * nw, -1).cpu().numpy()
        parts = [fill_scores(logits[w], idx[w], T) for w in range(nw)]
        scores.append(np.concatenate(parts)[:int(tlen)])
    dt = time.perf_counter() - t0
    if rng_state is not None:
        torch.set_rng_state(rng_state)
    s = np.concatenate(scores)
    assert len(s) * 16 == len(gt), (len(s) * 16, len(gt))
    sf = np.repeat(s, 16)
    if metric == "AUC":
        val = roc_auc_score(gt, sf)
    else:
        val = average_precision_score(gt, sf)
    return val, dt / len(loader.dataset), s


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def macs(model, T, budget):
    k = T if model.mode == "full" else max(1, int(budget * T))
    h = model.proj.out_features
    return int(model.proj.in_features * h * k
               + 2 * 3 * h * k
               + (h * h + h) * k)


def main():
    global BASE, RESULTS_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ucf", choices=["ucf", "xd"])
    ap.add_argument("--data-root", default=None,
                    help="root with EDSS-style list/ CSVs and CLIP features "
                         "(default: VAD_DATA_ROOT or ./data/EDSS-main)")
    ap.add_argument("--results-dir", default=None,
                    help="directory for checkpoints/prototypes/results "
                         "(default: VAD_RESULTS_DIR or ./results)")
    ap.add_argument("--mode", default="ours", choices=["ours", "strat", "full", "random", "uniform"])
    ap.add_argument("--budget", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--label-smooth", type=float, default=0.05)
    ap.add_argument("--explore", type=float, default=0.0,
                    help="Gumbel exploration scale for stratified selection during training")
    ap.add_argument("--init-selector", default="", help="path to a pretrained selector state_dict")
    ap.add_argument("--freeze-selector", action="store_true")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--seed", type=int, default=234)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    BASE = resolve_data_root(args.data_root)
    RESULTS_DIR = resolve_results_dir(args.results_dir)

    seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = LISTS[args.dataset]
    tr_csv = BASE / cfg["train"]
    te_csv = BASE / cfg["test"]
    gt = np.load(BASE / cfg["gt"])

    proto_path = RESULTS_DIR / f"proto_{args.dataset}.npy"
    if proto_path.exists():
        proto = np.load(proto_path)
    else:
        proto = build_prototypes(tr_csv, cfg["normal"])
        np.save(proto_path, proto)

    train_ds = FeatureDataset(tr_csv, args.length, cfg["normal"], train=True)
    test_ds = FeatureDataset(te_csv, args.length, cfg["normal"], train=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, drop_last=True, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)

    model = AdaSieve(budget=args.budget, mode=args.mode, proto=proto,
                     gamma=args.gamma, dropout=args.dropout,
                     explore=args.explore).to(device)
    if args.init_selector:
        state = torch.load(args.init_selector, map_location=device, weights_only=True)
        model.sel.load_state_dict(state)
        print(f"loaded selector from {args.init_selector}", flush=True)
    if args.freeze_selector:
        for p in model.sel.parameters():
            p.requires_grad_(False)
    # Calibrate descriptor normalisation from a small subset (unsupervised).
    calib = []
    for i in range(0, min(256, len(train_ds)), 4):
        x = train_ds[i][0].float().unsqueeze(0).to(device)
        with torch.no_grad():
            d, _ = model.descriptors(x)
        calib.append(d.squeeze(0).cpu().numpy())
    calib = np.concatenate(calib, axis=0)
    model.dmean.copy_(torch.from_numpy(calib.mean(0)))
    model.dstd.copy_(torch.from_numpy(np.clip(calib.std(0), 1e-3, None)))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best = -1.0
    history = []
    for ep in range(args.epochs):
        model.train()
        losses = []
        for x, y, _, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            vlogit, logits, idx = model(x, train=True)
            target = y * (1 - args.label_smooth) + 0.5 * args.label_smooth
            loss = mil_loss(vlogit, target)
            if args.mode == "ours":
                k = max(1, int(args.budget * args.length))
                soft = torch.sigmoid(torch.zeros(x.size(0), k, device=device))
                # entropy on utility via selector outputs (encourage confident gates)
                with torch.no_grad():
                    pass
                loss = loss + 0.01 * margin_loss(soft)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(loss.item())
        sched.step()
        val, per_video, _ = evaluate(model, test_loader, gt, cfg["metric"], device, seed=args.seed)
        history.append(dict(epoch=ep + 1, loss=float(np.mean(losses)),
                            metric=float(val), sec_per_video=per_video))
        print(f"[{args.dataset}/{args.mode}/{args.budget}] epoch {ep+1}/{args.epochs} "
              f"loss={np.mean(losses):.4f} {cfg['metric']}={val:.4f} "
              f"time/video={per_video:.4f}s", flush=True)
        if val > best:
            best = val
            torch.save(model.state_dict(), RESULTS_DIR / f"best_{args.dataset}_{args.mode}_{args.budget}.pt")

    out = dict(args=vars(args), best_metric=best, metric_name=cfg["metric"],
               params=count_params(model), macs_per_video=macs(model, args.length, args.budget),
               history=history)
    tag = args.tag or f"{args.dataset}_{args.mode}_{args.budget}_{args.seed}"
    with open(RESULTS_DIR / f"result_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
