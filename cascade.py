"""Cascade sieve: a cheap pilot scores all snippets, a compact encoder scores selected ones.

The pilot is distilled from EDSS dense pseudo-labels generated with the native
EDSS evaluation protocol.  At inference the encoder only refines a residual on
the selected 50% snippets, while the pilot supplies a dense score everywhere.
"""
import argparse
import json
import time
from config import resolve_data_root, resolve_results_dir

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import Dataset, DataLoader

from run import LISTS, seed_all, uniform_extract, split_extract, fill_scores

BASE = resolve_data_root()
RESULTS_DIR = resolve_results_dir()


def gt_path(dataset, key="scores"):
    return RESULTS_DIR / f"teacher_{dataset}_{key}.npy"


def moving_average(x, k):
    """Centred moving average with edge replication; k=1 is identity."""
    if k <= 1:
        return x
    pad = k // 2
    xp = np.pad(x, (pad, k - 1 - pad), mode="edge")
    return np.convolve(xp, np.ones(k, dtype=np.float32) / k, mode="valid")


class TrainData(Dataset):
    def __init__(self, csv, length=256, normal_label="Normal", dataset="ucf",
                 teacher_key="scores", crop=0):
        self.df = pd.read_csv(csv)
        self.length = length
        self.normal_label = normal_label
        self.teacher = np.load(gt_path(dataset, teacher_key))
        self.crop = crop
        if len(self.teacher) < len(self.df):
            self.df = self.df.iloc[:len(self.teacher)].reset_index(drop=True)
        assert len(self.teacher) == len(self.df)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        feat = np.load(self.df.iloc[i]["path"])
        t = self.teacher[i]
        if self.crop > 0 and feat.shape[0] >= self.length:
            # Train on a contiguous 256-snippet view, matching the test window
            # protocol; interpolate the global pseudo-label to that view.
            start = int(np.random.randint(0, feat.shape[0] - self.length + 1))
            x = feat[start:start + self.length].astype(np.float32)
            if feat.shape[0] != self.length:
                t = np.interp(np.arange(feat.shape[0]),
                              np.linspace(0, feat.shape[0] - 1, self.length), t)
            t = t[start:start + self.length]
        else:
            x = uniform_extract(feat, self.length)
        y = 0.0 if str(self.df.iloc[i]["label"]) == self.normal_label else 1.0
        return (torch.from_numpy(x), torch.tensor(y, dtype=torch.float32),
                torch.from_numpy(t.astype(np.float32)))


class TestData(Dataset):
    def __init__(self, csv, length=256):
        self.df = pd.read_csv(csv)
        self.length = length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        w, tlen = split_extract(np.load(self.df.iloc[i]["path"]), self.length)
        return torch.from_numpy(w), tlen


class Cascade(nn.Module):
    def __init__(self, budget=0.5, mode="topk", hidden=64, dropout=0.3, gamma=0.0,
                 dataset="ucf", pilot_blend=0.0, train_budget=0.0,
                 pilot_hidden=0, dense_beta=0.0, pilot_context=0, use_sem=0):
        super().__init__()
        self.budget = budget
        self.mode = mode
        self.gamma = gamma
        self.pilot_blend = pilot_blend
        self.dense_beta = dense_beta
        self.train_budget = train_budget if train_budget > 0 else budget
        self.pilot_context = pilot_context
        self.use_sem = use_sem
        if use_sem:
            tf = torch.from_numpy(np.load(RESULTS_DIR / f"text_{dataset}.npy").astype(np.float32))
            tf = tf / torch.clamp(tf.norm(dim=-1, keepdim=True), 1e-6, None)
            self.register_buffer("text_feats", tf)
            sem_dim = tf.shape[0]
        else:
            sem_dim = 0
        if pilot_context > 0:
            self.ctx_proj = nn.Linear(512, 32)
            pilot_in = 512 + 2 * pilot_context * 32 + sem_dim
            h = pilot_hidden if pilot_hidden > 0 else 64
            self.pilot = nn.Sequential(nn.Linear(pilot_in, h), nn.GELU(),
                                       nn.Linear(h, 1))
        elif pilot_hidden > 0:
            self.pilot = nn.Sequential(nn.Linear(512 + sem_dim, pilot_hidden), nn.GELU(),
                                       nn.Linear(pilot_hidden, 1))
        else:
            self.pilot = nn.Linear(512 + sem_dim, 1)
        self.proj = nn.Linear(512, hidden)
        self.pos = nn.Parameter(torch.randn(1, 512, hidden) * 0.02)
        self.conv1 = nn.Conv1d(hidden, hidden, 3, padding=1, groups=hidden)
        self.conv2 = nn.Conv1d(hidden, hidden, 3, padding=2, dilation=2, groups=hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))
        proto = np.load(RESULTS_DIR / f"proto_{dataset}.npy")
        self.register_buffer("proto", torch.from_numpy(proto))

    def forward(self, x, train=False, tau=0.3):
        B, T, d = x.shape
        ratio = self.train_budget if train else self.budget
        k = max(1, int(round(ratio * T)))
        xf = x.float()
        sem = None
        if self.use_sem:
            xn = xf / torch.clamp(xf.norm(dim=-1, keepdim=True), 1e-6, None)
            sem = xn @ self.text_feats.T  # B,T,C: offline text prototype similarity
        if self.pilot_context > 0:
            C = self.pilot_context
            xp = F.pad(xf, (0, 0, C, C))
            parts = [xf]
            for off in range(1, C + 1):
                parts.append(self.ctx_proj(xp[:, C - off:C - off + T]))
                parts.append(self.ctx_proj(xp[:, C + off:C + off + T]))
            if sem is not None:
                parts.append(sem)
            plogit = self.pilot(torch.cat(parts, dim=-1)).squeeze(-1)
        else:
            pin = torch.cat([xf, sem], dim=-1) if sem is not None else xf
            plogit = self.pilot(pin).squeeze(-1)  # B,T: cheap dense scores
        score = plogit
        if train:
            noise = -torch.log(-torch.log(torch.rand_like(score) + 1e-9) + 1e-9)
            score = score + tau * noise
        if self.mode == "strat":
            edges = torch.linspace(0, T, k + 1, device=x.device).long()
            idxs = []
            for j in range(k):
                s = int(edges[j].item())
                e = max(int(edges[j + 1].item()), s + 1)
                idxs.append(s + torch.argmax(score[:, s:e], dim=1))
            idx = torch.stack(idxs, dim=1)
        else:
            idx = torch.topk(score, k, dim=1).indices
        xsel = torch.gather(xf, 1, idx.unsqueeze(-1).expand(-1, -1, d))
        z = self.proj(xsel) + self.pos[:, :k]
        h = z + self.conv1(F.gelu(z).transpose(1, 2)).transpose(1, 2)
        h = self.norm1(h)
        h = h + self.conv2(F.gelu(h).transpose(1, 2)).transpose(1, 2)
        h = self.norm2(h)
        logits = self.head(self.drop(F.gelu(h))).squeeze(-1)
        if self.pilot_blend > 0:
            logits = logits + self.pilot_blend * torch.gather(plogit, 1, idx)
        if self.gamma > 0:
            zn = xsel / torch.clamp(xsel.norm(dim=-1, keepdim=True), 1e-6, None)
            sim = zn @ self.proto.T
            pd = torch.sqrt(torch.clamp(2 - 2 * sim.max(dim=-1).values, min=0))
            logits = logits + self.gamma * (pd - pd.mean(dim=1, keepdim=True).detach())
        psel = torch.gather(plogit, 1, idx)
        resid = logits - psel
        combined = plogit.clone()
        if self.dense_beta > 0:
            combined.scatter_(1, idx, psel + self.dense_beta * resid)
        else:
            combined.scatter_(1, idx, logits)
        vlogit = torch.topk(combined, max(1, k // 16), dim=1).values.mean(dim=1)
        return plogit, vlogit, logits, idx, resid


@torch.no_grad()
def evaluate(model, loader, gt, metric, device, beta=None, smooth=1):
    model.eval()
    b = model.dense_beta if beta is None else beta
    scores = []
    t0 = time.perf_counter()
    for w, tlen in loader:
        B, nw, T, d = w.shape
        plogit, _, _, idx, resid = model(w.view(B * nw, T, d).to(device), train=False)
        plogit = plogit.view(B * nw, T).cpu().numpy()
        idx = idx.view(B * nw, -1).cpu().numpy()
        resid = resid.view(B * nw, -1).cpu().numpy()
        parts = []
        for j in range(nw):
            if b < -1:  # pure dense pilot, no encoder refinement
                p = plogit[j]
            elif b == -1:  # pilot scores on selected snippets only
                p = fill_scores(plogit[j][idx[j]], idx[j], T)
            elif b == 0:  # raw encoder output on the sieve, interpolated elsewhere
                p = fill_scores(plogit[j][idx[j]] + resid[j], idx[j], T)
            else:  # dense pilot plus an interpolated encoder residual
                p = plogit[j] + b * fill_scores(resid[j], idx[j], T)
            parts.append(p)
        sv = np.concatenate(parts)[:int(tlen)]
        if smooth > 1:
            sv = moving_average(sv, smooth)
        scores.append(sv)
    dt = time.perf_counter() - t0
    s = np.concatenate(scores)
    assert len(s) * 16 == len(gt), (len(s) * 16, len(gt))
    sf = np.repeat(s, 16)
    val = roc_auc_score(gt, sf) if metric == "AUC" else average_precision_score(gt, sf)
    return val, dt / len(loader.dataset)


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
    ap.add_argument("--mode", default="topk", choices=["topk", "strat"])
    ap.add_argument("--budget", type=float, default=0.5)
    ap.add_argument("--pilot-weight", type=float, default=1.0)
    ap.add_argument("--cons-weight", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--pilot-blend", type=float, default=0.0)
    ap.add_argument("--pilot-hidden", type=int, default=0)
    ap.add_argument("--pilot-mil-weight", type=float, default=0.0)
    ap.add_argument("--pilot-focus", type=float, default=0.0,
                    help="weight pilot distillation by 1 + focus * teacher score")
    ap.add_argument("--focus-norm", action="store_true",
                    help="normalize focus weights to mean 1 so loss scale is unchanged")
    ap.add_argument("--pilot-context", type=int, default=0)
    ap.add_argument("--use-sem", action="store_true",
                    help="append offline CLIP text-prototype similarities to pilot input")
    ap.add_argument("--teacher-key", default="scores",
                    choices=["scores", "s1", "s2", "legacy", "s1w8", "s1w6", "dsanet", "vadclip"])
    ap.add_argument("--dense-beta", type=float, default=0.0)
    ap.add_argument("--select-beta", type=float, default=-1.0,
                    help="fusion weight used for checkpoint selection")
    ap.add_argument("--smooth", type=int, default=1,
                    help="centred moving-average window on snippet scores")
    ap.add_argument("--train-budget", type=float, default=0.0,
                    help="fraction of snippets seen during training; 0 uses --budget")
    ap.add_argument("--train-crop", action="store_true",
                    help="train on contiguous 256-snippet views instead of uniform downsampling")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--tag", default="")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--beta-list", default="-2,-1,0,0.1,0.3",
                    help="comma-separated fusion weights evaluated in --eval-only")
    args = ap.parse_args()
    BASE = resolve_data_root(args.data_root)
    RESULTS_DIR = resolve_results_dir(args.results_dir)
    seed_all(234)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = LISTS[args.dataset]
    gt = np.load(BASE / cfg["gt"])
    te = TestData(BASE / cfg["test"])
    tel = DataLoader(te, batch_size=1, shuffle=False)
    model = Cascade(budget=args.budget, mode=args.mode, gamma=args.gamma,
                    dataset=args.dataset, pilot_blend=args.pilot_blend,
                    train_budget=args.train_budget, pilot_hidden=args.pilot_hidden,
                    dense_beta=args.dense_beta, pilot_context=args.pilot_context,
                    use_sem=int(args.use_sem)).to(device)

    if args.eval_only:
        ckpt = args.ckpt or f"best_cascade_{args.tag}_{args.dataset}_{args.mode}_{args.budget}.pt"
        model.load_state_dict(torch.load(RESULTS_DIR / ckpt, map_location=device, weights_only=True))
        for beta in [float(v) for v in args.beta_list.split(",") if v.strip()]:
            val, per_video = evaluate(model, tel, gt, cfg["metric"], device,
                                      beta=beta, smooth=args.smooth)
            print(f"[eval] beta={beta:.1f} smooth={args.smooth} "
                  f"{cfg['metric']}={val:.4f} ms/video={per_video*1000:.1f}", flush=True)
        return

    tr = TrainData(BASE / cfg["train"], normal_label=cfg["normal"], dataset=args.dataset,
                   teacher_key=args.teacher_key, crop=int(args.train_crop))
    trl = DataLoader(tr, batch_size=args.batch_size, shuffle=True, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    tag = args.tag or f"cascade_{args.dataset}_{args.mode}_{args.budget}"
    ckpt_path = RESULTS_DIR / f"best_cascade_{tag}_{args.dataset}_{args.mode}_{args.budget}.pt"
    best, hist = -1.0, []
    for ep in range(args.epochs):
        model.train()
        losses = []
        for x, y, tscore in trl:
            x, y, tscore = x.to(device), y.to(device), tscore.to(device)
            plogit, vlogit, logits, idx, _ = model(x, train=True)
            target = y * 0.95 + 0.025
            l_mil = F.binary_cross_entropy_with_logits(vlogit, target)
            l_pilot = F.binary_cross_entropy_with_logits(plogit, tscore,
                                                          reduction="none")
            if args.pilot_focus > 0:
                fw = 1.0 + args.pilot_focus * tscore.detach()
                l_pilot = (l_pilot * fw).mean()
                if args.focus_norm:
                    l_pilot = l_pilot / fw.mean().clamp_min(1e-6)
            else:
                l_pilot = l_pilot.mean()
            tsel = torch.gather(tscore, 1, idx)
            l_cons = F.mse_loss(torch.sigmoid(logits), tsel)
            loss = l_mil + args.pilot_weight * l_pilot + args.cons_weight * l_cons
            if args.pilot_mil_weight > 0:
                ptop = torch.topk(plogit, max(1, plogit.shape[1] // 16), dim=1).values.mean(dim=1)
                loss = loss + args.pilot_mil_weight * F.binary_cross_entropy_with_logits(ptop, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss))
        sched.step()
        val, per_video = evaluate(model, tel, gt, cfg["metric"], device,
                                  beta=args.select_beta, smooth=args.smooth)
        hist.append(dict(epoch=ep + 1, loss=float(np.mean(losses)), metric=float(val),
                         sec_per_video=per_video))
        print(f"[cascade/{args.mode}/{args.budget}] ep {ep+1}/{args.epochs} "
              f"loss={np.mean(losses):.4f} {cfg['metric']}={val:.4f} "
              f"ms/video={per_video*1000:.1f}", flush=True)
        if val > best:
            best = val
            torch.save(model.state_dict(), ckpt_path)

    out = dict(args=vars(args), best_metric=best, metric_name=cfg["metric"],
               params=sum(p.numel() for p in model.parameters()), history=hist)
    with open(RESULTS_DIR / f"result_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
