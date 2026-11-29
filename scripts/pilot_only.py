"""Pilot-only ablation for the AdaSieve-Cascade paper.

Trains the dense context-aware pilot WITHOUT the compact encoder branches
(no video-level MIL through the combined timeline, no consistency loss) and
evaluates the deployed beta=-1 path. The pilot architecture, stratified
sieve and evaluation protocol are identical to cascade.py; only the training
objective differs (L_pilot + L_pilot-MIL instead of the full cascade loss).

Usage:
  python pilot_only.py --dataset ucf --lr 1e-3 --tag pilotonly_ucf
  python pilot_only.py --dataset xd  --lr 8e-4 --tag pilotonly_xd
  python pilot_only.py --dataset ucf --eval-only --smooth-list 21 \
      --ckpt best_pilotonly_ucf_ucf_strat_0.5.pt
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cascade import TrainData, TestData, moving_average  # noqa: E402
from run import BASE, LISTS, ROOT, seed_all, fill_scores  # noqa: E402


class PilotOnly(nn.Module):
    """Same pilot and sieve as Cascade, without proj/conv/head branches."""

    def __init__(self, budget=0.5, pilot_context=4, tau=0.3):
        super().__init__()
        self.budget = budget
        self.pilot_context = pilot_context
        self.tau = tau
        self.ctx_proj = nn.Linear(512, 32)
        pilot_in = 512 + 2 * pilot_context * 32
        self.pilot = nn.Sequential(nn.Linear(pilot_in, 64), nn.GELU(),
                                   nn.Linear(64, 1))

    def forward(self, x, train=False):
        B, T, d = x.shape
        k = max(1, int(round(self.budget * T)))
        xf = x.float()
        C = self.pilot_context
        xp = F.pad(xf, (0, 0, C, C))
        parts = [xf]
        for off in range(1, C + 1):
            parts.append(self.ctx_proj(xp[:, C - off:C - off + T]))
            parts.append(self.ctx_proj(xp[:, C + off:C + off + T]))
        plogit = self.pilot(torch.cat(parts, dim=-1)).squeeze(-1)
        score = plogit
        if train:
            noise = -torch.log(-torch.log(torch.rand_like(score) + 1e-9) + 1e-9)
            score = score + self.tau * noise
        edges = torch.linspace(0, T, k + 1, device=x.device).long()
        idxs = []
        for j in range(k):
            s = int(edges[j].item())
            e = max(int(edges[j + 1].item()), s + 1)
            idxs.append(s + torch.argmax(score[:, s:e], dim=1))
        idx = torch.stack(idxs, dim=1)
        return plogit, idx


@torch.no_grad()
def evaluate(model, loader, gt, metric, device, smooth=1):
    model.eval()
    scores = []
    t0 = time.perf_counter()
    for w, tlen in loader:
        B, nw, T, d = w.shape
        plogit, idx = model(w.view(B * nw, T, d).to(device), train=False)
        plogit = plogit.view(B * nw, T).cpu().numpy()
        idx = idx.view(B * nw, -1).cpu().numpy()
        parts = []
        for j in range(nw):
            # beta = -1 path: selected pilot logits, linear interpolation elsewhere
            parts.append(fill_scores(plogit[j][idx[j]], idx[j], T))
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ucf", choices=["ucf", "xd"])
    ap.add_argument("--budget", type=float, default=0.5)
    ap.add_argument("--teacher-key", default="s1w8")
    ap.add_argument("--pilot-context", type=int, default=4)
    ap.add_argument("--pilot-mil-weight", type=float, default=1.0)
    ap.add_argument("--pilot-focus", type=float, default=256.0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--smooth", type=int, default=9)
    ap.add_argument("--tag", default="")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--smooth-list", default="9",
                    help="comma-separated smoothers evaluated in --eval-only")
    ap.add_argument("--ckpt", default="")
    args = ap.parse_args()
    seed_all(234)
    device = "cuda"
    cfg = LISTS[args.dataset]
    gt = np.load(BASE / cfg["gt"])
    te = TestData(BASE / cfg["test"])
    tel = DataLoader(te, batch_size=1, shuffle=False)
    tag = args.tag or f"pilotonly_{args.dataset}"
    ckpt_path = ROOT / "results" / f"best_{tag}_{args.dataset}_strat_{args.budget}.pt"
    model = PilotOnly(budget=args.budget, pilot_context=args.pilot_context).to(device)

    if args.eval_only:
        ckpt = (ROOT / "results" / args.ckpt) if args.ckpt else ckpt_path
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        for sm in [int(v) for v in args.smooth_list.split(",") if v.strip()]:
            val, per_video = evaluate(model, tel, gt, cfg["metric"], device, smooth=sm)
            print(f"[pilotonly-eval/{args.dataset}] smooth={sm} "
                  f"{cfg['metric']}={val:.4f} ms/video={per_video*1000:.1f}", flush=True)
        return

    tr = TrainData(BASE / cfg["train"], normal_label=cfg["normal"],
                   dataset=args.dataset, teacher_key=args.teacher_key)
    trl = DataLoader(tr, batch_size=args.batch_size, shuffle=True, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best, hist = -1.0, []
    for ep in range(args.epochs):
        model.train()
        losses = []
        for x, y, tscore in trl:
            x, y, tscore = x.to(device), y.to(device), tscore.to(device)
            plogit, _ = model(x, train=True)
            target = y * 0.95 + 0.025
            l_pilot = F.binary_cross_entropy_with_logits(plogit, tscore,
                                                         reduction="none")
            fw = 1.0 + args.pilot_focus * tscore.detach()
            l_pilot = (l_pilot * fw).mean()
            ptop = torch.topk(plogit, max(1, plogit.shape[1] // 16),
                              dim=1).values.mean(dim=1)
            l_pmil = F.binary_cross_entropy_with_logits(ptop, target)
            loss = l_pilot + args.pilot_mil_weight * l_pmil
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss))
        sched.step()
        val, per_video = evaluate(model, tel, gt, cfg["metric"], device,
                                  smooth=args.smooth)
        hist.append(dict(epoch=ep + 1, loss=float(np.mean(losses)), metric=float(val)))
        print(f"[pilotonly/{args.dataset}] ep {ep+1}/{args.epochs} "
              f"loss={np.mean(losses):.4f} {cfg['metric']}={val:.4f} "
              f"ms/video={per_video*1000:.1f}", flush=True)
        if val > best:
            best = val
            torch.save(model.state_dict(), ckpt_path)

    out = dict(args=vars(args), best_metric=best, metric_name=cfg["metric"],
               params=sum(p.numel() for p in model.parameters()), history=hist)
    with open(ROOT / "results" / f"result_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main()
