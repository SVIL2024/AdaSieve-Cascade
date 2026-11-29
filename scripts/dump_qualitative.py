"""Dump per-video beta=-1 anomaly scores + GT for qualitative figure selection.

Runs a released final checkpoint over the test split, computes per-video
statistics, and saves the arrays of two selected videos per dataset:
  (a) highest frame-level AP with ONE contiguous GT segment covering <=25% snippets
  (b) highest frame-level AP with >=2 contiguous GT segments
Usage:
  python dump_qualitative.py --dataset ucf --ckpt best_cascade_ucf_focus256_lr1e3_ucf_strat_0.5.pt --smooth 21 --out qual_ucf
  python dump_qualitative.py --dataset xd  --ckpt best_cascade_xd_focus256_lr8e4_nosem_s1w8_xd_strat_0.5.pt --smooth 11 --out qual_xd
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cascade import Cascade, TestData, moving_average  # noqa: E402
from run import BASE, LISTS, ROOT, seed_all, fill_scores  # noqa: E402


def segments(mask):
    segs, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            segs.append((start, i))
            start = None
    if start is not None:
        segs.append((start, len(mask)))
    return segs


@torch.no_grad()
def video_scores(model, w, tlen, device="cuda", T=256):
    w = w.to(device)
    B, nw, dT, d = w.shape
    plogit, _, _, idx, resid = model(w.reshape(B * nw, dT, d), train=False)
    plogit = plogit.reshape(B * nw, dT).cpu().numpy()
    idx = idx.reshape(B * nw, -1).cpu().numpy()
    parts = []
    for j in range(nw):
        # beta = -1 path: selected guidance logits, linear interpolation elsewhere
        parts.append(fill_scores(plogit[j][idx[j]], idx[j], dT))
    return np.concatenate(parts)[:int(tlen)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ucf", choices=["ucf", "xd"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--smooth", type=int, default=21)
    ap.add_argument("--beta", type=float, default=-1.0)
    ap.add_argument("--out", default="qual_ucf")
    args = ap.parse_args()
    seed_all(234)
    device = "cuda"
    cfg = LISTS[args.dataset]
    gt = np.load(BASE / cfg["gt"]).astype(np.float32)
    te = TestData(BASE / cfg["test"])
    tel = DataLoader(te, batch_size=1, shuffle=False)

    model = Cascade(budget=0.5, mode="strat", dataset=args.dataset,
                    pilot_context=4).to(device)
    model.load_state_dict(torch.load(ROOT / "results" / args.ckpt,
                                     map_location=device, weights_only=True))
    model.eval()

    store, offset, recs = [], 0, 0
    for i, (w, tlen) in enumerate(tel):
        tlen = int(tlen)
        raw = video_scores(model, w, tlen, device)
        final = moving_average(raw, args.smooth)
        n_frames = tlen * 16
        gt_f = gt[offset:offset + n_frames]
        offset += n_frames
        if len(gt_f) != n_frames:
            break
        g = gt_f.reshape(tlen, 16).mean(axis=1)
        mask = g > 0.5
        segs = segments(mask)
        ap = average_precision_score(gt_f, np.repeat(final, 16))
        store.append(dict(idx=i, tlen=tlen, ap=float(ap), n_seg=len(segs),
                          coverage=float(mask.mean()),
                          name=Path(te.df.iloc[i]["path"]).stem,
                          raw=raw.astype(np.float32),
                          final=final.astype(np.float32), gt=gt_f))
        recs += 1
        if i % 100 == 0:
            print(f"[{args.dataset}] {i} videos", flush=True)

    def pick(cond):
        cands = [r for r in store if cond(r)]
        return max(cands, key=lambda r: r["ap"]) if cands else None

    best_single = pick(lambda r: r["n_seg"] == 1 and r["coverage"] <= 0.25)
    best_multi = pick(lambda r: r["n_seg"] >= 2 and r["coverage"] <= 0.5)
    worst = min(store, key=lambda r: r["ap"])
    print(json.dumps(dict(videos=recs,
                          best_single={k: best_single[k] for k in ("idx", "name", "ap", "coverage")} if best_single else None,
                          best_multi={k: best_multi[k] for k in ("idx", "name", "ap", "coverage")} if best_multi else None,
                          worst={k: worst[k] for k in ("idx", "name", "ap")})), flush=True)

    for tag, rec in [("single", best_single), ("multi", best_multi)]:
        if rec is None:
            continue
        np.savez(ROOT / "results" / f"{args.out}_{tag}.npz",
                 raw=rec["raw"], final=rec["final"], gt=rec["gt"],
                 tlen=np.int32(rec["tlen"]), name=rec["name"], ap=np.float32(rec["ap"]))
        print("saved", f"{args.out}_{tag}.npz", rec["name"], flush=True)


if __name__ == "__main__":
    main()
