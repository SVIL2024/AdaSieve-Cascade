"""Distil an EDSS teacher's snippet ranking into the AdaSieve selector.

Optional preprocessing script used only to build an initial selector for the
weak-label baselines. The released detector does not load the teacher at
inference. Requires an external EDSS checkout (see ``--edss-root``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import resolve_data_root, resolve_edss_root, resolve_results_dir  # noqa: E402
from run import AdaSieve, seed_all, uniform_extract  # noqa: E402

LABEL_MAP = {
    'Normal': 'normal', 'Abuse': 'abuse', 'Arrest': 'arrest', 'Arson': 'arson',
    'Assault': 'assault', 'Burglary': 'burglary', 'Explosion': 'explosion',
    'Fighting': 'fighting', 'RoadAccidents': 'roadAccidents', 'Robbery': 'robbery',
    'Shooting': 'shooting', 'Shoplifting': 'shoplifting', 'Stealing': 'stealing',
    'Vandalism': 'vandalism',
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-videos', type=int, default=4000)
    ap.add_argument('--budget', type=float, default=0.5)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--edss-root', default=None,
                    help='EDSS checkout with src/ and checkpoints; default VAD_EDSS_ROOT')
    ap.add_argument('--data-root', default=None,
                    help='root with list/ CSVs and CLIP features; default VAD_DATA_ROOT')
    ap.add_argument('--results-dir', default=None,
                    help='input/output directory; default VAD_RESULTS_DIR or ./results')
    args = ap.parse_args()

    edss = resolve_edss_root(args.edss_root)
    data = resolve_data_root(args.data_root)
    results = resolve_results_dir(args.results_dir)
    sys.path.insert(0, str(edss / 'src'))
    shim = edss / '_win_shim'
    if shim.exists():
        sys.path.insert(0, str(shim))

    try:
        from model import CLIPVAD
        from utils.runner import load_checkpoint
        from utils.tools import get_prompt_text
    except ImportError as exc:
        raise SystemExit(
            f'Cannot import EDSS modules from {edss / "src"}. '
            'Set --edss-root or VAD_EDSS_ROOT to a valid EDSS checkout.'
        ) from exc

    seed_all(234)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    teacher = CLIPVAD(14, 512, 256, 512, 1, 2, 8, 10, 10, device).to(device)
    load_checkpoint(teacher, str(edss / 'ucf.pth'), device)
    teacher.eval()
    prompt = get_prompt_text(LABEL_MAP)

    proto = np.load(results / 'proto_ucf.npy')
    student = AdaSieve(budget=args.budget, mode='strat', proto=proto, gamma=1.0).to(device)

    df = pd.read_csv(data / 'list' / 'ucf_CLIP_rgb.csv')
    rng = np.random.default_rng(234)
    idx = rng.choice(len(df), size=args.n_videos, replace=False)
    calib = []
    for i in idx[:128]:
        x = torch.from_numpy(uniform_extract(np.load(df.iloc[int(i)]['path']), 256))
        x = x.float().unsqueeze(0).to(device)
        with torch.no_grad():
            d, _ = student.descriptors(x)
        calib.append(d.squeeze(0).cpu().numpy())
    calib = np.concatenate(calib, axis=0)
    student.dmean.copy_(torch.from_numpy(calib.mean(0)))
    student.dstd.copy_(torch.from_numpy(np.clip(calib.std(0), 1e-3, None)))

    desc_all, targets = [], []
    k = int(args.budget * 256)
    edges = np.linspace(0, 256, k + 1).astype(int)
    with torch.no_grad():
        for n, i in enumerate(idx):
            feat = uniform_extract(np.load(df.iloc[int(i)]['path']), 256)
            x = torch.from_numpy(feat).float().unsqueeze(0).to(device)
            d, _ = student.descriptors(x)
            _, logits1, _ = teacher(x, None, prompt, torch.tensor([256], device=device))
            score = torch.sigmoid(logits1[0].squeeze(-1)).cpu().numpy()
            bin_scores = np.array([
                score[edges[j]:max(edges[j + 1], edges[j] + 1)].max() for j in range(k)
            ])
            cutoff = np.median(bin_scores)
            y = np.zeros(256, dtype=np.float32)
            for j in range(k):
                s, e = edges[j], max(edges[j + 1], edges[j] + 1)
                if bin_scores[j] > cutoff:
                    y[s:e] = 1.0
            desc_all.append(d.squeeze(0).cpu().numpy())
            targets.append(y)
            if (n + 1) % 1000 == 0:
                print(f'teacher pass {n + 1}/{len(idx)}', flush=True)

    xtr = torch.from_numpy(np.concatenate(desc_all)).float().to(device)
    ytr = torch.from_numpy(np.concatenate(targets)).float().to(device)
    opt = torch.optim.AdamW(student.sel.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(args.epochs):
        perm = torch.randperm(len(xtr), device=device)
        total = 0.0
        for j in range(0, len(perm), 4096):
            b = perm[j:j + 4096]
            logit = student.sel(xtr[b]).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logit, ytr[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        print(f'selector epoch {ep + 1}/{args.epochs} loss={total / len(xtr):.4f}', flush=True)

    torch.save(student.sel.state_dict(), results / 'selector_ucf.pt')
    print('saved results/selector_ucf.pt')


if __name__ == '__main__':
    main()
