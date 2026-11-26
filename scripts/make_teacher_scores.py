"""Generate dense snippet-level pseudo-labels from the EDSS teacher.

The teacher is evaluated with the exact EDSS test protocol: non-overlapping
256-snippet windows, per-window padding mask, and the anomaly probability
``1 - softmax(logits2)[normal]``. Scores are then resampled onto the 256
snippets used by the student's training views.

This script needs an external EDSS checkout containing ``ucf.pth``, ``xd.pth``,
``src/model.py`` and ``src/utils/``. The checkout is never redistributed here.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import resolve_data_root, resolve_edss_root, resolve_results_dir  # noqa: E402
from run import LISTS, split_extract, uniform_extract  # noqa: E402

LABEL_MAP = {
    'Normal': 'normal', 'Abuse': 'abuse', 'Arrest': 'arrest', 'Arson': 'arson',
    'Assault': 'assault', 'Burglary': 'burglary', 'Explosion': 'explosion',
    'Fighting': 'fighting', 'RoadAccidents': 'roadAccidents', 'Robbery': 'robbery',
    'Shooting': 'shooting', 'Shoplifting': 'shoplifting', 'Stealing': 'stealing',
    'Vandalism': 'vandalism',
}


def teacher_scores(teacher, prompt, feat, device, maxlen=256):
    """Return (s1, s2), two ``(tlen,)`` anomaly scores from the EDSS heads."""
    w, tlen = split_extract(feat, maxlen)
    visual = torch.from_numpy(w).float().to(device)
    lengths = torch.zeros(int(tlen / maxlen) + 1)
    left = tlen
    for j in range(len(lengths)):
        if j == 0 and tlen < maxlen:
            lengths[j] = left
        else:
            lengths[j] = min(maxlen, left)
            left -= int(lengths[j])
    lengths = lengths.to(int)

    from utils.tools import get_batch_mask
    mask = get_batch_mask(lengths, maxlen).to(device)
    _, logits1, logits2 = teacher(visual, mask, prompt, lengths.to(device))
    logits2 = logits2.reshape(logits2.shape[0] * logits2.shape[1], logits2.shape[2])
    prob2 = 1.0 - logits2.softmax(dim=-1)[:, 0]
    prob1 = torch.sigmoid(logits1).reshape(-1)

    parts1, parts2 = [], []
    off = 0
    for L in lengths.cpu().numpy():
        parts1.append(prob1[off:off + int(L)])
        parts2.append(prob2[off:off + int(L)])
        off += int(L)
    full1 = torch.cat(parts1)[:tlen]
    full2 = torch.cat(parts2)[:tlen]
    idx = (np.linspace(0, tlen - 1, maxlen).astype(np.int64) if tlen > 1
           else np.zeros(maxlen, dtype=np.int64))
    return (full1[idx].cpu().numpy().astype(np.float16),
            full2[idx].cpu().numpy().astype(np.float16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='ucf', choices=['ucf', 'xd'])
    ap.add_argument('--split', default='train', choices=['train', 'test'])
    ap.add_argument('--max-videos', type=int, default=0)
    ap.add_argument('--legacy', action='store_true',
                    help='reproduce the earlier uniform-sampling logits1 labels')
    ap.add_argument('--edss-root', default=None,
                    help='EDSS checkout with src/ and checkpoints; default VAD_EDSS_ROOT')
    ap.add_argument('--data-root', default=None,
                    help='root with list/ CSVs and CLIP features; default VAD_DATA_ROOT')
    ap.add_argument('--results-dir', default=None,
                    help='output directory; default VAD_RESULTS_DIR or ./results')
    args = ap.parse_args()

    edss = resolve_edss_root(args.edss_root)
    data = resolve_data_root(args.data_root)
    out_dir = resolve_results_dir(args.results_dir)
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

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg = LISTS[args.dataset]
    csv = data / (cfg['train'] if args.split == 'train' else cfg['test'])
    ckpt = edss / f'{args.dataset}.pth'

    if args.dataset == 'ucf':
        lmap = LABEL_MAP
        layers, window = 2, 8
    else:
        lmap = {'A': 'normal', 'B1': 'fighting', 'B2': 'shooting', 'B4': 'riot',
                'B5': 'abuse', 'B6': 'car accident', 'G': 'explosion'}
        layers, window = 1, 64

    teacher = CLIPVAD(len(lmap), 512, 256, 512, 1, layers, window, 10, 10, device).to(device)
    load_checkpoint(teacher, str(ckpt), device)
    teacher.eval()
    prompt = get_prompt_text(lmap)

    df = pd.read_csv(csv)
    if args.max_videos > 0:
        df = df.iloc[:args.max_videos].reset_index(drop=True)
    out1 = np.zeros((len(df), 256), dtype=np.float16)
    out2 = np.zeros((len(df), 256), dtype=np.float16)

    with torch.no_grad():
        for i, path in enumerate(df['path']):
            if args.legacy:
                x = torch.from_numpy(uniform_extract(np.load(path), 256)).float()
                x = x.unsqueeze(0).to(device)
                _, logits1, _ = teacher(x, None, prompt, torch.tensor([256], device=device))
                out1[i] = torch.sigmoid(logits1[0].squeeze(-1)).float().cpu().numpy()
            else:
                out1[i], out2[i] = teacher_scores(teacher, prompt, np.load(path), device)
            if (i + 1) % 2000 == 0:
                print(f'{i + 1}/{len(df)}', flush=True)

    suffix = '' if args.split == 'train' else f'_{args.split}'
    base = f'teacher_{args.dataset}{suffix}'
    if args.legacy:
        np.save(out_dir / f'{base}_legacy.npy', out1)
        print(f'saved {base}_legacy.npy shape={out1.shape}')
    else:
        blended = 0.5 * out1.astype(np.float32) + 0.5 * out2.astype(np.float32)
        arrays = [(f'{base}_scores.npy', blended.astype(np.float16)),
                  (f'{base}_s1.npy', out1), (f'{base}_s2.npy', out2)]
        for name, arr in arrays:
            np.save(out_dir / name, arr)
            print(f'saved {name} shape={arr.shape}')


if __name__ == '__main__':
    main()
