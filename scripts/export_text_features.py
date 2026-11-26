"""Export EDSS learned text prototypes for cheap offline semantic features.

At inference the student only multiplies frozen CLIP visual features by these
pre-computed text prototypes; no CLIP text encoder is kept in the pipeline.
Requires an external EDSS checkout (see ``--edss-root``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import resolve_edss_root, resolve_results_dir  # noqa: E402

LABEL_MAPS = {
    'ucf': {'Normal': 'normal', 'Abuse': 'abuse', 'Arrest': 'arrest',
            'Arson': 'arson', 'Assault': 'assault', 'Burglary': 'burglary',
            'Explosion': 'explosion', 'Fighting': 'fighting',
            'RoadAccidents': 'roadAccidents', 'Robbery': 'robbery',
            'Shooting': 'shooting', 'Shoplifting': 'shoplifting',
            'Stealing': 'stealing', 'Vandalism': 'vandalism'},
    'xd': {'A': 'normal', 'B1': 'fighting', 'B2': 'shooting', 'B4': 'riot',
           'B5': 'abuse', 'B6': 'car accident', 'G': 'explosion'},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='xd', choices=['xd', 'ucf'])
    ap.add_argument('--edss-root', default=None,
                    help='EDSS checkout with src/ and checkpoints; default VAD_EDSS_ROOT')
    ap.add_argument('--results-dir', default=None,
                    help='output directory; default VAD_RESULTS_DIR or ./results')
    args = ap.parse_args()

    edss = resolve_edss_root(args.edss_root)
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
    lmap = LABEL_MAPS[args.dataset]
    layers, window = (2, 8) if args.dataset == 'ucf' else (1, 64)
    teacher = CLIPVAD(len(lmap), 512, 256, 512, 1, layers, window, 10, 10, device).to(device)
    load_checkpoint(teacher, str(edss / f'{args.dataset}.pth'), device)
    teacher.eval()

    with torch.no_grad():
        t = teacher.encode_textprompt(get_prompt_text(lmap))
    t = t.float().cpu().numpy()
    np.save(out_dir / f'text_{args.dataset}.npy', t.astype(np.float32))
    print(f'saved text_{args.dataset}.npy shape={t.shape}')


if __name__ == '__main__':
    main()
