# Released artifacts

This directory contains only compact artifacts needed to evaluate and reproduce the reported results.

- `best_cascade_ucf_focus256_lr1e3_ucf_strat_0.5.pt` — final UCF-Crime checkpoint (88.65% AUC).
- `best_cascade_xd_focus256_lr8e4_nosem_s1w8_xd_strat_0.5.pt` — final XD-Violence checkpoint (85.91% AP; no text-prototype branch, s1w8 teacher target).
- `proto_ucf.npy`, `proto_xd.npy` — unsupervised normal prototypes computed from training features.
- `best_cascade_{ucf,xd}_dsanetteacher_*.pt`, `best_cascade_{ucf,xd}_vclip_teacher_*.pt` — teacher-family ablation checkpoints (paper Section: Teacher family).
- `best_pilotonly_{ucf,xd}_*.pt` — guidance-only ablation checkpoints.
- `SHA256SUMS.txt` — checksums for all released artifacts.
- `text_ucf.npy`, `text_xd.npy` — offline-exported EDSS text prototypes, used only by the `--use-sem` text-branch ablation.
- `result_ucf_final_focus256.json`, `result_xd_final_focus256.json` — final hyperparameters and metrics.

Large teacher pseudo-label arrays (`teacher_*.npy`) are intentionally excluded because they are derived artifacts; regenerate them with `scripts/make_teacher_scores.py` if you need to retrain from scratch.
