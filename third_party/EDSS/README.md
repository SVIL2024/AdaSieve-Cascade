# EDSS dependency (not vendored)

The AdaSieve-Cascade training pipeline uses dense snippet-level pseudo-labels and text prototypes produced by the public **EDSS** implementation of VadCLIP. To respect the original license and keep this repository small, EDSS source code and checkpoints are **not included**.

To regenerate those artifacts:

1. Obtain an EDSS checkout containing `ucf.pth`, `xd.pth`, `src/model.py`, `src/utils/` and (on Windows) `_win_shim/`.
2. Point the release scripts to it:

   ```bash
   export VAD_EDSS_ROOT=/path/to/EDSS-main
   # Windows: set VAD_EDSS_ROOT=E:\program\EDSS-main
   ```

3. Run the scripts described in the root `README.md`.

The released AdaSieve checkpoints already contain everything needed for inference; users do **not** need EDSS to evaluate the released models.
