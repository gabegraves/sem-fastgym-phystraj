# Pitfalls and Executable Pre-Checks · Project 3.25 SEM-FASTGym

Observed optical, optimization, and evaluation pitfalls in offline SEM focus–stigmation control and the checks built into the controller and validation suite.

1. **Gaussian blur sign degeneracy from a single frame.**
   - *Observed failure:* The blur covariance contains isotropic ($a^2+b^2+c^2$) and directional ($2ab, 2ac$) terms that are invariant under $(a,b,c) \to (-a,-b,-c)$, so a single defocused/astigmatic frame cannot uniquely determine correction signs.
   - *Executable check:* Always acquire a deliberate focus probe $\Delta a$ as frame 2 so directional changes $2b\Delta a$ and $2c\Delta a$ disambiguate both stigmator signs (`deploy/afas_phys_v2.py` + `results/physics_audit.json`).

2. **Multi-modal sharpness peaks (23 of 40 volumes).**
   - *Observed failure:* Stopping immediately upon seeing a local sharpness increase traps controllers at false peaks on more than half the volumes.
   - *Executable check:* Probe adjacent focus/stigmator neighbors around the sharpest visited setting and explicitly return to the highest-scoring verified frame before issuing `stop` (verified frame-by-frame in `replay.py` on Volume 1: target reached frame 4, neighbors checked frames 5–7, return/stop frame 8).

3. **Out-of-bounds grid excursions (617 / 25,346 starts at 25 frames).**
   - *Observed failure:* Aggressive predicted jumps $>2$ steps beyond the recorded volume terminate immediately as failures.
   - *Executable check:* Clamp candidate jumps to $\pm 3$ steps per axis relative to the sharpest visited state and verify parity between PyTorch and ONNX Runtime (`parity_check.json`, max diff $<2.2\times 10^{-5}$, 80/80 trajectories matched).

4. **Budget-regime dependence (when learning beats strong simple baselines).**
   - *Observed behavior:* At 10 frames, `PhysTraj-v2` beats matched multi-axis quadratic search by **+55.2 pp** (`76.8%` vs `21.5%`). At 25 frames, quadratic search closes within **1.5 pp** (`86.2%` vs `87.7%`, though using `18.8` vs `11.0` frames).
   - *Executable check:* Report both tight (10-frame) and generous (25-frame) budgets under identical movement permissions rather than cherry-picking a single horizon (`check_results.py`).

5. **Model-free PPO sample inefficiency and training-coverage confounds.**
   - *Observed failure:* Locally trained single-axis PPO (1.5M steps/fold, held-out CV) reached only `1.4%` at 10 frames and `54.2%` at 25 frames (exhausting all 25 frames without stopping on `9,498` starts), whereas upstream PPO (`73.2%`) trained on all 40 volumes.
   - *Executable check:* Separate held-out CV results from all-volume checkpoints (`TRAINING.md`, `fits.json`) and match step budgets explicitly.

6. **Fold-0 stopping selection and specimen-identity limits.**
   - *Observed limitation:* Fold 0 (`95.1%`) was used while refining the stopping criterion (remaining four folds average `85.8%`, fold spread $81.8\text{–}95.1\%$, SD $4.5\text{ pp}$), and specimen identities across the 40 volumes are not published.
   - *Executable check:* Report per-fold spreads explicitly (`results/cv5_master_summary.json`) and restrict claims to tested volumes until validated on independently labeled materials.
