# Reward Card · Project 3.25 SEM-FASTGym

Structured experimental specification for joint focus and astigmatism alignment under tight frame budgets on recorded Hitachi SU7000 SEM volumes.

| Field | Specification |
|---|---|
| **Scientific objective** | Reach the exact 3D expert focus and $(x,y)$ stigmation setting across varied specimen morphologies in as few image acquisitions as possible (evaluated at 10-frame and 25-frame budgets). |
| **Observables** | $388\times 388$ micrographs mapped to a 91-feature physical descriptor vector per step (5-scale spatial gradients, 6-band directional Fourier power and orientation, frame-to-frame deltas, and relative lens coordinates) plus a 32-value trajectory summary. Only the evaluator accesses the target grid coordinates. |
| **Instrument-addressable actions** | Joint multi-axis moves (up to $\pm 3$ grid steps per axis from the sharpest visited setting, direct return to best visited, and stop) compared directly against single-axis moves ($\pm 1\text{–}2$ steps) and multi-axis quadratic search under matched movement rules. |
| **Costs and physical constraints** | Strict acquisition budget ($10$ or $25$ frames, initial frame included—proxy for electron dose and tuning latency); moves $>2$ grid steps outside the recorded volume terminate immediately as failed excursions. |
| **Decision and stopping rule** | Acquire a deliberate 1-step focus probe $\Delta a$ to break Gaussian blur sign symmetry ($2b\Delta a, 2c\Delta a$), apply a 4-layer trajectory transformer (`PhysTraj-v2`, 648,725 params, `34.0 ms`/step ONNX CPU) to jump from the sharpest visited position, and verify adjacent neighbors before stopping (handling multi-modal sharpness in 23/40 volumes). |
| **Independent verification** | 5-fold volume cross-validation over all `25,346` starts in 40 public volumes (`configs/folds_cv5.json`, equal-volume mean, exact match on all 3 axes): **10 frames:** `76.8%` PhysTraj-v2 joint vs `21.5%` quadratic search (**+55.2 pp**), `50.6%` single-axis PhysTraj-v2, `1.4%` local PPO (1.5M steps/fold). **25 frames:** `87.7%` (`11.0` mean frames) vs `86.2%` quadratic search (`18.8` mean frames) and `54.2%` local PPO. Pooled 25-frame exact stops: `21,567 / 25,346` (`85.1%`). |
| **Transfer boundary** | Fold 0 (`95.1%`) guided stopping-rule refinement (other 4 folds average `85.8%`); volume split does not guarantee unseen specimen classes; one training seed per fold; no live SEM hysteresis, drift, or settling-time measurement. |
| **Runtime model policy** | Compact physics-feature trajectory transformer deployed offline via ONNX Runtime on CPU (`deploy/afas_phys_v2.py`); zero language-model calls at runtime. |
