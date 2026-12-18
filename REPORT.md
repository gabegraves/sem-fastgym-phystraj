# Joint focus and stigmation correction under a ten-frame limit in SEM-FASTGym

Gabe Graves · Microscopy Hackathon 3.25 · Technical report

A scanning electron microscope can lose detail for two reasons at once. The beam may be out of focus, and it may spread farther in one direction than another. We compared two sets of movement rules with the same network weights. We then compared the learned policy with a quadratic search at the same acquisition limits.

The main result depends on the image allowance. At ten frames, PhysTraj-v2 with joint moves stops exactly at the expert setting on **76.8%** of starts on average across volumes. A quadratic search with the same movement freedom scores **21.5%**. At 25 frames the gap shrinks to **1.5 percentage points**. A second comparison keeps the learned weights fixed and restricts the moves. The single-axis version scores **50.6%** at ten frames. It can change one axis by one or two steps. The joint version can move up to three steps per axis from the best point and return directly. The two paths also differ in how the last frame is spent.

[Two-page summary](SUMMARY.pdf) · [Film and transcript](TRANSCRIPT.md) · [Run the checks](README.md#replay-the-film-on-a-cpu)

## 1. Optical basis of the focus probe

In the [simulator’s beam model](https://github.com/zzy-kevin/SEM-FASTGym/blob/95d5048c8623050ba747a8a16940952c23c87350/sem_fastgym/oob_synth.py), let $a$ denote scaled defocus and $b$ and $c$ the two rotated and scaled stigmation errors. The Gaussian blur covariance has an isotropic term $a^2+b^2+c^2$ and directional terms $2ab$ and $2ac$. Reversing all three signs leaves the covariance unchanged. With stigmation fixed, a known focus step changes the directional terms by $2b\,\Delta a$ and $2c\,\Delta a$. This motivates spending the second image on a focus probe.

That argument applies to an ideal beam. A real image also contains the specimen’s texture, detector noise and sampling effects. In an [exploratory check](src/physics_audit.py), a linear fit used changes in two Fourier components from a single frequency band (0.070–0.125 cycles/pixel) to estimate the two stigmator offsets within each volume. The median in-sample R² was just **0.01115** for X and **0.01250** for Y. A single band gave very little information on a typical volume.

The [same audit](results/physics_audit.json) found that a directional sharpness score reached its global maximum at the expert setting in **39 of 40 volumes**. Yet **23** had multiple local maxima against axis neighbors. This made a search that remembers and revisits promising settings attractive. The audit used the full public collection and informed design. It provides no independent estimate of transfer.

## 2. Trajectory model and stopping rule

Each 388 × 388 frame becomes [40 measurements](src/descriptors.py). Five smoothing scales provide gradient strengths and orientations. Six Fourier bands supply power and direction. Two further channels measure high-frequency noise and total polar amplitude. The controller ranks visited settings by the log of the smaller structure-tensor eigenvalue at a two-pixel smoothing scale. This rewards detail in both directions.

The [transformer](src/phys_transformer_v2.py) sees differences from the current and best frames, relative settings and frame roles. Subtraction removes shared additive offsets. Texture can still influence the result. The model retains up to 24 observations with 91 features each, a mask and 32 context values including a local quadratic estimate. Four attention layers produce a predicted correction from the best setting, axis uncertainties and stop scores. The exported network has 648,725 parameters.

The [movement rules](src/train_phys_v2.py) round and cap the predicted correction at three lattice steps per axis from the best point. The controller can probe unvisited neighbors along uncertain axes. After three neighbor checks, it can accept the best point if its predicted probability is at least 0.92 and the residual magnitude on every axis is below 0.45. With all six neighbors checked, asymmetric sharpness drops can trigger a diagonal probe. Returning from another point costs a frame. At the limit, the controller stops where it is. Reaching the target mid-search earns nothing on its own.

Training uses descriptors from recorded in-bounds frames. It augments them with rotation, noise, inversion and mixtures of two training volumes. The [training defaults](src/train_phys_v2.py) use 24,000 initial trajectories and three rounds of 6,000 trajectories from the evolving controller. Training labels include true offsets. At inference the policy receives only image-derived measurements, relative moves and the remaining allowance. Its auxiliary action head does not choose the moves. No language model participates at runtime.

## 3. Matched trajectories

![A paired run on the same recorded field](plots/replay.png)

**Figure 1.** Selected frames from the two ten-frame runs. Each panel shows the same 372 × 288 pixel crop from a 388 × 388 pixel micrograph. The last column gives the stop frame.

Both runs start at **(−3, −3, +3)** on `vol_01`, with ten frames including the starting image. Coordinates here are target-relative (focus, X, Y). The policy starts at relative (0, 0, 0) with no target coordinates. These [paths](example/paths.json) come from the upstream simulator and the Fold 0 ONNX export. All displayed frames are recorded micrographs.

| Frame | Joint moves | Single-axis moves |
|---:|---|---|
| 1 | −3, −3, +3 | −3, −3, +3 |
| 2 | −2, −3, +3 | −2, −3, +3 |
| 3 | −1, −1, 0 | −2, −3, +1 |
| 4 | 0, 0, 0 | −2, −1, +1 |
| 5 | −1, 0, 0 | 0, −1, +1 |
| 6 | +1, 0, 0 | 0, 0, +1 |
| 7 | 0, +1, 0 | 0, 0, 0 |
| 8 | 0, 0, 0 · stop | −1, 0, 0 |
| 9 | Finished | +1, 0, 0 |
| 10 | Finished | 0, 0, 0 · stop |

On the left, the sharpness score on frame four is **5.276**. The next three images score **4.542**, **4.830** and **4.875**. The controller returns to the peak. On the right, reaching the same setting takes seven frames. The controller spends its last frame returning to it. This chosen example illustrates the decision rule. Its volume was excluded from Fold 0 weight training, though we used Fold 0 during development.

## 4. Five-fold evaluation

The [official split](results/folds_cv5.json) rotates eight validation volumes through five folds. Each fold trains on the other 32. The [evaluation harness](src/cv5_harness.py) enumerates every recorded start, 25,346 in total per method, budget and boundary condition. The dataset contains 40 regions across ten specimens. The public manifest gives no grouping that would establish a specimen-disjoint split. Fold 0 informed model choice and changes to the stopping rules. Treat these numbers as development cross-validation on held-out volumes.

Every controller pays for the starting image and each subsequent acquisition. A stop succeeds only at the expert grid point. Each cap starts a fresh evaluation because the remaining budget changes decisions. Joint moves may change several controls before one acquisition. Single-axis moves (`full13`) allow ±1 or ±2 steps on one axis, or stop. The simulator counts images and does not charge extra for moving several controls or traveling farther. No result measures mechanical settling, beam dose or live elapsed time.

The following percentages weight each volume equally. Open boundaries synthesize micrographs up to two steps beyond the grid and end the run for larger excursions. Closed boundaries clamp moves at the recorded edge. Mean frames include failed attempts. Values come from the [five-fold summary](results/cv5_master_summary.json).

| Controller | Moves | Open 10 | Open 15 | Open 25 | Open 50 | Closed 25 | Mean frames, open 25 |
|---|---|---:|---:|---:|---:|---:|---:|
| PhysTraj-v2 | Joint | 76.8 | 85.8 | 87.7 | 87.9 | 88.3 | 10.97 |
| Quadratic search | Joint | 21.5 | 56.1 | 86.2 | 87.4 | 86.0 | 18.84 |
| Quadratic line search | Joint | 0.0 | 0.0 | 18.5 | 76.9 | 18.8 | 23.45 |
| Coordinate sweep | Joint | 0.1 | 3.6 | 11.9 | 37.4 | 16.6 | 19.46 |
| Nelder–Mead | Joint | 0.0 | 1.9 | 17.4 | 37.7 | 15.6 | 20.62 |
| PhysTraj-v2 | Single | 50.6 | 71.7 | 85.6 | 87.4 | 85.9 | 14.09 |
| Local PPO | Single | 1.4 | 13.3 | 54.2 | 74.9 | 43.7 | 20.73 |
| Local DAgger | Single | 14.7 | 32.6 | 41.7 | 43.7 | 32.9 | 12.69 |
| Organizer PPO (all volumes) | Single | 2.6 | 22.3 | 73.2 | 87.0 | 56.3 | 19.21 |

The organizer trained the supplied PPO on all 40 volumes. Its results describe those same volumes. The local PPO used the five training splits.

![Matched frame limits](plots/budgets.png)

**Figure 2.** Exact stop rate (%) averaged equally across 40 volumes, with 25,346 starts per method and frame limit. The two joint controllers have the same movement freedom. The single-axis rows limit each move to one or two steps on one control.

**Matched moves.** The [analytical search](src/controllers_analytical.py) fits a regularized quadratic to observed sharpness. Its [tuning loop](src/run_all_baselines.py) selects sharpness, verification and jump settings on up to 24 starts per training volume for each fold, budget and boundary. It needs no learned weights. Both joint controllers can request the same kinds of moves. Their different features, control rules and training prevent attributing the difference to attention alone.

**Matched single-axis budget.** The [local PPO and DAgger policies](src/train_oof_baselines.py) use 47 input features. PPO trains with a 50-step horizon. PhysTraj-v2 explicitly uses the remaining budget, while PPO can run out of frames before choosing stop. The 25-frame open PPO run truncated 9,498 times. Matching permitted actions and the cap leaves those differences intact. The upstream all-volume PPO saw every validation volume and appears only in the data files as an in-distribution reference.

**Changing the moves.** Keeping the network fixed and switching from single-axis to joint moves changes the search path, neighbor checks and last-frame options. The difference is 26.2 percentage points at ten frames and 2.1 at 25. The comparison measures the whole movement policy. It cannot isolate a single component.

## 5. Failure modes and boundary sensitivity

At the 25-frame open cap, the [per-volume records](results/per_volume_budget25.json) give **21,567 exact stops**, **3,162 wrong stops**, **617 exits** and **zero truncations** for joint PhysTraj-v2. Counting every start equally gives **85.1%**. Giving each volume equal weight gives **87.7%** because the grids vary in size. Under clamping, the exact count rises to 21,732 and wrong stops rise to 3,614. A small change in average accuracy can hide different failure modes.

The joint controller’s open success rates at 25 frames were 95.1%, 89.7%, 85.5%, 81.8% and 86.4% in fold order. Leaving out Fold 0 gives 85.8% across the remaining 32 volumes. The lowest individual volume scored only 6.6%. This variation limits how much the overall average tells us about the next specimen. Fold composition and development reuse both vary, so the difference between folds cannot measure the effect of tuning.

The [Fold 0 experiment](results/fold0_oob_ablation_summary.json) tests sensitivity to synthetic borders. All rows below allow joint moves and 50 frames on the same eight validation volumes.

| Controller | Training source | Open | Clamped |
|---|---|---:|---:|
| PhysTraj-v2 | In bounds | 95.5% | 96.0% |
| PhysTraj-v2 | Including synthetic margin | 95.7% | 94.4% |
| Image and descriptor hybrid | In bounds | 90.1% | 90.9% |
| Image and descriptor hybrid | Including synthetic margin | 97.5% | 84.8% |

The last model loses 12.7 points under clamping. This is evidence of sensitivity to boundary handling. Removing synthetic frames also changes the reachable trajectories. The [hybrid runner](src/train_vision_hybrid_v2.py) handles repeated boundary visits differently and has a different default stop threshold. We cannot diagnose a learned shortcut from this table or claim the selected model is immune.

## 6. Reproducibility

[Run the checks](README.md#replay-the-film-on-a-cpu) for the raw-image replay and public tables. The [audit script](check_results.py) checks the fold assignments, reconstructs integer outcomes for four methods at 25 frames, checks their equal-volume means and reads other budgets from the saved summaries. The master file’s `exact_success` averages pooled fold rates. It differs from both the pooled rate over all starts and `macro40_success`. The latter drives the tables here.

The repository includes [feature caching](src/build_cache.py), [fold training](src/train_phys_v2.py), [all-volume training](src/train_deploy_all40.py) and [export code](src/export_onnx_and_verify.py). Full training requires the separate V1.0 data and the training dependencies. The original training checkpoints for all folds and individual episode logs are outside this package. The four example replays cannot regenerate the full cross-validation study. Starts within each volume share images, and we do not have independent training repeats to estimate seed variability.

The [Fold 0](deploy/phys40_v2_fold0_onnx/parity_check.json) and [all-volume](deploy/phys40_v2_onnx/parity_check.json) export records each report 80/80 matches in historical simulator checks with joint moves. For single-axis moves, the CPU replay also checks a constructed history in which the best setting is out of reach on the last frame. The export now stops in that case, as the evaluation code does. This check uses only the included frames and adds no trials to the reported scores. They do not provide an additional test of generalization. The all-volume export is for integration experiments. The microscope adapter has no live-instrument validation.

### Credits

Gabe Graves is the sole entrant. GPT-6.3 Astra assisted with analysis, the replay and writing. Claude Fable 5.2 wrote the narration and assembled the film. The narration is synthetic speech. Kevin Zhang and coauthors provided the simulator, split and micrographs. The [README](README.md#code-and-credits) credits the voice, upstream simulator, data authors and licenses. The [development log](decisions.tsv) records which choices used validation feedback.

## Offline replay on December 17, 2026

Both networks reproduced the joint and single-axis paths, including all four stop decisions. The film uses the fold 0 weights. The all-volume model is a separate installation check. Times include model loading and image processing. They exclude training, the full data sweep and instrument settling.

We ran `python replay.py` on a shared Linux workstation with one 64-core AMD engineering-sample processor (family 25, model 1, 128 logical CPUs) and 503 GiB of usable RAM. The process had a six-CPU quota and a 24 GiB memory limit. CUDA was disabled. The measurements include a new Python process on each run and exclude installation. Other jobs were active.

Three runs took 4.00, 6.29, 3.14 s (median 4.00 s). Peak resident memory reported by GNU time was 119 MiB. These timings describe this replay on a shared machine. They are unsuitable for comparing controller speed across projects.

The replay used Python 3.12.12, NumPy 2.5.5, OpenCV 5.1.0.95 and ONNX Runtime 1.32.0. The [installed package list](replay-versions.txt) records the environment used for this check.

See the [training record](TRAINING.md) for the differences between the two PPO baselines, the historical GPU runs and the CPU replay.
