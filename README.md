# Joint focus and stigmation correction under a ten-frame limit in SEM-FASTGym

**Gabe Graves (Trained Matter)** · Microscopy Hackathon 3 · Challenge 3.25 · SEM-FASTGym

[![Watch the film](demo_325_sem_fastgym_poster.jpg)](demo_325_sem_fastgym.mp4)

[Watch the film](demo_325_sem_fastgym.mp4) · [English captions](demo_325_sem_fastgym.vtt) · [Read the two-page summary](SUMMARY.pdf) · [Technical report](REPORT.md)

PhysTraj-v2 adjusts focus and stigmation in an offline scanning electron microscope simulator. The controller estimates corrections from changes between images and tests nearby settings before stopping.

![Recorded images from the same start, with joint moves above and single-axis moves below](plots/replay.png)

**Figure 1.** The two runs use the same model and the same ten-frame allowance. The top run can adjust focus and both stigmators between pictures. It stops at the target on frame eight. The bottom run can move one control at a time. It takes all ten.

## Replay the film on a CPU

Run these commands from the repository root with [uv](https://docs.astral.sh/uv/) and Python 3.12. The replay uses 13 original micrographs included here. After installation it runs offline.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python .
.venv/bin/python deploy/afas_phys_v2.py --self-check
.venv/bin/python deploy/afas_phys_v2.py --bundle deploy/phys40_v2_fold0_onnx --self-check
.venv/bin/python replay.py
.venv/bin/python check_results.py
```

The two self-checks use synthetic patterns. The [replay](replay.py) recomputes each move from the image at the requested setting and compares the completed path with the [simulator record](example/paths.json). It prints `4/4 paths matched` when all four paths end at the exact target and match frame by frame.

| ONNX weights | Multi-axis | Single-axis | What the replay checks |
|---|---:|---:|---|
| Fold 0 | 8 frames | 10 frames | The film shows the multi-axis path. The training split excludes this volume. |
| All 40 volumes | 7 frames | 10 frames | Installation only. The model trained on this volume. |

To also compare each pixel and stop against the original simulator, use a local [SEM-FASTGym checkout](https://github.com/zzy-kevin/SEM-FASTGym/tree/95d5048c8623050ba747a8a16940952c23c87350) with the [V1.0 dataset](https://doi.org/10.5281/zenodo.25042491). Set `SEM_FASTGYM_REPO` to its root. Only `vol_01` and its manifest entry are needed for this replay.

```bash
uv pip install --python .venv/bin/python '.[simulator]'
PYTHONPATH="$SEM_FASTGYM_REPO" .venv/bin/python replay.py --data "$SEM_FASTGYM_REPO/data/sem_fastgym_v1"
```

## What changes when frames are scarce?

The [five-fold records](results/cv5_master_summary.json) cover every recorded start in 40 volumes. Each cell gives the percentage of starts ending exactly at the expert setting, averaging success rates equally across volumes. The simulator allows two synthetic steps outside the image grid. The initial image costs one frame.

| Controller | Allowed moves | 10 frames | 25 frames |
|---|---|---:|---:|
| PhysTraj-v2 | Multi-axis | 76.8% | 87.7% |
| Quadratic search | Multi-axis | 21.5% | 86.2% |
| PhysTraj-v2 | Single-axis | 50.6% | 85.6% |
| Locally trained PPO | Single-axis | 1.4% | 54.2% |

Allowing joint moves helps most at ten frames. With 25 frames, the quadratic search comes within 1.5 percentage points of the learned controller. Pooling individual starts instead gives 21,567 exact stops in 25,346 attempts for PhysTraj-v2 with joint moves. [Check the counts and weighting](check_results.py).

We used Fold 0 to refine the controller. The split holds out volumes, and specimens may recur across folds. These are offline measurements. We have no live microscope timing or safety validation.

## Training and compute

Each PhysTraj fit used a single NVIDIA RTX PRO 6000 Blackwell GPU for 317 to 349 seconds. Each local PPO fit used a CPU and 1,500,160 simulator steps. The [training methods](TRAINING.md) give the fold assignments, software, hardware, schedules and baseline differences. The [per-fold records](fits.json) identify the checkpoints.

## Recreate the figures

The [figure script](make_figures.py) uses the recorded paths, original images and five-fold table. On Linux with the Lato font family installed, run these optional commands in the same environment.

```bash
uv pip install --python .venv/bin/python pillow==13.0.0
.venv/bin/python make_figures.py
```

## Code and credits

- [Technical report](REPORT.md) covers the optics, controller, baseline tuning, failures, training code and limits. The [paper](SUMMARY.tex) uses the figures generated above. Run `pdflatex -halt-on-error SUMMARY.tex` twice to rebuild it. The [editable paper](SUMMARY.docx) and [film transcript](TRANSCRIPT.md) are also included.
- [Runtime](deploy/afas_phys_v2.py) uses NumPy, OpenCV and ONNX Runtime. The controller combines a small trajectory transformer with explicit movement and stopping rules. No language model runs during correction.
- Gabe Graves is the sole entrant. AI assistance included development and analysis. GPT-6.3 Astra wrote the report from the saved results and built the replay. Claude Fable 5.2 wrote the narration and assembled the film. Inkling v4.2 and Smaug assisted with editing the paper. The narration is synthetic speech in a voice cloned from Gabe Graves's own recording. Whisper checked the speech.
- Kevin Zhang and coauthors supplied [SEM-FASTGym](https://github.com/zzy-kevin/SEM-FASTGym), the official volume split and the [Hitachi SU7000 micrographs](https://doi.org/10.5281/zenodo.25042491). The original PNGs in [example](example/) and their enlarged or cropped views in the figures and film are credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The code uses the [MIT license](LICENSE). See the [upstream notice](UPSTREAM_LICENSE).

## Reward card, pitfalls and next physical experiment

- [Reward card](REWARD_CARD.md) documents the 91-feature physical state representation, matched joint vs single-axis action rules, 10- and 25-frame budgets, independent 5-fold verification, and transfer boundary.
- [Pitfalls and pre-checks](PITFALLS.md) lists the observed optical and evaluation pitfalls (single-frame Gaussian sign degeneracy, multi-modal sharpness peaks in 23/40 volumes, out-of-bounds exits, budget-regime dependence against quadratic search, PPO sample inefficiency, and Fold-0 stopping selection) with executable guards.
- **Next physical experiment:** Evaluate the frozen ONNX controller (`34.0 ms`/step on CPU for Fold 0, zero LLM calls) on two independently labeled unseen specimen classes on a physical SEM, measuring real lens settling time, magnetic hysteresis, and hard boundary clamps under a 10-frame dose budget.
