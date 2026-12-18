# Joint focus and astigmatism correction in ten SEM frames

Gabe Graves · Microscopy Hackathon 3.25

[Film](demo_325_sem_fastgym.mp4) · [English captions](demo_325_sem_fastgym.vtt) · [Replay instructions](README.md)

The controller operates on recorded microscope images. The film follows one field at the same magnification across changes in focus and both stigmators. GPT-6.3 Astra wrote the script and assembled the images. Chatterbox generated the English voice locally.

## Narration

**00:00.400–00:08.233**  See that curved edge on frame four? Here's where we started. Every scan takes time and adds exposure.

**00:08.233–00:17.100**  The beam can damage sensitive samples and leave carbon deposits. See those streaks? Focus alone can't fix a stretched beam.

**00:17.100–00:26.200**  We're replaying recorded microscope images. We get ten frames, including this one. The controller has to stop where the expert did.

**00:26.200–00:34.967**  In the beam model, reversing all three errors leaves the blur unchanged. Watch the streaks change after one focus step.

**00:34.967–00:49.667**  On real, textured specimens, a simple fit in one frequency band failed. We trained a small transformer to use the probe and detail at several scales and frequencies to adjust all three controls together.

**00:49.667–00:57.167**  We're at the target, but the controller doesn't know it. It checks the focus on either side and then checks one stigmator.

**00:57.167–01:05.267**  All three showed less detail in the weakest direction. That's four frames to get here and four to check and return.

**01:05.267–01:12.533**  With the same network moving one control at a time, we get there on frame seven and stop on ten.

**01:12.533–01:21.767**  Quadratic search fits a curve to sharpness and moves all three controls too. We gave each of forty regions equal weight.

**01:21.767–01:33.000**  Within ten frames, the network averaged about seventy-seven percent exact stops against twenty-two for search. At twenty-five frames, they're just a point and a half apart.

**01:33.000–01:44.600**  In volume thirty-five, sharpness peaked one step off target. With a limit of twenty-five frames, only forty-eight of seven hundred and twenty-nine starts ended exactly right.

**01:44.600–01:54.367**  Fold zero helped us decide when to stop. Specimens may repeat across folds. We still need a microscope test on new materials.

## How to reproduce the example

The [fold 0 network](deploy/phys40_v2_fold0_onnx/deploy_meta.json) started at the same [volume 1 setting](example/paths.json) for both illustrated paths. Each acquisition counted toward the ten-frame budget. The two paths differ in the available moves and return rule. The controller saw the image features and relative moves. The evaluator could also see the target coordinates.

The first joint visit to the target was frame four. The next three acquisitions scored lower for sharpness. Frame eight returned to the same setting as frame four. The replay checks the path and stop decisions. It also checks two additional installation examples with the all-volume model. See the [training record](TRAINING.md) for hardware and data selection.

For the comparison across 40 regions, the film rounds the [equal-volume rates](results/cv5_master_summary.json) to whole percentages in speech. The ten-frame results were 76.75% for the joint controller and 21.55% for quadratic search. At 25 frames they were 87.69% and 86.16%. In [volume 35](results/per_volume_budget25.json), the joint controller matched the expert on 48 of 729 starts with the 25-frame cap. We used fold 0 in development. The [report](REPORT.md) explains why these results cannot establish transfer to a new specimen.

Kevin Zhang and coauthors supplied the [SEM-FASTGym V1.0 micrographs](https://doi.org/10.5281/zenodo.25042491) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The film uses aligned crops, enlargement and annotations.
