# Focus and astigmatism in ten frames: SEM-FASTGym

Gabe Graves, Trained Matter · Microscopy Hackathon 3.25

[Film](demo_325_sem_fastgym.mp4) · [English captions](demo_325_sem_fastgym.vtt) · [Replay instructions](README.md)

Every micrograph is a recorded Hitachi SU7000 frame from the SEM-FASTGym development example (volume 1), replayed offline; no live instrument is driven. The beam cross-sections at 0:23 and 0:26–0:38 are schematics of a Gaussian beam model. Results from 1:21 are development results over five folds. Claude Fable 5.2 wrote the script and assembled the film. The narration is synthetic speech in a voice cloned from Gabe Graves's own recording.

## Narration

Times mark where each passage starts.

**0:00.4**  Hi, I'm Gabe Graves from Trained Matter. Before a scanning electron microscope gives you a sharp image, someone has to set three controls: focus, and two stigmators that make the beam round. Every trial frame costs time, and puts more electron dose on the specimen.

**0:16.2**  Here's what a wrong setting looks like. This is a recorded micrograph, out of focus and astigmatic. See those streaks? The beam is stretched in one direction, and focus alone can't fix that.

**0:26.4**  The hard part is the sign. In a simple beam model, if you reverse all three errors, the blur looks exactly the same. So one frame can't tell you which way to turn. A known step in focus breaks that symmetry.

**0:38.1**  Challenge three twenty-five turns this into a benchmark. It replays recorded images from a Hitachi microscope: forty regions on ten specimens. Nothing here drives a live instrument. The controller gets ten frames, and has to stop exactly where the expert did.

**0:54.2**  I trained a small transformer for this. It reads edge and frequency measurements from the frames so far, and predicts one joint move for all three controls.

**1:03.5**  Here's one replay. Frame one is the start. Frame two is the focus probe. Two joint moves later, frame four is sitting on the expert's setting.

**1:11.0**  It can't know that yet. So it checks focus on either side, then one stigmator. All three are less sharp, so it goes back and stops. Eight frames in all.

**1:21.4**  The baseline is a quadratic search, which fits a curve to sharpness. From the same starts, with ten frames, my controller stops exactly on the expert setting about seventy-seven percent of the time. The search manages twenty-two.

**1:34.8**  Give them both twenty-five frames, and the gap shrinks to a point and a half. So the learned controller buys speed, not final accuracy.

**1:41.7**  And it fails in a way worth seeing. In one region, volume thirty-five, the image is sharpest one stigmator step away from where the expert stopped. Only forty-eight of seven hundred twenty-nine starts ended exactly right.

**1:54.3**  Two limits. I tuned the stopping rule on one of the five folds, and specimens can repeat across folds. So this says nothing yet about new materials. The first real experiment is a live microscope, on a specimen the controller has never seen.

## How to reproduce the example

The [fold 0 network](deploy/phys40_v2_fold0_onnx/deploy_meta.json) started at the [volume 1 setting](example/paths.json) shown in the film. Each acquisition counted toward the ten-frame budget. The replay also checks a single-axis path from the same start, which the film does not show. The controller saw the image features and relative moves. The evaluator could also see the target coordinates.

The first joint visit to the target was frame four. The next three acquisitions scored lower for sharpness. Frame eight returned to the same setting as frame four. The replay checks the path and stop decisions. It also checks two additional installation examples with the all-volume model. See the [training record](TRAINING.md) for hardware and data selection.

For the comparison across 40 regions, the film rounds the [equal-volume rates](results/cv5_master_summary.json) to whole percentages in speech. The ten-frame results were 76.75% for the joint controller and 21.55% for quadratic search. At 25 frames they were 87.69% and 86.16%. In [volume 35](results/per_volume_budget25.json), the joint controller matched the expert on 48 of 729 starts with the 25-frame cap. We used fold 0 in development. The [report](REPORT.md) explains why these results cannot establish transfer to a new specimen.

Kevin Zhang and coauthors supplied the [SEM-FASTGym V1.0 micrographs](https://doi.org/10.5281/zenodo.25042491) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The film uses aligned crops, enlargement and annotations.
