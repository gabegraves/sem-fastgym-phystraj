# Focus and astigmatism in SEM-FASTGym

Gabe Graves · Microscopy Hackathon 3.25

[Film](demo_325_sem_fastgym.mp4) · [English captions](demo_325_sem_fastgym.vtt) · [Replay instructions](README.md)

The controller operates on recorded microscope images. The film follows one field at the same magnification across changes in focus and both stigmators. GPT-6.3 Astra wrote the script and assembled the images. Chatterbox generated the English voice locally.

## Narration

**00:00**  See that little round edge, just left of center? Here's what it looked like four frames into the run. And here's where we started.

**00:10**  Those streaks make it hard to tell which way to turn the focus knob. And if the beam is stretched, focus alone won't fix it.

**00:19**  So let's go back and watch how the controller figured it out. We're replaying recorded microscope images, and we've got ten, including this one.

**00:29**  First, we move the focus by one step. See how the streaks soften? We know which way we moved, so now we can measure how the blur changed in different directions.

**00:41**  A small transformer uses those changes to suggest a correction. We can adjust focus and both stigmators together. Watch that edge come back.

**00:52**  Now I'd be tempted to stop here. The controller tries three more settings. A little less focus, a little more, and one change in stigmation.

**01:03**  All three scored lower for sharpness. So on frame eight, we go right back to the setting we had on frame four.

**01:11**  Give the same network one control at a time, and it takes all ten frames to finish at that very same spot.

**01:20**  For a fairer comparison, let's give a quadratic search the same freedom to move. Across forty regions, how often did each method stop exactly where the expert did?

**01:32**  With ten frames, the learned controller averaged about seventy seven percent, and the search managed twenty two. Give them twenty five frames, and they're barely a point and a half apart.

**01:46**  That's where the image budget matters. And since the same specimen can turn up in different regions, we still need to try this on a new material.

## How to reproduce the example

The [fold 0 network](deploy/phys40_v2_fold0_onnx/deploy_meta.json) started at the same [volume 1 setting](example/paths.json) for both illustrated paths. Each acquisition counted toward the ten-frame budget. The two paths differ in the available moves and return rule. The controller saw the image features and relative moves. The evaluator could also see the target coordinates.

The first joint visit to the target was frame four. The next three acquisitions scored lower for sharpness. Frame eight returned to the same setting as frame four. The replay checks the path and stop decisions. It also checks two additional installation examples with the all-volume model. See the [training record](TRAINING.md) for hardware and data selection.

For the comparison across 40 regions, the film rounds the [equal-volume rates](results/cv5_master_summary.json) to whole percentages in speech. The ten-frame results were 76.8% for the joint controller and 21.5% for quadratic search. At 25 frames they were 87.7% and 86.2%. We used fold 0 in development. The [report](REPORT.md) explains why these results cannot establish transfer to a new specimen.

Kevin Zhang and coauthors supplied the [SEM-FASTGym V1.0 micrographs](https://doi.org/10.5281/zenodo.25042491) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The film uses aligned crops, enlargement and annotations.
