# Computing the five-fold results

The experiment used 40 image volumes from [SEM-FASTGym V1.0](https://doi.org/10.5281/zenodo.25042491). We used the [published split](https://github.com/zzy-kevin/SEM-FASTGym/blob/95d5048c8623050ba747a8a16940952c23c87350/configs/folds_cv5.json). Each fit had 32 training volumes. We measured performance on the remaining eight. Fold 0 informed the design of the stopping rule. The split does not establish that the specimens were independent.

## PhysTraj training

The December 15 training runs used two NVIDIA RTX PRO 6000 Blackwell Workstation Edition GPUs. Each process used one card. The first process trained fold 0, then reused that checkpoint and trained folds 1 and 2. A second process trained folds 3 and 4. The elapsed times saved by the trainer include example generation and fitting. They exclude feature caching and evaluation. Adding the five durations would count concurrent work twice.

| Fold | Torch seed | Training volumes | Evaluation volumes | Elapsed seconds |
|---|---|---|---|---|
| 0 | 0 | 32 | 8 | 317.2 |
| 1 | 1 | 32 | 8 | 334.1 |
| 2 | 2 | 32 | 8 | 335.8 |
| 3 | 3 | 32 | 8 | 348.9 |
| 4 | 4 | 32 | 8 | 342.5 |

[Machine-readable record](fits.json) gives the volume lists, fold numbers, measured times, model dimensions and hashes of the training checkpoints. The saved tensors contain 648,725 single-precision parameters. The trainer uses 91 values per step, a 32-value context, four layers of width 128, four attention heads and 0.08 dropout.

The [training script](src/train_phys_v2.py) initializes the network with the fold number as the seed. It requests 24,000 trajectories from in-bounds frames. The generator can mix two training volumes with probability 0.5. After the first fit, the current policy visits new states. Each of three rounds requests another 6,000 trajectories, adds labeled examples to the training pool and refits the model. The counts describe requested trajectories. A trajectory can provide several prefixes.

We used AdamW with batches of 512 and weight decay 0.0002. The first fit ran for 14 epochs at an initial learning rate of 0.0012. The three subsequent fits each ran for eight epochs, starting at 0.0005, 0.0005 and 0.00025. A cosine schedule reduced the learning rate within each fit. These settings come from the recorded command and the training source. The checkpoint alone does not encode the optimizer history.

## Local PPO comparison

We trained one policy per fold with [our implementation](src/train_oof_baselines.py). Five CPU processes ran concurrently with one PyTorch thread each. Each policy used the fold number as its seed, 47 inputs, hidden layers of 64, 64 and 32 units and 13 actions. Each trial could last 50 steps. We requested 1,500,000 steps. The training library completed the last 1,024-step rollout, recording 1,500,160 steps in **each** saved model. Each rollout used ten epochs of minibatches of 256. The learning rate was 0.0003, the discount 0.99, the advantage decay 0.95 and the entropy coefficient 0.01. The saved metadata does not give reliable individual training durations or a CPU product name.

The [organizers’ cross-validation configuration](https://github.com/zzy-kevin/SEM-FASTGym/blob/95d5048c8623050ba747a8a16940952c23c87350/configs/cv5_plain47_64_64_32.json) requests 3.5 million steps and a distinct synthetic-data mixture. Our local PPO measures a smaller training budget. The separately supplied PPO saw all volumes. Neither comparison isolates network architecture. At inference we matched starting positions, frame limits and movement permissions where specified in the [technical report](REPORT.md).

## Software and reproduction

The training environment used Linux x86-64, Python 3.12.12, PyTorch 2.15.0+cu132, NumPy 2.5.5, Gymnasium 1.4.0 and Stable-Baselines3 2.9.2. The model archives preserve these versions. For a new training run, use a separate copy of this project. Start with the [upstream checkout](https://github.com/zzy-kevin/SEM-FASTGym/tree/95d5048c8623050ba747a8a16940952c23c87350) and its full V1.0 dataset in the layout documented there. Set SEM_FASTGYM_REPO to the checkout root. From the project directory run the following commands with a visible CUDA device. The cache builder uses 40 processes. These commands write new results.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python '.[train]'
.venv/bin/python src/build_cache.py
.venv/bin/python src/train_phys_v2.py --folds 0 1 2 3 4
.venv/bin/python src/train_oof_baselines.py --skip-dagger --ppo-steps 1500000
```

The serial fold command above is convenient for one GPU. The published summaries use the original fits. The included [CPU replay](README.md#replay-the-film-on-a-cpu) needs only 13 micrographs, OpenCV and ONNX Runtime with NumPy. It checks four paths from volume 1. The fold 0 controller excluded that volume during fitting. The all-volume model included it and only checks installation here. Neither replay can reproduce the full five-fold experiment from the 13 images.
