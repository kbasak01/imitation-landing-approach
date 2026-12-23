# Imitation Landing Approach

Camera-based policies that land a simulated quadrotor on a heaving ship deck. The teacher is a proximal policy
optimization (PPO) policy from [rl-land-on-moving-deck](https://github.com/kbasak01/rl-land-on-moving-deck), which reads
the exact relative state of the deck. The students see two rendered 96 x 96 images and a few onboard signals. They are
trained with behaviour cloning (BC), Disturbances for Augmenting Robot Trajectories (DART), dataset aggregation
(DAgger), a Diffusion Policy, and a state estimator in front of the frozen teacher. All results are from simulation
(PyBullet physics and rendering).

![The teacher and three students on the same episode](assets/demo.gif)

*One evaluation episode in sea state 5, chosen by hand: outside view (top) and onboard camera (bottom). `dp` touches
down more than 0.10 m from the pad centre. On the deck, the camera sits below the surface and sees only background.*

## Results

Successful landings (%) on the main evaluation list, 200 episodes for each of sea states 3 to 6 (SS3 to SS6). Students:
interquartile mean over 5 training seeds with a 95% stratified-bootstrap interval. Teacher and
proportional-integral-derivative (PID) controllers: one policy, 95% Wilson interval. No policy was trained, tuned or
selected on SS6 or on the 90 deg heading.

| Policy | SS3 | SS4 | SS5 | SS6 |
| --- | --- | --- | --- | --- |
| `bc_state`: BC on the teacher's 25-d state | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 99.7 [99.5, 100.0] | 98.5 [97.8, 98.8] |
| `bc`: BC, 1000 demonstrations | 99.5 [99.0, 100.0] | 98.0 [97.0, 99.3] | 95.7 [94.7, 96.8] | 89.2 [86.7, 90.8] |
| `bc_matched`: BC, 2000 demonstrations | 98.8 [98.2, 99.7] | 98.8 [97.7, 99.8] | 96.3 [95.0, 96.5] | 89.0 [87.5, 91.8] |
| `bc_dart`: BC with DART, 1000 | 100.0 [99.7, 100.0] | 100.0 [99.7, 100.0] | 99.3 [99.0, 99.5] | 97.2 [96.2, 97.5] |
| `bc_dagger`: BC with DAgger, 2000 | 100.0 [100.0, 100.0] | 100.0 [99.7, 100.0] | 98.7 [97.7, 99.5] | 95.2 [93.8, 96.8] |
| `dp`: Diffusion Policy, 1000 | 40.8 [36.3, 46.8] | 40.0 [37.2, 46.0] | 36.3 [32.3, 39.8] | 33.2 [30.8, 37.5] |
| `modular`: state estimator + teacher | 98.7 [97.7, 99.7] | 95.8 [93.8, 97.0] | 88.5 [84.5, 90.8] | 80.5 [79.3, 83.0] |
| Teacher: PPO on the 25-d state | 100.0 [98.1, 100.0] | 100.0 [98.1, 100.0] | 100.0 [98.1, 100.0] | 98.5 [95.7, 99.5] |
| PID with ship-motion feedforward | 100.0 [98.1, 100.0] | 100.0 [98.1, 100.0] | 99.0 [96.4, 99.7] | 90.5 [85.6, 93.8] |
| PID, track and descend | 100.0 [98.1, 100.0] | 96.0 [92.3, 98.0] | 85.0 [79.4, 89.3] | 80.0 [73.9, 85.0] |
| PID, gated on future deck motion | 100.0 [98.1, 100.0] | 98.5 [95.7, 99.5] | 89.0 [83.9, 92.6] | 64.5 [57.7, 70.8] |

![Success against sea state](results/figures/success_id.png)

*The table as a plot. The two panels have different vertical ranges.*

Paired differences in mean success, in points, with 95% bootstrap intervals (10,000 resamples, unadjusted):

- **Data collection.** The main comparison is DAgger against BC at SS5, with 2000 labelled episodes each: +2.6
  [+0.6, +4.8]. This is below the 5 points set before the evaluation as the smallest difference of interest;
  `bc_matched` already lands about 96% there. The other comparisons are secondary: DAgger gains +5.9 [+2.3, +9.7] at
  SS6. DART gains +3.6 [+1.7, +5.8] at SS5 and +8.1 [+4.6, +11.9] at SS6 over BC, with 1000 episodes each.
- **Imitation or perception.** At SS6, BC on the teacher's state loses 0.1 [-1.1, +1.4] points to the teacher. Replacing
  that state by images and onboard signals costs a further 9.5 [+6.1, +13.3]. This step also removes the episode clock
  and changes training from fp32 to bf16.
- **Diffusion Policy.** With 8 executed actions per inference (`T_a` = 8), `dp` lands off the pad in 462 of 1000
  episodes at SS5. Executing one action raises success at SS6 by +47.4 [+41.0, +53.8] with the same checkpoints, still
  below `bc`. LeRobot 0.6.1's Diffusion Policy lands 29.5% [29.0, 30.0] at SS5 (3 seeds). It was trained on the same
  demonstrations with LeRobot's default optimizer and normalization and without weight averaging; its training code is
  not included here.
- **Modular.** Estimating the state from images and passing it to the teacher, together with the true episode clock,
  costs 17.6 [13.3, 22.0] points against the teacher at SS6.
- **Other conditions.** With all episodes on the 90 deg heading at SS6, the teacher lands 91.0%, `bc_dart` 87.5%,
  `bc_dagger` 83.2% and `bc` 80.5%. Across five camera and lighting changes at SS5, `bc_dagger` lands 96.3% to 98.7% and
  `modular` 77.0% to 87.5%.
- **Multimodal demonstrations.** On demonstrations from two teachers, the diffusion head does not match the touchdown
  times better than the regression head: +0.088 s [-0.100, +0.263], 3 seeds.

![Diffusion Policy success against executed actions](results/figures/dp_action_steps.png)

*`dp` with the same checkpoints, chosen at `T_a` = 8. With temporal ensembling the policy replans every step and `T_a`
is the averaging window. Interquartile mean over 5 seeds, 95% interval.*

One possible cause of the low `dp` score is the `last_action` input: a policy that copies it repeats an old action
through the whole chunk. Without that input, `dp` lands 67.8% [64.5, 71.0] at SS5 with `T_a` = 8. Trained on PID
demonstrations, it lands 89.2% [88.5, 90.5] (3 seeds each).

### Export and latency

Batch-1 latency of the seed-0 policies, images to action (Intel i9-10980XE with one thread, RTX A4000, WSL2). A flip is
an evaluation outcome that differs from torch on the CPU, over the 150 checkpoint-selection episodes. The limit is 3.

| Runtime (fp32) | `bc_dagger` p50 / p99 (ms) | flips | `dp` p50 / p99 (ms) | flips |
| --- | --- | --- | --- | --- |
| torch, CPU | 28.6 / 33.4 | reference | 166.3 / 181.3 | reference |
| ONNX Runtime, CPU | 15.8 / 17.8 | 2 | 111.6 / 122.9 | 33 |
| ONNX Runtime, CUDA | 3.0 / 6.0 | 2 | 48.3 / 52.6 | 44 |
| torch, CUDA | 3.7 / 4.3 | 0 | 80.7 / 89.4 | 32 |
| ONNX Runtime, TensorRT | 1.2 / 1.8 | 2 | 19.8 / 25.7 | 46 |

`dp` fails the flip limit on every runtime, including torch on the GPU, although the predicted noise differs by at most
3e-5: its outcomes are sensitive to rounding. Its success count stays between 58 and 67 of 150. The fp16 graphs fail the
open-loop check (a difference of at most 1e-4 on 1000 windows visited by the teacher) and were not timed.

The control period is 33.3 ms, so any latency costs at least one step. With the delay of its fastest passing runtime (1
step; TensorRT was not used for this choice), `bc_dagger` loses 21.9 [16.9, 27.1] points at SS5. `dp` has no passing
runtime. With the delay of torch on the CPU (6 steps), it loses 15.9 [10.5, 21.5]; its 2-step delay under ONNX Runtime
with CUDA was not flown. Delayed flights start with zero commands until the first action arrives. No policy was trained
with a delay, and the teacher was not flown with one.

`results/tables/success.csv` has every cell: four more episode lists (a static deck, the 90 deg heading, an unseen
vessel, and a second SS6 list with more wave seeds), camera changes, ablations and sweeps, with counts of each failure
type.

## Method

- **Task.** A Crazyflie descends onto a 1/25-scale frigate deck that heaves, rolls and pitches in JONSWAP seas. A
  landing succeeds with a closing speed of at most 0.5 m/s, a lateral offset of at most 0.10 m, a relative tilt of at
  most 15 deg and 0.5 s of contact. Lengths, times and speeds are at model scale; full scale is 25 times longer and 5
  times slower.
- **Student input.** The image students get two frames from a body-fixed downward camera, plus attitude, body rates,
  velocity, last action and contact (13 values). They do not receive the relative position or velocity, the deck normal,
  the relative tilt or the height. The ground has no texture that could serve as a reference.
- **Exceptions.** `bc_state` reads the teacher's full 25-d state instead of images. The episode clock reaches a student
  network only in `bc_state` and in the ablation `bc_plus_clock`. `modular` estimates the state without the clock, but
  its frozen teacher receives the true clock.
- **Networks.** A ResNet-18 with GroupNorm and a spatial softmax, trained from scratch. `bc*` use an MLP head. `dp` uses
  a 1D U-Net with 100 DDPM training steps, 10 DDIM sampling steps, a horizon of 16 and 8 executed actions.
- **DART** adds Gaussian noise (sigma = 0.10) to the teacher's executed action and keeps the clean label. **DAgger**
  runs 5 iterations of 200 episodes; the teacher acts with probability 0.5, 0.25, 0.125, 0, 0.
- **Checkpoint selection.** 150 separate episodes in SS3-SS5. The checkpoint with the most landings wins.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/ila/rld_adapter.py` | Interface to the simulator, episode lists, teachers and statistics |
| `src/ila/render/`, `src/ila/obs/` | Onboard camera; split of the observation into student and privileged parts |
| `src/ila/data/` | Demonstrations, DART, DAgger, HDF5 store |
| `src/ila/policies/`, `src/ila/train/` | Networks and closed-loop policies; training and checkpoint selection |
| `src/ila/eval/` | Closed-loop runner, evaluation matrix, statistics, tables |
| `src/ila/deploy/` | ONNX export, parity, latency, delayed policies |
| `configs/`, `scripts/` | Settings; command-line entry points |
| `splits/` | Episode lists for demonstrations and checkpoint selection |
| `results/` | Tables, figures, latency, and the outcome of every evaluated episode |
| `external/rl-land-on-moving-deck` | Simulator and teacher (submodule) |

## Installation

Python 3.12 on Linux. PyBullet builds from source, which needs `build-essential` and `python3.12-dev`.

```bash
git clone --recurse-submodules https://github.com/kbasak01/imitation-landing-approach.git
cd imitation-landing-approach
make venv
source .venv/bin/activate
```

Download the teacher (from the simulator's release) and the 35 student checkpoints of the table (1.7 GB). Other
locations can be set in `configs/paths.yaml`.

```bash
gh release download v1.0 --repo kbasak01/rl-land-on-moving-deck --pattern policies.tar.gz
tar xzf policies.tar.gz -C external/rl-land-on-moving-deck
gh release download v1.0 --repo kbasak01/imitation-landing-approach --pattern '*.pt' --dir weights
```

## Usage

```bash
# Tables and figures from the shipped episode outcomes (a few minutes)
make tables
# Demo: fly one episode with several policies and write a GIF
python scripts/make_gif.py --ss SS5 --index 0 --out demo.gif
# Quick evaluation: 20 episodes of one policy
python scripts/evaluate.py --arms bc_dagger --seeds 0 --lists id --limit 20 --workers 4 --out /tmp/ila
```

Full evaluation with the released weights (CPU, about a day with 24 workers, resumable). The rows do not depend on the
number of workers.

```bash
python scripts/evaluate.py --tags core dp_Ta dp_K appearance_shift latency --workers 24
```

Training from scratch. For the policies in the table, a run on images takes 0.8 to 2.2 GPU hours on an RTX A4000
(`results/tables/training_time.csv`).

```bash
python scripts/collect.py ppo_2000 dart_0.10                        # demonstrations, about 0.4 GB
for s in 0 1 2 3 4; do
  for arm in bc bc_state bc_dart dp modular bc_matched bc_dagger; do   # bc first: the last two start from it
    python scripts/train.py configs/train/$arm.yaml --seed $s
  done
done
python scripts/select_checkpoints.py bc bc_state bc_dart dp modular bc_matched bc_dagger    # writes weights/
```

The DART noise level was chosen with `--sigma 0.05` and `--sigma 0.20` runs of seed 0. For the ablations, collect
`pid_1000` and `mix_1000`, and train `configs/train/ablations/*.yaml` with seeds 0-2. When every job of
`evaluate.py --tags core ablation dp_Ta dp_K appearance_shift latency` is done,
`python scripts/score.py --rows artifacts/eval` rebuilds the tables from it.

`python scripts/bench.py` runs export, parity and latency, and overwrites `results/latency/`. It needs a GPU;
`--providers ort_cpu_fp32` runs the CPU part.

## Limitations

- Simulation only. The camera has no noise, blur, exposure change or lens model.
- All students in the main table share one teacher, PPO seed 0. The intervals cover student seeds and episodes, not
  teachers. Only the ablations use other demonstrators: `bc_pid` and `dp_pid` a PID controller, `bc_mix` and `dp_mix`
  PPO and a gated controller.
- The teacher lands every episode at SS3-SS5 in the table, so those cells can only show a loss.
- SS6 outcomes are sensitive to rounding. In rl-land-on-moving-deck, 53 of 800 SS6 episodes flown by four state-based
  policies change outcome under at least one of 20 rounding-level input changes. This was not measured for the students
  here. Differences of a few points are fragile.
- Seed 0 of `bc_dart` is also the run that chose the noise level; `bc` had no such search. Without that seed, the gain
  over `bc` is +3.5 [+1.6, +5.7] at SS5 and +8.0 [+4.3, +11.9] at SS6.
- The simulator counts a landing as a success even when the contact penetrates the deck by more than 5 mm. This affects
  14 of 952 `bc_dagger` successes at SS6 and 27 of 338 for `dp`.

## References

- S. Ross, G. Gordon, D. Bagnell. A reduction of imitation learning and structured prediction to no-regret online
  learning (DAgger). AISTATS 2011.
- M. Laskey et al. DART: noise injection for robust imitation learning. CoRL 2017.
- C. Chi et al. Diffusion Policy: visuomotor policy learning via action diffusion. RSS 2023.
- D. Chen et al. Learning by cheating. CoRL 2019.
- A. Angelis et al. Vision-based agile landing on turbulent waters. arXiv:2605.23717. Closest related work.

## License

Code and weights are under the [MIT License](LICENSE). The U-Net is adapted from
[diffusion_policy](https://github.com/real-stanford/diffusion_policy) (MIT); see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Author

Kumardip Basak
