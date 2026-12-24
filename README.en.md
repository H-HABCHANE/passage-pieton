# Pedestrian crossing under occlusion

[Français](README.md) · [Offline demo](demo.html) · [Benchmark](results/transfer.md) · [Measurements](results/transfer.json)

Will the centre of a pedestrian reach a line within the next second? This project studies how much eight observations at 5 Hz tell us when the last 0.4 or 0.8 seconds are missing.

The project includes a synthetic image benchmark, an experiment on recorded pedestrian coordinates and a local Streamlit app for camera calibration and video annotation. The app is in French.

## A high AUC can hide missed crossings

The frozen position model ranks the 61 selected ETH paths almost perfectly when the virtual line is at 7 m. At a fixed threshold of 0.5 it misses **11 of the 16 crossings** without masking. A constant-velocity rule makes only two classification errors. The experiment exposes how the meaning of the scores changes outside the training distance range.

![Errors at the 7 m virtual line under three masks](results/transfer.png)

| Unmasked position inputs | Cases | Positive | AUROC | False positives | False negatives | Constant-velocity errors |
|---|---:|---:|---:|---:|---:|---:|
| Synthetic coordinates | 384 | 200 | 0.896 | 32 | 32 | 69 |
| ETH at 6 m | 61 | 22 | 1.000 | 0 | 0 | 0 |
| ETH at 7 m | 61 | 16 | 0.999 | 0 | 11 | 2 |

## Quick start

Download and open [demo.html](demo.html) with a browser for the precomputed results. Change the mask and scroll to the ETH section. The following commands run the full app from the repository root on Linux with Python 3.14.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make tests example
node tests/demo.cjs
make app
```

The app binds to the loopback interface. The demo clip, projected boards, aggregate metrics and model weights are local. To regenerate the transfer report, run `make eth` once with internet access. This reads the public annotation table and caches the first three columns of a fixed prefix in `.cache/eth.txt`. Run `make report` for subsequent offline builds. With a manually downloaded original file, save it as `.cache/eth.txt` and use the same command. The source check accepts either whitespace format. No recordings are distributed.

## Trajectory protocol

1. **Source.** Stefano Pellegrini and Andreas Ess recorded the ETH sequence in Zurich in 2009. See the [sequence notes and 2.5 Hz sampling rate](https://github.com/crowdbotp/OpenTraj/blob/master/datasets/ETH/seq_eth/info.txt), [column definitions](https://github.com/crowdbotp/OpenTraj/blob/master/datasets/ETH/README.md) and [annotation table](https://raw.githubusercontent.com/crowdbotp/OpenTraj/master/datasets/ETH/seq_eth/obsmat.txt). The experiment reads the first 2,000 rows, covering 93 person IDs. The SHA-256 digest covers frame, ID and x in row-major little-endian float64 format. It is checked before evaluation.
2. **Sampling.** For each person take the first eligible decision point. Require five consecutive measurements through the decision and three after it, six frame indices apart. Distance before a fixed 6 m line must fall within 5–18 simulator pixels. The scale of 47 pixels per 1.70 m is a modelling convention. There is no per-person height estimate in this experiment. Keep both walking directions. Exactly 61 people qualify. Selection checks future timestamp availability only. It never uses future x values.
3. **Timing.** Linear interpolation brings the observed positions from 2.5 Hz to 5 Hz across −1.4 to 0 s. The decision falls on an annotation. The five future samples cover +0.2 to +1.0 s. The last label sample interpolates between the +0.8 and +1.2 s annotations. Future samples are used only to label the event. A positive means x reaches or exceeds the reference line at least once in those five samples.
4. **Prediction.** Apply the saved scaler and logistic coefficients for `historique` without fitting on ETH. Remove zero, two or four trailing samples. For comparison, use reference centre positions from the 384 held-out synthetic scenes. The constant-velocity baseline fits a least-squares slope on the same visible history and extrapolates across the hidden interval and prediction horizon. The direction baseline predicts a crossing if the last visible x exceeds the first. Predictions are scored at a fixed 0.5 threshold. Brier is mean squared probability error.
5. **Sensitivity analysis.** At 6 m the direction rule alone separates both classes. After seeing this, we moved the line to 7 m while keeping each decision time fixed. This exploratory condition shifts the distance outside training support. It is a paired analysis of the same people. Neither the two lines nor the three masks multiply the sample size. All tracks come from a single site.
6. **Scope.** ETH positions are human annotations from video. This test bypasses pixel detection. The virtual lines have no asserted relationship to an actual curb. The study cannot establish crossing intent, road safety or end-to-end video accuracy.

## Local camera and clip protocol

- **Calibrer la caméra** accepts photos or browser camera captures. Print the [A4 board](docs/mire.svg) in landscape at actual size, measure one square, keep the board flat and capture 8 or more distinct views from different angles. The detector expects 9 × 6 internal corners. OpenCV estimates intrinsics and lens distortion with the third radial coefficient fixed. Reported RMS is an in-sample reprojection error. The 12 generated views test a known virtual camera. They cannot validate physical optics.
- **Analyser un clip** requires one consenting walker, a fixed camera, a stationary background, constant frame rate and an empty reference at frame zero. Choose a start time leaving at least 2.6 seconds of visible motion. A calibration JSON is optional and must match the camera, zoom, focus and resolution. A foreground mask estimates one silhouette per frame. Check each box before labelling. The height of the first four silhouettes sets a common scale for all masks. Mark uncertain labels as such and record rejected scenes separately to audit selection bias.
- **Mes essais** compares accepted clips against the simulation by mask. Use independent files and keep collection sessions separate when tuning. Label the future frames before revealing scores. Export the CSV before closing the session. A file hash detects identical files but cannot detect re-encoded copies. AUROC is undefined until both classes are present. The comparison includes segmentation and scene differences. The video pipeline has been exercised on an encoded synthetic clip. Physical-camera validation remains open.

## Image benchmark

The original experiment trains YOLOv8n on synthetic silhouettes, a dual encoder with four traffic-light and orientation descriptions, four logistic models and a temporal graph with a GRU. After 0.8 s of masking, the history and context model achieves 0.943 AUROC, compared with 0.880 for positions and 0.939 for the GRU. Removing the simulated dependence between context and motion reverses the context benefit. See [the stress test](results/stress.csv), [paired bootstrap results](results/summary.json) and [French training notes](README.md). Run `make full` only when intentionally replacing the saved models and results, then regenerate the transfer report.

This research prototype was developed with AI assistance. The original detector uses [Ultralytics YOLO](THIRD_PARTY/Ultralytics-LICENSE.txt).
