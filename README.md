<div align="center">

# V2X AI Beam Prediction Twin

### Predicting the best 28 GHz beam and upcoming truck blockages for connected cars on I-5 through downtown San Diego, in a ray-traced digital twin

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Sionna RT](https://img.shields.io/badge/NVIDIA%20Sionna%20RT-2.2.1-76B900?logo=nvidia&logoColor=white)](https://nvlabs.github.io/sionna/)
[![SUMO](https://img.shields.io/badge/Eclipse%20SUMO-traffic-1F6FEB)](https://eclipse.dev/sumo/)
[![Blender](https://img.shields.io/badge/Blender-Cycles-F5792A?logo=blender&logoColor=white)](https://www.blender.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Simulation only](https://img.shields.io/badge/data-simulation%20only-lightgrey)](#scope-and-limitations)

<img src="docs/preview.gif" width="720" alt="Animated preview: cars on I-5 San Diego with roadside-unit beams, AI prediction vs reactive beam tracking">

<sub>Preview of the 60 s explainer video. <a href="docs/p4_v2x_beam_prediction.mp4">Watch the full video (MP4)</a>.</sub>

</div>

---

## Overview

At millimetre-wave frequencies, a roadside unit (RSU) has to point a narrow beam at each car. At 29 m/s the best
beam changes every few hundred milliseconds, and a truck passing between the RSU and a car can cut the signal by
10 dB or more. Reacting to the last beam report means the beam is often already wrong.

This project builds a **ray-traced digital twin of a 1.6 km stretch of I-5 through downtown San Diego** (Little
Italy to Barrio Logan). It uses OpenStreetMap buildings, overpass decks, SUMO traffic with cars, vans and trucks,
and RSUs every 300 m with 8×8 arrays at 28 GHz. A small neural network is trained to predict, **100–500 ms ahead**:

- the **best beam** for each connected car, from a 64-beam codebook;
- whether a **blockage** (a drop of 10 dB or more within 300 ms) is about to happen.

| Method | Idea |
|---|---|
| **Last reported beam** | Keep the beam from the most recent report (reactive, today's default) |
| **Geometric** | Point at the car's dead-reckoned position |
| **AI** | 0.07 M-parameter candidate-beam scoring network over beam-report history and motion (index-free features, so it works on RSUs it never saw) |

> **Simulation only.** Channels are ray-traced from open building data with SUMO traffic. No drive test,
> hardware or real vehicle data was used, and no transport agency, carmaker or operator was involved.
> Overpass and sound-wall geometry is approximate.

## Key results

The test uses **held-out RSUs**: the model trains on the northern 60 % of the corridor and is tested on the
southern 40 %, where it has never seen the RSUs, buildings or beam indices. All results are the mean of 3 seeds.

<table>
<tr>
<td align="center"><b>71.8 %</b><br><sub>best beam chosen 300 ms ahead<br>vs 42.8 % last beam, 67.4 % geometric</sub></td>
<td align="center"><b>1.0 dB</b><br><sub>mean loss vs the best beam<br>vs 3.0 dB reacting to the last report</sub></td>
<td align="center"><b>93.5 %</b><br><sub>best beam in the AI's top 3<br>(0.2 dB loss, 3 beams measured)</sub></td>
<td align="center"><b>0.89</b><br><sub>blockage-prediction AUC<br>(86 % of blockages caught)</sub></td>
</tr>
</table>

<p align="center"><img src="09_figures/beam_prediction.png" width="900" alt="Accuracy and beam loss vs prediction horizon, and accuracy by traffic scenario"></p>

**300 ms ahead, by traffic scenario** (best beam chosen / mean loss vs the best beam):

| Scenario | Last reported beam | Geometric | **AI top-1** | AI top-3 |
|---|---:|---:|---:|---:|
| Free flow, 10 % trucks | 42.8 % / 2.98 dB | 67.4 % / 1.84 dB | **71.8 % / 1.05 dB** | 93.5 % / 0.21 dB |
| 25 % trucks | 43.9 % / 2.96 dB | 65.5 % / 2.14 dB | **71.1 % / 1.09 dB** | 92.9 % / 0.22 dB |
| Congested (30 % speed) | 69.7 % / 1.05 dB | 68.6 % / 2.96 dB | **80.2 % / 0.66 dB** | 96.3 % / 0.12 dB |

**Generalisation:** a model trained only on free-flow traffic and tested on 25 % trucks still picks the best beam
70.4 % of the time 300 ms ahead (92.4 % in its top 3).

**Blockage prediction:** AUC 0.89 (free flow), 0.90 (25 % trucks), 0.89 (congested). Precision is about 0.43:
the model is tuned to catch most blockages and accepts some false alarms.

**Inference latency** (PyTorch, model only, RTX 4070 Laptop GPU): 2–3.5 ms per batch of 1–512 cars. This is
not end-to-end network latency.

**Where the AI does not win:**

- At 500 ms, AI top-1 (68.0 %) is only marginally ahead of the geometric baseline (67.4 %).
- In the few non-line-of-sight samples, the AI's top-1 accuracy drops sharply (about 54 % at 100 ms).

## How it works

```mermaid
flowchart LR
  A[OpenStreetMap buildings<br/>+ overpass decks] --> B[Sionna RT scene<br/>I-5 San Diego]
  C[SUMO traffic<br/>cars, vans, trucks] --> D[Vehicles as<br/>moving metal boxes]
  B --> E[Time-series channels<br/>28 GHz, 100 ms steps]
  D --> E
  E --> F[Beam reports<br/>top-4 per step]
  F --> G[AI: candidate-beam scoring<br/>+ blockage head]
  G --> H[Evaluation on<br/>held-out RSUs]
```

1. **Scene:** OpenStreetMap buildings within 230 m of I-5, with approximate overpass decks, built into a Sionna RT
   scene (`02_scene`).
2. **Traffic:** SUMO microsimulation, with 4 lanes per direction and 90 s at 10 Hz after a 60 s warm-up. There are
   three scenarios: free flow (3,600 veh/h per direction, 10 % trucks), 25 % trucks, and congested (6,400 veh/h at
   30 % speed). 35 % of cars are connected receivers (`03_traffic`).
3. **Channels:** at each 100 ms step, vehicles are placed as metal boxes and every RSU sector is ray-traced to every
   connected car. The setup is 28 GHz, 200 MHz bandwidth, 30 dBm, an 8×8 TR 38.901 array, and a 16×4 beam codebook
   (±60° azimuth, −20° to +5° elevation) (`04_channels`).
4. **AI:** 1.2 s of history (12 steps of top-4 beam reports), dead-reckoned position and distance feed a network
   that scores 32 candidate beams. The candidates are recently reported beams plus the beams best aligned with the
   car's predicted position, and the best beam is in the candidate set about 98 % of the time. A second head
   predicts blockage (`06_ai/train_eval.py`).

**Why candidate scoring:** a classifier over absolute beam indices fails on a geographic split, because the test
RSUs' indices map to directions it never saw. Scoring candidates with index-free features (alignment, report
history, distance) transfers to new RSUs.

## Reproduce

```bash
git clone https://github.com/fidel-makatia/v2x-ai-beam-prediction-twin.git
cd v2x-ai-beam-prediction-twin
pip install -r requirements.txt        # plus Eclipse SUMO on PATH for step 2

python 02_scene/build_scene.py         # OSM -> Sionna RT scene
python 03_traffic/make_traffic.py      # SUMO scenarios -> trajectories
python 04_channels/make_channels.py    # ray-traced time-series channels (GPU)
python 06_ai/train_eval.py             # baselines + AI, 3 seeds, all horizons and scenarios
python 09_figures/make_figures.py
```

**Explainer video (Blender 5.2 + ffmpeg):**

```powershell
python 10_video/prep_video_data.py
& "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" -b -P 10_video/make_clip_real.py -- --pct 67 --samples 20 --fstep 2
python 10_video/composite.py
```

All parameters are in [`config.yaml`](config.yaml), with seed 21. Software versions are in
[`versions.json`](versions.json): Python 3.12, Sionna RT 2.2.1, PyTorch 2.6, on an RTX 4070 Laptop GPU.

## Scope and limitations

- **Vehicles are boxes.** They are modelled as metal boxes with no detailed shapes, glass or antennas on the cars
  (the receiver is isotropic).
- **Overpass decks and sound walls are approximate.** Building heights come from OpenStreetMap tags or defaults.
- **Beam reporting is idealised.** Every 100 ms the receiver reports its top 4 beams, without reporting delay or
  measurement error.
- **No real-world data.** No DeepSense 6G check and no TensorRT deployment were done.

## Structure

```
02_scene/      OpenStreetMap -> Sionna RT scene (I-5 corridor, overpasses)
03_traffic/    SUMO network, routes and trajectories (3 scenarios)
04_channels/   ray-traced time-series channels per RSU sector and car
06_ai/         baselines, candidate-beam scoring network, blockage head, evaluation
09_figures/    figures (PNG + SVG)
10_video/      photoreal Blender explainer (scene, compositing)
docs/          preview GIF and compressed video
config.yaml    every parameter
```

## Data and licences

- **Buildings and roads:** © OpenStreetMap contributors (ODbL).
- **Traffic:** synthetic, from Eclipse SUMO.
- **Code:** MIT licence.
