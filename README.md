# Defect Inspector

Visual quality inspection station. It learns only from good parts and flags what looks
different.

![The station page: a good M10 nut gets OK with score 0.0798; a nut with a marker line gets DEFECT with score 0.4744, the marked area colored red; threshold 0.13](docs/media/demo.gif)

<sub>The station page replaying two photos taken at the station: a good nut, then a nut with a
marker line. Model retrained on four office lights, threshold 0.13.</sub>

<table>
<tr>
<td align="center"><h2>93%</h2>visible defects caught<br><sub>28 of 30</sub></td>
<td align="center"><h2>4%</h2>good parts wrongly flagged<br><sub>2 of 50</sub></td>
<td align="center"><h2>411 ms</h2>per image on a Jetson Nano<br><sub>model only</sub></td>
</tr>
</table>

Measured on the station with M10 nuts; visible defects are marker and scratches. Known
limit: shallow dents, only 2 of 15 caught. [Full results →](docs/results.md)

## How it works

```mermaid
flowchart LR
    A[Camera above the table] --> B[Crop to the inspection area]
    B --> C[EfficientAD small, ONNX]
    C --> D{Anomaly score<br>above threshold?}
    D -- no --> E[OK]
    D -- yes --> F[DEFECT, suspect area colored]
```

- The model is trained only on photos of good parts. Anything it has not seen before raises
  the anomaly score, so it needs no examples of defects.
- Each object gets a profile: the trained model, the inspection area, the camera settings
  and the threshold. The threshold comes from validation images of good parts only.
- Training runs in Google Colab, with a GPU. The station only runs the exported ONNX model.
- The station serves a web page: the camera image, the verdict and the suspect area.

## Run it

The station runs on a laptop with a webcam today. Moving the whole station to the Jetson
Nano is the next stage; the model already runs there (see Results).

1. Create a Python environment in this folder and install the laptop requirements:

   ```powershell
   python -m venv .venv
   .venv\Scripts\pip install -r requirements/run-laptop.txt
   ```

2. Put a trained profile in `profiles/<object>/`. Profiles are not in this repository; one
   comes out of `training/train.ipynb`, from your own photos of good parts.
3. Double-click `porneste.cmd`. The page opens at http://127.0.0.1:8000; choose the object.

Without a camera, the same page can replay a folder of images:
`python tools/run_server.py --replay FOLDER`, with `PYTHONPATH=src;tools`.

### Training

Open `training/train.ipynb` in Google Colab, with a GPU, and press `Run all`. The dataset
archive goes in Google Drive, in `defect-inspector/datasets/`. A stopped session continues
from its last checkpoint when you press `Run all` again.

## Results

Full tables, method and limits: [docs/results.md](docs/results.md) and
[docs/proba-viteza.md](docs/proba-viteza.md) (in Romanian).

**M10 nuts, on the station.** The data set is split by piece, so no nut appears in both
training and test: 27 good pieces for training, 3 for validation, 10 for test, plus 15
defective pieces with three kinds of defects.

| At the confirmed threshold | Caught |
|---|---:|
| Marker | 15 of 15 |
| Scratch | 13 of 15 |
| Shallow dent | 2 of 15 |
| Good parts wrongly flagged | 2 of 50 |

Image AUROC: 0.905 over all defects; 0.997 marker, 0.976 scratch, 0.741 dent.

**MVTec AD `metal_nut`, a public benchmark.** Image AUROC 0.9868 from a single training run,
against 0.9949 published for the method. At the threshold, 91 of 93 defective images are
caught and 1 of 22 good images is flagged.

**Speed on a Jetson Nano.** 411 ms per image for the full model at 256 px, with ONNX Runtime
on the GPU. This is the model alone; the full path from camera to verdict on the Nano is
measured in the next stage.

**Limits.** The model is sensitive to lighting: a good part can score above the threshold
under a light it has not seen. The model in the demo above was retrained on four office
lights, but in a live test under the light of another day it still flagged a good nut. Shallow
dents are hard to see even by eye.

## How it was built

I built this project with Claude Code (Anthropic) as a coding partner.

- I set the goal and made the design decisions; I took the photos, set up the station and
  confirmed each threshold.
- Claude wrote the code and explained each part; I ran it and tested it on the station and
  on the Jetson Nano.
- The results above were measured on the real station and on the Jetson Nano.

## Built with

Python · PyTorch, for training in Colab · EfficientAD small, from
[nelson1425/EfficientAD](https://github.com/nelson1425/EfficientAD) · ONNX Runtime ·
OpenCV · FastAPI

## Repository layout

- `training/`: training code and the Colab notebook. Never runs on the Nano.
- `src/defect_inspector/`: the station: camera, model, verdict, web page. Python 3.6
  compatible, for the Nano.
- `tools/`: command-line tools: the server, photo sessions, data set preparation, checks.
  Python 3.6 compatible.
- `tests/`: automated tests, run with `python -m pytest`.
- `docs/`: results and measurements.
- `porneste.cmd`: starts the station on Windows.

## Data and license

MVTec AD is not included in this repository. It is licensed under CC BY-NC-SA 4.0, for
non-commercial use; get it from
[the MVTec site](https://www.mvtec.com/company/research/datasets/mvtec-ad).

The code is under the MIT License. See `NOTICE` for the third-party code it includes.
