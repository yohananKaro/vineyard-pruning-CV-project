# Vineyard Pruning Point Detection

**Live demo:** [vineyard-pruning-cv-project.streamlit.app](https://vineyard-pruning-cv-project-eap8wrjgsoqwxajnkbaksv.streamlit.app/) (Streamlit Community Cloud. If the app was idle it sleeps, so click "Yes, get this app back up!" and wait a minute or two)

**Try it in 30 seconds:** open the live demo, keep "Example image" selected and pick any of the
sample vines. No upload needed. You can also upload your own photo or video.

> **Status: work in progress.** The full pipeline works end to end on images and video.
> Accuracy is limited by the amount of labeled data, and collecting more data is the next step.

Given a photo or video of a vine ready for winter pruning, the system finds every **spur**,
marks **where to cut** (a 2D pruning point) and **at what angle**, and exports the result as JSON.
The long-term goal is a **3D pruning point** that a robotic pruner could use.

| Input | → | Instance segmentation (YOLOv8s-seg) | → | Geometry post-processing | → | Output |
|---|---|---|---|---|---|---|
| vine image / video | | masks for spur, trunk, wire, post, pruned spur | | spur axis (PCA), tip, cut angle | | annotated image + `pruning_data.json` |

---

## How it works

### 1. Segmentation model
A **YOLOv8s-seg** model (11.8M parameters) fine-tuned from COCO weights on a custom dataset
labeled in Roboflow. It predicts a mask for each object of 5 classes:

| Class | Role in the pipeline |
|---|---|
| `spur` | the short cane left on the cordon. **Pruning points are computed from these** |
| `trunk` | the trunk / cordon. Its centroid tells which end of a spur is the tip |
| `Pruned spur` | a spur that was already cut |
| `wire`, `post` | trellis structure (danger zones for a cutting tool) |

### 2. Pruning point and cut angle (pure geometry, no learning)
For every `spur` mask:
1. Take the mask pixels and run **PCA** to get the spur's main axis.
2. The two extreme points along that axis are the spur's two ends. The **tip** is the end
   **farthest from the trunk centroid**.
3. The **cut angle** is perpendicular to the spur axis.

The result for each spur is `{"spur_id", "x", "y", "cut_angle_deg"}` (plus `frame_id` for video).

### 3. Demo app (`app.py`)
A **Streamlit** app with two tabs:
* **Image**: upload a photo, see the original next to the annotated result (trunk in green,
  spurs in orange, red dot = pruning point, blue line = cut direction), and download the JSON.
* **Video**: every frame is processed. You get an annotated video and one JSON for all frames.

---

## Data

* **[`examples/`](examples/)**: 8 vine images (resized to 1600 px) included in the repo, so the demo works
  out of the box. The app shows them as ready-made examples.
* **Original images**: the *Vineyard dataset for pruning* (536 photos from vineyards in Badajoz, Spain,
  by the University of Extremadura), on [Mendeley Data](https://data.mendeley.com/datasets/n8cs4ns97p/2),
  DOI [10.17632/n8cs4ns97p.2](https://doi.org/10.17632/n8cs4ns97p.2). Its original labels are
  `trunk`, `shoot` and `pruned shoot`.
* **My labels**: I re-labeled the images in Roboflow for this project (adding `spur`, `wire` and `post`)
  and augmented them into the 1,125 / 107 split described below.

If you use the images, please cite the dataset paper:
Pacioni, E. et al. (2025). *Vineyard dataset for automatic pruning based on main parts localization.*
Data in Brief, 59, 111335. https://doi.org/10.1016/j.dib.2025.111335

---

## Training

The training notebook is [`notebooks/vineyard_pruning_train.ipynb`](notebooks/vineyard_pruning_train.ipynb)
(Google Colab, T4 GPU).

**Dataset** (Roboflow, version 2): 1,125 training images and 107 validation images of vine rows
(many of them video frames), with 1,518 labeled objects in the validation set alone.
The dataset is very unbalanced: the validation set has 1,048 spurs, but only 103 wires and 6 posts.

**Two training runs:**

| Run | Settings | Mask mAP50 | Box mAP50 |
|---|---|---|---|
| **v2 (used in the app, `best.pt`)** | 80 epochs (early stop after 69), AdamW, batch 8, 640 px | **0.574** | 0.535 |
| v3 | 120 epochs (early stop after 93), `cls=2.0`, cosine LR | 0.526 | 0.514 |

Tuning the training (v3) did **not** help, so the bottleneck is the data, not the training settings.

**Per-class results (v3, validation set):**

| Class | Images | Instances | Mask mAP50 |
|---|---|---|---|
| trunk | 107 | 162 | 0.88 |
| Pruned spur | 45 | 199 | 0.69 |
| **spur** | 90 | 1,048 | **0.62** |
| post | 4 | 6 | 0.31 |
| wire | 11 | 103 | 0.12 |

The classes that matter most for the pruning point (`trunk` and `spur`) are learned reasonably well.
`wire` and `post` have too few examples to be learned.

---

## Current limitations and next steps

* **More data.** This is the main limit. The plan is to collect and label my own vineyard images
  during the pruning season, with extra focus on the rare classes (`wire`, `post`).
* **2D only.** The pruning point is a pixel position. Getting to a **3D point** without a stereo camera
  is the next research step.
* The spur tip relies on the trunk centroid. If the trunk is not detected, the image center is used
  instead, which can pick the wrong end of a spur.

---

## Run it

**No install:** use the [live demo](https://vineyard-pruning-cv-project-eap8wrjgsoqwxajnkbaksv.streamlit.app/).

**Locally** (Python 3.11, CPU is enough):

```bash
git clone https://github.com/yohananKaro/vineyard-pruning-CV-project.git
cd vineyard-pruning-CV-project
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`, with the example images ready to use.

The trained weights (`best.pt`, 24 MB) are included in the repository.
`runtime.txt` and `packages` are there for deployment on Streamlit Community Cloud.

## Repository layout

```
app.py                                  Streamlit demo: inference + pruning-point geometry
best.pt                                 trained YOLOv8s-seg weights (v2)
examples/                               8 sample vine images used by the demo (+ source credit)
notebooks/vineyard_pruning_train.ipynb  training, validation and post-processing in Colab
requirements.txt, packages, runtime.txt dependencies (Python + system packages)
```

Built with [Ultralytics YOLOv8](https://docs.ultralytics.com) (AGPL-3.0), OpenCV and Streamlit.
