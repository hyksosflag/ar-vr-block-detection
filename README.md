# Tangible coding blocks in passthrough mixed reality: real-time block detection for visually impaired learners

<p align="center">
  <img src="docs/images/passthrough_detection.gif" width="48%" alt="Live object detection overlaid on the Meta Quest passthrough view">
  <img src="docs/images/09_painted_blocks.jpg" width="24%" alt="Painted 3D-printed logic blocks">
</p>

**Research question:** can a lightweight object detector running inside a VR headset recognise *programs* built from physical blocks, where meaning comes from how the parts are combined, and not only from which parts are present?

The application is a coding game for visually impaired children. They build instructions by snapping 3D-printed, tactile blocks together on a table. The headset sees the blocks through its passthrough cameras, a detector recognises the configuration, and the game executes it.

**Status:** research prototype, not a finished system. The physical blocks and the passthrough pipeline work. Block detection works offline but is not yet reliable in Unity on real blocks. The results and the reasons are documented below.

## Contents

1. [Motivation](#motivation)
2. [System overview](#system-overview)
3. [Tangible block design](#tangible-block-design)
4. [Passthrough integration](#passthrough-integration)
5. [Detection model](#detection-model)
6. [Results](#results)
7. [What I learned and open problems](#what-i-learned-and-open-problems)
8. [Repository layout](#repository-layout)
9. [Acknowledgements and third-party work](#acknowledgements-and-third-party-work)

## Motivation

Most tools for teaching programming assume the learner can see a screen. Block-based languages like Scratch rely on drag-and-drop and colour. This excludes many blind and low-vision children from early computing education.

This project starts from the DODO system, which teaches coding to visually impaired children with paper cards and a webcam. DODO recognises instruction cards (Start, Move, Turn) with computer vision, but it runs on a desktop, needs good lighting, and the cards are flat.

This project keeps DODO's idea and changes three things:

- **3D tactile blocks** instead of paper cards, so instructions can be felt.
- **Passthrough mixed reality** on a Meta Quest headset, so the child stays aware of the real table and blocks while the game is rendered around them.
- **Learned object detection** on the passthrough image to read the program.

## System overview

```
 physical blocks on a table
          │
          ▼
 Meta Quest passthrough cameras ──► Unity (XR SDK, passthrough layer)
                                          │
                                          ▼
                              ONNX detector in Unity Barracuda
                                          │
                                          ▼
                         detected blocks + configuration class
                                          │
                                          ▼
                     game logic (move along ±X / ±Y by N steps)
                         + overlays in the passthrough view
```

Toolchain: Unity 2022.3 (Android build for Meta Quest), Unity Barracuda 3.0, Ultralytics YOLOv8 and Darknet YOLOv3-tiny for training, ONNX for export, LabelImg for annotation, and Ultimaker Cura for 3D-print preparation.

## Tangible block design

The blocks had three design requirements: they must be easy to tell apart by touch, with high colour contrast; each block must map to one simple piece of logic; and they must be easy for a child to grab, rotate and slot together.

Three block types form a minimal motion language:

| Block | Role | CAD model |
|---|---|---|
| **MoveBlock** | Starts every instruction and holds the AxisBlock. It carries a Braille-style dot pattern for touch identification. | <img src="docs/images/01_moveblock_cad.png" width="220"> |
| **AxisBlock** | Slots into the MoveBlock. Its orientation sets the direction (+X, −X, +Y, −Y). It has three slots for StepBlocks. | <img src="docs/images/02_axisblock_cad.png" width="220"> |
| **StepBlock** | Each StepBlock in the AxisBlock adds one unit of movement (0 to 3 steps). | <img src="docs/images/03_stepblock_cad.png" width="160"> |

<p align="center">
  <img src="docs/images/04_example_configuration.png" width="45%" alt="Example configuration">
  <br><em>MoveBlock + AxisBlock + one StepBlock = "move one step along +X".</em>
</p>

This design makes the detection problem *compositional*: the same three parts produce different instructions depending on orientation and on how many slots are filled.

### Physical prototyping

The blocks were modelled in CAD, prepared in Ultimaker Cura, 3D-printed, tested for fit, then spray-painted for colour contrast. The contrast helps both low-vision users and the camera.

<p align="center">
  <img src="docs/images/05_print_preparation.jpg" width="23%" alt="Print preparation">
  <img src="docs/images/06_raw_3d_prints.jpg" width="23%" alt="Raw 3D prints">
  <img src="docs/images/07_assembly_test.jpg" width="23%" alt="Assembly test: three StepBlocks in an AxisBlock">
  <img src="docs/images/08_spray_painting.jpg" width="23%" alt="Spray painting">
</p>

## Passthrough integration

Passthrough is what makes the system usable for this audience. A child arranging physical blocks has to stay in contact with the real table, so a fully virtual scene would not work.

The integration was built and validated in four steps: enable passthrough on the Quest through the Unity XR SDK; build a test scene that mixes virtual objects with the camera feed; connect a YOLO model to the camera frames; and draw detections back into the passthrough view in real time.

| Test 1: passthrough with virtual objects | Test 2: live detection overlays |
|---|---|
| <img src="docs/images/passthrough_test.gif" width="100%"> | <img src="docs/images/passthrough_detection.gif" width="100%"> |

Test 2 uses a general-purpose pretrained detector, which detects everyday objects such as the laptop. This shows that the capture → inference → overlay loop runs in the headset. The block-specific model is covered next.

## Detection model

### Dataset

- **Over 350 images** of the blocks, alone and in assembled configurations, from many angles. The images are screenshots of the CAD models.
- Annotated by hand in **LabelImg** (YOLO format), split into `train/` and `val/`.
- **11 classes:** the three single parts (`axis_block`, `move_block`, `step_block`) and eight assembled configurations (`move_x_0_steps` … `move_x_3_steps`, `move_y_0_steps` … `move_y_3_steps`).

<p align="center">
  <img src="docs/images/10_dataset_overview.png" width="49%" alt="Dataset overview">
  <img src="docs/images/11_labelimg_annotation.png" width="49%" alt="Annotation in LabelImg">
</p>

The dataset is not included in this repository. [`training/data.yaml.example`](training/data.yaml.example) shows the expected format and the class list.

### First model: YOLOv8n

Trained with Ultralytics ([`training/train_yolov8.py`](training/train_yolov8.py)): 50 epochs, batch size 16, image size 416, initial learning rate 0.01. With about 350 images this gives roughly 350 / 16 × 50 ≈ 1,094 optimisation steps.

### Why the model had to change

The YOLOv8 model exported to ONNX could not be imported by Unity Barracuda. The import fails on an unsupported operation (a `Div` node with no known input rank during the NCHW→NHWC conversion):

<p align="center"><img src="docs/images/14_barracuda_yolov8_import_error.png" width="85%" alt="Barracuda import error"></p>

Barracuda supports a limited set of architectures (such as Tiny YOLO, MobileNet and U-Net). The model was therefore retrained as **YOLOv3-tiny in Darknet**, converted from `.weights` to ONNX with a Python script, and imported into Unity, where it ran on webcam and static images.

<p align="center"><img src="docs/images/15_unity_scene_with_onnx_model.png" width="70%" alt="Unity scene with the ONNX model as an asset"></p>

## Results

### Offline (YOLOv8n, validation set)

<p align="center">
  <img src="docs/images/12_yolov8_validation_predictions.png" width="49%" alt="Validation predictions">
  <img src="docs/images/13_yolov8_confusion_matrix.png" width="49%" alt="Normalised confusion matrix">
</p>

Diagonal of the normalised confusion matrix (share of true instances of each class predicted correctly):

| Single parts | Correct | Assembled configurations | Correct |
|---|---|---|---|
| `move_block` | 1.00 | `move_x_1_step` | 0.83 |
| `step_block` | 1.00 | `move_x_2_steps`, `move_y_0_steps` | 0.80 |
| `axis_block` | 0.98 | `move_x_0_steps`, `move_y_2_steps` | 0.75 |
|  |  | `move_y_3_steps` | 0.73 |
|  |  | `move_x_3_steps`, `move_y_1_step` | **0.33** |

- **Single parts are recognised almost perfectly** (0.98–1.00).
- **Assembled configurations are harder**, and errors follow the structure of the task. `move_x_3_steps` is mostly predicted as `move_y_3_steps` (0.67), so the step count is right but the direction is wrong. Neighbouring step counts are also confused, for example `move_x_2_steps` ↔ `move_x_3_steps`.
- The validation set is small, so some per-class values rest on only a few instances. Treat them as indicative.

### In Unity (YOLOv3-tiny on Barracuda)

The YOLOv3-tiny model ran, but with severe over-detection on both static images and live webcam input: many overlapping boxes, most labelled `move_block`, including on empty regions.

<p align="center">
  <img src="docs/images/16_yolov3tiny_static_overdetection.jpg" width="32%" alt="Static image over-detection">
  <img src="docs/images/17_yolov3tiny_overdetection_grid.png" width="32%" alt="Over-detection on printed blocks">
  <img src="docs/images/18_unity_webcam_overdetection.png" width="32%" alt="Webcam over-detection in Unity">
</p>

I cleaned the dataset, reduced class overlap, and adjusted anchors and confidence and NMS thresholds. Predictions remained too noisy to drive the game.

## What I learned and open problems

**1. Compositional meaning is the hard part.** A flat detector treats "MoveBlock + AxisBlock along X + 3 StepBlocks" as a single label. The confusion matrix shows that this breaks on fine distinctions: axis orientation and the exact number of filled slots. A more natural formulation detects the parts and then infers the program from their spatial relations (structured or relational recognition), so that unseen combinations can still be read.

**2. The synthetic-to-real gap is a likely cause of the Unity failures.** The training images are CAD screenshots, while the deployment images are painted plastic blocks seen by a headset camera under room lighting. The near-perfect offline scores on single parts, followed by over-detection on real images, are consistent with this gap. I have not yet isolated it from the YOLOv3-tiny capacity limit and the conversion pipeline. Separating these causes is the next experiment.

**3. Deployment constraints shape the model.** The inference runtime decided the architecture, not accuracy. YOLOv8 worked offline but could not be imported, so the project fell back to an older and weaker model. Research results on vision models need to survive on-device constraints to be useful in XR.

**Next steps**

- Collect real images from the headset camera, and test whether **self-supervised pretraining on unlabelled passthrough footage** reduces the synthetic-to-real gap with only a few labels.
- Replace flat configuration classes with **part detection + spatial reasoning** and compare both on held-out block combinations.
- Port to a runtime that supports current detectors (for example Unity Sentis, Barracuda's successor) and measure on-device latency.
- Evaluate with the target users, in realistic lighting and orientations.

## Repository layout

```
.
├── README.md
├── training/
│   ├── train_yolov8.py        # first training run (Ultralytics YOLOv8n)
│   └── data.yaml.example      # dataset description and 11 class names
└── docs/
    └── images/                # CAD renders, prototypes, dataset, results, demo GIFs
```

The dataset, trained weights and Unity project are not included. The Unity side was built on the open-source projects listed below.

## Acknowledgements and third-party work

- The Unity detection and localisation side builds on [Unity-Object-Detection-and-Localization-with-VR](https://github.com/MirCore/Unity-Object-Detection-and-Localization-with-VR) by MirCore (MIT licence) and on [YoloV4TinyBarracuda](https://github.com/keijiro/YoloV4TinyBarracuda) by Keijiro Takahashi.
- Inspired by the DODO system for teaching coding to visually impaired children with physical cards.
- Tools: Unity, Unity Barracuda, Ultralytics YOLOv8, Darknet, LabelImg, Ultimaker Cura.
