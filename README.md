<p align="center">
  <img src="assets/logo.svg" alt="UniQ-DETR" width="600">
</p>

<p align="center">
  <img src="assets/vis_uniq.png" alt="UniQ-DETR detections on M-OWODB Task 1 (blue: known, red: unknown)" width="100%">
</p>

This is the official implementation of UniQ-DETR: **Real-Time Open-World Object Detection with Unique Queries for Unknown Objects**

## 📑 Table of Contents

- [✨ Highlights](#-highlights)
- [📊 Results (WIP)](#-results-wip)
  - [M-OWODB Task 1](#m-owodb-task-1)
  - [M-OWODB Tasks 1-4 (UniQ-DETR)](#m-owodb-tasks-1-4-uniq-detr)
- [🚀 Getting Started](#-getting-started)
  - [Installation](#installation)
  - [Data](#data)
  - [Training and Evaluation](#training-and-evaluation)
- [📄 LICENSE](#-license)

## ✨ Highlights

<p align="center">
  <img src="assets/params_rtdetrv2_vs_uniq.png" alt="RT-DETRv2 vs UniQ-DETR" width="100%">
</p>
<p align="center">
  <img src="assets/acc_fps_urecall_map.png" alt="Accuracy vs. speed on M-OWODB Task 1" width="100%">
</p>

- **NMS Free:** Inference relies solely on top-k selection like the original RT-DETRv2.
- **Unique Queries:** Class-independent one-to-one head.
- **Self-Supervised Pseudo-Labels:** Generate pseudo-labels for unknown objects.
- **Learned Unknown Weight:** The weight between known and unknown scores is learned from known objects only.
- **Performance:** U-Recall 29.66, 109 FPS (RTX 4090)

## 📊 Results (WIP)

### M-OWODB Task 1

| Method | Post-Pro. | Known AP50 | U-Recall | WI ↓ | A-OSE ↓ | FPS (fp32) |
|---|---|---:|---:|---:|---:|---:|
| **UniQ-DETR** | **topk** | 63.31 | **29.66** | 0.051 | 12,457 | 109 |
| OW-DETR-RT | NMS (0.5) | 61.92 | 27.23 | 0.055 | 14,952 | 96 |
| CAT-RT | NMS (0.7) | 62.11 | 25.60 | 0.058 | 22,840 | 74 |
| PROB-RT | NMS (0.7) | 62.54 | 24.04 | 0.072 | 9,612 | 91 |
| RandBox-RT | NMS (0.5) | 61.88 | 23.34 | 0.036 | 10,823 | 13.2 |
| OrthogonalDet-RT | NMS (0.5) | **65.13** | 18.79 | **0.028** | **3,891** | 12.0 |
| OW-DETR-RT | topk | 62.29 | 23.11 | 0.055 | 6,310 | 110 |
| PROB-RT | topk | 61.23 | 20.85 | 0.060 | 4,193 | 112 |
| CAT-RT | topk | 61.79 | 14.56 | 0.049 | 4,300 | 89 |
| RT-DETRv2 (Baseline) | topk | — | — | — | — | 112 |

### M-OWODB Tasks 1-4 (UniQ-DETR)

| Task | Known AP50 (Prev / Cur) | U-Recall | WI ↓ | A-OSE ↓ | Learned w |
|---|---|---:|---:|---:|---:|
| 1 | 63.31 | 29.66 | 0.051 | 12,457 | 12.5 |
| 2 | 50.49 (62.73 / 38.25) | 21.49 | 0.034 | 9,287 | 17.6 |
| 3 | 42.61 (50.71 / 26.41) | 25.19 | 0.018 | 3,979 | 17.7 |
| 4 | 38.06 (42.63 / 24.37) | — | — | — | 16.5 |

## 🚀 Getting Started

### Installation

```bash
git clone --recursive https://github.com/usagisukisuki/UniQ-DETR.git
cd UniQ-DETR
# if already cloned: git submodule update --init
uv sync          # .venv (Python 3.11, torch 2.8.0+cu128)
```

| Path | Repository | Commit | Purpose |
|---|---|---|---|
| `third_party/RT-DETR` | [lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR) | `df2a96c` | The base detector. Used unmodified; all extensions are subclasses in `owod/` |
| `third_party/PROB` | [orrzohar/PROB](https://github.com/orrzohar/PROB) | `b1d7fe6` | M-OWODB split files (`data/OWOD/ImageSets/TOWOD`) and validation of the evaluator |

### Data

| Dataset | Download | Used for |
|---|---|---|
| PASCAL VOC 2007 / 2012 | [VOCtrainval_06-Nov-2007.tar](http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar), [VOCtest_06-Nov-2007.tar](http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar), [VOCtrainval_11-May-2012.tar](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar) | Training (20 known classes) and the VOC part of the test set |
| COCO 2017 val | [val2017.zip](http://images.cocodataset.org/zips/val2017.zip), [annotations_trainval2017.zip](http://images.cocodataset.org/annotations/annotations_trainval2017.zip) | The COCO part of the test set (contains the unknown classes) |

```bash
# VOC 2007 test XML files (difficult flags) -> data/raw/voc07test/VOCdevkit/VOC2007/Annotations
mkdir -p data/raw/voc07test && tar -xf VOCtest_06-Nov-2007.tar -C data/raw/voc07test

# M-OWODB annotations -> data/mowodb/{t1_train,test}.json (images are referenced by absolute paths in the JSON)
uv run python -m scripts.prepare_mowodb \
    --voc-img-dir <VOC JPEGImages (2007 and 2012 merged)> \
    --voc-train-json <COCO-format JSON of VOC 2007+2012 trainval> \
    --coco-val-json <COCO>/annotations/instances_val2017.json \
    --coco-val-dir <COCO>/val2017
```

### Training and Evaluation

Select the GPU with `CUDA_VISIBLE_DEVICES`. Training takes about 8 hours for 50 epochs on a single GPU.

```bash
# 1. Data (M-OWODB Task 1) -> data/mowodb/{t1_train,test}.json (see Data above for the arguments)
uv run python -m scripts.prepare_mowodb --voc-img-dir ... --voc-train-json ... --coco-val-json ... --coco-val-dir ...

# 2. Pseudo-label teacher: the E2 configuration trained for only 2 epochs (outputs/e2_pilot_bn/last.pth)
uv run python tools/train.py -c configs/e2_obj.yml -u epoches=2 --output-dir outputs/e2_pilot_bn

# 3. Pseudo-labels (top 5 per image by flip consistency) -> data/pseudo_unk/e2ep2_cons_k5.json
uv run python tools/make_pseudo_unk.py -c configs/e2_obj.yml -r outputs/e2_pilot_bn/last.pth \
    --ann data/mowodb/t1_train.json --out-prefix data/pseudo_unk/e2ep2_cons --ks 5

# 4. Training (600 queries; r and the encoder also learn from pseudo-labels; w is learned) -> outputs/g4_16/best.pth
uv run python tools/train.py -c configs/g4_16.yml

# 5. Evaluation (600 queries, learned w, whole test set)
uv run python tools/train.py -c configs/uniq_detr.yml --test-only -r outputs/g4_16/best.pth

# 6. Speed (batch size 1, model + post-processing, fp32 and AMP)
uv run python tools/bench_fps.py -c configs/uniq_detr.yml -r outputs/g4_16/best.pth
```

- `scripts/run_g4_16.sh` runs step 4 followed by the evaluation (learned w vs. fixed w) and analysis.
- `-u key=value` overrides YAML settings.
- Step 5 produces the UniQ-DETR numbers in the Task 1 table.
- For Tasks 2-4, use `scripts/run_uniq16_tasks.sh` (configs: `configs/uniq16_t{2,3,4}_{train,ft}.yml`; inference uses the `_ft.yml` files as is). The earlier version based on G4-8 (w = 12) is `scripts/run_uniq_tasks.sh`.

## 📄 LICENSE

This repository is released under the [Apache License 2.0](LICENSE). The evaluator (`owod/eval/owod_eval.py`) is a port of `datasets/open_world_eval.py` from [PROB](https://github.com/orrzohar/PROB).

The submodules in `third_party/` are covered by the licenses of their original repositories ([RT-DETR](https://github.com/lyuwenyu/RT-DETR) and [PROB](https://github.com/orrzohar/PROB) are both under the Apache License 2.0).
