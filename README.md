# Thesis_NTUA

Code and thesis materials for Vasiliki I. Vasileiou's NTUA diploma thesis on deep neural network architectures for video-based human action/gesture recognition and temporal action localization.

The repository accompanies the thesis:

> **Αρχιτεκτονικές βαθέων νευρωνικών δικτύων για την αναγνώριση και τον χρονικό εντοπισμό δράσεων σε βίντεο**  
> *Deep Neural Network Architectures for Action Recognition and Temporal Action Localization in Videos*  
> National Technical University of Athens, School of Electrical and Computer Engineering, April 2021

A follow-up conference paper from this work appeared at **EUSIPCO 2021**:

> **Exploring Temporal Context and Human Movement Dynamics for Online Action Detection in Videos**  
> Vasiliki I. Vasileiou, Nikolaos Kardaris, Petros Maragos

## Links

- **Repository:** <https://github.com/VasilikiVas/Thesis_NTUA>
- **NTUA DSpace record:** <https://dspace.lib.ntua.gr/xmlui/handle/123456789/53447>
- **Thesis PDF:** <https://dspace.lib.ntua.gr/xmlui/bitstream/handle/123456789/53447/thesis_Vasileiou.pdf?isAllowed=y&sequence=1>
- **Thesis DOI:** <http://dx.doi.org/10.26240/heal.ntua.21145>
- **EUSIPCO 2021 paper PDF:** <https://eurasip.org/Proceedings/Eusipco/Eusipco2021/pdfs/0001431.pdf>
- **Research lab publication entry:** <https://robotics.ntua.gr/publications/>

## Thesis metadata

| Field | Details |
| --- | --- |
| Author | Vasiliki I. Vasileiou / Βασιλική Ι. Βασιλείου |
| Institution | National Technical University of Athens (NTUA) |
| School | School of Electrical and Computer Engineering |
| Division | Signals, Control and Robotics |
| Lab | Computer Vision, Speech Communication & Signal Processing Laboratory |
| Thesis type | Diploma thesis |
| Publication / approval date | 9 April 2021 |
| Location | Athens, Greece |
| Pages | 88 |
| Advisor | Prof. Petros Maragos, NTUA |
| Examination committee | Prof. Petros Maragos, NTUA; Assoc. Prof. Konstantinos Tzafestas, NTUA; Assoc. Prof. Gerasimos Potamianos, University of Thessaly |
| Keywords | Human action and gesture recognition; temporal detection of human action; deep neural networks; human pose; OpenPose |

## Overview

The thesis studies human action and gesture understanding in video using deep neural networks. It has two connected parts:

1. **Offline human gesture/action recognition** in trimmed videos, where each video is treated as a complete gesture or action instance.
2. **Online temporal action localization/detection** in untrimmed videos, where the system must estimate action boundaries and class labels while only present and past frames are available.

The experiments compare and combine spatiotemporal CNNs, recurrent sequence models, two-stream features, and human-pose cues. The thesis evaluates these ideas on two datasets:

- **IsoGD / ChaLearn gesture data** for trimmed gesture recognition.
- **THUMOS'14** for untrimmed temporal action localization and online action detection.

## Repository structure

```text
Thesis_NTUA/
├── C3D_Vasileiou/              # C3D-style 3D CNN training, testing, inference, preprocessing
│   ├── dataloaders/
│   ├── C3D_model.py
│   ├── dataset.py
│   ├── inference.py
│   ├── mypath.py
│   ├── preprocess.py
│   ├── test.py
│   └── train.py
├── General_Vasileiou/          # Shared preprocessing and feature-extraction utilities
│   ├── openpose.py
│   ├── openposereg.py
│   ├── thumos.py
│   ├── thumos_openpose.py
│   ├── vid2fram_depth.py
│   └── video_to_frames.py
├── I3D_Vasileiou/              # I3D finetuning and evaluation scripts
│   ├── lib/
│   ├── finetune.py
│   ├── i3d.py
│   ├── test.py
│   └── test_mixed.py
├── LSTM_Vasileiou/             # LSTM, attention-LSTM, and self-attention sequence models
│   ├── SelfAttention.py
│   ├── attentionlstm.py
│   └── basiclstm.py
├── TRN_Vasileiou/              # Temporal Recurrent Network implementation for THUMOS'14
│   ├── configs/
│   ├── lib/
│   ├── _init_paths.py
│   ├── eval.py
│   └── train.py
├── Vasileiou_Thesis_Presentation.pdf
└── README.md
```

## Models and components

### C3D

`C3D_Vasileiou/` contains a PyTorch implementation for clip-level video classification with 3D convolutions. The training script uses `VideoDataset`, cross-entropy loss, SGD with momentum, periodic validation/testing, and TensorBoard logging through `tensorboardX`.

### I3D

`I3D_Vasileiou/` contains TensorFlow code for finetuning Inflated 3D ConvNets on RGB or optical-flow streams. The code expects I3D checkpoints and video/frame data to be available locally.

### LSTM and attention models

`LSTM_Vasileiou/` contains recurrent and attention-based sequence models used for modeling temporal dependencies over extracted video features.

### TRN for online action detection

`TRN_Vasileiou/` implements the Temporal Recurrent Network setup used in the online action detection experiments. The model consumes appearance and motion feature streams, predicts current action probabilities, and uses decoder steps for action anticipation.

### General preprocessing utilities

`General_Vasileiou/` includes scripts for video-to-frame conversion, THUMOS preprocessing, OpenPose extraction, and OpenPose regression/normalization utilities. Several scripts contain machine-specific paths from the thesis environment and should be edited before reuse.

## Method notes from the thesis and EUSIPCO paper

The online action detection work builds on Temporal Recurrent Networks (TRNs), which use recurrent modules to combine past, present, and predicted future information for frame-level action classification.

The EUSIPCO paper makes two main contributions:

1. It evaluates 3D convolutional feature extractors, especially **C3D** and **I3D**, for online action detection and anticipation.
2. It incorporates **human pose** using OpenPose skeleton features, testing whether human movement dynamics help identify temporal action boundaries.

For THUMOS'14, the experiments use untrimmed validation videos for training and test videos for validation/evaluation. The paper reports per-frame mean average precision (mAP), as well as anticipation mAP for future horizons from **0.25 s** to **2.00 s**.

The best reported online action detection setup is the I3D-based model, which reaches **55.25% encoder mAP** for detection and **39.35% average decoder mAP** for anticipation. The paper also reports that adding OpenPose to C3D improves detection mAP from **35.43%** to **36.44%**, while OpenPose improves the baseline encoder result when replacing optical flow but does not consistently improve I3D, likely because the I3D flow stream is already very strong.

## Datasets and external assets

The datasets and pretrained weights are **not included** in this repository. To reproduce or extend the experiments, you will need to download and organize the relevant assets yourself.

Expected external resources include:

- IsoGD / ChaLearn gesture videos or extracted frames.
- THUMOS'14 videos, annotations, and extracted feature files.
- C3D pretrained weights, if using pretrained C3D initialization.
- I3D RGB/flow checkpoints.
- Optical flow extraction tools, such as DenseFlow / TV-L1 flow.
- OpenPose installation for skeleton, hand, and face keypoint extraction.

Many scripts use absolute paths such as `/gpu-data/...`, `/rmt7/...`, or relative paths from the original NTUA compute environment. Update these paths before running the code on a new machine.

## Environment

There is no root-level `requirements.txt` in the repository. Based on the imports in the code, the project uses a mixture of PyTorch and TensorFlow-era research code.

Indicative dependencies:

```bash
pip install numpy scipy scikit-learn opencv-python tqdm tensorboardX
pip install torch torchvision
```

For the I3D and some preprocessing scripts, use a TensorFlow 1.x-compatible environment or TensorFlow with `compat.v1` support. GPU/CUDA setup is recommended for training.

## Quick start

Clone the repository:

```bash
git clone https://github.com/VasilikiVas/Thesis_NTUA.git
cd Thesis_NTUA
```

Create an environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

Install the dependencies required for the part you want to run, then update the dataset/checkpoint paths in the relevant files. For example:

- C3D dataset paths are configured in `C3D_Vasileiou/mypath.py`.
- TRN paths and experiment settings are configured under `TRN_Vasileiou/configs/`.
- I3D checkpoint and log paths are configured in `I3D_Vasileiou/finetune.py`.
- General preprocessing scripts contain direct paths that should be edited before execution.

## Example commands

These examples show the intended entry points. They are not guaranteed to run unchanged until datasets, paths, checkpoints, and dependencies have been configured.

Train C3D:

```bash
cd C3D_Vasileiou
python train.py
```

Run C3D testing:

```bash
python test.py
```

Finetune I3D:

```bash
cd I3D_Vasileiou
python finetune.py chalearn rgb 1
```

Train TRN:

```bash
cd TRN_Vasileiou
python train.py
```

Evaluate TRN:

```bash
python eval.py --checkpoint path/to/checkpoint.pth
```

## Reproducibility notes

This repository reflects research code from a thesis project. Before using it as a standalone package, expect to:

- Replace machine-specific paths with configurable arguments or environment variables.
- Reconstruct the dataset directory layouts expected by each script.
- Download pretrained models and extracted features separately.
- Verify framework versions, especially for TensorFlow scripts.
- Check CUDA device IDs hardcoded in some scripts.
- Create a project-specific `requirements.txt` or `environment.yml` for long-term reproducibility.

## Thesis and paper results summary

| Setting | Features | Detection / encoder mAP | Average anticipation / decoder mAP |
| --- | --- | ---: | ---: |
| Baseline TRN | RGB + Flow | 25.93 | 25.77 |
| TRN variant | RGB + OpenPose | 37.57 | 25.64 |
| C3D one-stream | C3D | 35.43 | 27.35 |
| C3D + pose | C3D RGB + OpenPose | 36.44 | 26.93 |
| I3D | I3D RGB + I3D Flow | **55.25** | **39.35** |
| I3D + pose | I3D RGB + OpenPose + I3D Flow | 49.21 | 34.19 |

The I3D feature configuration is the strongest reported configuration in the EUSIPCO paper, achieving state-of-the-art results for the examined THUMOS'14 online action detection setup.

## Citation

If you use this code or build on the online action detection experiments, cite the EUSIPCO paper:

```bibtex
@inproceedings{vasileiou2021temporalcontext,
  title     = {Exploring Temporal Context and Human Movement Dynamics for Online Action Detection in Videos},
  author    = {Vasileiou, Vasiliki I. and Kardaris, Nikolaos and Maragos, Petros},
  booktitle = {Proceedings of the 29th European Signal Processing Conference (EUSIPCO)},
  pages     = {1431--1435},
  year      = {2021},
  address   = {Dublin, Ireland}
}
```

For the thesis:

```bibtex
@thesis{vasileiou2021ntua,
  title  = {Αρχιτεκτονικές βαθέων νευρωνικών δικτύων για την αναγνώριση και τον χρονικό εντοπισμό δράσεων σε βίντεο},
  author = {Βασιλείου, Βασιλική},
  school = {National Technical University of Athens, School of Electrical and Computer Engineering},
  year   = {2021},
  month  = {April},
  doi    = {10.26240/heal.ntua.21145},
  url    = {https://dspace.lib.ntua.gr/xmlui/handle/123456789/53447}
}
```

## License

The NTUA DSpace thesis record lists the thesis under **Creative Commons Attribution 3.0 Greece (CC BY 3.0 GR)**. This GitHub repository does not currently include a separate code license file, so clarify the code license before reuse or redistribution.

## Acknowledgements

This work was carried out at the National Technical University of Athens, School of Electrical and Computer Engineering, in the Computer Vision, Speech Communication & Signal Processing Laboratory. The thesis was supervised by Prof. Petros Maragos and examined by the three-member committee listed above. The EUSIPCO paper was co-authored with Nikolaos Kardaris and Petros Maragos.
