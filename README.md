# PathRIR: Physics-Guided Acoustic Path Selection and Late-Tail Compensation for Fast Room Impulse Response Simulation (IWAENC 2026)

[Demo Page](https://shaohenry.github.io/PathRIR/) · [IEEE Xplore Paper](https://ieeexplore.ieee.org/document/11798062) · [arXiv Paper](https://arxiv.org/abs/2607.23293) · [BibTeX](#paper) · [Personal Page](https://shaohenry.github.io/)

[Installation](#installation) · [Quick start](#quick-start)

Official implementation and pretrained models for our IWAENC 2026 paper.

PathRIR is a fast room impulse response (RIR) simulator. It speeds up the high-order image source method (ISM) by pruning acoustically unimportant reflection paths. A lightweight Compensation-MLP then estimates the missing energy and restores it in the reverberation tail.

[Listen to the four speech and music demos](https://shaohenry.github.io/PathRIR/#demos) to compare PathRIR with Pyroomacoustics.

## Overview

* **Quick start:** If you only want to try PathRIR to generate RIRs, install the package and use the example below.
* **Training and evaluation:** The remaining scripts are for rebuilding the datasets, training the models, and reproducing the evaluation.
* **Pre-trained models:** The bundled checkpoints use a maximum reflection order of 10, an 8 kHz sampling rate, and 0.5-second RIRs.
* **Datasets:** Generated datasets are not included because the `.npz` files are large, but they can be recreated using the provided scripts.

## Repository contents

| Path                            | Description                                       |
| ------------------------------- | ------------------------------------------------- |
| `pathrir/`                      | Installable PathRIR package                       |
| `polygon_ism_engine.py`         | Incremental ISM engine for extruded polygon rooms |
| `build_ism_pruning_dataset.py`  | Dataset generation and pruning-label construction |
| `train_ism_pruning_mlp.py`      | Pruning-MLP training                              |
| `train_edc_compensation_mlp.py` | Compensation-MLP training                         |
| `evaluate_pathrir.py`           | Evaluation, timing, metrics, and RIR export       |
| `example_commands.txt`          | Data, training, and evaluation commands           |
| `checkpoints/`                  | Pretrained order-10 checkpoints                   |
| `data/`                         | Default dataset directory                         |
| `docs/`                         | Project webpage source files and demo assets      |

## Installation

PathRIR requires Python 3.9 or later. A GPU is optional.

### 1. Clone the repository

```bash
git clone https://github.com/ShaoHenry/PathRIR.git
cd PathRIR
```

### 2. Install dependencies

We recommend using a virtual environment. Choose one of the following installation options.

For pre-trained inference:

```bash
python -m pip install .
```

For dataset generation, training, evaluation, and WAV export:

```bash
python -m pip install ".[full]"
```

The evaluation scripts were tested with `pyroomacoustics==0.7.7`. If you need a CUDA-enabled build of PyTorch, install it before installing PathRIR.

## Quick start

The following example simulates RIRs for one sound source and two microphones in an irregular 3D room using the pre-trained models. Save the code as `example.py` in the repository root.

```python
from pathrir import PathRIR

simulator = PathRIR()

rir = simulator.simulate(
    corners=[
        [0.0, 0.0],
        [5.0, 0.0],
        [6.0, 3.0],
        [3.0, 5.0],
        [0.0, 4.0],
    ],
    height=3.0,
    absorption=0.3,
    source=[2.0, 2.0, 1.5],
    mics=[
        [3.0, 3.0, 1.2],
        [1.5, 3.2, 1.6],
    ],
    fs=8000,
    duration=0.5,
    max_order=10,
)

print(rir.shape)  # (2, 4000)
```

Run the example with:

```bash
python example.py
```

The expected output is `(2, 4000)`, corresponding to two microphones and 4,000 samples per microphone (8,000 Hz × 0.5 s).

### Room geometry and absorption

All coordinates and dimensions are measured in metres. `corners` defines the 2-D floor plan and may be listed clockwise or counterclockwise.

The `absorption` parameter accepts:

* A single value for all surfaces.
* One value per wall, with the mean wall absorption used for the floor and ceiling.
* One value per wall followed by separate values for the floor and ceiling.

### Late-tail compensation

* Set `compensate=False` returns the pruning-only RIR.
* Set `return_pruned=True` returns both `(compensated_rir, pruned_rir)`.

### Custom checkpoints

Custom checkpoints can be loaded with:

```python
simulator = PathRIR(
    pruning_ckpt="path/to/pruning_checkpoint.pt",
    compensation_ckpt="path/to/compensation_checkpoint.pt",
)
```

New checkpoints are recommended when the room distribution, sampling rate, RIR duration, or maximum reflection order differs from the bundled settings.

## Training and evaluation

See [example_commands.txt](example_commands.txt) for the complete command sequence. It covers:

1. dataset generation;
2. Pruning-MLP and Compensation-MLP training;
3. model evaluation; and
4. reflection-order evaluation from order 1 to 10.

| Task | Sections in `example_commands.txt` |
| --- | --- |
| Dataset generation | Section 1 |
| Pruning-MLP and Compensation-MLP training | Section 2 |
| Model evaluation | Section 3 |
| Evaluate reflection orders 1–10 | Section 4 |

### Practical tips

* **Memory usage:** High-order full-ISM simulation can require substantial memory and computation time. Test one room with one worker (`--num-configs 1 --num-workers 1`) before starting a full run.

* **Runtime measurement:** For timing comparisons, leave the machine otherwise idle, use at least three repeats, and add `--no-mem-profiling`.

* **WAV export:** Add `--save-rir-wavs` to export WAV files.

Results are saved as per-room metrics, summary tables, and JSON files.

## Paper

If you use this repository in your research, please cite:

```bibtex
@inproceedings{xu2026pathrir,
  author    = {Xu, Shaoheng and Sun, Chunyi and Zhang, Jihui Aimee and
               Bastine, Amy and Samarasinghe, Prasanga N. and
               Abhayapala, Thushara D.},
  title     = {{PathRIR}: Physics-Guided Acoustic Path Selection and
               Late-Tail Compensation for Fast Room Impulse Response Simulation},
  booktitle = {2026 19th International Workshop on Acoustic Signal Enhancement (IWAENC)},
  year      = {2026},
  pages     = {1--5},
  address   = {Cremona, Italy},
  publisher = {IEEE},
  doi       = {10.1109/IWAENC71538.2026.11798062}
}
```

**Links:**
* [Project webpage](https://shaohenry.github.io/PathRIR/)
* [IEEE Xplore paper](https://ieeexplore.ieee.org/document/11798062)
* [arXiv paper](https://arxiv.org/abs/2607.23293)
* [Personal academic website](https://shaohenry.github.io/)

## License

PathRIR is released under the MIT License. See [LICENSE](LICENSE).
