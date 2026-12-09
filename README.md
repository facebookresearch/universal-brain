<div align="center">

# Universal Brain Model

### One foundation model for EEG, MEG, iEEG, fMRI and fNIRS

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b?style=flat-square)](https://github.com/facebookresearch/universal-brain/blob/main/paper/universal_brain_model.pdf)
[![Demo](https://img.shields.io/badge/Demo-aidemos.atmeta.com-1f6feb?style=flat-square)](https://aidemos.atmeta.com/universal-brain/)
[![Weights](https://img.shields.io/badge/%F0%9F%A4%97_Weights-Hugging_Face-ffcc4d?style=flat-square)](https://huggingface.co/facebook/universal-brain-base)
[![NeuralBench](https://img.shields.io/badge/Benchmark-NeuralBench-24292f?style=flat-square)](https://github.com/facebookresearch/neuroai/tree/main/neuralbench-repo)
[![Tutorials: Open in Colab](https://img.shields.io/badge/Tutorials-Open_in_Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)](#tutorials)

[![Python 3.12+](https://img.shields.io/badge/Python-3.12+-3776ab?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-2ea44f?style=flat-square)](https://github.com/facebookresearch/universal-brain/blob/main/LICENSE)
[![Weights: CC BY-NC 4.0](https://img.shields.io/badge/Weights-CC_BY--NC_4.0-lightgrey?style=flat-square)](https://creativecommons.org/licenses/by-nc/4.0/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json&style=flat-square)](https://github.com/astral-sh/ruff)

<img src="https://raw.githubusercontent.com/facebookresearch/universal-brain/main/assets/hero_paper.webp" alt="Universal Brain Model: one model for EEG, MEG, iEEG, fMRI and fNIRS, ranked first on each device's NeuralBench" width="100%">

<sub>One model for every device: recordings of the human brain from EEG, MEG, iEEG, fMRI and fNIRS (pretraining hours per device) are cut into tokens that one model reads, then adapted to the 74 tasks of NeuralBench, grouped by domain. <b>Benchmark:</b> mean over each device's tasks of each model's score relative to the best model of the task, Universal Brain Model (black) against every other model (colour), and its rank.</sub>

**[Demo](https://aidemos.atmeta.com/universal-brain/)** · **[Paper](https://github.com/facebookresearch/universal-brain/blob/main/paper/universal_brain_model.pdf)** · **[Weights](https://huggingface.co/facebook/universal-brain-base)**

[Tutorials](#tutorials) · [Installation](#installation) · [Quickstart](#embed-brain-recordings) · [NeuralBench](#evaluate-on-neuralbench) · [Pretraining](#pretraining) · [Citation](#citation)

</div>

## Highlights

- **One model, five devices.** A single transformer reads EEG, MEG, intracranial EEG, fMRI and
  fNIRS, each device through its own input layer, in one shared frame of space (MNI positions)
  and time (seconds).
- **Pretrained on more than 100k hours** of recordings from more than 35,000 individuals, by
  reconstructing masked brain signals and predicting what the person was perceiving (text,
  speech and sounds, images and videos).
- **First on every device.** On [NeuralBench](https://github.com/facebookresearch/neuroai/tree/main/neuralbench-repo)'s
  74 cognitive, physiological and clinical tasks, against 60 foundation and task-specific
  models, it obtains the highest overall score on each of the five device benchmarks, and is in
  the top three on 73% of the 132 scored task–device pairs.
- **Scales.** Its performance grows with model size and pretraining compute on all five devices,
  with a validation loss that follows a scaling law.

This repository, `universal-brain` (the code and weights of Universal Brain Model), holds
the code to load the released encoder and embed recordings; the
NeuralBench models of its encoders; and the pretraining recipe of the paper, with its
launcher.

## Model

| Model | Encoder | Parameters: encoder (with the input layers) | Pretraining | Weights |
|:--|:--|--:|:--|:--|
| **Universal Brain Model Large** | coming soon | coming soon | coming soon | coming soon |
| Universal Brain Model Base | 12 layers, width 768 | 85M (130M) | 90,000 steps, one-cycle: the paper's scaling grid | [🤗 facebook/universal-brain-base](https://huggingface.co/facebook/universal-brain-base) |
| Universal Brain Model Small | 12 layers, width 384 | 21M (66M) | as Base | [🤗 facebook/universal-brain-small](https://huggingface.co/facebook/universal-brain-small) |
| Universal Brain Model Tiny | 12 layers, width 192 | 5.3M (50M) | as Base | [🤗 facebook/universal-brain-tiny](https://huggingface.co/facebook/universal-brain-tiny) |
| Universal Brain Model XTiny | 6 layers, width 128 | 1.6M (46M) | as Base | [🤗 facebook/universal-brain-xtiny](https://huggingface.co/facebook/universal-brain-xtiny) |

Every size reads EEG, MEG, iEEG, fMRI and fNIRS, each through its own input layer (fMRI's has
44M parameters at every size), and was pretrained on the same data with the stimulus targets.
The weights are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
(non-commercial use).

## Tutorials

Notebooks that run on a CPU in a few minutes: `load_processor` prepares the recordings as
in pretraining, the frozen encoder of Universal Brain Model Tiny embeds them, and a linear decoder
reads its tokens.

| Notebook | Task | Data | |
|:--|:--|:--|:--|
| [`eeg_meg_decoding.ipynb`](https://github.com/facebookresearch/universal-brain/blob/main/tutorials/eeg_meg_decoding.ipynb) | which of 4 stimuli (tones, checkerboards; left, right) from 1 s of MEG, then of EEG | [MNE sample](https://mne.tools/stable/documentation/datasets.html#sample) (1.6 GB) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/facebookresearch/universal-brain/blob/main/tutorials/eeg_meg_decoding.ipynb) |
| [`ieeg_decoding.ipynb`](https://github.com/facebookresearch/universal-brain/blob/main/tutorials/ieeg_decoding.ipynb) | the grip force of the left hand, from each second of ECoG | [Merk et al., 2022](https://doi.org/10.7554/eLife.75126), one patient (33 MB) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/facebookresearch/universal-brain/blob/main/tutorials/ieeg_decoding.ipynb) |
| [`fnirs_decoding.ipynb`](https://github.com/facebookresearch/universal-brain/blob/main/tutorials/fnirs_decoding.ipynb) | whether each participant tapped their fingers, from fNIRS, by a model trained on the others | [MNE-NIRS finger tapping](https://github.com/rob-luke/BIDS-NIRS-Tapping), 5 participants (44 MB) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/facebookresearch/universal-brain/blob/main/tutorials/fnirs_decoding.ipynb) |
| [`fmri_decoding.ipynb`](https://github.com/facebookresearch/universal-brain/blob/main/tutorials/fmri_decoding.ipynb) | whether each image shows an animal, from 4 s of fMRI | [NOD](https://openneuro.org/datasets/ds004496), one participant's 6 runs (560 MB) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/facebookresearch/universal-brain/blob/main/tutorials/fmri_decoding.ipynb) |
| [`fmri_volumetric.ipynb`](https://github.com/facebookresearch/universal-brain/blob/main/tutorials/fmri_volumetric.ipynb) | child or adult, from the first seconds of fMRI volumes in MNI space, projected onto fs_LR with Connectome Workbench | [nilearn's development dataset](https://nilearn.github.io/stable/modules/generated/nilearn.datasets.fetch_development_fmri.html), 66 participants (400 MB) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/facebookresearch/universal-brain/blob/main/tutorials/fmri_volumetric.ipynb) |

## Installation

`universal-brain` needs Python 3.12 or later and builds on the
[neuroai](https://github.com/facebookresearch/neuroai) packages (NeuralSet, NeuralTrain,
NeuralFetch and NeuralBench), version 0.5.0, their December 2026 release (NeuralTrain with
`neuraltrain.pretrain`).

```bash
pip install universal-brain
```

or, to change the code:

```bash
git clone https://github.com/facebookresearch/universal-brain
cd universal-brain
pip install -e ".[dev]"
```

The weights download from the [Hugging Face Hub](https://huggingface.co/facebook/universal-brain-base) on first use, with no login.

## Embed brain recordings

`load_encoder` returns the encoder of one device, on CPU and in evaluation mode (move it
with `.to("cuda")`). It outputs one 768-dimensional token (Base, the default) per channel and time patch, which
you can average, or pool with a trained attention layer, for a decoder.

```python
import torch

from universal_brain import load_encoder

encoder = load_encoder(device="eeg")
x = torch.randn(2, 64, 1600)  # (batch, channels, samples): 8 s at 200 Hz, preprocessed as below
positions = 0.08 * torch.randn(2, 64, 3)  # (batch, channels, 3): positions in MNI305, metres
with torch.no_grad():
    tokens = encoder(x, channel_positions=positions)  # (batch, 64 channels x 16 patches, 768)
embedding = tokens.mean(dim=1)  # one vector per window, e.g. for a linear probe

fmri_encoder = load_encoder(device="fmri")
bold = torch.randn(2, 91282, 16)  # (batch, grayordinates, samples): 16 s at 1 Hz
with torch.no_grad():
    fmri_tokens = fmri_encoder(bold)  # (batch, 407 parcels x 8 patches, 768)
```

The same applies to `device="meg"`, `"ieeg"` and `"fnirs"`, with the channel descriptions
below. For iEEG and fNIRS, `channel_positions` can hold the 3D positions alone (iEEG: metres
× 4.348, as `load_processor` gives them); regions and types, where known, go in
`channel_regions` and `channel_types`.
`load_encoder(device=..., representation="registers")` returns the 4 register tokens
instead, and `load_encoder("hf://facebook/universal-brain-base", device=...)` a smaller size
(tokens of its width: 768 for Base).

`load_processor` prepares these inputs from a recording (a file MNE reads, an `mne.io.Raw`,
or for fMRI a CIFTI dtseries in fs_LR), preprocessed and described as in pretraining:

```python
from universal_brain import load_processor

processor = load_processor(device="meg")
inputs = processor("sample_audvis_raw.fif", starts=[10.0, 20.0], duration=8.0)  # s
with torch.no_grad():
    tokens = load_encoder(device="meg")(**inputs)  # inputs: x, channel_positions
```

<details>
<summary><b>Expected inputs</b>: the preprocessing of each device</summary>

<br>

Signals must be preprocessed as in pretraining, which `load_processor` does: it runs the
NeuralSet extractors of the model's `config.json`
(`brain_model_config.tokenizers.<device>`), summarized here.

| Device | Sampling | Filters | Scaling | Window | One token | Channel description |
|:--|:--|:--|:--|:--|:--|:--|
| EEG | 200 Hz | band-pass 0.1–75 Hz, notch 50 and 60 Hz | robust scaling per channel, clipped at ±20 | 8 s | 0.5 s of a channel | 3D position in MNI305, metres |
| MEG (magnetometers, gradiometers) | 200 Hz | as EEG | as EEG | 8 s | 0.5 s of a sensor | MNI305 position (3), direction (3), one-hot magnetometer / gradiometer (2) |
| iEEG (sEEG, ECoG, DBS) | 500 Hz | band-pass 0.1–200 Hz, notch 50 and 60 Hz | as EEG | 8 s | 0.5 s of a contact | 3D position in the head frame, metres × 4.348; region and type optional |
| fMRI | 1 Hz | detrended | z-scored per grayordinate | 16 s, from 5 s after the stimulus window | 2 s of a Glasser parcel (or subcortical structure) | none: the 91,282 fs_LR 32k CIFTI grayordinates, in standard order |
| fNIRS (each pair's HbO and HbR as consecutive channels) | 5 Hz | band-pass 0.01–0.5 Hz | robust scaling, clipped at ±5 | 16 s, from 5 s after the stimulus window | 2 s of a source–detector pair | MNI305 position of the pair's midpoint, metres; region and type optional; pairs closer than 15 mm dropped |
| Stimulus | 20 Hz | – | – | the brain window's | 50 ms | 5,120 features: Llama-3.2-3B (3,072), w2v-BERT 2.0 (1,024), DINOv2-large (1,024) |

</details>

## Evaluate on NeuralBench

NeuralBench ships the `universal_brain_<device>` models (`pip install neuralbench`, no need
for this package):

```bash
neuralbench eeg lite -m universal_brain_eeg -w frozen_no-agg_attentive lpft_no-agg_attentive
neuralbench fmri all -m universal_brain_fmri -w frozen_no-agg_attentive lpft_no-agg_attentive
```

They evaluate the released weights; `--checkpoint` names others: a revision
(`hf://facebook/universal-brain-base@<revision>`), a smaller size
(`hf://facebook/universal-brain-small`) or a local copy of the model, a
training run (its folder or a `.ckpt` file), or `none` for the same architecture with
random weights. NeuralBench caches results by the checkpoint's name, not its weights: pin a
revision to compare results across releases.

## Pretraining

The pretraining configs are in [`universal_brain/configs/`](https://github.com/facebookresearch/universal-brain/tree/main/universal_brain/configs):

| File | Content |
|:--|:--|
| `defaults.yaml` | what every run shares: model, masking, optimization, positional embeddings |
| `eeg.yaml`, `meg.yaml`, `ieeg.yaml`, `fmri.yaml`, `fnirs.yaml` | each device's preprocessing, tokenizer and datasets (`base`: the studies with stimuli; `extended`: all of them) |
| `stim.yaml` | the stimulus targets: text, audio and image features |
| `model_sizes.yaml` | `xtiny` to `huge` |
| `grids/` | the runs of the paper: `scaling` (the smaller released sizes), `ablations`, and `wsd` (the Large) |

[`universal_brain/launch.py`](https://github.com/facebookresearch/universal-brain/blob/main/universal_brain/launch.py) combines them into one run on any set
of devices, and submits it to Slurm:

```bash
python -m universal_brain.launch --devices eeg meg --size base --print  # show the config
python -m universal_brain.launch --devices eeg meg ieeg fmri fnirs --dataset extended \
    --size large --stim fused
python -m universal_brain.launch --grid scaling
python -m universal_brain.launch --devices fnirs data.batch_size=16  # KEY=VALUE overrides
```

The released model is the run of the `wsd` grid (a warmup-stable-decay schedule), continued
from its step-360,000 checkpoint with 36,000 steps of decay (396,000 steps in all; the launcher
counts training in passes of 3,000 steps, hence the checkpoint's file name and the flag's 12):

```bash
python -m universal_brain.launch --grid wsd
python -m universal_brain.launch --grid wsd \
    --cooldown <run folder>/epochs/epoch=119.ckpt --cooldown-epochs 12
```

When the trainings end, the launcher evaluates them on each device's NeuralBench Lite suite
(`--no-neuralbench` to skip; `--evaluate` to submit the evaluations of trained runs).

**Data.** Each pretraining dataset is read by a NeuralSet study class, which the public datasets
have in [NeuralFetch](https://github.com/facebookresearch/neuroai/tree/main/neuralfetch-repo)
(with their download). The configs list the datasets of the released checkpoints (version
0.1); a dataset whose study class is not installed is skipped with a warning, so a run uses
the datasets you have. Before pretraining, the test data of NeuralBench's primary datasets are removed from
every study: the test stimuli of each validated task's primary dataset, its test and validation participants,
and the same participants' recordings in other studies ([`universal_brain/neuralbench_holdout.py`](https://github.com/facebookresearch/universal-brain/blob/main/universal_brain/neuralbench_holdout.py)).

<details>
<summary><b>Settings</b>: folders, Slurm and W&B</summary>

<br>

Folders and Slurm placement come from environment variables
([`universal_brain/config_utils.py`](https://github.com/facebookresearch/universal-brain/blob/main/universal_brain/config_utils.py)):

| Variable | Default | Use |
|:--|:--|:--|
| `NEURALSET_STUDY_FOLDER` | `~/studies` | the datasets, one folder per study |
| `UNIVERSAL_BRAIN_DIR` | `~/universal-brain` | caches (`CACHE_DIR`: `cache/`) and runs (`SAVE_DIR`: `results/`) |
| `NEURALSET_PRESETS_CACHE_FOLDER` | NeuralSet's | the features of the preset extractors |
| `SLURM_PARTITION`, `SLURM_QOS`, `SLURM_ACCOUNT`, `SLURM_CONSTRAINT` | Slurm's | training jobs |
| `EXTRACTOR_PARTITION`, `EXTRACTOR_QOS` | the training jobs' | GPU feature extraction (stimulus features) |
| `CPU_PARTITION`, `CPU_QOS` | Slurm's | CPU jobs (brain signals, study timelines, NeuralBench launchers) |
| `WANDB_HOST`, `WANDB_ENTITY` | W&B's | logging |

</details>

## Repository layout

```
universal_brain/
├── checkpoints.py           # load_encoder (neuraltrain.pretrain.encoder)
├── processor.py             # load_processor: the encoder's inputs from a recording
├── launch.py                # pretraining runs and grids from configs/
├── configs/                 # pretraining configs (YAML)
├── config_utils.py          # YAML loader and tags, folders and Slurm settings
├── yaml_tags.py             # study tags of the configs
├── neuralbench_holdout.py   # NeuralBench test data removed from pretraining
└── transforms.py            # event transforms of the configs
tutorials/                   # tutorial notebooks
assets/                      # the figure at the top of this README
```

The tests sit beside the modules (`pytest universal_brain`).

## Citation

If you use Universal Brain Model, its code or its weights, please cite:

```bibtex
@misc{banville2026universal,
  title  = {{Universal Brain Model}: A unified architecture to scale with human brain activity},
  author = {Banville, Hubert and d'Ascoli, St{\'e}phane and Dahan, Simon and
            Gadonneix, Julien and Aristimunha, Bruno and Benchetrit, Yohann and
            Guetschel, Pierre and Rapin, J{\'e}r{\'e}my and Careil, Marl{\`e}ne and
            L{\'e}vy, Jarod and Panchavati, Saarang and Ratouchniak, Antoine and
            Evanson, Linnea and Zhang, Mingfang (Lucy) and Cascardi, Elisa and Begany, Katelyn and
            Brooks, Teon and Raugel, Josephine and Houhamdi, Sophia and Bel, Corentin and
            Santos Revilla, Andrea and Rommel, C{\'e}dric and Kowshik, Bhargav and
            Cobos {\'A}lvarez, Juan and Trinh Manh, Cuong and Nguyen, Quoc Duc and
            Bonnaire, Julie and Bourdillon, Pierre and Pallier, Christophe and
            Moreau, Thomas and Delorme, Arnaud and King, Jean-R{\'e}mi},
  year   = {2026},
  url    = {https://aidemos.atmeta.com/universal-brain/}
}
```

## License

The code is released under the [MIT license](https://github.com/facebookresearch/universal-brain/blob/main/LICENSE), and the weights of the four released sizes under
the [CC BY-NC 4.0 license](https://creativecommons.org/licenses/by-nc/4.0/) (see each
[model page](https://huggingface.co/facebook/universal-brain-base)).
