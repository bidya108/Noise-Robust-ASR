# 🎙️ Noise-Robust ASR — Wav2Vec2 + CTC

> End-to-end Automatic Speech Recognition fine-tuned on LibriSpeech · **4.15% WER on test set**

---

## Overview

This project implements a complete Automatic Speech Recognition (ASR) pipeline using a pretrained **Wav2Vec2** model fine-tuned with **Connectionist Temporal Classification (CTC)** loss. The system takes raw `.flac` audio, transcribes it using beam-search decoding, and is evaluated on LibriSpeech metadata splits.

The focus is on building a clean, production-ready ASR pipeline — with proper transcript normalization, efficient batching, gradient accumulation, checkpointing, and decoding via `pyctcdecode`.

---

## Results

| Split | Samples | WER     |
|-------|---------|---------|
| Train | 28,538  | —       |
| Dev   | 2,703   | 4.21%   |
| Test  | 2,620   | **4.15%** |

---

## Sample Predictions

```
REF: the streets were narrow and unpaved but very fairly clean
HYP: the streets were narrow and unpaved but very fairly clean

REF: each feature was finished eyelids eyelashes and ears being almost invariably perfect
HYP: each feature was finished eyelids eyelashes and ears being almost invariably perfect

REF: even in middle age they were still comely and the old grey haired women at their cottage doors had a dignity not to say majesty of their own
HYP: even in middle age they were still comely and the old great haired women at their cottage doors had a dignity not to say majesty of their own
```

---

## Features

- End-to-end ASR directly from raw waveforms
- Pretrained **Wav2Vec2-Base-960h** (Facebook AI) backbone
- CTC loss for sequence-to-sequence training
- Beam search decoding via **pyctcdecode**
- Warmup + Cosine Decay learning rate schedule
- Gradient accumulation for memory-efficient training
- Best/last checkpoint saving
- Transcript normalization pipeline

---

## Project Structure

```
noise_robust_asr/
├── datasets/
│   ├── meta_train_fullpath.txt
│   ├── meta_dev_fullpath.txt
│   └── meta_test_fullpath.txt
├── src/
│   ├── data/
│   │   └── dataset_wave.py
│   └── utils/
│       ├── metrics.py
│       └── text.py
├── artifacts/
│   └── checkpoints/        # not included in repo
├── train_w2v2.py
├── test_w2v2.py
├── requirements.txt
└── README.md
```

---

## Training Configuration

| Parameter            | Value                     |
|----------------------|---------------------------|
| Base Model           | WAV2VEC2_ASR_BASE_960H    |
| Loss                 | CTC                       |
| Optimizer            | AdamW                     |
| Learning Rate        | 2e-5                      |
| Scheduler            | Warmup + Cosine Decay     |
| Epochs               | Up to 25 (early stopping) |
| Batch Size           | 3                         |
| Gradient Accumulation| 6 steps                   |
| Max Audio Length     | 22 seconds                |
| Sample Rate          | 16 kHz (mono)             |

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/noise-robust-asr.git
cd noise-robust-asr
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip install torch torchaudio pyctcdecode numpy librosa soundfile
```

### 3. Download the dataset

This repo does not include audio data due to size. Download LibriSpeech from:

👉 https://www.openslr.org/12/

Place audio under `datasets/librispeech/` and generate the metadata files:

```
datasets/
├── meta_train_fullpath.txt
├── meta_dev_fullpath.txt
└── meta_test_fullpath.txt
```

Each file should follow this format:

```
/path/to/audio.flac|transcript text here
```

---

## Usage

### Train

```bash
python train_w2v2.py
```

### Evaluate

```bash
python test_w2v2.py
```

---

## Tech Stack

- [PyTorch](https://pytorch.org/)
- [Torchaudio](https://pytorch.org/audio/)
- [Wav2Vec2 (Hugging Face / Facebook AI)](https://huggingface.co/facebook/wav2vec2-base-960h)
- [pyctcdecode](https://github.com/kensho-technologies/pyctcdecode)
- [Librosa](https://librosa.org/)
- [SoundFile](https://pysoundfile.readthedocs.io/)

---

## Roadmap

- [ ] Integrate KenLM language model for improved beam search decoding
- [ ] Add noise augmentation (SpecAugment, background noise mixing)
- [ ] Evaluate on full test set with official LibriSpeech benchmark
- [ ] Real-time ASR demo using Streamlit or Flask
- [ ] Model export and deployment via API

---

## Author

Built as a deep learning speech recognition project — fine-tuning Wav2Vec2 with CTC loss for robust, accurate transcription on LibriSpeech.