# 12-Stem Song Separator

Splits a song into 12 instrument groups by chaining pretrained models with
[audio-separator](https://github.com/nomadkaraoke/python-audio-separator).

**Stems:** lead vocals, backing vocals, kick, snare, toms, hi-hat, cymbals,
bass, guitar, piano, wind, other.

## Setup

Tested on Windows with Python 3.12, PyTorch 2.6.0 (CUDA 12.4) and an NVIDIA GPU.
FFmpeg must be on your PATH.

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip uninstall -y onnxruntime onnxruntime-gpu
pip install onnxruntime-gpu==1.20.2
```

The last two commands pin an ONNX Runtime version that works with CUDA 12.4.

## Usage

```bash
python separate12.py song.mp3 -o stems
```

Results are saved in `stems/<song name>/`. Models download on the first run.

## Limitations

Each model works on the previous one's output, so artifacts add up. Instruments
missing from a song give near-silent stems.

The pretrained models belong to their respective authors. Check their terms
before redistributing them or using them commercially.
