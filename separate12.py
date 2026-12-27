#!/usr/bin/env python3
"""Split a song into 12 instrument groups with a cascade of open models.

Install (Python 3.10+, ffmpeg on PATH):
    pip install "audio-separator[gpu]"     # NVIDIA GPU
    pip install "audio-separator[cpu]"     # CPU only (slow)

Usage:
    python separate12.py song.mp3 -o stems
"""
import argparse
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from audio_separator.separator import Separator

# Model files are downloaded automatically on first use.
MODELS = {
    "vocals": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "karaoke": "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
    "band": "htdemucs_6s.yaml",
    "drums": "MDX23C-DrumSep-aufr33-jarredou.ckpt",
    "wind": "17_HP-Wind_Inst-UVR.pth",
}


def run(stage: str, source: Path, work: Path) -> dict[str, Path]:
    """Run one model and return {lowercase stem name: file path}."""
    print(f"\n=== {stage}: {MODELS[stage]} ===")
    out = work / stage
    out.mkdir()
    sep = Separator(output_dir=str(out), output_format="WAV",
                    normalization_threshold=1.0)
    sep.load_model(model_filename=MODELS[stage])

    stems = {}
    for name in sep.separate(str(source)):
        path = out / Path(name).name
        tags = re.findall(r"_\(([^)]+)\)", path.stem)
        if tags:
            stems[tags[-1].lower()] = path
    return stems


def pick(stems: dict[str, Path], name: str) -> Path:
    if name not in stems:
        raise RuntimeError(f"Expected stem '{name}', got: {sorted(stems)}")
    return stems[name]


def mix(paths: list[Path], destination: Path) -> Path:
    """Sum several stems into one file."""
    loaded = [sf.read(p, dtype="float32", always_2d=True) for p in paths]
    rate = loaded[0][1]
    total = np.zeros((max(len(a) for a, _ in loaded), 2), dtype="float32")
    for audio, _ in loaded:
        total[: len(audio)] += audio
    sf.write(destination, total, rate, subtype="FLOAT")
    return destination


def separate(song: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        source = work / f"mix{song.suffix}"
        shutil.copy(song, source)

        # 1. Vocals vs. instrumental
        first = run("vocals", source, work)
        vocals = shutil.copy(pick(first, "vocals"), work / "voc.wav")
        inst = shutil.copy(pick(first, "instrumental"), work / "inst.wav")

        # 2. Lead vs. backing vocals
        voices = run("karaoke", Path(vocals), work)

        # 3. Instrumental into drums, bass, guitar, piano, other
        band = run("band", Path(inst), work)
        drums = shutil.copy(pick(band, "drums"), work / "kit.wav")
        # Anything left in Demucs' "vocals" output belongs with "other"
        rest = mix([pick(band, "other"), pick(band, "vocals")], work / "rest.wav")

        # 4. Drum kit into its pieces
        kit = run("drums", Path(drums), work)

        # 5. Wind instruments out of "other"
        wind = run("wind", rest, work)
        wind_name = next((n for n in wind if not n.startswith("no ")
                          and ("wind" in n)), None)
        if wind_name is None:
            raise RuntimeError(f"No wind stem found, got: {sorted(wind)}")
        other_name = next(n for n in wind if n != wind_name)

        groups = {
            "01_lead_vocals": [pick(voices, "vocals")],
            "02_backing_vocals": [pick(voices, "instrumental")],
            "03_kick": [pick(kit, "kick")],
            "04_snare": [pick(kit, "snare")],
            "05_toms": [pick(kit, "toms")],
            "06_hihat": [pick(kit, "hh")],
            "07_cymbals": [pick(kit, "ride"), pick(kit, "crash")],
            "08_bass": [pick(band, "bass")],
            "09_guitar": [pick(band, "guitar")],
            "10_piano": [pick(band, "piano")],
            "11_wind": [wind[wind_name]],
            "12_other": [wind[other_name]],
        }
        for name, parts in groups.items():
            mix(parts, out_dir / f"{name}.wav")

    print(f"\nDone. 12 stems saved in {out_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("song", type=Path, help="input audio file")
    parser.add_argument("-o", "--output", type=Path, default=Path("stems"))
    args = parser.parse_args()
    if not args.song.is_file():
        parser.error(f"file not found: {args.song}")
    separate(args.song, args.output / args.song.stem)
