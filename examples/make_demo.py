"""Write synthetic stereo RIFF/WAV fixtures for the quick-start example."""

import argparse
import math
import struct
import wave
from pathlib import Path

RATE = 48_000
FRAMES = 48_000
START, END = 12_345, 23_456


def _tone(path: Path, frames: int, frequencies: tuple[int, int]) -> None:
    data = b"".join(
        struct.pack(
            "<hh",
            *(
                round(12_000 * math.sin(math.tau * frequency * i / RATE))
                for frequency in frequencies
            ),
        )
        for i in range(frames)
    )
    with wave.open(str(path), "wb") as handle:
        handle.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
        handle.writeframes(data)


def generate(root: Path) -> None:
    root.mkdir(exist_ok=True, parents=True)
    master = root / "master.wav"
    _tone(master, FRAMES, (207, 321))
    _tone(root / "pickup.wav", END - START, (480, 623))
    # A WAV metadata chunk demonstrates that the output preserves container bytes.
    data = master.read_bytes()
    tool = b"WAV Slot\0"
    metadata = b"INFOISFT" + struct.pack("<I", len(tool)) + tool + b"\0"
    extra = b"LIST" + struct.pack("<I", len(metadata)) + metadata
    master.write_bytes(
        data[:4]
        + struct.pack("<I", len(data) - 8 + len(extra))
        + data[8:36]
        + extra
        + data[36:]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    generate(parser.parse_args().directory)
