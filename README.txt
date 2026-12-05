WAV SLOT
========

Download the wheel or source archive from the latest release.
  https://github.com/DavidVoitenko/wav-slot/releases/latest

Read the full guides in 15 languages.
  https://github.com/DavidVoitenko/wav-slot/tree/main/src/wav_slot/guides

Replace one interval in a PCM WAV without shifting the rest of the track.
WAV Slot copies the source container and keeps every byte outside the selected
sample frames. This is useful when dialogue, subtitles, or edit notes already
use the original audio timeline. A separate verify command compares the result
with the original.

Install and try
---------------
Requires Python 3.11 or later. No runtime dependencies. Run within a Python
virtual environment.
To install a downloaded wheel, use `python -m pip install ./FILE.whl`.
Replace FILE.whl with the downloaded filename.
The repository and source archive contain the example files.

  git clone https://github.com/DavidVoitenko/wav-slot.git
  cd wav-slot
  python -m pip install .
  python examples/make_demo.py demo
  wav-slot patch demo/master.wav demo/pickup.wav -o demo/final.wav --frames 12345 23456
  wav-slot verify demo/master.wav demo/final.wav --frames 12345 23456

The example changes one interval in a synthetic stereo WAV. The verification
shows that the frame count, file length, and bytes on both sides match.

Use your own WAVs
-----------------
A sample frame contains one sample for each channel. Intervals are zero-based
with an exclusive end. Use --frames START END for exact positions. You can use
--seconds START END for non-negative decimal seconds rounded to the nearest
sample frame, with ties rounded up. Run wav-slot info FILE to inspect a file.

Check the sample rate, channels and sample width of both inputs.

  wav-slot info demo/master.wav
  wav-slot info demo/pickup.wav

The supported container is little-endian RIFF/WAVE with uncompressed integer
PCM, 8, 16, 24 or 32 bits per sample. Replacement and master must match in
sample rate, channel count, sample width, and applicable channel layout.
The supported extensible PCM format uses all bits of the sample container.
RF64, floating-point, compressed formats, and automatic resampling are outside
this release's scope.

Keep the input files unchanged while patch or verify is running. Patch checks
the staged WAV against the master outside the slot before publishing it.

The default fit requires exactly as many replacement frames as the selected
interval. Use --fit pad to fill the end of a shorter replacement with silence,
or --fit trim to take the first frames of a longer replacement. Fades blend
against the old audio within the slot and can retain some old sound at the
edges. Use --fade-frames to request that blend. Fades are shortened when the
slot is too narrow and skipped at a physical file edge. The report lists the
applied lengths. Output is a new path by default. Use --force to replace an
existing output file. On a filesystem without hard links, a new destination
is created exclusively and copied from a staged result. Use that result after
the command exits successfully.

WAV Slot requests owner-only access for new files. On filesystems without
POSIX permissions, access depends on the system and mount settings.

Reports and verification
------------------------
The commands print JSON. The verify command checks file length, frame layout,
and exact bytes before and after the slot, including embedded metadata in
RIFF chunks that audio players may hide. WAV Slot copies that metadata as-is
to preserve the bytes outside the slot. Review metadata such as comments or
stored loudness measurements before sharing a patched WAV. Use playback to
review the replacement inside the slot. Exit status is 0 for success, 1 for a
verification mismatch, and 2 for an invalid command or input.

Run wav-slot guide ru for the Russian guide. Available languages are en, ru, uk,
es, pt, de, fr, it, pl, nl, sv, tr, hi, fil, id.
Run python -m unittest discover -s tests for offline tests.

Based on the author's workflow for replacing a line in a finished narration.
MIT license. Published by Davyd Voitenko.

The GitHub Actions python-source artifact is the distribution tarball. Its
filesystem ownership and timestamps are normalized before upload.
