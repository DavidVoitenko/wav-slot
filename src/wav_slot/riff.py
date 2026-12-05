"""Locate integer PCM samples inside a little-endian RIFF/WAVE file."""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from io import SEEK_END
from pathlib import Path
from struct import Struct
from typing import BinaryIO

_RIFF_HEADER = Struct("<4sI4s")
_CHUNK_HEADER = Struct("<4sI")
_FORMAT = Struct("<HHIIHH")
_EXTENSION_SIZE = Struct("<H")
_PCM_EXTENSION = Struct("<HI16s")
_PCM_SUBFORMAT = bytes.fromhex("01000000 0000 1000 8000 00aa00389b71")
_PCM_TAG = 0x0001
_EXTENSIBLE_TAG = 0xFFFE
_IMPLICIT_MASKS = {1: 0x4, 2: 0x3}


@dataclass(frozen=True, slots=True)
class WaveInfo:
    """RIFF byte spans and PCM format, with sample width expressed in bytes.

    ``channel_mask`` is None for classic PCM and zero for explicit direct-out.
    """

    file_size: int
    data_offset: int
    data_size: int
    frames: int
    channels: int
    sample_rate: int
    sample_width: int
    channel_mask: int | None


def open_wave(path: Path) -> BinaryIO:
    """Open a regular WAV path without blocking on a named pipe."""

    def open_regular(name: str, flags: int) -> int:
        descriptor = os.open(name, flags | getattr(os, "O_NONBLOCK", 0))
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise ValueError(f"WAV input must be a regular file: {path}")
            return descriptor
        except BaseException:
            os.close(descriptor)
            raise

    return open(path, "rb", opener=open_regular)


def _read_exact(stream: BinaryIO, size: int, field: str) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise ValueError(f"Truncated {field}.")
    return data


def _read_format(stream: BinaryIO, size: int) -> tuple[int, int, int, int | None]:
    if size < _FORMAT.size:
        raise ValueError("Truncated fmt chunk.")
    tag, channels, rate, byte_rate, alignment, bits = _FORMAT.unpack(
        _read_exact(stream, _FORMAT.size, "fmt chunk")
    )
    if tag not in {_PCM_TAG, _EXTENSIBLE_TAG}:
        raise ValueError("Only integer PCM WAV is supported.")
    if bits not in {8, 16, 24, 32}:
        raise ValueError("PCM sample width must be 8, 16, 24, or 32 bits.")
    if channels == 0 or rate == 0:
        raise ValueError("PCM channel count and sample rate must be positive.")
    sample_width = bits // 8
    if alignment != channels * sample_width:
        raise ValueError(
            "PCM block alignment does not match channels and sample width."
        )
    if byte_rate != rate * alignment:
        raise ValueError(
            "PCM byte rate does not match sample rate and block alignment."
        )

    extra_size = size - _FORMAT.size
    if tag == _PCM_TAG and extra_size == 0:
        return channels, rate, sample_width, None
    if extra_size < _EXTENSION_SIZE.size:
        raise ValueError("Truncated fmt extension size.")
    (extension_size,) = _EXTENSION_SIZE.unpack(
        _read_exact(stream, _EXTENSION_SIZE.size, "fmt extension size")
    )
    if extension_size != extra_size - _EXTENSION_SIZE.size:
        raise ValueError("fmt extension size does not match the chunk size.")
    if tag == _PCM_TAG:
        return channels, rate, sample_width, None

    if extension_size < _PCM_EXTENSION.size:
        raise ValueError("Truncated WAVE_FORMAT_EXTENSIBLE format.")
    valid_bits, mask, subformat = _PCM_EXTENSION.unpack(
        _read_exact(stream, _PCM_EXTENSION.size, "WAVE_FORMAT_EXTENSIBLE format")
    )
    if subformat != _PCM_SUBFORMAT:
        raise ValueError("WAVE_FORMAT_EXTENSIBLE SubFormat must be integer PCM.")
    if valid_bits != bits:
        raise ValueError("PCM valid bits must match the sample container width.")
    if mask and mask.bit_count() != channels:
        raise ValueError("PCM channel mask does not match the channel count.")
    return channels, rate, sample_width, mask


def _inspect(stream: BinaryIO) -> WaveInfo:
    file_size = stream.seek(0, SEEK_END)
    stream.seek(0)
    riff, riff_size, form = _RIFF_HEADER.unpack(
        _read_exact(stream, _RIFF_HEADER.size, "RIFF/WAVE header")
    )
    if riff != b"RIFF" or form != b"WAVE":
        raise ValueError("Only little-endian RIFF/WAVE files are supported.")
    if riff_size + 8 != file_size:
        raise ValueError("RIFF size does not match the file length.")

    offset = _RIFF_HEADER.size
    pcm = None
    data = None
    while offset < file_size:
        if file_size - offset < _CHUNK_HEADER.size:
            raise ValueError("Truncated RIFF chunk header.")
        stream.seek(offset)
        chunk_id, size = _CHUNK_HEADER.unpack(
            _read_exact(stream, _CHUNK_HEADER.size, "RIFF chunk header")
        )
        payload_offset = offset + _CHUNK_HEADER.size
        payload_end = payload_offset + size
        if payload_end > file_size:
            raise ValueError(
                f"RIFF chunk {chunk_id!r} extends beyond the declared file end."
            )

        if chunk_id == b"fmt ":
            if pcm is not None:
                raise ValueError("Duplicate fmt chunk.")
            pcm = _read_format(stream, size)
        elif chunk_id == b"data":
            if data is not None:
                raise ValueError("Duplicate data chunk.")
            if pcm is None:
                raise ValueError("The fmt chunk must precede the data chunk.")
            data = (payload_offset, size)

        offset = payload_end
        # A few PCM writers omit the pad on the very last odd payload. Accept
        # this only when that payload ends exactly at the declared RIFF end.
        if size % 2 and offset < file_size:
            offset += 1

    if pcm is None or data is None:
        raise ValueError("WAV requires one fmt chunk and one data chunk.")
    channels, rate, width, mask = pcm
    data_offset, data_size = data
    frames, remainder = divmod(data_size, channels * width)
    if remainder:
        raise ValueError("PCM data size is not a whole number of frames.")
    return WaveInfo(
        file_size, data_offset, data_size, frames, channels, rate, width, mask
    )


def inspect(stream: BinaryIO) -> WaveInfo:
    """Inspect an entire seekable WAV and restore the caller's stream position."""
    if not stream.seekable():
        raise ValueError("WAV inspection requires a seekable binary stream.")
    position = stream.tell()
    try:
        return _inspect(stream)
    finally:
        stream.seek(position)


def _speaker_mask(info: WaveInfo) -> int | None:
    if info.channel_mask is not None:
        return info.channel_mask
    return _IMPLICIT_MASKS.get(info.channels)


def same_pcm(left: WaveInfo, right: WaveInfo) -> bool:
    """Compare PCM formats, equating implicit mono/stereo with their standard masks."""
    return (
        left.channels == right.channels
        and left.sample_rate == right.sample_rate
        and left.sample_width == right.sample_width
        and _speaker_mask(left) == _speaker_mask(right)
    )
