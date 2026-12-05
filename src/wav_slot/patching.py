"""Replace a frame-aligned PCM slot without rebuilding the RIFF container."""

import errno
import os
import stat
import tempfile
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import BinaryIO

from .riff import WaveInfo, inspect, open_wave, same_pcm

_BLOCK_BYTES = 1024 * 1024
_MISSING_LINK_SUPPORT = {
    getattr(errno, name)
    for name in ("ENOTSUP", "ENOSYS", "EOPNOTSUPP", "EPERM", "EXDEV")
    if hasattr(errno, name)
}


def _read(stream: BinaryIO, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise OSError("Unexpected end of file while processing WAV")
    return data


def _copy(source: BinaryIO, output: BinaryIO, size: int) -> None:
    while size:
        block = _read(source, min(size, _BLOCK_BYTES))
        output.write(block)
        size -= len(block)


def _slot_offsets(
    info: WaveInfo, start_frame: int | Decimal, end_frame: int | Decimal
) -> tuple[int, int, int, int]:
    if isinstance(start_frame, Decimal) and isinstance(end_frame, Decimal):
        if not all(time.is_finite() and time >= 0 for time in (start_frame, end_frame)):
            raise ValueError("Time boundaries must be finite and nonnegative")
        start_frame = int(
            (start_frame * info.sample_rate).to_integral_value(rounding=ROUND_HALF_UP)
        )
        end_frame = int(
            (end_frame * info.sample_rate).to_integral_value(rounding=ROUND_HALF_UP)
        )
    if not isinstance(start_frame, int) or not isinstance(end_frame, int):
        raise ValueError("Frame boundaries must be integers")
    if not 0 <= start_frame < end_frame <= info.frames:
        raise ValueError(f"Expected 0 <= start_frame < end_frame <= {info.frames}")
    frame_bytes = info.channels * info.sample_width
    return (
        start_frame,
        end_frame,
        info.data_offset + start_frame * frame_bytes,
        info.data_offset + end_frame * frame_bytes,
    )


def _snapshot(stat: os.stat_result) -> tuple[int, int, int, int, int]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _path_snapshot(path: Path) -> tuple[int, int, int, int, int] | None:
    try:
        return _snapshot(path.stat())
    except FileNotFoundError:
        return None


def _check_input(
    path: Path,
    stream: BinaryIO,
    original_handle: tuple[int, ...],
    original_path: tuple[int, ...],
) -> None:
    # Windows may report different file IDs or times for stat(path) and fstat().
    if (
        _snapshot(os.fstat(stream.fileno())) != original_handle
        or _path_snapshot(path) != original_path
    ):
        raise OSError(f"Input changed while processing WAV: {path}")


def _check_output(
    path: Path, source: tuple[int, ...], replacement: tuple[int, ...], force: bool
) -> tuple[int, ...] | None:
    target = _path_snapshot(path)
    if target is not None and target[:2] in (source[:2], replacement[:2]):
        raise ValueError("Output must be a different file from both inputs")
    try:
        entry = _snapshot(path.lstat())
    except FileNotFoundError:
        return None
    if not force:
        raise FileExistsError(errno.EEXIST, "Output already exists", path)
    return entry


def _publish_new(staged: Path, output: Path) -> None:
    try:
        os.link(staged, output)
        return
    except OSError as error:
        if error.errno not in _MISSING_LINK_SUPPORT and getattr(
            error, "winerror", None
        ) not in (1, 50, 1314):
            raise

    # Filesystems without hard links can still create an exclusive output.
    with staged.open("rb") as source:
        size = os.fstat(source.fileno()).st_size
        fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        created = None
        try:
            try:
                created = os.fstat(fd)
                with os.fdopen(fd, "wb", closefd=False) as result:
                    entry = output.lstat()
                    _copy(source, result, size)
                    result.flush()
                    if not stat.S_ISREG(entry.st_mode) or not os.path.samestat(
                        entry, output.lstat()
                    ):
                        raise OSError(f"Output changed while processing WAV: {output}")
            finally:
                os.close(fd)
        except BaseException:
            if created is not None and created.st_ino:
                try:
                    entry = output.lstat()
                    if stat.S_ISREG(entry.st_mode):
                        with open_wave(output) as current:
                            same_handle = os.path.samestat(
                                created, os.fstat(current.fileno())
                            )
                        if (
                            same_handle
                            and entry.st_ino
                            and os.path.samestat(entry, output.lstat())
                        ):
                            output.unlink(missing_ok=True)
                except (OSError, ValueError):
                    pass
            raise


def _blend(
    old: bytes,
    new: bytes,
    frame_bytes: int,
    sample_width: int,
    first_weight: int,
    weight_step: int,
    denominator: int,
) -> bytes:
    mixed = bytearray(len(new))
    signed = sample_width != 1
    weight = first_weight
    for frame in range(0, len(new), frame_bytes):
        for sample in range(frame, frame + frame_bytes, sample_width):
            end = sample + sample_width
            previous = int.from_bytes(old[sample:end], "little", signed=signed)
            inserted = int.from_bytes(new[sample:end], "little", signed=signed)
            numerator = previous * (denominator - weight) + inserted * weight
            value = (abs(numerator) + denominator // 2) // denominator
            if numerator < 0:
                value = -value
            mixed[sample:end] = value.to_bytes(sample_width, "little", signed=signed)
        weight += weight_step
    return mixed


def _write_slot(
    source: BinaryIO,
    replacement: BinaryIO,
    output: BinaryIO,
    info: WaveInfo,
    slot_frames: int,
    inserted_frames: int,
    fade_in: int,
    fade_out: int,
) -> None:
    frame_bytes = info.sample_width * info.channels
    block_frames = max(1, _BLOCK_BYTES // frame_bytes)
    silence_byte = b"\x80" if info.sample_width == 1 else b"\x00"
    fade_out_start = slot_frames - fade_out
    # Keep blocks on one side of each fade boundary so the middle is copied unchanged.
    frame = 0
    for section_end in (fade_in, fade_out_start, slot_frames):
        while frame < section_end:
            count = min(section_end - frame, block_frames)
            read_frames = min(count, max(0, inserted_frames - frame))
            new = _read(replacement, read_frames * frame_bytes)
            new += silence_byte * ((count - read_frames) * frame_bytes)
            size = count * frame_bytes
            if frame < fade_in:
                new = _blend(
                    _read(source, size),
                    new,
                    frame_bytes,
                    info.sample_width,
                    frame + 1,
                    1,
                    fade_in + 1,
                )
            elif frame >= fade_out_start:
                new = _blend(
                    _read(source, size),
                    new,
                    frame_bytes,
                    info.sample_width,
                    slot_frames - frame,
                    -1,
                    fade_out + 1,
                )
            else:
                source.seek(size, os.SEEK_CUR)
            output.write(new)
            frame += count


def patch(
    source: Path,
    replacement: Path,
    output: Path,
    start_frame: int | Decimal,
    end_frame: int | Decimal,
    *,
    fit: str = "exact",
    fade_frames: int = 0,
    force: bool = False,
) -> dict:
    """Replace a zero-based, end-exclusive slot given as frames or Decimal seconds."""
    if fit not in ("exact", "pad", "trim"):
        raise ValueError("fit must be exact, pad, or trim")
    if not isinstance(fade_frames, int) or fade_frames < 0:
        raise ValueError("fade_frames must be a nonnegative integer")

    source_path_stat = _snapshot(source.stat())
    replacement_path_stat = _snapshot(replacement.stat())
    with open_wave(source) as original, open_wave(replacement) as inserted:
        source_stat = _snapshot(os.fstat(original.fileno()))
        replacement_stat = _snapshot(os.fstat(inserted.fileno()))
        source_info = inspect(original)
        replacement_info = inspect(inserted)
        start_frame, end_frame, start, end = _slot_offsets(
            source_info, start_frame, end_frame
        )
        if not same_pcm(source_info, replacement_info):
            raise ValueError("Source and replacement must have the same PCM format")

        slot = end_frame - start_frame
        replacement_frames = replacement_info.frames
        if not replacement_frames:
            raise ValueError("Replacement WAV has no PCM frames")
        pad_frames = max(0, slot - replacement_frames)
        trim_frames = max(0, replacement_frames - slot)
        if (pad_frames and fit != "pad") or (trim_frames and fit != "trim"):
            raise ValueError(
                f"Replacement has {replacement_frames} frames for a {slot}-frame slot "
                f"with fit={fit}"
            )

        has_left = start_frame > 0
        has_right = end_frame < source_info.frames
        max_fade = slot // 2 if has_left and has_right else slot
        fade_in = min(fade_frames, max_fade) if has_left else 0
        fade_out = min(fade_frames, max_fade) if has_right else 0
        target_stat = _check_output(
            output, source_path_stat, replacement_path_stat, force
        )
        staging = tempfile.NamedTemporaryFile(dir=output.parent, delete=False)
        temp_path = Path(staging.name)
        try:
            with staging:
                original.seek(0)
                inserted.seek(replacement_info.data_offset)
                _copy(original, staging, start)
                _write_slot(
                    original,
                    inserted,
                    staging,
                    source_info,
                    slot,
                    min(slot, replacement_frames),
                    fade_in,
                    fade_out,
                )
                original.seek(end)
                _copy(original, staging, source_info.file_size - end)
                # Read afresh from the same handle. Filesystem timestamps can miss fast writes.
                outside = ((0, start), (end, source_info.file_size - end))
                with open(original.fileno(), "rb", closefd=False) as latest:
                    if any(
                        _compare_range(latest, staging, offset, length) is not None
                        for offset, length in outside
                    ):
                        raise OSError(f"Input changed while processing WAV: {source}")
            _check_input(source, original, source_stat, source_path_stat)
            _check_input(replacement, inserted, replacement_stat, replacement_path_stat)
            if (
                _check_output(output, source_path_stat, replacement_path_stat, force)
                != target_stat
            ):
                raise OSError(f"Output changed while processing WAV: {output}")
            if target_stat is not None:
                os.replace(temp_path, output)
            else:
                _publish_new(temp_path, output)
        finally:
            temp_path.unlink(missing_ok=True)

    return {
        "start_frame": start_frame,
        "end_frame": end_frame,
        "source_frames": source_info.frames,
        "replacement_frames": replacement_frames,
        "output_frames": source_info.frames,
        "slot_frames": slot,
        "file_bytes": source_info.file_size,
        "fit": fit,
        "pad_frames": pad_frames,
        "trim_frames": trim_frames,
        "fade_in_frames": fade_in,
        "fade_out_frames": fade_out,
    }


def _compare_range(
    source: BinaryIO, output: BinaryIO, start: int, size: int
) -> int | None:
    source.seek(start)
    output.seek(start)
    first_difference = None
    offset = start
    while size:
        length = min(size, _BLOCK_BYTES)
        left, right = _read(source, length), _read(output, length)
        if first_difference is None and left != right:
            first_difference = offset + next(
                index for index, (a, b) in enumerate(zip(left, right)) if a != b
            )
        offset += length
        size -= length
    return first_difference


def verify_outside(
    source: Path, output: Path, start_frame: int | Decimal, end_frame: int | Decimal
) -> dict:
    """Check all bytes outside the slot, including RIFF headers, padding, and metadata."""
    source_path_stat = _snapshot(source.stat())
    output_path_stat = _snapshot(output.stat())
    with open_wave(source) as original, open_wave(output) as result:
        source_stat = _snapshot(os.fstat(original.fileno()))
        output_stat = _snapshot(os.fstat(result.fileno()))
        source_info = inspect(original)
        output_info = inspect(result)
        _, _, start, end = _slot_offsets(source_info, start_frame, end_frame)
        same_layout = (
            source_info.file_size == output_info.file_size
            and source_info.data_offset == output_info.data_offset
            and source_info.data_size == output_info.data_size
            and source_info.frames == output_info.frames
        )
        prefix = suffix = 0
        difference = None
        if same_layout:
            prefix = start
            suffix = source_info.file_size - end
            difference = _compare_range(original, result, 0, prefix)
            suffix_difference = _compare_range(original, result, end, suffix)
            if difference is None:
                difference = suffix_difference
        _check_input(source, original, source_stat, source_path_stat)
        _check_input(output, result, output_stat, output_path_stat)

    return {
        "ok": same_layout and difference is None,
        "source_frames": source_info.frames,
        "output_frames": output_info.frames,
        "source_file_bytes": source_info.file_size,
        "output_file_bytes": output_info.file_size,
        "prefix_bytes": prefix,
        "suffix_bytes": suffix,
        "compared_outside_bytes": prefix + suffix,
        "first_difference_at": difference,
    }
