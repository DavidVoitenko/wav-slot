import errno
import os
import stat
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch as mock

from wav_slot import patching
from wav_slot.patching import patch, verify_outside
from wav_slot.riff import inspect


def _chunk(tag, payload, padding=b"\x00"):
    return (
        tag + struct.pack("<I", len(payload)) + payload + padding * (len(payload) % 2)
    )


def _wav(data, *, rate=48000, width=2, channels=2, metadata=False):
    frame_bytes = width * channels
    pcm = struct.pack(
        "<HHIIHH", 1, channels, rate, rate * frame_bytes, frame_bytes, width * 8
    )
    chunks = _chunk(b"fmt ", pcm)
    if metadata:
        chunks += _chunk(b"JUNK", b"before!", b"\x9a")
    chunks += _chunk(b"data", data, b"\x7e")
    if metadata:
        chunks += _chunk(b"LIST", b"INFO", b"\x81") + _chunk(b"JUNK", b"after", b"\x82")
    return b"RIFF" + struct.pack("<I", len(chunks) + 4) + b"WAVE" + chunks


def _samples(values, width):
    return b"".join(
        value.to_bytes(width, "little", signed=width != 1) for value in values
    )


_real_fstat = os.fstat


def _different_handle_stat(fd):
    info = _real_fstat(fd)
    return SimpleNamespace(
        st_dev=info.st_dev + 1,
        st_ino=info.st_ino + 1,
        st_mode=info.st_mode,
        st_size=info.st_size,
        st_mtime_ns=info.st_mtime_ns,
        st_ctime_ns=info.st_ctime_ns + 1,
    )


class PatchTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.source = self.directory / "source.wav"
        self.replacement = self.directory / "replacement.wav"
        self.output = self.directory / "result.wav"

    def data_offset(self):
        with self.source.open("rb") as stream:
            return inspect(stream).data_offset

    def test_exact_stereo_at_odd_frame_with_metadata(self):
        values = list(range(48))
        inserted = _samples([-12, 12, -34, 34, -56, 56], 2)
        original = _wav(_samples(values, 2), metadata=True)
        self.source.write_bytes(original)
        self.replacement.write_bytes(_wav(inserted, metadata=True))

        with mock("wav_slot.patching._BLOCK_BYTES", 13):
            report = patch(self.source, self.replacement, self.output, 5, 8)
            verified = verify_outside(self.source, self.output, 5, 8)

        start = self.data_offset() + 5 * 4
        end = self.data_offset() + 8 * 4
        self.assertEqual(
            self.output.read_bytes(), original[:start] + inserted + original[end:]
        )
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(report["output_frames"], 24)
        self.assertEqual(report["file_bytes"], len(original))
        self.assertTrue(verified["ok"])
        self.assertEqual(verified["prefix_bytes"], start)
        self.assertEqual(verified["suffix_bytes"], len(original) - end)
        self.assertEqual(
            verified["compared_outside_bytes"], len(original) - len(inserted)
        )

    def test_pad_u8_uses_midpoint_and_preserves_original_data_padding(self):
        original = _wav(b"\x01\x02\x03\x04\x05", width=1, channels=1, metadata=True)
        self.source.write_bytes(original)
        self.replacement.write_bytes(_wav(b"\x44", width=1, channels=1))
        report = patch(self.source, self.replacement, self.output, 2, 5, fit="pad")

        offset = self.data_offset()
        expected = original[:offset] + b"\x01\x02\x44\x80\x80" + original[offset + 5 :]
        self.assertEqual(self.output.read_bytes(), expected)
        self.assertEqual(report["pad_frames"], 2)
        self.assertEqual(report["trim_frames"], 0)
        self.assertTrue(verify_outside(self.source, self.output, 2, 5)["ok"])

    def test_trim_uses_first_complete_replacement_frames(self):
        self.source.write_bytes(_wav(bytes(24)))
        self.replacement.write_bytes(_wav(bytes(range(16))))
        report = patch(self.source, self.replacement, self.output, 1, 3, fit="trim")

        offset = self.data_offset()
        self.assertEqual(
            self.output.read_bytes()[offset : offset + 24],
            bytes(4) + bytes(range(8)) + bytes(12),
        )
        self.assertEqual(report["trim_frames"], 2)
        self.assertEqual(report["pad_frames"], 0)

    def test_fit_does_not_silently_pad_or_trim(self):
        self.source.write_bytes(_wav(bytes(24)))
        for size, fit in [
            (4, "exact"),
            (4, "trim"),
            (12, "exact"),
            (12, "pad"),
            (0, "pad"),
        ]:
            with self.subTest(size=size, fit=fit):
                self.replacement.write_bytes(_wav(bytes(size)))
                with self.assertRaises(ValueError):
                    patch(self.source, self.replacement, self.output, 1, 3, fit=fit)
                self.assertFalse(self.output.exists())

    def test_fades_are_channel_aligned_clamped_and_in_slot_at_all_widths(self):
        for width in (1, 2, 3, 4):
            with self.subTest(width=width):
                center = 128 if width == 1 else 0
                amplitude = 90 if width == 1 else 90 << (width * 8 - 8)
                old = _samples([center, center], width)
                new = _samples([center - amplitude, center + amplitude], width)
                self.source.write_bytes(_wav(old * 9, width=width))
                self.replacement.write_bytes(_wav(new * 5, width=width))

                with mock("wav_slot.patching._BLOCK_BYTES", width * 2):
                    report = patch(
                        self.source,
                        self.replacement,
                        self.output,
                        2,
                        7,
                        fade_frames=8,
                        force=True,
                    )
                self.assertEqual(
                    (report["fade_in_frames"], report["fade_out_frames"]), (2, 2)
                )
                blended_samples = []
                for portion in (1, 2, 3, 2, 1):
                    deviation = amplitude * portion // 3
                    blended_samples.extend((center - deviation, center + deviation))
                middle = _samples(blended_samples, width)
                self.assertEqual(
                    self.output.read_bytes(),
                    _wav(old * 2 + middle + old * 2, width=width),
                )
                self.assertTrue(verify_outside(self.source, self.output, 2, 7)["ok"])

    def test_no_fade_at_the_physical_file_ends(self):
        old = _samples([0, 0], 2)
        new = _samples([60, -60], 2)
        half = _samples([30, -30], 2)
        self.source.write_bytes(_wav(old * 4))
        self.replacement.write_bytes(_wav(new * 2))
        for start, end, expected_fades, data in (
            (0, 2, (0, 1), new + half + old * 2),
            (2, 4, (1, 0), old * 2 + half + new),
        ):
            with self.subTest(start=start):
                report = patch(
                    self.source,
                    self.replacement,
                    self.output,
                    start,
                    end,
                    fade_frames=1,
                    force=True,
                )
                self.assertEqual(self.output.read_bytes(), _wav(data))
                self.assertEqual(
                    (report["fade_in_frames"], report["fade_out_frames"]),
                    expected_fades,
                )

        self.replacement.write_bytes(_wav(new * 4))
        report = patch(
            self.source, self.replacement, self.output, 0, 4, fade_frames=99, force=True
        )
        self.assertEqual(self.output.read_bytes(), _wav(new * 4))
        self.assertEqual((report["fade_in_frames"], report["fade_out_frames"]), (0, 0))

    def test_bad_range_format_and_truncation_do_not_touch_existing_output(self):
        self.source.write_bytes(_wav(bytes(24)))
        self.replacement.write_bytes(_wav(bytes(8)))
        self.output.write_bytes(b"existing output")
        for start, end in [(-1, 1), (2, 2), (3, 2), (5, 7), (0.25, 2)]:
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                patch(
                    self.source, self.replacement, self.output, start, end, force=True
                )
        for wav in (
            _wav(bytes(8), rate=44100),
            _wav(bytes(4), channels=1),
            _wav(bytes(16), width=4),
            _wav(bytes(8))[:-1],
        ):
            with self.subTest(wav=wav):
                self.replacement.write_bytes(wav)
                with self.assertRaises(ValueError):
                    patch(self.source, self.replacement, self.output, 1, 3, force=True)
                self.assertEqual(self.output.read_bytes(), b"existing output")

    def test_existing_output_requires_force_and_input_aliases_are_rejected(self):
        source_data = _wav(bytes(24))
        replacement_data = _wav(bytes(8))
        self.source.write_bytes(source_data)
        self.replacement.write_bytes(replacement_data)
        self.output.write_bytes(b"existing output")
        with self.assertRaises(FileExistsError):
            patch(self.source, self.replacement, self.output, 1, 3)
        self.assertEqual(self.output.read_bytes(), b"existing output")
        patch(self.source, self.replacement, self.output, 1, 3, force=True)
        self.assertEqual(self.output.read_bytes(), source_data)

        symlink = self.directory / "symlink.wav"
        symlink.symlink_to(self.source)
        hardlink = self.directory / "hardlink.wav"
        os.link(self.replacement, hardlink)
        for alias in (self.source, self.replacement, symlink, hardlink):
            with (
                self.subTest(alias=alias),
                self.assertRaisesRegex(ValueError, "different file"),
            ):
                patch(self.source, self.replacement, alias, 1, 3, force=True)
        self.assertEqual(self.source.read_bytes(), source_data)
        self.assertEqual(self.replacement.read_bytes(), replacement_data)

    def test_input_changed_mid_copy_leaves_existing_output_and_no_temp_file(self):
        self.source.write_bytes(_wav(bytes(24), metadata=True))
        self.replacement.write_bytes(_wav(bytes(8)))
        self.output.write_bytes(b"existing output")
        real_write_slot = patching._write_slot

        def write_and_mutate(*args):
            real_write_slot(*args)
            with self.source.open("r+b") as stream:
                stream.seek(-2, os.SEEK_END)
                stream.write(b"x")
            changed = self.source.stat()
            os.utime(
                self.source,
                ns=(changed.st_atime_ns, changed.st_mtime_ns + 2_000_000_000),
            )

        with mock("wav_slot.patching._write_slot", side_effect=write_and_mutate):
            with self.assertRaisesRegex(OSError, "Input changed"):
                patch(self.source, self.replacement, self.output, 1, 3, force=True)
        self.assertEqual(self.output.read_bytes(), b"existing output")
        self.assertCountEqual(
            self.directory.iterdir(), [self.source, self.replacement, self.output]
        )

    def test_patch_rejects_staged_differences_even_when_timestamps_do_not_change(self):
        original = _wav(bytes(24), metadata=True)
        self.source.write_bytes(original)
        self.replacement.write_bytes(_wav(bytes(8)))
        self.output.write_bytes(b"existing output")
        real_copy = patching._copy

        def copy_and_mutate(source, output, size):
            real_copy(source, output, size)
            if source.tell() == len(original):
                with self.source.open("r+b") as writer:
                    writer.seek(changed_byte)
                    writer.write(b"x")

        def coarse_snapshot(info):
            return info.st_dev, info.st_ino, info.st_size, 0, 0

        for changed_byte in (self.data_offset(), len(original) - 2):
            with self.subTest(changed_byte=changed_byte):
                self.source.write_bytes(original)
                with (
                    mock("wav_slot.patching._copy", side_effect=copy_and_mutate),
                    mock("wav_slot.patching._snapshot", side_effect=coarse_snapshot),
                ):
                    with self.assertRaisesRegex(OSError, "Input changed"):
                        patch(
                            self.source, self.replacement, self.output, 1, 3, force=True
                        )
                self.assertEqual(self.output.read_bytes(), b"existing output")
                self.assertCountEqual(
                    self.directory.iterdir(), [self.source, self.replacement, self.output]
                )

    def test_patch_and_verify_when_handle_and_path_statistics_differ(self):
        self.source.write_bytes(_wav(bytes(24)))
        self.replacement.write_bytes(_wav(bytes(range(8))))
        with mock("wav_slot.patching.os.fstat", side_effect=_different_handle_stat):
            with self.assertRaisesRegex(ValueError, "different file"):
                patch(self.source, self.replacement, self.source, 1, 3, force=True)
            patch(self.source, self.replacement, self.output, 1, 3)
            self.assertTrue(verify_outside(self.source, self.output, 1, 3)["ok"])

    def test_exclusive_copy_when_filesystem_does_not_support_hard_links(self):
        source_data = _wav(bytes(24))
        replacement_data = _wav(bytes(range(8)))
        self.source.write_bytes(source_data)
        self.replacement.write_bytes(replacement_data)
        no_hardlinks = OSError(errno.ENOTSUP, "hard links unsupported")
        for force in (False, True):
            with self.subTest(force=force):
                if force:
                    self.output.write_bytes(b"existing output")
                with mock(
                    "wav_slot.patching.os.link", side_effect=no_hardlinks
                ) as link:
                    previous_umask = os.umask(0o022)
                    try:
                        patch(
                            self.source, self.replacement, self.output, 1, 3, force=force
                        )
                    finally:
                        os.umask(previous_umask)
                if os.name == "posix":
                    self.assertEqual(stat.S_IMODE(self.output.stat().st_mode), 0o600)
                self.assertEqual(link.call_count, int(not force))
                offset = self.data_offset() + 4
                self.assertEqual(
                    self.output.read_bytes()[offset : offset + 8], bytes(range(8))
                )
                self.assertTrue(verify_outside(self.source, self.output, 1, 3)["ok"])
                self.output.unlink()

    def test_exclusive_copy_preserves_concurrently_created_output(self):
        self.source.write_bytes(_wav(bytes(24)))
        self.replacement.write_bytes(_wav(bytes(8)))

        def claim_output(staged, output):
            output.write_bytes(b"another writer")
            raise OSError(errno.ENOTSUP, "hard links unsupported")

        for force in (False, True):
            with self.subTest(force=force):
                with mock("wav_slot.patching.os.link", side_effect=claim_output):
                    with self.assertRaises(FileExistsError):
                        patch(
                            self.source, self.replacement, self.output, 1, 3, force=force
                        )
                self.assertEqual(self.output.read_bytes(), b"another writer")
                self.assertCountEqual(
                    self.directory.iterdir(), [self.source, self.replacement, self.output]
                )
                self.output.unlink()

    @unittest.skipIf(os.name == "nt", "requires removing an open file")
    def test_exclusive_copy_detects_replaced_output_before_reporting_success(self):
        self.source.write_bytes(_wav(bytes(24)))
        self.replacement.write_bytes(_wav(bytes(8)))
        real_copy = patching._copy

        def copy_and_replace(source, output, size):
            if Path(source.name) not in (self.source, self.replacement):
                self.output.unlink()
                self.output.write_bytes(b"another writer")
            real_copy(source, output, size)

        with (
            mock("wav_slot.patching.os.link", side_effect=OSError(errno.ENOTSUP, "")),
            mock("wav_slot.patching._copy", side_effect=copy_and_replace),
        ):
            with self.assertRaisesRegex(OSError, "Output changed"):
                patch(self.source, self.replacement, self.output, 1, 3)
        self.assertEqual(self.output.read_bytes(), b"another writer")
        self.assertCountEqual(
            self.directory.iterdir(), [self.source, self.replacement, self.output]
        )

    def test_failed_exclusive_copy_cleans_up_its_own_partial_output(self):
        self.source.write_bytes(_wav(bytes(24)))
        self.replacement.write_bytes(_wav(bytes(8)))
        real_copy = patching._copy

        def fail_final_copy(source, output, size):
            if Path(source.name) not in (self.source, self.replacement):
                output.write(b"incomplete")
                raise OSError(errno.ENOSPC, "disk full")
            real_copy(source, output, size)

        no_hardlinks = OSError(errno.ENOTSUP, "hard links unsupported")
        with (
            mock("wav_slot.patching.os.link", side_effect=no_hardlinks),
            mock("wav_slot.patching.os.fstat", side_effect=_different_handle_stat),
            mock("wav_slot.patching._copy", side_effect=fail_final_copy),
        ):
            with self.assertRaisesRegex(OSError, "disk full"):
                patch(self.source, self.replacement, self.output, 1, 3)
        self.assertCountEqual(self.directory.iterdir(), [self.source, self.replacement])

    def test_failed_output_stream_creation_closes_descriptor_and_removes_file(self):
        self.source.write_bytes(_wav(bytes(24)))
        self.replacement.write_bytes(_wav(bytes(8)))

        with (
            mock("wav_slot.patching.os.link", side_effect=OSError(errno.ENOTSUP, "")),
            mock(
                "wav_slot.patching.os.fdopen",
                side_effect=OSError(errno.EMFILE, "cannot create stream"),
            ) as fdopen,
            self.assertRaisesRegex(OSError, "cannot create stream"),
        ):
            patch(self.source, self.replacement, self.output, 1, 3)

        fd = fdopen.call_args.args[0]
        with self.assertRaises(OSError) as error:
            os.fstat(fd)
        self.assertEqual(error.exception.errno, errno.EBADF)
        self.assertCountEqual(self.directory.iterdir(), [self.source, self.replacement])

    def test_verify_detects_external_edit_even_in_a_trailing_metadata_chunk(self):
        source_data = _wav(bytes(24), metadata=True)
        self.source.write_bytes(source_data)
        self.output.write_bytes(source_data[:-2] + b"!" + source_data[-1:])
        with mock("wav_slot.patching._BLOCK_BYTES", 11):
            report = verify_outside(self.source, self.output, 1, 3)
        self.assertFalse(report["ok"])
        self.assertEqual(report["first_difference_at"], len(source_data) - 2)
        self.assertEqual(report["compared_outside_bytes"], len(source_data) - 8)

    def test_verify_compares_fmt_bytes_for_valid_wavs_with_same_layout(self):
        self.source.write_bytes(_wav(bytes(24)))
        self.output.write_bytes(_wav(bytes(24), rate=44100))
        report = verify_outside(self.source, self.output, 1, 3)
        self.assertFalse(report["ok"])
        self.assertEqual(report["first_difference_at"], 24)
        self.assertEqual(
            report["compared_outside_bytes"], len(self.source.read_bytes()) - 8
        )

    def test_verify_reports_valid_wavs_with_different_lengths_as_mismatches(self):
        self.source.write_bytes(_wav(bytes(24)))
        self.output.write_bytes(_wav(bytes(16)))
        report = verify_outside(self.source, self.output, 1, 5)
        self.assertFalse(report["ok"])
        self.assertEqual((report["source_frames"], report["output_frames"]), (6, 4))
        self.assertEqual(report["compared_outside_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
