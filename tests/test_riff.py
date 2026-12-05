import wave
from dataclasses import FrozenInstanceError, replace
from io import BytesIO
from struct import pack
from unittest import TestCase

from wav_slot.riff import WaveInfo, inspect, same_pcm


def _chunk(name: bytes, payload: bytes, *, pad: bool = True) -> bytes:
    padding = b"\x00" if pad and len(payload) % 2 else b""
    return pack("<4sI", name, len(payload)) + payload + padding


def _riff(*chunks: bytes) -> bytes:
    body = b"WAVE" + b"".join(chunks)
    return pack("<4sI", b"RIFF", len(body)) + body


def _pcm_format(
    *,
    tag: int = 1,
    channels: int = 1,
    rate: int = 48_000,
    bits: int = 16,
    alignment: int | None = None,
    byte_rate: int | None = None,
) -> bytes:
    if alignment is None:
        alignment = channels * (bits // 8)
    if byte_rate is None:
        byte_rate = rate * alignment
    return pack("<HHIIHH", tag, channels, rate, byte_rate, alignment, bits)


def _extensible_format(
    *,
    channels: int = 2,
    bits: int = 24,
    valid_bits: int | None = None,
    mask: int = 3,
    subformat: int = 1,
) -> bytes:
    return _pcm_format(tag=0xFFFE, channels=channels, bits=bits) + pack(
        "<HHIIHH8s",
        22,
        bits if valid_bits is None else valid_bits,
        mask,
        subformat,
        0,
        0x0010,
        b"\x80\x00\x00\xaa\x00\x38\x9b\x71",
    )


def _wav(fmt: bytes, pcm: bytes = b"") -> BytesIO:
    return BytesIO(_riff(_chunk(b"fmt ", fmt), _chunk(b"data", pcm)))


class WaveInspectionTests(TestCase):
    def test_reads_classic_pcm_widths_in_bytes(self):
        for width in (1, 2, 3, 4):
            with self.subTest(width=width):
                pcm = b"\x80" * (2 * width * 3)
                stream = _wav(_pcm_format(channels=2, bits=width * 8), pcm)
                self.assertEqual(
                    inspect(stream),
                    WaveInfo(44 + len(pcm), 44, len(pcm), 3, 2, 48_000, width, None),
                )

    def test_preserves_stream_position_and_returns_frozen_info(self):
        stream = _wav(_pcm_format(), b"\x03\x09")
        stream.seek(5)
        info = inspect(stream)
        self.assertEqual(stream.tell(), 5)
        with self.assertRaises(FrozenInstanceError):
            info.frames = 0

    def test_skips_broadcast_and_trailing_metadata_to_find_interleaved_pcm(self):
        format_chunk = _chunk(b"fmt ", _pcm_format(channels=2))
        bext = _chunk(b"bext", bytes(602))
        junk = _chunk(b"JUNK", b"abc")
        pcm = b"\x01\x00\x12\xff\x02\x00\x34\xff"
        trailing = _chunk(b"LIST", b"INFO" + _chunk(b"INAM", b"Synthetic\0"))
        contents = _riff(bext, format_chunk, junk, _chunk(b"data", pcm), trailing)
        format_offset = 12 + len(bext)
        junk_offset = format_offset + len(format_chunk)
        pcm_offset = junk_offset + len(junk) + 8
        reads = {
            0: 12,
            12: 8,
            format_offset: 8,
            format_offset + 8: 16,
            junk_offset: 8,
            pcm_offset - 8: 8,
            pcm_offset + len(pcm): 8,
        }

        class NoPayloadReads(BytesIO):
            def read(self, size=-1):
                position = self.tell()
                if size != reads.get(position):
                    raise AssertionError(f"Unexpected read at offset {position}")
                return super().read(size)

        info = inspect(NoPayloadReads(contents))
        self.assertEqual(
            info, WaveInfo(len(contents), pcm_offset, 8, 2, 2, 48_000, 2, None)
        )
        self.assertEqual(
            contents[info.data_offset : info.data_offset + info.data_size], pcm
        )

    def test_accepts_odd_final_pcm_with_and_without_padding(self):
        padded = _wav(_pcm_format(bits=8), b"\x80\x7f\x81")
        from_writer = BytesIO()
        with wave.open(from_writer, "wb") as writer:
            writer.setparams((1, 1, 48_000, 0, "NONE", "not compressed"))
            writer.writeframes(b"\x80\x7f\x81")
        self.assertEqual(inspect(padded).data_size, 3)
        self.assertEqual(inspect(from_writer).data_size, 3)
        self.assertEqual(inspect(from_writer).frames, 3)
        with self.assertRaisesRegex(ValueError, "RIFF size"):
            inspect(BytesIO(padded.getvalue()[:-1]))

    def test_steps_over_padded_odd_pcm_to_read_the_next_header(self):
        contents = _riff(
            _chunk(b"fmt ", _pcm_format(bits=8)),
            _chunk(b"data", b"\x80"),
            _chunk(b"JUNK", b"next"),
        )
        self.assertEqual(inspect(BytesIO(contents)).frames, 1)

    def test_does_not_accept_missing_padding_before_another_chunk(self):
        contents = _riff(
            _chunk(b"fmt ", _pcm_format(bits=8)),
            _chunk(b"data", b"\x80", pad=False),
            _chunk(b"JUNK", b"next"),
        )
        with self.assertRaisesRegex(ValueError, "beyond the declared file end"):
            inspect(BytesIO(contents))

    def test_reads_empty_pcm_and_classic_pcm_with_zero_extension(self):
        info = inspect(_wav(_pcm_format() + b"\x00\x00"))
        self.assertEqual((info.frames, info.data_size), (0, 0))
        self.assertEqual(info.data_offset, 46)

    def test_reads_extended_pcm_and_explicit_direct_out(self):
        for mask in (0x003F, 0):
            with self.subTest(mask=mask):
                info = inspect(
                    _wav(_extensible_format(channels=6, mask=mask), bytes(36))
                )
                self.assertEqual(info, WaveInfo(104, 68, 36, 2, 6, 48_000, 3, mask))

    def test_same_pcm_validates_sample_parameters_and_speaker_order(self):
        left = inspect(_wav(_pcm_format(channels=2, bits=24)))
        self.assertTrue(same_pcm(left, inspect(_wav(_extensible_format()))))
        mono = inspect(_wav(_pcm_format(bits=24)))
        self.assertTrue(
            same_pcm(mono, inspect(_wav(_extensible_format(channels=1, mask=4))))
        )
        for right in (
            inspect(_wav(_extensible_format(mask=0))),
            inspect(_wav(_extensible_format(mask=0b101))),
            replace(left, sample_rate=44_100),
            replace(left, sample_width=2),
            replace(left, channels=1),
        ):
            with self.subTest(right=right):
                self.assertFalse(same_pcm(left, right))

    def test_rejects_bad_containers_and_chunk_lengths(self):
        valid = _wav(_pcm_format(), b"\x10\x20").getvalue()
        for data, message in (
            (b"RIFF", "Truncated RIFF/WAVE"),
            (b"RF64" + valid[4:], "little-endian RIFF/WAVE"),
            (b"RIFX" + valid[4:], "little-endian RIFF/WAVE"),
            (valid[:-1], "RIFF size"),
            (valid + b"extra", "RIFF size"),
            (_riff(b"LIST"), "Truncated RIFF chunk header"),
            (_riff(pack("<4sI", b"data", 0xFFFFFFFF)), "beyond the declared file end"),
        ):
            with self.subTest(message=message):
                stream = BytesIO(data)
                stream.seek(2)
                with self.assertRaisesRegex(ValueError, message):
                    inspect(stream)
                self.assertEqual(stream.tell(), 2)

    def test_rejects_missing_duplicate_or_misordered_pcm_chunks(self):
        fmt = _chunk(b"fmt ", _pcm_format())
        data = _chunk(b"data", b"")
        for contents, message in (
            (_riff(fmt), "requires one"),
            (_riff(fmt, data, fmt), "Duplicate fmt"),
            (_riff(fmt, data, data), "Duplicate data"),
            (_riff(data, fmt), "must precede"),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                inspect(BytesIO(contents))

    def test_rejects_non_pcm_or_inconsistent_format_fields(self):
        for fmt, message in (
            (_pcm_format(tag=3, bits=32), "integer PCM"),
            (_pcm_format(tag=2), "integer PCM"),
            (_pcm_format(channels=0), "positive"),
            (_pcm_format(rate=0), "positive"),
            (_pcm_format(bits=20), "sample width"),
            (_pcm_format(channels=2, alignment=2), "block alignment"),
            (_pcm_format(byte_rate=42), "byte rate"),
            (_pcm_format()[:-1], "Truncated fmt"),
            (_pcm_format() + b"\x01", "Truncated fmt extension size"),
            (_pcm_format() + b"\x01\x00", "extension size"),
            (_extensible_format()[:-4], "extension size"),
            (_extensible_format(valid_bits=20), "valid bits"),
            (_extensible_format(mask=1), "channel mask"),
            (_extensible_format(subformat=3), "SubFormat"),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                inspect(_wav(fmt))

    def test_rejects_pcm_with_partial_frame(self):
        with self.assertRaisesRegex(ValueError, "whole number of frames"):
            inspect(_wav(_pcm_format(channels=2, bits=24), bytes(7)))
