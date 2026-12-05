import io
import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch as mock

from wav_slot.cli import main
from wav_slot.patching import patch, verify_outside
from wav_slot.riff import inspect

LANGUAGES = "en ru uk es pt de fr it pl nl sv tr hi fil id".split()
SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "make_demo.py"


class CliTests(unittest.TestCase):
    def run_command(self, *args):
        with redirect_stdout(io.StringIO()) as output:
            status = main([str(arg) for arg in args])
        return status, output.getvalue()

    def test_example_proves_byte_equality_outside_the_requested_window(self):
        with tempfile.TemporaryDirectory(prefix="wav-slot-Пример ") as directory:
            root = Path(directory)
            runpy.run_path(str(SAMPLE))["generate"](root)
            master, pickup, output = (
                root / name for name in ("master.wav", "pickup.wav", "final.wav")
            )
            flags = ("--frames", 12_345, 23_456)
            code, report = self.run_command(
                "patch", master, pickup, "-o", output, *flags
            )
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(report)["output_frames"], 48_000)
            with master.open("rb") as handle:
                offset = inspect(handle).data_offset
            source_bytes, delivered = master.read_bytes(), output.read_bytes()
            self.assertEqual(len(source_bytes), len(delivered))
            left, right = offset + 12_345 * 4, offset + 23_456 * 4
            self.assertEqual(source_bytes[:left], delivered[:left])
            self.assertEqual(source_bytes[right:], delivered[right:])
            self.assertNotEqual(source_bytes[left:right], delivered[left:right])
            code, report = self.run_command("verify", master, output, *flags)
            self.assertEqual(code, 0)
            self.assertTrue(json.loads(report)["ok"])
            with output.open("r+b") as handle:
                handle.seek(offset)
                original = handle.read(1)
                handle.seek(offset)
                handle.write(bytes([original[0] ^ 1]))
            code, report = self.run_command("verify", master, output, *flags)
            self.assertEqual(code, 1)
            self.assertFalse(json.loads(report)["ok"])

    def test_decimal_seconds_use_the_master_sample_rate(self):
        with tempfile.TemporaryDirectory(prefix="wav-slot-") as directory:
            root = Path(directory)
            runpy.run_path(str(SAMPLE))["generate"](root)
            code, report = self.run_command(
                "patch",
                root / "master.wav",
                root / "pickup.wav",
                "-o",
                root / "final.wav",
                "--seconds",
                "0.2571875",
                "0.488666667",
            )
            self.assertEqual(code, 0)
            self.assertEqual(
                (json.loads(report)["start_frame"], json.loads(report)["end_frame"]),
                (12_345, 23_456),
            )

    def test_seconds_are_resolved_against_the_source_used_by_each_command(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, replacement, output = (
                root / name for name in ("source.wav", "replacement.wav", "output.wav")
            )

            def write_wav(path, rate, samples):
                with wave.open(str(path), "wb") as writer:
                    writer.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                    writer.writeframes(samples)

            def switch_to_actual_source(command):
                def run(*args, **kwargs):
                    write_wav(source, 16_000, bytes(16))
                    return command(*args, **kwargs)

                return run

            write_wav(source, 8_000, bytes(16))
            write_wav(replacement, 16_000, b"\x01\x00" * 4)
            seconds = ("--seconds", "0.000125", "0.000375")
            with mock("wav_slot.cli.patch", side_effect=switch_to_actual_source(patch)):
                code, report = self.run_command(
                    "patch", source, replacement, "-o", output, "--fit", "trim", *seconds
                )
            self.assertEqual(code, 0)
            report = json.loads(report)
            self.assertEqual((report["start_frame"], report["end_frame"]), (2, 6))
            self.assertEqual(report["trim_frames"], 0)

            write_wav(source, 8_000, bytes(16))
            with mock(
                "wav_slot.cli.verify_outside",
                side_effect=switch_to_actual_source(verify_outside),
            ):
                code, report = self.run_command("verify", source, output, *seconds)
            self.assertEqual(code, 0)
            self.assertTrue(json.loads(report)["ok"])

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires POSIX named pipes")
    def test_named_pipe_input_fails_without_waiting_for_a_writer(self):
        with tempfile.TemporaryDirectory() as directory:
            pipe = Path(directory) / "input.wav"
            os.mkfifo(pipe)
            result = subprocess.run(
                [sys.executable, "-m", "wav_slot", "info", str(pipe)],
                capture_output=True,
                text=True,
                timeout=5,
            )
        self.assertEqual(result.returncode, 2)
        self.assertIn("regular file", result.stderr)

    def test_all_guides_use_the_shipped_commands(self):
        for language in LANGUAGES:
            with self.subTest(language=language):
                code, text = self.run_command("guide", language)
                self.assertEqual(code, 0)
                self.assertIn(
                    "wav-slot verify demo/master.wav demo/final.wav --frames 12345 23456",
                    text,
                )
