# Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Converter destination and argument checks; no checkpoint, scan or network.

These checks use neither PyTorch nor Core ML Tools. Without the converter's
environment, the converter is loaded with empty stand-ins for the packages it
imports at the top, which these tests never call.
"""
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import dentalsegmentator_output_contract  # noqa: F401 - the real module, loaded before numpy is stood in for
import package_publication  # noqa: F401

HERE = Path(__file__).resolve().parent


def load_converter():
    try:
        import convert_dentalsegmentator
        return convert_dentalsegmentator
    except ImportError:
        pass
    torch = types.ModuleType("torch")
    torch.nn = types.ModuleType("torch.nn")
    torch.nn.Module = type("Module", (), {})
    coremltools = types.ModuleType("coremltools")
    proto = types.ModuleType("coremltools.proto")
    proto.FeatureTypes_pb2 = proto.Model_pb2 = types.ModuleType("pb2")
    coremltools.proto = proto
    unet = types.ModuleType("dynamic_network_architectures.architectures.unet")
    unet.PlainConvUNet = object
    stand_ins = {
        "torch": torch, "torch.nn": torch.nn, "numpy": types.ModuleType("numpy"),
        "coremltools": coremltools, "coremltools.proto": proto,
        "dynamic_network_architectures": types.ModuleType("dynamic_network_architectures"),
        "dynamic_network_architectures.architectures": types.ModuleType("dynamic_network_architectures.architectures"),
        "dynamic_network_architectures.architectures.unet": unet,
    }
    with patch.dict(sys.modules, stand_ins):
        spec = importlib.util.spec_from_file_location(
            "convert_dentalsegmentator_checks_under_test", HERE / "convert_dentalsegmentator.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


conversion = load_converter()


class ReachedArchiveCheck(Exception):
    """Raised in place of hashing the archive: the run got past the destination checks."""


class EarlyDestinationCheckTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.work = self.root / "work"

    def run_main(self, *extra):
        argv = ["convert_dentalsegmentator.py", "--archive", str(self.root / "a.zip"),
                "--work-directory", str(self.work), *extra]
        with patch.object(sys, "argv", argv), \
                patch.object(conversion, "verify_file", side_effect=ReachedArchiveCheck) as verify:
            try:
                conversion.main()
            finally:
                self.verify_calls = verify.call_count

    def assert_refused_before_any_work(self, error, message, *extra):
        with self.assertRaisesRegex(error, message):
            self.run_main(*extra)
        self.assertEqual(self.verify_calls, 0)
        self.assertFalse(self.work.exists())

    def test_output_without_package_suffix_fails_before_the_archive_is_read(self):
        self.assert_refused_before_any_work(
            ValueError, "must end in .mlpackage", "--output", str(self.root / "DentalSegmentator"))

    def test_existing_output_without_force_fails_before_the_archive_is_read(self):
        (self.root / "M.mlpackage").mkdir()
        self.assert_refused_before_any_work(
            FileExistsError, r"output already exists \(pass --force\)", "--output", str(self.root / "M.mlpackage"))

    def test_symlink_output_fails_before_the_archive_is_read(self):
        (self.root / "real.mlpackage").mkdir()
        (self.root / "M.mlpackage").symlink_to(self.root / "real.mlpackage")
        self.assert_refused_before_any_work(
            ValueError, "symbolic link", "--output", str(self.root / "M.mlpackage"), "--force")

    def test_trace_without_pt_suffix_fails_before_the_archive_is_read(self):
        self.assert_refused_before_any_work(
            ValueError, r"must end in \.pt", "--output", str(self.root / "M.mlpackage"),
            "--trace-output", str(self.root / "trace.bin"))

    def test_existing_trace_without_force_fails_before_the_archive_is_read(self):
        (self.root / "trace.pt").write_bytes(b"old")
        self.assert_refused_before_any_work(
            FileExistsError, r"output already exists \(pass --force\)", "--output", str(self.root / "M.mlpackage"),
            "--trace-output", str(self.root / "trace.pt"))

    def test_trace_directory_fails_before_the_archive_is_read_even_with_force(self):
        (self.root / "trace.pt").mkdir()
        self.assert_refused_before_any_work(
            ValueError, "must be a file", "--output", str(self.root / "M.mlpackage"),
            "--trace-output", str(self.root / "trace.pt"), "--force")

    def test_force_lets_existing_destinations_through_to_the_archive_check(self):
        (self.root / "M.mlpackage").mkdir()
        (self.root / "trace.pt").write_bytes(b"old")
        with self.assertRaises(ReachedArchiveCheck):
            self.run_main("--output", str(self.root / "M.mlpackage"),
                          "--trace-output", str(self.root / "trace.pt"), "--force")
        self.assertEqual((self.root / "trace.pt").read_bytes(), b"old")


class DicomArgumentTests(unittest.TestCase):
    def parse(self, *extra):
        argv = ["convert_dentalsegmentator.py", "--archive", "a.zip", "--output", "o.mlpackage", *extra]
        with patch.object(sys, "argv", argv):
            return conversion.parse_arguments()

    def test_dicom_series_with_skipped_runtime_validation_is_rejected(self):
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors), self.assertRaises(SystemExit) as raised:
            self.parse("--skip-runtime-validation", "--dicom-series", "scan")
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("--dicom-series needs runtime validation", errors.getvalue())

    def test_each_option_alone_is_accepted(self):
        self.assertTrue(self.parse("--skip-runtime-validation").skip_runtime_validation)
        self.assertEqual(self.parse("--dicom-series", "scan").dicom_series, Path("scan"))


class FakeTrace:
    def __init__(self, contents=b"new", fail=False):
        self.contents, self.fail = contents, fail

    def save(self, path):
        Path(path).write_bytes(self.contents[:1] if self.fail else self.contents)
        if self.fail:
            raise OSError("No space left on device")


class SaveTraceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.trace = self.root / "out" / "net.pt"

    def entries(self):
        return sorted(path.name for path in self.trace.parent.iterdir())

    def test_writes_a_new_trace_and_leaves_no_staging(self):
        conversion.save_trace(FakeTrace(), self.trace, force=False)
        self.assertEqual(self.trace.read_bytes(), b"new")
        self.assertEqual(self.entries(), ["net.pt"])

    def test_force_replaces_an_existing_trace_file(self):
        self.trace.parent.mkdir()
        self.trace.write_bytes(b"old")
        conversion.save_trace(FakeTrace(), self.trace, force=True)
        self.assertEqual(self.trace.read_bytes(), b"new")
        self.assertEqual(self.entries(), ["net.pt"])

    def test_existing_trace_needs_force(self):
        self.trace.parent.mkdir()
        self.trace.write_bytes(b"old")
        with self.assertRaisesRegex(FileExistsError, r"output already exists \(pass --force\)"):
            conversion.save_trace(FakeTrace(), self.trace, force=False)
        self.assertEqual(self.trace.read_bytes(), b"old")

    def test_failed_save_keeps_the_previous_trace(self):
        self.trace.parent.mkdir()
        self.trace.write_bytes(b"old")
        with self.assertRaisesRegex(OSError, "No space left"):
            conversion.save_trace(FakeTrace(fail=True), self.trace, force=True)
        self.assertEqual(self.trace.read_bytes(), b"old")
        self.assertEqual(self.entries(), ["net.pt"])

    def test_symlink_is_refused_and_its_target_untouched_even_with_force(self):
        target = self.root / "elsewhere.pt"
        target.write_bytes(b"other data")
        self.trace.parent.mkdir()
        self.trace.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            conversion.save_trace(FakeTrace(), self.trace, force=True)
        self.assertTrue(self.trace.is_symlink())
        self.assertEqual(target.read_bytes(), b"other data")

    def test_directory_is_refused_and_kept_even_with_force(self):
        self.trace.mkdir(parents=True)
        (self.trace / "keep.txt").write_bytes(b"keep")
        with self.assertRaisesRegex(ValueError, "must be a file"):
            conversion.save_trace(FakeTrace(), self.trace, force=True)
        self.assertEqual((self.trace / "keep.txt").read_bytes(), b"keep")
        self.assertEqual(self.entries(), ["net.pt"])


if __name__ == "__main__":
    unittest.main()
