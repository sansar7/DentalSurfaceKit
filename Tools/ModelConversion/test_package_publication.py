# Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Synthetic package-publication regressions; no ML runtime or source data."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from package_publication import publish_package, remove_compiled_model


class PackagePublicationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cbct-package-publication-test-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.output = self.root / "Model.mlpackage"
        self.output.mkdir()
        (self.output / "verified.bin").write_bytes(b"previous verified model")

    @staticmethod
    def write(candidate):
        candidate.mkdir()
        (candidate / "new.bin").write_bytes(b"new candidate")

    def assert_original(self):
        self.assertEqual((self.output / "verified.bin").read_bytes(), b"previous verified model")
        self.assertEqual(list(self.root.iterdir()), [self.output])

    def test_writer_failure_preserves_existing_verified_package(self):
        def fail(candidate):
            self.write(candidate)
            raise OSError("simulated disk failure")
        with self.assertRaises(OSError):
            publish_package(self.output, write=fail, force=True)
        self.assert_original()

    def test_failed_parity_never_publishes_and_preserves_verified_package(self):
        def reject(candidate):
            self.assertNotEqual(candidate, self.output)
            self.assertTrue((candidate / "new.bin").exists())
            self.assertTrue((self.output / "verified.bin").exists())
            raise ValueError("synthetic parity rejection")
        with self.assertRaises(ValueError):
            publish_package(self.output, write=self.write, validate=reject, force=True)
        self.assert_original()

    def test_replacement_failure_rolls_back_verified_package(self):
        original_rename = Path.rename
        def fail_candidate(path, target):
            if path.name == self.output.name and path.parent != self.root:
                raise OSError("synthetic publish failure")
            return original_rename(path, target)
        with patch.object(Path, "rename", fail_candidate), self.assertRaises(OSError):
            publish_package(self.output, write=self.write, force=True)
        self.assert_original()

    def test_failed_parity_leaves_new_destination_unpublished(self):
        output = self.root / "New.mlpackage"
        def reject(candidate):
            self.assertTrue((candidate / "new.bin").exists())
            self.assertFalse(output.exists())
            raise ValueError("synthetic parity rejection")
        with self.assertRaises(ValueError):
            publish_package(output, write=self.write, validate=reject)
        self.assert_original()

    def test_failed_rollback_keeps_recoverable_original(self):
        original_rename = Path.rename
        def fail_publication_and_recovery(path, target):
            if path.parent != self.root and path.name in {self.output.name, "previous.mlpackage"}:
                raise OSError("synthetic filesystem failure")
            return original_rename(path, target)
        with patch.object(Path, "rename", fail_publication_and_recovery), self.assertRaisesRegex(
            RuntimeError, "previous output is preserved at"
        ):
            publish_package(self.output, write=self.write, force=True)
        backups = list(self.root.glob(".Model-staging-*/previous.mlpackage/verified.bin"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), b"previous verified model")

    def test_refuses_existing_destination_without_explicit_force(self):
        with self.assertRaises(FileExistsError):
            publish_package(self.output, write=lambda _: self.fail("writer must not run"))
        self.assert_original()

    def test_success_replaces_only_requested_destination_after_validation(self):
        neighbor = self.root / "unrelated.bin"
        neighbor.write_bytes(b"keep")
        validated = []
        def accept(candidate):
            validated.append(candidate)
            self.assertTrue((self.output / "verified.bin").exists())
        publish_package(self.output, write=self.write, validate=accept, force=True)
        self.assertEqual(len(validated), 1)
        self.assertEqual((self.output / "new.bin").read_bytes(), b"new candidate")
        self.assertFalse((self.output / "verified.bin").exists())
        self.assertEqual(neighbor.read_bytes(), b"keep")
        self.assertEqual(set(self.root.iterdir()), {self.output, neighbor})

    def test_symlink_destination_never_modifies_its_target(self):
        link = self.root / "Linked.mlpackage"
        link.symlink_to(self.output, target_is_directory=True)
        with self.assertRaises(ValueError):
            publish_package(link, write=self.write, force=True)
        self.assertTrue(link.is_symlink())
        self.assertEqual((self.output / "verified.bin").read_bytes(), b"previous verified model")


class CompiledModelRemovalTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cbct-compiled-model-test-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()

    def make_compiled(self, parent):
        compiled = parent / "model.mlmodelc"
        (compiled / "weights").mkdir(parents=True)
        (compiled / "weights" / "weight.bin").write_bytes(b"weights")
        return compiled

    def test_removes_the_compiled_model_and_its_empty_core_ml_folder(self):
        folder = self.root / "NSIRD_python_abc"
        compiled = self.make_compiled(folder)
        remove_compiled_model(str(compiled))
        self.assertFalse(compiled.exists())
        self.assertFalse(folder.exists())

    def test_keeps_a_parent_that_is_not_core_mls_or_not_empty(self):
        plain = self.root / "plain"
        compiled = self.make_compiled(plain)
        remove_compiled_model(compiled)
        self.assertFalse(compiled.exists())
        self.assertTrue(plain.is_dir())

        shared = self.root / "NSIRD_shared"
        compiled = self.make_compiled(shared)
        (shared / "other.txt").write_text("keep")
        remove_compiled_model(compiled)
        self.assertEqual([item.name for item in shared.iterdir()], ["other.txt"])

    def test_leaves_anything_that_is_not_a_compiled_model_directory(self):
        package = self.root / "Model.mlpackage"
        package.mkdir()
        remove_compiled_model(package)
        self.assertTrue(package.is_dir())

        target = self.make_compiled(self.root / "target")
        link = self.root / "link.mlmodelc"
        link.symlink_to(target, target_is_directory=True)
        remove_compiled_model(link)
        self.assertTrue((target / "weights" / "weight.bin").is_file())

        for nothing in (None, "", self.root / "missing.mlmodelc"):
            remove_compiled_model(nothing)


if __name__ == "__main__":
    unittest.main()
