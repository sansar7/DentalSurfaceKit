# Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Synthetic DentalSegmentator output-contract checks; no checkpoint or source data.

The contract tests need only NumPy. The converter-wiring tests also need the
pinned PyTorch/Core ML Tools environment and are skipped without it.
"""
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover - depends on the interpreter
    raise unittest.SkipTest("NumPy is required for output-contract tests")

import dentalsegmentator_output_contract as oc

try:
    import torch
    import convert_dentalsegmentator as conversion
except ImportError:  # pragma: no cover - depends on the interpreter
    torch = None
    conversion = None


class OutputContractTests(unittest.TestCase):
    def test_labels_contract_keeps_legacy_package_text_and_metadata(self):
        labels = oc.contract_for("labels")
        self.assertEqual(labels.output_name, "labels")
        self.assertEqual(labels.output_dtype, "int32")
        self.assertEqual(labels.output_shape, (1, 128, 160, 112))
        # These literals are the exact strings of earlier labels conversions;
        # changing them would change a labels conversion's specification bytes.
        self.assertEqual(
            labels.license_modification,
            "rank-5-safe normalization, mixed precision, hard-label output",
        )
        self.assertEqual(
            labels.short_description, "DentalSegmentator v100 fold-0 label map for dental CBCT."
        )
        self.assertEqual(
            labels.output_description, "Winning class ID 0 through 5, shape 1x128x160x112."
        )
        self.assertEqual(dict(labels.extra_metadata), {})

    def test_logits_contract_declares_raw_float16_logits(self):
        logits = oc.contract_for("logits")
        self.assertEqual(logits.output_name, "logits")
        self.assertEqual(logits.output_dtype, "float16")
        self.assertEqual(logits.output_shape, (1, 6, 128, 160, 112))
        self.assertEqual(
            dict(logits.extra_metadata),
            {"com.dentalcbct.model.output_contract": "logits-v1"},
        )
        self.assertIn("no softmax or argmax", logits.output_description)

    def test_unknown_kind_is_rejected(self):
        with self.assertRaises(ValueError):
            oc.contract_for("probabilities")

    def test_contract_detection_requires_consistent_outputs_and_metadata(self):
        key = oc.OUTPUT_CONTRACT_METADATA_KEY
        self.assertIs(oc.contract_from_description(["labels"], {}), oc.LABELS_CONTRACT)
        self.assertIs(
            oc.contract_from_description(["logits"], {key: "logits-v1"}), oc.LOGITS_CONTRACT
        )
        for names, metadata in (
            (["logits"], {}),
            (["logits"], {key: "logits-v2"}),
            (["labels"], {key: "logits-v1"}),
            (["labels", "logits"], {key: "logits-v1"}),
            ([], {}),
        ):
            with self.subTest(names=names, metadata=metadata), self.assertRaises(ValueError):
                oc.contract_from_description(names, metadata)

    def test_labels_from_logits_resolves_ties_to_lowest_class(self):
        logits = np.zeros((1, 6, 1, 1, 3), dtype=np.float16)
        logits[0, 4, 0, 0, 1] = 2
        logits[0, 2, 0, 0, 2] = 1
        logits[0, 5, 0, 0, 2] = 1
        labels = oc.labels_from_logits(logits)
        self.assertEqual(labels.dtype, np.int32)
        self.assertEqual(labels.tolist(), [[[[0, 4, 2]]]])

    def test_declared_output_must_match_contract_shape_and_type(self):
        oc.validate_declared_output(oc.LABELS_CONTRACT, [1, 128, 160, 112], "INT32")
        oc.validate_declared_output(oc.LOGITS_CONTRACT, [1, 6, 128, 160, 112], "FLOAT16")
        for contract, shape, data_type in (
            (oc.LABELS_CONTRACT, [128, 160, 112], "INT32"),
            (oc.LABELS_CONTRACT, [1, 128, 160, 112], "FLOAT16"),
            (oc.LOGITS_CONTRACT, [1, 6, 128, 160, 112], "FLOAT32"),
            (oc.LOGITS_CONTRACT, [1, 6, 160, 128, 112], "FLOAT16"),
        ):
            with self.subTest(kind=contract.kind, shape=shape, data_type=data_type):
                with self.assertRaises(ValueError):
                    oc.validate_declared_output(contract, shape, data_type)

    def test_validate_logits_rejects_shape_dtype_and_non_finite_values(self):
        valid = np.zeros(oc.LOGITS_OUTPUT_SHAPE, dtype=np.float16)
        valid[0, 2, 3, 4, 5] = 1.5
        oc.validate_logits(valid)
        # Core ML Tools may return Float16 outputs widened to Float32.
        oc.validate_logits(valid.astype(np.float32))
        with self.assertRaises(ValueError):
            oc.validate_logits(valid[:, :5])
        with self.assertRaises(ValueError):
            oc.validate_logits(valid.astype(np.int32))
        widened = valid.astype(np.float32)
        widened[0, 1, 2, 3, 4] = 0.1  # not representable in Float16
        with self.assertRaises(ValueError):
            oc.validate_logits(widened)
        valid[0, 3, 1, 2, 3] = np.inf
        with self.assertRaises(ValueError):
            oc.validate_logits(valid)

    def test_logit_statistics_are_zero_for_identical_logits(self):
        reference = np.random.default_rng(7).normal(size=(1, 6, 2, 3, 4)).astype(np.float32)
        statistics = oc.logit_error_statistics(reference, reference.copy())
        self.assertEqual(statistics["logit_max_abs_diff"], 0)
        self.assertEqual(statistics["probability_max_abs_diff"], 0)
        self.assertEqual(statistics["argmax_disagreements"], 0)
        self.assertIsNone(statistics["max_reference_margin_at_disagreement"])

    def test_logit_statistics_attribute_disagreements_to_low_margin_voxels(self):
        reference = np.zeros((1, 6, 1, 1, 4), dtype=np.float32)
        reference[0, 1, 0, 0, :] = 5  # clear class-1 winner everywhere
        reference[0, 2, 0, 0, 0] = 4.95  # voxel 0: ambiguous 1 vs 2 (margin 0.05)
        reference[0, 3, 0, 0, 1] = 4.0  # voxel 1: confident (margin 1.0)
        candidate = reference.copy()
        candidate[0, 2, 0, 0, 0] = 5.05  # flips the ambiguous voxel only
        statistics = oc.logit_error_statistics(reference, candidate)
        self.assertEqual(statistics["argmax_disagreements"], 1)
        self.assertEqual(statistics["disagreements_with_low_reference_margin"], 1)
        self.assertEqual(statistics["reference_low_margin_voxels"], 1)
        self.assertAlmostEqual(statistics["reference_low_margin_fraction"], 0.25)
        self.assertAlmostEqual(statistics["logit_max_abs_diff"], 0.1, places=5)
        self.assertAlmostEqual(statistics["max_reference_margin_at_disagreement"], 0.05, places=5)
        self.assertGreater(statistics["probability_max_abs_diff"], 0)
        self.assertLess(statistics["probability_max_abs_diff"], 0.05)

    def test_logit_statistics_reject_mismatched_shapes(self):
        with self.assertRaises(ValueError):
            oc.logit_error_statistics(np.zeros((1, 6, 2, 2, 2)), np.zeros((1, 6, 2, 2, 3)))
        with self.assertRaises(ValueError):
            oc.logit_error_statistics(np.zeros((1, 5, 2, 2, 2)), np.zeros((1, 5, 2, 2, 2)))


@unittest.skipIf(conversion is None, "requires the pinned PyTorch/Core ML Tools environment")
class ConverterWiringTests(unittest.TestCase):
    def parse(self, *extra):
        argv = ["convert_dentalsegmentator.py", "--archive", "a.zip", "--output", "o.mlpackage", *extra]
        with patch.object(sys, "argv", argv):
            return conversion.parse_arguments()

    def test_output_kind_defaults_to_logits_contract(self):
        self.assertEqual(self.parse().output_kind, "logits")
        self.assertEqual(self.parse("--output-kind", "labels").output_kind, "labels")
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            self.parse("--output-kind", "softmax")

    def test_wrappers_return_labels_or_unchanged_raw_logits(self):
        self.assertEqual(set(conversion.WRAPPERS), set(oc.OUTPUT_KINDS))
        logits = torch.randn(1, 6, 2, 3, 4)
        network = torch.nn.Identity()
        with torch.inference_mode():
            raw = conversion.WRAPPERS["logits"](network)(logits)
            labels = conversion.WRAPPERS["labels"](network)(logits)
        self.assertTrue(torch.equal(raw, logits))
        self.assertEqual(labels.dtype, torch.int32)
        self.assertTrue(torch.equal(labels, torch.argmax(logits, dim=1).to(torch.int32)))

    def test_logits_metrics_report_label_parity_and_reject_non_float16_values(self):
        reference = np.random.default_rng(11).normal(size=oc.LOGITS_OUTPUT_SHAPE).astype(np.float32)
        candidate = reference.astype(np.float16)
        for returned in (candidate, candidate.astype(np.float32)):
            metrics = conversion.logits_prediction_metrics(reference, returned)
            self.assertGreaterEqual(metrics["label_agreement"], 0.999)
            self.assertIn("logits", metrics)
            self.assertLess(metrics["logits"]["logit_max_abs_diff"], 0.01)
        with self.assertRaises(ValueError):
            conversion.logits_prediction_metrics(reference, reference)

    def write_package(self, root, name, output, metadata, spec_path="com.apple.CoreML/model.mlmodel"):
        """A minimal package holding only a declared interface (no program)."""
        from coremltools.proto import FeatureTypes_pb2, Model_pb2

        spec = Model_pb2.Model()
        spec.specificationVersion = 9
        feature = spec.description.output.add()
        feature.name = output[0]
        feature.type.multiArrayType.shape.extend(output[1])
        feature.type.multiArrayType.dataType = (
            FeatureTypes_pb2.ArrayFeatureType.ArrayDataType.Value(output[2])
        )
        spec.description.metadata.userDefined.update(metadata)
        package = Path(root) / f"{name}.mlpackage"
        model_file = package / "Data" / "com.apple.CoreML" / "model.mlmodel"
        model_file.parent.mkdir(parents=True)
        model_file.write_bytes(spec.SerializeToString())
        manifest = package / "Manifest.json"
        manifest.write_text(json.dumps({
            "fileFormatVersion": "1.0.0",
            "itemInfoEntries": {"ROOT": {
                "author": "com.apple.CoreML", "description": "CoreML Model Specification",
                "name": "model.mlmodel", "path": spec_path,
            }},
            "rootModelIdentifier": "ROOT",
        }))
        os.utime(manifest, ns=(1_000_000_000, 1_000_000_000))
        return package

    def test_package_contract_reads_declared_interface_without_touching_package(self):
        key = oc.OUTPUT_CONTRACT_METADATA_KEY
        with tempfile.TemporaryDirectory() as root:
            logits = self.write_package(
                root, "logits", ("logits", [1, 6, 128, 160, 112], "FLOAT16"), {key: "logits-v1"}
            )
            labels = self.write_package(root, "labels", ("labels", [1, 128, 160, 112], "INT32"), {})
            for package, expected in ((logits, oc.LOGITS_CONTRACT), (labels, oc.LABELS_CONTRACT)):
                manifest = package / "Manifest.json"
                before = (manifest.read_bytes(), manifest.stat().st_mtime_ns)
                self.assertIs(conversion.package_contract(package), expected)
                # Verification must not rewrite the package's manifest.
                self.assertEqual((manifest.read_bytes(), manifest.stat().st_mtime_ns), before)
            for name, output, metadata, spec_path in (
                ("float32", ("logits", [1, 6, 128, 160, 112], "FLOAT32"), {key: "logits-v1"}, None),
                ("unmarked", ("logits", [1, 6, 128, 160, 112], "FLOAT16"), {}, None),
                ("relabelled", ("labels", [1, 128, 160, 112], "INT32"), {key: "logits-v1"}, None),
                ("escaping", ("labels", [1, 128, 160, 112], "INT32"), {}, "../../labels.mlpackage/Data/com.apple.CoreML/model.mlmodel"),
            ):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    package = self.write_package(
                        root, name, output, metadata,
                        **({"spec_path": spec_path} if spec_path else {}),
                    )
                    conversion.package_contract(package)


if __name__ == "__main__":
    unittest.main()
