# Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""The converter's provenance metadata against the shared fixture.

``expected_model_metadata.json`` records the metadata DentalSurfaceKit checks
when it loads a package; the Swift test DentalSegmentationModelMetadataTests
compares DentalModelInfo with the same file. Needs only the standard library.
"""
import json
from pathlib import Path
import unittest

import dentalsegmentator_output_contract as oc

FIXTURE = Path(__file__).resolve().parent / "expected_model_metadata.json"


class ModelMetadataTests(unittest.TestCase):
    def setUp(self):
        self.fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_required_metadata_matches_the_shared_fixture(self):
        self.assertEqual(oc.required_creator_metadata(), self.fixture["required_creator_metadata"])

    def test_label_map_matches_the_shared_fixture(self):
        self.assertEqual(oc.LABELS_METADATA_KEY, self.fixture["labels_metadata_key"])
        self.assertEqual(oc.EXPECTED_LABELS, self.fixture["labels"])

    def test_written_metadata_passes_the_check_for_both_contracts(self):
        written = oc.provenance_metadata()
        oc.check_creator_metadata(written, oc.LABELS_CONTRACT)
        written.update(oc.LOGITS_CONTRACT.extra_metadata)
        oc.check_creator_metadata(written, oc.LOGITS_CONTRACT)
        self.assertEqual(
            {key: value for key, value in written.items() if key != oc.LABELS_METADATA_KEY},
            self.fixture["required_creator_metadata"],
        )

    def test_spacing_text_is_the_exact_float_text(self):
        self.assertEqual(
            oc.provenance_metadata()["com.dentalcbct.model.spacing"],
            "0.43164101243019104,0.31200000643730164,0.43164101243019104",
        )

    def test_check_rejects_every_changed_value_and_a_wrong_label_map(self):
        valid = oc.provenance_metadata()
        valid.update(oc.LOGITS_CONTRACT.extra_metadata)
        for key in oc.required_creator_metadata():
            with self.subTest(key=key):
                changed = dict(valid, **{key: valid[key] + "x"})
                with self.assertRaisesRegex(ValueError, key):
                    oc.check_creator_metadata(changed, oc.LOGITS_CONTRACT)
                missing = {name: value for name, value in valid.items() if name != key}
                with self.assertRaises(ValueError):
                    oc.check_creator_metadata(missing, oc.LOGITS_CONTRACT)
        for labels in ('{"background": 0}', "not json", json.dumps(dict(oc.EXPECTED_LABELS, extra=6))):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                oc.check_creator_metadata(dict(valid, **{oc.LABELS_METADATA_KEY: labels}), oc.LOGITS_CONTRACT)

    def test_checkpoint_label_order_does_not_change_the_written_text(self):
        reordered = dict(reversed(list(oc.EXPECTED_LABELS.items())))
        self.assertEqual(
            oc.provenance_metadata(labels=reordered)[oc.LABELS_METADATA_KEY],
            oc.provenance_metadata()[oc.LABELS_METADATA_KEY],
        )


if __name__ == "__main__":
    unittest.main()
