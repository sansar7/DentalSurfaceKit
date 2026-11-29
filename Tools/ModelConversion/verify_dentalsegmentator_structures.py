#!/usr/bin/env python3
# Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Compare real jaw/canal patches with the original DentalSegmentator checkpoint.

Both output contracts are supported: a ``labels`` package is compared by its
winning classes; a ``logits-v1`` package is additionally compared by aggregate
logit and softmax-probability error. Only aggregate voxel counts, per-class
Dice, error statistics and model-grid patch starts are printed. No patient
metadata, source pixels or derived images are written.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import coremltools as ct
import numpy as np
import SimpleITK as sitk
import torch

import convert_dentalsegmentator as conversion
import dentalsegmentator_output_contract as output_contract
from package_publication import remove_compiled_model

CANONICAL_PATCH = (160, 128, 112)
PATCH_CENTRES = (
    ("lower_left", (0.25, 0.65, 0.28)),
    ("lower_right", (0.25, 0.65, 0.72)),
    ("upper_anterior_jaw", (0.65, 0.68, 0.5)),
)


def canonical_volume(folder: Path) -> np.ndarray:
    identifiers = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(folder)) or []
    series = [
        sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), identifier)
        for identifier in identifiers
    ]
    if not series:
        raise ValueError("No DICOM series found directly in this folder; pass the folder that holds the slices (subfolders are not searched)")
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(max(series, key=len))
    image = sitk.DICOMOrient(reader.Execute(), "LPS")
    source_spacing = conversion.TARGET_SPACING
    spacing_xyz = (source_spacing[2], source_spacing[0], source_spacing[1])
    size = [
        max(1, int(round(count * old / new)))
        for count, old, new in zip(image.GetSize(), image.GetSpacing(), spacing_xyz)
    ]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(spacing_xyz)
    resampler.SetSize(size)
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(-1000)
    array = sitk.GetArrayFromImage(resampler.Execute(image)).astype(np.float32)
    np.clip(array, conversion.CT_LOWER, conversion.CT_UPPER, out=array)
    array -= conversion.CT_MEAN
    array /= conversion.CT_STD
    return np.flip(array, axis=(1, 2)).copy()


def source_patch(array: np.ndarray, centre: tuple[float, float, float]):
    starts = [
        max(0, min(size - patch, int(size * fraction - patch / 2)))
        for size, patch, fraction in zip(array.shape, CANONICAL_PATCH, centre)
    ]
    cropped = array[tuple(slice(start, start + patch) for start, patch in zip(starts, CANONICAL_PATCH))]
    # nnU-Net uses zero after normalization for tensor padding, not raw air.
    padded = np.zeros(CANONICAL_PATCH, dtype=np.float16)
    padded[tuple(slice(0, size) for size in cropped.shape)] = cropped
    source = np.flip(padded[None, None], axis=(3, 4)).transpose(0, 1, 3, 2, 4)
    return np.ascontiguousarray(source), starts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-directory", required=True, type=Path,
                        help="Original model directory containing plans.json and fold_0")
    parser.add_argument("--model", required=True, type=Path, help="Converted .mlpackage to verify")
    parser.add_argument("--dicom-series", required=True, type=Path)
    arguments = parser.parse_args()
    torch.set_num_threads(8)
    conversion.verify_file(
        arguments.weights_directory / "fold_0/checkpoint_final.pth",
        expected_bytes=conversion.CHECKPOINT_BYTES,
        expected_sha256=conversion.CHECKPOINT_SHA256,
        label="original checkpoint",
    )
    contract = conversion.package_contract(arguments.model)
    network, _ = conversion.build_network(arguments.weights_directory)
    # Keep original InstanceNorm3d here: the comparison independently covers
    # rewriting, mixed precision, tensor axes and winning-class conversion.
    wrapper = conversion.WRAPPERS[contract.kind](network).eval()
    array = canonical_volume(arguments.dicom_series)
    compiled = ct.models.utils.compile_model(str(arguments.model))
    # Every patch is reported before the gates are applied, so one failing
    # patch does not hide the others.
    failures = []
    try:
        model = ct.models.CompiledMLModel(compiled, compute_units=ct.ComputeUnit.ALL)
        for name, centre in PATCH_CENTRES:
            sample, starts = source_patch(array, centre)
            with torch.inference_mode():
                reference = wrapper(torch.from_numpy(sample.astype(np.float32))).numpy()
            candidate = model.predict({"volume": sample})[contract.output_name]
            if contract.kind == output_contract.OUTPUT_KIND_LABELS:
                result = conversion.prediction_metrics(reference, candidate)
            else:
                result = conversion.logits_prediction_metrics(reference, candidate)
            result.update({"fixture": name, "output_kind": contract.kind, "canonical_start": starts})
            print(json.dumps(result), flush=True)
            if result["label_agreement"] < 0.995:
                failures.append(f"{name}: patch agreement below 0.995")
            for label, statistics in result["classes"].items():
                # Tiny boundary-only class appearances remain reported, but a few
                # rounded voxels should not dominate the per-structure gate.
                if statistics["reference_voxels"] >= 1000 and statistics["dice"] < 0.99:
                    failures.append(f"{name}: class {label} Dice below 0.99")
        del model
    finally:
        # The compiled copy (about 59 MB) is only needed for this comparison.
        remove_compiled_model(compiled)
    if failures:
        raise RuntimeError("; ".join(failures))


if __name__ == "__main__":
    main()
