#!/usr/bin/env python3
# Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Convert the pinned DentalSegmentator v100 checkpoint to Core ML.

The model keeps all 6 classes. ``--output-kind logits`` (the default, and the
contract DentalSurfaceKit requires) returns the raw Float16 per-class logits
for weighted tile blending; ``--output-kind labels`` reproduces the earlier
compact Int32 label map, which DentalSurfaceKit does not accept. It
intentionally does not download or install anything, and changes no source
file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Callable

import coremltools as ct
import numpy as np
import torch
from coremltools.proto import FeatureTypes_pb2, Model_pb2
from dynamic_network_architectures.architectures.unet import PlainConvUNet

from dentalsegmentator_output_contract import (
    ARCHIVE_SHA256,
    CHECKPOINT_SHA256,
    MODEL_SPACING,
    OUTPUT_KIND_LABELS,
    OUTPUT_KIND_LOGITS,
    OUTPUT_KINDS,
    OutputContract,
    check_creator_metadata,
    contract_for,
    contract_from_description,
    labels_from_logits,
    logit_error_statistics,
    provenance_metadata,
    validate_declared_output,
    validate_logits,
)
from package_publication import publish_package, remove_compiled_model


# ARCHIVE_SHA256 and CHECKPOINT_SHA256 come from dentalsegmentator_output_contract,
# the one definition of the provenance written into every package.
ARCHIVE_BYTES = 229_747_861
CHECKPOINT_BYTES = 247_050_939
MODEL_RELATIVE_PATH = Path("Dataset112_DentalSegmentator_v100/nnUNetTrainer__nnUNetPlans__3d_fullres")
CHECKPOINT_RELATIVE_PATH = MODEL_RELATIVE_PATH / "fold_0/checkpoint_final.pth"
# The Core ML interface keeps checkpoint-native posterior/superior/left
# axes. Native Swift gathers/scatters from canonical superior/anterior/right.
PATCH_SHAPE = (1, 1, 128, 160, 112)
TARGET_SPACING = MODEL_SPACING
SOURCE_PATCH_SHAPE = (128, 160, 112)
SOURCE_SPACING = TARGET_SPACING
EXPECTED_CLASSES = 6
DEFAULT_MIN_LABEL_AGREEMENT = 0.995
# Rewritten InstanceNorm and TorchScript freezing both run in Float32; their
# raw logits must stay within this bound of the original network's.
MAX_FLOAT32_REWRITE_LOGIT_DIFFERENCE = 1e-3
CT_LOWER, CT_UPPER = -208.0, 3070.0
CT_MEAN, CT_STD = 1178.261474609375, 611.7098999023438


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify and convert Dataset112_DentalSegmentator_v100 to a fixed-shape FP16 "
            "Core ML label-map or raw-logits model."
        )
    )
    parser.add_argument(
        "--archive",
        required=True,
        type=Path,
        help="Path to the pinned Dataset112_DentalSegmentator_v100.zip archive.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Destination ending in .mlpackage.",
    )
    parser.add_argument(
        "--output-kind",
        choices=OUTPUT_KINDS,
        default=OUTPUT_KIND_LOGITS,
        help=(
            "logits (default, the contract DentalSurfaceKit requires): Float16 [1,6,128,160,112] raw network "
            "logits, no softmax/argmax, with output-contract metadata logits-v1. "
            "labels: the earlier Int32 [1,128,160,112] winning class IDs, which "
            "DentalSurfaceKit does not accept."
        ),
    )
    parser.add_argument(
        "--work-directory",
        type=Path,
        default=Path(tempfile.gettempdir()) / "cbct-model-conversion",
        help="Temporary extraction directory (default: system temporary directory).",
    )
    parser.add_argument(
        "--trace-output",
        type=Path,
        help="Optional destination for the fixed-shape frozen TorchScript graph.",
    )
    parser.add_argument(
        "--dicom-series",
        type=Path,
        help=(
            "Optional DICOM folder for a privacy-conscious central-patch parity "
            "smoke test. Requires SimpleITK and runtime validation."
        ),
    )
    parser.add_argument(
        "--minimum-label-agreement",
        type=float,
        default=DEFAULT_MIN_LABEL_AGREEMENT,
        help="Minimum synthetic Core ML/PyTorch label agreement (default: 0.995).",
    )
    parser.add_argument(
        "--minimum-dicom-label-agreement",
        type=float,
        default=0.999,
        help="Minimum optional DICOM-patch label agreement (default: 0.999).",
    )
    parser.add_argument(
        "--skip-runtime-validation",
        action="store_true",
        help="Create the package without compiling and executing it on this Mac.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace the exact output/trace paths if they already exist.",
    )
    arguments = parser.parse_args()
    # The DICOM parity check is part of runtime validation, so skipping that
    # would drop the requested check without a word and publish anyway.
    if arguments.skip_runtime_validation and arguments.dicom_series:
        parser.error("--dicom-series needs runtime validation; drop --skip-runtime-validation")
    return arguments


def stamp(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_file(
    path: Path, *, expected_bytes: int, expected_sha256: str, label: str
) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} is not a file: {path}")
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"{label} size mismatch: expected {expected_bytes}, got {actual_bytes}"
        )
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"{label} SHA-256 mismatch: expected {expected_sha256}, "
            f"got {actual_sha256}"
        )
    stamp(f"verified {label}: {actual_bytes} bytes, SHA-256 {actual_sha256}")


def validate_archive_members(archive: zipfile.ZipFile) -> None:
    for member in archive.infolist():
        member_path = PurePosixPath(member.filename)
        if member_path.is_absolute() or ".." in member_path.parts:
            raise ValueError(f"unsafe archive path: {member.filename!r}")
        unix_mode = member.external_attr >> 16
        if stat.S_ISLNK(unix_mode):
            raise ValueError(f"symbolic link is not allowed in archive: {member.filename!r}")


def extract_verified_archive(archive_path: Path, destination: Path) -> Path:
    with zipfile.ZipFile(archive_path) as archive:
        validate_archive_members(archive)
        archive.extractall(destination)
    model_directory = destination / MODEL_RELATIVE_PATH
    checkpoint = destination / CHECKPOINT_RELATIVE_PATH
    verify_file(
        checkpoint,
        expected_bytes=CHECKPOINT_BYTES,
        expected_sha256=CHECKPOINT_SHA256,
        label="checkpoint_final.pth",
    )
    for filename in ("plans.json", "dataset.json"):
        if not (model_directory / filename).is_file():
            raise FileNotFoundError(f"archive is missing {MODEL_RELATIVE_PATH / filename}")
    return model_directory


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def build_network(model_directory: Path) -> tuple[torch.nn.Module, dict[str, Any]]:
    plans = load_json(model_directory / "plans.json")
    dataset = load_json(model_directory / "dataset.json")
    configuration = plans["configurations"]["3d_fullres"]
    if tuple(configuration["spacing"]) != SOURCE_SPACING:
        raise ValueError("unexpected trained target spacing")
    if tuple(configuration["patch_size"]) != SOURCE_PATCH_SHAPE:
        raise ValueError("unexpected trained patch shape")
    if plans["image_reader_writer"] != "SimpleITKIO" or plans["transpose_forward"] != [1, 0, 2]:
        raise ValueError("unexpected reader or orientation contract")
    if configuration["normalization_schemes"] != ["CTNormalization"]:
        raise ValueError("unexpected normalization scheme")
    properties = plans["foreground_intensity_properties_per_channel"]["0"]
    if tuple(properties[k] for k in ("percentile_00_5", "percentile_99_5", "mean", "std")) != (CT_LOWER, CT_UPPER, CT_MEAN, CT_STD):
        raise ValueError("unexpected training normalization constants")
    if dataset["labels"] != {"background": 0, "Upper Skull": 1, "Mandible": 2, "Upper Teeth": 3, "Lower Teeth": 4, "Mandibular canal": 5}:
        raise ValueError("unexpected semantic label contract")
    stages = len(configuration["conv_kernel_sizes"])
    network = PlainConvUNet(
        input_channels=1, n_stages=stages,
        features_per_stage=[min(configuration["UNet_base_num_features"] * 2**i, configuration["unet_max_num_features"]) for i in range(stages)],
        conv_op=torch.nn.Conv3d, kernel_sizes=configuration["conv_kernel_sizes"],
        strides=configuration["pool_op_kernel_sizes"],
        n_conv_per_stage=configuration["n_conv_per_stage_encoder"], num_classes=EXPECTED_CLASSES,
        n_conv_per_stage_decoder=configuration["n_conv_per_stage_decoder"], conv_bias=True,
        norm_op=torch.nn.InstanceNorm3d, norm_op_kwargs={"eps": 1e-5, "affine": True},
        dropout_op=None, nonlin=torch.nn.LeakyReLU,
        nonlin_kwargs={"negative_slope": 1e-2, "inplace": True}, deep_supervision=False,
    ).eval()
    checkpoint = torch.load(model_directory / "fold_0/checkpoint_final.pth", map_location="cpu", weights_only=False)
    if checkpoint["trainer_name"] != "nnUNetTrainer":
        raise ValueError("unexpected checkpoint trainer")
    network.load_state_dict(checkpoint["network_weights"], strict=True)
    parameter_count = sum(parameter.numel() for parameter in network.parameters())

    stamp(f"loaded exact fold-0 network with {parameter_count:,} parameters")
    return network, dataset


class CoreMLInstanceNorm3d(torch.nn.Module):
    """InstanceNorm3d expressed with Core ML rank-5-compatible primitives."""

    def __init__(self, source: torch.nn.InstanceNorm3d) -> None:
        super().__init__()
        if source.track_running_stats:
            raise ValueError("tracked InstanceNorm3d statistics are not supported")
        self.epsilon = source.eps
        if source.affine:
            self.weight = source.weight
            self.bias = source.bias
        else:
            self.register_buffer("weight", torch.ones(source.num_features))
            self.register_buffer("bias", torch.zeros(source.num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = torch.mean(x, dim=(2, 3, 4), keepdim=True)
        centered = x - mean
        variance = torch.mean(centered * centered, dim=(2, 3, 4), keepdim=True)
        normalized = centered * torch.rsqrt(variance + self.epsilon)
        weight = self.weight.reshape(1, -1, 1, 1, 1)
        bias = self.bias.reshape(1, -1, 1, 1, 1)
        return normalized * weight + bias


def replace_instance_norm3d(module: torch.nn.Module) -> int:
    replaced_paths = 0
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.InstanceNorm3d):
            setattr(module, name, CoreMLInstanceNorm3d(child))
            replaced_paths += 1
        else:
            replaced_paths += replace_instance_norm3d(child)
    return replaced_paths


class LabelMapWrapper(torch.nn.Module):
    """Return the winning class ID while retaining all 6 logits internally."""

    def __init__(self, network: torch.nn.Module) -> None:
        super().__init__()
        self.network = network

    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        return torch.argmax(self.network(volume), dim=1).to(torch.int32)


class RawLogitsWrapper(torch.nn.Module):
    """Return all 6 raw logits as nnU-Net accumulates them: no softmax/argmax."""

    def __init__(self, network: torch.nn.Module) -> None:
        super().__init__()
        self.network = network

    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        return self.network(volume)


WRAPPERS: dict[str, type[torch.nn.Module]] = {
    OUTPUT_KIND_LABELS: LabelMapWrapper,
    OUTPUT_KIND_LOGITS: RawLogitsWrapper,
}


def deterministic_input() -> torch.Tensor:
    torch.manual_seed(2_026_09_01)
    # Widen the FP16 values back to FP32 for PyTorch so both runtimes receive
    # exactly the same quantized input.
    return (
        (torch.randn(PATCH_SHAPE, dtype=torch.float32) * 0.35)
        .to(torch.float16)
        .to(torch.float32)
    )


def check_package_output(path: Path, *, force: bool) -> None:
    """The refusals publish_package makes, made before any conversion work.

    publish_package checks again when it publishes, because the conversion
    takes minutes; this copy only makes a wrong or existing destination fail
    at once instead of after the conversion.
    """
    if path.suffix != ".mlpackage":
        raise ValueError(f"output must end in .mlpackage: {path}")
    if path.is_symlink():
        raise ValueError(f"output must not be a symbolic link: {path}")
    if path.exists() and not force:
        raise FileExistsError(f"output already exists (pass --force): {path}")


def check_trace_output(path: Path, *, force: bool) -> None:
    if path.suffix != ".pt":
        raise ValueError(f"output must end in .pt: {path}")
    # --force replaces only a trace file. Replacing a symbolic link would
    # write through it to its target, and a directory would be deleted with
    # everything in it, so both are refused even with --force.
    if path.is_symlink():
        raise ValueError(f"trace output must not be a symbolic link: {path}")
    if path.exists() and not path.is_file():
        raise ValueError(f"trace output must be a file, not a directory or other entry: {path}")
    if path.exists() and not force:
        raise FileExistsError(f"output already exists (pass --force): {path}")


def save_trace(traced: Any, path: Path, *, force: bool) -> None:
    """Save the TorchScript trace beside its destination, then swap it in.

    The previous trace stays in place until the new one is completely
    written, so a failed save (a full disk, say) loses nothing.
    """
    # Checked again: the destination may have changed during the conversion.
    check_trace_output(path, force=force)
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{path.stem}-staging-", dir=path.parent))
    try:
        staged = staging / path.name
        traced.save(str(staged))
        check_trace_output(path, force=force)
        # os.replace is atomic within one folder and replaces a symbolic link
        # itself rather than its target.
        os.replace(staged, path)
    finally:
        shutil.rmtree(staging)


def save_package(
    model: ct.models.MLModel,
    output: Path,
    *,
    force: bool,
    validate: Callable[[Path], None] | None = None,
) -> None:
    publish_package(output, write=lambda candidate: model.save(str(candidate)),
                    validate=validate, force=force)


def package_manifest(package: Path) -> dict[str, Any]:
    files: dict[str, dict[str, Any]] = {}
    tree_digest = hashlib.sha256()
    for file in sorted(item for item in package.rglob("*") if item.is_file()):
        relative = file.relative_to(package).as_posix()
        digest = sha256_file(file)
        files[relative] = {"bytes": file.stat().st_size, "sha256": digest}
        tree_digest.update(relative.encode("utf-8"))
        tree_digest.update(b"\0")
        tree_digest.update(bytes.fromhex(digest))
        tree_digest.update(b"\n")
    return {
        "package": str(package),
        "bytes": sum(item["bytes"] for item in files.values()),
        "tree_sha256": tree_digest.hexdigest(),
        "files": files,
    }


def prediction_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    if candidate.shape != PATCH_SHAPE[:1] + PATCH_SHAPE[2:]:
        raise ValueError(f"unexpected Core ML output shape: {candidate.shape}")
    if candidate.dtype != np.int32:
        raise ValueError(f"unexpected Core ML output dtype: {candidate.dtype}")
    if candidate.size and (candidate.min() < 0 or candidate.max() >= EXPECTED_CLASSES):
        raise ValueError("Core ML returned a label outside 0 through 5")
    canal_union = (reference == 5) | (candidate == 5)
    canal_union_voxels = int(np.count_nonzero(canal_union))
    class_metrics = {}
    for label in range(1, EXPECTED_CLASSES):
        reference_count = int(np.count_nonzero(reference == label))
        candidate_count = int(np.count_nonzero(candidate == label))
        intersection = int(np.count_nonzero((reference == label) & (candidate == label)))
        denominator = reference_count + candidate_count
        class_metrics[str(label)] = {
            "reference_voxels": reference_count,
            "coreml_voxels": candidate_count,
            "dice": 2 * intersection / denominator if denominator else None,
        }
    return {
        "classes": class_metrics,
        "label_agreement": float(np.mean(reference == candidate)),
        "disagreements": int(np.count_nonzero(reference != candidate)),
        "canal_union_voxels": canal_union_voxels,
        "canal_union_agreement": (
            float(np.mean(reference[canal_union] == candidate[canal_union]))
            if canal_union_voxels
            else None
        ),
    }


def read_package_spec(package: Path) -> Model_pb2.Model:
    """Read a .mlpackage's root specification without writing to the package.

    ``ct.utils.load_spec`` opens packages read-write and rewrites
    ``Manifest.json`` on close, which would modify a package that is only
    being verified.
    """
    package = Path(package)
    manifest = load_json(package / "Manifest.json")
    entry = manifest["itemInfoEntries"][manifest["rootModelIdentifier"]]
    data_directory = (package / "Data").resolve()
    spec_path = (data_directory / entry["path"]).resolve()
    if data_directory not in spec_path.parents or not spec_path.is_file():
        raise ValueError(f"package root model is not a file inside {data_directory}")
    spec = Model_pb2.Model()
    spec.ParseFromString(spec_path.read_bytes())
    return spec


def package_contract(package: Path) -> OutputContract:
    """Identify and check a package's declared output contract from its spec."""
    description = read_package_spec(package).description
    contract = contract_from_description(
        [output.name for output in description.output],
        dict(description.metadata.userDefined),
    )
    array_type = description.output[0].type.multiArrayType
    validate_declared_output(
        contract,
        list(array_type.shape),
        FeatureTypes_pb2.ArrayFeatureType.ArrayDataType.Name(array_type.dataType),
    )
    return contract


def logits_prediction_metrics(
    reference_logits: np.ndarray, candidate_logits: np.ndarray
) -> dict[str, Any]:
    """Winning-class parity plus aggregate logit error for a logits package."""
    validate_logits(candidate_logits)
    reference_logits = np.asarray(reference_logits, dtype=np.float32)
    candidate_logits = candidate_logits.astype(np.float32)
    metrics = prediction_metrics(
        labels_from_logits(reference_logits), labels_from_logits(candidate_logits)
    )
    metrics["logits"] = logit_error_statistics(reference_logits, candidate_logits)
    return metrics


def centered_patch(array: np.ndarray) -> np.ndarray:
    target_shape = PATCH_SHAPE[2:]
    result = np.zeros(target_shape, dtype=np.float32)
    source_slices = []
    target_slices = []
    for source_size, target_size in zip(array.shape, target_shape):
        copied = min(source_size, target_size)
        source_start = max(0, (source_size - copied) // 2)
        target_start = max(0, (target_size - copied) // 2)
        source_slices.append(slice(source_start, source_start + copied))
        target_slices.append(slice(target_start, target_start + copied))
    result[tuple(target_slices)] = array[tuple(source_slices)]
    return result


def load_dicom_validation_patch(folder: Path) -> torch.Tensor:
    try:
        import SimpleITK as sitk
    except ImportError as error:
        raise RuntimeError("--dicom-series requires SimpleITK") from error
    if not folder.is_dir():
        raise FileNotFoundError(f"DICOM folder does not exist: {folder}")
    series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(folder)) or []
    candidates = [
        (sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), identifier), identifier)
        for identifier in series_ids
    ]
    if not candidates:
        raise ValueError(f"no DICOM series found in {folder}")
    files, _ = max(candidates, key=lambda item: len(item[0]))
    stamp(f"reading {len(files)} DICOM slices; patient metadata is not printed")
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    image = sitk.DICOMOrient(reader.Execute(), "LPS")
    spacing_xyz = (TARGET_SPACING[2], TARGET_SPACING[0], TARGET_SPACING[1])
    target_size = tuple(
        max(1, int(round(size * spacing / target)))
        for size, spacing, target in zip(
            image.GetSize(), image.GetSpacing(), spacing_xyz
        )
    )
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(spacing_xyz)
    resampler.SetSize(target_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetInterpolator(sitk.sitkBSpline)
    resampler.SetDefaultPixelValue(float(sitk.GetArrayViewFromImage(image).min()))
    resampled = resampler.Execute(image)
    array = sitk.GetArrayFromImage(resampled).astype(np.float32, copy=False)
    array = (np.clip(array, CT_LOWER, CT_UPPER) - CT_MEAN) / CT_STD
    array = np.transpose(array, (1, 0, 2)).copy()
    patch = centered_patch(array).astype(np.float16).astype(np.float32)
    return torch.from_numpy(patch[None, None])


def validate_runtime(
    package: Path,
    traced: torch.jit.ScriptModule,
    example: torch.Tensor,
    *,
    minimum_agreement: float,
    label: str,
    contract: OutputContract = contract_for(OUTPUT_KIND_LABELS),
) -> dict[str, Any]:
    with torch.inference_mode():
        reference = traced(example).numpy()
    if contract.kind == OUTPUT_KIND_LABELS:
        reference = reference.astype(np.int32, copy=False)
    started = time.perf_counter()
    compiled_path = ct.models.utils.compile_model(str(package))
    try:
        runtime_model = ct.models.CompiledMLModel(
            compiled_path, compute_units=ct.ComputeUnit.ALL
        )
        load_seconds = time.perf_counter() - started
        started = time.perf_counter()
        output = runtime_model.predict(
            {"volume": example.numpy().astype(np.float16, copy=False)}
        )[contract.output_name]
        prediction_seconds = time.perf_counter() - started
        del runtime_model
    finally:
        # The compiled copy (about 59 MB) is only needed for this check.
        remove_compiled_model(compiled_path)
    if contract.kind == OUTPUT_KIND_LABELS:
        metrics = prediction_metrics(reference, output)
    else:
        metrics = logits_prediction_metrics(reference, output)
    metrics.update(
        {
            "fixture": label,
            "output_kind": contract.kind,
            "compiled_load_seconds": load_seconds,
            "prediction_seconds": prediction_seconds,
        }
    )
    stamp("runtime validation " + json.dumps(metrics, sort_keys=True))
    if metrics["label_agreement"] < minimum_agreement:
        raise RuntimeError(
            f"{label} label agreement {metrics['label_agreement']:.9f} is below "
            f"the required {minimum_agreement:.9f}"
        )
    return metrics


def main() -> None:
    arguments = parse_arguments()
    if not 0 <= arguments.minimum_label_agreement <= 1:
        raise ValueError("--minimum-label-agreement must be between 0 and 1")
    if not 0 <= arguments.minimum_dicom_label_agreement <= 1:
        raise ValueError("--minimum-dicom-label-agreement must be between 0 and 1")
    archive = arguments.archive.resolve()
    output = arguments.output.expanduser().absolute()
    # absolute(), not resolve(): a symbolic link at the trace path must be
    # seen and refused, not followed to its target.
    trace_output = (
        arguments.trace_output.expanduser().absolute() if arguments.trace_output else None
    )
    # Destinations are checked before the archive is hashed or anything is
    # converted, so a wrong name or an existing output fails in seconds.
    check_package_output(output, force=arguments.force)
    if trace_output is not None:
        check_trace_output(trace_output, force=arguments.force)
    work_directory = arguments.work_directory.resolve()
    work_directory.mkdir(parents=True, exist_ok=True)
    verify_file(
        archive,
        expected_bytes=ARCHIVE_BYTES,
        expected_sha256=ARCHIVE_SHA256,
        label="Dataset112_DentalSegmentator_v100.zip",
    )
    contract = contract_for(arguments.output_kind)
    stamp(f"output contract: {contract.kind} ({contract.output_name}, {contract.output_dtype})")
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))

    with tempfile.TemporaryDirectory(
        prefix="dentalsegmentator-", dir=work_directory
    ) as temporary_directory:
        model_directory = extract_verified_archive(archive, Path(temporary_directory))
        network, dataset = build_network(model_directory)
        example = deterministic_input()
        with torch.inference_mode():
            original_logits = network(example)
        original_labels = torch.argmax(original_logits, dim=1).to(torch.int32)
        replaced_paths = replace_instance_norm3d(network)
        wrapper = WRAPPERS[contract.kind](network).eval()
        with torch.inference_mode():
            compatible_output = wrapper(example)
        if contract.kind == OUTPUT_KIND_LABELS:
            compatible_labels = compatible_output
        else:
            compatible_labels = torch.argmax(compatible_output, dim=1).to(torch.int32)
            rewrite_logit_difference = float(
                torch.max(torch.abs(compatible_output - original_logits)).item()
            )
            stamp(f"rank-5 InstanceNorm rewrite max abs logit difference {rewrite_logit_difference:.9g}")
            if rewrite_logit_difference > MAX_FLOAT32_REWRITE_LOGIT_DIFFERENCE:
                raise RuntimeError(
                    "rank-5 InstanceNorm replacement exceeded its synthetic-logit "
                    "parity tolerance"
                )
        del original_logits
        replacement_agreement = float(
            torch.mean((original_labels == compatible_labels).float()).item()
        )
        replacement_disagreements = int(
            torch.count_nonzero(original_labels != compatible_labels).item()
        )
        stamp(
            f"replaced {replaced_paths} registered InstanceNorm3d paths; "
            f"label agreement {replacement_agreement:.9f}, "
            f"disagreements {replacement_disagreements}"
        )
        if replacement_disagreements > 2 or replacement_agreement < 0.999_999:
            raise RuntimeError(
                "rank-5 InstanceNorm replacement exceeded its synthetic-label "
                "parity tolerance"
            )

        stamp(f"tracing and freezing fixed-shape {contract.kind} graph")
        with torch.inference_mode():
            traced = torch.jit.freeze(
                torch.jit.trace(wrapper, example, check_trace=False, strict=True).eval()
            )
            traced_output = traced(example)
        if contract.kind == OUTPUT_KIND_LABELS:
            traced_labels = traced_output
        else:
            traced_labels = torch.argmax(traced_output, dim=1).to(torch.int32)
            trace_logit_difference = float(
                torch.max(torch.abs(traced_output - compatible_output)).item()
            )
            stamp(f"TorchScript max abs logit difference {trace_logit_difference:.9g}")
            if trace_logit_difference > MAX_FLOAT32_REWRITE_LOGIT_DIFFERENCE:
                raise RuntimeError("TorchScript tracing changed synthetic logits")
        if not torch.equal(traced_labels, compatible_labels):
            raise RuntimeError("TorchScript tracing changed synthetic labels")
        del compatible_output, traced_output
        if trace_output is not None:
            save_trace(traced, trace_output, force=arguments.force)
            stamp(
                f"saved TorchScript: {trace_output.stat().st_size} bytes, "
                f"SHA-256 {sha256_file(trace_output)}"
            )

        stamp("converting FP16 ML Program for macOS 15")
        coreml_model = ct.convert(
            traced,
            source="pytorch",
            convert_to="mlprogram",
            minimum_deployment_target=ct.target.macOS15,
            compute_precision=ct.transform.FP16ComputePrecision(
                op_selector=lambda op: op.op_type not in {"reduce_mean", "sub", "mul", "add", "rsqrt"}
            ),
            inputs=[
                ct.TensorType(name="volume", shape=PATCH_SHAPE, dtype=np.float16)
            ],
            outputs=[
                ct.TensorType(
                    name=contract.output_name, dtype=np.dtype(contract.output_dtype).type
                )
            ],
            compute_units=ct.ComputeUnit.ALL,
        )
        coreml_model.author = "Gauthier Dot and DentalSegmentator contributors"
        coreml_model.license = (
            "CC BY 4.0; https://creativecommons.org/licenses/by/4.0/; "
            f"modified: {contract.license_modification}"
        )
        coreml_model.short_description = contract.short_description
        coreml_model.input_description["volume"] = (
            "One fixed CT-normalized CBCT patch in posterior/superior/left axes, "
            "shape 1x1x128x160x112. Clipping [-208,3070], mean1178.261474609375, std611.7098999023438."
        )
        coreml_model.output_description[contract.output_name] = contract.output_description
        # The label map is the checkpoint's own; validate_candidate checks it
        # against the expected map before the package is published.
        coreml_model.user_defined_metadata.update(
            provenance_metadata(labels=dataset["labels"])
        )
        # Labels packages carry no contract key, preserving their specification.
        coreml_model.user_defined_metadata.update(dict(contract.extra_metadata))
        def validate_candidate(candidate: Path) -> None:
            declared = package_contract(candidate)
            if declared is not contract:
                raise RuntimeError(
                    f"package declares the {declared.kind} contract, expected {contract.kind}"
                )
            # The metadata DentalSurfaceKit checks when it loads the package,
            # asserted here so a mismatch fails before publication.
            check_creator_metadata(
                dict(read_package_spec(candidate).description.metadata.userDefined),
                contract,
            )
            if arguments.skip_runtime_validation:
                return
            validate_runtime(
                candidate,
                traced,
                example,
                minimum_agreement=arguments.minimum_label_agreement,
                label="synthetic_fp16",
                contract=contract,
            )
            if arguments.dicom_series:
                dicom_example = load_dicom_validation_patch(
                    arguments.dicom_series.resolve()
                )
                validate_runtime(
                    candidate,
                    traced,
                    dicom_example,
                    minimum_agreement=arguments.minimum_dicom_label_agreement,
                    label="dicom_central_patch",
                    contract=contract,
                )

        save_package(coreml_model, output, force=arguments.force, validate=validate_candidate)
        manifest = package_manifest(output)
        stamp("package manifest " + json.dumps(manifest, sort_keys=True))

    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
