# Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Output contracts for the converted DentalSegmentator Core ML package.

``labels`` is the earlier compact contract: one Int32 winning class per
voxel, with no output-contract metadata key. It is retained for conversion
comparisons; DentalSurfaceKit does not accept it. The ``logits-v1`` contract
returns the six raw network logits exactly as nnU-Net accumulates them
before softmax/argmax, enabling weighted tile blending.

It also holds the one Python definition of the provenance metadata the
converter writes into every package and DentalSurfaceKit checks when it loads
one. ``expected_model_metadata.json`` beside this file records the same
values; a Python test and a Swift test each compare their own constants with
it, so an edit on only one side fails a test.

This module needs only NumPy, so its synthetic tests run without PyTorch or
Core ML Tools. The metadata definitions need only the standard library.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Mapping, Sequence

try:
    import numpy as np
except ImportError:  # pragma: no cover - only the metadata checks run without NumPy
    np = None

CLASS_COUNT = 6
TENSOR_SHAPE = (128, 160, 112)
LABELS_OUTPUT_SHAPE = (1,) + TENSOR_SHAPE
LOGITS_OUTPUT_SHAPE = (1, CLASS_COUNT) + TENSOR_SHAPE

OUTPUT_KIND_LABELS = "labels"
OUTPUT_KIND_LOGITS = "logits"
OUTPUT_KINDS = (OUTPUT_KIND_LABELS, OUTPUT_KIND_LOGITS)
OUTPUT_CONTRACT_METADATA_KEY = "com.dentalcbct.model.output_contract"
LOGITS_OUTPUT_CONTRACT = "logits-v1"
# Voxels whose two highest reference logits differ by less than this are
# genuinely ambiguous; reduced-precision disagreements are expected there.
LOW_MARGIN_LOGIT_THRESHOLD = 0.1


@dataclass(frozen=True)
class OutputContract:
    kind: str
    output_name: str
    output_dtype: str
    output_shape: tuple[int, ...]
    license_modification: str
    short_description: str
    output_description: str
    extra_metadata: Mapping[str, str] = field(default_factory=dict)


LABELS_CONTRACT = OutputContract(
    kind=OUTPUT_KIND_LABELS,
    output_name="labels",
    output_dtype="int32",
    output_shape=LABELS_OUTPUT_SHAPE,
    license_modification="rank-5-safe normalization, mixed precision, hard-label output",
    short_description="DentalSegmentator v100 fold-0 label map for dental CBCT.",
    output_description="Winning class ID 0 through 5, shape 1x128x160x112.",
)

LOGITS_CONTRACT = OutputContract(
    kind=OUTPUT_KIND_LOGITS,
    output_name="logits",
    output_dtype="float16",
    output_shape=LOGITS_OUTPUT_SHAPE,
    license_modification="rank-5-safe normalization, mixed precision, raw-logit output",
    short_description="DentalSegmentator v100 fold-0 per-class logits for dental CBCT.",
    output_description=(
        "Raw network logits for classes 0 through 5 (no softmax or argmax), "
        "shape 1x6x128x160x112 in the input's posterior/superior/left axes."
    ),
    extra_metadata={OUTPUT_CONTRACT_METADATA_KEY: LOGITS_OUTPUT_CONTRACT},
)

CONTRACTS = {contract.kind: contract for contract in (LABELS_CONTRACT, LOGITS_CONTRACT)}

# Provenance of the pinned checkpoint. DentalSurfaceKit holds the same values
# in DentalModelInfo (Sources/DentalSurfaceKit/Segmentation/DentalSegmentation.swift).
MODEL_IDENTIFIER = "DentalSegmentator-Dataset112-v100-fold0"
ARCHIVE_URL = "https://zenodo.org/api/records/10829675/files/Dataset112_DentalSegmentator_v100.zip/content"
ARCHIVE_SHA256 = "bc5510cc93bc2100ab1faccb63512e09c1ca326c738b0a9939c074d82b38a4ac"
CHECKPOINT_SHA256 = "a3a91ae0f8d7ab403d8662e47d2f0bdf7fc51e7783b46632841274dff8266c32"
SOURCE_COMMIT = "05f2d57820a2eac0f2f021c408dccf51b545834d"
# Model-grid spacing in the checkpoint's posterior, superior, left axes.
MODEL_SPACING = (0.43164101243019104, 0.31200000643730164, 0.43164101243019104)
MODEL_ORIENTATION = "posterior,superior,left"
MODEL_NORMALIZATION = "clip[-208,3070];mean=1178.261474609375;std=611.7098999023438"
# The checkpoint's own semantic label map (its dataset.json).
EXPECTED_LABELS = {
    "background": 0,
    "Upper Skull": 1,
    "Mandible": 2,
    "Upper Teeth": 3,
    "Lower Teeth": 4,
    "Mandibular canal": 5,
}
LABELS_METADATA_KEY = "com.dentalcbct.model.labels"


def provenance_metadata(labels: Mapping[str, int] = EXPECTED_LABELS) -> dict[str, str]:
    """The creator-defined metadata every converted package carries, in the
    order the converter writes it. ``labels`` is the checkpoint's own map."""
    return {
        "com.dentalcbct.model.identifier": MODEL_IDENTIFIER,
        "com.dentalcbct.model.archive_url": ARCHIVE_URL,
        "com.dentalcbct.model.archive_sha256": ARCHIVE_SHA256,
        "com.dentalcbct.model.checkpoint_sha256": CHECKPOINT_SHA256,
        "com.dentalcbct.model.source_commit": SOURCE_COMMIT,
        "com.dentalcbct.model.spacing": ",".join(str(value) for value in MODEL_SPACING),
        "com.dentalcbct.model.orientation": MODEL_ORIENTATION,
        "com.dentalcbct.model.normalization": MODEL_NORMALIZATION,
        LABELS_METADATA_KEY: json.dumps(dict(labels), sort_keys=True),
    }


def required_creator_metadata() -> dict[str, str]:
    """The exact values DentalSurfaceKit requires in a logits package's
    creator-defined metadata, besides the label map: the provenance and
    the output contract."""
    required = provenance_metadata()
    del required[LABELS_METADATA_KEY]
    required.update(LOGITS_CONTRACT.extra_metadata)
    return required


def check_creator_metadata(metadata: Mapping[str, str], contract: OutputContract) -> None:
    """Raise ValueError unless a package's creator-defined metadata matches
    what DentalSurfaceKit checks when loading it: every provenance value
    exactly, and a label map equal to ``EXPECTED_LABELS``. A labels package
    is checked the same way except for the output-contract key, which it
    must not carry (``contract_from_description`` checks that)."""
    required = required_creator_metadata()
    if contract is not LOGITS_CONTRACT:
        required.pop(OUTPUT_CONTRACT_METADATA_KEY)
    mismatched = sorted(key for key, value in required.items() if metadata.get(key) != value)
    if mismatched:
        raise ValueError("package provenance metadata does not match for " + ", ".join(mismatched))
    try:
        labels = json.loads(metadata.get(LABELS_METADATA_KEY, ""))
    except ValueError:
        labels = None
    if labels != EXPECTED_LABELS:
        raise ValueError(f"package label map {metadata.get(LABELS_METADATA_KEY)!r} is not {EXPECTED_LABELS}")
# Core ML ArrayFeatureType names for each contract's declared output type.
DECLARED_DATA_TYPES = {"int32": "INT32", "float16": "FLOAT16"}


def contract_for(kind: str) -> OutputContract:
    try:
        return CONTRACTS[kind]
    except KeyError:
        raise ValueError(f"unknown output kind {kind!r}; expected one of {OUTPUT_KINDS}") from None


def contract_from_description(
    output_names: Sequence[str], user_defined_metadata: Mapping[str, str]
) -> OutputContract:
    """Identify a package's contract from its outputs and creator metadata.

    A package must agree with itself: a ``logits`` output requires the
    ``logits-v1`` metadata value, and a legacy ``labels`` output must not
    claim any output contract.
    """
    declared = user_defined_metadata.get(OUTPUT_CONTRACT_METADATA_KEY)
    names = list(output_names)
    if names == [LABELS_CONTRACT.output_name] and declared is None:
        return LABELS_CONTRACT
    if names == [LOGITS_CONTRACT.output_name] and declared == LOGITS_OUTPUT_CONTRACT:
        return LOGITS_CONTRACT
    raise ValueError(
        f"inconsistent DentalSegmentator output contract: outputs {names}, "
        f"{OUTPUT_CONTRACT_METADATA_KEY}={declared!r}"
    )


def validate_declared_output(
    contract: OutputContract, shape: Sequence[int], data_type: str
) -> None:
    """Check a package's declared output shape and ArrayFeatureType name."""
    if tuple(int(value) for value in shape) != contract.output_shape:
        raise ValueError(f"{contract.output_name} output declares shape {list(shape)}")
    if data_type != DECLARED_DATA_TYPES[contract.output_dtype]:
        raise ValueError(f"{contract.output_name} output declares data type {data_type}")


def validate_logits(candidate: np.ndarray) -> None:
    if tuple(candidate.shape) != LOGITS_OUTPUT_SHAPE:
        raise ValueError(f"unexpected logits shape: {candidate.shape}")
    if candidate.dtype not in (np.float16, np.float32):
        raise ValueError(f"unexpected logits dtype: {candidate.dtype}")
    if not np.all(np.isfinite(candidate)):
        raise ValueError("logits contain non-finite values")
    # Core ML Tools may widen a Float16 output to a Float32 array; the values
    # must still be exactly representable in Float16.
    if candidate.dtype != np.float16 and not np.array_equal(
        candidate.astype(np.float16).astype(candidate.dtype), candidate
    ):
        raise ValueError("logits are not Float16 values")


def labels_from_logits(logits: np.ndarray) -> np.ndarray:
    """Winning class per voxel; ties resolve to the lowest class like argmax."""
    return np.argmax(logits, axis=1).astype(np.int32, copy=False)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    np.exp(shifted, out=shifted)
    shifted /= np.sum(shifted, axis=1, keepdims=True)
    return shifted


def top_two_margin(logits: np.ndarray) -> np.ndarray:
    ordered = np.partition(logits, CLASS_COUNT - 2, axis=1)
    return ordered[:, CLASS_COUNT - 1] - ordered[:, CLASS_COUNT - 2]


def logit_error_statistics(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    low_margin: float = LOW_MARGIN_LOGIT_THRESHOLD,
) -> dict[str, Any]:
    """Aggregate logit/probability error; returns no per-voxel values."""
    if reference.shape != candidate.shape or reference.ndim != 5 or reference.shape[1] != CLASS_COUNT:
        raise ValueError(
            f"logit shapes must match [N,{CLASS_COUNT},D,H,W]: {reference.shape} vs {candidate.shape}"
        )
    reference = np.asarray(reference, dtype=np.float32)
    candidate = np.asarray(candidate, dtype=np.float32)
    absolute = np.abs(candidate - reference)
    probability_error = np.abs(softmax(candidate.copy()) - softmax(reference.copy()))
    reference_margin = top_two_margin(reference)
    candidate_margin = top_two_margin(candidate)
    disagreement = labels_from_logits(reference) != labels_from_logits(candidate)
    reference_low = reference_margin < low_margin
    voxel_count = int(reference_margin.size)
    disagreement_count = int(np.count_nonzero(disagreement))
    return {
        "logit_max_abs_diff": float(absolute.max()),
        "logit_mean_abs_diff": float(absolute.mean()),
        "logit_p99_9_abs_diff": float(np.quantile(absolute, 0.999)),
        "probability_max_abs_diff": float(probability_error.max()),
        "probability_mean_abs_diff": float(probability_error.mean()),
        "reference_logit_range": [float(reference.min()), float(reference.max())],
        "candidate_logit_range": [float(candidate.min()), float(candidate.max())],
        "low_margin_threshold": low_margin,
        "reference_low_margin_voxels": int(np.count_nonzero(reference_low)),
        "reference_low_margin_fraction": float(np.count_nonzero(reference_low) / voxel_count),
        "candidate_low_margin_fraction": float(np.count_nonzero(candidate_margin < low_margin) / voxel_count),
        "argmax_disagreements": disagreement_count,
        "disagreements_with_low_reference_margin": int(np.count_nonzero(disagreement & reference_low)),
        "max_reference_margin_at_disagreement": (
            float(reference_margin[disagreement].max()) if disagreement_count else None
        ),
    }
