// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

extension DentalSurfaceKitError {
    /// The public error for a failed model load or segmentation, so callers
    /// of `DentalSegmenter.load` and `segment` only ever see
    /// `DentalSurfaceKitError` or `CancellationError`, which passes through
    /// unchanged, like any `DentalSurfaceKitError`.
    ///
    /// - A model that breaks the expected contract becomes `modelNotSupported`.
    /// - A study the model cannot be run on becomes `studyNotSupported`.
    /// - Anything else (a Core ML error, too little memory on iOS, an internal
    ///   consistency check) becomes `segmentationFailed`.
    static func segmentation(_ error: Error) -> Error {
        switch error {
        case is CancellationError, is DentalSurfaceKitError:
            return error
        case DentalSegmentationError.modelContract:
            return DentalSurfaceKitError.modelNotSupported(error.localizedDescription)
        case DentalSegmentationError.studyNotSupported, DentalSegmentationError.regionUnavailable,
             DentalSegmentationSourceError.invalidSourceVolume:
            return DentalSurfaceKitError.studyNotSupported(error.localizedDescription)
        case is DentalSegmentationError, is DentalSegmentationSourceError:
            return DentalSurfaceKitError.segmentationFailed(error.localizedDescription)
        default:
            // Core ML's own errors, and the iOS memory and simulator checks,
            // whose text already says what happened.
            return DentalSurfaceKitError.segmentationFailed(
                "DentalSegmentator could not be loaded or run: \(error.localizedDescription)"
            )
        }
    }
}
