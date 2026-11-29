// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// Stored values that fill the area outside a CBCT's reconstructed field of
/// view instead of imaging anything.
///
/// Declared by DICOM Pixel Padding Value (0028,0120), with Pixel Padding
/// Range Limit (0028,0121) when present, or detected at import by
/// `PixelPaddingDetector`. Some exports fill the region outside the
/// reconstruction cylinder with a constant far below air. Left in, it would
/// widen the default window and form a class of its own in the histogram
/// behind the Smooth surface's air threshold.
///
/// Reconstruction blends the padding into the voxels beside it and into the
/// slice border, where the cylinder can run past the grid, so the image range
/// is measured away from both. The default window and that histogram leave
/// out the padding and every value beyond the image range on the padding's
/// side. The voxels themselves keep every value.
struct PixelPadding: Hashable, Sendable {
    enum Source: String, Hashable, Sendable {
        /// Pixel Padding Value, and Pixel Padding Range Limit when present.
        case declared
        /// A constant at the lowest modality value that fills the region
        /// outside a centred cylinder, well apart from the image values.
        case detected
    }

    /// Padded values, inclusive, in the sign-biased stored encoding.
    let storedValues: ClosedRange<UInt16>
    let source: Source
    /// The image's stored range: the study's values without the padding.
    /// On the padding's side it ends where one in a thousand voxels away
    /// from padding and the slice border lie beyond, because blend and
    /// artefact values reach far past the image there.
    let imageStoredValues: ClosedRange<UInt16>
    /// Shares of all voxels that are padding, and beside it or on the slice
    /// border, estimated from the detector's sample.
    let paddedFraction: Double
    let rimFraction: Double

    /// One in this many voxels on the padding's side lies beyond the image
    /// range.
    static let edgeQuantile = 0.001

    @inline(__always)
    static func contains(_ values: ClosedRange<UInt16>, _ stored: UInt16) -> Bool {
        stored &- values.lowerBound <= values.upperBound &- values.lowerBound
    }

    /// Whether voxel (`x`, `y`) of `slice` is padding, lies on the slice
    /// border, or has padding among its eight neighbours in the slice.
    @inline(__always)
    static func isPaddingOrRim(
        _ values: ClosedRange<UInt16>,
        slice: UnsafePointer<UInt16>, x: Int, y: Int, columns: Int, rows: Int
    ) -> Bool {
        guard x > 0, y > 0, x < columns - 1, y < rows - 1 else { return true }
        let centre = slice + y * columns + x
        let above = centre - columns
        let below = centre + columns
        return contains(values, centre[0])
            || contains(values, above[-1]) || contains(values, above[0]) || contains(values, above[1])
            || contains(values, centre[-1]) || contains(values, centre[1])
            || contains(values, below[-1]) || contains(values, below[0]) || contains(values, below[1])
    }

    /// The stored values `VolumeHistogram` leaves out: the padding values,
    /// and every value below `lowerLimit` or above `upperLimit`.
    struct ExcludedValues: Sendable {
        let padding: ClosedRange<UInt16>
        /// Stored values below `lowerLimit` or above `upperLimit` lie beyond
        /// the image range on the padding's side.
        let lowerLimit: Int
        let upperLimit: Int
    }

    var excludedValues: ExcludedValues {
        let image = imageStoredValues
        return ExcludedValues(
            padding: storedValues,
            lowerLimit: storedValues.upperBound < image.lowerBound ? Int(image.lowerBound) : Int.min,
            upperLimit: storedValues.lowerBound > image.upperBound ? Int(image.upperBound) : Int.max
        )
    }
}

extension DICOMSeriesInfo {
    /// Modality values of a stored range, low to high whatever the sign of
    /// the slope.
    func modalityRange(of stored: ClosedRange<UInt16>) -> ClosedRange<Double> {
        let first = Double(stored.lowerBound) * valueSlope + valueIntercept
        let last = Double(stored.upperBound) * valueSlope + valueIntercept
        return min(first, last)...max(first, last)
    }
}
