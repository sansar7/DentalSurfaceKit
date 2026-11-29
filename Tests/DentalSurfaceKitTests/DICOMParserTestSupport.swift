// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation
@testable import DentalSurfaceKit

/// Decoded values of one frame, for tests that compare a frame's pixels.
struct DecodedTestPixels {
    /// Sign-biased stored values, as the loader writes them into a volume.
    let values: [UInt16]
    let minimumStored: UInt16
    let maximumStored: UInt16
}

/// Conveniences for tests that inspect or decode a single object. The
/// package itself always inspects every frame (`inspectFrames(url:)`) and
/// decodes slices straight into the volume buffer.
extension DICOMParser {
    /// The first frame of the object at `url`.
    static func inspect(url: URL) throws -> DICOMFileMetadata {
        try inspectFrames(url: url)[0]
    }

    /// Opens the frame's file and decodes it into `destination`.
    static func decodePixels(
        from metadata: DICOMFileMetadata,
        into destination: UnsafeMutableBufferPointer<UInt16>
    ) throws -> (minimumStored: UInt16, maximumStored: UInt16) {
        try withPixelData(from: metadata) { data in
            try decodePixels(from: metadata, data: data, into: destination)
        }
    }

    /// Opens the frame's file and decodes it into a new array.
    static func decodePixels(from metadata: DICOMFileMetadata) throws -> DecodedTestPixels {
        let (count, overflow) = metadata.rows.multipliedReportingOverflow(by: metadata.columns)
        guard !overflow, count > 0, count <= 1 << 28 else {
            throw DICOMLoadError.malformedFile("test frame size")
        }
        var values = [UInt16](repeating: 0, count: count)
        let range = try values.withUnsafeMutableBufferPointer { try decodePixels(from: metadata, into: $0) }
        return DecodedTestPixels(values: values, minimumStored: range.minimumStored,
                                 maximumStored: range.maximumStored)
    }
}
