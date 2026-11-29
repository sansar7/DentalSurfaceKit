// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation
import XCTest
@testable import DentalSurfaceKit

/// A folder scan copies a bounded header prefix into memory, never a whole
/// large file. Synthetic files only; no scan or patient data.
final class HeaderPrefixTests: XCTestCase {
    private func temporaryFolder() throws -> URL {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("header-prefix-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: folder) }
        return folder
    }

    /// A 16 × 16 slice whose header carries `privateBytes` of private OB data
    /// before Pixel Data, like an object with an embedded blob.
    private static func slice(privateBytes: Int) -> Data {
        var file = DICOMFixtureBuilder.ctSlice(transferSyntax: "1.2.840.10008.1.2.1", rows: 16, columns: 16,
                                               bitsStored: 12, signed: false, instance: 1, position: 0)
        file.raw(DICOMFixtureBuilder.elementBytes(0x0029_1010, "OB", Data(repeating: 0xAB, count: privateBytes)))
        file.nativePixelData((0..<256).map { UInt16(($0 * 7) & 0x0FFF) })
        return file.data
    }

    func testHeaderPastTheIncrementalLimitIsParsedFromTheMappedFile() throws {
        let url = try temporaryFolder().appendingPathComponent("blob.dcm")
        let bytes = Self.slice(privateBytes: 6 * 1_024 * 1_024)
        try bytes.write(to: url)
        var copied = 0
        let incremental = try DICOMParser.inspectFrames(url: url, headerReadObserver: { copied += $0 })
        // The heap copy stops growing at the limit instead of doubling until
        // it holds the whole 6 MB element, parsed again at every step.
        XCTAssertLessThanOrEqual(copied, DICOMParser.maximumIncrementalHeaderBytes)
        let whole = try DICOMParser.inspectFrames(url: url, initialHeaderBytes: .max)
        XCTAssertEqual(incremental.count, 1)
        XCTAssertEqual(whole.count, 1)
        XCTAssertEqual(incremental[0].pixelDataOffset, whole[0].pixelDataOffset)
        XCTAssertEqual(incremental[0].pixelDataOffset + incremental[0].pixelDataLength, bytes.count)
        XCTAssertEqual(incremental[0].rows, 16)
        XCTAssertEqual(try DICOMParser.decodePixels(from: incremental[0]).values,
                       try DICOMParser.decodePixels(from: whole[0]).values)
    }

    func testFileThatOnlyResemblesABareDatasetIsRejectedWithoutCopyingItWhole() throws {
        // A raw dump beside a scan can start like an implicit VR dataset: a
        // 6 MB "value", then a length past the end of the file. The scan used
        // to copy the whole file into memory in doubling steps first.
        let length = 6 * 1_024 * 1_024
        var bytes = Data([0x08, 0x00, 0x10, 0x00]) + DICOMFixtureBuilder.u32(UInt32(length))
        bytes += Data(repeating: 0x01, count: length)
        bytes += Data([0x08, 0x00, 0x20, 0x00]) + DICOMFixtureBuilder.u32(0x7FFF_FFF0)
        let url = try temporaryFolder().appendingPathComponent("volume.raw")
        try bytes.write(to: url)
        var copied = 0
        XCTAssertThrowsError(try DICOMParser.inspectFrames(url: url, headerReadObserver: { copied += $0 })) { error in
            guard case .malformedFile? = error as? DICOMLoadError else {
                return XCTFail("Expected a malformed-file rejection, received \(error)")
            }
        }
        XCTAssertLessThanOrEqual(copied, DICOMParser.maximumIncrementalHeaderBytes)
    }

}
