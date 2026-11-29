// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import XCTest
@testable import DentalSurfaceKit

/// Header inspection reads a bounded prefix of each file and grows it only
/// while the header runs past it. A native object's pixel bytes are never read
/// during a folder scan, yet every offset is still checked against the file.
final class DICOMHeaderInspectionTests: XCTestCase {
    private let rows = 1_024
    private let columns = 1_024

    private func makeFolder() throws -> URL {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("cbct-header-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: folder) }
        return folder
    }

    /// A 1024 × 1024 12-in-16-bit slice (2 MB of pixels) with an optional
    /// private OB element of `privateBytes` placed before Pixel Data.
    private func largeSlice(privateBytes: Int, instance: Int = 1, position: Double = 0) -> Data {
        var file = DICOMWriter()
        file.addUI(group: 0x0002, element: 0x0010, "1.2.840.10008.1.2.1")
        file.addUI(group: 0x0008, element: 0x0018, "1.2.3.4.5.6.\(instance)")
        file.addCS(group: 0x0008, element: 0x0060, "CT")
        file.addText(group: 0x0010, element: 0x0020, vr: "LO", bytes: Data("SYNTH-01".utf8))
        file.addDS(group: 0x0018, element: 0x0050, "0.3")
        file.addUI(group: 0x0020, element: 0x000D, "1.2.3.4")
        file.addUI(group: 0x0020, element: 0x000E, "1.2.3.4.5")
        file.addIS(group: 0x0020, element: 0x0013, "\(instance)")
        file.addDS(group: 0x0020, element: 0x0032, "0\\0\\\(position)")
        file.addDS(group: 0x0020, element: 0x0037, "1\\0\\0\\0\\1\\0")
        file.addUS(group: 0x0028, element: 0x0002, 1)
        file.addCS(group: 0x0028, element: 0x0004, "MONOCHROME2")
        file.addUS(group: 0x0028, element: 0x0010, UInt16(rows))
        file.addUS(group: 0x0028, element: 0x0011, UInt16(columns))
        file.addDS(group: 0x0028, element: 0x0030, "0.3\\0.3")
        file.addUS(group: 0x0028, element: 0x0100, 16)
        file.addUS(group: 0x0028, element: 0x0101, 12)
        file.addUS(group: 0x0028, element: 0x0102, 11)
        file.addUS(group: 0x0028, element: 0x0103, 0)
        file.addDS(group: 0x0028, element: 0x1052, "-1000")
        file.addDS(group: 0x0028, element: 0x1053, "1")
        var data = file.data
        if privateBytes > 0 {
            data += Self.longElementHeader(group: 0x0029, element: 0x1010, vr: "OB", length: privateBytes)
            data += Data(repeating: 0xAB, count: privateBytes)
        }
        let pixels = Self.pixels(instance: instance, count: rows * columns)
        data += Self.longElementHeader(group: 0x7FE0, element: 0x0010, vr: "OW", length: pixels.count * 2)
        pixels.withUnsafeBytes { data.append(contentsOf: $0) }
        return data
    }

    private static func pixels(instance: Int, count: Int) -> [UInt16] {
        (0..<count).map { UInt16(truncatingIfNeeded: $0 &+ instance * 7) & 0x0FFF }
    }

    private static func longElementHeader(group: UInt16, element: UInt16, vr: String, length: Int) -> Data {
        var header = Data()
        for value in [group, element] {
            header.append(UInt8(value & 0xFF))
            header.append(UInt8(value >> 8))
        }
        header.append(contentsOf: Array(vr.utf8))
        header.append(contentsOf: [0, 0])
        for shift in stride(from: 0, to: 32, by: 8) {
            header.append(UInt8((UInt32(length) >> UInt32(shift)) & 0xFF))
        }
        return header
    }

    private func assertSameHeader(
        _ first: DICOMFileMetadata, _ second: DICOMFileMetadata,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(first.url, second.url, file: file, line: line)
        XCTAssertEqual(first.transferSyntax, second.transferSyntax, file: file, line: line)
        XCTAssertEqual(first.sopInstanceUID, second.sopInstanceUID, file: file, line: line)
        XCTAssertEqual(first.seriesInstanceUID, second.seriesInstanceUID, file: file, line: line)
        XCTAssertEqual(first.studyInstanceUID, second.studyInstanceUID, file: file, line: line)
        XCTAssertEqual(first.frameOfReferenceUID, second.frameOfReferenceUID, file: file, line: line)
        XCTAssertEqual(first.seriesDescription, second.seriesDescription, file: file, line: line)
        XCTAssertEqual(first.imageType, second.imageType, file: file, line: line)
        XCTAssertEqual(first.patientIdentifier, second.patientIdentifier, file: file, line: line)
        XCTAssertEqual(first.modality, second.modality, file: file, line: line)
        XCTAssertEqual(first.instanceNumber, second.instanceNumber, file: file, line: line)
        XCTAssertEqual(first.imagePosition, second.imagePosition, file: file, line: line)
        XCTAssertEqual(first.orientation, second.orientation, file: file, line: line)
        XCTAssertEqual(first.rows, second.rows, file: file, line: line)
        XCTAssertEqual(first.columns, second.columns, file: file, line: line)
        XCTAssertEqual(first.pixelSpacingRow, second.pixelSpacingRow, file: file, line: line)
        XCTAssertEqual(first.pixelSpacingColumn, second.pixelSpacingColumn, file: file, line: line)
        XCTAssertEqual(first.sliceThickness, second.sliceThickness, file: file, line: line)
        XCTAssertEqual(first.spacingBetweenSlices, second.spacingBetweenSlices, file: file, line: line)
        XCTAssertEqual(first.samplesPerPixel, second.samplesPerPixel, file: file, line: line)
        XCTAssertEqual(first.photometricInterpretation, second.photometricInterpretation, file: file, line: line)
        XCTAssertEqual(first.numberOfFrames, second.numberOfFrames, file: file, line: line)
        XCTAssertEqual(first.frameIndex, second.frameIndex, file: file, line: line)
        XCTAssertEqual(first.bitsAllocated, second.bitsAllocated, file: file, line: line)
        XCTAssertEqual(first.bitsStored, second.bitsStored, file: file, line: line)
        XCTAssertEqual(first.highBit, second.highBit, file: file, line: line)
        XCTAssertEqual(first.isSigned, second.isSigned, file: file, line: line)
        XCTAssertEqual(first.rescaleSlope, second.rescaleSlope, file: file, line: line)
        XCTAssertEqual(first.rescaleIntercept, second.rescaleIntercept, file: file, line: line)
        XCTAssertEqual(first.rescaleType, second.rescaleType, file: file, line: line)
        XCTAssertEqual(first.windowCenter, second.windowCenter, file: file, line: line)
        XCTAssertEqual(first.windowWidth, second.windowWidth, file: file, line: line)
        XCTAssertEqual(first.pixelPaddingValue, second.pixelPaddingValue, file: file, line: line)
        XCTAssertEqual(first.pixelPaddingRangeLimit, second.pixelPaddingRangeLimit, file: file, line: line)
        XCTAssertEqual(first.pixelDataOffset, second.pixelDataOffset, file: file, line: line)
        XCTAssertEqual(first.pixelDataLength, second.pixelDataLength, file: file, line: line)
        XCTAssertEqual(first.pixelDataValueOffset, second.pixelDataValueOffset, file: file, line: line)
        XCTAssertEqual(first.pixelDataValueLength, second.pixelDataValueLength, file: file, line: line)
        XCTAssertEqual(first.pixelDataVR, second.pixelDataVR, file: file, line: line)
    }

    func testIncrementalHeaderInspectionMatchesTheWholeFileRead() throws {
        let folder = try makeFolder()
        for privateBytes in [0, 300_000] {
            let url = folder.appendingPathComponent("slice-\(privateBytes).dcm")
            let bytes = largeSlice(privateBytes: privateBytes)
            try bytes.write(to: url)
            XCTAssertGreaterThan(bytes.count, 2 * 1_024 * 1_024)

            let incremental = try DICOMParser.inspectFrames(url: url)
            let small = try DICOMParser.inspectFrames(url: url, initialHeaderBytes: 1_024)
            let whole = try DICOMParser.inspectFrames(url: url, initialHeaderBytes: .max)
            XCTAssertEqual(incremental.count, 1)
            XCTAssertEqual(small.count, 1)
            XCTAssertEqual(whole.count, 1)
            assertSameHeader(incremental[0], whole[0])
            assertSameHeader(small[0], whole[0])
            XCTAssertGreaterThan(incremental[0].pixelDataOffset, privateBytes)
            XCTAssertEqual(incremental[0].pixelDataOffset + incremental[0].pixelDataLength, bytes.count)

            // The header digest and offsets taken from the prefix still open
            // the pixels, and decode the same values as the whole-file path.
            let decoded = try DICOMParser.decodePixels(from: incremental[0]).values
            XCTAssertEqual(decoded, try DICOMParser.decodePixels(from: whole[0]).values)
            XCTAssertEqual(Array(decoded.prefix(8)), Array(Self.pixels(instance: 1, count: 8)))
        }
    }

    func testHeaderLargerThanTheFirstPrefixStillLoadsAsAVolume() throws {
        // 300 KB of private data pushes Pixel Data past four doublings of the
        // 64 KB first read.
        let folder = try makeFolder()
        for instance in 1...2 {
            try largeSlice(privateBytes: 300_000, instance: instance, position: Double(instance - 1) * 0.3)
                .write(to: folder.appendingPathComponent("slice\(instance).dcm"))
        }
        let volume = try DICOMSeriesLoader.load(folderURL: folder)
        XCTAssertEqual(volume.slices, 2)
        XCTAssertEqual(volume.columns, columns)
        XCTAssertEqual(volume.rows, rows)
        XCTAssertEqual(try DICOMParser.inspectFrames(url: folder.appendingPathComponent("slice1.dcm"))[0].patientIdentifier,
                       "SYNTH-01")
        XCTAssertEqual(volume.info.ignoredFileCount, 0)
        for instance in 1...2 {
            XCTAssertEqual(volume.rawVoxel(x: 5, y: 0, z: instance - 1),
                           Self.pixels(instance: instance, count: 6)[5])
        }
    }

    func testTruncatedPixelBytesAreRejectedWithoutReadingThem() throws {
        // The header fits in the first read; the rejection must come from the
        // file size, not from bytes the inspection never loads.
        let folder = try makeFolder()
        let url = folder.appendingPathComponent("truncated.dcm")
        let bytes = largeSlice(privateBytes: 0)
        try bytes.prefix(bytes.count - 1_024).write(to: url)
        var inspectedBytes = 0
        XCTAssertThrowsError(try DICOMParser.inspectFrames(url: url, headerReadObserver: { inspectedBytes += $0 })) { error in
            guard case .malformedFile? = error as? DICOMLoadError else {
                return XCTFail("Expected a malformed-file rejection, received \(error)")
            }
        }
        XCTAssertEqual(inspectedBytes, DICOMParser.initialHeaderReadLength,
                       "A complete pixel header must reject truncation without reading the remaining pixel bytes")
        XCTAssertThrowsError(try DICOMParser.inspectFrames(url: url, initialHeaderBytes: .max))
    }

    func testMalformedHeaderBeyondTheFirstPrefixIsStillRejected() throws {
        // Corrupting a length deep inside the private element's successor
        // header: the grown prefix must report the error, not loop or accept.
        let folder = try makeFolder()
        let url = folder.appendingPathComponent("corrupt.dcm")
        var bytes = largeSlice(privateBytes: 300_000)
        let pixelTag = try XCTUnwrap(bytes.range(of: Data([0xE0, 0x7F, 0x10, 0x00, 0x4F, 0x57])))
        bytes.replaceSubrange((pixelTag.lowerBound + 8)..<(pixelTag.lowerBound + 12), with: [0xFF, 0xFF, 0xFF, 0x7F])
        try bytes.write(to: url)
        XCTAssertThrowsError(try DICOMParser.inspectFrames(url: url))
    }

    func testInvalidAttributeValuesDoNotReadTheRemainingPixelPayload() throws {
        let folder = try makeFolder()
        for invalidAttribute in ["representation", "slope"] {
            let url = folder.appendingPathComponent("invalid-\(invalidAttribute).dcm")
            var bytes = largeSlice(privateBytes: 0)
            let tag = invalidAttribute == "representation"
                ? Data([0x28, 0, 0x03, 0x01, 0x55, 0x53])
                : Data([0x28, 0, 0x53, 0x10, 0x44, 0x53])
            let element = try XCTUnwrap(bytes.range(of: tag))
            bytes[element.lowerBound + 8] = invalidAttribute == "representation" ? 2 : 0x30
            try bytes.write(to: url)
            var inspectedBytes = 0
            XCTAssertThrowsError(try DICOMParser.inspectFrames(url: url, headerReadObserver: { inspectedBytes += $0 })) { error in
                guard case .malformedFile? = error as? DICOMLoadError else {
                    return XCTFail("Expected malformed \(invalidAttribute), received \(error)")
                }
            }
            XCTAssertEqual(inspectedBytes, DICOMParser.initialHeaderReadLength,
                           "The invalid value is complete; reading pixels cannot make it valid")
        }
    }
}
