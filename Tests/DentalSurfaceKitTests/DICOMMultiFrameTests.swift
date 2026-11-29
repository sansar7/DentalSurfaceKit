// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import CoreGraphics
import CryptoKit
import XCTest
import zlib
@testable import DentalSurfaceKit

final class DICOMMultiFrameTests: XCTestCase {
    private let patterns: [[UInt16]] = [
        [0, 1, 127, 255, 256, 32768, 65535, 12345],
        [65535, 32768, 300, 200, 100, 2, 1, 0],
        [10, 20, 30, 40, 50, 60, 70, 80]
    ]

    private func write(_ data: Data, extension suffix: String = "dcm") throws -> URL {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: folder) }
        let url = folder.appendingPathComponent("synthetic.\(suffix)")
        try data.write(to: url)
        return url
    }

    private func fixture(
        compressed: Bool = true, bits: Int = 16, signed: Bool = true,
        bitsStored: Int? = nil, highBit: Int? = nil,
        undefinedLengths: Bool = true, sharedGeometry: Bool = false,
        offsetTable: Bool = true, badOffset: Bool = false,
        declaredFrames: Int = 3, positions: [Double] = [0.6, 0.3, 0],
        omitPosition: Bool = false, slopePerFrame: [Double]? = nil,
        duplicateSharedOrientation: Bool = false, truncatedPixels: Bool = false,
        customRLE: Data? = nil, rows: Int = 2, columns: Int = 4,
        nativePatterns: [[UInt16]]? = nil, pixelVR: String = "OW"
    ) -> Data {
        var data = Data(repeating: 0, count: 128) + Data("DICM".utf8)
        data += .text(0x0002_0010, "UI", compressed ? "1.2.840.10008.1.2.5" : "1.2.840.10008.1.2.1")
        data += .text(0x0008_0060, "CS", "CT")
        data += .text(0x0020_000D, "UI", "1.2.3.4")
        data += .text(0x0020_000E, "UI", "1.2.3.4.5")
        data += .us(0x0028_0002, 1)
        data += .text(0x0028_0004, "CS", "MONOCHROME2")
        data += .text(0x0028_0008, "IS", "\(declaredFrames)")
        data += .us(0x0028_0010, UInt16(rows)) + .us(0x0028_0011, UInt16(columns))
        data += .us(0x0028_0100, UInt16(bits)) + .us(0x0028_0101, UInt16(bitsStored ?? bits))
        data += .us(0x0028_0102, UInt16(highBit ?? (bits - 1))) + .us(0x0028_0103, signed ? 1 : 0)
        let spacing = Data.text(0x0018_0050, "DS", "0.3") + .text(0x0028_0030, "DS", "0.3\\0.4")
        let orientation = Data.text(0x0020_0037, "DS", "1\\0\\0\\0\\1\\0")
        let rescale = Data.text(0x0028_1052, "DS", "-10") + .text(0x0028_1053, "DS", "2")
            + .text(0x0028_1054, "LO", "HU")
        if sharedGeometry {
            var macros = Data.sequence(0x0028_9110, [spacing], undefined: undefinedLengths)
                + .sequence(0x0020_9116, [orientation], undefined: undefinedLengths)
            if slopePerFrame == nil { macros += .sequence(0x0028_9145, [rescale], undefined: undefinedLengths) }
            data += .sequence(0x5200_9229, [macros], undefined: undefinedLengths)
        } else {
            data += spacing
            if slopePerFrame == nil { data += rescale }
        }
        let perFrame = positions.enumerated().map { index, z in
            var macros = Data()
            if !omitPosition {
                macros += .sequence(0x0020_9113, [.text(0x0020_0032, "DS", "-2\\-3\\\(z)")], undefined: undefinedLengths)
            }
            if !sharedGeometry || duplicateSharedOrientation {
                macros += .sequence(0x0020_9116, [orientation], undefined: undefinedLengths)
            }
            if let slopes = slopePerFrame {
                let map = Data.text(0x0028_1052, "DS", "-10") + .text(0x0028_1053, "DS", "\(slopes[index])")
                macros += .sequence(0x0028_9145, [map], undefined: undefinedLengths)
            }
            // Referenced-image geometry must not override the current frame.
            macros += .sequence(0x0008_2112, [.text(0x0020_0032, "DS", "999\\999\\999")], undefined: undefinedLengths)
            return macros
        }
        data += .sequence(0x5200_9230, perFrame, undefined: undefinedLengths)
        if compressed {
            let frames = patterns.prefix(positions.count).map { customRLE ?? Data.rle($0, bits: bits) }
            var table = Data()
            var offset: UInt32 = badOffset ? 2 : 0
            if offsetTable {
                for frame in frames { table += .u32(offset); offset += UInt32(frame.count + 8) }
            }
            var payload = Data.item(table)
            for frame in frames { payload += .item(frame) }
            payload += .delimiter(0xE0DD)
            data += .element(0x7FE0_0010, "OB", payload, undefined: true)
        } else {
            var pixels = Data()
            for value in (nativePatterns ?? patterns).prefix(positions.count).flatMap({ $0 }) {
                pixels += bits == 8 ? Data([UInt8(truncatingIfNeeded: value)]) : .u16(value)
            }
            if !pixels.count.isMultiple(of: 2) { pixels.append(0) }
            if truncatedPixels { pixels.removeLast() }
            data += .element(0x7FE0_0010, pixelVR, pixels)
        }
        return data
    }

    func testRLESignedMultiFrameFilePreservesValuesAndSortsDescendingPositions() throws {
        let url = try write(fixture())
        let frames = try DICOMParser.inspectFrames(url: url)
        XCTAssertEqual(frames.count, 3)
        XCTAssertEqual(frames.map(\.frameIndex), [0, 1, 2])
        let volume = try DICOMSeriesLoader.load(sourceURL: url)
        XCTAssertEqual(volume.slices, 3)
        XCTAssertEqual(volume.info.sourceFileCount, 1)
        XCTAssertEqual(volume.info.ignoredFileCount, 0)
        XCTAssertEqual(volume.info.spacing.slice, 0.3, accuracy: 0.000001)
        XCTAssertEqual(volume.info.spacing.column, 0.4)
        XCTAssertEqual(volume.info.spacing.row, 0.3)
        XCTAssertEqual(volume.info.firstImagePosition?.z, 0)
        for (slice, pattern) in patterns.reversed().enumerated() {
            for (index, packed) in pattern.enumerated() {
                XCTAssertEqual(volume.storage.pointer[slice * 8 + index], packed ^ 0x8000)
                XCTAssertEqual(volume.modalityValue(stored: packed ^ 0x8000), Double(Int16(bitPattern: packed)) * 2 - 10)
            }
        }
    }

    func testUncompressedAndRLEHaveIdenticalVolumePixels() throws {
        let native = try DICOMSeriesLoader.load(sourceURL: write(fixture(compressed: false)))
        let rle = try DICOMSeriesLoader.load(sourceURL: write(fixture()))
        for index in 0..<native.voxelCount { XCTAssertEqual(native.storage.pointer[index], rle.storage.pointer[index]) }
    }

    func testMultiFrameDecodingUsesTheInspectedFileAcrossAtomicReplacement() throws {
        for compressed in [false, true] {
            let url = try write(fixture(compressed: compressed))
            let frames = try DICOMParser.inspectFrames(url: url)
            // A file provider can atomically replace the selected URL after
            // inspection. Pixel offsets must still address the inspected data.
            try Data("replacement file".utf8).write(to: url, options: .atomic)
            for (index, frame) in frames.enumerated() {
                XCTAssertEqual(try DICOMParser.decodePixels(from: frame).values,
                               patterns[index].map { $0 ^ 0x8000 })
            }
        }
    }

    func testDiscardedMultiFrameInspectionRejectsChangedHeaderWhenReopened() throws {
        for compressed in [false, true] {
            let url = try write(fixture(compressed: compressed))
            let frames = try DICOMParser.inspectFrames(url: url, retainingMultiFrameData: false)
            // Folder inspection deliberately releases candidate data. A file
            // provider replacing it must not make the old positions describe
            // newly read frames, even when byte counts and pixel offsets agree.
            try fixture(compressed: compressed, positions: [3.6, 3.3, 3])
                .write(to: url, options: .atomic)
            for frame in frames {
                XCTAssertThrowsError(try DICOMParser.decodePixels(from: frame))
            }
        }
    }

    func testFolderDecodesFramesFromMultipleObjectsIntoTheirSortedOffsets() throws {
        for compressed in [false, true] {
            let first = try write(fixture(compressed: compressed))
            let second = first.deletingLastPathComponent().appendingPathComponent("second.dcm")
            try fixture(compressed: compressed, positions: [1.5, 1.2, 0.9]).write(to: second)
            let volume = try DICOMSeriesLoader.load(folderURL: first.deletingLastPathComponent())
            XCTAssertEqual(volume.slices, 6)
            XCTAssertEqual(volume.info.sourceFileCount, 2)
            XCTAssertEqual(volume.info.spacing.slice, 0.3, accuracy: 0.000_001)
            for slice in 0..<6 {
                for (index, value) in patterns[2 - slice % 3].enumerated() {
                    XCTAssertEqual(volume.storage.pointer[slice * 8 + index], value ^ 0x8000)
                }
            }
        }
    }

    func testSingleFrameRLEAndNativeFilesOpenDirectly() throws {
        for compressed in [false, true] {
            let url = try write(fixture(compressed: compressed, declaredFrames: 1, positions: [0]))
            let volume = try DICOMSeriesLoader.load(sourceURL: url)
            XCTAssertEqual(volume.slices, 1)
            XCTAssertEqual(volume.info.sourceFileCount, 1)
            XCTAssertEqual(volume.info.spacing.slice, 0.3)
            XCTAssertEqual(try DICOMParser.decodePixels(from: DICOMParser.inspect(url: url)).values,
                           patterns[0].map { $0 ^ 0x8000 })
        }
    }

    func testImplicitVRMultiFrameFunctionalGroups() throws {
        let explicit = fixture(compressed: false, undefinedLengths: false, sharedGeometry: true)
        let meta = Data.text(0x0002_0010, "UI", "1.2.840.10008.1.2.1")
        let implicit = explicit.prefix(132) + Data.text(0x0002_0010, "UI", "1.2.840.10008.1.2")
            + Data.implicitDataset(Data(explicit.dropFirst(132 + meta.count)))
        let volume = try DICOMSeriesLoader.load(sourceURL: write(implicit))
        XCTAssertEqual(volume.slices, 3)
        XCTAssertEqual(volume.info.spacing.slice, 0.3, accuracy: 0.000001)
        XCTAssertEqual(volume.storage.pointer[0], patterns[2][0] ^ 0x8000)
        XCTAssertEqual(volume.info.rescaleSlope, 2)
    }

    private func reencoded(_ native: Data, syntax: String) throws -> Data {
        let oldMeta = Data.text(0x0002_0010, "UI", "1.2.840.10008.1.2.1")
        let dataset = Data(native.dropFirst(132 + oldMeta.count))
        let encoded = syntax == "1.2.840.10008.1.2.2"
            ? dataset.bigEndianDataset() : try dataset.rawDeflate()
        // Meta elements after Transfer Syntax still use little-endian lengths.
        let meta = Data.text(0x0002_0010, "UI", syntax) + .text(0x0002_0012, "UI", "1.2.3.4.99")
        return Data(native.prefix(132)) + .element(0x0002_0000, "UL", .u32(UInt32(meta.count))) + meta + encoded
    }

    func testDeflatedFolderInspectionReleasesCandidatesAndDecodeRetainsItsReservation() throws {
        let budget = DICOMInflationBudget(maximumBytes: 16_384)
        let url = try write(reencoded(fixture(compressed: false), syntax: "1.2.840.10008.1.2.1.99"))
        let frames = try DICOMParser.inspectFrames(url: url, retainingMultiFrameData: false,
                                                   inflationBudget: budget)
        // Candidate metadata must not retain inflation allocations for every
        // series in a folder. The entire budget is available after inspection.
        try budget.reserve(budget.maximumBytes)
        budget.release(budget.maximumBytes)
        try DICOMParser.withPixelData(from: frames[0], inflationBudget: budget) { data in
            XCTAssertThrowsError(try budget.reserve(budget.maximumBytes))
            for (index, frame) in frames.enumerated() {
                var pixels = [UInt16](repeating: 0, count: patterns[index].count)
                _ = try pixels.withUnsafeMutableBufferPointer {
                    try DICOMParser.decodePixels(from: frame, data: data, into: $0)
                }
                XCTAssertEqual(pixels, patterns[index].map { $0 ^ 0x8000 })
            }
        }
        // Reopened bytes stay budgeted for the entire decode, then release.
        try budget.reserve(budget.maximumBytes)
        budget.release(budget.maximumBytes)
    }

    func testDeflatedFolderReopenValidatesFileMetaAndDatasetHeaders() throws {
        let syntax = "1.2.840.10008.1.2.1.99"
        for changeFileMeta in [false, true] {
            let original = try reencoded(fixture(compressed: false), syntax: syntax)
            let url = try write(original)
            let frames = try DICOMParser.inspectFrames(url: url, retainingMultiFrameData: false)
            var replacement = try reencoded(fixture(compressed: false, positions: [3.6, 3.3, 3]), syntax: syntax)
            if changeFileMeta {
                replacement = original
                let uid = try XCTUnwrap(replacement.range(of: Data("1.2.3.4.99".utf8)))
                replacement.replaceSubrange(uid, with: Data("1.2.3.4.98".utf8))
            }
            try replacement.write(to: url, options: .atomic)
            XCTAssertThrowsError(try DICOMParser.decodePixels(from: frames[0]))
        }
    }

    func testDeflatedRetainedInspectionSurvivesReplacementAndReopenHonorsCancellation() throws {
        let url = try write(reencoded(fixture(compressed: false), syntax: "1.2.840.10008.1.2.1.99"))
        let retained = try DICOMParser.inspectFrames(url: url)
        let discarded = try DICOMParser.inspectFrames(url: url, retainingMultiFrameData: false)
        let cancellation = DICOMLoadCancellation()
        cancellation.cancel()
        XCTAssertThrowsError(try DICOMParser.withPixelData(from: discarded[0], cancellation: cancellation) { _ in
            XCTFail("Cancelled inflation must not start decoding")
        }) { error in
            guard case DICOMLoadError.loadCancelled = error else {
                return XCTFail("Expected load cancellation, got \(error)")
            }
        }
        try Data("replacement file".utf8).write(to: url, options: .atomic)
        XCTAssertEqual(try DICOMParser.decodePixels(from: retained[0]).values, patterns[0].map { $0 ^ 0x8000 })
    }

    func testBigEndianAndDeflatedMultiFramePreservePixelsGeometryAndRescale() throws {
        for syntax in ["1.2.840.10008.1.2.2", "1.2.840.10008.1.2.1.99"] {
            for undefined in [false, true] {
                for signed in [false, true] {
                    let source = fixture(compressed: false, signed: signed,
                                         undefinedLengths: undefined, sharedGeometry: true)
                    let original = try DICOMSeriesLoader.load(sourceURL: write(source))
                    let url = try write(reencoded(source, syntax: syntax))
                    let metadata = try DICOMParser.inspectFrames(url: url)
                    XCTAssertEqual(metadata.map(\.transferSyntax), Array(repeating: syntax, count: 3))
                    let converted = try DICOMSeriesLoader.load(sourceURL: url)
                    XCTAssertEqual(converted.slices, original.slices)
                    XCTAssertEqual(converted.info.spacing.column, original.info.spacing.column)
                    XCTAssertEqual(converted.info.spacing.slice, original.info.spacing.slice)
                    XCTAssertEqual(converted.info.firstImagePosition?.z, original.info.firstImagePosition?.z)
                    XCTAssertEqual(converted.info.orientation.normal.z, 1)
                    XCTAssertEqual(converted.info.rescaleSlope, 2)
                    for index in 0..<converted.voxelCount {
                        XCTAssertEqual(converted.storage.pointer[index], original.storage.pointer[index])
                    }
                }
            }
        }
    }

    func testBigEndianSignedHighBitAndScalarRemainder() throws {
        let values: [[UInt16]] = [[0, 0x1000, 0x7FFF, 0x8000, 0xF000, 0xABCD, 33, 99, 255]]
        let source = fixture(compressed: false, bitsStored: 12, highBit: 14,
                             declaredFrames: 1, positions: [0], rows: 3, columns: 3,
                             nativePatterns: values)
        let frame = try DICOMParser.inspect(url: write(reencoded(source, syntax: "1.2.840.10008.1.2.2")))
        XCTAssertEqual(try DICOMParser.decodePixels(from: frame).values,
                       values[0].map { (($0 >> 3) & 0xFFF) ^ 0x800 })
    }

    func testBigEndianEightBitOBAndOWWithOddFrameLengths() throws {
        let values: [[UInt16]] = [[1, 2, 3], [127, 128, 255], [90, 60, 30]]
        for vr in ["OB", "OW"] {
            let source = fixture(compressed: false, bits: 8, signed: false,
                                 rows: 1, columns: 3, nativePatterns: values, pixelVR: vr)
            let frames = try DICOMParser.inspectFrames(url: write(reencoded(source, syntax: "1.2.840.10008.1.2.2")))
            for (index, frame) in frames.enumerated() {
                XCTAssertEqual(try DICOMParser.decodePixels(from: frame).values, values[index])
            }
        }
    }

    func testBigEndianTruncatedPixelsAndWrongDeclaredByteOrderAreRejected() throws {
        let source = fixture(compressed: false)
        var bigEndian = try reencoded(source, syntax: "1.2.840.10008.1.2.2")
        bigEndian.removeLast()
        XCTAssertThrowsError(try DICOMParser.inspectFrames(url: write(bigEndian)))
        let wrongOrder = Data(source.prefix(132)) + .text(0x0002_0010, "UI", "1.2.840.10008.1.2.2")
            + Data(source.dropFirst(132 + Data.text(0x0002_0010, "UI", "1.2.840.10008.1.2.1").count))
        XCTAssertThrowsError(try DICOMParser.inspectFrames(url: write(wrongOrder)))
        let invalidVR = fixture(compressed: false, pixelVR: "OB")
        XCTAssertThrowsError(try DICOMParser.inspectFrames(url: write(reencoded(invalidVR, syntax: "1.2.840.10008.1.2.2"))))
    }

    func testDeflatedTruncatedTrailingAndWrappedStreamsAreRejected() throws {
        let source = fixture(compressed: false)
        let valid = try reencoded(source, syntax: "1.2.840.10008.1.2.1.99")
        var truncated = valid
        truncated.removeLast(8)
        let trailing = valid + Data([1, 2])
        let oldMeta = Data.text(0x0002_0010, "UI", "1.2.840.10008.1.2.1")
        let body = Data(source.dropFirst(132 + oldMeta.count))
        let wrapped = Data(source.prefix(132)) + .text(0x0002_0010, "UI", "1.2.840.10008.1.2.1.99")
            + (try body.rawDeflate(windowBits: MAX_WBITS))
        for invalid in [truncated, trailing, wrapped] {
            XCTAssertThrowsError(try DICOMParser.inspectFrames(url: write(invalid)))
        }
    }

    func testFileMetaGroupLengthProtectsDeflateBoundaryAndRejectsMismatch() throws {
        let source = fixture(compressed: false)
        let oldMeta = Data.text(0x0002_0010, "UI", "1.2.840.10008.1.2.1")
        let body = Data(source.dropFirst(132 + oldMeta.count))
        // A valid non-final, empty fixed-Huffman block starts 02 00 and
        // therefore resembles a little-endian group 0002. An empty stored
        // block then realigns the following independently deflated dataset.
        let encoded = Data([0x02, 0x00, 0x00, 0x00, 0xFF, 0xFF]) + (try body.rawDeflate())
        let meta = Data.text(0x0002_0010, "UI", "1.2.840.10008.1.2.1.99")
        let file = Data(source.prefix(132)) + .element(0x0002_0000, "UL", .u32(UInt32(meta.count))) + meta + encoded
        let loaded = try DICOMSeriesLoader.load(sourceURL: write(file))
        XCTAssertEqual(loaded.slices, 3)
        XCTAssertEqual(loaded.storage.pointer[0], patterns[2][0] ^ 0x8000)
        var shortMeta = file
        shortMeta.replaceSubrange(140..<144, with: Data.u32(UInt32(meta.count - 2)))
        XCTAssertThrowsError(try DICOMParser.inspectFrames(url: write(shortMeta)))
        var longMeta = file
        longMeta.replaceSubrange(140..<144, with: Data.u32(UInt32(meta.count + 2)))
        XCTAssertThrowsError(try DICOMParser.inspectFrames(url: write(longMeta)))
    }

    func testDeflatedMemoryBudgetIsSharedAndReleasedAfterFailureAndSuccess() throws {
        let budget = DICOMInflationBudget(maximumBytes: 80)
        let large = try Data(repeating: 7, count: 200).rawDeflate()
        XCTAssertThrowsError(try DICOMInflatedDataset(compressed: large, offset: 0,
                                                     cancellation: .init(), budget: budget)) { error in
            guard case DICOMLoadError.decompressionMemoryLimit = error else {
                return XCTFail("Unexpected error: \(error)")
            }
        }
        let small = try Data(repeating: 9, count: 60).rawDeflate()
        var first: DICOMInflatedDataset? = try DICOMInflatedDataset(compressed: small, offset: 0,
                                                                 cancellation: .init(), budget: budget)
        XCTAssertEqual(first?.data.count, 60)
        XCTAssertThrowsError(try DICOMInflatedDataset(compressed: small, offset: 0,
                                                     cancellation: .init(), budget: budget))
        first = nil
        XCTAssertNoThrow(try DICOMInflatedDataset(compressed: small, offset: 0,
                                                 cancellation: .init(), budget: budget))
    }

    func testDeflatedCancellationAndTruncationReleaseBudget() throws {
        let budget = DICOMInflationBudget(maximumBytes: 300_000)
        let source = Data(repeating: 9, count: 200_000)
        let compressed = try source.rawDeflate()
        let cancellation = DICOMLoadCancellation()
        cancellation.cancel()
        XCTAssertThrowsError(try DICOMInflatedDataset(compressed: compressed, offset: 0,
                                                     cancellation: cancellation, budget: budget))
        XCTAssertThrowsError(try DICOMInflatedDataset(compressed: Data(compressed.dropLast(8)), offset: 0,
                                                     cancellation: .init(), budget: budget))
        let valid = try DICOMInflatedDataset(compressed: compressed, offset: 0,
                                             cancellation: .init(), budget: budget)
        XCTAssertEqual(valid.data, source)
    }

    func testDeflatedInflationRechecksLiveHeadroomAndRecoversWithoutLeakingReservations() throws {
        let headroom = InflationTestHeadroom(DICOMInflationBudget.mobileMemoryReserve + 1_024)
        let budget = DICOMInflationBudget(maximumBytes: 120, availableMemory: { headroom.value })
        let compressed = try Data(repeating: 9, count: 60).rawDeflate()
        var first: DICOMInflatedDataset? = try DICOMInflatedDataset(
            compressed: compressed, offset: 0, cancellation: .init(), budget: budget
        )
        XCTAssertEqual(first?.data.count, 60)
        // The fixed aggregate budget still has room, but a changed app
        // allowance must stop a second dataset before its retained allocation.
        headroom.value = DICOMInflationBudget.mobileMemoryReserve
        XCTAssertThrowsError(try DICOMInflatedDataset(
            compressed: compressed, offset: 0, cancellation: .init(), budget: budget
        )) { error in
            guard case DICOMLoadError.decompressionMemoryLimit = error else {
                return XCTFail("Unexpected error: \(error)")
            }
        }
        headroom.value = DICOMInflationBudget.mobileMemoryReserve + 1_024
        var second: DICOMInflatedDataset? = try DICOMInflatedDataset(
            compressed: compressed, offset: 0, cancellation: .init(), budget: budget
        )
        XCTAssertEqual(second?.data.count, 60)
        XCTAssertThrowsError(try budget.reserve(1), "Live headroom must not bypass the aggregate limit")
        first = nil
        second = nil
        XCTAssertNoThrow(try budget.reserve(120), "A failed headroom check must not retain a reservation")
        budget.release(120)
    }

    func testInflationPreservesHeadroomForGrowthAndHandlesZeroAllowance() throws {
        let headroom = InflationTestHeadroom(0)
        let budget = DICOMInflationBudget(maximumBytes: 1_024, availableMemory: { headroom.value })
        XCTAssertThrowsError(try budget.reserve(1))
        headroom.value = DICOMInflationBudget.mobileMemoryReserve + 100
        XCTAssertThrowsError(try budget.reserve(51), "At least half the post-reserve allowance stays free")
        XCTAssertNoThrow(try budget.reserve(50))
        budget.release(50)
        XCTAssertThrowsError(try budget.reserve(1, transientBytes: 50), "Growing Data must budget for its existing allocation being copied")
        XCTAssertNoThrow(try budget.reserve(1, transientBytes: 49))
        budget.release(1)
        headroom.value = nil
        XCTAssertNoThrow(try budget.reserve(1_024), "Host/simulator fallback still uses the aggregate cap")
        budget.release(1_024)

        // Exercise actual multi-chunk Data growth, not only budget arithmetic:
        // the first 64 KiB fits, but copying it for the next chunk must fail.
        let growthHeadroom = InflationTestHeadroom(DICOMInflationBudget.mobileMemoryReserve + 190_000)
        let growthBudget = DICOMInflationBudget(maximumBytes: 200_000, availableMemory: { growthHeadroom.value })
        let largeCompressed = try Data(repeating: 7, count: 131_072).rawDeflate()
        XCTAssertThrowsError(try DICOMInflatedDataset(
            compressed: largeCompressed, offset: 0, cancellation: .init(), budget: growthBudget
        )) { error in
            guard case DICOMLoadError.decompressionMemoryLimit = error else {
                return XCTFail("Unexpected error: \(error)")
            }
        }
        growthHeadroom.value = nil
        XCTAssertNoThrow(try growthBudget.reserve(200_000), "Mid-stream memory rejection must release the first chunk")
        growthBudget.release(200_000)
    }

    func testDentalCBCTStudioSavedFilesAreSkippedEvenWhenTheirBytesLookLikeDICOM() throws {
        let url = try write(fixture(compressed: false))
        let folder = url.deletingLastPathComponent()
        for (index, suffix) in ["cbctstate", "cbctreview", "CBCTSTATE"].enumerated() {
            // Keep each variant independent on case-insensitive devices too.
            try fixture(compressed: false).write(to: folder.appendingPathComponent("state-\(index).\(suffix)"))
        }
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: folder.path).count, 4)
        let loaded = try DICOMSeriesLoader.load(folderURL: folder)
        XCTAssertEqual(loaded.slices, 3)
        XCTAssertEqual(loaded.info.sourceFileCount, 1)
        XCTAssertEqual(loaded.info.ignoredFileCount, 0)
    }

    func testSharedGeometryAndDefinedSequenceLengths() throws {
        let url = try write(fixture(undefinedLengths: false, sharedGeometry: true))
        let volume = try DICOMSeriesLoader.load(sourceURL: url)
        XCTAssertEqual(volume.info.spacing.column, 0.4)
        XCTAssertEqual(volume.info.rescaleSlope, 2)
        XCTAssertEqual(volume.info.rescaleIntercept, -10)
        XCTAssertEqual(try DICOMParser.inspectFrames(url: url).map(\.rescaleType), ["HU", "HU", "HU"])
        XCTAssertEqual(volume.info.orientation.normal.z, 1)
    }

    func testEmptyBasicOffsetTableAndEightBitPixels() throws {
        let volume = try DICOMSeriesLoader.load(sourceURL: write(fixture(bits: 8, signed: false, offsetTable: false)))
        for (slice, pattern) in patterns.reversed().enumerated() {
            for (index, packed) in pattern.enumerated() {
                XCTAssertEqual(volume.storage.pointer[slice * 8 + index], UInt16(UInt8(truncatingIfNeeded: packed)))
            }
        }
    }

    func testRLEHighBitAndSignedTwelveBitValues() throws {
        let volume = try DICOMSeriesLoader.load(sourceURL: write(fixture(bitsStored: 12, highBit: 14)))
        for (slice, pattern) in patterns.reversed().enumerated() {
            for (index, packed) in pattern.enumerated() {
                XCTAssertEqual(volume.storage.pointer[slice * 8 + index], ((packed >> 3) & 0xFFF) ^ 0x800)
            }
        }
    }

    func testRLELiteralRepeatAndNoOpControls() throws {
        let rle = Data.rleSegments([Data([128, 253, 0x12, 3, 0x12, 0xAB, 0, 0xFF]), Data([249, 0x34])])
        let frames = try DICOMParser.inspectFrames(url: write(fixture(signed: false, customRLE: rle)))
        XCTAssertEqual(try DICOMParser.decodePixels(from: frames[0]).values,
                       [0x1234, 0x1234, 0x1234, 0x1234, 0x1234, 0xAB34, 0x0034, 0xFF34])
    }

    func testRLECancellationInterruptsLeadingAndTrailingNoOpRuns() throws {
        let noOps = Data(repeating: 128, count: 20_000)
        let values = Data([249, 0x12])
        for trailing in [false, true] {
            let segment = trailing ? values + noOps : noOps + values
            let rle = Data.rleSegments([segment, Data([249, 0x34])])
            let metadata = try DICOMParser.inspect(url: write(fixture(
                signed: false, declaredFrames: 1, positions: [0], customRLE: rle)))
            let cancellation = DecodeCancellationChecks(limit: 3)
            var pixels = [UInt16](repeating: 0, count: 8)
            try DICOMParser.withPixelData(from: metadata) { data in
                XCTAssertThrowsError(try pixels.withUnsafeMutableBufferPointer {
                    try DICOMParser.decodePixels(from: metadata, data: data,
                        isCancelled: { cancellation.shouldCancel() }, into: $0)
                }) { error in
                    guard case DICOMLoadError.loadCancelled = error else { return XCTFail("Expected cancellation, got \(error)") }
                }
            }
            XCTAssertEqual(cancellation.count, 3)
        }
    }

    func testRLECancellationInterruptsStoredValueNormalization() throws {
        let count = 32_768
        let segment: (UInt8) -> Data = { value in
            (0..<(count / 128)).reduce(into: Data()) { data, _ in data += Data([129, value]) }
        }
        let rle = Data.rleSegments([segment(0x12), segment(0x34)])
        let metadata = try DICOMParser.inspect(url: write(fixture(
            bitsStored: 12, highBit: 14, declaredFrames: 1, positions: [0], customRLE: rle,
            rows: 128, columns: 256)))
        let cancellation = DecodeCancellationChecks(limit: 5)
        var pixels = [UInt16](repeating: 0, count: count)
        try DICOMParser.withPixelData(from: metadata) { data in
            XCTAssertThrowsError(try pixels.withUnsafeMutableBufferPointer {
                try DICOMParser.decodePixels(from: metadata, data: data,
                    isCancelled: { cancellation.shouldCancel() }, into: $0)
            }) { error in
                guard case DICOMLoadError.loadCancelled = error else { return XCTFail("Expected cancellation, got \(error)") }
            }
        }
        XCTAssertEqual(pixels.first, ((0x1234 >> 3) & 0xFFF) ^ 0x800)
        XCTAssertEqual(pixels.last, 0x1234, "Cancellation leaves the unfinished normalization block untouched")
        XCTAssertEqual(cancellation.count, 5)
    }

    func testAlreadyCancelledNativeDecodeDoesNotWriteItsDestination() throws {
        let metadata = try DICOMParser.inspect(url: write(fixture(
            compressed: false, signed: false, declaredFrames: 1, positions: [0])))
        var pixels = [UInt16](repeating: 12_345, count: 8)
        try DICOMParser.withPixelData(from: metadata) { data in
            XCTAssertThrowsError(try pixels.withUnsafeMutableBufferPointer {
                try DICOMParser.decodePixels(from: metadata, data: data, isCancelled: { true }, into: $0)
            }) { error in
                guard case DICOMLoadError.loadCancelled = error else { return XCTFail("Expected cancellation, got \(error)") }
            }
        }
        XCTAssertEqual(pixels, [UInt16](repeating: 12_345, count: 8))
    }

    func testFolderLoadingCountsFilesSeparatelyFromFrames() throws {
        let url = try write(fixture(), extension: "DCM")
        let volume = try DICOMSeriesLoader.load(folderURL: url.deletingLastPathComponent())
        XCTAssertEqual(volume.slices, 3)
        XCTAssertEqual(volume.info.sourceFileCount, 1)
        XCTAssertEqual(volume.info.ignoredFileCount, 0)
    }

    func testFileLoadingDoesNotReadNeighboringStudyFiles() throws {
        let url = try write(fixture(), extension: "dicom")
        // Duplicate positions would reject this folder, but loading one file
        // must decode only that file, never its neighbours.
        try fixture().write(to: url.deletingLastPathComponent().appendingPathComponent("neighbor.dcm"))
        XCTAssertNoThrow(try DICOMSeriesLoader.load(sourceURL: url))
        XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: url.deletingLastPathComponent()))
    }

    func testMalformedOffsetTableIsRejected() throws {
        XCTAssertThrowsError(try DICOMParser.inspectFrames(url: write(fixture(badOffset: true))))
    }

    func testMismatchedFrameCountsAndTruncatedNativePixelsAreRejected() throws {
        for data in [fixture(declaredFrames: 2), fixture(declaredFrames: 0),
                     fixture(positions: [0.3, 0]), fixture(compressed: false, truncatedPixels: true)] {
            XCTAssertThrowsError(try DICOMParser.inspectFrames(url: write(data)))
        }
    }

    func testMissingDuplicateAndIrregularFramePositionsAreRejected() throws {
        for data in [fixture(omitPosition: true), fixture(positions: [0.3, 0, 0]),
                     fixture(positions: [0.9, 0.3, 0])] {
            XCTAssertThrowsError(try DICOMSeriesLoader.load(sourceURL: write(data)))
        }
    }

    func testPerFrameRescaleMismatchAndConflictingSharedGroupsAreRejected() throws {
        XCTAssertThrowsError(try DICOMSeriesLoader.load(sourceURL: write(fixture(slopePerFrame: [2, 3, 2]))))
        XCTAssertThrowsError(try DICOMParser.inspectFrames(url: write(fixture(sharedGeometry: true, duplicateSharedOrientation: true))))
    }

    func testSmallRescaleSlopesCannotHidePerFrameMismatch() throws {
        for slopes in [[1e-7, 2e-7, 1e-7], [1e-7, -1e-7, 1e-7]] {
            XCTAssertThrowsError(try DICOMSeriesLoader.load(sourceURL: write(fixture(slopePerFrame: slopes)))) { error in
                guard case DICOMLoadError.inconsistentSeries(let detail) = error else {
                    return XCTFail("Expected inconsistent rescale, got \(error)")
                }
                XCTAssertTrue(detail.contains("rescale"))
            }
        }
    }

    func testNearRoundingRescaleSlopesRemainCompatible() throws {
        for slopes in [[2, 2.0000001, 2], [2e-7, 2.0000001e-7, 2e-7], [-2e-7, -2.0000001e-7, -2e-7]] {
            let volume = try DICOMSeriesLoader.load(sourceURL: write(fixture(slopePerFrame: slopes)))
            XCTAssertEqual(volume.slices, 3)
        }
    }

    func testMalformedRLESegmentOffsetsAndRunsAreRejected() throws {
        let segments: [[Data]] = [
            [Data([127, 1]), Data([249, 0])], // literal source is truncated
            [Data([248, 1]), Data([249, 0])], // repeat exceeds eight output pixels
            [Data([250, 1]), Data([249, 0])], // too few output pixels
            [Data([249, 1, 1, 2]), Data([249, 0])] // excess data after the frame
        ]
        for bad in segments {
            let metadata = try DICOMParser.inspect(url: write(fixture(customRLE: .rleSegments(bad))))
            XCTAssertThrowsError(try DICOMParser.decodePixels(from: metadata))
        }
        var badHeader = Data.rle(patterns[0], bits: 16)
        badHeader.replaceSubrange(8..<12, with: Data.u32(63))
        let metadata = try DICOMParser.inspect(url: write(fixture(customRLE: badHeader)))
        XCTAssertThrowsError(try DICOMParser.decodePixels(from: metadata))
    }

    func testCancelledFileLoadDoesNotPublishAVolume() throws {
        let cancellation = DICOMLoadCancellation()
        cancellation.cancel()
        XCTAssertThrowsError(try DICOMSeriesLoader.load(sourceURL: write(fixture()), cancellation: cancellation))
    }

}

private extension Data {
    /// Rewrite every numeric header and word value in the synthetic dataset.
    /// Sequence/item payloads are visited in place, including undefined lengths.
    func bigEndianDataset() -> Data {
        var result = self
        func u16at(_ offset: Int) -> UInt16 { UInt16(self[offset]) | (UInt16(self[offset + 1]) << 8) }
        func u32at(_ offset: Int) -> UInt32 {
            (0..<4).reduce(0) { $0 | UInt32(self[offset + $1]) << ($1 * 8) }
        }
        func swap(_ offset: Int, _ count: Int) {
            result.replaceSubrange(offset..<(offset + count), with: self[offset..<(offset + count)].reversed())
        }
        var offset = 0
        while offset + 8 <= count {
            let group = u16at(offset)
            swap(offset, 2)
            swap(offset + 2, 2)
            if group == 0xFFFE {
                swap(offset + 4, 4)
                offset += 8
                continue
            }
            let vr = String(decoding: self[(offset + 4)..<(offset + 6)], as: UTF8.self)
            let long = ["OB", "OW", "SQ"].contains(vr)
            let length = long ? u32at(offset + 8) : UInt32(u16at(offset + 6))
            swap(offset + (long ? 8 : 6), long ? 4 : 2)
            offset += long ? 12 : 8
            if vr == "SQ" { continue }
            if vr == "US" || vr == "OW" {
                for index in stride(from: offset, to: offset + Int(length), by: 2) { swap(index, 2) }
            }
            offset += Int(length)
        }
        return result
    }

    func rawDeflate(windowBits: Int32 = -MAX_WBITS) throws -> Data {
        var stream = z_stream()
        guard deflateInit2_(&stream, Z_DEFAULT_COMPRESSION, Z_DEFLATED, windowBits,
                            8, Z_DEFAULT_STRATEGY, ZLIB_VERSION, Int32(MemoryLayout<z_stream>.size)) == Z_OK else {
            throw DICOMLoadError.malformedFile("test deflater")
        }
        defer { deflateEnd(&stream) }
        var result = Data(count: Int(deflateBound(&stream, uLong(count))))
        let capacity = result.count
        let status = withUnsafeBytes { source in
            result.withUnsafeMutableBytes { destination in
                stream.next_in = UnsafeMutablePointer(mutating: source.bindMemory(to: UInt8.self).baseAddress!)
                stream.avail_in = UInt32(count)
                stream.next_out = destination.bindMemory(to: UInt8.self).baseAddress!
                stream.avail_out = UInt32(capacity)
                return deflate(&stream, Z_FINISH)
            }
        }
        guard status == Z_STREAM_END else { throw DICOMLoadError.malformedFile("test deflater overflow") }
        result.count = Int(stream.total_out)
        if !result.count.isMultiple(of: 2) { result.append(0) }
        return result
    }

    static func u16(_ value: UInt16) -> Data { Data([UInt8(truncatingIfNeeded: value), UInt8(value >> 8)]) }
    static func u32(_ value: UInt32) -> Data { Data((0..<4).map { UInt8(truncatingIfNeeded: value >> ($0 * 8)) }) }
    static func element(_ tag: UInt32, _ vr: String, _ value: Data, undefined: Bool = false) -> Data {
        var data = u16(UInt16(tag >> 16)) + u16(UInt16(tag & 0xFFFF)) + Data(vr.utf8)
        if ["SQ", "OB", "OW"].contains(vr) { data += u16(0) + u32(undefined ? .max : UInt32(value.count)) }
        else { data += u16(UInt16(value.count)) }
        return data + value
    }
    static func text(_ tag: UInt32, _ vr: String, _ value: String) -> Data {
        var bytes = Data(value.utf8)
        if !bytes.count.isMultiple(of: 2) { bytes.append(vr == "UI" ? 0 : 32) }
        return element(tag, vr, bytes)
    }
    static func us(_ tag: UInt32, _ value: UInt16) -> Data { element(tag, "US", u16(value)) }
    static func delimiter(_ element: UInt16) -> Data { u16(0xFFFE) + u16(element) + u32(0) }
    static func item(_ value: Data, undefined: Bool = false) -> Data {
        u16(0xFFFE) + u16(0xE000) + u32(undefined ? .max : UInt32(value.count)) + value
            + (undefined ? delimiter(0xE00D) : Data())
    }
    static func sequence(_ tag: UInt32, _ items: [Data], undefined: Bool) -> Data {
        let value = items.reduce(into: Data()) { $0 += item($1, undefined: undefined) }
            + (undefined ? delimiter(0xE0DD) : Data())
        return element(tag, "SQ", value, undefined: undefined)
    }
    /// Convert our defined-length fixture datasets to Implicit VR; sequence
    /// item lengths are recalculated after removing each explicit VR header.
    static func implicitDataset(_ source: Data) -> Data {
        func u32at(_ offset: Int) -> Int {
            (0..<4).reduce(0) { $0 | Int(source[offset + $1]) << ($1 * 8) }
        }
        var output = Data()
        var offset = 0
        while offset < source.count {
            let vr = String(decoding: source[(offset + 4)..<(offset + 6)], as: UTF8.self)
            let long = ["SQ", "OW", "OB"].contains(vr)
            let length = long ? u32at(offset + 8) : Int(source[offset + 6]) | (Int(source[offset + 7]) << 8)
            let start = offset + (long ? 12 : 8)
            var value = Data(source[start..<(start + length)])
            if vr == "SQ" {
                value = Data()
                var itemOffset = start
                while itemOffset < start + length {
                    let itemLength = u32at(itemOffset + 4)
                    let itemStart = itemOffset + 8
                    value += .item(implicitDataset(Data(source[itemStart..<(itemStart + itemLength)])))
                    itemOffset = itemStart + itemLength
                }
            }
            output += Data(source[offset..<(offset + 4)]) + u32(UInt32(value.count)) + value
            offset = start + length
        }
        return output
    }
    static func rle(_ values: [UInt16], bits: Int) -> Data {
        rleSegments(stride(from: bits - 8, through: 0, by: -8).map { shift in
            Data([UInt8(values.count - 1)]) + Data(values.map { UInt8(truncatingIfNeeded: $0 >> shift) })
        })
    }
    static func rleSegments(_ input: [Data]) -> Data {
        let segments = input.map { $0.count.isMultiple(of: 2) ? $0 : $0 + Data([0]) }
        var header = u32(UInt32(segments.count))
        var offset: UInt32 = 64
        for segment in segments { header += u32(offset); offset += UInt32(segment.count) }
        header += Data(repeating: 0, count: 64 - header.count)
        return segments.reduce(into: header) { $0 += $1 }
    }
}

private final class InflationTestHeadroom: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: UInt64?

    init(_ value: UInt64?) { stored = value }

    var value: UInt64? {
        get { lock.lock(); defer { lock.unlock() }; return stored }
        set { lock.lock(); defer { lock.unlock() }; stored = newValue }
    }
}

private final class DecodeCancellationChecks: @unchecked Sendable {
    private let lock = NSLock()
    private var checks = 0
    private let limit: Int

    init(limit: Int) { self.limit = limit }
    var count: Int { lock.lock(); defer { lock.unlock() }; return checks }
    func shouldCancel() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        checks += 1
        return checks >= limit
    }
}

private func += (left: inout Data, right: Data) {
    left.append(right)
}

private func + (left: Data, right: Data) -> Data {
    var result = left
    result.append(right)
    return result
}
