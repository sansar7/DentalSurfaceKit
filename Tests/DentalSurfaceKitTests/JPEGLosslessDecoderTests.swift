// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import XCTest
@testable import DentalSurfaceKit

/// Round trips synthetic images through a test-only JPEG Lossless encoder and
/// the production decoder, then through DICOM encapsulation and the series
/// loader. Invalid streams must throw, never crash.
final class JPEGLosslessDecoderTests: XCTestCase {
    private static func pattern(width: Int, height: Int, slice: Int = 0, bits: Int) -> [UInt16] {
        let limit = 1 << bits
        return (0..<(width * height)).map { index in
            let x = index % width, y = index / width
            // Smooth ramps with structured noise and a hard edge, so the
            // difference categories range from 0 to the largest ones.
            var value = x * 37 + y * 91 + slice * 13 + ((x * y) % 7) * (limit / 40 + 1)
            if x > width / 2 { value += limit / 2 }
            return UInt16(value % limit)
        }
    }

    private func roundTrip(_ encoder: JPEGLosslessTestEncoder, samples: [UInt16], width: Int, height: Int,
                           file: StaticString = #filePath, line: UInt = #line) throws -> JPEGLosslessDecoder.Frame {
        let stream = encoder.encode(samples, width: width, height: height)
        let (decoded, frame) = try JPEGLosslessDecoder.decode(stream, expectedWidth: width, expectedHeight: height)
        XCTAssertEqual(decoded, samples, file: file, line: line)
        XCTAssertEqual(frame.width, width, file: file, line: line)
        XCTAssertEqual(frame.height, height, file: file, line: line)
        XCTAssertEqual(frame.predictor, encoder.predictor, file: file, line: line)
        XCTAssertEqual(frame.pointTransform, encoder.pointTransform, file: file, line: line)
        return frame
    }

    func testEveryPredictorRoundTripsTwelveBitSamples() throws {
        let width = 23, height = 17
        let samples = Self.pattern(width: width, height: height, bits: 12)
        for predictor in 1...7 {
            for table in [JPEGLosslessTestEncoder.Table.fixed, .statistics] {
                var encoder = JPEGLosslessTestEncoder(precision: 12)
                encoder.predictor = predictor
                encoder.table = table
                _ = try roundTrip(encoder, samples: samples, width: width, height: height)
            }
        }
    }

    func testSixteenBitSamplesWithLargestDifferencesRoundTrip() throws {
        let width = 16, height = 9
        var samples = Self.pattern(width: width, height: height, bits: 16)
        // Alternating extremes produce the category-16 difference of 32768.
        for index in 0..<width { samples[index] = index.isMultiple(of: 2) ? 0 : 32768 }
        for index in width..<(2 * width) { samples[index] = index.isMultiple(of: 2) ? 65535 : 32767 }
        var encoder = JPEGLosslessTestEncoder(precision: 16)
        encoder.predictor = 4
        _ = try roundTrip(encoder, samples: samples, width: width, height: height)
        encoder.predictor = 1
        encoder.table = .fixed
        _ = try roundTrip(encoder, samples: samples, width: width, height: height)
    }

    func testRestartIntervalsPointTransformAndDNLRoundTrip() throws {
        let width = 19, height = 11
        let samples = Self.pattern(width: width, height: height, bits: 12)
        var encoder = JPEGLosslessTestEncoder(precision: 12)
        encoder.predictor = 6
        encoder.restartRows = 3
        let frame = try roundTrip(encoder, samples: samples, width: width, height: height)
        XCTAssertEqual(frame.restartInterval, 3 * width)

        // The point transform drops the low bits before prediction; the
        // decoder restores them as zeros, as T.81 specifies.
        var transformed = JPEGLosslessTestEncoder(precision: 12)
        transformed.pointTransform = 2
        transformed.predictor = 7
        let coarse = samples.map { $0 & ~0b11 }
        let stream = transformed.encode(coarse, width: width, height: height)
        let (decoded, info) = try JPEGLosslessDecoder.decode(stream)
        XCTAssertEqual(decoded, coarse)
        XCTAssertEqual(info.pointTransform, 2)

        var dnl = JPEGLosslessTestEncoder(precision: 12)
        dnl.definesLinesAfterScan = true
        dnl.restartRows = 4
        _ = try roundTrip(dnl, samples: samples, width: width, height: height)
        // Without the DICOM rows the height is unknown until the DNL marker.
        XCTAssertThrowsError(try JPEGLosslessDecoder.decode(dnl.encode(samples, width: width, height: height)))
    }

    func testEightBitAndTwoBitPrecisionRoundTrip() throws {
        let width = 7, height = 5
        for bits in [2, 8] {
            let samples = Self.pattern(width: width, height: height, bits: bits)
            var encoder = JPEGLosslessTestEncoder(precision: bits)
            encoder.predictor = 2
            _ = try roundTrip(encoder, samples: samples, width: width, height: height)
        }
    }

    func testUnsupportedStreamsAreNamedNotDecoded() throws {
        let samples = Self.pattern(width: 4, height: 4, bits: 12)
        var color = JPEGLosslessTestEncoder(precision: 12)
        color.declaredComponents = 3
        XCTAssertThrowsError(try JPEGLosslessDecoder.decode(color.encode(samples, width: 4, height: 4))) { error in
            XCTAssertEqual(error as? JPEGLosslessDecoder.DecodeError, .multipleComponents(3))
        }
        var lossy = JPEGLosslessTestEncoder(precision: 8)
        lossy.frameMarker = 0xC0
        XCTAssertThrowsError(try JPEGLosslessDecoder.decode(lossy.encode(Self.pattern(width: 4, height: 4, bits: 8), width: 4, height: 4))) { error in
            XCTAssertEqual(error as? JPEGLosslessDecoder.DecodeError, .unsupportedProcess("JPEG baseline (lossy)"))
        }
        XCTAssertThrowsError(try JPEGLosslessDecoder.decode(Data([0x89, 0x50, 0x4E, 0x47]))) { error in
            XCTAssertEqual(error as? JPEGLosslessDecoder.DecodeError, .notJPEG)
        }
        let encoder = JPEGLosslessTestEncoder(precision: 12)
        XCTAssertThrowsError(try JPEGLosslessDecoder.decode(encoder.encode(samples, width: 4, height: 4),
                                                           expectedWidth: 5, expectedHeight: 4)) { error in
            XCTAssertEqual(error as? JPEGLosslessDecoder.DecodeError, .dimensionMismatch(width: 4, height: 4))
        }
    }

    func testTruncatedAndCorruptedStreamsThrowInsteadOfCrashing() throws {
        let width = 21, height = 13
        let samples = Self.pattern(width: width, height: height, bits: 12)
        var encoder = JPEGLosslessTestEncoder(precision: 12)
        encoder.predictor = 4
        encoder.restartRows = 5
        let stream = encoder.encode(samples, width: width, height: height)
        var cuts = Set(stride(from: 1, to: stream.count, by: max(1, stream.count / 60)))
        cuts.formUnion([2, 3, 20, 40, stream.count - 1, stream.count - 2, stream.count - 3])
        for cut in cuts where cut < stream.count {
            XCTAssertThrowsError(try JPEGLosslessDecoder.decode(stream.prefix(cut), expectedWidth: width, expectedHeight: height),
                                 "prefix of \(cut) bytes")
        }
        // Byte corruption may still decode to some image; it must not trap.
        var generator = SystemRandomNumberGenerator()
        for _ in 0..<200 {
            var corrupted = stream
            let index = Int.random(in: 0..<corrupted.count, using: &generator)
            corrupted[corrupted.startIndex + index] ^= UInt8.random(in: 1...255, using: &generator)
            _ = try? JPEGLosslessDecoder.decode(corrupted, expectedWidth: width, expectedHeight: height)
        }
    }

    func testIndividualExpectedDimensionsAreCheckedBeforeAllocatingPixels() throws {
        let samples = Self.pattern(width: 4, height: 3, bits: 12)
        let stream = JPEGLosslessTestEncoder(precision: 12).encode(samples, width: 4, height: 3)
        let mismatchedDimensions: [(Int?, Int?)] = [(5, nil), (nil, 4)]
        for dimensions in mismatchedDimensions {
            XCTAssertThrowsError(try JPEGLosslessDecoder.decode(
                stream, expectedWidth: dimensions.0, expectedHeight: dimensions.1
            )) { error in
                XCTAssertEqual(error as? JPEGLosslessDecoder.DecodeError, .dimensionMismatch(width: 4, height: 3))
            }
        }
        // A corrupt SOF may claim a multi-gigabyte image. The expected DICOM
        // dimensions must reject it before allocating the declared buffer.
        var oversized = stream
        let sof = try XCTUnwrap(oversized.range(of: Data([0xFF, 0xC3])))
        for index in (sof.lowerBound + 5)...(sof.lowerBound + 8) { oversized[index] = 0xFF }
        XCTAssertThrowsError(try JPEGLosslessDecoder.decode(oversized, expectedWidth: 4, expectedHeight: 3)) { error in
            XCTAssertEqual(error as? JPEGLosslessDecoder.DecodeError, .dimensionMismatch(width: 65_535, height: 65_535))
        }
    }

    func testScanMustReferenceItsDeclaredComponent() throws {
        let samples = Self.pattern(width: 4, height: 3, bits: 12)
        var stream = JPEGLosslessTestEncoder(precision: 12).encode(samples, width: 4, height: 3)
        let sos = try XCTUnwrap(stream.range(of: Data([0xFF, 0xDA])))
        stream[sos.lowerBound + 5] = 7
        XCTAssertThrowsError(try JPEGLosslessDecoder.decode(stream)) { error in
            XCTAssertEqual(error as? JPEGLosslessDecoder.DecodeError, .malformed("scan component does not match frame header"))
        }
    }

    func testDecodeCanBeCancelledDuringOneFrame() throws {
        let samples = Self.pattern(width: 64, height: 64, bits: 12)
        let stream = JPEGLosslessTestEncoder(precision: 12).encode(samples, width: 64, height: 64)
        let checks = CancellationChecks(limit: 6)
        XCTAssertThrowsError(try JPEGLosslessDecoder.decode(stream, isCancelled: { checks.shouldCancel() })) { error in
            XCTAssertTrue(error is CancellationError)
        }
        XCTAssertEqual(checks.count, 6)
    }

    private final class CancellationChecks: @unchecked Sendable {
        private let lock = NSLock()
        private(set) var count = 0
        let limit: Int
        init(limit: Int) { self.limit = limit }
        func shouldCancel() -> Bool {
            lock.lock()
            defer { lock.unlock() }
            count += 1
            return count >= limit
        }
    }

    // MARK: - DICOM encapsulation

    private func makeFolder() throws -> URL {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("cbct-jpeg-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: folder) }
        return folder
    }

    private static let process14 = "1.2.840.10008.1.2.4.57"
    private static let process14SelectionValue1 = "1.2.840.10008.1.2.4.70"

    func testEncapsulatedSeriesLoadsWithTheExpectedPixelsAndHeaderOnlyInspection() throws {
        let folder = try makeFolder()
        let width = 300, height = 260
        var expected: [[UInt16]] = []
        for slice in 0..<3 {
            let samples = Self.pattern(width: width, height: height, slice: slice, bits: 12)
            expected.append(samples)
            var encoder = JPEGLosslessTestEncoder(precision: 12)
            encoder.predictor = slice == 1 ? 4 : 1
            encoder.restartRows = slice == 2 ? 16 : 0
            var file = DICOMFixtureBuilder.ctSlice(transferSyntax: slice == 0 ? Self.process14 : Self.process14SelectionValue1,
                                                  rows: height, columns: width, bitsStored: 12, signed: false,
                                                  instance: slice + 1, position: Double(slice), rescaleIntercept: "-1000")
            file.encapsulatedPixelData(frames: [[encoder.encode(samples, width: width, height: height)]], offsetTable: slice == 1)
            try file.data.write(to: folder.appendingPathComponent("slice\(slice).dcm"))
        }
        let url = folder.appendingPathComponent("slice0.dcm")
        let size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize!
        XCTAssertGreaterThan(size, 70_000, "the compressed slice must exceed the first header read")
        // The header read stops before the encapsulated bytes yet agrees with
        // the whole-file read; the pixel bounds then span the rest of the file.
        let prefix = try DICOMParser.inspectFrames(url: url, initialHeaderBytes: 1_024)
        let whole = try DICOMParser.inspectFrames(url: url, initialHeaderBytes: .max)
        XCTAssertEqual(prefix.count, 1)
        XCTAssertEqual(prefix[0].pixelDataOffset, whole[0].pixelDataOffset)
        XCTAssertEqual(prefix[0].pixelDataLength, whole[0].pixelDataLength)
        XCTAssertEqual(prefix[0].pixelDataOffset + prefix[0].pixelDataLength, size)
        XCTAssertTrue(prefix[0].isJPEGLosslessCompressed)
        XCTAssertEqual(try DICOMParser.decodePixels(from: prefix[0]).values, expected[0])

        let volume = try DICOMSeriesLoader.load(folderURL: folder)
        XCTAssertEqual(volume.slices, 3)
        XCTAssertEqual(volume.columns, width)
        XCTAssertEqual(volume.rows, height)
        XCTAssertEqual(volume.info.ignoredFileCount, 0)
        for z in 0..<3 {
            for (index, value) in expected[z].enumerated() where index % 97 == 0 {
                XCTAssertEqual(volume.rawVoxel(x: index % width, y: index / width, z: z), value)
            }
            XCTAssertEqual(volume.scaledValue(x: 3, y: 2, z: z), Double(expected[z][2 * width + 3]) - 1000)
        }
    }

    func testSignedSixteenBitEncapsulatedSliceKeepsSignAndRescale() throws {
        let folder = try makeFolder()
        let width = 12, height = 10
        // Stored two's complement words, as the scanner wrote them.
        let stored: [Int16] = (0..<(width * height)).map { Int16(truncatingIfNeeded: $0 * 613 - 30_000) }
        let words = stored.map { UInt16(bitPattern: $0) }
        var encoder = JPEGLosslessTestEncoder(precision: 16)
        encoder.predictor = 5
        var file = DICOMFixtureBuilder.ctSlice(transferSyntax: Self.process14SelectionValue1, rows: height, columns: width,
                                              bitsStored: 16, signed: true, instance: 1, position: 0,
                                              rescaleSlope: "2", rescaleIntercept: "-24")
        file.encapsulatedPixelData(frames: [[encoder.encode(words, width: width, height: height)]], offsetTable: false)
        let url = folder.appendingPathComponent("signed.dcm")
        try file.data.write(to: url)
        let volume = try DICOMSeriesLoader.load(sourceURL: url)
        XCTAssertTrue(volume.info.isSigned)
        for index in stride(from: 0, to: stored.count, by: 7) {
            XCTAssertEqual(volume.scaledValue(x: index % width, y: index / width, z: 0), Double(stored[index]) * 2 - 24)
        }
    }

    func testMultiFrameAndSplitFragmentsDecodePerFrame() throws {
        let width = 9, height = 8
        let frames = (0..<3).map { Self.pattern(width: width, height: height, slice: $0, bits: 12) }
        let encoder = JPEGLosslessTestEncoder(precision: 12)
        let streams = frames.map { encoder.encode($0, width: width, height: height) }
        for (name, layout) in [("table", true), ("plain", false)] {
            let folder = try makeFolder()
            var file = DICOMFixtureBuilder.ctSlice(transferSyntax: Self.process14, rows: height, columns: width,
                                                  bitsStored: 12, signed: false, instance: 1, position: 0,
                                                  frames: 3, framePositions: [0, 1, 2])
            file.encapsulatedPixelData(frames: streams.map { [$0] }, offsetTable: layout)
            let url = folder.appendingPathComponent("\(name).dcm")
            try file.data.write(to: url)
            let volume = try DICOMSeriesLoader.load(sourceURL: url)
            XCTAssertEqual(volume.slices, 3, name)
            for z in 0..<3 {
                XCTAssertEqual((0..<(width * height)).map { volume.rawVoxel(x: $0 % width, y: $0 / width, z: z) }, frames[z], name)
            }
        }
        // One frame split across two fragments with an empty offset table.
        let folder = try makeFolder()
        let split = streams[0].count / 2
        var file = DICOMFixtureBuilder.ctSlice(transferSyntax: Self.process14, rows: height, columns: width,
                                              bitsStored: 12, signed: false, instance: 1, position: 0)
        file.encapsulatedPixelData(frames: [[streams[0].prefix(split), streams[0].suffix(from: split)].map(Data.init)],
                                   offsetTable: false)
        let url = folder.appendingPathComponent("split.dcm")
        try file.data.write(to: url)
        let volume = try DICOMSeriesLoader.load(sourceURL: url)
        XCTAssertEqual((0..<(width * height)).map { volume.rawVoxel(x: $0 % width, y: $0 / width, z: 0) }, frames[0])
        // Multi-frame files whose fragments are not one per frame start each
        // frame at an SOI marker.
        var mixed = DICOMFixtureBuilder.ctSlice(transferSyntax: Self.process14, rows: height, columns: width,
                                               bitsStored: 12, signed: false, instance: 1, position: 0,
                                               frames: 2, framePositions: [0, 1])
        mixed.encapsulatedPixelData(frames: [[streams[0].prefix(split), streams[0].suffix(from: split)].map(Data.init), [streams[1]]],
                                    offsetTable: false)
        let mixedURL = folder.appendingPathComponent("mixed.dcm")
        try mixed.data.write(to: mixedURL)
        let mixedVolume = try DICOMSeriesLoader.load(sourceURL: mixedURL)
        XCTAssertEqual(mixedVolume.slices, 2)
        XCTAssertEqual((0..<(width * height)).map { mixedVolume.rawVoxel(x: $0 % width, y: $0 / width, z: 1) }, frames[1])
    }

    func testSharedFragmentIndexMatchesDirectDecodeForReorderedFrames() throws {
        let width = 11, height = 9, count = 40
        let frames = (0..<count).map { Self.pattern(width: width, height: height, slice: $0, bits: 12) }
        let encoder = JPEGLosslessTestEncoder(precision: 12)
        let streams = frames.map { encoder.encode($0, width: width, height: height) }
        let folder = try makeFolder()
        var file = DICOMFixtureBuilder.ctSlice(
            transferSyntax: Self.process14, rows: height, columns: width, bitsStored: 12, signed: false,
            instance: 1, position: 0, frames: count, framePositions: (0..<count).map { Double(count - 1 - $0) })
        file.encapsulatedPixelData(frames: streams.map { stream in
            let split = (stream.count / 4) * 2
            return [Data(stream.prefix(split)), Data(stream.dropFirst(split))]
        }, offsetTable: true)
        let url = folder.appendingPathComponent("many-frames.dcm")
        try file.data.write(to: url)
        // The folder route uses header-only metadata; sorting reverses the
        // frames, so the shared index must use source frameIndex, not z.
        let volume = try DICOMSeriesLoader.load(folderURL: folder)
        let inspected = try DICOMParser.inspectFrames(url: url)
        XCTAssertEqual(volume.slices, count)
        for z in 0..<count {
            let source = count - 1 - z
            let direct = try DICOMParser.decodePixels(from: inspected[source])
            XCTAssertEqual(direct.values, frames[source])
            XCTAssertEqual((0..<(width * height)).map { volume.rawVoxel(x: $0 % width, y: $0 / width, z: z) }, direct.values)
        }
    }

    func testCorruptEncapsulationAndOtherCompressionsAreRejected() throws {
        let folder = try makeFolder()
        let width = 6, height = 5
        let samples = Self.pattern(width: width, height: height, bits: 12)
        let stream = JPEGLosslessTestEncoder(precision: 12).encode(samples, width: width, height: height)
        // A frame count the fragments cannot satisfy.
        var short = DICOMFixtureBuilder.ctSlice(transferSyntax: Self.process14, rows: height, columns: width,
                                               bitsStored: 12, signed: false, instance: 1, position: 0,
                                               frames: 2, framePositions: [0, 1])
        short.encapsulatedPixelData(frames: [[stream]], offsetTable: false)
        let shortURL = folder.appendingPathComponent("short.dcm")
        try short.data.write(to: shortURL)
        XCTAssertThrowsError(try DICOMSeriesLoader.load(sourceURL: shortURL)) { error in
            guard case .malformedFile? = error as? DICOMLoadError else { return XCTFail("\(error)") }
        }
        // A truncated stream inside an otherwise valid fragment.
        var truncated = DICOMFixtureBuilder.ctSlice(transferSyntax: Self.process14, rows: height, columns: width,
                                                   bitsStored: 12, signed: false, instance: 1, position: 0)
        truncated.encapsulatedPixelData(frames: [[stream.prefix(stream.count / 2)]], offsetTable: false)
        let truncatedURL = folder.appendingPathComponent("truncated.dcm")
        try truncated.data.write(to: truncatedURL)
        XCTAssertThrowsError(try DICOMSeriesLoader.load(sourceURL: truncatedURL))
        // Native words under a JPEG transfer syntax are not pixels.
        var native = DICOMFixtureBuilder.ctSlice(transferSyntax: Self.process14, rows: height, columns: width,
                                                bitsStored: 12, signed: false, instance: 1, position: 0)
        native.nativePixelData(samples)
        let nativeURL = folder.appendingPathComponent("native.dcm")
        try native.data.write(to: nativeURL)
        XCTAssertThrowsError(try DICOMParser.inspectFrames(url: nativeURL))
        // JPEG-LS, JPEG 2000 and HTJ2K are still refused, by name.
        for (uid, name) in [("1.2.840.10008.1.2.4.80", "JPEG-LS"), ("1.2.840.10008.1.2.4.90", "JPEG 2000"),
                            ("1.2.840.10008.1.2.4.201", "HTJ2K"), ("1.2.840.10008.1.2.4.50", "JPEG Baseline")] {
            var other = DICOMFixtureBuilder.ctSlice(transferSyntax: uid, rows: height, columns: width,
                                                   bitsStored: 12, signed: false, instance: 1, position: 0)
            other.encapsulatedPixelData(frames: [[stream]], offsetTable: false)
            let url = folder.appendingPathComponent("other-\(name).dcm")
            try other.data.write(to: url)
            XCTAssertThrowsError(try DICOMParser.inspectFrames(url: url)) { error in
                guard case .unsupportedTransferSyntax(let detail)? = error as? DICOMLoadError else { return XCTFail("\(error)") }
                XCTAssertTrue(detail.contains(name), detail)
                XCTAssertTrue(detail.contains(uid), detail)
            }
        }
    }
}

/// Test-only JPEG Lossless (process 14) encoder: one component, Huffman
/// coding with a fixed table or one built from the difference statistics
/// (T.81 Annex K), predictors 1–7, a point transform and row-aligned restart
/// intervals. It mirrors the decoder's prediction rules by construction, so
/// round trips exercise the decoder rather than agreement with a third party.
struct JPEGLosslessTestEncoder {
    enum Table { case fixed, statistics }

    var precision: Int
    var predictor = 1
    var pointTransform = 0
    var restartRows = 0
    var table = Table.statistics
    /// Write Y = 0 in the frame header and the line count in a DNL marker.
    var definesLinesAfterScan = false
    /// Component count declared in SOF3 (only 1 is encodable).
    var declaredComponents = 1
    /// The SOFn marker to write; 0xC3 is lossless.
    var frameMarker: UInt8 = 0xC3

    init(precision: Int) {
        self.precision = precision
    }

    func encode(_ samples: [UInt16], width: Int, height: Int) -> Data {
        precondition(samples.count == width * height)
        let shifted = samples.map { Int($0) >> pointTransform }
        let initial = 1 << (precision - pointTransform - 1)
        let interval = restartRows > 0 ? restartRows * width : 0
        // Differences in interval order, with the symbol statistics.
        var categories: [Int] = [], extraBits: [(value: Int, count: Int)] = []
        var frequencies = [Int](repeating: 0, count: 17)
        var intervalRow = 0
        for y in 0..<height {
            for x in 0..<width {
                let index = y * width + x
                if interval > 0, index > 0, index % interval == 0 { intervalRow = y }
                let prediction: Int
                if y == intervalRow {
                    prediction = x == 0 ? initial : shifted[index - 1]
                } else if x == 0 {
                    prediction = shifted[index - width]
                } else {
                    let a = shifted[index - 1], b = shifted[index - width], c = shifted[index - width - 1]
                    switch predictor {
                    case 1: prediction = a
                    case 2: prediction = b
                    case 3: prediction = c
                    case 4: prediction = a + b - c
                    case 5: prediction = a + ((b - c) >> 1)
                    case 6: prediction = b + ((a - c) >> 1)
                    default: prediction = (a + b) >> 1
                    }
                }
                var difference = (shifted[index] - prediction) & 0xFFFF
                if difference >= 32768 { difference -= 65536 }
                let category: Int
                var bits = 0, value = 0
                if difference == 0 {
                    category = 0
                } else if difference == -32768 {
                    category = 16
                } else {
                    category = Int.bitWidth - abs(difference).leadingZeroBitCount
                    bits = category
                    value = difference > 0 ? difference : difference + (1 << category) - 1
                }
                frequencies[category] += 1
                categories.append(category)
                extraBits.append((value, bits))
            }
        }
        let (counts, values) = table == .fixed ? Self.fixedTable() : Self.statisticsTable(frequencies)
        let codes = Self.canonicalCodes(counts: counts, values: values)

        var data = Data([0xFF, 0xD8])
        // An application segment the decoder must skip.
        data += Self.segment(0xE0, Data("JFIF-like".utf8))
        var tableSegment = Data([0x00])
        tableSegment += Data(counts.map { UInt8($0) })
        tableSegment += Data(values)
        data += Self.segment(0xC4, tableSegment)
        var frame = Data([UInt8(precision)])
        frame += Self.word(definesLinesAfterScan ? 0 : height) + Self.word(width)
        frame += Data([UInt8(declaredComponents)])
        for component in 0..<declaredComponents { frame += Data([UInt8(component + 1), 0x11, 0]) }
        data += Self.segment(frameMarker, frame)
        if interval > 0 { data += Self.segment(0xDD, Self.word(interval)) }
        data += Self.segment(0xDA, Data([1, 1, 0x00, UInt8(predictor), 0, UInt8(pointTransform)]))
        var writer = BitWriter()
        var restartIndex = 0
        for index in categories.indices {
            if interval > 0, index > 0, index % interval == 0 {
                writer.flush()
                writer.data += Data([0xFF, 0xD0 + UInt8(restartIndex & 7)])
                restartIndex += 1
            }
            let code = codes[categories[index]]!
            writer.write(code.code, bits: code.length)
            if extraBits[index].count > 0 { writer.write(extraBits[index].value, bits: extraBits[index].count) }
        }
        writer.flush()
        data += writer.data
        if definesLinesAfterScan { data += Self.segment(0xDC, Self.word(height)) }
        data += Data([0xFF, 0xD9])
        return data
    }

    private static func word(_ value: Int) -> Data { Data([UInt8((value >> 8) & 0xFF), UInt8(value & 0xFF)]) }

    private static func segment(_ marker: UInt8, _ payload: Data) -> Data {
        Data([0xFF, marker]) + word(payload.count + 2) + payload
    }

    /// Three two-bit codes, then one code of each length from 3 to 16: the
    /// 17 categories without an all-ones code.
    private static func fixedTable() -> (counts: [Int], values: [UInt8]) {
        var counts = [Int](repeating: 1, count: 16)
        counts[0] = 0
        counts[1] = 3
        return (counts, (0...16).map { UInt8($0) })
    }

    /// T.81 K.2 code sizes with the reserved symbol that keeps the all-ones
    /// code free, then K.3 limits the lengths to 16 bits.
    private static func statisticsTable(_ frequencies: [Int]) -> (counts: [Int], values: [UInt8]) {
        var frequency = [Int](repeating: 0, count: 257)
        for symbol in 0...16 { frequency[symbol] = frequencies[symbol] }
        frequency[256] = 1
        var codeSize = [Int](repeating: 0, count: 257)
        var others = [Int](repeating: -1, count: 257)
        func least(excluding excluded: Int) -> Int {
            var chosen = -1
            for symbol in 0...256 where frequency[symbol] > 0 && symbol != excluded {
                if chosen < 0 || frequency[symbol] < frequency[chosen] || (frequency[symbol] == frequency[chosen] && symbol > chosen) {
                    chosen = symbol
                }
            }
            return chosen
        }
        while true {
            let first = least(excluding: -1)
            let second = least(excluding: first)
            if second < 0 { break }
            frequency[first] += frequency[second]
            frequency[second] = 0
            var cursor = first
            codeSize[cursor] += 1
            while others[cursor] >= 0 { cursor = others[cursor]; codeSize[cursor] += 1 }
            others[cursor] = second
            cursor = second
            codeSize[cursor] += 1
            while others[cursor] >= 0 { cursor = others[cursor]; codeSize[cursor] += 1 }
        }
        var bits = [Int](repeating: 0, count: 33)
        for symbol in 0...256 where codeSize[symbol] > 0 { bits[codeSize[symbol]] += 1 }
        var length = 32
        while true {
            if bits[length] > 0 {
                var shorter = length - 1
                repeat { shorter -= 1 } while bits[shorter] <= 0
                bits[length] -= 2
                bits[length - 1] += 1
                bits[shorter + 1] += 2
                bits[shorter] -= 1
            } else {
                length -= 1
                if length == 16 {
                    while bits[length] == 0 { length -= 1 }
                    bits[length] -= 1
                    break
                }
            }
        }
        let values = (0...16).filter { codeSize[$0] > 0 }
            .sorted { codeSize[$0] != codeSize[$1] ? codeSize[$0] < codeSize[$1] : $0 < $1 }
            .map { UInt8($0) }
        return (Array(bits[1...16]), values)
    }

    private static func canonicalCodes(counts: [Int], values: [UInt8]) -> [Int: (code: Int, length: Int)] {
        var codes: [Int: (code: Int, length: Int)] = [:]
        var code = 0, next = 0
        for length in 1...16 {
            for _ in 0..<counts[length - 1] {
                codes[Int(values[next])] = (code, length)
                code += 1
                next += 1
            }
            code <<= 1
        }
        return codes
    }

    private struct BitWriter {
        var data = Data()
        private var accumulator: UInt64 = 0
        private var pending = 0

        mutating func write(_ value: Int, bits: Int) {
            accumulator = (accumulator << UInt64(bits)) | (UInt64(value) & ((1 << UInt64(bits)) - 1))
            pending += bits
            while pending >= 8 {
                let byte = UInt8((accumulator >> UInt64(pending - 8)) & 0xFF)
                data.append(byte)
                if byte == 0xFF { data.append(0x00) }
                pending -= 8
                accumulator &= (1 << UInt64(pending)) - 1
            }
        }

        /// Pads the last byte with one bits, as the standard requires.
        mutating func flush() {
            if pending > 0 { write((1 << (8 - pending)) - 1, bits: 8 - pending) }
        }
    }
}
