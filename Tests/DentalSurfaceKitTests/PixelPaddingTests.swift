// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import XCTest
@testable import DentalSurfaceKit

/// Padding outside the reconstruction cylinder must not set the default
/// window or the histogram behind the Smooth surface's air threshold, while
/// the voxels themselves keep it.
final class PixelPaddingTests: XCTestCase {
    private static let size = 48
    private static let slices = 6
    private static let cylinderPadding: Int16 = -6_266

    /// A centred-cylinder phantom like some converted research exports: a
    /// constant outside the cylinder, an optional one-voxel rim blended
    /// toward it, and air, soft tissue and bone inside. Modality value equals
    /// the signed stored value.
    private struct Phantom {
        var values: [Int16] = []
        var isOutside: [Bool] = []
        /// Beside the outside in the slice, or on the slice border.
        var isRim: [Bool] = []
        var outsideCount: Int { isOutside.filter { $0 }.count }
        var rimCount: Int { isRim.filter { $0 }.count }
        var minimum: Int16 { values.min() ?? 0 }
        var maximum: Int16 { values.max() ?? 0 }

        var interiorValues: [Int16] {
            values.indices.filter { !isOutside[$0] && !isRim[$0] }.map { values[$0] }
        }

        /// The image's lowest value: one in a thousand interior voxels lie
        /// below it.
        var imageEdge: Int16 {
            let sorted = interiorValues.sorted()
            return sorted[Int(PixelPadding.edgeQuantile * Double(sorted.count))]
        }
    }

    private static func phantom(
        radius: Double = Double(size) / 2 - 1,
        outside: (Int) -> Int16 = { _ in cylinderPadding },
        rim: Int16? = -3_600,
        border: Int16? = nil,
        artefacts: Int = 0,
        clampedAir: Int16? = nil
    ) -> Phantom {
        let plane = size * size
        let centre = Double(size - 1) / 2
        var outsideInPlane = [Bool](repeating: false, count: plane)
        for y in 0..<size {
            for x in 0..<size {
                let dx = Double(x) - centre, dy = Double(y) - centre
                outsideInPlane[y * size + x] = dx * dx + dy * dy > radius * radius
            }
        }
        var rimInPlane = [Bool](repeating: false, count: plane)
        var borderInPlane = [Bool](repeating: false, count: plane)
        for y in 0..<size {
            for x in 0..<size where !outsideInPlane[y * size + x] {
                borderInPlane[y * size + x] = x == 0 || y == 0 || x == size - 1 || y == size - 1
                rimInPlane[y * size + x] = borderInPlane[y * size + x]
                for ny in max(y - 1, 0)...min(y + 1, size - 1) {
                    for nx in max(x - 1, 0)...min(x + 1, size - 1) where outsideInPlane[ny * size + nx] {
                        rimInPlane[y * size + x] = true
                    }
                }
            }
        }

        var state: UInt64 = 0x9E37_79B9_7F4A_7C15
        func uniform() -> Double {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Double(state >> 11) / Double(1 << 53)
        }
        var result = Phantom()
        for z in 0..<slices {
            for index in 0..<plane {
                let voxel = z * plane + index
                let tissue: Int16
                let kind = uniform(), noise = uniform()
                if kind < 0.40 {
                    tissue = clampedAir ?? (-1_000 + Int16(noise * 30))
                } else if kind < 0.85 {
                    tissue = 40 + Int16(noise * 60) - 30
                } else {
                    tissue = 1_200 + Int16(noise * 100) - 50
                }
                let value: Int16
                if outsideInPlane[index] {
                    value = outside(voxel)
                } else if borderInPlane[index], let border {
                    value = border
                } else if rimInPlane[index], let rim {
                    value = rim
                } else {
                    value = tissue
                }
                result.values.append(value)
                result.isOutside.append(outsideInPlane[index])
                result.isRim.append(rimInPlane[index])
            }
        }
        // Streak artefacts far below air, deep inside, as real scans can have.
        var placed = 0
        for index in stride(from: result.values.count / 2, to: result.values.count, by: 131)
        where placed < artefacts && !result.isOutside[index] && !result.isRim[index] {
            result.values[index] = -4_640
            placed += 1
        }
        return result
    }

    /// Writes the phantom as signed 16-bit slices, slope 1 and intercept 0.
    private func writeSeries(
        _ phantom: Phantom,
        windowCenter: String? = nil,
        windowWidth: String? = nil,
        paddingValue: Int16? = nil,
        paddingRangeLimit: Int16? = nil,
        paddingValues: [Int16?]? = nil,
        paddingRangeLimits: [Int16?]? = nil
    ) throws -> URL {
        let folder = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("cbct-padding-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: folder) }
        let plane = Self.size * Self.size
        for slice in 0..<Self.slices {
            var file = DICOMWriter()
            file.addUI(group: 0x0002, element: 0x0010, "1.2.840.10008.1.2.1")
            file.addCS(group: 0x0008, element: 0x0060, "CT")
            file.addDS(group: 0x0018, element: 0x0050, "0.3")
            file.addUI(group: 0x0020, element: 0x000E, "1.2.3.4.6")
            file.addIS(group: 0x0020, element: 0x0013, "\(slice + 1)")
            file.addDS(group: 0x0020, element: 0x0032, "0\\0\\\(Double(slice) * 0.3)")
            file.addDS(group: 0x0020, element: 0x0037, "1\\0\\0\\0\\1\\0")
            file.addUS(group: 0x0028, element: 0x0002, 1)
            file.addCS(group: 0x0028, element: 0x0004, "MONOCHROME2")
            file.addUS(group: 0x0028, element: 0x0010, UInt16(Self.size))
            file.addUS(group: 0x0028, element: 0x0011, UInt16(Self.size))
            file.addDS(group: 0x0028, element: 0x0030, "0.3\\0.3")
            file.addUS(group: 0x0028, element: 0x0100, 16)
            file.addUS(group: 0x0028, element: 0x0101, 16)
            file.addUS(group: 0x0028, element: 0x0102, 15)
            file.addUS(group: 0x0028, element: 0x0103, 1)
            let slicePaddingValue = paddingValues.map { $0[slice] } ?? paddingValue
            let slicePaddingRangeLimit = paddingRangeLimits.map { $0[slice] } ?? paddingRangeLimit
            if let slicePaddingValue { file.addSS(group: 0x0028, element: 0x0120, slicePaddingValue) }
            if let slicePaddingRangeLimit { file.addSS(group: 0x0028, element: 0x0121, slicePaddingRangeLimit) }
            if let windowCenter { file.addDS(group: 0x0028, element: 0x1050, windowCenter) }
            if let windowWidth { file.addDS(group: 0x0028, element: 0x1051, windowWidth) }
            file.addDS(group: 0x0028, element: 0x1052, "0")
            file.addDS(group: 0x0028, element: 0x1053, "1")
            file.addPixelData(phantom.values[(slice * plane)..<((slice + 1) * plane)].map { UInt16(bitPattern: $0) })
            try file.data.write(to: folder.appendingPathComponent("slice\(slice).dcm"))
        }
        return folder
    }

    private static func windowEdges(_ info: DICOMSeriesInfo) -> (lower: Double, upper: Double) {
        (info.defaultWindowCenter - info.defaultWindowWidth / 2, info.defaultWindowCenter + info.defaultWindowWidth / 2)
    }

    /// Voxels the histogram's stride-2 scan counts: those not below `edge`.
    private static func histogramSamples(_ phantom: Phantom, below edge: Int16) -> Int {
        histogramSamples(phantom) { phantom.values[$0] < edge }
    }

    /// Voxels the histogram's stride-2 scan visits, less any skipped ones.
    private static func histogramSamples(_ phantom: Phantom, skipping: (Int) -> Bool) -> Int {
        var count = 0
        for z in stride(from: 0, to: slices, by: 2) {
            for y in stride(from: 0, to: size, by: 2) {
                for x in stride(from: 0, to: size, by: 2) where !skipping((z * size + y) * size + x) {
                    count += 1
                }
            }
        }
        return count
    }

    // MARK: - Detected padding

    /// A reconstruction cylinder can run past the slice edge, so its blended border has
    /// no padded neighbour, and streak artefacts inside reach far below air.
    /// Neither may set the image's lowest value.
    func testBlendedSliceBorderAndArtefactsDoNotSetTheWindow() throws {
        let phantom = Self.phantom(radius: Double(Self.size) / 2 + 0.4, border: -5_400, artefacts: 5)
        XCTAssertGreaterThan(phantom.values.filter { $0 == -5_400 }.count, 0)
        let volume = try DICOMSeriesLoader.load(folderURL: try writeSeries(phantom))
        let padding = try XCTUnwrap(volume.info.pixelPadding)
        XCTAssertEqual(padding.source, .detected)
        XCTAssertGreaterThanOrEqual(phantom.imageEdge, -1_000)
        let window = Self.windowEdges(volume.info)
        XCTAssertEqual(window.lower, Double(phantom.imageEdge), accuracy: 0.000_1)
        XCTAssertEqual(VolumeHistogram(volume: volume).sampleCount,
                       Self.histogramSamples(phantom, below: phantom.imageEdge))
    }

    func testConverterWindowReachingThePaddingMovesToTheImage() throws {
        let phantom = Self.phantom()
        // A minimum-to-percentile window, as some converters write.
        let reaching = try DICOMSeriesLoader.load(folderURL: try writeSeries(
            phantom, windowCenter: "\((-6_266 + 1_250) / 2)", windowWidth: "\(1_250 + 6_266)"))
        let moved = Self.windowEdges(reaching.info)
        XCTAssertEqual(moved.lower, Double(phantom.imageEdge), accuracy: 0.000_1)
        XCTAssertEqual(moved.upper, 1_250, accuracy: 0.000_1)

        // The same window written with a truncated centre ends half a unit
        // above the padding and still reaches into it.
        let truncated = try DICOMSeriesLoader.load(folderURL: try writeSeries(
            phantom, windowCenter: "-2507", windowWidth: "7517"))
        let truncatedEdges = Self.windowEdges(truncated.info)
        XCTAssertEqual(truncatedEdges.lower, Double(phantom.imageEdge), accuracy: 0.000_1)
        XCTAssertEqual(truncatedEdges.upper, 1_251.5, accuracy: 0.000_1)

        // A declared window clear of the padding is the scanner's choice.
        let clear = try DICOMSeriesLoader.load(folderURL: try writeSeries(
            phantom, windowCenter: "400", windowWidth: "2000"))
        XCTAssertNotNil(clear.info.pixelPadding)
        XCTAssertEqual(clear.info.defaultWindowCenter, 400)
        XCTAssertEqual(clear.info.defaultWindowWidth, 2_000)
    }

    /// With a negative rescale slope the lowest modality value is the
    /// highest stored one; detection follows it.
    func testNegativeSlopeDetectsPaddingAtTheHighestStoredValue() throws {
        let phantom = Self.phantom(rim: nil)
        // Stored = 32,768 − modality, so modality = −stored + 32,768.
        let voxels = phantom.values.map { UInt16(32_768 - Int($0)) }
        let padding = try XCTUnwrap(voxels.withUnsafeBufferPointer { buffer in
            PixelPaddingDetector.resolve(
                voxels: buffer.baseAddress!, columns: Self.size, rows: Self.size, slices: Self.slices,
                storedRange: voxels.min()!...voxels.max()!, valueSlope: -1, declared: nil,
                isCancelled: { false })
        })
        let edge = UInt16(32_768 - Int(phantom.imageEdge))
        XCTAssertEqual(padding.storedValues, UInt16(32_768 + 6_266)...UInt16(32_768 + 6_266))
        XCTAssertEqual(padding.imageStoredValues, UInt16(32_768 - Int(phantom.maximum))...edge)
    }

    // MARK: - Declared padding

    func testDifferentSlicePaddingDeclarationsCannotShareOneVolumeMask() throws {
        let phantom = Self.phantom(outside: { -2_000 + Int16($0 % 11) }, rim: nil)
        let declarations: [[Int16?]] = [
            [-2_000, -1_990, -2_000, -2_000, -2_000, -2_000],
            [-2_000, nil, -2_000, -2_000, -2_000, -2_000],
            [nil, -2_000, -2_000, -2_000, -2_000, -2_000]
        ]
        for paddingValues in declarations {
            let folder = try writeSeries(phantom, paddingValues: paddingValues)
            XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: folder)) { error in
                guard case DICOMLoadError.inconsistentSeries = error else {
                    return XCTFail("Expected inconsistent padding to reject the series, got \(error)")
                }
            }
        }
        let folder = try writeSeries(
            phantom, paddingValue: -2_000,
            paddingRangeLimits: [-1_990, -1_980, -1_990, -1_990, -1_990, -1_990])
        XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: folder)) { error in
            guard case DICOMLoadError.inconsistentSeries = error else {
                return XCTFail("Expected inconsistent padding range to reject the series, got \(error)")
            }
        }
    }

    func testEquivalentReversedPaddingRangesStillLoad() throws {
        let phantom = Self.phantom(outside: { -2_000 + Int16($0 % 11) }, rim: nil)
        let folder = try writeSeries(
            phantom,
            paddingValues: [-2_000, -1_990, -2_000, -1_990, -2_000, -1_990],
            paddingRangeLimits: [-1_990, -2_000, -1_990, -2_000, -1_990, -2_000])
        let volume = try DICOMSeriesLoader.load(folderURL: folder)
        let padding = try XCTUnwrap(volume.info.pixelPadding)
        XCTAssertEqual(padding.source, .declared)
        XCTAssertEqual(volume.info.modalityRange(of: padding.storedValues), -2_000 ... -1_990)
    }

    func testDeclaredPaddingTagsAreHonoured() throws {
        // Pixel Padding Value −2,000 with Range Limit −1,990; the outside
        // holds values across that range.
        let phantom = Self.phantom(outside: { -2_000 + Int16($0 % 11) }, rim: nil)
        let volume = try DICOMSeriesLoader.load(folderURL: try writeSeries(
            phantom, paddingValue: -2_000, paddingRangeLimit: -1_990))
        let info = volume.info
        let padding = try XCTUnwrap(info.pixelPadding)

        XCTAssertEqual(padding.source, .declared)
        XCTAssertEqual(info.modalityRange(of: padding.storedValues), -2_000 ... -1_990)
        let voxels = Double(phantom.values.count)
        XCTAssertEqual(padding.paddedFraction, Double(phantom.outsideCount) / voxels, accuracy: 1e-12)
        XCTAssertEqual(padding.rimFraction, Double(phantom.rimCount) / voxels, accuracy: 1e-12)
        XCTAssertEqual(info.modalityRange(of: padding.imageStoredValues),
                       Double(phantom.imageEdge)...Double(phantom.maximum))
        let window = Self.windowEdges(info)
        XCTAssertEqual(window.lower, Double(phantom.imageEdge), accuracy: 0.000_1)
        XCTAssertEqual(window.upper, Double(phantom.maximum), accuracy: 0.000_1)
        XCTAssertEqual(VolumeHistogram(volume: volume).sampleCount,
                       Self.histogramSamples(phantom, below: phantom.imageEdge))
        XCTAssertEqual(info.valueMinimum, -2_000)
    }

    func testDeclaredPaddingNoVoxelHoldsChangesNothing() throws {
        let phantom = Self.phantom(outside: { _ in -1_000 }, rim: nil)
        let volume = try DICOMSeriesLoader.load(folderURL: try writeSeries(phantom, paddingValue: -3_000))
        XCTAssertNil(volume.info.pixelPadding)
        let window = Self.windowEdges(volume.info)
        XCTAssertEqual(window.lower, Double(phantom.minimum), accuracy: 0.000_1)
        XCTAssertEqual(window.upper, Double(phantom.maximum), accuracy: 0.000_1)
    }

    // MARK: - Normal studies

    /// A scanner that clamps its air to the value that fills the outside has
    /// no padding: the value is common well inside the cylinder.
    func testClampedAirSharingTheOutsideValueIsNotPadding() throws {
        let phantom = Self.phantom(outside: { _ in -1_000 }, rim: nil, clampedAir: -1_000)
        let volume = try DICOMSeriesLoader.load(folderURL: try writeSeries(phantom))
        XCTAssertNil(volume.info.pixelPadding)
        let window = Self.windowEdges(volume.info)
        XCTAssertEqual(window.lower, -1_000, accuracy: 0.000_1)
        XCTAssertEqual(window.upper, Double(phantom.maximum), accuracy: 0.000_1)
        XCTAssertEqual(VolumeHistogram(volume: volume).sampleCount, Self.histogramSamples(phantom) { _ in false })
    }

    /// A constant at the minimum that does not fill the corners is not
    /// padding, however far it lies from the other values.
    func testOutlyingMinimumOutsideTheCornersIsNotPadding() throws {
        var phantom = Self.phantom(outside: { _ in -1_000 }, rim: nil)
        for index in stride(from: 0, to: phantom.values.count, by: 97) where !phantom.isOutside[index] {
            phantom.values[index] = Self.cylinderPadding
        }
        let volume = try DICOMSeriesLoader.load(folderURL: try writeSeries(phantom))
        XCTAssertNil(volume.info.pixelPadding)
        XCTAssertEqual(volume.info.defaultWindowCenter - volume.info.defaultWindowWidth / 2, -6_266)
    }
}
