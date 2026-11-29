// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import XCTest
@testable import DentalSurfaceKit

/// Coverage for the decode path, including the signed and MONOCHROME1
/// encodings the sample study does not exercise.
final class DICOMPipelineTests: XCTestCase {

    // MARK: - Synthetic DICOM authoring

    private struct SyntheticSeries {
        let folder: URL
        let columns = 12
        let rows = 10
        let slices: Int
    }

    private func makeSeries(
        isSigned: Bool,
        bitsStored: Int = 16,
        bitsAllocated: Int = 16,
        rescaleSlope: Double = 1,
        rescaleIntercept: Double = 0,
        rescaleType: String? = nil,
        sliceThickness: String = "1.0",
        spacingBetweenSlices: String? = nil,
        photometricInterpretation: String = "MONOCHROME2",
        highBit: Int? = nil,
        imagePositions: [Double]? = nil,
        imageOrigins: [String]? = nil,
        instanceNumbers: [String]? = nil,
        imageOrientation: String = "1\\0\\0\\0\\1\\0",
        imageOrientations: [String]? = nil,
        frameOfReferenceUIDs: [String?]? = nil,
        pixelSpacing: String = "1.0\\1.0",
        pixelSpacings: [String]? = nil,
        omittedTags: Set<UInt32> = [],
        specificCharacterSet: String? = nil,
        seriesDescriptionBytes: Data? = nil,
        windowCenter: String? = nil,
        windowWidth: String? = nil,
        transferSyntax: String = "1.2.840.10008.1.2.1",
        sliceCount: Int = 4,
        seriesUID: String = "1.2.3.4.5",
        imageType: String? = nil,
        privateUnknownSequence: Bool = false,
        sopInstanceUIDs: [String]? = nil,
        folder: URL? = nil,
        filePrefix: String = "slice"
    ) throws -> SyntheticSeries {
        let series = SyntheticSeries(
            folder: folder ?? URL(fileURLWithPath: NSTemporaryDirectory())
                .appendingPathComponent("cbct-\(UUID().uuidString)", isDirectory: true),
            slices: sliceCount
        )
        if folder == nil {
            try FileManager.default.createDirectory(at: series.folder, withIntermediateDirectories: true)
            addTeardownBlock { try? FileManager.default.removeItem(at: series.folder) }
        }

        for slice in 0..<series.slices {
            var file = DICOMWriter()
            file.addUI(group: 0x0002, element: 0x0010, transferSyntax)
            if let specificCharacterSet { file.addCS(group: 0x0008, element: 0x0005, specificCharacterSet) }
            if let imageType { file.addCS(group: 0x0008, element: 0x0008, imageType) }
            if let sopInstanceUIDs { file.addUI(group: 0x0008, element: 0x0018, sopInstanceUIDs[slice]) }
            file.addCS(group: 0x0008, element: 0x0060, "CT")
            if let seriesDescriptionBytes {
                file.addText(group: 0x0008, element: 0x103E, vr: "LO", bytes: seriesDescriptionBytes)
            }
            file.addDS(group: 0x0018, element: 0x0050, sliceThickness)
            if let spacingBetweenSlices {
                file.addDS(group: 0x0018, element: 0x0088, spacingBetweenSlices)
            }
            file.addUI(group: 0x0020, element: 0x000E, seriesUID)
            file.addIS(
                group: 0x0020,
                element: 0x0013,
                instanceNumbers?[slice] ?? "\(slice + 1)"
            )
            if !omittedTags.contains(0x0020_0032) { file.addDS(
                group: 0x0020,
                element: 0x0032,
                imageOrigins?[slice] ?? "0\\0\\\(imagePositions?[slice] ?? Double(slice))"
            ) }
            if !omittedTags.contains(0x0020_0037) { file.addDS(
                group: 0x0020,
                element: 0x0037,
                imageOrientations?[slice] ?? imageOrientation
            ) }
            if let uid = frameOfReferenceUIDs?[slice] {
                file.addUI(group: 0x0020, element: 0x0052, uid)
            }
            file.addUS(group: 0x0028, element: 0x0002, 1)
            file.addCS(group: 0x0028, element: 0x0004, photometricInterpretation)
            file.addUS(group: 0x0028, element: 0x0010, UInt16(series.rows))
            file.addUS(group: 0x0028, element: 0x0011, UInt16(series.columns))
            if !omittedTags.contains(0x0028_0030) { file.addDS(
                group: 0x0028,
                element: 0x0030,
                pixelSpacings?[slice] ?? pixelSpacing
            ) }
            file.addUS(group: 0x0028, element: 0x0100, UInt16(bitsAllocated))
            file.addUS(group: 0x0028, element: 0x0101, UInt16(bitsStored))
            file.addUS(group: 0x0028, element: 0x0102, UInt16(highBit ?? (bitsStored - 1)))
            file.addUS(group: 0x0028, element: 0x0103, isSigned ? 1 : 0)
            if let windowCenter { file.addDS(group: 0x0028, element: 0x1050, windowCenter) }
            if let windowWidth { file.addDS(group: 0x0028, element: 0x1051, windowWidth) }
            file.addDS(group: 0x0028, element: 0x1052, "\(rescaleIntercept)")
            file.addDS(group: 0x0028, element: 0x1053, "\(rescaleSlope)")
            if let rescaleType {
                file.addCS(group: 0x0028, element: 0x1054, rescaleType)
            }

            var pixels = [UInt16]()
            for index in 0..<(series.rows * series.columns) {
                pixels.append(Self.storedPattern(
                    index: index,
                    slice: slice,
                    isSigned: isSigned,
                    bitsStored: bitsStored
                ))
            }
            if privateUnknownSequence { file.addUndefinedLengthUnknownSequence(group: 0x0029, element: 0x1010) }
            file.addPixelData(pixels, bitsAllocated: bitsAllocated)
            try file.data.write(to: series.folder.appendingPathComponent("\(filePrefix)\(slice).dcm"))
        }
        return series
    }

    /// Opens the preferred series when a folder offers several volume-sized
    /// candidates, which is the series the loader ranks first.
    private func loadPreferredSeries(in folder: URL, expectingChoice: Bool? = nil,
                                     file: StaticString = #filePath, line: UInt = #line) throws -> DICOMVolume {
        do {
            let volume = try DICOMSeriesLoader.load(folderURL: folder)
            if expectingChoice == true { XCTFail("Expected a series choice", file: file, line: line) }
            return volume
        } catch DICOMLoadError.seriesSelectionRequired(let request) {
            if expectingChoice == false { XCTFail("Expected no series choice", file: file, line: line) }
            return try DICOMSeriesLoader.load(request, selecting: request.preferredIndex)
        }
    }

    /// The series description the parser decodes from a series' first
    /// slice; the series list shows it.
    private func parsedSeriesDescription(_ series: SyntheticSeries) throws -> String {
        try DICOMParser.inspect(url: series.folder.appendingPathComponent("slice0.dcm")).seriesDescription
    }

    func testOriginalScanIsOpenedInsteadOfALargerReformatOrScout() throws {
        // Some vendor exports place derived reformats with
        // more slices and a scout beside the original axial scan.
        let original = try makeSeries(isSigned: false, sliceCount: 4, seriesUID: "1.2.3.10",
                                      imageType: "ORIGINAL\\PRIMARY\\AXIAL", filePrefix: "axial")
        _ = try makeSeries(isSigned: false, sliceCount: 7, seriesUID: "1.2.3.11",
                           imageType: "DERIVED\\SECONDARY\\REFORMATTED", folder: original.folder, filePrefix: "reformat")
        _ = try makeSeries(isSigned: false, sliceCount: 5, seriesUID: "1.2.3.12",
                           imageType: "ORIGINAL\\PRIMARY\\LOCALIZER", folder: original.folder, filePrefix: "scout")
        // Three volume-sized series: inspection lists them with the original first.
        let volume = try loadPreferredSeries(in: original.folder, expectingChoice: true)
        XCTAssertEqual(volume.slices, 4)
        XCTAssertEqual(volume.info.identity.seriesInstanceUID, "1.2.3.10")
        XCTAssertEqual(volume.info.ignoredFileCount, 12)
    }

    func testLargestSeriesStillOpensWithoutAnOriginalVolume() throws {
        // Only derived series, or an original too short to be a volume: the
        // largest series opens as before.
        let derived = try makeSeries(isSigned: false, sliceCount: 4, seriesUID: "1.2.3.20",
                                     imageType: "DERIVED\\SECONDARY\\AXIAL", filePrefix: "a")
        _ = try makeSeries(isSigned: false, sliceCount: 6, seriesUID: "1.2.3.21",
                           imageType: "DERIVED\\SECONDARY\\REFORMATTED", folder: derived.folder, filePrefix: "b")
        _ = try makeSeries(isSigned: false, sliceCount: 2, seriesUID: "1.2.3.22",
                           imageType: "ORIGINAL\\PRIMARY\\AXIAL", folder: derived.folder, filePrefix: "c")
        XCTAssertEqual(try loadPreferredSeries(in: derived.folder, expectingChoice: true).info.identity.seriesInstanceUID, "1.2.3.21")
        // Series without Image Type count as original.
        let untyped = try makeSeries(isSigned: false, sliceCount: 3, seriesUID: "1.2.3.30", filePrefix: "u")
        _ = try makeSeries(isSigned: false, sliceCount: 6, seriesUID: "1.2.3.31",
                           imageType: "DERIVED\\SECONDARY", folder: untyped.folder, filePrefix: "d")
        XCTAssertEqual(try loadPreferredSeries(in: untyped.folder, expectingChoice: true).info.identity.seriesInstanceUID, "1.2.3.30")
    }

    func testATinyOriginalSeriesDoesNotDisplaceALargeReformat() throws {
        // An original series needs a quarter of the largest series' images.
        for largestCount in 12...16 {
            let derived = try makeSeries(isSigned: false, sliceCount: largestCount, seriesUID: "1.2.3.40",
                                         imageType: "DERIVED\\SECONDARY\\AXIAL", filePrefix: "d")
            _ = try makeSeries(isSigned: false, sliceCount: 3, seriesUID: "1.2.3.41",
                               imageType: "ORIGINAL\\PRIMARY\\AXIAL", folder: derived.folder, filePrefix: "o")
            let expected = largestCount == 12 ? "1.2.3.41" : "1.2.3.40"
            // Relative size changes which series is preferred, never whether
            // the smaller volume is offered from a mixed parent folder.
            XCTAssertEqual(try loadPreferredSeries(in: derived.folder, expectingChoice: true)
                            .info.identity.seriesInstanceUID,
                           expected, "Largest series has \(largestCount) frames")
        }
    }

    func testAChosenSeriesThatFailsGeometryChecksDoesNotFallBackToAnother() throws {
        // The original series has duplicated slice positions; the reformat is valid.
        let broken = try makeSeries(isSigned: false, imagePositions: [0, 0, 0, 0, 0, 0], sliceCount: 6,
                                    seriesUID: "1.2.3.50", imageType: "ORIGINAL\\PRIMARY\\AXIAL", filePrefix: "o")
        _ = try makeSeries(isSigned: false, sliceCount: 5, seriesUID: "1.2.3.51",
                           imageType: "DERIVED\\SECONDARY\\REFORMATTED", folder: broken.folder, filePrefix: "d")
        // Both are volume-sized, so the caller chooses: the preferred broken
        // original reports its own error; the reformat opens when chosen.
        let request = try DICOMSeriesLoader.inspect(sourceURL: broken.folder)
        XCTAssertEqual(request.candidates.count, 2)
        XCTAssertEqual(request.candidates[request.preferredIndex].seriesInstanceUID, "1.2.3.50")
        XCTAssertThrowsError(try DICOMSeriesLoader.load(request, selecting: request.preferredIndex)) { error in
            guard case .inconsistentSeries? = error as? DICOMLoadError else { return XCTFail("\(error)") }
        }
        XCTAssertEqual(try DICOMSeriesLoader.load(request, selecting: 1 - request.preferredIndex).info.identity.seriesInstanceUID, "1.2.3.51")
        // A lone series that fails its checks reports that error.
        let only = try makeSeries(isSigned: false, imagePositions: [0, 0, 0, 0], sliceCount: 4,
                                  seriesUID: "1.2.3.52", imageType: "ORIGINAL\\PRIMARY\\AXIAL", filePrefix: "o")
        XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: only.folder))
    }

    /// Spans the full representable range so sign handling is exercised at both
    /// extremes rather than only near zero.
    private static func storedPattern(
        index: Int,
        slice: Int,
        isSigned: Bool,
        bitsStored: Int
    ) -> UInt16 {
        let span = 1 << bitsStored
        if isSigned {
            // A short 16-bit fixture otherwise never reaches its sign bit.
            // Include both signed extremes, minus one, and zero in each slice.
            switch index {
            case 0: return UInt16(span / 2)
            case 1: return UInt16(span / 2 - 1)
            case 2: return UInt16(span - 1)
            case 3: return 0
            default: break
            }
        }
        let raw = (index * 37 + slice * 911) % span
        return UInt16(raw)
    }

    private static func expectedModalityValue(
        index: Int,
        slice: Int,
        isSigned: Bool,
        bitsStored: Int,
        slope: Double,
        intercept: Double
    ) -> Double {
        let raw = Int(storedPattern(index: index, slice: slice, isSigned: isSigned, bitsStored: bitsStored))
        let signBit = 1 << (bitsStored - 1)
        let stored = isSigned && (raw & signBit) != 0 ? raw - (1 << bitsStored) : raw
        return Double(stored) * slope + intercept
    }

    // MARK: - Tests

    func testSignedSeriesDecodesToCorrectModalityValues() throws {
        let slope = 2.0
        let intercept = -1_024.0
        let series = try makeSeries(
            isSigned: true,
            bitsStored: 16,
            rescaleSlope: slope,
            rescaleIntercept: intercept
        )
        let volume = try DICOMSeriesLoader.load(folderURL: series.folder)

        XCTAssertEqual(volume.columns, series.columns)
        XCTAssertEqual(volume.rows, series.rows)
        XCTAssertEqual(volume.slices, series.slices)
        XCTAssertTrue(volume.info.isSigned)
        for (x, stored) in [Int(Int16.min), Int(Int16.max), -1, 0].enumerated() {
            XCTAssertEqual(volume.scaledValue(x: x, y: 0, z: 0),
                           Double(stored) * slope + intercept, accuracy: 0.000_1)
        }

        for slice in 0..<volume.slices {
            for y in 0..<volume.rows {
                for x in 0..<volume.columns {
                    let expected = Self.expectedModalityValue(
                        index: y * volume.columns + x,
                        slice: slice,
                        isSigned: true,
                        bitsStored: 16,
                        slope: slope,
                        intercept: intercept
                    )
                    XCTAssertEqual(
                        volume.scaledValue(x: x, y: y, z: slice),
                        expected,
                        accuracy: 0.000_1,
                        "voxel (\(x), \(y), \(slice))"
                    )
                }
            }
        }
    }

    func testRescaleTypeSurvivesParsing() throws {
        // The loader compares Rescale Type between slices, so it is parsed.
        let calibrated = try makeSeries(isSigned: false, rescaleType: "HU")
        XCTAssertEqual(try DICOMParser.inspect(url: calibrated.folder.appendingPathComponent("slice0.dcm")).rescaleType, "HU")
        XCTAssertEqual(try DICOMSeriesLoader.load(folderURL: calibrated.folder).slices, 4)

        let uncalibrated = try makeSeries(isSigned: false)
        XCTAssertNil(try DICOMParser.inspect(url: uncalibrated.folder.appendingPathComponent("slice0.dcm")).rescaleType)
        XCTAssertEqual(try DICOMSeriesLoader.load(folderURL: uncalibrated.folder).slices, 4)
    }

    func testUnsignedTwelveBitSeriesDecodesToCorrectModalityValues() throws {
        let series = try makeSeries(isSigned: false, bitsStored: 12)
        let volume = try DICOMSeriesLoader.load(folderURL: series.folder)

        for slice in 0..<volume.slices {
            for index in 0..<(volume.rows * volume.columns) {
                let expected = Self.expectedModalityValue(
                    index: index, slice: slice, isSigned: false,
                    bitsStored: 12, slope: 1, intercept: 0
                )
                XCTAssertEqual(
                    volume.scaledValue(
                        x: index % volume.columns,
                        y: index / volume.columns,
                        z: slice
                    ),
                    expected,
                    accuracy: 0.000_1
                )
            }
        }
    }

    /// The value range used to be sampled every 34th pixel, which could leave
    /// a study's densest voxels outside it.
    func testValueRangeCoversEveryVoxel() throws {
        let series = try makeSeries(isSigned: true, bitsStored: 16, rescaleSlope: 1)
        let volume = try DICOMSeriesLoader.load(folderURL: series.folder)

        var minimum = Double.greatestFiniteMagnitude
        var maximum = -Double.greatestFiniteMagnitude
        for z in 0..<volume.slices {
            for y in 0..<volume.rows {
                for x in 0..<volume.columns {
                    let value = volume.scaledValue(x: x, y: y, z: z)
                    minimum = min(minimum, value)
                    maximum = max(maximum, value)
                }
            }
        }

        XCTAssertLessThanOrEqual(volume.info.valueMinimum, minimum)
        XCTAssertGreaterThanOrEqual(volume.info.valueMaximum, maximum)
        XCTAssertEqual(volume.info.valueMinimum, minimum, accuracy: 0.5)
    }

    func testInvalidHighBitIsRejectedBeforePixelDecoding() throws {
        let series = try makeSeries(
            isSigned: false,
            bitsStored: 16,
            highBit: 16
        )
        XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: series.folder))
    }

    func testSourceFrameOfReferenceSurvivesInspection() throws {
        let uid = "2.25.104916846120165280185348294306448637993"
        let series = try makeSeries(isSigned: false, frameOfReferenceUIDs: Array(repeating: uid, count: 4))
        let file = series.folder.appendingPathComponent("slice0.dcm")
        XCTAssertEqual(try DICOMParser.inspect(url: file).frameOfReferenceUID, uid)
        XCTAssertEqual(try DICOMSeriesLoader.load(folderURL: series.folder).slices, 4)
    }

    func testAbsentAndEmptySourceFrameOfReferenceStayUnknown() throws {
        let cases: [[String?]?] = [nil, Array(repeating: "", count: 4)]
        for values in cases {
            let series = try makeSeries(isSigned: false, frameOfReferenceUIDs: values)
            XCTAssertNil(try DICOMParser.inspect(url: series.folder.appendingPathComponent("slice0.dcm")).frameOfReferenceUID)
            XCTAssertEqual(try DICOMSeriesLoader.load(folderURL: series.folder).slices, 4)
        }
    }

    func testConflictingSpatialFramesCannotFormOneVolume() throws {
        let cases: [[String?]] = [["2.25.1", "2.25.1", "2.25.2", "2.25.1"],
                                 [nil, "2.25.1", "2.25.2", "2.25.1"]]
        for frames in cases {
            let series = try makeSeries(isSigned: false, frameOfReferenceUIDs: frames)
            XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: series.folder)) { error in
                guard case DICOMLoadError.inconsistentSeries(let reason) = error else {
                    return XCTFail("Expected inconsistent spatial frames")
                }
                XCTAssertTrue(reason.contains("frame of reference"))
            }
        }
    }

    func testPartlyMissingSpatialFrameStillLoads() throws {
        let cases: [[String?]] = [["2.25.1", "2.25.1", nil, "2.25.1"],
                                 [nil, "2.25.1", "2.25.1", "2.25.1"]]
        for frames in cases {
            let series = try makeSeries(isSigned: false, frameOfReferenceUIDs: frames)
            XCTAssertEqual(try DICOMSeriesLoader.load(folderURL: series.folder).slices, 4)
        }
    }

    func testNonOrthogonalImageOrientationIsRejected() throws {
        let series = try makeSeries(
            isSigned: false,
            imageOrientation: "1\\0\\0\\0.5\\0.8660254\\0"
        )
        XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: series.folder))
    }

    func testRotatedSliceIsRejectedWhenItsCornersDoNotMatchTheVolumeGrid() throws {
        let radians = Double.pi / 180
        let rotated = "\(cos(radians))\\\(sin(radians))\\0\\\(-sin(radians))\\\(cos(radians))\\0"
        let standard = "1\\0\\0\\0\\1\\0"
        let series = try makeSeries(
            isSigned: false, imageOrientations: [standard, standard, rotated, standard]
        )
        // A one-degree rotation passed the former dot-product check, but its
        // far corner is displaced by ~0.25 mm in this 12 x 10 mm fixture.
        XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: series.folder)) { error in
            guard case DICOMLoadError.inconsistentSeries(let detail) = error else {
                return XCTFail("Expected inconsistent geometry, got \(error)")
            }
            XCTAssertTrue(detail.contains("orientation"))
        }
    }

    func testRoundedSliceDirectionsRemainCompatible() throws {
        let standard = "0.70710678\\0.70710678\\0\\-0.70710678\\0.70710678\\0"
        let rounded = "0.707107\\0.707106\\0\\-0.707106\\0.707107\\0"
        let series = try makeSeries(
            isSigned: false, imageOrientations: [standard, rounded, standard, rounded]
        )
        XCTAssertNoThrow(try DICOMSeriesLoader.load(folderURL: series.folder))
    }

    func testRoundedSliceNormalsUseOnePatientAxisForOrderingAndSpacing() throws {
        let standard = "1\\0\\0\\0\\1\\0"
        let rounded = "1\\0\\0.0001\\0\\1\\0"
        for slices in [2, 4] {
            let series = try makeSeries(
                isSigned: false,
                imageOrigins: (0..<slices).map { "1000\\0\\\($0)" },
                imageOrientations: (0..<slices).map { $0.isMultiple(of: 2) ? standard : rounded },
                sliceCount: slices
            )
            // A per-image normal shifts alternating projections by 0.1 mm:
            // two slices silently acquire the wrong spacing, and four appear
            // irregular even though their origins form a regular 1 mm grid.
            let volume = try DICOMSeriesLoader.load(folderURL: series.folder)
            XCTAssertEqual(volume.info.spacing.slice, 1, accuracy: 0.000_001)
            XCTAssertEqual(volume.info.firstImagePosition?.z, 0)
            for slice in 0..<slices {
                XCTAssertEqual(volume.storage.pointer[slice * series.columns * series.rows],
                               Self.storedPattern(index: 0, slice: slice, isSigned: false, bitsStored: 16))
            }
        }
    }

    func testMalformedPixelSpacingIsRejectedRatherThanAssumedToBeOneMillimeter() throws {
        let series = try makeSeries(
            isSigned: false,
            pixelSpacing: "0.3\\not-a-number"
        )
        XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: series.folder))
    }

    func testSmallPixelSpacingsCannotHideSliceCalibrationChanges() throws {
        for spacing in ["1e-8\\2e-8", "2e-8\\1e-8"] {
            let series = try makeSeries(isSigned: false,
                pixelSpacings: ["1e-8\\1e-8", spacing, "1e-8\\1e-8", "1e-8\\1e-8"])
            XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: series.folder)) { error in
                guard case DICOMLoadError.inconsistentSeries(let detail) = error else {
                    return XCTFail("Expected inconsistent calibration, got \(error)")
                }
                XCTAssertEqual(detail, "pixel spacing differs")
            }
        }
    }

    func testPixelSpacingRoundingAllowanceScalesWithSmallPitches() throws {
        let series = try makeSeries(isSigned: false,
            pixelSpacings: ["1e-8\\1e-8", "1.00005e-8\\1.00005e-8", "1e-8\\1e-8", "1e-8\\1e-8"])
        let volume = try DICOMSeriesLoader.load(folderURL: series.folder)
        XCTAssertEqual(volume.slices, series.slices)
        XCTAssertEqual(volume.info.spacing.row, 1e-8)
        XCTAssertEqual(volume.info.spacing.column, 1e-8)
    }

    func testMissingMeasurementGeometryIsRejectedRatherThanInvented() throws {
        for tag: UInt32 in [0x0028_0030, 0x0020_0037, 0x0020_0032] {
            let series = try makeSeries(isSigned: false, omittedTags: [tag])
            XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: series.folder)) { error in
                guard case DICOMLoadError.inconsistentSeries(let detail) = error else {
                    return XCTFail("Expected a geometry explanation, got \(error)")
                }
                XCTAssertTrue(detail.contains("physical measurement"))
            }
        }
    }

    func testSingleImageWithUnknownSliceExtentIsRejected() throws {
        let series = try makeSeries(isSigned: false, sliceThickness: "", sliceCount: 1)
        XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: series.folder))
    }

    func testSmallSpacingErrorsCannotAccumulateAcrossTheStack() throws {
        // Every adjacent gap is within the existing 2% tolerance, but the
        // stack bows 0.0475 mm away from a grid fitted to its full extent.
        let positions = (0..<11).map { index in
            Double(index) + Double(max(0, index - 5)) * 0.019
        }
        let series = try makeSeries(isSigned: false, imagePositions: positions, sliceCount: positions.count)
        XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: series.folder)) { error in
            guard case DICOMLoadError.inconsistentSeries = error else {
                return XCTFail("Expected inconsistent geometry, got \(error)")
            }
        }
    }

    func testRoundedPositionsStayOnTheRegularMeasurementGrid() throws {
        let positions = (0..<100).map { (Double($0) / 3 * 1_000).rounded() / 1_000 }
        let series = try makeSeries(isSigned: false, imagePositions: positions, sliceCount: positions.count)
        let volume = try DICOMSeriesLoader.load(folderURL: series.folder)
        XCTAssertEqual(volume.slices, positions.count)
        XCTAssertEqual(volume.info.spacing.slice, 1.0 / 3.0, accuracy: 0.000_001)
    }

    func testRegularStackKeepsTheExactMedianSpacing() throws {
        let positions = (0..<32).map { Double($0) * 0.3 }
        let series = try makeSeries(isSigned: false, imagePositions: positions, sliceCount: positions.count)
        let gaps = zip(positions.dropFirst(), positions).map { abs($0 - $1) }.sorted()
        let volume = try DICOMSeriesLoader.load(folderURL: series.folder)
        XCTAssertEqual(volume.info.spacing.slice, gaps[gaps.count / 2])
    }

    func testEmptyInstanceNumbersStillUsePhysicalSliceOrder() throws {
        let series = try makeSeries(isSigned: false, imagePositions: [3, 2, 1, 0], instanceNumbers: ["", "", "", ""])
        let volume = try DICOMSeriesLoader.load(folderURL: series.folder)
        XCTAssertEqual(volume.slices, 4)
        XCTAssertEqual(volume.info.spacing.slice, 1)
        XCTAssertEqual(volume.rawVoxel(x: 0, y: 0, z: 0), Self.storedPattern(index: 0, slice: 3, isSigned: false, bitsStored: 16))
    }

    func testGeometryValuesRejectWrongMultiplicity() throws {
        let spacing = try makeSeries(isSigned: false, pixelSpacing: "0.3\\0.3\\0.3")
        XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: spacing.folder))
        let origin = try makeSeries(isSigned: false, imageOrigins: ["0\\0\\0\\1", "0\\0\\1\\1", "0\\0\\2\\1", "0\\0\\3\\1"])
        XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: origin.folder))
        let orientation = try makeSeries(isSigned: false, imageOrientation: "1\\0\\0\\0\\1\\0\\1")
        XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: orientation.folder))
    }

    func testSeriesDescriptionsRespectDeclaredCharacterSet() throws {
        let description = "Mâchoire inférieure"
        for (characterSet, encoding): (String, String.Encoding) in [("ISO_IR 100", .isoLatin1), ("ISO_IR 192", .utf8)] {
            let bytes = try XCTUnwrap(description.data(using: encoding))
            let series = try makeSeries(isSigned: false, specificCharacterSet: characterSet, seriesDescriptionBytes: bytes)
            XCTAssertNoThrow(try DICOMSeriesLoader.load(folderURL: series.folder))
            XCTAssertEqual(try parsedSeriesDescription(series), description)
        }
    }

    func testUndeclaredLatinOneDescriptionIsReadInsteadOfRefusingTheStudy() throws {
        // Many exports write accented text without a Specific Character Set.
        let description = "Mâchoire inférieure"
        let series = try makeSeries(isSigned: false, specificCharacterSet: nil,
                                    seriesDescriptionBytes: try XCTUnwrap(description.data(using: .isoLatin1)))
        XCTAssertEqual(try DICOMSeriesLoader.load(folderURL: series.folder).slices, 4)
        XCTAssertEqual(try parsedSeriesDescription(series), description)
    }

    func testJapaneseISO2022DescriptionDecodesThroughItsEscapeSequences() throws {
        var bytes = try XCTUnwrap("Dental CT ".data(using: .ascii))
        bytes += try XCTUnwrap("歯科".data(using: .iso2022JP))
        bytes += try XCTUnwrap(" ".data(using: .ascii))
        bytes += try XCTUnwrap("顎骨".data(using: .iso2022JP))
        XCTAssertTrue(bytes.contains(0x1B), "The fixture must use ISO 2022 code extension")
        for characterSet in ["ISO 2022 IR 87", "\\ISO 2022 IR 87", "ISO 2022 IR 13\\ISO 2022 IR 87"] {
            let series = try makeSeries(isSigned: false, specificCharacterSet: characterSet, seriesDescriptionBytes: bytes)
            XCTAssertEqual(try DICOMSeriesLoader.load(folderURL: series.folder).slices, 4)
            XCTAssertEqual(try parsedSeriesDescription(series), "Dental CT 歯科 顎骨", characterSet)
        }
    }

    func testUndecodableDescriptionStaysEmptyWhilePixelsLoad() throws {
        // Invalid UTF-8 under a Unicode declaration, and a code extension this
        // package has no decoder for (Korean KS X 1001 via ESC $ ) C).
        let fixtures: [(String, Data)] = [
            ("ISO_IR 192", Data([0x4B, 0x69, 0x6D, 0xFF, 0xFE, 0x41])),
            ("\\ISO 2022 IR 149", Data([0x4B, 0x69, 0x6D, 0x3D, 0x1B, 0x24, 0x29, 0x43, 0xB1, 0xE8]))
        ]
        for (characterSet, bytes) in fixtures {
            let series = try makeSeries(isSigned: false, specificCharacterSet: characterSet, seriesDescriptionBytes: bytes)
            let volume = try DICOMSeriesLoader.load(folderURL: series.folder)
            XCTAssertEqual(try parsedSeriesDescription(series), "", characterSet)
            XCTAssertEqual(volume.slices, 4)
            XCTAssertEqual(volume.rawVoxel(x: 0, y: 0, z: 1),
                           Self.storedPattern(index: 0, slice: 1, isSigned: false, bitsStored: 16))
        }
    }

    func testTwoCopiesOfOneSeriesLoadAsOneVolume() throws {
        // A merged folder or a re-exported disc holds every object twice.
        let uids = (1...4).map { "1.2.3.4.5.6.\($0)" }
        let series = try makeSeries(isSigned: false, sopInstanceUIDs: uids, filePrefix: "a")
        _ = try makeSeries(isSigned: false, sopInstanceUIDs: uids, folder: series.folder, filePrefix: "b")
        let volume = try DICOMSeriesLoader.load(folderURL: series.folder)
        XCTAssertEqual(volume.slices, 4)
        XCTAssertEqual(volume.info.sourceFileCount, 4)
        XCTAssertEqual(volume.info.ignoredFileCount, 4)
        XCTAssertEqual(volume.info.spacing.slice, 1)
        for slice in 0..<4 {
            XCTAssertEqual(volume.rawVoxel(x: 1, y: 0, z: slice),
                           Self.storedPattern(index: 1, slice: slice, isSigned: false, bitsStored: 16))
        }

        // Distinct objects at one position are still not a volume.
        let distinct = try makeSeries(isSigned: false, sopInstanceUIDs: uids, filePrefix: "a")
        _ = try makeSeries(isSigned: false, sopInstanceUIDs: uids.map { $0 + ".9" }, folder: distinct.folder, filePrefix: "b")
        XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: distinct.folder)) { error in
            guard case DICOMLoadError.inconsistentSeries = error else {
                return XCTFail("Expected an inconsistent-series rejection, got \(error)")
            }
        }
    }

    func testFilesReusingOneSOPInstanceUIDAtDistinctPositionsStillLoad() throws {
        // A non-conformant export writes one SOP Instance UID into every
        // slice. The slices are distinct images, not copies, so all of them
        // load, as they did before copies were folded by UID.
        let uid = "1.2.3.4.5.6"
        let series = try makeSeries(isSigned: false, sopInstanceUIDs: Array(repeating: uid, count: 4))
        let volume = try DICOMSeriesLoader.load(folderURL: series.folder)
        XCTAssertEqual(volume.slices, 4)
        XCTAssertEqual(volume.info.sourceFileCount, 4)
        XCTAssertEqual(volume.info.ignoredFileCount, 0)
        XCTAssertEqual(volume.info.spacing.slice, 1)
        for slice in 0..<4 {
            XCTAssertEqual(volume.rawVoxel(x: 1, y: 0, z: slice),
                           Self.storedPattern(index: 1, slice: slice, isSigned: false, bitsStored: 16))
        }

        // A true copy of such a file (same UID, position and instance number)
        // is still folded into the slice it duplicates.
        _ = try makeSeries(isSigned: false, sopInstanceUIDs: Array(repeating: uid, count: 4),
                           folder: series.folder, filePrefix: "copy")
        let merged = try DICOMSeriesLoader.load(folderURL: series.folder)
        XCTAssertEqual(merged.slices, 4)
        XCTAssertEqual(merged.info.sourceFileCount, 4)
        XCTAssertEqual(merged.info.ignoredFileCount, 4)

        // The filter itself: a reused UID stays when the position, the
        // orientation or the instance number differs.
        let base = URL(fileURLWithPath: "/fixtures")
        var a = DICOMFileMetadata(url: base.appendingPathComponent("a.dcm"))
        a.sopInstanceUID = uid
        a.instanceNumber = 1
        a.imagePosition = Vector3(x: 0, y: 0, z: 0)
        a.orientation = .standardAxial
        var b = DICOMFileMetadata(url: base.appendingPathComponent("b.dcm"))
        b.sopInstanceUID = uid
        b.instanceNumber = 1
        b.imagePosition = Vector3(x: 0, y: 0, z: 0)
        b.orientation = .standardAxial
        var shifted = b
        shifted.imagePosition = Vector3(x: 0, y: 0, z: 0.3)
        var renumbered = b
        renumbered.instanceNumber = 2
        XCTAssertEqual(DICOMSeriesLoader.withoutDuplicateInstances([b, a]).map(\.url.lastPathComponent), ["a.dcm"])
        XCTAssertEqual(DICOMSeriesLoader.withoutDuplicateInstances([a, shifted]).count, 2)
        XCTAssertEqual(DICOMSeriesLoader.withoutDuplicateInstances([a, renumbered]).count, 2)
        XCTAssertEqual(DICOMSeriesLoader.withoutDuplicateInstances([a, shifted, b]).map(\.url.lastPathComponent),
                       ["a.dcm", "b.dcm"])
    }

    func testExplicitDefaultRepertoireFirstValueDecodesLikeTheSecondValueAlone() throws {
        // PS3.3 Table C.12-3: "ISO 2022 IR 6" as the first value is the
        // default repertoire, the same as an empty first value.
        let description = "Mâchoire inférieure"
        let latin = try XCTUnwrap(description.data(using: .isoLatin1))
        for characterSet in ["\\ISO 2022 IR 100", "ISO 2022 IR 6\\ISO 2022 IR 100", "ISO_IR 6\\ISO 2022 IR 100"] {
            let series = try makeSeries(isSigned: false, specificCharacterSet: characterSet, seriesDescriptionBytes: latin)
            XCTAssertEqual(try DICOMSeriesLoader.load(folderURL: series.folder).slices, 4)
            XCTAssertEqual(try parsedSeriesDescription(series), description, characterSet)
        }
        // The default repertoire is skipped, not read as Latin-1, so a
        // Cyrillic second value still decodes as Cyrillic.
        let cyrillicDescription = "Нижняя челюсть"
        let cyrillicEncoding = String.Encoding(rawValue: CFStringConvertEncodingToNSStringEncoding(
            CFStringEncoding(CFStringEncodings.isoLatinCyrillic.rawValue)))
        let cyrillic = try XCTUnwrap(cyrillicDescription.data(using: cyrillicEncoding))
        let series = try makeSeries(isSigned: false, specificCharacterSet: "ISO 2022 IR 6\\ISO 2022 IR 144",
                                    seriesDescriptionBytes: cyrillic)
        XCTAssertEqual(try DICOMSeriesLoader.load(folderURL: series.folder).slices, 4)
        XCTAssertEqual(try parsedSeriesDescription(series), cyrillicDescription)
    }

    func testEmptyFunctionalGroupMacroSequencesAreTreatedAsAbsent() throws {
        // A Carestream CS 9300 Enhanced object writes Plane Position with no
        // item in the shared group and Plane Orientation with no item in
        // every per-frame item, beside the macros that carry the values.
        let folder = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("cbct-empty-macros-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: folder) }
        let rows = 3, columns = 4, frames = 3
        let words = (0..<(rows * columns * frames)).map { UInt16(($0 * 37 + 5) % 4096) }
        let orientationItem = DICOMFixtureBuilder.textBytes(0x0020_0037, "DS", "1\\0\\0\\0\\1\\0")
        let sharedOrientation = DICOMFixtureBuilder.sequenceBytes(0x0020_9116, items: [orientationItem])
        let sharedMeasures = DICOMFixtureBuilder.sequenceBytes(
            0x0028_9110, items: [DICOMFixtureBuilder.textBytes(0x0018_0050, "DS", "0.5")
                + DICOMFixtureBuilder.textBytes(0x0028_0030, "DS", "0.5\\0.5")])

        for undefinedLength in [false, true] {
            var file = DICOMFixtureBuilder.ctSlice(
                transferSyntax: "1.2.840.10008.1.2.1", rows: rows, columns: columns, bitsStored: 12, signed: false,
                instance: 1, position: 0, frames: frames, framePositions: [0, 0.5, 1.0], imageOrientation: nil,
                sharedFunctionalGroups: [DICOMFixtureBuilder.emptySequenceBytes(0x0020_9113, undefinedLength: undefinedLength),
                                         sharedOrientation, sharedMeasures],
                perFrameFunctionalGroups: [DICOMFixtureBuilder.emptySequenceBytes(0x0020_9116, undefinedLength: !undefinedLength)])
            file.nativePixelData(words)
            let url = folder.appendingPathComponent("enhanced-\(undefinedLength).dcm")
            try file.data.write(to: url)

            let inspected = try DICOMParser.inspectFrames(url: url)
            XCTAssertEqual(inspected.count, frames, "\(undefinedLength)")
            XCTAssertEqual(inspected.map { $0.imagePosition?.z }, [0, 0.5, 1.0], "\(undefinedLength)")
            XCTAssertTrue(inspected.allSatisfy { $0.orientation == .standardAxial }, "\(undefinedLength)")
            let volume = try DICOMSeriesLoader.load(sourceURL: url)
            XCTAssertEqual(volume.slices, frames, "\(undefinedLength)")
            XCTAssertEqual(volume.info.spacing.slice, 0.5, accuracy: 1e-9, "\(undefinedLength)")
            XCTAssertEqual(volume.info.orientation, .standardAxial, "\(undefinedLength)")
            XCTAssertEqual(volume.info.firstImagePosition?.z, 0, "\(undefinedLength)")
            for z in 0..<frames {
                XCTAssertEqual(volume.rawVoxel(x: 1, y: 2, z: z), words[z * rows * columns + 2 * columns + 1], "\(undefinedLength)")
            }
        }

        // Two items in one macro sequence are still malformed.
        var twoItems = DICOMFixtureBuilder.ctSlice(
            transferSyntax: "1.2.840.10008.1.2.1", rows: rows, columns: columns, bitsStored: 12, signed: false,
            instance: 1, position: 0, frames: frames, framePositions: [0, 0.5, 1.0], imageOrientation: nil,
            sharedFunctionalGroups: [sharedMeasures],
            perFrameFunctionalGroups: [DICOMFixtureBuilder.sequenceBytes(0x0020_9116, items: [orientationItem, orientationItem])])
        twoItems.nativePixelData(words)
        let twoItemsURL = folder.appendingPathComponent("two-items.dcm")
        try twoItems.data.write(to: twoItemsURL)
        XCTAssertThrowsError(try DICOMParser.inspectFrames(url: twoItemsURL)) { error in
            guard case .malformedFile? = error as? DICOMLoadError else { return XCTFail("\(error)") }
        }

        // An empty macro is absent, so it does not count as the same macro
        // occurring in both groups; a filled one in both still does.
        var both = DICOMFixtureBuilder.ctSlice(
            transferSyntax: "1.2.840.10008.1.2.1", rows: rows, columns: columns, bitsStored: 12, signed: false,
            instance: 1, position: 0, frames: frames, framePositions: [0, 0.5, 1.0], imageOrientation: nil,
            sharedFunctionalGroups: [sharedOrientation, sharedMeasures],
            perFrameFunctionalGroups: [DICOMFixtureBuilder.sequenceBytes(0x0020_9116, items: [orientationItem])])
        both.nativePixelData(words)
        let bothURL = folder.appendingPathComponent("both-groups.dcm")
        try both.data.write(to: bothURL)
        XCTAssertThrowsError(try DICOMParser.inspectFrames(url: bothURL)) { error in
            guard case .inconsistentSeries? = error as? DICOMLoadError else { return XCTFail("\(error)") }
        }
    }

    func testExtremeSourceWindowUsesFiniteFallback() throws {
        let series = try makeSeries(isSigned: false, windowCenter: "1e308", windowWidth: "1e308")
        let volume = try DICOMSeriesLoader.load(folderURL: series.folder)
        XCTAssertTrue(Float(volume.info.defaultWindowWidth).isFinite)
        XCTAssertTrue(Float(volume.info.defaultWindowCenter).isFinite)
        XCTAssertTrue(Float(volume.info.valueMinimum).isFinite)
        XCTAssertTrue(Float(volume.info.valueMaximum).isFinite)
    }

    func testGeometryOutsideTheSupportedNumericRangeIsRejected() throws {
        for spacing in ["1e308\\1", "1e-308\\1"] {
            let series = try makeSeries(isSigned: false, pixelSpacing: spacing)
            XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: series.folder))
        }
    }

    func testNonPositiveMeasurementSpacingIsRejected() throws {
        let negativeThickness = try makeSeries(
            isSigned: false,
            sliceThickness: "-0.3"
        )
        XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: negativeThickness.folder))

        let negativePixelSpacing = try makeSeries(
            isSigned: false,
            pixelSpacing: "-0.3\\0.3"
        )
        XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: negativePixelSpacing.folder))

        let negativeSliceSpacing = try makeSeries(
            isSigned: false,
            spacingBetweenSlices: "-0.3"
        )
        XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: negativeSliceSpacing.folder))
    }

    func testZeroThicknessOrSliceSpacingMeansUnknownAndPositionsSetTheSpacing() throws {
        // Some exporters write 0 for "unknown"; image positions still define
        // the stack, so the series must load rather than fail every slice.
        let zeroThickness = try makeSeries(isSigned: false, sliceThickness: "0")
        let thicknessVolume = try DICOMSeriesLoader.load(folderURL: zeroThickness.folder)
        XCTAssertEqual(thicknessVolume.slices, 4)
        XCTAssertGreaterThan(thicknessVolume.info.spacing.slice, 0)

        let zeroSpacing = try makeSeries(isSigned: false, spacingBetweenSlices: "0.0")
        let spacingVolume = try DICOMSeriesLoader.load(folderURL: zeroSpacing.folder)
        XCTAssertEqual(spacingVolume.slices, 4)
        XCTAssertEqual(spacingVolume.info.spacing.slice, thicknessVolume.info.spacing.slice, accuracy: 1e-9)
    }

    func testUndefinedLengthUnknownElementIsSkippedAsImplicitVR() throws {
        // A PACS or anonymizer that re-encodes a private sequence as UN keeps
        // its items in Implicit VR Little Endian (PS3.5 6.2.2).
        let series = try makeSeries(isSigned: false, privateUnknownSequence: true)
        let volume = try DICOMSeriesLoader.load(folderURL: series.folder)
        XCTAssertEqual(volume.slices, series.slices)
        XCTAssertEqual(volume.info.ignoredFileCount, 0)
    }

    func testEmptyTypeTwoSliceThicknessUsesImagePositions() throws {
        let series = try makeSeries(
            isSigned: false,
            sliceThickness: "",
            imagePositions: [0, 0.8, 1.6, 2.4]
        )

        let volume = try DICOMSeriesLoader.load(folderURL: series.folder)
        XCTAssertEqual(volume.slices, series.slices)
        XCTAssertEqual(volume.info.spacing.slice, 0.8, accuracy: 1e-9)
    }

    func testMalformedGeometrySliceIsSkippedWhenACompatibleSeriesRemains() throws {
        let series = try makeSeries(
            isSigned: false,
            pixelSpacings: ["0.3\\bad", "1\\1", "1\\1", "1\\1"]
        )

        let volume = try DICOMSeriesLoader.load(folderURL: series.folder)
        XCTAssertEqual(volume.slices, series.slices - 1)
        XCTAssertEqual(volume.info.ignoredFileCount, 1)
        XCTAssertEqual(volume.info.spacing.row, 1)
        XCTAssertEqual(volume.info.spacing.column, 1)
    }

    func testIrregularSliceSpacingIsRejected() throws {
        let series = try makeSeries(
            isSigned: false,
            imagePositions: [0, 1, 2.6, 3.6]
        )
        XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: series.folder))
    }

    func testMalformedInstanceNumberIsIgnoredWithoutTrapping() throws {
        let series = try makeSeries(
            isSigned: false,
            instanceNumbers: ["NaN", "2", "3", "4"]
        )
        let volume = try DICOMSeriesLoader.load(folderURL: series.folder)
        XCTAssertEqual(volume.slices, 3)
        XCTAssertEqual(volume.info.ignoredFileCount, 1)
    }

    /// Non-image files in a study folder must be skipped, not treated as an
    /// unreadable series.
    func testNonDICOMFilesAreIgnored() throws {
        let series = try makeSeries(isSigned: false)
        try Data("not a dicom file at all".utf8)
            .write(to: series.folder.appendingPathComponent("notes.txt"))
        try Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0])
            .write(to: series.folder.appendingPathComponent("preview.png"))

        let volume = try DICOMSeriesLoader.load(folderURL: series.folder)
        XCTAssertEqual(volume.slices, series.slices)
        XCTAssertEqual(volume.info.ignoredFileCount, 0)
    }

    /// Disc exports often name slices without an extension. Gives each slice
    /// such a name and returns the renamed files in slice order.
    @discardableResult
    private func removeSliceExtensions(in series: SyntheticSeries) throws -> [URL] {
        try (0..<series.slices).map { slice in
            let source = series.folder.appendingPathComponent("slice\(slice).dcm")
            let destination = series.folder.appendingPathComponent("IM00000\(slice)")
            try FileManager.default.moveItem(at: source, to: destination)
            return destination
        }
    }

    func testExtensionlessSlicesReportTheirUnsupportedTransferSyntax() throws {
        // JPEG 2000 Lossless stays unsupported; its name joins the UID.
        let series = try makeSeries(isSigned: false, transferSyntax: "1.2.840.10008.1.2.4.90")
        try removeSliceExtensions(in: series)
        // A non-image object's generic error must not mask the named cause,
        // whichever order the folder enumerator returns the files in.
        var report = DICOMWriter()
        report.addUI(group: 0x0002, element: 0x0010, "1.2.840.10008.1.2.1")
        report.addCS(group: 0x0008, element: 0x0060, "SR")
        try report.data.write(to: series.folder.appendingPathComponent("report.dcm"))

        XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: series.folder)) { error in
            guard case .unsupportedTransferSyntax(let syntax)? = error as? DICOMLoadError else {
                return XCTFail("Expected the unsupported transfer syntax, received \(error)")
            }
            XCTAssertEqual(syntax, "JPEG 2000 Lossless, 1.2.840.10008.1.2.4.90")
        }
    }

    func testTruncatedExtensionlessEdgeSliceIsCountedAsIgnored() throws {
        let series = try makeSeries(isSigned: false)
        let slices = try removeSliceExtensions(in: series)
        let edge = try XCTUnwrap(slices.last)
        let data = try Data(contentsOf: edge)
        try data.prefix(data.count / 2).write(to: edge)

        let volume = try DICOMSeriesLoader.load(folderURL: series.folder)
        XCTAssertEqual(volume.slices, series.slices - 1)
        XCTAssertEqual(volume.info.ignoredFileCount, 1)
        XCTAssertEqual(volume.info.unreadableImageFileCount, 1,
                       "A dropped slice must be counted as an unreadable DICOM file")
    }

    func testDICOMDIRAndLooseBareDatasetsAreNotCountedAsIgnored() throws {
        let series = try makeSeries(isSigned: false)
        try removeSliceExtensions(in: series)
        var directory = DICOMWriter()
        directory.addUI(group: 0x0002, element: 0x0002, "1.2.840.10008.1.3.10")
        directory.addUI(group: 0x0002, element: 0x0010, "1.2.840.10008.1.2.1")
        directory.addCS(group: 0x0004, element: 0x1130, "STUDY")
        try directory.data.write(to: series.folder.appendingPathComponent("DICOMDIR"))
        // Passes the loose bare-dataset sniff but has no Part 10 preamble.
        try Data([0x20, 0x00, 0x0D, 0x00, 0x55, 0x49, 0x02, 0x00, 0x31, 0x00])
            .write(to: series.folder.appendingPathComponent("LOCKFILE"))

        let volume = try DICOMSeriesLoader.load(folderURL: series.folder)
        XCTAssertEqual(volume.slices, series.slices)
        XCTAssertEqual(volume.info.ignoredFileCount, 0)
    }

    func testPreambleSniffReadsOnlyTheFileHeader() throws {
        let series = try makeSeries(isSigned: false, sliceCount: 1)
        let slice = series.folder.appendingPathComponent("slice0.dcm")
        XCTAssertTrue(DICOMParser.hasPart10Preamble(url: slice))

        let bare = series.folder.appendingPathComponent("bare")
        try Data([0x08, 0x00, 0x60, 0x00, 0x43, 0x53, 0x02, 0x00, 0x43, 0x54]).write(to: bare)
        XCTAssertFalse(DICOMParser.hasPart10Preamble(url: bare))
        XCTAssertFalse(DICOMParser.hasPart10Preamble(url: series.folder.appendingPathComponent("missing")))

        // A large unrelated file is rejected from its first bytes, with the
        // same error a whole-file read produced.
        let movie = series.folder.appendingPathComponent("movie.dcm")
        try Data(repeating: 0xFF, count: 4 * 1_024 * 1_024).write(to: movie)
        XCTAssertFalse(DICOMParser.hasPart10Preamble(url: movie))
        XCTAssertThrowsError(try DICOMParser.inspect(url: movie)) { error in
            guard case .malformedFile(let name)? = error as? DICOMLoadError else {
                return XCTFail("Expected a malformed-file rejection, received \(error)")
            }
            XCTAssertEqual(name, "movie.dcm")
        }
    }

    func testSingleFrameReopenRejectsMetadataChangedAfterInspection() throws {
        let original = try makeSeries(isSigned: false, rescaleSlope: 1, sliceCount: 1)
        let replacement = try makeSeries(isSigned: false, rescaleSlope: 2, sliceCount: 1)
        let sourceURL = original.folder.appendingPathComponent("slice0.dcm")
        let metadata = try DICOMParser.inspect(url: sourceURL)
        let updated = try Data(contentsOf: replacement.folder.appendingPathComponent("slice0.dcm"))
        try updated.write(to: sourceURL, options: .atomic)

        XCTAssertThrowsError(try DICOMParser.decodePixels(from: metadata),
                             "Old intensity metadata must not be applied to a replacement object")
    }

    func testFolderLoadRejectsMetadataChangedBetweenScanningAndDecoding() throws {
        let original = try makeSeries(isSigned: false, rescaleSlope: 1, sliceCount: 32)
        let replacement = try makeSeries(isSigned: false, rescaleSlope: 2, sliceCount: 1)
        let sourceURL = original.folder.appendingPathComponent("slice0.dcm")
        let updated = try Data(contentsOf: replacement.folder.appendingPathComponent("slice0.dcm"))

        XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: original.folder, progress: { stage in
            if case .scanning(filesInspected: 32) = stage {
                // This callback runs after every header has been inspected but
                // before the loader opens the selected objects for decoding.
                try? updated.write(to: sourceURL, options: .atomic)
            }
        }), "A replaced source must fail the complete load instead of mixing headers and pixels")
        XCTAssertEqual(try Data(contentsOf: sourceURL), updated,
                       "The fixture must replace the source at the scan/decode boundary")
    }

    func testCancellationDuringParallelInspectionStopsTheLoad() throws {
        let series = try makeSeries(isSigned: false, sliceCount: 64)
        let cancellation = DICOMLoadCancellation()

        XCTAssertThrowsError(
            try DICOMSeriesLoader.load(
                folderURL: series.folder,
                progress: { stage in
                    if case .scanning(let filesInspected) = stage,
                       filesInspected >= 32 {
                        cancellation.cancel()
                    }
                },
                cancellation: cancellation
            )
        ) { error in
            guard let loadError = error as? DICOMLoadError,
                  case .loadCancelled = loadError else {
                return XCTFail("Expected scan cancellation, received \(error)")
            }
        }
    }

    func testCancellationDuringParallelDecodeStopsTheLoad() throws {
        let series = try makeSeries(isSigned: false, sliceCount: 40)
        let cancellation = DICOMLoadCancellation()

        XCTAssertThrowsError(
            try DICOMSeriesLoader.load(
                folderURL: series.folder,
                progress: { stage in
                    if case .decoding(let fraction) = stage, fraction > 0 {
                        cancellation.cancel()
                    }
                },
                cancellation: cancellation
            )
        ) { error in
            guard let loadError = error as? DICOMLoadError,
                  case .loadCancelled = loadError else {
                return XCTFail("Expected decode cancellation, received \(error)")
            }
        }
    }

    func testShiftedSliceOriginsAreRejectedBeforeDecoding() throws {
        let series = try makeSeries(isSigned: false,
            imageOrigins: ["0\\0\\0", "0.2\\0\\1", "0.4\\0\\2", "0.6\\0\\3"])
        XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: series.folder))
    }

    func testModalityMapThatOverflowsFloatIsRejected() throws {
        let series = try makeSeries(isSigned: false, rescaleSlope: 1e38)
        XCTAssertThrowsError(try DICOMParser.inspect(url: series.folder.appendingPathComponent("slice0.dcm")))
    }

    func testDirectDecodePreservesValuesAndDoesNotWriteOutsideDestination() throws {
        for (signed, bits) in [(false, 8), (true, 8), (false, 12), (true, 12), (false, 16), (true, 16)] {
            let series = try makeSeries(isSigned: signed, bitsStored: bits, bitsAllocated: bits == 8 ? 8 : 16)
            let metadata = try DICOMParser.inspect(url: series.folder.appendingPathComponent("slice0.dcm"))
            let expected = try DICOMParser.decodePixels(from: metadata)
            var destination = [UInt16](repeating: 0xCAFE, count: expected.values.count + 2)
            let range = try destination.withUnsafeMutableBufferPointer { buffer in
                try DICOMParser.decodePixels(from: metadata,
                    into: UnsafeMutableBufferPointer(start: buffer.baseAddress! + 1, count: expected.values.count))
            }
            XCTAssertEqual(Array(destination.dropFirst().dropLast()), expected.values)
            XCTAssertEqual(destination.first, 0xCAFE)
            XCTAssertEqual(destination.last, 0xCAFE)
            XCTAssertEqual(range.minimumStored, expected.minimumStored)
            XCTAssertEqual(range.maximumStored, expected.maximumStored)
        }
    }

    func testInvalidDecodeMetadataLeavesDestinationUntouched() throws {
        let series = try makeSeries(isSigned: false)
        let metadata = try DICOMParser.inspect(url: series.folder.appendingPathComponent("slice0.dcm"))
        for invalid in 0..<4 {
            var corrupted = metadata
            switch invalid {
            case 0: corrupted.pixelDataOffset = -1
            case 1: corrupted.bitsAllocated = 32
            case 2: corrupted.rows = Int.max
            default: corrupted.pixelDataLength = 1
            }
            var destination = [UInt16](repeating: 0xCAFE, count: series.rows * series.columns)
            XCTAssertThrowsError(try destination.withUnsafeMutableBufferPointer {
                try DICOMParser.decodePixels(from: corrupted, into: $0)
            })
            XCTAssertTrue(destination.allSatisfy { $0 == 0xCAFE })
        }
    }

    func testNativePixelDecodeCancelsAfterProgressAcrossEncodings() throws {
        // More than one decode block, with a ragged final vector. The last
        // case starts on the second byte of an OW word, like an odd-sized
        // frame in a big-endian multi-frame object.
        let rows = 257, columns = 257, pixelCount = rows * columns
        let encodings: [(allocated: Int, stored: Int, highBit: Int, signed: Bool, bigEndian: Bool, offset: Int)] = [
            (16, 16, 15, false, false, 0),
            (16, 12, 14, true, false, 0),
            (16, 12, 11, false, true, 0),
            (8, 8, 7, false, false, 0),
            (8, 8, 7, true, false, 0),
            (8, 8, 7, false, true, 1)
        ]
        for encoding in encodings {
            var metadata = DICOMFileMetadata(url: URL(fileURLWithPath: "/synthetic/native-cancel.dcm"))
            metadata.rows = rows; metadata.columns = columns
            metadata.bitsAllocated = encoding.allocated; metadata.bitsStored = encoding.stored
            metadata.highBit = encoding.highBit; metadata.isSigned = encoding.signed
            metadata.transferSyntax = encoding.bigEndian ? "1.2.840.10008.1.2.2" : "1.2.840.10008.1.2.1"
            metadata.pixelDataOffset = encoding.offset
            metadata.pixelDataLength = pixelCount * (encoding.allocated / 8)
            metadata.pixelDataValueLength = metadata.pixelDataOffset + metadata.pixelDataLength
            var data = Data(repeating: 0, count: metadata.pixelDataValueLength)
            var expected = [UInt16]()
            let mask: UInt16 = encoding.stored == 16 ? .max : UInt16((1 << encoding.stored) - 1)
            let bias: UInt16 = encoding.signed ? UInt16(1 << (encoding.stored - 1)) : 0
            for index in 0..<pixelCount {
                let packed = UInt16(truncatingIfNeeded: index * 37)
                if encoding.allocated == 16 {
                    data[index * 2] = UInt8(truncatingIfNeeded: encoding.bigEndian ? packed >> 8 : packed)
                    data[index * 2 + 1] = UInt8(truncatingIfNeeded: encoding.bigEndian ? packed : packed >> 8)
                } else {
                    let address = encoding.bigEndian ? (metadata.pixelDataOffset + index) ^ 1 : index
                    data[address] = UInt8(truncatingIfNeeded: packed)
                }
                let word = encoding.allocated == 8 ? packed & 0xFF : packed
                expected.append(((word >> (encoding.highBit - encoding.stored + 1)) & mask) ^ bias)
            }
            var decoded = [UInt16](repeating: 0, count: pixelCount)
            let range = try decoded.withUnsafeMutableBufferPointer {
                try DICOMParser.decodePixels(from: metadata, data: data, into: $0)
            }
            XCTAssertEqual(decoded, expected)
            XCTAssertEqual(range.minimumStored, expected.min())
            XCTAssertEqual(range.maximumStored, expected.max())

            let cancellation = NativeDecodeCancellationProbe()
            var partial = [UInt16](repeating: 0xCAFE, count: pixelCount)
            XCTAssertThrowsError(try partial.withUnsafeMutableBufferPointer {
                try DICOMParser.decodePixels(from: metadata, data: data,
                                             isCancelled: { cancellation.isCancelled() }, into: $0)
            }) { error in
                guard case DICOMLoadError.loadCancelled = error else {
                    return XCTFail("Expected native decode cancellation, received \(error)")
                }
            }
            XCTAssertEqual(partial.first, expected.first, "Cancellation must occur after decoding starts")
            XCTAssertEqual(partial.last, 0xCAFE, "Cancellation must stop before the whole frame is written")
        }
    }

    func testTruncatedPixelPayloadIsRejectedDuringInspection() throws {
        let series = try makeSeries(isSigned: false)
        let url = series.folder.appendingPathComponent("slice0.dcm")
        var data = try Data(contentsOf: url)
        let tag = try XCTUnwrap(data.range(of: Data([0xE0, 0x7F, 0x10, 0, 0x4F, 0x57])))
        // Keep the element internally bounded, but shorter than its rows/columns require.
        let lengthOffset = tag.lowerBound + 8
        data.replaceSubrange(lengthOffset..<(lengthOffset + 4), with: [2, 0, 0, 0])
        data.removeSubrange((tag.lowerBound + 14)..<data.count)
        try data.write(to: url)
        XCTAssertThrowsError(try DICOMParser.inspect(url: url))
    }

    func testMalformedUnsignedShortAndPixelRepresentationAreRejected() throws {
        for invalidLength in [true, false] {
            let series = try makeSeries(isSigned: false)
            let url = series.folder.appendingPathComponent("slice0.dcm")
            var data = try Data(contentsOf: url)
            let tag = try XCTUnwrap(data.range(of: Data([0x28, 0, 3, 1, 0x55, 0x53])))
            if invalidLength {
                data[tag.lowerBound + 6] = 1
                data.remove(at: tag.lowerBound + 9)
            } else {
                data[tag.lowerBound + 8] = 2
            }
            try data.write(to: url)
            XCTAssertThrowsError(try DICOMParser.inspect(url: url))
        }
    }

    func testUndefinedSequencesHaveABoundedNestingDepth() throws {
        for depth in [8, 96] {
            let series = try makeSeries(isSigned: false)
            let url = series.folder.appendingPathComponent("slice0.dcm")
            var data = try Data(contentsOf: url)
            var sequence = Data()
            for _ in 0..<depth {
                sequence.append(contentsOf: [8, 0, 0x11, 0x11, 0x53, 0x51, 0, 0, 255, 255, 255, 255])
                sequence.append(contentsOf: [0xFE, 0xFF, 0, 0xE0, 255, 255, 255, 255])
            }
            for _ in 0..<depth {
                sequence.append(contentsOf: [0xFE, 0xFF, 0x0D, 0xE0, 0, 0, 0, 0])
                sequence.append(contentsOf: [0xFE, 0xFF, 0xDD, 0xE0, 0, 0, 0, 0])
            }
            data.insert(contentsOf: sequence, at: 132)
            try data.write(to: url)
            if depth == 8 { XCTAssertNoThrow(try DICOMParser.inspect(url: url)) }
            else { XCTAssertThrowsError(try DICOMParser.inspect(url: url)) }
        }
    }
}

private final class NativeDecodeCancellationProbe: @unchecked Sendable {
    private let lock = NSLock()
    private var checks = 0

    func isCancelled() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        checks += 1
        return checks >= 3
    }
}

/// Minimal explicit-VR little-endian DICOM writer used to build fixtures.
struct DICOMWriter {
    private(set) var data: Data

    init() {
        data = Data(repeating: 0, count: 128)
        data.append(contentsOf: Array("DICM".utf8))
    }

    mutating func addUI(group: UInt16, element: UInt16, _ value: String) {
        addString(group: group, element: element, vr: "UI", value: value)
    }

    mutating func addCS(group: UInt16, element: UInt16, _ value: String) {
        addString(group: group, element: element, vr: "CS", value: value)
    }

    mutating func addDS(group: UInt16, element: UInt16, _ value: String) {
        addString(group: group, element: element, vr: "DS", value: value)
    }

    mutating func addIS(group: UInt16, element: UInt16, _ value: String) {
        addString(group: group, element: element, vr: "IS", value: value)
    }

    mutating func addUS(group: UInt16, element: UInt16, _ value: UInt16) {
        appendTag(group: group, element: element)
        data.append(contentsOf: Array("US".utf8))
        appendUInt16(2)
        appendUInt16(value)
    }

    mutating func addSS(group: UInt16, element: UInt16, _ value: Int16) {
        appendTag(group: group, element: element)
        data.append(contentsOf: Array("SS".utf8))
        appendUInt16(2)
        appendUInt16(UInt16(bitPattern: value))
    }

    mutating func addText(group: UInt16, element: UInt16, vr: String, bytes: Data) {
        var value = bytes
        if !value.count.isMultiple(of: 2) { value.append(0x20) }
        appendTag(group: group, element: element)
        data.append(contentsOf: vr.utf8)
        appendUInt16(UInt16(value.count))
        data.append(value)
    }

    /// An undefined-length UN element holding one undefined-length item with
    /// an Implicit VR Little Endian element whose length bytes are not a VR.
    mutating func addUndefinedLengthUnknownSequence(group: UInt16, element: UInt16) {
        appendTag(group: group, element: element)
        data.append(contentsOf: Array("UN".utf8))
        appendUInt16(0)
        appendUInt32(UInt32.max)
        appendTag(group: 0xFFFE, element: 0xE000)
        appendUInt32(UInt32.max)
        appendTag(group: group, element: 0x1020)
        appendUInt32(6)
        data.append(contentsOf: Array("ABCDEF".utf8))
        appendTag(group: 0xFFFE, element: 0xE00D)
        appendUInt32(0)
        appendTag(group: 0xFFFE, element: 0xE0DD)
        appendUInt32(0)
    }

    mutating func addPixelData(_ pixels: [UInt16], bitsAllocated: Int = 16) {
        appendTag(group: 0x7FE0, element: 0x0010)
        data.append(contentsOf: Array("OW".utf8))
        appendUInt16(0)
        appendUInt32(UInt32(pixels.count * (bitsAllocated / 8)))
        for pixel in pixels {
            if bitsAllocated == 8 { data.append(UInt8(truncatingIfNeeded: pixel)) }
            else { appendUInt16(pixel) }
        }
    }

    private mutating func addString(group: UInt16, element: UInt16, vr: String, value: String) {
        var bytes = Array(value.utf8)
        if !bytes.count.isMultiple(of: 2) { bytes.append(0x20) }
        appendTag(group: group, element: element)
        data.append(contentsOf: Array(vr.utf8))
        appendUInt16(UInt16(bytes.count))
        data.append(contentsOf: bytes)
    }

    private mutating func appendTag(group: UInt16, element: UInt16) {
        appendUInt16(group)
        appendUInt16(element)
    }

    private mutating func appendUInt16(_ value: UInt16) {
        data.append(UInt8(value & 0xFF))
        data.append(UInt8(value >> 8))
    }

    private mutating func appendUInt32(_ value: UInt32) {
        for shift in stride(from: 0, to: 32, by: 8) {
            data.append(UInt8((value >> UInt32(shift)) & 0xFF))
        }
    }
}
