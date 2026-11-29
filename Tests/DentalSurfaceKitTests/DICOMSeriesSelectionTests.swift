// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import XCTest
@testable import DentalSurfaceKit

/// Folders with several volume-sized series stop for a choice; folders with
/// one open as before. The chosen series decodes from the completed scan.
final class DICOMSeriesSelectionTests: XCTestCase {
    private func makeFolder() throws -> URL {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("cbct-series-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: folder) }
        return folder
    }

    private struct Series {
        var uid: String
        var slices: Int
        var columns = 8
        var rows = 6
        var description: String? = nil
        var imageType: String? = nil
        var spacing = "0.4\\0.4"
        var step = 0.4
        var fill: (Int, Int) -> UInt16 = { slice, index in UInt16((slice * 100 + index) % 4096) }
    }

    @discardableResult
    private func write(_ series: Series, into folder: URL, prefix: String) throws -> [URL] {
        var urls: [URL] = []
        for slice in 0..<series.slices {
            var file = DICOMFixtureBuilder.ctSlice(transferSyntax: "1.2.840.10008.1.2.1", rows: series.rows,
                                                  columns: series.columns, bitsStored: 12, signed: false,
                                                  instance: slice + 1, position: Double(slice) * series.step,
                                                  seriesUID: series.uid, seriesDescription: series.description,
                                                  imageType: series.imageType, pixelSpacing: series.spacing)
            file.nativePixelData((0..<(series.rows * series.columns)).map { series.fill(slice, $0) })
            let url = folder.appendingPathComponent("\(prefix)\(slice).dcm")
            try file.data.write(to: url)
            urls.append(url)
        }
        return urls
    }

    func testTwoVolumeSizedSeriesRequireAChoiceAndTheChosenOneLoads() throws {
        let folder = try makeFolder()
        let axial = Series(uid: "1.2.3.4.100", slices: 5, description: "Axial 0.4 mm")
        let reformat = Series(uid: "1.2.3.4.200", slices: 4, columns: 10, rows: 7, description: "Coronal",
                              imageType: "DERIVED\\SECONDARY", spacing: "0.3\\0.3", step: 0.3,
                              fill: { slice, index in UInt16((slice * 7 + index * 3) % 4096) })
        try write(axial, into: folder, prefix: "a")
        try write(reformat, into: folder, prefix: "b")

        var request: DICOMSeriesSelectionRequest?
        XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: folder)) { error in
            guard case .seriesSelectionRequired(let pending)? = error as? DICOMLoadError else {
                return XCTFail("Expected a series choice, received \(error)")
            }
            request = pending
        }
        let pending = try XCTUnwrap(request)
        XCTAssertEqual(pending.sourceURL, folder)
        XCTAssertEqual(pending.candidates.count, 2)
        XCTAssertEqual(pending.preferredIndex, 0)
        let first = pending.candidates[0], second = pending.candidates[1]
        XCTAssertTrue(first.isPreferred)
        XCTAssertFalse(second.isPreferred)
        XCTAssertEqual(first.seriesInstanceUID, axial.uid)
        XCTAssertEqual(first.seriesDescription, "Axial 0.4 mm")
        XCTAssertEqual(first.modality, "CT")
        XCTAssertEqual(first.frameCount, 5)
        XCTAssertEqual(first.columns, 8)
        XCTAssertEqual(first.rows, 6)
        XCTAssertEqual(try XCTUnwrap(first.sliceSpacing), 0.4, accuracy: 1e-9)
        XCTAssertFalse(first.isDerivedOrLocalizer)
        XCTAssertEqual(second.seriesInstanceUID, reformat.uid)
        XCTAssertEqual(second.frameCount, 4)
        XCTAssertEqual(second.columns, 10)
        XCTAssertEqual(second.rows, 7)
        XCTAssertEqual(try XCTUnwrap(second.sliceSpacing), 0.3, accuracy: 1e-9)
        XCTAssertTrue(second.isDerivedOrLocalizer)

        // The same list without decoding, from the two-step entry point.
        let inspected = try DICOMSeriesLoader.inspect(sourceURL: folder)
        XCTAssertEqual(inspected.candidates, pending.candidates)

        let chosen = try DICOMSeriesLoader.load(pending, selecting: 1)
        XCTAssertEqual(chosen.info.identity.seriesInstanceUID, reformat.uid)
        XCTAssertEqual(chosen.slices, 4)
        XCTAssertEqual(chosen.columns, 10)
        XCTAssertEqual(chosen.rows, 7)
        XCTAssertEqual(chosen.info.spacing.slice, 0.3, accuracy: 1e-9)
        let expectedVoxel: Int = (3 * 7 + 12 * 3) % 4096 // slice 3, index 12 of the reformat's fill
        XCTAssertEqual(Int(chosen.rawVoxel(x: 2, y: 1, z: 3)), expectedVoxel)
        XCTAssertEqual(chosen.info.sourceFileCount, 4)
        XCTAssertEqual(chosen.info.ignoredFileCount, 5)

        let suggested = try DICOMSeriesLoader.load(pending, selecting: 0)
        XCTAssertEqual(suggested.info.identity.seriesInstanceUID, axial.uid)
        XCTAssertEqual(suggested.slices, 5)
        XCTAssertEqual(suggested.info.ignoredFileCount, 4)

        XCTAssertThrowsError(try DICOMSeriesLoader.load(pending, selecting: 2))
        XCTAssertThrowsError(try DICOMSeriesLoader.load(pending, selecting: -1))
    }

    func testASingleVolumeSizedSeriesOpensWithoutAChoice() throws {
        let folder = try makeFolder()
        try write(Series(uid: "1.2.3.4.100", slices: 9), into: folder, prefix: "a")
        // Two slices are below the volume minimum; this series is skipped as before.
        try write(Series(uid: "1.2.3.4.200", slices: 2, imageType: "DERIVED\\SECONDARY"), into: folder, prefix: "b")
        let volume = try DICOMSeriesLoader.load(folderURL: folder)
        XCTAssertEqual(volume.info.identity.seriesInstanceUID, "1.2.3.4.100")
        XCTAssertEqual(volume.slices, 9)
        XCTAssertEqual(volume.info.ignoredFileCount, 2)
        // Only the volume-sized series is offered as a choice; the scout
        // stays in the ranked list.
        let inspected = try DICOMSeriesLoader.inspect(sourceURL: folder)
        XCTAssertEqual(inspected.candidates.count, 1)
        XCTAssertEqual(inspected.candidates[0].seriesInstanceUID, "1.2.3.4.100")
        XCTAssertEqual(inspected.inspection.plausibleCandidateCount, 1)
        XCTAssertEqual(inspected.inspection.candidateRanks, [0])
        XCTAssertEqual(inspected.inspection.ranked.count, 2)
    }

    func testTheSeriesChoiceListsOnlyVolumeSizedSeriesAndMapsTheChoiceToThem() throws {
        // Two volume-sized series and a two-slice scout: every series offered
        // can form a volume, so the scout is not listed, and a chosen index
        // still resolves to the series it names.
        let folder = try makeFolder()
        let axial = Series(uid: "1.2.3.4.100", slices: 9, description: "Axial")
        let reformat = Series(uid: "1.2.3.4.200", slices: 9, columns: 10, rows: 7, description: "Coronal",
                              imageType: "DERIVED\\SECONDARY", spacing: "0.3\\0.3", step: 0.3,
                              fill: { slice, index in UInt16((slice * 11 + index * 5) % 4096) })
        let scout = Series(uid: "1.2.3.4.300", slices: 2, description: "Scout", imageType: "ORIGINAL\\PRIMARY\\LOCALIZER")
        try write(axial, into: folder, prefix: "a")
        try write(reformat, into: folder, prefix: "b")
        try write(scout, into: folder, prefix: "c")

        var request: DICOMSeriesSelectionRequest?
        XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: folder)) { error in
            guard case .seriesSelectionRequired(let pending)? = error as? DICOMLoadError else {
                return XCTFail("Expected a series choice, received \(error)")
            }
            request = pending
        }
        let pending = try XCTUnwrap(request)
        XCTAssertEqual(pending.candidates.count, 2)
        XCTAssertEqual(pending.inspection.plausibleCandidateCount, 2)
        XCTAssertEqual(pending.inspection.ranked.count, 3)
        XCTAssertEqual(pending.inspection.candidateRanks, [0, 1])
        XCTAssertEqual(pending.candidates.map(\.seriesInstanceUID), [axial.uid, reformat.uid])
        XCTAssertFalse(pending.candidates.contains { $0.seriesInstanceUID == scout.uid })
        XCTAssertEqual(pending.preferredIndex, 0)
        XCTAssertTrue(pending.candidates.allSatisfy { $0.frameCount >= DICOMSeriesLoader.minimumOriginalVolumeFrames })

        let chosen = try DICOMSeriesLoader.load(pending, selecting: 1)
        XCTAssertEqual(chosen.info.identity.seriesInstanceUID, reformat.uid)
        XCTAssertEqual(chosen.slices, 9)
        XCTAssertEqual(chosen.columns, 10)
        XCTAssertEqual(Int(chosen.rawVoxel(x: 3, y: 1, z: 4)), (4 * 11 + 13 * 5) % 4096)
        XCTAssertEqual(chosen.info.sourceFileCount, 9)
        XCTAssertEqual(chosen.info.ignoredFileCount, 11)
        let suggested = try DICOMSeriesLoader.load(pending, selecting: 0)
        XCTAssertEqual(suggested.info.identity.seriesInstanceUID, axial.uid)
        // The scout has no row, so no index reaches it.
        XCTAssertThrowsError(try DICOMSeriesLoader.load(pending, selecting: 2))
    }

    func testAChosenSeriesThatFailsGeometryReportsItsOwnErrorInsteadOfFallingBack() throws {
        let folder = try makeFolder()
        try write(Series(uid: "1.2.3.4.100", slices: 4), into: folder, prefix: "a")
        var irregular = Series(uid: "1.2.3.4.200", slices: 4)
        irregular.step = 0.4
        let urls = try write(irregular, into: folder, prefix: "b")
        // Move one slice off the regular grid.
        var file = DICOMFixtureBuilder.ctSlice(transferSyntax: "1.2.840.10008.1.2.1", rows: 6, columns: 8, bitsStored: 12,
                                              signed: false, instance: 4, position: 2.9, seriesUID: irregular.uid)
        file.nativePixelData([UInt16](repeating: 1, count: 48))
        try file.data.write(to: urls[3])
        let request = try DICOMSeriesLoader.inspect(sourceURL: folder)
        XCTAssertEqual(request.candidates.count, 2)
        let irregularIndex = try XCTUnwrap(request.candidates.firstIndex { $0.seriesInstanceUID == irregular.uid })
        XCTAssertThrowsError(try DICOMSeriesLoader.load(request, selecting: irregularIndex)) { error in
            guard case .inconsistentSeries? = error as? DICOMLoadError else { return XCTFail("\(error)") }
        }
        // Choosing the other series loads it.
        let volume = try DICOMSeriesLoader.load(request, selecting: 1 - irregularIndex)
        XCTAssertEqual(volume.info.identity.seriesInstanceUID, "1.2.3.4.100")
    }
}
