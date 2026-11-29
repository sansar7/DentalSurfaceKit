// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import XCTest
@testable import DentalSurfaceKit

/// Mixed disc exports and parent-folder mistakes use synthetic images only.
final class DICOMNestedImportTests: XCTestCase {
    private func makeFolder() throws -> URL {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("cbct-nested-import-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: folder) }
        return folder
    }

    @discardableResult
    private func writeSeries(
        into folder: URL, count: Int, study: String = "1.2.3.1", series: String = "1.2.3.2",
        patient: String = "SYNTHETIC", slope: String = "1", value: UInt16 = 100,
        extension suffix: String = "dcm"
    ) throws -> [URL] {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return try (0..<count).map { slice in
            var file = DICOMFixtureBuilder.ctSlice(
                transferSyntax: "1.2.840.10008.1.2.1", rows: 4, columns: 5,
                bitsStored: 12, signed: false, instance: slice + 1, position: Double(slice) * 0.4,
                seriesUID: series, studyUID: study, patientID: patient,
                seriesDescription: "CT", rescaleSlope: slope, pixelSpacing: "0.4\\0.4")
            file.nativePixelData([UInt16](repeating: value + UInt16(slice), count: 20))
            let name = suffix.isEmpty ? "IM\(slice)" : "IM\(slice).\(suffix)"
            let url = folder.appendingPathComponent(name)
            try file.data.write(to: url)
            return url
        }
    }

    private func selection(in folder: URL) throws -> DICOMSeriesSelectionRequest {
        do {
            _ = try DICOMSeriesLoader.load(sourceURL: folder)
            XCTFail("A folder with independent volumes must require a choice")
            throw DICOMLoadError.noSupportedSeries
        } catch DICOMLoadError.seriesSelectionRequired(let request) {
            return request
        }
    }

    func testNestedSmallerCTIsOfferedRegardlessOfTheLargerCTSliceCount() throws {
        let folder = try makeFolder()
        try writeSeries(into: folder.appendingPathComponent("large/export/images"), count: 40)
        try writeSeries(into: folder.appendingPathComponent("small/export/images"), count: 3,
                        study: "1.2.4.1", series: "1.2.4.2", value: 500, extension: "")
        let request = try selection(in: folder)
        XCTAssertEqual(request.candidates.map(\.frameCount), [40, 3])
        XCTAssertEqual(request.candidates.map(\.relativeFolder), ["large/export/images", "small/export/images"])
        XCTAssertEqual(request.candidates.map(\.seriesDescription), ["CT", "CT"])
        let small = try DICOMSeriesLoader.load(request, selecting: 1)
        XCTAssertEqual(small.slices, 3)
        XCTAssertEqual(small.rawVoxel(x: 1, y: 1, z: 2), 502)
        XCTAssertEqual(small.info.ignoredFileCount, 40)
        XCTAssertEqual(try DICOMSeriesLoader.inspect(sourceURL: folder).candidates.map(\.id),
                       request.candidates.map(\.id))
    }

    func testReusedSeriesAndSOPUIDsDoNotCollapseDifferentStudies() throws {
        let folder = try makeFolder()
        try writeSeries(into: folder.appendingPathComponent("first"), count: 3, value: 100)
        try writeSeries(into: folder.appendingPathComponent("second"), count: 3, study: "1.2.3.9", value: 900)
        let request = try selection(in: folder)
        XCTAssertEqual(request.candidates.count, 2)
        XCTAssertEqual(Set(request.candidates.map(\.id)).count, 2)
        XCTAssertEqual(Set(request.candidates.map(\.seriesInstanceUID)).count, 1)
        let loaded = try request.candidates.indices.map { try DICOMSeriesLoader.load(request, selecting: $0) }
        XCTAssertEqual(Set(loaded.map { $0.info.identity.studyInstanceUID }), ["1.2.3.1", "1.2.3.9"])
        XCTAssertEqual(Set(loaded.map { $0.rawVoxel(x: 0, y: 0, z: 0) }), [100, 900])
    }

    func testReusedSOPWithConflictingIdentityOrRescaleIsNotDiscardedAsACopy() throws {
        for conflict in ["patient", "rescale"] {
            let folder = try makeFolder()
            try writeSeries(into: folder.appendingPathComponent("first"), count: 3)
            try writeSeries(into: folder.appendingPathComponent("second"), count: 3,
                            patient: conflict == "patient" ? "OTHER-SYNTHETIC" : "SYNTHETIC",
                            slope: conflict == "rescale" ? "2" : "1")
            XCTAssertThrowsError(try DICOMSeriesLoader.load(sourceURL: folder)) { error in
                guard case .inconsistentSeries? = error as? DICOMLoadError else {
                    return XCTFail("Conflicting \(conflict) was not rejected: \(error)")
                }
            }
        }
    }

    func testIndependentMultiFrameFilesWithoutSeriesUIDsRemainSeparate() throws {
        let folder = try makeFolder()
        for index in 0..<2 {
            var file = DICOMFixtureBuilder.ctSlice(
                transferSyntax: "1.2.840.10008.1.2.1", rows: 4, columns: 5,
                bitsStored: 12, signed: false, instance: 1, position: 0, seriesUID: "",
                seriesDescription: "CT", frames: 3, framePositions: [0, 0.5, 1])
            file.nativePixelData([UInt16](repeating: UInt16(100 + index), count: 60))
            try file.data.write(to: folder.appendingPathComponent("volume\(index).dcm"))
        }
        let request = try selection(in: folder)
        XCTAssertEqual(request.candidates.map(\.frameCount), [3, 3])
        XCTAssertTrue(request.candidates.allSatisfy { $0.relativeFolder == nil })
        XCTAssertEqual(request.candidates.map(\.seriesDescription), ["CT", "CT"])
        XCTAssertEqual(Set(request.candidates.compactMap(\.sourceFileName)), ["volume0.dcm", "volume1.dcm"])
        let values = try request.candidates.indices.map {
            try DICOMSeriesLoader.load(request, selecting: $0).rawVoxel(x: 0, y: 0, z: 0)
        }
        XCTAssertEqual(Set(values), [100, 101])
    }

    func testDirectFileLoadsOnlyItsImageAndNeverScansSiblingStudies() throws {
        let folder = try makeFolder()
        let urls = try writeSeries(into: folder, count: 5)
        try writeSeries(into: folder.appendingPathComponent("another-study"), count: 3, series: "1.2.4.2")
        let volume = try DICOMSeriesLoader.load(sourceURL: urls[2])
        XCTAssertEqual(volume.slices, 1)
        XCTAssertEqual(volume.info.sourceFileCount, 1)
        XCTAssertEqual(volume.info.ignoredFileCount, 0)
        XCTAssertEqual(volume.rawVoxel(x: 0, y: 0, z: 0), 102)
    }

    func testDICOMDIRExplainsFolderSelectionAndMixedFolderIgnoresUnrelatedFiles() throws {
        let folder = try makeFolder()
        let images = try writeSeries(into: folder.appendingPathComponent("DICOM/IMAGES"), count: 3, extension: "")
        let index = folder.appendingPathComponent("DICOMDIR")
        try Data("Synthetic directory index".utf8).write(to: index)
        try Data("Read the images in DICOM/IMAGES".utf8).write(to: folder.appendingPathComponent("README.txt"))
        // Dental CBCT Studio's saved files are skipped even when filled with DICOM bytes.
        try FileManager.default.copyItem(at: images[0], to: folder.appendingPathComponent("copy.cbctstate"))
        try FileManager.default.copyItem(at: images[0], to: folder.appendingPathComponent("copy.cbctreview"))
        XCTAssertThrowsError(try DICOMSeriesLoader.load(sourceURL: index)) { error in
            guard case .directoryIndexSelected? = error as? DICOMLoadError else {
                return XCTFail("Expected DICOMDIR guidance, got \(error)")
            }
        }
        let volume = try DICOMSeriesLoader.load(sourceURL: folder)
        XCTAssertEqual(volume.slices, 3)
        XCTAssertEqual(volume.info.sourceFileCount, 3)
        XCTAssertEqual(volume.info.ignoredFileCount, 0)
    }

    func testNestedDuplicateDiscCopiesStayOneSeries() throws {
        let folder = try makeFolder()
        try writeSeries(into: folder.appendingPathComponent("disc-one/DICOM"), count: 3)
        try writeSeries(into: folder.appendingPathComponent("disc-two/DICOM"), count: 3)
        let volume = try DICOMSeriesLoader.load(sourceURL: folder)
        XCTAssertEqual(volume.slices, 3)
        XCTAssertEqual(volume.info.sourceFileCount, 3)
        XCTAssertEqual(volume.info.ignoredFileCount, 3)
    }

    func testLargeReusedUIDExportKeepsEverySpatialSliceAndFoldsItsCopies() {
        let count = 4_096
        let copies = (0..<count).flatMap { slice in
            ["b", "a"].map { copy in
                var file = DICOMFileMetadata(url: URL(fileURLWithPath: "/synthetic/\(copy)/\(slice).dcm"))
                file.sopInstanceUID = "1.2.3.4"
                file.instanceNumber = slice + 1
                file.imagePosition = Vector3(x: 0, y: 0, z: Double(slice) * 0.3)
                file.orientation = .standardAxial
                return file
            }
        }
        let unique = DICOMSeriesLoader.withoutDuplicateInstances(copies)
        XCTAssertEqual(unique.count, count)
        XCTAssertEqual(unique.map(\.instanceNumber), Array(1...count))
        XCTAssertTrue(unique.allSatisfy { $0.url.path.hasPrefix("/synthetic/a/") })
    }

    func testUnreadableNestedFolderIsNotSilentlyOmitted() throws {
        let folder = try makeFolder()
        try writeSeries(into: folder.appendingPathComponent("readable"), count: 3)
        let blocked = folder.appendingPathComponent("blocked")
        try writeSeries(into: blocked, count: 3, series: "1.2.4.2")
        try FileManager.default.setAttributes([.posixPermissions: 0], ofItemAtPath: blocked.path)
        defer { try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: blocked.path) }
        guard !FileManager.default.isReadableFile(atPath: blocked.path) else {
            throw XCTSkip("This test runner can read directories regardless of POSIX permissions")
        }
        XCTAssertThrowsError(try DICOMSeriesLoader.load(sourceURL: folder)) { error in
            guard case .folderCouldNotBeRead? = error as? DICOMLoadError else {
                return XCTFail("An incomplete folder traversal must be reported: \(error)")
            }
        }
    }
}
