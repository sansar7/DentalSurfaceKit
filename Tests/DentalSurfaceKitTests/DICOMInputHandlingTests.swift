// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation
import XCTest
@testable import DentalSurfaceKit

/// How a folder scan treats links, unreadable or short slice files, DICOM
/// objects without an image, ZIP archives and missing paths; what it says
/// about them; and how the series list tells look-alike scans apart.
/// Synthetic files only.
final class DICOMInputHandlingTests: XCTestCase {
    private func makeFolder() throws -> URL {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("cbct-input-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        addTeardownBlock {
            // Restore permissions a test removed, so the folder can be deleted.
            if let files = FileManager.default.enumerator(atPath: folder.path) {
                for case let name as String in files {
                    try? FileManager.default.setAttributes([.posixPermissions: 0o644],
                                                           ofItemAtPath: folder.appendingPathComponent(name).path)
                }
            }
            try? FileManager.default.removeItem(at: folder)
        }
        return folder
    }

    /// `count` 4 × 5 slices 0.4 mm apart, named `IM000000`, `IM000001`, ...
    /// (no extension, as disc exports name them) unless `suffix` is given.
    @discardableResult
    private func writeSlices(
        into folder: URL, count: Int, series: String = "1.2.826.0.1.3680043.2.1125.7",
        description: String = "CBCT", suffix: String = "", patientName: String = "Synthetic^Phantom"
    ) throws -> [URL] {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return try (0..<count).map { slice in
            var file = DICOMFixtureBuilder.ctSlice(
                transferSyntax: "1.2.840.10008.1.2.1", rows: 4, columns: 5, bitsStored: 12, signed: false,
                instance: slice + 1, position: Double(slice) * 0.4, seriesUID: series,
                patientName: patientName, seriesDescription: description, pixelSpacing: "0.4\\0.4")
            file.nativePixelData([UInt16](repeating: UInt16(100 + slice), count: 20))
            let name = String(format: "IM%06d", slice) + (suffix.isEmpty ? "" : ".\(suffix)")
            let url = folder.appendingPathComponent(name)
            try file.data.write(to: url)
            return url
        }
    }

    private func link(_ link: URL, to target: URL) throws {
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: target)
    }

    /// Removes read permission; nil when this runner can read the file anyway.
    private func makeUnreadable(_ url: URL) throws -> URL? {
        try FileManager.default.setAttributes([.posixPermissions: 0], ofItemAtPath: url.path)
        return FileManager.default.isReadableFile(atPath: url.path) ? nil : url
    }

    private func expectError(
        _ body: @autoclosure () throws -> some Any,
        file: StaticString = #filePath, line: UInt = #line,
        _ check: (DICOMLoadError) -> Bool
    ) {
        XCTAssertThrowsError(try body(), file: file, line: line) { error in
            guard let loadError = error as? DICOMLoadError, check(loadError) else {
                return XCTFail("Unexpected error: \(error)", file: file, line: line)
            }
        }
    }

    // MARK: - Links

    func testSourcePathThatIsALinkToAFolderLoads() throws {
        let folder = try makeFolder()
        try writeSlices(into: folder.appendingPathComponent("scan"), count: 4)
        let linked = folder.appendingPathComponent("linked-scan")
        try link(linked, to: folder.appendingPathComponent("scan"))
        let volume = try DICOMSeriesLoader.load(sourceURL: linked)
        XCTAssertEqual(volume.slices, 4)
        XCTAssertEqual(volume.rawVoxel(x: 0, y: 0, z: 3), 103)
    }

    func testFolderOfLinksToFilesLoadsEverySlice() throws {
        let folder = try makeFolder()
        let slices = try writeSlices(into: folder.appendingPathComponent("store"), count: 4)
        let links = folder.appendingPathComponent("links")
        try FileManager.default.createDirectory(at: links, withIntermediateDirectories: true)
        for (index, slice) in slices.enumerated() {
            try link(links.appendingPathComponent("slice-link-\(index)"), to: slice)
        }
        let volume = try DICOMSeriesLoader.load(sourceURL: links)
        XCTAssertEqual(volume.slices, 4)
        XCTAssertEqual(volume.info.ignoredFileCount, 0)
        XCTAssertEqual(volume.rawVoxel(x: 0, y: 0, z: 2), 102)
    }

    func testSecondLinkToAnAlreadyListedFileIsNotCountedTwice() throws {
        let folder = try makeFolder()
        let slices = try writeSlices(into: folder, count: 4)
        try link(folder.appendingPathComponent("again-0"), to: slices[0])
        try link(folder.appendingPathComponent("again-1"), to: slices[1])
        try link(folder.appendingPathComponent("again-1b"), to: slices[1])
        let volume = try DICOMSeriesLoader.load(sourceURL: folder)
        XCTAssertEqual(volume.slices, 4)
        XCTAssertEqual(volume.info.sourceFileCount, 4)
        XCTAssertEqual(volume.info.ignoredFileCount, 0)
    }

    func testBrokenLinkIsSkippedQuietly() throws {
        let folder = try makeFolder()
        try writeSlices(into: folder, count: 4)
        try link(folder.appendingPathComponent("IM000099"), to: folder.appendingPathComponent("gone/IM000099"))
        let volume = try DICOMSeriesLoader.load(sourceURL: folder)
        XCTAssertEqual(volume.slices, 4)
        XCTAssertEqual(volume.info.ignoredFileCount, 0)
        XCTAssertEqual(volume.info.unreadableImageFileCount, 0)
    }

    func testLinkedSubfolderIsSkipped() throws {
        let folder = try makeFolder()
        let scan = folder.appendingPathComponent("scan")
        try writeSlices(into: scan, count: 4)
        // Another scan reached only through a link: not searched, so no
        // choice between two series is asked for.
        let other = folder.appendingPathComponent("elsewhere")
        try writeSlices(into: other, count: 5, series: "1.2.826.0.1.3680043.2.1125.8")
        try link(scan.appendingPathComponent("linked-other"), to: other)
        let volume = try DICOMSeriesLoader.load(sourceURL: scan)
        XCTAssertEqual(volume.slices, 4)
        XCTAssertEqual(volume.info.ignoredFileCount, 0)
    }

    func testFolderHoldingOnlyALinkedSubfolderSaysLinksAreNotFollowed() throws {
        let folder = try makeFolder()
        try writeSlices(into: folder.appendingPathComponent("elsewhere"), count: 4)
        let outer = folder.appendingPathComponent("outer")
        try FileManager.default.createDirectory(at: outer, withIntermediateDirectories: true)
        try link(outer.appendingPathComponent("scan"), to: folder.appendingPathComponent("elsewhere"))
        expectError(try DICOMSeriesLoader.load(sourceURL: outer)) {
            if case .noDICOMFilesLinkedFoldersSkipped = $0 { true } else { false }
        }
        XCTAssertTrue(DICOMLoadError.noDICOMFilesLinkedFoldersSkipped.localizedDescription.contains("symbolic link"))

        // An empty folder keeps the plain message.
        let empty = folder.appendingPathComponent("empty")
        try FileManager.default.createDirectory(at: empty, withIntermediateDirectories: true)
        expectError(try DICOMSeriesLoader.load(sourceURL: empty)) {
            if case .noDICOMFiles = $0 { true } else { false }
        }
    }

    func testNonexistentPathSaysItDoesNotExist() throws {
        let missing = try makeFolder().appendingPathComponent("no-such-scan")
        expectError(try DICOMSeriesLoader.load(sourceURL: missing)) {
            if case .sourceNotFound = $0 { true } else { false }
        }
        XCTAssertThrowsError(try CBCTStudy.load(from: missing)) { error in
            XCTAssertTrue(error.localizedDescription.hasPrefix("Nothing exists at this path."), "\(error)")
        }
        XCTAssertThrowsError(try CBCTStudy.listSeries(in: missing))
    }

    // MARK: - Slices that cannot be read

    func testUnreadableExtensionlessSliceIsCounted() throws {
        let folder = try makeFolder()
        let slices = try writeSlices(into: folder, count: 6)
        guard try makeUnreadable(slices[5]) != nil else {
            throw XCTSkip("This test runner can read files regardless of POSIX permissions")
        }
        let volume = try DICOMSeriesLoader.load(sourceURL: folder)
        XCTAssertEqual(volume.slices, 5)
        XCTAssertEqual(volume.info.unreadableImageFileCount, 1)
        XCTAssertEqual(try CBCTStudy.load(from: folder).unreadableFileCount, 1)
    }

    func testUnreadableFilePassedDirectlySaysItCouldNotBeRead() throws {
        let folder = try makeFolder()
        let slices = try writeSlices(into: folder, count: 1, suffix: "dcm")
        guard try makeUnreadable(slices[0]) != nil else {
            throw XCTSkip("This test runner can read files regardless of POSIX permissions")
        }
        expectError(try DICOMSeriesLoader.load(sourceURL: slices[0])) {
            if case .fileCouldNotBeRead("IM000000.dcm") = $0 { true } else { false }
        }
    }

    func testShortAndEmptySliceFilesAreCountedButOtherSmallFilesAreNot() throws {
        let folder = try makeFolder()
        let slices = try writeSlices(into: folder, count: 6)
        // The last slice cut to 50 bytes, and an empty slice file.
        try Data(try Data(contentsOf: slices[5]).prefix(50)).write(to: slices[5])
        try Data().write(to: folder.appendingPathComponent("IM000099"))
        // Small files that are obviously something else stay quiet.
        for name in ["README.txt", "README", "LOCKFILE", "viewer.exe", "autorun.inf", "DICOMDIR", ".DS_Store"] {
            try Data("synthetic".utf8).write(to: folder.appendingPathComponent(name))
        }
        try Data().write(to: folder.appendingPathComponent("empty.txt"))
        let volume = try DICOMSeriesLoader.load(sourceURL: folder)
        XCTAssertEqual(volume.slices, 5)
        XCTAssertEqual(volume.info.unreadableImageFileCount, 2)
        XCTAssertEqual(volume.info.ignoredFileCount, 2)
    }

    func testMissingMiddleSliceThatCouldNotBeReadExplainsTheSpacingError() throws {
        let folder = try makeFolder()
        let slices = try writeSlices(into: folder, count: 6)
        try Data().write(to: slices[3])
        expectError(try DICOMSeriesLoader.load(sourceURL: folder)) {
            if case .inconsistentSpacingWithUnreadableFiles(_, unreadableFileCount: 1) = $0 { true } else { false }
        }
        XCTAssertThrowsError(try CBCTStudy.load(from: folder)) { error in
            let message = error.localizedDescription
            XCTAssertTrue(message.contains("slice spacing is irregular"), message)
            XCTAssertTrue(message.contains("1 file(s) in this folder look like slices but could not be read"), message)
        }

        // Without an unreadable file the message stays as it was.
        let gap = try makeFolder()
        let gapSlices = try writeSlices(into: gap, count: 6)
        try FileManager.default.removeItem(at: gapSlices[3])
        expectError(try DICOMSeriesLoader.load(sourceURL: gap)) {
            if case .inconsistentSeries = $0 { true } else { false }
        }
    }

    // MARK: - Objects without an image

    /// A DICOM object with no Pixel Data: a report, a note, a document.
    private func nonImageObject(sopClass: String?, modality: String,
                                transferSyntax: String = "1.2.840.10008.1.2.1") -> Data {
        var file = DICOMFixtureBuilder()
        if let sopClass { file.text(0x0002_0002, "UI", sopClass) }
        file.text(0x0002_0010, "UI", transferSyntax)
        if let sopClass { file.text(0x0008_0016, "UI", sopClass) }
        file.text(0x0008_0060, "CS", modality)
        file.text(0x0020_000D, "UI", "1.2.826.0.1.3680043.2.1125.0")
        return file.data
    }

    /// An RGB picture with complete image geometry, like a screenshot.
    private func colourPicture() -> Data {
        var file = DICOMFixtureBuilder()
        file.text(0x0002_0002, "UI", "1.2.840.10008.5.1.4.1.1.7")
        file.text(0x0002_0010, "UI", "1.2.840.10008.1.2.1")
        file.text(0x0008_0060, "CS", "OT")
        file.text(0x0020_000E, "UI", "1.2.826.0.1.3680043.2.1125.9")
        file.text(0x0020_0032, "DS", "0\\0\\0")
        file.text(0x0020_0037, "DS", "1\\0\\0\\0\\1\\0")
        file.us(0x0028_0002, 3)
        file.text(0x0028_0004, "CS", "RGB")
        file.us(0x0028_0006, 0)
        file.us(0x0028_0010, 2)
        file.us(0x0028_0011, 2)
        file.text(0x0028_0030, "DS", "1\\1")
        file.us(0x0028_0100, 8)
        file.us(0x0028_0101, 8)
        file.us(0x0028_0102, 7)
        file.us(0x0028_0103, 0)
        file.raw(DICOMFixtureBuilder.elementBytes(0x7FE0_0010, "OB", Data(repeating: 0x80, count: 12)))
        return file.data
    }

    func testReportsNotesAndPicturesAreNotCountedAsUnreadableSlices() throws {
        let folder = try makeFolder()
        try writeSlices(into: folder, count: 4)
        // A dose report, a key-object note named only by its modality, a
        // presentation state in a transfer syntax this package cannot read,
        // and a colour screenshot.
        try nonImageObject(sopClass: "1.2.840.10008.5.1.4.1.1.88.67", modality: "SR")
            .write(to: folder.appendingPathComponent("dose.dcm"))
        try nonImageObject(sopClass: nil, modality: "KO").write(to: folder.appendingPathComponent("note.dcm"))
        try nonImageObject(sopClass: "1.2.840.10008.5.1.4.1.1.11.1", modality: "PR",
                           transferSyntax: "1.2.840.10008.1.2.4.90")
            .write(to: folder.appendingPathComponent("SR000001"))
        try colourPicture().write(to: folder.appendingPathComponent("screenshot.dcm"))

        let volume = try DICOMSeriesLoader.load(sourceURL: folder)
        XCTAssertEqual(volume.slices, 4)
        XCTAssertEqual(volume.info.unreadableImageFileCount, 0)
        XCTAssertEqual(volume.info.ignoredFileCount, 4)
        XCTAssertEqual(try CBCTStudy.load(from: folder).unreadableFileCount, 0)

        // A slice cut short before its Pixel Data is still an unreadable slice.
        let cut = try makeFolder()
        let slices = try writeSlices(into: cut, count: 5)
        let bytes = try Data(contentsOf: slices[4])
        let pixelData = try XCTUnwrap(bytes.range(of: Data([0xE0, 0x7F, 0x10, 0x00]), options: .backwards))
        try bytes.prefix(pixelData.lowerBound).write(to: slices[4])
        let shortened = try DICOMSeriesLoader.load(sourceURL: cut)
        XCTAssertEqual(shortened.slices, 4)
        XCTAssertEqual(shortened.info.unreadableImageFileCount, 1)
    }

    func testFolderHoldingOnlyAReportNamesIt() throws {
        let folder = try makeFolder()
        try nonImageObject(sopClass: "1.2.840.10008.5.1.4.1.1.88.22", modality: "SR")
            .write(to: folder.appendingPathComponent("report.dcm"))
        expectError(try DICOMSeriesLoader.load(sourceURL: folder)) {
            if case .notAnImage("report.dcm") = $0 { true } else { false }
        }
        XCTAssertTrue(DICOMLoadError.notAnImage("report.dcm").localizedDescription.hasPrefix("report.dcm holds no grayscale CT image"))
    }

    // MARK: - ZIP archives

    func testZipArchiveSaysToUnzipIt() throws {
        let folder = try makeFolder()
        let archive = folder.appendingPathComponent("scan.zip")
        try (Data([0x50, 0x4B, 0x03, 0x04]) + Data(repeating: 0x11, count: 300)).write(to: archive)
        expectError(try DICOMSeriesLoader.load(sourceURL: archive)) {
            if case .archiveNotExtracted("scan.zip") = $0 { true } else { false }
        }
        // A folder that holds only the archive says the same.
        expectError(try DICOMSeriesLoader.load(sourceURL: folder)) {
            if case .archiveNotExtracted("scan.zip") = $0 { true } else { false }
        }
        // Beside a readable scan, the archive is skipped quietly.
        try writeSlices(into: folder, count: 4)
        let volume = try DICOMSeriesLoader.load(sourceURL: folder)
        XCTAssertEqual(volume.slices, 4)
        XCTAssertEqual(volume.info.ignoredFileCount, 0)
    }

    // MARK: - Patient details

    func testPatientNameDoesNotDecideWhichFilesFormASeries() throws {
        // Patient names are not read, so two spellings of one name in one
        // series (an edited export) neither split nor block the series.
        let folder = try makeFolder()
        let slices = try writeSlices(into: folder, count: 4)
        try writeSlices(into: folder.appendingPathComponent("tmp"), count: 4, patientName: "Synthetic^Phantom^Other")
        try FileManager.default.removeItem(at: slices[2])
        try FileManager.default.moveItem(at: folder.appendingPathComponent("tmp/IM000002"), to: slices[2])
        try FileManager.default.removeItem(at: folder.appendingPathComponent("tmp"))
        let volume = try DICOMSeriesLoader.load(sourceURL: folder)
        XCTAssertEqual(volume.slices, 4)
    }

    // MARK: - Series list

    func testSeriesListTellsLookAlikeScansApartByFolderAndSpacing() throws {
        let folder = try makeFolder()
        try writeSlices(into: folder.appendingPathComponent("pre-op/DICOM"), count: 4)
        try writeSlices(into: folder.appendingPathComponent("post-op/DICOM"), count: 4,
                        series: "1.2.826.0.1.3680043.2.1125.8")
        let series = try CBCTStudy.listSeries(in: folder)
        XCTAssertEqual(series.count, 2)
        XCTAssertEqual(Set(series.compactMap(\.folder)), ["pre-op/DICOM", "post-op/DICOM"])
        for summary in series {
            XCTAssertEqual(try XCTUnwrap(summary.sliceSpacing), 0.4, accuracy: 1e-9)
            XCTAssertNil(summary.fileName)
            let folderName = try XCTUnwrap(summary.folder)
            XCTAssertEqual(summary.location, folderName)
            // Folder names can hold a patient's name, so the description
            // never shows them; the command-line tool adds the location only
            // when two lines would otherwise be the same.
            XCTAssertTrue(summary.description.hasPrefix(
                "\(summary.index): CBCT, CT, 5 x 4 x 4, slice spacing 0.4 mm"), summary.description)
            XCTAssertFalse(summary.description.contains(folderName), summary.description)
            XCTAssertFalse(summary.description.contains("-op"), summary.description)
        }

        // The command-line tool prints these lines when it asks for a choice.
        XCTAssertThrowsError(try CBCTStudy.load(from: folder)) { error in
            guard case DentalSurfaceKitError.seriesSelectionRequired(let listed) = error else {
                return XCTFail("Expected a series choice, received \(error)")
            }
            XCTAssertEqual(listed.map(\.description), series.map(\.description))
        }

        // Directly in the folder that was listed: no location is shown.
        let flat = try makeFolder()
        try writeSlices(into: flat, count: 4)
        let only = try XCTUnwrap(CBCTStudy.listSeries(in: flat).first)
        XCTAssertNil(only.folder)
        XCTAssertNil(only.location)
        XCTAssertEqual(only.description, "0: CBCT, CT, 5 x 4 x 4, slice spacing 0.4 mm [preferred]")
    }

    // MARK: - Cancellation

    /// Cancelling the task that runs a load must stop the Dispatch workers
    /// scanning headers on other threads, not only the calling thread.
    func testCancellingTheCallingTaskStopsEveryScanWorker() async throws {
        let folder = try makeFolder()
        let total = 512
        try writeSlices(into: folder, count: total)
        let box = CancellableTaskBox()
        let task = Task.detached { () -> Int? in
            do {
                _ = try DICOMSeriesLoader.inspect(sourceURL: folder, progress: { stage in
                    if case .scanning(let inspected) = stage {
                        box.record(inspected)
                        box.cancel()
                    }
                })
                return nil
            } catch DICOMLoadError.loadCancelled {
                return box.highestRecorded
            }
        }
        box.set(task)
        let reached = try await task.value
        let highest = try XCTUnwrap(reached, "The scan finished instead of stopping")
        XCTAssertLessThan(highest, total, "Workers kept scanning after the task was cancelled")
    }
}

/// Lets a progress callback cancel the task it runs in, even if the callback
/// fires before the task handle is stored, and records the progress seen.
private final class CancellableTaskBox: @unchecked Sendable {
    private let lock = NSLock()
    private var task: Task<Int?, Error>?
    private var cancelRequested = false
    private var highest = 0

    func set(_ task: Task<Int?, Error>) {
        lock.lock()
        self.task = task
        let cancelNow = cancelRequested
        lock.unlock()
        if cancelNow { task.cancel() }
    }

    func cancel() {
        lock.lock()
        cancelRequested = true
        let task = self.task
        lock.unlock()
        task?.cancel()
    }

    func record(_ value: Int) {
        lock.lock()
        highest = max(highest, value)
        lock.unlock()
    }

    var highestRecorded: Int {
        lock.lock()
        defer { lock.unlock() }
        return highest
    }
}
