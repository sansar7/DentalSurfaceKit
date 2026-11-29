// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Darwin
import Foundation
import XCTest
@testable import DentalSurfaceKit

/// The command-line tool's file bookkeeping (`OutputFolderSession`), with
/// stand-in files in temporary folders. The rule every test checks: an STL
/// never exists under its final name without its JSON sidecar.
final class OutputFolderSessionTests: XCTestCase {
    private let canals = "canals_smooth", teeth = "lower-teeth_smooth", combined = "combined_smooth"

    // MARK: Locked files (finding: a locked STL lost its sidecar)

    func testALockedEarlierSTLKeepsItsSidecarAndTheErrorSaysItIsLocked() throws {
        let folder = try makeFolder()
        try writeEarlierPair(teeth, in: folder)
        try lock(folder.appendingPathComponent("\(teeth).stl"))
        let session = try OutputFolderSession(folder: folder, plannedNames: names(canals, teeth), overwrite: true)
        try session.writePair(stem: canals, sidecar: Data("new".utf8), writeSTL: writeNewSTL)
        XCTAssertThrowsError(try session.writePair(stem: teeth, sidecar: Data("new".utf8), writeSTL: writeNewSTL)) { error in
            let message = error.localizedDescription
            XCTAssertTrue(message.contains("\(teeth).stl"), message)
            XCTAssertTrue(message.contains("the file is locked"), message)
            XCTAssertFalse(message.contains("permission"), message)
        }
        XCTAssertEqual(try contents(folder, "\(teeth).stl"), "earlier")
        XCTAssertEqual(try contents(folder, "\(teeth).json"), "earlier")

        // The run completes: the locked STL cannot be removed, so its sidecar stays too.
        let ending = session.finish(completed: true)
        XCTAssertEqual(Set(ending.notRemoved.map(\.name)), ["\(teeth).stl", "\(teeth).json"])
        XCTAssertTrue(exists(folder, "\(teeth).json"))
        XCTAssertEqual(ending.fromOtherRuns, ["\(teeth).stl", "\(teeth).json"])
        try assertEverySTLHasItsSidecar(folder)
        XCTAssertEqual(hiddenFiles(folder), [])
    }

    // MARK: Stops and failures part-way (finding: earlier files were deleted)

    func testAStoppedRunKeepsEarlierFilesItDidNotReplaceAndListsThem() throws {
        let folder = try makeFolder()
        for stem in [canals, teeth, combined] { try writeEarlierPair(stem, in: folder) }
        let session = try OutputFolderSession(folder: folder, plannedNames: names(canals, teeth, combined), overwrite: true)
        try session.writePair(stem: canals, sidecar: Data("new".utf8), writeSTL: writeNewSTL)
        // Stopped while writing the second STL.
        XCTAssertThrowsError(try session.writePair(stem: teeth, sidecar: Data("new".utf8)) { _ in
            throw CancellationError()
        }) { XCTAssertTrue($0 is CancellationError) }

        let ending = session.finish(completed: false)
        XCTAssertEqual(ending.replaced, ["\(canals).stl", "\(canals).json"])
        XCTAssertEqual(ending.removed, [])
        XCTAssertEqual(ending.fromOtherRuns, names(teeth, combined))
        XCTAssertEqual(try contents(folder, "\(canals).stl"), "new")
        for stem in [teeth, combined] {
            XCTAssertEqual(try contents(folder, "\(stem).stl"), "earlier", "the earlier pair is put back, intact")
            XCTAssertEqual(try contents(folder, "\(stem).json"), "earlier")
        }
        try assertEverySTLHasItsSidecar(folder)
        XCTAssertEqual(hiddenFiles(folder), [])
    }

    func testACompletedRunRemovesEarlierFilesItDidNotWriteAndSaysSo() throws {
        let folder = try makeFolder()
        for stem in [canals, teeth] { try writeEarlierPair(stem, in: folder) }
        try writeEarlierPair("upper-jaw_exact-voxels", in: folder)  // not planned by this run
        let session = try OutputFolderSession(folder: folder, plannedNames: names(canals, teeth), overwrite: true)
        try session.writePair(stem: canals, sidecar: Data("new".utf8), writeSTL: writeNewSTL)
        let ending = session.finish(completed: true)
        XCTAssertEqual(ending.removed, ["\(teeth).stl", "\(teeth).json"], "the STL goes first")
        XCTAssertEqual(ending.fromOtherRuns, names("upper-jaw_exact-voxels"))
        XCTAssertFalse(exists(folder, "\(teeth).json"))
        try assertEverySTLHasItsSidecar(folder)
    }

    func testAFailedWriteRemovesOnlyItsOwnSidecarAndPutsTheEarlierPairBack() throws {
        let folder = try makeFolder()
        try writeEarlierPair(canals, in: folder)
        let session = try OutputFolderSession(folder: folder, plannedNames: names(canals), overwrite: true)
        XCTAssertThrowsError(try session.writePair(stem: canals, sidecar: Data("new".utf8)) { _ in
            throw POSIXError(.ENOSPC)
        })
        XCTAssertEqual(try contents(folder, "\(canals).json"), "earlier")
        XCTAssertEqual(try contents(folder, "\(canals).stl"), "earlier")
        XCTAssertEqual(hiddenFiles(folder), [])
        XCTAssertEqual(session.finish(completed: false).stranded, [])
    }

    // MARK: A failed STL write (finding: it ended the run with no file named)

    func testAFailedSTLWriteNamesTheFileAndTheRunCarriesOnWithTheOthers() throws {
        let folder = try makeFolder()
        for stem in [canals, teeth] { try writeEarlierPair(stem, in: folder) }
        let session = try OutputFolderSession(folder: folder, plannedNames: names(canals, teeth), overwrite: true)
        let failures: [(Error, String)] = [
            (POSIXError(.ENOSPC), "\(canals).stl could not be written: the disk is full."),
            (POSIXError(.EIO), "\(canals).stl could not be written: \(String(cString: strerror(EIO)))."),
            (STLExporter.ExportError.invalidGeometry, "\(canals).stl could not be written: The surface has "
                + "incomplete or invalid geometry and cannot be exported."),
        ]
        for (failure, message) in failures {
            XCTAssertThrowsError(try session.writePair(stem: canals, sidecar: Data("new".utf8)) { _ in
                throw failure
            }) { error in
                XCTAssertTrue(error is OutputFolderError, "\(error)")
                XCTAssertEqual(error.localizedDescription, message)
            }
            XCTAssertEqual(try contents(folder, "\(canals).stl"), "earlier")
            XCTAssertEqual(try contents(folder, "\(canals).json"), "earlier")
        }
        // The next structure is still written.
        try session.writePair(stem: teeth, sidecar: Data("new".utf8), writeSTL: writeNewSTL)
        XCTAssertEqual(try contents(folder, "\(teeth).stl"), "new")

        // The run failed, so the failed structure's earlier pair is kept.
        let ending = session.finish(completed: false)
        XCTAssertEqual(ending.removed, [])
        XCTAssertEqual(ending.stranded, [])
        XCTAssertEqual(try contents(folder, "\(canals).stl"), "earlier")
        XCTAssertEqual(try contents(folder, "\(canals).json"), "earlier")
        try assertEverySTLHasItsSidecar(folder)
        XCTAssertEqual(hiddenFiles(folder), [])
    }

    func testAnEarlierFileThatCannotBePutBackIsReportedByItsHiddenName() throws {
        let folder = try makeFolder()
        try writeEarlierPair(canals, in: folder)
        let session = try OutputFolderSession(folder: folder, plannedNames: names(canals), overwrite: true)
        // Another program replaces this run's sidecar, then the STL write fails.
        XCTAssertThrowsError(try session.writePair(stem: canals, sidecar: Data("new".utf8)) { url in
            let json = url.deletingPathExtension().appendingPathExtension("json")
            try FileManager.default.removeItem(at: json)
            try Data("stranger".utf8).write(to: json)
            throw POSIXError(.EIO)
        })
        XCTAssertEqual(try contents(folder, "\(canals).json"), "stranger", "a file this run did not write is kept")
        XCTAssertFalse(exists(folder, "\(canals).stl"), "the earlier STL is not put back without its sidecar")
        let ending = session.finish(completed: false)
        XCTAssertEqual(Set(ending.stranded.map(\.name)), ["\(canals).json", "\(canals).stl"])
        for file in ending.stranded {
            XCTAssertTrue(exists(folder, file.backup), file.backup)
            XCTAssertEqual(OutputFileNames.leftover(named: file.backup), .earlier(of: file.name))
        }
    }

    // MARK: Files that come or go during the run

    func testAnEarlierFileDeletedDuringTheRunCountsAsGone() throws {
        let folder = try makeFolder()
        for stem in [canals, teeth] { try writeEarlierPair(stem, in: folder) }
        let session = try OutputFolderSession(folder: folder, plannedNames: names(canals, teeth), overwrite: true)
        try FileManager.default.removeItem(at: folder.appendingPathComponent("\(canals).stl"))
        try FileManager.default.removeItem(at: folder.appendingPathComponent("\(teeth).json"))
        try session.writePair(stem: canals, sidecar: Data("new".utf8), writeSTL: writeNewSTL)
        let ending = session.finish(completed: true)
        XCTAssertEqual(ending.replaced, ["\(canals).json"])
        XCTAssertEqual(ending.removed, ["\(teeth).stl"])
        XCTAssertTrue(ending.notRemoved.isEmpty)
    }

    func testAFileThatAppearsDuringTheRunIsLeftAloneAndNamed() throws {
        let folder = try makeFolder()
        let session = try OutputFolderSession(folder: folder, plannedNames: names(canals, teeth), overwrite: true)
        try Data("other".utf8).write(to: folder.appendingPathComponent("\(canals).json"))
        XCTAssertThrowsError(try session.writePair(stem: canals, sidecar: Data("new".utf8), writeSTL: writeNewSTL)) { error in
            XCTAssertEqual(error as? OutputFolderError, .appeared("\(canals).json"))
            XCTAssertFalse(error.localizedDescription.contains("--overwrite"), error.localizedDescription)
        }
        try Data("other".utf8).write(to: folder.appendingPathComponent("\(teeth).stl"))
        XCTAssertThrowsError(try session.writePair(stem: teeth, sidecar: Data("new".utf8), writeSTL: writeNewSTL)) { error in
            XCTAssertEqual(error as? OutputFolderError, .appeared("\(teeth).stl"))
        }
        XCTAssertEqual(try contents(folder, "\(canals).json"), "other")
        XCTAssertEqual(try contents(folder, "\(teeth).stl"), "other")
        XCTAssertFalse(exists(folder, "\(teeth).json"), "no sidecar was written for a name that is taken")
        _ = session.finish(completed: true)
        XCTAssertEqual(try contents(folder, "\(canals).json"), "other", "never removed: this run did not see it at the start")
    }

    func testAnSTLNameTakenDuringTheWriteIsReportedAsSuch() throws {
        let folder = try makeFolder()
        let session = try OutputFolderSession(folder: folder, plannedNames: names(canals), overwrite: false)
        XCTAssertThrowsError(try session.writePair(stem: canals, sidecar: Data("new".utf8)) { url in
            try Data("other".utf8).write(to: url)
            throw POSIXError(.EEXIST)
        }) { XCTAssertEqual($0 as? OutputFolderError, .appeared("\(canals).stl")) }
        XCTAssertFalse(exists(folder, "\(canals).json"))
    }

    func testWithoutOverwriteAnEarlierFileStopsTheRunBeforeAnythingIsWritten() throws {
        let folder = try makeFolder()
        try writeEarlierPair(teeth, in: folder)
        let session = try OutputFolderSession(folder: folder, plannedNames: names(canals, teeth), overwrite: false)
        XCTAssertThrowsError(try session.refuseEarlierFiles()) {
            guard case DentalSurfaceKitError.outputExists("\(self.teeth).stl") = $0 else { return XCTFail("\($0)") }
        }
        // The lock was released with the failed session.
        XCTAssertNoThrow(try OutputFolderSession(folder: folder, plannedNames: names(canals), overwrite: false))
    }

    // MARK: Lock

    func testASecondRunIntoTheSameFolderIsRefusedUntilTheFirstEnds() throws {
        let folder = try makeFolder()
        let first = try OutputFolderSession(folder: folder, plannedNames: names(canals), overwrite: true)
        XCTAssertEqual(first.lockState, .held)
        XCTAssertThrowsError(try OutputFolderSession(folder: folder, plannedNames: names(canals), overwrite: true)) {
            XCTAssertEqual($0 as? OutputFolderError, .inUse(folder))
        }
        _ = first.finish(completed: false)
        XCTAssertNoThrow(try OutputFolderSession(folder: folder, plannedNames: names(canals), overwrite: true))
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: folder.path), [], "the lock leaves no file")
    }

    // MARK: Leftovers of an interrupted run

    func testAStrandedPairIsPutBackWithOverwriteWhenItsNamesAreFree() throws {
        let folder = try makeFolder()
        let id = UUID().uuidString
        try write("earlier", to: folder, ".\(canals).stl.\(id).earlier")
        try write("earlier", to: folder, ".\(canals).json.\(id).earlier")
        try write("half", to: folder, ".\(teeth).stl.\(id).partial")
        let session = try OutputFolderSession(folder: folder, plannedNames: names(teeth), overwrite: true)
        XCTAssertEqual(try contents(folder, "\(canals).stl"), "earlier")
        XCTAssertEqual(try contents(folder, "\(canals).json"), "earlier")
        XCTAssertEqual(hiddenFiles(folder), [], "the incomplete STL is removed with --overwrite")
        XCTAssertTrue(session.startNotes.contains { $0.hasPrefix("Put back \(canals).stl and \(canals).json") },
                      "\(session.startNotes)")
        XCTAssertTrue(session.startNotes.contains { $0.hasPrefix("Removed .\(teeth).stl.") }, "\(session.startNotes)")
    }

    func testAStrandedSTLAloneIsPutBackBesideItsSidecar() throws {
        let folder = try makeFolder()
        try write("earlier", to: folder, "\(canals).json")
        try write("earlier", to: folder, ".\(canals).stl.\(UUID().uuidString).earlier")
        _ = try OutputFolderSession(folder: folder, plannedNames: names(teeth), overwrite: true)
        XCTAssertEqual(try contents(folder, "\(canals).stl"), "earlier")
        XCTAssertEqual(hiddenFiles(folder), [])
    }

    func testLeftoversAreOnlyReportedWithoutOverwriteOrWhenTheNamesAreTaken() throws {
        let folder = try makeFolder()
        let id = UUID().uuidString
        let backups = [".\(canals).stl.\(id).earlier", ".\(canals).json.\(id).earlier",
                       ".\(teeth).stl.\(id).earlier", ".\(teeth).json.\(id).earlier", ".\(canals).stl.\(id).partial"]
        for backup in backups { try write("earlier", to: folder, backup) }
        try writeEarlierPair(teeth, in: folder)  // the names are taken
        try write("someone's notes", to: folder, ".notes.txt.\(id).earlier")  // not this tool's name
        let plain = try OutputFolderSession(folder: folder, plannedNames: names(combined), overwrite: false)
        XCTAssertEqual(plain.startNotes.count, 5, "\(plain.startNotes)")
        XCTAssertTrue(plain.startNotes.allSatisfy { $0.contains("Command-Shift-.") })
        XCTAssertTrue(plain.startNotes.contains { $0.contains("is the earlier \(canals).stl") && $0.contains("--overwrite") })
        XCTAssertTrue(plain.startNotes.contains { $0.contains("is an incomplete STL") })
        _ = plain.finish(completed: false)
        XCTAssertEqual(Set(hiddenFiles(folder)), Set(backups + [".notes.txt.\(id).earlier"]), "nothing moved or deleted")

        let overwriting = try OutputFolderSession(folder: folder, plannedNames: names(combined), overwrite: true)
        XCTAssertTrue(overwriting.startNotes.contains {
            $0.contains("is the earlier \(teeth).stl") && $0.contains("already exists")
        }, "\(overwriting.startNotes)")
        XCTAssertTrue(exists(folder, ".notes.txt.\(id).earlier"), "a file that is not provably this tool's is kept")
        XCTAssertTrue(exists(folder, ".\(teeth).stl.\(id).earlier"))
    }

    func testASidecarWithoutItsSTLAfterAKillPointsToTheHiddenPair() throws {
        let folder = try makeFolder()
        let id = UUID().uuidString
        try write("new", to: folder, "\(canals).json")
        try write("earlier", to: folder, ".\(canals).stl.\(id).earlier")
        try write("earlier", to: folder, ".\(canals).json.\(id).earlier")
        let session = try OutputFolderSession(folder: folder, plannedNames: names(teeth), overwrite: true)
        XCTAssertEqual(session.startNotes.count, 1, "\(session.startNotes)")
        XCTAssertTrue(session.startNotes[0].hasPrefix("Note: \(canals).json has no STL beside it"), session.startNotes[0])
        XCTAssertTrue(session.startNotes[0].contains(".\(canals).stl.\(id).earlier"), session.startNotes[0])
        XCTAssertEqual(try contents(folder, "\(canals).json"), "new", "nothing is moved or deleted")
    }

    func testAnEmptySTLBesideItsSidecarIsReported() throws {
        let folder = try makeFolder()
        try write("", to: folder, "\(canals).stl")
        try write("sidecar", to: folder, "\(canals).json")
        let session = try OutputFolderSession(folder: folder, plannedNames: names(teeth), overwrite: false)
        XCTAssertEqual(session.startNotes.count, 1)
        XCTAssertTrue(session.startNotes[0].hasPrefix("Note: \(canals).stl is empty"), session.startNotes[0])
    }

    func testLeftoverNamesAreRecognisedOnlyInTheToolsOwnForm() {
        let id = UUID().uuidString
        XCTAssertEqual(OutputFileNames.leftover(named: ".lower-jaw_smooth.stl.\(id).earlier"), .earlier(of: "lower-jaw_smooth.stl"))
        XCTAssertEqual(OutputFileNames.leftover(named: ".combined_smooth.stl.\(id).partial"), .partial(of: "combined_smooth.stl"))
        XCTAssertNil(OutputFileNames.leftover(named: ".lower-jaw_smooth.json.\(id).partial"), "only STLs are written as .partial")
        XCTAssertNil(OutputFileNames.leftover(named: ".lower-jaw_smooth.stl.not-a-uuid.earlier"))
        XCTAssertNil(OutputFileNames.leftover(named: "lower-jaw_smooth.stl.\(id).earlier"))
        XCTAssertNil(OutputFileNames.leftover(named: ".scan.dcm.\(id).earlier"))
        XCTAssertEqual(OutputFileNames.allNames.count, 22)
    }

    // MARK: Second Ctrl-C

    func testAQuitDuringAPairWaitsUntilThePairIsDone() {
        let gate = InterruptGate()
        let quits = LockedCounter()
        gate.protect {
            XCTAssertTrue(gate.quitWhenSafe { quits.increment() })
            XCTAssertEqual(quits.value, 0, "not while the pair is being written")
        }
        XCTAssertEqual(quits.value, 1)
        XCTAssertFalse(gate.quitWhenSafe { quits.increment() })
        XCTAssertEqual(quits.value, 2, "outside a pair it runs at once")
    }

    // MARK: Helpers

    private func names(_ stems: String...) -> [String] { stems.flatMap(OutputFileNames.names(forStem:)) }

    private func writeNewSTL(_ url: URL) throws {
        try Data("new".utf8).write(to: url, options: .withoutOverwriting)
    }

    private func writeEarlierPair(_ stem: String, in folder: URL) throws {
        try write("earlier", to: folder, "\(stem).json")
        try write("earlier", to: folder, "\(stem).stl")
    }

    private func write(_ text: String, to folder: URL, _ name: String) throws {
        try Data(text.utf8).write(to: folder.appendingPathComponent(name))
    }

    private func contents(_ folder: URL, _ name: String) throws -> String {
        String(decoding: try Data(contentsOf: folder.appendingPathComponent(name)), as: UTF8.self)
    }

    private func exists(_ folder: URL, _ name: String) -> Bool {
        FileManager.default.fileExists(atPath: folder.appendingPathComponent(name).path)
    }

    private func hiddenFiles(_ folder: URL) -> [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []).filter { $0.hasPrefix(".") }.sorted()
    }

    private func assertEverySTLHasItsSidecar(_ folder: URL, file: StaticString = #filePath, line: UInt = #line) throws {
        for name in try FileManager.default.contentsOfDirectory(atPath: folder.path) where name.hasSuffix(".stl") {
            XCTAssertTrue(exists(folder, String(name.dropLast(4)) + ".json"), "\(name) has no sidecar", file: file, line: line)
        }
    }

    /// Locks a file as Finder's Locked box does; unlocked again after the test.
    private func lock(_ url: URL) throws {
        try FileManager.default.setAttributes([.immutable: true], ofItemAtPath: url.path)
        addTeardownBlock { try? FileManager.default.setAttributes([.immutable: false], ofItemAtPath: url.path) }
    }

    private func makeFolder() throws -> URL {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("OutputFolderSessionTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        // Teardown blocks run last-added first, so files are unlocked before this.
        addTeardownBlock { try? FileManager.default.removeItem(at: folder) }
        return folder
    }
}

private final class LockedCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    var value: Int { lock.withLock { count } }
    func increment() { lock.withLock { count += 1 } }
}
