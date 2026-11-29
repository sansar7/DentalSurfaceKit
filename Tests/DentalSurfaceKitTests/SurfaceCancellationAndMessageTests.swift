// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation
import XCTest
@testable import DentalSurfaceKit

/// Cancellation of Smooth surface builds, and the wording of the
/// not-enough-memory and too-small messages. Everything here is synthetic.
final class SurfaceCancellationAndMessageTests: XCTestCase {
    // MARK: Cancellation

    func testSmoothBuildsInACancelledTaskStopWithCancellationError() async throws {
        let result = try Self.boxSegmentation()
        let task = Task { () -> [Error?] in
            withUnsafeCurrentTask { $0?.cancel() }
            var errors: [Error?] = []
            do {
                _ = try result.surface(for: .lowerJaw, style: .smooth)
                errors.append(nil)
            } catch {
                errors.append(error)
            }
            do {
                _ = try result.combinedSurface(for: [.lowerJaw])
                errors.append(nil)
            } catch {
                errors.append(error)
            }
            return errors
        }
        let errors = await task.value
        XCTAssertEqual(errors.count, 2)
        for error in errors {
            XCTAssertTrue(error is CancellationError, "\(String(describing: error))")
        }
    }

    /// A cancellation that arrives while workers are already running must
    /// reach every worker, not only the one on the calling thread.
    func testCancellationRequestedMidBuildReachesRunningWorkers() async throws {
        let iterations = 8
        let entered = Counter()
        let task = Task.detached { () -> Int in
            try withCallerCancellation({ false }) { isCancelled in
                let seen = Counter()
                DispatchQueue.concurrentPerform(iterations: iterations) { _ in
                    entered.increment()
                    // Wait for the cancellation, but never hang the suite.
                    let deadline = Date().addingTimeInterval(20)
                    while !isCancelled(), Date() < deadline { usleep(1_000) }
                    if isCancelled() { seen.increment() }
                }
                return seen.value
            }
        }
        while entered.value == 0 { try await Task.sleep(for: .milliseconds(5)) }
        task.cancel()
        let seen = try await task.value
        XCTAssertEqual(seen, iterations, "every worker sees a cancellation requested after it started")
    }

    // MARK: Messages

    func testCombinedTooSmallMessageReadsCorrectly() {
        XCTAssertEqual(
            DentalSurfaceKitError.surfaceTooSmall(.combined([.lowerJaw, .lowerTeeth])).errorDescription,
            "The model labelled only small fragments of the chosen structures; none is large enough to form a combined surface."
        )
        XCTAssertEqual(
            DentalSurfaceKitError.surfaceTooSmall(.structure(.lowerJaw)).errorDescription,
            "The model labelled only small fragments of the lower jaw; none is large enough to form a surface."
        )
    }

    func testDeviceLimitMessagesDoNotSuggestClosingApps() {
        XCTAssertEqual(
            DentalSurfaceKitError.notEnoughMemory(.structure(.lowerJaw), style: .smooth, deviceLimitReached: true).errorDescription,
            "The lower jaw surface needs more memory than one surface build may use on this device "
                + "(one eighth of its RAM, at most 16 GiB), so closing other apps will not help. "
                + "Exact voxels surfaces need less memory than Smooth ones."
        )
        XCTAssertEqual(
            DentalSurfaceKitError.notEnoughMemory(.combined([.lowerJaw, .lowerTeeth]), style: .smooth, deviceLimitReached: true).errorDescription,
            "The combined surface needs more memory than one surface build may use on this device "
                + "(one eighth of its RAM, at most 16 GiB), so closing other apps will not help. "
                + "Combine fewer structures, or build each structure as its own surface."
        )
    }

    func testShortHeadroomMessagesGiveAdviceThatCanHelp() {
        let single = DentalSurfaceKitError.notEnoughMemory(.structure(.lowerJaw), style: .smooth, deviceLimitReached: false).errorDescription
        let combined = DentalSurfaceKitError.notEnoughMemory(.combined([.lowerJaw, .lowerTeeth]), style: .smooth, deviceLimitReached: false).errorDescription
        #if os(iOS) && !targetEnvironment(simulator)
        XCTAssertEqual(single, "The app has too little memory available right now to build the lower jaw surface; "
            + "closing other apps does not give it more. Exact voxels surfaces need less memory than Smooth ones.")
        XCTAssertEqual(combined, "The app has too little memory available right now to build the combined surface; "
            + "closing other apps does not give it more. Combine fewer structures, or build each structure as its own surface.")
        #else
        XCTAssertEqual(single, "There is not enough free memory right now to build the lower jaw surface. "
            + "Close other apps and try again. Exact voxels surfaces need less memory than Smooth ones.")
        XCTAssertEqual(combined, "There is not enough free memory right now to build the combined surface. "
            + "Close other apps and try again. Combine fewer structures, or build each structure as its own surface.")
        #endif
    }

    func testExactVoxelsMemoryMessagesDoNotSuggestExactVoxels() {
        let limit = DentalSurfaceKitError.notEnoughMemory(.structure(.lowerJaw), style: .exactVoxels,
                                                          deviceLimitReached: true).errorDescription
        XCTAssertEqual(limit, "The lower jaw surface needs more memory than one surface build may use on this device "
            + "(one eighth of its RAM, at most 16 GiB), so closing other apps will not help.")
        let free = DentalSurfaceKitError.notEnoughMemory(.structure(.lowerJaw), style: .exactVoxels,
                                                         deviceLimitReached: false).errorDescription ?? ""
        XCTAssertFalse(free.contains("Exact voxels"), free)
        XCTAssertEqual(DentalSurfaceKitError.surfaceBuildFailed(.structure(.canals), reason: "A check failed.")
            .errorDescription, "The mandibular canals surface could not be built. A check failed.")
    }

    func testInternalBudgetMessageGivesNoAdvice() {
        let message = SkullMeshBuildError.tooComplex(maximumTriangles: 10).errorDescription ?? ""
        XCTAssertTrue(message.hasPrefix("The surface exceeds the memory budget for this build"), message)
        XCTAssertFalse(message.contains("Close other apps"), message)
    }

    func testWorkingBytesReportsWhenTheDeviceCapSetsTheBudget() throws {
        let mebibyte = UInt64(1_024 * 1_024)
        let cap = Int(min(ProcessInfo.processInfo.physicalMemory / 8, 16_384 * mebibyte))
        let (bytes, deviceLimitReached) = try DentalSegmentationResult.workingBytes(for: .structure(.canals), style: .smooth)
        XCTAssertGreaterThan(bytes, 0)
        XCTAssertLessThanOrEqual(bytes, cap)
        XCTAssertEqual(deviceLimitReached, bytes == cap)
    }

    // MARK: Fixtures

    private final class Counter: @unchecked Sendable {
        private let lock = NSLock()
        private var count = 0

        var value: Int {
            lock.lock()
            defer { lock.unlock() }
            return count
        }

        func increment() {
            lock.lock()
            count += 1
            lock.unlock()
        }
    }

    /// A study whose model labels hold one box of lower jaw.
    private static func boxSegmentation() throws -> DentalSegmentationResult {
        let columns = 40, rows = 80, slices = 30
        var info = DICOMSeriesInfo(
            identity: StudyIdentity(
                studyInstanceUID: "1.2.3.4", seriesInstanceUID: "1.2.3.5",
                seriesDescription: "SYNTHETIC PHANTOM"
            ),
            columns: columns, rows: rows, slices: slices,
            spacing: VoxelSpacing(row: 0.25, column: 0.5, slice: 1),
            orientation: .standardAxial,
            modality: "CT", sourceFileCount: slices, ignoredFileCount: 0,
            photometricInterpretation: "MONOCHROME2", bitsStored: 16, isSigned: false,
            rescaleSlope: 1, rescaleIntercept: -1_024, valueSlope: 1, valueIntercept: -1_024,
            defaultWindowCenter: 400, defaultWindowWidth: 2_000,
            valueMinimum: -1_024, valueMaximum: 3_071
        )
        info.firstImagePosition = Vector3(x: 5, y: 6, z: 7)
        let volume = DICOMVolume(voxels: [UInt16](repeating: 24, count: columns * rows * slices), info: info)
        let geometry = try DentalSegmentatorEngine.makeGeometry(volume: volume)
        var labels = [UInt8](repeating: 0, count: geometry.voxelCount)
        for superior in 30..<60 {
            for anterior in 10..<30 {
                for right in 10..<30 {
                    labels[geometry.linearIndex(superior: superior, anterior: anterior, right: right)] =
                        DentalAnatomyLabel.lowerJawbone.rawValue
                }
            }
        }
        let segmentation = try DentalSegmentation(geometry: geometry, labels: labels)
        return try DentalSegmentationResult(study: CBCTStudy(volume: volume), segmentation: segmentation)
    }
}
