// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import XCTest
@testable import DentalSurfaceKit

final class DentalSegmentationPostprocessorTests: XCTestCase {
    func testCancellationInterruptsContractValidationBeforeReadingTheTail() {
        let geometry = makeGeometry(size: 64)
        var labels = emptyLabels(geometry)
        // Reaching this invalid tail before observing cancellation would
        // report invalidLabelVolume instead of ending the superseded work.
        labels[labels.count - 1] = 255
        let original = labels
        let cancellation = PostprocessorCancellationCountdown(remainingFalsePolls: 2)
        XCTAssertThrowsError(try DentalSegmentationPostprocessor.cleanJawAndCanalLabels(
            labels: &labels, geometry: geometry, isCancelled: cancellation.isCancelled
        )) { error in
            XCTAssertTrue(error is CancellationError, "\(error)")
        }
        XCTAssertEqual(labels, original)
    }

    func testEmptyPredictionRemainsEmpty() throws {
        let geometry = makeGeometry(size: 32)
        var labels = emptyLabels(geometry)
        let original = labels
        let report = try DentalSegmentationPostprocessor.cleanJawAndCanalLabels(labels: &labels, geometry: geometry)
        XCTAssertEqual(labels, original)
        XCTAssertEqual(report, .empty)
    }

    func testStoredComponentIndicesDoNotRetainTheFloodFillQueueCapacity() {
        // After one large component the shared queue holds a buffer sized for
        // it. A later fragment must keep only storage for its own voxels.
        var queue: [Int] = []
        queue.reserveCapacity(1 << 20)
        queue.append(contentsOf: 100..<124)
        let stored = DentalSegmentationPostprocessor.storedComponentIndices(queue)
        XCTAssertEqual(stored, Array(100..<124))
        XCTAssertLessThanOrEqual(stored.capacity, 64)
        queue.removeAll(keepingCapacity: true)
        XCTAssertEqual(stored, Array(100..<124), "Reusing the queue must not alter a stored component")
    }

    func testTinyFiniteSpacingDoesNotTrapDuringIslandAndSpatialCleanup() throws {
        let geometry = DentalSegmentationGeometry(
            superiorCount: 24, anteriorCount: 24, rightCount: 24,
            superiorOrigin: 0, anteriorOrigin: 0, rightOrigin: 0,
            superiorSpacing: 1e-200, anteriorSpacing: 1e-200, rightSpacing: 1e-200,
            volumeXDirection: Vector3(x: 1, y: 0, z: 0),
            volumeYDirection: Vector3(x: 0, y: 1, z: 0),
            volumeZDirection: Vector3(x: 0, y: 0, z: 1)
        )
        var labels = emptyLabels(geometry)
        fill(label: 3, x: 1...4, y: 1...4, z: 1...4, labels: &labels, geometry: geometry)
        fill(label: 3, x: 8...11, y: 8...11, z: 8...11, labels: &labels, geometry: geometry)
        let expected = labels
        let report = try DentalSegmentationPostprocessor.cleanJawAndCanalLabels(
            labels: &labels, geometry: geometry
        )
        XCTAssertEqual(labels, expected)
        XCTAssertEqual(report.removedVoxelCount, 0)
    }

    func testAggregateModelPreservesSkullAndSeparatedJawAnatomyWithoutLegacyToothSupport() throws {
        let geometry = makeGeometry(size: 40)
        var labels = emptyLabels(geometry)
        let upper = DentalAnatomyLabel.upperJawbone.rawValue
        let lower = DentalAnatomyLabel.lowerJawbone.rawValue
        // Valid full-FOV upper skull can meet the acquisition boundary and be
        // disconnected from the tooth-bearing maxilla in a limited field.
        fill(label: upper, x: 0...0, y: 5...34, z: 5...34, labels: &labels, geometry: geometry)
        fill(label: upper, x: 15...20, y: 15...20, z: 15...20, labels: &labels, geometry: geometry)
        fill(label: lower, x: 10...17, y: 10...17, z: 5...10, labels: &labels, geometry: geometry)
        fill(label: lower, x: 25...29, y: 25...29, z: 5...10, labels: &labels, geometry: geometry)
        fill(label: DentalAnatomyLabel.aggregateUpperTeeth.rawValue,
             x: 15...20, y: 15...20, z: 21...23, labels: &labels, geometry: geometry)
        fill(label: DentalAnatomyLabel.aggregateLowerTeeth.rawValue,
             x: 10...17, y: 10...17, z: 11...13, labels: &labels, geometry: geometry)
        let expected = labels
        let report = try DentalSegmentationPostprocessor.cleanJawAndCanalLabels(
            labels: &labels, geometry: geometry
        )
        XCTAssertEqual(labels, expected)
        XCTAssertEqual(report.removedVoxelCount, 0)
    }

    func testAggregateModelRemovesIsolatedSpeckleButNeverRelabelsIt() throws {
        let geometry = makeGeometry(size: 20)
        var labels = emptyLabels(geometry)
        fill(label: 1, x: 5...10, y: 5...10, z: 5...10, labels: &labels, geometry: geometry)
        let speckle = geometry.linearIndex(superior: 17, anterior: 17, right: 17)
        labels[speckle] = 2
        let report = try DentalSegmentationPostprocessor.cleanJawAndCanalLabels(
            labels: &labels, geometry: geometry
        )
        XCTAssertEqual(labels[speckle], 0)
        XCTAssertEqual(report.removedVoxelCount, 1)
        XCTAssertEqual(labels.filter { $0 == 1 }.count, 216)
    }

    func testAggregateModelRejectsLegacyOrUnknownLabelContract() throws {
        let geometry = makeGeometry(size: 12)
        for invalid: UInt8 in [5, 11, 77, 80, 255] {
            var labels = emptyLabels(geometry)
            labels[0] = invalid
            XCTAssertThrowsError(try DentalSegmentationPostprocessor.cleanJawAndCanalLabels(
                labels: &labels, geometry: geometry
            ))
        }
    }

    func testAggregateJawCleanupRemovesOnlySmallRemoteIslandsWithoutChaining() throws {
        let geometry = makeGeometry(size: 100)
        for jaw: UInt8 in [1, 2] {
            var labels = emptyLabels(geometry)
            // Dominant 8,000-voxel component: a fragment must be smaller than
            // 80 voxels AND farther than 15 mm to be considered for removal.
            fill(label: jaw, x: 5...24, y: 5...24, z: 5...24, labels: &labels, geometry: geometry)
            // Small but nearby, 12.5 mm from the dominant bounding box.
            fill(label: jaw, x: 50...52, y: 5...7, z: 5...7, labels: &labels, geometry: geometry)
            // More than 15 mm from the jaw, but within 15 mm of the preceding
            // tiny island. Small-island chains must not protect remote clutter.
            fill(label: jaw, x: 70...72, y: 5...7, z: 5...7, labels: &labels, geometry: geometry)
            // Exact 15 mm boundary remains included.
            fill(label: jaw, x: 55...57, y: 10...12, z: 10...12, labels: &labels, geometry: geometry)
            // A distant 80-voxel fragment is exactly 1% and stays an anchor.
            fill(label: jaw, x: 70...73, y: 70...73, z: 70...74, labels: &labels, geometry: geometry)
            // A small fragment beside that separated anchor must also stay.
            fill(label: jaw, x: 80...82, y: 80...82, z: 80...82, labels: &labels, geometry: geometry)
            var expected = labels
            fill(label: 0, x: 70...72, y: 5...7, z: 5...7, labels: &expected, geometry: geometry)
            let report = try DentalSegmentationPostprocessor.cleanJawAndCanalLabels(
                labels: &labels, geometry: geometry
            )
            XCTAssertEqual(labels, expected)
            XCTAssertEqual(report.removedVoxelsByLabel[jaw], 27)
            XCTAssertEqual(report.removedComponentCount, 1)
        }
    }

    func testAggregateJawCleanupPreservesMasksWhenComponentWorkspaceIsExhausted() throws {
        let geometry = makeGeometry(size: 100)
        var labels = emptyLabels(geometry)
        fill(label: 2, x: 5...24, y: 5...24, z: 5...24, labels: &labels, geometry: geometry)
        fill(label: 2, x: 70...72, y: 5...7, z: 5...7, labels: &labels, geometry: geometry)
        let expected = labels
        let report = try DentalSegmentationPostprocessor.cleanJawAndCanalLabels(
            labels: &labels, geometry: geometry,
            workspaceLimits: .init(maximumStoredComponentIndices: 64,
                                   maximumSpatialBinReferences: 64,
                                   maximumClusterPairChecks: 64)
        )
        XCTAssertEqual(labels, expected)
        XCTAssertTrue(report.didReachWorkspaceLimit)
        XCTAssertEqual(report.labelsWithoutRemoteIslandCleanup, [2])
        XCTAssertEqual(report.removedVoxelCount, 0)
    }

    func testAggregateJawCleanupPreservesMasksWhenComponentCountIsExhausted() throws {
        // The layout above, whose remote island production limits remove.
        let geometry = makeGeometry(size: 100)
        var labels = emptyLabels(geometry)
        fill(label: 2, x: 5...24, y: 5...24, z: 5...24, labels: &labels, geometry: geometry)
        fill(label: 2, x: 70...72, y: 5...7, z: 5...7, labels: &labels, geometry: geometry)
        let expected = labels
        let report = try DentalSegmentationPostprocessor.cleanJawAndCanalLabels(
            labels: &labels, geometry: geometry,
            workspaceLimits: .init(maximumStoredComponentIndices: 6_000_000,
                                   maximumStoredComponentCount: 1,
                                   maximumSpatialBinReferences: 2_000_000,
                                   maximumClusterPairChecks: 4_000_000)
        )
        XCTAssertEqual(labels, expected)
        XCTAssertTrue(report.didReachWorkspaceLimit)
        XCTAssertEqual(report.labelsWithoutRemoteIslandCleanup, [2])
        XCTAssertEqual(report.removedVoxelCount, 0)
    }

    func testCanalCleanupPreservesCanalsWhenPairChecksAreExhausted() throws {
        // Six pieces of one dotted canal track, all within clustering reach of
        // each other, so grouping them needs many pair checks.
        let geometry = makeGeometry(size: 100)
        var labels = emptyLabels(geometry)
        let canal = DentalAnatomyLabel.leftInferiorAlveolarCanal.rawValue
        for piece in 0..<6 {
            let start = 15 + piece * 9
            fill(label: canal, x: 18...20, y: start...(start + 5), z: 20...22, labels: &labels, geometry: geometry)
        }
        let expected = labels
        let report = try DentalSegmentationPostprocessor.cleanJawAndCanalLabels(
            labels: &labels, geometry: geometry,
            workspaceLimits: .init(maximumStoredComponentIndices: 6_000_000,
                                   maximumSpatialBinReferences: 2_000_000,
                                   maximumClusterPairChecks: 1)
        )
        XCTAssertEqual(labels, expected)
        XCTAssertTrue(report.didReachWorkspaceLimit)
        XCTAssertEqual(report.labelsWithoutRemoteIslandCleanup, [canal])
        XCTAssertEqual(report.removedVoxelCount, 0)
    }

    func testJawCleanupStopsAtPairCheckBudgetWithoutRemovingCandidates() throws {
        // A dominant lower jaw with two small fragments. The first is 12.5 mm
        // away and stays; the second is 16.5 mm away, so the production
        // limits remove it. Each fragment needs one pair check.
        let geometry = makeGeometry(size: 100)
        let jaw = DentalAnatomyLabel.lowerJawbone.rawValue
        var labels = emptyLabels(geometry)
        fill(label: jaw, x: 5...24, y: 5...24, z: 5...24, labels: &labels, geometry: geometry)
        fill(label: jaw, x: 50...52, y: 5...7, z: 5...7, labels: &labels, geometry: geometry)
        fill(label: jaw, x: 58...60, y: 5...7, z: 5...7, labels: &labels, geometry: geometry)
        let original = labels

        var production = labels
        let cleaned = try DentalSegmentationPostprocessor.cleanJawAndCanalLabels(
            labels: &production, geometry: geometry
        )
        XCTAssertFalse(cleaned.didReachWorkspaceLimit)
        XCTAssertEqual(cleaned.labelsWithoutRemoteIslandCleanup, [])
        XCTAssertEqual(cleaned.removedVoxelsByLabel[jaw], 27)

        // One pair check allowed: the second fragment's check reaches the
        // budget, and the whole jaw is left as predicted.
        let report = try DentalSegmentationPostprocessor.cleanJawAndCanalLabels(
            labels: &labels, geometry: geometry,
            workspaceLimits: .init(maximumStoredComponentIndices: 6_000_000,
                                   maximumSpatialBinReferences: 2_000_000,
                                   maximumClusterPairChecks: 1)
        )
        XCTAssertTrue(report.didReachWorkspaceLimit)
        XCTAssertEqual(report.labelsWithoutRemoteIslandCleanup, [jaw])
        XCTAssertEqual(report.removedVoxelCount, 0)
        XCTAssertEqual(labels, original)
    }

    func testUnusableLimitsSkipRemoteIslandCleanupForEveryPresentJawAndCanal() throws {
        let geometry = makeGeometry(size: 40)
        var labels = emptyLabels(geometry)
        fill(label: DentalAnatomyLabel.upperJawbone.rawValue, x: 2...9, y: 2...9, z: 2...9,
             labels: &labels, geometry: geometry)
        fill(label: DentalAnatomyLabel.rightInferiorAlveolarCanal.rawValue, x: 20...22, y: 5...30, z: 20...22,
             labels: &labels, geometry: geometry)
        fill(label: DentalAnatomyLabel.aggregateLowerTeeth.rawValue, x: 30...35, y: 30...35, z: 30...35,
             labels: &labels, geometry: geometry)
        let report = try DentalSegmentationPostprocessor.cleanJawAndCanalLabels(
            labels: &labels, geometry: geometry,
            workspaceLimits: .init(maximumStoredComponentIndices: 0,
                                   maximumSpatialBinReferences: 1,
                                   maximumClusterPairChecks: 1)
        )
        XCTAssertTrue(report.didReachWorkspaceLimit)
        // Teeth have no remote-island step, so they are never listed.
        XCTAssertEqual(report.labelsWithoutRemoteIslandCleanup, [
            DentalAnatomyLabel.upperJawbone.rawValue, DentalAnatomyLabel.rightInferiorAlveolarCanal.rawValue
        ])
    }

    func testFragmentedCanalHonorsCancellationDuringClusterDiscovery() throws {
        // 64 canal fragments of 8 voxels: large enough to survive the tiny-
        // island step, and all within clustering reach of one another.
        let geometry = makeGeometry(size: 64)
        var labels = emptyLabels(geometry)
        let canal = DentalAnatomyLabel.leftInferiorAlveolarCanal.rawValue
        for z in stride(from: 2, through: 26, by: 8) {
            for y in stride(from: 2, through: 26, by: 8) {
                for x in stride(from: 2, through: 26, by: 8) {
                    fill(label: canal, x: x...(x + 1), y: y...(y + 1), z: z...(z + 1),
                         labels: &labels, geometry: geometry)
                }
            }
        }
        let original = labels

        // An uncancelled run counts every poll; nothing is removed.
        var uncancelled = labels
        let counter = PostprocessorCancellationCountdown(remainingFalsePolls: .max)
        let report = try DentalSegmentationPostprocessor.cleanJawAndCanalLabels(
            labels: &uncancelled, geometry: geometry, isCancelled: counter.isCancelled
        )
        XCTAssertEqual(uncancelled, original)
        XCTAssertEqual(report.removedVoxelCount, 0)
        let totalPolls = counter.pollCount

        // Cluster discovery and the cluster metrics are the last work, so
        // cancelling at each of the final polls lands in or right after it.
        for remaining in max(totalPolls - 12, 0)..<totalPolls {
            var cancelled = labels
            let cancellation = PostprocessorCancellationCountdown(remainingFalsePolls: remaining)
            XCTAssertThrowsError(try DentalSegmentationPostprocessor.cleanJawAndCanalLabels(
                labels: &cancelled, geometry: geometry, isCancelled: cancellation.isCancelled
            ), "cancelled after \(remaining) polls") { error in
                XCTAssertTrue(error is CancellationError, "\(error)")
            }
            XCTAssertEqual(cancelled, original)
        }
    }

    func testCanalCleanupKeepsLocallyBridgeableTrackAndRemovesRemoteBlobs() throws {
        let geometry = makeGeometry(size: 120)
        var labels = emptyLabels(geometry)
        let canal = DentalAnatomyLabel.leftInferiorAlveolarCanal.rawValue

        // Two pieces of one longitudinal canal, separated by a small model gap.
        fill(label: canal, x: 18...20, y: 15...45, z: 20...22,
             labels: &labels, geometry: geometry)
        fill(label: canal, x: 20...22, y: 50...82, z: 21...23,
             labels: &labels, geometry: geometry)

        // A dense but short false-positive cluster well outside that track.
        fill(label: canal, x: 85...92, y: 20...31, z: 84...91,
             labels: &labels, geometry: geometry)

        let report = try DentalSegmentationPostprocessor.cleanJawAndCanalLabels(
            labels: &labels,
            geometry: geometry
        )

        XCTAssertEqual(labels[geometry.linearIndex(superior: 21, anterior: 20, right: 19)], canal)
        XCTAssertEqual(labels[geometry.linearIndex(superior: 22, anterior: 70, right: 21)], canal)
        XCTAssertEqual(
            labels[geometry.linearIndex(superior: 87, anterior: 25, right: 87)],
            DentalAnatomyLabel.background.rawValue
        )
        XCTAssertEqual(report.removedVoxelsByLabel[canal], 768)
    }

    func testCanalCleanupDoesNotChooseBetweenComparableIndependentTracks() throws {
        let geometry = makeGeometry(size: 100)
        var labels = emptyLabels(geometry)
        let canal = DentalAnatomyLabel.leftInferiorAlveolarCanal.rawValue

        fill(label: canal, x: 16...18, y: 15...75, z: 18...20,
             labels: &labels, geometry: geometry)
        fill(label: canal, x: 72...74, y: 18...76, z: 70...72,
             labels: &labels, geometry: geometry)

        let report = try DentalSegmentationPostprocessor.cleanJawAndCanalLabels(
            labels: &labels,
            geometry: geometry
        )

        XCTAssertEqual(labels[geometry.linearIndex(superior: 19, anterior: 40, right: 17)], canal)
        XCTAssertEqual(labels[geometry.linearIndex(superior: 71, anterior: 40, right: 73)], canal)
        XCTAssertNil(report.removedVoxelsByLabel[canal])
    }

    private func makeGeometry(size: Int) -> DentalSegmentationGeometry {
        DentalSegmentationGeometry(
            superiorCount: size,
            anteriorCount: size,
            rightCount: size,
            superiorOrigin: 0,
            anteriorOrigin: 0,
            rightOrigin: 0,
            superiorSpacing: 0.5,
            anteriorSpacing: 0.5,
            rightSpacing: 0.5,
            volumeXDirection: Vector3(x: 1, y: 0, z: 0),
            volumeYDirection: Vector3(x: 0, y: 1, z: 0),
            volumeZDirection: Vector3(x: 0, y: 0, z: 1)
        )
    }

    private func emptyLabels(_ geometry: DentalSegmentationGeometry) -> [UInt8] {
        [UInt8](repeating: DentalAnatomyLabel.background.rawValue, count: geometry.voxelCount)
    }

    private func fill(
        label: UInt8,
        x: ClosedRange<Int>,
        y: ClosedRange<Int>,
        z: ClosedRange<Int>,
        labels: inout [UInt8],
        geometry: DentalSegmentationGeometry
    ) {
        for superior in z {
            for anterior in y {
                for right in x {
                    labels[geometry.linearIndex(
                        superior: superior,
                        anterior: anterior,
                        right: right
                    )] = label
                }
            }
        }
    }
}

private final class PostprocessorCancellationCountdown: @unchecked Sendable {
    private let lock = NSLock()
    private var remainingFalsePolls: Int
    private var polls = 0

    init(remainingFalsePolls: Int) {
        self.remainingFalsePolls = remainingFalsePolls
    }

    var pollCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return polls
    }

    func isCancelled() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        polls += 1
        guard remainingFalsePolls > 0 else { return true }
        remainingFalsePolls -= 1
        return false
    }
}
