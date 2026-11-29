// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import XCTest
@testable import DentalSurfaceKit

final class DentalSoftMarginsTests: XCTestCase {
    func testMarginEncodingIsCappedQuantizedLogitDifference() {
        XCTAssertEqual(DentalSoftMargins.encode(logitMargin: 0), 0)
        XCTAssertEqual(DentalSoftMargins.encode(logitMargin: -1), 0)
        XCTAssertEqual(DentalSoftMargins.encode(logitMargin: .nan), 0)
        XCTAssertEqual(DentalSoftMargins.encode(logitMargin: 8), 255)
        XCTAssertEqual(DentalSoftMargins.encode(logitMargin: 100), 255)
        XCTAssertEqual(DentalSoftMargins.encode(logitMargin: 4), 128, "4 * 255 / 8 = 127.5 rounds up")
        XCTAssertEqual(DentalSoftMargins.decode(255), 8)
        XCTAssertEqual(DentalSoftMargins.decode(0), 0)
        for step in 0...800 {
            let margin = Float(step) / 100
            let decoded = DentalSoftMargins.decode(DentalSoftMargins.encode(logitMargin: margin))
            XCTAssertEqual(decoded, margin, accuracy: 8 / 255 / 2 + 1e-6)
        }
    }

    func testSourceClassesMatchTheCheckpointLabelMap() {
        XCTAssertEqual(DentalSoftMargins.sourceClass(forRetainedLabel: 0), 0)
        for source in 0..<DentalModelInfo.classCount {
            let retained = DentalSegmentatorEngine.retainedLabel(forSourceLabel: source)
            XCTAssertEqual(DentalSoftMargins.sourceClass(forRetainedLabel: retained), UInt8(source))
        }
        XCTAssertEqual(DentalSoftMargins.sourceClass(forRetainedLabel: DentalAnatomyLabel.rightInferiorAlveolarCanal.rawValue), 5)
        XCTAssertNil(DentalSoftMargins.sourceClass(forRetainedLabel: DentalAnatomyLabel.leftMaxillarySinus.rawValue))
    }

    func testSparseRecordsSortDeduplicateAndKeepInvalidation() {
        var builder = DentalSoftMarginsBuilder(voxelCount: 100)
        builder.record(index: 70, winner: 2, runnerUp: 0, logitMargin: 1.5)
        builder.record(index: 3, winner: 0, runnerUp: 2, logitMargin: 0.25)
        builder.invalidate(index: 70)
        builder.invalidate(index: 40)
        builder.record(index: 500, winner: 1, runnerUp: 0, logitMargin: 1)
        let margins = builder.build()
        XCTAssertEqual(margins.storage, .sparse)
        XCTAssertEqual(margins.recordCount, 3)
        XCTAssertEqual(margins.byteCount, 3 * 8)
        XCTAssertEqual(margins.sample(at: 3), .margin(winner: 0, runnerUp: 2, code: DentalSoftMargins.encode(logitMargin: 0.25)))
        XCTAssertEqual(margins.sample(at: 70), .invalid, "Cleanup invalidation wins over the inference margin")
        XCTAssertEqual(margins.sample(at: 40), .invalid)
        XCTAssertEqual(margins.sample(at: 4), .saturated)
        XCTAssertEqual(margins.sample(at: 99), .saturated)
        XCTAssertEqual(margins.sample(at: 100), .invalid, "Out-of-range lookups are never treated as certain")
        XCTAssertEqual(margins.sample(at: -1), .invalid)
    }

    func testDenseFallbackKeepsTheSameSamplesAndBoundsMemory() {
        let count = 64
        var sparse = DentalSoftMarginsBuilder(voxelCount: count)
        var dense = DentalSoftMarginsBuilder(voxelCount: count)
        // count / 8 records stay sparse; one more switches to dense.
        for index in 0..<(count / 8) { sparse.record(index: index * 3, winner: 1, runnerUp: 0, logitMargin: Float(index) / 4) }
        for index in 0..<(count / 2) { dense.record(index: index * 2, winner: 2, runnerUp: 1, logitMargin: Float(index) / 8) }
        dense.invalidate(index: 4)
        dense.record(index: 4, winner: 2, runnerUp: 1, logitMargin: 1)
        let sparseMargins = sparse.build()
        let denseMargins = dense.build()
        XCTAssertEqual(sparseMargins.storage, .sparse)
        XCTAssertEqual(denseMargins.storage, .dense)
        XCTAssertEqual(denseMargins.byteCount, count * 2, "Dense storage is two bytes per voxel")
        XCTAssertLessThanOrEqual(sparseMargins.byteCount, count, "Sparse storage stays below one byte per voxel")
        XCTAssertEqual(denseMargins.sample(at: 4), .invalid, "Invalidation is final in dense storage too")
        XCTAssertEqual(denseMargins.sample(at: 6), .margin(winner: 2, runnerUp: 1, code: DentalSoftMargins.encode(logitMargin: 3.0 / 8)))
        XCTAssertEqual(denseMargins.sample(at: 7), .saturated)
        XCTAssertEqual(sparseMargins.sample(at: 6), .margin(winner: 1, runnerUp: 0, code: DentalSoftMargins.encode(logitMargin: 0.5)))
        XCTAssertEqual(denseMargins.recordCount, count / 2)
    }

    func testBuildKeepsOnlyExactlySizedSparseStorageAfterDeduplication() {
        // Repeated and invalidated records grow the sparse array far beyond
        // the deduplicated table; none of that growth may stay allocated.
        let count = 100_000
        var builder = DentalSoftMarginsBuilder(voxelCount: count)
        for _ in 0..<40 {
            for voxel in stride(from: 0, to: count, by: 401) {
                builder.record(index: voxel, winner: 2, runnerUp: 0, logitMargin: 1.5)
            }
        }
        for voxel in stride(from: 0, to: count, by: 802) { builder.invalidate(index: voxel) }
        let margins = builder.build()
        XCTAssertEqual(margins.storage, .sparse)
        XCTAssertEqual(margins.recordCount, 250)
        XCTAssertEqual(margins.byteCount, 250 * 8)
        XCTAssertLessThan(margins.allocatedByteCount, margins.byteCount * 3 / 2 + 64,
                          "Only allocator rounding may exceed the deduplicated records")
        XCTAssertEqual(margins.sample(at: 802), .invalid)
        XCTAssertEqual(margins.sample(at: 401),
                       .margin(winner: 2, runnerUp: 0, code: DentalSoftMargins.encode(logitMargin: 1.5)))
        XCTAssertEqual(margins.sample(at: 402), .saturated)

        // Without duplicates the records fill the array, which still must not
        // keep the capacity it doubled to while appending.
        var unique = DentalSoftMarginsBuilder(voxelCount: count)
        for voxel in stride(from: 0, to: count, by: 12) { unique.record(index: voxel, winner: 1, runnerUp: 0, logitMargin: 1) }
        let uniqueMargins = unique.build()
        XCTAssertEqual(uniqueMargins.recordCount, 8_334)
        XCTAssertLessThan(uniqueMargins.allocatedByteCount, uniqueMargins.byteCount * 3 / 2)
    }

    func testSparseAndDenseStorageSampleEveryVoxelIdentically() {
        let count = 4_096
        var sparse = DentalSoftMarginsBuilder(voxelCount: count)
        var dense = DentalSoftMarginsBuilder(voxelCount: count)
        // The same final records. Dense storage first records other values
        // until the sparse limit (count / 8 entries, repeats included) is
        // crossed; its latest record per voxel then wins.
        var expected: [(index: Int, winner: Int, runnerUp: Int, margin: Float)] = []
        for voxel in stride(from: 3, to: count, by: 11) {
            expected.append((voxel, voxel % 6, (voxel + 1) % 6, Float(voxel % 97) / 12))
        }
        for record in expected {
            sparse.record(index: record.index, winner: record.winner, runnerUp: record.runnerUp, logitMargin: record.margin)
        }
        for _ in 0..<3 {
            for record in expected {
                dense.record(index: record.index, winner: record.winner, runnerUp: (record.runnerUp + 1) % 6, logitMargin: 7)
            }
        }
        for record in expected {
            dense.record(index: record.index, winner: record.winner, runnerUp: record.runnerUp, logitMargin: record.margin)
        }
        for voxel in [3, 4, 14, 4_095] {
            sparse.invalidate(index: voxel)
            dense.invalidate(index: voxel)
        }
        // A margin recorded after an invalidation never revives the voxel.
        sparse.record(index: 14, winner: 1, runnerUp: 0, logitMargin: 1)
        dense.record(index: 14, winner: 1, runnerUp: 0, logitMargin: 1)
        let sparseMargins = sparse.build()
        let denseMargins = dense.build()
        XCTAssertEqual(sparseMargins.storage, .sparse)
        XCTAssertEqual(denseMargins.storage, .dense)
        for index in -1...count {
            XCTAssertEqual(sparseMargins.sample(at: index), denseMargins.sample(at: index), "index \(index)")
        }
        XCTAssertEqual(sparseMargins.recordCount, denseMargins.recordCount)
        XCTAssertEqual(sparseMargins.sample(at: 14), .invalid)
    }

    func testCrossingFractionInterpolatesTheTwoCompetingLogits() {
        var builder = DentalSoftMarginsBuilder(voxelCount: 10)
        // Mandible (source 2) voxel 1 leads background by 3; its background
        // neighbour 2 leads mandible by 1: the boundary sits 3/4 of the way.
        builder.record(index: 1, winner: 2, runnerUp: 0, logitMargin: 3)
        builder.record(index: 2, winner: 0, runnerUp: 2, logitMargin: 1)
        // Voxel 5's runner-up is a third class; voxel 6 was cleaned.
        builder.record(index: 5, winner: 2, runnerUp: 1, logitMargin: 0.5)
        builder.invalidate(index: 6)
        let margins = builder.build()
        let tolerance = Double(8.0 / 255)
        XCTAssertEqual(try XCTUnwrap(margins.crossingFraction(at: 1, sourceClass: 2, neighbor: 2, neighborSourceClass: 0)),
                       0.75, accuracy: tolerance)
        XCTAssertEqual(try XCTUnwrap(margins.crossingFraction(at: 2, sourceClass: 0, neighbor: 1, neighborSourceClass: 2)),
                       0.25, accuracy: tolerance)
        // A saturated side counts as the 8-logit cap.
        XCTAssertEqual(try XCTUnwrap(margins.crossingFraction(at: 0, sourceClass: 2, neighbor: 2, neighborSourceClass: 0)),
                       8.0 / 9, accuracy: tolerance)
        XCTAssertEqual(margins.crossingFraction(at: 8, sourceClass: 2, neighbor: 9, neighborSourceClass: 0), 0.5,
                       "Two certain sides keep the hard face")
        XCTAssertNil(margins.crossingFraction(at: 5, sourceClass: 2, neighbor: 4, neighborSourceClass: 0))
        XCTAssertNil(margins.crossingFraction(at: 6, sourceClass: 0, neighbor: 7, neighborSourceClass: 2))
        XCTAssertNil(margins.crossingFraction(at: 1, sourceClass: 1, neighbor: 2, neighborSourceClass: 0),
                     "A label changed after inference no longer matches the recorded winner")
        XCTAssertNil(margins.crossingFraction(at: 1, sourceClass: 2, neighbor: 2, neighborSourceClass: 2))
    }

    func testSegmentationUsesBaseLabelsForSoftCrossingsAndValidatesSize() throws {
        let geometry = DentalSegmentationGeometry(
            superiorCount: 1, anteriorCount: 1, rightCount: 4,
            superiorOrigin: 0, anteriorOrigin: 0, rightOrigin: 0,
            superiorSpacing: 0.3, anteriorSpacing: 0.4, rightSpacing: 0.4,
            volumeXDirection: Vector3(x: 1, y: 0, z: 0),
            volumeYDirection: Vector3(x: 0, y: 1, z: 0),
            volumeZDirection: Vector3(x: 0, y: 0, z: 1)
        )
        let lower = DentalAnatomyLabel.lowerJawbone.rawValue
        let left = DentalAnatomyLabel.leftInferiorAlveolarCanal.rawValue
        let right = DentalAnatomyLabel.rightInferiorAlveolarCanal.rawValue
        var builder = DentalSoftMarginsBuilder(voxelCount: 4)
        builder.record(index: 0, winner: 2, runnerUp: 5, logitMargin: 2)
        builder.record(index: 1, winner: 5, runnerUp: 2, logitMargin: 2)
        let segmentation = try DentalSegmentation(geometry: geometry, labels: [lower, left, right, 0],
                                                  softMargins: builder.build())
        XCTAssertEqual(try XCTUnwrap(segmentation.softCrossingFraction(at: 0, neighbor: 1)), 0.5, accuracy: 0.01)
        XCTAssertNil(segmentation.softCrossingFraction(at: 1, neighbor: 2), "Both canal sides are one checkpoint class")
        XCTAssertNil(segmentation.softCrossingFraction(at: 3, neighbor: 4))
        XCTAssertNil(try DentalSegmentation(geometry: geometry, labels: [0, 0, 0, 0]).softCrossingFraction(at: 0, neighbor: 1))
        var mismatched = DentalSoftMarginsBuilder(voxelCount: 3)
        XCTAssertThrowsError(try DentalSegmentation(
            geometry: geometry, labels: [0, 0, 0, 0], softMargins: mismatched.build()
        ))
    }

    func testEngineInvalidatesOnlyVoxelsCleanupCleared() {
        let before: [UInt8] = [0, 1, 2, 0, 78, 3, 0, 1]
        let after: [UInt8] = [0, 0, 2, 0, 0, 3, 0, 1]
        let bits = DentalSegmentatorEngine.foregroundBits(before)
        var builder = DentalSoftMarginsBuilder(voxelCount: before.count)
        DentalSegmentatorEngine.invalidateClearedVoxels(labels: after, foregroundBefore: bits, margins: &builder)
        let margins = builder.build()
        XCTAssertEqual((0..<before.count).filter { margins.sample(at: $0) == .invalid }, [1, 4])
    }
}
