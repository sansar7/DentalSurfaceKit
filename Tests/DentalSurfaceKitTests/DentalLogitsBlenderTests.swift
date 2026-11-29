// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import XCTest
@testable import DentalSurfaceKit

/// Synthetic checks of the nnU-Net-style Gaussian blending used for the
/// logits-v1 DentalSegmentator package. Small patches keep every test fast;
/// the tensor-axis mapping is the production one.
final class DentalLogitsBlenderTests: XCTestCase {
    // MARK: - Gaussian

    func testGaussianMatchesNNUNetComputeGaussianFormula() {
        let tensor = [7, 10, 6]
        let gaussian = DentalLogitsBlender.nnUNetGaussian(tensor: tensor)
        XCTAssertEqual(gaussian.count, 7 * 10 * 6)
        let centre = tensor.map { $0 / 2 }
        let sigma = tensor.map { Double($0) / 8 }
        var expected = [Float16]()
        for t0 in 0..<tensor[0] {
            for t1 in 0..<tensor[1] {
                for t2 in 0..<tensor[2] {
                    var exponent = 0.0
                    for (axis, index) in [t0, t1, t2].enumerated() {
                        let distance = Double(index - centre[axis])
                        exponent += distance * distance / (sigma[axis] * sigma[axis])
                    }
                    expected.append(Float16(10 * exp(-0.5 * exponent)))
                }
            }
        }
        let smallest = expected.filter { $0 > 0 }.min()!
        for index in expected.indices {
            XCTAssertEqual(gaussian[index], expected[index] == 0 ? smallest : expected[index], "index \(index)")
        }
        XCTAssertEqual(gaussian[(centre[0] * tensor[1] + centre[1]) * tensor[2] + centre[2]], 10)
        XCTAssertEqual(gaussian.max(), 10)
        XCTAssertFalse(gaussian.contains(0), "Zeros would divide by zero at uncovered voxels")
    }

    func testProductionGaussianClampsUnderflowToSmallestNonzeroValue() {
        let gaussian = DentalLogitsBlender.nnUNetGaussian(tensor: DentalModelInfo.tensorShape)
        XCTAssertEqual(gaussian.count, DentalModelInfo.tensorShape.reduce(1, *))
        XCTAssertEqual(gaussian.max(), 10)
        // sigma 16/20/14 voxels: the corners underflow Float16 and are raised
        // to its smallest subnormal, as nnU-Net's torch.min(map[~mask]) does.
        XCTAssertEqual(gaussian.min(), Float16.leastNonzeroMagnitude)
        XCTAssertEqual(gaussian[0], Float16.leastNonzeroMagnitude)
        // nnU-Net centres at i // 2 = (64, 80, 56).
        XCTAssertEqual(gaussian[(64 * 160 + 80) * 112 + 56], 10)
    }

    // MARK: - Plan

    func testPlanStreamsTheSmallestRingAndFinalizesEveryCoordinateOnce() throws {
        let plan = try XCTUnwrap(DentalLogitsBlender.Plan(lengths: [13, 11, 9], patch: [6, 5, 4]))
        XCTAssertEqual(plan.starts, [[0, 3, 6, 7], [0, 2, 4, 6], [0, 2, 4, 5]])
        // Rings: 6*11*9 = 594, 5*13*9 = 585, 4*13*11 = 572 voxels.
        XCTAssertEqual(plan.streamAxis, 2)
        XCTAssertEqual(plan.ringExtent, 4)
        XCTAssertEqual(plan.ringVoxelCount, 13 * 11 * 4)
        let tiles = plan.tiles
        XCTAssertEqual(tiles.count, plan.tileCount)
        XCTAssertEqual(Set(tiles.map(\.start)).count, tiles.count)
        let boundaries = tiles.compactMap(\.finalizesBelow)
        XCTAssertEqual(boundaries, [2, 4, 5, 9])
        XCTAssertEqual(tiles.last?.finalizesBelow, 9)
        // A tile never writes below an already finalized boundary.
        var finalized = 0
        for tile in tiles {
            XCTAssertGreaterThanOrEqual(tile.start[plan.streamAxis], finalized)
            if let boundary = tile.finalizesBelow { finalized = boundary }
        }
        XCTAssertEqual(
            DentalLogitsBlender.Plan(lengths: [312, 373, 373], patch: DentalModelInfo.patchShape)?.streamAxis, 2,
            "A 312 x 373 x 373 field streams along patient-right (312 x 373 x 112 ring)"
        )
        XCTAssertEqual(
            DentalLogitsBlender.Plan(lengths: [353, 372, 372], patch: DentalModelInfo.patchShape)?.streamAxis, 2,
            "The 0.2 mm studies stream along patient-right (353 x 372 x 112 ring)"
        )
    }

    func testPlansCanStreamEveryAxis() throws {
        // Rings 702 / 495 / 572 voxels stream anterior; 432 / 800 / 720 stream
        // superior without a tie. Cropped or arbitrary DICOM fields reach both.
        for (lengths, axis) in [([13, 11, 9], 2), ([11, 13, 9], 1), ([20, 9, 8], 0)] {
            let plan = try XCTUnwrap(DentalLogitsBlender.Plan(lengths: lengths, patch: [6, 5, 4]))
            XCTAssertEqual(plan.streamAxis, axis, "\(lengths)")
            XCTAssertEqual(plan.ringExtent, [6, 5, 4][axis])
            var finalized = 0
            for tile in plan.tiles {
                XCTAssertGreaterThanOrEqual(tile.start[axis], finalized, "\(lengths)")
                if let boundary = tile.finalizesBelow { finalized = boundary }
            }
            XCTAssertEqual(finalized, lengths[axis])
        }
    }

    func testFloat16AccumulatorCannotOverflowForRealisticLogits() throws {
        // Observed blended logits span about -21 to 33. Even 64 at every
        // covering tile at the Gaussian peak stays far below Float16's maximum.
        for lengths in [[312, 373, 373], [160, 128, 112], [161, 129, 113], [500, 500, 640], [90, 70, 60]] {
            let plan = try XCTUnwrap(DentalLogitsBlender.Plan(lengths: lengths, patch: DentalModelInfo.patchShape))
            let cover = Self.maximumCoverCount(plan)
            XCTAssertTrue(cover.allSatisfy { (1...3).contains($0) }, "\(lengths): \(cover)")
            let bound = Double(cover.reduce(1, *)) * DentalLogitsBlender.gaussianValueScalingFactor * 64
            XCTAssertLessThan(bound, Double(Float16.greatestFiniteMagnitude) / 2, "\(lengths)")
        }
    }

    /// Most tiles covering any one coordinate, per canonical axis. With the
    /// Gaussian peak this bounds the summed weight of any voxel.
    private static func maximumCoverCount(_ plan: DentalLogitsBlender.Plan) -> [Int] {
        (0..<3).map { axis in
            (0..<plan.lengths[axis]).map { coordinate in
                plan.starts[axis].filter { coordinate >= $0 && coordinate < $0 + plan.patch[axis] }.count
            }.max() ?? 0
        }
    }

    // MARK: - Blending

    func testStreamedRingMatchesWholeFieldFloat16AccumulationExactly() throws {
        try assertStreamedRingMatchesWholeField(lengths: [13, 11, 9], streamAxis: 2)
    }

    func testAnteriorAndSuperiorStreamsMatchWholeFieldFloat16AccumulationExactly() throws {
        try assertStreamedRingMatchesWholeField(lengths: [11, 13, 9], streamAxis: 1)
        try assertStreamedRingMatchesWholeField(lengths: [20, 9, 8], streamAxis: 0)
    }

    private func assertStreamedRingMatchesWholeField(
        lengths: [Int], streamAxis: Int, file: StaticString = #filePath, line: UInt = #line
    ) throws {
        let plan = try XCTUnwrap(DentalLogitsBlender.Plan(lengths: lengths, patch: [6, 5, 4]))
        XCTAssertEqual(plan.streamAxis, streamAxis, file: file, line: line)
        let classes = 6
        let streamed = try Self.blend(plan: plan, classes: classes, logits: Self.randomLogits)
        let reference = Self.wholeFieldFloat16Blend(plan: plan, classes: classes, logits: Self.randomLogits)
        XCTAssertEqual(streamed.labels, reference.labels, "The ring is only a storage layout", file: file, line: line)
        // Margins quantize the same blended difference; the summed Gaussian is
        // added in another order, so allow one code step.
        for index in streamed.labels.indices {
            switch streamed.margins.sample(at: index) {
            case .saturated:
                XCTAssertGreaterThanOrEqual(reference.margins[index], 7.9, "index \(index)", file: file, line: line)
            case let .margin(winner, runnerUp, code):
                XCTAssertEqual(Int(winner), Int(reference.winners[index]), file: file, line: line)
                XCTAssertEqual(Int(runnerUp), Int(reference.runnersUp[index]), file: file, line: line)
                let expected = Int(DentalSoftMargins.encode(logitMargin: reference.margins[index]))
                XCTAssertLessThanOrEqual(abs(Int(code) - expected), 1, "index \(index)", file: file, line: line)
            case .invalid:
                XCTFail("No voxel was invalidated", file: file, line: line)
            }
        }
        // Padded Core ML strides read the same logits on every stream axis.
        let padded = try Self.blend(plan: plan, classes: classes, padding: 3, logits: Self.randomLogits)
        XCTAssertEqual(padded.labels, streamed.labels, file: file, line: line)
    }

    func testEngineTileLoopMatchesTheBlenderAndReleasesItsRing() throws {
        let plan = try XCTUnwrap(DentalLogitsBlender.Plan(lengths: [11, 13, 9], patch: [6, 5, 4]))
        let classes = 4
        let expected = try Self.blend(plan: plan, classes: classes, logits: Self.randomLogits)
        let tensor = plan.tensor
        weak var released: DentalLogitsBlender?
        var labels = [UInt8](repeating: 0, count: plan.lengths.reduce(1, *))
        var margins = DentalSoftMarginsBuilder(voxelCount: labels.count)
        var predicted = 0
        try DentalSegmentatorEngine.blendTiles(
            plan: plan, labels: &labels, margins: &margins, isCancelled: { false },
            makeBlender: { plan in
                let blender = DentalLogitsBlender(plan: plan, classCount: classes)
                released = blender
                return blender
            }
        ) { tile, add in
            predicted += 1
            var buffer = [Float16](repeating: 0, count: classes * tensor.reduce(1, *))
            for channel in 0..<classes {
                for t0 in 0..<tensor[0] {
                    for t1 in 0..<tensor[1] {
                        for t2 in 0..<tensor[2] {
                            buffer[((channel * tensor[0] + t0) * tensor[1] + t1) * tensor[2] + t2] =
                                Float16(Self.randomLogits(tile.start, t0, t1, t2, channel))
                        }
                    }
                }
            }
            buffer.withUnsafeBufferPointer {
                add($0.baseAddress!, [tensor.reduce(1, *), tensor[1] * tensor[2], tensor[2], 1])
            }
        }
        XCTAssertEqual(predicted, plan.tileCount)
        XCTAssertNil(released, "The Gaussian ring must be freed before cleanup and the margin sort")
        XCTAssertEqual(labels, expected.labels)
        let built = margins.build()
        for index in labels.indices {
            XCTAssertEqual(built.sample(at: index), expected.margins.sample(at: index), "index \(index)")
        }

        // Cancellation between tiles stops the loop, and the ring is freed too.
        var cancelledLabels = [UInt8](repeating: 0, count: labels.count)
        var cancelledMargins = DentalSoftMarginsBuilder(voxelCount: labels.count)
        let countdown = BlendCancellation(falsePolls: 3)
        XCTAssertThrowsError(try DentalSegmentatorEngine.blendTiles(
            plan: plan, labels: &cancelledLabels, margins: &cancelledMargins,
            isCancelled: { countdown.isCancelled() },
            makeBlender: { plan in
                let blender = DentalLogitsBlender(plan: plan, classCount: classes)
                released = blender
                return blender
            }
        ) { _, _ in }) { XCTAssertTrue($0 is CancellationError, "\($0)") }
        XCTAssertNil(released)
    }

    func testBlendAgreesWithDoublePrecisionNNUNetReferenceAwayFromTies() throws {
        let plan = try XCTUnwrap(DentalLogitsBlender.Plan(lengths: [15, 9, 10], patch: [6, 5, 4]))
        let classes = 6
        let streamed = try Self.blend(plan: plan, classes: classes, logits: Self.randomLogits)
        let reference = Self.doubleBlend(plan: plan, classes: classes, logits: Self.randomLogits)
        var compared = 0
        // Float16 accumulation (nnU-Net's own) loses precision only where the
        // summed Gaussian is subnormal: the field box's edges and corners,
        // far from every tile centre. Compare everywhere else.
        for index in streamed.labels.indices where reference.margins[index] > 0.05 && reference.weights[index] >= 1e-3 {
            XCTAssertEqual(streamed.labels[index], UInt8(reference.winners[index]), "index \(index)")
            compared += 1
            if case let .margin(_, _, code) = streamed.margins.sample(at: index) {
                XCTAssertEqual(Double(DentalSoftMargins.decode(code)), min(reference.margins[index], 8), accuracy: 0.03)
            }
        }
        XCTAssertGreaterThan(compared, streamed.labels.count * 3 / 4)
    }

    func testOverlapIsWeightedAverageWithoutTileOwnership() throws {
        // One tile row along patient-right: tiles start at 0 and 2 and overlap
        // at 2...3. The old centre ownership gave right 0..<3 to the first tile.
        let plan = try XCTUnwrap(DentalLogitsBlender.Plan(lengths: [6, 5, 6], patch: [6, 5, 4]))
        XCTAssertEqual(plan.starts, [[0], [0], [0, 2]])
        let result = try Self.blend(plan: plan, classes: 2) { start, _, _, _, channel in
            guard channel == 1 else { return 0 }
            return start[2] == 0 ? 1 : -3
        }
        let geometry = (anterior: 5, right: 6)
        for superior in 0..<6 {
            for anterior in 0..<5 {
                let row = (superior * geometry.anterior + anterior) * geometry.right
                XCTAssertEqual(result.labels[row + 0], 1, "Only the first tile covers right 0")
                XCTAssertEqual(result.labels[row + 1], 1)
                // Right 2 is equidistant from both tile centres, so the blend
                // is (1 - 3) / 2 = -1 although the first tile used to own it.
                XCTAssertEqual(result.labels[row + 2], 0)
                guard case let .margin(winner, runnerUp, code) = result.margins.sample(at: row + 2) else {
                    return XCTFail("Expected an unsaturated margin")
                }
                XCTAssertEqual(winner, 0)
                XCTAssertEqual(runnerUp, 1)
                XCTAssertEqual(DentalSoftMargins.decode(code), 1, accuracy: 0.02, "Margin uses the exact summed weight")
                XCTAssertEqual(result.labels[row + 5], 0, "Only the second tile covers right 5")
            }
        }
    }

    func testPaddedStridesBlendLikeContiguousLogits() throws {
        let plan = try XCTUnwrap(DentalLogitsBlender.Plan(lengths: [8, 7, 6], patch: [6, 5, 4]))
        let classes = 3
        let direct = try Self.blend(plan: plan, classes: classes, logits: Self.randomLogits)
        // Same logits read through a padded Float16 layout.
        let padded = try Self.blend(plan: plan, classes: classes, padding: 3, logits: Self.randomLogits)
        XCTAssertEqual(padded.labels, direct.labels)
    }

    func testNonFiniteLogitsFailInsteadOfProducingLabels() throws {
        let plan = try XCTUnwrap(DentalLogitsBlender.Plan(lengths: [6, 5, 4], patch: [6, 5, 4]))
        XCTAssertThrowsError(try Self.blend(plan: plan, classes: 2) { _, t0, t1, t2, channel in
            channel == 1 && t0 == 2 && t1 == 3 && t2 == 1 ? .nan : 0
        }) { error in
            guard case DentalSegmentationError.invalidLabelVolume = error else {
                return XCTFail("Unexpected error \(error)")
            }
        }
    }

    func testConstantLogitsKeepTheirMarginThroughFloat16Accumulation() throws {
        // Large equal-offset logits are the worst case for Float16 rounding of
        // the weighted sums; labels must not flip and the margin stays close.
        let plan = try XCTUnwrap(DentalLogitsBlender.Plan(lengths: [14, 12, 10], patch: [6, 5, 4]))
        let logits: LogitSource = { _, _, _, _, channel in [59.5, 60, -20][channel] }
        let result = try Self.blend(plan: plan, classes: 3, logits: logits)
        let weights = Self.doubleBlend(plan: plan, classes: 3, logits: logits).weights
        var checked = 0
        for index in result.labels.indices where weights[index] >= 1e-3 {
            checked += 1
            XCTAssertEqual(result.labels[index], 1, "index \(index)")
            guard case let .margin(winner, runnerUp, code) = result.margins.sample(at: index) else {
                return XCTFail("Expected an unsaturated margin at \(index)")
            }
            XCTAssertEqual(winner, 1)
            XCTAssertEqual(runnerUp, 0)
            XCTAssertEqual(DentalSoftMargins.decode(code), 0.5, accuracy: 0.1, "index \(index)")
        }
        XCTAssertGreaterThan(checked, result.labels.count / 2)
    }

    // MARK: - Fixtures

    typealias LogitSource = (_ start: [Int], _ t0: Int, _ t1: Int, _ t2: Int, _ channel: Int) -> Float

    /// Deterministic logits in [-4, 4] that differ per tile, voxel and class.
    static func randomLogits(_ start: [Int], _ t0: Int, _ t1: Int, _ t2: Int, _ channel: Int) -> Float {
        var hash = UInt64(start[0] &* 73_856_093 ^ start[1] &* 19_349_663 ^ start[2] &* 83_492_791)
        for value in [t0, t1, t2, channel] {
            hash = (hash ^ UInt64(truncatingIfNeeded: value)) &* 0x9E37_79B9_7F4A_7C15
            hash ^= hash >> 29
        }
        return Float(hash % 8_001) / 1_000 - 4
    }

    struct BlendResult {
        let labels: [UInt8]
        let margins: DentalSoftMargins
    }

    static func blend(
        plan: DentalLogitsBlender.Plan, classes: Int, padding: Int = 0, logits: LogitSource
    ) throws -> BlendResult {
        let tensor = plan.tensor
        let blender = DentalLogitsBlender(plan: plan, classCount: classes)
        var labels = [UInt8](repeating: 0, count: plan.lengths.reduce(1, *))
        var margins = DentalSoftMarginsBuilder(voxelCount: labels.count)
        let rowStride = tensor[2] + padding
        let planeStride = tensor[1] * rowStride
        let channelStride = tensor[0] * planeStride + padding
        for tile in plan.tiles {
            var buffer = [Float16](repeating: .nan, count: classes * channelStride)
            for channel in 0..<classes {
                for t0 in 0..<tensor[0] {
                    for t1 in 0..<tensor[1] {
                        for t2 in 0..<tensor[2] {
                            buffer[channel * channelStride + t0 * planeStride + t1 * rowStride + t2] =
                                Float16(logits(tile.start, t0, t1, t2, channel))
                        }
                    }
                }
            }
            buffer.withUnsafeBufferPointer {
                blender.add(logits: $0.baseAddress!, strides: [channelStride, planeStride, rowStride, 1],
                            tileStart: tile.start)
            }
            if let boundary = tile.finalizesBelow {
                try labels.withUnsafeMutableBufferPointer {
                    try blender.finalize(below: boundary, labels: $0, margins: &margins)
                }
            }
        }
        return BlendResult(labels: labels, margins: margins.build())
    }

    struct ReferenceResult {
        let labels: [UInt8]
        let winners: [Int]
        let runnersUp: [Int]
        let margins: [Float]
    }

    /// The same Float16 arithmetic in the same tile order, over the whole
    /// field instead of a ring.
    static func wholeFieldFloat16Blend(
        plan: DentalLogitsBlender.Plan, classes: Int, logits: LogitSource
    ) -> ReferenceResult {
        let tensor = plan.tensor
        let gaussian = DentalLogitsBlender.nnUNetGaussian(tensor: tensor)
        let lengths = plan.lengths
        let count = lengths.reduce(1, *)
        var accumulator = [Float16](repeating: 0, count: count * classes)
        var weights = [Float](repeating: 0, count: count)
        for tile in plan.tiles {
            for t0 in 0..<tensor[0] {
                let anterior = tile.start[1] + tensor[0] - 1 - t0
                guard anterior < lengths[1] else { continue }
                for t1 in 0..<tensor[1] {
                    let superior = tile.start[0] + t1
                    guard superior < lengths[0] else { continue }
                    for t2 in 0..<tensor[2] {
                        let right = tile.start[2] + tensor[2] - 1 - t2
                        guard right < lengths[2] else { continue }
                        let voxel = (superior * lengths[1] + anterior) * lengths[2] + right
                        let weight = Float(gaussian[(t0 * tensor[1] + t1) * tensor[2] + t2])
                        weights[voxel] += weight
                        for channel in 0..<classes {
                            let value = Float(Float16(logits(tile.start, t0, t1, t2, channel)))
                            let slot = voxel * classes + channel
                            accumulator[slot] = Float16(Float(accumulator[slot]) + weight * value)
                        }
                    }
                }
            }
        }
        var labels = [UInt8](repeating: 0, count: count)
        var winners = [Int](repeating: 0, count: count)
        var runners = [Int](repeating: 0, count: count)
        var margins = [Float](repeating: 0, count: count)
        for voxel in 0..<count {
            let values = (0..<classes).map { Float(accumulator[voxel * classes + $0]) }
            let (best, second) = topTwo(values)
            labels[voxel] = UInt8(best)
            winners[voxel] = best
            runners[voxel] = second
            margins[voxel] = (values[best] - values[second]) / weights[voxel]
        }
        return ReferenceResult(labels: labels, winners: winners, runnersUp: runners, margins: margins)
    }

    /// nnU-Net's blend in Double: sum of Gaussian x logits divided by the
    /// summed Gaussian, then argmax.
    static func doubleBlend(
        plan: DentalLogitsBlender.Plan, classes: Int, logits: LogitSource
    ) -> (winners: [Int], margins: [Double], weights: [Double]) {
        let tensor = plan.tensor
        let gaussian = DentalLogitsBlender.nnUNetGaussian(tensor: tensor)
        let lengths = plan.lengths
        let count = lengths.reduce(1, *)
        var sums = [Double](repeating: 0, count: count * classes)
        var weights = [Double](repeating: 0, count: count)
        for tile in plan.tiles {
            for t0 in 0..<tensor[0] {
                for t1 in 0..<tensor[1] {
                    for t2 in 0..<tensor[2] {
                        let anterior = tile.start[1] + tensor[0] - 1 - t0
                        let superior = tile.start[0] + t1
                        let right = tile.start[2] + tensor[2] - 1 - t2
                        guard anterior < lengths[1], superior < lengths[0], right < lengths[2] else { continue }
                        let voxel = (superior * lengths[1] + anterior) * lengths[2] + right
                        let weight = Double(gaussian[(t0 * tensor[1] + t1) * tensor[2] + t2])
                        weights[voxel] += weight
                        for channel in 0..<classes {
                            sums[voxel * classes + channel] += weight * Double(Float16(logits(tile.start, t0, t1, t2, channel)))
                        }
                    }
                }
            }
        }
        var winners = [Int](repeating: 0, count: count)
        var margins = [Double](repeating: 0, count: count)
        for voxel in 0..<count {
            let values = (0..<classes).map { Float(sums[voxel * classes + $0] / weights[voxel]) }
            let (best, second) = topTwo(values)
            winners[voxel] = best
            margins[voxel] = Double(values[best] - values[second])
        }
        return (winners, margins, weights)
    }

    static func topTwo(_ values: [Float]) -> (Int, Int) {
        var best = 0
        var second = -1
        for channel in 1..<values.count {
            if values[channel] > values[best] {
                second = best
                best = channel
            } else if second < 0 || values[channel] > values[second] {
                second = channel
            }
        }
        return (best, second)
    }
}

private final class BlendCancellation: @unchecked Sendable {
    private let lock = NSLock()
    private var remaining: Int

    init(falsePolls: Int) { remaining = falsePolls }

    func isCancelled() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard remaining > 0 else { return true }
        remaining -= 1
        return false
    }
}
