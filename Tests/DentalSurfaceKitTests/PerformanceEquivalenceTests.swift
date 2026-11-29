// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Dispatch
import Foundation
import XCTest
import simd
@testable import DentalSurfaceKit

/// Performance changes that must leave every result bit for bit as it was:
/// each test compares the current code with the earlier algorithm, kept here
/// as a reference, on synthetic inputs.
final class PerformanceEquivalenceTests: XCTestCase {
    // MARK: - Fold repair

    func testIncrementalFoldSearchRepairsExactlyAsFullSearches() throws {
        let original = try Self.sphereSurface(radius: 9)
        var folded = original
        Self.fold(&folded, around: Self.foldVertices(in: original, stride: 97), by: 2.5)
        Self.fold(&folded, around: Self.foldVertices(in: original, stride: 389), by: 6)
        // An earlier pass already folded some of the same fans: restoring
        // toward it cannot undo those, so the restores run out and folds
        // remain.
        var earlier = IndexedSurfaceMesh(positions: original.positions.map { $0 * 1.01 }, indices: original.indices)
        Self.fold(&earlier, around: Self.foldVertices(in: original, stride: 389), by: 3)

        var outcomes: [(flipped: Int, repairedVertices: Int, remaining: Int)] = []
        for (fallback, passes, ringFromPass, restoresRing) in [
            (nil, 10, 1, true), (earlier, 10, 1, true), (nil, 2, 0, false), (earlier, 3, 2, true), (nil, 1, 5, true)
        ] as [(IndexedSurfaceMesh?, Int, Int, Bool)] {
            var current = folded
            var reference = folded
            let result = DentalSmoothSurfaceBuilder.repairFolds(
                &current, original: original, fallback: fallback, passes: passes,
                ringFromPass: ringFromPass, restoresRing: restoresRing
            )
            let expected = Self.referenceRepairFolds(
                &reference, original: original, fallback: fallback, passes: passes,
                ringFromPass: ringFromPass, restoresRing: restoresRing
            )
            let setting = "passes \(passes), ring from \(ringFromPass), fallback \(fallback != nil)"
            XCTAssertEqual(result.flipped, expected.flipped, setting)
            XCTAssertEqual(result.repairedVertices, expected.repairedVertices, setting)
            XCTAssertEqual(result.remaining, expected.remaining, setting)
            XCTAssertEqual(current.positions, reference.positions, setting)
            outcomes.append(result)
        }
        // The inputs reach every path: folds found, repaired, and left over.
        XCTAssertTrue(outcomes.allSatisfy { $0.flipped > 0 })
        XCTAssertTrue(outcomes.contains { $0.remaining == 0 })
        XCTAssertTrue(outcomes.contains { $0.remaining > 0 })
    }

    // MARK: - Shared stencils

    func testSharedStencilsGiveTheSameSmoothingRimsAndTurnLimit() throws {
        let extracted = try Self.sphereSurface(radius: 6)
        var stencil: SmoothingStencil?
        let parameters = SurfaceSmoother.Parameters(passBand: 0.01, iterations: 40, maximumDisplacement: 0.4)
        let shared = try SurfaceSmoother.windowedSinc(extracted, parameters: parameters, stencil: &stencil)
        let own = try SurfaceSmoother.windowedSinc(extracted, parameters: parameters)
        XCTAssertEqual(shared, own)
        let fresh = try SmoothingStencil(extracted, isCancelled: { false })
        let built = try XCTUnwrap(stencil, "the filter leaves the stencil it built")
        XCTAssertEqual(built.offsets, fresh.offsets)
        XCTAssertEqual(built.neighbours, fresh.neighbours)
        // A given stencil is used as is.
        var given: SmoothingStencil? = fresh
        XCTAssertEqual(try SurfaceSmoother.windowedSinc(extracted, parameters: parameters, stencil: &given), own)
        // A disabled filter builds none.
        var unused: SmoothingStencil?
        XCTAssertEqual(try SurfaceSmoother.windowedSinc(extracted, parameters: .init(iterations: 0), stencil: &unused),
                       extracted)
        XCTAssertNil(unused)

        var rimsShared = own
        var rimsOwn = own
        let movedShared = try DentalSmoothSurfaceBuilder.smoothRims(
            &rimsShared, passes: 5, stencil: built, isCancelled: { false }
        )
        let movedOwn = try DentalSmoothSurfaceBuilder.smoothRims(&rimsOwn, passes: 5, isCancelled: { false })
        XCTAssertEqual(movedShared, movedOwn)
        XCTAssertEqual(rimsShared, rimsOwn)

        let normals = try own.vertexNormals(isCancelled: { false })
        let start = (0..<own.vertexCount).map { Float(($0 * 37) % 23) / 23 * 0.3 - 0.15 }
        var easedShared = start
        var easedOwn = start
        let turnedShared = try SurfaceEdgeRefiner.easeTurning(
            positions: own.positions, normals: normals, mesh: own, stencil: built, displacements: &easedShared,
            minimumCosine: Float(cos(10.0 * .pi / 180)), passes: 2, isCancelled: { false }
        )
        let turnedOwn = try SurfaceEdgeRefiner.easeTurning(
            positions: own.positions, normals: normals, mesh: own, displacements: &easedOwn,
            minimumCosine: Float(cos(10.0 * .pi / 180)), passes: 2, isCancelled: { false }
        )
        XCTAssertGreaterThan(turnedOwn, 0)
        XCTAssertEqual(turnedShared, turnedOwn)
        XCTAssertEqual(easedShared, easedOwn)
    }

    // MARK: - Soft-margin saturation shortcut

    func testSaturationShortcutKeepsEveryMarginOfTheFullWeightSum() throws {
        // Margins from well below to far above saturation, consistent across
        // overlapping tiles because the leading class follows the voxel.
        let mixed: DentalLogitsBlenderTests.LogitSource = { start, t0, t1, t2, channel in
            let superior = start[0] + t1, anterior = start[1] + 4 - t0, right = start[2] + 3 - t2
            let leading = (superior / 3 + anterior / 4 + right / 2) % 6
            let lead = Float((superior + 2 * right + anterior) % 6) * 9
            return DentalLogitsBlenderTests.randomLogits(start, t0, t1, t2, channel) * 0.75
                + (channel == leading ? lead : 0)
        }
        let saturated: DentalLogitsBlenderTests.LogitSource = { _, _, _, _, channel in [0, 60, -20][channel] }
        var saturatedVoxels = 0
        var marginVoxels = 0
        for (lengths, classes, logits) in [
            ([15, 13, 11], 6, mixed), ([9, 17, 7], 6, mixed), ([14, 12, 10], 3, saturated)
        ] as [([Int], Int, DentalLogitsBlenderTests.LogitSource)] {
            let plan = try XCTUnwrap(DentalLogitsBlender.Plan(lengths: lengths, patch: [6, 5, 4]))
            let blended = try DentalLogitsBlenderTests.blend(plan: plan, classes: classes, logits: logits)
            let expected = Self.referenceMargins(plan: plan, classes: classes, logits: logits)
            XCTAssertEqual(blended.labels, expected.labels, "\(lengths)")
            for index in blended.labels.indices {
                let sample = blended.margins.sample(at: index)
                XCTAssertEqual(sample, expected.margins.sample(at: index), "\(lengths), index \(index)")
                if case .saturated = sample { saturatedVoxels += 1 } else { marginVoxels += 1 }
            }
        }
        XCTAssertGreaterThan(saturatedVoxels, 1_000)
        XCTAssertGreaterThan(marginVoxels, 500)
    }

    // MARK: - Cancellation on worker threads

    func testCallerCancellationOutsideATaskIsTheGivenCheck() throws {
        XCTAssertFalse(try withCallerCancellation({ false }) { $0() })
        XCTAssertTrue(try withCallerCancellation({ true }) { $0() })
    }

    func testCallerCancellationReachesDispatchWorkers() async throws {
        let iterations = 16
        let seen = try await Task.detached { () -> Int in
            withUnsafeCurrentTask { $0?.cancel() }
            return try withCallerCancellation({ false }) { isCancelled in
                let counter = WorkerCounter()
                DispatchQueue.concurrentPerform(iterations: iterations) { _ in
                    if isCancelled() { counter.increment() }
                }
                return counter.value
            }
        }.value
        XCTAssertEqual(seen, iterations, "every worker sees the calling task's cancellation")
        let running = try await Task.detached { () -> Int in
            try withCallerCancellation({ false }) { isCancelled in
                let counter = WorkerCounter()
                DispatchQueue.concurrentPerform(iterations: iterations) { _ in
                    if isCancelled() { counter.increment() }
                }
                return counter.value
            }
        }.value
        XCTAssertEqual(running, 0)
    }
}

// MARK: - References and fixtures

private extension PerformanceEquivalenceTests {
    /// `DentalSmoothSurfaceBuilder.repairFolds` as it was, every fold search
    /// testing every triangle.
    static func referenceRepairFolds(
        _ smoothed: inout IndexedSurfaceMesh,
        original: IndexedSurfaceMesh,
        fallback: IndexedSurfaceMesh?,
        passes: Int,
        ringFromPass: Int,
        restoresRing: Bool
    ) -> (flipped: Int, repairedVertices: Int, remaining: Int) {
        guard smoothed.indices == original.indices, smoothed.vertexCount == original.vertexCount else {
            return (0, 0, 0)
        }
        let anchor = fallback.flatMap { $0.vertexCount == original.vertexCount ? $0.positions : nil }
            ?? original.positions
        func flippedTriangles() -> [Int] {
            var flipped: [Int] = []
            for triangle in 0..<original.triangleCount {
                let (a, b, c) = original.triangle(triangle)
                let o = IndexedSurfaceMesh.cross(original.positions[b] - original.positions[a],
                                                 original.positions[c] - original.positions[a])
                let n = IndexedSurfaceMesh.cross(smoothed.positions[b] - smoothed.positions[a],
                                                 smoothed.positions[c] - smoothed.positions[a])
                if (o * o).sum() > 0, (o * n).sum() <= 0 { flipped.append(triangle) }
            }
            return flipped
        }
        var flipped = flippedTriangles()
        let initial = flipped.count
        guard initial > 0 else { return (0, 0, 0) }
        var around = [[Int]](repeating: [], count: original.vertexCount)
        for triangle in 0..<original.triangleCount {
            let (a, b, c) = original.triangle(triangle)
            for vertex in [a, b, c] { around[vertex].append(triangle) }
        }
        var touched = [Bool](repeating: false, count: smoothed.vertexCount)
        var repaired = 0
        func scale(_ triangles: [Int], by keep: Float, withRing: Bool) {
            var targets: [Int] = []
            for triangle in triangles {
                let (a, b, c) = original.triangle(triangle)
                targets += [a, b, c]
            }
            if withRing {
                var neighbours: [Int] = []
                for vertex in targets {
                    for triangle in around[vertex] {
                        let (a, b, c) = original.triangle(triangle)
                        neighbours += [a, b, c]
                    }
                }
                targets += neighbours
            }
            var moved = [Bool](repeating: false, count: smoothed.vertexCount)
            for vertex in targets where !moved[vertex] {
                moved[vertex] = true
                let start = anchor[vertex]
                smoothed.positions[vertex] = start + (smoothed.positions[vertex] - start) * keep
                if !touched[vertex] {
                    touched[vertex] = true
                    repaired += 1
                }
            }
        }
        var pass = 0
        while !flipped.isEmpty, pass < passes {
            scale(flipped, by: 0.5, withRing: pass >= ringFromPass)
            flipped = flippedTriangles()
            pass += 1
        }
        var restores = 0
        while !flipped.isEmpty, restores < 3 {
            scale(flipped, by: 0, withRing: restoresRing)
            flipped = flippedTriangles()
            restores += 1
        }
        return (initial, repaired, flipped.count)
    }

    /// Every `stride`-th vertex, and the next vertex after each, so some
    /// folds touch.
    static func foldVertices(in mesh: IndexedSurfaceMesh, stride: Int) -> [Int] {
        Swift.stride(from: stride / 2, to: mesh.vertexCount - 1, by: stride).flatMap { [$0, $0 + 1] }
    }

    /// Slides each vertex past the far side of its fan, as a crossing
    /// smoothing step at a thin rim would.
    static func fold(_ mesh: inout IndexedSurfaceMesh, around vertices: [Int], by factor: Float) {
        var ring = [[Int]](repeating: [], count: mesh.vertexCount)
        for triangle in 0..<mesh.triangleCount {
            let (a, b, c) = mesh.triangle(triangle)
            ring[a] += [b, c]
            ring[b] += [c, a]
            ring[c] += [a, b]
        }
        for vertex in vertices where !ring[vertex].isEmpty {
            let centre = ring[vertex].map { mesh.positions[$0] }.reduce(SIMD3<Float>.zero, +) / Float(ring[vertex].count)
            mesh.positions[vertex] = centre - (mesh.positions[ring[vertex][0]] - centre) * factor
        }
    }

    static func sphereSurface(radius: Double) throws -> IndexedSurfaceMesh {
        let pitch = 0.5
        let count = Int((2 * radius / pitch).rounded(.up)) + 5
        let centre = Double(count - 1) / 2
        var values = [UInt8](repeating: 0, count: count * count * count)
        for z in 0..<count {
            for y in 0..<count {
                for x in 0..<count {
                    let d = (SIMD3(Double(x), Double(y), Double(z)) - centre) * pitch
                    let value = 127.5 - ((d * d).sum().squareRoot() - radius) / pitch * 127.5
                    values[(z * count + y) * count + x] = UInt8(max(0, min(255, value.rounded())))
                }
            }
        }
        return try OccupancySurfaceExtractor.extract(OccupancyGrid(
            columns: count, rows: count, slices: count, values: values,
            transform: .scaled(spacing: SIMD3(repeating: pitch), origin: SIMD3(repeating: -centre * pitch))
        ))
    }

    /// The blend's labels and margins with every voxel's weight summed in
    /// `DentalLogitsBlender.finalize`'s order, and no shortcut.
    static func referenceMargins(
        plan: DentalLogitsBlender.Plan, classes: Int, logits: DentalLogitsBlenderTests.LogitSource
    ) -> (labels: [UInt8], margins: DentalSoftMargins) {
        let tensor = plan.tensor
        let gaussian = DentalLogitsBlender.nnUNetGaussian(tensor: tensor)
        let lengths = plan.lengths
        let count = lengths.reduce(1, *)
        var accumulator = [Float16](repeating: 0, count: count * classes)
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
                        for channel in 0..<classes {
                            let value = Float(Float16(logits(tile.start, t0, t1, t2, channel)))
                            let slot = voxel * classes + channel
                            accumulator[slot] = Float16(Float(accumulator[slot]) + weight * value)
                        }
                    }
                }
            }
        }
        let cover = (0..<3).map { axis in
            (0..<lengths[axis]).map { coordinate in
                plan.starts[axis].compactMap { start -> Int? in
                    let local = coordinate - start
                    return local >= 0 && local < plan.patch[axis] ? local : nil
                }
            }
        }
        var labels = [UInt8](repeating: 0, count: count)
        var margins = DentalSoftMarginsBuilder(voxelCount: count)
        for superior in 0..<lengths[0] {
            for anterior in 0..<lengths[1] {
                var rowBases: [Int] = []
                for localAnterior in cover[1][anterior] {
                    for localSuperior in cover[0][superior] {
                        rowBases.append(((tensor[0] - 1 - localAnterior) * tensor[1] + localSuperior) * tensor[2]
                            + tensor[2] - 1)
                    }
                }
                for right in 0..<lengths[2] {
                    let voxel = (superior * lengths[1] + anterior) * lengths[2] + right
                    let values = (0..<classes).map { Float(accumulator[voxel * classes + $0]) }
                    let (best, second) = DentalLogitsBlenderTests.topTwo(values)
                    labels[voxel] = UInt8(best)
                    let difference = values[best] - values[second]
                    var weight: Float = 0
                    for localRight in cover[2][right] {
                        for rowBase in rowBases { weight += Float(gaussian[rowBase - localRight]) }
                    }
                    if weight > 0, difference < DentalSoftMargins.saturationLogit * weight {
                        margins.record(index: voxel, winner: best, runnerUp: second, logitMargin: difference / weight)
                    }
                }
            }
        }
        return (labels, margins.build())
    }

    /// Three one-dimensional passes (columns, rows, slices) with replicated
    /// edges, each sample summed over the kernel in offset order.
    static func referenceGaussian(_ values: [Float], columns: Int, rows: Int, slices: Int, sigma: Double) -> [Float] {
        let radius = max(1, Int(ceil(sigma * 3)))
        var kernel = [Float](repeating: 0, count: radius * 2 + 1)
        var total: Float = 0
        for offset in -radius...radius {
            let weight = Float(exp(-Double(offset * offset) / (2 * sigma * sigma)))
            kernel[offset + radius] = weight
            total += weight
        }
        for index in kernel.indices { kernel[index] /= total }
        let plane = columns * rows
        var first = [Float](repeating: 0, count: values.count)
        for z in 0..<slices {
            for y in 0..<rows {
                for x in 0..<columns {
                    var sum: Float = 0
                    for offset in -radius...radius {
                        sum += values[z * plane + y * columns + min(max(x + offset, 0), columns - 1)] * kernel[offset + radius]
                    }
                    first[z * plane + y * columns + x] = sum
                }
            }
        }
        var second = [Float](repeating: 0, count: values.count)
        for z in 0..<slices {
            for y in 0..<rows {
                for x in 0..<columns {
                    var sum: Float = 0
                    for offset in -radius...radius {
                        sum += first[z * plane + min(max(y + offset, 0), rows - 1) * columns + x] * kernel[offset + radius]
                    }
                    second[z * plane + y * columns + x] = sum
                }
            }
        }
        var third = [Float](repeating: 0, count: values.count)
        for z in 0..<slices {
            for index in 0..<plane {
                var sum: Float = 0
                for offset in -radius...radius {
                    sum += second[min(max(z + offset, 0), slices - 1) * plane + index] * kernel[offset + radius]
                }
                third[z * plane + index] = sum
            }
        }
        return third
    }

}

private final class WorkerCounter: @unchecked Sendable {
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
