// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation
import simd
import XCTest
@testable import DentalSurfaceKit

final class SurfaceSimplifierTests: XCTestCase {
    func testFineSphereReachesTargetAsClosedManifoldNearTheSphere() throws {
        // Level 5 at r = 10 mm gives ~0.33 mm edges, the label-grid spacing.
        let sphere = SimplifierFixtures.icosphere(level: 5, radius: 10)
        let before = sphere.topologyReport()
        let parameters = SurfaceSimplifier.Parameters(targetTriangleCount: 4_000)
        let result = try SurfaceSimplifier.simplify(sphere, parameters: parameters)
        let after = result.mesh.topologyReport()

        XCTAssertTrue(result.reachedTarget)
        XCTAssertLessThanOrEqual(result.mesh.triangleCount, 4_000)
        XCTAssertGreaterThan(result.mesh.triangleCount, 3_900)
        XCTAssertTrue(after.isClosedManifold)
        XCTAssertEqual(after.shellCount, 1)
        XCTAssertEqual(SimplifierFixtures.eulerCharacteristic(result.mesh), 2)
        XCTAssertLessThanOrEqual(result.maximumAppliedError, parameters.relaxedMaximumError)
        XCTAssertEqual(after.signedVolume / before.signedVolume, 1, accuracy: 0.01)
        let deviation = result.mesh.positions.map { abs(simd_length($0) - 10) }.max() ?? .infinity
        XCTAssertLessThanOrEqual(Double(deviation), parameters.maximumError + 0.01)
        XCTAssertEqual(result.mesh.positions.count, Set(result.mesh.indices).count, "Output must be compacted")
    }

    func testTorusKeepsItsGenus() throws {
        let torus = SimplifierFixtures.torus(major: 10, minor: 3, around: 60, tube: 20)
        XCTAssertEqual(SimplifierFixtures.eulerCharacteristic(torus), 0)
        let result = try SurfaceSimplifier.simplify(torus, parameters: .init(targetTriangleCount: 600))
        let report = result.mesh.topologyReport()

        XCTAssertGreaterThan(result.collapseCount, 0)
        XCTAssertTrue(report.isClosedManifold)
        XCTAssertEqual(report.shellCount, 1)
        XCTAssertEqual(SimplifierFixtures.eulerCharacteristic(result.mesh), 0)
    }

    func testSeparateShellsBothSurvive() throws {
        let shells = SimplifierFixtures.merged([
            SimplifierFixtures.icosphere(level: 3, radius: 5),
            SimplifierFixtures.icosphere(level: 3, radius: 5, center: [30, 0, 0]),
        ])
        let result = try SurfaceSimplifier.simplify(shells, parameters: .init(targetTriangleCount: 200))
        let report = result.mesh.topologyReport()

        XCTAssertLessThan(result.mesh.triangleCount, shells.triangleCount)
        XCTAssertTrue(report.isClosedManifold)
        XCTAssertEqual(report.shellCount, 2)
        XCTAssertTrue(result.mesh.positions.contains { $0.x < 10 })
        XCTAssertTrue(result.mesh.positions.contains { $0.x > 20 })
    }

    func testThinPlateKeepsSharpCornersFlatFacesAndVolume() throws {
        let plate = SimplifierFixtures.box(size: [20, 20, 2], cells: [20, 20, 2])
        let result = try SurfaceSimplifier.simplify(plate, parameters: .init(targetTriangleCount: 100))
        let report = result.mesh.topologyReport()

        XCTAssertTrue(result.reachedTarget)
        XCTAssertTrue(report.isClosedManifold)
        XCTAssertEqual(report.signedVolume, 800, accuracy: 0.8)
        for x: Float in [0, 20] {
            for y: Float in [0, 20] {
                for z: Float in [0, 2] {
                    let corner = SIMD3<Float>(x, y, z)
                    let nearest = result.mesh.positions.map { simd_distance($0, corner) }.min() ?? .infinity
                    XCTAssertLessThan(nearest, 1e-4, "Corner \(corner) moved")
                }
            }
        }
        for position in result.mesh.positions {
            let offFace = min(abs(position.x), abs(position.x - 20), abs(position.y), abs(position.y - 20),
                              abs(position.z), abs(position.z - 2))
            XCTAssertLessThan(offFace, 1e-4)
        }
        XCTAssertGreaterThanOrEqual(SimplifierFixtures.minimumQuality(result.mesh), 0.02)
    }

    func testMeshAlreadyAtTargetIsReturnedUnchanged() throws {
        let sphere = SimplifierFixtures.icosphere(level: 2, radius: 4)
        let result = try SurfaceSimplifier.simplify(sphere, parameters: .init(targetTriangleCount: sphere.triangleCount))

        XCTAssertEqual(result.mesh, sphere)
        XCTAssertTrue(result.reachedTarget)
        XCTAssertEqual(result.collapseCount, 0)
        XCTAssertEqual(result.maximumAppliedError, 0)
        XCTAssertFalse(result.usedRelaxedError)
    }

    func testErrorBoundStopsBeforeTarget() throws {
        let sphere = SimplifierFixtures.icosphere(level: 4, radius: 10)
        let parameters = SurfaceSimplifier.Parameters(
            targetTriangleCount: 10, maximumError: 0.02, relaxedMaximumError: 0.04
        )
        let result = try SurfaceSimplifier.simplify(sphere, parameters: parameters)

        XCTAssertFalse(result.reachedTarget)
        XCTAssertTrue(result.usedRelaxedError)
        XCTAssertGreaterThan(result.collapseCount, 0)
        XCTAssertGreaterThan(result.mesh.triangleCount, 10)
        XCTAssertGreaterThan(result.maximumAppliedError, 0)
        XCTAssertLessThanOrEqual(result.maximumAppliedError, parameters.relaxedMaximumError)
        XCTAssertTrue(result.mesh.topologyReport().isClosedManifold)
    }

    func testNoShellCollapsesBelowATetrahedron() throws {
        let tetrahedron = SimplifierFixtures.tetrahedron(center: [20, 0, 0], size: 1)
        let unlimited = SurfaceSimplifier.Parameters(
            targetTriangleCount: 0, maximumError: 1_000, relaxedMaximumError: 1_000,
            minimumNormalDot: -1, minimumTriangleQuality: 0
        )
        let alone = try SurfaceSimplifier.simplify(tetrahedron, parameters: unlimited)
        XCTAssertEqual(alone.mesh, tetrahedron)
        XCTAssertFalse(alone.reachedTarget)

        let mixed = SimplifierFixtures.merged([SimplifierFixtures.icosphere(level: 2, radius: 5), tetrahedron])
        let result = try SurfaceSimplifier.simplify(mixed, parameters: unlimited)
        let report = result.mesh.topologyReport()
        XCTAssertTrue(report.isClosedManifold)
        XCTAssertEqual(report.shellCount, 2)
        let labels = result.mesh.shellLabels().labels
        var vertices = [Set<UInt32>](repeating: [], count: 2)
        for triangle in 0..<result.mesh.triangleCount {
            for corner in 0..<3 { vertices[Int(labels[triangle])].insert(result.mesh.indices[triangle * 3 + corner]) }
        }
        XCTAssertTrue(vertices.allSatisfy { $0.count >= 4 }, "\(vertices.map(\.count))")
    }

    func testOpenBoundaryStaysFixed() throws {
        var cap = SimplifierFixtures.icosphere(level: 4, radius: 8)
        var kept: [UInt32] = []
        for triangle in 0..<cap.triangleCount {
            let (a, b, c) = cap.triangle(triangle)
            if [a, b, c].contains(where: { cap.positions[$0].z > 0 }) {
                kept += [UInt32(a), UInt32(b), UInt32(c)]
            }
        }
        cap.indices = kept
        cap = cap.compacted()
        let before = cap.topologyReport()
        XCTAssertGreaterThan(before.boundaryEdgeCount, 0)
        let boundary = SimplifierFixtures.boundaryPositions(cap)

        let result = try SurfaceSimplifier.simplify(cap, parameters: .init(targetTriangleCount: 300))
        let after = result.mesh.topologyReport()
        XCTAssertLessThan(result.mesh.triangleCount, cap.triangleCount)
        XCTAssertEqual(after.boundaryEdgeCount, before.boundaryEdgeCount)
        XCTAssertEqual(after.nonManifoldEdgeCount, 0)
        XCTAssertEqual(after.inconsistentEdgeCount, 0)
        XCTAssertEqual(SimplifierFixtures.boundaryPositions(result.mesh), boundary)
    }

    func testOutputIsDeterministic() throws {
        let noisy = SimplifierFixtures.jittered(SimplifierFixtures.icosphere(level: 3, radius: 8), amplitude: 0.02, seed: 7)
        let parameters = SurfaceSimplifier.Parameters(targetTriangleCount: 300)
        let first = try SurfaceSimplifier.simplify(noisy, parameters: parameters)
        let second = try SurfaceSimplifier.simplify(noisy, parameters: parameters)
        XCTAssertGreaterThan(first.collapseCount, 0)
        XCTAssertEqual(first, second)
    }

    func testCancellationStopsTheRun() throws {
        let sphere = SimplifierFixtures.icosphere(level: 3, radius: 8)
        XCTAssertThrowsError(
            try SurfaceSimplifier.simplify(sphere, parameters: .init(targetTriangleCount: 100), isCancelled: { true })
        ) { error in
            XCTAssertTrue(error is CancellationError)
        }
        // A request cancelled after it has started stops at the next check.
        let calls = CallCounter()
        let large = SimplifierFixtures.icosphere(level: 4, radius: 10)
        XCTAssertThrowsError(
            try SurfaceSimplifier.simplify(large, parameters: .init(targetTriangleCount: 100)) { calls.increment() > 1 }
        ) { error in
            XCTAssertTrue(error is CancellationError)
        }
    }

    func testCancellationIsCheckedWhileTheCollapseIsSetUp() throws {
        // 81,920 triangles: the corner table, quadrics and queue each take
        // several passes of 65,536 entries, and every one of them polls.
        let sphere = SimplifierFixtures.icosphere(level: 6, radius: 10)
        let polls = CallCounter()
        let one = try SurfaceSimplifier.simplify(
            sphere, parameters: .init(targetTriangleCount: sphere.triangleCount - 2)
        ) { polls.increment() < 0 }
        XCTAssertEqual(one.collapseCount, 1)
        XCTAssertGreaterThan(polls.value, 10, "set-up and queue passes poll for cancellation")

        // Cancelled right after the call starts, it stops in the set-up.
        let calls = CallCounter()
        XCTAssertThrowsError(
            try SurfaceSimplifier.simplify(sphere, parameters: .init(targetTriangleCount: 100)) { calls.increment() > 1 }
        ) { error in
            XCTAssertTrue(error is CancellationError)
        }
        XCTAssertEqual(calls.value, 2)

        // Handing over the last reference gives the same result as a copy.
        let parameters = SurfaceSimplifier.Parameters(targetTriangleCount: 2_000)
        let borrowed = try SurfaceSimplifier.simplify(sphere, parameters: parameters)
        let copy = sphere
        XCTAssertEqual(try SurfaceSimplifier.simplify(consume copy, parameters: parameters), borrowed)
    }

    // MARK: Minimum vertex spacing

    func testSpacingPairSweepMatchesReferenceForEveryPlanarAxisAndTranslation() {
        let reach = 0.010
        let limit = reach * reach
        XCTAssertTrue(SurfaceVertexPairSearch.pairs(positions: [], squaredDistanceLimit: limit).isEmpty)
        XCTAssertTrue(SurfaceVertexPairSearch.pairs(positions: [.zero], squaredDistanceLimit: limit).isEmpty)
        XCTAssertTrue(SurfaceVertexPairSearch.pairs(
            positions: [.zero, .zero], squaredDistanceLimit: limit, isEligible: { _ in false }).isEmpty)
        func reference(_ positions: [SIMD3<Float>], origin: SIMD3<Double>, subset: [Int]?) -> [[Int]] {
            let vertices = (subset ?? Array(positions.indices)).filter { !$0.isMultiple(of: 7) }
            var found: [(distance: Double, first: Int, second: Int)] = []
            for (slot, vertex) in vertices.enumerated() {
                for other in vertices.dropFirst(slot + 1) {
                    guard abs(Double(positions[other].x) - Double(positions[vertex].x)) < reach else { continue }
                    let distance = simd_distance_squared(SIMD3<Double>(positions[vertex]) - origin,
                                                         SIMD3<Double>(positions[other]) - origin)
                    if distance < limit { found.append((distance, min(vertex, other), max(vertex, other))) }
                }
            }
            return found.sorted {
                if $0.distance != $1.distance { return $0.distance < $1.distance }
                if $0.first != $1.first { return $0.first < $1.first }
                return $0.second < $1.second
            }.map { [$0.first, $0.second] }
        }
        for flatAxis in 0..<3 {
            for translation in [SIMD3<Float>.zero, SIMD3<Float>(125, -37, 220)] {
                var points: [SIMD3<Float>] = []
                for row in 0..<20 {
                    for column in 0..<20 {
                        var point = SIMD3<Float>.zero
                        point[(flatAxis + 1) % 3] = Float(row) * 0.025
                        point[(flatAxis + 2) % 3] = Float(column) * 0.025
                        points.append(point + translation)
                        point[(flatAxis + 1) % 3] += 0.003
                        points.append(point + translation)
                    }
                }
                let origin = SIMD3<Double>(translation)
                for subset in [nil, Array(points.indices.filter { !$0.isMultiple(of: 3) }.reversed())] as [[Int]?] {
                    let actual = SurfaceVertexPairSearch.pairs(
                        positions: points, origin: origin, squaredDistanceLimit: limit,
                        candidates: subset, isEligible: { !$0.isMultiple(of: 7) }).map { [$0.0, $0.1] }
                    let expected = reference(points, origin: origin, subset: subset)
                    XCTAssertFalse(expected.isEmpty)
                    XCTAssertEqual(actual, expected, "flat axis \(flatAxis), translation \(translation)")
                }
            }
        }
        // A genuinely three-dimensional, x-widest set retains the old axis.
        let points = (0..<120).map { index in
            SIMD3<Float>(Float(index / 2) * 0.03, Float(index % 2) * 0.003, Float(index % 3) * 0.001)
        }
        XCTAssertEqual(SurfaceVertexPairSearch.pairs(
            positions: points, squaredDistanceLimit: limit, isEligible: { !$0.isMultiple(of: 7) }
        ).map { [$0.0, $0.1] }, reference(points, origin: .zero, subset: nil))

        // At an extreme finite origin Double centering can make nearby raw
        // coordinates equal. The broad phase must use the same arithmetic as
        // the established distance calculation and retain its pair.
        let extreme: [SIMD3<Float>] = [.zero, SIMD3(0, 1, 0), SIMD3(0, Float.greatestFiniteMagnitude, 0)]
        XCTAssertEqual(SurfaceVertexPairSearch.pairs(
            positions: extreme, origin: SIMD3(0, Double(Float.greatestFiniteMagnitude) / 2, 0),
            squaredDistanceLimit: 0.01
        ).map { [$0.0, $0.1] }, [[0, 1]])
    }

    func testTriangleTargetIncludesCollapsesFromTheVertexSpacingPass() throws {
        var mesh = SimplifierFixtures.icosphere(level: 3, radius: 5)
        let (a, b, _) = mesh.triangle(100)
        mesh.positions[b] = mesh.positions[a] + simd_normalize(mesh.positions[b] - mesh.positions[a]) * 0.002
        var parameters = SurfaceSimplifier.Parameters(
            targetTriangleCount: mesh.triangleCount - 2, maximumError: 0, relaxedMaximumError: 0)
        let withoutSpacing = try SurfaceSimplifier.simplify(mesh, parameters: parameters)
        XCTAssertFalse(withoutSpacing.reachedTarget)
        parameters.minimumEdgeLength = 0.010
        let result = try SurfaceSimplifier.simplify(mesh, parameters: parameters)
        XCTAssertGreaterThan(result.shortEdgeCollapseCount, 0)
        XCTAssertLessThanOrEqual(result.mesh.triangleCount, parameters.targetTriangleCount)
        XCTAssertTrue(result.reachedTarget, "The result reports the final surface, including spacing collapses")
    }

    func testMinimumEdgeLengthCollapsesShortEdgesAndFolds() throws {
        let sphere = SimplifierFixtures.icosphere(level: 4, radius: 5)
        // A 2 µm edge: one vertex of a triangle slides almost onto another.
        var short = sphere
        let (a, b, _) = short.triangle(100)
        short.positions[b] = short.positions[a] + simd_normalize(short.positions[b] - short.positions[a]) * 0.002
        // A fold: the far corners of two triangles sharing an edge sit 0.5 µm
        // apart, so the triangles lie folded onto each other.
        var fold = sphere
        let (x, p, q) = fold.triangle(300)
        var y: Int?
        for triangle in 0..<fold.triangleCount {
            let corners = [fold.triangle(triangle).0, fold.triangle(triangle).1, fold.triangle(triangle).2]
            if corners.contains(p), corners.contains(q), !corners.contains(x) {
                y = corners.first { $0 != p && $0 != q }
            }
        }
        fold.positions[try XCTUnwrap(y)] = fold.positions[x] + SIMD3<Float>(0.0003, 0.0003, 0.0003)

        for (name, mesh, target) in [("2 µm edge", short, short.triangleCount), ("fold", fold, fold.triangleCount),
                                     ("2 µm edge, simplified", short, 1_200)] {
            XCTAssertLessThan(SimplifierFixtures.closestVertexPair(mesh), 0.003, name)
            var parameters = SurfaceSimplifier.Parameters(targetTriangleCount: target)
            parameters.minimumEdgeLength = 0.010
            let result = try SurfaceSimplifier.simplify(mesh, parameters: parameters)
            let report = result.mesh.topologyReport()
            XCTAssertTrue(report.isClosedManifold, name)
            XCTAssertEqual(report.shellCount, 1, name)
            XCTAssertEqual(SimplifierFixtures.eulerCharacteristic(result.mesh), 2, name)
            XCTAssertGreaterThanOrEqual(SimplifierFixtures.closestVertexPair(result.mesh), 0.010, name)
            if target == mesh.triangleCount {
                // Without simplification only the spacing pass can remove them.
                XCTAssertGreaterThan(result.shortEdgeCollapseCount, 0, name)
            }
            XCTAssertEqual(result.closeVertexPairsRemaining, 0, name)
            XCTAssertLessThanOrEqual(result.mesh.triangleCount, target, name)
            XCTAssertEqual(report.signedVolume, sphere.topologyReport().signedVolume, accuracy: 0.02 * sphere.topologyReport().signedVolume, name)
        }
    }

    func testMinimumEdgeLengthSeparatesAThinNeckWithoutChangingTopology() throws {
        // A torus whose tube is a 3-vertex ring with 5 µm sides: no edge can
        // collapse without pinching the handle shut, so the ring's vertices
        // are moved apart instead.
        let neck = SimplifierFixtures.torus(major: 5, minor: 0.003, around: 40, tube: 3)
        XCTAssertEqual(SimplifierFixtures.eulerCharacteristic(neck), 0)
        XCTAssertLessThan(SimplifierFixtures.closestVertexPair(neck), 0.010)
        var parameters = SurfaceSimplifier.Parameters(targetTriangleCount: neck.triangleCount)
        parameters.minimumEdgeLength = 0.010
        let result = try SurfaceSimplifier.simplify(neck, parameters: parameters)
        let report = result.mesh.topologyReport()
        XCTAssertTrue(report.isClosedManifold)
        XCTAssertEqual(report.shellCount, 1)
        XCTAssertEqual(SimplifierFixtures.eulerCharacteristic(result.mesh), 0, "the handle is kept")
        XCTAssertGreaterThanOrEqual(SimplifierFixtures.closestVertexPair(result.mesh), 0.010)
        XCTAssertEqual(result.closeVertexPairsRemaining, 0)
        // Every move is shorter than the spacing.
        XCTAssertEqual(result.mesh.vertexCount, neck.vertexCount)
        for (before, after) in zip(neck.positions, result.mesh.positions) {
            XCTAssertLessThan(simd_distance(before, after), 0.010)
        }
    }

    func testZeroMinimumEdgeLengthLeavesTheMeshUnchanged() throws {
        let sphere = SimplifierFixtures.icosphere(level: 4, radius: 5)
        var short = sphere
        let (a, b, _) = short.triangle(100)
        short.positions[b] = short.positions[a] + simd_normalize(short.positions[b] - short.positions[a]) * 0.002

        // Off (the default): a mesh at its target comes back as it was.
        XCTAssertEqual(SurfaceSimplifier.Parameters(targetTriangleCount: 10).minimumEdgeLength, 0)
        let off = try SurfaceSimplifier.simplify(short, parameters: .init(targetTriangleCount: short.triangleCount))
        XCTAssertEqual(off.mesh, short)
        XCTAssertEqual(off.shortEdgeCollapseCount, 0)
        XCTAssertEqual(off.collapseCount, 0)

        // On, a mesh with no close pair is left alone too.
        var parameters = SurfaceSimplifier.Parameters(targetTriangleCount: sphere.triangleCount)
        parameters.minimumEdgeLength = 0.010
        let spaced = try SurfaceSimplifier.simplify(sphere, parameters: parameters)
        XCTAssertEqual(spaced.mesh, sphere)
        XCTAssertEqual(spaced.shortEdgeCollapseCount, 0)
        XCTAssertEqual(spaced.closeVertexPairsRemaining, 0)

        // The pass is deterministic.
        parameters.targetTriangleCount = short.triangleCount
        XCTAssertEqual(try SurfaceSimplifier.simplify(short, parameters: parameters),
                       try SurfaceSimplifier.simplify(short, parameters: parameters))
    }

    func testInvalidIndicesAreRejected() {
        let broken = IndexedSurfaceMesh(positions: [.zero, [1, 0, 0], [0, 1, 0]], indices: [0, 1, 3, 0, 2, 1])
        XCTAssertThrowsError(try SurfaceSimplifier.simplify(broken, parameters: .init(targetTriangleCount: 0))) { error in
            guard case SkullMeshBuildError.invalidVolume = error else {
                return XCTFail("Unexpected error \(error)")
            }
        }
    }
}

private final class CallCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0

    func increment() -> Int {
        lock.lock()
        defer { lock.unlock() }
        count += 1
        return count
    }

    var value: Int {
        lock.lock()
        defer { lock.unlock() }
        return count
    }
}

/// Closed, outward-wound synthetic surfaces.
private enum SimplifierFixtures {
    static func icosphere(level: Int, radius: Float, center: SIMD3<Float> = .zero) -> IndexedSurfaceMesh {
        let t = (1 + Float(5).squareRoot()) / 2
        let corners: [(Float, Float, Float)] = [
            (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
            (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1),
        ]
        var points = corners.map { simd_normalize(SIMD3<Float>($0.0, $0.1, $0.2)) }
        var faces: [UInt32] = [
            0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8,
            3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1,
        ]
        for _ in 0..<level {
            var midpoints = [UInt64: UInt32]()
            func midpoint(_ a: UInt32, _ b: UInt32) -> UInt32 {
                let key = UInt64(min(a, b)) << 32 | UInt64(max(a, b))
                if let existing = midpoints[key] { return existing }
                points.append(simd_normalize(points[Int(a)] + points[Int(b)]))
                midpoints[key] = UInt32(points.count - 1)
                return UInt32(points.count - 1)
            }
            var refined: [UInt32] = []
            refined.reserveCapacity(faces.count * 4)
            for base in stride(from: 0, to: faces.count, by: 3) {
                let a = faces[base], b = faces[base + 1], c = faces[base + 2]
                let ab = midpoint(a, b), bc = midpoint(b, c), ca = midpoint(c, a)
                refined += [a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca]
            }
            faces = refined
        }
        return IndexedSurfaceMesh(positions: points.map { center + $0 * radius }, indices: faces)
    }

    static func torus(major: Float, minor: Float, around: Int, tube: Int) -> IndexedSurfaceMesh {
        var positions: [SIMD3<Float>] = []
        for i in 0..<around {
            let theta = 2 * Float.pi * Float(i) / Float(around)
            for j in 0..<tube {
                let phi = 2 * Float.pi * Float(j) / Float(tube)
                let ring = major + minor * cos(phi)
                positions.append(SIMD3(ring * cos(theta), ring * sin(theta), minor * sin(phi)))
            }
        }
        func id(_ i: Int, _ j: Int) -> UInt32 { UInt32((i % around) * tube + j % tube) }
        var indices: [UInt32] = []
        for i in 0..<around {
            for j in 0..<tube {
                indices += [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j), id(i + 1, j + 1), id(i, j + 1)]
            }
        }
        return IndexedSurfaceMesh(positions: positions, indices: indices)
    }

    /// An axis-aligned box from the origin with each face split into a grid.
    static func box(size: SIMD3<Float>, cells: SIMD3<Int32>) -> IndexedSurfaceMesh {
        var lookup = [SIMD3<Int32>: UInt32]()
        var positions: [SIMD3<Float>] = []
        var indices: [UInt32] = []
        func vertex(_ lattice: SIMD3<Int32>) -> UInt32 {
            if let existing = lookup[lattice] { return existing }
            positions.append(size * SIMD3<Float>(lattice) / SIMD3<Float>(cells))
            lookup[lattice] = UInt32(positions.count - 1)
            return UInt32(positions.count - 1)
        }
        for axis in 0..<3 {
            let u = (axis + 1) % 3, w = (axis + 2) % 3
            for side in [Int32(0), cells[axis]] {
                for i in 0..<cells[u] {
                    for j in 0..<cells[w] {
                        func point(_ di: Int32, _ dj: Int32) -> UInt32 {
                            var lattice = SIMD3<Int32>(repeating: 0)
                            lattice[axis] = side
                            lattice[u] = i + di
                            lattice[w] = j + dj
                            return vertex(lattice)
                        }
                        let p00 = point(0, 0), p10 = point(1, 0), p11 = point(1, 1), p01 = point(0, 1)
                        // e_u × e_w = e_axis, so this winding faces +axis.
                        indices += side == 0 ? [p00, p11, p10, p00, p01, p11] : [p00, p10, p11, p00, p11, p01]
                    }
                }
            }
        }
        return IndexedSurfaceMesh(positions: positions, indices: indices)
    }

    static func tetrahedron(center: SIMD3<Float>, size: Float) -> IndexedSurfaceMesh {
        let corners: [SIMD3<Float>] = [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
        return IndexedSurfaceMesh(positions: corners.map { center + $0 * size }, indices: [0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2])
    }

    static func merged(_ meshes: [IndexedSurfaceMesh]) -> IndexedSurfaceMesh {
        var result = IndexedSurfaceMesh()
        for mesh in meshes {
            let offset = UInt32(result.positions.count)
            result.positions += mesh.positions
            result.indices += mesh.indices.map { $0 + offset }
        }
        return result
    }

    static func jittered(_ mesh: IndexedSurfaceMesh, amplitude: Float, seed: UInt64) -> IndexedSurfaceMesh {
        var state = seed
        func next() -> Float {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Float(state >> 40) / Float(1 << 24) * 2 - 1
        }
        var copy = mesh
        copy.positions = mesh.positions.map { $0 + SIMD3(next(), next(), next()) * amplitude }
        return copy
    }

    /// Shortest distance between two distinct vertices, by brute force.
    static func closestVertexPair(_ mesh: IndexedSurfaceMesh) -> Double {
        let points = mesh.positions.map(SIMD3<Double>.init)
        var closest = Double.infinity
        for i in points.indices {
            for j in (i + 1)..<points.count {
                closest = min(closest, simd_distance_squared(points[i], points[j]))
            }
        }
        return closest.squareRoot()
    }

    static func eulerCharacteristic(_ mesh: IndexedSurfaceMesh) -> Int {
        var edges = Set<UInt64>()
        for triangle in 0..<mesh.triangleCount {
            let (a, b, c) = mesh.triangle(triangle)
            for (p, q) in [(a, b), (b, c), (c, a)] {
                edges.insert(UInt64(min(p, q)) << 32 | UInt64(max(p, q)))
            }
        }
        return Set(mesh.indices).count - edges.count + mesh.triangleCount
    }

    /// Positions of vertices on edges used by a single triangle, sorted.
    static func boundaryPositions(_ mesh: IndexedSurfaceMesh) -> [SIMD3<Float>] {
        var uses = [UInt64: Int]()
        for triangle in 0..<mesh.triangleCount {
            let (a, b, c) = mesh.triangle(triangle)
            for (p, q) in [(a, b), (b, c), (c, a)] {
                uses[UInt64(min(p, q)) << 32 | UInt64(max(p, q)), default: 0] += 1
            }
        }
        var vertices = Set<Int>()
        for (key, count) in uses where count == 1 {
            vertices.insert(Int(key >> 32))
            vertices.insert(Int(key & 0xFFFF_FFFF))
        }
        return vertices.map { mesh.positions[$0] }.sorted { ($0.x, $0.y, $0.z) < ($1.x, $1.y, $1.z) }
    }

    static func minimumQuality(_ mesh: IndexedSurfaceMesh) -> Float {
        var worst = Float.infinity
        for triangle in 0..<mesh.triangleCount {
            let (a, b, c) = mesh.triangle(triangle)
            let pa = mesh.positions[a], pb = mesh.positions[b], pc = mesh.positions[c]
            let doubleArea = simd_length(simd_cross(pb - pa, pc - pa))
            let edges = simd_length_squared(pb - pa) + simd_length_squared(pc - pb) + simd_length_squared(pa - pc)
            worst = min(worst, 2 * Float(3).squareRoot() * doubleArea / edges)
        }
        return worst
    }
}
