// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import CryptoKit
import Foundation
import XCTest
@testable import DentalSurfaceKit

/// Bit-for-bit output contracts for the November 10 speed-ups of the shared
/// meshing kernels: the simplifier's split collapse queue, its one-sided
/// edge pairing and local quadric sums, and the topology report's
/// per-vertex edge grouping. Digests were recorded from the sources at
/// HEAD 97f9a23 (identical in -O and -Onone builds).
final class SurfaceKernelParityNov10Tests: XCTestCase {
    private struct Expected {
        var name: String
        var digest: String
        var triangles: Int
        var vertices: Int
        var collapses: Int
        var errorBits: UInt64
        var reached: Bool
        var relaxed: Bool
        var spacingCollapses: Int
        var pairsRemaining: Int
    }

    func testExtractionAndSimplificationMatchTheRecordedBaselines() throws {
        let meshes = try KernelParityFixtures.meshes()
        XCTAssertEqual(KernelParityFixtures.digest(meshes.a),
                       "8fbd607b4d4f3fc8aea92671a63bc9b53dd81f7d542b9f486d1f1f5a2ffd9b13")
        XCTAssertEqual(KernelParityFixtures.digest(meshes.b),
                       "d1e8e0822ec0a5bf8546a787a87831a87b899437abf04b48e03b601156a8d7c1")
        XCTAssertEqual(KernelParityFixtures.digest(meshes.c),
                       "a2c0185daabc3c7fb1d7da1546088a7b3e36c2e74dd76c73ed59a2fbd28a3a6d")

        let expected: [Expected] = [
            Expected(name: "A bound-stopped", digest: "d351b34d3ebb50addde07becde07428d0df30e32f46302a9f602cfbfb760b429",
                     triangles: 2_728, vertices: 1_366, collapses: 3_684, errorBits: 4_585_922_550_991_101_681,
                     reached: false, relaxed: false, spacingCollapses: 0, pairsRemaining: 0),
            Expected(name: "A to a third", digest: "d6288669be9140a94d7b8c826565a07704fa101eb2d6587e9d3eb310698097b5",
                     triangles: 3_364, vertices: 1_684, collapses: 3_366, errorBits: 4_583_149_760_956_595_336,
                     reached: true, relaxed: false, spacingCollapses: 0, pairsRemaining: 0),
            Expected(name: "B relaxed", digest: "8a64239d5227f306d87b893d7a2b1595b03226c016149b58cbf7c4be4567166d",
                     triangles: 1_598, vertices: 801, collapses: 6_141, errorBits: 4_598_169_231_522_756_525,
                     reached: false, relaxed: true, spacingCollapses: 0, pairsRemaining: 0),
            Expected(name: "B spaced", digest: "7267bfa2668704a0bb9ccc87598a492bd086f5e5e68fa5dbeb8417bea2659e4e",
                     triangles: 6_724, vertices: 3_364, collapses: 3_578, errorBits: 4_580_534_094_994_436_251,
                     reached: true, relaxed: false, spacingCollapses: 108, pairsRemaining: 0),
            Expected(name: "A spacing only", digest: "c8099514030ede979dabeb868e270f801554c109f7751ec611e0501d2f8549f5",
                     triangles: 4_060, vertices: 2_032, collapses: 3_018, errorBits: 0,
                     reached: true, relaxed: false, spacingCollapses: 3_018, pairsRemaining: 0),
            Expected(name: "C defects", digest: "72ccf91224f8553335d83a83bf0cf5314340c7cfd552f8f57dc7f6a435271760",
                     triangles: 1_245, vertices: 626, collapses: 1_871, errorBits: 4_589_404_295_466_723_170,
                     reached: true, relaxed: true, spacingCollapses: 0, pairsRemaining: 0),
            Expected(name: "C defects spaced", digest: "90a436f020e840275d2bf373473231601b13190f13d5cbc65daa32370ae93059",
                     triangles: 2_075, vertices: 1_041, collapses: 1_456, errorBits: 4_579_521_461_029_463_186,
                     reached: true, relaxed: false, spacingCollapses: 209, pairsRemaining: 0),
        ]
        let cases = KernelParityFixtures.simplificationCases(meshes)
        XCTAssertEqual(cases.map(\.name), expected.map(\.name))
        for (run, expected) in zip(cases, expected) {
            let result = try SurfaceSimplifier.simplify(run.mesh, parameters: run.parameters)
            XCTAssertEqual(KernelParityFixtures.digest(result.mesh), expected.digest, run.name)
            XCTAssertEqual(result.mesh.triangleCount, expected.triangles, run.name)
            XCTAssertEqual(result.mesh.vertexCount, expected.vertices, run.name)
            XCTAssertEqual(result.collapseCount, expected.collapses, run.name)
            XCTAssertEqual(result.maximumAppliedError.bitPattern, expected.errorBits, run.name)
            XCTAssertEqual(result.reachedTarget, expected.reached, run.name)
            XCTAssertEqual(result.usedRelaxedError, expected.relaxed, run.name)
            XCTAssertEqual(result.shortEdgeCollapseCount, expected.spacingCollapses, run.name)
            XCTAssertEqual(result.closeVertexPairsRemaining, expected.pairsRemaining, run.name)
        }
    }

    /// The default split only engages above 131,072 queued edges, so these
    /// small surfaces run it at sizes that split on every refill.
    func testQueueSplitSizeNeverChangesTheResult() throws {
        let meshes = try KernelParityFixtures.meshes()
        let cases = KernelParityFixtures.simplificationCases(meshes)
            .filter { ["A to a third", "B relaxed", "B spaced", "C defects spaced"].contains($0.name) }
        XCTAssertEqual(cases.count, 4)
        for run in cases {
            let reference = try SurfaceSimplifier.simplify(run.mesh, parameters: run.parameters)
            for minimum in [1, 7, 256] {
                let split = try SurfaceSimplifier.simplify(
                    run.mesh, parameters: run.parameters, queueSplitMinimum: minimum
                )
                XCTAssertEqual(split, reference, "\(run.name), split at \(minimum)")
            }
        }
    }

    func testTopologyReportMatchesTheRecordedBaselinesAndTheSortedEdgeReference() throws {
        let meshes = try KernelParityFixtures.meshes()
        let a = meshes.a.topologyReport()
        XCTAssertEqual(a, SurfaceTopologyReport(
            vertexCount: 5_050, triangleCount: 10_096, shellCount: 1,
            signedVolume: 82.03415701709824, surfaceArea: 100.9927749262495
        ))
        let c = meshes.c.topologyReport()
        XCTAssertEqual(c, SurfaceTopologyReport(
            vertexCount: 2_498, triangleCount: 4_987, degenerateTriangleCount: 1, boundaryEdgeCount: 10,
            nonManifoldEdgeCount: 4, inconsistentEdgeCount: 3, shellCount: 1,
            signedVolume: 44.978813642075686, surfaceArea: 66.91896963848444
        ))

        // Hand-made defects: a fan of three on one edge, a flipped triangle,
        // a repeated corner, a duplicated triangle, a high-valence hub (the
        // library sort) and nothing at all.
        let square: [SIMD3<Float>] = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, 1]]
        var hub = [SIMD3<Float>(0, 0, 0)]
        var hubIndices: [UInt32] = []
        for spoke in 0..<40 {
            let angle = Float(spoke) * 2 * .pi / 40
            hub.append(SIMD3(cos(angle), sin(angle), 0))
            hubIndices += [0, UInt32(1 + spoke), UInt32(1 + (spoke + 1) % 40)]
        }
        let samples: [IndexedSurfaceMesh] = [
            meshes.a, meshes.b, meshes.c,
            IndexedSurfaceMesh(positions: square, indices: [0, 1, 4, 1, 0, 2, 0, 1, 3]),
            IndexedSurfaceMesh(positions: square, indices: [0, 1, 4, 1, 2, 4, 4, 2, 3, 3, 0, 4, 0, 3, 1, 1, 3, 2]),
            IndexedSurfaceMesh(positions: square, indices: [0, 1, 4, 1, 1, 4, 2, 3, 4, 2, 3, 4]),
            IndexedSurfaceMesh(positions: hub, indices: hubIndices + hubIndices.reversed()),
            IndexedSurfaceMesh(positions: square, indices: []),
        ]
        for (index, mesh) in samples.enumerated() {
            XCTAssertEqual(mesh.topologyReport(), KernelParityFixtures.sortedEdgeReport(mesh), "sample \(index)")
        }
    }

    func testTopologyReportStillStopsWhenCancelled() throws {
        let meshes = try KernelParityFixtures.meshes()
        let report = meshes.a.topologyReport(isCancelled: { true })
        XCTAssertEqual(report.boundaryEdgeCount + report.nonManifoldEdgeCount + report.inconsistentEdgeCount, 0)
        XCTAssertEqual(report.shellCount, 0)
        XCTAssertEqual(report.signedVolume, 0)
    }
}

/// Deterministic inputs built with integer arithmetic only.
private enum KernelParityFixtures {
    struct Meshes {
        var a: IndexedSurfaceMesh
        var b: IndexedSurfaceMesh
        var c: IndexedSurfaceMesh
    }

    static func meshes() throws -> Meshes {
        let a = try OccupancySurfaceExtractor.extract(lumpyBall(
            columns: 34, rows: 30, slices: 28, period: 6, reach: 760, seed: 11,
            transform: .scaled(spacing: SIMD3(0.3, 0.3, 0.3), origin: SIMD3(-6, -6, -5))
        ))
        // Touches the grid faces, in the app frame with anisotropic cells.
        let b = try OccupancySurfaceExtractor.extract(lumpyBall(
            columns: 26, rows: 30, slices: 24, period: 5, reach: 1_500, seed: 29,
            transform: GridToMeshTransform(
                xAxis: SIMD3(0.25, 0, 0), yAxis: SIMD3(0, 0, -0.3), zAxis: SIMD3(0, 0.4, 0),
                origin: SIMD3(-7.25, 3.5, 11.125)
            )
        ))
        // Mirrored, then given defects.
        let c = withDefects(try OccupancySurfaceExtractor.extract(lumpyBall(
            columns: 24, rows: 24, slices: 24, period: 7, reach: 800, seed: 5,
            transform: GridToMeshTransform(
                xAxis: SIMD3(-0.35, 0, 0), yAxis: SIMD3(0, 0.35, 0), zAxis: SIMD3(0, 0, 0.35), origin: SIMD3(4, -5, -5)
            )
        )))
        return Meshes(a: a, b: b, c: c)
    }

    static func simplificationCases(
        _ meshes: Meshes
    ) -> [(name: String, mesh: IndexedSurfaceMesh, parameters: SurfaceSimplifier.Parameters)] {
        let (a, b, c) = (meshes.a, meshes.b, meshes.c)
        var spaced = SurfaceSimplifier.Parameters(targetTriangleCount: b.triangleCount / 2)
        spaced.minimumEdgeLength = 0.05
        var spacingOnly = SurfaceSimplifier.Parameters(targetTriangleCount: a.triangleCount)
        spacingOnly.minimumEdgeLength = 0.12
        var defectsSpaced = SurfaceSimplifier.Parameters(
            targetTriangleCount: c.triangleCount / 2, maximumError: 0.03, relaxedMaximumError: 0.03
        )
        defectsSpaced.minimumEdgeLength = 0.1
        return [
            ("A bound-stopped", a, .init(targetTriangleCount: 1, maximumError: 0.04, relaxedMaximumError: 0.04)),
            ("A to a third", a, .init(targetTriangleCount: a.triangleCount / 3)),
            ("B relaxed", b, .init(targetTriangleCount: b.triangleCount / 12, maximumError: 0.02, relaxedMaximumError: 0.25)),
            ("B spaced", b, spaced),
            ("A spacing only", a, spacingOnly),
            ("C defects", c, .init(targetTriangleCount: c.triangleCount / 4)),
            ("C defects spaced", c, defectsSpaced),
        ]
    }

    /// SplitMix64 finaliser over lattice coordinates and a seed.
    static func hash(_ x: Int, _ y: Int, _ z: Int, _ seed: UInt64) -> UInt64 {
        var value = seed &+ UInt64(truncatingIfNeeded: x) &* 0x9E37_79B9_7F4A_7C15
            &+ UInt64(truncatingIfNeeded: y) &* 0xC2B2_AE3D_27D4_EB4F
            &+ UInt64(truncatingIfNeeded: z) &* 0x1656_67B1_9E37_79F9
        value = (value ^ (value >> 30)) &* 0xBF58_476D_1CE4_E5B9
        value = (value ^ (value >> 27)) &* 0x94D0_49BB_1331_11EB
        return value ^ (value >> 31)
    }

    /// Occupancy of a lumpy ball: a radial ramp that reaches zero at
    /// `reach`/1024 of the box, lattice noise interpolated over `period`
    /// cells (handles, pockets and loose pieces) and a few levels of speckle
    /// (slivers). A reach above 1024 leaves the solid touching the grid faces.
    static func lumpyBall(
        columns: Int, rows: Int, slices: Int, period: Int, reach: Int, seed: UInt64,
        transform: GridToMeshTransform
    ) -> OccupancyGrid {
        var values = [UInt8](repeating: 0, count: columns * rows * slices)
        let cube = period * period * period
        for z in 0..<slices {
            for y in 0..<rows {
                for x in 0..<columns {
                    let dx = 2 * x - (columns - 1), dy = 2 * y - (rows - 1), dz = 2 * z - (slices - 1)
                    let radius = dx * dx * 1_024 / ((columns - 1) * (columns - 1))
                        + dy * dy * 1_024 / ((rows - 1) * (rows - 1))
                        + dz * dz * 1_024 / ((slices - 1) * (slices - 1))
                    let ramp = 215 - radius * 215 / reach
                    let fx = x % period, fy = y % period, fz = z % period
                    var lump = 0
                    for corner in 0..<8 {
                        let ox = corner & 1, oy = (corner >> 1) & 1, oz = corner >> 2
                        let weight = (ox == 1 ? fx : period - fx) * (oy == 1 ? fy : period - fy)
                            * (oz == 1 ? fz : period - fz)
                        lump += weight * (Int(hash(x / period + ox, y / period + oy, z / period + oz, seed) % 181) - 90)
                    }
                    let speckle = Int(hash(x, y, z, seed ^ 0xABCD) % 7) - 3
                    values[(z * rows + y) * columns + x] = UInt8(min(max(ramp + lump / cube + speckle, 0), 255))
                }
            }
        }
        return OccupancyGrid(columns: columns, rows: rows, slices: slices, values: values, transform: transform)
    }

    /// `mesh` with a flipped triangle, a duplicated one, one with a repeated
    /// corner, a fin on an existing edge, an unused vertex and a hole.
    static func withDefects(_ mesh: IndexedSurfaceMesh) -> IndexedSurfaceMesh {
        var indices = mesh.indices
        var positions = mesh.positions
        let count = mesh.triangleCount
        func corners(_ triangle: Int) -> [UInt32] { Array(mesh.indices[(triangle * 3)..<(triangle * 3 + 3)]) }
        indices.swapAt((count / 2) * 3 + 1, (count / 2) * 3 + 2)
        indices += corners(count / 3)
        let edge = corners(count / 5)
        indices += [edge[0], edge[0], edge[1]]
        positions.append(positions[Int(edge[0])] + SIMD3<Float>(0.21, 0.17, -0.19))
        indices += [edge[0], edge[1], UInt32(positions.count - 1)]
        positions.append(SIMD3<Float>(1, 2, 3))
        indices.removeSubrange((count / 7 * 3)..<(count / 7 * 3 + 12))
        return IndexedSurfaceMesh(positions: positions, indices: indices)
    }

    /// SHA-256 of every position's bit patterns, then every index.
    static func digest(_ mesh: IndexedSurfaceMesh) -> String {
        var bytes = Data()
        bytes.reserveCapacity(mesh.positions.count * 12 + mesh.indices.count * 4)
        for position in mesh.positions {
            for component in [position.x, position.y, position.z] {
                withUnsafeBytes(of: component.bitPattern.littleEndian) { bytes.append(contentsOf: $0) }
            }
        }
        for index in mesh.indices {
            withUnsafeBytes(of: index.littleEndian) { bytes.append(contentsOf: $0) }
        }
        return SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
    }

    /// The topology report as computed before November 10: one sort of
    /// every directed edge use.
    static func sortedEdgeReport(_ mesh: IndexedSurfaceMesh) -> SurfaceTopologyReport {
        var report = SurfaceTopologyReport(vertexCount: mesh.positions.count, triangleCount: mesh.triangleCount)
        guard mesh.hasValidIndices, mesh.triangleCount > 0 else { return report }
        var keys: [UInt64] = []
        var volume = 0.0
        var area = 0.0
        for triangle in 0..<mesh.triangleCount {
            let (a, b, c) = mesh.triangle(triangle)
            if a == b || b == c || a == c { report.degenerateTriangleCount += 1 }
            let pa = SIMD3<Double>(mesh.positions[a])
            let pb = SIMD3<Double>(mesh.positions[b])
            let pc = SIMD3<Double>(mesh.positions[c])
            let cross = IndexedSurfaceMesh.cross(pb - pa, pc - pa)
            let doubleArea = (cross * cross).sum().squareRoot()
            if !(a == b || b == c || a == c), !(doubleArea > 1e-12) { report.degenerateTriangleCount += 1 }
            area += doubleArea / 2
            volume += (pa * IndexedSurfaceMesh.cross(pb, pc)).sum() / 6
            for (from, to) in [(a, b), (b, c), (c, a)] where from != to {
                keys.append(UInt64(min(from, to)) << 33 | UInt64(max(from, to)) << 1 | (from < to ? 0 : 1))
            }
        }
        keys.sort()
        var start = 0
        while start < keys.count {
            var end = start + 1
            while end < keys.count, keys[end] >> 1 == keys[start] >> 1 { end += 1 }
            switch end - start {
            case 1: report.boundaryEdgeCount += 1
            case 2: if keys[start] & 1 == keys[start + 1] & 1 { report.inconsistentEdgeCount += 1 }
            default: report.nonManifoldEdgeCount += 1
            }
            start = end
        }
        report.signedVolume = volume
        report.surfaceArea = area
        report.shellCount = mesh.shellLabels().count
        return report
    }
}
