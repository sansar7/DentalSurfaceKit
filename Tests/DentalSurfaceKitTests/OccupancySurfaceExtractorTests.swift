// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import XCTest
@testable import DentalSurfaceKit

final class OccupancySurfaceExtractorTests: XCTestCase {
    func testSphereIsOneClosedOutwardShellWithExpectedVolume() throws {
        let radius = 10.0
        let grid = Self.sphereGrid(size: 28, radius: radius)
        let mesh = try OccupancySurfaceExtractor.extract(grid)
        let report = Self.assertClosedManifold(mesh)

        XCTAssertEqual(report.shellCount, 1)
        XCTAssertEqual(Self.eulerCharacteristic(mesh), 2)
        let analytic = 4.0 / 3.0 * Double.pi * radius * radius * radius
        let voxelized = Double(grid.values.filter { $0 >= 128 }.count)
        XCTAssertEqual(report.signedVolume, analytic, accuracy: analytic * 0.03)
        XCTAssertEqual(report.signedVolume, voxelized, accuracy: voxelized * 0.03)

        // Combinatorial winding agrees with geometry: every face points away
        // from the centre.
        let centre = SIMD3<Double>(repeating: 13.5)
        let inwardFaces = (0..<mesh.triangleCount).filter { triangle in
            let (a, b, c) = mesh.triangle(triangle)
            let pa = SIMD3<Double>(mesh.positions[a])
            let pb = SIMD3<Double>(mesh.positions[b])
            let pc = SIMD3<Double>(mesh.positions[c])
            let normal = IndexedSurfaceMesh.cross(pb - pa, pc - pa)
            return (normal * ((pa + pb + pc) / 3 - centre)).sum() <= 0
        }
        XCTAssertEqual(inwardFaces.count, 0)
    }

    func testSingleInsideVoxelIsClosed() throws {
        var values = [UInt8](repeating: 0, count: 27)
        values[13] = 255
        let mesh = try OccupancySurfaceExtractor.extract(OccupancyGrid(columns: 3, rows: 3, slices: 3, values: values))
        let report = Self.assertClosedManifold(mesh)
        XCTAssertEqual(report.shellCount, 1)
        XCTAssertGreaterThan(report.signedVolume, 0)
        XCTAssertLessThan(report.signedVolume, 1)

        let lone = try OccupancySurfaceExtractor.extract(OccupancyGrid(columns: 1, rows: 1, slices: 1, values: [200]))
        let loneReport = Self.assertClosedManifold(lone)
        XCTAssertEqual(loneReport.shellCount, 1)
        XCTAssertGreaterThan(loneReport.signedVolume, 0)
    }

    func testOccupancyTouchingGridBorderStillCloses() throws {
        let full = OccupancyGrid(columns: 4, rows: 5, slices: 6, values: [UInt8](repeating: 255, count: 120))
        let box = try OccupancySurfaceExtractor.extract(full)
        let boxReport = Self.assertClosedManifold(box)
        XCTAssertEqual(boxReport.shellCount, 1)
        XCTAssertEqual(Self.eulerCharacteristic(box), 2)
        // Crossings sit half a cell outside the outer samples; the Kuhn
        // diagonals trim a little at the box's edges and corners.
        XCTAssertEqual(boxReport.signedVolume, 120, accuracy: 6)

        let clipped = try OccupancySurfaceExtractor.extract(Self.sphereGrid(size: 12, radius: 8))
        XCTAssertEqual(Self.assertClosedManifold(clipped).shellCount, 1)
    }

    func testSeparateBlobsBecomeSeparateOutwardShells() throws {
        let values = Self.field(30, 16, 16) { x, y, z in
            let first = Self.distance(x, y, z, to: SIMD3(7, 7.5, 7.5))
            let second = Self.distance(x, y, z, to: SIMD3(22, 7.5, 7.5))
            return Self.ramp(max(5 - first, 4 - second))
        }
        let mesh = try OccupancySurfaceExtractor.extract(OccupancyGrid(columns: 30, rows: 16, slices: 16, values: values))
        XCTAssertEqual(Self.assertClosedManifold(mesh).shellCount, 2)
        XCTAssertTrue(Self.shellVolumes(mesh).allSatisfy { $0 > 0 })
    }

    func testHollowSphereHasOutwardOuterShellAndInwardCavityShell() throws {
        let values = Self.field(28, 28, 28) { x, y, z in
            let distance = Self.distance(x, y, z, to: SIMD3(repeating: 13.5))
            return Self.ramp(min(11 - distance, distance - 6))
        }
        let mesh = try OccupancySurfaceExtractor.extract(OccupancyGrid(columns: 28, rows: 28, slices: 28, values: values))
        let report = Self.assertClosedManifold(mesh)
        XCTAssertEqual(report.shellCount, 2)
        let volumes = Self.shellVolumes(mesh).sorted()
        XCTAssertEqual(volumes[0], -4.0 / 3.0 * .pi * 216, accuracy: 4.0 / 3.0 * .pi * 216 * 0.05)
        XCTAssertEqual(volumes[1], 4.0 / 3.0 * .pi * 1331, accuracy: 4.0 / 3.0 * .pi * 1331 * 0.03)
        XCTAssertEqual(report.signedVolume, volumes[0] + volumes[1], accuracy: 1e-6 * report.signedVolume)
    }

    func testTorusIsClosedWithOneHandle() throws {
        let values = Self.field(30, 30, 12) { x, y, z in
            let ring = Self.distance(x, y, 0, to: SIMD3(14.5, 14.5, 0)) - 9
            let tube = (ring * ring + (Double(z) - 5.5) * (Double(z) - 5.5)).squareRoot()
            return Self.ramp(3.5 - tube)
        }
        let mesh = try OccupancySurfaceExtractor.extract(OccupancyGrid(columns: 30, rows: 30, slices: 12, values: values))
        let report = Self.assertClosedManifold(mesh)
        XCTAssertEqual(report.shellCount, 1)
        XCTAssertEqual(Self.eulerCharacteristic(mesh), 0)
        let analytic = 2 * Double.pi * Double.pi * 9 * 3.5 * 3.5
        XCTAssertEqual(report.signedVolume, analytic, accuracy: analytic * 0.04)
    }

    func testRandomFieldsAlwaysGiveClosedConsistentManifolds() throws {
        for seed in 0..<24 {
            var random = SplitMix(seed: UInt64(seed))
            let columns = 1 + random.next(below: 11)
            let rows = 1 + random.next(below: 11)
            let slices = 1 + random.next(below: 11)
            let values = (0..<(columns * rows * slices)).map { _ -> UInt8 in
                let sample = random.next()
                switch seed % 4 {
                case 0: return UInt8(truncatingIfNeeded: sample)
                case 1: return sample & 1 == 0 ? 0 : 255
                case 2: return sample & 1 == 0 ? 127 : 128
                default: return sample % 3 == 0 ? UInt8(truncatingIfNeeded: sample >> 8) : 0
                }
            }
            guard values.contains(where: { $0 >= 128 }) else { continue }
            let grid = OccupancyGrid(
                columns: columns, rows: rows, slices: slices, values: values,
                transform: .scaled(spacing: SIMD3(0.3, 0.3, 0.3), origin: SIMD3(95, -110, 120))
            )
            let mesh = try OccupancySurfaceExtractor.extract(grid)
            let report = Self.assertClosedManifold(mesh, "seed \(seed)")
            XCTAssertGreaterThan(report.signedVolume, 0, "seed \(seed)")
        }
    }

    func testVerticesSitAtLinearCrossingAlongEachEdge() throws {
        // Samples step from 0 to 200 between x = 2 and x = 3, so the face
        // between them crosses at 2 + 127.5 / 200.
        let values = Self.field(6, 4, 4) { x, _, _ in x >= 3 ? 200 : 0 }
        let mesh = try OccupancySurfaceExtractor.extract(OccupancyGrid(columns: 6, rows: 4, slices: 4, values: values))
        _ = Self.assertClosedManifold(mesh)
        let expected = Float(2 + 127.5 / 200)
        let face = mesh.positions.filter { $0.x < 3 && (0...3).contains($0.y) && (0...3).contains($0.z) }
        XCTAssertFalse(face.isEmpty)
        XCTAssertTrue(face.allSatisfy { abs($0.x - expected) < 1e-6 })
        XCTAssertTrue(mesh.positions.allSatisfy { $0.x > -1 && $0.x < 6 && $0.y > -1 && $0.y < 4 && $0.z > -1 && $0.z < 4 })
    }

    func testAnisotropicRotatedTranslatedTransformMapsGridPositions() throws {
        let grid = Self.asymmetricBlob()
        let reference = try OccupancySurfaceExtractor.extract(grid)
        let angle = 0.7
        let spacing = SIMD3<Double>(0.312, 0.432, 0.5)
        let transform = GridToMeshTransform(
            xAxis: SIMD3(cos(angle), sin(angle), 0) * spacing.x,
            yAxis: SIMD3(-sin(angle), cos(angle), 0) * spacing.y,
            zAxis: SIMD3(0, 0, 1) * spacing.z,
            origin: SIMD3(10, -20, 30)
        )
        XCTAssertTrue(transform.isRightHanded)
        var moved = grid
        moved.transform = transform
        let mesh = try OccupancySurfaceExtractor.extract(moved)

        XCTAssertEqual(mesh.indices, reference.indices)
        XCTAssertEqual(mesh.vertexCount, reference.vertexCount)
        let largestError = zip(reference.positions, mesh.positions).map { gridPoint, position -> Float in
            let error = transform.apply(SIMD3<Double>(gridPoint)) - position
            return max(abs(error.x), abs(error.y), abs(error.z))
        }.max() ?? 0
        XCTAssertLessThan(largestError, 1e-4)
        let referenceVolume = reference.topologyReport().signedVolume
        let volume = Self.assertClosedManifold(mesh).signedVolume
        XCTAssertEqual(volume, referenceVolume * transform.determinant, accuracy: 1e-4 * volume)
    }

    func testMirroredTransformKeepsOutwardWinding() throws {
        var grid = Self.asymmetricBlob()
        let referenceVolume = try OccupancySurfaceExtractor.extract(grid).topologyReport().signedVolume
        grid.transform = .scaled(spacing: SIMD3(-0.3, 0.4, 0.5), origin: SIMD3(5, 5, 5))
        XCTAssertFalse(grid.transform.isRightHanded)
        let mirrored = try OccupancySurfaceExtractor.extract(grid)
        let report = Self.assertClosedManifold(mirrored)
        XCTAssertGreaterThan(report.signedVolume, 0)
        XCTAssertEqual(report.signedVolume, referenceVolume * 0.06, accuracy: 1e-4 * report.signedVolume)
    }

    func testOutputIsDeterministic() throws {
        let grid = Self.asymmetricBlob()
        XCTAssertEqual(try OccupancySurfaceExtractor.extract(grid), try OccupancySurfaceExtractor.extract(grid))
    }

    func testCancellationThrows() {
        XCTAssertThrowsError(try OccupancySurfaceExtractor.extract(Self.sphereGrid(size: 10, radius: 3), isCancelled: { true })) { error in
            XCTAssertTrue(error is CancellationError)
        }
    }

    func testTriangleLimitThrowsTooComplex() throws {
        let grid = Self.sphereGrid(size: 10, radius: 3)
        let count = try OccupancySurfaceExtractor.extract(grid).triangleCount
        XCTAssertEqual(try OccupancySurfaceExtractor.extract(grid, maximumTriangleCount: count).triangleCount, count)
        XCTAssertThrowsError(try OccupancySurfaceExtractor.extract(grid, maximumTriangleCount: count - 1)) { error in
            guard case SkullMeshBuildError.tooComplex(let maximum) = error else {
                return XCTFail("Unexpected error \(error)")
            }
            XCTAssertEqual(maximum, count - 1)
        }
    }

    func testInvalidAndEmptyInputsThrow() {
        let invalid = [
            OccupancyGrid(columns: 2, rows: 2, slices: 2, values: [255]),
            OccupancyGrid(columns: 0, rows: 2, slices: 2, values: []),
            OccupancyGrid(columns: -1, rows: -1, slices: 1, values: [255]),
            OccupancyGrid(columns: 1, rows: 1, slices: 1, values: [255],
                          transform: .scaled(spacing: SIMD3(1, .nan, 1), origin: .zero)),
            OccupancyGrid(columns: 1, rows: 1, slices: 1, values: [255],
                          transform: .scaled(spacing: SIMD3(1, 1, 1), origin: SIMD3(.infinity, 0, 0))),
            OccupancyGrid(columns: 1, rows: 1, slices: 1, values: [255],
                          transform: .scaled(spacing: SIMD3(1, 0, 1), origin: .zero)),
        ]
        for grid in invalid {
            XCTAssertThrowsError(try OccupancySurfaceExtractor.extract(grid)) { error in
                guard case SkullMeshBuildError.invalidVolume = error else {
                    return XCTFail("Unexpected error \(error)")
                }
            }
        }
        let empty = OccupancyGrid(columns: 3, rows: 2, slices: 2, values: [UInt8](repeating: 127, count: 12))
        XCTAssertThrowsError(try OccupancySurfaceExtractor.extract(empty)) { error in
            guard case SkullMeshBuildError.emptySurface = error else {
                return XCTFail("Unexpected error \(error)")
            }
        }
    }

    func testWorkingByteEstimateCoversPaddedPlanes() {
        let bytes = OccupancySurfaceExtractor.estimatedWorkingBytes(columns: 300, rows: 300, slices: 200)
        XCTAssertEqual(bytes, 302 * 302 * 68)
        XCTAssertEqual(
            OccupancySurfaceExtractor.estimatedWorkingBytes(columns: 300, rows: 300, slices: 1),
            bytes,
            "Working memory is per plane, independent of slice count"
        )
        XCTAssertNil(OccupancySurfaceExtractor.estimatedWorkingBytes(columns: 0, rows: 3, slices: 3))
        XCTAssertNil(OccupancySurfaceExtractor.estimatedWorkingBytes(columns: Int.max, rows: 2, slices: 2))
    }

    func testGridToMeshTransformBasics() {
        let transform = GridToMeshTransform.scaled(spacing: SIMD3(0.5, 2, 3), origin: SIMD3(1, 2, 3))
        XCTAssertEqual(transform.apply(SIMD3(2, 1, 1)), SIMD3<Float>(2, 4, 6))
        XCTAssertEqual(transform.determinant, 3, accuracy: 1e-12)
        XCTAssertTrue(transform.isRightHanded)
        XCTAssertTrue(transform.isFinite)
        XCTAssertEqual(GridToMeshTransform.identity.apply(SIMD3(1.5, -2, 7)), SIMD3<Float>(1.5, -2, 7))
        let swapped = GridToMeshTransform(xAxis: SIMD3(0, 1, 0), yAxis: SIMD3(1, 0, 0), zAxis: SIMD3(0, 0, 1), origin: .zero)
        XCTAssertFalse(swapped.isRightHanded)
    }

    // MARK: - Fixtures and checks

    private struct SplitMix {
        var state: UInt64

        init(seed: UInt64) { state = seed &+ 0x9E37_79B9_7F4A_7C15 }

        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var mixed = state
            mixed = (mixed ^ (mixed >> 30)) &* 0xBF58_476D_1CE4_E5B9
            mixed = (mixed ^ (mixed >> 27)) &* 0x94D0_49BB_1331_11EB
            return mixed ^ (mixed >> 31)
        }

        mutating func next(below bound: Int) -> Int { Int(next() % UInt64(bound)) }
    }

    private static func field(_ columns: Int, _ rows: Int, _ slices: Int, _ value: (Int, Int, Int) -> UInt8) -> [UInt8] {
        var values = [UInt8](repeating: 0, count: columns * rows * slices)
        for z in 0..<slices {
            for y in 0..<rows {
                for x in 0..<columns {
                    values[(z * rows + y) * columns + x] = value(x, y, z)
                }
            }
        }
        return values
    }

    private static func distance(_ x: Int, _ y: Int, _ z: Int, to centre: SIMD3<Double>) -> Double {
        let offset = SIMD3<Double>(Double(x), Double(y), Double(z)) - centre
        return (offset * offset).sum().squareRoot()
    }

    /// Occupancy from a signed distance (positive inside) with a one-cell ramp,
    /// the shape partial-volume fractions take along a smooth boundary.
    private static func ramp(_ signedDistance: Double) -> UInt8 {
        UInt8((127.5 + 127.5 * min(max(signedDistance, -1), 1)).rounded())
    }

    private static func sphereGrid(size: Int, radius: Double) -> OccupancyGrid {
        let centre = SIMD3<Double>(repeating: Double(size - 1) / 2)
        let values = field(size, size, size) { x, y, z in ramp(radius - distance(x, y, z, to: centre)) }
        return OccupancyGrid(columns: size, rows: size, slices: size, values: values)
    }

    private static func asymmetricBlob() -> OccupancyGrid {
        var grid = sphereGrid(size: 14, radius: 4.7)
        for index in stride(from: 0, to: grid.values.count, by: 7) {
            grid.values[index] /= 2
        }
        return grid
    }

    @discardableResult
    private static func assertClosedManifold(
        _ mesh: IndexedSurfaceMesh,
        _ message: String = "",
        file: StaticString = #filePath,
        line: UInt = #line
    ) -> SurfaceTopologyReport {
        XCTAssertTrue(mesh.hasValidIndices, message, file: file, line: line)
        XCTAssertTrue(mesh.hasFinitePositions, message, file: file, line: line)
        let report = mesh.topologyReport()
        XCTAssertEqual(report.boundaryEdgeCount, 0, message, file: file, line: line)
        XCTAssertEqual(report.nonManifoldEdgeCount, 0, message, file: file, line: line)
        XCTAssertEqual(report.inconsistentEdgeCount, 0, message, file: file, line: line)
        XCTAssertEqual(report.degenerateTriangleCount, 0, message, file: file, line: line)
        XCTAssertTrue(report.isClosedManifold, message, file: file, line: line)
        XCTAssertEqual(nonManifoldVertexCount(mesh), 0, message, file: file, line: line)
        return report
    }

    /// Vertices whose incident triangles do not form exactly one closed fan.
    /// Edge checks alone would miss two cones touching at a point.
    private static func nonManifoldVertexCount(_ mesh: IndexedSurfaceMesh) -> Int {
        var links = [[(UInt32, UInt32)]](repeating: [], count: mesh.vertexCount)
        for triangle in 0..<mesh.triangleCount {
            let corners = (0..<3).map { mesh.indices[triangle * 3 + $0] }
            for rotation in 0..<3 {
                links[Int(corners[rotation])].append((corners[(rotation + 1) % 3], corners[(rotation + 2) % 3]))
            }
        }
        var violations = 0
        for link in links where !link.isEmpty {
            var successor = [UInt32: UInt32]()
            for (from, to) in link { successor[from] = to }
            guard successor.count == link.count else {
                violations += 1
                continue
            }
            var current = link[0].0
            var steps = 0
            repeat {
                guard let next = successor[current] else { break }
                current = next
                steps += 1
            } while current != link[0].0 && steps <= link.count
            if steps != link.count || current != link[0].0 { violations += 1 }
        }
        return violations
    }

    private static func eulerCharacteristic(_ mesh: IndexedSurfaceMesh) -> Int {
        var edges = Set<UInt64>()
        for triangle in 0..<mesh.triangleCount {
            let (a, b, c) = mesh.triangle(triangle)
            for (from, to) in [(a, b), (b, c), (c, a)] {
                edges.insert(UInt64(min(from, to)) << 32 | UInt64(max(from, to)))
            }
        }
        return Set(mesh.indices).count - edges.count + mesh.triangleCount
    }

    private static func shellVolumes(_ mesh: IndexedSurfaceMesh) -> [Double] {
        let shells = mesh.shellLabels()
        var volumes = [Double](repeating: 0, count: shells.count)
        for triangle in 0..<mesh.triangleCount {
            let (a, b, c) = mesh.triangle(triangle)
            let pa = SIMD3<Double>(mesh.positions[a])
            let pb = SIMD3<Double>(mesh.positions[b])
            let pc = SIMD3<Double>(mesh.positions[c])
            volumes[Int(shells.labels[triangle])] += (pa * IndexedSurfaceMesh.cross(pb, pc)).sum() / 6
        }
        return volumes
    }
}
