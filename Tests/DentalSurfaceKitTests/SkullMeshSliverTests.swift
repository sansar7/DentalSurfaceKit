// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import XCTest
import simd
@testable import DentalSurfaceKit

/// Exact voxels keeps near-degenerate slivers. A sample a hair above or below
/// the threshold puts several crossings within a micrometre of one lattice
/// point; the triangle joining them has almost no area but three distinct
/// corners, and dropping it opened a crack its neighbours could not close.
final class SkullMeshSliverTests: XCTestCase {
    // Stored values with slope 1 and intercept 0, so modality equals stored.
    private static let bone: UInt16 = 1_500
    private static let background: UInt16 = 0
    private static let threshold = 500.75
    /// Inside by 0.25: crossings land about 5e-4 of an edge from the sample.
    private static let barelyInside: UInt16 = 501
    /// Outside by 0.75: crossings land about 7.5e-4 of an edge from it.
    private static let barelyOutside: UInt16 = 500

    func testSliversAreKeptSoAnOpenSheetEndsOnlyOnTheVolumeFaces() throws {
        // A bone slab across the whole volume: its top is a sheet the volume
        // faces cut open. Barely-inside samples on its top layer and
        // barely-outside samples just above it scatter slivers over it.
        let columns = 20, rows = 18, slices = 16
        let spacing = VoxelSpacing(row: 0.4, column: 0.35, slice: 0.45)
        let volume = Self.makeVolume(columns: columns, rows: rows, slices: slices, spacing: spacing) { x, y, z in
            switch z {
            case ..<5: return Self.bone
            case 5: return x % 3 == 1 && y % 3 == 1 ? Self.barelyInside : Self.bone
            case 6: return x % 4 == 2 && y % 3 == 0 ? Self.barelyOutside : Self.background
            default: return Self.background
            }
        }
        let halfExtent = SIMD3<Float>(
            Float(Double(columns - 1) * spacing.column / 2),
            Float(Double(slices - 1) * spacing.slice / 2),
            Float(Double(rows - 1) * spacing.row / 2)
        )
        for subdivisions in [1, 2] {
            let mesh = try Self.build(volume, subdivisions: subdivisions)
            XCTAssertGreaterThan(Self.sliverCount(mesh), 0,
                                 "subdivisions \(subdivisions): the fixture must hold slivers the former area cut dropped")

            // These crossings sit at least 1e-4 mm apart, so the offset merges
            // none; it moves the sheet and its faces together. The lens test
            // below is the one whose offset merges corners.
            for offset in [SIMD3<Float>.zero, SIMD3<Float>(17.25, -3.5, 99.125)] {
                let placed = offset == .zero ? mesh : try Self.build(volume, subdivisions: subdivisions, offset: offset)
                let label = "subdivisions \(subdivisions), offset \(offset)"
                XCTAssertEqual(Self.coincidentCornerCount(placed), 0, label)
                let welded = Self.welded(placed)
                let topology = welded.topologyReport()
                XCTAssertEqual(topology.nonManifoldEdgeCount, 0, label)
                XCTAssertEqual(topology.inconsistentEdgeCount, 0, label)
                let boundary = Self.boundaryEdges(welded)
                XCTAssertGreaterThan(boundary.count, 0, "\(label): the sheet must reach the volume faces")
                let interior = boundary.filter { edge in
                    !Self.liesOnVolumeFace(welded.positions[edge.0], welded.positions[edge.1],
                                           halfExtent: halfExtent, offset: offset)
                }
                XCTAssertEqual(interior.count, 0, "\(label): boundary edges inside the volume are cracks")
            }
        }
    }

    func testClosedBlobWithNearThresholdSamplesWeldsClosedAndConsistentlyWound() throws {
        for slope in [1.0, -1.0] {
            let volume = Self.nearThresholdBlob(slope: slope)
            for subdivisions in [1, 2] {
                let label = "slope \(slope), subdivisions \(subdivisions)"
                let mesh = try Self.build(volume, subdivisions: subdivisions)
                XCTAssertGreaterThan(Self.sliverCount(mesh), 0, "\(label): the fixture must hold slivers")
                XCTAssertEqual(Self.coincidentCornerCount(mesh), 0, label)

                // Each undirected edge is used exactly twice, once in each
                // direction, and the surface faces out.
                let welded = Self.welded(mesh)
                let topology = welded.topologyReport()
                XCTAssertEqual(topology.boundaryEdgeCount, 0, label)
                XCTAssertEqual(topology.nonManifoldEdgeCount, 0, label)
                XCTAssertEqual(topology.inconsistentEdgeCount, 0, label)
                XCTAssertEqual(topology.shellCount, 1, label)
                XCTAssertGreaterThan(topology.signedVolume, 0, label)
                // The inside voxels are exactly those of a ball, so the
                // surface is a sphere: V - E + F = 2.
                let edges = Set(welded.indices.indices.map { corner -> UInt64 in
                    let triangle = corner / 3, local = corner % 3
                    let from = UInt64(welded.indices[corner])
                    let to = UInt64(welded.indices[triangle * 3 + (local + 1) % 3])
                    return min(from, to) << 32 | max(from, to)
                })
                XCTAssertEqual(welded.vertexCount - edges.count + welded.triangleCount, 2, label)

                XCTAssertTrue(mesh.normals.allSatisfy { normal in
                    normal.x.isFinite && normal.y.isFinite && normal.z.isFinite
                        && abs(simd_length(normal) - 1) < 0.001
                }, "\(label): every shading normal, slivers included, must be a unit vector")
            }
        }
    }

    func testCollinearAndRoundingSliversAreWoundLikeTheirNeighbours() throws {
        // A lens, thin along X, whose rim samples on the centre column sit
        // 2^-14 above the threshold. Their crossings move by less than 1e-7 mm:
        // along X, where that column's coordinate is exactly zero, the move
        // survives; along the other axes it mostly rounds back onto the
        // lattice. Corners that differ only in X are collinear, so the
        // triangle's cross product is zero; the rest point where rounding
        // sends them. Neither can say which way the triangle faces.
        let threshold = 501 - 1.0 / 16_384
        let columns = 21, rows = 23, slices = 21
        let spacing = VoxelSpacing(row: 0.5, column: 0.5, slice: 0.5)
        func inLens(_ x: Int, _ y: Int, _ z: Int) -> Bool {
            let p = SIMD3(Double(x - 10) / 1.5, Double(y - 11) / 8, Double(z - 10) / 8)
            return simd_length_squared(p) < 1
        }
        let volume = Self.makeVolume(columns: columns, rows: rows, slices: slices, spacing: spacing) { x, y, z in
            // Varied outside values give each crossing its own distance.
            guard inLens(x, y, z) else { return UInt16(20 + (x * 37 + y * 11 + z * 5) % 150) }
            let rim = [(0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0)].contains { d in
                !inLens(x + d.0, y + d.1, z + d.2)
            }
            return x == 10 && rim ? Self.barelyInside : Self.bone
        }
        let offset = SIMD3<Float>(17.25, -3.5, 99.125)
        for subdivisions in [1, 2] {
            let label = "subdivisions \(subdivisions)"
            let mesh = try Self.build(volume, subdivisions: subdivisions, threshold: threshold)
            let vertices = mesh.vertices
            let collinear = stride(from: 0, to: vertices.count, by: 3).filter { base in
                let a = vertices[base], b = vertices[base + 1], c = vertices[base + 2]
                return a != b && b != c && c != a && IndexedSurfaceMesh.cross(b - a, c - a) == .zero
            }.count
            XCTAssertGreaterThan(collinear, 0, "\(label): the fixture must hold collinear slivers")

            // Near x = 17 and z = 99 a Float step is 2e-6 and 8e-6 mm, so a
            // crop offset rounds some of these crossings onto one position.
            // The builder must look for coincident corners after adding it;
            // a check made before would keep those collapsed triangles.
            let placed = try Self.build(volume, subdivisions: subdivisions, offset: offset, threshold: threshold)
            XCTAssertLessThan(placed.triangleCount, mesh.triangleCount,
                              "\(label): the offset must merge corners the unshifted build keeps apart")

            for (built, builtLabel) in [(mesh, label), (placed, "\(label), offset \(offset)")] {
                XCTAssertEqual(Self.coincidentCornerCount(built), 0, builtLabel)
                // Distinct crossings can round onto one position here, so welding
                // may pinch a few edges together. Consistent winding still uses
                // every welded edge as often in one direction as in the other.
                let welded = Self.welded(built)
                XCTAssertEqual(Self.unbalancedEdgeCount(welded), 0, builtLabel)
                let topology = welded.topologyReport()
                XCTAssertEqual(topology.boundaryEdgeCount, 0, builtLabel)
                XCTAssertGreaterThan(topology.signedVolume, 0, builtLabel)
                XCTAssertTrue(built.normals.allSatisfy { abs(simd_length($0) - 1) < 0.001 }, builtLabel)
            }
        }
    }

    func testNegativeSpacingStillWindsOutward() throws {
        // The loader refuses negative spacings, but the winding table must
        // not depend on that: one or three negative axes mirror the frame.
        for spacing in [
            VoxelSpacing(row: 0.5, column: -0.5, slice: 0.5),
            VoxelSpacing(row: -0.5, column: 0.5, slice: -0.5),
            VoxelSpacing(row: -0.5, column: -0.5, slice: -0.5)
        ] {
            let mesh = try Self.build(Self.nearThresholdBlob(slope: 1, spacing: spacing), subdivisions: 2)
            let topology = Self.welded(mesh).topologyReport()
            XCTAssertEqual(topology.boundaryEdgeCount, 0, "\(spacing)")
            XCTAssertEqual(topology.inconsistentEdgeCount, 0, "\(spacing)")
            XCTAssertGreaterThan(topology.signedVolume, 0, "\(spacing)")
        }
    }

    func testCountingAndWritingPassesKeepTheSameSlivers() throws {
        let volume = Self.nearThresholdBlob(slope: 1)
        for subdivisions in [1, 2] {
            let serial = try Self.build(volume, subdivisions: subdivisions, workers: 1)
            let parallel = try Self.build(volume, subdivisions: subdivisions, workers: 3)
            XCTAssertGreaterThan(Self.sliverCount(serial), 0)
            XCTAssertEqual(serial.vertexCount % 3, 0)
            XCTAssertEqual(serial.vertexData.count, serial.vertexCount * SkullMesh.bytesPerVector)
            XCTAssertEqual(serial.normalData.count, serial.vertexCount * SkullMesh.bytesPerVector)
            XCTAssertEqual(serial.vertexData, parallel.vertexData)
            XCTAssertEqual(serial.normalData, parallel.normalData)

            // The writing pass refuses any span that differs from its count,
            // so a build capped at exactly the written triangles succeeds and
            // one triangle fewer is refused by the counting pass.
            let count = serial.triangleCount
            let capped = try Self.build(volume, subdivisions: subdivisions, workers: 3, maximumTriangles: count)
            XCTAssertEqual(capped.vertexData, serial.vertexData)
            XCTAssertThrowsError(try Self.build(volume, subdivisions: subdivisions, workers: 3,
                                                maximumTriangles: count - 1)) { error in
                guard case SkullMeshBuildError.tooComplex(let maximum) = error else {
                    return XCTFail("Unexpected error: \(error)")
                }
                XCTAssertEqual(maximum, count - 1)
            }
        }
    }

    // MARK: - Fixtures

    /// A ball of bone whose rim samples are, in a fixed pattern, barely inside
    /// or barely outside the threshold. The inside set is exactly the ball's.
    private static func nearThresholdBlob(
        slope: Double,
        spacing: VoxelSpacing = VoxelSpacing(row: 0.5, column: 0.5, slice: 0.5)
    ) -> DICOMVolume {
        let columns = 26, rows = 24, slices = 22
        let centre = SIMD3<Double>(12.3, 11.6, 10.4)
        func inBall(_ x: Int, _ y: Int, _ z: Int) -> Bool {
            simd_distance(SIMD3(Double(x), Double(y), Double(z)), centre) < 8.2
        }
        func touchesOtherSide(_ x: Int, _ y: Int, _ z: Int) -> Bool {
            let inside = inBall(x, y, z)
            return [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)].contains { d in
                inBall(x + d.0, y + d.1, z + d.2) != inside
            }
        }
        return makeVolume(columns: columns, rows: rows, slices: slices, spacing: spacing, slope: slope) { x, y, z in
            let pattern = (x * 7 + y * 13 + z * 5) % 3
            if inBall(x, y, z) {
                return touchesOtherSide(x, y, z) && pattern == 0 ? barelyInside : bone
            }
            return touchesOtherSide(x, y, z) && pattern == 1 ? barelyOutside : background
        }
    }

    /// `value` gives the modality value; a slope of -1 stores it reversed
    /// about 3,000 so the dense side holds the lower stored values.
    private static func makeVolume(
        columns: Int,
        rows: Int,
        slices: Int,
        spacing: VoxelSpacing,
        slope: Double = 1,
        value: (Int, Int, Int) -> UInt16
    ) -> DICOMVolume {
        let intercept = slope < 0 ? 3_000.0 : 0
        var voxels = [UInt16](repeating: 0, count: columns * rows * slices)
        for z in 0..<slices {
            for y in 0..<rows {
                for x in 0..<columns {
                    let modality = Double(value(x, y, z))
                    voxels[(z * rows + y) * columns + x] = UInt16((modality - intercept) / slope)
                }
            }
        }
        return DICOMVolume(
            voxels: voxels,
            info: DICOMSeriesInfo(
                identity: StudyIdentity(),
                columns: columns,
                rows: rows,
                slices: slices,
                spacing: spacing,
                orientation: .standardAxial,
                modality: "CT",
                sourceFileCount: slices,
                ignoredFileCount: 0,
                photometricInterpretation: "MONOCHROME2",
                bitsStored: 16,
                isSigned: false,
                rescaleSlope: slope,
                rescaleIntercept: intercept,
                valueSlope: slope,
                valueIntercept: intercept,
                defaultWindowCenter: 500,
                defaultWindowWidth: 3_000,
                valueMinimum: 0,
                valueMaximum: 3_000
            )
        )
    }

    private static func build(
        _ volume: DICOMVolume,
        subdivisions: Int,
        workers: Int = 2,
        offset: SIMD3<Float> = .zero,
        maximumTriangles: Int = 10_000_000,
        threshold: Double = SkullMeshSliverTests.threshold
    ) throws -> SkullMesh {
        try SkullMeshBuilder.makeMesh(
            volume: volume, threshold: threshold,
            targetLongestDimension: max(volume.columns, volume.rows, volume.slices),
            maximumTriangleCount: maximumTriangles, detail: .maximum, subdivisions: subdivisions,
            maximumWorkerCount: workers, positionOffset: offset, isCancelled: { false }
        )
    }

    // MARK: - Mesh checks

    /// Triangles with distinct corners whose cross product the builder's
    /// normalisation treats as zero: the ones the former area cut dropped.
    private static func sliverCount(_ mesh: SkullMesh) -> Int {
        let vertices = mesh.vertices
        return stride(from: 0, to: vertices.count, by: 3).filter { base in
            let a = vertices[base], b = vertices[base + 1], c = vertices[base + 2]
            guard a != b, b != c, c != a else { return false }
            let product = IndexedSurfaceMesh.cross(b - a, c - a)
            return (product * product).sum().squareRoot() <= 0.000_001
        }.count
    }

    private static func coincidentCornerCount(_ mesh: SkullMesh) -> Int {
        let vertices = mesh.vertices
        return stride(from: 0, to: vertices.count, by: 3).filter { base in
            let a = vertices[base], b = vertices[base + 1], c = vertices[base + 2]
            return a == b || b == c || c == a
        }.count
    }

    /// Welds a soup by exact position, as an STL reader does.
    private static func welded(_ mesh: SkullMesh) -> IndexedSurfaceMesh {
        var lookup: [SIMD3<Float>: UInt32] = [:]
        var positions: [SIMD3<Float>] = []
        var indices: [UInt32] = []
        for position in mesh.vertices {
            if let index = lookup[position] {
                indices.append(index)
            } else {
                let index = UInt32(positions.count)
                lookup[position] = index
                positions.append(position)
                indices.append(index)
            }
        }
        return IndexedSurfaceMesh(positions: positions, indices: indices)
    }

    /// Undirected edges not used equally often in each direction.
    private static func unbalancedEdgeCount(_ mesh: IndexedSurfaceMesh) -> Int {
        var balance: [SIMD2<UInt32>: Int] = [:]
        for triangle in 0..<mesh.triangleCount {
            let (a, b, c) = mesh.triangle(triangle)
            for (from, to) in [(a, b), (b, c), (c, a)] {
                balance[SIMD2(UInt32(min(from, to)), UInt32(max(from, to))), default: 0] += from < to ? 1 : -1
            }
        }
        return balance.values.filter { $0 != 0 }.count
    }

    /// Undirected edges used by exactly one triangle.
    private static func boundaryEdges(_ mesh: IndexedSurfaceMesh) -> [(Int, Int)] {
        var uses: [SIMD2<UInt32>: Int] = [:]
        for triangle in 0..<mesh.triangleCount {
            let (a, b, c) = mesh.triangle(triangle)
            for (from, to) in [(a, b), (b, c), (c, a)] {
                uses[SIMD2(UInt32(min(from, to)), UInt32(max(from, to))), default: 0] += 1
            }
        }
        return uses.filter { $0.value == 1 }.map { (Int($0.key.x), Int($0.key.y)) }
    }

    /// Both ends on one face of the sampled box, in the mesh frame.
    private static func liesOnVolumeFace(
        _ first: SIMD3<Float>, _ second: SIMD3<Float>, halfExtent: SIMD3<Float>, offset: SIMD3<Float>
    ) -> Bool {
        let tolerance: Float = 0.000_1
        for axis in 0..<3 {
            for side: Float in [-1, 1] {
                let plane = side * halfExtent[axis] + offset[axis]
                if abs(first[axis] - plane) <= tolerance, abs(second[axis] - plane) <= tolerance {
                    return true
                }
            }
        }
        return false
    }
}
