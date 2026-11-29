// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation
import XCTest
@testable import DentalSurfaceKit

final class SurfaceSmootherTests: XCTestCase {
    func testStaircaseSphereBecomesSmoothWithoutShrinking() throws {
        let radius = 8.0
        let (sphere, center) = Self.staircaseSphere(radius: radius)
        let smooth = try SurfaceSmoother.windowedSinc(sphere)

        // Measured: 43.7° before, 3.8° after; volume −0.13%.
        let before = Self.meanRadialAngle(sphere, center: center)
        let after = Self.meanRadialAngle(smooth, center: center)
        XCTAssertGreaterThan(before, 40)
        XCTAssertLessThan(after, 6)
        XCTAssertLessThan(after, before / 7)

        let inputVolume = sphere.topologyReport().signedVolume
        let outputVolume = smooth.topologyReport().signedVolume
        XCTAssertEqual(outputVolume / inputVolume, 1, accuracy: 0.03)
        for position in smooth.positions {
            XCTAssertEqual(Self.length(SIMD3<Double>(position) - center), radius, accuracy: 0.5)
        }
    }

    func testFlatSlabKeepsItsThickness() throws {
        let width = 40, thickness = 4
        let slab = Self.staircaseMesh(size: SIMD3(width + 2, width + 2, thickness + 2)) { x, y, z in
            (1...width).contains(x) && (1...width).contains(y) && (1...thickness).contains(z)
        }
        let smooth = try SurfaceSmoother.windowedSinc(slab)

        // Measured: 4.0000 → 4.0014 across the middle of the plate.
        let middle = Double(width + 2) / 2, midplane = Double(thickness + 2) / 2
        var top: [Double] = [], bottom: [Double] = []
        for position in smooth.positions
        where abs(Double(position.x) - middle) <= 4 && abs(Double(position.y) - middle) <= 4 {
            if Double(position.z) > midplane { top.append(Double(position.z)) } else { bottom.append(Double(position.z)) }
        }
        XCTAssertFalse(top.isEmpty)
        XCTAssertFalse(bottom.isEmpty)
        let topMean = top.reduce(0, +) / Double(top.count)
        let bottomMean = bottom.reduce(0, +) / Double(bottom.count)
        XCTAssertEqual(topMean - bottomMean, Double(thickness), accuracy: 0.02)
        for z in top { XCTAssertEqual(z, topMean, accuracy: 0.02) }
        for z in bottom { XCTAssertEqual(z, bottomMean, accuracy: 0.02) }
    }

    func testTopologyIsUnchangedAndStaysClosedManifold() throws {
        let (sphere, _) = Self.staircaseSphere(radius: 6)
        let input = sphere.topologyReport()
        XCTAssertTrue(input.isClosedManifold)
        let smooth = try SurfaceSmoother.windowedSinc(sphere)
        XCTAssertEqual(smooth.indices, sphere.indices)
        XCTAssertEqual(smooth.vertexCount, sphere.vertexCount)
        XCTAssertTrue(smooth.hasFinitePositions)
        let output = smooth.topologyReport()
        XCTAssertTrue(output.isClosedManifold)
        XCTAssertEqual(output.shellCount, 1)
        XCTAssertGreaterThan(output.signedVolume, 0)
        XCTAssertNotEqual(smooth.positions, sphere.positions)
    }

    func testMaximumDisplacementIsHonoured() throws {
        let (sphere, _) = Self.staircaseSphere(radius: 8)
        let limit: Float = 0.2
        let free = try SurfaceSmoother.windowedSinc(sphere)
        let clamped = try SurfaceSmoother.windowedSinc(sphere, parameters: .init(maximumDisplacement: limit))
        // Coordinates stay below 20 here, so Float rounding is under 1e-5.
        let tolerance = 1e-5
        var clampedCount = 0, untouchedCount = 0
        for vertex in sphere.positions.indices {
            let input = SIMD3<Double>(sphere.positions[vertex])
            let freeDisplacement = SIMD3<Double>(free.positions[vertex]) - input
            let clampedDisplacement = SIMD3<Double>(clamped.positions[vertex]) - input
            let freeLength = Self.length(freeDisplacement)
            let clampedLength = Self.length(clampedDisplacement)
            XCTAssertLessThanOrEqual(clampedLength, Double(limit) + tolerance)
            if freeLength < Double(limit) - tolerance {
                XCTAssertEqual(clamped.positions[vertex], free.positions[vertex])
                untouchedCount += 1
            } else if freeLength > Double(limit) + tolerance {
                XCTAssertEqual(clampedLength, Double(limit), accuracy: tolerance)
                let cosine = (freeDisplacement * clampedDisplacement).sum() / (freeLength * clampedLength)
                XCTAssertGreaterThan(cosine, 0.9999)
                clampedCount += 1
            }
        }
        XCTAssertGreaterThan(clampedCount, 0)
        XCTAssertGreaterThan(untouchedCount, 0)

        let pinned = try SurfaceSmoother.windowedSinc(sphere, parameters: .init(maximumDisplacement: 0))
        XCTAssertEqual(pinned, sphere)
        let unbounded = try SurfaceSmoother.windowedSinc(sphere, parameters: .init(maximumDisplacement: .infinity))
        XCTAssertEqual(unbounded, free)
    }

    func testDisabledParametersLeaveTheMeshUnchanged() throws {
        let (sphere, _) = Self.staircaseSphere(radius: 4)
        // Slicer skips smoothing at factor 0 (pass band 1); VTK passes data
        // through at zero iterations.
        let identities: [SurfaceSmoother.Parameters] = [
            .init(passBand: 1), .init(passBand: 1.5), .init(passBand: 0), .init(passBand: -0.1),
            .init(passBand: .nan), .init(iterations: 0), .init(iterations: -3),
        ]
        for parameters in identities {
            XCTAssertEqual(try SurfaceSmoother.windowedSinc(sphere, parameters: parameters), sphere, "\(parameters)")
        }
        XCTAssertEqual(try SurfaceSmoother.windowedSinc(IndexedSurfaceMesh()), IndexedSurfaceMesh())

        let outOfRange = IndexedSurfaceMesh(positions: [.zero, .one], indices: [0, 1, 2])
        XCTAssertThrowsError(try SurfaceSmoother.windowedSinc(outOfRange)) { error in
            guard case .invalidVolume = error as? SkullMeshBuildError else { return XCTFail("\(error)") }
        }
        var notFinite = sphere
        notFinite.positions[0].x = .nan
        XCTAssertThrowsError(try SurfaceSmoother.windowedSinc(notFinite))
    }

    func testOpenAndNonManifoldVerticesStayFixed() throws {
        var mesh = Self.staircaseSphere(radius: 6).mesh
        // Open one quad: its four corners become boundary vertices.
        let quad = Set(mesh.indices[0..<6])
        mesh.indices.removeFirst(6)
        // Hang a flap on another edge: that edge now has three triangles.
        let (a, b, _) = mesh.triangle(mesh.triangleCount / 2)
        mesh.positions.append((mesh.positions[a] + mesh.positions[b]) / 2 + SIMD3(0.3, 0.3, 0.3))
        mesh.indices += [UInt32(a), UInt32(b), UInt32(mesh.positions.count - 1)]
        let report = mesh.topologyReport()
        XCTAssertEqual(report.boundaryEdgeCount, 6)
        XCTAssertEqual(report.nonManifoldEdgeCount, 1)

        let smooth = try SurfaceSmoother.windowedSinc(mesh)
        let fixed = quad.union([UInt32(a), UInt32(b), UInt32(mesh.positions.count - 1)])
        for vertex in fixed {
            XCTAssertEqual(smooth.positions[Int(vertex)], mesh.positions[Int(vertex)])
        }
        let moved = mesh.positions.indices.filter { smooth.positions[$0] != mesh.positions[$0] }
        XCTAssertGreaterThan(moved.count, (mesh.vertexCount - fixed.count) * 9 / 10)
    }

    func testOutputIsDeterministicAndTranslationInvariant() throws {
        let (sphere, _) = Self.staircaseSphere(radius: 6)
        let first = try SurfaceSmoother.windowedSinc(sphere)
        let second = try SurfaceSmoother.windowedSinc(sphere, isCancelled: { false })
        XCTAssertEqual(first, second)

        let offset = SIMD3<Float>(120, -80, 45)
        let moved = IndexedSurfaceMesh(positions: sphere.positions.map { $0 + offset }, indices: sphere.indices)
        let movedSmooth = try SurfaceSmoother.windowedSinc(moved)
        for vertex in sphere.positions.indices {
            let difference = SIMD3<Double>(movedSmooth.positions[vertex] - offset) - SIMD3<Double>(first.positions[vertex])
            XCTAssertLessThan(Self.length(difference), 1e-4)
        }
    }

    func testCancellationStopsTheFilter() throws {
        let (sphere, _) = Self.staircaseSphere(radius: 4)
        XCTAssertThrowsError(try SurfaceSmoother.windowedSinc(sphere, isCancelled: { true })) { error in
            XCTAssertTrue(error is CancellationError)
        }

        let counter = CallCounter()
        _ = try SurfaceSmoother.windowedSinc(sphere, isCancelled: { counter.increment() < 0 })
        XCTAssertGreaterThanOrEqual(counter.count, SurfaceSmoother.Parameters.standard.iterations)

        let late = CallCounter()
        XCTAssertThrowsError(try SurfaceSmoother.windowedSinc(sphere, isCancelled: { late.increment() >= 20 })) { error in
            XCTAssertTrue(error is CancellationError)
        }
        XCTAssertEqual(late.count, 21)
    }

    /// A tube 1.5 voxels in radius meshed at half-voxel edges, as marching
    /// tetrahedra produce. The pass band is relative to the edge length: the
    /// same tube with whole-voxel edges loses about 60% (see the type's notes).
    func testThinTubeKeepsItsVolume() throws {
        let radius = 1.5
        let start = SIMD3<Double>(4, 4, 4), end = SIMD3<Double>(36, 22, 16)
        let axisLength = Self.length(end - start)
        let direction = (end - start) / axisLength
        let tube = Self.staircaseMesh(size: SIMD3(40, 26, 20), subdivisions: 2) { x, y, z in
            let point = SIMD3<Double>(Double(x) + 0.5, Double(y) + 0.5, Double(z) + 0.5) - start
            let along = (point * direction).sum()
            guard along >= 0, along <= axisLength else { return false }
            return Self.length(point - along * direction) < radius
        }
        let input = tube.topologyReport()
        XCTAssertTrue(input.isClosedManifold)
        let smooth = try SurfaceSmoother.windowedSinc(tube)
        let output = smooth.topologyReport()
        // Measured: −3.6%.
        XCTAssertEqual(output.signedVolume / input.signedVolume, 1, accuracy: 0.10)
        XCTAssertTrue(output.isClosedManifold)
    }

    func testCoefficientsMatchVTK() throws {
        // Reference values from an independent port of VTK's coefficient code.
        let slicerDefault = try XCTUnwrap(SurfaceSmoother.filterCoefficients(passBand: 0.01, order: 40))
        XCTAssertEqual(slicerDefault.count, 41)
        XCTAssertEqual(slicerDefault.reduce(0, +), 0.9999965091222988, accuracy: 1e-12)
        XCTAssertEqual(Self.gain(slicerDefault, at: 0.01), 0.9990265514129968, accuracy: 1e-12)
        XCTAssertEqual(Self.gain(slicerDefault, at: 0.2), 0.08952827350693346, accuracy: 1e-9)
        XCTAssertEqual(Self.gain(slicerDefault, at: 2), 0, accuracy: 1e-5)

        let vtkDefault = try XCTUnwrap(SurfaceSmoother.filterCoefficients(passBand: 0.1, order: 20))
        XCTAssertEqual(vtkDefault.reduce(0, +), 1.0000019872314412, accuracy: 1e-12)
        XCTAssertEqual(Self.gain(vtkDefault, at: 0.1), 1, accuracy: 1e-3)

        // VTK's σ search diverges here; smoothing with it would explode.
        XCTAssertNil(SurfaceSmoother.filterCoefficients(passBand: 0.9, order: 2))
        let (sphere, _) = Self.staircaseSphere(radius: 4)
        XCTAssertEqual(try SurfaceSmoother.windowedSinc(sphere, parameters: .init(passBand: 0.9, iterations: 2)), sphere)
        XCTAssertNotNil(SurfaceSmoother.filterCoefficients(passBand: 0.9, order: 1))
    }
}

private extension SurfaceSmootherTests {
    /// Blocky closed surface of a voxel set: each exposed voxel face becomes
    /// `subdivisions²` quads of two triangles, with corners shared through
    /// their lattice coordinates and outward winding.
    static func staircaseMesh(
        size: SIMD3<Int>,
        subdivisions: Int = 1,
        inside: (Int, Int, Int) -> Bool
    ) -> IndexedSurfaceMesh {
        func filled(_ voxel: SIMD3<Int>) -> Bool {
            all(voxel .>= .zero) && all(voxel .< size) && inside(voxel.x, voxel.y, voxel.z)
        }
        var cornerIndex: [SIMD3<Int>: UInt32] = [:]
        var mesh = IndexedSurfaceMesh()
        func corner(_ point: SIMD3<Int>) -> UInt32 {
            if let index = cornerIndex[point] { return index }
            let index = UInt32(mesh.positions.count)
            cornerIndex[point] = index
            mesh.positions.append(SIMD3<Float>(point) / Float(subdivisions))
            return index
        }
        let axes = [SIMD3<Int>(1, 0, 0), SIMD3<Int>(0, 1, 0), SIMD3<Int>(0, 0, 1)]
        for z in 0..<size.z {
            for y in 0..<size.y {
                for x in 0..<size.x where filled(SIMD3(x, y, z)) {
                    let voxel = SIMD3(x, y, z)
                    for axis in 0..<3 {
                        let u = axes[(axis + 1) % 3], w = axes[(axis + 2) % 3]
                        for outward in [axes[axis], axes[axis] &* -1] where !filled(voxel &+ outward) {
                            let positive = outward == axes[axis]
                            let base = (voxel &+ (positive ? outward : .zero)) &* subdivisions
                            for i in 0..<subdivisions {
                                for j in 0..<subdivisions {
                                    let origin = base &+ u &* i &+ w &* j
                                    // e_u × e_w = e_axis, so this order faces +axis.
                                    var quad = [corner(origin), corner(origin &+ u), corner(origin &+ u &+ w), corner(origin &+ w)]
                                    if !positive { quad.reverse() }
                                    mesh.indices += [quad[0], quad[1], quad[2], quad[0], quad[2], quad[3]]
                                }
                            }
                        }
                    }
                }
            }
        }
        return mesh
    }

    static func staircaseSphere(radius: Double) -> (mesh: IndexedSurfaceMesh, center: SIMD3<Double>) {
        let size = Int((2 * radius).rounded(.up)) + 3
        let center = SIMD3<Double>(repeating: Double(size) / 2)
        let mesh = staircaseMesh(size: SIMD3(repeating: size)) { x, y, z in
            Self.length(SIMD3<Double>(Double(x), Double(y), Double(z)) + 0.5 - center) < radius
        }
        return (mesh, center)
    }

    /// Area-weighted mean angle, in degrees, between face normals and the
    /// radial direction: about 45° for a staircase, zero for a true sphere.
    static func meanRadialAngle(_ mesh: IndexedSurfaceMesh, center: SIMD3<Double>) -> Double {
        var weighted = 0.0, totalArea = 0.0
        for triangle in 0..<mesh.triangleCount {
            let (a, b, c) = mesh.triangle(triangle)
            let pa = SIMD3<Double>(mesh.positions[a])
            let pb = SIMD3<Double>(mesh.positions[b])
            let pc = SIMD3<Double>(mesh.positions[c])
            let normal = IndexedSurfaceMesh.cross(pb - pa, pc - pa)
            let area = Self.length(normal)
            guard area > 0 else { continue }
            let radial = (pa + pb + pc) / 3 - center
            let cosine = (normal * radial).sum() / (area * Self.length(radial))
            weighted += acos(min(1, max(-1, cosine))) * area
            totalArea += area
        }
        return weighted / totalArea * 180 / .pi
    }

    /// The filter's response at umbrella-operator frequency `k`.
    static func gain(_ coefficients: [Double], at k: Double) -> Double {
        let theta = acos(1 - 0.5 * k)
        return coefficients.enumerated().reduce(0) { $0 + $1.element * cos(Double($1.offset) * theta) }
    }

    static func length(_ vector: SIMD3<Double>) -> Double {
        (vector * vector).sum().squareRoot()
    }
}

private final class CallCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var value = 0

    var count: Int {
        lock.withLock { value }
    }

    /// Returns how many calls came before this one.
    func increment() -> Int {
        lock.withLock {
            defer { value += 1 }
            return value
        }
    }
}
