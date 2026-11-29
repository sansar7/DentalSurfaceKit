// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation
import XCTest
@testable import DentalSurfaceKit

final class IndexedSurfaceMeshTests: XCTestCase {
    func testCancellableNormalsPreserveAreaWeightingAndFallbackExactly() throws {
        let mesh = IndexedSurfaceMesh(
            positions: [.zero, SIMD3(3, 0, 0), SIMD3(0, 2, 0), SIMD3(0, 0, 4), SIMD3(9, 9, 9)],
            indices: [0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2, 0, 0, 1]
        )
        var sums = [SIMD3<Double>](repeating: .zero, count: mesh.vertexCount)
        for triangle in 0..<mesh.triangleCount {
            let (a, b, c) = mesh.triangle(triangle)
            let pa = SIMD3<Double>(mesh.positions[a])
            let normal = IndexedSurfaceMesh.cross(SIMD3<Double>(mesh.positions[b]) - pa,
                                                   SIMD3<Double>(mesh.positions[c]) - pa)
            sums[a] += normal; sums[b] += normal; sums[c] += normal
        }
        let reference = sums.map { sum -> SIMD3<Float> in
            let length = (sum * sum).sum().squareRoot()
            return length.isFinite && length > 0 ? SIMD3<Float>(sum / length) : SIMD3(0, 0, 1)
        }
        XCTAssertEqual(try mesh.vertexNormals(isCancelled: { false }), reference)
        XCTAssertEqual(mesh.vertexNormals(), reference)
        XCTAssertEqual(reference.last, SIMD3(0, 0, 1))

        let soup = mesh.soupMesh(isCancelled: { false })
        XCTAssertEqual(soup.vertexCount, mesh.indices.count)
        for corner in mesh.indices.indices {
            let vertex = Int(mesh.indices[corner])
            for axis in 0..<3 {
                let offset = (corner * 3 + axis) * MemoryLayout<Float>.stride
                XCTAssertEqual(soup.vertexData.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: offset, as: Float.self) },
                               mesh.positions[vertex][axis])
                XCTAssertEqual(soup.normalData.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: offset, as: Float.self) },
                               reference[vertex][axis])
            }
        }
    }

    func testAlreadyCancelledConversionReturnsNoGeometry() {
        let mesh = Self.repeatedTriangles(100_000)
        XCTAssertThrowsError(try mesh.vertexNormals(isCancelled: { true })) { error in
            XCTAssertTrue(error is CancellationError)
        }
        let soup = mesh.soupMesh(isCancelled: { true })
        Self.assertEmpty(soup)
    }

    func testCancellationDuringNormalAccumulationStopsBeforePacking() {
        let mesh = Self.repeatedTriangles(100_000)
        let cancellation = CancellationProbe(cancelAt: 3)
        let soup = mesh.soupMesh(isCancelled: { cancellation.isCancelled() })
        Self.assertEmpty(soup)
        XCTAssertEqual(cancellation.calls, 3)
    }

    func testCancellationWhileNormalizingUnusedVerticesStopsBeforePacking() {
        let mesh = IndexedSurfaceMesh(positions: [SIMD3<Float>](repeating: .zero, count: 100_000))
        let cancellation = CancellationProbe(cancelAt: 4)
        let soup = mesh.soupMesh(isCancelled: { cancellation.isCancelled() })
        Self.assertEmpty(soup)
        XCTAssertEqual(cancellation.calls, 4)
    }

    func testCancellationDuringPackingDiscardsPartialBuffers() {
        let mesh = Self.repeatedTriangles(100_000)
        // Cancel at the second packing checkpoint, after a complete normals
        // pass and the first 65,536 packed corners.
        let cancellation = CancellationProbe(cancelAt: 14)
        let soup = mesh.soupMesh(isCancelled: { cancellation.isCancelled() })
        Self.assertEmpty(soup)
        XCTAssertEqual(cancellation.calls, 14)
    }

    private static func repeatedTriangles(_ count: Int) -> IndexedSurfaceMesh {
        IndexedSurfaceMesh(positions: [.zero, SIMD3(1, 0, 0), SIMD3(0, 1, 0)],
                           indices: (0..<(count * 3)).map { UInt32($0 % 3) })
    }

    private static func assertEmpty(_ mesh: SkullMesh, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(mesh.vertexCount, 0, file: file, line: line)
        XCTAssertTrue(mesh.vertexData.isEmpty, file: file, line: line)
        XCTAssertTrue(mesh.normalData.isEmpty, file: file, line: line)
        XCTAssertEqual(mesh.boundsMinimum, .zero, file: file, line: line)
        XCTAssertEqual(mesh.boundsMaximum, .one, file: file, line: line)
    }
}

private final class CancellationProbe: @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    let cancelAt: Int

    init(cancelAt: Int) { self.cancelAt = cancelAt }

    var calls: Int {
        lock.lock()
        defer { lock.unlock() }
        return count
    }

    func isCancelled() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        count += 1
        return count >= cancelAt
    }
}
