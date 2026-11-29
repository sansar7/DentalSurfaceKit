// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// A shared-vertex triangle surface used by the smooth segment pipeline.
///
/// `SkullMesh` is a triangle soup: neighbouring triangles carry their own
/// copies of a corner. Smoothing, simplification and topology checks need to
/// know which corners are the same point, so this form stores every vertex
/// once and refers to it by index. Corners written out from one vertex stay
/// bit-identical, which is what lets a slicer weld an exported STL exactly.
///
/// Winding is counter-clockwise seen from outside: the right-hand normal
/// `(b - a) × (c - a)` points out of the solid, so a closed surface has a
/// positive signed volume.
struct IndexedSurfaceMesh: Sendable, Equatable {
    var positions: [SIMD3<Float>]
    /// Three vertex indices per triangle.
    var indices: [UInt32]

    init(positions: [SIMD3<Float>] = [], indices: [UInt32] = []) {
        self.positions = positions
        self.indices = indices
    }

    var vertexCount: Int { positions.count }
    var triangleCount: Int { indices.count / 3 }
    var isEmpty: Bool { indices.count < 3 }

    func triangle(_ index: Int) -> (a: Int, b: Int, c: Int) {
        let base = index * 3
        return (Int(indices[base]), Int(indices[base + 1]), Int(indices[base + 2]))
    }

    /// Every index addresses a stored vertex and the index count is whole
    /// triangles. Other operations assume this holds.
    var hasValidIndices: Bool {
        guard indices.count.isMultiple(of: 3) else { return false }
        let count = UInt32(clamping: positions.count)
        return positions.count <= Int(UInt32.max) && indices.allSatisfy { $0 < count }
    }

    /// Positions are all finite, so geometry derived from them is too.
    var hasFinitePositions: Bool {
        positions.allSatisfy { $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }
    }

    /// Area-weighted vertex normals for shading. A vertex with no area around
    /// it keeps a unit fallback rather than NaN.
    func vertexNormals() -> [SIMD3<Float>] {
        // This convenience path cannot cancel. Builds use the throwing
        // overload so a cancelled build stops before allocating its soup.
        try! vertexNormals(isCancelled: { false })
    }

    func vertexNormals(isCancelled: @Sendable () -> Bool) throws -> [SIMD3<Float>] {
        if isCancelled() { throw CancellationError() }
        var sums = [SIMD3<Double>](repeating: .zero, count: positions.count)
        for triangle in 0..<triangleCount {
            if triangle & 0x3FFF == 0, isCancelled() { throw CancellationError() }
            let (a, b, c) = self.triangle(triangle)
            let pa = SIMD3<Double>(positions[a])
            let cross = Self.cross(SIMD3<Double>(positions[b]) - pa, SIMD3<Double>(positions[c]) - pa)
            sums[a] += cross
            sums[b] += cross
            sums[c] += cross
        }
        if isCancelled() { throw CancellationError() }
        var normals = [SIMD3<Float>](repeating: .zero, count: positions.count)
        for vertex in sums.indices {
            if vertex & 0x3FFF == 0, isCancelled() { throw CancellationError() }
            let sum = sums[vertex]
            let length = (sum * sum).sum().squareRoot()
            normals[vertex] = length.isFinite && length > 0
                ? SIMD3<Float>(sum / length) : SIMD3<Float>(0, 0, 1)
        }
        if isCancelled() { throw CancellationError() }
        return normals
    }

    /// Drops vertices no triangle uses, keeping the survivors in their
    /// original order so output stays deterministic.
    func compacted() -> IndexedSurfaceMesh {
        var remap = [UInt32](repeating: .max, count: positions.count)
        var kept: [SIMD3<Float>] = []
        kept.reserveCapacity(positions.count)
        for index in indices where remap[Int(index)] == .max {
            remap[Int(index)] = 0
        }
        for vertex in positions.indices where remap[vertex] != .max {
            remap[vertex] = UInt32(kept.count)
            kept.append(positions[vertex])
        }
        return IndexedSurfaceMesh(positions: kept, indices: indices.map { remap[Int($0)] })
    }

    /// Writes the shared-vertex surface as the packed soup the STL writer
    /// consumes. Every corner of a vertex receives the same bits.
    /// Stops early, returning an empty soup the caller must discard, once
    /// `isCancelled` returns true. Normal generation checks every 16,384
    /// elements; packing checks every 65,536 corners.
    func soupMesh(
        threshold: Double = 0.5,
        voxelStep: Int = 1,
        detail: SurfaceDetail = .maximum,
        id: UUID = UUID(),
        isCancelled: @Sendable () -> Bool = { false }
    ) -> SkullMesh {
        func cancelledMesh() -> SkullMesh {
            SkullMesh(id: id, vertexData: Data(), normalData: Data(), vertexCount: 0,
                      threshold: threshold, voxelStep: voxelStep, detail: detail,
                      boundsMinimum: .zero, boundsMaximum: .one)
        }
        guard let normals = try? vertexNormals(isCancelled: isCancelled), !isCancelled() else {
            return cancelledMesh()
        }
        let cornerCount = indices.count
        var vertexData = Data(count: cornerCount * SkullMesh.bytesPerVector)
        var normalData = Data(count: cornerCount * SkullMesh.bytesPerVector)
        var minimum = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var maximum = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        var cancelled = false
        vertexData.withUnsafeMutableBytes { vertexRaw in
            normalData.withUnsafeMutableBytes { normalRaw in
                let vertexOut = vertexRaw.bindMemory(to: Float.self)
                let normalOut = normalRaw.bindMemory(to: Float.self)
                for corner in 0..<cornerCount {
                    if corner & 0xFFFF == 0, isCancelled() { cancelled = true; break }
                    let vertex = Int(indices[corner])
                    let position = positions[vertex]
                    let normal = normals[vertex]
                    let base = corner * SkullMesh.componentsPerVector
                    vertexOut[base] = position.x
                    vertexOut[base + 1] = position.y
                    vertexOut[base + 2] = position.z
                    normalOut[base] = normal.x
                    normalOut[base + 1] = normal.y
                    normalOut[base + 2] = normal.z
                    minimum = pointwiseMin(minimum, position)
                    maximum = pointwiseMax(maximum, position)
                }
            }
        }
        if cancelled || isCancelled() { return cancelledMesh() }
        if cornerCount == 0 {
            minimum = .zero
            maximum = SIMD3<Float>(repeating: 1)
        }
        return SkullMesh(
            id: id,
            vertexData: vertexData,
            normalData: normalData,
            vertexCount: cornerCount,
            threshold: threshold,
            voxelStep: voxelStep,
            detail: detail,
            boundsMinimum: minimum,
            boundsMaximum: maximum
        )
    }

    /// Edge, orientation, shell and volume checks used by tests, the export
    /// report and the pipeline's own final validation. A cancelled check
    /// returns early with a partial report; callers test `isCancelled` after.
    func topologyReport(isCancelled: () -> Bool = { false }) -> SurfaceTopologyReport {
        var report = SurfaceTopologyReport(vertexCount: positions.count, triangleCount: triangleCount)
        guard hasValidIndices, triangleCount > 0 else { return report }

        // Every use of an edge is filed under the edge's lower vertex, as
        // its higher vertex with the direction in the low bit. Sorting one
        // vertex's few entries then groups the uses of each of its edges and
        // exposes their winding; a single sort of every use took several
        // times as long as the rest of the check.
        let vertexCount = positions.count
        var ends = [Int](repeating: 0, count: vertexCount + 1)
        var volume = 0.0
        var area = 0.0
        for triangle in 0..<triangleCount {
            if triangle & 0xFFFF == 0, isCancelled() { return report }
            let (a, b, c) = self.triangle(triangle)
            if a == b || b == c || a == c {
                report.degenerateTriangleCount += 1
            }
            let pa = SIMD3<Double>(positions[a])
            let pb = SIMD3<Double>(positions[b])
            let pc = SIMD3<Double>(positions[c])
            let cross = Self.cross(pb - pa, pc - pa)
            let doubleArea = (cross * cross).sum().squareRoot()
            if !(a == b || b == c || a == c), !(doubleArea > 1e-12) {
                report.degenerateTriangleCount += 1
            }
            area += doubleArea / 2
            volume += (pa * Self.cross(pb, pc)).sum() / 6
            if a != b { ends[min(a, b) + 1] += 1 }
            if b != c { ends[min(b, c) + 1] += 1 }
            if c != a { ends[min(c, a) + 1] += 1 }
        }
        if isCancelled() { return report }
        // `ends[v]` is where vertex v's entries start until they are filed,
        // and where they end afterwards.
        for vertex in 0..<vertexCount { ends[vertex + 1] += ends[vertex] }
        var uses = [UInt64](repeating: 0, count: ends[vertexCount])
        ends.withUnsafeMutableBufferPointer { ends in
            uses.withUnsafeMutableBufferPointer { uses in
                indices.withUnsafeBufferPointer { indices in
                    @inline(__always) func file(_ from: UInt32, _ to: UInt32) {
                        guard from != to else { return }
                        let low = Int(min(from, to))
                        uses[ends[low]] = UInt64(max(from, to)) << 1 | (from < to ? 0 : 1)
                        ends[low] += 1
                    }
                    for base in stride(from: 0, to: indices.count, by: 3) {
                        let a = indices[base], b = indices[base + 1], c = indices[base + 2]
                        file(a, b)
                        file(b, c)
                        file(c, a)
                    }
                }
                var start = 0
                for vertex in 0..<vertexCount {
                    if vertex & 0xFFFF == 0, isCancelled() { return }
                    let end = ends[vertex]
                    Self.sort(uses, start, end)
                    while start < end {
                        let edge = uses[start] >> 1
                        var next = start + 1
                        while next < end, uses[next] >> 1 == edge { next += 1 }
                        switch next - start {
                        case 1: report.boundaryEdgeCount += 1
                        case 2:
                            if uses[start] & 1 == uses[start + 1] & 1 {
                                report.inconsistentEdgeCount += 1
                            }
                        default: report.nonManifoldEdgeCount += 1
                        }
                        start = next
                    }
                }
            }
        }
        if isCancelled() { return report }
        report.signedVolume = volume
        report.surfaceArea = area
        report.shellCount = shellLabels().count
        return report
    }

    /// Insertion sort for a vertex's usual dozen edge uses; the library sort
    /// for rare high-valence fans.
    private static func sort(_ list: UnsafeMutableBufferPointer<UInt64>, _ start: Int, _ end: Int) {
        guard end - start <= 32 else {
            var slice = UnsafeMutableBufferPointer(rebasing: list[start..<end])
            slice.sort()
            return
        }
        var index = start + 1
        while index < end {
            let value = list[index]
            var slot = index
            while slot > start, list[slot - 1] > value {
                list[slot] = list[slot - 1]
                slot -= 1
            }
            list[slot] = value
            index += 1
        }
    }

    /// Labels triangles by vertex-connected shell. Shell IDs are assigned in
    /// order of each shell's first triangle, so labelling is deterministic.
    func shellLabels() -> (count: Int, labels: [Int32]) {
        guard hasValidIndices, triangleCount > 0 else { return (0, []) }
        var parent = Array(0..<positions.count)
        func root(_ vertex: Int) -> Int {
            var current = vertex
            while parent[current] != current {
                parent[current] = parent[parent[current]]
                current = parent[current]
            }
            return current
        }
        func union(_ lhs: Int, _ rhs: Int) {
            let left = root(lhs), right = root(rhs)
            if left != right { parent[max(left, right)] = min(left, right) }
        }
        for triangle in 0..<triangleCount {
            let (a, b, c) = self.triangle(triangle)
            union(a, b)
            union(a, c)
        }
        var shellForRoot = [Int32](repeating: -1, count: positions.count)
        var count: Int32 = 0
        var labels = [Int32](repeating: 0, count: triangleCount)
        for triangle in 0..<triangleCount {
            let owner = root(self.triangle(triangle).a)
            if shellForRoot[owner] < 0 {
                shellForRoot[owner] = count
                count += 1
            }
            labels[triangle] = shellForRoot[owner]
        }
        return (Int(count), labels)
    }

    static func cross(_ lhs: SIMD3<Double>, _ rhs: SIMD3<Double>) -> SIMD3<Double> {
        SIMD3(
            lhs.y * rhs.z - lhs.z * rhs.y,
            lhs.z * rhs.x - lhs.x * rhs.z,
            lhs.x * rhs.y - lhs.y * rhs.x
        )
    }

    static func cross(_ lhs: SIMD3<Float>, _ rhs: SIMD3<Float>) -> SIMD3<Float> {
        SIMD3(
            lhs.y * rhs.z - lhs.z * rhs.y,
            lhs.z * rhs.x - lhs.x * rhs.z,
            lhs.x * rhs.y - lhs.y * rhs.x
        )
    }
}

/// Mesh-integrity summary. A printable solid has no boundary, non-manifold,
/// inconsistently wound or degenerate edges and a positive volume.
struct SurfaceTopologyReport: Sendable, Equatable {
    var vertexCount: Int
    var triangleCount: Int
    /// Triangles with a repeated corner or no measurable area.
    var degenerateTriangleCount = 0
    /// Undirected edges used by exactly one triangle (holes).
    var boundaryEdgeCount = 0
    /// Undirected edges shared by more than two triangles.
    var nonManifoldEdgeCount = 0
    /// Edges whose two triangles traverse them in the same direction.
    var inconsistentEdgeCount = 0
    /// Vertex-connected pieces.
    var shellCount = 0
    /// Cubic millimetres; positive for an outward-wound closed surface.
    var signedVolume = 0.0
    /// Square millimetres.
    var surfaceArea = 0.0

    var isClosedManifold: Bool {
        triangleCount > 0 && boundaryEdgeCount == 0 && nonManifoldEdgeCount == 0
            && inconsistentEdgeCount == 0 && degenerateTriangleCount == 0
    }
}
