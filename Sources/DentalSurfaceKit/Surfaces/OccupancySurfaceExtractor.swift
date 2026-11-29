// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// Affine map from continuous grid coordinates to output millimetres.
///
/// Cell centres sit at integer coordinates with x varying fastest, matching
/// `OccupancyGrid.values`. The axes may be scaled, rotated or mirrored. A
/// mirrored map reverses geometric orientation, and the extractor compensates
/// so normals still point out of the solid.
struct GridToMeshTransform: Sendable, Equatable {
    var xAxis: SIMD3<Double>
    var yAxis: SIMD3<Double>
    var zAxis: SIMD3<Double>
    /// Mesh position of grid point (0, 0, 0).
    var origin: SIMD3<Double>

    static let identity = GridToMeshTransform(
        xAxis: SIMD3(1, 0, 0),
        yAxis: SIMD3(0, 1, 0),
        zAxis: SIMD3(0, 0, 1),
        origin: .zero
    )

    static func scaled(spacing: SIMD3<Double>, origin: SIMD3<Double>) -> Self {
        GridToMeshTransform(
            xAxis: SIMD3(spacing.x, 0, 0),
            yAxis: SIMD3(0, spacing.y, 0),
            zAxis: SIMD3(0, 0, spacing.z),
            origin: origin
        )
    }

    /// Evaluated in double precision and rounded once, so a vertex shared by
    /// neighbouring cells is computed from identical inputs and stays identical.
    func apply(_ grid: SIMD3<Double>) -> SIMD3<Float> {
        SIMD3<Float>(origin + xAxis * grid.x + yAxis * grid.y + zAxis * grid.z)
    }

    /// Volume scale of the map; negative for a mirrored one.
    var determinant: Double {
        (xAxis * IndexedSurfaceMesh.cross(yAxis, zAxis)).sum()
    }

    var isRightHanded: Bool { determinant > 0 }

    var isFinite: Bool {
        [xAxis, yAxis, zAxis, origin].allSatisfy { $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }
    }
}

/// Occupancy on a regular grid, 0 (outside) through 255 (inside).
///
/// The iso level is 127.5, so no integer sample ever lies exactly on the
/// surface and every crossing sits strictly inside its lattice edge.
struct OccupancyGrid: Sendable, Equatable {
    var columns: Int
    var rows: Int
    var slices: Int
    /// Sample at `(z * rows + y) * columns + x`.
    var values: [UInt8]
    var transform: GridToMeshTransform

    init(
        columns: Int,
        rows: Int,
        slices: Int,
        values: [UInt8],
        transform: GridToMeshTransform = .identity
    ) {
        self.columns = columns
        self.rows = rows
        self.slices = slices
        self.values = values
        self.transform = transform
    }

    /// The sample count the dimensions call for, or nil when a dimension is
    /// not positive or the product overflows.
    var expectedSampleCount: Int? {
        guard columns > 0, rows > 0, slices > 0 else { return nil }
        let (plane, planeOverflow) = columns.multipliedReportingOverflow(by: rows)
        let (volume, volumeOverflow) = plane.multipliedReportingOverflow(by: slices)
        return planeOverflow || volumeOverflow ? nil : volume
    }
}

/// Watertight iso-surface extraction from an occupancy grid.
///
/// Marching tetrahedra on the Kuhn (Freudenthal) split of each lattice cube:
/// six tetrahedra around the cube's (0,0,0)-(1,1,1) diagonal. That split is
/// conforming between neighbouring cubes, and every tetrahedron edge runs from
/// a lattice point in one of seven positive directions, so each crossing
/// vertex is keyed by (lower point, direction) and shared exactly. The
/// iso-surface of a piecewise-linear field at a value no sample takes is a
/// closed 2-manifold; the extractor reproduces it combinatorially, with
/// samples outside the grid reading as zero so the surface also closes where
/// occupancy touches the border.
enum OccupancySurfaceExtractor {
    static let isoValue: Float = 127.5

    /// `reservedCount` sizes the output arrays up front (see `count`), so a
    /// large surface never holds the spare capacity of a growing array.
    static func extract(
        _ grid: OccupancyGrid,
        maximumTriangleCount: Int = Int(UInt32.max) / 3,
        reservedCount: SurfaceCount? = nil,
        isCancelled: @Sendable () -> Bool = { false }
    ) throws -> IndexedSurfaceMesh {
        guard isExtractable(grid) else { throw SkullMeshBuildError.invalidVolume }

        let mesh = try grid.values.withUnsafeBufferPointer { samples in
            try sweep(
                samples: samples,
                columns: grid.columns,
                rows: grid.rows,
                slices: grid.slices,
                transform: grid.transform,
                maximumTriangleCount: max(maximumTriangleCount, 0),
                reservedCount: reservedCount,
                isCancelled: isCancelled
            )
        }
        guard !mesh.isEmpty else { throw SkullMeshBuildError.emptySurface }
        return mesh
    }

    /// Whether `extract` accepts the grid's samples, dimensions and
    /// transform; it throws `SkullMeshBuildError.invalidVolume` otherwise.
    static func isExtractable(_ grid: OccupancyGrid) -> Bool {
        guard let sampleCount = grid.expectedSampleCount,
              grid.values.count == sampleCount,
              estimatedWorkingBytes(columns: grid.columns, rows: grid.rows, slices: grid.slices) != nil,
              grid.transform.isFinite,
              grid.transform.determinant.isFinite,
              grid.transform.determinant != 0
        else { return false }
        return true
    }

    /// The vertices and triangles `extract` makes from a grid.
    struct SurfaceCount: Sendable, Equatable {
        var vertexCount: Int
        var triangleCount: Int
    }

    /// Counts what `extract` would make, exactly, holding only two planes of
    /// cube codes per worker. Every crossed lattice edge is one vertex, keyed
    /// by its lower lattice point, and that point is the lower corner of
    /// exactly one swept cube. Slabs of slices are counted on up to `workers`
    /// cores and summed, so the count never depends on the split.
    static func count(
        _ grid: OccupancyGrid,
        workers: Int = 1,
        isCancelled: @Sendable () -> Bool = { false }
    ) throws -> SurfaceCount {
        guard let sampleCount = grid.expectedSampleCount, grid.values.count == sampleCount else {
            throw SkullMeshBuildError.invalidVolume
        }
        let cases = KuhnCubeCases.shared
        let lowerCornerEdges = cases.edges.enumerated().reduce(UInt32(0)) { mask, entry in
            entry.element.origin == 0 ? mask | 1 << UInt32(entry.offset) : mask
        }
        let columns = grid.columns, rows = grid.rows, slices = grid.slices
        let width = columns + 2
        let planeSize = width * (rows + 2)
        // Cubes run from -1 to n - 1 on each axis, as in `sweep`.
        let cubeSlices = slices + 1
        let parts = max(1, min(workers, cubeSlices))
        let triangleCounts = cases.triangleOffsets
        let crossed = cases.crossedEdges
        let outcomes = UnsafeMutableBufferPointer<Result<SIMD2<Int>, any Error>>.allocate(capacity: parts)
        outcomes.initialize(repeating: .success(.zero))
        defer {
            _ = outcomes.deinitialize()
            outcomes.deallocate()
        }
        nonisolated(unsafe) let output = outcomes
        grid.values.withUnsafeBufferPointer { buffer in
            nonisolated(unsafe) let source = buffer.baseAddress
            withoutActuallyEscaping(isCancelled) { isCancelled in
                DispatchQueue.concurrentPerform(iterations: parts) { part in
                    output[part] = Result {
                        let samples = UnsafeMutablePointer<UInt8>.allocate(capacity: 2 * planeSize)
                        let codes = UnsafeMutablePointer<UInt8>.allocate(capacity: 2 * planeSize)
                        samples.initialize(repeating: 0, count: 2 * planeSize)
                        codes.initialize(repeating: 0, count: 2 * planeSize)
                        defer {
                            samples.deallocate()
                            codes.deallocate()
                        }
                        var lowerSamples = samples, upperSamples = samples + planeSize
                        var lowerCodes = codes, upperCodes = codes + planeSize
                        func load(_ z: Int, into plane: UnsafeMutablePointer<UInt8>, codes planeCodes: UnsafeMutablePointer<UInt8>) {
                            if z >= 0, z < slices, let source {
                                for y in 0..<rows {
                                    (plane + (y + 1) * width + 1)
                                        .update(from: source + (z * rows + y) * columns, count: columns)
                                }
                            } else {
                                plane.update(repeating: 0, count: planeSize)
                            }
                            for row in 0...rows {
                                let base = row * width
                                for column in 0...columns {
                                    let cell = base + column
                                    planeCodes[cell] = (plane[cell] >> 7)
                                        | ((plane[cell + 1] >> 7) << 1)
                                        | ((plane[cell + width] >> 7) << 2)
                                        | ((plane[cell + width + 1] >> 7) << 3)
                                }
                            }
                        }
                        let first = -1 + part * cubeSlices / parts
                        let end = -1 + (part + 1) * cubeSlices / parts
                        var totals = SIMD2<Int>.zero
                        guard first < end else { return totals }
                        load(first, into: lowerSamples, codes: lowerCodes)
                        for z in first..<end {
                            if isCancelled() { throw CancellationError() }
                            load(z + 1, into: upperSamples, codes: upperCodes)
                            for row in 0...rows {
                                let base = row * width
                                for column in 0...columns {
                                    let code = Int(lowerCodes[base + column] | (upperCodes[base + column] << 4))
                                    if code == 0 || code == 255 { continue }
                                    totals.x += (crossed[code] & lowerCornerEdges).nonzeroBitCount
                                    totals.y += (triangleCounts[code + 1] - triangleCounts[code]) / 3
                                }
                            }
                            swap(&lowerSamples, &upperSamples)
                            swap(&lowerCodes, &upperCodes)
                        }
                        return totals
                    }
                }
            }
        }
        var total = SIMD2<Int>.zero
        for outcome in outcomes { total &+= try outcome.get() }
        return SurfaceCount(vertexCount: total.x, triangleCount: total.y)
    }

    /// Working memory besides the returned mesh: two zero-padded planes of
    /// samples, cube codes and vertex slots. Nil for dimensions that cannot be
    /// extracted.
    static func estimatedWorkingBytes(columns: Int, rows: Int, slices: Int) -> Int? {
        guard OccupancyGrid(columns: columns, rows: rows, slices: slices, values: []).expectedSampleCount != nil
        else { return nil }
        let (width, widthOverflow) = columns.addingReportingOverflow(2)
        let (height, heightOverflow) = rows.addingReportingOverflow(2)
        guard !widthOverflow, !heightOverflow else { return nil }
        let (plane, planeOverflow) = width.multipliedReportingOverflow(by: height)
        let bytesPerCell = 2 * (2 * MemoryLayout<UInt8>.size + slotsPerCell * MemoryLayout<UInt32>.size)
        let (bytes, bytesOverflow) = plane.multipliedReportingOverflow(by: bytesPerCell)
        return planeOverflow || bytesOverflow ? nil : bytes
    }

    /// One slot per edge direction (bits x, y, z); slot 0 is unused padding.
    private static let slotsPerCell = 8

    /// Per-edge constants relative to the padded plane cell of a cube's lower
    /// corner.
    private struct EdgeStep {
        var slotOffset: Int
        var lowerSampleOffset: Int
        var upperSampleOffset: Int
        /// Whether each endpoint lies in the cube's upper z plane.
        var lowerInUpperPlane: Bool
        var upperInUpperPlane: Bool
        var origin: SIMD3<Int>
        var direction: SIMD3<Double>
    }

    // Slab sweep with two planes of state. A plane's vertex slots are reused
    // two slabs later without clearing: a slot is live only if it was written
    // after the plane's first slab began, which a stored id (offset by one)
    // larger than that slab's starting vertex count proves.
    private static func sweep(
        samples: UnsafeBufferPointer<UInt8>,
        columns: Int,
        rows: Int,
        slices: Int,
        transform: GridToMeshTransform,
        maximumTriangleCount: Int,
        reservedCount: SurfaceCount?,
        isCancelled: () -> Bool
    ) throws -> IndexedSurfaceMesh {
        let cases = KuhnCubeCases.shared
        let width = columns + 2
        let planeSize = width * (rows + 2)
        let (indexLimit, indexOverflow) = maximumTriangleCount.multipliedReportingOverflow(by: 3)
        let maximumIndexCount = indexOverflow ? Int.max : indexLimit

        let steps = UnsafeMutableBufferPointer<EdgeStep>.allocate(capacity: cases.edges.count)
        for (index, edge) in cases.edges.enumerated() {
            let origin = SIMD3(edge.origin & 1, (edge.origin >> 1) & 1, (edge.origin >> 2) & 1)
            let direction = SIMD3(edge.direction & 1, (edge.direction >> 1) & 1, (edge.direction >> 2) & 1)
            let end = origin &+ direction
            steps.initializeElement(at: index, to: EdgeStep(
                slotOffset: (origin.y * width + origin.x) * slotsPerCell + edge.direction,
                lowerSampleOffset: origin.y * width + origin.x,
                upperSampleOffset: end.y * width + end.x,
                lowerInUpperPlane: origin.z == 1,
                upperInUpperPlane: end.z == 1,
                origin: origin,
                direction: SIMD3<Double>(direction)
            ))
        }
        let crossedEdges = UnsafeMutableBufferPointer<UInt32>.allocate(capacity: cases.crossedEdges.count)
        _ = crossedEdges.initialize(from: cases.crossedEdges)
        let triangleOffsets = UnsafeMutableBufferPointer<Int>.allocate(capacity: cases.triangleOffsets.count)
        _ = triangleOffsets.initialize(from: cases.triangleOffsets)
        let windingSource = transform.isRightHanded ? cases.triangleEdges : cases.mirroredTriangleEdges
        let triangleEdges = UnsafeMutableBufferPointer<UInt8>.allocate(capacity: windingSource.count)
        _ = triangleEdges.initialize(from: windingSource)
        let cubeVertices = UnsafeMutablePointer<UInt32>.allocate(capacity: cases.edges.count)
        cubeVertices.initialize(repeating: 0, count: cases.edges.count)

        let sampleStorage = UnsafeMutablePointer<UInt8>.allocate(capacity: 2 * planeSize)
        sampleStorage.initialize(repeating: 0, count: 2 * planeSize)
        let codeStorage = UnsafeMutablePointer<UInt8>.allocate(capacity: 2 * planeSize)
        codeStorage.initialize(repeating: 0, count: 2 * planeSize)
        let slotStorage = UnsafeMutablePointer<UInt32>.allocate(capacity: 2 * planeSize * slotsPerCell)
        slotStorage.initialize(repeating: 0, count: 2 * planeSize * slotsPerCell)
        defer {
            steps.deallocate()
            crossedEdges.deallocate()
            triangleOffsets.deallocate()
            triangleEdges.deallocate()
            cubeVertices.deallocate()
            sampleStorage.deallocate()
            codeStorage.deallocate()
            slotStorage.deallocate()
        }

        var lowerSamples = sampleStorage
        var upperSamples = sampleStorage + planeSize
        var lowerCodes = codeStorage
        var upperCodes = codeStorage + planeSize
        var lowerSlots = slotStorage
        var upperSlots = slotStorage + planeSize * slotsPerCell
        var lowerLiveAbove: UInt32 = 0

        var positions: [SIMD3<Float>] = []
        var indices: [UInt32] = []
        if let reservedCount {
            positions.reserveCapacity(max(reservedCount.vertexCount, 0))
            indices.reserveCapacity(max(min(reservedCount.triangleCount, maximumTriangleCount), 0) * 3)
        }
        let source = samples.baseAddress

        // Cubes run from -1 to n - 1 on each axis: the outer ring of corners is
        // virtual zero padding, which closes the surface at the grid border.
        for z in -1..<slices {
            if isCancelled() { throw CancellationError() }
            let nextSlice = z + 1
            if nextSlice < slices, let source {
                for y in 0..<rows {
                    (upperSamples + (y + 1) * width + 1)
                        .update(from: source + (nextSlice * rows + y) * columns, count: columns)
                }
            } else {
                upperSamples.update(repeating: 0, count: planeSize)
            }
            // Bit (dx + 2 dy) of a plane code marks an inside corner of the
            // cell square; the upper plane supplies bits 4-7 of the cube code.
            for row in 0...rows {
                let base = row * width
                for column in 0...columns {
                    let cell = base + column
                    upperCodes[cell] = (upperSamples[cell] >> 7)
                        | ((upperSamples[cell + 1] >> 7) << 1)
                        | ((upperSamples[cell + width] >> 7) << 2)
                        | ((upperSamples[cell + width + 1] >> 7) << 3)
                }
            }
            let upperLiveAbove = UInt32(positions.count)

            for y in -1..<rows {
                if isCancelled() { throw CancellationError() }
                let rowCell = (y + 1) * width
                for x in -1..<columns {
                    let cell = rowCell + x + 1
                    let code = Int(lowerCodes[cell] | (upperCodes[cell] << 4))
                    if code == 0 || code == 255 { continue }

                    var pending = crossedEdges[code]
                    while pending != 0 {
                        let edge = pending.trailingZeroBitCount
                        pending &= pending - 1
                        let step = steps[edge]
                        let slots = step.lowerInUpperPlane ? upperSlots : lowerSlots
                        let liveAbove = step.lowerInUpperPlane ? upperLiveAbove : lowerLiveAbove
                        let slot = cell * slotsPerCell + step.slotOffset
                        var stored = slots[slot]
                        if stored <= liveAbove {
                            guard positions.count < Int(UInt32.max) - 1 else {
                                throw SkullMeshBuildError.tooComplex(maximumTriangles: maximumTriangleCount)
                            }
                            let lowerValue = Double((step.lowerInUpperPlane ? upperSamples : lowerSamples)[cell + step.lowerSampleOffset])
                            let upperValue = Double((step.upperInUpperPlane ? upperSamples : lowerSamples)[cell + step.upperSampleOffset])
                            let fraction = (Double(isoValue) - lowerValue) / (upperValue - lowerValue)
                            let lowerPoint = SIMD3<Double>(
                                Double(x + step.origin.x),
                                Double(y + step.origin.y),
                                Double(z + step.origin.z)
                            )
                            positions.append(transform.apply(lowerPoint + fraction * step.direction))
                            stored = UInt32(positions.count)
                            slots[slot] = stored
                        }
                        cubeVertices[edge] = stored - 1
                    }

                    let first = triangleOffsets[code], end = triangleOffsets[code + 1]
                    guard end - first <= maximumIndexCount - indices.count else {
                        throw SkullMeshBuildError.tooComplex(maximumTriangles: maximumTriangleCount)
                    }
                    for corner in first..<end {
                        indices.append(cubeVertices[Int(triangleEdges[corner])])
                    }
                }
            }

            swap(&lowerSamples, &upperSamples)
            swap(&lowerCodes, &upperCodes)
            swap(&lowerSlots, &upperSlots)
            lowerLiveAbove = upperLiveAbove
        }
        return IndexedSurfaceMesh(positions: positions, indices: indices)
    }
}

/// Marching-tetrahedra cases for every inside/outside pattern of a lattice
/// cube under the Kuhn split, as triangles over the cube's 19 edges.
///
/// Winding comes from exact integer arithmetic on the canonical cube, never
/// from sample positions. Within one tetrahedron a crossing triangle's
/// orientation relative to its inside corners depends only on the
/// tetrahedron's orientation and which corners are inside, not on where along
/// each edge the crossings fall, so a table built at midpoints is valid for
/// every field and even sliver triangles face outward.
private struct KuhnCubeCases: Sendable {
    static let shared = KuhnCubeCases()

    /// Lower corner and positive direction, both as bits (x, y, z).
    struct Edge: Sendable {
        var origin: Int
        var direction: Int
    }

    let edges: [Edge]
    /// Bit set of the edges the surface crosses, per cube code.
    let crossedEdges: [UInt32]
    /// `triangleEdges[triangleOffsets[code] ..< triangleOffsets[code + 1]]`
    /// lists the cube code's triangles, three edges each.
    let triangleOffsets: [Int]
    let triangleEdges: [UInt8]
    /// The same triangles wound the other way, for a mirrored transform.
    let mirroredTriangleEdges: [UInt8]

    private init() {
        var edges: [Edge] = []
        var edgeLookup = [Int](repeating: -1, count: 64)
        for direction in 1..<8 {
            for origin in 0..<8 where origin & direction == 0 {
                edgeLookup[origin * 8 + direction] = edges.count
                edges.append(Edge(origin: origin, direction: direction))
            }
        }
        // Corners of one Kuhn tetrahedron are nested bit sets, so any two
        // differ by a positive direction from their intersection.
        func edge(_ first: Int, _ second: Int) -> Int {
            edgeLookup[(first & second) * 8 + (first ^ second)]
        }
        func corner(_ index: Int) -> SIMD3<Int> {
            SIMD3(index & 1, (index >> 1) & 1, (index >> 2) & 1)
        }
        func cross(_ lhs: SIMD3<Int>, _ rhs: SIMD3<Int>) -> SIMD3<Int> {
            SIMD3(
                lhs.y * rhs.z - lhs.z * rhs.y,
                lhs.z * rhs.x - lhs.x * rhs.z,
                lhs.x * rhs.y - lhs.y * rhs.x
            )
        }
        let axisOrders = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]]
        let tetrahedra = axisOrders.map { order in
            [0, 1 << order[0], (1 << order[0]) | (1 << order[1]), 7]
        }

        var crossed = [UInt32](repeating: 0, count: 256)
        var offsets = [0]
        var triangles: [UInt8] = []
        for code in 0..<256 {
            for tetrahedron in tetrahedra {
                let inside = tetrahedron.filter { (code >> $0) & 1 == 1 }
                let outside = tetrahedron.filter { (code >> $0) & 1 == 0 }
                let faces: [[(Int, Int)]]
                switch inside.count {
                case 1:
                    faces = [outside.map { (inside[0], $0) }]
                case 3:
                    faces = [inside.map { (outside[0], $0) }]
                case 2:
                    // Quad ac, bc, bd, ad; its diagonal is interior to the
                    // tetrahedron, so either split keeps the surface manifold.
                    let (a, b, c, d) = (inside[0], inside[1], outside[0], outside[1])
                    faces = [[(a, c), (b, c), (b, d)], [(a, c), (b, d), (a, d)]]
                default:
                    continue
                }
                let insideSum = inside.reduce(SIMD3<Int>.zero) { $0 &+ corner($1) }
                let outsideSum = outside.reduce(SIMD3<Int>.zero) { $0 &+ corner($1) }
                let outward = inside.count &* outsideSum &- outside.count &* insideSum
                for face in faces {
                    // Twice each edge midpoint, exact in integers.
                    let points = face.map { corner($0.0) &+ corner($0.1) }
                    let normal = cross(points[1] &- points[0], points[2] &- points[0])
                    let facing = (normal &* outward).wrappedSum()
                    precondition(facing != 0, "Kuhn case table produced an unoriented triangle")
                    var corners = face.map { edge($0.0, $0.1) }
                    if facing < 0 { corners.swapAt(1, 2) }
                    for edgeIndex in corners {
                        crossed[code] |= 1 << UInt32(edgeIndex)
                        triangles.append(UInt8(edgeIndex))
                    }
                }
            }
            offsets.append(triangles.count)
        }

        var mirrored = triangles
        for base in stride(from: 0, to: mirrored.count, by: 3) {
            mirrored.swapAt(base + 1, base + 2)
        }
        self.edges = edges
        self.crossedEdges = crossed
        self.triangleOffsets = offsets
        self.triangleEdges = triangles
        self.mirroredTriangleEdges = mirrored
    }
}
