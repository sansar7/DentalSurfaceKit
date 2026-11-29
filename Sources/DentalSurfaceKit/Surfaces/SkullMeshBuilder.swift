// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// Historical name: the marching-tetrahedra extractor behind every Exact voxels surface, not a skull.
enum SkullMeshBuilder {
    /// Counting retains no geometry. The writing pass owns exactly the final
    /// three positions and three normals per triangle, packed as Float XYZ.
    /// Nothing in the package reads those per-vertex shading normals (STL
    /// facet normals are computed from the corners), but they stay so these
    /// 72 bytes per triangle set the Exact voxels triangle limit and
    /// fallbacks exactly as in Dental CBCT Studio.
    static let estimatedPeakGeometryBytesPerTriangle = 72

    private struct PackedDestination: @unchecked Sendable {
        let vertices: UnsafeMutableBufferPointer<Float>
        let normals: UnsafeMutableBufferPointer<Float>
        let positionOffset: SIMD3<Float>

        @inline(__always)
        func write(_ vertex: SurfaceVertex, at index: Int) {
            let base = index * SkullMesh.componentsPerVector
            let position = vertex.position + positionOffset
            vertices[base] = position.x
            vertices[base + 1] = position.y
            vertices[base + 2] = position.z
            normals[base] = vertex.normal.x
            normals[base + 1] = vertex.normal.y
            normals[base + 2] = vertex.normal.z
        }
    }

    private struct Partial {
        let destination: PackedDestination?
        let firstVertex: Int
        let vertexLimit: Int
        var summary = SkullMeshBuilderSummary()

        var isCounting: Bool { destination == nil }

        @inline(__always)
        mutating func append(_ first: SurfaceVertex, _ second: SurfaceVertex, _ third: SurfaceVertex) -> Bool {
            guard summary.vertexCount <= vertexLimit - 3 else { return false }
            if let destination {
                destination.write(first, at: firstVertex + summary.vertexCount)
                destination.write(second, at: firstVertex + summary.vertexCount + 1)
                destination.write(third, at: firstVertex + summary.vertexCount + 2)
                include(first.position + destination.positionOffset)
                include(second.position + destination.positionOffset)
                include(third.position + destination.positionOffset)
            }
            summary.vertexCount += 3
            return true
        }

        @inline(__always)
        private mutating func include(_ vertex: SIMD3<Float>) {
            summary.boundsMinimum = SIMD3(
                min(summary.boundsMinimum.x, vertex.x),
                min(summary.boundsMinimum.y, vertex.y),
                min(summary.boundsMinimum.z, vertex.z)
            )
            summary.boundsMaximum = SIMD3(
                max(summary.boundsMaximum.x, vertex.x),
                max(summary.boundsMaximum.y, vertex.y),
                max(summary.boundsMaximum.z, vertex.z)
            )
        }
    }

    /// One cell corner in `appendSlab`. The rolling sampled planes hold only
    /// the scalar value: a corner's position is a pure function of its lattice
    /// coordinates, so storing it per sample made each plane eight times larger
    /// and starved the memory-limited worker count.
    private struct Sample {
        var position: SIMD3<Float>
        var value: Float
    }

    private struct SurfaceVertex {
        var position: SIMD3<Float>
        var normal: SIMD3<Float>
    }

    /// Exact allocation made by the extractor for its rolling sampled planes.
    /// MaskSurfaceBuilder uses this before starting a dental surface so the
    /// number of concurrent workers cannot hide outside its memory estimate.
    static func estimatedSamplePlaneWorkspaceByteCount(
        columns: Int,
        rows: Int,
        slices: Int,
        subdivisions: Int = 1,
        maximumWorkerCount: Int = ProcessInfo.processInfo.activeProcessorCount
    ) -> Int? {
        guard columns > 1, rows > 1, slices > 1 else { return nil }
        let factor = min(max(subdivisions, 1), 2)
        let sampledColumns = (columns - 1).multipliedReportingOverflow(by: factor)
        let sampledRows = (rows - 1).multipliedReportingOverflow(by: factor)
        let sampledSlices = (slices - 1).multipliedReportingOverflow(by: factor)
        guard !sampledColumns.overflow, !sampledRows.overflow, !sampledSlices.overflow,
              sampledColumns.partialValue < Int.max, sampledRows.partialValue < Int.max else { return nil }
        let slabCount = sampledSlices.partialValue
        let workerCount = min(
            max(ProcessInfo.processInfo.activeProcessorCount, 1),
            max(maximumWorkerCount, 1),
            slabCount
        )
        let plane = (sampledColumns.partialValue + 1).multipliedReportingOverflow(by: sampledRows.partialValue + 1)
        guard !plane.overflow else { return nil }
        let bothPlanes = plane.partialValue.multipliedReportingOverflow(by: 2)
        guard !bothPlanes.overflow else { return nil }
        let allWorkers = bothPlanes.partialValue.multipliedReportingOverflow(by: workerCount)
        guard !allWorkers.overflow else { return nil }
        let bytes = allWorkers.partialValue.multipliedReportingOverflow(
            by: MemoryLayout<Float>.stride
        )
        return bytes.overflow ? nil : bytes.partialValue
    }

    /// Corner indices of the six tetrahedra that tile one voxel cell, stored
    /// flat so the inner loop indexes a static array instead of dereferencing
    /// an array of arrays once per cell.
    private static let tetrahedronCorners: [Int32] = [
        0, 5, 1, 6,
        0, 1, 2, 6,
        0, 2, 3, 6,
        0, 3, 7, 6,
        0, 7, 4, 6,
        0, 4, 5, 6
    ]

    private static let tetrahedronEdges: [(Int, Int)] = [
        (0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)
    ]

    /// Lattice steps of each cell corner from the cell's lower corner. The
    /// corners of one tetrahedron are nested, so of any two the one with
    /// fewer steps is the lower lattice point of their shared edge.
    private static let cornerLatticeSteps: [Int8] = [0, 1, 2, 1, 1, 2, 3, 2]

    /// Intersected edges per case, padded to six entries with `-1` so the table
    /// is a flat fixed-stride array rather than sixteen heap-allocated rows.
    private static let triangleEdgeTable: [Int8] = [
        -1, -1, -1, -1, -1, -1,
         0,  3,  2, -1, -1, -1,
         0,  1,  4, -1, -1, -1,
         1,  4,  2,  2,  4,  3,
         1,  2,  5, -1, -1, -1,
         0,  3,  5,  0,  5,  1,
         0,  2,  5,  0,  5,  4,
         5,  4,  3, -1, -1, -1,
         3,  4,  5, -1, -1, -1,
         4,  5,  0,  5,  2,  0,
         1,  5,  0,  5,  3,  0,
         5,  2,  1, -1, -1, -1,
         3,  4,  2,  2,  4,  1,
         4,  1,  0, -1, -1, -1,
         2,  3,  0, -1, -1, -1,
        -1, -1, -1, -1, -1, -1
    ]

    /// Whether each table triangle swaps its last two corners to face out,
    /// indexed `tetrahedron * 32 + case * 2 + triangle`. Within a tetrahedron
    /// the scalar field is linear, so every triangle of one case faces the
    /// same way wherever the crossings fall; the answer is read once from
    /// midpoint crossings on a unit cell in the mesh frame (column → X,
    /// slice → Y, row → −Z). A sliver's own cross product is rounding noise,
    /// and a collinear one has none, so it cannot decide its winding.
    private static let swapsTriangleCorners: [Bool] = {
        var corners = [Sample](repeating: Sample(position: .zero, value: 0), count: 8)
        corners[0].position = SIMD3(0, 0, 0)
        corners[1].position = SIMD3(1, 0, 0)
        corners[2].position = SIMD3(1, 0, -1)
        corners[3].position = SIMD3(0, 0, -1)
        corners[4].position = SIMD3(0, 1, 0)
        corners[5].position = SIMD3(1, 1, 0)
        corners[6].position = SIMD3(1, 1, -1)
        corners[7].position = SIMD3(0, 1, -1)
        let gradients = [SIMD3<Float>](repeating: .zero, count: 8)
        var swaps = [Bool](repeating: false, count: 6 * 32)
        for tetrahedron in 0..<6 {
            let base = tetrahedron * 4
            for caseIndex in 1..<15 {
                var insideMask = 0
                for local in 0..<4 {
                    let corner = Int(tetrahedronCorners[base + local])
                    let inside = caseIndex & (1 << local) != 0
                    corners[corner].value = inside ? 1 : 0
                    if inside { insideMask |= 1 << corner }
                }
                let outward = surfaceOutwardDirection(base: base, corners: corners, insideMask: insideMask)
                for triangle in 0..<2 {
                    let edges = caseIndex * 6 + triangle * 3
                    guard triangleEdgeTable[edges] >= 0 else { break }
                    let vertices = (0..<3).map { offset in
                        interpolatedVertex(
                            edge: Int(triangleEdgeTable[edges + offset]), base: base,
                            corners: corners, gradients: gradients, threshold: 0.5
                        ).position
                    }
                    let area = cross(vertices[1] - vertices[0], vertices[2] - vertices[0])
                    swaps[tetrahedron * 32 + caseIndex * 2 + triangle] = dot(area, outward) < 0
                }
            }
        }
        return swaps
    }()

    /// `isCancelled` is polled on the extraction workers as well as on the
    /// calling thread, and every poll also reads the calling task's own
    /// cancellation (see `withCallerCancellation`): the default,
    /// `Task.isCancelled`, is always false on a Dispatch worker.
    static func makeMesh(
        volume: DICOMVolume,
        threshold: Double,
        targetLongestDimension: Int,
        maximumTriangleCount: Int = 1_500_000,
        detail: SurfaceDetail = .standard,
        subdivisions: Int = 1,
        maximumWorkerCount: Int = ProcessInfo.processInfo.activeProcessorCount,
        positionOffset: SIMD3<Float> = .zero,
        isCancelled: @Sendable () -> Bool = { Task.isCancelled }
    ) throws -> SkullMesh {
        try withCallerCancellation(isCancelled) { isCancelled in
            try extractMesh(
                volume: volume, threshold: threshold, targetLongestDimension: targetLongestDimension,
                maximumTriangleCount: maximumTriangleCount, detail: detail, subdivisions: subdivisions,
                maximumWorkerCount: maximumWorkerCount, positionOffset: positionOffset, isCancelled: isCancelled
            )
        }
    }

    private static func extractMesh(
        volume: DICOMVolume,
        threshold: Double,
        targetLongestDimension: Int,
        maximumTriangleCount: Int,
        detail: SurfaceDetail,
        subdivisions: Int,
        maximumWorkerCount: Int,
        positionOffset: SIMD3<Float>,
        isCancelled: @Sendable () -> Bool
    ) throws -> SkullMesh {
        guard volume.columns > 1, volume.rows > 1, volume.slices > 1 else {
            throw SkullMeshBuildError.invalidVolume
        }

        let longestDimension = [volume.columns, volume.rows, volume.slices].max() ?? 1
        let target = max(targetLongestDimension, 24)
        let step = max(1, Int(ceil(Double(longestDimension - 1) / Double(target))))
        // A half-voxel lattice follows the trilinearly interpolated scalar
        // field. It adds geometry between acquired samples, without inventing
        // higher-resolution scan or segmentation data.
        let factor = step == 1 ? min(max(subdivisions, 1), 2) : 1
        let xCoordinates = gridCoordinates(length: (volume.columns - 1) * factor + 1, step: step)
        let yCoordinates = gridCoordinates(length: (volume.rows - 1) * factor + 1, step: step)
        let zCoordinates = gridCoordinates(length: (volume.slices - 1) * factor + 1, step: step)

        let center = SIMD3<Float>(
            Float(Double(volume.columns - 1) * volume.info.spacing.column / 2),
            Float(Double(volume.slices - 1) * volume.info.spacing.slice / 2),
            Float(Double(volume.rows - 1) * volume.info.spacing.row / 2)
        )
        // Corner positions depend only on lattice coordinates, so each axis is
        // computed once. Both passes read these same tables, which keeps the
        // counting and writing passes bit-identical.
        let spacingColumn = Float(volume.info.spacing.column)
        let spacingRow = Float(volume.info.spacing.row)
        let spacingSlice = Float(volume.info.spacing.slice)
        let xPositions = xCoordinates.map { Float($0) * spacingColumn / Float(factor) - center.x }
        let yPositions = yCoordinates.map {
            (Float(volume.rows - 1) - Float($0) / Float(factor)) * spacingRow - center.z
        }
        let zPositions = zCoordinates.map { Float($0) * spacingSlice / Float(factor) - center.y }
        // The winding table assumes positive spacings; a negative one mirrors
        // the frame. DICOM loading rejects non-positive spacing, so this is
        // never true in this package's surface builds (only in tests); kept
        // in step with Dental CBCT Studio.
        let mirrorsWinding = [spacingColumn, spacingRow, spacingSlice].filter { $0 < 0 }.count % 2 == 1

        // The isosurface is compared against stored values so the inner loop
        // stays integral; the modality map is affine, so this is equivalent to
        // thresholding modality values.
        let storedThreshold = Float(storedValue(for: threshold, info: volume.info))
        let ascending = volume.info.valueSlope >= 0
        // Averaging half a step in each direction covers the block a decimated
        // grid point stands for without blurring across neighbouring cells.
        let filterRadius = max(0, (step - 1) / 2)

        let slabCount = zCoordinates.count - 1
        guard slabCount > 0 else { throw SkullMeshBuildError.invalidVolume }
        let (maximumVertexCount, vertexLimitOverflow) = maximumTriangleCount
            .multipliedReportingOverflow(by: 3)
        guard maximumTriangleCount > 0, !vertexLimitOverflow else {
            throw SkullMeshBuildError.tooComplex(maximumTriangles: max(maximumTriangleCount, 0))
        }

        // Count exact valid facets before allocating geometry. This pass skips
        // the expensive source gradients and retains only one integer per
        // worker. A second pass writes disjoint spans of the final packed Data,
        // avoiding worker arrays, capacity growth, and a flattening copy.
        let workerCount = min(
            max(ProcessInfo.processInfo.activeProcessorCount, 1),
            max(maximumWorkerCount, 1),
            slabCount
        )
        // Set when a worker overruns the triangle budget or stops early, so
        // the other workers stop too. User cancellation is told apart by
        // testing `isCancelled()` before this flag.
        let stop = WorkerStopFlag()
        let vertexBudget = VertexBudget(maximum: maximumVertexCount)
        let claimBatchVertexCount = min(
            3_072,
            max(3, (maximumTriangleCount / max(workerCount * 4, 1)) * 3)
        )
        if isCancelled() { throw CancellationError() }

        @Sendable func extract(
            worker: Int,
            destination: PackedDestination?,
            firstVertex: Int,
            vertexLimit: Int,
            budget: VertexBudget?,
            collector: PartialCollector
        ) {
            let first = slabCount * worker / workerCount
            let end = slabCount * (worker + 1) / workerCount
            guard first < end, !stop.isSet, !isCancelled() else { return }
            var partial = Partial(destination: destination, firstVertex: firstVertex, vertexLimit: vertexLimit)
            var unclaimedVertexCount = 0
            let planeSize = xCoordinates.count * yCoordinates.count
            var lowerPlane = [Float](repeating: 0, count: planeSize)
            var upperPlane = [Float](repeating: 0, count: planeSize)
            guard samplePlane(
                volume: volume, xCoordinates: xCoordinates, yCoordinates: yCoordinates,
                z: zCoordinates[first], radius: filterRadius, subdivisions: factor,
                into: &lowerPlane, isCancelled: isCancelled
            ) else { return }

            for zOffset in first..<end {
                if stop.isSet || isCancelled() { return }
                guard samplePlane(
                    volume: volume, xCoordinates: xCoordinates, yCoordinates: yCoordinates,
                    z: zCoordinates[zOffset + 1], radius: filterRadius, subdivisions: factor,
                    into: &upperPlane, isCancelled: isCancelled
                ) else { return }
                guard appendSlab(
                    volume: volume,
                    gradientReach: filterRadius + 1,
                    subdivisions: factor,
                    zLower: zCoordinates[zOffset],
                    zUpper: zCoordinates[zOffset + 1],
                    xCoordinates: xCoordinates,
                    yCoordinates: yCoordinates,
                    xPositions: xPositions,
                    yPositions: yPositions,
                    zLowerPosition: zPositions[zOffset],
                    zUpperPosition: zPositions[zOffset + 1],
                    lowerPlane: lowerPlane,
                    upperPlane: upperPlane,
                    storedThreshold: storedThreshold,
                    ascending: ascending,
                    positionOffset: positionOffset,
                    mirrorsWinding: mirrorsWinding,
                    vertexBudget: budget,
                    claimBatchVertexCount: claimBatchVertexCount,
                    unclaimedVertexCount: &unclaimedVertexCount,
                    into: &partial,
                    isCancelled: { stop.isSet || isCancelled() }
                ) else {
                    stop.set()
                    return
                }
                swap(&lowerPlane, &upperPlane)
            }
            if let budget, !budget.claim(unclaimedVertexCount) {
                stop.set()
                return
            }
            collector.store(partial.summary, at: worker)
        }

        let countCollector = PartialCollector(capacity: workerCount)
        DispatchQueue.concurrentPerform(iterations: workerCount) { worker in
            extract(worker: worker, destination: nil, firstVertex: 0,
                    vertexLimit: maximumVertexCount, budget: vertexBudget, collector: countCollector)
        }
        if isCancelled() { throw CancellationError() }
        // Cancellation was tested just above, so a set flag here means a
        // worker ran out of triangle budget.
        guard !stop.isSet else {
            throw SkullMeshBuildError.tooComplex(maximumTriangles: maximumTriangleCount)
        }
        let counted = countCollector.ordered()
        guard counted.count == workerCount else { throw SkullMeshBuildError.invalidVolume }
        var offsets: [Int] = []
        offsets.reserveCapacity(workerCount)
        var vertexCount = 0
        for summary in counted {
            offsets.append(vertexCount)
            let sum = vertexCount.addingReportingOverflow(summary.vertexCount)
            guard !sum.overflow, sum.partialValue <= maximumVertexCount else {
                throw SkullMeshBuildError.tooComplex(maximumTriangles: maximumTriangleCount)
            }
            vertexCount = sum.partialValue
        }
        guard vertexCount > 0 else { throw SkullMeshBuildError.emptySurface }
        let workerOffsets = offsets
        let (packedByteCount, packedByteCountOverflow) = vertexCount
            .multipliedReportingOverflow(by: SkullMesh.bytesPerVector)
        guard !packedByteCountOverflow else {
            throw SkullMeshBuildError.tooComplex(maximumTriangles: maximumTriangleCount)
        }
        if isCancelled() { throw CancellationError() }
        var vertexData = Data(count: packedByteCount)
        var normalData = Data(count: packedByteCount)
        let outputCollector = PartialCollector(capacity: workerCount)
        vertexData.withUnsafeMutableBytes { vertexRaw in
            normalData.withUnsafeMutableBytes { normalRaw in
                // These pointers cannot escape the synchronous concurrentPerform
                // call. Each worker owns exactly its counted, nonoverlapping
                // range; its summary cannot retain a buffer pointer.
                let destination = PackedDestination(
                    vertices: vertexRaw.bindMemory(to: Float.self),
                    normals: normalRaw.bindMemory(to: Float.self),
                    positionOffset: positionOffset
                )
                DispatchQueue.concurrentPerform(iterations: workerCount) { worker in
                    extract(worker: worker, destination: destination,
                            firstVertex: workerOffsets[worker], vertexLimit: counted[worker].vertexCount,
                            budget: nil, collector: outputCollector)
                }
            }
        }
        if isCancelled() { throw CancellationError() }
        let completed = outputCollector.ordered()
        guard !stop.isSet, completed.count == workerCount,
              zip(completed, counted).allSatisfy({ pair in pair.0.vertexCount == pair.1.vertexCount }) else {
            // A count/write mismatch must never return partially initialized
            // or out-of-range geometry, even for a misbehaving mutable source.
            throw SkullMeshBuildError.invalidVolume
        }
        var boundsMinimum = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var boundsMaximum = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        for summary in completed where summary.vertexCount > 0 {
            boundsMinimum = SIMD3(min(boundsMinimum.x, summary.boundsMinimum.x),
                                  min(boundsMinimum.y, summary.boundsMinimum.y),
                                  min(boundsMinimum.z, summary.boundsMinimum.z))
            boundsMaximum = SIMD3(max(boundsMaximum.x, summary.boundsMaximum.x),
                                  max(boundsMaximum.y, summary.boundsMaximum.y),
                                  max(boundsMaximum.z, summary.boundsMaximum.z))
        }

        return SkullMesh(
            vertexData: vertexData,
            normalData: normalData,
            vertexCount: vertexCount,
            threshold: threshold,
            voxelStep: step,
            detail: detail,
            boundsMinimum: boundsMinimum,
            boundsMaximum: boundsMaximum,
            surfaceSubdivisions: factor
        )
    }

    /// Extracts the surface between two sampled planes.
    ///
    /// Gradients are the expensive part of sampling — six extra voxel reads per
    /// point — so they are computed only for the cells that actually straddle
    /// the isosurface, which is a small fraction of the grid.
    private static func appendSlab(
        volume: DICOMVolume,
        gradientReach: Int,
        subdivisions: Int,
        zLower: Int,
        zUpper: Int,
        xCoordinates: [Int],
        yCoordinates: [Int],
        xPositions: [Float],
        yPositions: [Float],
        zLowerPosition: Float,
        zUpperPosition: Float,
        lowerPlane: [Float],
        upperPlane: [Float],
        storedThreshold: Float,
        ascending: Bool,
        positionOffset: SIMD3<Float>,
        mirrorsWinding: Bool,
        vertexBudget: VertexBudget?,
        claimBatchVertexCount: Int,
        unclaimedVertexCount: inout Int,
        into partial: inout Partial,
        isCancelled: @Sendable () -> Bool
    ) -> Bool {
        let planeWidth = xCoordinates.count
        var corners = [Sample](repeating: Sample(position: .zero, value: 0), count: 8)
        var cornerVoxels = [SIMD3<Int32>](repeating: .zero, count: 8)
        var gradients = [SIMD3<Float>](repeating: .zero, count: 8)
        var gradientsReady = false
        let sampler = VoxelSampler(volume: volume)

        for yOffset in 0..<(yCoordinates.count - 1) {
            if isCancelled() { return false }
            let lowerRow = yOffset * planeWidth
            let upperRow = (yOffset + 1) * planeWidth
            let y0 = yCoordinates[yOffset]
            let y1 = yCoordinates[yOffset + 1]

            for xOffset in 0..<(xCoordinates.count - 1) {
                corners[0].value = lowerPlane[lowerRow + xOffset]
                corners[1].value = lowerPlane[lowerRow + xOffset + 1]
                corners[2].value = lowerPlane[upperRow + xOffset + 1]
                corners[3].value = lowerPlane[upperRow + xOffset]
                corners[4].value = upperPlane[lowerRow + xOffset]
                corners[5].value = upperPlane[lowerRow + xOffset + 1]
                corners[6].value = upperPlane[upperRow + xOffset + 1]
                corners[7].value = upperPlane[upperRow + xOffset]

                // Cells wholly inside or outside the surface are the vast
                // majority; rejecting them before any gradient work is what
                // makes the lazy gradient pay off.
                var insideMask = 0
                for index in 0..<8 where isInside(corners[index].value, storedThreshold, ascending) {
                    insideMask |= 1 << index
                }
                if insideMask == 0 || insideMask == 0xFF { continue }

                // Positions use the mesh frame: (column, depth, vertical).
                let px0 = xPositions[xOffset]
                let px1 = xPositions[xOffset + 1]
                let py0 = yPositions[yOffset]
                let py1 = yPositions[yOffset + 1]
                corners[0].position = SIMD3(px0, zLowerPosition, py0)
                corners[1].position = SIMD3(px1, zLowerPosition, py0)
                corners[2].position = SIMD3(px1, zLowerPosition, py1)
                corners[3].position = SIMD3(px0, zLowerPosition, py1)
                corners[4].position = SIMD3(px0, zUpperPosition, py0)
                corners[5].position = SIMD3(px1, zUpperPosition, py0)
                corners[6].position = SIMD3(px1, zUpperPosition, py1)
                corners[7].position = SIMD3(px0, zUpperPosition, py1)

                let x0 = xCoordinates[xOffset]
                let x1 = xCoordinates[xOffset + 1]
                cornerVoxels[0] = SIMD3(Int32(x0), Int32(y0), Int32(zLower))
                cornerVoxels[1] = SIMD3(Int32(x1), Int32(y0), Int32(zLower))
                cornerVoxels[2] = SIMD3(Int32(x1), Int32(y1), Int32(zLower))
                cornerVoxels[3] = SIMD3(Int32(x0), Int32(y1), Int32(zLower))
                cornerVoxels[4] = SIMD3(Int32(x0), Int32(y0), Int32(zUpper))
                cornerVoxels[5] = SIMD3(Int32(x1), Int32(y0), Int32(zUpper))
                cornerVoxels[6] = SIMD3(Int32(x1), Int32(y1), Int32(zUpper))
                cornerVoxels[7] = SIMD3(Int32(x0), Int32(y1), Int32(zUpper))
                gradientsReady = false

                for tetrahedron in 0..<6 {
                    let base = tetrahedron * 4
                    var caseIndex = 0
                    for local in 0..<4 {
                        let corner = Int(tetrahedronCorners[base + local])
                        if insideMask & (1 << corner) != 0 { caseIndex |= 1 << local }
                    }
                    if caseIndex == 0 || caseIndex == 15 { continue }

                    if !partial.isCounting, !gradientsReady {
                        for index in 0..<8 {
                            gradients[index] = outwardGradient(
                                volume: volume,
                                sampler: sampler,
                                x: Double(cornerVoxels[index].x) / Double(subdivisions),
                                y: Double(cornerVoxels[index].y) / Double(subdivisions),
                                z: Double(cornerVoxels[index].z) / Double(subdivisions),
                                reach: max(gradientReach, 1),
                                ascending: ascending
                            )
                        }
                        gradientsReady = true
                    }

                    let outwardDirection: SIMD3<Float> = partial.isCounting ? .zero : surfaceOutwardDirection(
                        base: base,
                        corners: corners,
                        insideMask: insideMask
                    )
                    let edgeBase = caseIndex * 6

                    for triangleOffset in stride(from: 0, to: 6, by: 3) {
                        let firstEdge = triangleEdgeTable[edgeBase + triangleOffset]
                        if firstEdge < 0 { break }

                        var first = interpolatedVertex(
                            edge: Int(firstEdge), base: base, corners: corners,
                            gradients: gradients, threshold: storedThreshold
                        )
                        var second = interpolatedVertex(
                            edge: Int(triangleEdgeTable[edgeBase + triangleOffset + 1]),
                            base: base, corners: corners,
                            gradients: gradients, threshold: storedThreshold
                        )
                        var third = interpolatedVertex(
                            edge: Int(triangleEdgeTable[edgeBase + triangleOffset + 2]),
                            base: base, corners: corners,
                            gradients: gradients, threshold: storedThreshold
                        )

                        // Only a triangle with two corners at one written
                        // position (after the crop offset) is skipped: it
                        // collapses an edge its neighbours then share. A
                        // sliver whose corners all differ is kept; dropping
                        // it opened a crack.
                        let firstWritten = first.position + positionOffset
                        let secondWritten = second.position + positionOffset
                        let thirdWritten = third.position + positionOffset
                        if firstWritten == secondWritten || secondWritten == thirdWritten
                            || thirdWritten == firstWritten { continue }
                        if !partial.isCounting {
                            var faceNormal = normalizedCross(
                                second.position - first.position,
                                third.position - first.position
                            )
                            if swapsTriangleCorners[tetrahedron * 32 + caseIndex * 2 + triangleOffset / 3]
                                != mirrorsWinding {
                                swap(&second, &third)
                                faceNormal = -faceNormal
                            }
                            // A sliver's cross product has no reliable
                            // direction; the cell's outward one stands in.
                            if squaredMagnitude(faceNormal) == 0 || dot(faceNormal, outwardDirection) < 0 {
                                faceNormal = normalized(outwardDirection)
                            }
                            first = oriented(first, fallback: faceNormal)
                            second = oriented(second, fallback: faceNormal)
                            third = oriented(third, fallback: faceNormal)
                        }
                        guard partial.append(first, second, third) else { return false }
                        if let vertexBudget {
                            unclaimedVertexCount += 3
                            if unclaimedVertexCount >= claimBatchVertexCount {
                                guard vertexBudget.claim(unclaimedVertexCount) else { return false }
                                unclaimedVertexCount = 0
                            }
                        }
                    }
                }
            }
        }
        return true
    }

    @inline(__always)
    private static func isInside(_ value: Float, _ threshold: Float, _ ascending: Bool) -> Bool {
        ascending ? value >= threshold : value <= threshold
    }

    /// Converts a modality threshold back into the stored value the volume
    /// holds, so comparisons avoid a multiply per voxel.
    private static func storedValue(for modalityValue: Double, info: DICOMSeriesInfo) -> Double {
        guard info.valueSlope != 0 else { return 0 }
        return (modalityValue - info.valueIntercept) / info.valueSlope
    }

    private static func gridCoordinates(length: Int, step: Int) -> [Int] {
        var coordinates = Array(stride(from: 0, to: length - 1, by: step))
        if coordinates.last != length - 1 {
            coordinates.append(length - 1)
        }
        return coordinates
    }

    /// Samples one decimated plane.
    ///
    /// With a step above one, reading a single voxel per grid point throws away
    /// all the others and aliases CBCT noise straight into the surface. Each
    /// grid point instead averages the block it represents, which both uses the
    /// full acquisition and suppresses speckle before the isosurface is cut.
    private static func samplePlane(
        volume: DICOMVolume,
        xCoordinates: [Int],
        yCoordinates: [Int],
        z: Int,
        radius: Int,
        subdivisions: Int,
        into samples: inout [Float],
        isCancelled: @Sendable () -> Bool
    ) -> Bool {
        let rows = volume.rows
        let columns = volume.columns
        let slices = volume.slices
        let voxelsPerSlice = rows * columns

        let zFirst = max(z - radius, 0)
        let zLast = min(z + radius, slices - 1)

        return volume.withVoxels { voxels in
            var index = 0
            for y in yCoordinates {
                if isCancelled() { return false }
                let yFirst = max(y - radius, 0)
                let yLast = min(y + radius, rows - 1)
                for x in xCoordinates {
                    if subdivisions > 1 {
                        let x0 = x / subdivisions, y0 = y / subdivisions, z0 = z / subdivisions
                        let x1 = min(x0 + 1, columns - 1)
                        let y1 = min(y0 + 1, rows - 1)
                        let z1 = min(z0 + 1, slices - 1)
                        let fx = Float(x % subdivisions) / Float(subdivisions)
                        let fy = Float(y % subdivisions) / Float(subdivisions)
                        let fz = Float(z % subdivisions) / Float(subdivisions)
                        func sample(_ sx: Int, _ sy: Int, _ sz: Int) -> Float {
                            Float(voxels[sz * voxelsPerSlice + sy * columns + sx])
                        }
                        let a = sample(x0, y0, z0) * (1 - fx) + sample(x1, y0, z0) * fx
                        let b = sample(x0, y1, z0) * (1 - fx) + sample(x1, y1, z0) * fx
                        let c = sample(x0, y0, z1) * (1 - fx) + sample(x1, y0, z1) * fx
                        let d = sample(x0, y1, z1) * (1 - fx) + sample(x1, y1, z1) * fx
                        samples[index] = (a * (1 - fy) + b * fy) * (1 - fz) + (c * (1 - fy) + d * fy) * fz
                        index += 1
                        continue
                    }
                    if radius == 0 {
                        samples[index] = Float(voxels[z * voxelsPerSlice + y * columns + x])
                        index += 1
                        continue
                    }

                    let xFirst = max(x - radius, 0)
                    let xLast = min(x + radius, columns - 1)
                    var total: Float = 0
                    var count: Float = 0
                    for sampleZ in zFirst...zLast {
                        let sliceBase = sampleZ * voxelsPerSlice
                        for sampleY in yFirst...yLast {
                            let rowBase = sliceBase + sampleY * columns
                            for sampleX in xFirst...xLast {
                                total += Float(voxels[rowBase + sampleX])
                                count += 1
                            }
                        }
                    }
                    samples[index] = total / count
                    index += 1
                }
            }
            return true
        }
    }

    /// Central difference over the sampling step, so shading follows the same
    /// scale the surface was extracted at rather than single-voxel noise.
    private static func outwardGradient(
        volume: DICOMVolume,
        sampler: VoxelSampler,
        x: Double,
        y: Double,
        z: Double,
        reach: Int,
        ascending: Bool
    ) -> SIMD3<Float> {
        let reach = Double(reach)
        let xBefore = max(0, x - reach)
        let xAfter = min(Double(volume.columns - 1), x + reach)
        let yBefore = max(0, y - reach)
        let yAfter = min(Double(volume.rows - 1), y + reach)
        let zBefore = max(0, z - reach)
        let zAfter = min(Double(volume.slices - 1), z + reach)

        // Half-voxel surface corners must sample the gradient at that same
        // position; flooring them to the preceding source voxel biased the
        // normals. Reuse the scalar field's trilinear sampler; vertex
        // positions and threshold decisions remain unchanged.
        let samplesAreNative = x == Double(Int(x))
            && y == Double(Int(y)) && z == Double(Int(z))
        let changes = volume.withVoxels { voxels in
            @inline(__always)
            func sample(_ x: Double, _ y: Double, _ z: Double) -> Float {
                // At a native-grid corner each of the six neighbours is read
                // straight from the stored voxels; the clipped neighbours stay
                // integral when the center is.
                if samplesAreNative {
                    return Float(voxels[(Int(z) * volume.rows + Int(y)) * volume.columns + Int(x)])
                }
                return sampler.storedValue(voxels: voxels, x: x, y: y, z: z) ?? 0
            }
            let xChange = derivative(
                before: sample(xBefore, y, z),
                after: sample(xAfter, y, z),
                distance: Float((xAfter - xBefore) * volume.info.spacing.column)
            )
            let yChange = derivative(
                before: sample(x, yBefore, z),
                after: sample(x, yAfter, z),
                distance: Float((yAfter - yBefore) * volume.info.spacing.row)
            )
            let zChange = derivative(
                before: sample(x, y, zBefore),
                after: sample(x, y, zAfter),
                distance: Float((zAfter - zBefore) * volume.info.spacing.slice)
            )
            return SIMD3(xChange, yChange, zChange)
        }

        // The inside of the isosurface is its high-valued side, so negating
        // the stored-value gradient points normals outward. A negative
        // rescale slope flips which stored-value side is inside. The source
        // row axis is reversed when mapped onto the mesh frame's Z axis.
        let sign: Float = ascending ? -1 : 1
        return SIMD3<Float>(sign * changes.x, sign * changes.z, -sign * changes.y)
    }

    @inline(__always)
    private static func derivative(before: Float, after: Float, distance: Float) -> Float {
        guard distance > 0 else { return 0 }
        return (after - before) / distance
    }

    /// The crossing on one lattice edge. Neighbouring tetrahedra and cells
    /// share each edge but list its endpoints in either order, so the edge
    /// is always interpolated from its lower lattice point: every copy of a
    /// shared vertex, and of its normal, then has the same bits and the soup
    /// welds closed by exact position (interpolating from either end left
    /// sub-micron cracks along most edges).
    @inline(__always)
    private static func interpolatedVertex(
        edge: Int,
        base: Int,
        corners: [Sample],
        gradients: [SIMD3<Float>],
        threshold: Float
    ) -> SurfaceVertex {
        let endpoints = tetrahedronEdges[edge]
        var firstCorner = Int(tetrahedronCorners[base + endpoints.0])
        var secondCorner = Int(tetrahedronCorners[base + endpoints.1])
        if cornerLatticeSteps[secondCorner] < cornerLatticeSteps[firstCorner] {
            swap(&firstCorner, &secondCorner)
        }
        let first = corners[firstCorner]
        let second = corners[secondCorner]
        let denominator = second.value - first.value
        let amount = abs(denominator) > 0.000_001
            ? min(max((threshold - first.value) / denominator, 0), 1)
            : 0.5
        return SurfaceVertex(
            position: first.position + (second.position - first.position) * amount,
            normal: normalized(
                gradients[firstCorner] + (gradients[secondCorner] - gradients[firstCorner]) * amount
            )
        )
    }

    @inline(__always)
    private static func oriented(
        _ vertex: SurfaceVertex,
        fallback: SIMD3<Float>
    ) -> SurfaceVertex {
        guard squaredMagnitude(vertex.normal) > 0 else {
            return SurfaceVertex(position: vertex.position, normal: fallback)
        }
        let normal = dot(vertex.normal, fallback) < 0 ? -vertex.normal : vertex.normal
        return SurfaceVertex(position: vertex.position, normal: normal)
    }

    @inline(__always)
    private static func surfaceOutwardDirection(
        base: Int,
        corners: [Sample],
        insideMask: Int
    ) -> SIMD3<Float> {
        var insideCenter = SIMD3<Float>.zero
        var outsideCenter = SIMD3<Float>.zero
        var insideCount: Float = 0
        var outsideCount: Float = 0

        for local in 0..<4 {
            let corner = Int(tetrahedronCorners[base + local])
            if insideMask & (1 << corner) != 0 {
                insideCenter += corners[corner].position
                insideCount += 1
            } else {
                outsideCenter += corners[corner].position
                outsideCount += 1
            }
        }

        guard insideCount > 0, outsideCount > 0 else { return .zero }
        return outsideCenter / outsideCount - insideCenter / insideCount
    }

    @inline(__always)
    private static func normalizedCross(_ lhs: SIMD3<Float>, _ rhs: SIMD3<Float>) -> SIMD3<Float> {
        let product = cross(lhs, rhs)
        let magnitude = sqrt(squaredMagnitude(product))
        guard magnitude > 0.000_001 else { return .zero }
        return product / magnitude
    }

    @inline(__always)
    private static func cross(_ lhs: SIMD3<Float>, _ rhs: SIMD3<Float>) -> SIMD3<Float> {
        SIMD3<Float>(
            lhs.y * rhs.z - lhs.z * rhs.y,
            lhs.z * rhs.x - lhs.x * rhs.z,
            lhs.x * rhs.y - lhs.y * rhs.x
        )
    }

    @inline(__always)
    private static func normalized(_ vector: SIMD3<Float>) -> SIMD3<Float> {
        let magnitude = sqrt(squaredMagnitude(vector))
        guard magnitude > 0.000_001 else { return .zero }
        return vector / magnitude
    }

    @inline(__always)
    private static func squaredMagnitude(_ vector: SIMD3<Float>) -> Float {
        vector.x * vector.x + vector.y * vector.y + vector.z * vector.z
    }

    @inline(__always)
    private static func dot(_ lhs: SIMD3<Float>, _ rhs: SIMD3<Float>) -> Float {
        lhs.x * rhs.x + lhs.y * rhs.y + lhs.z * rhs.z
    }
}

/// Count and bounds only; no worker summary owns or points into geometry.
private struct SkullMeshBuilderSummary: Sendable {
    var vertexCount = 0
    var boundsMinimum = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
    var boundsMaximum = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
}

/// Collects bounded worker metadata in source-slab order.
private final class PartialCollector: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [Int: SkullMeshBuilderSummary] = [:]
    private let capacity: Int

    init(capacity: Int) {
        self.capacity = capacity
        storage.reserveCapacity(capacity)
    }

    func store(_ partial: SkullMeshBuilderSummary, at index: Int) {
        lock.lock()
        storage[index] = partial
        lock.unlock()
    }

    func ordered() -> [SkullMeshBuilderSummary] {
        lock.lock()
        defer { lock.unlock() }
        return (0..<capacity).compactMap { storage[$0] }
    }
}

/// One vertex budget shared by all extraction workers, so together they
/// never claim more than the triangle limit allows. A limit per worker would
/// multiply the worst-case memory by the number of workers.
private final class VertexBudget: @unchecked Sendable {
    private let lock = NSLock()
    private var remaining: Int

    init(maximum: Int) {
        remaining = maximum
    }

    func claim(_ count: Int) -> Bool {
        guard count >= 0 else { return false }
        lock.lock()
        defer { lock.unlock() }
        guard count <= remaining else { return false }
        remaining -= count
        return true
    }
}
