// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

// Parts of this file are derived from VTK's vtkWindowedSincPolyDataFilter:
// the filter coefficient search (`filterCoefficients(passBand:order:)`), the
// Chebyshev iteration that applies the filter, and the bounding-box
// normalization of coordinates.
//
// VTK is Copyright (c) 1993-2015 Ken Martin, Will Schroeder, Bill Lorensen,
// and is distributed under the BSD-3-Clause license. See
// THIRD_PARTY_NOTICES.md for the full license text.

import Foundation

/// Taubin's windowed-sinc low-pass filter for shared-vertex surfaces, ported
/// from VTK's `vtkWindowedSincPolyDataFilter` with the settings 3D Slicer uses
/// when it turns a labelmap into a closed surface.
///
/// Plain Laplacian smoothing shrinks a surface and λ|μ smoothing inflates thin
/// tubes. This filter applies a windowed Chebyshev approximation of an ideal
/// low-pass response to the umbrella operator instead, so the voxel staircase
/// (high frequencies) goes while the shape (low frequencies), and with it the
/// volume and wall thickness, stays put.
///
/// As in Slicer: Nuttall window (VTK's default), coordinates normalized to the
/// bounding box, feature-edge and boundary smoothing off. Non-manifold
/// smoothing is off too, so a vertex on an edge used by one triangle or by
/// three or more is fixed; every vertex of a closed manifold surface is
/// smoothed. One deliberate difference from VTK: fixed vertices keep their
/// exact input position, where VTK scales them by the filter's DC gain (within
/// 1e-5 of one at the default settings).
///
/// The pass band is a frequency of the mesh graph, not of space, so the same
/// setting smooths a coarser tessellation further in millimetres. At the
/// defaults a staircase tube 1.5 edges in radius loses about 60% of its
/// volume, while one 3 edges in radius loses under 4%.
enum SurfaceSmoother {
    struct Parameters: Sendable, Equatable {
        /// VTK's `k_PB` on the umbrella operator's [0, 2] spectrum. Slicer maps
        /// its smoothing factor f to 10^(-4f), so its default 0.5 gives 0.01.
        /// Like Slicer at factor 0, a pass band of 1 or more leaves the mesh
        /// unchanged; so does a non-positive or NaN value.
        var passBand: Double = 0.01
        /// Chebyshev order. Slicer uses 20 + 40f, which is 40 at its default.
        /// Zero or fewer leaves the mesh unchanged, as in VTK.
        var iterations: Int = 40
        /// Millimetres. After filtering, a vertex that moved further than this
        /// is pulled back along its displacement onto a sphere of this radius
        /// around its input position. The bound holds to the Float rounding of
        /// the stored coordinate. `nil`, NaN or infinity disables the clamp.
        var maximumDisplacement: Float? = nil

        static let standard = Parameters()
    }

    /// Smooths positions only: the result shares `mesh.indices`.
    ///
    /// The Chebyshev terms and the filter sum are Float in normalized
    /// coordinates. Normalizing first keeps every term within the unit box, so
    /// on a 140 mm surface a Float run stays within 4e-5 mm of a Double one,
    /// far below the 0.05 mm decimation bound, at half the working memory
    /// (four 16-byte vectors per vertex). The frame transform itself is Double.
    ///
    /// - Throws: `SkullMeshBuildError.invalidVolume` when an index is out of
    ///   range or a position is not finite; `CancellationError` when
    ///   `isCancelled` returns true, checked before every iteration.
    static func windowedSinc(
        _ mesh: IndexedSurfaceMesh,
        parameters: Parameters = .standard,
        isCancelled: @Sendable () -> Bool = { false }
    ) throws -> IndexedSurfaceMesh {
        var stencil: SmoothingStencil?
        return try windowedSinc(mesh, parameters: parameters, stencil: &stencil, isCancelled: isCancelled)
    }

    /// `windowedSinc` sharing its stencil with later passes over the same
    /// indices, such as the rim passes: a given `stencil` must be the
    /// `SmoothingStencil` of `mesh` and is used as is; otherwise the one the
    /// filter builds is left in it (nil when the filter does not run).
    static func windowedSinc(
        _ mesh: IndexedSurfaceMesh,
        parameters: Parameters = .standard,
        stencil sharedStencil: inout SmoothingStencil?,
        isCancelled: @Sendable () -> Bool = { false }
    ) throws -> IndexedSurfaceMesh {
        guard mesh.hasValidIndices, mesh.hasFinitePositions else {
            throw SkullMeshBuildError.invalidVolume
        }
        let order = parameters.iterations
        guard !mesh.isEmpty, order > 0, parameters.passBand > 0, parameters.passBand < 1 else {
            return mesh
        }
        if isCancelled() { throw CancellationError() }

        // VTK smooths on with a warning when its σ search diverges (only orders
        // 2 and 3, at some pass bands), and the result can explode; stop instead.
        guard let coefficients = filterCoefficients(passBand: parameters.passBand, order: order)?.map(Float.init) else {
            return mesh
        }
        let vertexCount = mesh.vertexCount
        let stencil: SmoothingStencil
        if let sharedStencil, sharedStencil.offsets.count == vertexCount + 1 {
            stencil = sharedStencil
        } else {
            stencil = try SmoothingStencil(mesh, isCancelled: isCancelled)
            sharedStencil = stencil
        }
        let frame = NormalizedFrame(mesh.positions)

        // Three rotating Chebyshev terms plus the running filter output.
        let storage = UnsafeMutablePointer<SIMD3<Float>>.allocate(capacity: vertexCount * 4)
        storage.initialize(repeating: .zero, count: vertexCount * 4)
        defer { storage.deallocate() }
        var previous = storage
        var current = storage + vertexCount
        var next = storage + 2 * vertexCount
        let output = storage + 3 * vertexCount
        mesh.positions.withUnsafeBufferPointer { positions in
            for vertex in 0..<vertexCount {
                previous[vertex] = frame.normalized(positions[vertex])
            }
        }

        try stencil.offsets.withUnsafeBufferPointer { offsets in
            try stencil.neighbours.withUnsafeBufferPointer { neighbours in
                let topology = StencilPointers(offsets: offsets.baseAddress!, neighbours: neighbours.baseAddress!)
                if isCancelled() { throw CancellationError() }
                let first = ChebyshevStep(
                    topology: topology, previous: previous, current: previous, next: current,
                    output: output, coefficient: coefficients[1], initialCoefficient: coefficients[0]
                )
                forEachChunk(vertexCount) { first.runFirst($0) }
                for term in stride(from: 2, through: order, by: 1) {
                    if isCancelled() { throw CancellationError() }
                    let step = ChebyshevStep(
                        topology: topology, previous: previous, current: current, next: next,
                        output: output, coefficient: coefficients[term], initialCoefficient: 0
                    )
                    forEachChunk(vertexCount) { step.run($0) }
                    (previous, current, next) = (current, next, previous)
                }
            }
        }
        if isCancelled() { throw CancellationError() }

        let limit = parameters.maximumDisplacement.flatMap { $0.isNaN ? nil : Double(max(0, $0)) }
        var smoothed = mesh.positions
        stencil.offsets.withUnsafeBufferPointer { offsets in
            smoothed.withUnsafeMutableBufferPointer { positions in
                for vertex in 0..<vertexCount where offsets[vertex] < offsets[vertex + 1] {
                    let input = SIMD3<Double>(positions[vertex])
                    var position = frame.restored(output[vertex])
                    if let limit {
                        let displacement = position - input
                        let squared = (displacement * displacement).sum()
                        if squared > limit * limit {
                            position = input + displacement * (limit / squared.squareRoot())
                        }
                    }
                    positions[vertex] = SIMD3<Float>(position)
                }
            }
        }
        return IndexedSurfaceMesh(positions: smoothed, indices: mesh.indices)
    }

    /// VTK's coefficient search, kept step for step: Chebyshev coefficients of
    /// a Nuttall-windowed ideal low-pass whose cutoff is offset by σ. Newton
    /// steps on σ (using the series' Chebyshev derivative, as VTK does) stop
    /// once the gain at the pass band is within 1e-3 of one, or after 500
    /// steps. That early stop sets Slicer's effective cutoff (at the defaults,
    /// gain 0.59 at k = 0.1); solving for σ exactly would pass a band several
    /// times wider. Returns `order + 1` coefficients, or nil when the search
    /// fails for an order above one (VTK accepts order one at σ = 0).
    static func filterCoefficients(passBand: Double, order: Int) -> [Double]? {
        precondition(order > 0)
        let thetaPassBand = acos(1 - 0.5 * passBand)
        let window = (0...order).map { index -> Double in
            let angle = Double(index) * .pi / Double(order + 1)
            return 0.355768 + 0.487396 * cos(angle) + 0.144232 * cos(2 * angle) + 0.012604 * cos(3 * angle)
        }
        var coefficients = [Double](repeating: 0, count: order + 1)
        var derivative = [Double](repeating: 0, count: order + 1)
        var sigma = 0.0
        var gain = 0.0
        var done = false
        var step = 0
        while !done, step < 500 {
            step += 1
            coefficients[0] = window[0] * (thetaPassBand + sigma) / .pi
            for index in stride(from: 1, through: order, by: 1) {
                let i = Double(index)
                coefficients[index] = 2 * window[index] * sin(i * (thetaPassBand + sigma)) / (i * .pi)
            }
            derivative[order] = 0
            derivative[order - 1] = 0
            if order > 1 {
                derivative[order - 2] = 2 * Double(order - 1) * coefficients[order - 1]
            }
            for index in stride(from: order - 3, through: 0, by: -1) {
                derivative[index] = derivative[index + 2] + 2 * Double(index + 1) * coefficients[index + 1]
            }
            gain = coefficients[0]
            var slope = derivative[0]
            for index in stride(from: 1, through: order, by: 1) {
                let basis = index == 1 ? 1 - 0.5 * passBand : cos(Double(index) * thetaPassBand)
                gain += coefficients[index] * basis
                slope += derivative[index] * basis
            }
            if order > 1 {
                if abs(gain - 1) >= 1e-3 {
                    sigma -= (gain - 1) / slope
                } else {
                    done = true
                }
            } else {
                // A first-order series has no useful derivative; VTK keeps σ = 0.
                done = true
                sigma = 0
            }
        }
        guard order == 1 || abs(gain - 1) < 1e-3, coefficients.allSatisfy(\.isFinite) else { return nil }
        return coefficients
    }

    /// Runs `body` over disjoint vertex ranges, in parallel once the mesh is
    /// big enough to repay the dispatch. Each vertex's result depends only on
    /// the previous terms, so the output is identical for any split.
    private static func forEachChunk(_ count: Int, _ body: @Sendable (Range<Int>) -> Void) {
        let workers = min(ProcessInfo.processInfo.activeProcessorCount, count / 32_768)
        guard workers > 1 else {
            body(0..<count)
            return
        }
        let chunks = workers * 4
        DispatchQueue.concurrentPerform(iterations: chunks) { chunk in
            body((chunk * count / chunks)..<((chunk + 1) * count / chunks))
        }
    }
}

/// Centres and scales coordinates to the bounding box, as VTK's
/// `NormalizeCoordinates` does. The filter's DC gain is not exactly one, so
/// without centring it would shift the whole surface away from the origin.
private struct NormalizedFrame {
    let center: SIMD3<Double>
    let length: Double

    init(_ positions: [SIMD3<Float>]) {
        var minimum = SIMD3<Double>(repeating: .greatestFiniteMagnitude)
        var maximum = SIMD3<Double>(repeating: -.greatestFiniteMagnitude)
        for position in positions {
            let point = SIMD3<Double>(position)
            minimum = pointwiseMin(minimum, point)
            maximum = pointwiseMax(maximum, point)
        }
        let extent = maximum - minimum
        let diagonal = (extent * extent).sum().squareRoot()
        center = (minimum + maximum) / 2
        length = diagonal.isFinite && diagonal > 0 ? diagonal : 1
    }

    func normalized(_ position: SIMD3<Float>) -> SIMD3<Float> {
        SIMD3<Float>((SIMD3<Double>(position) - center) / length)
    }

    func restored(_ position: SIMD3<Float>) -> SIMD3<Double> {
        SIMD3<Double>(position) * length + center
    }
}

/// Unique-edge neighbour lists in CSR form. A vertex's stencil is empty, which
/// holds it fixed, when one of its edges is used by one triangle (boundary) or
/// by three or more (non-manifold), when it has no triangles, or when it is a
/// corner of a triangle with a repeated index.
struct SmoothingStencil {
    /// `offsets[v]..<offsets[v + 1]` addresses vertex v's neighbours.
    var offsets: [Int]
    var neighbours: [UInt32]

    init(_ mesh: IndexedSurfaceMesh, isCancelled: @Sendable () -> Bool) throws {
        let vertexCount = mesh.vertexCount
        var offsets = [Int](repeating: 0, count: vertexCount + 1)
        var pinned = [Bool](repeating: false, count: vertexCount)
        mesh.indices.withUnsafeBufferPointer { indices in
            for base in stride(from: 0, to: indices.count, by: 3) {
                let a = Int(indices[base]), b = Int(indices[base + 1]), c = Int(indices[base + 2])
                if a == b || b == c || a == c {
                    pinned[a] = true
                    pinned[b] = true
                    pinned[c] = true
                    continue
                }
                offsets[a + 1] += 2
                offsets[b + 1] += 2
                offsets[c + 1] += 2
            }
        }
        for vertex in 0..<vertexCount {
            offsets[vertex + 1] += offsets[vertex]
        }
        if isCancelled() { throw CancellationError() }

        // Each triangle lists its other two corners under every corner, so a
        // neighbour appears once per triangle sharing that edge.
        var neighbours = [UInt32](repeating: 0, count: offsets[vertexCount])
        var cursor = Array(offsets[0..<vertexCount])
        mesh.indices.withUnsafeBufferPointer { indices in
            neighbours.withUnsafeMutableBufferPointer { list in
                cursor.withUnsafeMutableBufferPointer { cursor in
                    func append(_ corner: UInt32, _ first: UInt32, _ second: UInt32) {
                        let slot = cursor[Int(corner)]
                        list[slot] = first
                        list[slot + 1] = second
                        cursor[Int(corner)] = slot + 2
                    }
                    for base in stride(from: 0, to: indices.count, by: 3) {
                        let a = indices[base], b = indices[base + 1], c = indices[base + 2]
                        if a == b || b == c || a == c { continue }
                        append(a, b, c)
                        append(b, c, a)
                        append(c, a, b)
                    }
                }
            }
        }
        cursor = []
        if isCancelled() { throw CancellationError() }

        // Sorting groups the uses of each edge. A smoothed vertex has every
        // neighbour exactly twice, so its unique list is every other entry and
        // can be compacted in place behind the read position.
        var written = 0
        neighbours.withUnsafeMutableBufferPointer { list in
            for vertex in 0..<vertexCount {
                let start = offsets[vertex], end = offsets[vertex + 1]
                offsets[vertex] = written
                guard !pinned[vertex], end > start else { continue }
                Self.sort(list, start, end)
                var manifold = true
                var entry = start
                while entry < end {
                    if entry + 1 >= end || list[entry] != list[entry + 1]
                        || (entry + 2 < end && list[entry + 2] == list[entry]) {
                        manifold = false
                        break
                    }
                    entry += 2
                }
                guard manifold else { continue }
                for entry in stride(from: start, to: end, by: 2) {
                    list[written] = list[entry]
                    written += 1
                }
            }
        }
        offsets[vertexCount] = written
        self.offsets = offsets
        // A copy, not removeLast, so the doubled build list is released.
        self.neighbours = Array(neighbours[0..<written])
    }

    /// Insertion sort for the usual dozen entries; the library sort for rare
    /// high-valence fans.
    private static func sort(_ list: UnsafeMutableBufferPointer<UInt32>, _ start: Int, _ end: Int) {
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
}

/// Read-only CSR pointers shared by the parallel workers.
private struct StencilPointers: @unchecked Sendable {
    let offsets: UnsafePointer<Int>
    let neighbours: UnsafePointer<UInt32>
}

/// One term of the Chebyshev recurrence over a vertex range. Workers read
/// `previous` and `current` and write only their own vertices of `next` and
/// `output`, so the ranges never overlap.
private struct ChebyshevStep: @unchecked Sendable {
    let topology: StencilPointers
    let previous: UnsafeMutablePointer<SIMD3<Float>>
    let current: UnsafeMutablePointer<SIMD3<Float>>
    let next: UnsafeMutablePointer<SIMD3<Float>>
    let output: UnsafeMutablePointer<SIMD3<Float>>
    let coefficient: Float
    let initialCoefficient: Float

    /// Umbrella operator K x = x − mean(neighbours); zero for a fixed vertex.
    @inline(__always)
    private func laplacian(_ terms: UnsafeMutablePointer<SIMD3<Float>>, _ vertex: Int) -> SIMD3<Float> {
        let start = topology.offsets[vertex], end = topology.offsets[vertex + 1]
        guard end > start else { return .zero }
        var sum = SIMD3<Float>.zero
        for entry in start..<end {
            sum += terms[Int(topology.neighbours[entry])]
        }
        return terms[vertex] - sum / Float(end - start)
    }

    /// x1 = x0 − ½ K x0 and output = c0 x0 + c1 x1. `current` holds x0 here.
    func runFirst(_ range: Range<Int>) {
        for vertex in range {
            let x0 = current[vertex]
            let x1 = x0 - 0.5 * laplacian(current, vertex)
            next[vertex] = x1
            output[vertex] = initialCoefficient * x0 + coefficient * x1
        }
    }

    /// x(k+1) = 2 x(k) − K x(k) − x(k−1) and output += c(k+1) x(k+1).
    func run(_ range: Range<Int>) {
        for vertex in range {
            let x1 = current[vertex]
            let x2 = 2 * x1 - laplacian(current, vertex) - previous[vertex]
            next[vertex] = x2
            output[vertex] += coefficient * x2
        }
    }
}
