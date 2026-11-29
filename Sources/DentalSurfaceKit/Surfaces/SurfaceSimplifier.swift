// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation
import simd

/// Reduces a dense shared-vertex surface to a printable triangle budget with
/// Garland–Heckbert quadric edge collapse.
///
/// Extraction on the learned label grid gives flat and gently curved bone the
/// same triangle density as tight ridges, so a jaw arrives with far more
/// triangles than a slicer needs. Collapsing the cheapest edges
/// first removes that redundancy while every applied collapse stays within a
/// stated distance of the source planes it replaces.
///
/// Topology is never traded for count. Each collapse must pass the link
/// condition (Dey et al. 1999), so a closed 2-manifold stays closed and
/// manifold, keeps its genus and shell count, and no shell drops below a
/// tetrahedron. Vertices on boundary, non-manifold or inconsistently wound
/// edges are locked, so an input defect is carried through unchanged rather
/// than spread.
enum SurfaceSimplifier {
    struct Parameters: Sendable, Equatable {
        /// Simplification stops once the surface has at most this many triangles.
        var targetTriangleCount: Int
        /// Millimetres. The first pass takes no collapse whose √cost exceeds this.
        var maximumError: Double = 0.05
        /// Millimetres. A second pass up to this bound runs only when the first
        /// pass leaves the surface above the target; `Result.usedRelaxedError`
        /// reports it.
        var relaxedMaximumError: Double = 0.10
        /// A collapse is rejected if any surviving triangle's normal turns so far
        /// that the cosine between its old and new direction falls below this.
        var minimumNormalDot: Float = 0.2
        /// Triangle quality 4√3·area / Σ edge², 1 for equilateral. A collapse
        /// may not leave a triangle below this unless it was already worse.
        var minimumTriangleQuality: Float = 0.02
        /// Millimetres. After the passes, vertices are kept at least this far
        /// apart wherever that keeps triangle quality (best effort), so a
        /// slicer that welds vertices within a tolerance below it still reads
        /// a closed manifold: shorter edges are collapsed, a pair at the far
        /// corners of two folded triangles is flipped onto one edge and
        /// collapsed, and a pair that cannot merge without changing the
        /// topology (a neck or pinch thinner than this) is moved apart. A pair
        /// that can be neither merged nor moved apart without turning a
        /// triangle too far stays closer and is counted in
        /// `Result.closeVertexPairsRemaining`. Every move is shorter than this
        /// length. 0 skips it.
        var minimumEdgeLength: Double = 0
    }

    struct Result: Sendable, Equatable {
        /// Compacted: survivors keep their relative vertex and triangle order.
        var mesh: IndexedSurfaceMesh
        /// Largest √cost during the error-bounded passes, in millimetres.
        /// The separate minimum-spacing corrections are not measured by it.
        var maximumAppliedError: Double
        var reachedTarget: Bool
        var collapseCount: Int
        /// The first pass stopped above the target, so the relaxed bound applied.
        var usedRelaxedError = false
        /// Collapses made to reach `minimumEdgeLength`, and vertex pairs still
        /// closer than it (none unless a move would have turned a triangle over).
        var shortEdgeCollapseCount = 0
        var closeVertexPairsRemaining = 0
    }

    /// Simplifies `mesh` towards `parameters.targetTriangleCount`.
    ///
    /// A mesh already at or below the target is returned unchanged unless
    /// `minimumEdgeLength` is set, when only the spacing pass runs. Throws
    /// `SkullMeshBuildError.invalidVolume` for out-of-range indices or
    /// non-finite positions and `CancellationError` when `isCancelled` fires.
    /// The mesh is consumed: a caller that passes its last reference (`consume`)
    /// lets the collapse work in its arrays instead of copying them, about
    /// 20 bytes per triangle.
    ///
    /// `queueSplitMinimum` only tunes the collapse queue (see
    /// `QuadricEdgeCollapse.refillHeap`): the result is the same for any
    /// value, which the tests rely on.
    static func simplify(
        _ mesh: consuming IndexedSurfaceMesh,
        parameters: Parameters,
        queueSplitMinimum: Int = defaultQueueSplitMinimum,
        isCancelled: @Sendable () -> Bool = { false }
    ) throws -> Result {
        guard mesh.hasValidIndices, mesh.hasFinitePositions else {
            throw SkullMeshBuildError.invalidVolume
        }
        let target = max(0, parameters.targetTriangleCount)
        let minimumEdge = sanitizedBound(parameters.minimumEdgeLength)
        guard mesh.triangleCount > target || minimumEdge > 0 else {
            return Result(mesh: mesh, maximumAppliedError: 0, reachedTarget: true, collapseCount: 0)
        }
        // Corner ids are UInt32 with .max reserved as "none".
        guard mesh.indices.count < Int(UInt32.max) else {
            throw SkullMeshBuildError.tooComplex(maximumTriangles: Int(UInt32.max - 1) / 3)
        }
        if isCancelled() { throw CancellationError() }

        let firstBound = sanitizedBound(parameters.maximumError)
        let relaxedBound = max(firstBound, sanitizedBound(parameters.relaxedMaximumError))
        var collapser = try QuadricEdgeCollapse(
            mesh: consume mesh,
            minimumNormalDot: Double(parameters.minimumNormalDot),
            minimumQuality: Double(parameters.minimumTriangleQuality),
            queueSplitMinimum: queueSplitMinimum,
            isCancelled: isCancelled
        )
        var usedRelaxedError = false
        if collapser.liveTriangles > target {
            try collapser.run(target: target, bound: firstBound, isCancelled: isCancelled)
            if collapser.liveTriangles > target, relaxedBound > firstBound {
                usedRelaxedError = true
                try collapser.run(target: target, bound: relaxedBound, isCancelled: isCancelled)
            }
        }
        let maximumAppliedError = collapser.maximumAppliedCost.squareRoot()
        var shortEdges = (collapsed: 0, remaining: 0)
        if minimumEdge > 0 {
            shortEdges = try collapser.enforceMinimumVertexSpacing(minimumEdge, isCancelled: isCancelled)
        }
        let reachedTarget = collapser.liveTriangles <= target
        let collapseCount = collapser.collapseCount
        return Result(
            mesh: collapser.finish(),
            maximumAppliedError: maximumAppliedError,
            reachedTarget: reachedTarget,
            collapseCount: collapseCount,
            usedRelaxedError: usedRelaxedError,
            shortEdgeCollapseCount: shortEdges.collapsed,
            closeVertexPairsRemaining: shortEdges.remaining
        )
    }

    private static func sanitizedBound(_ value: Double) -> Double {
        value.isFinite ? max(0, value) : 0
    }

    /// The collapse queue keeps only its lowest entries in the heap, at least
    /// this many at a time, once it holds more than twice as many: 65,536
    /// entries are 1 MB, inside a core's own cache, where a heap of every
    /// edge of a large surface is not.
    static let defaultQueueSplitMinimum = 65_536
}

/// Exact close-pair search used by the minimum-spacing pass. Sweep the widest
/// axis so a planar scan border does not compare every vertex with every other
/// vertex merely because all of them share x. The storage and final pair order
/// are the same as the established x sweep.
enum SurfaceVertexPairSearch {
    static func pairs(
        positions: [SIMD3<Float>], origin: SIMD3<Double> = .zero,
        squaredDistanceLimit limit: Double, candidates: [Int]? = nil,
        isEligible: (Int) -> Bool = { _ in true }
    ) -> [(Int, Int)] {
        let reach = limit.squareRoot()
        var order: [(coordinate: Float, vertex: Int32)] = []
        var low = SIMD3<Double>(repeating: .infinity)
        var high = SIMD3<Double>(repeating: -.infinity)
        func append(_ vertex: Int) {
            let position = positions[vertex]
            low = pointwiseMin(low, SIMD3<Double>(position))
            high = pointwiseMax(high, SIMD3<Double>(position))
            order.append((position.x, Int32(vertex)))
        }
        if let candidates {
            order.reserveCapacity(candidates.count)
            for vertex in candidates where isEligible(vertex) { append(vertex) }
        } else {
            order.reserveCapacity(positions.count)
            for vertex in positions.indices where isEligible(vertex) { append(vertex) }
        }
        guard order.count > 1 else { return [] }
        let extent = high - low
        var axis = 0
        for candidate in 1..<3 where extent[candidate] > extent[axis] { axis = candidate }
        if axis != 0 {
            for slot in order.indices { order[slot].coordinate = positions[Int(order[slot].vertex)][axis] }
        }
        order.sort {
            $0.coordinate != $1.coordinate ? $0.coordinate < $1.coordinate : $0.vertex < $1.vertex
        }
        var found: [(distance: Double, first: Int, second: Int)] = []
        for slot in order.indices {
            let vertex = Int(order[slot].vertex)
            let position = SIMD3<Double>(positions[vertex]) - origin
            var next = slot + 1
            // Widen the new axis's broad phase by one ULP, then retain the
            // old strict x test below. This also preserves pairs at a rounded
            // sqrt boundary instead of introducing axis-dependent decisions.
            let broadReach = axis == 0 ? reach : reach.nextUp
            let axisOrigin = axis == 0 ? 0 : origin[axis]
            let coordinate = Double(order[slot].coordinate) - axisOrigin
            while next < order.count, (Double(order[next].coordinate) - axisOrigin) - coordinate < broadReach {
                let other = Int(order[next].vertex)
                if axis == 0 || abs(Double(positions[other].x) - Double(positions[vertex].x)) < reach {
                    let distance = simd_distance_squared(position, SIMD3<Double>(positions[other]) - origin)
                    if distance < limit { found.append((distance, min(vertex, other), max(vertex, other))) }
                }
                next += 1
            }
        }
        found.sort { lhs, rhs in
            if lhs.distance != rhs.distance { return lhs.distance < rhs.distance }
            if lhs.first != rhs.first { return lhs.first < rhs.first }
            return lhs.second < rhs.second
        }
        return found.map { ($0.first, $0.second) }
    }
}

/// Symmetric 4×4 plane quadric: cost(p) = pᵀAp + 2bᵀp + c, in mm².
private struct PlaneQuadric {
    var xx = 0.0, xy = 0.0, xz = 0.0, yy = 0.0, yz = 0.0, zz = 0.0
    var x = 0.0, y = 0.0, z = 0.0, constant = 0.0

    init() {}

    init(normal n: SIMD3<Double>, offset d: Double, weight w: Double) {
        xx = w * n.x * n.x; xy = w * n.x * n.y; xz = w * n.x * n.z
        yy = w * n.y * n.y; yz = w * n.y * n.z; zz = w * n.z * n.z
        x = w * n.x * d; y = w * n.y * d; z = w * n.z * d
        constant = w * d * d
    }

    mutating func add(_ other: PlaneQuadric) {
        xx += other.xx; xy += other.xy; xz += other.xz
        yy += other.yy; yz += other.yz; zz += other.zz
        x += other.x; y += other.y; z += other.z
        constant += other.constant
    }

    func adding(_ other: PlaneQuadric) -> PlaneQuadric {
        var sum = self
        sum.add(other)
        return sum
    }

    func cost(at p: SIMD3<Double>) -> Double {
        let quadratic = xx * p.x * p.x + yy * p.y * p.y + zz * p.z * p.z
            + 2 * (xy * p.x * p.y + xz * p.x * p.z + yz * p.y * p.z)
        // Rounding can leave a tiny negative where the true value is zero.
        return max(0, quadratic + 2 * (x * p.x + y * p.y + z * p.z) + constant)
    }

    /// The point of least cost, or nil when A is too close to singular for
    /// the solution to mean anything (flat or ridge-like neighbourhoods).
    func minimizer() -> SIMD3<Double>? {
        let c11 = yy * zz - yz * yz
        let c12 = xz * yz - xy * zz
        let c13 = xy * yz - xz * yy
        let determinant = xx * c11 + xy * c12 + xz * c13
        let trace = xx + yy + zz
        guard trace > 0, abs(determinant) > 1e-10 * trace * trace * trace else { return nil }
        let c22 = xx * zz - xz * xz
        let c23 = xy * xz - xx * yz
        let c33 = xx * yy - xy * xy
        let scale = -1 / determinant
        let solution = SIMD3<Double>(
            (c11 * x + c12 * y + c13 * z) * scale,
            (c12 * x + c22 * y + c23 * z) * scale,
            (c13 * x + c23 * y + c33 * z) * scale
        )
        let finite = solution.x.isFinite && solution.y.isFinite && solution.z.isFinite
        return finite ? solution : nil
    }
}

/// A queued edge, 16 bytes so four siblings of the heap share a cache line.
/// `stamp` is the collapse count when the priority was computed; the entry
/// is stale once either endpoint's version (the collapse that last changed
/// it) is newer.
private struct CollapseCandidate {
    var priority: Float
    var first: UInt32
    var second: UInt32
    var stamp: UInt32

    /// Priority order with vertex ids as the final tie-break, so equal
    /// priorities always resolve the same way.
    @inline(__always)
    func precedes(_ other: CollapseCandidate) -> Bool {
        if priority != other.priority { return priority < other.priority }
        if first != other.first { return first < other.first }
        return second < other.second
    }
}

/// Working state for one simplification, held as a corner table: corner
/// `c` is slot `c` of the index buffer, `opposite[c]` is the corner across
/// the edge facing it in the neighbouring triangle. That keeps adjacency at
/// a fixed 12 bytes per triangle, with no lists to grow as fans merge.
private struct QuadricEdgeCollapse {
    private static let none = UInt32.max
    private static let free: UInt8 = 0
    private static let locked: UInt8 = 1
    private static let removed: UInt8 = 2
    /// A valid fan never comes near this; hitting it means a corrupt cycle.
    private static let fanLimit = 4_096
    private static let cancellationInterval = 4_096
    /// Passes over every corner, vertex or triangle check for cancellation
    /// this often (a power of two minus one, as a mask).
    private static let scanCancellationMask = 0xFFFF
    /// Twice the area a triangle must keep; tighter than the topology
    /// report's degenerate threshold so Float rounding cannot cross it.
    private static let minimumDoubleArea = 1e-10
    private static let qualityScale = 2 * 3.0.squareRoot()
    /// Queue priority adds this times the squared edge length to the cost
    /// (Lindstrom–Turk's shape term with a tiny weight). On flat or ridge
    /// regions every cost is zero, and without it the lowest vertex id would
    /// swallow its neighbours one after another into a hub of slivers;
    /// shortest-first keeps the result even. At 1e-4 a 0.5 mm edge adds
    /// (0.005 mm)², so it does not reorder real costs and never enters the
    /// error bound.
    private static let shapeWeight = 1e-4
    /// Fallback placements whose costs differ by less than this (mm²) count
    /// as equal, so float noise on flat regions cannot pick an endpoint over
    /// the midpoint.
    private static let placementTolerance = 1e-12

    private var positions: [SIMD3<Float>]
    private var corners: [UInt32]
    private var opposite: [UInt32] = []
    private var vertexCorner: [UInt32] = []
    private var quadrics: [PlaneQuadric] = []
    /// Per vertex, the collapse count at which it last moved or absorbed a
    /// neighbour. Monotone, so one stamp per queue entry checks both ends.
    private var versions: [UInt32] = []
    private var states: [UInt8] = []
    private var marks: [UInt32] = []
    private var stamp: UInt32 = 0
    /// The heap: queued edges that precede `deferredFloor`.
    private var queue: [CollapseCandidate] = []
    /// Queued edges in no order, none of which precedes `deferredFloor`, so
    /// the heap's first entry is the first of them all. They enter the heap
    /// a share at a time (`refillHeap`). With no floor every edge is in the
    /// heap.
    private var deferred: [CollapseCandidate] = []
    private var deferredFloor: CollapseCandidate?
    private let queueSplitMinimum: Int
    private var compactionThreshold = 0
    /// Corners around the collapsing edge's first vertex, then its second.
    private var fan: [Int] = []
    /// The vertex each fan corner's leading edge reaches.
    private var fanNeighbors: [Int] = []
    private var pops = 0
    /// Vertices the spacing pass may touch, while it runs.
    private var spacingCandidates: [Int]?
    /// Quadrics are evaluated about the bounds centre so their constant terms
    /// stay small and cost differences keep full Double precision.
    private let origin: SIMD3<Double>
    private let minimumNormalDot: Double
    private let minimumQuality: Double

    private(set) var liveTriangles: Int
    private(set) var collapseCount = 0
    private(set) var maximumAppliedCost = 0.0

    /// Builds the corner table, locks and quadrics for `mesh`, checking
    /// `isCancelled` every 65,536 corners, vertices or triangles, so a
    /// cancelled build of a large surface stops within a few milliseconds.
    init(
        mesh: consuming IndexedSurfaceMesh,
        minimumNormalDot: Double,
        minimumQuality: Double,
        queueSplitMinimum: Int,
        isCancelled: () -> Bool
    ) throws {
        // Take the arrays and drop the mesh's own references, so the first
        // collapse writes in place.
        positions = mesh.positions
        corners = mesh.indices
        mesh = IndexedSurfaceMesh()
        self.minimumNormalDot = minimumNormalDot
        self.minimumQuality = minimumQuality
        self.queueSplitMinimum = max(queueSplitMinimum, 1)
        let vertexCount = positions.count
        let cornerCount = corners.count
        let triangleCount = cornerCount / 3
        liveTriangles = triangleCount

        var lower = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var upper = -lower
        for position in positions {
            lower = simd_min(lower, position)
            upper = simd_max(upper, position)
        }
        origin = vertexCount > 0 ? (SIMD3<Double>(lower) + SIMD3<Double>(upper)) * 0.5 : .zero

        // Vertex -> corner lists (CSR), built only to pair opposite corners.
        // A triangle with a repeated corner has no usable edges; its vertices
        // are locked and it is left out of the adjacency.
        states = [UInt8](repeating: Self.free, count: vertexCount)
        var offsets = [UInt32](repeating: 0, count: vertexCount + 1)
        for triangle in 0..<triangleCount {
            if triangle & Self.scanCancellationMask == 0, isCancelled() { throw CancellationError() }
            let base = triangle * 3
            let a = Int(corners[base]), b = Int(corners[base + 1]), c = Int(corners[base + 2])
            if a == b || b == c || a == c {
                states[a] = Self.locked
                states[b] = Self.locked
                states[c] = Self.locked
                continue
            }
            offsets[a] += 1
            offsets[b] += 1
            offsets[c] += 1
        }
        var running: UInt32 = 0
        for vertex in 0..<vertexCount {
            running += offsets[vertex]
            offsets[vertex] = running
        }
        offsets[vertexCount] = running
        var vertexCorners = [UInt32](repeating: 0, count: Int(running))
        for corner in stride(from: cornerCount - 1, through: 0, by: -1) where !isRepeated(corner) {
            if corner & Self.scanCancellationMask == 0, isCancelled() { throw CancellationError() }
            let vertex = Int(corners[corner])
            offsets[vertex] -= 1
            vertexCorners[Int(offsets[vertex])] = UInt32(corner)
        }

        // An edge is paired only when it is used exactly once in each
        // direction; anything else stays unpaired and locks its vertices below.
        // The test is the same from either end, so each edge is examined
        // once, from its lower vertex, and both of its corners are set.
        var paired = [UInt32](repeating: Self.none, count: cornerCount)
        for corner in 0..<cornerCount {
            if corner & Self.scanCancellationMask == 0, isCancelled() { throw CancellationError() }
            let from = corners[corner]
            let to = corners[Self.next(corner)]
            guard from < to, !isRepeated(corner) else { continue }
            var forward = 0
            for slot in Int(offsets[Int(from)])..<Int(offsets[Int(from) + 1])
            where corners[Self.next(Int(vertexCorners[slot]))] == to {
                forward += 1
            }
            guard forward == 1 else { continue }
            var twin = -1
            var twins = 0
            for slot in Int(offsets[Int(to)])..<Int(offsets[Int(to) + 1]) {
                let candidate = Int(vertexCorners[slot])
                if corners[Self.next(candidate)] == from {
                    twins += 1
                    twin = candidate
                }
            }
            if twins == 1 {
                paired[Self.previous(corner)] = UInt32(Self.previous(twin))
                paired[Self.previous(twin)] = UInt32(Self.previous(corner))
            }
        }
        opposite = paired

        // A vertex may move only if its triangles form one closed fan of at
        // least three, which also proves every edge around it is manifold
        // and consistently wound.
        vertexCorner = [UInt32](repeating: Self.none, count: vertexCount)
        for vertex in 0..<vertexCount {
            if vertex & Self.scanCancellationMask == 0, isCancelled() { throw CancellationError() }
            let start = Int(offsets[vertex]), end = Int(offsets[vertex + 1])
            guard start < end else {
                states[vertex] = Self.locked
                continue
            }
            vertexCorner[vertex] = vertexCorners[start]
            guard states[vertex] == Self.free else { continue }
            let degree = end - start
            guard degree >= 3 else {
                states[vertex] = Self.locked
                continue
            }
            let first = Int(vertexCorners[start])
            var corner = first
            var steps = 0
            var closed = false
            while steps <= degree {
                let across = opposite[Self.previous(corner)]
                guard across != Self.none else { break }
                corner = Self.previous(Int(across))
                steps += 1
                if corner == first {
                    closed = true
                    break
                }
            }
            if !closed || steps != degree { states[vertex] = Self.locked }
        }
        offsets = []
        vertexCorners = []

        // Plane quadrics are area-weighted and divided by the mean triangle
        // area. On the near-uniform lattice meshes this receives that equals
        // the unweighted sum, so √cost still reads as millimetres and bounds
        // the distance to every typical source plane, but a sliver, whose
        // nearly collinear corners give an unreliable plane, cannot block or
        // steer collapses.
        var doubleAreaSum = 0.0
        var areaCount = 0
        for triangle in 0..<triangleCount {
            if triangle & Self.scanCancellationMask == 0, isCancelled() { throw CancellationError() }
            let length = simd_length(rawNormal(triangle))
            if length > 0 {
                doubleAreaSum += length
                areaCount += 1
            }
        }
        let meanDoubleArea = areaCount > 0 ? doubleAreaSum / Double(areaCount) : 1
        // Summed in a local array: with the stored one written between the
        // calls on `self`, every triangle retained and released each array
        // of this struct, several times the cost of the arithmetic.
        var sums = [PlaneQuadric](repeating: PlaneQuadric(), count: vertexCount)
        for triangle in 0..<triangleCount {
            if triangle & Self.scanCancellationMask == 0, isCancelled() { throw CancellationError() }
            let normal = rawNormal(triangle)
            let length = simd_length(normal)
            guard length > 0, !isRepeated(triangle * 3) else { continue }
            let unit = normal / length
            let base = triangle * 3
            let anchor = centred(Int(corners[base]))
            let plane = PlaneQuadric(normal: unit, offset: -simd_dot(unit, anchor), weight: length / meanDoubleArea)
            sums[Int(corners[base])].add(plane)
            sums[Int(corners[base + 1])].add(plane)
            sums[Int(corners[base + 2])].add(plane)
        }
        quadrics = sums
        versions = [UInt32](repeating: 0, count: vertexCount)
        marks = [UInt32](repeating: 0, count: vertexCount)
    }

    // MARK: Passes

    /// Collapses edges under `bound` until the target is met or nothing more
    /// is accepted. A rejected collapse is dropped from the queue, so the
    /// queue is rebuilt (at most a few times) while that keeps paying off:
    /// neighbouring collapses may since have made it legal.
    mutating func run(target: Int, bound: Double, isCancelled: () -> Bool) throws {
        var builds = 0
        while liveTriangles > target, builds < 3 {
            if isCancelled() { throw CancellationError() }
            try rebuildQueue(bound: bound, isCancelled: isCancelled)
            builds += 1
            let before = collapseCount
            let rejections = try drainQueue(target: target, bound: bound, isCancelled: isCancelled)
            let applied = collapseCount - before
            // Only a rejected edge can be missing from a drained queue, and a
            // rebuild costs one pass over every edge; stop once that pass is
            // unlikely to pay for itself.
            if rejections == 0 || applied == 0 || applied * 200 < liveTriangles { break }
        }
        releaseQueue()
    }

    /// Applies queued collapses in priority order and returns how many it
    /// rejected.
    private mutating func drainQueue(target: Int, bound: Double, isCancelled: () -> Bool) throws -> Int {
        let boundSquared = bound * bound
        var rejections = 0
        while liveTriangles > target, let candidate = popCandidate() {
            pops += 1
            if pops % Self.cancellationInterval == 0, isCancelled() { throw CancellationError() }
            guard isCurrent(candidate) else { continue }
            let first = Int(candidate.first), second = Int(candidate.second)
            let (cost, position) = placement(first, second)
            guard cost <= boundSquared, cost.squareRoot() <= bound,
                  collapse(first, second, to: position, boundSquared: boundSquared) else {
                rejections += 1
                continue
            }
            maximumAppliedCost = max(maximumAppliedCost, cost)
        }
        return rejections
    }

    /// Leaves no two vertices closer than `length` wherever that keeps
    /// triangle quality (best effort). Edges shorter than it are
    /// collapsed shortest first, each to its quadric placement (within one
    /// edge length of its midpoint), then folded pairs are flipped onto one
    /// edge and collapsed; the link condition and the normal limit still
    /// apply, the error bound and the sliver rule do not, since these moves
    /// are on the scale of `length` itself. What cannot merge is then moved
    /// apart, and a
    /// pair that can do neither has one vertex merged into another neighbour
    /// within three times `length`. Returns the collapses and the close
    /// pairs left.
    mutating func enforceMinimumVertexSpacing(_ length: Double, isCancelled: () -> Bool) throws -> (collapsed: Int, remaining: Int) {
        let limit = length * length
        // Only vertices with another within three spacings can take part;
        // the search runs over those until the final count.
        var involved = Set<Int>()
        for (a, b) in nearVertexPairs(below: 9 * limit, everywhere: true) {
            involved.insert(a)
            involved.insert(b)
        }
        guard !involved.isEmpty else { return (0, 0) }
        spacingCandidates = involved.sorted()
        defer { spacingCandidates = nil }
        var collapsed = try mergeCloseVertices(below: limit, isCancelled: isCancelled)
        // Each `for _ in 0..<4 where separateNearPairs(...) > 0 {}` here runs
        // exactly four passes: the `where` clause only skips the empty body,
        // it never ends the loop early. A pass that separates nothing leaves
        // the surface unchanged, so the rest of that loop changes nothing.
        for _ in 0..<4 where separateNearPairs(below: limit) > 0 {}
        for _ in 0..<4 {
            let merged = collapseIntoOtherNeighbours(below: limit)
            guard merged > 0 else { break }
            collapsed += merged + (try mergeCloseVertices(below: limit, isCancelled: isCancelled))
            for _ in 0..<4 where separateNearPairs(below: limit) > 0 {}
        }
        for _ in 0..<4 where separateNearPairs(below: limit, oneSided: true) > 0 {}
        return (collapsed, nearVertexPairs(below: limit, everywhere: true).count)
    }

    /// Short edges, shortest first, then folded pairs, until nothing changes.
    private mutating func mergeCloseVertices(below limit: Double, isCancelled: () -> Bool) throws -> Int {
        var collapsed = 0
        for _ in 0..<8 {
            if isCancelled() { throw CancellationError() }
            var applied = 0
            for edge in shortEdges(below: limit) {
                let first = Int(edge.first), second = Int(edge.second)
                guard states[first] == Self.free, states[second] == Self.free,
                      simd_distance_squared(centred(first), centred(second)) < limit else { continue }
                let position = placement(first, second).position
                if collapse(first, second, to: position, boundSquared: 0, enforcesBounds: false) { applied += 1 }
            }
            applied += collapseFolds(closerThan: limit)
            collapsed += applied
            if applied == 0 { break }
        }
        return collapsed
    }

    /// A close pair that could neither merge along its own edge nor move
    /// apart (a low-valence vertex whose whole star the other shares, or a
    /// sliver too small to turn): one of its vertices is merged into another
    /// neighbour within three times the spacing instead.
    private mutating func collapseIntoOtherNeighbours(below limit: Double) -> Int {
        let reach = 9 * limit
        var merged = 0
        for (x, y) in nearVertexPairs(below: limit) {
            guard states[x] == Self.free, states[y] == Self.free,
                  simd_distance_squared(centred(x), centred(y)) < limit else { continue }
            let byDegree = [x, y].map { ($0, degree(of: $0)) }.sorted { $0.1 != $1.1 ? $0.1 < $1.1 : $0.0 < $1.0 }
            search: for (vertex, _) in byDegree {
                fan.removeAll(keepingCapacity: true)
                fanNeighbors.removeAll(keepingCapacity: true)
                guard gatherFan(of: vertex, marking: false) else { continue }
                let candidates = fanNeighbors
                    .filter { $0 != x && $0 != y && states[$0] == Self.free
                        && simd_distance_squared(centred(vertex), centred($0)) < reach }
                    .sorted {
                        let lhs = simd_distance_squared(centred(vertex), centred($0))
                        let rhs = simd_distance_squared(centred(vertex), centred($1))
                        return lhs != rhs ? lhs < rhs : $0 < $1
                    }
                for neighbor in candidates {
                    let keep = min(vertex, neighbor), drop = max(vertex, neighbor)
                    if collapse(keep, drop, to: placement(keep, drop).position, boundSquared: 0, enforcesBounds: false) {
                        merged += 1
                        break search
                    }
                }
            }
        }
        return merged
    }

    /// Pairs that cannot merge without changing the topology (a neck or a
    /// pinch thinner than the limit) are moved apart along the line between
    /// them until they sit just over the limit apart, each by about half the
    /// limit (`oneSided`, the last resort, may move one end the whole way),
    /// unless that turns one of their triangles past the normal limit.
    /// Returns the pairs moved.
    private mutating func separateNearPairs(below limit: Double, oneSided: Bool = false) -> Int {
        let length = limit.squareRoot()
        var moved = 0
        for (x, y) in nearVertexPairs(below: limit) {
            guard states[x] == Self.free, states[y] == Self.free else { continue }
            let a = centred(x), b = centred(y)
            let distance = simd_distance(a, b)
            guard distance < length, distance > 1e-9 else { continue }
            let direction = (a - b) / distance
            let shift = 1.05 * length - distance
            let oldX = positions[x], oldY = positions[y]
            let before = incidentNormals(x) + incidentNormals(y)
            // Both halfway; as a last resort one end the whole way.
            let splits: [Double] = oneSided ? [0.5, 1, 0] : [0.5]
            for split in splits {
                positions[x] = SIMD3<Float>(a + direction * (shift * split) + origin)
                positions[y] = SIMD3<Float>(b - direction * (shift * (1 - split)) + origin)
                let after = incidentNormals(x) + incidentNormals(y)
                var keeps = before.count == after.count
                for (old, new) in zip(before, after) where keeps {
                    let oldLength = simd_length(old), newLength = simd_length(new)
                    keeps = newLength > Self.minimumDoubleArea
                        && simd_dot(old, new) >= minimumNormalDot * oldLength * newLength
                }
                if keeps {
                    moved += 1
                    break
                }
                positions[x] = oldX
                positions[y] = oldY
            }
        }
        return moved
    }

    /// Twice-area normals of the triangles around a free vertex.
    private mutating func incidentNormals(_ vertex: Int) -> [SIMD3<Double>] {
        fan.removeAll(keepingCapacity: true)
        fanNeighbors.removeAll(keepingCapacity: true)
        guard gatherFan(of: vertex, marking: false) else { return [] }
        return fan.map { rawNormal($0 / 3) }
    }

    /// Two vertices closer than the limit that share no edge but sit at the
    /// far corners of two triangles folded onto each other: the edge between
    /// those triangles is flipped so the pair shares it, and that edge is
    /// collapsed, which removes the fold. A refused collapse undoes the flip.
    private mutating func collapseFolds(closerThan limit: Double) -> Int {
        var removed = 0
        for (x, y) in nearVertexPairs(below: limit) {
            guard states[x] == Self.free, states[y] == Self.free,
                  simd_distance_squared(centred(x), centred(y)) < limit else { continue }
            fan.removeAll(keepingCapacity: true)
            fanNeighbors.removeAll(keepingCapacity: true)
            guard gatherFan(of: x, marking: false), !fanNeighbors.contains(y) else { continue }
            var folded: Int?
            for corner in fan {
                let across = opposite[corner]
                if across != Self.none, Int(corners[Int(across)]) == y {
                    folded = corner
                    break
                }
            }
            guard let corner = folded else { continue }
            let p = Int(corners[Self.next(corner)]), q = Int(corners[Self.previous(corner)])
            guard states[p] == Self.free, states[q] == Self.free, degree(of: p) > 3, degree(of: q) > 3 else { continue }
            flip(corner)
            let keep = min(x, y), drop = max(x, y)
            if collapse(keep, drop, to: placement(keep, drop).position, boundSquared: 0, enforcesBounds: false) {
                removed += 1
            } else {
                flip(Self.next(corner))
            }
        }
        return removed
    }

    private mutating func degree(of vertex: Int) -> Int {
        fan.removeAll(keepingCapacity: true)
        fanNeighbors.removeAll(keepingCapacity: true)
        return gatherFan(of: vertex, marking: false) ? fan.count : 0
    }

    /// Turns the edge facing `corner` (in triangle x, p, q) into the other
    /// diagonal of its two triangles: (x, p, q) + (y, q, p) become
    /// (x, p, y) + (y, q, x).
    private mutating func flip(_ corner: Int) {
        let c0 = corner, n0 = Self.next(c0), p0 = Self.previous(c0)
        let c1 = Int(opposite[c0]), n1 = Self.next(c1), p1 = Self.previous(c1)
        let x = corners[c0], y = corners[c1], p = corners[n0], q = corners[n1]
        let acrossPY = Int(opposite[n1]), acrossQX = Int(opposite[n0])
        corners[p0] = y
        corners[p1] = x
        opposite[c0] = UInt32(acrossPY)
        opposite[acrossPY] = UInt32(c0)
        opposite[c1] = UInt32(acrossQX)
        opposite[acrossQX] = UInt32(c1)
        opposite[n0] = UInt32(n1)
        opposite[n1] = UInt32(n0)
        vertexCorner[Int(x)] = UInt32(c0)
        vertexCorner[Int(y)] = UInt32(c1)
        vertexCorner[Int(p)] = UInt32(n0)
        vertexCorner[Int(q)] = UInt32(n1)
    }

    /// Free vertex pairs with squared distance below `limit`, closest first
    /// (only the spacing candidates during that pass, unless `everywhere`).
    private func nearVertexPairs(below limit: Double, everywhere: Bool = false) -> [(Int, Int)] {
        SurfaceVertexPairSearch.pairs(
            positions: positions, origin: origin, squaredDistanceLimit: limit,
            candidates: everywhere ? nil : spacingCandidates,
            isEligible: { states[$0] == Self.free })
    }

    /// Live edges with squared length below `limit`, shortest first (vertex
    /// ids break ties).
    private func shortEdges(below limit: Double) -> [(first: UInt32, second: UInt32)] {
        var found: [(lengthSquared: Double, first: UInt32, second: UInt32)] = []
        for corner in 0..<corners.count {
            let across = opposite[corner]
            guard across != Self.none, UInt32(corner) < across else { continue }
            let a = Int(corners[Self.next(corner)]), b = Int(corners[Self.previous(corner)])
            let lengthSquared = simd_distance_squared(centred(a), centred(b))
            guard lengthSquared < limit else { continue }
            found.append((lengthSquared, UInt32(min(a, b)), UInt32(max(a, b))))
        }
        found.sort { lhs, rhs in
            if lhs.lengthSquared != rhs.lengthSquared { return lhs.lengthSquared < rhs.lengthSquared }
            if lhs.first != rhs.first { return lhs.first < rhs.first }
            return lhs.second < rhs.second
        }
        return found.map { ($0.first, $0.second) }
    }

    /// Returns the compacted surface and releases the working buffers first,
    /// so the output is never held alongside the full adjacency.
    mutating func finish() -> IndexedSurfaceMesh {
        releaseQueue()
        opposite = []
        quadrics = []
        versions = []
        marks = []
        vertexCorner = []
        states = []
        var indices = [UInt32]()
        indices.reserveCapacity(liveTriangles * 3)
        for base in stride(from: 0, to: corners.count, by: 3) where corners[base] != Self.none {
            indices.append(corners[base])
            indices.append(corners[base + 1])
            indices.append(corners[base + 2])
        }
        corners = []
        let surface = IndexedSurfaceMesh(positions: positions, indices: indices)
        positions = []
        return surface.compacted()
    }

    // MARK: Collapse

    /// Checks and, if legal, applies the collapse of edge (keep, drop) with
    /// `keep` moved to `target` (bounds-centred). `keep` is the lower id, so
    /// output order does not depend on which side was queued.
    private mutating func collapse(_ keep: Int, _ drop: Int, to target: SIMD3<Double>, boundSquared: Double,
                                   enforcesBounds: Bool = true) -> Bool {
        stamp &+= 1
        if stamp == 0 {
            for index in marks.indices { marks[index] = 0 }
            stamp = 1
        }
        fan.removeAll(keepingCapacity: true)
        fanNeighbors.removeAll(keepingCapacity: true)
        guard gatherFan(of: keep, marking: true) else { return false }
        let keepCount = fan.count
        guard let keepSlot = fanNeighbors.firstIndex(of: drop) else { return false }

        // t1 = (keep, drop, x) and t2 = (y, drop, keep) are the triangles on
        // the edge; both disappear.
        let edgeCorner = fan[keepSlot]
        let xCorner = Self.previous(edgeCorner)
        let x = Int(corners[xCorner])
        let yCorner = Int(opposite[xCorner])
        let y = Int(corners[yCorner])
        guard x != y else { return false }
        guard gatherFan(of: drop, marking: false) else { return false }
        let dropCount = fan.count - keepCount

        // Link condition: the endpoints may share only x and y, and must not
        // both close a fan of three around them (the last tetrahedron of a
        // shell), or the result stops being a 2-manifold.
        if keepCount == 3, dropCount == 3 { return false }
        for slot in keepCount..<fan.count {
            let neighbor = fanNeighbors[slot]
            if neighbor != keep, neighbor != x, neighbor != y, marks[neighbor] == stamp { return false }
        }

        let newPosition = SIMD3<Float>(target + origin)
        let moved = SIMD3<Double>(newPosition)
        let firstTriangle = edgeCorner / 3
        let secondTriangle = yCorner / 3
        for slot in 0..<fan.count {
            let corner = fan[slot]
            let triangle = corner / 3
            if triangle == firstTriangle || triangle == secondTriangle { continue }
            let old = SIMD3<Double>(positions[Int(corners[corner])])
            let a = SIMD3<Double>(positions[Int(corners[Self.next(corner)])])
            let b = SIMD3<Double>(positions[Int(corners[Self.previous(corner)])])
            guard acceptsMove(from: old, to: moved, a, b, checksQuality: enforcesBounds) else { return false }
        }

        // Relabel the dropped vertex's corners, then glue each removed
        // triangle's two outer neighbours to each other.
        for slot in keepCount..<fan.count { corners[fan[slot]] = UInt32(keep) }
        let dropOnFirst = Self.next(edgeCorner)
        let outerA = Int(opposite[dropOnFirst])
        let outerB = Int(opposite[edgeCorner])
        let dropOnSecond = Self.next(yCorner)
        let keepOnSecond = Self.previous(yCorner)
        let outerC = Int(opposite[dropOnSecond])
        let outerD = Int(opposite[keepOnSecond])
        opposite[outerA] = UInt32(outerB)
        opposite[outerB] = UInt32(outerA)
        opposite[outerC] = UInt32(outerD)
        opposite[outerD] = UInt32(outerC)
        vertexCorner[keep] = UInt32(Self.next(outerA))
        vertexCorner[x] = UInt32(Self.previous(outerA))
        vertexCorner[y] = UInt32(Self.next(outerC))
        for corner in firstTriangle * 3..<firstTriangle * 3 + 3 {
            corners[corner] = Self.none
            opposite[corner] = Self.none
        }
        for corner in secondTriangle * 3..<secondTriangle * 3 + 3 {
            corners[corner] = Self.none
            opposite[corner] = Self.none
        }

        positions[keep] = newPosition
        quadrics[keep].add(quadrics[drop])
        states[drop] = Self.removed
        liveTriangles -= 2
        collapseCount += 1
        versions[keep] = UInt32(collapseCount)
        versions[drop] = UInt32(collapseCount)

        guard enforcesBounds else { return true }
        for slot in 0..<keepCount {
            let neighbor = fanNeighbors[slot]
            if neighbor != drop { enqueue(keep, neighbor, boundSquared: boundSquared) }
        }
        for slot in keepCount..<fan.count {
            let neighbor = fanNeighbors[slot]
            if neighbor != keep, neighbor != x, neighbor != y { enqueue(keep, neighbor, boundSquared: boundSquared) }
        }
        if queue.count + deferred.count >= compactionThreshold { compactQueue() }
        return true
    }

    /// Appends the corners around a free vertex in swing order. Returns false
    /// if the fan fails to close, which a free vertex should never do.
    private mutating func gatherFan(of vertex: Int, marking: Bool) -> Bool {
        let start = Int(vertexCorner[vertex])
        var corner = start
        var count = 0
        repeat {
            let neighbor = Int(corners[Self.next(corner)])
            fan.append(corner)
            fanNeighbors.append(neighbor)
            if marking { marks[neighbor] = stamp }
            count += 1
            let across = opposite[Self.previous(corner)]
            guard across != Self.none, count < Self.fanLimit else { return false }
            corner = Self.previous(Int(across))
        } while corner != start
        return true
    }

    /// Triangle (old, a, b) becoming (moved, a, b) must keep real area, not
    /// turn its normal past the limit, and not become a sliver unless it
    /// already was a worse one.
    private func acceptsMove(from old: SIMD3<Double>, to moved: SIMD3<Double>,
                             _ a: SIMD3<Double>, _ b: SIMD3<Double>, checksQuality: Bool = true) -> Bool {
        let newNormal = simd_cross(a - moved, b - moved)
        let newLength = simd_length(newNormal)
        guard newLength > Self.minimumDoubleArea else { return false }
        let oldNormal = simd_cross(a - old, b - old)
        let oldLength = simd_length(oldNormal)
        if oldLength > 0, simd_dot(oldNormal, newNormal) < minimumNormalDot * oldLength * newLength {
            return false
        }
        let shared = simd_length_squared(a - b)
        let newQuality = Self.qualityScale * newLength
            / (simd_length_squared(a - moved) + simd_length_squared(b - moved) + shared)
        guard checksQuality, newQuality < minimumQuality else { return true }
        let oldEdges = simd_length_squared(a - old) + simd_length_squared(b - old) + shared
        let oldQuality = oldEdges > 0 ? Self.qualityScale * oldLength / oldEdges : 0
        return newQuality >= oldQuality
    }

    /// Cost and bounds-centred position for collapsing an edge. The optimum
    /// is used only when it is well defined and within one edge length of the
    /// midpoint; otherwise the cheapest of the midpoint and the endpoints.
    private func placement(_ first: Int, _ second: Int) -> (cost: Double, position: SIMD3<Double>) {
        let quadric = quadrics[first].adding(quadrics[second])
        let p = centred(first), q = centred(second)
        let midpoint = (p + q) * 0.5
        if let optimum = quadric.minimizer(),
           simd_distance_squared(optimum, midpoint) <= simd_distance_squared(p, q) {
            return (quadric.cost(at: optimum), optimum)
        }
        var best = (cost: quadric.cost(at: midpoint), position: midpoint)
        let firstCost = quadric.cost(at: p)
        if firstCost < best.cost - Self.placementTolerance { best = (firstCost, p) }
        let secondCost = quadric.cost(at: q)
        if secondCost < best.cost - Self.placementTolerance { best = (secondCost, q) }
        return best
    }

    // MARK: Queue

    private mutating func rebuildQueue(bound: Double, isCancelled: () -> Bool) throws {
        let boundSquared = bound * bound
        queue.removeAll(keepingCapacity: true)
        deferred.removeAll(keepingCapacity: true)
        deferred.reserveCapacity(liveTriangles * 3 / 2 + liveTriangles * 3 / 8 + 64)
        for corner in 0..<corners.count {
            if corner & Self.scanCancellationMask == 0, isCancelled() { throw CancellationError() }
            let across = opposite[corner]
            guard across != Self.none, UInt32(corner) < across else { continue }
            let a = Int(corners[Self.next(corner)]), b = Int(corners[Self.previous(corner)])
            guard states[a] == Self.free, states[b] == Self.free else { continue }
            if let candidate = candidate(a, b, boundSquared: boundSquared) { deferred.append(candidate) }
        }
        // Nothing precedes this floor: the first pop fills the heap.
        deferredFloor = CollapseCandidate(priority: -.infinity, first: 0, second: 0, stamp: 0)
        compactionThreshold = max(deferred.count + deferred.count / 4, 4_096)
    }

    private mutating func enqueue(_ keep: Int, _ neighbor: Int, boundSquared: Double) {
        guard states[neighbor] == Self.free,
              let candidate = candidate(keep, neighbor, boundSquared: boundSquared) else { return }
        if let deferredFloor, !candidate.precedes(deferredFloor) {
            deferred.append(candidate)
        } else {
            queue.append(candidate)
            siftUp(queue.count - 1)
        }
    }

    private mutating func releaseQueue() {
        queue = []
        deferred = []
        deferredFloor = nil
    }

    /// Fills the empty heap from the deferred entries, dropping stale ones
    /// on the way: all of them when they are few, otherwise the share that
    /// precedes a splitter, which becomes the floor of the rest.
    ///
    /// A heap of every edge of a large surface is hundreds of megabytes, so
    /// each pop sifts through a dozen cache misses, and most of what it pops
    /// went stale while it waited. Entries are popped in `precedes` order
    /// wherever they are kept, so the collapses and their order are the same
    /// as with one heap. (Entries that tie are the same edge queued twice
    /// with one priority; at most one of them is current, so their order
    /// does not matter.)
    private mutating func refillHeap() {
        var pending: [CollapseCandidate] = []
        swap(&pending, &deferred)
        var heap: [CollapseCandidate] = []
        swap(&heap, &queue)
        let count = pending.count
        var kept = count
        if count > 2 * queueSplitMinimum {
            let splitter = Self.splitter(pending, share: max(queueSplitMinimum, count / Self.queueShareDivisor))
            kept = 0
            pending.withUnsafeMutableBufferPointer { entries in
                for slot in 0..<count {
                    let candidate = entries[slot]
                    if candidate.precedes(splitter) {
                        if isCurrent(candidate) { heap.append(candidate) }
                    } else {
                        entries[kept] = candidate
                        kept += 1
                    }
                }
            }
            deferredFloor = splitter
        }
        if kept == count {
            // Few entries, or (only when the sampled entries tie) a splitter
            // nothing precedes: every current entry goes to the heap, in the
            // storage that held them.
            kept = 0
            pending.withUnsafeMutableBufferPointer { entries in
                for slot in 0..<count where isCurrent(entries[slot]) {
                    entries[kept] = entries[slot]
                    kept += 1
                }
            }
            pending.removeLast(count - kept)
            swap(&heap, &pending)
            pending = []
            deferredFloor = nil
        } else {
            pending.removeLast(count - kept)
        }
        swap(&pending, &deferred)
        swap(&heap, &queue)
        heapify()
    }

    /// The share of the deferred entries one refill aims to move. Every
    /// refill scans the rest, so a smaller share costs more in scans than
    /// its smaller heap saves (measured at 1/8, 1/16, 1/32 and 1/64 on 5 and
    /// 14 million triangles).
    private static let queueShareDivisor = 8

    /// An entry that about `share` of `entries` precede: the entry of that
    /// rank among 1,024 evenly spaced ones, never the first of them, so a
    /// refill moves at least one entry unless they tie.
    private static func splitter(_ entries: [CollapseCandidate], share: Int) -> CollapseCandidate {
        let sampleCount = 1_024
        var sample: [CollapseCandidate] = []
        sample.reserveCapacity(sampleCount)
        for index in 0..<sampleCount { sample.append(entries[index * entries.count / sampleCount]) }
        sample.sort { $0.precedes($1) }
        return sample[min(sampleCount - 1, max(1, share * sampleCount / entries.count))]
    }

    /// The queue entry for edge (a, b), or nil when its cost is over the bound.
    private func candidate(_ a: Int, _ b: Int, boundSquared: Double) -> CollapseCandidate? {
        let (first, second) = a < b ? (a, b) : (b, a)
        let cost = placement(first, second).cost
        guard cost <= boundSquared else { return nil }
        let length = simd_distance_squared(positions[first], positions[second])
        return CollapseCandidate(
            priority: Float(cost + Self.shapeWeight * Double(length)),
            first: UInt32(first), second: UInt32(second), stamp: UInt32(collapseCount)
        )
    }

    /// Drops stale entries in place. Each collapse stales about ten entries
    /// and adds about seven, so this keeps the queue near the live edge count
    /// instead of growing with every collapse.
    private mutating func compactQueue() {
        var kept = 0
        for slot in queue.indices {
            let candidate = queue[slot]
            if isCurrent(candidate) {
                queue[kept] = candidate
                kept += 1
            }
        }
        queue.removeLast(queue.count - kept)
        kept = 0
        for slot in deferred.indices {
            let candidate = deferred[slot]
            if isCurrent(candidate) {
                deferred[kept] = candidate
                kept += 1
            }
        }
        deferred.removeLast(deferred.count - kept)
        heapify()
        let count = queue.count + deferred.count
        if count * 4 > compactionThreshold * 3 {
            compactionThreshold = count * 2
            // New entries go where the floor sends them.
            if deferredFloor == nil {
                queue.reserveCapacity(compactionThreshold)
            } else {
                deferred.reserveCapacity(compactionThreshold)
            }
        }
    }

    private func isCurrent(_ candidate: CollapseCandidate) -> Bool {
        versions[Int(candidate.first)] <= candidate.stamp && versions[Int(candidate.second)] <= candidate.stamp
    }

    private mutating func popCandidate() -> CollapseCandidate? {
        while queue.isEmpty {
            guard !deferred.isEmpty else { return nil }
            refillHeap()
        }
        guard let last = queue.popLast() else { return nil }
        guard !queue.isEmpty else { return last }
        let top = queue[0]
        queue[0] = last
        siftDown(0)
        return top
    }

    private mutating func heapify() {
        guard queue.count > 1 else { return }
        for slot in stride(from: (queue.count - 2) / Self.arity, through: 0, by: -1) { siftDown(slot) }
    }

    /// A four-ary heap: half the depth of a binary one, and a node's children
    /// share a cache line or two, which matters with millions of entries.
    private static let arity = 4

    private mutating func siftUp(_ start: Int) {
        queue.withUnsafeMutableBufferPointer { heap in
            let item = heap[start]
            var child = start
            while child > 0 {
                let parent = (child - 1) / Self.arity
                guard item.precedes(heap[parent]) else { break }
                heap[child] = heap[parent]
                child = parent
            }
            heap[child] = item
        }
    }

    private mutating func siftDown(_ start: Int) {
        queue.withUnsafeMutableBufferPointer { heap in
            let count = heap.count
            let item = heap[start]
            var parent = start
            while true {
                let first = Self.arity * parent + 1
                guard first < count else { break }
                var best = first
                for child in first + 1..<min(first + Self.arity, count) where heap[child].precedes(heap[best]) {
                    best = child
                }
                guard heap[best].precedes(item) else { break }
                heap[parent] = heap[best]
                parent = best
            }
            heap[parent] = item
        }
    }

    // MARK: Geometry helpers

    private func centred(_ vertex: Int) -> SIMD3<Double> {
        SIMD3<Double>(positions[vertex]) - origin
    }

    /// Twice-area normal of a triangle in bounds-centred coordinates.
    private func rawNormal(_ triangle: Int) -> SIMD3<Double> {
        let base = triangle * 3
        let a = centred(Int(corners[base]))
        return simd_cross(centred(Int(corners[base + 1])) - a, centred(Int(corners[base + 2])) - a)
    }

    private func isRepeated(_ corner: Int) -> Bool {
        let base = corner - corner % 3
        let a = corners[base], b = corners[base + 1], c = corners[base + 2]
        return a == b || b == c || a == c
    }

    @inline(__always)
    private static func next(_ corner: Int) -> Int {
        corner % 3 == 2 ? corner - 2 : corner + 1
    }

    @inline(__always)
    private static func previous(_ corner: Int) -> Int {
        corner % 3 == 0 ? corner + 2 : corner - 1
    }
}
