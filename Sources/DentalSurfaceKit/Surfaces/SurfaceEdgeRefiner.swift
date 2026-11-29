// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// Moves a smoothed bone surface onto the bone edge the CT image shows.
///
/// The learned labels and their soft margins place a jaw surface to within a
/// fraction of a label cell, and smoothing removes what the label grid cannot
/// resolve; the CT still holds the cortex's own edge at sub-voxel precision.
/// For every vertex the refiner samples the image along the surface normal
/// and finds the bone-to-soft-tissue transition nearest the surface: the
/// steepest descent, and the point halfway between the bone peak just inside
/// it and the darkest value just outside it. A blurred step edge lies at that
/// halfway point, so it is the target.
///
/// An edge earns weight only where the image makes it unambiguous: contrast
/// near the surface's typical bone-to-soft-tissue contrast, one clean
/// transition with nothing bright again just outside it (a second
/// structure), the halfway and steepest points within a fraction of a voxel
/// of each other, and a wall at least `fullWallThickness` thick (on a thinner
/// plate blur moves the halfway point outward). Protected voxels (teeth, the
/// nerve canal, voxels where the prepared mask differs from the model's
/// label), thin walls and profiles brighter than bone (enamel, metal) vote
/// for staying put; a vertex without a usable edge does too, with
/// `holdWithoutEdge`. The displacement field, not the positions, is then
/// averaged over the surface, so a single noisy profile cannot raise a bump
/// and every move fades smoothly toward the places that hold still. Moves
/// stay within `maximumDisplacement` along the normal, and no triangle turns
/// by more than `maximumTurnDegrees`, which keeps plate tips and pinched
/// grooves from rolling over. Topology never changes.
enum SurfaceEdgeRefiner {
    /// Defaults were tuned on CBCT scans against their CT edges,
    /// grazing-light renders, roughness and self-intersections (see
    /// `DentalSmoothSurfacePolicy`). With `blurScaling` the thin- and
    /// full-wall limits follow the blur the refiner measures on the CT
    /// itself, so they carry over to sharper scans.
    struct Parameters: Codable, Sendable, Hashable {
        /// Largest move along the normal, millimetres.
        var maximumDisplacement = 0.35
        /// Half-length of the intensity profile sampled along the normal.
        var searchDistance = 1.5
        var sampleStep = 0.1
        /// The edge must lie within this distance of the surface.
        var edgeReach = 0.8
        /// Width on each side of the edge searched for the bone peak inside
        /// and the darkest value outside; a second crossing within it outside
        /// disqualifies the edge.
        var plateauWidth = 0.8
        /// Half-maximum wall thickness with no weight, and with full weight.
        /// Blur gives even a vanishing plate a half-maximum width of about
        /// 2.4 blur sigmas, and moves a thin plate's halfway points outward
        /// more than a thick one's; 0.7 and 1.1 mm are 2.7 and 4.2 blur
        /// sigmas at a typical 0.26 mm CBCT blur (see `BlurScaling`).
        var thinWallThickness = 0.7
        var fullWallThickness = 1.1
        /// Gaussian width (mm) of the averaging applied to the displacement
        /// field over the surface.
        var displacementSmoothing = 0.6
        /// Contrast, as a fraction of the surface's median bone contrast,
        /// with no weight and with full weight.
        var minimumRelativeContrast = 0.2
        var fullRelativeContrast = 0.4
        /// A profile brighter than the median outside level plus this many
        /// median contrasts holds enamel or metal, not bone.
        var brightLimitContrasts = 2.0
        /// Weight with which a vertex without a usable edge votes for staying
        /// put; 0 lets it take its neighbours' move.
        var holdWithoutEdge = 1.0
        /// Largest angle (degrees) the move may turn a triangle.
        var maximumTurnDegrees = 40.0
        /// Gaussian width (mm) of the averaging applied to the vertex normals
        /// the refiner samples and moves along; nil uses each vertex's own
        /// normal. On a fine surface with small pits and creases the vertex
        /// normals swing by tens of degrees between neighbours, so a move of
        /// a few tenths of a millimetre along them turns small triangles
        /// there, and the turn limit then cuts the move in patches with
        /// stepped borders. Directions as smooth as the averaged displacement
        /// field move a patch as a whole and keep its small features.
        /// Not used by this package's surface builds (only by tests); kept in
        /// step with Dental CBCT Studio.
        var normalSmoothing: Double?
        /// Millimetres over which a cut in the move is eased where moving
        /// would turn a triangle past `maximumTurnDegrees`; nil cuts only the
        /// corners of each turned triangle, halving them pass by pass. On a
        /// fine mesh a cut confined to one triangle's corners leaves a step
        /// that turns the next ring too, so the halving runs across whole
        /// patches; an eased cut leaves no step.
        /// Not used by this package's surface builds (only by tests); kept in
        /// step with Dental CBCT Studio.
        var turnLimitSpread: Double?
        /// When set, the refiner measures the CT's edge blur on the surface
        /// and sets the wall limits as multiples of it; the millimetre values
        /// above are the fallback.
        var blurScaling: BlurScaling?

        static let standard = Parameters()
        /// `standard` with the thin- and full-wall limits set from the blur
        /// measured on the CT, so sharper scans get proportionally thinner
        /// limits.
        static let blurRelative: Parameters = {
            var parameters = Parameters()
            parameters.blurScaling = BlurScaling()
            return parameters
        }()

        var isValid: Bool {
            let values = [maximumDisplacement, searchDistance, sampleStep, edgeReach, plateauWidth,
                          thinWallThickness, fullWallThickness, displacementSmoothing, minimumRelativeContrast,
                          fullRelativeContrast, brightLimitContrasts, holdWithoutEdge, maximumTurnDegrees]
            return values.allSatisfy(\.isFinite)
                && maximumDisplacement >= 0 && sampleStep > 0 && searchDistance >= 2 * sampleStep
                && searchDistance / sampleStep <= 200
                && edgeReach > 0 && edgeReach < searchDistance && plateauWidth > 0
                && thinWallThickness >= 0 && fullWallThickness >= thinWallThickness
                && displacementSmoothing >= 0 && minimumRelativeContrast >= 0
                && fullRelativeContrast >= minimumRelativeContrast && brightLimitContrasts > 0
                && holdWithoutEdge >= 0 && maximumTurnDegrees > 0
                && (blurScaling?.isValid ?? true)
                && (normalSmoothing.map { $0.isFinite && $0 >= 0 } ?? true)
                && (turnLimitSpread.map { $0.isFinite && $0 >= 0 } ?? true)
        }

        /// These parameters with the blur-dependent limits set from a
        /// measured blur sigma (millimetres).
        func scaled(toBlurSigma sigma: Double) -> Parameters {
            guard let scaling = blurScaling else { return self }
            func clamp(_ value: Double, _ range: ClosedRange<Double>) -> Double {
                min(max(value, range.lowerBound), range.upperBound)
            }
            var result = self
            result.thinWallThickness = clamp(scaling.thinWallSigmas * sigma, scaling.thinWallRange)
            result.fullWallThickness = max(
                result.thinWallThickness, clamp(scaling.fullWallSigmas * sigma, scaling.fullWallRange)
            )
            return result
        }
    }

    /// Blur-relative wall limits. A plate's half-maximum width and the
    /// outward shift of its halfway points follow the blur sigma, not
    /// millimetres; 2.7 and 4.2 sigmas are the 0.7 and 1.1 mm limits at a
    /// typical 0.26 mm CBCT blur.
    struct BlurScaling: Codable, Sendable, Hashable {
        var thinWallSigmas = 2.7
        var fullWallSigmas = 4.2
        var thinWallRange = 0.35...1.0
        var fullWallRange = 0.55...1.6
        /// Profiles sampled for the estimate, and how many must qualify.
        var maximumProfiles = 20_000
        var minimumProfiles = 500

        var isValid: Bool {
            thinWallSigmas.isFinite && fullWallSigmas.isFinite && thinWallSigmas > 0
                && fullWallSigmas >= thinWallSigmas && maximumProfiles > 0 && minimumProfiles > 0
        }
    }

    /// The blur measured on one surface and the limits it set.
    struct BlurMeasurement: Codable, Sendable, Hashable {
        /// Median blur sigma (mm) over qualifying profiles; nil when fewer
        /// than the minimum qualified and the millimetre limits were used.
        var sigmaMillimetres: Double?
        var sampledProfileCount: Int
        var qualifyingProfileCount: Int
        var thinWallThickness: Double
        var fullWallThickness: Double
    }

    /// Source voxels near which the surface stays where it is, such as teeth
    /// next to a jaw or voxels where the prepared mask differs from the
    /// model's label.
    struct ProtectedVoxels: Sendable {
        /// Millimetres from a vertex within which one protected voxel holds it.
        var radius: Double
        /// Source-index box holding every protected voxel, for a quick
        /// reject; nil means anywhere.
        var bounds: VoxelBounds?
        var contains: @Sendable (_ x: Int, _ y: Int, _ z: Int) -> Bool
    }

    /// What one refinement did. Geometry figures only.
    struct Report: Codable, Sendable, Hashable {
        var parameters: Parameters
        var vertexCount: Int
        /// Vertices whose own profile showed a usable edge.
        var edgeVertexCount: Int
        /// Vertices near a protected voxel.
        var protectedVertexCount: Int
        /// Vertices that moved by more than 0.01 mm, and the signed
        /// (positive outward) and absolute mean of their moves.
        var movedVertexCount: Int
        var meanDisplacementMillimetres: Double
        var meanAbsoluteDisplacementMillimetres: Double
        var maximumAbsoluteDisplacementMillimetres: Double
        /// Median bone contrast and outside level on the surface, in modality
        /// units, which the contrast and brightness limits scale with.
        var referenceContrast: Double
        var referenceOutsideLevel: Double
        var smoothingPasses: Int
        /// Triangles whose corners' moves were reduced to keep them from
        /// turning past the limit.
        var turnLimitedTriangleCount: Int
        /// With `turnLimitSpread`: triangles that would have turned past the
        /// limit in some round of the eased cut (before the corner halving
        /// counted above catches what is left).
        var easedTurnLimitTriangleCount: Int?
        /// Triangles turned over after the move, and still turned over after
        /// the builder's repair.
        var foldCount = 0
        var foldsRemaining = 0
        /// The run-time blur estimate, when the parameters ask for one.
        var blur: BlurMeasurement?
    }

    /// Refines `mesh` in place. The mesh is in the centred scene frame of
    /// `volume`: millimetres from the volume centre, X along columns, Y along
    /// slices and Z against rows. Returns nil, leaving the mesh unchanged,
    /// when the parameters are invalid or the surface shows too few usable
    /// edges to set its reference contrast.
    static func refine(
        _ mesh: inout IndexedSurfaceMesh,
        volume: DICOMVolume,
        parameters requested: Parameters = .standard,
        protected: [ProtectedVoxels] = [],
        isCancelled: @Sendable () -> Bool = { false }
    ) throws -> Report? {
        let vertexCount = mesh.vertexCount
        let spacing = volume.info.spacing
        guard vertexCount > 0, mesh.hasValidIndices, mesh.hasFinitePositions, requested.isValid,
              spacing.column > 0, spacing.row > 0, spacing.slice > 0
        else { return nil }

        // Only positions change here, so one stencil serves the normal
        // averaging, the displacement averaging and the eased turn limit.
        var stencil: SmoothingStencil?
        let normals: [SIMD3<Float>]
        if let width = requested.normalSmoothing, width > 0 {
            let vertexNormals = try mesh.vertexNormals(isCancelled: isCancelled)
            stencil = try SmoothingStencil(mesh, isCancelled: isCancelled)
            normals = try smoothedNormals(
                consume vertexNormals, stencil: stencil!,
                passes: averagingPasses(width: width, meanEdge: meanEdgeLength(mesh)), isCancelled: isCancelled
            )
        } else {
            normals = try mesh.vertexNormals(isCancelled: isCancelled)
        }
        let positions = mesh.positions
        let frame = VoxelFrame(volume: volume)
        let sampler = VoxelSampler(volume: volume)

        // The CT's own edge blur, and the wall limits it sets.
        var effective = requested
        var blur: BlurMeasurement?
        if let scaling = requested.blurScaling {
            let measured = try estimateBlur(
                positions: positions, normals: normals, frame: frame, sampler: sampler, volume: volume,
                parameters: requested, scaling: scaling, isCancelled: isCancelled
            )
            if let sigma = measured.sigma { effective = requested.scaled(toBlurSigma: sigma) }
            blur = BlurMeasurement(
                sigmaMillimetres: measured.sigma, sampledProfileCount: measured.sampled,
                qualifyingProfileCount: measured.qualifying,
                thinWallThickness: effective.thinWallThickness, fullWallThickness: effective.fullWallThickness
            )
        }
        let parameters = effective
        let profile = ProfileShape(parameters: parameters)

        // One edge measurement per vertex.
        var edges = [Edge](repeating: Edge(), count: vertexCount)
        try withoutActuallyEscaping(isCancelled) { isCancelled in
            try edges.withUnsafeMutableBufferPointer { buffer in
                nonisolated(unsafe) let output = buffer.baseAddress!
                try volume.withVoxels { voxels in
                    nonisolated(unsafe) let voxels = voxels
                    try forEachChunk(vertexCount, isCancelled: isCancelled) { range in
                        var values = [Float](repeating: 0, count: profile.count)
                        for vertex in range {
                            output[vertex] = measure(
                                at: SIMD3<Double>(positions[vertex]),
                                normal: SIMD3<Double>(normals[vertex]),
                                frame: frame,
                                sampler: sampler,
                                voxels: voxels,
                                profile: profile,
                                parameters: parameters,
                                values: &values
                            )
                        }
                    }
                }
            }
        }

        // The surface's typical bone contrast and outside level, so the
        // limits hold for any modality scaling.
        var contrasts: [Float] = []
        var outsides: [Float] = []
        let sampleStride = max(1, vertexCount / 200_000)
        for vertex in stride(from: 0, to: vertexCount, by: sampleStride)
        where edges[vertex].confidence > 0 && edges[vertex].wall > 0 {
            contrasts.append(edges[vertex].contrast)
            outsides.append(edges[vertex].outsideLevel)
        }
        guard contrasts.count >= 16 else { return nil }
        let referenceContrast = Double(median(&contrasts))
        let referenceOutside = Double(median(&outsides))
        guard referenceContrast > 0 else { return nil }
        let brightLimit = Float(referenceOutside + parameters.brightLimitContrasts * referenceContrast)
        let contrastLow = Float(parameters.minimumRelativeContrast * referenceContrast)
        let contrastHigh = Float(parameters.fullRelativeContrast * referenceContrast)
        let limit = Float(parameters.maximumDisplacement)
        let holdWithoutEdge = Float(parameters.holdWithoutEdge)

        // Votes: an edge for its clamped displacement with its weight; a
        // protected vertex, a thin wall, a bright profile and a vertex
        // without a usable edge for staying put.
        let held = try protectedVertices(positions: positions, frame: frame, protected: protected, isCancelled: isCancelled)
        var weighted = [Float](repeating: 0, count: vertexCount)
        var weights = [Float](repeating: 0, count: vertexCount)
        var protectedCount = 0
        var edgeCount = 0
        for vertex in 0..<vertexCount {
            if vertex & 0xFFFF == 0, isCancelled() { throw CancellationError() }
            let edge = edges[vertex]
            if held[vertex] {
                protectedCount += 1
                weights[vertex] = 1
            } else if edge.confidence == 0 {
                weights[vertex] = holdWithoutEdge
            } else if edge.peak >= brightLimit {
                weights[vertex] = 1
            } else {
                let contrastWeight = ramp(edge.contrast, from: contrastLow, to: contrastHigh)
                let reachWeight = 1 - ramp(abs(edge.distance), from: limit, to: 2 * limit)
                let weight = edge.wall * edge.confidence * contrastWeight * reachWeight
                if weight > 0 { edgeCount += 1 }
                weights[vertex] = weight + (1 - edge.wall)
                weighted[vertex] = weight * min(max(edge.distance, -limit), limit)
            }
        }
        edges = []
        guard edgeCount > 0 else { return nil }

        // Average the votes over the surface. Uniform one-ring averaging
        // spreads by about 0.43 × edge² per pass along each direction.
        let meanEdge = meanEdgeLength(mesh)
        let sigma = parameters.displacementSmoothing
        let passes = averagingPasses(width: sigma, meanEdge: meanEdge)
        if stencil == nil { stencil = try SmoothingStencil(mesh, isCancelled: isCancelled) }
        try average(&weighted, &weights, stencil: stencil!, passes: sigma > 0 ? passes : 0, isCancelled: isCancelled)

        // The full move where at least half the local vote is for moving,
        // fading to nothing where it is not. Protected vertices take the
        // averaged field too: it is near zero inside a protected zone and
        // fades across its border instead of stepping there.
        var displacements = [Float](repeating: 0, count: vertexCount)
        for vertex in 0..<vertexCount {
            displacements[vertex] = min(max(weighted[vertex] / max(weights[vertex], 0.5), -limit), limit)
        }
        weighted = []
        weights = []

        var eased: Int?
        if let spread = parameters.turnLimitSpread, spread > 0 {
            eased = try easeTurning(
                positions: positions,
                normals: normals,
                mesh: mesh,
                stencil: stencil,
                displacements: &displacements,
                minimumCosine: Float(cos(parameters.maximumTurnDegrees * .pi / 180)),
                passes: meanEdge > 0 ? max(1, Int((spread / meanEdge).rounded(.up))) : 1,
                isCancelled: isCancelled
            )
        }
        stencil = nil
        let turned = try limitTurning(
            positions: positions,
            normals: normals,
            indices: mesh.indices,
            displacements: &displacements,
            minimumCosine: Float(cos(parameters.maximumTurnDegrees * .pi / 180)),
            isCancelled: isCancelled
        )

        var moved = 0
        var signedSum = 0.0
        var absoluteSum = 0.0
        var largest = 0.0
        for vertex in 0..<vertexCount {
            let displacement = Double(displacements[vertex])
            guard abs(displacement) > 1e-4 else { continue }
            let start = SIMD3<Double>(positions[vertex])
            mesh.positions[vertex] = SIMD3<Float>(start + SIMD3<Double>(normals[vertex]) * displacement)
            if abs(displacement) > 0.01 {
                moved += 1
                signedSum += displacement
                absoluteSum += abs(displacement)
            }
            largest = max(largest, abs(displacement))
        }
        return Report(
            parameters: requested,
            vertexCount: vertexCount,
            edgeVertexCount: edgeCount,
            protectedVertexCount: protectedCount,
            movedVertexCount: moved,
            meanDisplacementMillimetres: moved > 0 ? signedSum / Double(moved) : 0,
            meanAbsoluteDisplacementMillimetres: moved > 0 ? absoluteSum / Double(moved) : 0,
            maximumAbsoluteDisplacementMillimetres: largest,
            referenceContrast: referenceContrast,
            referenceOutsideLevel: referenceOutside,
            smoothingPasses: sigma > 0 ? passes : 0,
            turnLimitedTriangleCount: turned,
            easedTurnLimitTriangleCount: eased,
            blur: blur
        )
    }

    // MARK: - Blur estimate

    /// Median edge blur sigma over confident thick-wall profiles at up to
    /// `scaling.maximumProfiles` evenly strided vertices, from a blurred-step
    /// fit to each profile (`erfSigma`). A profile qualifies with full
    /// confidence, no inner face within the profile, at least the full
    /// relative contrast and nothing as bright as enamel or metal. Nil when
    /// fewer than `scaling.minimumProfiles` qualify.
    static func estimateBlur(
        positions: [SIMD3<Float>],
        normals: [SIMD3<Float>],
        frame: VoxelFrame,
        sampler: VoxelSampler,
        volume: DICOMVolume,
        parameters: Parameters,
        scaling: BlurScaling,
        isCancelled: @Sendable () -> Bool
    ) throws -> (sigma: Double?, sampled: Int, qualifying: Int) {
        let profile = ProfileShape(parameters: parameters)
        let stride = max(1, positions.count / scaling.maximumProfiles)
        let picks = Array(Swift.stride(from: 0, to: positions.count, by: stride))
        var edges = [Edge](repeating: Edge(), count: picks.count)
        var sigmas = [Float](repeating: .nan, count: picks.count)
        withoutActuallyEscaping(isCancelled) { isCancelled in
            edges.withUnsafeMutableBufferPointer { edgeBuffer in
                sigmas.withUnsafeMutableBufferPointer { sigmaBuffer in
                    nonisolated(unsafe) let edgeOutput = edgeBuffer.baseAddress!
                    nonisolated(unsafe) let sigmaOutput = sigmaBuffer.baseAddress!
                    volume.withVoxels { voxels in
                        nonisolated(unsafe) let voxels = voxels
                        // A few hundred fits per chunk: parallel even for a small sample.
                        let chunks = max(1, min(picks.count / 64, 4 * ProcessInfo.processInfo.activeProcessorCount))
                        DispatchQueue.concurrentPerform(iterations: chunks) { chunk in
                            guard !isCancelled() else { return }
                            let range = (chunk * picks.count / chunks)..<((chunk + 1) * picks.count / chunks)
                            var values = [Float](repeating: 0, count: profile.count)
                            for index in range {
                                let vertex = picks[index]
                                guard sample(
                                    at: SIMD3<Double>(positions[vertex]), normal: SIMD3<Double>(normals[vertex]),
                                    frame: frame, sampler: sampler, voxels: voxels, profile: profile, values: &values
                                ) else { continue }
                                let found = locateDetail(values, profile: profile, parameters: parameters)
                                edgeOutput[index] = found.edge
                                if found.edge.confidence >= 1, found.thickness == .infinity {
                                    sigmaOutput[index] = erfSigma(values, profile: profile, centre: found.gradient)
                                }
                            }
                        }
                    }
                }
            }
        }
        if isCancelled() { throw CancellationError() }
        var contrasts: [Float] = []
        var outsides: [Float] = []
        for edge in edges where edge.confidence > 0 && edge.wall > 0 {
            contrasts.append(edge.contrast)
            outsides.append(edge.outsideLevel)
        }
        guard contrasts.count >= 16 else { return (nil, picks.count, 0) }
        let referenceContrast = median(&contrasts)
        let brightLimit = median(&outsides) + Float(parameters.brightLimitContrasts) * referenceContrast
        let contrastFloor = Float(parameters.fullRelativeContrast) * referenceContrast
        var qualifying: [Float] = []
        for (edge, sigma) in zip(edges, sigmas)
        where sigma.isFinite && edge.contrast >= contrastFloor && edge.peak < brightLimit {
            qualifying.append(sigma)
        }
        guard qualifying.count >= scaling.minimumProfiles else { return (nil, picks.count, qualifying.count) }
        return (Double(median(&qualifying)), picks.count, qualifying.count)
    }

    /// Blur sigma of one profile from a least-squares fit of a blurred step,
    /// a + b·Φ((t0 − t)/s), to the samples within 0.8 mm of the steepest
    /// point: a and b are solved exactly for each (t0, s), which a coarse
    /// grid and then a shrinking pattern search choose. NaN when the fit is
    /// poor (residual above 8% of the step) or degenerate.
    static func erfSigma(_ values: [Float], profile: ProfileShape, centre: Float) -> Float {
        var ts: [Double] = []
        var vs: [Double] = []
        for index in 0..<profile.count where abs(profile.offset(index) - centre) <= 0.8 + 1e-4 {
            ts.append(Double(profile.offset(index)))
            vs.append(Double(values[index]))
        }
        guard ts.count >= 9 else { return .nan }
        let n = Double(ts.count)
        let sumV = vs.reduce(0, +)
        var phis = [Double](repeating: 0, count: ts.count)
        func fit(_ t0: Double, _ s: Double) -> (cost: Double, b: Double) {
            var sx = 0.0, sxx = 0.0, sxy = 0.0
            for k in ts.indices {
                let phi = 0.5 * erfc((ts[k] - t0) / (s * 2.0.squareRoot()))
                phis[k] = phi
                sx += phi
                sxx += phi * phi
                sxy += phi * vs[k]
            }
            let det = n * sxx - sx * sx
            guard abs(det) > 1e-12 else { return (.infinity, 0) }
            let b = (n * sxy - sx * sumV) / det
            let a = (sumV - b * sx) / n
            var cost = 0.0
            for k in ts.indices {
                let r = vs[k] - a - b * phis[k]
                cost += r * r
            }
            return (b > 0 ? cost : .infinity, b)
        }
        let c = Double(centre)
        var best = (t0: c, s: 0.2, cost: Double.infinity, b: 0.0)
        for i in -4...4 {
            for j in 0...14 {
                let t0 = c + Double(i) * 0.025, s = 0.06 + Double(j) * 0.03
                let r = fit(t0, s)
                if r.cost < best.cost { best = (t0, s, r.cost, r.b) }
            }
        }
        guard best.cost.isFinite else { return .nan }
        var dt = 0.0125, ds = 0.015
        var rounds = 0
        while ds > 0.0005, rounds < 64 {
            rounds += 1
            var moved = false
            for (u, w) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (1.0, 1.0), (-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0)] {
                let t0 = best.t0 + u * dt, s = best.s + w * ds
                guard s > 0.02 else { continue }
                let r = fit(t0, s)
                if r.cost < best.cost {
                    best = (t0, s, r.cost, r.b)
                    moved = true
                }
            }
            if !moved {
                dt *= 0.5
                ds *= 0.5
            }
        }
        let rms = (best.cost / n).squareRoot() / max(best.b, 1e-9)
        guard best.s > 0.025, best.s < 0.9, abs(best.t0 - c) < 0.5, rms <= 0.08 else { return .nan }
        return Float(best.s)
    }

    // MARK: - Edge measurement

    /// One vertex's edge: the signed distance along the outward normal
    /// (positive when the CT edge lies outside the surface) and what the
    /// weights need.
    struct Edge: Sendable, Equatable {
        var distance: Float = 0
        var contrast: Float = 0
        var outsideLevel: Float = 0
        var peak: Float = 0
        /// How closely the halfway and steepest points agree; 0 when the
        /// profile shows no clean transition near the surface.
        var confidence: Float = 0
        /// 1 for a wall thick enough that its halfway point is its edge,
        /// falling to 0 on thin plates.
        var wall: Float = 0
    }

    /// Sample offsets along the normal.
    struct ProfileShape: Sendable {
        let count: Int
        let step: Float
        let first: Float
        /// Sample range searched for the steepest descent.
        let reachLow: Int
        let reachHigh: Int
        let plateauSamples: Int

        init(parameters: Parameters) {
            let half = Int((parameters.searchDistance / parameters.sampleStep).rounded())
            count = 2 * half + 1
            step = Float(parameters.sampleStep)
            first = -Float(half) * step
            let reach = Int((parameters.edgeReach / parameters.sampleStep).rounded(.down))
            reachLow = max(1, half - reach)
            reachHigh = min(count - 2, half + reach)
            plateauSamples = max(1, Int((parameters.plateauWidth / parameters.sampleStep).rounded()))
        }

        @inline(__always)
        func offset(_ index: Int) -> Float { first + Float(index) * step }
    }

    /// Source-voxel coordinates of centred scene frame points.
    struct VoxelFrame: Sendable {
        let centre: SIMD3<Double>
        let inverseSpacing: SIMD3<Double>

        init(volume: DICOMVolume) {
            let spacing = volume.info.spacing
            centre = SIMD3(Double(volume.columns - 1) / 2, Double(volume.rows - 1) / 2, Double(volume.slices - 1) / 2)
            inverseSpacing = SIMD3(1 / spacing.column, 1 / spacing.row, 1 / spacing.slice)
        }

        /// Mesh X runs along columns, Y along slices and Z against rows.
        @inline(__always)
        func voxel(_ point: SIMD3<Double>) -> SIMD3<Double> {
            SIMD3(
                centre.x + point.x * inverseSpacing.x,
                centre.y - point.z * inverseSpacing.y,
                centre.z + point.y * inverseSpacing.z
            )
        }

        @inline(__always)
        func direction(_ vector: SIMD3<Double>) -> SIMD3<Double> {
            SIMD3(vector.x * inverseSpacing.x, -vector.z * inverseSpacing.y, vector.y * inverseSpacing.z)
        }
    }

    /// Fills `values` with the modality profile along the normal; false when
    /// it leaves the volume or the normal is degenerate.
    static func sample(
        at point: SIMD3<Double>,
        normal: SIMD3<Double>,
        frame: VoxelFrame,
        sampler: VoxelSampler,
        voxels: UnsafePointer<UInt16>,
        profile: ProfileShape,
        values: inout [Float]
    ) -> Bool {
        let length = (normal * normal).sum().squareRoot()
        guard length > 0.5 else { return false }
        let origin = frame.voxel(point)
        let step = frame.direction(normal / length)
        for index in 0..<profile.count {
            let position = origin + step * Double(profile.offset(index))
            guard let stored = sampler.storedValue(voxels: voxels, x: position.x, y: position.y, z: position.z) else {
                return false
            }
            values[index] = stored * sampler.slope + sampler.intercept
        }
        return true
    }

    static func measure(
        at point: SIMD3<Double>,
        normal: SIMD3<Double>,
        frame: VoxelFrame,
        sampler: VoxelSampler,
        voxels: UnsafePointer<UInt16>,
        profile: ProfileShape,
        parameters: Parameters,
        values: inout [Float]
    ) -> Edge {
        let length = (normal * normal).sum().squareRoot()
        guard length > 0.5 else { return Edge() }
        let origin = frame.voxel(point)
        let step = frame.direction(normal / length)
        for index in 0..<profile.count {
            let position = origin + step * Double(profile.offset(index))
            // A profile leaving the volume crosses a cut face of the scan.
            guard let stored = sampler.storedValue(voxels: voxels, x: position.x, y: position.y, z: position.z) else {
                return Edge()
            }
            values[index] = stored * sampler.slope + sampler.intercept
        }
        return locate(values, profile: profile, parameters: parameters)
    }

    /// Finds the edge on one profile of modality values at `profile`'s
    /// offsets.
    static func locate(_ values: [Float], profile: ProfileShape, parameters: Parameters) -> Edge {
        locateDetail(values, profile: profile, parameters: parameters).edge
    }

    /// `locate` plus the half-maximum wall thickness (infinity when the
    /// profile shows no inner face) and the refined steepest point.
    static func locateDetail(
        _ values: [Float], profile: ProfileShape, parameters: Parameters
    ) -> (edge: Edge, thickness: Float, gradient: Float) {
        let none = (edge: Edge(), thickness: Float.infinity, gradient: Float(0))
        let count = profile.count
        let h = profile.step
        // Steepest descent within reach, refined by a parabola.
        var steepest = profile.reachLow
        var steepestSlope = Float.infinity
        for index in profile.reachLow...profile.reachHigh {
            let slope = values[index + 1] - values[index - 1]
            if slope < steepestSlope {
                steepestSlope = slope
                steepest = index
            }
        }
        guard steepestSlope < 0 else { return none }
        var gradientOffset = profile.offset(steepest)
        if steepest > 1, steepest < count - 2 {
            let left = values[steepest] - values[steepest - 2]
            let right = values[steepest + 2] - values[steepest]
            let curvature = left - 2 * steepestSlope + right
            if abs(curvature) > 1e-6 {
                gradientOffset += min(max(0.5 * (left - right) / curvature, -0.5), 0.5) * h
            }
        }

        // The bone peak inside it and the darkest value outside it.
        var inside = -Float.infinity
        for index in max(0, steepest - profile.plateauSamples)...steepest { inside = max(inside, values[index]) }
        var outside = Float.infinity
        for index in steepest...min(count - 1, steepest + profile.plateauSamples) { outside = min(outside, values[index]) }
        let contrast = inside - outside
        guard contrast > 0 else { return none }
        let middle = (inside + outside) / 2

        // The descending midpoint crossing nearest the steepest point.
        var crossing = -1
        var best = Float.infinity
        for index in 0..<(count - 1) where values[index] >= middle && values[index + 1] < middle {
            let distance = abs(profile.offset(index) + h / 2 - gradientOffset)
            if distance < best {
                best = distance
                crossing = index
            }
        }
        guard crossing >= 0, best <= 0.5 else { return none }
        let a = values[crossing], b = values[crossing + 1]
        let halfway = profile.offset(crossing) + h * (a - middle) / (a - b)

        // One clean transition: no other midpoint crossing within the plateau
        // width outside (a second structure) or 0.6 mm inside (noise). The
        // nearest rise inside is the wall's other face.
        var thickness = Float.infinity
        for index in 0..<(count - 1) where index != crossing {
            let above = values[index] >= middle, nextAbove = values[index + 1] >= middle
            guard above != nextAbove else { continue }
            let centre = profile.offset(index) + h / 2
            if centre > halfway {
                if centre - halfway <= Float(parameters.plateauWidth) { return none }
            } else if nextAbove {
                thickness = min(thickness, halfway - centre)
            } else if halfway - centre <= 0.6 {
                return none
            }
        }
        var peak = -Float.infinity
        for value in values { peak = max(peak, value) }
        let edge = Edge(
            distance: halfway,
            contrast: contrast,
            outsideLevel: outside,
            peak: peak,
            confidence: 1 - ramp(abs(halfway - gradientOffset), from: 0.1, to: 0.25),
            wall: ramp(thickness, from: Float(parameters.thinWallThickness), to: Float(parameters.fullWallThickness))
        )
        return (edge, thickness, gradientOffset)
    }

    // MARK: - Protection

    /// Whether each vertex lies within a set's radius of one of its voxels.
    static func protectedVertices(
        positions: [SIMD3<Float>],
        frame: VoxelFrame,
        protected: [ProtectedVoxels],
        isCancelled: @Sendable () -> Bool
    ) throws -> [Bool] {
        var held = [Bool](repeating: false, count: positions.count)
        guard !protected.isEmpty else { return held }
        // Voxel offsets within each set's radius, around the voxel nearest
        // the vertex.
        let spacing = 1 / frame.inverseSpacing
        let balls: [(offsets: [SIMD3<Int>], reach: SIMD3<Int>)] = protected.map { set in
            let reach = SIMD3<Int>((max(set.radius, 0) * frame.inverseSpacing).rounded(.down))
            var offsets: [SIMD3<Int>] = []
            for z in -reach.z...reach.z {
                for y in -reach.y...reach.y {
                    for x in -reach.x...reach.x {
                        let d = SIMD3<Double>(Double(x), Double(y), Double(z)) * spacing
                        if (d * d).sum() <= set.radius * set.radius { offsets.append(SIMD3(x, y, z)) }
                    }
                }
            }
            return (offsets, reach)
        }
        try withoutActuallyEscaping(isCancelled) { isCancelled in
            try held.withUnsafeMutableBufferPointer { buffer in
                nonisolated(unsafe) let output = buffer.baseAddress!
                try forEachChunk(positions.count, isCancelled: isCancelled) { range in
                    for vertex in range {
                        let voxel = frame.voxel(SIMD3<Double>(positions[vertex])).rounded(.toNearestOrAwayFromZero)
                        let centre = SIMD3<Int>(voxel)
                        output[vertex] = protected.indices.contains { index in
                            let set = protected[index]
                            let reach = balls[index].reach
                            if let bounds = set.bounds,
                               centre.x + reach.x < bounds.minimumX || centre.x - reach.x > bounds.maximumX
                               || centre.y + reach.y < bounds.minimumY || centre.y - reach.y > bounds.maximumY
                               || centre.z + reach.z < bounds.minimumZ || centre.z - reach.z > bounds.maximumZ {
                                return false
                            }
                            return balls[index].offsets.contains { offset in
                                let at = centre &+ offset
                                return set.contains(at.x, at.y, at.z)
                            }
                        }
                    }
                }
            }
        }
        return held
    }

    // MARK: - Turning

    /// Halves the moves of a triangle's corners while moving them would turn
    /// its normal by more than the limit, pass by pass, revisiting only the
    /// triangles around the corners just changed. Returns how many triangles
    /// needed it.
    static func limitTurning(
        positions: [SIMD3<Float>],
        normals: [SIMD3<Float>],
        indices: [UInt32],
        displacements: inout [Float],
        minimumCosine: Float,
        passes: Int = 8,
        isCancelled: @Sendable () -> Bool
    ) throws -> Int {
        let triangleCount = indices.count / 3
        let vertexCount = positions.count
        @Sendable @inline(__always)
        func turns(_ triangle: Int, _ moves: UnsafePointer<Float>) -> Bool {
            let a = Int(indices[3 * triangle]), b = Int(indices[3 * triangle + 1]), c = Int(indices[3 * triangle + 2])
            let da = moves[a], db = moves[b], dc = moves[c]
            guard da != 0 || db != 0 || dc != 0 else { return false }
            let pa = positions[a], pb = positions[b], pc = positions[c]
            let before = IndexedSurfaceMesh.cross(pb - pa, pc - pa)
            let qa = pa + normals[a] * da, qb = pb + normals[b] * db, qc = pc + normals[c] * dc
            let after = IndexedSurfaceMesh.cross(qb - qa, qc - qa)
            let lengths = (before * before).sum() * (after * after).sum()
            guard lengths > 0 else { return false }
            return (before * after).sum() < minimumCosine * lengths.squareRoot()
        }

        var flags = [Bool](repeating: false, count: triangleCount)
        try displacements.withUnsafeBufferPointer { moves in
            nonisolated(unsafe) let moves = moves.baseAddress!
            try flags.withUnsafeMutableBufferPointer { buffer in
                nonisolated(unsafe) let output = buffer.baseAddress!
                try forEachChunk(triangleCount, isCancelled: isCancelled) { range in
                    for triangle in range { output[triangle] = turns(triangle, moves) }
                }
            }
        }
        var turned = flags.indices.filter { flags[$0] }
        flags = []
        guard !turned.isEmpty else { return 0 }

        var offsets = [Int32](repeating: 0, count: vertexCount + 1)
        for index in indices { offsets[Int(index) + 1] += 1 }
        for vertex in 0..<vertexCount { offsets[vertex + 1] += offsets[vertex] }
        var cursor = Array(offsets[0..<vertexCount])
        var around = [Int32](repeating: 0, count: indices.count)
        for (corner, index) in indices.enumerated() {
            around[Int(cursor[Int(index)])] = Int32(corner / 3)
            cursor[Int(index)] += 1
        }
        cursor = []

        var limited = Set<Int>()
        var visited = [Int32](repeating: -1, count: triangleCount)
        var pass: Int32 = 0
        while !turned.isEmpty, pass < passes {
            if isCancelled() { throw CancellationError() }
            for triangle in turned {
                limited.insert(triangle)
                for corner in 0..<3 { displacements[Int(indices[3 * triangle + corner])] *= 0.5 }
            }
            var next: [Int] = []
            displacements.withUnsafeBufferPointer { moves in
                for triangle in turned {
                    for corner in 0..<3 {
                        let vertex = Int(indices[3 * triangle + corner])
                        for slot in Int(offsets[vertex])..<Int(offsets[vertex + 1]) {
                            let neighbour = Int(around[slot])
                            guard visited[neighbour] != pass else { continue }
                            visited[neighbour] = pass
                            if turns(neighbour, moves.baseAddress!) { next.append(neighbour) }
                        }
                    }
                }
            }
            turned = next
            pass += 1
        }
        return limited.count
    }

    /// Cuts moves where they would turn a triangle past the limit, easing
    /// each cut so the move field never steps. Each round halves the move at
    /// the corners of the triangles that still turn, holds that cut at full
    /// depth over the next `passes + 1` rings and then averages it over
    /// `passes` rings, so it fades out over about `passes` edges. Returns how
    /// many triangles turned in some round. `stencil`, when given, must be
    /// the `SmoothingStencil` of `mesh`.
    /// Not used by this package's surface builds, which never set
    /// `turnLimitSpread` (only by tests); kept in step with Dental CBCT Studio.
    static func easeTurning(
        positions: [SIMD3<Float>],
        normals: [SIMD3<Float>],
        mesh: IndexedSurfaceMesh,
        stencil sharedStencil: SmoothingStencil? = nil,
        displacements: inout [Float],
        minimumCosine: Float,
        passes: Int,
        rounds: Int = 6,
        isCancelled: @Sendable () -> Bool
    ) throws -> Int {
        let indices = mesh.indices
        let vertexCount = positions.count
        let triangleCount = indices.count / 3
        @Sendable @inline(__always)
        func turns(_ triangle: Int, _ moves: UnsafePointer<Float>) -> Bool {
            let a = Int(indices[3 * triangle]), b = Int(indices[3 * triangle + 1]), c = Int(indices[3 * triangle + 2])
            let da = moves[a], db = moves[b], dc = moves[c]
            guard da != 0 || db != 0 || dc != 0 else { return false }
            let pa = positions[a], pb = positions[b], pc = positions[c]
            let before = IndexedSurfaceMesh.cross(pb - pa, pc - pa)
            let qa = pa + normals[a] * da, qb = pb + normals[b] * db, qc = pc + normals[c] * dc
            let after = IndexedSurfaceMesh.cross(qb - qa, qc - qa)
            let lengths = (before * before).sum() * (after * after).sum()
            guard lengths > 0 else { return false }
            return (before * after).sum() < minimumCosine * lengths.squareRoot()
        }

        let stencil: SmoothingStencil
        if let sharedStencil, sharedStencil.offsets.count == vertexCount + 1 {
            stencil = sharedStencil
        } else {
            stencil = try SmoothingStencil(mesh, isCancelled: isCancelled)
        }
        let original = displacements
        var scale = [Float](repeating: 1, count: vertexCount)
        var flags = [Bool](repeating: false, count: triangleCount)
        var everTurned = [Bool](repeating: false, count: triangleCount)
        var cut = [Float](repeating: 0, count: vertexCount)
        var next = cut
        for _ in 0..<rounds {
            try displacements.withUnsafeBufferPointer { moves in
                try flags.withUnsafeMutableBufferPointer { buffer in
                    nonisolated(unsafe) let moves = moves.baseAddress!
                    nonisolated(unsafe) let output = buffer.baseAddress!
                    try forEachChunk(triangleCount, isCancelled: isCancelled) { range in
                        for triangle in range { output[triangle] = turns(triangle, moves) }
                    }
                }
            }
            for vertex in 0..<vertexCount { cut[vertex] = 0 }
            var any = false
            for triangle in 0..<triangleCount where flags[triangle] {
                any = true
                everTurned[triangle] = true
                for corner in 0..<3 {
                    let vertex = Int(indices[3 * triangle + corner])
                    cut[vertex] = 0.5 * scale[vertex]
                }
            }
            guard any else { break }
            // Full depth over passes + 1 rings, then a fade over passes rings.
            for pass in 0..<(2 * passes + 1) {
                let widens = pass <= passes
                try cut.withUnsafeBufferPointer { source in
                    try next.withUnsafeMutableBufferPointer { target in
                        try stencil.offsets.withUnsafeBufferPointer { offsets in
                            try stencil.neighbours.withUnsafeBufferPointer { neighbours in
                                nonisolated(unsafe) let a = source.baseAddress!
                                nonisolated(unsafe) let b = target.baseAddress!
                                nonisolated(unsafe) let o = offsets.baseAddress!
                                nonisolated(unsafe) let n = neighbours.baseAddress!
                                try forEachChunk(vertexCount, isCancelled: isCancelled) { range in
                                    for vertex in range {
                                        let start = o[vertex], end = o[vertex + 1]
                                        var value = a[vertex]
                                        if widens {
                                            for slot in start..<end { value = max(value, a[Int(n[slot])]) }
                                        } else {
                                            for slot in start..<end { value += a[Int(n[slot])] }
                                            value /= Float(end - start + 1)
                                        }
                                        b[vertex] = value
                                    }
                                }
                            }
                        }
                    }
                }
                swap(&cut, &next)
            }
            for vertex in 0..<vertexCount {
                scale[vertex] = max(0, scale[vertex] - cut[vertex])
                displacements[vertex] = original[vertex] * scale[vertex]
            }
            if isCancelled() { throw CancellationError() }
        }
        return everTurned.reduce(0) { $0 + ($1 ? 1 : 0) }
    }

    // MARK: - Helpers

    /// One-ring averaging passes for a Gaussian of `width` mm: each pass
    /// spreads by about 0.43 × edge² along each direction. At most 80.
    static func averagingPasses(width: Double, meanEdge: Double) -> Int {
        meanEdge > 0 ? min(80, max(1, Int((width * width / (0.43 * meanEdge * meanEdge)).rounded(.up)))) : 1
    }

    /// `normals` averaged over each vertex and its one-ring `passes` times,
    /// then renormalised. Where opposite normals nearly cancel (the tip of a
    /// plate thinner than the averaging width) a vertex keeps its own.
    /// Not used by this package's surface builds, which never set
    /// `normalSmoothing` (only by tests); kept in step with Dental CBCT Studio.
    static func smoothedNormals(
        _ normals: [SIMD3<Float>],
        stencil: SmoothingStencil,
        passes: Int,
        isCancelled: @Sendable () -> Bool
    ) throws -> [SIMD3<Float>] {
        let count = normals.count
        var field = normals
        var next = normals
        for _ in 0..<passes {
            try field.withUnsafeBufferPointer { source in
                try next.withUnsafeMutableBufferPointer { target in
                    try stencil.offsets.withUnsafeBufferPointer { offsets in
                        try stencil.neighbours.withUnsafeBufferPointer { neighbours in
                            nonisolated(unsafe) let a = source.baseAddress!
                            nonisolated(unsafe) let b = target.baseAddress!
                            nonisolated(unsafe) let o = offsets.baseAddress!
                            nonisolated(unsafe) let n = neighbours.baseAddress!
                            try forEachChunk(count, isCancelled: isCancelled) { range in
                                for vertex in range {
                                    var sum = a[vertex]
                                    let start = o[vertex], end = o[vertex + 1]
                                    for slot in start..<end { sum += a[Int(n[slot])] }
                                    b[vertex] = sum / Float(end - start + 1)
                                }
                            }
                        }
                    }
                }
            }
            swap(&field, &next)
        }
        next = []
        for vertex in 0..<count {
            let sum = field[vertex]
            let length = (sum * sum).sum().squareRoot()
            field[vertex] = length > 0.25 ? sum / length : normals[vertex]
        }
        return field
    }

    /// Averages a displacement field and its weights over each vertex and
    /// its one-ring, `passes` times; a vertex with no stencil keeps its own.
    private static func average(
        _ weighted: inout [Float],
        _ weights: inout [Float],
        stencil: SmoothingStencil,
        passes: Int,
        isCancelled: @Sendable () -> Bool
    ) throws {
        let count = weights.count
        var nextWeighted = weighted
        var nextWeights = weights
        for _ in 0..<passes {
            try weighted.withUnsafeBufferPointer { sourceWeighted in
                try weights.withUnsafeBufferPointer { sourceWeights in
                    try nextWeighted.withUnsafeMutableBufferPointer { targetWeighted in
                        try nextWeights.withUnsafeMutableBufferPointer { targetWeights in
                            try stencil.offsets.withUnsafeBufferPointer { offsets in
                                try stencil.neighbours.withUnsafeBufferPointer { neighbours in
                                    nonisolated(unsafe) let a = sourceWeighted.baseAddress!
                                    nonisolated(unsafe) let b = sourceWeights.baseAddress!
                                    nonisolated(unsafe) let c = targetWeighted.baseAddress!
                                    nonisolated(unsafe) let d = targetWeights.baseAddress!
                                    nonisolated(unsafe) let o = offsets.baseAddress!
                                    nonisolated(unsafe) let n = neighbours.baseAddress!
                                    try forEachChunk(count, isCancelled: isCancelled) { range in
                                        for vertex in range {
                                            var sumWeighted = a[vertex]
                                            var sumWeights = b[vertex]
                                            let start = o[vertex], end = o[vertex + 1]
                                            for slot in start..<end {
                                                let neighbour = Int(n[slot])
                                                sumWeighted += a[neighbour]
                                                sumWeights += b[neighbour]
                                            }
                                            let scale = 1 / Float(end - start + 1)
                                            c[vertex] = sumWeighted * scale
                                            d[vertex] = sumWeights * scale
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            swap(&weighted, &nextWeighted)
            swap(&weights, &nextWeights)
        }
    }

    /// Mean edge length over up to about 300,000 edges.
    static func meanEdgeLength(_ mesh: IndexedSurfaceMesh) -> Double {
        let count = mesh.triangleCount
        guard count > 0 else { return 0 }
        var total = 0.0
        var edges = 0
        for triangle in stride(from: 0, to: count, by: max(1, count / 100_000)) {
            let (a, b, c) = mesh.triangle(triangle)
            for (from, to) in [(a, b), (b, c), (c, a)] {
                let delta = SIMD3<Double>(mesh.positions[to] - mesh.positions[from])
                total += (delta * delta).sum().squareRoot()
                edges += 1
            }
        }
        return total / Double(edges)
    }

    @inline(__always)
    static func ramp(_ value: Float, from low: Float, to high: Float) -> Float {
        guard high > low else { return value >= high ? 1 : 0 }
        return min(max((value - low) / (high - low), 0), 1)
    }

    private static func median(_ values: inout [Float]) -> Float {
        values.sort()
        return values[values.count / 2]
    }

    /// Runs `body` over disjoint ranges, in parallel once there is enough
    /// work to repay the dispatch.
    private static func forEachChunk(
        _ count: Int,
        isCancelled: @Sendable () -> Bool,
        _ body: @Sendable (Range<Int>) -> Void
    ) throws {
        let workers = min(ProcessInfo.processInfo.activeProcessorCount, max(1, count / 16_384))
        if workers > 1 {
            let chunks = workers * 4
            DispatchQueue.concurrentPerform(iterations: chunks) { chunk in
                guard !isCancelled() else { return }
                body((chunk * count / chunks)..<((chunk + 1) * count / chunks))
            }
        } else {
            body(0..<count)
        }
        if isCancelled() { throw CancellationError() }
    }
}
