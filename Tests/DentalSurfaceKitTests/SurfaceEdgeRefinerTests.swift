// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation
import XCTest
@testable import DentalSurfaceKit

final class SurfaceEdgeRefinerTests: XCTestCase {
    // MARK: - Refiner

    func testSurfaceMovesOntoAShiftedCTEdgeAndStaysClosed() throws {
        for shift in [0.2, -0.2] {
            let scene = try Self.box(step: { _, _, _ in (edge: Self.faceX + shift / Self.pitch, contrast: 1_300, wall: nil) })
            var mesh = scene.mesh
            let report = try XCTUnwrap(SurfaceEdgeRefiner.refine(&mesh, volume: scene.volume))

            XCTAssertEqual(mesh.indices, scene.mesh.indices, "topology is untouched")
            XCTAssertTrue(mesh.topologyReport().isClosedManifold)
            XCTAssertTrue(mesh.hasFinitePositions)
            XCTAssertGreaterThan(report.edgeVertexCount, 0)
            XCTAssertGreaterThan(report.movedVertexCount, 0)
            XCTAssertLessThanOrEqual(report.maximumAbsoluteDisplacementMillimetres, report.parameters.maximumDisplacement + 1e-6)
            XCTAssertEqual(report.parameters, .standard)

            let central = Self.moves(of: scene, mesh, where: Self.isCentralFaceVertex)
            XCTAssertGreaterThan(central.count, 50)
            for move in central { XCTAssertEqual(move, shift, accuracy: 0.03, "shift \(shift)") }
            // The far face sees no edge and stays put.
            let far = Self.moves(of: scene, mesh) { voxel, _ in voxel.x < Double(Self.lowX) + 1 }
            XCTAssertFalse(far.isEmpty)
            for move in far { XCTAssertEqual(move, 0, accuracy: 1e-4) }
        }
    }

    func testMovesStayWithinTheLimitAndIgnoreEdgesBeyondReach() throws {
        let near = try Self.box(step: { _, _, _ in (edge: Self.faceX + 0.5 / Self.pitch, contrast: 1_300, wall: nil) })
        var nearMesh = near.mesh
        _ = try XCTUnwrap(SurfaceEdgeRefiner.refine(&nearMesh, volume: near.volume))
        for move in Self.moves(of: near, nearMesh, where: Self.isCentralFaceVertex) {
            XCTAssertLessThanOrEqual(move, 0.35 + 1e-5)
            XCTAssertGreaterThan(move, 0.3)
        }

        // An edge further than twice the limit is not trusted: no move.
        let far = try Self.box(step: { _, _, _ in (edge: Self.faceX + 0.75 / Self.pitch, contrast: 1_300, wall: nil) })
        var farMesh = far.mesh
        _ = try SurfaceEdgeRefiner.refine(&farMesh, volume: far.volume)
        for move in Self.moves(of: far, farMesh, where: Self.isCentralFaceVertex) {
            XCTAssertEqual(move, 0, accuracy: 0.01)
        }
    }

    func testWeakEdgesAndThinPlatesHoldStill() throws {
        // Along the face: a strong edge below, a 0.4 mm plate in the middle
        // and a tenth of the bone contrast above. Only the strong, thick part
        // moves.
        let scene = try Self.box(step: { _, _, z in
            if z < 20 { return (edge: Self.faceX + 0.2 / Self.pitch, contrast: 1_300, wall: nil) }
            if z < 32 { return (edge: Self.faceX + 0.1 / Self.pitch, contrast: 1_300, wall: 0.4) }
            return (edge: Self.faceX + 0.2 / Self.pitch, contrast: 130, wall: nil)
        })
        var mesh = scene.mesh
        _ = try XCTUnwrap(SurfaceEdgeRefiner.refine(&mesh, volume: scene.volume))
        let strong = Self.moves(of: scene, mesh) { voxel, _ in Self.isOnFace(voxel) && voxel.z >= 10 && voxel.z <= 16.5 }
        let thin = Self.moves(of: scene, mesh) { voxel, _ in Self.isOnFace(voxel) && voxel.z >= 24 && voxel.z <= 28 }
        let weak = Self.moves(of: scene, mesh) { voxel, _ in Self.isOnFace(voxel) && voxel.z >= 35.5 && voxel.z <= 38.5 }
        XCTAssertFalse(strong.isEmpty)
        XCTAssertFalse(thin.isEmpty)
        XCTAssertFalse(weak.isEmpty)
        for move in strong { XCTAssertEqual(move, 0.2, accuracy: 0.03) }
        for move in thin { XCTAssertEqual(move, 0, accuracy: 0.03) }
        for move in weak { XCTAssertEqual(move, 0, accuracy: 0.03) }
    }

    func testProtectedVoxelsHoldTheSurfaceAndTheMoveFadesAcrossTheirBorder() throws {
        let scene = try Self.box(step: { _, _, _ in (edge: Self.faceX + 0.2 / Self.pitch, contrast: 1_300, wall: nil) })
        var mesh = scene.mesh
        let protected = SurfaceEdgeRefiner.ProtectedVoxels(radius: 0.6, bounds: nil, contains: { _, _, z in z >= 30 })
        let report = try XCTUnwrap(SurfaceEdgeRefiner.refine(&mesh, volume: scene.volume, protected: [protected]))
        XCTAssertGreaterThan(report.protectedVertexCount, 0)
        let free = Self.moves(of: scene, mesh) { voxel, _ in Self.isOnFace(voxel) && voxel.z >= 10 && voxel.z <= 20 }
        let held = Self.moves(of: scene, mesh) { voxel, _ in Self.isOnFace(voxel) && voxel.z >= 33 && voxel.z <= 38 }
        XCTAssertFalse(free.isEmpty)
        XCTAssertFalse(held.isEmpty)
        for move in free { XCTAssertEqual(move, 0.2, accuracy: 0.03) }
        for move in held { XCTAssertEqual(move, 0, accuracy: 0.02) }

        // No step at the border: up the face the move changes gradually.
        var column: [(z: Double, move: Double)] = []
        for vertex in 0..<scene.mesh.vertexCount {
            let before = Self.voxel(scene.mesh.positions[vertex], scene)
            guard Self.isOnFace(before), abs(before.y - 24) < 0.6, before.z >= 10, before.z <= 38 else { continue }
            column.append((before.z, Double(mesh.positions[vertex].x - scene.mesh.positions[vertex].x)))
        }
        column.sort { $0.z < $1.z }
        XCTAssertGreaterThan(column.count, 20)
        for (lower, upper) in zip(column, column.dropFirst()) {
            let rise = abs(upper.move - lower.move) / max(upper.z - lower.z, 0.1)
            XCTAssertLessThan(rise, 0.2, "per voxel of height near z \(lower.z)")
        }
        XCTAssertTrue(mesh.topologyReport().isClosedManifold)
    }

    func testFlatIntensityLeavesTheSurfaceUnchanged() throws {
        let scene = try Self.box(step: nil)
        var mesh = scene.mesh
        XCTAssertNil(try SurfaceEdgeRefiner.refine(&mesh, volume: scene.volume))
        XCTAssertEqual(mesh, scene.mesh)

        var invalid = SurfaceEdgeRefiner.Parameters.standard
        invalid.sampleStep = 0
        XCTAssertFalse(invalid.isValid)
        let edged = try Self.box(step: { _, _, _ in (edge: Self.faceX + 0.2 / Self.pitch, contrast: 1_300, wall: nil) })
        var untouched = edged.mesh
        XCTAssertNil(try SurfaceEdgeRefiner.refine(&untouched, volume: edged.volume, parameters: invalid))
        XCTAssertEqual(untouched, edged.mesh)
    }

    func testCancellationStopsRefinement() throws {
        let scene = try Self.box(step: { _, _, _ in (edge: Self.faceX + 0.2 / Self.pitch, contrast: 1_300, wall: nil) })
        var mesh = scene.mesh
        XCTAssertThrowsError(try SurfaceEdgeRefiner.refine(&mesh, volume: scene.volume, isCancelled: { true })) { error in
            XCTAssertTrue(error is CancellationError)
        }
    }

    func testSmoothedNormalsAndEasedTurnLimitStillMoveOntoTheEdge() throws {
        var parameters = SurfaceEdgeRefiner.Parameters.standard
        parameters.normalSmoothing = 0.6
        parameters.turnLimitSpread = 0.6
        XCTAssertTrue(parameters.isValid)
        for shift in [0.2, -0.2] {
            let scene = try Self.box(step: { _, _, _ in (edge: Self.faceX + shift / Self.pitch, contrast: 1_300, wall: nil) })
            var mesh = scene.mesh
            let report = try XCTUnwrap(SurfaceEdgeRefiner.refine(&mesh, volume: scene.volume, parameters: parameters))
            XCTAssertEqual(mesh.indices, scene.mesh.indices)
            XCTAssertTrue(mesh.topologyReport().isClosedManifold)
            XCTAssertEqual(report.parameters, parameters)
            XCTAssertNotNil(report.easedTurnLimitTriangleCount)
            let central = Self.moves(of: scene, mesh, where: Self.isCentralFaceVertex)
            XCTAssertGreaterThan(central.count, 50)
            for move in central { XCTAssertEqual(move, shift, accuracy: 0.03, "shift \(shift)") }
        }
        // Without the new settings the report carries no eased count.
        let scene = try Self.box(step: { _, _, _ in (edge: Self.faceX + 0.2 / Self.pitch, contrast: 1_300, wall: nil) })
        var mesh = scene.mesh
        XCTAssertNil(try XCTUnwrap(SurfaceEdgeRefiner.refine(&mesh, volume: scene.volume)).easedTurnLimitTriangleCount)
        var invalid = SurfaceEdgeRefiner.Parameters.standard
        invalid.normalSmoothing = -1
        XCTAssertFalse(invalid.isValid)
        invalid = .standard
        invalid.turnLimitSpread = .nan
        XCTAssertFalse(invalid.isValid)
    }

    func testSmoothedNormalsAreUnitAndFollowAFlatFace() throws {
        let scene = try Self.box(step: nil)
        let normals = scene.mesh.vertexNormals()
        let smoothed = try SurfaceEdgeRefiner.smoothedNormals(
            normals, stencil: SmoothingStencil(scene.mesh, isCancelled: { false }), passes: 10, isCancelled: { false }
        )
        XCTAssertEqual(smoothed.count, normals.count)
        var checked = 0
        for (vertex, normal) in smoothed.enumerated() {
            XCTAssertEqual((normal * normal).sum().squareRoot(), 1, accuracy: 1e-4)
            let voxel = Self.voxel(scene.mesh.positions[vertex], scene)
            guard Self.isCentralFaceVertex(voxel, scene) else { continue }
            XCTAssertGreaterThan(normal.x, 0.999)
            checked += 1
        }
        XCTAssertGreaterThan(checked, 50)
    }

    /// A flat sheet whose moves flip sign over a small block, which turns the
    /// triangles around it: corner halving leaves a step there, the eased cut
    /// fades the moves out over a few rings and leaves the far sheet alone.
    func testEasedTurnLimitLeavesNoStepAndKeepsFarMoves() throws {
        let side = 41, spacing: Float = 0.15
        var positions: [SIMD3<Float>] = []
        for row in 0..<side {
            for column in 0..<side { positions.append(SIMD3(Float(column) * spacing, Float(row) * spacing, 0)) }
        }
        var indices: [UInt32] = []
        for row in 0..<(side - 1) {
            for column in 0..<(side - 1) {
                let a = UInt32(row * side + column), b = a + 1, c = a + UInt32(side), d = c + 1
                indices += [a, b, d, a, d, c]
            }
        }
        let mesh = IndexedSurfaceMesh(positions: positions, indices: indices)
        let normals = [SIMD3<Float>](repeating: SIMD3(0, 0, 1), count: positions.count)
        func isBlock(_ vertex: Int) -> Bool { abs(vertex / side - 20) <= 1 && abs(vertex % side - 20) <= 1 }
        let original = (0..<positions.count).map { isBlock($0) ? Float(-0.3) : Float(0.3) }
        let cosine = Float(cos(40.0 * .pi / 180))

        var eased = original
        let turned = try SurfaceEdgeRefiner.easeTurning(
            positions: positions, normals: normals, mesh: mesh, displacements: &eased,
            minimumCosine: cosine, passes: 4, isCancelled: { false }
        )
        XCTAssertGreaterThan(turned, 0)
        var halved = eased
        XCTAssertEqual(
            try SurfaceEdgeRefiner.limitTurning(
                positions: positions, normals: normals, indices: indices, displacements: &halved,
                minimumCosine: cosine, isCancelled: { false }
            ), 0, "nothing is left for the corner halving"
        )
        func largestStep(_ moves: [Float]) -> Float {
            var largest: Float = 0
            for triangle in 0..<(indices.count / 3) {
                let corners = (0..<3).map { Int(indices[3 * triangle + $0]) }
                for (u, v) in [(corners[0], corners[1]), (corners[1], corners[2]), (corners[2], corners[0])] {
                    largest = max(largest, abs(moves[u] - moves[v]))
                }
            }
            return largest
        }
        XCTAssertLessThan(largestStep(eased), 0.1)
        // Corner halving alone leaves a step.
        var cornersOnly = original
        _ = try SurfaceEdgeRefiner.limitTurning(
            positions: positions, normals: normals, indices: indices, displacements: &cornersOnly,
            minimumCosine: cosine, isCancelled: { false }
        )
        XCTAssertGreaterThan(largestStep(cornersOnly), 0.1)
        for vertex in positions.indices where abs(vertex / side - 20) > 12 || abs(vertex % side - 20) > 12 {
            XCTAssertEqual(eased[vertex], original[vertex])
        }
    }

    func testLocateFindsTheHalfwayPointOfABlurredStep() {
        let parameters = SurfaceEdgeRefiner.Parameters.standard
        let profile = SurfaceEdgeRefiner.ProfileShape(parameters: parameters)
        for edge in [-0.27, 0.0, 0.13, 0.41] {
            let values = (0..<profile.count).map { index -> Float in
                Float(40 + 1_200 * Self.phi((edge - Double(profile.offset(index))) / 0.25))
            }
            let found = SurfaceEdgeRefiner.locate(values, profile: profile, parameters: parameters)
            XCTAssertEqual(Double(found.distance), edge, accuracy: 0.01)
            XCTAssertEqual(found.wall, 1)
            XCTAssertGreaterThan(found.confidence, 0.9)
            XCTAssertEqual(Double(found.contrast), 1_200, accuracy: 30)
        }
        // A second bright structure just outside disqualifies the edge.
        let crowded = (0..<profile.count).map { index -> Float in
            let t = Double(profile.offset(index))
            return Float(40 + 1_200 * Self.phi(-t / 0.25) + 1_200 * Self.phi((t - 0.6) / 0.25))
        }
        XCTAssertEqual(SurfaceEdgeRefiner.locate(crowded, profile: profile, parameters: parameters).confidence, 0)
    }

    // MARK: - Blur-relative wall limits

    func testBlurEstimateFollowsTheCTAndSetsTheWallLimits() throws {
        // A 0.2 mm study: trilinear sampling between voxel centres widens
        // the measured profile by about 0.015 mm at this pitch.
        var estimates: [Double] = []
        for blur in [0.15, 0.25] {
            let scene = try Self.box(pitch: 0.2, blur: blur, step: { _, _, _ in
                (edge: Self.faceX + 0.1 / 0.2, contrast: 1_300, wall: nil)
            })
            var mesh = scene.mesh
            let report = try XCTUnwrap(SurfaceEdgeRefiner.refine(&mesh, volume: scene.volume, parameters: .blurRelative))
            XCTAssertEqual(report.parameters, .blurRelative)
            let measured = try XCTUnwrap(report.blur)
            let sigma = try XCTUnwrap(measured.sigmaMillimetres, "blur \(blur)")
            XCTAssertEqual(sigma, blur, accuracy: 0.025, "blur \(blur)")
            XCTAssertGreaterThanOrEqual(measured.qualifyingProfileCount, 500)
            XCTAssertLessThanOrEqual(measured.qualifyingProfileCount, measured.sampledProfileCount)
            XCTAssertEqual(measured.thinWallThickness, 2.7 * sigma, accuracy: 1e-9)
            XCTAssertEqual(measured.fullWallThickness, 4.2 * sigma, accuracy: 1e-9)
            estimates.append(sigma)
        }
        XCTAssertGreaterThan(estimates[1] - estimates[0], 0.08, "the estimate follows the CT's blur")

        // The limits are clamped: an extreme blur cannot disable or
        // overextend the thin-wall test.
        let scaling = SurfaceEdgeRefiner.BlurScaling()
        XCTAssertEqual(SurfaceEdgeRefiner.Parameters.blurRelative.scaled(toBlurSigma: 0.01).thinWallThickness, scaling.thinWallRange.lowerBound)
        XCTAssertEqual(SurfaceEdgeRefiner.Parameters.blurRelative.scaled(toBlurSigma: 0.01).fullWallThickness, scaling.fullWallRange.lowerBound)
        XCTAssertEqual(SurfaceEdgeRefiner.Parameters.blurRelative.scaled(toBlurSigma: 1).thinWallThickness, scaling.thinWallRange.upperBound)
        XCTAssertEqual(SurfaceEdgeRefiner.Parameters.blurRelative.scaled(toBlurSigma: 1).fullWallThickness, scaling.fullWallRange.upperBound)
        XCTAssertEqual(SurfaceEdgeRefiner.Parameters.standard.scaled(toBlurSigma: 0.15), .standard, "no scaling, no change")
        var invalid = SurfaceEdgeRefiner.Parameters.blurRelative
        invalid.blurScaling?.fullWallSigmas = 1
        XCTAssertFalse(invalid.isValid)
    }

    func testTooFewProfilesFallBackToTheMillimetreLimits() throws {
        let scene = try Self.box(pitch: 0.2, blur: 0.15, step: { _, _, _ in
            (edge: Self.faceX + 0.1 / 0.2, contrast: 1_300, wall: nil)
        })
        var parameters = SurfaceEdgeRefiner.Parameters.blurRelative
        parameters.blurScaling?.maximumProfiles = 300
        var mesh = scene.mesh
        let report = try XCTUnwrap(SurfaceEdgeRefiner.refine(&mesh, volume: scene.volume, parameters: parameters))
        let measured = try XCTUnwrap(report.blur)
        XCTAssertNil(measured.sigmaMillimetres)
        XCTAssertGreaterThan(measured.sampledProfileCount, 0)
        XCTAssertLessThan(measured.qualifyingProfileCount, 500)
        XCTAssertEqual(measured.thinWallThickness, 0.7)
        XCTAssertEqual(measured.fullWallThickness, 1.1)

        // The fallback refines exactly as the millimetre limits do.
        var standard = scene.mesh
        let reference = try XCTUnwrap(SurfaceEdgeRefiner.refine(&standard, volume: scene.volume))
        XCTAssertNil(reference.blur)
        XCTAssertEqual(mesh, standard)
    }

    func testThinWallMovesWhenLimitsFollowTheBlur() throws {
        // A 0.2 mm study with 0.15 mm blur: the outer band of the face is a
        // 0.6 mm plate, the rest is thick bone that sets the blur estimate.
        // Both edges lie 0.2 mm outside the surface.
        let shift = 0.2 / 0.2
        let scene = try Self.box(pitch: 0.2, blur: 0.15, step: { _, _, z in
            (edge: Self.faceX + shift, contrast: 1_300, wall: z >= 26 ? 0.6 : nil)
        })
        func plateMoves(_ parameters: SurfaceEdgeRefiner.Parameters) throws -> [Double] {
            var mesh = scene.mesh
            _ = try XCTUnwrap(SurfaceEdgeRefiner.refine(&mesh, volume: scene.volume, parameters: parameters))
            let moves = Self.moves(of: scene, mesh) { voxel, _ in Self.isOnFace(voxel) && voxel.z >= 30 && voxel.z <= 35 }
            XCTAssertFalse(moves.isEmpty)
            return moves
        }
        for move in try plateMoves(.standard) {
            XCTAssertEqual(move, 0, accuracy: 0.03, "0.6 mm is a thin plate against the 0.7 mm limit")
        }
        let relative = try plateMoves(.blurRelative)
        let mean = relative.reduce(0, +) / Double(relative.count)
        XCTAssertGreaterThan(mean, 0.08, "0.6 mm is cortex against a limit set from 0.15 mm blur")
        for move in relative { XCTAssertLessThanOrEqual(move, 0.2 + 0.03) }
    }

    // MARK: - Builder

    func testJawBuildRefinesOntoTheCTAndRecordsTheSetting() throws {
        let fixture = try Self.jawFixture(edgeShift: 0.2)
        let policy = DentalSmoothSurfacePolicy.policy(for: .mandible)
        XCTAssertEqual(policy.edgeRefinement, .blurRelative)
        XCTAssertEqual(DentalSmoothSurfacePolicy.policy(for: .maxilla).edgeRefinement, .standard)
        XCTAssertNil(DentalSmoothSurfacePolicy.policy(for: .lowerTeeth).edgeRefinement)
        XCTAssertNil(DentalSmoothSurfacePolicy.policy(for: .inferiorAlveolarNerves).edgeRefinement)
        XCTAssertEqual(DentalSmoothSurfacePolicy.combined(for: [.mandible, .lowerTeeth]).edgeRefinement, .blurRelative)
        XCTAssertEqual(DentalSmoothSurfacePolicy.combined(for: [.maxilla, .upperTeeth]).edgeRefinement, .standard)
        XCTAssertNil(DentalSmoothSurfacePolicy.combined(for: [.upperTeeth, .lowerTeeth]).edgeRefinement)

        let refined = try DentalSmoothSurfaceBuilder.makeSurface(
            segments: [.mandible], masks: fixture.masks, segmentationGeometry: fixture.segmentation.geometry,
            segmentation: fixture.segmentation, volume: fixture.volume, airThreshold: nil, maximumWorkingBytes: nil,
            policy: policy, isCancelled: { false }
        )
        var unrefinedPolicy = policy
        unrefinedPolicy.edgeRefinement = nil
        let unrefined = try DentalSmoothSurfaceBuilder.makeSurface(
            segments: [.mandible], masks: fixture.masks, segmentationGeometry: fixture.segmentation.geometry,
            segmentation: fixture.segmentation, volume: fixture.volume, airThreshold: nil, maximumWorkingBytes: nil,
            policy: unrefinedPolicy, isCancelled: { false }
        )
        let record = try XCTUnwrap(refined.report.edgeRefinement)
        XCTAssertEqual(record.parameters, .blurRelative, "the report keeps the requested parameters")
        // The lower jaw measures the CT's blur and sets its wall limits from it.
        let blur = try XCTUnwrap(record.blur)
        XCTAssertGreaterThan(blur.sampledProfileCount, 0)
        XCTAssertTrue((0.35...1.0).contains(blur.thinWallThickness), "\(blur.thinWallThickness)")
        XCTAssertGreaterThanOrEqual(blur.fullWallThickness, blur.thinWallThickness)
        XCTAssertGreaterThan(record.meanDisplacementMillimetres, 0.1, "the CT edge lies outside the labels")
        XCTAssertEqual(record.foldsRemaining, 0)
        XCTAssertNil(unrefined.report.edgeRefinement)
        XCTAssertEqual(refined.report.pipelineVersion, "dental-smooth-surface-5")
        XCTAssertTrue(refined.report.isPrintReady)
        XCTAssertEqual(refined.report.shellCount, 1)
        XCTAssertGreaterThan(refined.report.volumeCubicMillimetres, unrefined.report.volumeCubicMillimetres
            + 0.5 * 0.2 * unrefined.report.surfaceAreaSquareMillimetres)

        let data = try JSONEncoder().encode(refined.report)
        XCTAssertEqual(try JSONDecoder().decode(DentalSmoothSurfaceReport.self, from: data), refined.report)

        // Without a segmentation to tell edits apart, nothing is refined.
        let blind = try DentalSmoothSurfaceBuilder.makeSurface(
            segments: [.mandible], masks: fixture.masks, segmentationGeometry: fixture.segmentation.geometry,
            volume: fixture.volume, airThreshold: nil, maximumWorkingBytes: nil, policy: policy, isCancelled: { false }
        )
        XCTAssertNil(blind.report.edgeRefinement)
    }

    func testEditedVoxelsTeethAndCanalAreProtected() throws {
        let fixture = try Self.jawFixture(edgeShift: 0.2)
        var masks = fixture.masks
        var jaw = try XCTUnwrap(masks[.mandible])
        let edited = jaw.linearIndex(x: 20, y: 20, z: 15)
        XCTAssertTrue(jaw.contains(edited))
        jaw.remove(edited)
        masks[.mandible] = jaw
        var teeth = VoxelMask(columns: jaw.columns, rows: jaw.rows, slices: jaw.slices)
        _ = teeth.insert(teeth.linearIndex(x: 5, y: 6, z: 7))
        masks[.lowerTeeth] = teeth
        var canal = VoxelMask(columns: jaw.columns, rows: jaw.rows, slices: jaw.slices)
        _ = canal.insert(canal.linearIndex(x: 30, y: 31, z: 32))
        masks[.inferiorAlveolarNerves] = canal

        let plan = try DentalSmoothSurfaceBuilder.SolidPlan.make(
            segments: [.mandible], masks: masks, policy: .policy(for: .mandible),
            spacing: fixture.volume.info.spacing, isCancelled: { false }
        )
        let sets = try XCTUnwrap(DentalSmoothSurfaceBuilder.edgeProtection(
            masks: masks, plan: plan, segmentation: fixture.segmentation, volume: fixture.volume
        ))
        func isProtected(_ x: Int, _ y: Int, _ z: Int) -> Bool { sets.contains { $0.contains(x, y, z) } }
        XCTAssertTrue(isProtected(20, 20, 15), "edited voxel")
        XCTAssertTrue(isProtected(5, 6, 7), "tooth")
        XCTAssertTrue(isProtected(30, 31, 32), "canal")
        XCTAssertFalse(isProtected(21, 20, 15), "unedited jaw voxel")
        XCTAssertFalse(isProtected(1, 1, 1), "unedited background")
        XCTAssertEqual(sets.map(\.radius).sorted(), [0.3, 0.6, 1.0])
        XCTAssertNil(DentalSmoothSurfaceBuilder.edgeProtection(
            masks: masks, plan: plan, segmentation: nil, volume: fixture.volume
        ))
    }

    // MARK: - Fixtures

    private static let pitch = 0.3
    private static let size = 48
    private static let lowX = 8, highX = 28
    private static let lowYZ = 8, highYZ = 39
    /// The +x face of the box sits halfway between its last inside column
    /// and the next.
    private static let faceX = Double(highX) + 0.5

    private struct Scene {
        var volume: DICOMVolume
        var mesh: IndexedSurfaceMesh
    }

    /// A box surface (source columns 8...28, rows and slices 8...39) in a CT
    /// that is soft tissue except for bone toward lower x: `step` gives, per
    /// source voxel row, the edge column, the bone contrast and an optional
    /// plate thickness (mm) behind the edge. Nil makes the CT uniform. The
    /// edge is blurred with a Gaussian of `blur` mm.
    private static func box(
        pitch: Double = pitch,
        blur: Double = 0.24,
        step: ((_ x: Int, _ y: Int, _ z: Int) -> (edge: Double, contrast: Double, wall: Double?))?
    ) throws -> Scene {
        let n = size
        var voxels = [UInt16](repeating: 1_040, count: n * n * n)
        if let step {
            for z in 0..<n {
                for y in 0..<n {
                    for x in 0..<n {
                        let (edge, contrast, wall) = step(x, y, z)
                        var bone = phi((edge - Double(x)) * pitch / blur)
                        if let wall { bone -= phi((edge - wall / pitch - Double(x)) * pitch / blur) }
                        voxels[(z * n + y) * n + x] = UInt16(1_040 + (contrast * bone).rounded())
                    }
                }
            }
        }
        let volume = makeVolume(voxels: voxels, columns: n, rows: n, slices: n, pitch: pitch)
        var occupancy = [UInt8](repeating: 0, count: n * n * n)
        for z in lowYZ...highYZ {
            for y in lowYZ...highYZ {
                for x in lowX...highX { occupancy[(z * n + y) * n + x] = 255 }
            }
        }
        let grid = OccupancyGrid(
            columns: n, rows: n, slices: n, values: occupancy,
            transform: TestMeshTransform.make(originX: 0, originY: 0, originZ: 0, volume: volume)
        )
        return Scene(volume: volume, mesh: try OccupancySurfaceExtractor.extract(grid))
    }

    /// Source-voxel coordinates of a mesh point.
    private static func voxel(_ point: SIMD3<Float>, _ scene: Scene) -> SIMD3<Double> {
        SurfaceEdgeRefiner.VoxelFrame(volume: scene.volume).voxel(SIMD3<Double>(point))
    }

    /// On the +x face, at least 2.4 mm from its y borders.
    private static func isOnFace(_ voxel: SIMD3<Double>) -> Bool {
        abs(voxel.x - faceX) < 0.05 && voxel.y >= 16 && voxel.y <= 31
    }

    /// On the +x face, at least 2.4 mm from all its borders.
    private static func isCentralFaceVertex(_ voxel: SIMD3<Double>, _ scene: Scene) -> Bool {
        isOnFace(voxel) && voxel.z >= 16 && voxel.z <= 31
    }

    /// Moves along x (mm) of the vertices whose original position passes
    /// `filter`.
    private static func moves(
        of scene: Scene,
        _ mesh: IndexedSurfaceMesh,
        where filter: (SIMD3<Double>, Scene) -> Bool
    ) -> [Double] {
        var result: [Double] = []
        for vertex in 0..<scene.mesh.vertexCount {
            let before = voxel(scene.mesh.positions[vertex], scene)
            let onFace = abs(before.x - faceX) < 0.05
            guard filter(before, scene) else { continue }
            let delta = SIMD3<Double>(mesh.positions[vertex] - scene.mesh.positions[vertex])
            result.append(onFace ? delta.x : (delta * delta).sum().squareRoot())
        }
        return result
    }

    private static func phi(_ value: Double) -> Double { 0.5 * erfc(-value / 2.0.squareRoot()) }

    private struct JawFixture {
        var volume: DICOMVolume
        var segmentation: DentalSegmentation
        var masks: [DentalSegment: VoxelMask]
    }

    /// A 7.2 × 7.2 × 6 mm block labelled lower jaw on a label grid that
    /// matches the 0.4 mm source voxels, in a CT whose bone edge lies
    /// `edgeShift` mm outside the labelled block on every side.
    private static func jawFixture(edgeShift: Double) throws -> JawFixture {
        let n = 40, step = 0.4
        let low = SIMD3(11, 11, 12), high = SIMD3(28, 28, 26)
        func boneFraction(_ coordinate: Int, _ lower: Int, _ upper: Int) -> Double {
            let shift = edgeShift / step
            let c = Double(coordinate)
            return phi((c - (Double(lower) - 0.5 - shift)) * step / 0.24) * phi(((Double(upper) + 0.5 + shift) - c) * step / 0.24)
        }
        var voxels = [UInt16](repeating: 1_040, count: n * n * n)
        for z in 0..<n {
            for y in 0..<n {
                for x in 0..<n {
                    let bone = boneFraction(x, low.x, high.x) * boneFraction(y, low.y, high.y) * boneFraction(z, low.z, high.z)
                    voxels[(z * n + y) * n + x] = UInt16(1_040 + (1_300 * bone).rounded())
                }
            }
        }
        let volume = makeVolume(voxels: voxels, columns: n, rows: n, slices: n, pitch: step)
        let frame = AnatomicalFrame(orientation: .standardAxial)
        let centre = frame.patientOffset(
            x: Double(n - 1) / 2 * step, y: Double(n - 1) / 2 * step, z: Double(n - 1) / 2 * step
        )
        let count = n + 2
        let half = Double(count - 1) / 2
        let geometry = DentalSegmentationGeometry(
            superiorCount: count, anteriorCount: count, rightCount: count,
            superiorOrigin: centre.z - half * step + 0.031,
            anteriorOrigin: -centre.y - half * step + 0.017,
            rightOrigin: -centre.x - half * step + 0.013,
            superiorSpacing: step, anteriorSpacing: step, rightSpacing: step,
            volumeXDirection: frame.xDirection, volumeYDirection: frame.yDirection, volumeZDirection: frame.zDirection
        )
        var labels = [UInt8](repeating: 0, count: geometry.voxelCount)
        for s in 0..<geometry.superiorCount {
            for a in 0..<geometry.anteriorCount {
                for r in 0..<geometry.rightCount {
                    let p = geometry.volumePoint(superior: s, anterior: a, right: r)
                    let index = SIMD3<Int>(Int((p.x / step).rounded()), Int((p.y / step).rounded()), Int((p.z / step).rounded()))
                    if all(index .>= low), all(index .<= high) {
                        labels[geometry.linearIndex(superior: s, anterior: a, right: r)] = DentalAnatomyLabel.lowerJawbone.rawValue
                    }
                }
            }
        }
        let segmentation = try DentalSegmentation(geometry: geometry, labels: labels)
        let mapping = try DentalSourceLabelMapping(segmentationGeometry: geometry, volume: volume)
        let masks = try mapping.makeMasks(for: [.mandible], segmentation: segmentation)
        return JawFixture(volume: volume, segmentation: segmentation, masks: masks)
    }

    /// Stored 1000 is 0 (soft tissue); the CT holds no other metadata.
    private static func makeVolume(voxels: [UInt16], columns: Int, rows: Int, slices: Int, pitch: Double) -> DICOMVolume {
        DICOMVolume(
            voxels: voxels,
            info: DICOMSeriesInfo(
                identity: StudyIdentity(),
                columns: columns,
                rows: rows,
                slices: slices,
                spacing: VoxelSpacing(row: pitch, column: pitch, slice: pitch),
                orientation: .standardAxial,
                modality: "CT",
                sourceFileCount: slices,
                ignoredFileCount: 0,
                photometricInterpretation: "MONOCHROME2",
                bitsStored: 16,
                isSigned: false,
                rescaleSlope: 1,
                rescaleIntercept: -1_000,
                valueSlope: 1,
                valueIntercept: -1_000,
                defaultWindowCenter: 500,
                defaultWindowWidth: 3_000,
                valueMinimum: -1_000,
                valueMaximum: 3_000
            )
        )
    }
}
