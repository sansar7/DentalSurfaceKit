// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import XCTest
import simd
@testable import DentalSurfaceKit

final class DentalSmoothSurfaceBuilderTests: XCTestCase {
    // MARK: - Jaw preparation

    func testJawBecomesOneClosedShellWithMarrowFilledAndSpecksRemoved() throws {
        let fixture = try Self.sharedJaw.get()
        let result = try Self.sharedMandible.get()
        let report = result.report

        XCTAssertTrue(report.closedManifold)
        XCTAssertTrue(report.isPrintReady)
        XCTAssertEqual(report.shellCount, 1)
        XCTAssertEqual(report.pinchedVertexCount, 0)
        XCTAssertEqual(DentalSmoothSurfaceBuilder.pinchedVertexCount(result.surface), 0)
        XCTAssertTrue(report.sampledOnLabelGrid)
        XCTAssertEqual(report.structure, .jaw)
        XCTAssertEqual(report.segmentIDs, [DentalSegment.mandible.id])

        // The unlabelled marrow is filled: the solid holds far more than the
        // cortical mask, and a marrow point is inside it.
        XCTAssertGreaterThan(report.filledCavityCount, 0)
        XCTAssertGreaterThan(report.filledCavityVolumeCubicMillimetres, 0.5 * fixture.marrowVolume)
        XCTAssertGreaterThan(report.volumeCubicMillimetres, report.sourceMaskVolumeCubicMillimetres + 0.5 * fixture.marrowVolume)
        XCTAssertTrue(Self.contains(result.surface, fixture.meshPoint(fixture.marrowPoint)))

        // Without the teeth sealing the sockets the marrow reaches the
        // outside and stays hollow.
        var noTeeth = fixture.masks
        noTeeth[.lowerTeeth] = nil
        let unsealed = try DentalSmoothSurfaceBuilder.makeSurface(
            segments: [.mandible], masks: noTeeth, segmentationGeometry: fixture.geometry, volume: fixture.volume,
            airThreshold: fixture.airThreshold, maximumWorkingBytes: nil, policy: Self.quick(.policy(for: .mandible)),
            isCancelled: { false }
        )
        XCTAssertFalse(Self.contains(unsealed.surface, fixture.meshPoint(fixture.marrowPoint)))

        // Both specks are gone.
        XCTAssertGreaterThanOrEqual(report.removedFragmentCount, 2)
        for speck in fixture.speckPoints {
            XCTAssertFalse(Self.contains(result.surface, fixture.meshPoint(speck)))
        }
    }

    func testSocketsKeepToothShapeAndCanalIsCarvedAsATunnel() throws {
        let fixture = try Self.sharedJaw.get()
        let result = try Self.sharedMandible.get()

        // Sockets stay open where the teeth stood, so the tooth axis below
        // the crest is outside the jaw, while the bone beside the socket is in.
        for tooth in fixture.toothAxes {
            XCTAssertFalse(Self.contains(result.surface, fixture.meshPoint(tooth.inSocket)), "socket was filled")
            XCTAssertFalse(Self.contains(result.surface, fixture.meshPoint(tooth.inPulp)), "pulp became bone")
        }

        // The canal seals the marrow while it is filled and is then carved
        // out: its axis is outside the solid all along the arch, the marrow
        // around it is filled, and the surface has a tunnel (Euler
        // characteristic at most 0).
        XCTAssertTrue(result.report.carvedCanal)
        for point in fixture.canalAxis {
            XCTAssertFalse(Self.contains(result.surface, fixture.meshPoint(point)), "canal filled at \(point)")
        }
        XCTAssertTrue(Self.contains(result.surface, fixture.meshPoint(fixture.marrowPoint)))
        let topology = result.surface.topologyReport()
        XCTAssertLessThanOrEqual(topology.vertexCount - Self.edgeCount(result.surface) + topology.triangleCount, 0)

        // Merging the canal instead keeps it as bone with no tunnel.
        var merging = Self.quick(.policy(for: .mandible))
        merging.mergesCanalIntoMandible = true
        let merged = try DentalSmoothSurfaceBuilder.makeSurface(
            segments: [.mandible], masks: fixture.masks, segmentationGeometry: fixture.geometry,
            volume: fixture.volume, airThreshold: fixture.airThreshold, maximumWorkingBytes: nil,
            policy: merging, isCancelled: { false }
        )
        XCTAssertFalse(merged.report.carvedCanal)
        XCTAssertTrue(Self.contains(merged.surface, fixture.meshPoint(fixture.canalPoint)))
        let mergedTopology = merged.surface.topologyReport()
        XCTAssertEqual(mergedTopology.vertexCount - Self.edgeCount(merged.surface) + mergedTopology.triangleCount, 2)

        // Without the canal helper nothing seals the canal and it stays a tunnel.
        var withoutCanal = fixture.masks
        withoutCanal[.inferiorAlveolarNerves] = nil
        let tunnelled = try DentalSmoothSurfaceBuilder.makeSurface(
            segments: [.mandible], masks: withoutCanal, segmentationGeometry: fixture.geometry,
            volume: fixture.volume, airThreshold: fixture.airThreshold, maximumWorkingBytes: nil,
            policy: Self.quick(.policy(for: .mandible)), isCancelled: { false }
        )
        XCTAssertTrue(tunnelled.report.closedManifold)
        XCTAssertFalse(Self.contains(tunnelled.surface, fixture.meshPoint(fixture.canalPoint)))
    }

    func testTeethExportFillsPulpAndKeepsEveryTooth() throws {
        let fixture = try Self.sharedJaw.get()
        let result = try fixture.build(.lowerTeeth)
        XCTAssertTrue(result.report.isPrintReady)
        XCTAssertEqual(result.report.structure, .teeth)
        XCTAssertEqual(result.report.shellCount, fixture.toothAxes.count)
        XCTAssertGreaterThanOrEqual(result.report.filledCavityCount, fixture.toothAxes.count)
        for tooth in fixture.toothAxes {
            XCTAssertTrue(Self.contains(result.surface, fixture.meshPoint(tooth.inPulp)), "pulp chamber left hollow")
        }
    }

    func testCanalExportKeepsItsVolume() throws {
        let fixture = try Self.sharedJaw.get()
        let result = try fixture.build(.inferiorAlveolarNerves)
        XCTAssertTrue(result.report.isPrintReady)
        XCTAssertEqual(result.report.structure, .canal)
        XCTAssertEqual(
            result.report.volumeCubicMillimetres,
            result.report.sourceMaskVolumeCubicMillimetres,
            accuracy: 0.15 * result.report.sourceMaskVolumeCubicMillimetres
        )
    }

    func testCombinedJawAndTeethFuseIntoOneSolid() throws {
        let fixture = try Self.sharedJaw.get()
        let jaw = try Self.sharedMandible.get()
        let combined = try DentalSmoothSurfaceBuilder.makeCombinedMesh(
            segments: [.lowerTeeth, .mandible],
            masks: fixture.masks,
            segmentationGeometry: fixture.geometry,
            volume: fixture.volume,
            airThreshold: fixture.airThreshold,
            policy: Self.quick(.combined(for: [.mandible, .lowerTeeth]))
        )
        XCTAssertEqual(combined.report.structure, .combined)
        XCTAssertEqual(combined.report.segmentIDs, [DentalSegment.mandible.id, DentalSegment.lowerTeeth.id])
        XCTAssertTrue(combined.report.isPrintReady)
        XCTAssertEqual(combined.report.shellCount, 1)
        XCTAssertGreaterThan(combined.report.volumeCubicMillimetres, jaw.report.volumeCubicMillimetres)
        let surface = Self.indexed(combined.mesh)
        for tooth in fixture.toothAxes {
            XCTAssertTrue(Self.contains(surface, fixture.meshPoint(tooth.inSocket)))
            XCTAssertTrue(Self.contains(surface, fixture.meshPoint(tooth.inPulp)))
        }
        XCTAssertEqual(
            DentalSmoothSurfaceBuilder.requiredHelperSegments(forCombined: [.mandible, .lowerTeeth]),
            [.inferiorAlveolarNerves]
        )
    }

    func testBothArchesArePreparedSeparately() throws {
        let all: [DentalSegment] = [.maxilla, .mandible, .upperTeeth, .lowerTeeth]
        XCTAssertEqual(DentalSmoothSurfaceBuilder.preparationArches(for: all), [[.maxilla, .upperTeeth], [.mandible, .lowerTeeth]])
        XCTAssertEqual(
            DentalSmoothSurfaceBuilder.preparationArches(for: [.mandible, .lowerTeeth, .inferiorAlveolarNerves]),
            [[.mandible, .lowerTeeth, .inferiorAlveolarNerves]]
        )
        XCTAssertEqual(DentalSmoothSurfaceBuilder.preparationArches(for: [.maxilla, .upperTeeth]), [[.maxilla, .upperTeeth]])
        XCTAssertEqual(
            DentalSmoothSurfaceBuilder.preparationArches(for: [.upperTeeth, .inferiorAlveolarNerves]),
            [[.upperTeeth], [.inferiorAlveolarNerves]]
        )
        // Only the lower arch looks for marrow with the detection closing, so
        // an export of both jaws never fills the upper jaw's sinuses through it.
        let preparations = DentalSmoothSurfaceBuilder.archPreparations(for: all, policy: .combined(for: all))
        XCTAssertEqual(preparations.map(\.segments), [[.maxilla, .upperTeeth], [.mandible, .lowerTeeth]])
        XCTAssertEqual(
            preparations.map(\.policy.cavityDetectionRadiusMillimeters),
            [0, DentalSmoothSurfacePolicy.mandibleCavityDetectionRadiusMillimeters]
        )
        for segments in [[DentalSegment.mandible, .lowerTeeth], [.maxilla, .upperTeeth], [.mandible]] {
            let policy = segments.count == 1 ? DentalSmoothSurfacePolicy.policy(for: segments[0]) : .combined(for: segments)
            XCTAssertEqual(DentalSmoothSurfaceBuilder.archPreparations(for: segments, policy: policy).map(\.policy), [policy])
        }

        // Upper and lower tooth blocks 0.8 mm apart, each on its jaw: one
        // closing over both arches bridged the gap, which the peel had to
        // keep because it was the only link between them.
        let apart = try Self.twoArchFixture(contacts: false)
        func build(_ fixture: Fixture, _ segments: [DentalSegment]) throws -> DentalSmoothSurfaceBuilder.Result {
            try DentalSmoothSurfaceBuilder.makeSurface(
                segments: segments, masks: fixture.masks, segmentationGeometry: fixture.geometry,
                volume: fixture.volume, airThreshold: fixture.airThreshold, maximumWorkingBytes: nil,
                policy: Self.quick(.combined(for: segments)), keepsIntermediates: true, isCancelled: { false }
            )
        }
        func gapSolidVoxels(_ result: DentalSmoothSurfaceBuilder.Result, excludingPillars: Bool) throws -> Int {
            let solid = try XCTUnwrap(result.diagnostics.solid)
            var count = 0
            for z in Self.twoArchGapSlices {
                for y in Self.twoArchToothRows {
                    for x in Self.twoArchToothColumns
                    where !(excludingPillars && Self.twoArchPillarColumns.contains(x) && y == Self.twoArchPillarRow)
                    && solid.contains(x: x, y: y, z: z) {
                        count += 1
                    }
                }
            }
            return count
        }
        let separate = try build(apart, all)
        XCTAssertTrue(separate.report.isPrintReady)
        XCTAssertEqual(separate.report.shellCount, 2, "the arches stay apart")
        XCTAssertEqual(try gapSolidVoxels(separate, excludingPillars: false), 0)
        XCTAssertEqual(separate.report.segmentIDs, all.map(\.id))

        // With two one-voxel contacts the arches form one solid through the
        // contacts only: no membrane spans the gap between them.
        let touching = try Self.twoArchFixture(contacts: true)
        let joined = try build(touching, all)
        XCTAssertTrue(joined.report.isPrintReady)
        XCTAssertEqual(joined.report.shellCount, 1)
        XCTAssertEqual(try gapSolidVoxels(joined, excludingPillars: true), 0)
        XCTAssertGreaterThan(try gapSolidVoxels(joined, excludingPillars: false), 0, "the contacts themselves are solid")

        // Each arch alone still fuses its jaw and teeth into one solid.
        let upper = try build(apart, [.maxilla, .upperTeeth])
        let lower = try build(apart, [.mandible, .lowerTeeth])
        for single in [upper, lower] {
            XCTAssertTrue(single.report.isPrintReady)
            XCTAssertEqual(single.report.shellCount, 1, single.report.segmentIDs.joined(separator: "+"))
        }
        // Both arches are each prepared as their own export: the solid is the
        // two arch solids together, and only the lower one ran detection.
        let both = try XCTUnwrap(separate.diagnostics.solid)
        let upperSolid = try XCTUnwrap(upper.diagnostics.solid)
        let lowerSolid = try XCTUnwrap(lower.diagnostics.solid)
        var mismatches = 0
        for z in 0..<apart.volume.slices {
            for y in 0..<apart.volume.rows {
                for x in 0..<apart.volume.columns
                where both.contains(x: x, y: y, z: z) != (upperSolid.contains(x: x, y: y, z: z) || lowerSolid.contains(x: x, y: y, z: z)) {
                    mismatches += 1
                }
            }
        }
        XCTAssertEqual(mismatches, 0)
        XCTAssertEqual(separate.report.cavityDetectionRadiusMillimetres, DentalSmoothSurfacePolicy.mandibleCavityDetectionRadiusMillimeters)
        XCTAssertNil(upper.report.cavityDetectionRadiusMillimetres)
        XCTAssertNotNil(lower.report.cavityDetectionRadiusMillimetres)

        // An arch whose only piece falls below the size limit is left out,
        // as preparing both arches together dropped it, rather than failing
        // the export.
        var speck = apart
        var tiny = VoxelMask(columns: apart.volume.columns, rows: apart.volume.rows, slices: apart.volume.slices)
        for z in 15...17 {
            for y in 19...21 {
                for x in 29...31 { _ = tiny.insert(tiny.linearIndex(x: x, y: y, z: z)) }
            }
        }
        speck.masks[.lowerTeeth] = tiny
        let upperWithSpeck = try build(speck, [.maxilla, .upperTeeth, .lowerTeeth])
        XCTAssertTrue(upperWithSpeck.report.isPrintReady)
        XCTAssertEqual(upperWithSpeck.diagnostics.solid, upper.diagnostics.solid)
        speck.masks[.lowerTeeth] = VoxelMask(columns: tiny.columns, rows: tiny.rows, slices: tiny.slices)
        XCTAssertEqual(try build(speck, [.maxilla, .upperTeeth, .lowerTeeth]).diagnostics.solid, upper.diagnostics.solid)
        speck.masks[.maxilla] = VoxelMask(columns: tiny.columns, rows: tiny.rows, slices: tiny.slices)
        speck.masks[.upperTeeth] = VoxelMask(columns: tiny.columns, rows: tiny.rows, slices: tiny.slices)
        XCTAssertThrowsError(try build(speck, [.maxilla, .upperTeeth, .lowerTeeth])) { error in
            guard case SkullMeshBuildError.emptySurface = error else { return XCTFail("\(error)") }
        }
    }

    // MARK: - Air guard

    func testAirGuardLeavesALargeAirCavityEmptyButFillsTissue() throws {
        let air = try Self.sharedAirSinus.get()
        let guarded = try Self.sharedGuardedSinus.get()
        XCTAssertEqual(guarded.report.unfilledAirCavityCount, 1)
        XCTAssertGreaterThan(guarded.report.unfilledAirCavityVolumeCubicMillimetres, 100)
        XCTAssertTrue(guarded.report.closedManifold)
        XCTAssertEqual(guarded.report.pinchedVertexCount, 0)
        XCTAssertEqual(guarded.report.shellCount, 2, "outer surface plus the sinus wall")
        XCTAssertFalse(Self.contains(guarded.surface, air.meshPoint(air.cavityPoint)))

        // Without CT the same cavity is treated as marrow and filled.
        let unguarded = try Self.sharedUnguardedSinus.get()
        XCTAssertEqual(unguarded.report.unfilledAirCavityCount, 0)
        XCTAssertEqual(unguarded.report.shellCount, 1)
        XCTAssertTrue(Self.contains(unguarded.surface, air.meshPoint(air.cavityPoint)))

        // Soft tissue in the cavity is filled even with the guard on.
        let tissue = try Self.sinusFixture(cavityIsAir: false)
        let filled = try tissue.build(.maxilla)
        XCTAssertEqual(filled.report.unfilledAirCavityCount, 0)
        XCTAssertEqual(filled.report.shellCount, 1)
        XCTAssertTrue(Self.contains(filled.surface, tissue.meshPoint(tissue.cavityPoint)))
    }

    func testClosingNeverBridgesAir() throws {
        let air = try Self.sharedAirSinus.get()
        let guarded = try Self.sharedGuardedSinus.get()
        XCTAssertGreaterThan(guarded.report.airExcludedFromClosingVolumeCubicMillimetres, 0)
        XCTAssertFalse(Self.contains(guarded.surface, air.meshPoint(air.gapPoint)), "closing bridged an air gap")

        // By default the closing's bridges are peeled off again, so the slot
        // between the plates keeps its labelled shape with or without CT.
        let unguarded = try Self.sharedUnguardedSinus.get()
        XCTAssertEqual(unguarded.report.airExcludedFromClosingVolumeCubicMillimetres, 0)
        XCTAssertEqual(unguarded.report.closingBridges, .removedKeepingTopology)
        XCTAssertFalse(Self.contains(unguarded.surface, air.meshPoint(air.gapPoint)))

        // With bridges kept, only the air guard keeps the slot open.
        var keeping = Self.quick(.policy(for: .maxilla))
        keeping.closingBridges = .kept
        func build(airThreshold: Double?) throws -> DentalSmoothSurfaceBuilder.Result {
            try DentalSmoothSurfaceBuilder.makeSurface(
                segments: [.maxilla], masks: air.masks, segmentationGeometry: air.geometry, volume: air.volume,
                airThreshold: airThreshold, maximumWorkingBytes: nil, policy: keeping, isCancelled: { false }
            )
        }
        let keptGuarded = try build(airThreshold: air.airThreshold)
        let keptUnguarded = try build(airThreshold: nil)
        XCTAssertGreaterThan(
            keptUnguarded.report.closingAddedVolumeCubicMillimetres,
            keptGuarded.report.closingAddedVolumeCubicMillimetres
        )
        XCTAssertFalse(Self.contains(keptGuarded.surface, air.meshPoint(air.gapPoint)), "closing bridged an air gap")
        XCTAssertTrue(Self.contains(keptUnguarded.surface, air.meshPoint(air.gapPoint)))
    }

    // MARK: - Frame, report, budget

    func testSmoothSurfaceOverlaysTheExactVoxelSurface() throws {
        // Label cells coarser than the source voxels: the source mask is a
        // nearest-cell copy of the labels, so the two surfaces differ by that
        // resampling, at most about half a cell and less for bulky shapes.
        let fixture = try Self.sharedJaw.get()
        let cell = max(fixture.geometry.rightSpacing, fixture.geometry.anteriorSpacing, fixture.geometry.superiorSpacing)
        for (segment, centroidTolerance) in [(DentalSegment.lowerTeeth, 0.5 * cell), (.inferiorAlveolarNerves, cell)] {
            let smooth = try DentalSmoothSurfaceBuilder.makeMesh(
                for: segment, masks: fixture.masks, segmentationGeometry: fixture.geometry,
                volume: fixture.volume, airThreshold: fixture.airThreshold
            ).mesh
            let exact = try DentalSegmentSurfaceBuilder.makeMesh(
                for: segment, mask: fixture.masks[segment]!, volume: fixture.volume
            )
            for axis in 0..<3 {
                XCTAssertEqual(smooth.boundsMinimum[axis], exact.boundsMinimum[axis], accuracy: Float(cell), "\(segment.id) min \(axis)")
                XCTAssertEqual(smooth.boundsMaximum[axis], exact.boundsMaximum[axis], accuracy: Float(cell), "\(segment.id) max \(axis)")
            }
            XCTAssertLessThan(Self.length(Self.volumeCentroid(smooth) - Self.volumeCentroid(exact)), centroidTolerance, segment.id)
        }

        // Label cells on the source voxels: the surfaces coincide to a
        // fraction of a voxel. The air guard keeps the cavity and the slot
        // open, so both solids hold the same bone.
        let aligned = try Self.sharedAirSinus.get()
        let smooth = try DentalSmoothSurfaceBuilder.makeMesh(
            for: .maxilla, masks: aligned.masks, segmentationGeometry: aligned.geometry,
            volume: aligned.volume, airThreshold: aligned.airThreshold
        ).mesh
        let exact = try DentalSegmentSurfaceBuilder.makeMesh(
            for: .maxilla, mask: aligned.masks[.maxilla]!, volume: aligned.volume
        )
        for axis in 0..<3 {
            XCTAssertEqual(smooth.boundsMinimum[axis], exact.boundsMinimum[axis], accuracy: Float(0.75 * Self.pitch), "min \(axis)")
            XCTAssertEqual(smooth.boundsMaximum[axis], exact.boundsMaximum[axis], accuracy: Float(0.75 * Self.pitch), "max \(axis)")
        }
        XCTAssertLessThan(Self.length(Self.volumeCentroid(smooth) - Self.volumeCentroid(exact)), 0.25 * Self.pitch)
    }

    func testSourceGridFallbackWithoutLabelGeometry() throws {
        let fixture = try Self.sharedJaw.get()
        let result = try DentalSmoothSurfaceBuilder.makeSurface(
            segments: [.lowerTeeth], masks: fixture.masks, segmentationGeometry: nil, volume: fixture.volume,
            airThreshold: fixture.airThreshold, maximumWorkingBytes: nil, policy: .policy(for: .lowerTeeth),
            isCancelled: { false }
        )
        XCTAssertFalse(result.report.sampledOnLabelGrid)
        XCTAssertTrue(result.report.isPrintReady)
        XCTAssertEqual(result.report.shellCount, fixture.toothAxes.count)
    }

    func testReportRoundTripsAndCarriesNoStudyMetadata() throws {
        let result = try Self.sharedMandible.get()
        let report = result.report
        XCTAssertEqual(report.pipelineVersion, DentalSmoothSurfaceBuilder.pipelineVersion)
        XCTAssertEqual(DentalSmoothSurfaceBuilder.pipelineVersion, "dental-smooth-surface-5")
        XCTAssertEqual(report.style, .smooth)
        XCTAssertEqual(report.closingRadiusMillimetres, 0.6)
        XCTAssertEqual(report.smoothingIterations, DentalSmoothSurfacePolicy.policy(for: .mandible).smoothing.iterations)
        XCTAssertEqual(report.targetTriangleCount, 300_000)
        XCTAssertTrue(report.reachedTriangleTarget)
        XCTAssertGreaterThanOrEqual(report.maximumSimplificationErrorMillimetres, 0)
        XCTAssertEqual(report.cavityDetectionRadiusMillimetres, 0.8)
        XCTAssertEqual(report.rimSmoothingPasses, 5)
        XCTAssertGreaterThan(report.rimVertexCount ?? 0, 0)
        // Only rims move: far fewer vertices than the extracted surface has
        // (about half its triangle count).
        XCTAssertLessThan(report.rimVertexCount ?? .max, result.diagnostics.extractedTriangleCount / 4)

        let data = try JSONEncoder().encode(report)
        XCTAssertEqual(try JSONDecoder().decode(DentalSmoothSurfaceReport.self, from: data), report)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        // Every key at every level, including the edge refinement record.
        var keys = Set<String>()
        func collect(_ value: Any) {
            if let dictionary = value as? [String: Any] {
                for (key, nested) in dictionary {
                    keys.insert(key.lowercased())
                    collect(nested)
                }
            } else if let array = value as? [Any] {
                array.forEach(collect)
            }
        }
        collect(object)
        XCTAssertTrue(keys.contains("cavitydetectionradiusmillimetres"))
        XCTAssertTrue(keys.contains("rimvertexcount"))
        for forbidden in ["patient", "name", "birth", "study", "series", "uid", "date", "institution", "path"] {
            XCTAssertFalse(keys.contains { $0.contains(forbidden) }, "report key mentions \(forbidden)")
        }

        // Sidecars written before these fields decode with them absent.
        var older = object
        for key in ["cavityDetectionRadiusMillimetres", "rimSmoothingPasses", "rimVertexCount"] {
            older[key] = nil
        }
        let decoded = try JSONDecoder().decode(
            DentalSmoothSurfaceReport.self, from: JSONSerialization.data(withJSONObject: older)
        )
        XCTAssertNil(decoded.cavityDetectionRadiusMillimetres)
        XCTAssertNil(decoded.rimSmoothingPasses)
        XCTAssertNil(decoded.rimVertexCount)
        XCTAssertEqual(object["style"] as? String, "smooth")
    }

    func testPoliciesAndHelpers() {
        XCTAssertEqual(DentalSmoothSurfaceBuilder.requiredHelperSegments(for: .maxilla), [.upperTeeth])
        XCTAssertEqual(DentalSmoothSurfaceBuilder.requiredHelperSegments(for: .mandible), [.lowerTeeth, .inferiorAlveolarNerves])
        XCTAssertEqual(DentalSmoothSurfaceBuilder.requiredHelperSegments(for: .upperTeeth), [])
        XCTAssertEqual(DentalSmoothSurfaceBuilder.requiredHelperSegments(for: .inferiorAlveolarNerves), [])
        XCTAssertEqual(DentalSmoothSurfaceBuilder.requiredHelperSegments(forCombined: [.maxilla, .upperTeeth]), [])
        XCTAssertEqual(DentalSmoothSurfaceBuilder.requiredHelperSegments(forCombined: [.maxilla, .mandible]), [.upperTeeth, .lowerTeeth, .inferiorAlveolarNerves])

        let maxilla = DentalSmoothSurfacePolicy.policy(for: .maxilla)
        XCTAssertEqual(maxilla.closingRadiusMillimeters, 0.6)
        XCTAssertTrue(maxilla.sealsWithOwnTeeth)
        XCTAssertFalse(maxilla.mergesCanalIntoMandible)
        XCTAssertEqual(maxilla.simplification.targetTriangleCount, 400_000)
        let mandible = DentalSmoothSurfacePolicy.policy(for: .mandible)
        XCTAssertFalse(mandible.mergesCanalIntoMandible)
        XCTAssertTrue(mandible.carvesCanalFromMandible)
        XCTAssertFalse(maxilla.carvesCanalFromMandible)
        for jaw in [maxilla, mandible] {
            XCTAssertEqual(jaw.closingBridges, .removedKeepingTopology)
            XCTAssertTrue(jaw.usesSoftMargins)
        }
        XCTAssertTrue(DentalSmoothSurfacePolicy.combined(for: [.mandible, .lowerTeeth]).carvesCanalFromMandible)
        XCTAssertEqual(DentalSmoothSurfacePolicy.policy(for: .lowerTeeth).closingRadiusMillimeters, 0)
        XCTAssertEqual(DentalSmoothSurfacePolicy.policy(for: .lowerTeeth).minimumComponentFractionOfLargest, 0, "never drop a whole tooth")
        XCTAssertEqual(DentalSmoothSurfacePolicy.combined(for: [.maxilla, .upperTeeth]).simplification.targetTriangleCount, 600_000)
        XCTAssertEqual(DentalSmoothSurfacePolicy.combined(for: [.mandible, .lowerTeeth]).closingRadiusMillimeters, 0.6)

        // Without a jaw nothing closes occluding crowns together or drops a
        // small whole tooth or canal piece.
        let teeth = DentalSmoothSurfacePolicy.combined(for: [.upperTeeth, .lowerTeeth])
        XCTAssertEqual(teeth.closingRadiusMillimeters, 0)
        XCTAssertEqual(teeth.minimumComponentVolume, 10)
        XCTAssertEqual(teeth.minimumComponentFractionOfLargest, 0)
        XCTAssertEqual(DentalSmoothSurfacePolicy.combined(for: [.lowerTeeth, .inferiorAlveolarNerves]).minimumComponentVolume, 5)

        let upperTeeth = DentalSmoothSurfacePolicy.policy(for: .upperTeeth)
        let lowerTeeth = DentalSmoothSurfacePolicy.policy(for: .lowerTeeth)
        let canal = DentalSmoothSurfacePolicy.policy(for: .inferiorAlveolarNerves)
        let upperCombined = DentalSmoothSurfacePolicy.combined(for: [.maxilla, .upperTeeth])
        let lowerCombined = DentalSmoothSurfacePolicy.combined(for: [.mandible, .lowerTeeth])
        let bothJaws = DentalSmoothSurfacePolicy.combined(for: [.maxilla, .mandible])

        // The mandible's marrow is also found with a 0.8 mm detection closing.
        XCTAssertEqual(DentalSmoothSurfacePolicy.mandibleCavityDetectionRadiusMillimeters, 0.8)
        for policy in [mandible, lowerCombined, bothJaws] {
            XCTAssertEqual(policy.cavityDetectionRadiusMillimeters, 0.8)
        }
        for policy in [maxilla, upperTeeth, lowerTeeth, canal, upperCombined, teeth] {
            XCTAssertEqual(policy.cavityDetectionRadiusMillimeters, 0)
        }

        // The upper jaw's triangle target grows with its area up to 800k.
        for policy in [maxilla, upperCombined, bothJaws] {
            XCTAssertEqual(policy.trianglesPerSquareMillimetre, 10)
            XCTAssertEqual(policy.maximumTriangleCount, 800_000)
        }
        for policy in [mandible, lowerCombined, upperTeeth, lowerTeeth, canal, teeth] {
            XCTAssertNil(policy.trianglesPerSquareMillimetre)
            XCTAssertNil(policy.maximumTriangleCount)
        }

        // Every export asks for vertices at least 10 µm apart (best effort).
        XCTAssertEqual(DentalSmoothSurfacePolicy.weldSafeVertexSpacing, 0.010)
        for policy in [maxilla, mandible, upperTeeth, lowerTeeth, canal, upperCombined, lowerCombined, bothJaws, teeth] {
            XCTAssertEqual(policy.simplification.minimumEdgeLength, 0.010)
        }

        // Rim passes run on jaws and on combined exports with a jaw.
        XCTAssertEqual(DentalSmoothSurfacePolicy.jawRimSmoothingPasses, 5)
        for policy in [maxilla, mandible, upperCombined, lowerCombined, bothJaws] {
            XCTAssertEqual(policy.rimSmoothingPasses, 5)
        }
        for policy in [upperTeeth, lowerTeeth, canal, teeth] {
            XCTAssertEqual(policy.rimSmoothingPasses, 0)
        }

        // The lower jaw judges thin walls against the blur measured on the CT;
        // the upper jaw keeps the millimetre limits.
        for policy in [maxilla, upperCombined, bothJaws] {
            XCTAssertEqual(policy.edgeRefinement, .standard)
        }
        for policy in [mandible, lowerCombined] {
            XCTAssertEqual(policy.edgeRefinement, .blurRelative)
        }
        XCTAssertNotNil(SurfaceEdgeRefiner.Parameters.blurRelative.blurScaling)
        XCTAssertNil(SurfaceEdgeRefiner.Parameters.standard.blurScaling)

        // Without a jaw, a set with the canal is smoothed as the canal is;
        // teeth alone keep the teeth smoothing and a jaw set the jaw's.
        XCTAssertEqual(canal.smoothing.passBand, 0.02)
        for segments in [[DentalSegment.lowerTeeth, .inferiorAlveolarNerves], [.upperTeeth, .lowerTeeth, .inferiorAlveolarNerves]] {
            XCTAssertEqual(DentalSmoothSurfacePolicy.combined(for: segments).smoothing, canal.smoothing)
        }
        XCTAssertEqual(teeth.smoothing, lowerTeeth.smoothing)
        XCTAssertEqual(DentalSmoothSurfacePolicy.combined(for: [.mandible, .inferiorAlveolarNerves]).smoothing, mandible.smoothing)
    }

    func testUpperJawTriangleTargetScalesWithAreaUpToTheCap() throws {
        let maxilla = DentalSmoothSurfacePolicy.policy(for: .maxilla)
        // A reference-sized upper jaw keeps 400k; a larger one gets 10 per
        // mm², up to 800k.
        XCTAssertEqual(DentalSmoothSurfaceBuilder.triangleTarget(for: maxilla, surfaceArea: 38_807), 400_000)
        XCTAssertEqual(DentalSmoothSurfaceBuilder.triangleTarget(for: maxilla, surfaceArea: 76_615), 766_150)
        XCTAssertEqual(DentalSmoothSurfaceBuilder.triangleTarget(for: maxilla, surfaceArea: 99_239), 800_000)
        XCTAssertEqual(DentalSmoothSurfaceBuilder.triangleTarget(for: .policy(for: .mandible), surfaceArea: 25_000), 300_000)
        XCTAssertEqual(DentalSmoothSurfaceBuilder.triangleTarget(for: .policy(for: .mandible), surfaceArea: 99_239), 300_000)
        let upperCombined = DentalSmoothSurfacePolicy.combined(for: [.maxilla, .upperTeeth])
        XCTAssertEqual(DentalSmoothSurfaceBuilder.triangleTarget(for: upperCombined, surfaceArea: 38_958), 600_000)
        XCTAssertEqual(DentalSmoothSurfaceBuilder.triangleTarget(for: upperCombined, surfaceArea: 101_011), 800_000)
        let lowerCombined = DentalSmoothSurfacePolicy.combined(for: [.mandible, .lowerTeeth])
        XCTAssertEqual(DentalSmoothSurfaceBuilder.triangleTarget(for: lowerCombined, surfaceArea: 101_011), 600_000)
        // An unmeasurable area keeps the policy's own target.
        XCTAssertEqual(DentalSmoothSurfaceBuilder.triangleTarget(for: maxilla, surfaceArea: .nan), 400_000)
        XCTAssertEqual(DentalSmoothSurfaceBuilder.triangleTarget(for: maxilla, surfaceArea: 0), 400_000)

        let sphere = try Self.sphereSurface(radius: 6)
        XCTAssertEqual(DentalSmoothSurfaceBuilder.surfaceArea(of: sphere), 4 * .pi * 36, accuracy: 0.02 * 4 * .pi * 36)
        XCTAssertEqual(
            DentalSmoothSurfaceBuilder.surfaceArea(of: sphere), sphere.topologyReport().surfaceArea, accuracy: 0.01
        )
    }

    func testSimplificationTargetAndRelaxedPassAreReported() throws {
        let fixture = try Self.sharedJaw.get()
        var policy = Self.quick(.policy(for: .mandible))
        policy.simplification.targetTriangleCount = 4_000
        let result = try DentalSmoothSurfaceBuilder.makeSurface(
            segments: [.mandible], masks: fixture.masks, segmentationGeometry: fixture.geometry,
            volume: fixture.volume, airThreshold: fixture.airThreshold, maximumWorkingBytes: nil,
            policy: policy, isCancelled: { false }
        )
        XCTAssertTrue(result.report.closedManifold)
        XCTAssertEqual(result.report.pinchedVertexCount, 0)
        XCTAssertEqual(result.report.targetTriangleCount, 4_000)
        XCTAssertLessThanOrEqual(result.report.maximumSimplificationErrorMillimetres, policy.simplification.relaxedMaximumError + 1e-9)
        if result.report.reachedTriangleTarget {
            XCTAssertLessThanOrEqual(result.report.triangleCount, 4_000)
        } else {
            XCTAssertTrue(result.report.usedRelaxedSimplification)
        }
    }

    func testBudgetEstimateAndRefusal() throws {
        let fixture = try Self.sharedJaw.get()
        let estimate = try XCTUnwrap(DentalSmoothSurfaceBuilder.estimatedPeakBytes(
            for: [.mandible], masks: fixture.masks, segmentationGeometry: fixture.geometry, volume: fixture.volume
        ))
        XCTAssertGreaterThan(estimate, 16 * 1_048_576)
        let combined = try XCTUnwrap(DentalSmoothSurfaceBuilder.estimatedPeakBytes(
            for: [.mandible, .lowerTeeth], masks: fixture.masks, segmentationGeometry: fixture.geometry, volume: fixture.volume
        ))
        XCTAssertGreaterThanOrEqual(combined, estimate - 4 * ((fixture.volume.voxelCount + 7) / 8))
        XCTAssertNil(DentalSmoothSurfaceBuilder.estimatedPeakBytes(
            for: [.maxilla], masks: [:], segmentationGeometry: fixture.geometry, volume: fixture.volume
        ))

        XCTAssertThrowsError(try DentalSmoothSurfaceBuilder.makeMesh(
            for: .mandible, masks: fixture.masks, segmentationGeometry: fixture.geometry, volume: fixture.volume,
            airThreshold: fixture.airThreshold, maximumWorkingBytes: estimate / 4
        )) { error in
            guard case SkullMeshBuildError.tooComplex = error else { return XCTFail("\(error)") }
        }
        XCTAssertNoThrow(try DentalSmoothSurfaceBuilder.makeMesh(
            for: .mandible, masks: fixture.masks, segmentationGeometry: fixture.geometry, volume: fixture.volume,
            airThreshold: fixture.airThreshold, maximumWorkingBytes: 2 * estimate,
            policy: Self.quick(.policy(for: .mandible))
        ))
    }

    func testTinyPositiveSourcePitchesRefuseSmoothBuildsWithoutTrappingInTheEstimate() throws {
        var mask = VoxelMask(columns: 2, rows: 2, slices: 2)
        for index in 0..<mask.voxelCount { _ = mask.insert(index) }
        for pitch in [1e-20, 1e-100] {
            let volume = DICOMVolume(voxels: [UInt16](repeating: 1000, count: 8), info: DICOMSeriesInfo(
                identity: .init(), columns: 2, rows: 2, slices: 2,
                spacing: .init(row: pitch, column: pitch, slice: pitch), orientation: .standardAxial,
                modality: "CT", sourceFileCount: 2, ignoredFileCount: 0,
                photometricInterpretation: "MONOCHROME2", bitsStored: 16, isSigned: false,
                rescaleSlope: 1, rescaleIntercept: 0, valueSlope: 1, valueIntercept: 0,
                defaultWindowCenter: 500, defaultWindowWidth: 2000, valueMinimum: 0, valueMaximum: 2000))
            let geometry = try DentalSegmentatorEngine.makeGeometry(volume: volume)
            XCTAssertNoThrow(try DentalSourceLabelMapping(segmentationGeometry: geometry, volume: volume))
            XCTAssertNil(DentalSmoothSurfaceBuilder.estimatedPeakBytes(
                for: [.mandible], masks: [.mandible: mask], segmentationGeometry: geometry, volume: volume))
            for budget: Int? in [nil, 16 * 1_048_576] {
                XCTAssertThrowsError(try DentalSmoothSurfaceBuilder.makeMesh(
                    for: .mandible, masks: [.mandible: mask], segmentationGeometry: geometry,
                    volume: volume, airThreshold: nil, maximumWorkingBytes: budget)) { error in
                    guard case SkullMeshBuildError.invalidVolume = error else { return XCTFail("\(error)") }
                }
            }
        }
    }

    func testPeakEstimateAddsTheLaterStagesWherePreparationLeads() throws {
        let mebibyte = 1_048_576.0
        func estimate(
            crop: Double, cells: Double, triangles: Double, detects: Bool = false, arches: Bool = false
        ) -> DentalSmoothSurfaceBuilder.PeakEstimate {
            .init(
                cropVoxels: crop, labelCells: cells, extractedTriangles: triangles, maskBytes: 0,
                detectsCavities: detects, preparesArchesSeparately: arches
            )
        }
        // A large crop with few triangles: the occupancy and surface stages
        // add to what preparation leaves behind.
        let lower = estimate(crop: 140e6, cells: 19e6, triangles: 2.4e6, detects: true)
        XCTAssertEqual(Double(try XCTUnwrap(lower.bytes)), 16 * mebibyte + 3 * 140e6 + 2 * 19e6 + 35 * 2.4e6, accuracy: 1)
        XCTAssertEqual(
            estimate(crop: 140e6, cells: 19e6, triangles: 2.4e6, arches: true).bytes,
            lower.bytes, "both arches prepared separately hold as much as detection"
        )
        XCTAssertLessThan(
            try XCTUnwrap(estimate(crop: 140e6, cells: 19e6, triangles: 2.4e6).bytes), try XCTUnwrap(lower.bytes)
        )
        // Many triangles on a modest crop: the surface stages lead.
        let upper = estimate(crop: 40e6, cells: 18e6, triangles: 3e6)
        XCTAssertEqual(
            Double(try XCTUnwrap(upper.bytes)), 16 * mebibyte + 3e6 * DentalSmoothSurfaceBuilder.bytesPerExtractedTriangle,
            accuracy: 1
        )

        // Real masks: a selection of both arches is prepared arch by arch.
        let fixture = try Self.twoArchFixture(contacts: false)
        let both = try XCTUnwrap(DentalSmoothSurfaceBuilder.peakEstimate(
            for: [.maxilla, .mandible, .upperTeeth, .lowerTeeth], masks: fixture.masks,
            segmentationGeometry: fixture.geometry, volume: fixture.volume
        ))
        XCTAssertTrue(both.preparesArchesSeparately)
        XCTAssertTrue(both.detectsCavities)
        let one = try XCTUnwrap(DentalSmoothSurfaceBuilder.peakEstimate(
            for: [.maxilla, .upperTeeth], masks: fixture.masks,
            segmentationGeometry: fixture.geometry, volume: fixture.volume
        ))
        XCTAssertFalse(one.preparesArchesSeparately)
        XCTAssertFalse(one.detectsCavities)
        XCTAssertEqual(
            DentalSmoothSurfaceBuilder.estimatedPeakBytes(
                for: [.maxilla, .upperTeeth], masks: fixture.masks, segmentationGeometry: fixture.geometry, volume: fixture.volume
            ),
            one.bytes
        )
    }

    func testEstimateCountsBoundaryVoxelsAndHonoursCancellation() throws {
        let fixture = try Self.sharedJaw.get()
        let mask = try XCTUnwrap(fixture.masks[.mandible])
        var expected = 0
        mask.forEachSetVoxel { x, y, z in
            let faces = [(x - 1, y, z), (x + 1, y, z), (x, y - 1, z), (x, y + 1, z), (x, y, z - 1), (x, y, z + 1)]
            if faces.contains(where: { !mask.contains(x: $0.0, y: $0.1, z: $0.2) }) { expected += 1 }
        }
        XCTAssertGreaterThan(expected, 0)
        XCTAssertEqual(try DentalSmoothSurfaceBuilder.boundaryVoxelCount(mask), expected)
        XCTAssertThrowsError(try DentalSmoothSurfaceBuilder.boundaryVoxelCount(mask, isCancelled: { true })) { error in
            XCTAssertTrue(error is CancellationError)
        }
        XCTAssertThrowsError(try DentalSmoothSurfaceBuilder.estimatedPeakBytes(
            for: [.mandible], masks: fixture.masks, segmentationGeometry: fixture.geometry, volume: fixture.volume,
            isCancelled: { true }
        )) { error in
            XCTAssertTrue(error is CancellationError)
        }
        XCTAssertEqual(
            try DentalSmoothSurfaceBuilder.estimatedPeakBytes(
                for: [.mandible], masks: fixture.masks, segmentationGeometry: fixture.geometry, volume: fixture.volume,
                isCancelled: { false }
            ),
            DentalSmoothSurfaceBuilder.estimatedPeakBytes(
                for: [.mandible], masks: fixture.masks, segmentationGeometry: fixture.geometry, volume: fixture.volume
            )
        )
    }

    func testMissingMaskAndCancellation() throws {
        let fixture = try Self.sharedJaw.get()
        XCTAssertThrowsError(try DentalSmoothSurfaceBuilder.makeMesh(
            for: .maxilla, masks: [:], segmentationGeometry: fixture.geometry, volume: fixture.volume, airThreshold: nil
        )) { error in
            XCTAssertEqual(error as? DentalSegmentationSourceError, .invalidSegment)
        }
        XCTAssertThrowsError(try DentalSmoothSurfaceBuilder.makeMesh(
            for: .mandible, masks: fixture.masks, segmentationGeometry: fixture.geometry, volume: fixture.volume,
            airThreshold: fixture.airThreshold, isCancelled: { true }
        )) { error in
            XCTAssertTrue(error is CancellationError, "\(error)")
        }
        // Cancelling partway through also stops the build.
        let calls = CallCounter()
        XCTAssertThrowsError(try DentalSmoothSurfaceBuilder.makeMesh(
            for: .mandible, masks: fixture.masks, segmentationGeometry: fixture.geometry, volume: fixture.volume,
            airThreshold: fixture.airThreshold, isCancelled: { calls.increment() > 40 }
        )) { error in
            XCTAssertTrue(error is CancellationError, "\(error)")
        }
    }

    func testPinchedVertexIsDetected() {
        // Two tetrahedra sharing only one vertex: every edge is manifold, but
        // the shared vertex has two separate fans.
        let positions: [SIMD3<Float>] = [
            SIMD3(0, 0, 0), SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1),
            SIMD3(-1, 0, 0), SIMD3(0, -1, 0), SIMD3(0, 0, -1)
        ]
        let first: [UInt32] = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]
        let second: [UInt32] = [0, 4, 5, 0, 6, 4, 0, 5, 6, 4, 6, 5]
        let pinched = IndexedSurfaceMesh(positions: positions, indices: first + second)
        XCTAssertTrue(pinched.topologyReport().isClosedManifold)
        XCTAssertEqual(DentalSmoothSurfaceBuilder.pinchedVertexCount(pinched), 1)
        let single = IndexedSurfaceMesh(positions: Array(positions[0..<4]), indices: first)
        XCTAssertEqual(DentalSmoothSurfaceBuilder.pinchedVertexCount(single), 0)
    }

    func testFoldRepairTurnsFoldedTrianglesBack() throws {
        let original = try Self.sphereSurface(radius: 6)
        var smoothed = original
        // Slide one vertex sideways past the far edge of its fan, as a
        // crossing smoothing step at a thin rim would: the triangles on that
        // side turn over.
        let vertex = 0
        var ring: [Int] = []
        for triangle in 0..<original.triangleCount {
            let (a, b, c) = original.triangle(triangle)
            if [a, b, c].contains(vertex) { ring += [a, b, c].filter { $0 != vertex } }
        }
        let centre = ring.map { original.positions[$0] }.reduce(SIMD3<Float>.zero, +) / Float(ring.count)
        let away = original.positions[ring[0]] - centre
        smoothed.positions[vertex] = centre - away * 2.5
        let folded = DentalSmoothSurfaceBuilder.repairFolds(&smoothed, original: original)
        XCTAssertGreaterThan(folded.flipped, 0)
        XCTAssertEqual(folded.remaining, 0)
        XCTAssertGreaterThan(folded.repairedVertices, 0)
        XCTAssertLessThan(folded.repairedVertices, 80, "repair stays local")
        XCTAssertTrue(smoothed.topologyReport().isClosedManifold)
        // Far from the fold nothing moves.
        let start = original.positions[vertex]
        for index in original.positions.indices where simd_length(original.positions[index] - start) > 3 {
            XCTAssertEqual(smoothed.positions[index], original.positions[index])
        }

        // A surface with nothing folded is left alone.
        var clean = original
        XCTAssertEqual(DentalSmoothSurfaceBuilder.repairFolds(&clean, original: original).flipped, 0)
        XCTAssertEqual(clean, original)

        // After a later pass (the rim passes), moves are scaled back toward
        // the mesh before that pass, not toward the unsmoothed surface: the
        // earlier smoothing everywhere else is kept.
        let earlier = IndexedSurfaceMesh(positions: original.positions.map { $0 * 1.02 }, indices: original.indices)
        let earlierCentre = ring.map { earlier.positions[$0] }.reduce(SIMD3<Float>.zero, +) / Float(ring.count)
        let foldedPosition = earlierCentre - (earlier.positions[ring[0]] - earlierCentre) * 2.5
        var later = earlier
        later.positions[vertex] = foldedPosition
        var unanchored = later
        let anchored = DentalSmoothSurfaceBuilder.repairFolds(&later, original: original, fallback: earlier)
        XCTAssertGreaterThan(anchored.flipped, 0)
        XCTAssertEqual(anchored.remaining, 0)
        XCTAssertTrue(later.topologyReport().isClosedManifold)
        for index in original.positions.indices where index != vertex {
            XCTAssertEqual(later.positions[index], earlier.positions[index], "vertex \(index)")
        }
        // The folded vertex lands between its earlier position and the fold.
        let earlierPosition = earlier.positions[vertex]
        let path = foldedPosition - earlierPosition
        let along = simd_dot(later.positions[vertex] - earlierPosition, path) / simd_dot(path, path)
        XCTAssertGreaterThanOrEqual(along, 0)
        XCTAssertLessThan(along, 1)
        XCTAssertLessThan(simd_length(later.positions[vertex] - (earlierPosition + along * path)), 1e-4)
        // Without the fallback the same fold is pulled back toward the sphere.
        _ = DentalSmoothSurfaceBuilder.repairFolds(&unanchored, original: original)
        XCTAssertNotEqual(unanchored.positions[vertex], later.positions[vertex])
        // A fallback of another size is ignored.
        var mismatched = earlier
        mismatched.positions[vertex] = foldedPosition
        var unsized = mismatched
        _ = DentalSmoothSurfaceBuilder.repairFolds(&mismatched, original: original, fallback: IndexedSurfaceMesh())
        _ = DentalSmoothSurfaceBuilder.repairFolds(&unsized, original: original)
        XCTAssertEqual(mismatched, unsized)
    }

    func testRimPassesEvenAStaircasePlateEdgeAndKeepItsShape() throws {
        // A 1.2 mm plate on 0.4 mm cells whose free edge climbs one cell every
        // two columns, the staircase a septum or crest keeps from the label
        // grid, with one spike on it.
        let pitch: Float = 0.4
        let (columns, rows, slices) = (64, 56, 11)
        var values = [UInt8](repeating: 0, count: columns * rows * slices)
        for z in 4...6 {
            for y in 4..<(rows - 4) {
                for x in 4..<(columns - 4) where y <= 18 + x / 2 {
                    values[(z * rows + y) * columns + x] = 255
                }
            }
        }
        let grid = OccupancyGrid(
            columns: columns, rows: rows, slices: slices, values: values,
            transform: .scaled(spacing: SIMD3(repeating: Double(pitch)), origin: .zero)
        )
        let staircaseSurface = try OccupancySurfaceExtractor.extract(grid)
        // Vertices along the staircase, half-way through the plate.
        let staircase = staircaseSurface.positions.indices.filter { index in
            let p = staircaseSurface.positions[index] / pitch
            return abs(p.z - 5) < 0.3 && p.x >= 10 && p.x <= 53 && p.y > 10
        }
        XCTAssertGreaterThan(staircase.count, 40)
        let spike = staircase[staircase.count / 2]
        var extracted = staircaseSurface
        extracted.positions[spike].y += 0.4
        var mesh = extracted
        let rimVertices = try DentalSmoothSurfaceBuilder.smoothRims(
            &mesh, passes: DentalSmoothSurfacePolicy.jawRimSmoothingPasses, isCancelled: { false }
        )
        XCTAssertGreaterThan(rimVertices, 0)
        XCTAssertLessThan(rimVertices, extracted.vertexCount / 2, "the plate's faces are not rims")
        XCTAssertEqual(mesh.indices, extracted.indices, "topology is untouched")

        // The spike is pulled in, the staircase's scatter about its fitted
        // edge line falls, and the line stays put.
        XCTAssertLessThan(simd_distance(mesh.positions[spike], staircaseSurface.positions[spike]), 0.2)
        let steps = staircase.filter { $0 != spike }
        func line(_ positions: [SIMD3<Float>]) -> (offset: Double, slope: Double, scatter: Double) {
            let points = steps.map { SIMD2<Double>(Double(positions[$0].x), Double(positions[$0].y)) }
            let n = Double(points.count)
            let mean = points.reduce(SIMD2<Double>.zero, +) / n
            var sxx = 0.0, sxy = 0.0
            for point in points {
                sxx += (point.x - mean.x) * (point.x - mean.x)
                sxy += (point.x - mean.x) * (point.y - mean.y)
            }
            let slope = sxy / sxx
            let offset = mean.y - slope * mean.x
            var squares = 0.0
            for point in points {
                let residual = (point.y - offset - slope * point.x) / (1 + slope * slope).squareRoot()
                squares += residual * residual
            }
            return (offset, slope, (squares / n).squareRoot())
        }
        let before = line(extracted.positions)
        let after = line(mesh.positions)
        XCTAssertEqual(before.slope, 0.5, accuracy: 0.02)
        XCTAssertGreaterThan(before.scatter, 0.05)
        XCTAssertLessThan(after.scatter, 0.7 * before.scatter, "before \(before.scatter), after \(after.scatter)")
        XCTAssertEqual(after.slope, before.slope, accuracy: 0.01)
        XCTAssertEqual(after.offset + after.slope * 12, before.offset + before.slope * 12, accuracy: 0.1)

        // Volume, shells and genus are kept, and nothing is folded.
        let topologyBefore = extracted.topologyReport()
        let topologyAfter = mesh.topologyReport()
        XCTAssertEqual(topologyAfter.signedVolume, topologyBefore.signedVolume, accuracy: 0.01 * topologyBefore.signedVolume)
        XCTAssertEqual(topologyAfter.shellCount, topologyBefore.shellCount)
        XCTAssertTrue(topologyAfter.isClosedManifold)
        XCTAssertEqual(
            topologyAfter.vertexCount - Self.edgeCount(mesh) + topologyAfter.triangleCount,
            topologyBefore.vertexCount - Self.edgeCount(extracted) + topologyBefore.triangleCount
        )
        var repaired = mesh
        let folds = DentalSmoothSurfaceBuilder.repairFolds(&repaired, original: extracted, fallback: extracted)
        XCTAssertEqual(folds.remaining, 0)

        // A vertex in the middle of a face holds still.
        let centre = try XCTUnwrap(extracted.positions.indices.first { index in
            let p = extracted.positions[index] / pitch
            return abs(p.z - 6.5) < 0.01 && p.x > 24 && p.x < 40 && p.y > 8 && p.y < 14
        })
        XCTAssertEqual(mesh.positions[centre], extracted.positions[centre])

        // No passes, no change; cancellation stops the passes.
        var untouched = extracted
        XCTAssertEqual(try DentalSmoothSurfaceBuilder.smoothRims(&untouched, passes: 0, isCancelled: { false }), 0)
        XCTAssertEqual(untouched, extracted)
        var cancelled = extracted
        XCTAssertThrowsError(try DentalSmoothSurfaceBuilder.smoothRims(&cancelled, passes: 5, isCancelled: { true })) { error in
            XCTAssertTrue(error is CancellationError)
        }
    }

    func testParallelSlabSimplificationKeepsAClosedSurface() throws {
        let sphere = try Self.sphereSurface(radius: 12)
        let target = sphere.triangleCount / 6
        let parameters = SurfaceSimplifier.Parameters(targetTriangleCount: target)
        let slabs = try DentalSmoothSurfaceBuilder.simplify(
            sphere, parameters: parameters, slabCount: 4, minimumParallelTriangles: 0, isCancelled: { false }
        )
        let parallel = slabs.result
        let topology = parallel.mesh.topologyReport()
        // The slab path hands its own check of the result on.
        XCTAssertTrue(slabs.usedSlabs)
        XCTAssertEqual(slabs.topology, topology)
        XCTAssertEqual(slabs.pinchedVertexCount, 0)
        // The input's shell count from dropSmallShells gives the same result
        // without a topology pass over the input.
        let counted = try DentalSmoothSurfaceBuilder.simplify(
            sphere, parameters: parameters, slabCount: 4, minimumParallelTriangles: 0,
            expectedShellCount: DentalSmoothSurfaceBuilder.dropSmallShells(sphere, minimumVolume: 0.5).shellCount,
            isCancelled: { false }
        )
        XCTAssertEqual(counted.result, parallel)
        XCTAssertTrue(counted.usedSlabs)
        XCTAssertTrue(topology.isClosedManifold)
        XCTAssertEqual(topology.shellCount, 1)
        XCTAssertEqual(topology.vertexCount - Self.edgeCount(parallel.mesh) + topology.triangleCount, 2)
        XCTAssertEqual(DentalSmoothSurfaceBuilder.pinchedVertexCount(parallel.mesh), 0)
        XCTAssertLessThanOrEqual(parallel.mesh.triangleCount, target)
        XCTAssertTrue(parallel.reachedTarget)
        let serial = try SurfaceSimplifier.simplify(sphere, parameters: parameters)
        let reference = sphere.topologyReport().signedVolume
        XCTAssertEqual(topology.signedVolume, reference, accuracy: 0.01 * reference)
        XCTAssertEqual(topology.signedVolume, serial.mesh.topologyReport().signedVolume, accuracy: 0.01 * reference)
        for position in parallel.mesh.positions {
            XCTAssertEqual(Double(simd_length(position)), 12, accuracy: 0.5)
        }
        // The reported error adds the two passes' bounds.
        XCTAssertGreaterThan(parallel.maximumAppliedError, 0)
        XCTAssertLessThanOrEqual(parallel.maximumAppliedError, 2 * parameters.relaxedMaximumError + 1e-9)
    }

    func testSlabCountIsFixedAndSlabsGiveTheSameSurfaceConcurrentlyOrInTurn() throws {
        // Eight slabs whatever the device's cores, so a build gives the same
        // surface everywhere; a tight budget runs them one after another.
        XCTAssertEqual(DentalSmoothSurfaceBuilder.simplificationSlabCount, 8)
        let sphere = try Self.sphereSurface(radius: 14)
        var parameters = SurfaceSimplifier.Parameters(targetTriangleCount: sphere.triangleCount / 8)
        parameters.minimumEdgeLength = DentalSmoothSurfacePolicy.weldSafeVertexSpacing
        let concurrent = try DentalSmoothSurfaceBuilder.simplify(
            sphere, parameters: parameters, concurrent: true, minimumParallelTriangles: 0, isCancelled: { false }
        )
        let inTurn = try DentalSmoothSurfaceBuilder.simplify(
            sphere, parameters: parameters, concurrent: false, minimumParallelTriangles: 0, isCancelled: { false }
        )
        XCTAssertTrue(concurrent.usedSlabs)
        XCTAssertEqual(concurrent.result, inTurn.result)
        XCTAssertEqual(concurrent.topology, inTurn.topology)
        XCTAssertTrue(try XCTUnwrap(concurrent.topology).isClosedManifold)
        XCTAssertThrowsError(try DentalSmoothSurfaceBuilder.simplify(
            sphere, parameters: parameters, concurrent: false, minimumParallelTriangles: 0, isCancelled: { true }
        )) { error in XCTAssertTrue(error is CancellationError) }
    }

    func testSlabResultIsKeptOrSimplifiedAgainByTopology() throws {
        let sphere = try Self.sphereSurface(radius: 12)
        let parameters = SurfaceSimplifier.Parameters(targetTriangleCount: sphere.triangleCount / 6)
        func slabs(_ mesh: IndexedSurfaceMesh, shells: Int?) throws -> DentalSmoothSurfaceBuilder.SimplifiedSurface {
            try DentalSmoothSurfaceBuilder.simplify(
                mesh, parameters: parameters, slabCount: 4, minimumParallelTriangles: 0,
                expectedShellCount: shells, isCancelled: { false }
            )
        }

        // A boundary hole is carried through locked, and its rim reads as
        // pinched vertices, so the surface is simplified again in one piece,
        // as before.
        var holed = sphere
        holed.indices.removeLast(3)
        holed = holed.compacted()
        XCTAssertFalse(holed.topologyReport().isClosedManifold)
        let open = try slabs(holed, shells: 1)
        XCTAssertFalse(open.usedSlabs)
        XCTAssertEqual(open.result, try SurfaceSimplifier.simplify(holed, parameters: parameters))
        XCTAssertEqual(open.result.mesh.topologyReport().boundaryEdgeCount, 3)

        // A zero-area triangle makes the input fail the closed check, but the
        // slabs collapse it away: with the shells counted the closed result
        // is kept instead of being simplified again in one piece.
        var degenerate = sphere
        let (a, _, c) = degenerate.triangle(degenerate.triangleCount / 2)
        degenerate.positions[c] = degenerate.positions[a]
        XCTAssertGreaterThan(degenerate.topologyReport().degenerateTriangleCount, 0)
        let kept = try slabs(degenerate, shells: 1)
        XCTAssertTrue(kept.usedSlabs)
        XCTAssertTrue(try XCTUnwrap(kept.topology).isClosedManifold)
        XCTAssertFalse(try slabs(degenerate, shells: nil).usedSlabs, "without the count the input check decides")

        // Two copies of the sphere on the same positions: the seam join
        // merges their seam vertices, so the result loses a shell and the
        // surface is simplified again in one piece.
        let doubled = IndexedSurfaceMesh(
            positions: sphere.positions + sphere.positions,
            indices: sphere.indices + sphere.indices.map { $0 + UInt32(sphere.vertexCount) }
        )
        XCTAssertEqual(doubled.topologyReport().shellCount, 2)
        let merged = try slabs(doubled, shells: 2)
        XCTAssertFalse(merged.usedSlabs)
        XCTAssertNil(merged.topology)
        XCTAssertEqual(merged.result, try SurfaceSimplifier.simplify(doubled, parameters: parameters))
    }

    func testConcurrentSlabsNeedTheEstimatePlusTheirExtraBytes() {
        let triangles = 1_000_000
        let estimate = 500_000_000
        let extra = Int(DentalSmoothSurfaceBuilder.parallelSimplificationBytesPerTriangle) * triangles
        func concurrent(_ estimate: Int?, _ budget: Int?) -> Bool {
            DentalSmoothSurfaceBuilder.simplifiesConcurrently(
                estimate: estimate, triangleCount: triangles, maximumWorkingBytes: budget
            )
        }
        XCTAssertTrue(concurrent(estimate, nil))
        XCTAssertFalse(concurrent(estimate, estimate))
        XCTAssertFalse(concurrent(estimate, estimate + extra / 2))
        XCTAssertTrue(concurrent(estimate, estimate + extra))
        // Without an estimate the surface stages and the extra bytes must fit.
        let surface = Int(DentalSmoothSurfaceBuilder.bytesPerExtractedTriangle) * triangles
        XCTAssertFalse(concurrent(nil, surface))
        XCTAssertTrue(concurrent(nil, surface + extra))
    }

    // MARK: - Fixtures

    /// A marching-tetrahedra sphere around the origin, 0.5 mm samples.
    private static func sphereSurface(radius: Double) throws -> IndexedSurfaceMesh {
        let pitch = 0.5
        let count = Int((2 * radius / pitch).rounded(.up)) + 5
        let centre = Double(count - 1) / 2
        var values = [UInt8](repeating: 0, count: count * count * count)
        for z in 0..<count {
            for y in 0..<count {
                for x in 0..<count {
                    let d = (SIMD3(Double(x), Double(y), Double(z)) - centre) * pitch
                    let distance = (d * d).sum().squareRoot()
                    // Signed distance mapped to occupancy, so the surface is round.
                    let value = 127.5 - (distance - radius) / pitch * 127.5
                    values[(z * count + y) * count + x] = UInt8(max(0, min(255, value.rounded())))
                }
            }
        }
        let grid = OccupancyGrid(
            columns: count, rows: count, slices: count, values: values,
            transform: .scaled(spacing: SIMD3(repeating: pitch), origin: SIMD3(repeating: -centre * pitch))
        )
        return try OccupancySurfaceExtractor.extract(grid)
    }

    private final class CallCounter: @unchecked Sendable {
        private let lock = NSLock()
        private var count = 0
        func increment() -> Int {
            lock.lock()
            defer { lock.unlock() }
            count += 1
            return count
        }
    }

    private struct Tooth {
        var inSocket: SIMD3<Double>
        var inPulp: SIMD3<Double>
    }

    private struct Fixture {
        var volume: DICOMVolume
        var geometry: DentalSegmentationGeometry
        var masks: [DentalSegment: VoxelMask]
        var airThreshold: Double
        var marrowVolume = 0.0
        var marrowPoint = SIMD3<Double>.zero
        var canalPoint = SIMD3<Double>.zero
        var canalAxis: [SIMD3<Double>] = []
        var speckPoints: [SIMD3<Double>] = []
        var toothAxes: [Tooth] = []
        var cavityPoint = SIMD3<Double>.zero
        var gapPoint = SIMD3<Double>.zero

        func build(_ segment: DentalSegment) throws -> DentalSmoothSurfaceBuilder.Result {
            try DentalSmoothSurfaceBuilder.makeSurface(
                segments: [segment], masks: masks, segmentationGeometry: geometry, volume: volume,
                airThreshold: airThreshold, maximumWorkingBytes: nil, policy: .policy(for: segment),
                isCancelled: { false }
            )
        }

        /// Volume millimetres (x along columns, y along rows, z along
        /// slices, from the first voxel centre) to the scene frame.
        func meshPoint(_ point: SIMD3<Double>) -> SIMD3<Double> {
            let spacing = volume.info.spacing
            return SIMD3(
                point.x - Double(volume.columns - 1) / 2 * spacing.column,
                point.z - Double(volume.slices - 1) / 2 * spacing.slice,
                Double(volume.rows - 1) / 2 * spacing.row - point.y
            )
        }
    }

    // Fixtures and default builds are shared across tests; each takes a few
    // seconds in a Debug build.
    private static let sharedJaw = Swift.Result { try jawFixture() }
    private static let sharedMandible = Swift.Result { try sharedJaw.get().build(.mandible) }
    private static let sharedAirSinus = Swift.Result { try sinusFixture(cavityIsAir: true) }
    private static let sharedGuardedSinus = Swift.Result { try sharedAirSinus.get().build(.maxilla) }
    private static let sharedUnguardedSinus = Swift.Result {
        let air = try sharedAirSinus.get()
        return try DentalSmoothSurfaceBuilder.makeSurface(
            segments: [.maxilla], masks: air.masks, segmentationGeometry: air.geometry, volume: air.volume,
            airThreshold: nil, maximumWorkingBytes: nil, policy: .policy(for: .maxilla), isCancelled: { false }
        )
    }

    /// The default policy with light smoothing, for builds that test the
    /// solid rather than the surface finish.
    private static func quick(_ policy: DentalSmoothSurfacePolicy) -> DentalSmoothSurfacePolicy {
        var quick = policy
        quick.smoothing.iterations = 10
        return quick
    }

    private static let pitch = 0.4
    private static let lateralCell = 0.55
    private static let axialCell = 0.42

    /// A horseshoe mandible 0.4 mm voxels, labelled on a coarser label grid:
    /// a 1.2 mm cortex around unlabelled marrow with capped ends, three
    /// sockets holding teeth (0.4 mm ligament gap, enclosed pulp chambers),
    /// a canal through the marrow that leaves through both caps, and two
    /// specks. All CT is soft tissue.
    private static func jawFixture() throws -> Fixture {
        let columns = 120, rows = 100, slices = 64
        let cx = 24.0, cy = 8.0, archA = 15.0, archB = 26.0, z0 = 12.0
        let halfWidth = 4.2, halfHeight = 6.5, cortex = 1.2
        let meanRadius = (archA + archB) / 2
        let toothRadius = 1.6, socketRadius = 2.0, pulpRadius = 0.6
        let canalRadius = 0.9, canalDz = -2.5
        let sockets: [(Double, Double)] = [0.3, 0.5, 0.7].map { fraction in
            let t = Double.pi * fraction
            return (cx + archA * cos(t), cy + archB * sin(t))
        }
        let specks: [SIMD3<Double>] = [SIMD3(6, 6, 22), SIMD3(44, 4, 4)]

        func arch(_ x: Double, _ y: Double, _ z: Double) -> (u: Double, dz: Double) {
            let ex = (x - cx) / archA, ey = (y - cy) / archB
            return (((ex * ex + ey * ey).squareRoot() - 1) * meanRadius, z - z0)
        }
        func label(_ x: Double, _ y: Double, _ z: Double) -> DentalAnatomyLabel {
            let (u, dz) = arch(x, y, z)
            var nearSocket = false
            for (sx, sy) in sockets {
                let d = ((x - sx) * (x - sx) + (y - sy) * (y - sy)).squareRoot()
                if d <= socketRadius, dz >= 0 { nearSocket = true }
                if d <= toothRadius, dz >= 1, dz <= halfHeight + 5 {
                    let inPulp = d <= pulpRadius && dz >= 2.5 && dz <= halfHeight + 3
                    return inPulp ? .background : .aggregateLowerTeeth
                }
            }
            if y >= cy - 3, u * u + (dz - canalDz) * (dz - canalDz) <= canalRadius * canalRadius {
                return x < cx ? .leftInferiorAlveolarCanal : .rightInferiorAlveolarCanal
            }
            if y >= cy, !nearSocket {
                let outer = (u / halfWidth) * (u / halfWidth) + (dz / halfHeight) * (dz / halfHeight) <= 1
                if outer {
                    let iw = halfWidth - cortex, ih = halfHeight - cortex
                    let inner = (u / iw) * (u / iw) + (dz / ih) * (dz / ih) < 1
                    if !inner || y < cy + cortex { return .lowerJawbone }
                }
            }
            for speck in specks where abs(x - speck.x) <= 0.6 && abs(y - speck.y) <= 0.6 && abs(z - speck.z) <= 0.6 {
                return .lowerJawbone
            }
            return .background
        }

        var fixture = try makeFixture(
            columns: columns, rows: rows, slices: slices,
            segments: [.mandible, .lowerTeeth, .inferiorAlveolarNerves],
            label: label, isAir: { _, _, _ in false }
        )
        let iw = halfWidth - cortex, ih = halfHeight - cortex
        fixture.marrowVolume = Double.pi * iw * ih * Double.pi * meanRadius * 0.8
        let t = Double.pi * 0.4
        fixture.marrowPoint = SIMD3(cx + archA * cos(t), cy + archB * sin(t), z0 - 0.5)
        fixture.canalPoint = SIMD3(cx + archA * cos(t), cy + archB * sin(t), z0 + canalDz)
        fixture.canalAxis = [0.08, 0.2, 0.4, 0.5, 0.6, 0.8, 0.92].map { fraction in
            let angle = Double.pi * fraction
            return SIMD3(cx + archA * cos(angle), cy + archB * sin(angle), z0 + canalDz)
        }
        fixture.speckPoints = specks
        fixture.toothAxes = sockets.map { socket in
            Tooth(
                inSocket: SIMD3(socket.0, socket.1, z0 + 1.6),
                inPulp: SIMD3(socket.0, socket.1, z0 + 4)
            )
        }
        return fixture
    }

    /// Both arches, label cells on the source voxels (0.4 mm): a lower jaw
    /// slab with a tooth block on it and, 0.8 mm (two voxels) above, an
    /// upper tooth block under an upper jaw slab. With `contacts`, two
    /// one-voxel lower-tooth pillars cross the gap. All CT is soft tissue.
    private static func twoArchFixture(contacts: Bool) throws -> Fixture {
        func label(_ x: Double, _ y: Double, _ z: Double) -> DentalAnatomyLabel {
            let i = Int((x / pitch).rounded()), j = Int((y / pitch).rounded()), k = Int((z / pitch).rounded())
            let jawSpan = (8...52).contains(i) && (8...32).contains(j)
            let toothSpan = twoArchToothColumns.contains(i) && twoArchToothRows.contains(j)
            switch k {
            case 5...13 where jawSpan: return .lowerJawbone
            case 14...23 where toothSpan: return .aggregateLowerTeeth
            case twoArchGapSlices where contacts && twoArchPillarColumns.contains(i) && j == twoArchPillarRow:
                return .aggregateLowerTeeth
            case 26...36 where toothSpan: return .aggregateUpperTeeth
            case 37...44 where jawSpan: return .upperJawbone
            default: return .background
            }
        }
        return try makeFixture(
            columns: 60, rows: 40, slices: 50, segments: [.maxilla, .mandible, .upperTeeth, .lowerTeeth],
            lateralCell: pitch, axialCell: pitch, label: label, isAir: { _, _, _ in false }
        )
    }

    private static let twoArchToothColumns = 18...42
    private static let twoArchToothRows = 13...27
    private static let twoArchGapSlices = 24...25
    private static let twoArchPillarColumns: Set<Int> = [20, 40]
    private static let twoArchPillarRow = 20

    /// Label cells sit on the source voxels. An "upper jaw" box of 1.2 mm
    /// bone walls around a 12 mm cavity. Its
    /// floor runs on past the box and carries two bone plates either side of
    /// a 0.6 mm slot, which a 0.6 mm closing would bridge. CT is air in the
    /// slot and in the cavity (or tissue there), and tissue elsewhere.
    private static func sinusFixture(cavityIsAir: Bool) throws -> Fixture {
        let columns = 90, rows = 70, slices = 60
        let low = SIMD3(6.0, 6.0, 6.0), high = SIMD3(20.4, 20.4, 20.4), wall = 1.2
        let plateY = (low.y, high.y), plateZ = (low.z, high.z)
        let plateA = (24.0, 25.6), plateB = (26.2, 27.8)
        func inBox(_ p: SIMD3<Double>) -> Bool { all(p .>= low) && all(p .<= high) }
        func inCavity(_ p: SIMD3<Double>) -> Bool { all(p .> low + wall) && all(p .< high - wall) }
        func inFloor(_ x: Double, _ y: Double, _ z: Double) -> Bool {
            x >= low.x && x <= plateB.1 && y >= plateY.0 && y <= plateY.1 && z >= low.z && z <= low.z + wall
        }
        func inPlates(_ x: Double, _ y: Double, _ z: Double) -> Bool {
            guard y >= plateY.0, y <= plateY.1, z >= plateZ.0, z <= plateZ.1 else { return false }
            return (x >= plateA.0 && x <= plateA.1) || (x >= plateB.0 && x <= plateB.1)
        }
        func label(_ x: Double, _ y: Double, _ z: Double) -> DentalAnatomyLabel {
            let p = SIMD3(x, y, z)
            if inBox(p), !inCavity(p) { return .upperJawbone }
            return inPlates(x, y, z) || inFloor(x, y, z) ? .upperJawbone : .background
        }
        func isAir(_ x: Double, _ y: Double, _ z: Double) -> Bool {
            let p = SIMD3(x, y, z)
            if inCavity(p) { return cavityIsAir }
            let inSlot = x > plateA.1 && x < plateB.0
            return inSlot && y >= plateY.0 && y <= plateY.1 && z > low.z + wall && z <= plateZ.1
        }
        var fixture = try makeFixture(
            columns: columns, rows: rows, slices: slices, segments: [.maxilla, .upperTeeth],
            lateralCell: pitch, axialCell: pitch, label: label, isAir: isAir
        )
        fixture.cavityPoint = (low + high) / 2
        fixture.gapPoint = SIMD3((plateA.1 + plateB.0) / 2, (plateY.0 + plateY.1) / 2, (plateZ.0 + plateZ.1) / 2 + 2)
        return fixture
    }

    private static func makeFixture(
        columns: Int,
        rows: Int,
        slices: Int,
        segments: [DentalSegment],
        lateralCell: Double = DentalSmoothSurfaceBuilderTests.lateralCell,
        axialCell: Double = DentalSmoothSurfaceBuilderTests.axialCell,
        label: (Double, Double, Double) -> DentalAnatomyLabel,
        isAir: (Double, Double, Double) -> Bool
    ) throws -> Fixture {
        // Stored 0 is -1000 (air), 1000 is 0 (soft tissue).
        var voxels = [UInt16](repeating: 1_000, count: columns * rows * slices)
        for z in 0..<slices {
            for y in 0..<rows {
                for x in 0..<columns where isAir(Double(x) * pitch, Double(y) * pitch, Double(z) * pitch) {
                    voxels[(z * rows + y) * columns + x] = 0
                }
            }
        }
        let volume = DICOMVolume(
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

        // A label grid centred on the volume, slightly offset so no cell
        // centre lands on a rounding tie.
        let frame = AnatomicalFrame(orientation: .standardAxial)
        let centre = frame.patientOffset(
            x: Double(columns - 1) / 2 * pitch,
            y: Double(rows - 1) / 2 * pitch,
            z: Double(slices - 1) / 2 * pitch
        )
        let lateralCount = Int((Double(max(columns, rows)) * pitch / lateralCell).rounded(.up)) + 2
        let superiorCount = Int((Double(slices) * pitch / axialCell).rounded(.up)) + 2
        let half = Double(lateralCount - 1) / 2, halfS = Double(superiorCount - 1) / 2
        let geometry = DentalSegmentationGeometry(
            superiorCount: superiorCount, anteriorCount: lateralCount, rightCount: lateralCount,
            superiorOrigin: centre.z - halfS * axialCell + 0.031,
            anteriorOrigin: -centre.y - half * lateralCell + 0.017,
            rightOrigin: -centre.x - half * lateralCell + 0.013,
            superiorSpacing: axialCell, anteriorSpacing: lateralCell, rightSpacing: lateralCell,
            volumeXDirection: frame.xDirection, volumeYDirection: frame.yDirection, volumeZDirection: frame.zDirection
        )
        var labels = [UInt8](repeating: 0, count: geometry.voxelCount)
        for s in 0..<geometry.superiorCount {
            for a in 0..<geometry.anteriorCount {
                for r in 0..<geometry.rightCount {
                    let p = geometry.volumePoint(superior: s, anterior: a, right: r)
                    let value = label(p.x, p.y, p.z)
                    if value != .background {
                        labels[geometry.linearIndex(superior: s, anterior: a, right: r)] = value.rawValue
                    }
                }
            }
        }
        let segmentation = try DentalSegmentation(geometry: geometry, labels: labels)
        let mapping = try DentalSourceLabelMapping(segmentationGeometry: geometry, volume: volume)
        let masks = try mapping.makeMasks(for: segments, segmentation: segmentation)
        return Fixture(volume: volume, geometry: geometry, masks: masks, airThreshold: -500)
    }

    // MARK: - Geometry helpers

    /// Ray-parity point-in-solid test along a slightly skewed direction.
    private static func contains(_ mesh: IndexedSurfaceMesh, _ point: SIMD3<Double>) -> Bool {
        let direction = SIMD3<Double>(1, 0.0137, 0.0071)
        var crossings = 0
        for triangle in 0..<mesh.triangleCount {
            let (a, b, c) = mesh.triangle(triangle)
            let p0 = SIMD3<Double>(mesh.positions[a])
            let p1 = SIMD3<Double>(mesh.positions[b])
            let p2 = SIMD3<Double>(mesh.positions[c])
            let e1 = p1 - p0, e2 = p2 - p0
            let h = IndexedSurfaceMesh.cross(direction, e2)
            let det = (e1 * h).sum()
            guard abs(det) > 1e-12 else { continue }
            let s = point - p0
            let u = (s * h).sum() / det
            guard u >= 0, u <= 1 else { continue }
            let q = IndexedSurfaceMesh.cross(s, e1)
            let v = (direction * q).sum() / det
            guard v >= 0, u + v <= 1 else { continue }
            if (e2 * q).sum() / det > 0 { crossings += 1 }
        }
        return crossings % 2 == 1
    }

    private static func edgeCount(_ mesh: IndexedSurfaceMesh) -> Int {
        var edges = Set<UInt64>()
        for triangle in 0..<mesh.triangleCount {
            let (a, b, c) = mesh.triangle(triangle)
            for (from, to) in [(a, b), (b, c), (c, a)] {
                edges.insert(UInt64(min(from, to)) << 32 | UInt64(max(from, to)))
            }
        }
        return edges.count
    }

    /// Welds a soup by exact position.
    private static func indexed(_ mesh: SkullMesh) -> IndexedSurfaceMesh {
        var lookup: [SIMD3<Float>: UInt32] = [:]
        var positions: [SIMD3<Float>] = []
        var indices: [UInt32] = []
        mesh.vertexData.withUnsafeBytes { raw in
            let floats = raw.bindMemory(to: Float.self)
            for corner in 0..<mesh.vertexCount {
                let p = SIMD3(floats[corner * 3], floats[corner * 3 + 1], floats[corner * 3 + 2])
                if let index = lookup[p] {
                    indices.append(index)
                } else {
                    let index = UInt32(positions.count)
                    lookup[p] = index
                    positions.append(p)
                    indices.append(index)
                }
            }
        }
        return IndexedSurfaceMesh(positions: positions, indices: indices)
    }

    /// Centroid of the enclosed volume of a soup (outward winding assumed
    /// for the dominant shell; inner shells subtract).
    private static func volumeCentroid(_ mesh: SkullMesh) -> SIMD3<Double> {
        var volume = 0.0
        var moment = SIMD3<Double>.zero
        mesh.vertexData.withUnsafeBytes { raw in
            let floats = raw.bindMemory(to: Float.self)
            for triangle in 0..<(mesh.vertexCount / 3) {
                func corner(_ k: Int) -> SIMD3<Double> {
                    let base = (triangle * 3 + k) * 3
                    return SIMD3(Double(floats[base]), Double(floats[base + 1]), Double(floats[base + 2]))
                }
                let a = corner(0), b = corner(1), c = corner(2)
                let signed = (a * IndexedSurfaceMesh.cross(b, c)).sum() / 6
                volume += signed
                moment += signed * (a + b + c) / 4
            }
        }
        return moment / volume
    }

    private static func length(_ vector: SIMD3<Double>) -> Double {
        (vector * vector).sum().squareRoot()
    }
}
