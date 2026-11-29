// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation
import simd

/// How a structure's mask is turned into a surface.
enum DentalSurfaceStyle: String, Codable, Sendable {
    /// A printable solid: marrow filled, specks removed, extracted on the
    /// model's label grid, smoothed and simplified.
    case smooth
    /// The source-grid surface that keeps every voxel step
    /// (`DentalSegmentSurfaceBuilder`).
    case exactVoxels
}

/// Every setting of the smooth surface pipeline for one export.
///
/// The defaults were tuned on CBCT scans against their own CT bone edges and
/// checked on finer 0.2 mm scans: a 0.6 mm closing finds the marrow the model leaves
/// unlabelled without bridging sinuses or tooth contacts (on the mandible a
/// 0.8 mm closing also finds marrow behind a wide foramen, see
/// `mandibleMarrowDetection`), and its bridges are then peeled off again
/// wherever that keeps the closed solid's topology, so foramina, pores and
/// concave corners keep their learned shape. Own-arch teeth seal the sockets
/// while cavities are found and are carved out again with a one-voxel guard,
/// the nerve canal is carved out of the mandible as an open tunnel to its
/// foramina, the surface follows the learned logits' sub-voxel boundary where
/// the model's soft margins describe it, rim spikes left by smoothing are
/// evened out, and a jaw's smoothed surface is then moved onto the CT's own
/// bone edge where the image shows it clearly.
struct DentalSmoothSurfacePolicy: Sendable, Equatable {
    enum Structure: String, Codable, Sendable {
        case jaw
        case teeth
        case canal
        case combined
    }

    var structure: Structure

    // MARK: Solid preparation (source grid)

    /// Exact Euclidean ball, in millimetres. 0 skips the closing.
    var closingRadiusMillimeters: Double
    /// A jaw's own-arch teeth seal its sockets while enclosed marrow is
    /// found; their voxels never join the jaw.
    var sealsWithOwnTeeth: Bool
    /// Face-connected dilation steps of the pulp-filled teeth carved from a
    /// sealed jaw, so sockets keep the tooth shape plus one voxel.
    var toothGuardVoxels: Int
    /// The canal joins the mandible as solid bone instead of a tunnel.
    var mergesCanalIntoMandible: Bool
    /// The canal seals the mandible's marrow while cavities are found and is
    /// then carved out as an open tunnel to the mandibular and mental
    /// foramina. Ignored when the canal is merged or exported itself.
    var carvesCanalFromMandible = false
    /// Whether the closing's bridges stay in the solid. Without them the
    /// closing only finds the marrow to fill, so pores and foramina narrower
    /// than its ball stay open and concave corners keep their labelled shape.
    var closingBridges = SegmentSolidPreparation.ClosingBridges.kept
    /// Peeled bridge voxels within this many steps of a remaining seal are
    /// put back, so the seal survives sampling onto the label grid.
    var closingSealMarginVoxels = 1
    /// A larger closing that only finds enclosed marrow (see
    /// `SegmentSolidPreparation.Options.cavityDetectionRadiusMillimeters`);
    /// 0 uses the closing alone.
    var cavityDetectionRadiusMillimeters = 0.0
    /// Surface cells follow the learned logits' sub-voxel class boundary
    /// where the segmentation carries soft margins and nothing changed them.
    var usesSoftMargins = true
    var fillsEnclosedCavities: Bool
    /// Drops 26-connected pieces that hold no voxel of the exported jaw,
    /// such as plugs the closing leaves between crowns.
    var keepsOnlyPiecesWithSegmentVoxels: Bool
    /// Cubic millimetres; pieces below `max(volume, fraction × largest)`
    /// are dropped on the source grid and again on the label grid.
    var minimumComponentVolume: Double
    var minimumComponentFractionOfLargest: Double
    /// Keeps the closing out of air and leaves large air-filled cavities
    /// empty (see `SegmentSolidPreparation.AirGuard`).
    var usesAirGuard: Bool
    var airCavityMinimumVolume: Double
    var airCavityMaximumAirFraction: Double

    // MARK: Surface

    var smoothing: SurfaceSmoother.Parameters
    /// Lambda|mu passes run on rim vertices only after smoothing and fold
    /// repair (`DentalSmoothSurfaceBuilder.smoothRims`): the free edges of
    /// thin plates and the rims of openings, where smoothing and fold repair
    /// leave saw-tooth spikes along socket septa, the crest and foramen rims.
    /// 0 skips them.
    var rimSmoothingPasses = 0
    /// Shells whose absolute volume falls below this after smoothing are
    /// collapsed specks, not anatomy, and are dropped (cubic millimetres).
    var minimumShellVolume: Double
    var simplification: SurfaceSimplifier.Parameters
    /// Moves the smoothed surface onto the CT's own bone edge before
    /// simplification (see `SurfaceEdgeRefiner`); nil leaves it in place.
    /// Jaws only: a tooth's edge is enamel or ligament against bone, and the
    /// canal's lining is too faint to place a wall on.
    ///
    /// Refinement was tuned against the CT's own half-maximum bone edge, and
    /// the steepest-gradient edge agrees with it. The 0.6 mm averaging keeps the
    /// cortical contours the image resolves without its voxel noise
    /// (0.4 mm left a visible grain under raking light; 1.0 mm gave back
    /// accuracy), the 0.35 mm limit reaches nearly all of the gain of
    /// 0.5 mm, and the 40° turn limit leaves fewer self-intersections than
    /// before refinement. The lower jaw sets its thin- and full-wall limits
    /// from the blur measured on the CT itself (2.7 and 4.2 blur sigmas), so
    /// thin cortex on sharper scans lies closer to its CT edge.
    /// The upper jaw keeps the millimetre limits: on 0.2 mm scans the lower
    /// limits add grain to the thin nasal lamellae.
    var edgeRefinement: SurfaceEdgeRefiner.Parameters?
    /// When set, the simplification target grows with the smoothed surface:
    /// max(`simplification.targetTriangleCount`, this × its area in mm²),
    /// but never above `maximumTriangleCount`. An upper jaw whose field of
    /// view reaches the skull base then keeps the triangle density of a
    /// dental-sized one instead of spreading a fixed count until the palate
    /// and the anterior maxilla show facets under raking light.
    var trianglesPerSquareMillimetre: Double?
    var maximumTriangleCount: Int?

    /// Smoothing was tuned per structure (a sweep of
    /// pass band and iterations, scored for distance to the CT bone edge,
    /// grazing-light ripple, roughness, distance to the unsmoothed surface,
    /// volume kept, folds and self-intersections). The soft-margin surface
    /// carries no label-grid terraces, so the lightest filter that removes
    /// the remaining cell-scale noise keeps the most detail:
    /// - Upper jaw: pass band 0.01, 40 iterations, 0.4 mm limit. Fewer
    ///   iterations leave grain on the thin walls; more make the sinus and
    ///   nasal walls cross themselves.
    /// - Lower jaw: 0.01, 40 iterations, 0.4 mm. The 100 the hard label grid
    ///   needed rounded socket septa and the crest and crossed thin rims,
    ///   without moving the surface closer to the CT edge.
    /// - Teeth: 0.01, 40 iterations, 0.4 mm.
    /// - Canal: 0.02, 40 iterations, 0.4 mm; the thin tube keeps its volume.
    /// A limit of 0.25 mm binds on so many vertices that it leaves creases.
    /// Jaws then get five lambda|mu passes on rim vertices only
    /// (`jawRimSmoothingPasses`).
    static func policy(for segment: DentalSegment) -> DentalSmoothSurfacePolicy {
        switch segment.category {
        case .maxilla:
            jaw(targetTriangleCount: 400_000, carvesCanal: false, iterations: 40, edgeRefinement: .standard)
                .scaledWithArea()
        case .mandible:
            mandibleMarrowDetection(
                jaw(targetTriangleCount: 300_000, carvesCanal: true, iterations: 40, edgeRefinement: .blurRelative)
            )
        case .upperTeeth, .lowerTeeth: teeth
        case .inferiorAlveolarNerves: canal
        }
    }

    /// Upper-jaw triangle budget: 10 per mm² of smoothed surface, about the
    /// density 400k triangles give a dental-sized upper jaw (so it keeps
    /// them), capped at 800k (a 40 MB STL) for printing. Upper jaws whose
    /// field of view reaches the skull base got a much lower density from a
    /// fixed 400k and showed facets on the palate and anterior maxilla.
    static let upperJawTrianglesPerSquareMillimetre = 10.0
    static let maximumUpperJawTriangleCount = 800_000

    private func scaledWithArea() -> DentalSmoothSurfacePolicy {
        var policy = self
        policy.trianglesPerSquareMillimetre = Self.upperJawTrianglesPerSquareMillimetre
        policy.maximumTriangleCount = Self.maximumUpperJawTriangleCount
        return policy
    }

    /// One surface for several structures exported as a single STL: their
    /// voxels are merged and closed so a jaw and its teeth fuse. A selection
    /// with structures of both arches is prepared arch by arch (see
    /// `DentalSmoothSurfaceBuilder.preparationArches`). Without a jaw, the
    /// teeth and canal keep their own preparation: no closing, and only the
    /// specks their single exports drop are removed, so no whole tooth or
    /// canal piece is lost; with the canal they are smoothed as the canal is,
    /// so the thin tube keeps its volume.
    static func combined(for segments: [DentalSegment]) -> DentalSmoothSurfacePolicy {
        // With a jaw selected, structures of the other arch that come without
        // their own jaw (say the lower teeth or the canal with the upper jaw)
        // get these jaw settings too: the 0.6 mm closing, the 50 mm³ minimum
        // piece and the jaw smoothing, not those of their own exports. This
        // is deliberate: it copies the app.
        var policy = jaw(
            targetTriangleCount: 600_000, carvesCanal: true, iterations: 40,
            edgeRefinement: segments.contains(.maxilla) ? .standard : .blurRelative
        )
        policy.structure = .combined
        policy.keepsOnlyPiecesWithSegmentVoxels = false
        if segments.contains(.mandible) {
            policy = mandibleMarrowDetection(policy)
        }
        if !segments.contains(.maxilla), !segments.contains(.mandible) {
            policy.closingRadiusMillimeters = 0
            policy.sealsWithOwnTeeth = false
            policy.toothGuardVoxels = 0
            policy.minimumComponentVolume = segments.contains(.inferiorAlveolarNerves)
                ? canal.minimumComponentVolume : teeth.minimumComponentVolume
            policy.minimumComponentFractionOfLargest = 0
            policy.edgeRefinement = nil
            policy.rimSmoothingPasses = 0
            if segments.contains(.inferiorAlveolarNerves) {
                policy.smoothing = canal.smoothing
            }
        }
        return segments.contains(.maxilla) ? policy.scaledWithArea() : policy
    }

    /// The mandible's marrow is also found with a 0.8 mm detection closing.
    /// Where the model labels only the cortex, the marrow can open to the
    /// outside through a mandibular foramen wider than the 1.2 mm gap the
    /// 0.6 mm closing bridges, and streak voxels below the air threshold can
    /// break a 0.8 mm seal, so the export would be a hollow shell. With
    /// detection the marrow fills while the outer surface, the canal tunnel
    /// and both mental foramina stay as they were. Only cavities of at least
    /// 100 mm³ that the 0.6 mm closing left empty join, so where it already
    /// filled the marrow the solid is unchanged, and a pocket between two
    /// incisors the larger ball closed stays open. Joining before the 0.6 mm
    /// closing instead let its bridge peel hollow out marrow beside the
    /// canal. Raising the real closing to 0.8 or 1.0 mm sealed more thin-bone
    /// openings, and at extraction those seals opened into pinholes.
    private static func mandibleMarrowDetection(_ policy: DentalSmoothSurfacePolicy) -> DentalSmoothSurfacePolicy {
        var policy = policy
        policy.cavityDetectionRadiusMillimeters = mandibleCavityDetectionRadiusMillimeters
        return policy
    }

    /// The detection closing for the mandible and combined exports that
    /// contain it, in millimetres.
    static let mandibleCavityDetectionRadiusMillimeters = 0.8

    private static func jaw(
        targetTriangleCount: Int, carvesCanal: Bool, iterations: Int, edgeRefinement: SurfaceEdgeRefiner.Parameters
    ) -> DentalSmoothSurfacePolicy {
        DentalSmoothSurfacePolicy(
            structure: .jaw,
            closingRadiusMillimeters: 0.6,
            sealsWithOwnTeeth: true,
            toothGuardVoxels: 1,
            mergesCanalIntoMandible: false,
            carvesCanalFromMandible: carvesCanal,
            closingBridges: .removedKeepingTopology,
            fillsEnclosedCavities: true,
            keepsOnlyPiecesWithSegmentVoxels: true,
            minimumComponentVolume: 50,
            minimumComponentFractionOfLargest: 0.001,
            usesAirGuard: true,
            airCavityMinimumVolume: 100,
            airCavityMaximumAirFraction: 0.10,
            smoothing: SurfaceSmoother.Parameters(passBand: 0.01, iterations: iterations, maximumDisplacement: 0.4),
            rimSmoothingPasses: jawRimSmoothingPasses,
            minimumShellVolume: 0.5,
            simplification: SurfaceSimplifier.Parameters(
                targetTriangleCount: targetTriangleCount,
                maximumError: 0.05,
                relaxedMaximumError: 0.12,
                minimumNormalDot: 0.2,
                minimumTriangleQuality: 0.02,
                minimumEdgeLength: weldSafeVertexSpacing
            ),
            edgeRefinement: edgeRefinement
        )
    }

    /// The simplifier keeps the vertices of an exported surface at least
    /// 10 µm apart wherever that keeps triangle quality, so a slicer that
    /// welds vertices within 5 µm (by rounding to a 5 µm grid, which merges
    /// points up to 8.7 µm apart) still reads a closed manifold. This is best
    /// effort: a pair that cannot be merged or moved apart without turning a
    /// triangle too far stays closer, counted in
    /// `SurfaceSimplifier.Result.closeVertexPairsRemaining`, which
    /// `isPrintReady` does not check. Simplified jaws kept edges down to
    /// 0.4 µm and pairs of triangles folded onto each other; a 1 µm weld
    /// already opened one of them.
    static let weldSafeVertexSpacing = 0.010

    /// Rim passes for jaws and the combined exports that contain one. Five
    /// passes take the spikes off socket septa, the crest and mental-foramen
    /// rims while openings, septa, sockets and canals keep their shape and the
    /// CT edge next to teeth and implants does not move; ten cost CT accuracy
    /// next to teeth.
    static let jawRimSmoothingPasses = 5

    private static let teeth = DentalSmoothSurfacePolicy(
        structure: .teeth,
        closingRadiusMillimeters: 0,
        sealsWithOwnTeeth: false,
        toothGuardVoxels: 0,
        mergesCanalIntoMandible: false,
        fillsEnclosedCavities: true,
        keepsOnlyPiecesWithSegmentVoxels: false,
        minimumComponentVolume: 10,
        minimumComponentFractionOfLargest: 0,
        usesAirGuard: true,
        airCavityMinimumVolume: 100,
        airCavityMaximumAirFraction: 0.10,
        smoothing: SurfaceSmoother.Parameters(passBand: 0.01, iterations: 40, maximumDisplacement: 0.4),
        minimumShellVolume: 0.5,
        simplification: SurfaceSimplifier.Parameters(
            targetTriangleCount: 200_000,
            maximumError: 0.05,
            relaxedMaximumError: 0.12,
            minimumNormalDot: 0.2,
            minimumTriangleQuality: 0.02,
            minimumEdgeLength: weldSafeVertexSpacing
        )
    )

    private static let canal = DentalSmoothSurfacePolicy(
        structure: .canal,
        closingRadiusMillimeters: 0,
        sealsWithOwnTeeth: false,
        toothGuardVoxels: 0,
        mergesCanalIntoMandible: false,
        fillsEnclosedCavities: true,
        keepsOnlyPiecesWithSegmentVoxels: false,
        minimumComponentVolume: 5,
        minimumComponentFractionOfLargest: 0,
        usesAirGuard: true,
        airCavityMinimumVolume: 100,
        airCavityMaximumAirFraction: 0.10,
        smoothing: SurfaceSmoother.Parameters(passBand: 0.02, iterations: 40, maximumDisplacement: 0.4),
        minimumShellVolume: 0.5,
        simplification: SurfaceSimplifier.Parameters(
            targetTriangleCount: 60_000,
            maximumError: 0.05,
            relaxedMaximumError: 0.10,
            minimumNormalDot: 0.2,
            minimumTriangleQuality: 0.02,
            minimumEdgeLength: weldSafeVertexSpacing
        )
    )
}

/// What the smooth pipeline did to one export. It carries geometry
/// figures only, never patient or study metadata, so it can sit in the
/// export manifest.
struct DentalSmoothSurfaceReport: Codable, Sendable, Hashable {
    var pipelineVersion: String
    var style: DentalSurfaceStyle
    var segmentIDs: [String]
    var structure: DentalSmoothSurfacePolicy.Structure
    /// True when the surface was extracted on the model's label grid; false
    /// for the source-grid fallback.
    var sampledOnLabelGrid: Bool

    var triangleCount: Int
    var vertexCount: Int
    var shellCount: Int
    /// No open, non-manifold, inconsistently wound or degenerate edges.
    var closedManifold: Bool
    /// Vertices where surface sheets touch at a single point.
    var pinchedVertexCount: Int
    var volumeCubicMillimetres: Double
    var surfaceAreaSquareMillimetres: Double
    /// Voxels of the exported masks before preparation.
    var sourceMaskVolumeCubicMillimetres: Double

    var closingRadiusMillimetres: Double
    /// The detection-only closing that found enclosed marrow; nil when the
    /// closing alone found it.
    var cavityDetectionRadiusMillimetres: Double?
    var closingAddedVolumeCubicMillimetres: Double
    var filledCavityCount: Int
    var filledCavityVolumeCubicMillimetres: Double
    var unfilledAirCavityCount: Int
    var unfilledAirCavityVolumeCubicMillimetres: Double
    var airExcludedFromClosingVolumeCubicMillimetres: Double
    var removedFragmentCount: Int
    var removedFragmentVolumeCubicMillimetres: Double
    /// The nerve canal was carved out of the mandible as an open tunnel.
    var carvedCanal: Bool
    /// What happened to the closing's bridges.
    var closingBridges: SegmentSolidPreparation.ClosingBridges
    /// Surface cells placed from the learned logits' soft margins.
    var softMarginCellCount: Int
    /// The CT-edge refinement's settings and what it moved; nil when it did
    /// not run (not a jaw, no segmentation to compare the masks with, or too
    /// few clear edges).
    var edgeRefinement: SurfaceEdgeRefiner.Report?

    /// Triangles smoothing turned over (a fold at a thin rim or septum);
    /// their vertices were moved back toward the unsmoothed surface.
    var smoothingFoldCount: Int
    var smoothingFoldsRemaining: Int
    /// Rim passes run after smoothing and the vertices they moved; nil when
    /// none ran.
    var rimSmoothingPasses: Int?
    var rimVertexCount: Int?
    var smoothingPassBand: Double
    var smoothingIterations: Int
    var smoothingMaximumDisplacementMillimetres: Double?
    var targetTriangleCount: Int
    var reachedTriangleTarget: Bool
    var usedRelaxedSimplification: Bool
    var maximumSimplificationErrorMillimetres: Double

    /// Ready to print: closed, manifold, no pinched vertices, positive volume.
    var isPrintReady: Bool {
        closedManifold && pinchedVertexCount == 0 && volumeCubicMillimetres > 0
    }
}

/// Builds the "Smooth" surface for a dental segment or a merged set of
/// segments: solid preparation on the source grid, label-grid occupancy
/// (placed by the model's soft margins where they apply), marching
/// tetrahedra, windowed-sinc smoothing, CT-edge refinement for jaws,
/// quadric simplification and a final printability check. The result sits in the same mesh frame as the
/// exact-voxel surface of the same mask, so the two overlay exactly.
enum DentalSmoothSurfaceBuilder {
    static let pipelineVersion = "dental-smooth-surface-5"

    /// Masks the build reads besides the exported segment: a jaw needs its
    /// own-arch teeth to seal the sockets, and the mandible its canal.
    static func requiredHelperSegments(for segment: DentalSegment) -> [DentalSegment] {
        switch segment.category {
        case .maxilla: [.upperTeeth]
        case .mandible: [.lowerTeeth, .inferiorAlveolarNerves]
        case .upperTeeth, .lowerTeeth, .inferiorAlveolarNerves: []
        }
    }

    /// The model's segments in their fixed order.
    static func orderedSegments(_ segments: [DentalSegment]) -> [DentalSegment] {
        DentalSegment.primarySegments.filter(segments.contains)
    }

    /// Helpers for a merged export: teeth of a selected jaw that are not
    /// selected themselves still seal its sockets, and the canal of a
    /// selected mandible, when not selected itself, seals the marrow and is
    /// then carved out as a tunnel. Only a selected canal stays solid.
    static func requiredHelperSegments(forCombined segments: [DentalSegment]) -> [DentalSegment] {
        let selected = Set(segments)
        var helpers: [DentalSegment] = []
        for segment in DentalSegment.primarySegments where selected.contains(segment) {
            for helper in requiredHelperSegments(for: segment)
            where !selected.contains(helper) && !helpers.contains(helper) {
                helpers.append(helper)
            }
        }
        return helpers
    }

    /// Smooth surface of one segment.
    ///
    /// `masks` holds the masks of the segment and of the helpers
    /// `requiredHelperSegments(for:)` names; a missing or empty helper is
    /// skipped. This package always passes the model's own masks, so the
    /// handling of edited voxels (where a mask differs from the model's
    /// labels, as edits in the app make it), including the 0.3 mm protection
    /// in `edgeProtection`, never applies here; it is kept identical to the
    /// app.
    ///
    /// `segmentationGeometry` is the label grid the masks came from; without
    /// it the surface is extracted on the source grid. `airThreshold` is
    /// `VolumeHistogram.airThreshold` in modality units; nil turns the air
    /// guard off.
    static func makeMesh(
        for segment: DentalSegment,
        masks: [DentalSegment: VoxelMask],
        segmentationGeometry: DentalSegmentationGeometry?,
        segmentation: DentalSegmentation? = nil,
        volume: DICOMVolume,
        airThreshold: Double?,
        maximumWorkingBytes: Int? = nil,
        policy: DentalSmoothSurfacePolicy? = nil,
        isCancelled: @Sendable () -> Bool = { false }
    ) throws -> (mesh: SkullMesh, report: DentalSmoothSurfaceReport) {
        let result = try makeSurface(
            segments: [segment],
            masks: masks,
            segmentationGeometry: segmentationGeometry,
            segmentation: segmentation,
            volume: volume,
            airThreshold: airThreshold,
            maximumWorkingBytes: maximumWorkingBytes,
            policy: policy ?? .policy(for: segment),
            isCancelled: isCancelled
        )
        let mesh = result.surface.soupMesh(threshold: 0.5, voxelStep: 1, detail: .maximum,
                                           isCancelled: isCancelled)
        if isCancelled() { throw CancellationError() }
        return (mesh, result.report)
    }

    /// One smooth surface for several segments, written as a single STL. A
    /// jaw and its teeth fuse; with both arches each is prepared on its own,
    /// so they stay separate solids unless they touch.
    static func makeCombinedMesh(
        segments: [DentalSegment],
        masks: [DentalSegment: VoxelMask],
        segmentationGeometry: DentalSegmentationGeometry?,
        segmentation: DentalSegmentation? = nil,
        volume: DICOMVolume,
        airThreshold: Double?,
        maximumWorkingBytes: Int? = nil,
        policy: DentalSmoothSurfacePolicy? = nil,
        isCancelled: @Sendable () -> Bool = { false }
    ) throws -> (mesh: SkullMesh, report: DentalSmoothSurfaceReport) {
        let ordered = orderedSegments(segments)
        guard !ordered.isEmpty else { throw DentalSegmentationSourceError.invalidSegment }
        if ordered.count == 1, policy == nil {
            return try makeMesh(
                for: ordered[0],
                masks: masks,
                segmentationGeometry: segmentationGeometry,
                segmentation: segmentation,
                volume: volume,
                airThreshold: airThreshold,
                maximumWorkingBytes: maximumWorkingBytes,
                isCancelled: isCancelled
            )
        }
        let result = try makeSurface(
            segments: ordered,
            masks: masks,
            segmentationGeometry: segmentationGeometry,
            segmentation: segmentation,
            volume: volume,
            airThreshold: airThreshold,
            maximumWorkingBytes: maximumWorkingBytes,
            policy: policy ?? .combined(for: ordered),
            isCancelled: isCancelled
        )
        let mesh = result.surface.soupMesh(threshold: 0.5, voxelStep: 1, detail: .maximum,
                                           isCancelled: isCancelled)
        if isCancelled() { throw CancellationError() }
        return (mesh, result.report)
    }

    /// Upper bound on the bytes a smooth build of these segments holds at
    /// once, for the shared surface budget, with the simplification slabs run
    /// one after another; nil if a required mask is missing or the size
    /// overflows. Running them concurrently adds
    /// `parallelSimplificationBytesPerTriangle` per smoothed triangle, and
    /// `makeSurface` does so only when the budget covers that too.
    ///
    /// Preparation holds two bytes per voxel of the padded crop, three with
    /// the detection closing or with the arches prepared separately; the
    /// label-grid occupancy about ten per cell. The surface stages scale with
    /// the extracted triangle count, estimated from the masks' boundary area
    /// in label cells. A jaw sealed by its teeth also holds four full-volume
    /// bit masks. The process footprint does not shrink between stages
    /// (freed memory is reused but kept), so where preparation is the
    /// largest stage the later stages add to it: about two bytes per label
    /// cell and 35 per estimated triangle on top. The constants were
    /// calibrated on measured process footprints of single, combined and
    /// concurrent builds at 0.3 and 0.2 mm voxel sizes, so that the estimate
    /// stays above what a build actually uses.
    static func estimatedPeakBytes(
        for segments: [DentalSegment],
        masks: [DentalSegment: VoxelMask],
        segmentationGeometry: DentalSegmentationGeometry?,
        volume: DICOMVolume
    ) -> Int? {
        try? estimatedPeakBytes(
            for: segments, masks: masks, segmentationGeometry: segmentationGeometry, volume: volume,
            isCancelled: { false }
        )
    }

    /// `estimatedPeakBytes`, checking `isCancelled` once per slice while it
    /// counts boundary voxels.
    static func estimatedPeakBytes(
        for segments: [DentalSegment],
        masks: [DentalSegment: VoxelMask],
        segmentationGeometry: DentalSegmentationGeometry?,
        volume: DICOMVolume,
        isCancelled: @Sendable () -> Bool
    ) throws -> Int? {
        try peakEstimate(
            for: segments, masks: masks, segmentationGeometry: segmentationGeometry, volume: volume,
            isCancelled: isCancelled
        )?.bytes
    }

    /// The sizes `estimatedPeakBytes` is computed from.
    struct PeakEstimate: Sendable, Equatable {
        /// Voxels of the padded preparation crop around every mask involved.
        var cropVoxels: Double
        /// Label cells covering that crop (voxels without a label grid).
        var labelCells: Double
        /// Triangles marching tetrahedra is expected to extract.
        var extractedTriangles: Double
        /// Full-volume masks the build makes for sealing and carving.
        var maskBytes: Double
        /// The detection closing runs, holding a second byte per voxel.
        var detectsCavities: Bool
        /// The arches are prepared one after another and joined.
        var preparesArchesSeparately: Bool

        /// Bytes held at the peak with the simplification slabs run one
        /// after another.
        var bytes: Int? {
            let preparation = (detectsCavities || preparesArchesSeparately ? 3 : 2) * cropVoxels
            let occupancy = 10 * labelCells + cropVoxels
            let surface = extractedTriangles * DentalSmoothSurfaceBuilder.bytesPerExtractedTriangle
            let accumulated = preparation + 2 * labelCells + 35 * extractedTriangles
            let peak = 16 * 1_048_576 + maskBytes + max(preparation, occupancy, surface, accumulated)
            guard peak.isFinite, peak < Double(Int.max / 2) else { return nil }
            return Int(peak.rounded(.up))
        }
    }

    /// The estimate's sizes for a smooth build of these segments; nil if a
    /// required mask is missing or the spacing is invalid.
    static func peakEstimate(
        for segments: [DentalSegment],
        masks: [DentalSegment: VoxelMask],
        segmentationGeometry: DentalSegmentationGeometry?,
        volume: DICOMVolume,
        isCancelled: @Sendable () -> Bool = { false }
    ) throws -> PeakEstimate? {
        let ordered = orderedSegments(segments)
        guard !ordered.isEmpty, ordered.allSatisfy({ masks[$0] != nil }) else { return nil }
        let policy = ordered.count == 1 ? DentalSmoothSurfacePolicy.policy(for: ordered[0]) : .combined(for: ordered)
        let helpers = ordered.count == 1 ? requiredHelperSegments(for: ordered[0]) : requiredHelperSegments(forCombined: ordered)
        let involved = (ordered + helpers).compactMap { masks[$0] }
        var bounds: VoxelBounds?
        var boundaryVoxels = 0
        for mask in involved {
            guard let maskBounds = mask.bounds() else { continue }
            if var merged = bounds {
                merged.expand(x: maskBounds.minimumX, y: maskBounds.minimumY, z: maskBounds.minimumZ)
                merged.expand(x: maskBounds.maximumX, y: maskBounds.maximumY, z: maskBounds.maximumZ)
                bounds = merged
            } else {
                bounds = maskBounds
            }
        }
        for segment in ordered {
            boundaryVoxels += try Self.boundaryVoxelCount(masks[segment]!, isCancelled: isCancelled)
        }
        guard let bounds else {
            return PeakEstimate(
                cropVoxels: 0, labelCells: 0, extractedTriangles: 0, maskBytes: 0,
                detectsCavities: false, preparesArchesSeparately: false
            )
        }
        let spacing = volume.info.spacing
        let voxelVolume = spacing.column * spacing.row * spacing.slice
        let minimumPitch = min(spacing.column, spacing.row, spacing.slice)
        guard minimumPitch.isFinite, minimumPitch > 0 else { return nil }
        let detects = policy.cavityDetectionRadiusMillimeters > policy.closingRadiusMillimeters
            && policy.closingRadiusMillimeters > 0 && policy.fillsEnclosedCavities
        // Keep an extreme finite radius/pitch ratio in Double. The estimate's
        // byte conversion already rejects non-finite or unrepresentable sizes;
        // narrowing the reach first would trap before that budget check.
        let reach = (max(policy.closingRadiusMillimeters, detects ? policy.cavityDetectionRadiusMillimeters : 0)
            / minimumPitch).rounded(.up)
        let pad = 2 * (2 * reach + 2)
        let cropVoxels = (Double(bounds.maximumX - bounds.minimumX + 1) + pad)
            * (Double(bounds.maximumY - bounds.minimumY + 1) + pad)
            * (Double(bounds.maximumZ - bounds.minimumZ + 1) + pad)
        var cells = cropVoxels
        // Boundary voxel faces measured in label-cell faces.
        var cellsPerBoundaryVoxel = 1.0
        if let geometry = segmentationGeometry {
            let cellVolume = geometry.rightSpacing * geometry.anteriorSpacing * geometry.superiorSpacing
            if cellVolume.isFinite, cellVolume > 0 {
                cells = cropVoxels * voxelVolume / cellVolume
                cellsPerBoundaryVoxel = pow(voxelVolume / cellVolume, 2.0 / 3.0)
            }
        }
        let sealsSockets = policy.sealsWithOwnTeeth
            && ordered.contains { $0 == .maxilla || $0 == .mandible }
            && helpers.contains { $0 == .upperTeeth || $0 == .lowerTeeth }
        return PeakEstimate(
            cropVoxels: cropVoxels,
            labelCells: cells,
            extractedTriangles: Double(boundaryVoxels) * cellsPerBoundaryVoxel * extractedTrianglesPerBoundaryCell,
            maskBytes: sealsSockets ? Double((volume.voxelCount + 7) / 8) * 4 : 0,
            detectsCavities: detects,
            preparesArchesSeparately: preparationArches(for: ordered).count > 1
        )
    }

    // MARK: - Pipeline

    /// Triangles marching tetrahedra makes per label-cell face of mask
    /// boundary (measured 7.1 to 11.3 with 0.3 mm voxels and 0.43 × 0.43 ×
    /// 0.31 mm cells; the marrow fill removes inner walls, so jaws sit low).
    static let extractedTrianglesPerBoundaryCell = 10.0
    /// Footprint growth per extracted triangle through smoothing and
    /// simplification, which reads the smoothed surface (measured).
    static let bytesPerExtractedTriangle = 180.0

    struct Diagnostics: Sendable {
        var extractedTriangleCount = 0
        var solid: SolidVoxelGrid?
    }

    struct Result: Sendable {
        var surface: IndexedSurfaceMesh
        var report: DentalSmoothSurfaceReport
        var diagnostics: Diagnostics
    }

    /// The whole pipeline on shared vertices. `keepsIntermediates` retains
    /// the prepared solid for measurement. `segmentation` is the prediction
    /// the masks came from; with soft margins and a matching geometry the
    /// surface follows the learned sub-voxel boundary wherever no
    /// preparation step changed it.
    static func makeSurface(
        segments: [DentalSegment],
        masks: [DentalSegment: VoxelMask],
        segmentationGeometry: DentalSegmentationGeometry?,
        segmentation: DentalSegmentation? = nil,
        volume: DICOMVolume,
        airThreshold: Double?,
        maximumWorkingBytes: Int?,
        policy: DentalSmoothSurfacePolicy,
        keepsIntermediates: Bool = false,
        isCancelled: @Sendable () -> Bool
    ) throws -> Result {
        let ordered = orderedSegments(segments)
        guard !ordered.isEmpty else { throw DentalSegmentationSourceError.invalidSegment }
        let labelGeometry = segmentationGeometry ?? segmentation?.geometry
        guard policy.closingRadiusMillimeters.isFinite, policy.closingRadiusMillimeters >= 0,
              policy.cavityDetectionRadiusMillimeters.isFinite, policy.cavityDetectionRadiusMillimeters >= 0,
              policy.minimumShellVolume.isFinite, policy.minimumShellVolume >= 0,
              (0...2).contains(policy.toothGuardVoxels)
        else { throw SkullMeshBuildError.invalidVolume }
        var estimate: Int?
        if let maximumWorkingBytes {
            guard maximumWorkingBytes > 0 else { throw SkullMeshBuildError.tooComplex(maximumTriangles: 0) }
            estimate = try estimatedPeakBytes(
                for: ordered, masks: masks, segmentationGeometry: labelGeometry, volume: volume,
                isCancelled: isCancelled
            )
            if let estimate, estimate > maximumWorkingBytes {
                throw SkullMeshBuildError.tooComplex(
                    maximumTriangles: Int(Double(maximumWorkingBytes) / bytesPerExtractedTriangle)
                )
            }
        }

        var diagnostics = Diagnostics()

        let spacing = volume.info.spacing
        let voxelVolume = spacing.column * spacing.row * spacing.slice
        // With both arches, an arch whose masks are empty or whose pieces all
        // fall below the size limit is left out, as preparing both together
        // dropped its pieces; the export fails only when nothing is left.
        let arches = archPreparations(for: ordered, policy: policy)
        var archPlans: [(arch: (segments: [DentalSegment], policy: DentalSmoothSurfacePolicy), plan: SolidPlan)] = []
        for arch in arches {
            do {
                archPlans.append((arch, try SolidPlan.make(
                    segments: arch.segments, masks: masks, policy: arch.policy, spacing: spacing, isCancelled: isCancelled
                )))
            } catch SkullMeshBuildError.emptySurface where arches.count > 1 {
                continue
            }
        }
        guard !archPlans.isEmpty else { throw SkullMeshBuildError.emptySurface }
        // The sealing and carve masks (the carved teeth are full-volume bit
        // masks) serve preparation only: the export's plan leaves them out,
        // and each arch lets its own go once it is prepared.
        //
        // The plans are merged before preparation, deliberately as in the
        // app, so an arch that preparation below drops entirely still adds
        // its labels to the soft-margin evidence (`insideLabels`) and its
        // canal carve to the report (`carvedCanal`).
        var plan = SolidPlan.merging(archPlans.map(\.plan))
        plan.sealing = []
        plan.carve = []

        let airGuard: SegmentSolidPreparation.AirGuard? = policy.usesAirGuard
            ? airThreshold.flatMap { threshold in
                threshold.isFinite
                    ? SegmentSolidPreparation.AirGuard(
                        volume: volume,
                        airThreshold: threshold,
                        minimumCavityVolume: policy.airCavityMinimumVolume,
                        maximumCavityAirFraction: policy.airCavityMaximumAirFraction
                    )
                    : nil
            }
            : nil
        var archSolids: [SolidVoxelGrid] = []
        var preparation = SegmentSolidPreparation.Report()
        for index in archPlans.indices {
            let arch = archPlans[index].arch
            var options = SegmentSolidPreparation.Options()
            options.unionMasks = archPlans[index].plan.unions
            options.sealingMasks = archPlans[index].plan.sealing
            options.carveMasks = archPlans[index].plan.carve
            archPlans[index].plan.sealing = []
            archPlans[index].plan.carve = []
            options.closingRadiusMillimeters = arch.policy.closingRadiusMillimeters
            options.cavityDetectionRadiusMillimeters = arch.policy.cavityDetectionRadiusMillimeters
            options.closingBridges = arch.policy.closingBridges
            options.sealMarginVoxels = arch.policy.closingSealMarginVoxels
            options.fillEnclosedCavities = arch.policy.fillsEnclosedCavities
            options.minimumComponentVolume = arch.policy.minimumComponentVolume
            options.minimumComponentFractionOfLargest = arch.policy.minimumComponentFractionOfLargest
            let prepared: (grid: SolidVoxelGrid, report: SegmentSolidPreparation.Report)
            do {
                prepared = try SegmentSolidPreparation.prepare(
                    mask: archPlans[index].plan.primary,
                    spacing: spacing,
                    options: options,
                    airGuard: airGuard,
                    isCancelled: isCancelled
                )
            } catch SkullMeshBuildError.emptySurface where archPlans.count > 1 {
                // The dropped arch stays in the merged plan (see above).
                continue
            }
            archSolids.append(prepared.grid)
            preparation.add(prepared.report)
        }
        guard !archSolids.isEmpty else { throw SkullMeshBuildError.emptySurface }
        let joinsArches = archSolids.count > 1
        var solid = joinsArches ? try SolidVoxelGrid.union(archSolids, isCancelled: isCancelled) : archSolids[0]
        archSolids = []

        var pruned = (pieces: 0, voxels: 0)
        if !plan.anchors.isEmpty {
            pruned = try keepPiecesTouching(plan.anchors, in: &solid, isCancelled: isCancelled)
            guard solid.values.contains(1) else { throw SkullMeshBuildError.emptySurface }
        }
        if keepsIntermediates { diagnostics.solid = solid }

        // Each stage's input is released as soon as the next stage has its
        // output, so the peak is one surface plus the working set of the
        // stage that reads it.
        var grid: OccupancyGrid?
        var occupancyRemoved = (pieces: 0, cells: 0)
        var labelFilledVolume = 0.0
        var labelFilledPieces = 0
        var softCells = 0
        if let geometry = labelGeometry {
            var occupancyOptions = SegmentSolidPreparation.OccupancyOptions()
            occupancyOptions.fillsEnclosedBackground = true
            if preparation.unfilledAirCavityCount > 0 {
                occupancyOptions.maximumFilledBackgroundVolume = policy.airCavityMinimumVolume / 2
            }
            occupancyOptions.minimumComponentVolume = policy.minimumComponentVolume
            // Arches prepared one by one already dropped pieces relative to
            // their own largest; relative to the joined solid the limit would
            // drop pieces each arch's own export keeps.
            occupancyOptions.minimumComponentFractionOfLargest = joinsArches ? 0 : policy.minimumComponentFractionOfLargest
            let evidence = policy.usesSoftMargins
                ? segmentation.flatMap { segmentation in
                    segmentation.geometry == geometry && segmentation.softMargins != nil
                        ? SegmentSolidPreparation.SoftLabelEvidence(
                            segmentation: segmentation, insideLabels: plan.insideLabels
                        )
                        : nil
                }
                : nil
            let details = try SegmentSolidPreparation.labelGridOccupancyDetails(
                of: solid,
                segmentationGeometry: geometry,
                volume: volume,
                options: occupancyOptions,
                softEvidence: evidence,
                isCancelled: isCancelled
            )
            softCells = details.softCellCount
            let cellVolume = geometry.rightSpacing * geometry.anteriorSpacing * geometry.superiorSpacing
            occupancyRemoved = (details.removedComponentCount, details.removedComponentCellCount)
            labelFilledVolume = Double(details.filledBackgroundCellCount) * cellVolume
            labelFilledPieces = details.filledBackgroundCount
            grid = details.grid
        } else {
            grid = solid.sourceGridOccupancy()
        }
        if !keepsIntermediates { solid = SolidVoxelGrid.empty(like: solid) }

        let triangleLimit = maximumWorkingBytes.map { max(Int(Double($0) / bytesPerExtractedTriangle), 1) }
            ?? Int(UInt32.max) / 3
        var extracted: IndexedSurfaceMesh? = try extractReleasing(
            &grid, maximumTriangleCount: triangleLimit, isCancelled: isCancelled
        )
        diagnostics.extractedTriangleCount = extracted?.triangleCount ?? 0

        // Smoothing and fold repair move vertices only, so the rim passes
        // reuse the smoothing stencil of the extracted indices.
        var stencil: SmoothingStencil?
        var smoothedRaw: IndexedSurfaceMesh? = try SurfaceSmoother.windowedSinc(
            extracted!, parameters: policy.smoothing, stencil: &stencil, isCancelled: isCancelled
        )
        if policy.rimSmoothingPasses <= 0 { stencil = nil }
        var folds = repairFolds(&smoothedRaw!, original: extracted!, isCancelled: isCancelled)
        if isCancelled() { throw CancellationError() }
        var rimVertexCount = 0
        if policy.rimSmoothingPasses > 0 {
            let beforeRims = smoothedRaw!
            rimVertexCount = try smoothRims(
                &smoothedRaw!, passes: policy.rimSmoothingPasses, stencil: stencil, isCancelled: isCancelled
            )
            stencil = nil
            let rimFolds = repairFolds(&smoothedRaw!, original: extracted!, fallback: beforeRims, isCancelled: isCancelled)
            if isCancelled() { throw CancellationError() }
            // Triangles the rim passes turned over count as folds too; the
            // second repair sees the surface as it leaves this stage.
            folds.flipped += max(0, rimFolds.flipped - folds.remaining)
            folds.remaining = rimFolds.remaining
        }
        extracted = nil
        var collapsed = dropSmallShells(smoothedRaw!, minimumVolume: policy.minimumShellVolume, isCancelled: isCancelled)
        if isCancelled() { throw CancellationError() }
        smoothedRaw = nil
        // `smoothed` holds the only reference, so simplification can take
        // its arrays without a copy.
        var smoothed = collapsed.mesh
        collapsed.mesh = IndexedSurfaceMesh()
        guard !smoothed.isEmpty else { throw SkullMeshBuildError.emptySurface }

        var refinement: SurfaceEdgeRefiner.Report?
        if let parameters = policy.edgeRefinement,
           let protected = edgeProtection(masks: masks, plan: plan, segmentation: segmentation, volume: volume) {
            var refined = smoothed
            refinement = try SurfaceEdgeRefiner.refine(
                &refined, volume: volume, parameters: parameters, protected: protected, isCancelled: isCancelled
            )
            if refinement != nil {
                let repaired = repairFolds(&refined, original: smoothed, isCancelled: isCancelled)
                if isCancelled() { throw CancellationError() }
                refinement?.foldCount = repaired.flipped
                refinement?.foldsRemaining = repaired.remaining
                smoothed = refined
            }
        }

        var simplification = policy.simplification
        simplification.targetTriangleCount = triangleTarget(
            for: policy, surfaceArea: surfaceArea(of: smoothed, isCancelled: isCancelled)
        )
        if isCancelled() { throw CancellationError() }
        let concurrent = simplifiesConcurrently(
            estimate: estimate, triangleCount: smoothed.triangleCount, maximumWorkingBytes: maximumWorkingBytes
        )
        let simplifiedSurface = try simplify(
            consume smoothed,
            parameters: simplification,
            concurrent: concurrent,
            expectedShellCount: collapsed.shellCount,
            isCancelled: isCancelled
        )
        let simplified = simplifiedSurface.result
        if isCancelled() { throw CancellationError() }

        // The slab path has already checked the final surface.
        let surface = simplified.mesh
        let topology = simplifiedSurface.topology ?? surface.topologyReport(isCancelled: isCancelled)
        let pinched = simplifiedSurface.pinchedVertexCount ?? pinchedVertexCount(surface, isCancelled: isCancelled)
        if isCancelled() { throw CancellationError() }

        let cellVolume = labelGeometry.map {
            $0.rightSpacing * $0.anteriorSpacing * $0.superiorSpacing
        } ?? voxelVolume
        let sourceVoxels = ordered.reduce(0) { $0 + (masks[$1]?.count ?? 0) }
        let report = DentalSmoothSurfaceReport(
            pipelineVersion: pipelineVersion,
            style: .smooth,
            segmentIDs: ordered.map(\.id),
            structure: policy.structure,
            sampledOnLabelGrid: labelGeometry != nil,
            triangleCount: topology.triangleCount,
            vertexCount: topology.vertexCount,
            shellCount: topology.shellCount,
            closedManifold: topology.isClosedManifold,
            pinchedVertexCount: pinched,
            volumeCubicMillimetres: topology.signedVolume,
            surfaceAreaSquareMillimetres: topology.surfaceArea,
            sourceMaskVolumeCubicMillimetres: Double(sourceVoxels) * voxelVolume,
            closingRadiusMillimetres: policy.closingRadiusMillimeters,
            cavityDetectionRadiusMillimetres: preparation.ranCavityDetection
                ? policy.cavityDetectionRadiusMillimeters : nil,
            closingAddedVolumeCubicMillimetres: Double(preparation.addedByClosing) * voxelVolume,
            filledCavityCount: preparation.filledCavityCount + preparation.refilledCavityCount + labelFilledPieces,
            filledCavityVolumeCubicMillimetres: Double(preparation.filledCavityVoxelCount + preparation.refilledVoxelCount)
                * voxelVolume + labelFilledVolume,
            unfilledAirCavityCount: preparation.unfilledAirCavityCount,
            unfilledAirCavityVolumeCubicMillimetres: Double(preparation.unfilledAirCavityVoxelCount) * voxelVolume,
            airExcludedFromClosingVolumeCubicMillimetres: Double(preparation.airExcludedFromClosingCount) * voxelVolume,
            removedFragmentCount: preparation.removedComponentCount + pruned.pieces + occupancyRemoved.pieces
                + collapsed.removedShells,
            removedFragmentVolumeCubicMillimetres: Double(preparation.removedComponentVoxelCount + pruned.voxels)
                * voxelVolume + Double(occupancyRemoved.cells) * cellVolume + collapsed.removedVolume,
            carvedCanal: plan.carvesCanal,
            closingBridges: policy.closingBridges,
            softMarginCellCount: softCells,
            edgeRefinement: refinement,
            smoothingFoldCount: folds.flipped,
            smoothingFoldsRemaining: folds.remaining,
            rimSmoothingPasses: policy.rimSmoothingPasses > 0 ? policy.rimSmoothingPasses : nil,
            rimVertexCount: policy.rimSmoothingPasses > 0 ? rimVertexCount : nil,
            smoothingPassBand: policy.smoothing.passBand,
            smoothingIterations: policy.smoothing.iterations,
            smoothingMaximumDisplacementMillimetres: policy.smoothing.maximumDisplacement.map(Double.init),
            targetTriangleCount: simplification.targetTriangleCount,
            reachedTriangleTarget: simplified.reachedTarget,
            usedRelaxedSimplification: simplified.usedRelaxedError,
            maximumSimplificationErrorMillimetres: simplified.maximumAppliedError
        )
        return Result(surface: surface, report: report, diagnostics: diagnostics)
    }

    /// The simplification target for a smoothed surface of this area (mm²).
    static func triangleTarget(for policy: DentalSmoothSurfacePolicy, surfaceArea: Double) -> Int {
        let base = policy.simplification.targetTriangleCount
        guard let density = policy.trianglesPerSquareMillimetre, density > 0,
              surfaceArea.isFinite, surfaceArea > 0 else { return base }
        let scaled = min(density * surfaceArea, Double(policy.maximumTriangleCount ?? Int(Int32.max)))
        return max(base, Int(scaled.rounded(.up)))
    }

    /// Total triangle area in square millimetres. Stops early, with a value
    /// the caller must discard, once `isCancelled` returns true (checked
    /// every 65,536 triangles).
    static func surfaceArea(of mesh: IndexedSurfaceMesh, isCancelled: @Sendable () -> Bool = { false }) -> Double {
        var doubleArea = 0.0
        for triangle in 0..<mesh.triangleCount {
            if triangle & 0xFFFF == 0, isCancelled() { break }
            let (a, b, c) = mesh.triangle(triangle)
            let pa = SIMD3<Double>(mesh.positions[a])
            doubleArea += simd_length(simd_cross(SIMD3<Double>(mesh.positions[b]) - pa, SIMD3<Double>(mesh.positions[c]) - pa))
        }
        return doubleArea / 2
    }

    // MARK: - Simplification

    /// Surfaces at least this large are simplified in slabs first.
    static let parallelSimplificationMinimumTriangles = 600_000
    /// Slabs a large surface is cut into. Fixed, so the same masks give the
    /// same surface on every device: the slabs run concurrently when the
    /// budget covers it and one after another otherwise, with the same result.
    static let simplificationSlabCount = 8
    /// Extra footprint of running the slabs concurrently rather than one
    /// after another, per input triangle (an upper bound on what jaw and
    /// combined builds were measured to use).
    static let parallelSimplificationBytesPerTriangle = 100.0

    /// Whether the slabs run concurrently: the budget must cover the build's
    /// estimate plus the concurrent slabs' extra bytes for this surface, or
    /// without an estimate the surface stages and those bytes.
    static func simplifiesConcurrently(estimate: Int?, triangleCount: Int, maximumWorkingBytes: Int?) -> Bool {
        guard let maximumWorkingBytes else { return true }
        let extra = Double(triangleCount) * parallelSimplificationBytesPerTriangle
        let base = estimate.map(Double.init) ?? Double(triangleCount) * bytesPerExtractedTriangle
        return base + extra <= Double(maximumWorkingBytes)
    }

    /// A simplified surface, with the topology and pinched-vertex count the
    /// slab path already measured on it (nil when it did not run).
    struct SimplifiedSurface: Sendable {
        var result: SurfaceSimplifier.Result
        var topology: SurfaceTopologyReport?
        var pinchedVertexCount: Int?
        /// The slab result was kept rather than simplified again in one piece.
        var usedSlabs: Bool
    }

    /// Quadric simplification in slabs for large surfaces.
    ///
    /// The surface is cut into `slabCount` slabs of equal triangle count along
    /// its longest axis. Each slab is simplified on its own with its cut edges
    /// locked, so the slabs still meet vertex for vertex; a final pass over
    /// the joined surface then removes the dense seams and reaches the
    /// target. `concurrent` runs the slabs at once; otherwise each slab is cut
    /// out only when its turn comes, and the result is the same. The reported
    /// error adds the slab and final bounds: the final pass measures its
    /// error against the slab result, so only the sum bounds the distance to
    /// the input surface. A joined
    /// result that is a closed manifold with no pinched vertex and the input's
    /// shells (`expectedShellCount`, which `dropSmallShells` counted) is kept.
    /// Otherwise it is kept only if it has no pinched vertex and matches the
    /// input's own topology (closed manifold or not, and shell count), and if
    /// it does not, the surface is simplified again in one piece.
    /// The mesh is consumed; pass its last reference so no copy is made.
    static func simplify(
        _ mesh: consuming IndexedSurfaceMesh,
        parameters: SurfaceSimplifier.Parameters,
        slabCount: Int = simplificationSlabCount,
        concurrent: Bool = true,
        minimumParallelTriangles: Int = parallelSimplificationMinimumTriangles,
        expectedShellCount: Int? = nil,
        isCancelled: @Sendable () -> Bool
    ) throws -> SimplifiedSurface {
        let target = max(0, parameters.targetTriangleCount)
        guard slabCount >= 2,
              mesh.triangleCount >= minimumParallelTriangles,
              Double(target) < 0.6 * Double(mesh.triangleCount),
              mesh.hasValidIndices
        else {
            return SimplifiedSurface(
                result: try SurfaceSimplifier.simplify(consume mesh, parameters: parameters, isCancelled: isCancelled),
                topology: nil, pinchedVertexCount: nil, usedSlabs: false
            )
        }

        var slabs = try simplifySlabs(
            mesh, parameters: parameters, count: slabCount, concurrent: concurrent, isCancelled: isCancelled
        )
        let joined = slabs.mesh
        slabs.mesh = IndexedSurfaceMesh()
        var final = try SurfaceSimplifier.simplify(consume joined, parameters: parameters, isCancelled: isCancelled)
        final.maximumAppliedError += slabs.maximumAppliedError
        final.collapseCount += slabs.collapseCount
        final.usedRelaxedError = final.usedRelaxedError || slabs.usedRelaxedError
        let topology = final.mesh.topologyReport(isCancelled: isCancelled)
        let pinched = pinchedVertexCount(final.mesh, isCancelled: isCancelled)
        if isCancelled() { throw CancellationError() }
        if topology.isClosedManifold, pinched == 0, let expectedShellCount, topology.shellCount == expectedShellCount {
            return SimplifiedSurface(result: final, topology: topology, pinchedVertexCount: pinched, usedSlabs: true)
        }
        if isCancelled() { throw CancellationError() }
        let input = mesh.topologyReport(isCancelled: isCancelled)
        if isCancelled() { throw CancellationError() }
        if topology.isClosedManifold == input.isClosedManifold, topology.shellCount == input.shellCount, pinched == 0 {
            return SimplifiedSurface(result: final, topology: topology, pinchedVertexCount: pinched, usedSlabs: true)
        }
        return SimplifiedSurface(
            result: try SurfaceSimplifier.simplify(consume mesh, parameters: parameters, isCancelled: isCancelled),
            topology: nil, pinchedVertexCount: nil, usedSlabs: false
        )
    }

    /// Simplifies slabs of the surface, concurrently or one after another,
    /// and joins them again.
    private static func simplifySlabs(
        _ mesh: IndexedSurfaceMesh,
        parameters: SurfaceSimplifier.Parameters,
        count: Int,
        concurrent: Bool,
        isCancelled: @Sendable () -> Bool
    ) throws -> SurfaceSimplifier.Result {
        let triangleCount = mesh.triangleCount
        // Slab of each triangle: centroid quantiles along the longest axis.
        var low = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var high = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        for position in mesh.positions {
            low = pointwiseMin(low, position)
            high = pointwiseMax(high, position)
        }
        let extent = high - low
        let axis = extent.x >= extent.y && extent.x >= extent.z ? 0 : (extent.y >= extent.z ? 1 : 2)
        let binCount = 4_096
        let scale = Float(binCount) / max(extent[axis], .leastNormalMagnitude)
        var bins = [UInt16](repeating: 0, count: triangleCount)
        var histogram = [Int](repeating: 0, count: binCount)
        for triangle in 0..<triangleCount {
            let (a, b, c) = mesh.triangle(triangle)
            let centre = (mesh.positions[a][axis] + mesh.positions[b][axis] + mesh.positions[c][axis]) / 3
            // A position that is not finite (or a surface with no extent)
            // gives no bin; it goes to the first slab, whose simplification
            // refuses the surface, instead of trapping in the conversion.
            let scaled = (centre - low[axis]) * scale
            let bin = scaled >= 0 ? (scaled < Float(binCount) ? Int(scaled) : binCount - 1) : 0
            bins[triangle] = UInt16(bin)
            histogram[bin] += 1
        }
        var slabOfBin = [UInt8](repeating: 0, count: binCount)
        var running = 0
        for bin in 0..<binCount {
            slabOfBin[bin] = UInt8(min(count - 1, running * count / max(triangleCount, 1)))
            running += histogram[bin]
        }
        var slab = [UInt8](repeating: 0, count: triangleCount)
        var slabTriangles = [Int](repeating: 0, count: count)
        for triangle in 0..<triangleCount {
            let value = slabOfBin[Int(bins[triangle])]
            slab[triangle] = value
            slabTriangles[Int(value)] += 1
        }
        bins = []

        // Seam vertices are used by more than one slab; they stay locked as
        // slab boundaries and keep their exact positions.
        var owner = [UInt8](repeating: .max, count: mesh.vertexCount)
        var seam = [Bool](repeating: false, count: mesh.vertexCount)
        for triangle in 0..<triangleCount {
            let value = slab[triangle]
            for corner in 0..<3 {
                let vertex = Int(mesh.indices[triangle * 3 + corner])
                if owner[vertex] == .max {
                    owner[vertex] = value
                } else if owner[vertex] != value {
                    seam[vertex] = true
                }
            }
        }
        owner = []

        let target = max(0, parameters.targetTriangleCount)
        let slabParameters = (0..<count).map { index in
            var slabParameters = parameters
            // Vertex spacing is enforced once, by the final pass.
            slabParameters.minimumEdgeLength = 0
            slabParameters.targetTriangleCount = Int(
                (Double(target) * Double(slabTriangles[index]) / Double(max(triangleCount, 1))).rounded(.up)
            )
            return slabParameters
        }

        // Slab surfaces are cut out with one shared index map, so no slab
        // holds a vertex-sized table of its own.
        var local = [Int32](repeating: -1, count: mesh.vertexCount)
        func slabSurface(_ index: Int) -> IndexedSurfaceMesh {
            var positions: [SIMD3<Float>] = []
            var indices: [UInt32] = []
            indices.reserveCapacity(slabTriangles[index] * 3)
            for triangle in 0..<triangleCount where Int(slab[triangle]) == index {
                for corner in 0..<3 {
                    let vertex = Int(mesh.indices[triangle * 3 + corner])
                    if local[vertex] < 0 {
                        local[vertex] = Int32(positions.count)
                        positions.append(mesh.positions[vertex])
                    }
                    indices.append(UInt32(local[vertex]))
                }
            }
            for triangle in 0..<triangleCount where Int(slab[triangle]) == index {
                for corner in 0..<3 { local[Int(mesh.indices[triangle * 3 + corner])] = -1 }
            }
            return IndexedSurfaceMesh(positions: positions, indices: indices)
        }

        var results: [SurfaceSimplifier.Result] = []
        if concurrent {
            // Every slab is cut out first; each worker then moves its own out
            // of the buffer, so its collapse owns the arrays it writes.
            let parts = UnsafeMutableBufferPointer<IndexedSurfaceMesh>.allocate(capacity: count)
            var cut = 0
            defer {
                if cut > 0 { _ = parts.baseAddress!.deinitialize(count: cut) }
                parts.deallocate()
            }
            for index in 0..<count {
                if isCancelled() { throw CancellationError() }
                (parts.baseAddress! + index).initialize(to: slabSurface(index))
                cut += 1
            }
            local = []
            slab = []
            let output = UnsafeMutableBufferPointer<Swift.Result<SurfaceSimplifier.Result, Error>>.allocate(capacity: count)
            output.initialize(repeating: .failure(CancellationError()))
            defer {
                _ = output.deinitialize()
                output.deallocate()
            }
            nonisolated(unsafe) let slabs = parts
            nonisolated(unsafe) let outcomes = output
            cut = 0
            withoutActuallyEscaping(isCancelled) { isCancelled in
                DispatchQueue.concurrentPerform(iterations: count) { index in
                    let part = (slabs.baseAddress! + index).move()
                    outcomes[index] = Swift.Result {
                        try SurfaceSimplifier.simplify(
                            consume part, parameters: slabParameters[index], isCancelled: isCancelled
                        )
                    }
                }
            }
            results = try output.map { try $0.get() }
        } else {
            for index in 0..<count {
                if isCancelled() { throw CancellationError() }
                let part = slabSurface(index)
                results.append(try SurfaceSimplifier.simplify(
                    consume part, parameters: slabParameters[index], isCancelled: isCancelled
                ))
            }
            local = []
            slab = []
        }

        // Join: seam vertices map back to their shared index by exact
        // position (they were locked); every other vertex is new.
        var seamIndex: [SIMD3<Float>: UInt32] = [:]
        var positions: [SIMD3<Float>] = []
        for vertex in 0..<mesh.vertexCount where seam[vertex] {
            seamIndex[mesh.positions[vertex]] = UInt32(positions.count)
            positions.append(mesh.positions[vertex])
        }
        var indices: [UInt32] = []
        var joined = SurfaceSimplifier.Result(
            mesh: IndexedSurfaceMesh(), maximumAppliedError: 0, reachedTarget: true, collapseCount: 0
        )
        for part in results {
            joined.maximumAppliedError = max(joined.maximumAppliedError, part.maximumAppliedError)
            joined.collapseCount += part.collapseCount
            joined.usedRelaxedError = joined.usedRelaxedError || part.usedRelaxedError
            var map = [UInt32](repeating: 0, count: part.mesh.vertexCount)
            for (vertex, position) in part.mesh.positions.enumerated() {
                if let shared = seamIndex[position] {
                    map[vertex] = shared
                } else {
                    map[vertex] = UInt32(positions.count)
                    positions.append(position)
                }
            }
            indices.append(contentsOf: part.mesh.indices.map { map[Int($0)] })
        }
        joined.mesh = IndexedSurfaceMesh(positions: positions, indices: indices).compacted()
        return joined
    }

    /// Extracts the surface and lets the occupancy grid go with the call.
    /// The surface is counted first: one over the limit is refused with the
    /// error extraction would throw before any of it is held, and the output
    /// arrays are sized once instead of growing.
    private static func extractReleasing(
        _ grid: inout OccupancyGrid?,
        maximumTriangleCount: Int,
        isCancelled: @Sendable () -> Bool
    ) throws -> IndexedSurfaceMesh {
        guard let occupancy = grid else { throw SkullMeshBuildError.emptySurface }
        grid = nil
        guard OccupancySurfaceExtractor.isExtractable(occupancy) else { throw SkullMeshBuildError.invalidVolume }
        let count = try OccupancySurfaceExtractor.count(
            occupancy, workers: SegmentSolidPreparation.Parallelism.automatic.workers, isCancelled: isCancelled
        )
        // Extraction refuses more triangles than the limit, or a vertex
        // index beyond UInt32.
        guard count.triangleCount <= max(maximumTriangleCount, 0), count.vertexCount < Int(UInt32.max) else {
            throw SkullMeshBuildError.tooComplex(maximumTriangles: max(maximumTriangleCount, 0))
        }
        return try OccupancySurfaceExtractor.extract(
            occupancy, maximumTriangleCount: maximumTriangleCount, reservedCount: count, isCancelled: isCancelled
        )
    }

    // MARK: - Solid plan

    /// The segments prepared together. A selection with structures of both
    /// arches is prepared arch by arch, the upper jaw with its teeth and the
    /// lower jaw with its teeth and canal, and the two solids are joined
    /// before label-grid sampling. Prepared as one, every gap narrower than
    /// twice the closing radius between the arches (occluding crowns,
    /// embrasures, the joint space) became a bridge, and wherever it was the
    /// only link between the arches or spanned a loop of occlusal contacts
    /// the bridge peel had to keep it.
    static func preparationArches(for segments: [DentalSegment]) -> [[DentalSegment]] {
        let upper = segments.filter { $0.category == .maxilla || $0.category == .upperTeeth }
        let lower = segments.filter { $0.category != .maxilla && $0.category != .upperTeeth }
        return upper.isEmpty || lower.isEmpty ? [segments] : [upper, lower]
    }

    /// Each arch of `preparationArches` with the export's policy, except that
    /// only an arch with the mandible looks for marrow with the detection
    /// closing: in an export of both jaws, the upper jaw's sinuses and nasal
    /// cavity are never filled through it.
    static func archPreparations(
        for segments: [DentalSegment],
        policy: DentalSmoothSurfacePolicy
    ) -> [(segments: [DentalSegment], policy: DentalSmoothSurfacePolicy)] {
        let arches = preparationArches(for: segments)
        return arches.map { arch in
            // An arch without its own jaw keeps the jaw's closing and 50 mm³
            // minimum piece when the other arch brings the jaw, deliberately
            // as in the app (see `DentalSmoothSurfacePolicy.combined(for:)`).
            var archPolicy = policy
            if arches.count > 1, !arch.contains(.mandible) {
                archPolicy.cavityDetectionRadiusMillimeters = 0
            }
            return (arch, archPolicy)
        }
    }

    /// The preparation masks for an export.
    struct SolidPlan {
        var primary: VoxelMask
        var unions: [VoxelMask] = []
        var sealing: [VoxelMask] = []
        var carve: [VoxelMask] = []
        /// A piece of the prepared solid survives only if it holds a voxel
        /// of one of these; empty keeps every piece.
        var anchors: [VoxelMask] = []
        /// Retained labels whose union the solid is before preparation.
        var insideLabels: Set<UInt8> = []
        var carvesCanal = false

        static func make(
            segments: [DentalSegment],
            masks: [DentalSegment: VoxelMask],
            policy: DentalSmoothSurfacePolicy,
            spacing: VoxelSpacing,
            isCancelled: @Sendable () -> Bool
        ) throws -> SolidPlan {
            let selected = try segments.map { segment -> VoxelMask in
                guard let mask = masks[segment] else { throw DentalSegmentationSourceError.invalidSegment }
                return mask
            }
            guard selected.contains(where: { $0.count > 0 }) else { throw SkullMeshBuildError.emptySurface }
            let first = selected[0]
            guard selected.allSatisfy({
                $0.columns == first.columns && $0.rows == first.rows && $0.slices == first.slices
            }) else { throw SkullMeshBuildError.invalidVolume }

            func helper(_ segment: DentalSegment) -> VoxelMask? {
                guard !segments.contains(segment), let mask = masks[segment], mask.count > 0,
                      mask.columns == first.columns, mask.rows == first.rows, mask.slices == first.slices
                else { return nil }
                return mask
            }

            var plan = SolidPlan(primary: first, unions: Array(selected.dropFirst()))
            plan.insideLabels = Set(segments.flatMap(\.rawLabels))
            if segments.contains(.mandible), let canal = helper(.inferiorAlveolarNerves) {
                if policy.mergesCanalIntoMandible {
                    plan.unions.append(canal)
                    plan.insideLabels.formUnion(DentalSegment.inferiorAlveolarNerves.rawLabels)
                } else if policy.carvesCanalFromMandible {
                    // The canal seals the marrow like a tooth, then leaves a
                    // tunnel; whatever of it ends up enclosed is refilled.
                    plan.sealing.append(canal)
                    plan.carve.append(canal)
                    plan.carvesCanal = true
                }
            }
            if policy.sealsWithOwnTeeth {
                // Teeth that are not exported seal their jaw's sockets and
                // are then carved out with their pulp filled, so no bone is
                // left in a pulp chamber or root canal.
                for (jaw, teethSegment) in [(DentalSegment.maxilla, DentalSegment.upperTeeth), (.mandible, .lowerTeeth)]
                where segments.contains(jaw) {
                    guard let teeth = helper(teethSegment) else { continue }
                    plan.sealing.append(teeth)
                    let filled = try filledTeeth(teeth, spacing: spacing, isCancelled: isCancelled)
                    plan.carve.append(
                        try guardedCarve(
                            filled: filled,
                            steps: policy.toothGuardVoxels,
                            keeping: selected,
                            isCancelled: isCancelled
                        )
                    )
                }
            }
            if policy.keepsOnlyPiecesWithSegmentVoxels {
                plan.anchors = segments.compactMap { segment in
                    switch segment.category {
                    case .maxilla, .mandible: masks[segment]
                    default: nil
                    }
                }
                if plan.anchors.isEmpty { plan.anchors = selected }
            }
            return plan
        }

        /// One plan for an export prepared arch by arch: the first arch's
        /// primary mask, every other selected mask as a union, and the
        /// sealing, carve and anchor masks and labels of all arches.
        static func merging(_ plans: [SolidPlan]) -> SolidPlan {
            guard var merged = plans.first else { preconditionFailure("an export has at least one arch") }
            for plan in plans.dropFirst() {
                merged.unions += [plan.primary] + plan.unions
                merged.sealing += plan.sealing
                merged.carve += plan.carve
                merged.anchors += plan.anchors
                merged.insideLabels.formUnion(plan.insideLabels)
                merged.carvesCanal = merged.carvesCanal || plan.carvesCanal
            }
            return merged
        }

        /// The teeth with their enclosed pulp spaces filled.
        private static func filledTeeth(
            _ teeth: VoxelMask,
            spacing: VoxelSpacing,
            isCancelled: @Sendable () -> Bool
        ) throws -> VoxelMask {
            try SegmentSolidPreparation.prepare(mask: teeth, spacing: spacing, isCancelled: isCancelled)
                .grid.voxelMask()
        }

        /// The filled teeth grown by face-connected steps, minus the voxels
        /// of `keeping` that are not tooth: the carve leaves a socket one
        /// voxel wider than the tooth but never removes labelled jaw bone.
        private static func guardedCarve(
            filled: VoxelMask,
            steps: Int,
            keeping: [VoxelMask],
            isCancelled: @Sendable () -> Bool
        ) throws -> VoxelMask {
            var grown = filled
            for _ in 0..<steps {
                if isCancelled() { throw CancellationError() }
                var next = grown
                let columns = grown.columns
                let rows = grown.rows
                let slices = grown.slices
                grown.forEachSetVoxel { x, y, z in
                    for (dx, dy, dz) in [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)] {
                        let nx = x + dx, ny = y + dy, nz = z + dz
                        guard nx >= 0, ny >= 0, nz >= 0, nx < columns, ny < rows, nz < slices else { continue }
                        _ = next.insert(next.linearIndex(x: nx, y: ny, z: nz))
                    }
                }
                grown = next
            }
            var carve = VoxelMask(columns: grown.columns, rows: grown.rows, slices: grown.slices)
            grown.forEachSetIndex { index in
                if !filled.contains(index), keeping.contains(where: { $0.contains(index) }) { return }
                _ = carve.insert(index)
            }
            return carve
        }
    }

    // MARK: - Edge refinement

    /// Voxels near which CT-edge refinement leaves the surface alone: the
    /// teeth the masks hold, within 1 mm (a socket wall's or crest's edge
    /// there is the tooth's); the nerve canal, within 0.6 mm (its tunnel and
    /// foramen rims follow the learned canal, whose lining the image barely
    /// shows); and, within 0.3 mm, every voxel where the exported masks
    /// differ from the segmentation's own labels: an edit in the app, never
    /// the case here (see `makeMesh`). Nil, so refinement does not run,
    /// without a segmentation to compare against.
    static func edgeProtection(
        masks: [DentalSegment: VoxelMask],
        plan: SolidPlan,
        segmentation: DentalSegmentation?,
        volume: DICOMVolume
    ) -> [SurfaceEdgeRefiner.ProtectedVoxels]? {
        guard let segmentation,
              let mapping = try? DentalSourceLabelMapping(segmentationGeometry: segmentation.geometry, volume: volume)
        else { return nil }
        let columns = volume.columns, rows = volume.rows, slices = volume.slices
        var protected: [SurfaceEdgeRefiner.ProtectedVoxels] = []
        for (segment, radius) in [(DentalSegment.upperTeeth, 1.0), (.lowerTeeth, 1.0), (.inferiorAlveolarNerves, 0.6)] {
            guard let mask = masks[segment], mask.count > 0,
                  mask.columns == columns, mask.rows == rows, mask.slices == slices
            else { continue }
            protected.append(SurfaceEdgeRefiner.ProtectedVoxels(
                radius: radius, bounds: mask.bounds(), contains: { x, y, z in mask.contains(x: x, y: y, z: z) }
            ))
        }
        let exported = [plan.primary] + plan.unions
        let inside = (0...255).map { plan.insideLabels.contains(UInt8($0)) }
        protected.append(SurfaceEdgeRefiner.ProtectedVoxels(radius: 0.3, bounds: nil, contains: { x, y, z in
            guard x >= 0, y >= 0, z >= 0, x < columns, y < rows, z < slices else { return false }
            let labelled = inside[Int(mapping.label(x: x, y: y, z: z, segmentation: segmentation))]
            return exported.contains { $0.contains(x: x, y: y, z: z) } != labelled
        }))
        return protected
    }

    // MARK: - Cleanup steps

    /// Clears 26-connected pieces of the solid that hold no voxel of any
    /// anchor mask. Returns the pieces and voxels removed.
    static func keepPiecesTouching(
        _ anchors: [VoxelMask],
        in solid: inout SolidVoxelGrid,
        isCancelled: @Sendable () -> Bool
    ) throws -> (pieces: Int, voxels: Int) {
        try solid.removePieces(
            withoutVoxel: { x, y, z in anchors.contains { $0.contains(x: x, y: y, z: z) } },
            isCancelled: isCancelled
        )
    }

    /// Undoes folds: where smoothing turned a triangle over relative to the
    /// extracted surface (opposite sides of a rim or septum thinner than the
    /// smoothing reach crossing), the smoothing displacement of its vertices
    /// is halved, pass by pass. From the second pass the one-ring around
    /// them is halved too, so the displacement fades smoothly instead of
    /// stepping to zero next to fully smoothed neighbours, which would turn
    /// new triangles over. Whatever is still turned over after the last pass
    /// is restored outright with its one-ring. Topology is unchanged; only
    /// the few vertices around a fold move. Only the first fold search tests
    /// every triangle; each later one retests the triangles around the
    /// vertices just moved, the only ones whose state can have changed, so
    /// it finds the same folds a full search would. Stops early, leaving a
    /// surface the caller must discard, once `isCancelled` returns true
    /// (checked every 65,536 triangles of each fold search).
    static func repairFolds(
        _ smoothed: inout IndexedSurfaceMesh,
        original: IndexedSurfaceMesh,
        fallback: IndexedSurfaceMesh? = nil,
        passes: Int = 10,
        ringFromPass: Int = 1,
        restoresRing: Bool = true,
        isCancelled: @Sendable () -> Bool = { false }
    ) -> (flipped: Int, repairedVertices: Int, remaining: Int) {
        guard smoothed.indices == original.indices, smoothed.vertexCount == original.vertexCount else {
            return (0, 0, 0)
        }
        // Moves are scaled back toward `fallback` (the same mesh before a
        // later pass) when given, else toward the unsmoothed positions.
        let anchor = fallback.flatMap { $0.vertexCount == original.vertexCount ? $0.positions : nil }
            ?? original.positions
        var cancelled = false
        func isFlipped(_ triangle: Int) -> Bool {
            let (a, b, c) = original.triangle(triangle)
            let o = IndexedSurfaceMesh.cross(original.positions[b] - original.positions[a],
                                             original.positions[c] - original.positions[a])
            let n = IndexedSurfaceMesh.cross(smoothed.positions[b] - smoothed.positions[a],
                                             smoothed.positions[c] - smoothed.positions[a])
            return (o * o).sum() > 0 && (o * n).sum() <= 0
        }
        func flippedTriangles() -> [Int] {
            var flipped: [Int] = []
            for triangle in 0..<original.triangleCount {
                if triangle & 0xFFFF == 0, isCancelled() {
                    cancelled = true
                    return []
                }
                if isFlipped(triangle) { flipped.append(triangle) }
            }
            return flipped
        }
        var flipped = flippedTriangles()
        let initial = flipped.count
        guard initial > 0, !cancelled else { return (0, 0, 0) }
        let ring = vertexTriangles(original)
        var touched = [Bool](repeating: false, count: smoothed.vertexCount)
        var repaired = 0
        // The vertices the last `scale` moved, each listed once.
        var moved = [Bool](repeating: false, count: smoothed.vertexCount)
        var movedVertices: [Int] = []
        func scale(_ triangles: [Int], by keep: Float, withRing: Bool) {
            var targets: [Int] = []
            for triangle in triangles {
                let (a, b, c) = original.triangle(triangle)
                targets += [a, b, c]
            }
            if withRing {
                var neighbours: [Int] = []
                for vertex in targets {
                    for slot in Int(ring.offsets[vertex])..<Int(ring.offsets[vertex + 1]) {
                        let (a, b, c) = original.triangle(Int(ring.triangles[slot]))
                        neighbours += [a, b, c]
                    }
                }
                targets += neighbours
            }
            for vertex in movedVertices { moved[vertex] = false }
            movedVertices.removeAll(keepingCapacity: true)
            for vertex in targets where !moved[vertex] {
                moved[vertex] = true
                movedVertices.append(vertex)
                let start = anchor[vertex]
                smoothed.positions[vertex] = start + (smoothed.positions[vertex] - start) * keep
                if !touched[vertex] {
                    touched[vertex] = true
                    repaired += 1
                }
            }
        }
        // A triangle's state changes only when a corner moves, and every
        // triangle found turned over had all three corners moved, so the
        // triangles around the moved vertices are the only ones to retest.
        // They are tested in index order, as the full search lists them.
        var queued = [Bool](repeating: false, count: original.triangleCount)
        var candidates: [Int] = []
        func flippedAroundMoved() -> [Int] {
            candidates.removeAll(keepingCapacity: true)
            for vertex in movedVertices {
                for slot in Int(ring.offsets[vertex])..<Int(ring.offsets[vertex + 1]) {
                    let triangle = Int(ring.triangles[slot])
                    if !queued[triangle] {
                        queued[triangle] = true
                        candidates.append(triangle)
                    }
                }
            }
            candidates.sort()
            var flipped: [Int] = []
            for (position, triangle) in candidates.enumerated() {
                if position & 0xFFFF == 0, isCancelled() {
                    cancelled = true
                    return []
                }
                queued[triangle] = false
                if isFlipped(triangle) { flipped.append(triangle) }
            }
            return flipped
        }
        var pass = 0
        while !flipped.isEmpty, pass < passes {
            scale(flipped, by: 0.5, withRing: pass >= ringFromPass)
            flipped = flippedAroundMoved()
            pass += 1
        }
        guard !cancelled else { return (initial, repaired, 0) }
        var restores = 0
        while !flipped.isEmpty, restores < 3 {
            scale(flipped, by: 0, withRing: restoresRing)
            flipped = flippedAroundMoved()
            restores += 1
        }
        return (initial, repaired, flipped.count)
    }

    /// Lambda|mu (Taubin) passes, 0.5 then -0.53, on rim vertices only. A
    /// vertex is on a rim when the area-weighted face normals over its
    /// two-ring scatter in two directions (the middle eigenvalue of their
    /// scatter is at least `rimThreshold`): a free plate edge, an opening's
    /// rim or a spike tip, where a flat or gently curved patch and the two
    /// faces of a thin plate scatter in one. Rim vertices and their one-ring
    /// move; every other vertex holds, so plates, septa and openings keep
    /// their place while the one-cell steps the label grid left along a rim
    /// even out. Returns how many vertices the passes moved. Holds about 30
    /// bytes per vertex besides the stencil while it runs. `stencil`, when
    /// given, must be the `SmoothingStencil` of a mesh with these indices
    /// (such as the one smoothing built), so it is not built again.
    static func smoothRims(
        _ mesh: inout IndexedSurfaceMesh,
        passes: Int,
        rimThreshold: Float = 0.1,
        stencil sharedStencil: SmoothingStencil? = nil,
        isCancelled: @Sendable () -> Bool
    ) throws -> Int {
        let count = mesh.vertexCount
        guard count > 0, mesh.triangleCount > 0, passes > 0 else { return 0 }
        let stencil: SmoothingStencil
        if let sharedStencil, sharedStencil.offsets.count == count + 1 {
            stencil = sharedStencil
        } else {
            stencil = try SmoothingStencil(mesh, isCancelled: isCancelled)
        }
        let workers = max(1, min(16, ProcessInfo.processInfo.activeProcessorCount))
        func chunks(_ total: Int) -> Int { max(1, min(4 * workers, total / 4096)) }

        // One-ring sums of area × n nᵀ (xx, yy, zz, xy, xz, yz) and area,
        // added in triangle order.
        var ring = [Float](repeating: 0, count: count * 7)
        mesh.positions.withUnsafeBufferPointer { positions in
            mesh.indices.withUnsafeBufferPointer { indices in
                ring.withUnsafeMutableBufferPointer { ring in
                    for base in stride(from: 0, to: indices.count, by: 3) {
                        let a = Int(indices[base]), b = Int(indices[base + 1]), c = Int(indices[base + 2])
                        let cross = IndexedSurfaceMesh.cross(positions[b] - positions[a], positions[c] - positions[a])
                        let length = (cross * cross).sum().squareRoot()
                        guard length > 0 else { continue }
                        let n = cross / length
                        let area = 0.5 * length
                        let xx = area * (n.x * n.x), yy = area * (n.y * n.y), zz = area * (n.z * n.z)
                        let xy = area * (n.x * n.y), xz = area * (n.x * n.z), yz = area * (n.y * n.z)
                        func add(_ vertex: Int) {
                            let slot = vertex * 7
                            ring[slot] += xx
                            ring[slot + 1] += yy
                            ring[slot + 2] += zz
                            ring[slot + 3] += xy
                            ring[slot + 4] += xz
                            ring[slot + 5] += yz
                            ring[slot + 6] += area
                        }
                        add(a)
                        add(b)
                        add(c)
                    }
                }
            }
        }
        if isCancelled() { throw CancellationError() }

        // Two-ring scatter: a vertex's own one-ring sums plus its neighbours'.
        var rim = [Bool](repeating: false, count: count)
        withoutActuallyEscaping(isCancelled) { isCancelled in
            ring.withUnsafeBufferPointer { ringBuffer in
                rim.withUnsafeMutableBufferPointer { rimBuffer in
                    stencil.offsets.withUnsafeBufferPointer { offsetBuffer in
                        stencil.neighbours.withUnsafeBufferPointer { neighbourBuffer in
                            nonisolated(unsafe) let ring = ringBuffer
                            nonisolated(unsafe) let output = rimBuffer
                            nonisolated(unsafe) let offsets = offsetBuffer
                            nonisolated(unsafe) let neighbours = neighbourBuffer
                            let parts = chunks(count)
                            DispatchQueue.concurrentPerform(iterations: parts) { part in
                                guard !isCancelled() else { return }
                                for vertex in (part * count / parts)..<((part + 1) * count / parts) {
                                    let start = offsets[vertex], end = offsets[vertex + 1]
                                    guard end > start else { continue }
                                    var m = (ring[vertex * 7], ring[vertex * 7 + 1], ring[vertex * 7 + 2],
                                             ring[vertex * 7 + 3], ring[vertex * 7 + 4], ring[vertex * 7 + 5],
                                             ring[vertex * 7 + 6])
                                    for slot in start..<end {
                                        let other = Int(neighbours[slot]) * 7
                                        m.0 += ring[other]
                                        m.1 += ring[other + 1]
                                        m.2 += ring[other + 2]
                                        m.3 += ring[other + 3]
                                        m.4 += ring[other + 4]
                                        m.5 += ring[other + 5]
                                        m.6 += ring[other + 6]
                                    }
                                    guard m.6 > 0 else { continue }
                                    let w = 1 / m.6
                                    output[vertex] = middleEigenvalue(
                                        xx: m.0 * w, yy: m.1 * w, zz: m.2 * w, xy: m.3 * w, xz: m.4 * w, yz: m.5 * w
                                    ) >= rimThreshold
                                }
                            }
                        }
                    }
                }
            }
        }
        if isCancelled() { throw CancellationError() }
        ring = []

        // The rim vertices and their one-ring.
        var zone = [Bool](repeating: false, count: count)
        for vertex in 0..<count where rim[vertex] {
            zone[vertex] = true
            for slot in stencil.offsets[vertex]..<stencil.offsets[vertex + 1] {
                let other = Int(stencil.neighbours[slot])
                if stencil.offsets[other] < stencil.offsets[other + 1] { zone[other] = true }
            }
        }
        rim = []
        let members = (0..<count).filter { zone[$0] }
        zone = []
        guard !members.isEmpty else { return 0 }

        // Jacobi passes over the zone: every member moves from the same
        // positions, so the order of the work does not matter.
        var moved = [SIMD3<Float>](repeating: .zero, count: members.count)
        for _ in 0..<passes {
            if isCancelled() { throw CancellationError() }
            for factor in [Float(0.5), Float(-0.53)] {
                mesh.positions.withUnsafeBufferPointer { positionBuffer in
                    moved.withUnsafeMutableBufferPointer { movedBuffer in
                        members.withUnsafeBufferPointer { memberBuffer in
                            stencil.offsets.withUnsafeBufferPointer { offsetBuffer in
                                stencil.neighbours.withUnsafeBufferPointer { neighbourBuffer in
                                    nonisolated(unsafe) let positions = positionBuffer
                                    nonisolated(unsafe) let output = movedBuffer
                                    nonisolated(unsafe) let members = memberBuffer
                                    nonisolated(unsafe) let offsets = offsetBuffer
                                    nonisolated(unsafe) let neighbours = neighbourBuffer
                                    let total = members.count
                                    let parts = chunks(total)
                                    DispatchQueue.concurrentPerform(iterations: parts) { part in
                                        for slot in (part * total / parts)..<((part + 1) * total / parts) {
                                            let vertex = members[slot]
                                            let start = offsets[vertex], end = offsets[vertex + 1]
                                            var sum = SIMD3<Float>.zero
                                            for entry in start..<end { sum += positions[Int(neighbours[entry])] }
                                            let mean = sum / Float(end - start)
                                            output[slot] = positions[vertex] + factor * (mean - positions[vertex])
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                for (slot, vertex) in members.enumerated() { mesh.positions[vertex] = moved[slot] }
            }
        }
        return members.count
    }

    /// Middle eigenvalue of a symmetric 3 × 3 matrix (trigonometric method).
    static func middleEigenvalue(xx: Float, yy: Float, zz: Float, xy: Float, xz: Float, yz: Float) -> Float {
        let p1 = xy * xy + xz * xz + yz * yz
        let q = (xx + yy + zz) / 3
        let p2 = (xx - q) * (xx - q) + (yy - q) * (yy - q) + (zz - q) * (zz - q) + 2 * p1
        guard p2 > 1e-12 else { return q }
        let p = (p2 / 6).squareRoot()
        let b00 = (xx - q) / p, b11 = (yy - q) / p, b22 = (zz - q) / p
        let b01 = xy / p, b02 = xz / p, b12 = yz / p
        let det = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02)
        let r = min(max(det / 2, -1), 1)
        let phi = acos(r) / 3
        let largest = q + 2 * p * cos(phi)
        let smallest = q + 2 * p * cos(phi + 2 * .pi / 3)
        return 3 * q - largest - smallest
    }

    /// Compressed lists of the triangles around each vertex.
    private static func vertexTriangles(_ mesh: IndexedSurfaceMesh) -> (offsets: [Int32], triangles: [Int32]) {
        var offsets = [Int32](repeating: 0, count: mesh.vertexCount + 1)
        for index in mesh.indices { offsets[Int(index) + 1] += 1 }
        for vertex in 0..<mesh.vertexCount { offsets[vertex + 1] += offsets[vertex] }
        var cursor = Array(offsets[0..<mesh.vertexCount])
        var triangles = [Int32](repeating: 0, count: mesh.indices.count)
        for (corner, index) in mesh.indices.enumerated() {
            triangles[Int(cursor[Int(index)])] = Int32(corner / 3)
            cursor[Int(index)] += 1
        }
        return (offsets, triangles)
    }

    /// Removes shells whose absolute enclosed volume is below the limit:
    /// specks that smoothing shrank to almost nothing, which would otherwise
    /// leave zero-area triangles in the export. Also returns the shells the
    /// result keeps, when it counted them. Stops early, returning the input
    /// unchanged for the caller to discard, once `isCancelled` returns true
    /// (checked every 65,536 triangles).
    static func dropSmallShells(
        _ mesh: IndexedSurfaceMesh,
        minimumVolume: Double,
        isCancelled: @Sendable () -> Bool = { false }
    ) -> (mesh: IndexedSurfaceMesh, removedShells: Int, removedVolume: Double, shellCount: Int?) {
        guard minimumVolume > 0, mesh.triangleCount > 0, mesh.hasValidIndices else { return (mesh, 0, 0, nil) }
        let shells = mesh.shellLabels()
        var volumes = [Double](repeating: 0, count: shells.count)
        for triangle in 0..<mesh.triangleCount {
            if triangle & 0xFFFF == 0, isCancelled() { return (mesh, 0, 0, nil) }
            let (a, b, c) = mesh.triangle(triangle)
            let pa = SIMD3<Double>(mesh.positions[a])
            let pb = SIMD3<Double>(mesh.positions[b])
            let pc = SIMD3<Double>(mesh.positions[c])
            volumes[Int(shells.labels[triangle])] += (pa * IndexedSurfaceMesh.cross(pb, pc)).sum() / 6
        }
        let drop = volumes.map { abs($0) < minimumVolume }
        guard drop.contains(true) else { return (mesh, 0, 0, shells.count) }
        var indices: [UInt32] = []
        indices.reserveCapacity(mesh.indices.count)
        for triangle in 0..<mesh.triangleCount where !drop[Int(shells.labels[triangle])] {
            if triangle & 0xFFFF == 0, isCancelled() { return (mesh, 0, 0, nil) }
            indices.append(contentsOf: mesh.indices[(triangle * 3)..<(triangle * 3 + 3)])
        }
        let removedVolume = zip(volumes, drop).reduce(0) { $0 + ($1.1 ? abs($1.0) : 0) }
        let removedShells = drop.filter { $0 }.count
        return (
            IndexedSurfaceMesh(positions: mesh.positions, indices: indices).compacted(),
            removedShells,
            removedVolume,
            shells.count - removedShells
        )
    }

    /// Vertices whose triangles do not form one closed fan: two sheets that
    /// touch at a point. `topologyReport()` cannot see these because every
    /// edge there is still shared by exactly two triangles, but a slicer
    /// reports them as non-manifold. Stops early, with a count the caller
    /// must discard, once `isCancelled` returns true (checked every 65,536
    /// triangles and vertices).
    static func pinchedVertexCount(_ mesh: IndexedSurfaceMesh, isCancelled: @Sendable () -> Bool = { false }) -> Int {
        guard mesh.hasValidIndices, mesh.triangleCount > 0 else { return 0 }
        let vertexCount = mesh.vertexCount
        var offsets = [Int](repeating: 0, count: vertexCount + 1)
        for index in mesh.indices { offsets[Int(index) + 1] += 1 }
        for vertex in 0..<vertexCount { offsets[vertex + 1] += offsets[vertex] }
        var cursor = Array(offsets[0..<vertexCount])
        // For each corner, the opposite edge in winding order: walking from
        // `from` to `to` around the vertex.
        var from = [UInt32](repeating: 0, count: mesh.indices.count)
        var to = [UInt32](repeating: 0, count: mesh.indices.count)
        for triangle in 0..<mesh.triangleCount {
            if triangle & 0xFFFF == 0, isCancelled() { return 0 }
            let a = mesh.indices[3 * triangle]
            let b = mesh.indices[3 * triangle + 1]
            let c = mesh.indices[3 * triangle + 2]
            for (vertex, next, last) in [(a, b, c), (b, c, a), (c, a, b)] {
                let slot = cursor[Int(vertex)]
                from[slot] = next
                to[slot] = last
                cursor[Int(vertex)] += 1
            }
        }
        var pinched = 0
        for vertex in 0..<vertexCount {
            if vertex & 0xFFFF == 0, isCancelled() { return pinched }
            let start = offsets[vertex]
            let end = offsets[vertex + 1]
            guard end > start else { continue }
            // Follow the fan from the first corner: the next corner begins
            // where this one ends. A single closed fan visits every corner.
            let origin = from[start]
            var current = to[start]
            var visited = 1
            while current != origin, visited <= end - start {
                var found = false
                for slot in start..<end where from[slot] == current {
                    current = to[slot]
                    found = true
                    break
                }
                guard found else { break }
                visited += 1
            }
            if current != origin || visited != end - start { pinched += 1 }
        }
        return pinched
    }

    /// Boundary voxels of a mask: set voxels with a face neighbour that is
    /// not set (the volume edge counts as outside). Checks `isCancelled`
    /// once per slice.
    static func boundaryVoxelCount(_ mask: VoxelMask, isCancelled: () -> Bool = { false }) throws -> Int {
        var count = 0
        let columns = mask.columns
        let rows = mask.rows
        let slices = mask.slices
        let plane = mask.voxelsPerSlice
        guard columns > 0, rows > 0 else { return 0 }
        for z in 0..<slices {
            if isCancelled() { throw CancellationError() }
            mask.forEachSetIndex(inSlice: z) { index in
                let within = index - z * plane
                let y = within / columns
                let x = within - y * columns
                if x == 0 || y == 0 || z == 0 || x == columns - 1 || y == rows - 1 || z == slices - 1
                    || !mask.contains(x: x - 1, y: y, z: z) || !mask.contains(x: x + 1, y: y, z: z)
                    || !mask.contains(x: x, y: y - 1, z: z) || !mask.contains(x: x, y: y + 1, z: z)
                    || !mask.contains(x: x, y: y, z: z - 1) || !mask.contains(x: x, y: y, z: z + 1) {
                    count += 1
                }
            }
        }
        return count
    }
}

private extension SolidVoxelGrid {
    /// The voxels inside any of the grids, which share one source volume, on
    /// the crop around them all (so it keeps the empty voxel around the solid
    /// that each crop has).
    static func union(_ grids: [SolidVoxelGrid], isCancelled: () -> Bool) throws -> SolidVoxelGrid {
        guard let first = grids.first else { preconditionFailure("a union of no grids") }
        var low = SIMD3(first.crop.minimumX, first.crop.minimumY, first.crop.minimumZ)
        var high = SIMD3(first.crop.maximumX, first.crop.maximumY, first.crop.maximumZ)
        for grid in grids.dropFirst() {
            low = pointwiseMin(low, SIMD3(grid.crop.minimumX, grid.crop.minimumY, grid.crop.minimumZ))
            high = pointwiseMax(high, SIMD3(grid.crop.maximumX, grid.crop.maximumY, grid.crop.maximumZ))
        }
        let crop = SourceVoxelCrop(
            minimumX: low.x, minimumY: low.y, minimumZ: low.z,
            columns: high.x - low.x + 1, rows: high.y - low.y + 1, slices: high.z - low.z + 1
        )
        var values = [UInt8](repeating: 0, count: crop.voxelCount)
        for grid in grids {
            let part = grid.crop
            for z in 0..<part.slices {
                if isCancelled() { throw CancellationError() }
                for y in 0..<part.rows {
                    let from = (z * part.rows + y) * part.columns
                    let to = crop.localIndex(x: part.minimumX, y: part.minimumY + y, z: part.minimumZ + z)
                    for x in 0..<part.columns { values[to + x] |= grid.values[from + x] }
                }
            }
        }
        return SolidVoxelGrid(
            crop: crop,
            values: values,
            spacing: first.spacing,
            sourceColumns: first.sourceColumns,
            sourceRows: first.sourceRows,
            sourceSlices: first.sourceSlices
        )
    }

    /// A placeholder that releases the voxel buffer once it is no longer
    /// needed.
    static func empty(like grid: SolidVoxelGrid) -> SolidVoxelGrid {
        SolidVoxelGrid(
            crop: SourceVoxelCrop(minimumX: 0, minimumY: 0, minimumZ: 0, columns: 0, rows: 0, slices: 0),
            values: [],
            spacing: grid.spacing,
            sourceColumns: grid.sourceColumns,
            sourceRows: grid.sourceRows,
            sourceSlices: grid.sourceSlices
        )
    }
}

private extension SegmentSolidPreparation.Report {
    /// Adds another arch's counts.
    mutating func add(_ other: Self) {
        sourceVoxelCount += other.sourceVoxelCount
        addedByClosing += other.addedByClosing
        sealingOnlyBridgeCount += other.sealingOnlyBridgeCount
        filledCavityVoxelCount += other.filledCavityVoxelCount
        filledCavityCount += other.filledCavityCount
        ranCavityDetection = ranCavityDetection || other.ranCavityDetection
        sealingCavityCount += other.sealingCavityCount
        carvedVoxelCount += other.carvedVoxelCount
        refilledVoxelCount += other.refilledVoxelCount
        refilledCavityCount += other.refilledCavityCount
        removedComponentCount += other.removedComponentCount
        removedComponentVoxelCount += other.removedComponentVoxelCount
        finalVoxelCount += other.finalVoxelCount
        finalComponentCount += other.finalComponentCount
        airExcludedFromClosingCount += other.airExcludedFromClosingCount
        belowFloorExcludedFromClosingCount += other.belowFloorExcludedFromClosingCount
        unfilledAirCavityCount += other.unfilledAirCavityCount
        unfilledAirCavityVoxelCount += other.unfilledAirCavityVoxelCount
    }
}
