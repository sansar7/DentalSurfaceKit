// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// The JSON sidecar written next to every STL. It records how the surface
/// was made and where its labels came from, and says plainly that no person
/// has reviewed it. It never holds patient or study identifiers or file
/// paths.
///
/// Dental CBCT Studio writes a similar record (`DentalSegmentExportManifest`)
/// only after the operator has reviewed each segment. This package has no
/// review step, so its sidecar marks every surface as unreviewed.
struct SurfaceExportManifest: Encodable, Sendable {
    static let currentSchemaVersion = 1

    struct Structure: Encodable, Sendable {
        /// The `DentalStructure` raw value, such as `lower-jaw`.
        let identifier: String
        let title: String
        /// DentalSegmentator's class numbers for the structure (docs/METHODS.md,
        /// section 2): 1 upper skull, 2 mandible, 3 upper teeth, 4 lower teeth,
        /// 5 mandibular canal.
        let modelClasses: [UInt8]
        /// Source-grid voxels of the structure's mask before surface building.
        let sourceVoxelCount: Int
    }

    struct Model: Encodable, Sendable {
        let name: String
        let identifier: String
        let version: String
        let outputContract: String
        /// Checked against the model's own provenance metadata before use.
        let sourceCheckpointSHA256: String
        let originalWork: String
        let creator: String
        let source: String
        let license: String
        let licenseURL: String
        let changes: String
    }

    struct ExactVoxels: Encodable, Sendable {
        /// Source voxels per surface sample; 1 is full source resolution.
        let voxelStep: Int
        let requestedVoxelStep: Int
        /// Why a coarser grid was used, when it was.
        let samplingFallback: String?
        /// Linear subdivisions of each voxel used for the continuous surface.
        let surfaceSubdivisions: Int
        let closedOrRepaired: Bool
    }

    let schemaVersion: Int
    let generator: String
    let generatedAt: Date
    let structures: [Structure]
    let surfaceStyle: String
    let coordinateSystem: String
    let triangleCount: Int
    let isModelGenerated: Bool
    let reviewedByPerson: Bool
    let requiresReviewAgainstSourceImages: Bool
    let intendedUse: String
    let model: Model
    /// Smooth surfaces: every processing parameter and geometry figure.
    let smoothSurface: DentalSmoothSurfaceReport?
    /// Exact voxels surfaces: the sampling actually used.
    let exactVoxels: ExactVoxels?

    init(surface: DentalSurface, generatedAt: Date) {
        schemaVersion = Self.currentSchemaVersion
        generator = "DentalSurfaceKit \(DentalSurfaceKitVersion.string)"
        self.generatedAt = generatedAt
        structures = surface.structures.map { structure in
            Structure(
                identifier: structure.rawValue,
                title: structure.title,
                modelClasses: Array(Set(structure.segment.rawLabels.compactMap(
                    DentalSoftMargins.sourceClass(forRetainedLabel:)
                ))).sorted(),
                sourceVoxelCount: surface.sourceVoxelCounts[structure] ?? 0
            )
        }
        surfaceStyle = surface.style.rawValue
        coordinateSystem = surface.coordinateSystem
        triangleCount = surface.mesh.triangleCount
        isModelGenerated = true
        reviewedByPerson = false
        requiresReviewAgainstSourceImages = true
        intendedUse = "Education and research only. Not a medical device; not validated for diagnostic use or treatment planning."
        model = Model(
            name: DentalModelInfo.displayName,
            identifier: DentalModelInfo.identifier,
            version: DentalModelInfo.version,
            outputContract: DentalModelInfo.outputContract,
            sourceCheckpointSHA256: DentalModelInfo.sourceCheckpointSHA256,
            originalWork: DentalModelInfo.originalWorkTitle,
            creator: DentalModelInfo.creator,
            source: DentalModelInfo.trainingDatasetURL.absoluteString,
            license: DentalModelInfo.licenseName,
            licenseURL: DentalModelInfo.licenseURL.absoluteString,
            changes: DentalModelInfo.adaptationSummary
        )
        smoothSurface = surface.smoothReport
        if surface.style == .exactVoxels {
            exactVoxels = ExactVoxels(
                voxelStep: surface.mesh.voxelStep,
                requestedVoxelStep: surface.mesh.requestedVoxelStep,
                samplingFallback: surface.mesh.samplingFallback?.rawValue,
                surfaceSubdivisions: surface.mesh.surfaceSubdivisions,
                closedOrRepaired: false
            )
        } else {
            exactVoxels = nil
        }
    }

    /// Stable, human-readable output: sorted keys and ISO-8601 dates.
    func jsonData() throws -> Data {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        return try encoder.encode(self)
    }
}
