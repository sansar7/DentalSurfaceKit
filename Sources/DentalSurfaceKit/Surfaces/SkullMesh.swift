// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// Why a requested source-resolution surface had to be rebuilt on a coarser
/// grid. Keeping this on the mesh makes the downgrade visible to every caller,
/// and to the JSON sidecar, instead of hiding it inside the adaptive extractor.
enum SurfaceSamplingFallback: String, Codable, Hashable, Sendable {
    case workingMemoryLimit
    case triangleLimit

    var message: String {
        switch self {
        case .workingMemoryLimit:
            String(localized: "Full-resolution sampling exceeded the protected working-memory limit.")
        case .triangleLimit:
            String(localized: "Full-resolution sampling exceeded the protected geometry limit.")
        }
    }
}

/// The triangle soup that holds every surface, ready for STL export. The
/// name is historical: it holds any surface, not only a skull.
///
/// Positions and normals are stored once, packed to three floats per vertex
/// (twelve bytes), in `Data`. `SIMD3<Float>` would pad each vector to
/// sixteen bytes, and keeping arrays beside the packed copies would hold
/// every vertex twice.
struct SkullMesh: Identifiable, Sendable {
    static let componentsPerVector = 3
    static let bytesPerVector = MemoryLayout<Float>.size * componentsPerVector

    let id: UUID
    let vertexData: Data
    /// Per-vertex shading normals. Nothing in the package reads them (STL
    /// facet normals are computed from the corners), but they stay: they are
    /// half of the 72 bytes per triangle
    /// (`SkullMeshBuilder.estimatedPeakGeometryBytesPerTriangle`) that set the
    /// Exact voxels triangle limit and fallbacks exactly as in Dental CBCT
    /// Studio.
    let normalData: Data
    let vertexCount: Int
    let threshold: Double
    let voxelStep: Int
    /// The source-grid pitch the caller asked the builder to try first. This is
    /// one for every structure's Exact voxels surface (each requests source
    /// resolution), even when a bounded adaptive retry was necessary.
    let requestedVoxelStep: Int
    let samplingFallback: SurfaceSamplingFallback?
    /// Linear subdivisions of each acquired voxel used for the continuous
    /// surface. This describes tessellation, never acquired image resolution.
    let surfaceSubdivisions: Int
    let detail: SurfaceDetail
    let boundsMinimum: SIMD3<Float>
    let boundsMaximum: SIMD3<Float>

    init(
        id: UUID = UUID(),
        vertices: [SIMD3<Float>],
        normals: [SIMD3<Float>],
        threshold: Double,
        voxelStep: Int,
        detail: SurfaceDetail,
        requestedVoxelStep: Int? = nil,
        samplingFallback: SurfaceSamplingFallback? = nil,
        surfaceSubdivisions: Int = 1
    ) {
        self.id = id
        self.threshold = threshold
        self.voxelStep = voxelStep
        self.requestedVoxelStep = max(requestedVoxelStep ?? voxelStep, 1)
        self.samplingFallback = samplingFallback
        self.surfaceSubdivisions = max(surfaceSubdivisions, 1)
        self.detail = detail
        self.vertexCount = min(vertices.count, normals.count)

        let bounds = Self.bounds(for: vertices.prefix(vertexCount))
        self.boundsMinimum = bounds.minimum
        self.boundsMaximum = bounds.maximum
        self.vertexData = Self.packed(vertices, count: vertexCount)
        self.normalData = Self.packed(normals, count: vertexCount)
    }

    /// Internal packed-data initializer used by transforms and extractors that
    /// already own tightly packed buffers. Keeping this module-visible lets the
    /// marching extractor avoid materializing a second complete pair of SIMD
    /// arrays immediately before it creates the retained buffers.
    init(
        id: UUID = UUID(),
        vertexData: Data,
        normalData: Data,
        vertexCount: Int,
        threshold: Double,
        voxelStep: Int,
        detail: SurfaceDetail,
        boundsMinimum: SIMD3<Float>,
        boundsMaximum: SIMD3<Float>,
        requestedVoxelStep: Int? = nil,
        samplingFallback: SurfaceSamplingFallback? = nil,
        surfaceSubdivisions: Int = 1
    ) {
        self.id = id
        self.vertexData = vertexData
        self.normalData = normalData
        self.vertexCount = vertexCount
        self.threshold = threshold
        self.voxelStep = voxelStep
        self.requestedVoxelStep = max(requestedVoxelStep ?? voxelStep, 1)
        self.samplingFallback = samplingFallback
        self.surfaceSubdivisions = max(surfaceSubdivisions, 1)
        self.detail = detail
        self.boundsMinimum = boundsMinimum
        self.boundsMaximum = boundsMaximum
    }

    /// A copy shifted in space, keeping its normals.
    ///
    /// A surface extracted from a cropped sub-volume is centred on that crop
    /// rather than on the study. Shifting it back is what lets a segmentation
    /// exported as STL open on top of the jaw it came from instead of needing
    /// to be registered by hand.
    ///
    /// Not used by this package's surface builds, which apply the crop offset
    /// while writing (only by tests); kept in step with Dental CBCT Studio.
    func translated(by offset: SIMD3<Float>) -> SkullMesh {
        var translatedVertices = vertexData
        translatedVertices.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            for index in 0..<vertexCount {
                let byteOffset = index * Self.bytesPerVector
                guard byteOffset <= raw.count,
                      Self.bytesPerVector <= raw.count - byteOffset else { break }
                var components = (Float(0), Float(0), Float(0))
                withUnsafeMutableBytes(of: &components) { destination in
                    destination.copyMemory(
                        from: UnsafeRawBufferPointer(
                            start: base + byteOffset,
                            count: Self.bytesPerVector
                        )
                    )
                }
                components.0 += offset.x
                components.1 += offset.y
                components.2 += offset.z
                withUnsafeBytes(of: &components) { source in
                    (base + byteOffset).copyMemory(
                        from: source.baseAddress!,
                        byteCount: Self.bytesPerVector
                    )
                }
            }
        }
        return SkullMesh(
            vertexData: translatedVertices,
            // Translation does not alter directions. Keeping this Data value
            // shares its immutable backing storage through copy-on-write.
            normalData: normalData,
            vertexCount: vertexCount,
            threshold: threshold,
            voxelStep: voxelStep,
            detail: detail,
            boundsMinimum: boundsMinimum + offset,
            boundsMaximum: boundsMaximum + offset,
            requestedVoxelStep: requestedVoxelStep,
            samplingFallback: samplingFallback,
            surfaceSubdivisions: surfaceSubdivisions
        )
    }

    /// Records the source-volume sampling pitch after a mesh has been built
    /// from a cropped or resampled field. The packed buffers stay shared.
    ///
    /// It also overwrites `requestedVoxelStep` with the same pitch and clears
    /// `samplingFallback`, so call order matters: call it before
    /// `recordingSamplingRequest(requestedVoxelStep:fallback:)`, never after,
    /// or the recorded request and fallback are lost.
    func recordingVoxelStep(_ effectiveVoxelStep: Int) -> SkullMesh {
        SkullMesh(
            vertexData: vertexData,
            normalData: normalData,
            vertexCount: vertexCount,
            threshold: threshold,
            voxelStep: max(effectiveVoxelStep, 1),
            detail: detail,
            boundsMinimum: boundsMinimum,
            boundsMaximum: boundsMaximum,
            requestedVoxelStep: max(effectiveVoxelStep, 1),
            samplingFallback: nil,
            surfaceSubdivisions: surfaceSubdivisions
        )
    }

    /// Records that source-resolution sampling was explicitly requested. The
    /// packed buffers remain shared, so attaching diagnostics is inexpensive.
    func recordingSamplingRequest(
        requestedVoxelStep: Int,
        fallback: SurfaceSamplingFallback?
    ) -> SkullMesh {
        SkullMesh(
            vertexData: vertexData,
            normalData: normalData,
            vertexCount: vertexCount,
            threshold: threshold,
            voxelStep: voxelStep,
            detail: detail,
            boundsMinimum: boundsMinimum,
            boundsMaximum: boundsMaximum,
            requestedVoxelStep: requestedVoxelStep,
            samplingFallback: fallback,
            surfaceSubdivisions: surfaceSubdivisions
        )
    }

    var usedSamplingFallback: Bool {
        samplingFallback != nil || voxelStep > requestedVoxelStep
    }

    var triangleCount: Int { vertexCount / 3 }

    /// CPU bytes retained by the two packed geometry buffers; not a
    /// measurement of the whole process's memory.
    var packedByteCount: Int { vertexData.count + normalData.count }

    var center: SIMD3<Float> { (boundsMinimum + boundsMaximum) / 2 }

    /// Materializes positions for tests, tooling, and export paths that want
    /// vectors rather than the packed buffer.
    var vertices: [SIMD3<Float>] { Self.unpacked(vertexData, count: vertexCount) }

    var normals: [SIMD3<Float>] { Self.unpacked(normalData, count: vertexCount) }

    /// Reads one packed vector without materializing the whole array.
    static func vector(at index: Int, in data: Data) -> SIMD3<Float> {
        guard index >= 0 else { return .zero }
        let (offset, overflow) = index.multipliedReportingOverflow(by: bytesPerVector)
        guard !overflow else { return .zero }
        return data.withUnsafeBytes { raw -> SIMD3<Float> in
            guard let base = raw.baseAddress,
                  offset <= raw.count,
                  bytesPerVector <= raw.count - offset else {
                return .zero
            }
            var components = (Float(0), Float(0), Float(0))
            withUnsafeMutableBytes(of: &components) { destination in
                destination.copyMemory(
                    from: UnsafeRawBufferPointer(start: base + offset, count: bytesPerVector)
                )
            }
            return SIMD3<Float>(components.0, components.1, components.2)
        }
    }

    private static func packed(_ vectors: [SIMD3<Float>], count: Int) -> Data {
        // Pack directly into the retained bytes. Callers of this initializer
        // already own their SIMD arrays; a full Float staging array would add
        // another twelve bytes per vertex to the peak before Data copied it
        // again.
        var packed = Data(count: count * bytesPerVector)
        packed.withUnsafeMutableBytes { raw in
            let destination = raw.bindMemory(to: Float.self)
            for index in 0..<count {
                let vector = vectors[index]
                let base = index * componentsPerVector
                destination[base] = vector.x
                destination[base + 1] = vector.y
                destination[base + 2] = vector.z
            }
        }
        return packed
    }

    private static func unpacked(_ data: Data, count: Int) -> [SIMD3<Float>] {
        (0..<count).map { vector(at: $0, in: data) }
    }

    private static func bounds(
        for vertices: ArraySlice<SIMD3<Float>>
    ) -> (minimum: SIMD3<Float>, maximum: SIMD3<Float>) {
        guard let first = vertices.first else {
            return (.zero, SIMD3<Float>(repeating: 1))
        }
        var minimum = first
        var maximum = first
        for vertex in vertices.dropFirst() {
            minimum = SIMD3(
                Swift.min(minimum.x, vertex.x),
                Swift.min(minimum.y, vertex.y),
                Swift.min(minimum.z, vertex.z)
            )
            maximum = SIMD3(
                Swift.max(maximum.x, vertex.x),
                Swift.max(maximum.y, vertex.y),
                Swift.max(maximum.z, vertex.z)
            )
        }
        return (minimum, maximum)
    }
}

/// How finely a surface is extracted.
///
/// Every surface the package exports uses maximum. The lower levels remain
/// for focused geometry tests.
enum SurfaceDetail: String, Hashable, Sendable {
    case standard
    case high
    case maximum
}

enum SkullMeshBuildError: LocalizedError, Sendable {
    case invalidVolume
    case emptySurface
    case tooComplex(maximumTriangles: Int)

    var errorDescription: String? {
        switch self {
        case .invalidVolume:
            String(localized: "The surface could not be built from this input.")
        case .emptySurface:
            String(localized: "No surface was found in the input.")
        case .tooComplex(let maximumTriangles):
            String(localized: "The surface exceeds the memory budget for this build (\(maximumTriangles.formatted()) triangles).")
        }
    }
}
