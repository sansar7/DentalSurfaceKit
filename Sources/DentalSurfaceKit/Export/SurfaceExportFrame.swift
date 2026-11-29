// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// The frame exported surface files use: DICOM patient (LPS) millimetres, so
/// every STL from one study lines up in other DICOM-based software. Meshes
/// are built in the centred scene frame (column, slice, −row millimetres
/// about the volume centre); without Image Position Patient the origin is the
/// first source voxel.
enum SurfaceExportFrame {
    /// Captures the affine once, for streamed STL facets.
    static func patientVertexTransform(volume: DICOMVolume) -> @Sendable (SIMD3<Float>) -> SIMD3<Float> {
        let orientation = volume.info.orientation
        let normal = orientation.normal
        let center = Vector3(x: Double(volume.columns - 1) * volume.info.spacing.column / 2,
                             y: Double(volume.rows - 1) * volume.info.spacing.row / 2,
                             z: Double(volume.slices - 1) * volume.info.spacing.slice / 2)
        let origin = volume.info.firstImagePosition ?? .zero
        return { input in
            let local = Vector3(x: Double(input.x), y: -Double(input.z), z: Double(input.y)) + center
            let output = origin + orientation.rowDirection * local.x
                + orientation.columnDirection * local.y + normal * local.z
            return SIMD3(Float(output.x), Float(output.y), Float(output.z))
        }
    }

    /// The wording the JSON sidecar records. "DICOM patient LPS millimeters"
    /// is the wording Dental CBCT Studio's exports use. The loader requires
    /// Image Position (Patient) on every image, so a loaded study always gets
    /// it; the other wording is a fallback for a volume built without one,
    /// whose frame would assume the slices advance along the orientation
    /// normal from the first voxel.
    static func coordinateSystem(volume: DICOMVolume) -> String {
        volume.info.firstImagePosition == nil
            ? "LPS-oriented millimeters relative to the first source voxel; DICOM patient origin absent, slice direction assumed"
            : "DICOM patient LPS millimeters"
    }
}
