// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// Maps the volume's own index axes onto patient directions, in the DICOM
/// patient coordinate system where +x is the patient's left, +y is posterior,
/// and +z is superior.
///
/// The segmentation grid is laid out in anatomical directions (superior,
/// anterior, patient-right), so it needs to know which way each index axis
/// actually points in the patient instead of assuming the usual head-first
/// layout. A study acquired feet-first, or reconstructed with a flipped row
/// direction, would otherwise be sampled upside down.
///
/// Copied from Dental CBCT Studio's `AnatomicalFrame.swift`; the viewer's
/// direction labels and axis pickers are left out.
struct AnatomicalFrame: Sendable {
    /// Patient direction travelled by one step of increasing column index.
    let xDirection: Vector3
    /// Patient direction travelled by one step of increasing row index.
    let yDirection: Vector3
    /// Patient direction travelled by one step of increasing slice index.
    let zDirection: Vector3

    init(orientation: DICOMOrientation) {
        // DICOM's first orientation triplet is the direction of a row, which is
        // the direction of increasing column index; the second is the direction
        // of increasing row index. Slices are sorted along their normal, so the
        // slice index runs that way too.
        xDirection = orientation.rowDirection.normalized
        yDirection = orientation.columnDirection.normalized
        zDirection = orientation.normal
    }

    init(info: DICOMSeriesInfo) {
        self.init(orientation: info.orientation)
    }

    /// Patient-space offset for a displacement given in the volume's own
    /// millimeters along its index axes.
    func patientOffset(x: Double, y: Double, z: Double) -> Vector3 {
        Vector3(
            x: xDirection.x * x + yDirection.x * y + zDirection.x * z,
            y: xDirection.y * x + yDirection.y * y + zDirection.y * z,
            z: xDirection.z * x + yDirection.z * y + zDirection.z * z
        )
    }
}
