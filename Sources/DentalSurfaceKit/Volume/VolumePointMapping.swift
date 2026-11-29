// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// Moving a point between voxel indices and the volume's millimetre frame.
///
/// Segmentations run in the volume's millimetre frame and are mapped back
/// onto source voxels, so both directions are kept in one place. Copied from
/// Dental CBCT Studio's `VolumePointMapping.swift`; the viewer's slice and
/// panorama projections are left out.
extension DICOMVolume {
    /// Millimeter position for a continuous voxel index position.
    func millimeters(x: Double, y: Double, z: Double) -> Vector3 {
        Vector3(
            x: x * info.spacing.column,
            y: y * info.spacing.row,
            z: z * info.spacing.slice
        )
    }

    /// Continuous voxel index position for a millimeter point.
    func voxelPosition(millimeters point: Vector3) -> (x: Double, y: Double, z: Double) {
        (
            x: point.x / max(info.spacing.column, .leastNormalMagnitude),
            y: point.y / max(info.spacing.row, .leastNormalMagnitude),
            z: point.z / max(info.spacing.slice, .leastNormalMagnitude)
        )
    }
}

/// Vector arithmetic used by the segmentation and export code.
///
/// `Vector3` carries dot, cross, and normalization already; writing these
/// out component by component would bury the geometry being computed.
extension Vector3 {
    static func + (lhs: Vector3, rhs: Vector3) -> Vector3 {
        Vector3(x: lhs.x + rhs.x, y: lhs.y + rhs.y, z: lhs.z + rhs.z)
    }

    static func - (lhs: Vector3, rhs: Vector3) -> Vector3 {
        Vector3(x: lhs.x - rhs.x, y: lhs.y - rhs.y, z: lhs.z - rhs.z)
    }

    static func * (lhs: Vector3, rhs: Double) -> Vector3 {
        Vector3(x: lhs.x * rhs, y: lhs.y * rhs, z: lhs.z * rhs)
    }

    static func * (lhs: Double, rhs: Vector3) -> Vector3 {
        rhs * lhs
    }
}
