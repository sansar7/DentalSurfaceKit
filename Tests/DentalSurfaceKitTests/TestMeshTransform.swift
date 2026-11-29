// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation
@testable import DentalSurfaceKit

/// Test-only copy of Dental CBCT Studio's `EndodonticSmoothSurface.meshTransform`
/// (the app's Endo workspace is not part of this package). It places a
/// source-grid crop in the frame `SkullMeshBuilder` uses: millimetres from the
/// centre of the whole source volume, X along columns, Y along slices and Z
/// against rows. The origin is the source voxel of grid point (0, 0, 0).
enum TestMeshTransform {
    static func make(originX: Int, originY: Int, originZ: Int, volume: DICOMVolume) -> GridToMeshTransform {
        let spacing = volume.info.spacing
        return GridToMeshTransform(
            xAxis: SIMD3(spacing.column, 0, 0),
            yAxis: SIMD3(0, 0, -spacing.row),
            zAxis: SIMD3(0, spacing.slice, 0),
            origin: SIMD3(
                (Double(originX) - Double(volume.columns - 1) / 2) * spacing.column,
                (Double(originZ) - Double(volume.slices - 1) / 2) * spacing.slice,
                (Double(volume.rows - 1) / 2 - Double(originY)) * spacing.row
            )
        )
    }
}
