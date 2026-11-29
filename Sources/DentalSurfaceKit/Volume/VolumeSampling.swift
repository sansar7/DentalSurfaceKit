// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// Trilinear sampling of stored voxel values.
///
/// Interpolating stored values and applying the affine modality map afterwards
/// is equivalent — the map is affine — and keeps the inner loop in single
/// precision. It feeds the model-grid resampling; surface building samples
/// CT gradients and edge profiles through it too.
struct VoxelSampler: Sendable {
    /// An interpolation coordinate whose bounds and integer conversion have
    /// already been checked. Regular resampling grids reuse these per axis.
    struct AxisSample: Sendable {
        let lower: Int
        let upper: Int
        let fraction: Float

        @inline(__always)
        init?(coordinate: Double, count: Int) {
            guard coordinate >= 0, coordinate <= Double(count - 1) else { return nil }
            self.init(validatedCoordinate: coordinate, count: count)
        }

        @inline(__always)
        fileprivate init(validatedCoordinate coordinate: Double, count: Int) {
            let lower = Int(coordinate)
            self.lower = lower
            self.upper = min(lower + 1, count - 1)
            self.fraction = Float(coordinate - Double(lower))
        }
    }

    let columns: Int
    let rows: Int
    let slices: Int
    let inverseSpacingColumn: Double
    let inverseSpacingRow: Double
    let inverseSpacingSlice: Double
    let slope: Float
    let intercept: Float

    init(volume: DICOMVolume) {
        columns = volume.columns
        rows = volume.rows
        slices = volume.slices
        inverseSpacingColumn = 1 / volume.info.spacing.column
        inverseSpacingRow = 1 / volume.info.spacing.row
        inverseSpacingSlice = 1 / volume.info.spacing.slice
        slope = Float(volume.info.valueSlope)
        intercept = Float(volume.info.valueIntercept)
    }

    /// Samples at a position in millimeters within the volume's own frame.
    @inline(__always)
    func storedValue(
        voxels: UnsafePointer<UInt16>,
        millimeterX: Double,
        millimeterY: Double,
        millimeterZ: Double
    ) -> Float? {
        storedValue(
            voxels: voxels,
            x: millimeterX * inverseSpacingColumn,
            y: millimeterY * inverseSpacingRow,
            z: millimeterZ * inverseSpacingSlice
        )
    }

    @inline(__always)
    func storedValue(
        voxels: UnsafePointer<UInt16>,
        x: Double,
        y: Double,
        z: Double
    ) -> Float? {
        guard x >= 0, y >= 0, z >= 0,
              x <= Double(columns - 1),
              y <= Double(rows - 1),
              z <= Double(slices - 1) else {
            return nil
        }

        // The guard above keeps the original joint early-out for arbitrary
        // samples; AxisSample also permits regular-grid callers to reuse the
        // exact same interpolation with precomputed coordinates.
        return storedValue(
            voxels: voxels,
            x: AxisSample(validatedCoordinate: x, count: columns),
            y: AxisSample(validatedCoordinate: y, count: rows),
            z: AxisSample(validatedCoordinate: z, count: slices)
        )
    }

    @inline(__always)
    func storedValue(
        voxels: UnsafePointer<UInt16>,
        x: AxisSample,
        y: AxisSample,
        z: AxisSample
    ) -> Float {
        let x0 = x.lower
        let x1 = x.upper
        let y0 = y.lower
        let y1 = y.upper
        let z0 = z.lower
        let z1 = z.upper
        let dx = x.fraction
        let dy = y.fraction
        let dz = z.fraction

        let plane0 = z0 * rows
        let plane1 = z1 * rows
        let row00 = (plane0 + y0) * columns
        let row01 = (plane0 + y1) * columns
        let row10 = (plane1 + y0) * columns
        let row11 = (plane1 + y1) * columns

        let c00 = Float(voxels[row00 + x0]) + (Float(voxels[row00 + x1]) - Float(voxels[row00 + x0])) * dx
        let c01 = Float(voxels[row01 + x0]) + (Float(voxels[row01 + x1]) - Float(voxels[row01 + x0])) * dx
        let c10 = Float(voxels[row10 + x0]) + (Float(voxels[row10 + x1]) - Float(voxels[row10 + x0])) * dx
        let c11 = Float(voxels[row11 + x0]) + (Float(voxels[row11 + x1]) - Float(voxels[row11 + x0])) * dx

        let lower = c00 + (c01 - c00) * dy
        let upper = c10 + (c11 - c10) * dy
        return lower + (upper - lower) * dz
    }
}
