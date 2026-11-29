// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// Resolves a study's `PixelPadding` at import: from its declared padding
/// values, or, when it declares none, by detecting a constant that fills the
/// region outside the reconstruction cylinder.
///
/// Detection is deliberately narrow. The candidate is the study's lowest
/// modality value. It must hold nearly every voxel outside the cylinder
/// inscribed in the slice grid and sit well below the image, as the −6,266
/// fill of some converted exports does, and be essentially absent well
/// inside the cylinder. A scanner that fills the outside with its air value,
/// even one that clamps its air to that value, keeps all of its statistics.
enum PixelPaddingDetector {
    /// Share of the sampled voxels outside the inscribed cylinder that must
    /// hold the candidate.
    static let minimumCornerShare = 0.9
    /// Corner samples start this far out, as a multiple of the inscribed
    /// radius, so a reconstruction that just reaches the grid edge is not
    /// counted.
    static let cornerRadius = 1.05
    /// Inside this multiple of the inscribed radius, padding must hold no
    /// more than `maximumInteriorShare` of the samples on the median sampled
    /// slice. Clamped air that shares the outside value fails this; end
    /// slices that are wholly padding do not move the median.
    static let interiorRadius = 0.9
    static let maximumInteriorShare = 0.005
    /// The candidate must lie beyond the image's edge by at least this
    /// multiple of the spread from that edge to the image's median.
    static let minimumGapToSpread = 0.5
    /// The census samples a regular grid of about this many voxels. That
    /// keeps import fast in unoptimised builds and on large fields of view;
    /// the image edge is a quantile, which a sample estimates well.
    static let censusSampleBudget = 1_000_000

    static func resolve(
        voxels: UnsafePointer<UInt16>,
        columns: Int,
        rows: Int,
        slices: Int,
        storedRange: ClosedRange<UInt16>,
        valueSlope: Double,
        declared: ClosedRange<UInt16>?,
        isCancelled: @Sendable () -> Bool
    ) -> PixelPadding? {
        guard columns > 2, rows > 2, slices > 0 else { return nil }
        let ascending = valueSlope >= 0
        let values: ClosedRange<UInt16>
        if let declared {
            // A declared value that no voxel can hold changes nothing.
            guard declared.overlaps(storedRange) else { return nil }
            values = declared
        } else {
            let candidate = ascending ? storedRange.lowerBound : storedRange.upperBound
            guard storedRange.lowerBound < storedRange.upperBound,
                  cornersHold(candidate, voxels: voxels, columns: columns, rows: rows, slices: slices),
                  interiorIsFree(of: candidate, voxels: voxels, columns: columns, rows: rows, slices: slices) else {
                return nil
            }
            values = candidate...candidate
        }

        guard let census = census(values, voxels: voxels, columns: columns, rows: rows, slices: slices,
                                  isCancelled: isCancelled),
              census.padded > 0,
              let interiorLow = census.counts.firstIndex(where: { $0 > 0 }),
              let interiorHigh = census.counts.lastIndex(where: { $0 > 0 }) else { return nil }

        // The image range: the study's values, moved in on the padding's
        // side to where one in a thousand interior samples lie beyond.
        let image: ClosedRange<Int>
        if Int(values.upperBound) < interiorLow {
            let edge = census.value(at: PixelPadding.edgeQuantile, from: interiorLow, through: interiorHigh)
            image = edge...max(edge, Int(storedRange.upperBound))
        } else if Int(values.lowerBound) > interiorHigh {
            let edge = census.value(at: PixelPadding.edgeQuantile, from: interiorHigh, through: interiorLow)
            image = min(edge, Int(storedRange.lowerBound))...edge
        } else {
            image = interiorLow...interiorHigh
        }

        if declared == nil {
            // In modality order the candidate lies below the image, so the
            // edge on its side is the image's lowest value.
            let edge = ascending ? image.lowerBound : image.upperBound
            let median = census.value(at: 0.5, from: ascending ? interiorLow : interiorHigh,
                                      through: ascending ? interiorHigh : interiorLow)
            let gap = abs(edge - Int(values.lowerBound))
            let spread = abs(median - edge)
            guard gap > 0, Double(gap) >= minimumGapToSpread * Double(spread) else { return nil }
        }

        let sampled = Double(census.padded + census.rim + census.interior)
        return PixelPadding(
            storedValues: values,
            source: declared == nil ? .detected : .declared,
            imageStoredValues: UInt16(image.lowerBound)...UInt16(image.upperBound),
            paddedFraction: Double(census.padded) / sampled,
            rimFraction: Double(census.rim) / sampled
        )
    }

    /// Whether `candidate` fills nearly all of a sparse sample of the voxels
    /// outside the cylinder inscribed in the slice grid.
    static func cornersHold(
        _ candidate: UInt16, voxels: UnsafePointer<UInt16>, columns: Int, rows: Int, slices: Int
    ) -> Bool {
        let step = max(1, min(columns, rows) / 64)
        let sliceStep = max(1, slices / 16)
        let centreX = Double(columns - 1) / 2
        let centreY = Double(rows - 1) / 2
        let limit = cornerRadius * cornerRadius
        var sampled = 0
        var matched = 0
        for z in stride(from: sliceStep / 2, to: slices, by: sliceStep) {
            for y in stride(from: 0, to: rows, by: step) {
                let dy = (Double(y) - centreY) / (Double(rows) / 2)
                for x in stride(from: 0, to: columns, by: step) {
                    let dx = (Double(x) - centreX) / (Double(columns) / 2)
                    guard dx * dx + dy * dy > limit else { continue }
                    sampled += 1
                    if voxels[(z * rows + y) * columns + x] == candidate { matched += 1 }
                }
            }
        }
        return sampled > 0 && Double(matched) >= minimumCornerShare * Double(sampled)
    }

    /// Whether `candidate` is essentially absent well inside the inscribed
    /// cylinder on the median sampled slice.
    static func interiorIsFree(
        of candidate: UInt16, voxels: UnsafePointer<UInt16>, columns: Int, rows: Int, slices: Int
    ) -> Bool {
        let step = max(1, min(columns, rows) / 64)
        let sliceStep = max(1, slices / 16)
        let centreX = Double(columns - 1) / 2
        let centreY = Double(rows - 1) / 2
        let limit = interiorRadius * interiorRadius
        var shares: [Double] = []
        for z in stride(from: sliceStep / 2, to: slices, by: sliceStep) {
            var sampled = 0
            var matched = 0
            for y in stride(from: 0, to: rows, by: step) {
                let dy = (Double(y) - centreY) / (Double(rows) / 2)
                for x in stride(from: 0, to: columns, by: step) {
                    let dx = (Double(x) - centreX) / (Double(columns) / 2)
                    guard dx * dx + dy * dy <= limit else { continue }
                    sampled += 1
                    if voxels[(z * rows + y) * columns + x] == candidate { matched += 1 }
                }
            }
            if sampled > 0 { shares.append(Double(matched) / Double(sampled)) }
        }
        guard !shares.isEmpty else { return true }
        shares.sort()
        return shares[shares.count / 2] <= maximumInteriorShare
    }

    private struct Census: Sendable {
        var padded = 0
        var rim = 0
        var interior = 0
        /// Interior samples per stored value.
        var counts: [Int]

        /// The stored value at `fraction` of the interior samples, walking
        /// from `start` toward `end`.
        func value(at fraction: Double, from start: Int, through end: Int) -> Int {
            let threshold = Int(fraction * Double(interior))
            var running = 0
            for stored in stride(from: start, through: end, by: start <= end ? 1 : -1) {
                running += counts[stored]
                if running > threshold { return stored }
            }
            return end
        }
    }

    /// A regular grid of voxels, sorted into padding, the rim around it and
    /// the interior.
    private static func census(
        _ values: ClosedRange<UInt16>,
        voxels: UnsafePointer<UInt16>, columns: Int, rows: Int, slices: Int,
        isCancelled: @Sendable () -> Bool
    ) -> Census? {
        let reduction = Double(columns) * Double(rows) * Double(slices) / Double(censusSampleBudget)
        let step = max(1, Int(cbrt(reduction).rounded(.up)))
        let stepZ = max(1, Int((reduction / Double(step * step)).rounded(.up)))
        let sampledSlices = (slices + stepZ - 1) / stepZ
        let plane = columns * rows
        let parallelism = SegmentSolidPreparation.Parallelism.automatic
        nonisolated(unsafe) let source = voxels
        let result = parallelism.reduceOverChunks(
            sampledSlices, minimumChunk: max(1, sampledSlices / parallelism.workers),
            initial: Census(counts: []),
            combine: { lhs, rhs in
                guard !lhs.counts.isEmpty else { return rhs }
                guard !rhs.counts.isEmpty else { return lhs }
                return Census(padded: lhs.padded + rhs.padded, rim: lhs.rim + rhs.rim,
                              interior: lhs.interior + rhs.interior,
                              counts: zip(lhs.counts, rhs.counts).map { $0 + $1 })
            }
        ) { range -> Census in
            var padded = 0
            var rim = 0
            var interior = 0
            var counts = [Int](repeating: 0, count: 65_536)
            counts.withUnsafeMutableBufferPointer { bins in
                for sampledSlice in range {
                    if isCancelled() { return }
                    let slice = source + sampledSlice * stepZ * plane
                    for y in stride(from: 0, to: rows, by: step) {
                        let row = slice + y * columns
                        for x in stride(from: 0, to: columns, by: step) {
                            let value = row[x]
                            if PixelPadding.contains(values, value) {
                                padded += 1
                            } else if PixelPadding.isPaddingOrRim(values, slice: slice, x: x, y: y,
                                                                  columns: columns, rows: rows) {
                                rim += 1
                            } else {
                                bins[Int(value)] += 1
                                interior += 1
                            }
                        }
                    }
                }
            }
            return Census(padded: padded, rim: rim, interior: interior, counts: counts)
        }
        return isCancelled() ? nil : result
    }
}
