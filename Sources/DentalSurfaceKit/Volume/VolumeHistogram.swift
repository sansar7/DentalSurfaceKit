// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// The distribution of stored values in a study, and the air threshold
/// derived from it.
///
/// CBCT grey values are not standardised: the same anatomy reads at different
/// numbers on different scanners, fields of view, and reconstruction kernels,
/// so a fixed Hounsfield threshold cannot be used to find air. The Smooth
/// surface's air guard therefore uses a threshold derived from the study's own
/// histogram.
///
/// Copied from Dental CBCT Studio's `VolumeHistogram.swift`; the bone
/// threshold and soft-tissue/bone contrast levels the app uses for its
/// threshold bone surface are left out.
struct VolumeHistogram: Sendable {
    /// Counts over the study's declared stored range (Bits Stored), folded
    /// into fixed-width bins. Pixel padding and its blend into the image are
    /// not counted (`PixelPadding.ExcludedValues`).
    let bins: [Int]
    let binWidth: Int
    let sampleCount: Int
    /// Modality value mapping of the stored values the bins index.
    private let valueSlope: Double
    private let valueIntercept: Double

    static let binCount = 1_024

    init(volume: DICOMVolume, stride sampleStride: Int = 2) {
        // The non-cancellable entry point remains useful for direct analysis
        // and tests. A false cancellation check cannot fail construction.
        self = Self.make(
            volume: volume,
            stride: sampleStride,
            shouldCancel: { false }
        )!
    }

    /// Builds a histogram, or returns nil once `shouldCancel` returns true.
    /// Checking once per sampled row keeps cancellation prompt without adding
    /// a branch to the per-voxel hot path.
    static func make(
        volume: DICOMVolume,
        stride sampleStride: Int = 2,
        shouldCancel: @Sendable () -> Bool
    ) -> VolumeHistogram? {
        let step = max(1, sampleStride)
        // Air and uniform tissue often place successive samples in the same
        // bin. Four independent banks remove that serial read/modify/write
        // dependency while retaining every sample in the original stride.
        // A last slot past the four banks collects excluded samples.
        let discard = Self.binCount * 4
        var partialBins = [Int](repeating: 0, count: discard + 1)
        // Bin over the declared stored range rather than all 16 bits, so an
        // 8- or 12-bit study is not folded into a handful of 64-value bins.
        let bitsStored = min(max(volume.info.bitsStored, 1), 16)
        let width = max(1, (1 << bitsStored) / Self.binCount)
        // The buffer is not bounds-checked; a value above its declared range
        // must land in the top bin rather than outside the bank.
        let lastBin = Self.binCount - 1
        let columnsPerRow = volume.columns > 0 ? (volume.columns - 1) / step + 1 : 0
        let groupedColumns = columnsPerRow - columnsPerRow % 4
        // Padding outside the reconstruction cylinder, and its blend into the
        // image, would otherwise form a class of their own. A padded study
        // bins through a table that sends those values to the discard slot.
        var paddedBins: [UInt16] = []
        if let excluded = volume.info.pixelPadding?.excludedValues {
            paddedBins = [UInt16](repeating: UInt16(discard), count: 1 << 16)
            paddedBins.withUnsafeMutableBufferPointer { table in
                for stored in max(excluded.lowerLimit, 0)...min(excluded.upperLimit, (1 << 16) - 1) {
                    table[stored] = UInt16(min(stored / width, lastBin))
                }
                for stored in excluded.padding { table[Int(stored)] = UInt16(discard) }
            }
        }
        var samples = 0
        var wasCancelled = false

        volume.withVoxels { voxels in
            paddedBins.withUnsafeBufferPointer { paddedBins in
                partialBins.withUnsafeMutableBufferPointer { destination in
                    histogramScan: for z in Swift.stride(from: 0, to: volume.slices, by: step) {
                        let sliceBase = z * volume.rows * volume.columns
                        for y in Swift.stride(from: 0, to: volume.rows, by: step) {
                            if shouldCancel() {
                                wasCancelled = true
                                break histogramScan
                            }
                            let rowBase = sliceBase + y * volume.columns
                            if !paddedBins.isEmpty {
                                for column in 0..<columnsPerRow {
                                    destination[Int(paddedBins[Int(voxels[rowBase + column * step])])] += 1
                                }
                                samples += columnsPerRow
                                continue
                            }
                            for column in Swift.stride(from: 0, to: groupedColumns, by: 4) {
                                let x = column * step
                                destination[min(Int(voxels[rowBase + x]) / width, lastBin)] += 1
                                destination[Self.binCount + min(Int(voxels[rowBase + x + step]) / width, lastBin)] += 1
                                destination[Self.binCount * 2 + min(Int(voxels[rowBase + x + step * 2]) / width, lastBin)] += 1
                                destination[Self.binCount * 3 + min(Int(voxels[rowBase + x + step * 3]) / width, lastBin)] += 1
                            }
                            for column in groupedColumns..<columnsPerRow {
                                let x = column * step
                                destination[min(Int(voxels[rowBase + x]) / width, lastBin)] += 1
                            }
                            samples += columnsPerRow
                        }
                    }
                }
            }
        }

        guard !wasCancelled else { return nil }
        samples -= partialBins[discard]
        var bins = [Int](repeating: 0, count: Self.binCount)
        for index in bins.indices {
            bins[index] = partialBins[index] + partialBins[Self.binCount + index]
                + partialBins[Self.binCount * 2 + index] + partialBins[Self.binCount * 3 + index]
        }
        return VolumeHistogram(
            bins: bins,
            binWidth: width,
            sampleCount: samples,
            valueSlope: volume.info.valueSlope,
            valueIntercept: volume.info.valueIntercept
        )
    }

    /// A histogram from counts already binned over the stored range.
    init(
        bins: [Int],
        binWidth: Int,
        sampleCount: Int,
        valueSlope: Double,
        valueIntercept: Double
    ) {
        precondition(bins.count == Self.binCount, "A histogram has exactly binCount bins")
        self.bins = bins
        self.binWidth = binWidth
        self.sampleCount = sampleCount
        self.valueSlope = valueSlope
        self.valueIntercept = valueIntercept
    }

    /// Modality value at the centre of a bin.
    func modalityValue(forBin bin: Int) -> Double {
        (Double(bin) + 0.5) * Double(binWidth) * valueSlope + valueIntercept
    }

    /// Otsu's threshold over the bins in `range` (clamped to the histogram):
    /// the split that minimises the variance within the two groups it makes.
    /// Returns the modality value at the centre of the lower group's last bin,
    /// taking the middle split when several are equally good. Nil when the
    /// range has fewer than two bins, holds no samples, or has every sample in
    /// one bin.
    func otsuThreshold(in range: ClosedRange<Int>) -> Double? {
        let low = max(range.lowerBound, 0)
        let high = min(range.upperBound, Self.binCount - 1)
        guard low < high else { return nil }

        var total = 0.0
        var weightedTotal = 0.0
        for bin in low...high {
            let count = Double(bins[bin])
            total += count
            weightedTotal += count * Double(bin)
        }
        guard total > 0 else { return nil }

        var backgroundWeight = 0.0
        var backgroundSum = 0.0
        var bestVariance = -1.0
        // Two populations with nothing between them make every split across the
        // gap equally good, and taking the first of them puts the threshold on
        // the shoulder of the lower peak rather than between the two. The run
        // of equal-best bins is tracked so the threshold lands in the middle of
        // the gap instead.
        var firstBest = low
        var lastBest = low

        for bin in low..<high {
            let count = Double(bins[bin])
            backgroundWeight += count
            backgroundSum += count * Double(bin)
            let foregroundWeight = total - backgroundWeight
            guard backgroundWeight > 0, foregroundWeight > 0 else { continue }

            let backgroundMean = backgroundSum / backgroundWeight
            let foregroundMean = (weightedTotal - backgroundSum) / foregroundWeight
            let difference = backgroundMean - foregroundMean
            let variance = backgroundWeight * foregroundWeight * difference * difference
            if variance > bestVariance * (1 + 1e-9) {
                bestVariance = variance
                firstBest = bin
                lastBest = bin
            } else if variance >= bestVariance * (1 - 1e-9) {
                lastBest = bin
            }
        }

        guard bestVariance > 0 else { return nil }
        return modalityValue(forBin: (firstBest + lastBest) / 2)
    }

    /// Where air stops and tissue begins, in this study's own values.
    ///
    /// A head CBCT has two overwhelming populations — the air around and inside
    /// the patient, and the tissue of the patient — so one Otsu split over the
    /// whole histogram lands between them. The Smooth surface's air guard
    /// uses this split so the jaw closing never adds voxels in air.
    func airThreshold(info: DICOMSeriesInfo) -> Double {
        let split = otsuThreshold(in: 0...(Self.binCount - 1)) ?? Self.windowAirThreshold(info: info)
        return min(max(split, info.valueMinimum), info.valueMaximum)
    }

    /// The air level read from the study's display window alone, for when the
    /// histogram has no split.
    private static func windowAirThreshold(info: DICOMSeriesInfo) -> Double {
        info.defaultWindowCenter - info.defaultWindowWidth * 0.24
    }
}
