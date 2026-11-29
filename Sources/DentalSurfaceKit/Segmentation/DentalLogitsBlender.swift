// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// nnU-Net v2 sliding-window blending for the logits-v1 DentalSegmentator
/// package (`nnUNetPredictor.predict_sliding_window_return_logits`).
///
/// Every overlapping tile contributes its class logits weighted by nnU-Net's
/// Gaussian importance map (sigma = patch / 8 per tensor axis, peak 10, stored
/// in Float16 with zeros raised to the smallest nonzero value). The argmax of
/// the weighted sum is the label, so no tile owns a region and tile borders
/// leave no seams. The weighted sum divided by the summed Gaussian is
/// nnU-Net's blended logit; its top-two difference is kept as a soft margin
/// for sub-voxel surface placement.
///
/// Memory stays bounded by streaming: tiles run with one canonical axis
/// outermost, and a Float16 ring one patch wide along that axis accumulates
/// them. After the last tile of each row along that axis, every coordinate no
/// later tile reaches is finalized (argmax, runner-up, margin) and its ring
/// slots are cleared for reuse. Float16 accumulation matches nnU-Net's own
/// half-precision accumulators.
///
/// Canonical axes are superior, anterior and patient-right. Tensor axes are the
/// checkpoint's posterior, superior and left, exactly as
/// `DentalSegmentatorEngine.populateTileInput` lays out the input:
/// tensor (t0, t1, t2) = (patch anterior - 1 - local anterior, local superior,
/// patch right - 1 - local right).
///
/// Not Sendable: one inference loop owns an instance and its ring buffer.
final class DentalLogitsBlender {
    static let gaussianSigmaScale = 1.0 / 8.0
    static let gaussianValueScalingFactor = 10.0

    /// Tiling and streaming layout for one model grid.
    struct Plan: Equatable, Sendable {
        struct Tile: Equatable, Sendable {
            /// Canonical start (superior, anterior, right).
            let start: [Int]
            /// After this tile, finalize stream-axis coordinates below this value.
            let finalizesBelow: Int?
        }

        /// Canonical grid lengths and patch (superior, anterior, right).
        let lengths: [Int]
        let patch: [Int]
        /// Canonical tile starts per axis from `DentalSegmentatorEngine.tileStarts`:
        /// half-patch steps plus a last tile flush with the grid's far edge, or
        /// one tile at 0 when the axis fits in a patch.
        let starts: [[Int]]
        let streamAxis: Int
        /// Ring extent along the stream axis; the other axes are complete.
        let ringExtent: Int

        init?(lengths: [Int], patch: [Int]) {
            guard lengths.count == 3, patch.count == 3,
                  lengths.allSatisfy({ $0 > 0 }), patch.allSatisfy({ $0 > 0 }) else { return nil }
            self.lengths = lengths
            self.patch = patch
            starts = (0..<3).map { DentalSegmentatorEngine.tileStarts(length: lengths[$0], patch: patch[$0]) }
            streamAxis = Self.streamAxis(lengths: lengths, patch: patch)
            ringExtent = min(patch[streamAxis], lengths[streamAxis])
            guard ringVoxelCount > 0 else { return nil }
        }

        /// Checkpoint tensor shape (posterior, superior, left) of one tile.
        var tensor: [Int] { [patch[1], patch[0], patch[2]] }

        var tileCount: Int { starts.reduce(1) { $0 * $1.count } }

        var ringLengths: [Int] {
            var result = lengths
            result[streamAxis] = ringExtent
            return result
        }

        /// Voxels held by the ring, or 0 if the product overflows.
        var ringVoxelCount: Int {
            var product = 1
            for length in ringLengths {
                let next = product.multipliedReportingOverflow(by: length)
                if next.overflow { return 0 }
                product = next.partialValue
            }
            return product
        }

        /// The axis whose one-patch-wide ring is smallest. Ties keep the
        /// lower axis so the choice is deterministic.
        static func streamAxis(lengths: [Int], patch: [Int]) -> Int {
            var best = 0
            var bestVoxels = Double.infinity
            for axis in 0..<3 {
                var voxels = Double(min(patch[axis], lengths[axis]))
                for other in 0..<3 where other != axis { voxels *= Double(lengths[other]) }
                if voxels < bestVoxels {
                    best = axis
                    bestVoxels = voxels
                }
            }
            return best
        }

        /// Processing order: stream axis outermost, then the remaining axes in
        /// canonical order. The last tile of each stream row carries the
        /// boundary below which no later tile writes.
        var tiles: [Tile] {
            let inner = (0..<3).filter { $0 != streamAxis }
            var result: [Tile] = []
            result.reserveCapacity(tileCount)
            let outerStarts = starts[streamAxis]
            for (outerIndex, outerStart) in outerStarts.enumerated() {
                for (firstIndex, firstStart) in starts[inner[0]].enumerated() {
                    for (secondIndex, secondStart) in starts[inner[1]].enumerated() {
                        var start = [0, 0, 0]
                        start[streamAxis] = outerStart
                        start[inner[0]] = firstStart
                        start[inner[1]] = secondStart
                        let isRowEnd = firstIndex == starts[inner[0]].count - 1
                            && secondIndex == starts[inner[1]].count - 1
                        let boundary = outerIndex + 1 < outerStarts.count
                            ? outerStarts[outerIndex + 1]
                            : lengths[streamAxis]
                        result.append(Tile(start: start, finalizesBelow: isRowEnd ? boundary : nil))
                    }
                }
            }
            return result
        }
    }

    let plan: Plan
    let classCount: Int
    /// Gaussian importance map in tensor layout (t0, t1, t2).
    let gaussian: [Float16]
    /// Output label for each checkpoint class.
    private let labelMap: [UInt8]
    private let ring: UnsafeMutablePointer<Float16>
    private let ringCount: Int
    private let ringMaps: [[Int]]
    /// For each canonical axis and coordinate, the in-tile offset of every
    /// tile covering it. Summing the Gaussian over these gives each voxel's
    /// exact accumulated weight without storing a weight volume.
    private let coverOffsets: [[[Int]]]
    /// The largest Gaussian value along each tensor line (t0, t1), and the
    /// most tiles covering any patient-right coordinate: together they bound
    /// a voxel's summed weight without summing it (see `finalize`).
    private let lineMaxima: [Float]
    private let maximumRightCover: Int
    private(set) var finalizedBelow = 0

    init(plan: Plan, classCount: Int = DentalModelInfo.classCount, labelMap: [UInt8]? = nil) {
        precondition(classCount >= 2 && classCount <= 8)
        self.plan = plan
        self.classCount = classCount
        self.labelMap = labelMap ?? (0..<classCount).map(UInt8.init)
        precondition(self.labelMap.count == classCount)
        gaussian = Self.nnUNetGaussian(tensor: plan.tensor)
        ringCount = plan.ringVoxelCount * classCount
        ring = .allocate(capacity: ringCount)
        ring.initialize(repeating: 0, count: ringCount)
        ringMaps = (0..<3).map { axis in
            (0..<plan.lengths[axis]).map { axis == plan.streamAxis ? $0 % plan.ringExtent : $0 }
        }
        coverOffsets = (0..<3).map { axis in
            (0..<plan.lengths[axis]).map { coordinate in
                plan.starts[axis].compactMap { start in
                    let local = coordinate - start
                    return local >= 0 && local < plan.patch[axis] ? local : nil
                }
            }
        }
        let tensor = plan.tensor
        var maxima = [Float](repeating: 0, count: tensor[0] * tensor[1])
        for line in maxima.indices {
            for t2 in 0..<tensor[2] { maxima[line] = max(maxima[line], Float(gaussian[line * tensor[2] + t2])) }
        }
        lineMaxima = maxima
        maximumRightCover = coverOffsets[2].map(\.count).max() ?? 0
    }

    deinit {
        ring.deinitialize(count: ringCount)
        ring.deallocate()
    }

    /// nnU-Net `compute_gaussian(tile, sigma_scale=1/8, value_scaling_factor=10,
    /// dtype=float16)`: scipy's Gaussian filter of a centred delta (centre i // 2,
    /// truncated at int(4 sigma + 0.5)), scaled so the peak is 10, cast to Float16,
    /// and zeros replaced by the smallest nonzero value. Tensor layout.
    static func nnUNetGaussian(tensor: [Int]) -> [Float16] {
        precondition(tensor.count == 3 && tensor.allSatisfy { $0 > 0 })
        let factors: [[Double]] = (0..<3).map { axis in
            let centre = tensor[axis] / 2
            let sigma = Double(tensor[axis]) * gaussianSigmaScale
            let radius = Int(4 * sigma + 0.5)
            return (0..<tensor[axis]).map { index in
                let distance = index - centre
                guard abs(distance) <= radius else { return 0 }
                return exp(-0.5 * Double(distance * distance) / (sigma * sigma))
            }
        }
        var values = [Float16](repeating: 0, count: tensor[0] * tensor[1] * tensor[2])
        var smallestNonzero = Float16.greatestFiniteMagnitude
        var index = 0
        for t0 in 0..<tensor[0] {
            for t1 in 0..<tensor[1] {
                let partial = gaussianValueScalingFactor * factors[0][t0] * factors[1][t1]
                for t2 in 0..<tensor[2] {
                    let value = Float16(partial * factors[2][t2])
                    values[index] = value
                    if value > 0 { smallestNonzero = min(smallestNonzero, value) }
                    index += 1
                }
            }
        }
        for position in values.indices where values[position] == 0 { values[position] = smallestNonzero }
        return values
    }

    /// Adds one tile of logits. `strides` are the class stride and the three
    /// tensor-axis strides in elements; padded Core ML strides are honoured.
    func add(logits: UnsafePointer<Float16>, strides: [Int], tileStart: [Int]) {
        precondition(strides.count == 4 && tileStart.count == 3)
        let tensor = plan.tensor
        let t0Count = tensor[0], t1Count = tensor[1], t2Count = tensor[2]
        let classStride = strides[0], s0 = strides[1], s1 = strides[2], s2 = strides[3]
        let lengths = plan.lengths
        let ringAnterior = plan.ringLengths[1], ringRight = plan.ringLengths[2]
        let classes = classCount
        // Tensor t2 runs from the patch's right edge leftwards; skip padding
        // beyond the grid's right edge.
        let firstT2 = max(0, t2Count - (lengths[2] - tileStart[2]))
        guard firstT2 < t2Count else { return }
        gaussian.withUnsafeBufferPointer { gaussianBuffer in
        ringMaps[0].withUnsafeBufferPointer { superiorMap in
        ringMaps[1].withUnsafeBufferPointer { anteriorMap in
        ringMaps[2].withUnsafeBufferPointer { rightMap in
            let ring = self.ring
            for t0 in 0..<t0Count {
                let anterior = tileStart[1] + t0Count - 1 - t0
                guard anterior < lengths[1] else { continue }
                let ringAnteriorIndex = anteriorMap[anterior]
                for t1 in 0..<t1Count {
                    let superior = tileStart[0] + t1
                    guard superior < lengths[0] else { break }
                    let ringRow = (superiorMap[superior] * ringAnterior + ringAnteriorIndex) * ringRight
                    let gaussianRow = (t0 * t1Count + t1) * t2Count
                    let sourceRow = t0 * s0 + t1 * s1
                    for t2 in firstT2..<t2Count {
                        let right = tileStart[2] + t2Count - 1 - t2
                        let base = (ringRow + rightMap[right]) * classes
                        let weight = Float(gaussianBuffer[gaussianRow + t2])
                        let source = sourceRow + t2 * s2
                        for channel in 0..<classes {
                            let value = Float(logits[channel * classStride + source])
                            ring[base + channel] = Float16(Float(ring[base + channel]) + weight * value)
                        }
                    }
                }
            }
        }}}}
    }

    /// Finalizes every stream-axis coordinate in [finalizedBelow, upper): writes
    /// the mapped argmax label (first maximum wins, as torch.argmax), records a
    /// soft margin when the blended top-two difference is below saturation,
    /// and clears the ring slots. Throws on a non-finite accumulated logit.
    func finalize(
        below upper: Int,
        labels: UnsafeMutableBufferPointer<UInt8>,
        margins: inout DentalSoftMarginsBuilder,
        isCancelled: @escaping @Sendable () -> Bool = { false }
    ) throws {
        let lengths = plan.lengths
        let axis = plan.streamAxis
        let bound = min(max(upper, finalizedBelow), lengths[axis])
        guard bound > finalizedBelow else { return }
        guard labels.count == lengths[0] * lengths[1] * lengths[2] else {
            throw DentalSegmentationError.invalidLabelVolume
        }
        var ranges = lengths.map { 0..<$0 }
        ranges[axis] = finalizedBelow..<bound
        let tensor = plan.tensor
        let t0Count = tensor[0], t1Count = tensor[1], t2Count = tensor[2]
        let ringAnterior = plan.ringLengths[1], ringRight = plan.ringLengths[2]
        let classes = classCount
        let saturation = DentalSoftMargins.saturationLogit
        var rowBases: [Int] = []
        rowBases.reserveCapacity(16)
        var rowBounds: [Float] = []
        rowBounds.reserveCapacity(maximumRightCover)
        var values = [Float](repeating: 0, count: classes)
        try gaussian.withUnsafeBufferPointer { gaussianBuffer in
            let ring = self.ring
            for superior in ranges[0] {
                if Task.isCancelled || isCancelled() { throw CancellationError() }
                let ringSuperior = ringMaps[0][superior]
                let superiorCover = coverOffsets[0][superior]
                for anterior in ranges[1] {
                    let ringRow = (ringSuperior * ringAnterior + ringMaps[1][anterior]) * ringRight
                    let globalRow = (superior * lengths[1] + anterior) * lengths[2]
                    rowBases.removeAll(keepingCapacity: true)
                    for localAnterior in coverOffsets[1][anterior] {
                        let t0 = t0Count - 1 - localAnterior
                        for localSuperior in superiorCover {
                            rowBases.append((t0 * t1Count + localSuperior) * t2Count + t2Count - 1)
                        }
                    }
                    // rowBounds[k - 1] is the weight sum below for a voxel
                    // with k covering tiles along patient-right, with every
                    // Gaussian value raised to its line's largest and added in
                    // the same order. Float addition and the multiplication by
                    // `saturation` never decrease when an operand grows, so no
                    // voxel's weight or saturation threshold exceeds them.
                    rowBounds.removeAll(keepingCapacity: true)
                    var weightBound: Float = 0
                    for _ in 0..<maximumRightCover {
                        for rowBase in rowBases { weightBound += lineMaxima[rowBase / t2Count] }
                        rowBounds.append(weightBound)
                    }
                    for right in ranges[2] {
                        let base = (ringRow + ringMaps[2][right]) * classes
                        var best = 0
                        var second = -1
                        for channel in 0..<classes {
                            let value = Float(ring[base + channel])
                            guard value.isFinite else { throw DentalSegmentationError.invalidLabelVolume }
                            values[channel] = value
                            ring[base + channel] = 0
                            guard channel > 0 else { continue }
                            if value > values[best] {
                                second = best
                                best = channel
                            } else if second < 0 || value > values[second] {
                                second = channel
                            }
                        }
                        let index = globalRow + right
                        labels[index] = labelMap[best]
                        let difference = values[best] - values[second]
                        // A difference at or above the bound's threshold is
                        // saturated whatever the weight: no margin.
                        let rightCover = coverOffsets[2][right]
                        if rightCover.isEmpty || difference >= saturation * rowBounds[rightCover.count - 1] {
                            continue
                        }
                        // The weight is the sum of the Gaussian over every tile
                        // covering this voxel.
                        var weight: Float = 0
                        for localRight in rightCover {
                            for rowBase in rowBases {
                                weight += Float(gaussianBuffer[rowBase - localRight])
                            }
                        }
                        if weight > 0, difference < saturation * weight {
                            margins.record(index: index, winner: best, runnerUp: second, logitMargin: difference / weight)
                        }
                    }
                }
            }
        }
        finalizedBelow = bound
    }
}
