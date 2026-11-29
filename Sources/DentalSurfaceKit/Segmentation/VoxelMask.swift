// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// A bit-packed binary label over a voxel grid.
///
/// A segmentation of a full-field CBCT covers tens of millions of voxels. One
/// byte each would be another ninety megabytes beside the study itself, enough
/// to get a process terminated under memory pressure on iPhone or iPad; one bit
/// each is an eighth of that size, and the flood fill only asks whether a
/// voxel has been taken.
struct VoxelMask: Sendable, Equatable {
    let columns: Int
    let rows: Int
    let slices: Int

    private var words: [UInt64]
    /// Maintained alongside the packed words, so `count` answers for a
    /// full-volume mask without reducing millions of words.
    private var setBitCount: Int

    init(columns: Int, rows: Int, slices: Int) {
        let safeColumns = max(columns, 0)
        let safeRows = max(rows, 0)
        let safeSlices = max(slices, 0)
        let plane = safeColumns.multipliedReportingOverflow(by: safeRows)
        let volume = plane.partialValue.multipliedReportingOverflow(by: safeSlices)
        guard !plane.overflow, !volume.overflow else {
            self.columns = 0
            self.rows = 0
            self.slices = 0
            words = []
            setBitCount = 0
            return
        }
        self.columns = safeColumns
        self.rows = safeRows
        self.slices = safeSlices
        let bits = volume.partialValue
        words = [UInt64](repeating: 0, count: bits / 64 + (bits % 64 == 0 ? 0 : 1))
        setBitCount = 0
    }

    var voxelCount: Int { columns * rows * slices }

    var voxelsPerSlice: Int { columns * rows }

    @inline(__always)
    func linearIndex(x: Int, y: Int, z: Int) -> Int {
        (z * rows + y) * columns + x
    }

    @inline(__always)
    func contains(_ index: Int) -> Bool {
        guard index >= 0, index < voxelCount else { return false }
        return words[index >> 6] & (1 << UInt64(index & 63)) != 0
    }

    @inline(__always)
    func contains(x: Int, y: Int, z: Int) -> Bool {
        guard x >= 0, x < columns, y >= 0, y < rows, z >= 0, z < slices else { return false }
        return contains(linearIndex(x: x, y: y, z: z))
    }

    /// Sets a bit and reports whether it was newly set, so a flood fill can
    /// test and claim a voxel in one step.
    @inline(__always)
    mutating func insert(_ index: Int) -> Bool {
        guard index >= 0, index < voxelCount else { return false }
        let word = index >> 6
        let bit = UInt64(1) << UInt64(index & 63)
        guard words[word] & bit == 0 else { return false }
        words[word] |= bit
        setBitCount += 1
        return true
    }

    @inline(__always)
    mutating func remove(_ index: Int) {
        guard index >= 0, index < voxelCount else { return }
        let word = index >> 6
        let bit = UInt64(1) << UInt64(index & 63)
        guard words[word] & bit != 0 else { return }
        words[word] &= ~bit
        setBitCount -= 1
    }

    /// Total set bits in O(1). `insert` and `remove` are the only mutation
    /// points, so this stays exact while preserving Array copy-on-write.
    var count: Int { setBitCount }

    /// Equality that costs O(1) in the common cases: masks of different
    /// extents or populations differ at once, and two copies of one mask
    /// share their word storage, which Array equality accepts without a scan.
    /// Only equally populated masks with distinct storage compare their words.
    static func == (lhs: VoxelMask, rhs: VoxelMask) -> Bool {
        lhs.columns == rhs.columns && lhs.rows == rhs.rows && lhs.slices == rhs.slices
            && lhs.setBitCount == rhs.setBitCount && lhs.words == rhs.words
    }

    /// Visits only occupied indexes, in ascending order. The throwing closure
    /// lets long-running consumers propagate `CancellationError` without
    /// coupling this compact value type to a particular task or executor.
    func forEachSetIndex(_ body: (Int) throws -> Void) rethrows {
        let limit = voxelCount
        for (wordIndex, packedWord) in words.enumerated() {
            var remaining = packedWord
            while remaining != 0 {
                let bit = remaining.trailingZeroBitCount
                let index = wordIndex * UInt64.bitWidth + bit
                guard index < limit else { return }
                try body(index)
                remaining &= remaining - 1
            }
        }
    }

    /// Visits only the occupied indexes of one axial slice, in ascending
    /// order. The ragged ends of the slice are masked out of their words, so a
    /// slice that starts mid-word never reports its neighbour's voxels.
    func forEachSetIndex(inSlice z: Int, _ body: (Int) throws -> Void) rethrows {
        guard z >= 0, z < slices, columns > 0, rows > 0 else { return }
        let first = z * voxelsPerSlice
        let end = first + voxelsPerSlice
        guard first < end else { return }
        let firstWord = first >> 6
        let lastWord = (end - 1) >> 6
        for wordIndex in firstWord...lastWord {
            var remaining = words[wordIndex]
            if wordIndex == firstWord {
                remaining &= UInt64.max << UInt64(first & 63)
            }
            if wordIndex == lastWord, end & 63 != 0 {
                remaining &= (UInt64(1) << UInt64(end & 63)) - 1
            }
            while remaining != 0 {
                let index = wordIndex * UInt64.bitWidth + remaining.trailingZeroBitCount
                try body(index)
                remaining &= remaining - 1
            }
        }
    }

    /// Visits only occupied voxels, avoiding a dense scan of a sparse mask.
    /// Callers doing expensive work can check cancellation in `body` and throw.
    func forEachSetVoxel(_ body: (Int, Int, Int) throws -> Void) rethrows {
        let sliceSize = voxelsPerSlice
        guard columns > 0, rows > 0, sliceSize > 0 else { return }
        try forEachSetIndex { index in
            let z = index / sliceSize
            let withinSlice = index - z * sliceSize
            let y = withinSlice / columns
            let x = withinSlice - y * columns
            try body(x, y, z)
        }
    }

    /// Axis-aligned bounds of the set voxels, or nil when nothing is set.
    func bounds() -> VoxelBounds? {
        try? bounds(isCancelled: { false })
    }

    /// Finds bounds a packed word at a time. Dense jaw masks can contain tens
    /// of millions of set bits; expanding one coordinate per bit needlessly
    /// turns a cheap pre-mesh query into a long, uncancellable pass.
    func bounds(
        isCancelled: @Sendable () -> Bool
    ) throws -> VoxelBounds? {
        guard setBitCount > 0, columns > 0, rows > 0, slices > 0 else { return nil }
        var result: VoxelBounds?

        var visitedRows = 0
        for z in 0..<slices {
            for y in 0..<rows {
                if visitedRows.isMultiple(of: 1_024), isCancelled() {
                    throw CancellationError()
                }
                visitedRows += 1
                let rowStart = (z * rows + y) * columns
                let rowEnd = rowStart + columns
                let firstWordIndex = rowStart >> 6
                let lastWordIndex = (rowEnd - 1) >> 6

                func maskedWord(at wordIndex: Int) -> UInt64 {
                    var word = words[wordIndex]
                    if wordIndex == firstWordIndex {
                        word &= UInt64.max << UInt64(rowStart & 63)
                    }
                    if wordIndex == lastWordIndex {
                        let endBit = rowEnd & 63
                        if endBit != 0 {
                            word &= (UInt64(1) << UInt64(endBit)) - 1
                        }
                    }
                    return word
                }

                var firstIndex: Int?
                for wordIndex in firstWordIndex...lastWordIndex {
                    let word = maskedWord(at: wordIndex)
                    if word != 0 {
                        firstIndex = wordIndex * UInt64.bitWidth + word.trailingZeroBitCount
                        break
                    }
                }
                guard let firstIndex else { continue }

                var lastIndex = firstIndex
                for wordIndex in stride(
                    from: lastWordIndex,
                    through: firstWordIndex,
                    by: -1
                ) {
                    let word = maskedWord(at: wordIndex)
                    if word != 0 {
                        lastIndex = wordIndex * UInt64.bitWidth
                            + (UInt64.bitWidth - 1 - word.leadingZeroBitCount)
                        break
                    }
                }

                let minimumX = firstIndex - rowStart
                let maximumX = lastIndex - rowStart
                if var current = result {
                    current.expand(x: minimumX, y: y, z: z)
                    current.expand(x: maximumX, y: y, z: z)
                    result = current
                } else {
                    var initial = VoxelBounds(x: minimumX, y: y, z: z)
                    initial.expand(x: maximumX, y: y, z: z)
                    result = initial
                }
            }
        }
        return result
    }
}

/// Axis-aligned voxel bounds of a segmentation.
struct VoxelBounds: Hashable, Sendable {
    var minimumX: Int
    var minimumY: Int
    var minimumZ: Int
    var maximumX: Int
    var maximumY: Int
    var maximumZ: Int

    init(x: Int, y: Int, z: Int) {
        minimumX = x
        minimumY = y
        minimumZ = z
        maximumX = x
        maximumY = y
        maximumZ = z
    }

    mutating func expand(x: Int, y: Int, z: Int) {
        minimumX = Swift.min(minimumX, x)
        minimumY = Swift.min(minimumY, y)
        minimumZ = Swift.min(minimumZ, z)
        maximumX = Swift.max(maximumX, x)
        maximumY = Swift.max(maximumY, y)
        maximumZ = Swift.max(maximumZ, z)
    }
}
