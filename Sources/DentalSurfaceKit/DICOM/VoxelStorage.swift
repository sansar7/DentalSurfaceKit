// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// Owns a study's voxel buffer.
///
/// A full-field-of-view CBCT runs from roughly 180 MB to over half a gigabyte.
/// Held as a Swift array, the buffer becomes dirty anonymous memory that
/// cannot be reclaimed, and the process may be ended under memory pressure.
/// Large volumes are therefore written into a scratch file and mapped shared,
/// so the kernel can evict clean pages under pressure and fault them back on
/// demand. Small volumes stay on the heap, where the indirection would only
/// cost.
final class VoxelStorage: @unchecked Sendable {
    enum AllocationError: LocalizedError {
        case temporaryStorageUnavailable

        var errorDescription: String? {
            String(localized: "Temporary storage could not be reserved for this study. Free disk space and try again.")
        }
    }
    /// Volumes at or above this size are mapped rather than kept on the heap.
    static let mappingThresholdBytes = 48 * 1_024 * 1_024

    let count: Int

    private let base: UnsafeMutablePointer<UInt16>
    private let backing: Backing

    private enum Backing {
        case heap
        case mapped(address: UnsafeMutableRawPointer, byteCount: Int)
    }

    var pointer: UnsafePointer<UInt16> { UnsafePointer(base) }

    var mutablePointer: UnsafeMutablePointer<UInt16> { base }

    /// Allocates zeroed storage for `count` voxels, mapping a scratch file when
    /// the volume is large enough to be worth it.
    init(count: Int) throws {
        guard count > 0 else { throw DICOMLoadError.inconsistentSeries(String(localized: "empty volume")) }
        self.count = count
        let (byteCount, overflow) = count.multipliedReportingOverflow(
            by: MemoryLayout<UInt16>.stride
        )
        guard !overflow, byteCount > 0 else {
            throw DICOMLoadError.inconsistentSeries(String(localized: "volume is too large"))
        }

        if byteCount >= Self.mappingThresholdBytes {
            // If the scratch disk is full, falling back to an unbounded heap
            // allocation can terminate the process instead of reporting the
            // recoverable load failure. Large volumes require file backing.
            guard let mapped = Self.makeMapping(byteCount: byteCount, in: FileManager.default.temporaryDirectory) else {
                throw AllocationError.temporaryStorageUnavailable
            }
            base = mapped.bindMemory(to: UInt16.self, capacity: count)
            backing = .mapped(address: mapped, byteCount: byteCount)
            return
        }

        base = UnsafeMutablePointer<UInt16>.allocate(capacity: count)
        base.initialize(repeating: 0, count: count)
        backing = .heap
    }

    /// Copies an existing array, used by tests and synthetic fixtures.
    convenience init(voxels: [UInt16]) {
        // The array path is only reached for small in-process volumes, so a
        // failed allocation here is a genuine out-of-memory condition.
        try! self.init(count: max(voxels.count, 1))
        voxels.withUnsafeBufferPointer { source in
            guard let address = source.baseAddress else { return }
            base.update(from: address, count: voxels.count)
        }
    }

    deinit {
        switch backing {
        case .heap:
            base.deinitialize(count: count)
            base.deallocate()
        case .mapped(let address, let byteCount):
            munmap(address, byteCount)
        }
    }

    /// Creates and maps an unlinked scratch file.
    ///
    /// The file is removed from the directory as soon as it is mapped, so the
    /// mapping stays valid for this process and the space is reclaimed even if
    /// the process is killed rather than ending normally.
    private static func makeMapping(byteCount: Int, in directory: URL) -> UnsafeMutableRawPointer? {
        guard directory.isFileURL else { return nil }
        let url = directory.appendingPathComponent("cbct-volume-\(UUID().uuidString).raw")

        let descriptor = url.withUnsafeFileSystemRepresentation { path -> Int32 in
            guard let path else { return -1 }
            return open(path, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0o600)
        }
        guard descriptor >= 0 else { return nil }
        defer { close(descriptor) }

        // Unlink before allocation so failure or termination cannot leave a
        // named voxel file behind. ftruncate alone creates a sparse file; it
        // does not reserve disk blocks and can SIGBUS later on a full disk.
        let unlinked = url.withUnsafeFileSystemRepresentation { path -> Bool in
            guard let path else { return false }
            return unlink(path) == 0
        }
        guard unlinked else {
            try? FileManager.default.removeItem(at: url)
            return nil
        }
        var allocation = fstore_t(
            fst_flags: UInt32(F_ALLOCATEALL), fst_posmode: F_PEOFPOSMODE,
            fst_offset: 0, fst_length: off_t(byteCount), fst_bytesalloc: 0
        )
        guard fcntl(descriptor, F_PREALLOCATE, &allocation) == 0,
              ftruncate(descriptor, off_t(byteCount)) == 0 else { return nil }

        let address = mmap(nil, byteCount, PROT_READ | PROT_WRITE, MAP_SHARED, descriptor, 0)
        guard let address, address != MAP_FAILED else { return nil }

        // The volume is read in slice order and then sampled across all three
        // axes, so there is no useful sequential hint to give after load.
        madvise(address, byteCount, MADV_RANDOM)
        return address
    }
}
