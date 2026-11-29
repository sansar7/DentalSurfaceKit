// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Dispatch
import Foundation
import Darwin
#if os(iOS)
import os
#endif

/// Advisory headroom, sampled afresh before each surface request. macOS does
/// not expose os_proc_available_memory; free pages plus discounted inactive
/// pages estimate reclaimable RAM without counting speculative pages twice.
struct SurfaceResourceBudget: Sendable {
    enum Pressure: Sendable { case normal, warning, critical }

    let workingBytes: Int
    let processorCount: Int
    let pressure: Pressure

    init(physicalMemory: UInt64, estimatedAvailableMemory: UInt64?,
         processorCount: Int, pressure: Pressure = .normal) {
        self.processorCount = max(processorCount, 1)
        self.pressure = pressure
        let mebibyte: UInt64 = 1_024 * 1_024
        let reserve = max(512 * mebibyte, physicalMemory / 32)
        // Unknown headroom fails conservatively, never treats all installed
        // RAM as free. Retain room for the OS, other apps, and the rest of
        // the calling process.
        let available = min(estimatedAvailableMemory ?? physicalMemory / 16, physicalMemory)
        let afterReserve = available > reserve ? available - reserve : 0
        var bytes = min(physicalMemory / 6, afterReserve / 2)
        switch pressure {
        case .normal: break
        case .warning: bytes /= 4
        case .critical: bytes = 0
        }
        workingBytes = Int(min(bytes, UInt64(Int.max)))
    }

    static func capture() -> Self {
        #if os(iOS) && !targetEnvironment(simulator)
        // iOS enforces an app-specific limit unrelated to installed RAM.
        let available: UInt64? = UInt64(os_proc_available_memory())
        #else
        // Simulator processes have no iOS jetsam allowance and report zero
        // from os_proc_available_memory; use their actual host headroom.
        let host = mach_host_self()
        defer { mach_port_deallocate(mach_task_self_, host) }
        var pageSize: vm_size_t = 0
        var stats = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &stats) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(host, HOST_VM_INFO64, $0, &count)
            }
        }
        let available: UInt64?
        if result == KERN_SUCCESS, host_page_size(host, &pageSize) == KERN_SUCCESS {
            // Inactive pages may be dirty; only count half. Purgeable and
            // speculative counters overlap other categories, so do not add them.
            let pages = UInt64(stats.free_count) + UInt64(stats.inactive_count) / 2
            let bytes = pages.multipliedReportingOverflow(by: UInt64(pageSize))
            available = bytes.overflow ? nil : bytes.partialValue
        } else {
            available = nil
        }
        #endif
        return Self(physicalMemory: ProcessInfo.processInfo.physicalMemory,
                    estimatedAvailableMemory: available,
                    processorCount: ProcessInfo.processInfo.activeProcessorCount,
                    pressure: SurfaceMemoryPressure.shared.current)
    }

    /// Check the explicit inference buffers without changing the trained grid.
    /// Per model voxel: normalized Float16 input, UInt8 labels and 3.5 bytes
    /// of soft margins. Margins store at most two bytes per voxel, but where a
    /// noisy scan crosses the sparse limit the grown sparse array (up to one
    /// eighth of the voxels at 8 bytes, with spare capacity) briefly coexists
    /// with the new two-byte dense table: typically 3.5 bytes, up to 4 when
    /// the array had just doubled, which the reserve covers. Per tile voxel: Float16 input plus the
    /// reusable six-class Float16 output backing. The Gaussian blend ring holds
    /// six Float16 classes per voxel, and the three axis tables hold Vector3
    /// values. A reserve leaves room for Core ML temporaries; this is a
    /// lower-bound preflight, not a prediction of backend peak memory.
    static func mobileSegmentationFits(
        availableBytes: UInt64,
        voxelCount: Int,
        patchVoxelCount: Int,
        axisSampleCount: Int,
        blendRingVoxelCount: Int
    ) -> Bool {
        guard voxelCount > 0, patchVoxelCount > 0, axisSampleCount > 0,
              blendRingVoxelCount > 0 else { return false }
        // Half-byte units, so the 6.5 bytes per model voxel stay exact.
        var required: UInt64 = 2 * 256 * 1_024 * 1_024
        for (count, halfBytesPerElement): (Int, UInt64) in [
            (voxelCount, 13), (patchVoxelCount, 28), (blendRingVoxelCount, 24), (axisSampleCount, 48)
        ] {
            let halfBytes = UInt64(count).multipliedReportingOverflow(by: halfBytesPerElement)
            let total = required.addingReportingOverflow(halfBytes.partialValue)
            guard !halfBytes.overflow, !total.overflow else { return false }
            required = total.partialValue
        }
        return (required + 1) / 2 <= availableBytes
    }

    /// Workers for a build's rolling planes: as many pairs of planes as fit
    /// in one quarter of its working set, but at least one whenever a single
    /// pair fits in the whole working set, so a lone worker may take more
    /// than a quarter; none when even one pair does not fit. One core is left
    /// free on a multi-core machine. Fewer workers preserve geometry quality
    /// instead of allocating one large pair of planes per CPU core on a
    /// RAM-constrained machine.
    static func workerCount(planePairBytes: Int, workingBytes: Int,
                            processorCount: Int = ProcessInfo.processInfo.activeProcessorCount) -> Int {
        guard planePairBytes > 0, workingBytes >= planePairBytes else { return 0 }
        let coreLimit = processorCount > 1 ? processorCount - 1 : 1
        let memoryLimit = max(workingBytes / 4 / planePairBytes, 1)
        return min(coreLimit, memoryLimit)
    }

    /// Not used by this package's surface builds (only by tests); kept in step
    /// with Dental CBCT Studio.
    static func triangleLimit(workingBytes: Int, fixedBytes: Int, bytesPerTriangle: Int) -> Int {
        guard fixedBytes >= 0, bytesPerTriangle > 0, workingBytes > fixedBytes else { return 0 }
        return min(Int(UInt32.max), (workingBytes - fixedBytes) / bytesPerTriangle)
    }
}

/// Dispatch reports changing system pressure; it influences new allocations
/// rather than eagerly touching existing large buffers during a warning.
private final class SurfaceMemoryPressure: @unchecked Sendable {
    static let shared = SurfaceMemoryPressure()
    private let lock = NSLock()
    private var pressure: SurfaceResourceBudget.Pressure = .normal
    private let source: any DispatchSourceMemoryPressure

    private init() {
        source = DispatchSource.makeMemoryPressureSource(eventMask: [.normal, .warning, .critical],
                                                         queue: .global(qos: .utility))
        source.setEventHandler { [weak self] in
            guard let self else { return }
            let event = self.source.data
            self.lock.lock()
            self.pressure = event.contains(.critical) ? .critical : event.contains(.warning) ? .warning : .normal
            self.lock.unlock()
        }
        source.activate()
    }

    var current: SurfaceResourceBudget.Pressure {
        lock.lock()
        defer { lock.unlock() }
        return pressure
    }
}
