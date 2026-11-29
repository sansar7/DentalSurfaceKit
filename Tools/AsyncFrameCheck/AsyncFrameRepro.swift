// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

// Minimal reproduction of the Xcode 27.1 async-frame miscompile that crashed an
// async function of the Dental CBCT Studio app (2026-10-23). It is not part of
// the DentalSurfaceKit library or tool; SwiftPM does not build this folder.
//
// With -O, `refresh` holds a struct with two SIMD3<Double> values across an
// await. The coroutine frame's reserved size is then 16 bytes smaller than
// the slots its code writes, so the task allocator's next header is
// overwritten and the task aborts ("freed pointer was not the last
// allocation") or crashes in swift_task_dealloc. Built with
// -D READ_AFTER_AWAIT, the value is read after the await instead and the
// frame fits. test_check_async_frames.py --compiler (in this folder) builds both.

import Foundation

struct Placement: Sendable {
    var center: SIMD3<Double>
    var axis: SIMD3<Double>
    var roll: Double
}

struct Plane: Sendable, Equatable {
    var center: SIMD3<Double>
    var u: SIMD3<Double>
    var v: SIMD3<Double>
    var width: Double
    var height: Double
    var pixel: Double
}

struct Shown {
    var plane: Plane
    var items: [Int]
    var placement: Placement?
    var id: UUID?
}

struct Key {
    var plane: Plane?
    var id: UUID?
    var plan: [UUID: Placement]
    var visible: Bool
}

@MainActor final class Work {
    var shown: Shown?
    var error: String?

    func items(plane: Plane, id: UUID?) async -> Result<[Int], any Error> {
        do {
            let task = Task.detached { () throws -> [Int] in [Int(plane.width), id == nil ? 0 : 1] }
            return .success(try await task.value)
        } catch {
            return .failure(error)
        }
    }
}

@MainActor struct Pane {
    let work: Work

    func refresh(_ key: Key) async {
        guard key.visible, let plane = key.plane else { return }
        try? await Task.sleep(for: .milliseconds(16))
        guard !Task.isCancelled else { return }
        #if READ_AFTER_AWAIT
        let outcome = await work.items(plane: plane, id: key.id)
        let placement = key.id.flatMap { key.plan[$0] }
        #else
        let placement = key.id.flatMap { key.plan[$0] }
        let outcome = await work.items(plane: plane, id: key.id)
        #endif
        guard !Task.isCancelled else { return }
        switch outcome {
        case let .success(items): work.shown = Shown(plane: plane, items: items, placement: placement, id: key.id)
        case let .failure(error): work.error = error.localizedDescription
        }
    }
}

@main struct AsyncFrameRepro {
    @MainActor static func main() async {
        let work = Work()
        let id = UUID()
        let plane = Plane(center: [1, 2, 3], u: [1, 0, 0], v: [0, 1, 0], width: 40, height: 40, pixel: 0.1)
        let plan = [id: Placement(center: [1, 2, 3], axis: [0, 0, 1], roll: 4)]
        await Pane(work: work).refresh(Key(plane: plane, id: id, plan: plan, visible: true))
        print(work.shown?.items ?? [])
    }
}
