// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// Calls `body` with a cancellation check that any thread can use: it is
/// true when `isCancelled` is true or when the task running on the calling
/// thread, if any, has been cancelled.
///
/// `Task.isCancelled` only reports the task of the thread that asks. Surface
/// builds split their work across Dispatch worker threads, which run outside
/// any task, so on those threads `Task.isCancelled` is always false and a
/// cancelled build would keep running until every worker finished. This
/// helper reads the calling task once and hands the workers a check that
/// asks that task directly.
///
/// The check passed to `body` must not be kept after `body` returns.
func withCallerCancellation<T>(
    _ isCancelled: @Sendable () -> Bool,
    _ body: (_ isCancelled: @Sendable () -> Bool) throws -> T
) throws -> T {
    try withoutActuallyEscaping(isCancelled) { isCancelled in
        try withUnsafeCurrentTask { task in
            guard let task else { return try body(isCancelled) }
            // `isCancelled` is one of the task APIs that are safe to call
            // from outside the task; the reference lives only for this call.
            nonisolated(unsafe) let caller = task
            return try body { isCancelled() || caller.isCancelled }
        }
    }
}
