// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation
@testable import DentalSurfaceKit

/// Fixed memory headroom for surface-build tests. The production default
/// samples the Mac's live free memory (`SurfaceResourceBudget.capture()`), so
/// a test that left it in place could see a build refused, or a different
/// limit named, whenever other work held memory. 8 GiB is above the geometry
/// cache cap (RAM / 8) on Macs up to 64 GB, so the cache binds unless a test
/// injects less.
enum TestSurfaceMemory {
    static let ample: @Sendable () -> Int = { 8 << 30 }
}
