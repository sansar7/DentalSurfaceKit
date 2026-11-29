// swift-tools-version: 6.0
// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import PackageDescription

let package = Package(
    name: "DentalSurfaceKit",
    platforms: [
        .macOS(.v15),
        .iOS(.v18),
    ],
    products: [
        .library(name: "DentalSurfaceKit", targets: ["DentalSurfaceKit"]),
        .executable(name: "dental-surfaces", targets: ["DentalSurfacesCLI"]),
    ],
    targets: [
        .target(
            name: "DentalSurfaceKit",
            swiftSettings: [.swiftLanguageMode(.v6)]
        ),
        .executableTarget(
            name: "DentalSurfacesCLI",
            dependencies: ["DentalSurfaceKit"],
            swiftSettings: [.swiftLanguageMode(.v6)]
        ),
        .testTarget(
            name: "DentalSurfaceKitTests",
            dependencies: ["DentalSurfaceKit"],
            swiftSettings: [.swiftLanguageMode(.v6)]
        ),
    ]
)
