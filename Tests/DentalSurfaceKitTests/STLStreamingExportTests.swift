// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Darwin
import Foundation
import XCTest
@testable import DentalSurfaceKit

private final class STLExportCancellationProbe: @unchecked Sendable {
    private let lock = NSLock()
    private var checks = 0
    let cancelAfter: Int

    init(cancelAfter: Int) { self.cancelAfter = cancelAfter }

    func isCancelled() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        checks += 1
        return checks > cancelAfter
    }

    var checkCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return checks
    }
}

final class STLStreamingExportTests: XCTestCase {
    func testPackedMeshPreservesComponentsAndBoundsOnlyRetainedVertices() throws {
        let retained: [SIMD3<Float>] = [SIMD3(-2, 0.25, 8), SIMD3(4, -3, 1), SIMD3(0, 5, -6)]
        let normals: [SIMD3<Float>] = [SIMD3(1, 0, 0), SIMD3(0, -1, 0), SIMD3(0, 0, 1)]
        let mesh = SkullMesh(
            vertices: retained + [SIMD3(repeating: 1_000)], normals: normals,
            threshold: 700, voxelStep: 1, detail: .maximum
        )
        XCTAssertEqual(mesh.vertexCount, 3)
        XCTAssertEqual(mesh.vertexData.count, 36)
        XCTAssertEqual(mesh.normalData.count, 36)
        XCTAssertEqual(mesh.vertices, retained)
        XCTAssertEqual(mesh.normals, normals)
        XCTAssertEqual(mesh.boundsMinimum, SIMD3(-2, -3, -6))
        XCTAssertEqual(mesh.boundsMaximum, SIMD3(4, 5, 8),
                       "A discarded vertex must not change camera framing")
        let translated = mesh.translated(by: SIMD3(2, 3, 6))
        XCTAssertEqual(translated.vertices, retained.map { $0 + SIMD3(2, 3, 6) })
        XCTAssertEqual(translated.normalData, mesh.normalData)
        XCTAssertEqual(mesh.vertices, retained, "Editing a packed copy must preserve the original")
    }

    func testLargeFiniteCoordinatesKeepAUnitFacetNormal() throws {
        let vertices: [SIMD3<Float>] = [.zero, SIMD3(1e20, 0, 0), SIMD3(0, 1e20, 0)]
        let geometry = SkullMesh(vertices: vertices, normals: [SIMD3<Float>](repeating: SIMD3(0, 0, 1), count: 3),
                                 threshold: 700, voxelStep: 1, detail: .maximum)
        let data = try STLExporter.binaryData(for: geometry, title: "large", isCancelled: { false })
        let normalZ = data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 92, as: Float.self) }
        XCTAssertEqual(normalZ, 1)
    }

    func testCancelledWriteLeavesNeitherTheFileNorAPartialFile() throws {
        let root = try temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        // Three batches, so cancellation can land between and inside them.
        let surface = mesh(triangleCount: 2 * STLExporter.streamingTriangleBatchCount + 7)
        let complete = STLExportCancellationProbe(cancelAfter: .max)
        let completeURL = root.appendingPathComponent("complete.stl")
        try STLExporter.writeBinary(for: surface, title: "complete", to: completeURL,
                                    isCancelled: { complete.isCancelled() })
        XCTAssertEqual(try Data(contentsOf: completeURL), STLExporter.binaryData(for: surface, title: "complete"))
        try FileManager.default.removeItem(at: completeURL)

        // From the first check, before any file exists, to the last one,
        // after the temporary file is closed and before it is renamed.
        let checks = complete.checkCount
        for cancelAfter in [0, 2, checks / 2, checks - 1] {
            let url = root.appendingPathComponent("cancelled.stl")
            let probe = STLExportCancellationProbe(cancelAfter: cancelAfter)
            XCTAssertThrowsError(try STLExporter.writeBinary(
                for: surface, title: "cancelled", to: url, isCancelled: { probe.isCancelled() }
            )) { error in
                XCTAssertTrue(error is CancellationError, "cancelled after \(cancelAfter) checks: \(error)")
            }
            XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: root.path), [],
                           "cancelled after \(cancelAfter) checks")
        }
    }

    func testWritingToAnExistingPathFailsWithoutChangingThatFile() throws {
        let root = try temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let original = Data("an existing file".utf8)
        let existing = root.appendingPathComponent("existing.stl")
        try original.write(to: existing)
        XCTAssertThrowsError(try STLExporter.writeBinary(
            for: mesh(triangleCount: 3), title: "replacement", to: existing, isCancelled: { false }
        )) { error in
            XCTAssertEqual((error as? POSIXError)?.code, .EEXIST, "\(error)")
        }
        XCTAssertEqual(try Data(contentsOf: existing), original)

        // A file that appears while the surface is being written is not
        // replaced either: the final rename refuses an existing name.
        let raced = root.appendingPathComponent("raced.stl")
        XCTAssertThrowsError(try STLExporter.writeBinary(
            for: mesh(triangleCount: 3), title: "replacement", to: raced, isCancelled: {
                let names = (try? FileManager.default.contentsOfDirectory(atPath: root.path)) ?? []
                if names.contains(where: { $0.hasSuffix(".partial") }), !names.contains("raced.stl") {
                    _ = FileManager.default.createFile(atPath: raced.path, contents: original)
                }
                return false
            }
        )) { error in
            XCTAssertEqual((error as? POSIXError)?.code, .EEXIST, "\(error)")
        }
        XCTAssertEqual(try Data(contentsOf: raced), original)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: root.path).sorted(),
                       ["existing.stl", "raced.stl"])
    }

    /// The path for FAT and exFAT volumes, which have no exclusive rename,
    /// exercised directly: it publishes a new name, never replaces an
    /// existing file, and leaves no placeholder when the rename fails.
    func testRenameOverPlaceholderPublishesWithoutReplacingAnExistingFile() throws {
        let root = try temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let surface = Data("finished surface".utf8)
        let temporary = root.appendingPathComponent(".surface.stl.partial")
        let target = root.appendingPathComponent("surface.stl")
        try surface.write(to: temporary)
        try STLExporter.renameOverPlaceholder(temporary, to: target)
        XCTAssertEqual(try Data(contentsOf: target), surface)
        XCTAssertFalse(FileManager.default.fileExists(atPath: temporary.path))

        // An existing name is refused and left as it was.
        try surface.write(to: temporary)
        XCTAssertThrowsError(try STLExporter.renameOverPlaceholder(temporary, to: target)) { error in
            XCTAssertEqual((error as? POSIXError)?.code, .EEXIST, "\(error)")
        }
        XCTAssertEqual(try Data(contentsOf: target), surface)
        try FileManager.default.removeItem(at: temporary)

        // A rename that fails (here: the finished file is missing) removes
        // the placeholder it made.
        let missing = root.appendingPathComponent(".missing.partial")
        let other = root.appendingPathComponent("other.stl")
        XCTAssertThrowsError(try STLExporter.renameOverPlaceholder(missing, to: other)) { error in
            XCTAssertEqual((error as? POSIXError)?.code, .ENOENT, "\(error)")
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: other.path))
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: root.path), ["surface.stl"])
    }

    private func temporaryRoot() throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(
            "CBCT-streaming-STL-tests-\(UUID().uuidString)", isDirectory: true
        )
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        return root.standardizedFileURL.resolvingSymlinksInPath()
    }

    private func mesh(triangleCount: Int) -> SkullMesh {
        var vertices: [SIMD3<Float>] = []
        vertices.reserveCapacity(triangleCount * 3)
        for triangle in 0..<triangleCount {
            let x = Float(triangle % 137)
            let y = Float(triangle / 137)
            vertices.append(SIMD3(x, y, 0))
            vertices.append(SIMD3(x + 0.25, y, 0.5))
            vertices.append(SIMD3(x, y + 0.75, 1))
        }
        return SkullMesh(vertices: vertices, normals: [SIMD3<Float>](repeating: SIMD3(0, 0, 1), count: vertices.count),
                         threshold: 700, voxelStep: 1, detail: .maximum)
    }
}
