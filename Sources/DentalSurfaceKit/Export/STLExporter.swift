// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation
import Darwin

enum STLExporter {
    enum ExportError: LocalizedError {
        case invalidGeometry

        var errorDescription: String? {
            switch self {
            case .invalidGeometry:
                String(localized: "The surface has incomplete or invalid geometry and cannot be exported.")

            }
        }
    }
    private static let bytesPerTriangle = 50
    private static let headerByteCount = 84
    /// About 800 KiB, independent of the total surface size.
    static let streamingTriangleBatchCount = 16_384

    /// Serializes the surface into one preallocated buffer.
    ///
    /// Appending each float separately re-entered `Data`'s growth path twelve
    /// times per triangle; writing straight into a sized buffer keeps export
    /// linear and allocation-free.
    static func binaryData(
        for mesh: SkullMesh,
        title requestedTitle: String = "DentalSurfaceKit surface - geometry only"
    ) -> Data {
        // Kept for tests. Surface files are written with writeBinary below,
        // which streams straight to disk.
        (try? binaryData(
            for: mesh,
            title: requestedTitle,
            isCancelled: { false }
        )) ?? Data()
    }

    /// Serializes directly into `Data`, avoiding an equally large `[UInt8]`
    /// staging buffer, and gives background export tasks a bounded-latency
    /// cancellation point.
    static func binaryData(
        for mesh: SkullMesh,
        title requestedTitle: String,
        isCancelled: @Sendable () -> Bool
    ) throws -> Data {
        // A high-detail surface can produce a large STL. Honour cancellation
        // before reserving that output buffer, not only while serializing
        // its facets.
        guard !isCancelled() else { throw CancellationError() }
        let (triangleCount, byteCount) = try validatedLayout(for: mesh)
        var data = Data(count: byteCount)

        try data.withUnsafeMutableBytes { destination in
            guard let base = destination.baseAddress else { return }
            writeHeader(title: requestedTitle, triangleCount: triangleCount, to: base)

            try mesh.vertexData.withUnsafeBytes { vertexBytes in
                guard let vertexBase = vertexBytes.baseAddress else { return }
                for triangle in 0..<triangleCount {
                    if triangle.isMultiple(of: 4_096), isCancelled() {
                        throw CancellationError()
                    }
                    try writeFacet(
                        from: vertexBase + triangle * 3 * SkullMesh.bytesPerVector,
                        to: base + headerByteCount + triangle * bytesPerTriangle
                    )
                }
            }
        }
        if isCancelled() { throw CancellationError() }
        return data
    }

    /// Streams the same bytes, in bounded batches, into a hidden temporary
    /// file beside `url` and then renames it to `url`, so an export never
    /// holds a second full copy of the surface and an interrupted write never
    /// leaves a truncated file under the final name. A coordinate transform
    /// writes into the same bounded facet buffer. `url` must not exist yet;
    /// the rename never replaces a file. Any failure or cancellation,
    /// including a failed `close`, throws and removes the temporary file.
    static func writeBinary(
        for mesh: SkullMesh,
        title requestedTitle: String,
        to url: URL,
        vertexTransform: (@Sendable (SIMD3<Float>) -> SIMD3<Float>)? = nil,
        isCancelled: @Sendable () -> Bool
    ) throws {
        guard !isCancelled() else { throw CancellationError() }
        let (triangleCount, _) = try validatedLayout(for: mesh)
        // Fail before streaming when the name is already taken. The exclusive
        // rename below still refuses a file that appears during the write.
        var existing = stat()
        let taken = url.withUnsafeFileSystemRepresentation { path in
            path.map { lstat($0, &existing) == 0 } ?? false
        }
        guard !taken else { throw POSIXError(.EEXIST) }
        let temporary = partialFileURL(for: url)
        let opened = systemCall(on: temporary) { open($0, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0o666) }
        guard opened.result >= 0 else { throw posixError(opened.error) }
        var descriptor = opened.result
        var published = false
        defer {
            if descriptor >= 0 { _ = close(descriptor) }
            if !published { _ = temporary.withUnsafeFileSystemRepresentation { $0.map { unlink($0) } } }
        }
        try stream(mesh, title: requestedTitle, triangleCount: triangleCount, to: descriptor,
                   vertexTransform: vertexTransform, isCancelled: isCancelled)
        guard !isCancelled() else { throw CancellationError() }
        // A failed close can mean written bytes never reached the file.
        let closed = close(descriptor)
        descriptor = -1
        guard closed == 0 else { throw posixError() }
        guard !isCancelled() else { throw CancellationError() }
        // A rename within one folder is atomic, and RENAME_EXCL fails rather
        // than replace an existing file: `url` appears with the whole surface
        // or not at all.
        let renamed = systemCall(from: temporary, to: url) { renamex_np($0, $1, UInt32(RENAME_EXCL)) }
        if renamed.result != 0 {
            guard renamed.error == ENOTSUP else { throw posixError(renamed.error) }
            try renameOverPlaceholder(temporary, to: url)
        }
        published = true
    }

    /// For volumes without an exclusive rename, such as FAT and exFAT (USB
    /// sticks, printer SD cards): an exclusive create reserves `url`, so an
    /// existing file is still never replaced, and a plain rename then moves
    /// the finished file over that empty placeholder. If the rename fails,
    /// the placeholder is removed again.
    static func renameOverPlaceholder(_ temporary: URL, to url: URL) throws {
        let placeholder = systemCall(on: url) { open($0, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0o666) }
        guard placeholder.result >= 0 else { throw posixError(placeholder.error) }
        _ = close(placeholder.result)
        let renamed = systemCall(from: temporary, to: url) { rename($0, $1) }
        guard renamed.result == 0 else {
            _ = url.withUnsafeFileSystemRepresentation { $0.map { unlink($0) } }
            throw posixError(renamed.error)
        }
    }

    /// Runs a system call on a path and returns its result together with the
    /// `errno` it set, read at once so nothing afterwards can change it. A
    /// path with no file-system representation fails with EINVAL.
    private static func systemCall(on url: URL, _ call: (UnsafePointer<CChar>) -> Int32) -> (result: Int32, error: Int32) {
        url.withUnsafeFileSystemRepresentation { path in
            guard let path else { return (-1, EINVAL) }
            let result = call(path)
            return (result, result < 0 ? errno : 0)
        }
    }

    /// `systemCall(on:_:)` for a call on two paths, such as a rename.
    private static func systemCall(
        from source: URL, to destination: URL, _ call: (UnsafePointer<CChar>, UnsafePointer<CChar>) -> Int32
    ) -> (result: Int32, error: Int32) {
        source.withUnsafeFileSystemRepresentation { from in
            destination.withUnsafeFileSystemRepresentation { to in
                guard let from, let to else { return (-1, EINVAL) }
                let result = call(from, to)
                return (result, result < 0 ? errno : 0)
            }
        }
    }

    private static func posixError(_ code: Int32) -> POSIXError {
        POSIXError(POSIXErrorCode(rawValue: code) ?? .EIO)
    }

    /// A hidden, uniquely named file beside `url`, in the same folder so the
    /// final rename stays on one volume. A long final name is left out, so
    /// the temporary name stays within the 255-byte file name limit.
    private static func partialFileURL(for url: URL) -> URL {
        let name = url.lastPathComponent
        let stem = name.decomposedStringWithCanonicalMapping.utf8.count <= 200 ? name : "surface.stl"
        return url.deletingLastPathComponent()
            .appendingPathComponent(".\(stem).\(UUID().uuidString).partial", isDirectory: false)
    }

    /// The header, then the facets in bounded batches.
    private static func stream(
        _ mesh: SkullMesh,
        title requestedTitle: String,
        triangleCount: Int,
        to descriptor: Int32,
        vertexTransform: (@Sendable (SIMD3<Float>) -> SIMD3<Float>)?,
        isCancelled: @Sendable () -> Bool
    ) throws {
        var header = Data(count: headerByteCount)
        try header.withUnsafeMutableBytes { destination in
            let base = destination.baseAddress!
            writeHeader(title: requestedTitle, triangleCount: triangleCount, to: base)
            try writeAll(base, byteCount: headerByteCount, to: descriptor, isCancelled: isCancelled)
        }
        guard triangleCount > 0 else { return }
        var buffer = Data(count: min(triangleCount, streamingTriangleBatchCount) * bytesPerTriangle)
        try mesh.vertexData.withUnsafeBytes { source in
            let vertexBase = source.baseAddress!
            try buffer.withUnsafeMutableBytes { chunk in
                let chunkBase = chunk.baseAddress!
                var start = 0
                while start < triangleCount {
                    guard !isCancelled() else { throw CancellationError() }
                    let count = min(triangleCount - start, streamingTriangleBatchCount)
                    for offset in 0..<count {
                        if offset.isMultiple(of: 4_096), isCancelled() { throw CancellationError() }
                        try writeFacet(
                            from: vertexBase + (start + offset) * 3 * SkullMesh.bytesPerVector,
                            to: chunkBase + offset * bytesPerTriangle,
                            vertexTransform: vertexTransform
                        )
                    }
                    try writeAll(chunkBase, byteCount: count * bytesPerTriangle,
                                 to: descriptor, isCancelled: isCancelled)
                    start += count
                }
            }
        }
    }

    private static func validatedLayout(for mesh: SkullMesh) throws -> (triangles: Int, bytes: Int) {
        let triangleCount = mesh.triangleCount
        let (vectorBytes, vectorOverflow) = mesh.vertexCount.multipliedReportingOverflow(by: SkullMesh.bytesPerVector)
        let (facetBytes, facetOverflow) = triangleCount.multipliedReportingOverflow(by: bytesPerTriangle)
        let (byteCount, headerOverflow) = facetBytes.addingReportingOverflow(headerByteCount)
        guard mesh.vertexCount >= 0, mesh.vertexCount.isMultiple(of: 3),
              !vectorOverflow, !facetOverflow, !headerOverflow,
              triangleCount <= Int(UInt32.max),
              vectorBytes <= mesh.vertexData.count, vectorBytes <= mesh.normalData.count else {
            throw ExportError.invalidGeometry
        }
        return (triangleCount, byteCount)
    }

    private static func writeHeader(title: String, triangleCount: Int, to base: UnsafeMutableRawPointer) {
        let title = Array(title.utf8.prefix(80))
        title.withUnsafeBytes { titleBytes in
            guard let titleBase = titleBytes.baseAddress else { return }
            base.copyMemory(from: titleBase, byteCount: titleBytes.count)
        }
        store(UInt32(triangleCount), at: base + 80)
    }

    private static func writeFacet(
        from vertex: UnsafeRawPointer, to destination: UnsafeMutableRawPointer,
        vertexTransform: (@Sendable (SIMD3<Float>) -> SIMD3<Float>)? = nil
    ) throws {
        let outputVertices = destination + 12
        if let vertexTransform {
            for index in 0..<3 {
                let point = vertexTransform(try readVertex(at: vertex + index * SkullMesh.bytesPerVector))
                let output = outputVertices + index * SkullMesh.bytesPerVector
                store(point.x.bitPattern, at: output)
                store(point.y.bitPattern, at: output + 4)
                store(point.z.bitPattern, at: output + 8)
            }
        } else {
            copy(from: vertex, to: outputVertices, count: SkullMesh.bytesPerVector * 3)
        }
        // STL carries one face normal derived from the actual exported triangle,
        // including a streamed coordinate transform, not its smooth shading normal.
        let normal = try facetNormal(at: UnsafeRawPointer(outputVertices))
        store(normal.x.bitPattern, at: destination)
        store(normal.y.bitPattern, at: destination + 4)
        store(normal.z.bitPattern, at: destination + 8)
        // The trailing two attribute bytes remain zero in the reusable buffer.
    }

    private static func writeAll(
        _ pointer: UnsafeRawPointer,
        byteCount: Int,
        to descriptor: Int32,
        isCancelled: @Sendable () -> Bool
    ) throws {
        var written = 0
        while written < byteCount {
            guard !isCancelled() else { throw CancellationError() }
            let count = Darwin.write(descriptor, pointer + written, byteCount - written)
            if count < 0 {
                if errno == EINTR { continue }
                throw posixError()
            }
            guard count > 0 else { throw POSIXError(.EIO) }
            written += count
        }
    }

    private static func posixError() -> POSIXError {
        POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
    }

    private static func readVertex(at pointer: UnsafeRawPointer) throws -> SIMD3<Float> {
        let value = SIMD3<Float>(
            pointer.loadUnaligned(as: Float.self),
            (pointer + 4).loadUnaligned(as: Float.self),
            (pointer + 8).loadUnaligned(as: Float.self)
        )
        guard value.x.isFinite, value.y.isFinite, value.z.isFinite else {
            throw ExportError.invalidGeometry
        }
        return value
    }

    private static func facetNormal(at pointer: UnsafeRawPointer) throws -> SIMD3<Float> {
        let origin = SIMD3<Double>(try readVertex(at: pointer))
        let a = SIMD3<Double>(try readVertex(at: pointer + SkullMesh.bytesPerVector)) - origin
        let b = SIMD3<Double>(try readVertex(at: pointer + SkullMesh.bytesPerVector * 2)) - origin
        // Double intermediates avoid overflowing the face cross-product even
        // when all serialized Float vertices are finite.
        let cross = SIMD3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
        let length = sqrt(cross.x * cross.x + cross.y * cross.y + cross.z * cross.z)
        guard length.isFinite, length > 0 else { return .zero }
        let normal = cross / length
        return SIMD3(Float(normal.x), Float(normal.y), Float(normal.z))
    }

    private static func copy(
        from source: UnsafeRawPointer,
        to destination: UnsafeMutableRawPointer,
        count: Int
    ) {
        destination.copyMemory(from: source, byteCount: count)
    }

    private static func store<T: FixedWidthInteger>(_ value: T, at pointer: UnsafeMutableRawPointer) {
        var littleEndian = value.littleEndian
        withUnsafeBytes(of: &littleEndian) { bytes in
            pointer.copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
        }
    }
}
