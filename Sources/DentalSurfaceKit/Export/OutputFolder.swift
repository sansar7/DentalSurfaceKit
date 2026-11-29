// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Darwin
import Foundation

// The file bookkeeping of the `dental-surfaces` command-line tool: how it
// names its files, how `--overwrite` sets earlier files aside and puts them
// back, what it removes when a run ends, and what an interrupted run can
// leave behind. It lives in the library, at `package` access, so the tests
// can reach it; it is not part of the public API. The tool itself only adds
// the command line and the printing.
//
// One rule holds throughout: an STL never exists under its final name
// without its JSON sidecar. So an STL is always removed or set aside before
// its sidecar, a sidecar is always put back before its STL, and a sidecar
// whose STL is still in place is never removed.

// MARK: - Names

/// The names the command-line tool gives its files, and the hidden names of
/// the temporary files a stopped run can leave behind.
package enum OutputFileNames {
    /// The stem of a structure's files, such as "lower-jaw_smooth".
    package static func stem(for structure: DentalStructure, style: SurfaceStyle) -> String {
        "\(structure.rawValue)_\(style.rawValue)"
    }

    /// The stem of the `--combined` surface's files.
    package static let combinedStem = "combined_smooth"

    /// Every stem the tool can write, in a fixed order.
    package static let allStems: [String] =
        DentalStructure.allCases.flatMap { structure in SurfaceStyle.allCases.map { stem(for: structure, style: $0) } }
        + [combinedStem]

    /// Every file name the tool can write: an STL and a JSON for each stem.
    package static let allNames: [String] = allStems.flatMap(names(forStem:))

    /// The STL and the sidecar of one stem.
    package static func names(forStem stem: String) -> [String] { ["\(stem).stl", "\(stem).json"] }

    /// The hidden name an earlier file gets while `--overwrite` replaces it.
    static func backupName(for name: String) -> String { ".\(name).\(UUID().uuidString).earlier" }

    /// What a hidden leftover is, parsed from its name. Only names of the
    /// form `.<file>.<UUID>.earlier` (an earlier file set aside) and
    /// `.<file>.<UUID>.partial` (an STL being written) count, and only when
    /// `<file>` is one of `allNames`; nothing else is ever treated as this
    /// tool's file.
    package enum Leftover: Equatable, Sendable {
        case earlier(of: String)
        case partial(of: String)
    }

    package static func leftover(named fileName: String) -> Leftover? {
        for (suffix, isEarlier) in [(".earlier", true), (".partial", false)] where fileName.hasSuffix(suffix) {
            guard fileName.hasPrefix(".") else { return nil }
            let body = fileName.dropFirst().dropLast(suffix.count)
            guard let dot = body.lastIndex(of: "."), UUID(uuidString: String(body[body.index(after: dot)...])) != nil
            else { return nil }
            let original = String(body[..<dot])
            guard allNames.contains(original) else { return nil }
            if isEarlier { return .earlier(of: original) }
            return original.hasSuffix(".stl") ? .partial(of: original) : nil
        }
        return nil
    }

    /// The other file of a pair: the sidecar of an STL, or the STL of a sidecar.
    static func partner(of name: String) -> String {
        name.hasSuffix(".stl") ? String(name.dropLast(4)) + ".json" : String(name.dropLast(5)) + ".stl"
    }
}

// MARK: - Errors

/// A problem with the output folder, in words that say which file and why.
package struct OutputFolderError: LocalizedError, Equatable, Sendable {
    package let errorDescription: String?
    init(_ message: String) { errorDescription = message }

    /// Another run holds the folder's lock.
    static func inUse(_ folder: URL) -> OutputFolderError {
        OutputFolderError("Another dental-surfaces run is writing to the output folder \(folder.path). "
            + "Wait for it to finish, or choose another folder with --out.")
    }

    /// A file appeared under a name this run was about to write.
    static func appeared(_ name: String) -> OutputFolderError {
        OutputFolderError("\(name) appeared in the output folder while this run was working (another program or "
            + "another run may be writing there), so it was not replaced. Check the folder, then run again.")
    }

    /// An earlier file this run should replace could not be moved out of
    /// the way.
    static func cannotReplace(_ name: String, because cause: String, keptPartner: Bool) -> OutputFolderError {
        let kept = keptPartner ? " It and its \(name.hasSuffix(".stl") ? "sidecar" : "STL") were left as they were." : ""
        return OutputFolderError("The earlier \(name) could not be replaced: \(cause).\(kept)")
    }

    static func cannotWrite(_ name: String, because cause: String) -> OutputFolderError {
        OutputFolderError("\(name) could not be written: \(cause).")
    }
}

/// Why an operation on `url` failed, in plain words: a locked file or
/// folder, missing permission, a read-only or full disk, or the system's
/// own description.
package func fileProblem(_ code: Int32, at url: URL) -> String {
    let lockedFlags = UInt32(UF_IMMUTABLE | SF_IMMUTABLE | UF_APPEND | SF_APPEND)
    func flags(_ url: URL) -> UInt32? {
        var info = stat()
        let found = url.withUnsafeFileSystemRepresentation { $0.map { lstat($0, &info) == 0 } ?? false }
        return found ? info.st_flags : nil
    }
    if code == EPERM || code == EACCES {
        if let own = flags(url), own & lockedFlags != 0 {
            return "the file is locked (in Finder, select it, choose File > Get Info and untick Locked)"
        }
        if let folder = flags(url.deletingLastPathComponent()), folder & lockedFlags != 0 {
            return "the output folder is locked (in Finder, select it, choose File > Get Info and untick Locked)"
        }
        return "you do not have permission to change files in the output folder"
    }
    switch code {
    case EROFS: return "the output folder is on a disk that cannot be written to"
    case ENOSPC, EDQUOT: return "the disk is full"
    case EBUSY: return "the file is in use by another program"
    case EEXIST: return "another file has taken its name"
    default: return String(cString: strerror(code))
    }
}

/// `fileProblem` for any error: POSIX and Cocoa file errors are put in
/// plain words where their code is known.
func fileProblem(_ error: Error, at url: URL) -> String {
    let nsError = error as NSError
    if let posix = error as? POSIXError { return fileProblem(posix.code.rawValue, at: url) }
    if nsError.domain == NSPOSIXErrorDomain { return fileProblem(Int32(nsError.code), at: url) }
    if let underlying = nsError.userInfo[NSUnderlyingErrorKey] as? NSError, underlying.domain == NSPOSIXErrorDomain {
        return fileProblem(Int32(underlying.code), at: url)
    }
    // Without its closing full stop: the messages built from it add their own.
    let description = error.localizedDescription
    return description.hasSuffix(".") ? String(description.dropLast()) : description
}

// MARK: - File identity

/// Which file sits under a name: device, inode, size and change times. The
/// bookkeeping removes a file only while it is still the very file it saw
/// (an earlier run's, or one this run wrote), never one that has since
/// taken its name. Size and times are included because FAT and exFAT
/// volumes make inode numbers up from a file's place in its folder.
struct FileIdentity: Equatable, Sendable {
    let device: Int32
    let inode: UInt64
    let size: Int64
    let modified: timespec
    let created: timespec

    static func == (a: FileIdentity, b: FileIdentity) -> Bool {
        a.device == b.device && a.inode == b.inode && a.size == b.size
            && a.modified.tv_sec == b.modified.tv_sec && a.modified.tv_nsec == b.modified.tv_nsec
            && a.created.tv_sec == b.created.tv_sec && a.created.tv_nsec == b.created.tv_nsec
    }

    init(_ info: stat) {
        device = info.st_dev
        inode = info.st_ino
        size = info.st_size
        modified = info.st_mtimespec
        created = info.st_birthtimespec
    }

    /// The identity of the file at `url`, or nil when nothing is there (or
    /// it cannot be examined).
    static func of(_ url: URL) -> FileIdentity? {
        var info = stat()
        let found = url.withUnsafeFileSystemRepresentation { $0.map { lstat($0, &info) == 0 } ?? false }
        return found ? FileIdentity(info) : nil
    }
}

/// Renames `source` to `destination` without ever replacing a file there
/// (EEXIST instead), returning the `errno` it set, or 0. Volumes without an
/// exclusive rename (FAT, exFAT) check first and then rename, which leaves
/// a moment in which a file appearing at `destination` would be replaced.
private func renameFile(_ source: URL, to destination: URL) -> Int32 {
    source.withUnsafeFileSystemRepresentation { from in
        destination.withUnsafeFileSystemRepresentation { to in
            guard let from, let to else { return EINVAL }
            if renamex_np(from, to, UInt32(RENAME_EXCL)) == 0 { return 0 }
            let code = errno
            guard code == ENOTSUP || code == EINVAL else { return code }
            var info = stat()
            if lstat(to, &info) == 0 { return EEXIST }
            return rename(from, to) == 0 ? 0 : errno
        }
    }
}

/// `unlink(2)` returning the `errno` it set, or 0.
private func unlinkFile(_ url: URL) -> Int32 {
    url.withUnsafeFileSystemRepresentation { path in
        guard let path else { return EINVAL }
        return unlink(path) == 0 ? 0 : errno
    }
}

private func exists(_ url: URL) -> Bool { FileIdentity.of(url) != nil }

// MARK: - Stops during file work

/// Holds off a quit while a file pair is being written or swapped, so a
/// second Ctrl-C can never leave a pair half-replaced. `quitWhenSafe`
/// runs the quit at once outside such a window, or as soon as it ends.
package final class InterruptGate: @unchecked Sendable {
    private let lock = NSLock()
    private var depth = 0
    private var pendingQuit: (@Sendable () -> Void)?

    package init() {}

    /// Runs `body` with quits held off.
    package func protect<T>(_ body: () throws -> T) rethrows -> T {
        lock.lock()
        depth += 1
        lock.unlock()
        defer {
            lock.lock()
            depth -= 1
            let quit = depth == 0 ? pendingQuit : nil
            lock.unlock()
            quit?()
        }
        return try body()
    }

    /// Runs `quit` now, or when the current protected window ends. Returns
    /// true when it had to wait.
    @discardableResult
    package func quitWhenSafe(_ quit: @escaping @Sendable () -> Void) -> Bool {
        lock.lock()
        guard depth > 0 else {
            lock.unlock()
            quit()
            return false
        }
        pendingQuit = quit
        lock.unlock()
        return true
    }
}

// MARK: - The output folder of one run

/// One run's use of its output folder: the lock, the earlier files under
/// the names it plans to write, the pairs it writes, and what it removes or
/// reports when it ends.
package final class OutputFolderSession {
    /// Whether the folder could be locked against a second run.
    package enum LockState: Equatable, Sendable {
        case held
        /// The volume does not support locking (FAT, exFAT, some network
        /// volumes). The run goes on; see `OutputFolderSession` for the rules
        /// that still hold.
        case unsupported
    }

    /// An earlier file that could not be put back after a failed write.
    package struct StrandedFile: Equatable, Sendable {
        /// The name it should have.
        package let name: String
        /// The hidden name it is kept under.
        package let backup: String
        package let reason: String
    }

    /// What a finished run removed and what it left.
    package struct Ending: Equatable, Sendable {
        /// Earlier files under names this run wrote, now replaced (`--overwrite`).
        package var replaced: [String] = []
        /// Earlier files under names this run planned but did not write,
        /// removed at the end of a run that completed (`--overwrite`).
        package var removed: [String] = []
        /// Earlier files that should have been removed but could not be, with why.
        package var notRemoved: [(name: String, reason: String)] = []
        /// Names in the folder that hold files the tool writes but this run
        /// did not: they come from an earlier run (or another program).
        package var fromOtherRuns: [String] = []
        /// Earlier files left under hidden names because putting them back failed.
        package var stranded: [StrandedFile] = []

        package static func == (a: Ending, b: Ending) -> Bool {
            a.replaced == b.replaced && a.removed == b.removed && a.notRemoved.map(\.name) == b.notRemoved.map(\.name)
                && a.notRemoved.map(\.reason) == b.notRemoved.map(\.reason)
                && a.fromOtherRuns == b.fromOtherRuns && a.stranded == b.stranded
        }
    }

    package let folder: URL
    package let overwrite: Bool
    package let lockState: LockState
    /// Notes about leftovers of an interrupted run, found (and, with
    /// `--overwrite`, partly dealt with) when the session opened.
    package private(set) var startNotes: [String] = []
    /// The names this run wrote, in order.
    package private(set) var writtenNames: [String] = []
    private let gate: InterruptGate?
    private var plannedNames: [String] = []
    private var lockDescriptor: Int32 = -1
    /// Earlier files under planned names, with the identity each had when
    /// the run started; a name leaves the list once its file is gone.
    private var earlier: [String: FileIdentity] = [:]
    private var stranded: [StrandedFile] = []
    /// Earlier files that were replaced and could not then be deleted.
    private var notDiscarded: [(name: String, reason: String)] = []
    private var replaced: [String] = []

    /// Opens the output folder for a run that plans to write `plannedNames`.
    ///
    /// Takes the folder's lock (throwing `OutputFolderError` when another
    /// run holds it), looks for leftovers of an interrupted run, and lists
    /// the earlier files under planned names. A planned name that is not a
    /// regular file throws `OutputFolderError`. Call `refuseEarlierFiles()`
    /// next, after showing `startNotes`.
    package init(folder: URL, plannedNames: [String], overwrite: Bool, gate: InterruptGate? = nil) throws {
        self.folder = folder
        self.overwrite = overwrite
        self.gate = gate
        (lockState, lockDescriptor) = try Self.lock(folder)
        do {
            lookForLeftovers()
            for name in plannedNames {
                let url = folder.appendingPathComponent(name)
                var info = stat()
                let found = url.withUnsafeFileSystemRepresentation { $0.map { lstat($0, &info) == 0 } ?? false }
                guard found else { continue }
                guard info.st_mode & S_IFMT == S_IFREG else {
                    throw OutputFolderError("\(name) in the output folder is not a regular file; move it away and try again.")
                }
                earlier[name] = FileIdentity(info)
            }
            self.plannedNames = plannedNames
        } catch {
            unlock()
            throw error
        }
    }

    deinit { unlock() }

    /// Without `--overwrite`, throws `DentalSurfaceKitError.outputExists`
    /// for the first planned name that already holds a file. Separate from
    /// `init`, so the caller can show `startNotes` first.
    package func refuseEarlierFiles() throws {
        if !overwrite, let first = plannedNames.first(where: { earlier[$0] != nil }) {
            unlock()
            throw DentalSurfaceKitError.outputExists(first)
        }
    }

    /// The earlier files under planned names, sorted.
    package var earlierNames: [String] { earlier.keys.sorted() }

    // MARK: Lock

    /// An advisory lock on the folder itself, so no lock file is ever
    /// created or left behind. The system releases it when the process
    /// ends in any way, including a crash or `kill -9`.
    private static func lock(_ folder: URL) throws -> (LockState, Int32) {
        let descriptor = folder.withUnsafeFileSystemRepresentation { path in
            path.map { open($0, O_RDONLY | O_DIRECTORY | O_CLOEXEC) } ?? -1
        }
        guard descriptor >= 0 else { return (.unsupported, -1) }
        if flock(descriptor, LOCK_EX | LOCK_NB) == 0 { return (.held, descriptor) }
        let code = errno
        _ = close(descriptor)
        if code == EWOULDBLOCK { throw OutputFolderError.inUse(folder) }
        // ENOTSUP and the like: this volume cannot lock.
        return (.unsupported, -1)
    }

    /// Releases the folder's lock. Called by `finish`; safe to call twice.
    package func unlock() {
        if lockDescriptor >= 0 {
            _ = close(lockDescriptor)
            lockDescriptor = -1
        }
    }

    // MARK: Leftovers of an interrupted run

    /// Finds hidden `.earlier` and `.partial` files and empty STLs beside a
    /// sidecar. With `--overwrite` and the lock held (so no other run can be
    /// using them), a set-aside pair whose names are free is put back and
    /// incomplete `.partial` files are removed; everything else is only
    /// reported, with what to do.
    private func lookForLeftovers() {
        let entries = (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []
        var backups: [String: [String]] = [:]
        var partials: [String] = []
        for entry in entries.sorted() {
            switch OutputFileNames.leftover(named: entry) {
            case .earlier(let original): backups[original, default: []].append(entry)
            case .partial: partials.append(entry)
            case nil: break
            }
        }
        let mayAct = overwrite && lockState == .held
        let showHidden = "In Finder, press Command-Shift-. (full stop) to show hidden files."

        for stem in OutputFileNames.allStems {
            let stl = "\(stem).stl", json = "\(stem).json"
            let stlBackups = backups[stl] ?? [], jsonBackups = backups[json] ?? []
            if stlBackups.isEmpty && jsonBackups.isEmpty { continue }
            let stlFree = !exists(url(stl)), jsonFree = !exists(url(json))
            if mayAct, stlBackups.count == 1 || jsonBackups.count == 1, stlBackups.count <= 1, jsonBackups.count <= 1,
               restoreStranded(json: jsonBackups.first, stl: stlBackups.first, stem: stem) {
                continue
            }
            if !jsonFree, stlFree, !jsonBackups.isEmpty || !stlBackups.isEmpty {
                // Stopped after the new sidecar was written, before its STL.
                let hidden = (jsonBackups + stlBackups).joined(separator: " and ")
                startNotes.append("Note: \(json) has no STL beside it: a run was stopped while replacing the "
                    + "\(stem) files, before the new STL was finished. The earlier files are kept under the hidden "
                    + "name\(jsonBackups.count + stlBackups.count > 1 ? "s" : "") \(hidden). To get them back, delete "
                    + "\(json) and run again with --overwrite (or rename them yourself). \(showHidden)")
                continue
            }
            for (name, list) in [(json, jsonBackups), (stl, stlBackups)] {
                for backup in list {
                    let why: String
                    if mayAct && !(name == stl ? stlFree : jsonFree) {
                        why = "It was not put back because \(name) already exists. Keep whichever you want and "
                            + "delete the other."
                    } else if mayAct {
                        why = "It was not put back because its \(name.hasSuffix(".stl") ? "sidecar" : "STL") is "
                            + "missing or there is more than one copy. Rename it to \(name) yourself, or delete it."
                    } else if lockState != .held && overwrite {
                        why = "It was not put back because this volume cannot be locked, so another run might "
                            + "still be using it. Rename it to \(name) yourself, or delete it."
                    } else {
                        why = "Rename it to \(name) to get it back (run with --overwrite to have this done for "
                            + "you when the names are free), or delete it."
                    }
                    startNotes.append("Note: \(backup) is the earlier \(name), left under a hidden name by a run "
                        + "that was stopped while replacing it. \(why) \(showHidden)")
                }
            }
        }
        for partial in partials {
            if mayAct, unlinkFile(url(partial)) == 0 {
                startNotes.append("Removed \(partial): an incomplete STL left by a run that was stopped while writing it.")
            } else {
                startNotes.append("Note: \(partial) is an incomplete STL left by a run that was stopped while "
                    + "writing it; it is safe to delete. \(showHidden)")
            }
        }
        // FAT and exFAT: a stop between reserving the STL's name and moving
        // the finished file over it leaves an empty STL beside its sidecar.
        for stem in OutputFileNames.allStems {
            let stl = "\(stem).stl", json = "\(stem).json"
            if FileIdentity.of(url(stl))?.size == 0, exists(url(json)) {
                startNotes.append("Note: \(stl) is empty: a run was stopped just before the file was finished, "
                    + "so its sidecar \(json) describes a surface that was never written. Delete both files, or run "
                    + "again with --overwrite (and the same --structures and --style) to replace them.")
            }
        }
    }

    /// Puts set-aside files back under their own names, sidecar first, when
    /// those names are free. Two cases are restored: a pair whose names are
    /// both free (the run was stopped after setting both aside), and an STL
    /// alone whose sidecar is still in place (stopped between the two). A
    /// sidecar alone is not: its STL is gone, so it describes nothing.
    /// Returns false, having put nothing half back, otherwise.
    private func restoreStranded(json jsonBackup: String?, stl stlBackup: String?, stem: String) -> Bool {
        let json = "\(stem).json", stl = "\(stem).stl"
        guard !exists(url(stl)) else { return false }
        let restored: Bool = gate.protect {
            switch (jsonBackup, stlBackup) {
            case let (jsonBackup?, stlBackup?):
                guard !exists(url(json)), renameFile(url(jsonBackup), to: url(json)) == 0 else { return false }
                if renameFile(url(stlBackup), to: url(stl)) == 0 { return true }
                // Keep the pair together: the sidecar goes back to its hidden name.
                _ = renameFile(url(json), to: url(jsonBackup))
                return false
            case let (nil, stlBackup?):
                return exists(url(json)) && renameFile(url(stlBackup), to: url(stl)) == 0
            default:
                return false
            }
        }
        guard restored else { return false }
        startNotes.append(jsonBackup == nil
            ? "Put back \(stl): an earlier run was stopped while replacing it and had left it under a hidden name."
            : "Put back \(stl) and \(json): an earlier run was stopped while replacing them and had left them under "
                + "hidden names.")
        return true
    }

    private func url(_ name: String) -> URL { folder.appendingPathComponent(name) }

    // MARK: Writing a pair

    /// Writes one surface's sidecar and then its STL under `stem`, replacing
    /// an earlier pair under those names (`--overwrite`). Quits are held off
    /// for the whole swap.
    ///
    /// The earlier STL is set aside before its sidecar. If either cannot be
    /// moved, nothing is written and the error names the file and the cause.
    /// If the new STL cannot be written (or the run is stopped), the new
    /// sidecar is removed and the earlier pair is put back, sidecar first;
    /// what cannot be put back is listed in `finish`'s `stranded`. A name
    /// that is taken by a file that was not there when the run started
    /// throws `OutputFolderError`, and that file is left alone. Any other
    /// error from `writeSTL` (a full disk, a disk error, invalid geometry)
    /// throws `OutputFolderError.cannotWrite` naming the STL, except
    /// `CancellationError`, which is passed on.
    package func writePair(stem: String, sidecar: Data, writeSTL: (URL) throws -> Void) throws {
        try gate.protect {
            let stl = "\(stem).stl", json = "\(stem).json"
            let setAside = try setAsidePair(stl: stl, json: json)
            let written: FileIdentity
            do {
                written = try writeExclusively(sidecar, to: json)
            } catch {
                putBack(setAside)
                throw error
            }
            do {
                try writeSTL(url(stl))
            } catch {
                // Only the sidecar this run has just written is removed.
                if FileIdentity.of(url(json)) == written { _ = unlinkFile(url(json)) }
                putBack(setAside)
                if case DentalSurfaceKitError.outputExists = error { throw OutputFolderError.appeared(stl) }
                if let posix = error as? POSIXError, posix.code == .EEXIST { throw OutputFolderError.appeared(stl) }
                if error is CancellationError { throw error }
                // A full disk, a disk error or invalid geometry: named as this
                // file's problem, so the caller can note it and carry on with
                // the other structures.
                throw OutputFolderError.cannotWrite(stl, because: fileProblem(error, at: url(stl)))
            }
            writtenNames += [stl, json]
            // The earlier pair is replaced: delete its hidden copies, STL first.
            for moved in setAside {
                let code = unlinkFile(url(moved.backup))
                if code == 0 || code == ENOENT {
                    replaced.append(moved.name)
                } else {
                    notDiscarded.append((moved.name, "it is kept as the hidden file \(moved.backup) because it "
                        + "could not be deleted: \(fileProblem(code, at: url(moved.backup)))"))
                }
            }
        }
    }

    private struct Moved { let name: String; let backup: String }

    /// Moves the earlier STL and then the earlier sidecar to hidden names.
    /// Returned in the order moved (STL first).
    private func setAsidePair(stl: String, json: String) throws -> [Moved] {
        var moved: [Moved] = []
        for name in [stl, json] {
            guard let identity = earlier[name] else {
                // Not there at the start; it must not be there now either.
                if exists(url(name)) { putBack(moved); throw OutputFolderError.appeared(name) }
                continue
            }
            guard let now = FileIdentity.of(url(name)) else {
                // Deleted since the run started: already gone.
                earlier[name] = nil
                continue
            }
            guard now == identity else { putBack(moved); throw OutputFolderError.appeared(name) }
            let backup = OutputFileNames.backupName(for: name)
            let code = renameFile(url(name), to: url(backup))
            if code == ENOENT {
                earlier[name] = nil
                continue
            }
            guard code == 0 else {
                putBack(moved)
                // If the STL could not be moved, its sidecar was not touched.
                throw OutputFolderError.cannotReplace(name, because: fileProblem(code, at: url(name)),
                                                      keptPartner: exists(url(OutputFileNames.partner(of: name))))
            }
            earlier[name] = nil
            moved.append(Moved(name: name, backup: backup))
        }
        return moved
    }

    /// Puts set-aside files back, sidecar before STL. An STL is put back
    /// only when its sidecar is in place, so a failure never leaves an STL
    /// alone; anything not put back is recorded as stranded.
    private func putBack(_ moved: [Moved]) {
        var failedSidecar = false
        for file in moved.reversed() {
            let isSTL = file.name.hasSuffix(".stl")
            if isSTL, failedSidecar {
                stranded.append(StrandedFile(name: file.name, backup: file.backup,
                                             reason: "its sidecar could not be put back first"))
                continue
            }
            let code = renameFile(url(file.backup), to: url(file.name))
            if code == 0 {
                earlier[file.name] = FileIdentity.of(url(file.name))
            } else {
                if !isSTL { failedSidecar = true }
                stranded.append(StrandedFile(name: file.name, backup: file.backup,
                                             reason: fileProblem(code, at: url(file.backup))))
            }
        }
    }

    /// Writes `data` to a new file `name`, failing if anything is there.
    private func writeExclusively(_ data: Data, to name: String) throws -> FileIdentity {
        let target = url(name)
        let descriptor = target.withUnsafeFileSystemRepresentation { path in
            path.map { open($0, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0o666) } ?? -1
        }
        guard descriptor >= 0 else {
            let code = errno
            if code == EEXIST { throw OutputFolderError.appeared(name) }
            throw OutputFolderError.cannotWrite(name, because: fileProblem(code, at: target))
        }
        var failure: Int32 = 0
        data.withUnsafeBytes { bytes in
            var offset = 0
            while offset < bytes.count, let base = bytes.baseAddress {
                let count = Darwin.write(descriptor, base + offset, bytes.count - offset)
                if count < 0 {
                    if errno == EINTR { continue }
                    failure = errno
                    return
                }
                offset += count
            }
        }
        var info = stat()
        if failure == 0, fstat(descriptor, &info) != 0 { failure = errno }
        // A failed close can mean written bytes never reached the file.
        if close(descriptor) != 0, failure == 0 { failure = errno }
        guard failure == 0 else {
            _ = unlinkFile(target)
            throw OutputFolderError.cannotWrite(name, because: fileProblem(failure, at: target))
        }
        return FileIdentity(info)
    }

    // MARK: Ending

    /// Ends the run's use of the folder and releases the lock.
    ///
    /// A run that `completed` (it was neither stopped nor ended by an error)
    /// and wrote at least one pair removes the earlier files it did not
    /// replace, STL before sidecar, and never a sidecar whose STL is still
    /// there. A stopped or failed run removes nothing more. Either way,
    /// `fromOtherRuns` lists the tool's file names in the folder that this
    /// run did not write.
    package func finish(completed: Bool) -> Ending {
        var ending = Ending()
        ending.replaced = replaced
        ending.notRemoved = notDiscarded
        if completed, !writtenNames.isEmpty {
            gate.protect {
                for stem in OutputFileNames.allStems {
                    for name in OutputFileNames.names(forStem: stem) {
                        guard let identity = earlier[name] else { continue }
                        let target = url(name)
                        guard let now = FileIdentity.of(target) else { earlier[name] = nil; continue }
                        guard now == identity else {
                            earlier[name] = nil
                            continue  // Another file took the name: not ours to remove.
                        }
                        if name.hasSuffix(".json"), exists(url(OutputFileNames.partner(of: name))) {
                            ending.notRemoved.append((name, "its STL is still in place, and a sidecar is never "
                                + "removed while its STL is there"))
                            continue
                        }
                        let code = unlinkFile(target)
                        if code == 0 || code == ENOENT {
                            if code == 0 { ending.removed.append(name) }
                            earlier[name] = nil
                        } else {
                            ending.notRemoved.append((name, fileProblem(code, at: target)))
                        }
                    }
                }
            }
        }
        let written = Set(writtenNames)
        ending.fromOtherRuns = OutputFileNames.allNames.filter { !written.contains($0) && exists(url($0)) }
        ending.stranded = stranded.filter { exists(url($0.backup)) }
        unlock()
        return ending
    }
}

private extension Optional where Wrapped == InterruptGate {
    /// Runs `body` inside the gate's protected window, or directly without a gate.
    func protect<T>(_ body: () throws -> T) rethrows -> T {
        switch self {
        case .some(let gate): try gate.protect(body)
        case .none: try body()
        }
    }
}
