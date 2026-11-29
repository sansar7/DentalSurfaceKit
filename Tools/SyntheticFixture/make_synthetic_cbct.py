#!/usr/bin/env python3
# Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Write a synthetic, jaw-shaped CBCT phantom as a DICOM series.

Usage: python3 Tools/SyntheticFixture/make_synthetic_cbct.py OUTPUT_FOLDER

The phantom is made of simple shapes: a head-sized ellipse of soft tissue,
U-shaped upper and lower "jaws" with a dense rim and softer marrow, a canal
through the lower one and fourteen cylindrical "teeth" in each arch. It is
not anatomy and not a patient: it lets you check that the package builds,
loads DICOM, runs the model and writes files without needing a real scan.
What the model labels on it means nothing clinically.

Output: 160 uncompressed DICOM files (explicit VR little endian), 256 x 256
pixels at 0.4 mm, about 21 MB. Only Python's standard library is needed.
"""

import argparse
import math
from pathlib import Path
import struct
import uuid

COLUMNS = ROWS = 256
SLICES = 160
PITCH = 0.4  # millimetres, all three axes
INTERCEPT = -1024  # stored value = HU + 1024

AIR, SOFT, MARROW, CORTEX, DENTIN, ENAMEL, CANAL = -1000, 40, 450, 1500, 1800, 2600, 30


def uid(name):
    """A stable DICOM UID derived from a name (2.25 form, PS3.5 B.2)."""
    return "2.25." + str(uuid.uuid5(uuid.NAMESPACE_URL, "dentalsurfacekit-synthetic/" + name).int)


def element(group, tag, vr, value):
    if isinstance(value, str):
        value = value.encode("ascii")
    if len(value) % 2:
        value += b"\0" if vr in ("UI", "OB", "OW") else b" "
    header = struct.pack("<HH", group, tag) + vr.encode("ascii")
    if vr in ("OB", "OW", "SQ", "UN", "UT"):
        return header + b"\0\0" + struct.pack("<I", len(value)) + value
    return header + struct.pack("<H", len(value)) + value


def arch_points(front_y, back_y, half_width, centre_x):
    """Points every 0.25 mm along a parabolic arch, front to both ends."""
    points = []
    steps = int(2 * half_width / 0.25)
    for i in range(steps + 1):
        x = centre_x - half_width + i * 0.25
        t = (x - centre_x) / half_width
        points.append((x, front_y + (back_y - front_y) * t * t))
    return points


def distance_map(points):
    """Per-pixel distance (mm) to the arch centreline, coarse-to-fine."""
    distances = [0.0] * (COLUMNS * ROWS)
    for row in range(ROWS):
        y = row * PITCH
        for column in range(COLUMNS):
            x = column * PITCH
            best = 1e9
            for px, py in points[::8]:
                d = (x - px) ** 2 + (y - py) ** 2
                if d < best:
                    best = d
            if best < 12 ** 2:  # refine only near the arch
                for px, py in points:
                    d = (x - px) ** 2 + (y - py) ** 2
                    if d < best:
                        best = d
            distances[row * COLUMNS + column] = math.sqrt(best)
    return distances


def tooth_centres(points, count=14):
    """Evenly spaced centres along the arch, with a radius per tooth type."""
    length = [0.0]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        length.append(length[-1] + math.hypot(x1 - x0, y1 - y0))
    total = length[-1]
    centres = []
    for i in range(count):
        target = total * (0.06 + 0.88 * i / (count - 1))
        j = min(range(len(length)), key=lambda k: abs(length[k] - target))
        from_front = abs(i - (count - 1) / 2)
        radius = 2.6 if from_front < 2 else (3.1 if from_front < 4 else 4.3)
        centres.append((points[j][0], points[j][1], radius))
    return centres


def build_slices():
    centre_x = COLUMNS * PITCH / 2
    head = []
    for row in range(ROWS):
        for column in range(COLUMNS):
            dx = (column * PITCH - centre_x) / 49
            dy = (row * PITCH - 52) / 47
            head.append(dx * dx + dy * dy <= 1)

    lower = arch_points(front_y=22, back_y=80, half_width=34, centre_x=centre_x)
    upper = arch_points(front_y=19, back_y=78, half_width=36, centre_x=centre_x)
    lower_distance = distance_map(lower)
    upper_distance = distance_map(upper)

    def teeth_mask(points):
        mask = [False] * (COLUMNS * ROWS)
        for tx, ty, radius in tooth_centres(points):
            for row in range(max(0, int((ty - radius) / PITCH) - 1), min(ROWS, int((ty + radius) / PITCH) + 2)):
                for column in range(max(0, int((tx - radius) / PITCH) - 1),
                                    min(COLUMNS, int((tx + radius) / PITCH) + 2)):
                    if (column * PITCH - tx) ** 2 + (row * PITCH - ty) ** 2 <= radius ** 2:
                        mask[row * COLUMNS + column] = True
        return mask

    lower_teeth = teeth_mask(lower)
    upper_teeth = teeth_mask(upper)

    # Palate: the area enclosed by the upper arch, between its two sides.
    palate = [False] * (COLUMNS * ROWS)
    for row in range(ROWS):
        y = row * PITCH
        inside = [x for x, py in upper if py <= y]
        if not inside:
            continue
        left, right = min(inside), max(inside)
        for column in range(COLUMNS):
            if left < column * PITCH < right and upper_distance[row * COLUMNS + column] > 4:
                palate[row * COLUMNS + column] = True

    def band(z):
        """One slice's HU values for height z (mm above the first slice)."""
        values = []
        for index in range(COLUMNS * ROWS):
            value = SOFT if head[index] else AIR
            if 8 <= z < 28 and lower_distance[index] <= 5.5:
                rim = lower_distance[index] > 4 or z < 9.5 or z >= 26.5
                value = CORTEX if rim else MARROW
                if 13 <= z < 15.8 and lower_distance[index] <= 1.4:
                    value = CANAL
                if z >= 17 and lower_teeth[index]:
                    value = DENTIN
            if 28 <= z < 39 and lower_teeth[index]:
                value = ENAMEL
            if 41 <= z < 52 and upper_teeth[index]:
                value = ENAMEL
            if 52 <= z < 64 and upper_distance[index] <= 6:
                rim = upper_distance[index] > 4.5 or z < 53.5 or z >= 62.5
                value = CORTEX if rim else MARROW
                if z < 61 and upper_teeth[index]:
                    value = DENTIN
            if 57 <= z < 60 and palate[index]:
                value = CORTEX
            values.append(value - INTERCEPT)
        return struct.pack("<%dH" % len(values), *values)

    cache = {}
    slices = []
    for z_index in range(SLICES):
        z = z_index * PITCH
        # Shapes change only at whole band edges; reuse identical slices.
        key = tuple(edge <= z for edge in (8, 9.5, 13, 15.8, 17, 26.5, 28, 39, 41, 52, 53.5, 57, 60, 61, 62.5, 64))
        if key not in cache:
            cache[key] = band(z)
        slices.append(cache[key])
    return slices


def write_series(folder):
    folder.mkdir(parents=True, exist_ok=False)
    study, series, frame = uid("study"), uid("series"), uid("frame")
    sop_class = "1.2.840.10008.5.1.4.1.1.2"  # CT Image Storage
    for index, pixels in enumerate(build_slices()):
        sop = uid("instance/%d" % index)
        meta = b"".join([
            element(2, 1, "OB", b"\0\1"), element(2, 2, "UI", sop_class),
            element(2, 3, "UI", sop), element(2, 16, "UI", "1.2.840.10008.1.2.1"),
            element(2, 18, "UI", uid("implementation")),
        ])
        data = bytearray(b"\0" * 128 + b"DICM" + element(2, 0, "UL", struct.pack("<I", len(meta))) + meta)
        fields = [
            (8, 8, "CS", "ORIGINAL\\PRIMARY\\AXIAL"), (8, 22, "UI", sop_class), (8, 24, "UI", sop),
            (8, 96, "CS", "CT"), (8, 4158, "LO", "SYNTHETIC JAW PHANTOM - NOT A PATIENT"),
            (16, 16, "PN", "SYNTHETIC^PHANTOM"), (16, 32, "LO", "SYNTHETIC-PHANTOM"),
            (24, 80, "DS", str(PITCH)),
            (32, 13, "UI", study), (32, 14, "UI", series), (32, 19, "IS", str(index + 1)),
            (32, 50, "DS", "0\\0\\%s" % format(index * PITCH, ".1f")), (32, 55, "DS", "1\\0\\0\\0\\1\\0"),
            (32, 82, "UI", frame),
            (40, 2, "US", struct.pack("<H", 1)), (40, 4, "CS", "MONOCHROME2"),
            (40, 16, "US", struct.pack("<H", ROWS)), (40, 17, "US", struct.pack("<H", COLUMNS)),
            (40, 48, "DS", "%s\\%s" % (PITCH, PITCH)),
            (40, 256, "US", struct.pack("<H", 16)), (40, 257, "US", struct.pack("<H", 16)),
            (40, 258, "US", struct.pack("<H", 15)), (40, 259, "US", struct.pack("<H", 0)),
            (40, 4176, "DS", "400"), (40, 4177, "DS", "3000"),
            (40, 4178, "DS", str(INTERCEPT)), (40, 4179, "DS", "1"), (40, 4180, "LO", "HU"),
        ]
        for field in fields:
            data.extend(element(*field))
        data.extend(element(0x7FE0, 0x10, "OW", pixels))
        (folder / ("slice-%03d.dcm" % (index + 1))).write_bytes(bytes(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="New folder to write the series into.")
    arguments = parser.parse_args()
    if arguments.output.exists():
        parser.exit(2, "error: %s already exists; choose a new folder.\n" % arguments.output)
    write_series(arguments.output)
    print("Wrote %d synthetic slices to %s" % (SLICES, arguments.output))


if __name__ == "__main__":
    main()
