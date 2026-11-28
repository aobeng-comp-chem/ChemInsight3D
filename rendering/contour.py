"""Level, slice and molecule helpers for the 2D contour viewer
(analysis_dialogs.ContourViewerDialog). Plain NumPy, no Qt or matplotlib, so
the choices behind a contour figure can be tested on their own.

Levels
------
'geometric'  value * ratio**n for n = 0 .. count-1: the usual choice for
             orbital contour figures (e.g. +/-0.03 * 2**n), since orbital
             values fall off roughly exponentially from the nuclei.
'linear'     count evenly spaced levels from value/count up to value.
Negative levels mirror the positive ones; levels the slice never reaches are
dropped, so matplotlib draws no empty contour sets.

Molecule
--------
Bonds whose two atoms lie on the slice plane are drawn as sticks, each split
at its midpoint and coloured by the atom at that end: one colour for metals,
another for everything else (the ligands).
"""
import numpy as np

LEVEL_SPACINGS = ("geometric", "linear")

# Elements counted as metals for the split stick colours: alkali and alkaline
# earth metals, Al, the transition metals, post-transition metals, the
# lanthanides and the actinides. Metalloids (B, Si, Ge, As, Sb, Te) are not.
_METAL_RANGES = ((3, 4), (11, 13), (19, 31), (37, 50), (55, 84), (87, 118))


def contour_levels(spacing, value, count, ratio=2.0):
    """The positive contour levels, ascending."""
    count = int(count)
    if count <= 0 or not value > 0:
        return np.empty(0)
    if spacing == "geometric":
        if not ratio > 1:
            raise ValueError("The ratio between geometric levels must exceed 1.")
        return float(value) * float(ratio) ** np.arange(count)
    if spacing == "linear":
        return np.linspace(float(value) / count, float(value), count)
    raise ValueError(f"Unknown level spacing {spacing!r}; expected one of {LEVEL_SPACINGS}.")


def signed_levels(levels, data_min, data_max):
    """
    (positive, negative) levels that occur in data spanning data_min..data_max,
    each ascending as matplotlib requires. Negative levels are the positive
    ones mirrored.
    """
    levels = np.sort(np.abs(np.asarray(levels, dtype=float)))
    levels = levels[levels > 0]
    positive = levels[levels <= data_max]
    negative = -levels[levels <= -data_min][::-1]
    return positive, negative


def is_metal(atomic_number):
    z = int(atomic_number)
    return any(lo <= z <= hi for lo, hi in _METAL_RANGES)


def slice_profile(data, axis):
    """Largest |value| on each slice of data perpendicular to axis (one slice at a time)."""
    n = data.shape[axis]
    return np.array([float(np.abs(np.take(data, i, axis=axis)).max()) for i in range(n)])


def best_slice_index(volumes, axis):
    """
    The slice index along axis where the summed slice maxima of volumes
    (same length along axis) peak: the plane that cuts through the largest
    orbital values, which for a planar arrangement is the molecular plane.
    """
    total = sum(slice_profile(v, axis) for v in volumes)
    return int(np.argmax(total))


def plane_bonds(bonds, axis, coord, tol, scale=1.0):
    """
    The bonds whose two atoms lie within tol of the plane where coordinate
    axis equals coord. bonds are dicts with an1, an2, c1, c2 (the viewer's
    cube['bonds']); scale converts their coordinates to the units of coord
    and tol. Returns (p1, p2, an1, an2) with p1, p2 as 3-vectors in those units.
    """
    out = []
    for bond in bonds:
        p1 = np.asarray(bond['c1'], dtype=float) * scale
        p2 = np.asarray(bond['c2'], dtype=float) * scale
        if abs(p1[axis] - coord) <= tol and abs(p2[axis] - coord) <= tol:
            out.append((p1, p2, int(bond['an1']), int(bond['an2'])))
    return out


def split_stick(p1, p2, an1, an2, metal_color, ligand_color):
    """The two halves of a bond stick as ((start, end, colour), (start, end, colour))."""
    mid = (np.asarray(p1, dtype=float) + np.asarray(p2, dtype=float)) / 2.0

    def colour(an):
        return metal_color if is_metal(an) else ligand_color

    return (p1, mid, colour(an1)), (mid, p2, colour(an2))
