"""How much of an orbital or density the isosurfaces enclose (the metadata panel's "Encloses").

The region inside the surfaces at +c and -c is |f| >= c, and the share is
measured with a weight w(f) on the grid:

    'orbital'   w = f^2   (an orbital psi: the probability |psi|^2)
    'density'   w = |f|   (a density rho, or a spin density)

Both are sums over grid points, so the share is of what the grid holds; a
grid that cuts off part of the orbital makes every share slightly too high.
"""
import numpy as np

WEIGHTS = ("orbital", "density")


def guess_weight(data_min, data_max, name=""):
    """
    'density' for cubes named as densities or holding no negative values
    (beyond round-off), else 'orbital'. Takes the grid's range rather than
    the grid, so a viewer can use the statistics it already keeps.

    Only a fallback: an orbital with one sign everywhere (a 1s, say) looks
    like a density here, so callers that know what a grid holds should use
    that instead.
    """
    if "DENSITY" in str(name).upper():
        return "density"
    top = max(abs(float(data_min)), abs(float(data_max)))
    return "density" if float(data_min) >= -1e-6 * top else "orbital"


def _weights(magnitudes, weight):
    if weight == "orbital":
        return magnitudes * magnitudes
    if weight == "density":
        return magnitudes
    raise ValueError(f"Unknown weight {weight!r}; expected one of {WEIGHTS}.")


def enclosed_fraction(data, isovalue, weight="orbital"):
    """Share of the weighted total inside the surfaces at +/-isovalue (0 when the grid is empty)."""
    magnitudes = np.abs(np.asarray(data, dtype=float))
    w = _weights(magnitudes, weight)
    total = float(w.sum())
    if not total > 0.0:
        return 0.0
    return float(w[magnitudes >= isovalue].sum()) / total
