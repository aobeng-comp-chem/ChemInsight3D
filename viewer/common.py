"""
Constants and geometry helpers shared by the parts of the viewer
(ChemInsight3D.py and its viewer/ mixins).
"""
import numpy as np
import pyvista as pv
import vtk
from rendering import appearance as appearance


# ── Constants ─────────────────────────────────────────────────────────────────

def is_open_surface(mesh):
    """True when a surface has boundary edges, e.g. a lobe cut by the cube grid's edge."""
    if mesh is None or mesh.n_cells == 0:
        return False
    edges = mesh.extract_feature_edges(boundary_edges=True, feature_edges=False,
                                       manifold_edges=False, non_manifold_edges=False)
    return edges.n_cells > 0


def pad_grid_with_zeros(grid):
    """The same cube grid with one extra layer of zero values on every side."""
    nx, ny, nz = grid.dimensions
    values = np.asarray(grid.point_data['values']).reshape((nx, ny, nz), order='F')
    spacing = np.asarray(grid.spacing, dtype=float)
    padded = pv.ImageData(dimensions=(nx + 2, ny + 2, nz + 2), spacing=tuple(spacing),
                          origin=tuple(np.asarray(grid.origin, dtype=float) - spacing))
    padded.point_data['values'] = np.pad(values, 1).flatten(order='F')
    return padded


# Lobe phase palettes live in appearance.PALETTES.
LOBE_POS_COLOR = appearance.PALETTES_BY_ID[appearance.DEFAULT_PALETTE].positive


LOBE_NEG_COLOR = appearance.PALETTES_BY_ID[appearance.DEFAULT_PALETTE].negative


APPEARANCE_DEBOUNCE_MS = 50   # coalesce atom/bond mesh rebuilds while a slider is dragged


LABEL_MARGIN_PX = 5           # gap between an atom's drawn sphere and its label


# Cartesian surface mesh: evenly spaced x/y/z cuts, as in Mathematica's
# ListContourPlot3D. Both phases share the same levels.
GRID_LINES_PER_AXIS = 12


MESH_LINE_COLOR = (0.18, 0.18, 0.18)


MESH_LINE_WIDTH = appearance.DEFAULT_MESH_LINE_WIDTH   # default; the viewer's mesh_line_width is live


MESH_LINE_OPACITY = 0.60


# Molecular geometry is deliberately denser than the contour grid so atom
# spheres and bond tubes remain visually round at close zoom.
ATOM_SPHERE_RESOLUTION = 64


BOND_TUBE_SIDES = 48


# ── Atom radius scaling ───────────────────────────────────────────────────────

def space_filling_radius(vdw, cov):
    """Full VDW radius for CPK / Space Filling mode."""
    return vdw


# ── Molecule meshes ───────────────────────────────────────────────────────────

_UNIT_SPHERE = None


def _unit_sphere():
    """
    Unit sphere at ATOM_SPHERE_RESOLUTION as (points, normals, triangles),
    built once. The normals are the ones smooth shading would compute.
    """
    global _UNIT_SPHERE
    if _UNIT_SPHERE is None:
        s = pv.Sphere(radius=1.0, theta_resolution=ATOM_SPHERE_RESOLUTION,
                      phi_resolution=ATOM_SPHERE_RESOLUTION).compute_normals(cell_normals=False)
        _UNIT_SPHERE = (np.asarray(s.points), np.asarray(s.point_data['Normals']),
                        np.asarray(s.regular_faces))
    return _UNIT_SPHERE


def _sphere_mesh(centres, radii, colours):
    """
    All atom spheres as one PolyData: copies of the cached unit sphere,
    scaled and moved with numpy, with normals and per-point 'colors'.
    Building a pv.Sphere per atom and merging took ~2 s for 500 atoms.
    """
    pts, nrm, tri = _unit_sphere()
    n, npts = len(centres), len(pts)
    points = (pts[None] * radii[:, None, None] + centres[:, None, :]).reshape(-1, 3)
    triangles = (tri[None] + (np.arange(n) * npts)[:, None, None]).reshape(-1, 3)
    faces = np.hstack([np.full((len(triangles), 1), 3), triangles]).ravel()
    mesh = pv.PolyData(points, faces=faces)
    mesh.point_data['Normals'] = np.tile(nrm, (n, 1))
    mesh.point_data.active_normals_name = 'Normals'
    mesh.point_data['colors'] = np.repeat(colours, npts, axis=0)
    return mesh


_UNIT_TUBE = None


def _unit_tube():
    """
    Capped unit cylinder (radius 1, from z=0 to z=1, BOND_TUBE_SIDES sides) as
    (points, normals, triangles), built once. The normals are the tube
    filter's own: flat on the caps, radial on the side.
    """
    global _UNIT_TUBE
    if _UNIT_TUBE is None:
        t = pv.Line((0, 0, 0), (0, 0, 1)).tube(radius=1.0, n_sides=BOND_TUBE_SIDES).triangulate()
        _UNIT_TUBE = (np.asarray(t.points), np.asarray(t.point_data.active_normals),
                      np.asarray(t.regular_faces))
    return _UNIT_TUBE


def _tube_mesh(starts, ends, radius, colours):
    """
    All bond segments as one PolyData: copies of the cached unit tube,
    rotated, stretched and moved with numpy. Building a tube per segment and
    merging took 444 ms for 137 bonds and 42 s for 2,623.
    """
    pts, nrm, tri = _unit_tube()
    d = ends - starts
    length = np.linalg.norm(d, axis=1)
    z = d / length[:, None]
    helper = np.where(np.abs(z[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    x = np.cross(helper, z)
    x /= np.linalg.norm(x, axis=1)[:, None]
    y = np.cross(z, x)
    n, npts = len(starts), len(pts)
    points = (starts[:, None, :]
              + (pts[None, :, 0:1] * radius) * x[:, None, :]
              + (pts[None, :, 1:2] * radius) * y[:, None, :]
              + (pts[None, :, 2:3] * length[:, None, None]) * z[:, None, :]).reshape(-1, 3)
    normals = (nrm[None, :, 0:1] * x[:, None, :] + nrm[None, :, 1:2] * y[:, None, :]
               + nrm[None, :, 2:3] * z[:, None, :]).reshape(-1, 3)
    triangles = (tri[None] + (np.arange(n) * npts)[:, None, None]).reshape(-1, 3)
    faces = np.hstack([np.full((len(triangles), 1), 3), triangles]).ravel()
    mesh = pv.PolyData(points, faces=faces)
    mesh.point_data['Normals'] = normals
    mesh.point_data.active_normals_name = 'Normals'
    mesh.point_data['colors'] = np.repeat(colours, npts, axis=0)
    return mesh


def _join_meshes(a, b):
    """Two triangle meshes from _tube_mesh / _sphere_mesh as one, normals and colours kept."""
    triangles = np.vstack([a.regular_faces, b.regular_faces + a.n_points])
    faces = np.hstack([np.full((len(triangles), 1), 3), triangles]).ravel()
    mesh = pv.PolyData(np.vstack([a.points, b.points]), faces=faces)
    mesh.point_data['Normals'] = np.vstack([a.point_data['Normals'], b.point_data['Normals']])
    mesh.point_data.active_normals_name = 'Normals'
    mesh.point_data['colors'] = np.vstack([a.point_data['colors'], b.point_data['colors']])
    return mesh


# ── Cartesian grid helper ─────────────────────────────────────────────────────

def build_cartesian_grid_lines(mesh, n_lines=GRID_LINES_PER_AXIS, bounds=None):
    """Cartesian surface grid with equal physical spacing on every axis.

    The widest axis gets n_lines cuts; shorter axes get fewer cuts at the
    same spacing. Each family is centred on the shared bounds, avoiding
    crowded lines on flattened orbitals. Shared bounds across both phases
    keep the spacing consistent on small satellites and large lobes,
    without meridians converging at artificial poles. No smoothing or
    displacement changes the orbital geometry.
    """
    if mesh is None or mesh.n_points == 0:
        return pv.PolyData()
    bounds = np.asarray(mesh.bounds if bounds is None else bounds).reshape(3, 2)
    count = int(n_lines)
    widest = float(np.max(bounds[:, 1] - bounds[:, 0]))
    if count <= 0 or widest <= 0:
        return pv.PolyData()
    spacing = widest / (count + 1)
    offsets = (np.arange(count) - (count - 1) / 2.0) * spacing
    parts = []
    for axis in range(3):
        low, high = bounds[axis]
        levels = (low + high) / 2.0 + offsets
        levels = levels[(levels > low) & (levels < high)]
        if not levels.size:
            continue
        plane = vtk.vtkPlane()
        normal = np.zeros(3)
        normal[axis] = 1.0
        plane.SetNormal(*normal)
        cutter = vtk.vtkCutter()
        cutter.SetInputData(mesh)
        cutter.SetCutFunction(plane)
        for i, level in enumerate(levels):
            cutter.SetValue(i, float(level))
        # Join the triangle intersections into continuous polylines.
        stripper = vtk.vtkStripper()
        stripper.SetInputConnection(cutter.GetOutputPort())
        stripper.Update()
        lines = pv.wrap(stripper.GetOutput()).copy()
        if lines.n_points:
            parts.append(pv.PolyData(lines.points, lines=lines.lines))
    return pv.merge(parts, merge_points=False) if parts else pv.PolyData()


def _hex_to_rgb255(hex_color: str) -> np.ndarray:
    """Convert '#RRGGBB' to a (3,) uint8 array [R, G, B]."""
    h = hex_color.lstrip('#')
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)],
                    dtype=np.uint8)
