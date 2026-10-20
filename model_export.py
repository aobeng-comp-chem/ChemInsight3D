"""Export the 3D scene (isosurface lobes, atoms, bonds) as a model file.

Formats:
    gltf  glTF 2.0, one self-contained file; colours as materials
    obj   Wavefront OBJ with a .mtl material file beside it
    ply   one mesh with per-vertex RGB colours
    stl   one mesh, geometry only (3D printing)

A part is {'name', 'mesh', 'color', 'opacity'}: a PolyData with either a
solid colour (RGB floats 0-1) or, when color is None, per-point RGB uint8
values in mesh['colors'] (how the viewer draws atoms and bonds). Formats with
per-object materials get one solid-colour part per distinct colour.
Coordinates are scaled by `scale` (bohr -> angstrom for the viewer's cubes).
"""
import os

import numpy as np
import pyvista as pv

FORMATS = ("gltf", "obj", "ply", "stl")
FORMAT_FILTERS = {
    "gltf": "glTF 2.0 (*.gltf)",
    "obj": "Wavefront OBJ (*.obj)",
    "ply": "PLY with colours (*.ply)",
    "stl": "STL, geometry only (*.stl)",
}


def _triangles(mesh):
    """A triangulated surface copy of mesh, without lines or vertices."""
    surf = mesh.extract_surface(algorithm=None) if not isinstance(mesh, pv.PolyData) else mesh
    return surf.triangulate().clean()


def split_by_color(part):
    """
    Solid-colour parts from a part coloured per point: each triangle takes
    the colour of its first point (every sphere and bond half in the viewer
    is one colour), and triangles are grouped by colour.
    """
    if part.get("color") is not None:
        return [part]
    mesh = _triangles(part["mesh"])
    if mesh.n_cells == 0:
        return []
    colors = np.asarray(mesh.point_data["colors"])[:, :3]
    first = mesh.faces.reshape(-1, 4)[:, 1]
    cell_colors = colors[first]
    out = []
    for color in np.unique(cell_colors, axis=0):
        ids = np.flatnonzero(np.all(cell_colors == color, axis=1))
        piece = mesh.extract_cells(ids).extract_surface(algorithm=None)
        out.append({"name": f"{part['name']}_{len(out) + 1}", "mesh": piece,
                    "color": tuple(float(c) / 255.0 for c in color),
                    "opacity": part.get("opacity", 1.0)})
    return out


def _scaled(mesh, scale):
    m = _triangles(mesh).copy()
    m.points = np.asarray(m.points) * scale
    return m


def solid_parts(parts, scale=1.0):
    """Every part as non-empty, triangulated, scaled solid-colour pieces."""
    out = []
    for part in parts:
        if part["mesh"] is None or part["mesh"].n_points == 0:
            continue
        for piece in split_by_color(part):
            mesh = _scaled(piece["mesh"], scale)
            if mesh.n_cells:
                out.append({**piece, "mesh": mesh})
    return out


def merged_mesh(parts, scale=1.0):
    """All parts in one triangle mesh with per-point RGB uint8 'colors'."""
    meshes = []
    for part in solid_parts(parts, scale):
        mesh = part["mesh"].copy()
        rgb = np.round(np.asarray(part["color"]) * 255).astype(np.uint8)
        mesh.point_data.clear()
        mesh.point_data["colors"] = np.tile(rgb, (mesh.n_points, 1))
        meshes.append(mesh)
    if not meshes:
        raise ValueError("Nothing to export: the scene has no surfaces.")
    return pv.merge(meshes, merge_points=False)


def _export_with_plotter(parts, path, fmt, scale):
    plotter = pv.Plotter(off_screen=True)
    try:
        pieces = solid_parts(parts, scale)
        if not pieces:
            raise ValueError("Nothing to export: the scene has no surfaces.")
        for part in pieces:
            # Point normals, so viewers shade the surfaces smoothly.
            mesh = part["mesh"].compute_normals(cell_normals=False, split_vertices=False,
                                                auto_orient_normals=False)
            plotter.add_mesh(mesh, color=part["color"], opacity=part.get("opacity", 1.0),
                             smooth_shading=True, name=part["name"])
        if fmt == "gltf":
            # rotate_scene turns z-up into glTF's y-up; pyvista also only
            # passes the normals on when it is set.
            plotter.export_gltf(path, inline_data=True, rotate_scene=True, save_normals=True)
        else:
            plotter.export_obj(path)
            _fix_mtl_opacity(os.path.splitext(path)[0] + ".mtl")
    finally:
        plotter.close()


def _fix_mtl_opacity(mtl_path):
    """
    VTK writes opacity as 'Tr', which most tools (Blender among them) read
    as transparency, so opaque parts would vanish. Write it as the standard
    'd' (dissolve = opacity) instead.
    """
    if not os.path.exists(mtl_path):
        return
    with open(mtl_path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    lines = [("d " + ln[3:]) if ln.startswith("Tr ") else ln for ln in lines]
    with open(mtl_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def export_model(parts, path, fmt=None, scale=1.0):
    """Write parts to path as 'gltf', 'obj', 'ply' or 'stl' (default: from the extension)."""
    fmt = (fmt or os.path.splitext(path)[1].lstrip(".")).lower()
    if fmt not in FORMATS:
        raise ValueError(f"Unknown model format {fmt!r}; expected one of {FORMATS}.")
    if fmt in ("gltf", "obj"):
        _export_with_plotter(parts, path, fmt, scale)
    elif fmt == "ply":
        merged_mesh(parts, scale).save(path, binary=True, texture="colors")
    else:
        mesh = merged_mesh(parts, scale)
        mesh.point_data.clear()
        mesh.save(path, binary=True)
    return path
