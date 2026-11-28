"""Original surface-bound Cartesian grid rendering; no orbital data edits.

The grid uses fragments of the same triangles as the lobe, rather than GL
line segments that can alternate in front of and behind an opaque surface.
The small polygon depth bias is then consistent across every grid fragment.
"""
import numpy as np

WIDTH_UNIFORM = "ciGridPixelWidth"


def apply_cartesian_grid(actor, bounds, n_lines=12, pixel_width=1.0):
    """Shade an overlay surface only at regularly spaced Cartesian cuts.

    Width is measured in pixels using fragment derivatives. The coverage
    transition antialiases each curve, with no spline approximation, vertex
    displacement, depth-function override, or change to the lobe geometry.
    """
    box = np.asarray(bounds, dtype=float).reshape(3, 2)
    spacing = np.ptp(box, axis=1).max() / (n_lines + 1)
    if spacing <= 0 or n_lines < 1:
        raise ValueError("A surface grid needs positive bounds and line count.")
    origin = box.mean(axis=1) - (n_lines - 1) * spacing / 2
    shader = actor.GetShaderProperty()
    shader.GetFragmentCustomUniforms().SetUniformf(WIDTH_UNIFORM, float(pixel_width))
    shader.AddVertexShaderReplacement(
        "//VTK::PositionVC::Dec", True,
        "//VTK::PositionVC::Dec\nout vec3 ciMeshPosition;\n", False)
    shader.AddVertexShaderReplacement(
        "//VTK::PositionVC::Impl", True,
        "//VTK::PositionVC::Impl\nciMeshPosition = vertexMC.xyz;\n", False)
    shader.AddFragmentShaderReplacement(
        "//VTK::PositionVC::Dec", True,
        "//VTK::PositionVC::Dec\nin vec3 ciMeshPosition;\n", False)
    # Authored here from the distances to a uniform lattice of planes. VTK
    # supplies the lighting/colour and ordered-transparency machinery.
    code = """//VTK::Light::Impl
    vec3 ciCoordinate = (ciMeshPosition - vec3(ORIGIN)) / SPACING;
    vec3 ciNearest = floor(ciCoordinate + vec3(0.5));
    vec3 ciDerivative = max(fwidth(ciCoordinate), vec3(1e-8));
    vec3 ciDistance = abs(ciCoordinate - ciNearest) / ciDerivative;
    float ciHalfWidth = 0.5 * ciGridPixelWidth;
    // Pixel-area coverage of a thin stroke: widths below one pixel must
    // reduce peak coverage as well as footprint, rather than stay fully dark.
    vec3 ciCoverage = clamp(vec3(ciHalfWidth + 0.5) - ciDistance, 0.0, 1.0)
                    - clamp(vec3(0.5 - ciHalfWidth) - ciDistance, 0.0, 1.0);
    ciCoverage *= step(vec3(0.0), ciNearest) * step(ciNearest, vec3(LAST));
    float ciMask = max(max(ciCoverage.x, ciCoverage.y), ciCoverage.z);
    if (ciMask < 0.001) { discard; }
    gl_FragData[0].a *= ciMask;
"""
    code = code.replace("ORIGIN", ",".join(f"{x:.12f}" for x in origin))
    code = code.replace("SPACING", f"{spacing:.12f}").replace("LAST", f"{n_lines - 1:.1f}")
    shader.AddFragmentShaderReplacement("//VTK::Light::Impl", True, code, False)


def set_grid_width(actor, pixel_width):
    """Change the grid line width of an overlay made by apply_cartesian_grid."""
    actor.GetShaderProperty().GetFragmentCustomUniforms().SetUniformf(
        WIDTH_UNIFORM, float(pixel_width))


def copy_grid_shader(source, target, scale):
    """Copy replacements and the grid width into an independent export actor."""
    import vtk
    target.GetShaderProperty().DeepCopy(source.GetShaderProperty())
    width = vtk.reference(0.0)
    uniforms = source.GetShaderProperty().GetFragmentCustomUniforms()
    if uniforms.GetUniformf(WIDTH_UNIFORM, width):
        target.GetShaderProperty().GetFragmentCustomUniforms().SetUniformf(
            WIDTH_UNIFORM, float(width) * scale)
