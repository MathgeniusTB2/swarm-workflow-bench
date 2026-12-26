#!/usr/bin/env python3
"""Procedural Summit Astrolabe & Sky-Portal Beacon builder for Blender 3.4.1.

CLI contract:
  blender --background --python-exit-code 1 --python build_landmark.py -- --out-glb <path.glb> --render-dir <dir>
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector


# ---------------------------------------------------------------------------
# CLI Parsing
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    ap = argparse.ArgumentParser(description="Build Summit Astrolabe landmark")
    ap.add_argument("--out-glb", type=Path, required=True)
    ap.add_argument("--render-dir", type=Path, required=True)
    return ap.parse_args(argv)


# ---------------------------------------------------------------------------
# Scene Cleanup & Material Helpers
# ---------------------------------------------------------------------------
def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_pbr_mat(
    name: str,
    base_color: tuple[float, float, float, float],
    metallic: float = 0.0,
    roughness: float = 0.5,
    emission_color: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission_color is not None and emission_strength > 0.0:
        bsdf.inputs["Emission"].default_value = emission_color
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_crystal_mat(
    name: str,
    base_color: tuple[float, float, float, float] = (0.02, 0.48, 0.94, 1.0),
    emission_color: tuple[float, float, float, float] = (0.05, 0.72, 1.0, 1.0),
    emission_strength: float = 1.65,
    metallic: float = 0.16,
    roughness: float = 0.14,
    clearcoat: float = 1.0,
) -> bpy.types.Material:
    """Pure Principled BSDF constants for clean glTF 2.0 / Roblox material export."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Clearcoat"].default_value = clearcoat
    bsdf.inputs["Clearcoat Roughness"].default_value = 0.04
    bsdf.inputs["Emission"].default_value = emission_color
    bsdf.inputs["Emission Strength"].default_value = emission_strength
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_object(
    name: str,
    bm: bmesh.types.BMesh,
    mat: bpy.types.Material,
    smooth: bool = False,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    auto_smooth_deg: float | None = None,
) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    if smooth:
        for poly in mesh.polygons:
            poly.use_smooth = True
        if auto_smooth_deg is not None:
            mesh.use_auto_smooth = True
            mesh.auto_smooth_angle = math.radians(auto_smooth_deg)
    else:
        for poly in mesh.polygons:
            poly.use_smooth = False

    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(location)
    obj.rotation_euler = Euler(rotation, "XYZ")
    obj.data.materials.append(mat)
    bpy.context.collection.objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# Geometry Primitives (clean BMesh, zero degenerate tris, zero Z-fights)
# ---------------------------------------------------------------------------
def build_cylinder_frustum(
    segments: int,
    r_bottom: float,
    r_top: float,
    z_bottom: float,
    z_top: float,
    angle_offset: float = 0.0,
) -> bmesh.types.BMesh:
    bm = bmesh.new()
    bot_verts = []
    top_verts = []
    for i in range(segments):
        ang = angle_offset + 2.0 * math.pi * i / segments
        ca, sa = math.cos(ang), math.sin(ang)
        bot_verts.append(bm.verts.new((r_bottom * ca, r_bottom * sa, z_bottom)))
        top_verts.append(bm.verts.new((r_top * ca, r_top * sa, z_top)))
    for i in range(segments):
        ni = (i + 1) % segments
        bm.faces.new((bot_verts[i], bot_verts[ni], top_verts[ni], top_verts[i]))
    bm.faces.new(list(reversed(bot_verts)))
    bm.faces.new(top_verts)
    return bm


def build_beveled_ring(
    segments: int,
    r_inner: float,
    r_outer: float,
    z_bottom: float,
    z_top: float,
    bevel: float = 0.015,
    angle_offset: float = 0.0,
) -> bmesh.types.BMesh:
    """Create a clean closed beveled ring whose top/bottom lie in XY planes."""
    b = min(bevel, (r_outer - r_inner) * 0.3, (z_top - z_bottom) * 0.3)
    profile = [
        (r_inner, z_bottom + b),
        (r_inner + b, z_bottom),
        (r_outer - b, z_bottom),
        (r_outer, z_bottom + b),
        (r_outer, z_top - b),
        (r_outer - b, z_top),
        (r_inner + b, z_top),
        (r_inner, z_top - b),
    ]
    bm = bmesh.new()
    rings = []
    for i in range(segments):
        ang = angle_offset + 2.0 * math.pi * i / segments
        ca, sa = math.cos(ang), math.sin(ang)
        ring = [bm.verts.new((r * ca, r * sa, z)) for r, z in profile]
        rings.append(ring)
    n_prof = len(profile)
    for i in range(segments):
        ni = (i + 1) % segments
        for j in range(n_prof):
            nj = (j + 1) % n_prof
            bm.faces.new((rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]))
    return bm


def build_rect_bar(
    p0: Vector,
    p1: Vector,
    width: float,
    height: float,
    up_hint: Vector = Vector((0.0, 0.0, 1.0)),
) -> bmesh.types.BMesh:
    bm = bmesh.new()
    fwd = p1 - p0
    if fwd.length < 1e-6:
        return bm
    fwd.normalize()
    if abs(fwd.dot(up_hint)) > 0.98:
        up_hint = Vector((1.0, 0.0, 0.0))
    side = fwd.cross(up_hint).normalized()
    up = side.cross(fwd).normalized()
    hw = width * 0.5
    hh = height * 0.5
    offsets = [
        -side * hw - up * hh,
        side * hw - up * hh,
        side * hw + up * hh,
        -side * hw + up * hh,
    ]
    v0 = [bm.verts.new(p0 + o) for o in offsets]
    v1 = [bm.verts.new(p1 + o) for o in offsets]
    for i in range(4):
        ni = (i + 1) % 4
        bm.faces.new((v0[i], v0[ni], v1[ni], v1[i]))
    bm.faces.new(list(reversed(v0)))
    bm.faces.new(v1)
    return bm


def build_continuous_loft_curve(
    p0: Vector,
    p1: Vector,
    p2: Vector,
    p3: Vector,
    steps: int,
    radii_xy: tuple[float, float],
    taper_end: float = 0.72,
    profile_sides: int = 8,
) -> bmesh.types.BMesh:
    """Single continuous welded BMesh loft along a cubic Bezier curve."""
    bm = bmesh.new()
    pts = []
    tangents = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        pos = (mt**3) * p0 + 3.0 * (mt**2) * t * p1 + 3.0 * mt * (t**2) * p2 + (t**3) * p3
        tan = (
            3.0 * (mt**2) * (p1 - p0)
            + 6.0 * mt * t * (p2 - p1)
            + 3.0 * (t**2) * (p3 - p2)
        ).normalized()
        pts.append(pos)
        tangents.append(tan)

    rings = []
    rx0, ry0 = radii_xy
    for i in range(steps + 1):
        t = i / steps
        scale = 1.0 + (taper_end - 1.0) * t
        rx = rx0 * scale
        ry = ry0 * scale
        tan = tangents[i]
        # Construct stable radial/tangent frame using world Z-up fallback
        ref = Vector((pts[i].x, pts[i].y, 0.0))
        if ref.length < 1e-4:
            ref = Vector((1.0, 0.0, 0.0))
        else:
            ref.normalize()
        binorm = tan.cross(ref)
        if binorm.length < 1e-4:
            binorm = Vector((0.0, 1.0, 0.0))
        else:
            binorm.normalize()
        normal = binorm.cross(tan).normalized()
        ring = []
        for s in range(profile_sides):
            ang = 2.0 * math.pi * s / profile_sides
            off = normal * (rx * math.cos(ang)) + binorm * (ry * math.sin(ang))
            ring.append(bm.verts.new(pts[i] + off))
        rings.append(ring)

    for i in range(steps):
        for s in range(profile_sides):
            ns = (s + 1) % profile_sides
            bm.faces.new((rings[i][s], rings[i][ns], rings[i + 1][ns], rings[i + 1][s]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    return bm


def build_crystal_bipyramid(
    segments: int,
    radius: float,
    half_height: float,
    waist_half: float = 0.22,
    twist_rad: float = 0.14,
) -> bmesh.types.BMesh:
    bm = bmesh.new()
    top_tip = bm.verts.new((0.0, 0.0, half_height))
    bot_tip = bm.verts.new((0.0, 0.0, -half_height))
    upper = []
    lower = []
    for i in range(segments):
        ang = 2.0 * math.pi * i / segments
        upper.append(bm.verts.new((radius * math.cos(ang + twist_rad * 0.5), radius * math.sin(ang + twist_rad * 0.5), waist_half)))
        lower.append(bm.verts.new((radius * math.cos(ang - twist_rad * 0.5), radius * math.sin(ang - twist_rad * 0.5), -waist_half)))
    for i in range(segments):
        ni = (i + 1) % segments
        bm.faces.new((upper[i], upper[ni], top_tip))
        bm.faces.new((lower[ni], lower[i], bot_tip))
        bm.faces.new((lower[i], lower[ni], upper[ni], upper[i]))
    return bm


# ---------------------------------------------------------------------------
# Architectural Sub-Assemblies
# ---------------------------------------------------------------------------
def build_dais_and_inlays(mats: dict[str, bpy.types.Material]) -> None:
    # Lower stepped basalt plinth (flush down to z = -0.44)
    make_object(
        "Dais_LowerPlinth",
        build_cylinder_frustum(48, 4.92, 4.82, -0.44, -0.22),
        mats["basalt_dark"],
        smooth=True,
        auto_smooth_deg=35.0,
    )
    # Stone trim band between lower and upper dais (bottom clear of -0.22 plinth top)
    make_object(
        "Dais_TrimCollar",
        build_beveled_ring(32, 4.46, 4.76, -0.214, -0.055, bevel=0.02),
        mats["stone_trim"],
        smooth=False,
    )
    # Main walkable upper dais: flat top at EXACTLY z = 0.0 (bottom clear of TrimCollar -0.214)
    make_object(
        "Dais_MainDeck",
        build_cylinder_frustum(32, 4.62, 4.56, -0.202, 0.0),
        mats["basalt_dark"],
        smooth=False,
    )
    # Outer subtle carved stone rim curb (strictly outside button pads r=4.36..4.56, height 0.03)
    make_object(
        "Dais_OuterCurb",
        build_beveled_ring(48, 4.38, 4.55, 0.004, 0.038, bevel=0.008),
        mats["stone_trim"],
        smooth=True,
        auto_smooth_deg=35.0,
    )
    # Inner Brass Floor Inlay Ring: r = 2.28..2.42 (clear of pedestal AND buttons AND piers)
    make_object(
        "Floor_BrassInlayRing",
        build_beveled_ring(40, 2.28, 2.42, 0.004, 0.028, bevel=0.006),
        mats["brass_satin"],
        smooth=True,
    )
    # Secondary inner decorative brass ring around pedestal base: r = 1.44..1.52
    make_object(
        "Floor_PedestalBrassRing",
        build_beveled_ring(36, 1.44, 1.52, 0.004, 0.026, bevel=0.005),
        mats["brass_bright"],
        smooth=True,
    )
    # 8 Radial brass compass spokes between pedestal ring (1.53) and main inlay ring (2.27)
    for i in range(8):
        ang = i * math.pi / 4.0
        d = Vector((math.cos(ang), math.sin(ang), 0.0))
        width = 0.075 if i % 2 == 0 else 0.045
        make_object(
            f"Floor_CompassSpoke_{i}",
            build_rect_bar(d * 1.53 + Vector((0, 0, 0.017)), d * 2.27 + Vector((0, 0, 0.017)), width, 0.018),
            mats["brass_satin"],
            smooth=False,
        )
    # 3 Subtle directional brass walkway strips pointing from inlay ring toward each button pad
    for bname, bx, by in [
        ("Astro_Beam", -3.0, -1.9),
        ("Astro_Ascend", 3.0, -1.9),
        ("Astro_Relic", 0.0, 3.7),
    ]:
        vec = Vector((bx, by, 0.0))
        dist = vec.length
        u = vec.normalized()
        p_start = u * 2.43 + Vector((0, 0, 0.014))
        p_end = u * (dist - 0.59) + Vector((0, 0, 0.014))
        make_object(
            f"Floor_PadRunner_{bname}",
            build_rect_bar(p_start, p_end, 0.14, 0.016),
            mats["brass_satin"],
            smooth=False,
        )
    # 6 Evenly spaced symmetric radial stone seam ribs between Floor_BrassInlayRing (r=2.42) and Dais_OuterCurb (r=4.38)
    # Azimuths (0, 60, 120, 180, 240, 300 deg) are clear of all 3 button pads (90, 212.3, 327.7 deg) and both lantern piers (38, 142 deg)
    # Bottom at z=0.002 keeps clean vertical gap above z=0.0 deck (zero Z-fighting).
    for idx, deg in enumerate((0.0, 60.0, 120.0, 180.0, 240.0, 300.0)):
        ang = math.radians(deg)
        d = Vector((math.cos(ang), math.sin(ang), 0.0))
        make_object(
            f"Floor_SeamRib_{idx}",
            build_rect_bar(d * 2.44 + Vector((0.0, 0.0, 0.009)), d * 4.36 + Vector((0.0, 0.0, 0.009)), 0.055, 0.014),
            mats["stone_trim"],
            smooth=False,
        )


def build_button_pads(mats: dict[str, bpy.types.Material]) -> None:
    pads = [
        ("Astro_Beam", -3.0, -1.9, mats["pad_cyan"]),
        ("Astro_Ascend", 3.0, -1.9, mats["pad_gold"]),
        ("Astro_Relic", 0.0, 3.7, mats["pad_emerald"]),
    ]
    for name, bx, by, accent_mat in pads:
        # Octagonal stone bezel base sitting cleanly above z=0.0 (start at 0.005 to avoid Z-fight)
        make_object(
            f"Pad_{name}_Base",
            build_cylinder_frustum(16, 0.57, 0.53, 0.005, 0.042),
            mats["stone_trim"],
            smooth=False,
            location=(bx, by, 0.0),
        )
        # Smooth brass collar rim
        make_object(
            f"Pad_{name}_BrassRim",
            build_beveled_ring(24, 0.39, 0.50, 0.025, 0.068, bevel=0.008),
            mats["brass_bright"],
            smooth=True,
            location=(bx, by, 0.0),
        )
        # Glowing emissive button cap (clear height <= 0.088)
        make_object(
            f"Pad_{name}_Glow",
            build_cylinder_frustum(24, 0.385, 0.365, 0.044, 0.086),
            accent_mat,
            smooth=True,
            location=(bx, by, 0.0),
        )
        # Crisp center glyph ring (dark bronze on amber Astro_Ascend for high contrast)
        glyph_mat = mats["bronze_dark"] if name == "Astro_Ascend" else mats["brass_bright"]
        make_object(
            f"Pad_{name}_Glyph",
            build_beveled_ring(16, 0.14, 0.19, 0.088, 0.108, bevel=0.004),
            glyph_mat,
            smooth=True,
            location=(bx, by, 0.0),
        )


def build_rear_lantern_piers(mats: dict[str, bpy.types.Material]) -> None:
    # 2 Rear-flank lantern piers at 38 deg and 142 deg (explicitly clear of hero_3q, button_closeup, and side_elev pedestal)
    r_pier = 4.02
    for idx, deg in enumerate((38.0, 142.0)):
        ang = math.radians(deg)
        px = r_pier * math.cos(ang)
        py = r_pier * math.sin(ang)
        tag = f"Pier_{idx}"
        # Stone plinth
        make_object(
            f"{tag}_Base",
            build_cylinder_frustum(8, 0.34, 0.28, 0.005, 0.24, angle_offset=math.pi / 8.0),
            mats["basalt_dark"],
            smooth=False,
            location=(px, py, 0.0),
        )
        # Brass foot collar
        make_object(
            f"{tag}_FootCollar",
            build_beveled_ring(16, 0.18, 0.27, 0.242, 0.31, bevel=0.01),
            mats["brass_satin"],
            smooth=True,
            location=(px, py, 0.0),
        )
        # Tapered octagonal stone shaft
        make_object(
            f"{tag}_Shaft",
            build_cylinder_frustum(8, 0.22, 0.17, 0.312, 1.48, angle_offset=math.pi / 8.0),
            mats["stone_trim"],
            smooth=False,
            location=(px, py, 0.0),
        )
        # Brass lantern tray
        make_object(
            f"{tag}_Tray",
            build_cylinder_frustum(16, 0.22, 0.26, 1.482, 1.59),
            mats["brass_satin"],
            smooth=True,
            location=(px, py, 0.0),
        )
        # Glowing lantern crystal
        make_object(
            f"{tag}_Flame",
            build_cylinder_frustum(12, 0.12, 0.12, 1.595, 1.94),
            mats["gold_glow"],
            smooth=True,
            location=(px, py, 0.0),
        )
        # 4 Slim brass lantern mullions (sunk cleanly inside tray & cap base to avoid Z-fight)
        for m in range(4):
            ma = ang + m * math.pi / 2.0 + math.pi / 4.0
            mx = px + 0.175 * math.cos(ma)
            my = py + 0.175 * math.sin(ma)
            make_object(
                f"{tag}_Mullion_{m}",
                build_rect_bar(Vector((mx, my, 1.56)), Vector((mx, my, 1.98)), 0.032, 0.032),
                mats["brass_bright"],
                smooth=False,
            )
        # Brass lantern roof cornice
        make_object(
            f"{tag}_CapBase",
            build_cylinder_frustum(8, 0.28, 0.18, 1.945, 2.08, angle_offset=math.pi / 8.0),
            mats["brass_satin"],
            smooth=False,
            location=(px, py, 0.0),
        )
        # Stone/brass pyramidal finial tip
        make_object(
            f"{tag}_Finial",
            build_cylinder_frustum(8, 0.15, 0.025, 2.082, 2.28, angle_offset=math.pi / 8.0),
            mats["brass_bright"],
            smooth=True,
            location=(px, py, 0.0),
        )


def build_pedestal_and_buttresses(mats: dict[str, bpy.types.Material]) -> None:
    # Stepped lower circular stone base
    make_object(
        "Pedestal_Lower",
        build_cylinder_frustum(32, 1.34, 1.18, 0.005, 0.28),
        mats["basalt_dark"],
        smooth=False,
    )
    make_object(
        "Pedestal_MidStep",
        build_cylinder_frustum(32, 1.12, 0.96, 0.282, 0.56),
        mats["stone_trim"],
        smooth=False,
    )
    # Smooth brass lower collar
    make_object(
        "Pedestal_LowerCollar",
        build_beveled_ring(32, 0.72, 1.02, 0.562, 0.70, bevel=0.022),
        mats["brass_satin"],
        smooth=True,
    )
    # Tapered stone pedestal waist
    make_object(
        "Pedestal_Waist",
        build_cylinder_frustum(32, 0.78, 0.62, 0.702, 1.56),
        mats["basalt_dark"],
        smooth=False,
    )
    # 8 Vertical brass inlay ribs around the waist
    for i in range(8):
        ang = i * math.pi / 4.0
        ca, sa = math.cos(ang), math.sin(ang)
        p0 = Vector((0.77 * ca, 0.77 * sa, 0.70))
