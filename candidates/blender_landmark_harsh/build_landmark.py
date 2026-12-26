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
        if hasattr(mat, "cycles") and hasattr(mat.cycles, "emission_sampling"):
            mat.cycles.emission_sampling = "NONE"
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
    clearcoat_roughness: float = 0.04,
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
    bsdf.inputs["Clearcoat Roughness"].default_value = clearcoat_roughness
    bsdf.inputs["Emission"].default_value = emission_color
    bsdf.inputs["Emission Strength"].default_value = emission_strength
    if hasattr(mat, "cycles") and hasattr(mat.cycles, "emission_sampling"):
        mat.cycles.emission_sampling = "NONE"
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
        build_cylinder_frustum(32, 4.92, 4.82, -0.44, -0.22),
        mats["basalt_dark"],
        smooth=True,
        auto_smooth_deg=35.0,
    )
    # Stone trim band between lower and upper dais (bottom clear of -0.22 plinth top)
    make_object(
        "Dais_TrimCollar",
        build_beveled_ring(24, 4.46, 4.76, -0.214, -0.055, bevel=0.02),
        mats["stone_trim"],
        smooth=False,
    )
    # Main walkable upper dais: flat top at EXACTLY z = 0.0 (bottom clear of TrimCollar -0.214)
    make_object(
        "Dais_MainDeck",
        build_cylinder_frustum(32, 4.62, 4.56, -0.202, 0.0),
        mats["basalt_dark"],
        smooth=True,
        auto_smooth_deg=35.0,
    )
    # Outer subtle carved stone rim curb (strictly outside button pads r=4.36..4.56, height 0.03)
    make_object(
        "Dais_OuterCurb",
        build_beveled_ring(30, 4.38, 4.55, 0.004, 0.038, bevel=0.008),
        mats["stone_trim"],
        smooth=True,
        auto_smooth_deg=35.0,
    )
    # Inner Brass Floor Inlay Ring: r = 2.28..2.42 (clear of pedestal AND buttons AND piers)
    make_object(
        "Floor_BrassInlayRing",
        build_beveled_ring(28, 2.28, 2.42, 0.004, 0.028, bevel=0.006),
        mats["brass_satin"],
        smooth=True,
    )
    # Secondary inner decorative brass ring around pedestal base: r = 1.44..1.52
    make_object(
        "Floor_PedestalBrassRing",
        build_beveled_ring(24, 1.44, 1.52, 0.004, 0.026, bevel=0.005),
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
    # 3 Radial stone seam ribs aligned to the exact midpoint bisectors between the 3 button pads:
    # Astro_Relic (90.0 deg), Astro_Beam (212.35 deg), Astro_Ascend (327.65 deg) -> bisectors 28.8, 151.2, 270.0 deg.
    # All 3 are well clear of both lantern piers (38 and 142 deg; >=9.2 deg angular clearance).
    # Bottom at z=0.002 keeps clean vertical gap above z=0.0 deck (zero Z-fighting).
    for idx, deg in enumerate((28.8, 151.2, 270.0)):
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
            smooth=True,
            auto_smooth_deg=35.0,
            location=(bx, by, 0.0),
        )
        # Smooth brass collar rim
        make_object(
            f"Pad_{name}_BrassRim",
            build_beveled_ring(20, 0.39, 0.50, 0.025, 0.068, bevel=0.008),
            mats["brass_bright"],
            smooth=True,
            location=(bx, by, 0.0),
        )
        # Glowing emissive button cap (clear height <= 0.088)
        make_object(
            f"Pad_{name}_Glow",
            build_cylinder_frustum(20, 0.385, 0.365, 0.044, 0.086),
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
            build_cylinder_frustum(8, 0.36, 0.30, 0.005, 0.28, angle_offset=math.pi / 8.0),
            mats["basalt_dark"],
            smooth=False,
            location=(px, py, 0.0),
        )
        # Brass foot collar
        make_object(
            f"{tag}_FootCollar",
            build_beveled_ring(12, 0.20, 0.29, 0.282, 0.36, bevel=0.01),
            mats["brass_satin"],
            smooth=True,
            location=(px, py, 0.0),
        )
        # Tapered octagonal stone shaft
        make_object(
            f"{tag}_Shaft",
            build_cylinder_frustum(8, 0.24, 0.185, 0.362, 1.70, angle_offset=math.pi / 8.0),
            mats["stone_trim"],
            smooth=False,
            location=(px, py, 0.0),
        )
        # Brass lantern tray
        make_object(
            f"{tag}_Tray",
            build_cylinder_frustum(12, 0.24, 0.285, 1.702, 1.82),
            mats["brass_satin"],
            smooth=True,
            location=(px, py, 0.0),
        )
        # Glowing lantern crystal
        make_object(
            f"{tag}_Flame",
            build_cylinder_frustum(12, 0.135, 0.135, 1.825, 2.22),
            mats["gold_glow"],
            smooth=True,
            location=(px, py, 0.0),
        )
        # 4 Slim brass lantern mullions (sunk cleanly inside tray & cap base to avoid Z-fight)
        for m in range(4):
            ma = ang + m * math.pi / 2.0 + math.pi / 4.0
            mx = px + 0.195 * math.cos(ma)
            my = py + 0.195 * math.sin(ma)
            make_object(
                f"{tag}_Mullion_{m}",
                build_rect_bar(Vector((mx, my, 1.79)), Vector((mx, my, 2.26)), 0.035, 0.035),
                mats["brass_bright"],
                smooth=False,
            )
        # Brass lantern roof cornice
        make_object(
            f"{tag}_CapBase",
            build_cylinder_frustum(8, 0.31, 0.195, 2.225, 2.38, angle_offset=math.pi / 8.0),
            mats["brass_satin"],
            smooth=False,
            location=(px, py, 0.0),
        )
        # Stone/brass pyramidal finial tip
        make_object(
            f"{tag}_Finial",
            build_cylinder_frustum(8, 0.165, 0.028, 2.382, 2.62, angle_offset=math.pi / 8.0),
            mats["brass_bright"],
            smooth=True,
            location=(px, py, 0.0),
        )


def build_pedestal_and_buttresses(mats: dict[str, bpy.types.Material]) -> None:
    # Stepped lower circular stone base
    make_object(
        "Pedestal_Lower",
        build_cylinder_frustum(24, 1.34, 1.18, 0.005, 0.28),
        mats["basalt_dark"],
        smooth=True,
        auto_smooth_deg=35.0,
    )
    make_object(
        "Pedestal_MidStep",
        build_cylinder_frustum(24, 1.12, 0.96, 0.282, 0.56),
        mats["stone_trim"],
        smooth=True,
        auto_smooth_deg=35.0,
    )
    # Smooth brass lower collar
    make_object(
        "Pedestal_LowerCollar",
        build_beveled_ring(20, 0.72, 1.02, 0.562, 0.70, bevel=0.022),
        mats["brass_satin"],
        smooth=True,
    )
    # Tapered stone pedestal waist
    make_object(
        "Pedestal_Waist",
        build_cylinder_frustum(24, 0.78, 0.62, 0.702, 1.56),
        mats["basalt_dark"],
        smooth=True,
        auto_smooth_deg=35.0,
    )
    # 8 Vertical brass inlay ribs around the waist
    for i in range(8):
        ang = i * math.pi / 4.0
        ca, sa = math.cos(ang), math.sin(ang)
        p0 = Vector((0.77 * ca, 0.77 * sa, 0.70))
        p1 = Vector((0.61 * ca, 0.61 * sa, 1.56))
        make_object(
            f"Pedestal_Rib_{i}",
            build_rect_bar(p0, p1, 0.048, 0.055),
            mats["brass_bright"],
            smooth=False,
        )
    # Flared smooth brass capital cup supporting the astrolabe
    make_object(
        "Pedestal_CapitalCollar",
        build_cylinder_frustum(24, 0.64, 0.96, 1.562, 1.84),
        mats["brass_satin"],
        smooth=True,
    )
    make_object(
        "Pedestal_CapitalLip",
        build_beveled_ring(20, 0.70, 1.02, 1.842, 1.96, bevel=0.02),
        mats["brass_bright"],
        smooth=True,
    )
    # Subtle glowing pedestal energy collar ring
    make_object(
        "Pedestal_GlowBand",
        build_beveled_ring(20, 0.80, 0.90, 1.72, 1.80, bevel=0.01),
        mats["crystal_cyan"],
        smooth=True,
    )
    # Central vertical brass stem rising directly into the bottom of Outer Meridian Ring (z=1.87)
    make_object(
        "Pedestal_CenterStem",
        build_cylinder_frustum(16, 0.22, 0.16, 1.86, 2.02),
        mats["brass_bright"],
        smooth=True,
    )

    # 4 Continuous welded flying-buttress brass spines at diagonal azimuths (45, 135, 225, 315)
    for idx, deg in enumerate((45.0, 135.0, 225.0, 315.0)):
        ang = math.radians(deg)
        d = Vector((math.cos(ang), math.sin(ang), 0.0))
        p0 = d * 1.16 + Vector((0.0, 0.0, 0.20))
        p1 = d * 2.05 + Vector((0.0, 0.0, 0.85))
        p2 = d * 2.18 + Vector((0.0, 0.0, 2.15))
        p3 = d * 1.50 + Vector((0.0, 0.0, 2.68))
        # Continuous welded spline curving gracefully into the lower meridian cradle collar
        make_object(
            f"Buttress_Spine_{idx}",
            build_continuous_loft_curve(p0, p1, p2, p3, steps=12, radii_xy=(0.078, 0.064), taper_end=0.78, profile_sides=8),
            mats["brass_satin"],
            smooth=True,
        )
        # Brass anchor shoe at dais pedestal base (z=0.012 clear of Pedestal_Lower z=0.005)
        make_object(
            f"Buttress_Shoe_{idx}",
            build_cylinder_frustum(10, 0.15, 0.11, 0.012, 0.26),
            mats["brass_bright"],
            smooth=True,
            location=(1.12 * math.cos(ang), 1.12 * math.sin(ang), 0.0),
        )
        # Secondary brace strut linking waist capital to mid-spine
        s0 = d * 0.68 + Vector((0.0, 0.0, 1.56))
        s1 = d * 1.88 + Vector((0.0, 0.0, 1.62))
        brace_dir = (s1 - s0).normalized()
        brace_rot = tuple(brace_dir.to_track_quat("Z", "Y").to_euler())
        make_object(
            f"Buttress_Brace_{idx}",
            build_rect_bar(s0, s1, 0.068, 0.088),
            mats["brass_bright"],
            smooth=False,
        )
        # Clean beveled brass mounting collars at both ends (pedestal waist & curved spine)
        make_object(
            f"Buttress_BraceCollarIn_{idx}",
            build_beveled_ring(10, 0.048, 0.095, -0.045, 0.045, bevel=0.012),
            mats["brass_satin"],
            smooth=True,
            location=tuple(s0 + brace_dir * 0.07),
            rotation=brace_rot,
        )
        make_object(
            f"Buttress_BraceCollarOut_{idx}",
            build_beveled_ring(10, 0.048, 0.092, -0.045, 0.045, bevel=0.012),
            mats["brass_satin"],
            smooth=True,
            location=tuple(s1 - brace_dir * 0.06),
            rotation=brace_rot,
        )

    # Equatorial cradle collar connecting the 4 buttress tips cleanly to the outer meridian ring (at x=±1.57)
    make_object(
        "Cradle_Ring",
        build_beveled_ring(24, 1.42, 1.60, 2.61, 2.75, bevel=0.018),
        mats["brass_satin"],
        smooth=True,
    )
    # 2 Brass collar/gusset brackets anchoring Cradle_Ring (z=2.61..2.75, r=1.42..1.60)
    # cleanly to Astro_OuterMeridian (x=±1.47..±1.67, y=±0.072 at z=2.68) with zero coplanar overlap
    for side_idx, sx in enumerate((-1.0, 1.0)):
        make_object(
            f"Cradle_GussetBracket_{side_idx}",
            build_rect_bar(
                Vector((sx * 1.56, 0.0, 2.57)),
                Vector((sx * 1.56, 0.0, 2.79)),
                0.21,
                0.25,
            ),
            mats["brass_bright"],
            smooth=False,
        )
        make_object(
            f"Cradle_GussetPin_{side_idx}",
            build_cylinder_frustum(10, 0.036, 0.036, -0.132, 0.132),
            mats["brass_satin"],
            smooth=True,
            location=(sx * 1.57, 0.0, 2.68),
            rotation=(math.pi / 2.0, 0.0, 0.0),
        )


def build_astrolabe_and_beacon(mats: dict[str, bpy.types.Material]) -> None:
    center = Vector((0.0, 0.0, 3.85))

    # 1. Outer Meridian Ring (vertical in XZ plane, zero parallax interference with Astro_Beam pad)
    make_object(
        "Astro_OuterMeridian",
        build_beveled_ring(32, 1.88, 2.04, -0.072, 0.072, bevel=0.018),
        mats["brass_satin"],
        smooth=True,
        location=tuple(center),
        rotation=(math.pi / 2.0, 0.0, 0.0),
    )
    # 12 Brass degree bosses around outer meridian ring
    for i in range(12):
        ang = i * (2.0 * math.pi / 12.0)
        bx = 2.04 * math.cos(ang)
        bz = center.z + 2.04 * math.sin(ang)
        if i in (3, 9):
            continue  # top/bottom covered by finial socket and stem
        make_object(
            f"Astro_MeridianBoss_{i}",
            build_cylinder_frustum(8, 0.055, 0.032, -0.035, 0.035),
            mats["brass_bright"],
            smooth=True,
            location=(bx, 0.0, bz),
            rotation=(0.0, math.pi / 2.0 - ang, 0.0),
        )

    # 2. Tilted Ecliptic Band (rotated around X axis only so X-axis pivot pins bolt cleanly with zero gap)
    ecliptic_rot = (math.radians(32.0), 0.0, 0.0)
    make_object(
        "Astro_EclipticRing",
        build_beveled_ring(28, 1.56, 1.69, -0.062, 0.062, bevel=0.015),
        mats["brass_bright"],
        smooth=True,
        location=tuple(center),
        rotation=ecliptic_rot,
    )
    # 2 Gimbal pivot pins connecting Outer Meridian (r=1.88..2.04) directly into Ecliptic Ring (r=1.56..1.69)
    for sx in (-1.0, 1.0):
        make_object(
            f"Astro_PivotPin_{int(sx > 0)}",
            build_cylinder_frustum(10, 0.055, 0.055, -0.17, 0.17),
            mats["brass_bright"],
            smooth=True,
            location=(sx * 1.78, 0.0, center.z),
            rotation=(0.0, math.pi / 2.0, 0.0),
        )

    # 3. Inner Equatorial Ring (braced directly into the crystal equatorial belt via 4 radial spokes)
    inner_rot_euler = Euler((math.radians(-22.0), math.radians(-26.0), math.radians(12.0)), "XYZ")
    inner_rot = tuple(inner_rot_euler)
    make_object(
        "Astro_InnerEquatorial",
        build_beveled_ring(28, 1.24, 1.35, -0.052, 0.052, bevel=0.012),
        mats["brass_satin"],
        smooth=True,
        location=tuple(center),
        rotation=inner_rot,
    )
    # 4 Radial brass spoke arms inside Inner Equatorial Ring connecting directly to Crystal Equatorial Belt
    rot_mat = inner_rot_euler.to_matrix()
    for i in range(4):
        ang = i * math.pi / 2.0 + math.pi / 4.0
        local_dir = Vector((math.cos(ang), math.sin(ang), 0.0))
        world_dir = rot_mat @ local_dir
        p_outer = center + world_dir * 1.27
        p_inner = center + world_dir * 0.61
        make_object(
            f"Astro_SpokeArm_{i}",
            build_rect_bar(p_inner, p_outer, 0.052, 0.068, up_hint=(rot_mat @ Vector((0.0, 0.0, 1.0)))),
            mats["brass_bright"],
            smooth=False,
        )

    # 2 Trunnion pivot pins + bearing flanges along the exact intersection axis of
    # Astro_EclipticRing (r_inner=1.56) and Astro_InnerEquatorial (r_outer=1.35)
    ecliptic_mat = Euler(ecliptic_rot, "XYZ").to_matrix()
    n_ecl = ecliptic_mat @ Vector((0.0, 0.0, 1.0))
    n_inn = rot_mat @ Vector((0.0, 0.0, 1.0))
    trunnion_axis = n_ecl.cross(n_inn).normalized()
    trunnion_rot = tuple(trunnion_axis.to_track_quat("Z", "Y").to_euler())
    for side_idx, s in enumerate((-1.0, 1.0)):
        # Solid pivot pin spanning cleanly into both rings (r=1.31..1.61)
        pin_center = center + trunnion_axis * (s * 1.46)
        make_object(
            f"Astro_TrunnionPin_{side_idx}",
            build_cylinder_frustum(10, 0.044, 0.044, -0.15, 0.15),
            mats["brass_bright"],
            smooth=True,
            location=tuple(pin_center),
            rotation=trunnion_rot,
        )
        # Inner bearing flange seated cleanly outside Astro_InnerEquatorial outer edge (r=1.352..1.400)
        make_object(
            f"Astro_TrunnionFlangeInner_{side_idx}",
            build_cylinder_frustum(12, 0.072, 0.068, -0.024, 0.024),
            mats["brass_satin"],
            smooth=True,
            location=tuple(center + trunnion_axis * (s * 1.376)),
            rotation=trunnion_rot,
        )
        # Outer bearing flange seated against Astro_EclipticRing inner edge (r=1.52..1.57)
        make_object(
            f"Astro_TrunnionFlangeOuter_{side_idx}",
            build_cylinder_frustum(12, 0.072, 0.068, -0.024, 0.024),
            mats["brass_satin"],
            smooth=True,
            location=tuple(center + trunnion_axis * (s * 1.545)),
            rotation=trunnion_rot,
        )

    # Crystal Core Equatorial Brass Belt (aligned with inner ring spokes so ZERO floating parts)
    make_object(
        "Core_BrassBelt",
        build_beveled_ring(24, 0.54, 0.63, -0.075, 0.075, bevel=0.016),
        mats["brass_bright"],
        smooth=True,
        location=tuple(center),
        rotation=inner_rot,
    )

    # Central Sky-Portal Crystal Core (crisp faceted cyan-glowing bipyramid)
    make_object(
        "Core_Crystal",
        build_crystal_bipyramid(8, 0.49, 0.96, waist_half=0.22, twist_rad=0.18),
        mats["crystal_cyan"],
        smooth=False,
        location=tuple(center),
    )
    # Subtle warm gold inner equatorial halo ring around the crystal
    make_object(
        "Core_GoldHalo",
        build_beveled_ring(24, 0.70, 0.76, -0.025, 0.025, bevel=0.008),
        mats["gold_glow"],
        smooth=True,
        location=tuple(center),
        rotation=inner_rot,
    )
    # 4 Thin radial brass struts anchoring Core_GoldHalo directly to Core_BrassBelt
    # (placed at 0/90/180/270 deg, cleanly clear of the 45-deg spoke arms)
    for i in range(4):
        ang = i * math.pi / 2.0
        local_dir = Vector((math.cos(ang), math.sin(ang), 0.0))
        world_dir = rot_mat @ local_dir
        p_in = center + world_dir * 0.61
        p_out = center + world_dir * 0.73
        make_object(
            f"Core_HaloStrut_{i}",
            build_rect_bar(p_in, p_out, 0.028, 0.028, up_hint=n_inn),
            mats["brass_bright"],
            smooth=False,
        )

    # Summit Beacon Finial rising directly from top of Outer Meridian Ring (z=5.82 to z=7.78)
    make_object(
        "Beacon_Socket",
        build_cylinder_frustum(16, 0.24, 0.16, 5.76, 6.08),
        mats["brass_satin"],
        smooth=True,
    )
    make_object(
        "Beacon_Collar",
        build_beveled_ring(16, 0.11, 0.185, 6.082, 6.165, bevel=0.010),
        mats["brass_bright"],
        smooth=True,
    )
    make_object(
        "Beacon_SpireShaft",
        build_cylinder_frustum(12, 0.11, 0.04, 6.167, 7.12),
        mats["brass_satin"],
        smooth=True,
    )
    # Summit Sky-Portal Crystal Jewel
    make_object(
        "Beacon_Jewel",
        build_crystal_bipyramid(8, 0.20, 0.36, waist_half=0.08, twist_rad=0.15),
        mats["crystal_cyan"],
        smooth=False,
        location=(0.0, 0.0, 7.42),
    )
    # 4 slim brass crown prongs cradling the summit jewel
    for i in range(4):
        ang = i * math.pi / 2.0 + math.pi / 4.0
        ca, sa = math.cos(ang), math.sin(ang)
        make_object(
            f"Beacon_Prong_{i}",
            build_rect_bar(Vector((0.08 * ca, 0.08 * sa, 7.04)), Vector((0.23 * ca, 0.23 * sa, 7.36)), 0.028, 0.028),
            mats["brass_bright"],
            smooth=False,
        )


# ---------------------------------------------------------------------------
# World, Lighting & Cameras
# ---------------------------------------------------------------------------
def setup_world_and_lighting(scene: bpy.types.Scene) -> None:
    world = bpy.data.worlds.new("LandmarkStudioWorld")
    scene.world = world
    world.use_nodes = True
    if hasattr(world, "cycles") and hasattr(world.cycles, "sampling_method"):
        world.cycles.sampling_method = "NONE"
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    mix = nt.nodes.new("ShaderNodeMixShader")
    lp = nt.nodes.new("ShaderNodeLightPath")

    # Camera background: Window.Y gradient (works cleanly in both PERSP and ORTHO!)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.015, 0.022, 0.044, 1.0)
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = (0.052, 0.082, 0.145, 1.0)
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Strength"].default_value = 1.0

    # Non-camera studio reflection background: rich warm-amber / cool-sapphire Generated.Z gradient
    sep_env = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp_env = nt.nodes.new("ShaderNodeValToRGB")
    cr_env = ramp_env.color_ramp
    cr_env.interpolation = "LINEAR"
    cr_env.elements[0].position = 0.0
    cr_env.elements[0].color = (0.10, 0.14, 0.22, 1.0)
    cr_env.elements[1].position = 1.0
    cr_env.elements[1].color = (0.26, 0.38, 0.58, 1.0)
    stop_horizon = cr_env.elements.new(0.42)
    stop_horizon.color = (0.78, 0.50, 0.20, 1.0)
    stop_upper = cr_env.elements.new(0.70)
    stop_upper.color = (1.0, 0.86, 0.52, 1.0)
    bg_env = nt.nodes.new("ShaderNodeBackground")
    bg_env.inputs["Strength"].default_value = 1.05

    nt.links.new(tc.outputs["Window"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Y"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg_cam.inputs["Color"])
    nt.links.new(tc.outputs["Generated"], sep_env.inputs["Vector"])
    nt.links.new(sep_env.outputs["Z"], ramp_env.inputs["Fac"])
    nt.links.new(ramp_env.outputs["Color"], bg_env.inputs["Color"])
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(bg_env.outputs["Background"], mix.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    def add_sun(name: str, rot_deg: tuple[float, float, float], color: tuple[float, float, float], energy: float, angle_deg: float) -> None:
        ld = bpy.data.lights.new(name=name, type="SUN")
        ld.color = color
        ld.energy = energy
        ld.angle = math.radians(angle_deg)
        lo = bpy.data.objects.new(name=name, object_data=ld)
        lo.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), "XYZ")
        bpy.context.collection.objects.link(lo)

    def add_area(
        name: str,
        loc: tuple[float, float, float],
        target: tuple[float, float, float],
        size: float,
        color: tuple[float, float, float],
        energy: float,
    ) -> None:
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.shape = "SQUARE"
        ld.size = size
        ld.color = color
        ld.energy = energy
        lo = bpy.data.objects.new(name=name, object_data=ld)
        lo.location = Vector(loc)
        direction = Vector(target) - Vector(loc)
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lo)

    def add_point(
        name: str,
        loc: tuple[float, float, float],
        color: tuple[float, float, float],
        energy: float,
        radius: float,
    ) -> None:
        ld = bpy.data.lights.new(name=name, type="POINT")
        ld.color = color
        ld.energy = energy
        ld.shadow_soft_size = radius
        lo = bpy.data.objects.new(name=name, object_data=ld)
        lo.location = Vector(loc)
        bpy.context.collection.objects.link(lo)

    # Balanced warm-key studio rig (1 SUN key + 2 broad symmetric AREA fills + gentle 44W core cyan accent)
    add_sun("KeySun", (46.0, 0.0, 22.0), (1.0, 0.94, 0.84), 2.8, 22.0)
    add_area("FillArea_W", (-8.2, -2.5, 7.6), (0.0, 0.0, 1.8), 11.5, (0.96, 0.93, 0.88), 270.0)
    add_area("FillArea_E", (8.2, -2.5, 7.6), (0.0, 0.0, 1.8), 11.5, (1.0, 0.92, 0.82), 270.0)
    add_point("CoreGlow_Point", (0.0, 0.0, 3.85), (0.12, 0.80, 1.0), 44.0, 0.35)


def configure_cycles(scene: bpy.types.Scene) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.072
    scene.cycles.adaptive_min_samples = 8
    scene.cycles.samples = 36
    scene.cycles.max_bounces = 0
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 0
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False
    scene.cycles.sample_clamp_direct = 6.0
    scene.cycles.sample_clamp_indirect = 1.5
    scene.render.use_persistent_data = True
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "Filmic"
    scene.view_settings.look = "Medium High Contrast"
    scene.view_settings.exposure = 0.08


def make_camera(
    name: str,
    loc: tuple[float, float, float],
    target: tuple[float, float, float],
    cam_type: str = "PERSP",
    lens: float = 36.0,
    ortho_scale: float = 11.0,
    up_axis: str = "Y",
) -> bpy.types.Object:
    cd = bpy.data.cameras.new(name)
    cd.type = cam_type
    if cam_type == "PERSP":
        cd.lens = lens
    else:
        cd.ortho_scale = ortho_scale
    cd.clip_start = 0.1
    cd.clip_end = 100.0
    co = bpy.data.objects.new(name, cd)
    co.location = Vector(loc)
    direction = Vector(target) - Vector(loc)
    co.rotation_euler = direction.to_track_quat("-Z", up_axis).to_euler()
    bpy.context.collection.objects.link(co)
    return co


def render_views(scene: bpy.types.Scene, render_dir: Path) -> None:
    render_dir.mkdir(parents=True, exist_ok=True)
    cameras = [
        ("hero_3q.png", make_camera("Cam_Hero", (5.5, -11.9, 6.7), (0.0, 0.35, 2.75), "PERSP", lens=35.0)),
        ("top_down.png", make_camera("Cam_Top", (0.0, 0.0, 15.0), (0.0, 0.0, 0.0), "ORTHO", ortho_scale=11.4, up_axis="Y")),
        # True level horizontal orthographic side profile
        ("side_elev.png", make_camera("Cam_Side", (13.5, 0.0, 3.45), (0.0, 0.0, 3.45), "ORTHO", ortho_scale=10.6, up_axis="Y")),
        # Tighter lower grazing angle focused on Astro_Beam pad, brass collar, center glyph, and floor runner
        ("button_closeup.png", make_camera("Cam_Buttons", (-4.65, -4.35, 1.15), (-2.75, -1.72, 0.12), "PERSP", lens=42.0)),
    ]
    for filename, cam in cameras:
        scene.camera = cam
        scene.render.filepath = str(render_dir / filename)
        bpy.ops.render.render(write_still=True)


def export_glb(out_glb: Path) -> None:
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in bpy.context.collection.objects:
        if obj.type == "MESH":
            obj.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_materials="EXPORT",
    )


def main() -> None:
    args = parse_args()
    clear_scene()
    scene = bpy.context.scene

    mats = {
        "basalt_dark": make_pbr_mat("Mat_BasaltDark", (0.048, 0.056, 0.074, 1.0), metallic=0.0, roughness=0.78),
        "stone_trim": make_pbr_mat("Mat_StoneTrim", (0.088, 0.102, 0.132, 1.0), metallic=0.0, roughness=0.64),
        "brass_satin": make_pbr_mat("Mat_BrassSatin", (0.87, 0.63, 0.22, 1.0), metallic=0.92, roughness=0.24),
        "brass_bright": make_pbr_mat("Mat_BrassBright", (0.96, 0.74, 0.30, 1.0), metallic=0.96, roughness=0.18),
        "bronze_dark": make_pbr_mat("Mat_BronzeDark", (0.14, 0.085, 0.038, 1.0), metallic=0.86, roughness=0.34),
        "crystal_cyan": make_crystal_mat(
            "Mat_CrystalCyan",
            base_color=(0.01, 0.34, 0.90, 1.0),
            emission_color=(0.04, 0.72, 1.0, 1.0),
            emission_strength=0.76,
            metallic=0.22,
            roughness=0.04,
            clearcoat=1.0,
            clearcoat_roughness=0.02,
        ),
        "gold_glow": make_pbr_mat(
            "Mat_GoldGlow",
            (0.98, 0.56, 0.06, 1.0),
            metallic=0.1,
            roughness=0.2,
            emission_color=(1.0, 0.58, 0.08, 1.0),
            emission_strength=2.3,
        ),
        "pad_cyan": make_pbr_mat(
            "Mat_PadCyan",
            (0.01, 0.58, 1.0, 1.0),
            metallic=0.0,
            roughness=0.24,
            emission_color=(0.01, 0.64, 1.0, 1.0),
            emission_strength=1.9,
        ),
        "pad_gold": make_pbr_mat(
            "Mat_PadGold",
            (0.88, 0.28, 0.008, 1.0),
            metallic=0.0,
            roughness=0.24,
            emission_color=(0.98, 0.32, 0.012, 1.0),
            emission_strength=1.55,
        ),
        "pad_emerald": make_pbr_mat(
            "Mat_PadEmerald",
            (0.01, 0.72, 0.16, 1.0),
            metallic=0.0,
            roughness=0.24,
            emission_color=(0.01, 0.76, 0.18, 1.0),
            emission_strength=1.9,
        ),
    }

    build_dais_and_inlays(mats)
    build_button_pads(mats)
    build_rear_lantern_piers(mats)
    build_pedestal_and_buttresses(mats)
    build_astrolabe_and_beacon(mats)

    setup_world_and_lighting(scene)
    configure_cycles(scene)

    export_glb(args.out_glb)
    render_views(scene, args.render_dir)


if __name__ == "__main__":
    main()
