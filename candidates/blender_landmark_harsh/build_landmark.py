#!/usr/bin/env python3
"""Procedural Summit Astrolabe & Sky-Portal Beacon landmark builder (Blender 3.4.1).

Round 7 clean from-scratch rebuild:
- 100% unobstructed front plaza: 4 chamfered octagonal stone-and-brass lantern piers
  at 0, 55, 125, 180 deg (R = 4.10). No pier at 270 deg.
- Stepped 3-tier dark basalt & medium-slate dais (R_max = 4.85, z = -0.40..0.0)
  with recessed warm-brass top-step fillet, inner sanctuary ring, radial compass spokes,
  and subtle raised stone masonry joint ribs.
- Waisted octagonal stone & smooth 32-segment brass pedestal with 3 continuous welded
  swept flying buttresses (14 curve steps, stone body + outer brass spine) inside R = 2.20.
- Physically anchored armillary astrolabe (z_center = 5.35, z_max = 9.50) with primary/secondary
  meridian rings, tilted ecliptic band + chunky trunnion axles/bolted flanges along +-Y,
  inner gimbal ring + trunnions/flanges along ecliptic local +-X, multi-tiered faceted
  octagonal sky-portal crystal core with polar brass claws & filigree equatorial belt,
  and crowned beacon spire.
- Saturated non-blown-out emissives, Window.Y vertical twilight gradient backdrop (works in
  both perspective and orthographic cameras), and clean CPU Cycles rendering.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector


# ---------------------------------------------------------------------------
# CLI Argument Parsing
# ---------------------------------------------------------------------------
def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    ap = argparse.ArgumentParser(description="Build Summit Astrolabe landmark")
    ap.add_argument("--out-glb", required=True, help="Output GLB filepath")
    ap.add_argument("--render-dir", required=True, help="Output directory for 4 PNG renders")
    return ap.parse_args(argv)


# ---------------------------------------------------------------------------
# Scene Reset & Material Library
# ---------------------------------------------------------------------------
def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    return scene


def _set_bsdf(bsdf, name: str, val):
    if name in bsdf.inputs:
        bsdf.inputs[name].default_value = val


def make_pbr_mat(
    name: str,
    base_color=(0.5, 0.5, 0.5, 1.0),
    metallic: float = 0.0,
    roughness: float = 0.5,
    specular: float = 0.5,
    clearcoat: float = 0.0,
    emission_color=None,
    emission_strength: float = 0.0,
):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (300, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)

    _set_bsdf(bsdf, "Base Color", base_color)
    _set_bsdf(bsdf, "Metallic", metallic)
    _set_bsdf(bsdf, "Roughness", roughness)
    _set_bsdf(bsdf, "Specular", specular)
    _set_bsdf(bsdf, "Clearcoat", clearcoat)
    if clearcoat > 0.0:
        _set_bsdf(bsdf, "Clearcoat Roughness", 0.08)

    if emission_color is not None and emission_strength > 0.0:
        _set_bsdf(bsdf, "Emission", (*emission_color[:3], 1.0))
        _set_bsdf(bsdf, "Emission Strength", emission_strength)

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_crystal_mat(name: str):
    """Layered cyan-to-sapphire sky-portal crystal shader (no white blowout)."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (550, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (220, 0)

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.location = (-320, -40)
    lw.inputs["Blend"].default_value = 0.42

    mix_col = nt.nodes.new("ShaderNodeMixRGB")
    mix_col.location = (-60, 80)
    mix_col.inputs["Color1"].default_value = (0.08, 0.92, 1.00, 1.0)
    mix_col.inputs["Color2"].default_value = (0.01, 0.28, 0.72, 1.0)

    mix_str = nt.nodes.new("ShaderNodeMapRange")
    mix_str.location = (-60, -140)
    mix_str.clamp = True
    mix_str.inputs["From Min"].default_value = 0.0
    mix_str.inputs["From Max"].default_value = 1.0
    mix_str.inputs["To Min"].default_value = 1.8
    mix_str.inputs["To Max"].default_value = 0.7

    _set_bsdf(bsdf, "Base Color", (0.015, 0.42, 0.82, 1.0))
    _set_bsdf(bsdf, "Metallic", 0.12)
    _set_bsdf(bsdf, "Roughness", 0.06)
    _set_bsdf(bsdf, "Specular", 0.9)
    _set_bsdf(bsdf, "Clearcoat", 1.0)
    _set_bsdf(bsdf, "Clearcoat Roughness", 0.04)

    nt.links.new(lw.outputs["Facing"], mix_col.inputs["Fac"])
    nt.links.new(lw.outputs["Facing"], mix_str.inputs["Value"])
    nt.links.new(mix_col.outputs["Color"], bsdf.inputs["Emission"])
    nt.links.new(mix_str.outputs["Result"], bsdf.inputs["Emission Strength"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def build_materials():
    return {
        "basalt": make_pbr_mat(
            "Mat_Basalt_Riser",
            base_color=(0.026, 0.030, 0.038, 1.0),
            metallic=0.04,
            roughness=0.68,
            specular=0.45,
        ),
        "slate": make_pbr_mat(
            "Mat_Slate_Tread",
            base_color=(0.095, 0.105, 0.122, 1.0),
            metallic=0.05,
            roughness=0.52,
            specular=0.55,
        ),
        "stone_trim": make_pbr_mat(
            "Mat_Stone_Trim",
            base_color=(0.065, 0.072, 0.086, 1.0),
            metallic=0.05,
            roughness=0.56,
            specular=0.52,
        ),
        "brass": make_pbr_mat(
            "Mat_Antique_Brass",
            base_color=(0.88, 0.65, 0.23, 1.0),
            metallic=0.86,
            roughness=0.28,
            specular=0.65,
        ),
        "bronze": make_pbr_mat(
            "Mat_Dark_Bronze",
            base_color=(0.30, 0.21, 0.09, 1.0),
            metallic=0.85,
            roughness=0.36,
            specular=0.55,
        ),
        "crystal": make_crystal_mat("Mat_SkyPortal_Crystal"),
        "glow_cyan": make_pbr_mat(
            "Mat_Glow_Cyan",
            base_color=(0.00, 0.78, 1.00, 1.0),
            roughness=0.18,
            emission_color=(0.00, 0.78, 1.00),
            emission_strength=1.8,
        ),
        "glow_amber": make_pbr_mat(
            "Mat_Glow_Amber",
            base_color=(1.00, 0.46, 0.02, 1.0),
            roughness=0.18,
            emission_color=(1.00, 0.46, 0.02),
            emission_strength=1.8,
        ),
        "glow_relic": make_pbr_mat(
            "Mat_Glow_Relic",
            base_color=(0.74, 0.05, 0.98, 1.0),
            roughness=0.18,
            emission_color=(0.74, 0.05, 0.98),
            emission_strength=1.8,
        ),
        "glow_gold": make_pbr_mat(
            "Mat_Glow_Gold",
            base_color=(1.00, 0.58, 0.08, 1.0),
            roughness=0.16,
            emission_color=(1.00, 0.58, 0.06),
            emission_strength=2.2,
        ),
    }


# ---------------------------------------------------------------------------
# BMesh Geometry Helpers
# ---------------------------------------------------------------------------
def finish_mesh(bm: bmesh.types.BMesh, name: str, material, smooth: bool = False, auto_smooth_deg: float = 40.0):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    if smooth:
        for p in mesh.polygons:
            p.use_smooth = True
        mesh.use_auto_smooth = True
        mesh.auto_smooth_angle = math.radians(auto_smooth_deg)
    else:
        for p in mesh.polygons:
            p.use_smooth = False

    if material is not None:
        mesh.materials.append(material)

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def add_lathe(bm: bmesh.types.BMesh, profile: list[tuple[float, float]], segs: int,
              angle_offset: float = 0.0, cap_bottom: bool = True, cap_top: bool = True,
              center: tuple[float, float, float] = (0.0, 0.0, 0.0)):
    """Revolve an (r, z) profile around local Z."""
    cx, cy, cz = center
    rings = []
    for r, z in profile:
        ring = []
        for i in range(segs):
            a = angle_offset + (2.0 * math.pi * i) / segs
            v = bm.verts.new((cx + r * math.cos(a), cy + r * math.sin(a), cz + z))
            ring.append(v)
        rings.append(ring)

    for k in range(len(rings) - 1):
        r0 = rings[k]
        r1 = rings[k + 1]
        for i in range(segs):
            ni = (i + 1) % segs
            bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))

    if cap_bottom and profile[0][0] > 1e-5:
        bm.faces.new(list(reversed(rings[0])))
    if cap_top and profile[-1][0] > 1e-5:
        bm.faces.new(rings[-1])


def add_annulus(bm: bmesh.types.BMesh, r_in: float, r_out: float, z0: float, z1: float,
                segs: int = 64, angle_offset: float = 0.0, center=(0.0, 0.0)):
    """Closed hollow cylinder / ring."""
    cx, cy = center
    bot_in, bot_out, top_in, top_out = [], [], [], []
    for i in range(segs):
        a = angle_offset + (2.0 * math.pi * i) / segs
        ca, sa = math.cos(a), math.sin(a)
        bot_in.append(bm.verts.new((cx + r_in * ca, cy + r_in * sa, z0)))
        bot_out.append(bm.verts.new((cx + r_out * ca, cy + r_out * sa, z0)))
        top_in.append(bm.verts.new((cx + r_in * ca, cy + r_in * sa, z1)))
        top_out.append(bm.verts.new((cx + r_out * ca, cy + r_out * sa, z1)))

    for i in range(segs):
        ni = (i + 1) % segs
        bm.faces.new((bot_out[i], bot_out[ni], top_out[ni], top_out[i]))
        bm.faces.new((top_in[i], top_in[ni], bot_in[ni], bot_in[i]))
        bm.faces.new((top_out[i], top_out[ni], top_in[ni], top_in[i]))
        bm.faces.new((bot_in[i], bot_in[ni], bot_out[ni], bot_out[i]))


def add_box_oriented(bm: bmesh.types.BMesh, p0: Vector, p1: Vector, width: float, height: float,
                     up_hint: Vector = Vector((0.0, 0.0, 1.0))):
    """Add a closed box spanning from p0 to p1 with rectangular cross-section (width x height)."""
    axis = p1 - p0
    if axis.length < 1e-6:
        return
    tangent = axis.normalized()
    if abs(tangent.dot(up_hint)) > 0.98:
        up_hint = Vector((1.0, 0.0, 0.0))
    side = tangent.cross(up_hint).normalized()
    up = side.cross(tangent).normalized()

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

    bm.faces.new(list(reversed(v0)))
    bm.faces.new(v1)
    for i in range(4):
        ni = (i + 1) % 4
        bm.faces.new((v0[i], v0[ni], v1[ni], v1[i]))


def add_profile_ring(bm: bmesh.types.BMesh, radius: float, prof_pts: list[tuple[float, float]],
                     segs: int = 48, xform: Matrix = Matrix.Identity(4)):
    """Sweep a 2D closed profile (dr, dz) around a circle of given radius in XY plane, then apply xform."""
    np = len(prof_pts)
    rings = []
    for i in range(segs):
        a = (2.0 * math.pi * i) / segs
        ca, sa = math.cos(a), math.sin(a)
        ring = []
        for dr, dz in prof_pts:
            r = radius + dr
            p = xform @ Vector((r * ca, r * sa, dz))
            ring.append(bm.verts.new(p))
        rings.append(ring)

    for i in range(segs):
        ni = (i + 1) % segs
        r0 = rings[i]
        r1 = rings[ni]
        for j in range(np):
            nj = (j + 1) % np
            bm.faces.new((r0[j], r1[j], r1[nj], r0[nj]))


def chamfered_rect_profile(hw: float, hh: float, ch: float) -> list[tuple[float, float]]:
    """8-point chamfered rectangle centered at (0, 0)."""
    return [
        (-hw + ch, -hh),
        (hw - ch, -hh),
        (hw, -hh + ch),
        (hw, hh - ch),
        (hw - ch, hh),
        (-hw + ch, hh),
        (-hw, hh - ch),
        (-hw, -hh + ch),
    ]


def add_cylinder_between(bm: bmesh.types.BMesh, p0: Vector, p1: Vector, r0: float, r1: float | None = None,
                         segs: int = 16, cap0: bool = True, cap1: bool = True):
    if r1 is None:
        r1 = r0
    axis = p1 - p0
    if axis.length < 1e-6:
        return
    z_dir = axis.normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(z_dir.z) < 0.95 else Vector((1.0, 0.0, 0.0))
    x_dir = ref.cross(z_dir).normalized()
    y_dir = z_dir.cross(x_dir).normalized()

    ring0, ring1 = [], []
    for i in range(segs):
        a = (2.0 * math.pi * i) / segs
        d = x_dir * math.cos(a) + y_dir * math.sin(a)
        ring0.append(bm.verts.new(p0 + d * r0))
        ring1.append(bm.verts.new(p1 + d * r1))

    for i in range(segs):
        ni = (i + 1) % segs
        bm.faces.new((ring0[i], ring0[ni], ring1[ni], ring1[i]))
    if cap0:
        bm.faces.new(list(reversed(ring0)))
    if cap1:
        bm.faces.new(ring1)


def add_uv_sphere(bm: bmesh.types.BMesh, center: Vector, radius: float, segs: int = 16, rings: int = 10):
    mat = Matrix.Translation(center)
    bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=radius, matrix=mat)


# ---------------------------------------------------------------------------
# Architectural Components
# ---------------------------------------------------------------------------
def build_dais(mats: dict):
    """3-tier 72-segment stepped dark basalt dais with medium-slate treads & warm brass fillet."""
    segs = 72

    # Deep basalt risers (separate non-overlapping tiers for crisp material contrast)
    bm_basalt = bmesh.new()
    # Tier 1 riser: R=4.85, z=-0.40..-0.295
    add_lathe(bm_basalt, [(4.85, -0.40), (4.85, -0.295)], segs, cap_bottom=True, cap_top=False)
    # Tier 2 riser: R=4.52, z=-0.275..-0.165
    add_lathe(bm_basalt, [(4.52, -0.275), (4.52, -0.165)], segs, cap_bottom=False, cap_top=False)
    # Tier 3 riser: R=4.20, z=-0.145..-0.056
    add_lathe(bm_basalt, [(4.20, -0.145), (4.20, -0.056)], segs, cap_bottom=False, cap_top=False)
    finish_mesh(bm_basalt, "Dais_Basalt_Risers", mats["basalt"], smooth=True, auto_smooth_deg=35.0)

    # Medium-slate beveled treads / nosings and flat walkable top deck at z=0.0
    bm_slate = bmesh.new()
    # Tier 1 tread cap (with slight overhang nosing to R=4.865)
    add_lathe(bm_slate, [(4.865, -0.295), (4.865, -0.275), (4.835, -0.260), (4.50, -0.260)], segs,
              cap_bottom=False, cap_top=True)
    # Tier 2 tread cap (with slight overhang nosing to R=4.535)
    add_lathe(bm_slate, [(4.535, -0.165), (4.535, -0.145), (4.505, -0.130), (4.18, -0.130)], segs,
              cap_bottom=False, cap_top=True)
    # Tier 3 top deck walkable plate: crisp flat top at z = 0.0, bottom buried at z=-0.032 (zero Z-fight)
    add_lathe(bm_slate, [(4.218, -0.032), (4.218, -0.004), (4.192, 0.0)], segs,
              cap_bottom=True, cap_top=True)
    finish_mesh(bm_slate, "Dais_Slate_Treads", mats["slate"], smooth=False)

    # Warm-brass recessed accent fillet rim along the top dais step + inner sanctuary ring + compass spokes
    bm_brass = bmesh.new()
    # Top-step accent fillet band (z=-0.058..-0.024, R=4.185..4.235)
    add_annulus(bm_brass, 4.185, 4.235, -0.058, -0.024, segs=segs)
    # Inner sanctuary brass ring (R = 2.27..2.35, z = -0.016..0.028)
    add_annulus(bm_brass, 2.27, 2.35, -0.016, 0.028, segs=segs)
    # Inner thin sanctuary collar (R = 1.56..1.62, z = -0.018..0.024)
    add_annulus(bm_brass, 1.56, 1.62, -0.018, 0.024, segs=48)

    # Radial brass compass spokes cleanly terminating at button collars & pier plinths
    # Spokes span z = -0.008..+0.022 (never coplanar with sanctuary rings or deck z=0.0)
    button_targets = [
        (-3.0, -1.9, 0.62),  # collar outer radius
        (3.0, -1.9, 0.62),
        (0.0, 3.7, 0.62),
    ]
    for bx, by, r_stop in button_targets:
        vec = Vector((bx, by, 0.0))
        d = vec.length
        u = vec.normalized()
        p0 = u * 2.345 + Vector((0.0, 0.0, 0.007))
        p1 = u * (d - r_stop) + Vector((0.0, 0.0, 0.007))
        add_box_oriented(bm_brass, p0, p1, width=0.075, height=0.030)

    # Pier spokes at 38, 142 deg (symmetrically flanking Astro_Relic on rear arc)
    for deg in (38.0, 142.0):
        ang = math.radians(deg)
        u = Vector((math.cos(ang), math.sin(ang), 0.0))
        p0 = u * 2.345 + Vector((0.0, 0.0, 0.007))
        p1 = u * (4.10 - 0.44) + Vector((0.0, 0.0, 0.007))
        add_box_oriented(bm_brass, p0, p1, width=0.065, height=0.028)

    # Subtle front cardinal pointer bar (short, clean, stays far from front pads)
    add_box_oriented(
        bm_brass,
        Vector((0.0, -2.345, 0.007)),
        Vector((0.0, -3.72, 0.007)),
        width=0.075,
        height=0.028,
    )
    finish_mesh(bm_brass, "Dais_Brass_Inlays", mats["brass"], smooth=True, auto_smooth_deg=35.0)

    # Subtle raised stone masonry joint ribs across the outer deck (well clear of all pads & piers)
    bm_ribs = bmesh.new()
    rib_angles = [25.0, 155.0, 238.0, 302.0]
    for deg in rib_angles:
        ang = math.radians(deg)
        u = Vector((math.cos(ang), math.sin(ang), 0.0))
        p0 = u * 2.355 + Vector((0.0, 0.0, 0.003))
        p1 = u * 4.02 + Vector((0.0, 0.0, 0.003))
        add_box_oriented(bm_ribs, p0, p1, width=0.055, height=0.018)
    # 8 radial stone inlay ribs inside inner sanctuary (R=1.615..2.275)
    for k in range(8):
        ang = math.radians(k * 45.0)
        u = Vector((math.cos(ang), math.sin(ang), 0.0))
        p0 = u * 1.615 + Vector((0.0, 0.0, 0.003))
        p1 = u * 2.275 + Vector((0.0, 0.0, 0.003))
        add_box_oriented(bm_ribs, p0, p1, width=0.048, height=0.016)
    finish_mesh(bm_ribs, "Dais_Masonry_Ribs", mats["stone_trim"], smooth=False)


def build_button_pads(mats: dict):
    """Build 3 crisp walkable upgrade button pads at exact local coordinates."""
    specs = [
        ("Astro_Beam", -3.0, -1.9, mats["glow_cyan"]),
        ("Astro_Ascend", 3.0, -1.9, mats["glow_amber"]),
        ("Astro_Relic", 0.0, 3.7, mats["glow_relic"]),
    ]
    for name, bx, by, glow_mat in specs:
        # Outer dark stone beveled collar (cap_bottom=False buried cleanly in deck to eliminate Z-fight)
        bm_stone = bmesh.new()
        add_lathe(
            bm_stone,
            [(0.64, -0.015), (0.64, 0.026), (0.58, 0.062), (0.48, 0.062), (0.46, 0.044)],
            segs=24,
            cap_bottom=False,
            cap_top=False,
            center=(bx, by, 0.0),
        )
        finish_mesh(bm_stone, f"{name}_Stone_Collar", mats["basalt"], smooth=True, auto_smooth_deg=42.0)

        # Warm brass bezel ring sitting cleanly inside collar lip
        bm_brass = bmesh.new()
        add_annulus(bm_brass, 0.44, 0.505, -0.010, 0.072, segs=24, center=(bx, by))
        # 4 low cardinal bracket lugs around outer rim
        for k in range(4):
            ang = math.radians(k * 90.0 + 45.0)
            u = Vector((math.cos(ang), math.sin(ang), 0.0))
            p0 = Vector((bx, by, 0.032)) + u * 0.47
            p1 = Vector((bx, by, 0.032)) + u * 0.65
            add_box_oriented(bm_brass, p0, p1, width=0.10, height=0.048)
        finish_mesh(bm_brass, f"{name}_Brass_Bezel", mats["brass"], smooth=True, auto_smooth_deg=40.0)

        # Glowing saturated walkable pad disc (z=0.056, well above deck z=0.0)
        bm_glow = bmesh.new()
        add_lathe(
            bm_glow,
            [(0.435, -0.004), (0.435, 0.044), (0.40, 0.056)],
            segs=24,
            cap_bottom=False,
            cap_top=True,
            center=(bx, by, 0.0),
        )
        finish_mesh(bm_glow, f"{name}_Glow_Disc", glow_mat, smooth=True, auto_smooth_deg=45.0)


def build_lantern_piers(mats: dict):
    """2 grand sculpted chamfered octagonal stone-and-brass lantern piers at 38, 142 deg (R=4.10).
    Cleanly flanks Astro_Relic on the rear arc with zero front-plaza or side-elevation overlap.
    """
    bm_stone = bmesh.new()
    bm_trim = bmesh.new()
    bm_brass = bmesh.new()
    bm_glow = bmesh.new()

    pier_angles_deg = (38.0, 142.0)
    pier_r = 4.10
    oct_off = math.pi / 8.0

    for deg in pier_angles_deg:
        ang = math.radians(deg)
        px = pier_r * math.cos(ang)
        py = pier_r * math.sin(ang)
        base = Vector((px, py, 0.0))

        # Sculpted chamfered octagonal stone plinth + tapered shaft + cornice
        plinth_prof = [
            (0.46, -0.020),
            (0.46, 0.14),
            (0.41, 0.20),
            (0.36, 0.24),
        ]
        add_lathe(bm_stone, plinth_prof, segs=8, angle_offset=oct_off, cap_bottom=False, cap_top=True,
                  center=(px, py, 0.0))

        shaft_prof = [
            (0.31, 0.22),
            (0.28, 0.36),
            (0.23, 1.32),
            (0.26, 1.42),
        ]
        add_lathe(bm_trim, shaft_prof, segs=8, angle_offset=oct_off, cap_bottom=False, cap_top=False,
                  center=(px, py, 0.0))

        # Lantern stone sill cap
        cap_prof = [
            (0.34, 1.40),
            (0.36, 1.47),
            (0.31, 1.54),
        ]
        add_lathe(bm_stone, cap_prof, segs=8, angle_offset=oct_off, cap_bottom=True, cap_top=True,
                  center=(px, py, 0.0))

        # Smooth 24-segment brass base ring, mid collar, sill ring (non-coplanar, uncapped buried faces)
        add_lathe(bm_brass, [(0.345, 0.245), (0.345, 0.295), (0.315, 0.315)], segs=24,
                  cap_bottom=False, cap_top=False, center=(px, py, 0.0))
        add_lathe(bm_brass, [(0.268, 0.86), (0.285, 0.90), (0.265, 0.94)], segs=24,
                  cap_bottom=False, cap_top=False, center=(px, py, 0.0))
        add_lathe(bm_brass, [(0.33, 1.525), (0.33, 1.585), (0.26, 1.605)], segs=24,
                  cap_bottom=False, cap_top=True, center=(px, py, 0.0))

        # 4 slender brass lantern cage mullions
        for k in range(4):
            ma = ang + math.radians(k * 90.0 + 45.0)
            u = Vector((math.cos(ma), math.sin(ma), 0.0))
            p0 = base + u * 0.215 + Vector((0.0, 0.0, 1.58))
            p1 = base + u * 0.215 + Vector((0.0, 0.0, 2.08))
            add_cylinder_between(bm_brass, p0, p1, r0=0.022, r1=0.020, segs=8, cap0=False, cap1=False)

        # Warm glowing octagonal lantern crystal core
        glow_prof = [
            (0.145, 1.595),
            (0.165, 1.83),
            (0.145, 2.075),
        ]
        add_lathe(bm_glow, glow_prof, segs=8, angle_offset=oct_off, cap_bottom=False, cap_top=False,
                  center=(px, py, 0.0))

        # Clean tapered octagonal brass pyramid roof + simple vertical orb finial (NO diagonal prongs)
        roof_prof = [
            (0.36, 2.07),
            (0.36, 2.115),
            (0.28, 2.20),
            (0.14, 2.38),
            (0.055, 2.48),
        ]
        add_lathe(bm_brass, roof_prof, segs=24, cap_bottom=True, cap_top=True,
                  center=(px, py, 0.0))
        # Vertical finial stem + clean orb
        add_cylinder_between(bm_brass, base + Vector((0.0, 0.0, 2.47)), base + Vector((0.0, 0.0, 2.63)),
                             r0=0.028, r1=0.018, segs=12, cap0=False, cap1=False)
        add_uv_sphere(bm_brass, base + Vector((0.0, 0.0, 2.675)), radius=0.062, segs=12, rings=8)

    finish_mesh(bm_stone, "Lantern_Piers_Stone", mats["basalt"], smooth=False)
    finish_mesh(bm_trim, "Lantern_Piers_Shafts", mats["slate"], smooth=False)
    finish_mesh(bm_brass, "Lantern_Piers_Brass", mats["brass"], smooth=True, auto_smooth_deg=42.0)
    finish_mesh(bm_glow, "Lantern_Piers_Glow", mats["glow_gold"], smooth=True, auto_smooth_deg=45.0)


def _sweep_rectangular_loft(bm: bmesh.types.BMesh, points: list[Vector], widths: list[float],
                            thicknesses: list[float], side_dir: Vector):
    """Build ONE continuous welded BMesh loft along a smooth 3D curve (no kinks, no seams)."""
    rings = []
    n = len(points)
    for i, p in enumerate(points):
        if i == 0:
            tangent = (points[1] - points[0]).normalized()
        elif i == n - 1:
            tangent = (points[-1] - points[-2]).normalized()
        else:
            tangent = (points[i + 1] - points[i - 1]).normalized()
        normal = side_dir.cross(tangent).normalized()
        hw = widths[i] * 0.5
        ht = thicknesses[i] * 0.5
        # 8-point beveled cross-section for crisp architectural highlights
        ch = min(hw, ht) * 0.28
        prof = [
            (-hw + ch, -ht),
            (hw - ch, -ht),
            (hw, -ht + ch),
            (hw, ht - ch),
            (hw - ch, ht),
            (-hw + ch, ht),
            (-hw, ht - ch),
            (-hw, -ht + ch),
        ]
        ring = [bm.verts.new(p + side_dir * u + normal * v) for u, v in prof]
        rings.append(ring)

    m = len(rings[0])
    for i in range(n - 1):
        r0 = rings[i]
        r1 = rings[i + 1]
        for j in range(m):
            nj = (j + 1) % m
            bm.faces.new((r0[j], r1[j], r1[nj], r0[nj]))

    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])


def build_pedestal_and_buttresses(mats: dict):
    """Waisted octagonal stone & 24-segment brass pedestal (z=0..2.35) + 3 continuous welded flying buttresses."""
    oct_off = math.pi / 8.0

    # Stone pedestal core & base plinth (single continuous welded lathe -> zero internal coplanar caps)
    bm_stone = bmesh.new()
    ped_prof = [
        (1.48, -0.020),
        (1.48, 0.18),
        (1.36, 0.28),
        (1.16, 0.34),
        (1.06, 0.36),
        (0.84, 0.90),
        (0.76, 1.38),
        (0.88, 1.92),
        (1.04, 2.22),
    ]
    add_lathe(bm_stone, ped_prof, segs=8, angle_offset=oct_off, cap_bottom=False, cap_top=True)
    finish_mesh(bm_stone, "Pedestal_Stone_Body", mats["basalt"], smooth=False)

    # Smooth 24-segment brass rings, waist collar, capital, and neck cradle up to outer meridian hub (z=2.65)
    bm_brass = bmesh.new()
    brass_base = [(1.22, 0.31), (1.22, 0.39), (1.02, 0.44)]
    add_lathe(bm_brass, brass_base, segs=24, cap_bottom=False, cap_top=False)

    brass_waist = [(0.86, 1.24), (0.94, 1.34), (0.94, 1.42), (0.86, 1.52)]
    add_lathe(bm_brass, brass_waist, segs=24, cap_bottom=False, cap_top=False)

    brass_cap = [
        (1.06, 2.18),
        (1.18, 2.26),
        (1.18, 2.36),
        (0.92, 2.46),
        (0.56, 2.52),
        (0.46, 2.66),
        (0.36, 2.74),
    ]
    add_lathe(bm_brass, brass_cap, segs=24, cap_bottom=True, cap_top=True)
    finish_mesh(bm_brass, "Pedestal_Brass_Trim", mats["brass"], smooth=True, auto_smooth_deg=40.0)

    # 3 sweeping arched flying buttresses at 30, 150, 270 deg (strictly inside R = 2.20 < 2.27)
    bm_bstone = bmesh.new()
    bm_bbrass = bmesh.new()

    steps = 12
    for deg in (30.0, 150.0, 270.0):
        ang = math.radians(deg)
        rad = Vector((math.cos(ang), math.sin(ang), 0.0))
        side = Vector((-math.sin(ang), math.cos(ang), 0.0))

        # Seated stone footing block on deck (R ~ 1.88..2.18, z=-0.02..0.28)
        add_box_oriented(
            bm_bstone,
            rad * 1.98 + Vector((0.0, 0.0, -0.02)),
            rad * 1.98 + Vector((0.0, 0.0, 0.30)),
            width=0.38,
            height=0.40,
            up_hint=rad,
        )
        # Footing brass collar cap
        add_box_oriented(
            bm_bbrass,
            rad * 1.98 + Vector((0.0, 0.0, 0.28)),
            rad * 1.98 + Vector((0.0, 0.0, 0.34)),
            width=0.42,
            height=0.44,
            up_hint=rad,
        )

        # Cubic Bezier arch from deck footing (R=2.04, z=0.18) up to pedestal shoulder (R=0.90, z=2.14)
        p0 = rad * 2.04 + Vector((0.0, 0.0, 0.16))
        p1 = rad * 1.98 + Vector((0.0, 0.0, 1.32))
        p2 = rad * 1.48 + Vector((0.0, 0.0, 2.08))
        p3 = rad * 0.86 + Vector((0.0, 0.0, 2.12))

        pts_stone, w_stone, t_stone = [], [], []
        pts_spine, w_spine, t_spine = [], [], []
        for i in range(steps + 1):
            t = i / steps
            mt = 1.0 - t
            pt = (mt ** 3) * p0 + 3 * (mt ** 2) * t * p1 + 3 * mt * (t ** 2) * p2 + (t ** 3) * p3
            # Derivative for outer normal direction
            dp = (
                3 * (mt ** 2) * (p1 - p0)
                + 6 * mt * t * (p2 - p1)
                + 3 * (t ** 2) * (p3 - p2)
            ).normalized()
            out_n = side.cross(dp).normalized()
            if out_n.dot(rad) < 0:
                out_n = -out_n

            taper = 1.0 - 0.22 * t
            pts_stone.append(pt)
            w_stone.append(0.28 * taper)
            t_stone.append(0.26 * taper)

            # Outer brass spine rides cleanly outside the stone extrados
            pts_spine.append(pt + out_n * (0.145 * taper))
            w_spine.append(0.115 * taper)
            t_spine.append(0.085 * taper)

        _sweep_rectangular_loft(bm_bstone, pts_stone, w_stone, t_stone, side)
        _sweep_rectangular_loft(bm_bbrass, pts_spine, w_spine, t_spine, side)

    finish_mesh(bm_bstone, "Flying_Buttresses_Stone", mats["slate"], smooth=True, auto_smooth_deg=40.0)
    finish_mesh(bm_bbrass, "Flying_Buttresses_Brass", mats["brass"], smooth=True, auto_smooth_deg=40.0)


def build_armillary_astrolabe(mats: dict):
    """3 grand, 100% bolted interlocked armillary rings (z_center=5.35, z_max=9.50).
    Zero floating parts: every ring, hub, axle, spoke arm, belt, and crystal is mechanically pinned.
    """
    zc = 5.35
    center = Vector((0.0, 0.0, zc))
    bm_brass = bmesh.new()
    bm_bronze = bmesh.new()
    bm_crystal = bmesh.new()
    bm_glow = bmesh.new()

    # 1. Outer primary meridian ring (R = 2.70, XZ plane, 0 deg -> zero top-down parallax on pads)
    rot_xz = Matrix.Translation(center) @ Matrix.Rotation(math.pi * 0.5, 4, "X")
    prof_outer = chamfered_rect_profile(hw=0.115, hh=0.145, ch=0.032)
    add_profile_ring(bm_brass, radius=2.70, prof_pts=prof_outer, segs=48, xform=rot_xz)

    # Subtle radial bronze degree lugs on outer meridian (12 ticks)
    for k in range(12):
        a = math.radians(k * 30.0)
        if abs(math.cos(a)) < 0.08:
            continue  # polar hubs live here
        d = Vector((math.cos(a), 0.0, math.sin(a)))
        p0 = center + d * 2.57
        p1 = center + d * 2.86
        add_box_oriented(bm_bronze, p0, p1, width=0.10, height=0.075, up_hint=Vector((0.0, 1.0, 0.0)))

    # 2. Secondary orthogonal meridian ring (R = 2.30, YZ plane, 90 deg)
    rot_yz = Matrix.Translation(center) @ Matrix.Rotation(math.pi * 0.5, 4, "Y")
    prof_sec = chamfered_rect_profile(hw=0.098, hh=0.125, ch=0.028)
    add_profile_ring(bm_brass, radius=2.30, prof_pts=prof_sec, segs=44, xform=rot_yz)

    # Heavy turned polar collar hubs bolting outer & secondary meridian rings together at BOTH poles
    for sign in (-1.0, 1.0):
        z_out = zc + sign * 2.70
        z_in = zc + sign * 2.30
        p_a = Vector((0.0, 0.0, z_in - sign * 0.14))
        p_b = Vector((0.0, 0.0, z_out + sign * 0.16))
        add_cylinder_between(bm_bronze, p_a, p_b, r0=0.185, r1=0.165, segs=16)
        # Flanged collars on both rings
        add_cylinder_between(
            bm_brass,
            Vector((0.0, 0.0, z_out - sign * 0.13)),
            Vector((0.0, 0.0, z_out + sign * 0.13)),
            r0=0.26,
            r1=0.22,
            segs=16,
        )
        add_cylinder_between(
            bm_brass,
            Vector((0.0, 0.0, z_in - sign * 0.11)),
            Vector((0.0, 0.0, z_in + sign * 0.11)),
            r0=0.24,
            r1=0.20,
            segs=16,
        )

    # 3. Tilted ecliptic ring (R = 1.92, tilted 28 deg around Y-axis)
    rot_ecl_mat = Matrix.Rotation(math.radians(28.0), 4, "Y")
    xform_ecl = Matrix.Translation(center) @ rot_ecl_mat
    prof_ecl = chamfered_rect_profile(hw=0.088, hh=0.120, ch=0.025)
    add_profile_ring(bm_brass, radius=1.92, prof_pts=prof_ecl, segs=44, xform=xform_ecl)

    # TWO chunky brass trunnion axles & stepped bolted bearing flanges pinning ecliptic to secondary meridian
    # centered at (0, +-2.10, 5.35)
    for sign in (-1.0, 1.0):
        y_in = sign * 1.90
        y_out = sign * 2.32
        add_cylinder_between(
            bm_brass,
            Vector((0.0, y_in, zc)),
            Vector((0.0, y_out, zc)),
            r0=0.115,
            r1=0.115,
            segs=16,
        )
        # Stepped bearing flanges at ecliptic joint (y ~ +-1.92) and secondary meridian joint (y ~ +-2.30)
        add_cylinder_between(
            bm_bronze,
            Vector((0.0, sign * 1.84, zc)),
            Vector((0.0, sign * 2.00, zc)),
            r0=0.175,
            r1=0.175,
            segs=16,
        )
        add_cylinder_between(
            bm_bronze,
            Vector((0.0, sign * 2.22, zc)),
            Vector((0.0, sign * 2.38, zc)),
            r0=0.185,
            r1=0.185,
            segs=16,
        )

    # TWO radial brass spoke arms bracing ecliptic ring inward to central crystal equatorial belt (R = 0.78)
    # along the ecliptic's local +-X axis
    for sign in (-1.0, 1.0):
        p_in = xform_ecl @ Vector((sign * 0.74, 0.0, 0.0))
        p_out = xform_ecl @ Vector((sign * 1.94, 0.0, 0.0))
        add_cylinder_between(bm_brass, p_in, p_out, r0=0.072, r1=0.088, segs=16)
        # Mid-span decorative collar ring
        add_cylinder_between(
            bm_bronze,
            xform_ecl @ Vector((sign * 1.28, 0.0, 0.0)),
            xform_ecl @ Vector((sign * 1.38, 0.0, 0.0)),
            r0=0.112,
            r1=0.112,
            segs=16,
        )
        # Stepped bearing flanges at belt end (R=0.78) and ecliptic ring end (R=1.92)
        add_cylinder_between(
            bm_bronze,
            xform_ecl @ Vector((sign * 0.72, 0.0, 0.0)),
            xform_ecl @ Vector((sign * 0.87, 0.0, 0.0)),
            r0=0.128,
            r1=0.118,
            segs=16,
        )
        add_cylinder_between(
            bm_bronze,
            xform_ecl @ Vector((sign * 1.80, 0.0, 0.0)),
            xform_ecl @ Vector((sign * 1.98, 0.0, 0.0)),
            r0=0.155,
            r1=0.165,
            segs=16,
        )

    # 4. Continuous vertical emitter spindle connecting bottom hub (z=2.65) -> core -> top hub (z=8.05)
    add_cylinder_between(
        bm_bronze,
        Vector((0.0, 0.0, 2.65)),
        Vector((0.0, 0.0, zc - 1.06)),
        r0=0.088,
        r1=0.072,
        segs=14,
    )
    add_cylinder_between(
        bm_bronze,
        Vector((0.0, 0.0, zc + 1.06)),
        Vector((0.0, 0.0, 8.05)),
        r0=0.072,
        r1=0.088,
        segs=14,
    )

    # 5. Multi-tiered 10-sided faceted quartz gem prism crystal core at (0, 0, 5.35)
    # Sharp lower pavilion, faceted waist band, tapered upper crown + twin pointed apexes
    crystal_prof = [
        (0.014, -1.08),
        (0.32, -0.66),
        (0.62, -0.26),
        (0.75, -0.10),
        (0.75, 0.10),
        (0.62, 0.26),
        (0.32, 0.66),
        (0.014, 1.08),
    ]
    add_lathe(bm_crystal, crystal_prof, segs=10, angle_offset=math.pi / 10.0, center=(0.0, 0.0, zc))

    # Sculpted warm-gold filigree equatorial belt (R = 0.78) hugging the crystal waist
    belt_prof = chamfered_rect_profile(hw=0.056, hh=0.082, ch=0.018)
    add_profile_ring(bm_brass, radius=0.78, prof_pts=belt_prof, segs=32, xform=xform_ecl)
    # Upper & lower polar brass claws cradling crystal tips
    for sign in (-1.0, 1.0):
        # Hub collar
        add_cylinder_between(
            bm_brass,
            Vector((0.0, 0.0, zc + sign * 1.04)),
            Vector((0.0, 0.0, zc + sign * 1.22)),
            r0=0.15,
            r1=0.115,
            segs=14,
        )
        for k in range(5):
            a = math.radians(k * 72.0)
            u = Vector((math.cos(a), math.sin(a), 0.0))
            p0 = Vector((0.0, 0.0, zc + sign * 1.06)) + u * 0.10
            p1 = Vector((0.0, 0.0, zc + sign * 0.50)) + u * 0.46
            add_cylinder_between(bm_brass, p0, p1, r0=0.036, r1=0.026, segs=8)

    # 6. Crowned beacon spire rising to z = 9.50 with glowing gold beacon orb
    spire_prof = [
        (0.24, 8.12),
        (0.18, 8.26),
        (0.12, 8.46),
        (0.085, 8.88),
        (0.135, 9.00),
        (0.068, 9.14),
    ]
    add_lathe(bm_brass, spire_prof, segs=18)
    # Collar bracket around top beacon orb seat
    add_annulus(bm_bronze, 0.09, 0.18, 9.08, 9.15, segs=14)
    # Top glowing gold beacon orb (max z = 9.50 exactly)
    add_uv_sphere(bm_glow, Vector((0.0, 0.0, 9.31)), radius=0.19, segs=16, rings=10)

    finish_mesh(bm_brass, "Astrolabe_Brass_Rings", mats["brass"], smooth=True, auto_smooth_deg=42.0)
    finish_mesh(bm_bronze, "Astrolabe_Bronze_Hardware", mats["bronze"], smooth=True, auto_smooth_deg=40.0)
    finish_mesh(bm_crystal, "Astrolabe_Crystal_Core", mats["crystal"], smooth=False)
    finish_mesh(bm_glow, "Astrolabe_Beacon_Orb", mats["glow_gold"], smooth=True, auto_smooth_deg=45.0)


# ---------------------------------------------------------------------------
# World Shader, Lighting & Cameras
# ---------------------------------------------------------------------------
def setup_world_twilight(scene):
    """Procedural studio-twilight World shader split via Light Path -> Is Camera Ray.
    - Camera Rays (1): clean vertical twilight sky gradient (Window.Y)
    - Reflection/Illumination Rays (0): rich warm-gold/cool-blue studio environment (Generated.Z)
    """
    world = bpy.data.worlds.new("Twilight_Studio")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.location = (820, 0)

    mix_shader = nt.nodes.new("ShaderNodeMixShader")
    mix_shader.location = (620, 0)

    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = (360, 260)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-560, 0)

    # Branch 1: Camera Rays -> vertical twilight gradient (Window.Y)
    sep_cam = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_cam.location = (-300, 140)
    ramp_cam = nt.nodes.new("ShaderNodeValToRGB")
    ramp_cam.location = (-60, 140)
    elems_cam = ramp_cam.color_ramp.elements
    elems_cam[0].position = 0.0
    elems_cam[0].color = (0.11, 0.14, 0.21, 1.0)
    elems_cam[1].position = 0.85
    elems_cam[1].color = (0.015, 0.022, 0.045, 1.0)
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.location = (360, 100)
    bg_cam.inputs["Strength"].default_value = 1.0

    nt.links.new(tc.outputs["Window"], sep_cam.inputs["Vector"])
    nt.links.new(sep_cam.outputs["Y"], ramp_cam.inputs["Fac"])
    nt.links.new(ramp_cam.outputs["Color"], bg_cam.inputs["Color"])

    # Branch 2: Reflection/Illumination Rays -> warm-gold/cool-blue studio environment (Generated.Z)
    sep_env = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_env.location = (-300, -180)
    ramp_env = nt.nodes.new("ShaderNodeValToRGB")
    ramp_env.location = (-60, -180)
    elems_env = ramp_env.color_ramp.elements
    elems_env[0].position = 0.0
    elems_env[0].color = (0.08, 0.12, 0.22, 1.0)   # cool slate-blue lower bounce
    elems_env[1].position = 0.48
    elems_env[1].color = (0.34, 0.26, 0.16, 1.0)   # warm bronze-slate horizon
    e_hi = ramp_env.color_ramp.elements.new(0.68)
    e_hi.color = (1.00, 0.84, 0.56, 1.0)           # warm amber-ivory upper-horizon studio band
    e_top = ramp_env.color_ramp.elements.new(0.95)
    e_top.color = (0.28, 0.40, 0.62, 1.0)          # soft cool zenith fill
    bg_env = nt.nodes.new("ShaderNodeBackground")
    bg_env.location = (360, -140)
    bg_env.inputs["Strength"].default_value = 1.6

    nt.links.new(tc.outputs["Generated"], sep_env.inputs["Vector"])
    nt.links.new(sep_env.outputs["Z"], ramp_env.inputs["Fac"])
    nt.links.new(ramp_env.outputs["Color"], bg_env.inputs["Color"])

    nt.links.new(lp.outputs["Is Camera Ray"], mix_shader.inputs["Fac"])
    nt.links.new(bg_env.outputs["Background"], mix_shader.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix_shader.inputs[2])
    nt.links.new(mix_shader.outputs["Shader"], out.inputs["Surface"])


def _add_sun_light(name: str, loc, target, color, energy: float, angle: float = 0.12):
    data = bpy.data.lights.new(name=name, type="SUN")
    data.color = color
    data.energy = energy
    data.angle = angle
    obj = bpy.data.objects.new(name=name, object_data=data)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(loc)
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return obj


def _add_area_light(name: str, loc, target, color, energy: float, size: float):
    data = bpy.data.lights.new(name=name, type="AREA")
    data.color = color
    data.energy = energy
    data.size = size
    obj = bpy.data.objects.new(name=name, object_data=data)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(loc)
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return obj


def _add_point_light(name: str, loc, color, energy: float, radius: float = 0.25):
    data = bpy.data.lights.new(name=name, type="POINT")
    data.color = color
    data.energy = energy
    data.shadow_soft_size = radius
    obj = bpy.data.objects.new(name=name, object_data=data)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(loc)
    return obj


def setup_lighting():
    # Crisp SUN key + large soft warm front-left fill + cool back-left rim
    _add_sun_light("Key_Sun_Warm", (10.5, -10.5, 11.5), (0.0, 0.0, 3.6), (1.00, 0.92, 0.78), 3.2, angle=0.12)
    _add_area_light("Fill_WarmLeft", (-11.0, -7.5, 6.2), (0.0, 0.0, 2.8), (1.00, 0.88, 0.72), 450.0, 8.0)
    _add_area_light("Rim_CoolBack", (-8.0, 12.0, 9.5), (0.0, 0.0, 4.2), (0.65, 0.80, 1.00), 650.0, 7.0)

    # Subtle practical point lights (gentle kiss, no wash)
    _add_point_light("Practical_Crystal_Cyan", (0.0, 0.0, 5.35), (0.10, 0.82, 1.00), 30.0, 0.45)
    _add_point_light("Practical_Beacon_Gold", (0.0, 0.0, 9.31), (1.00, 0.62, 0.14), 40.0, 0.28)


def create_camera(name: str, loc, target, cam_type="PERSP", lens=35.0, ortho_scale=11.0, up_axis="Y"):
    cam_data = bpy.data.cameras.new(name)
    cam_data.type = cam_type
    if cam_type == "PERSP":
        cam_data.lens = lens
    else:
        cam_data.ortho_scale = ortho_scale
    cam_data.clip_start = 0.05
    cam_data.clip_end = 100.0
    cam_obj = bpy.data.objects.new(name, cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = Vector(loc)
    direction = Vector(target) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", up_axis).to_euler()
    return cam_obj


def configure_render(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    scene.cycles.samples = 160
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 1
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False
    scene.cycles.blur_glossy = 3.0
    scene.cycles.sample_clamp_direct = 4.0
    scene.cycles.sample_clamp_indirect = 0.5

    scene.render.resolution_x = 640
    scene.render.resolution_y = 640
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    scene.view_settings.view_transform = "Filmic"
    scene.view_settings.look = "Medium High Contrast"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0


def render_views(scene, render_dir: Path):
    render_dir.mkdir(parents=True, exist_ok=True)
    cameras = [
        ("hero_3q.png", create_camera("Cam_Hero", (9.2, -11.6, 9.2), (0.0, 0.0, 3.35), "PERSP", lens=34.0)),
        ("top_down.png", create_camera("Cam_Top", (0.0, 0.0, 18.0), (0.0, 0.0, 0.0), "ORTHO", ortho_scale=11.4)),
        ("side_elev.png", create_camera("Cam_Side", (18.0, 0.0, 4.55), (0.0, 0.0, 4.55), "ORTHO", ortho_scale=11.6)),
        (
            "button_closeup.png",
            create_camera("Cam_Button", (0.0, -8.8, 3.55), (0.0, -1.45, 0.45), "PERSP", lens=30.0),
        ),
    ]
    for fn, cam in cameras:
        scene.camera = cam
        scene.render.filepath = str(render_dir / fn)
        bpy.ops.render.render(write_still=True)


def export_glb(out_glb: Path):
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH":
            obj.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_materials="EXPORT",
    )


def main():
    args = parse_args()
    scene = clear_scene()
    mats = build_materials()

    build_dais(mats)
    build_button_pads(mats)
    build_lantern_piers(mats)
    build_pedestal_and_buttresses(mats)
    build_armillary_astrolabe(mats)

    setup_world_twilight(scene)
    setup_lighting()
    configure_render(scene)

    export_glb(Path(args.out_glb))
    render_views(scene, Path(args.render_dir))


if __name__ == "__main__":
    main()
