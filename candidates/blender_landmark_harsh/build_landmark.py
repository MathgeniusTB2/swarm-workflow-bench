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
    outer_color: tuple[float, float, float, float] = (0.01, 0.16, 0.42, 1.0),
    mid_color: tuple[float, float, float, float] = (0.02, 0.56, 0.90, 1.0),
    core_color: tuple[float, float, float, float] = (0.16, 0.90, 1.0, 1.0),
    emission_strength: float = 0.72,
    metallic: float = 0.18,
    roughness: float = 0.12,
    clearcoat: float = 1.0,
    clearcoat_roughness: float = 0.03,
) -> bpy.types.Material:
    """Faceted crystalline shader using Layer Weight (Facing) gradient for sapphire-to-cyan depth."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Specular"].default_value = 0.72
    bsdf.inputs["Clearcoat"].default_value = clearcoat
    bsdf.inputs["Clearcoat Roughness"].default_value = clearcoat_roughness
    bsdf.inputs["Emission Strength"].default_value = emission_strength

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.42

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.interpolation = "LINEAR"
    cr.elements[0].position = 0.0
    cr.elements[0].color = core_color
    cr.elements[1].position = 1.0
    cr.elements[1].color = outer_color
    mid_stop = cr.elements.new(0.48)
    mid_stop.color = mid_color

    nt.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Emission"])

    if hasattr(mat, "cycles") and hasattr(mat.cycles, "emission_sampling"):
        mat.cycles.emission_sampling = "NONE"
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_slate_mat(
    name: str,
    base_color: tuple[float, float, float, float],
    roughness_min: float = 0.80,
    roughness_max: float = 0.87,
    noise_scale: float = 52.0,
) -> bpy.types.Material:
    """Dark slate material with subtle high-frequency micro-roughness variation (no blotches)."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = (roughness_min + roughness_max) * 0.5
    bsdf.inputs["Specular"].default_value = 0.28

    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = noise_scale
    noise.inputs["Detail"].default_value = 2.0
    noise.inputs["Roughness"].default_value = 0.55

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.30
    mr.inputs["From Max"].default_value = 0.70
    mr.inputs["To Min"].default_value = roughness_min
    mr.inputs["To Max"].default_value = roughness_max

    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_radial_slate_mat(
    name: str,
    base_color: tuple[float, float, float, float],
    seam_color: tuple[float, float, float, float] = (0.022, 0.026, 0.036, 1.0),
    alt_color: tuple[float, float, float, float] = (0.068, 0.079, 0.104, 1.0),
    ring_count: float = 5.0,
    deck_radius: float = 4.6,
    sector_count: float = 16.0,
    roughness_face: float = 0.78,
    roughness_seam: float = 0.92,
) -> bpy.types.Material:
    """Procedural concentric radial ashlar stone paving with crisp seams (no blotchy noise)."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular"].default_value = 0.20

    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])

    # Radius r = sqrt(x^2 + y^2)
    x2 = nt.nodes.new("ShaderNodeMath")
    x2.operation = "MULTIPLY"
    nt.links.new(sep.outputs["X"], x2.inputs[0])
    nt.links.new(sep.outputs["X"], x2.inputs[1])

    y2 = nt.nodes.new("ShaderNodeMath")
    y2.operation = "MULTIPLY"
    nt.links.new(sep.outputs["Y"], y2.inputs[0])
    nt.links.new(sep.outputs["Y"], y2.inputs[1])

    r2 = nt.nodes.new("ShaderNodeMath")
    r2.operation = "ADD"
    nt.links.new(x2.outputs["Value"], r2.inputs[0])
    nt.links.new(y2.outputs["Value"], r2.inputs[1])

    r_node = nt.nodes.new("ShaderNodeMath")
    r_node.operation = "SQRT"
    nt.links.new(r2.outputs["Value"], r_node.inputs[0])

    # Normalized ring coordinate: u = r * (ring_count / deck_radius)
    u_scale = nt.nodes.new("ShaderNodeMath")
    u_scale.operation = "MULTIPLY"
    u_scale.inputs[1].default_value = ring_count / deck_radius
    nt.links.new(r_node.outputs["Value"], u_scale.inputs[0])

    u_frac = nt.nodes.new("ShaderNodeMath")
    u_frac.operation = "FRACT"
    nt.links.new(u_scale.outputs["Value"], u_frac.inputs[0])

    # Distance to nearest ring seam: abs(u_frac - 0.5) * 2 -> near 1.0 at seam
    u_dist = nt.nodes.new("ShaderNodeMath")
    u_dist.operation = "PINGPONG"
    u_dist.inputs[1].default_value = 0.5
    nt.links.new(u_frac.outputs["Value"], u_dist.inputs[0])

    ring_seam = nt.nodes.new("ShaderNodeMapRange")
    ring_seam.clamp = True
    ring_seam.inputs["From Min"].default_value = 0.0
    ring_seam.inputs["From Max"].default_value = 0.022
    ring_seam.inputs["To Min"].default_value = 1.0
    ring_seam.inputs["To Max"].default_value = 0.0
    nt.links.new(u_dist.outputs["Value"], ring_seam.inputs["Value"])

    # Ring index for staggering radial joints
    ring_idx = nt.nodes.new("ShaderNodeMath")
    ring_idx.operation = "FLOOR"
    nt.links.new(u_scale.outputs["Value"], ring_idx.inputs[0])

    ring_mod2 = nt.nodes.new("ShaderNodeMath")
    ring_mod2.operation = "MODULO"
    ring_mod2.inputs[1].default_value = 2.0
    nt.links.new(ring_idx.outputs["Value"], ring_mod2.inputs[0])

    # Polar angle in [0, 1)
    atan2_node = nt.nodes.new("ShaderNodeMath")
    atan2_node.operation = "ARCTAN2"
    nt.links.new(sep.outputs["Y"], atan2_node.inputs[0])
    nt.links.new(sep.outputs["X"], atan2_node.inputs[1])

    ang_norm = nt.nodes.new("ShaderNodeMapRange")
    ang_norm.clamp = False
    ang_norm.inputs["From Min"].default_value = -math.pi
    ang_norm.inputs["From Max"].default_value = math.pi
    ang_norm.inputs["To Min"].default_value = 0.0
    ang_norm.inputs["To Max"].default_value = sector_count
    nt.links.new(atan2_node.outputs["Value"], ang_norm.inputs["Value"])

    # Stagger every alternating ring by 0.5 sector
    stagger = nt.nodes.new("ShaderNodeMath")
    stagger.operation = "MULTIPLY"
    stagger.inputs[1].default_value = 0.5
    nt.links.new(ring_mod2.outputs["Value"], stagger.inputs[0])

    ang_stagger = nt.nodes.new("ShaderNodeMath")
    ang_stagger.operation = "ADD"
    nt.links.new(ang_norm.outputs["Result"], ang_stagger.inputs[0])
    nt.links.new(stagger.outputs["Value"], ang_stagger.inputs[1])

    ang_frac = nt.nodes.new("ShaderNodeMath")
    ang_frac.operation = "FRACT"
    nt.links.new(ang_stagger.outputs["Value"], ang_frac.inputs[0])

    ang_dist = nt.nodes.new("ShaderNodeMath")
    ang_dist.operation = "PINGPONG"
    ang_dist.inputs[1].default_value = 0.5
    nt.links.new(ang_frac.outputs["Value"], ang_dist.inputs[0])

    # Scale radial seam threshold inversely by radius so seam width stays uniform in world meters
    rad_seam_w = nt.nodes.new("ShaderNodeMath")
    rad_seam_w.operation = "DIVIDE"
    rad_seam_w.inputs[0].default_value = 0.055
    nt.links.new(r_node.outputs["Value"], rad_seam_w.inputs[1])

    # Smooth compare: distance < rad_seam_w
    rad_diff = nt.nodes.new("ShaderNodeMath")
    rad_diff.operation = "SUBTRACT"
    nt.links.new(rad_seam_w.outputs["Value"], rad_diff.inputs[0])
    nt.links.new(ang_dist.outputs["Value"], rad_diff.inputs[1])

    rad_seam = nt.nodes.new("ShaderNodeMapRange")
    rad_seam.clamp = True
    rad_seam.inputs["From Min"].default_value = -0.004
    rad_seam.inputs["From Max"].default_value = 0.012
    rad_seam.inputs["To Min"].default_value = 0.0
    rad_seam.inputs["To Max"].default_value = 1.0
    nt.links.new(rad_diff.outputs["Value"], rad_seam.inputs["Value"])

    # Combine ring seam & radial seam
    seam_mask = nt.nodes.new("ShaderNodeMath")
    seam_mask.operation = "MAXIMUM"
    nt.links.new(ring_seam.outputs["Result"], seam_mask.inputs[0])
    nt.links.new(rad_seam.outputs["Result"], seam_mask.inputs[1])

    # Per-block subtle tone variation (0.03-0.05 albedo delta) via sector_idx + ring_idx
    sec_idx = nt.nodes.new("ShaderNodeMath")
    sec_idx.operation = "FLOOR"
    nt.links.new(ang_stagger.outputs["Value"], sec_idx.inputs[0])

    comb_idx = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(ring_idx.outputs["Value"], comb_idx.inputs["X"])
    nt.links.new(sec_idx.outputs["Value"], comb_idx.inputs["Y"])

    white_noise = nt.nodes.new("ShaderNodeTexWhiteNoise")
    white_noise.noise_dimensions = "2D"
    nt.links.new(comb_idx.outputs["Vector"], white_noise.inputs["Vector"])

    # Subtle ring-band contrast + per-block value shift
    block_mix_fac = nt.nodes.new("ShaderNodeMapRange")
    block_mix_fac.clamp = True
    block_mix_fac.inputs["From Min"].default_value = 0.0
    block_mix_fac.inputs["From Max"].default_value = 1.0
    block_mix_fac.inputs["To Min"].default_value = 0.0
    block_mix_fac.inputs["To Max"].default_value = 0.85
    nt.links.new(white_noise.outputs["Value"], block_mix_fac.inputs["Value"])

    stone_col = nt.nodes.new("ShaderNodeMixRGB")
    stone_col.inputs["Color1"].default_value = base_color
    stone_col.inputs["Color2"].default_value = alt_color
    nt.links.new(block_mix_fac.outputs["Result"], stone_col.inputs["Fac"])

    final_col = nt.nodes.new("ShaderNodeMixRGB")
    final_col.inputs["Color2"].default_value = seam_color
    nt.links.new(seam_mask.outputs["Value"], final_col.inputs["Fac"])
    nt.links.new(stone_col.outputs["Color"], final_col.inputs["Color1"])
    nt.links.new(final_col.outputs["Color"], bsdf.inputs["Base Color"])

    # Roughness: slightly smoother faces (0.76-0.81), matte seams (0.92)
    face_r = nt.nodes.new("ShaderNodeMapRange")
    face_r.clamp = True
    face_r.inputs["From Min"].default_value = 0.0
    face_r.inputs["From Max"].default_value = 1.0
    face_r.inputs["To Min"].default_value = roughness_face - 0.02
    face_r.inputs["To Max"].default_value = roughness_face + 0.03
    nt.links.new(white_noise.outputs["Value"], face_r.inputs["Value"])

    final_r = nt.nodes.new("ShaderNodeMapRange")
    final_r.clamp = True
    final_r.inputs["From Min"].default_value = 0.0
    final_r.inputs["From Max"].default_value = 1.0
    final_r.inputs["To Min"].default_value = roughness_face
    final_r.inputs["To Max"].default_value = roughness_seam
    nt.links.new(seam_mask.outputs["Value"], final_r.inputs["Value"])

    r_blend = nt.nodes.new("ShaderNodeMixRGB")
    nt.links.new(seam_mask.outputs["Value"], r_blend.inputs["Fac"])
    nt.links.new(face_r.outputs["Result"], r_blend.inputs["Color1"])
    r_blend.inputs["Color2"].default_value = (roughness_seam, roughness_seam, roughness_seam, 1.0)
    nt.links.new(r_blend.outputs["Color"], bsdf.inputs["Roughness"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_portal_beam_mat(
    name: str,
    color: tuple[float, float, float, float] = (0.14, 0.84, 1.0, 1.0),
    emission_strength: float = 2.6,
    peak_opacity: float = 0.24,
    edge_power: float = 2.4,
    upward_fade: bool = False,
) -> bpy.types.Material:
    """Delicate translucent sky-portal light column shader fading smoothly at edges and ends."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    if hasattr(mat, "blend_method"):
        mat.blend_method = "BLEND"
    if hasattr(mat, "cycles") and hasattr(mat.cycles, "emission_sampling"):
        mat.cycles.emission_sampling = "NONE"

    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Color"].default_value = color
    emis.inputs["Strength"].default_value = emission_strength

    # Edge falloff: Facing is 0 at center, 1 at grazing silhouette -> (1 - Facing)^edge_power
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.5
    inv = nt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.use_clamp = True
    inv.inputs[0].default_value = 1.0
    nt.links.new(lw.outputs["Facing"], inv.inputs[1])

    pow_edge = nt.nodes.new("ShaderNodeMath")
    pow_edge.operation = "POWER"
    pow_edge.use_clamp = True
    pow_edge.inputs[1].default_value = edge_power
    nt.links.new(inv.outputs["Value"], pow_edge.inputs[0])

    # Vertical fade using Generated Z (0 at bottom, 1 at top)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])

    v_ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = v_ramp.color_ramp
    cr.interpolation = "EASE"
    cr.elements[0].position = 0.0
    cr.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    cr.elements[1].position = 1.0
    cr.elements[1].color = (0.0, 0.0, 0.0, 1.0)
    if upward_fade:
        s1 = cr.elements.new(0.10)
        s1.color = (1.0, 1.0, 1.0, 1.0)
        s2 = cr.elements.new(0.38)
        s2.color = (0.55, 0.55, 0.55, 1.0)
        s3 = cr.elements.new(0.72)
        s3.color = (0.16, 0.16, 0.16, 1.0)
    else:
        s1 = cr.elements.new(0.14)
        s1.color = (1.0, 1.0, 1.0, 1.0)
        s2 = cr.elements.new(0.86)
        s2.color = (0.9, 0.9, 0.9, 1.0)
    nt.links.new(sep.outputs["Z"], v_ramp.inputs["Fac"])

    mul_v = nt.nodes.new("ShaderNodeMath")
    mul_v.operation = "MULTIPLY"
    nt.links.new(pow_edge.outputs["Value"], mul_v.inputs[0])
    nt.links.new(v_ramp.outputs["Color"], mul_v.inputs[1])

    mul_a = nt.nodes.new("ShaderNodeMath")
    mul_a.operation = "MULTIPLY"
    mul_a.use_clamp = True
    mul_a.inputs[1].default_value = peak_opacity
    nt.links.new(mul_v.outputs["Value"], mul_a.inputs[0])

    nt.links.new(mul_a.outputs["Value"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emis.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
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


def build_open_frustum(
    segments: int,
    r_bottom: float,
    r_top: float,
    z_bottom: float,
    z_top: float,
    angle_offset: float = 0.0,
) -> bmesh.types.BMesh:
    """Open-ended tapered cylinder shell (no end caps) for soft translucent light columns."""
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


def build_extruded_poly(
    pts_xy: list[tuple[float, float]],
    z_bottom: float,
    z_top: float,
) -> bmesh.types.BMesh:
    """Build a closed flat-capped extruded prism from a 2D counter-clockwise polygon."""
    bm = bmesh.new()
    bot = [bm.verts.new((x, y, z_bottom)) for x, y in pts_xy]
    top = [bm.verts.new((x, y, z_top)) for x, y in pts_xy]
    n = len(pts_xy)
    for i in range(n):
        ni = (i + 1) % n
        bm.faces.new((bot[i], bot[ni], top[ni], top[i]))
    bm.faces.new(list(reversed(bot)))
    bm.faces.new(top)
    return bm


def build_four_point_star_poly(
    r_outer: float,
    r_inner: float,
    angle_offset: float = 0.0,
) -> list[tuple[float, float]]:
    pts = []
    for i in range(8):
        ang = angle_offset + i * (math.pi / 4.0)
        r = r_outer if i % 2 == 0 else r_inner
        pts.append((r * math.cos(ang), r * math.sin(ang)))
    return pts


def build_chevron_poly(
    y_tip: float,
    half_w: float,
    thickness: float,
    arm_drop: float,
) -> list[tuple[float, float]]:
    """Upward-pointing chevron V polygon (CCW)."""
    return [
        (0.0, y_tip),
        (-half_w, y_tip - arm_drop),
        (-half_w, y_tip - arm_drop - thickness),
        (0.0, y_tip - thickness),
        (half_w, y_tip - arm_drop - thickness),
        (half_w, y_tip - arm_drop),
    ]


# ---------------------------------------------------------------------------
# Architectural Sub-Assemblies
# ---------------------------------------------------------------------------
def build_dais_and_inlays(mats: dict[str, bpy.types.Material]) -> None:
    # Lower stepped basalt plinth (intentionally grounded down to z = -0.44 so walkable deck top is z = 0.0)
    make_object(
        "Dais_LowerPlinth",
        build_cylinder_frustum(72, 4.92, 4.82, -0.44, -0.22),
        mats["basalt_dark"],
        smooth=True,
        auto_smooth_deg=35.0,
    )
    # Stone trim band between lower and upper dais (bottom clear of -0.22 plinth top)
    make_object(
        "Dais_TrimCollar",
        build_beveled_ring(72, 4.46, 4.76, -0.214, -0.055, bevel=0.02),
        mats["stone_trim"],
        smooth=True,
        auto_smooth_deg=35.0,
    )
    # Main walkable upper dais: flat top at EXACTLY z = 0.0 (bottom clear of TrimCollar -0.214)
    make_object(
        "Dais_MainDeck",
        build_cylinder_frustum(72, 4.62, 4.56, -0.202, 0.0),
        mats["deck_slate"],
        smooth=True,
        auto_smooth_deg=35.0,
    )
    # Outer subtle carved stone rim curb (strictly outside button pads r=4.38..4.55, height 0.038)
    make_object(
        "Dais_OuterCurb",
        build_beveled_ring(72, 4.38, 4.55, 0.004, 0.038, bevel=0.008),
        mats["stone_trim"],
        smooth=True,
        auto_smooth_deg=35.0,
    )
    # 24 Low-profile brass compass tick marks seated flush (sunk 4mm into curb top 0.038 -> zero Z-fighting)
    for i in range(24):
        ang = i * (2.0 * math.pi / 24.0)
        d = Vector((math.cos(ang), math.sin(ang), 0.0))
        is_cardinal = (i % 6 == 0)
        is_major = (i % 2 == 0)
        w = 0.095 if is_cardinal else (0.062 if is_major else 0.034)
        z_bot = 0.034
        z_top = 0.054 if is_cardinal else 0.050
        h = z_top - z_bot
        r0 = 4.395 if is_major else 4.425
        r1 = 4.535
        zc = (z_bot + z_top) * 0.5
        make_object(
            f"Curb_CompassTick_{i}",
            build_rect_bar(d * r0 + Vector((0.0, 0.0, zc)), d * r1 + Vector((0.0, 0.0, zc)), w, h),
            mats["brass_bright"] if is_major else mats["brass_satin"],
            smooth=False,
        )
    # Inner Brass Floor Inlay Ring: r = 2.28..2.42 (clear of pedestal AND buttons AND piers)
    make_object(
        "Floor_BrassInlayRing",
        build_beveled_ring(40, 2.28, 2.42, 0.004, 0.028, bevel=0.006),
        mats["brass_satin"],
        smooth=True,
    )
    # 12 Short outer degree ticks radiating gently outside Floor_BrassInlayRing (r=2.43..2.64)
    # Skip angles near the 3 pad runners (90, 212.35, 327.65) and seam ribs (28.8, 151.2, 270)
    blocked_degs = (28.8, 90.0, 151.2, 212.35, 270.0, 327.65)
    for i in range(12):
        deg = i * 30.0
        if any(min(abs(deg - b), 360.0 - abs(deg - b)) < 9.0 for b in blocked_degs):
            continue
        ang = math.radians(deg)
        d = Vector((math.cos(ang), math.sin(ang), 0.0))
        make_object(
            f"Floor_OuterTick_{i}",
            build_rect_bar(d * 2.43 + Vector((0.0, 0.0, 0.013)), d * 2.66 + Vector((0.0, 0.0, 0.013)), 0.044, 0.016),
            mats["brass_satin"],
            smooth=False,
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
        p_end = u * (dist - 0.525) + Vector((0, 0, 0.014))
        make_object(
            f"Floor_PadRunner_{bname}",
            build_rect_bar(p_start, p_end, 0.14, 0.016),
            mats["brass_satin"],
            smooth=False,
        )
    # 3 Radial stone seam ribs aligned to the exact midpoint bisectors between the 3 button pads:
    # Astro_Relic (90.0 deg), Astro_Beam (212.35 deg), Astro_Ascend (327.65 deg) -> bisectors 28.8, 151.2, 270.0 deg.
    # Ribs 0 & 1 terminate cleanly into the rear lantern pier plinths at 28.8/151.2 deg (r_inner=3.66).
    # Bottom at z=0.002 keeps clean vertical gap above z=0.0 deck (zero Z-fighting).
    for idx, (deg, r_end) in enumerate(((28.8, 3.68), (151.2, 3.68), (270.0, 4.36))):
        ang = math.radians(deg)
        d = Vector((math.cos(ang), math.sin(ang), 0.0))
        make_object(
            f"Floor_SeamRib_{idx}",
            build_rect_bar(d * 2.44 + Vector((0.0, 0.0, 0.009)), d * r_end + Vector((0.0, 0.0, 0.009)), 0.055, 0.014),
            mats["stone_trim"],
            smooth=False,
        )
    # 2 Low-profile chamfered brass-capped stone compass bollards flanking the front deck (242 & 298 deg)
    # Low height (0.30) preserves a completely unobstructed front sightline while balancing the rear piers.
    for idx, deg in enumerate((242.0, 298.0)):
        ang = math.radians(deg)
        mx = 4.02 * math.cos(ang)
        my = 4.02 * math.sin(ang)
        make_object(
            f"FrontMarker_{idx}_Base",
            build_cylinder_frustum(8, 0.295, 0.23, 0.005, 0.185, angle_offset=math.pi / 8.0),
            mats["stone_trim"],
            smooth=False,
            location=(mx, my, 0.0),
        )
        make_object(
            f"FrontMarker_{idx}_Cap",
            build_cylinder_frustum(8, 0.205, 0.118, 0.187, 0.252, angle_offset=math.pi / 8.0),
            mats["brass_satin"],
            smooth=True,
            auto_smooth_deg=35.0,
            location=(mx, my, 0.0),
        )
        make_object(
            f"FrontMarker_{idx}_Gem",
            build_cylinder_frustum(8, 0.088, 0.068, 0.254, 0.302),
            mats["crystal_core_bright"],
            smooth=True,
            location=(mx, my, 0.0),
        )
    # Subtle brass floor arc accents linking the 2 front compass markers symmetrically toward the front seam
    for idx, (a0_deg, a1_deg) in enumerate(((247.0, 267.0), (273.0, 293.0))):
        steps = 6
        r_arc = 4.02
        for s in range(steps):
            t0 = math.radians(a0_deg + (a1_deg - a0_deg) * (s / steps))
            t1 = math.radians(a0_deg + (a1_deg - a0_deg) * ((s + 1) / steps))
            p0 = Vector((r_arc * math.cos(t0), r_arc * math.sin(t0), 0.011))
            p1 = Vector((r_arc * math.cos(t1), r_arc * math.sin(t1), 0.011))
            make_object(
                f"FrontArc_{idx}_{s}",
                build_rect_bar(p0, p1, 0.048, 0.014),
                mats["brass_satin"],
                smooth=False,
            )
    # Matching subtle rear brass floor arc inlays connecting the rear lantern piers toward Astro_Relic
    for idx, (a0_deg, a1_deg) in enumerate(((36.0, 74.0), (106.0, 144.0))):
        steps = 8
        r_arc = 4.02
        for s in range(steps):
            t0 = math.radians(a0_deg + (a1_deg - a0_deg) * (s / steps))
            t1 = math.radians(a0_deg + (a1_deg - a0_deg) * ((s + 1) / steps))
            p0 = Vector((r_arc * math.cos(t0), r_arc * math.sin(t0), 0.011))
            p1 = Vector((r_arc * math.cos(t1), r_arc * math.sin(t1), 0.011))
            make_object(
                f"RearArc_{idx}_{s}",
                build_rect_bar(p0, p1, 0.042, 0.014),
                mats["brass_satin"],
                smooth=False,
            )


def build_button_pads(mats: dict[str, bpy.types.Material]) -> None:
    pads = [
        ("Astro_Beam", -3.0, -1.9, mats["pad_cyan"], "star"),
        ("Astro_Ascend", 3.0, -1.9, mats["pad_gold"], "chevron"),
        ("Astro_Relic", 0.0, 3.7, mats["pad_emerald"], "diamond"),
    ]
    for name, bx, by, accent_mat, glyph_kind in pads:
        # Smooth circular stone bezel base sitting cleanly above z=0.0 (start at 0.005 to avoid Z-fight)
        make_object(
            f"Pad_{name}_Base",
            build_cylinder_frustum(42, 0.575, 0.525, 0.005, 0.072),
            mats["stone_trim"],
            smooth=True,
            auto_smooth_deg=35.0,
            location=(bx, by, 0.0),
        )
        # Smooth raised brass collar rim catching crisp side-elevation rim light
        make_object(
            f"Pad_{name}_BrassRim",
            build_beveled_ring(36, 0.39, 0.505, 0.048, 0.106, bevel=0.010),
            mats["brass_bright"],
            smooth=True,
            location=(bx, by, 0.0),
        )
        # Glowing emissive button cap (clear height <= 0.124, z_bottom=0.076 clears Base z_top=0.072)
        make_object(
            f"Pad_{name}_Glow",
            build_cylinder_frustum(42, 0.385, 0.365, 0.076, 0.124),
            accent_mat,
            smooth=True,
            location=(bx, by, 0.0),
        )
        # Flush-seated dark bronze outer glyph frame (sunk 4mm into pad top so zero floating shadow gap)
        make_object(
            f"Pad_{name}_GlyphRing",
            build_beveled_ring(28, 0.215, 0.258, 0.120, 0.150, bevel=0.006),
            mats["bronze_dark"],
            smooth=True,
            location=(bx, by, 0.0),
        )
        # Distinct raised geometric emblem per upgrade zone (single clean prisms -> zero Z-fighting)
        if glyph_kind == "star":
            # 4-point radiant star / beam emblem
            star_pts = build_four_point_star_poly(0.19, 0.062, angle_offset=math.pi / 4.0)
            make_object(
                f"Pad_{name}_Emblem",
                build_extruded_poly(star_pts, 0.118, 0.156),
                mats["bronze_dark"],
                smooth=False,
                location=(bx, by, 0.0),
            )
            make_object(
                f"Pad_{name}_EmblemCore",
                build_cylinder_frustum(8, 0.052, 0.036, 0.158, 0.174),
                mats["brass_bright"],
                smooth=False,
                location=(bx, by, 0.0),
            )
        elif glyph_kind == "chevron":
            # Double upward chevron / ascend arrow emblem
            top_chev = build_chevron_poly(y_tip=0.145, half_w=0.145, thickness=0.052, arm_drop=0.105)
            bot_chev = build_chevron_poly(y_tip=0.025, half_w=0.125, thickness=0.048, arm_drop=0.095)
            make_object(
                f"Pad_{name}_EmblemTop",
                build_extruded_poly(top_chev, 0.118, 0.156),
                mats["bronze_dark"],
                smooth=False,
                location=(bx, by, 0.0),
            )
            make_object(
                f"Pad_{name}_EmblemBot",
                build_extruded_poly(bot_chev, 0.118, 0.156),
                mats["bronze_dark"],
                smooth=False,
                location=(bx, by, 0.0),
            )
        else:
            # Octagonal diamond / gem frame emblem
            outer_diam = [(0.175, 0.0), (0.0, 0.175), (-0.175, 0.0), (0.0, -0.175)]
            make_object(
                f"Pad_{name}_Emblem",
                build_extruded_poly(outer_diam, 0.118, 0.152),
                mats["bronze_dark"],
                smooth=False,
                location=(bx, by, 0.0),
            )
            make_object(
                f"Pad_{name}_EmblemGem",
                build_cylinder_frustum(8, 0.092, 0.058, 0.154, 0.174, angle_offset=math.pi / 8.0),
                mats["brass_bright"],
                smooth=False,
                location=(bx, by, 0.0),
            )


def build_rear_lantern_piers(mats: dict[str, bpy.types.Material]) -> None:
    # 2 Rear-flank lantern piers at 28.8 deg and 151.2 deg (clear of left buttress/meridian ring in hero_3q,
    # centered cleanly on Floor_SeamRib_0 and Floor_SeamRib_1 bisectors)
    r_pier = 4.02
    for idx, deg in enumerate((28.8, 151.2)):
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
            build_beveled_ring(8, 0.20, 0.29, 0.282, 0.36, bevel=0.01),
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
            build_cylinder_frustum(8, 0.24, 0.285, 1.702, 1.82),
            mats["brass_satin"],
            smooth=True,
            location=(px, py, 0.0),
        )
        # Glowing lantern crystal
        make_object(
            f"{tag}_Flame",
            build_cylinder_frustum(8, 0.135, 0.135, 1.825, 2.22),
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
        mats["crystal_core_bright"],
        smooth=True,
    )
    # Concentric upward-facing portal emitter ring nestled cleanly inside the capital lip
    make_object(
        "Pedestal_PortalEmitter",
        build_beveled_ring(24, 0.50, 0.67, 1.846, 1.912, bevel=0.010),
        mats["crystal_core_bright"],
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
        p0 = d * 1.13 + Vector((0.0, 0.0, 0.16))
        p1 = d * 2.02 + Vector((0.0, 0.0, 0.85))
        p2 = d * 2.18 + Vector((0.0, 0.0, 2.15))
        p3 = d * 1.50 + Vector((0.0, 0.0, 2.68))
        # Continuous welded spline curving gracefully into the lower meridian cradle collar
        make_object(
            f"Buttress_Spine_{idx}",
            build_continuous_loft_curve(p0, p1, p2, p3, steps=10, radii_xy=(0.078, 0.064), taper_end=0.78, profile_sides=8),
            mats["brass_satin"],
            smooth=True,
        )
        # Smooth machined bolted flange socket seated flush at dais pedestal base
        shoe_x = 1.13 * math.cos(ang)
        shoe_y = 1.13 * math.sin(ang)
        make_object(
            f"Buttress_ShoeFlange_{idx}",
            build_cylinder_frustum(12, 0.225, 0.188, 0.008, 0.102, angle_offset=ang + math.pi / 12.0),
            mats["bronze_dark"],
            smooth=True,
            auto_smooth_deg=35.0,
            location=(shoe_x, shoe_y, 0.0),
        )
        make_object(
            f"Buttress_ShoeSocket_{idx}",
            build_cylinder_frustum(12, 0.165, 0.120, 0.098, 0.265, angle_offset=ang + math.pi / 12.0),
            mats["brass_bright"],
            smooth=True,
            auto_smooth_deg=35.0,
            location=(shoe_x, shoe_y, 0.0),
        )
        for bi in range(4):
            ba = ang + bi * (math.pi / 2.0) + math.pi / 4.0
            bx = shoe_x + 0.162 * math.cos(ba)
            by = shoe_y + 0.162 * math.sin(ba)
            make_object(
                f"Buttress_ShoeBolt_{idx}_{bi}",
                build_cylinder_frustum(5, 0.022, 0.020, 0.088, 0.124, angle_offset=ba),
                mats["brass_satin"],
                smooth=False,
                location=(bx, by, 0.0),
            )
        # Stepped socket cap where the buttress spine enters Cradle_Ring (z=2.68)
        spine_cap_rot = tuple(d.to_track_quat("Z", "Y").to_euler())
        make_object(
            f"Buttress_TopSocket_{idx}",
            build_cylinder_frustum(8, 0.095, 0.072, -0.055, 0.055, angle_offset=math.pi / 8.0),
            mats["brass_bright"],
            smooth=True,
            auto_smooth_deg=35.0,
            location=tuple(d * 1.56 + Vector((0.0, 0.0, 2.68))),
            rotation=spine_cap_rot,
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
            build_beveled_ring(8, 0.048, 0.095, -0.045, 0.045, bevel=0.012),
            mats["brass_satin"],
            smooth=True,
            location=tuple(s0 + brace_dir * 0.07),
            rotation=brace_rot,
        )
        make_object(
            f"Buttress_BraceCollarOut_{idx}",
            build_beveled_ring(8, 0.048, 0.092, -0.045, 0.045, bevel=0.012),
            mats["brass_satin"],
            smooth=True,
            location=tuple(s1 - brace_dir * 0.06),
            rotation=brace_rot,
        )

    # Equatorial cradle collar connecting the 4 buttress tips cleanly to the outer meridian ring
    make_object(
        "Cradle_Ring",
        build_beveled_ring(28, 1.42, 1.60, 2.61, 2.75, bevel=0.018),
        mats["brass_satin"],
        smooth=True,
    )
    # 4 Decorative cardinal trunnion bearing caps on Cradle_Ring (especially framing the left/right edges in side_elev.png)
    for t_idx, t_deg in enumerate((0.0, 90.0, 180.0, 270.0)):
        t_ang = math.radians(t_deg)
        td = Vector((math.cos(t_ang), math.sin(t_ang), 0.0))
        t_rot = tuple(td.to_track_quat("Z", "Y").to_euler())
        make_object(
            f"Cradle_TrunnionCap_{t_idx}",
            build_cylinder_frustum(8, 0.088, 0.062, -0.052, 0.052, angle_offset=math.pi / 8.0),
            mats["brass_bright"],
            smooth=True,
            auto_smooth_deg=35.0,
            location=tuple(td * 1.62 + Vector((0.0, 0.0, 2.68))),
            rotation=t_rot,
        )
        make_object(
            f"Cradle_TrunnionPin_{t_idx}",
            build_cylinder_frustum(6, 0.036, 0.028, 0.054, 0.088),
            mats["bronze_dark"],
            smooth=False,
            location=tuple(td * 1.62 + Vector((0.0, 0.0, 2.68))),
            rotation=t_rot,
        )
    # 2 Brass collar/gusset brackets anchoring Cradle_Ring (z=2.61..2.75, r=1.42..1.60)
    # cleanly to Astro_OuterMeridian rotated by meridian_yaw around Z (zero coplanar overlap)
    meridian_yaw = math.radians(18.0)
    u_m = Vector((math.cos(meridian_yaw), math.sin(meridian_yaw), 0.0))
    n_m = Vector((-math.sin(meridian_yaw), math.cos(meridian_yaw), 0.0))
    gusset_pin_rot = tuple(n_m.to_track_quat("Z", "Y").to_euler())
    for side_idx, sx in enumerate((-1.0, 1.0)):
        make_object(
            f"Cradle_GussetBracket_{side_idx}",
            build_rect_bar(
                u_m * (sx * 1.56) + Vector((0.0, 0.0, 2.57)),
                u_m * (sx * 1.56) + Vector((0.0, 0.0, 2.79)),
                0.21,
                0.25,
                up_hint=u_m,
            ),
            mats["brass_bright"],
            smooth=False,
        )
        make_object(
            f"Cradle_GussetPin_{side_idx}",
            build_cylinder_frustum(10, 0.036, 0.036, -0.132, 0.132),
            mats["brass_satin"],
            smooth=True,
            location=tuple(u_m * (sx * 1.57) + Vector((0.0, 0.0, 2.68))),
            rotation=gusset_pin_rot,
        )


def build_astrolabe_and_beacon(mats: dict[str, bpy.types.Material]) -> None:
    center = Vector((0.0, 0.0, 3.85))
    meridian_yaw = math.radians(18.0)
    u_m = Vector((math.cos(meridian_yaw), math.sin(meridian_yaw), 0.0))
    pivot_pin_rot = tuple(u_m.to_track_quat("Z", "Y").to_euler())

    # 1. Outer Meridian Ring (yawed 18 deg around Z for crisp 3D depth in side_elev.png, <= 20 deg in top_down.png)
    make_object(
        "Astro_OuterMeridian",
        build_beveled_ring(32, 1.88, 2.04, -0.072, 0.072, bevel=0.018),
        mats["brass_satin"],
        smooth=True,
        location=tuple(center),
        rotation=(math.pi / 2.0, 0.0, meridian_yaw),
    )
    # 12 Brass degree bosses around outer meridian ring (rotated cleanly with meridian_yaw)
    for i in range(12):
        ang = i * (2.0 * math.pi / 12.0)
        if i in (3, 9):
            continue  # top/bottom covered by finial socket and stem
        radial_dir = (u_m * math.cos(ang) + Vector((0.0, 0.0, math.sin(ang)))).normalized()
        boss_pos = center + radial_dir * 2.04
        boss_rot = tuple(radial_dir.to_track_quat("Z", "Y").to_euler())
        make_object(
            f"Astro_MeridianBoss_{i}",
            build_cylinder_frustum(8, 0.055, 0.032, -0.035, 0.035),
            mats["brass_bright"],
            smooth=True,
            location=tuple(boss_pos),
            rotation=boss_rot,
        )

    # 2. Tilted Ecliptic Band (yawed with meridian_yaw so pivot pins bolt cleanly with zero gap)
    ecliptic_rot = (math.radians(32.0), 0.0, meridian_yaw)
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
            location=tuple(center + u_m * (sx * 1.78)),
            rotation=pivot_pin_rot,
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
            build_cylinder_frustum(6, 0.044, 0.044, -0.15, 0.15),
            mats["brass_bright"],
            smooth=True,
            location=tuple(pin_center),
            rotation=trunnion_rot,
        )
