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
