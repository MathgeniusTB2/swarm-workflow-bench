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
        # Inner bearing flange seated cleanly outside Astro_InnerEquatorial outer edge (r=1.352..1.400)
        make_object(
            f"Astro_TrunnionFlangeInner_{side_idx}",
            build_cylinder_frustum(8, 0.072, 0.068, -0.024, 0.024),
            mats["brass_satin"],
            smooth=True,
            location=tuple(center + trunnion_axis * (s * 1.376)),
            rotation=trunnion_rot,
        )
        # Outer bearing flange seated against Astro_EclipticRing inner edge (r=1.52..1.57)
        make_object(
            f"Astro_TrunnionFlangeOuter_{side_idx}",
            build_cylinder_frustum(8, 0.072, 0.068, -0.024, 0.024),
            mats["brass_satin"],
            smooth=True,
            location=tuple(center + trunnion_axis * (s * 1.545)),
            rotation=trunnion_rot,
        )

    # Crystal Core Equatorial Brass Belt (aligned with inner ring spokes so ZERO floating parts)
    make_object(
        "Core_BrassBelt",
        build_beveled_ring(20, 0.54, 0.63, -0.075, 0.075, bevel=0.016),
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
        build_beveled_ring(20, 0.70, 0.76, -0.025, 0.025, bevel=0.008),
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

    # Summit Beacon Finial rising directly from top of Outer Meridian Ring (z=5.76 to z=7.90)
    make_object(
        "Beacon_Socket",
        build_cylinder_frustum(16, 0.238, 0.190, 5.76, 6.02),
        mats["brass_satin"],
        smooth=True,
    )
    make_object(
        "Beacon_Adapter",
        build_cylinder_frustum(16, 0.208, 0.164, 6.022, 6.105),
        mats["brass_bright"],
        smooth=True,
    )
    make_object(
        "Beacon_Collar",
        build_beveled_ring(16, 0.128, 0.208, 6.107, 6.178, bevel=0.012),
        mats["brass_satin"],
        smooth=True,
    )
    make_object(
        "Beacon_SpireShaft",
        build_cylinder_frustum(16, 0.162, 0.114, 6.180, 7.06),
        mats["brass_satin"],
        smooth=True,
    )
    # 4 Sculpted ornamental brass fins flanking the thickened spire & upper collar for a balanced summit silhouette
    for i in range(4):
        ang = i * math.pi / 2.0 + math.pi / 4.0
        ca, sa = math.cos(ang), math.sin(ang)
        d_xy = Vector((ca, sa, 0.0))
        p_bot = d_xy * 0.168 + Vector((0.0, 0.0, 6.16))
        p_mid = d_xy * 0.255 + Vector((0.0, 0.0, 6.60))
        p_mid2 = d_xy * 0.245 + Vector((0.0, 0.0, 6.96))
        p_top = d_xy * 0.165 + Vector((0.0, 0.0, 7.12))
        make_object(
            f"Beacon_OrnamentFin_{i}",
            build_continuous_loft_curve(
                p_bot, p_mid, p_mid2, p_top, steps=6, radii_xy=(0.036, 0.018), taper_end=0.80, profile_sides=6
            ),
            mats["brass_bright"],
            smooth=True,
        )
    # Sculpted upper brass cradle collar anchoring the crystal prongs firmly to the thickened spire shaft
    make_object(
        "Beacon_UpperCollar",
        build_beveled_ring(16, 0.082, 0.204, 7.04, 7.17, bevel=0.015),
        mats["brass_bright"],
        smooth=True,
    )
    make_object(
        "Beacon_EmitterRing",
        build_beveled_ring(14, 0.105, 0.178, 7.172, 7.212, bevel=0.008),
        mats["crystal_core_bright"],
        smooth=True,
    )
    # Sculpted recessed brass cradle cup sitting cleanly below the lower half of the summit crystal
    make_object(
        "Beacon_CradleCup",
        build_beveled_ring(20, 0.155, 0.248, 7.215, 7.285, bevel=0.012),
        mats["brass_satin"],
        smooth=True,
    )
    # Summit Sky-Portal Crystal Jewel (bottom tip at 7.10, lower waist at 7.405, upper waist at 7.595, top tip at 7.90)
    make_object(
        "Beacon_Jewel",
        build_crystal_bipyramid(8, 0.23, 0.40, waist_half=0.095, twist_rad=0.15),
        mats["crystal_core_bright"],
        smooth=False,
        location=(0.0, 0.0, 7.50),
    )
    # 4 Brass crown prongs cradling the lower facets of the summit jewel up to z=7.36 (below lower waist)
    for i in range(4):
        ang = i * math.pi / 2.0 + math.pi / 4.0
        ca, sa = math.cos(ang), math.sin(ang)
        make_object(
            f"Beacon_Prong_{i}",
            build_rect_bar(Vector((0.125 * ca, 0.125 * sa, 7.09)), Vector((0.235 * ca, 0.235 * sa, 7.36)), 0.042, 0.040),
            mats["brass_bright"],
            smooth=False,
        )
    # Slightly thickened tilted brass retaining ring framing the jewel diagonally so it reads clearly at hero distance
    halo_center = Vector((0.0, 0.0, 7.48))
    halo_euler = Euler((math.radians(28.0), math.radians(-14.0), math.radians(18.0)), "XYZ")
    halo_mat = halo_euler.to_matrix()
    make_object(
        "Beacon_RetainHalo",
        build_beveled_ring(24, 0.292, 0.358, -0.030, 0.030, bevel=0.010),
        mats["brass_bright"],
        smooth=True,
        location=tuple(halo_center),
        rotation=tuple(halo_euler),
    )
    # 2 Slim angled brass struts anchoring Beacon_RetainHalo cleanly down into Beacon_CradleCup
    for s_idx, ang_local in enumerate((-math.pi / 2.0, math.pi / 2.0)):
        pt_ring = halo_center + (halo_mat @ Vector((0.322 * math.cos(ang_local), 0.322 * math.sin(ang_local), 0.0)))
        dir_xy = Vector((pt_ring.x, pt_ring.y, 0.0)).normalized()
        pt_cup = dir_xy * 0.205 + Vector((0.0, 0.0, 7.255))
        make_object(
            f"Beacon_HaloSupport_{s_idx}",
            build_rect_bar(pt_cup, pt_ring, 0.026, 0.026),
            mats["brass_satin"],
            smooth=False,
        )

    # Delicate translucent vertical Sky-Portal light column rising from pedestal emitter toward summit jewel
    # Open-ended shells, zero shadows, edge-faded via Layer Weight so crystal core remains razor-crisp
    beam_inner = make_object(
        "SkyPortal_BeamColumn",
        build_open_frustum(16, 0.145, 0.072, 1.90, 7.20),
        mats["portal_beam_inner"],
        smooth=True,
    )
    beam_outer = make_object(
        "SkyPortal_BeamHalo",
        build_open_frustum(16, 0.34, 0.155, 1.90, 7.12),
        mats["portal_beam_outer"],
        smooth=True,
    )
    # Upward-fading ethereal Sky-Portal projection beam emerging past Beacon_Jewel (top tip z=7.90, ceiling z_max<=11.0)
    upper_beam = make_object(
        "SkyPortal_UpperBeam",
        build_open_frustum(14, 0.068, 0.150, 7.66, 10.60),
        mats["portal_beam_upper"],
        smooth=True,
    )
    upper_halo = make_object(
        "SkyPortal_UpperBeamHalo",
        build_open_frustum(14, 0.145, 0.340, 7.66, 10.50),
        mats["portal_beam_upper_halo"],
        smooth=True,
    )
    for b_obj in (beam_inner, beam_outer, upper_beam, upper_halo):
        b_obj.visible_shadow = False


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
    ramp.color_ramp.elements[0].color = (0.022, 0.036, 0.072, 1.0)
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = (0.076, 0.124, 0.220, 1.0)
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Strength"].default_value = 1.0

    # Non-camera studio reflection background: rich warm-amber / cool-sapphire Generated.Z gradient
    sep_env = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp_env = nt.nodes.new("ShaderNodeValToRGB")
    cr_env = ramp_env.color_ramp
    cr_env.interpolation = "LINEAR"
    cr_env.elements[0].position = 0.0
    cr_env.elements[0].color = (0.14, 0.19, 0.29, 1.0)
    cr_env.elements[1].position = 1.0
    cr_env.elements[1].color = (0.30, 0.44, 0.66, 1.0)
    stop_horizon = cr_env.elements.new(0.42)
    stop_horizon.color = (0.82, 0.54, 0.22, 1.0)
    stop_upper = cr_env.elements.new(0.70)
    stop_upper.color = (1.0, 0.88, 0.56, 1.0)
    bg_env = nt.nodes.new("ShaderNodeBackground")
    bg_env.inputs["Strength"].default_value = 1.12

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

    # Clean low-variance studio rig (directional SUN key + twin soft SUN fills eliminate 16m AREA-light Monte Carlo noise!)
    add_sun("KeySun", (46.0, 0.0, 22.0), (1.0, 0.94, 0.84), 2.55, 7.5)
    add_sun("FillSun_W", (44.0, 0.0, -78.0), (0.86, 0.92, 1.0), 0.68, 12.0)
    add_sun("FillSun_E", (46.0, 0.0, 108.0), (1.0, 0.93, 0.84), 0.72, 12.0)
    add_point("CoreGlow_Point", (0.0, 0.0, 3.85), (0.08, 0.82, 1.0), 110.0, 0.35)
    add_point("BeaconGlow_Point", (0.0, 0.0, 7.50), (0.12, 0.86, 1.0), 34.0, 0.24)
    add_point("GroundBounce_Cyan", (0.0, 0.0, 1.35), (0.10, 0.80, 1.0), 28.0, 0.55)


def setup_compositor(scene: bpy.types.Scene) -> None:
    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")
    # Subtle edge-preserving BilateralBlur driven by the Image itself so dark stone stays smooth
    # while coplanar brass inlays, ashlar seams, crystal facets, and button glyphs remain razor-sharp.
    bblur = nt.nodes.new("CompositorNodeBilateralblur")
    bblur.iterations = 1
    bblur.sigma_color = 0.045
    bblur.sigma_space = 1.3

    glare = nt.nodes.new("CompositorNodeGlare")
    glare.glare_type = "FOG_GLOW"
    glare.quality = "MEDIUM"
    glare.mix = -0.44
    glare.threshold = 1.15
    glare.size = 7
    comp = nt.nodes.new("CompositorNodeComposite")

    nt.links.new(rl.outputs["Image"], bblur.inputs["Image"])
    nt.links.new(rl.outputs["Image"], bblur.inputs["Determinator"])
    nt.links.new(bblur.outputs["Image"], glare.inputs["Image"])
    nt.links.new(glare.outputs["Image"], comp.inputs["Image"])


def configure_cycles(scene: bpy.types.Scene) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.025
    scene.cycles.adaptive_min_samples = 12
    scene.cycles.samples = 48
    scene.cycles.max_bounces = 0
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 4
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False
    scene.cycles.sample_clamp_direct = 3.2
    scene.cycles.sample_clamp_indirect = 0.8
    scene.view_layers[0].use_pass_normal = True
    scene.render.use_persistent_data = True
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "Filmic"
    scene.view_settings.look = "Medium High Contrast"
    scene.view_settings.exposure = -0.04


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
        "basalt_dark": make_slate_mat(
            "Mat_BasaltDark",
            (0.048, 0.056, 0.074, 1.0),
            roughness_min=0.80,
            roughness_max=0.87,
            noise_scale=52.0,
        ),
        "deck_slate": make_radial_slate_mat(
            "Mat_DeckSlate",
            base_color=(0.046, 0.054, 0.072, 1.0),
            seam_color=(0.018, 0.022, 0.032, 1.0),
            alt_color=(0.072, 0.084, 0.112, 1.0),
            ring_count=5.0,
            deck_radius=4.6,
            sector_count=16.0,
            roughness_face=0.85,
            roughness_seam=0.92,
        ),
        "portal_beam_inner": make_portal_beam_mat(
            "Mat_PortalBeamInner",
            color=(0.18, 0.88, 1.0, 1.0),
            emission_strength=3.0,
            peak_opacity=0.22,
            edge_power=2.2,
        ),
        "portal_beam_outer": make_portal_beam_mat(
            "Mat_PortalBeamOuter",
            color=(0.06, 0.68, 0.98, 1.0),
            emission_strength=2.0,
            peak_opacity=0.09,
            edge_power=2.6,
        ),
        "portal_beam_upper": make_portal_beam_mat(
            "Mat_PortalBeamUpper",
            color=(0.20, 0.90, 1.0, 1.0),
            emission_strength=2.8,
            peak_opacity=0.17,
            edge_power=2.3,
            upward_fade=True,
        ),
        "portal_beam_upper_halo": make_portal_beam_mat(
            "Mat_PortalBeamUpperHalo",
            color=(0.08, 0.72, 1.0, 1.0),
            emission_strength=1.9,
            peak_opacity=0.075,
            edge_power=2.6,
            upward_fade=True,
        ),
        "stone_trim": make_pbr_mat("Mat_StoneTrim", (0.088, 0.102, 0.132, 1.0), metallic=0.0, roughness=0.72),
        "brass_satin": make_pbr_mat("Mat_BrassSatin", (0.87, 0.63, 0.22, 1.0), metallic=0.92, roughness=0.25),
        "brass_bright": make_pbr_mat("Mat_BrassBright", (0.96, 0.74, 0.30, 1.0), metallic=0.96, roughness=0.19),
        "bronze_dark": make_pbr_mat("Mat_BronzeDark", (0.14, 0.085, 0.038, 1.0), metallic=0.86, roughness=0.34),
        "crystal_cyan": make_crystal_mat(
            "Mat_CrystalCyan",
            outer_color=(0.01, 0.16, 0.44, 1.0),
            mid_color=(0.02, 0.56, 0.90, 1.0),
            core_color=(0.18, 0.90, 1.0, 1.0),
            emission_strength=0.72,
            metallic=0.18,
            roughness=0.12,
            clearcoat=1.0,
            clearcoat_roughness=0.03,
        ),
        "crystal_core_bright": make_crystal_mat(
            "Mat_CrystalCoreBright",
            outer_color=(0.02, 0.34, 0.72, 1.0),
            mid_color=(0.06, 0.76, 0.98, 1.0),
            core_color=(0.30, 0.95, 1.0, 1.0),
            emission_strength=1.35,
            metallic=0.12,
            roughness=0.10,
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
    setup_compositor(scene)
    configure_cycles(scene)

    export_glb(args.out_glb)
    render_views(scene, args.render_dir)


if __name__ == "__main__":
    main()
