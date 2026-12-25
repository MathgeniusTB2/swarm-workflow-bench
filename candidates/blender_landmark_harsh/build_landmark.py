#!/usr/bin/env python3
"""Summit Astrolabe & Sky-Portal Beacon — Procedural Blender 3.4.1 Builder (Round 5).

Clean from-scratch implementation targeting:
  - Compact stepped basalt dais (R=4.85 -> 4.70 -> 4.55, z_min=-0.40, deck z=0.0)
  - 3 chamfered octagonal lantern piers at R=4.15 (30, 150, 270 deg)
  - 3 exact-spec upgrade button pads (Astro_Beam, Astro_Ascend, Astro_Relic)
  - Central waisted pedestal with 3 arched flying buttresses inside the R=2.35 inlay ring
  - Bold kinematic multi-ring armillary astrolabe centered at z=5.35 (z_max ~ 9.50)
  - Crisp carved dark basalt (no blotchy noise), warm brushed brass, radiant cyan crystal
  - Practical beacon POINT lights + twilight-navy gradient world backdrop
  - 4 standardized renders (hero_3q, ortho top_down, ortho side_elev, button_closeup)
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
# Spatial Constants (SPEC.md local frame, Blender Z-up)
# ---------------------------------------------------------------------------
DAIS_R_OUTER = 4.85
DAIS_R_MID = 4.70
DAIS_R_TOP = 4.55
DAIS_Z_MIN = -0.40

INLAY_R_IN = 2.27
INLAY_R_OUT = 2.35

ASTROLABE_CENTER = Vector((0.0, 0.0, 5.35))
R_OUTER_MERIDIAN = 2.70     # XZ plane (y=0), zero top-down parallax on button pads
R_SECOND_MERIDIAN = 2.32    # YZ plane (x=0), bold round silhouette in side_elev
R_ECLIPTIC = 1.98           # Tilted 28 deg around Y-axis, pinned at (0, +-y, 5.35)
ECLIPTIC_TILT_DEG = 28.0
R_INNER_GIMBAL = 1.52       # Rotated 55 deg around ecliptic's X-axis, pinned along ecliptic X
INNER_TILT_DEG = 55.0

BUTTON_SPECS = [
    ("Astro_Beam",   -3.0, -1.9, (0.04, 0.88, 1.00), 4.6),   # Electric cyan
    ("Astro_Ascend",  3.0, -1.9, (1.00, 0.70, 0.14), 4.4),   # Molten gold-amber
    ("Astro_Relic",   0.0,  3.7, (0.80, 0.22, 1.00), 4.6),   # Royal violet-magenta
]

PIER_ANGLES_DEG = [30.0, 150.0, 270.0]
PIER_RADIUS = 4.10


# ---------------------------------------------------------------------------
# Scene & Material Helpers
# ---------------------------------------------------------------------------
def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def set_smooth_with_auto_smooth(obj: bpy.types.Object, angle_deg: float = 32.0) -> None:
    mesh = obj.data
    mesh.use_auto_smooth = True
    mesh.auto_smooth_angle = math.radians(angle_deg)
    for poly in mesh.polygons:
        poly.use_smooth = True


def set_flat(obj: bpy.types.Object) -> None:
    mesh = obj.data
    mesh.use_auto_smooth = False
    for poly in mesh.polygons:
        poly.use_smooth = False


def make_principled_mat(
    name: str,
    base_color: tuple[float, float, float],
    metallic: float = 0.0,
    roughness: float = 0.5,
    specular: float = 0.5,
    clearcoat: float = 0.0,
    clearcoat_roughness: float = 0.1,
    emission_color: tuple[float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Specular" in bsdf.inputs:
        bsdf.inputs["Specular"].default_value = specular
    if "Clearcoat" in bsdf.inputs:
        bsdf.inputs["Clearcoat"].default_value = clearcoat
    if "Clearcoat Roughness" in bsdf.inputs:
        bsdf.inputs["Clearcoat Roughness"].default_value = clearcoat_roughness
    if emission_color is not None and emission_strength > 0.0:
        bsdf.inputs["Emission"].default_value = (*emission_color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def make_crystal_core_mat(name: str = "Mat_Crystal_Core") -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.42

    ramp_col = nt.nodes.new("ShaderNodeValToRGB")
    ramp_col.color_ramp.elements[0].position = 0.0
    ramp_col.color_ramp.elements[0].color = (0.28, 0.98, 1.00, 1.0)
    ramp_col.color_ramp.elements[1].position = 0.85
    ramp_col.color_ramp.elements[1].color = (0.02, 0.55, 0.95, 1.0)

    ramp_str = nt.nodes.new("ShaderNodeValToRGB")
    ramp_str.color_ramp.elements[0].position = 0.0
    ramp_str.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
    ramp_str.color_ramp.elements[1].position = 1.0
    ramp_str.color_ramp.elements[1].color = (0.44, 0.44, 0.44, 1.0)

    map_str = nt.nodes.new("ShaderNodeMath")
    map_str.operation = "MULTIPLY"
    map_str.inputs[1].default_value = 5.0

    bsdf.inputs["Base Color"].default_value = (0.06, 0.72, 0.98, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.08
    bsdf.inputs["Roughness"].default_value = 0.06
    if "Specular" in bsdf.inputs:
        bsdf.inputs["Specular"].default_value = 0.95
    if "Clearcoat" in bsdf.inputs:
        bsdf.inputs["Clearcoat"].default_value = 1.0
    if "Clearcoat Roughness" in bsdf.inputs:
        bsdf.inputs["Clearcoat Roughness"].default_value = 0.04

    nt.links.new(lw.outputs["Facing"], ramp_col.inputs["Fac"])
    nt.links.new(lw.outputs["Facing"], ramp_str.inputs["Fac"])
    nt.links.new(ramp_col.outputs["Color"], bsdf.inputs["Emission"])
    nt.links.new(ramp_str.outputs["Color"], map_str.inputs[0])
    nt.links.new(map_str.outputs["Value"], bsdf.inputs["Emission Strength"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_mesh_object(
    name: str,
    bm: bmesh.types.BMesh,
    mat: bpy.types.Material,
    collection: bpy.types.Collection,
    smooth: bool = True,
    auto_smooth_deg: float = 32.0,
) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat)
    collection.objects.link(obj)
    if smooth:
        set_smooth_with_auto_smooth(obj, auto_smooth_deg)
    else:
        set_flat(obj)
    return obj


# ---------------------------------------------------------------------------
# Procedural BMesh Primitives (Strict non-overlapping, manifold, clean)
# ---------------------------------------------------------------------------
def add_revolved_profile(
    bm: bmesh.types.BMesh,
    profile_rz: list[tuple[float, float]],
    segments: int = 32,
    cap_bottom: bool = True,
    cap_top: bool = True,
    angle_offset: float = 0.0,
    transform: Matrix | None = None,
) -> None:
    """Revolve an ordered (r, z) profile around local Z."""
    rings = []
    for r, z in profile_rz:
        ring = []
        for i in range(segments):
            th = angle_offset + 2.0 * math.pi * i / segments
            p = Vector((r * math.cos(th), r * math.sin(th), z))
            if transform is not None:
                p = transform @ p
            ring.append(bm.verts.new(p))
        rings.append(ring)

    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for i in range(segments):
            ni = (i + 1) % segments
            bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))

    if cap_bottom and profile_rz[0][0] > 1e-5:
        c = Vector((0.0, 0.0, profile_rz[0][1]))
        if transform is not None:
            c = transform @ c
        cv = bm.verts.new(c)
        r0 = rings[0]
        for i in range(segments):
            ni = (i + 1) % segments
            bm.faces.new((r0[ni], r0[i], cv))

    if cap_top and profile_rz[-1][0] > 1e-5:
        c = Vector((0.0, 0.0, profile_rz[-1][1]))
        if transform is not None:
            c = transform @ c
        cv = bm.verts.new(c)
        rl = rings[-1]
        for i in range(segments):
            ni = (i + 1) % segments
            bm.faces.new((rl[i], rl[ni], cv))


def add_annulus(
    bm: bmesh.types.BMesh,
    r_in: float,
    r_out: float,
    z0: float,
    z1: float,
    segments: int = 64,
    bevel: float = 0.0,
    center: tuple[float, float] = (0.0, 0.0),
) -> None:
    """Solid closed annular ring (optional top outer/inner bevel)."""
    cx, cy = center
    if bevel > 0.0 and bevel * 2.2 < (r_out - r_in) and bevel < (z1 - z0):
        profile = [
            (r_in, z0),
            (r_out, z0),
            (r_out, z1 - bevel),
            (r_out - bevel, z1),
            (r_in + bevel, z1),
            (r_in, z1 - bevel),
        ]
    else:
        profile = [(r_in, z0), (r_out, z0), (r_out, z1), (r_in, z1)]

    rings = []
    for r, z in profile:
        ring = []
        for i in range(segments):
            th = 2.0 * math.pi * i / segments
            ring.append(bm.verts.new((cx + r * math.cos(th), cy + r * math.sin(th), z)))
        rings.append(ring)

    n = len(rings)
    for k in range(n):
        r0, r1 = rings[k], rings[(k + 1) % n]
        for i in range(segments):
            ni = (i + 1) % segments
            bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))


def add_profiled_ring(
    bm: bmesh.types.BMesh,
    radius: float,
    profile_xy: list[tuple[float, float]],
    segments: int = 56,
    transform: Matrix | None = None,
) -> None:
    """Sweep a closed 2D (radial_offset, axial_offset) profile around a circle in local XY."""
    rings = []
    for i in range(segments):
        th = 2.0 * math.pi * i / segments
        ct, st = math.cos(th), math.sin(th)
        ring = []
        for dr, dz in profile_xy:
            rr = radius + dr
            p = Vector((rr * ct, rr * st, dz))
            if transform is not None:
                p = transform @ p
            ring.append(bm.verts.new(p))
        rings.append(ring)

    np_ = len(profile_xy)
    for i in range(segments):
        ni = (i + 1) % segments
        r0, r1 = rings[i], rings[ni]
        for k in range(np_):
            nk = (k + 1) % np_
            bm.faces.new((r0[k], r1[k], r1[nk], r0[nk]))


def add_beveled_rect_profile(hw: float, hh: float, ch: float) -> list[tuple[float, float]]:
    return [
        (hw - ch, -hh),
        (hw, -hh + ch),
        (hw, hh - ch),
        (hw - ch, hh),
        (-hw + ch, hh),
        (-hw, hh - ch),
        (-hw, -hh + ch),
        (-hw + ch, -hh),
    ]


def add_box(
    bm: bmesh.types.BMesh,
    size_xyz: tuple[float, float, float],
    transform: Matrix | None = None,
) -> None:
    sx, sy, sz = size_xyz
    m = Matrix.Diagonal((sx, sy, sz, 1.0))
    if transform is not None:
        m = transform @ m
    bmesh.ops.create_cube(bm, size=1.0, matrix=m)


def add_rod_between(
    bm: bmesh.types.BMesh,
    p0: Vector,
    p1: Vector,
    r0: float,
    r1: float,
    segments: int = 12,
    cap: bool = True,
) -> None:
    d = p1 - p0
    length = d.length
    if length < 1e-6:
        return
    z_axis = d.normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(z_axis.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    x_axis = ref.cross(z_axis).normalized()
    y_axis = z_axis.cross(x_axis).normalized()
    rot = Matrix((
        (x_axis.x, y_axis.x, z_axis.x, p0.x),
        (x_axis.y, y_axis.y, z_axis.y, p0.y),
        (x_axis.z, y_axis.z, z_axis.z, p0.z),
        (0.0, 0.0, 0.0, 1.0),
    ))
    add_revolved_profile(
        bm,
        [(r0, 0.0), (r1, length)],
        segments=segments,
        cap_bottom=cap,
        cap_top=cap,
        transform=rot,
    )


def add_bipyramid(
    bm: bmesh.types.BMesh,
    center: Vector,
    radius: float,
    half_height: float,
    sides: int = 8,
    angle_offset: float = 0.0,
) -> None:
    top_v = bm.verts.new(center + Vector((0.0, 0.0, half_height)))
    bot_v = bm.verts.new(center - Vector((0.0, 0.0, half_height)))
    ring = []
    for i in range(sides):
        th = angle_offset + 2.0 * math.pi * i / sides
        ring.append(bm.verts.new(center + Vector((radius * math.cos(th), radius * math.sin(th), 0.0))))
    for i in range(sides):
        ni = (i + 1) % sides
        bm.faces.new((ring[i], ring[ni], top_v))
        bm.faces.new((ring[ni], ring[i], bot_v))


# ---------------------------------------------------------------------------
# Architectural Component Builders
# ---------------------------------------------------------------------------
def build_dais_and_inlays(col, mat_basalt, mat_trim, mat_brass) -> None:
    bm_stone = bmesh.new()
    bm_trim = bmesh.new()
    bm_brass = bmesh.new()

    # 3 crisp 64-segment dark basalt tiers (strictly non-overlapping Z/R ranges)
    # Tier 0 (bottom): z = -0.40 .. -0.270
    add_revolved_profile(bm_stone, [(DAIS_R_OUTER - 0.08, -0.40), (DAIS_R_OUTER - 0.08, -0.270)], segments=64, cap_top=True)
    add_revolved_profile(
        bm_trim,
        [
            (DAIS_R_OUTER - 0.076, -0.40),
            (DAIS_R_OUTER, -0.40),
            (DAIS_R_OUTER, -0.282),
            (DAIS_R_OUTER - 0.016, -0.266),
            (DAIS_R_OUTER - 0.076, -0.266),
        ],
        segments=64,
        cap_bottom=False,
        cap_top=False,
    )

    # Tier 1 (middle): z = -0.264 .. -0.135
    add_revolved_profile(bm_stone, [(DAIS_R_MID - 0.08, -0.264), (DAIS_R_MID - 0.08, -0.135)], segments=64, cap_bottom=False, cap_top=True)
    add_revolved_profile(
        bm_trim,
        [
            (DAIS_R_MID - 0.076, -0.264),
            (DAIS_R_MID, -0.264),
            (DAIS_R_MID, -0.147),
            (DAIS_R_MID - 0.016, -0.131),
            (DAIS_R_MID - 0.076, -0.131),
        ],
        segments=64,
        cap_bottom=False,
        cap_top=False,
    )

    # Tier 2 (top walkable deck): main flat deck z = 0.000 up to R=4.465
    add_revolved_profile(bm_stone, [(DAIS_R_TOP - 0.085, -0.129), (DAIS_R_TOP - 0.085, 0.000)], segments=64, cap_bottom=False, cap_top=True)
    # Contrasting beveled lighter charcoal outer nosing rim (R=4.468..4.550, slight raised lip z=0.006)
    add_revolved_profile(
        bm_trim,
        [
            (DAIS_R_TOP - 0.082, -0.129),
            (DAIS_R_TOP, -0.129),
            (DAIS_R_TOP, -0.010),
            (DAIS_R_TOP - 0.016, 0.006),
            (DAIS_R_TOP - 0.082, 0.006),
        ],
        segments=64,
        cap_bottom=False,
        cap_top=False,
    )

    # Subtle dark stone plinth lip around pedestal base (non-overlapping, inner sanctuary edge)
    add_annulus(bm_trim, 1.60, 1.72, 0.005, 0.022, segments=48, bevel=0.0, center=(0.0, 0.0))

    # Inner sanctuary brass floor inlay ring (64 segments, completely inside pads & piers)
    add_annulus(bm_brass, INLAY_R_IN, INLAY_R_OUT, 0.008, 0.016, segments=64, bevel=0.0)

    # Radial inlaid brass compass spokes terminating cleanly at pad collar / pier plinth boundaries
    for _, bx, by, _, _ in BUTTON_SPECS:
        ang = math.atan2(by, bx)
        dist = math.hypot(bx, by)
        r_start = INLAY_R_OUT + 0.004
        r_end = dist - 0.764  # outer collar of button pad is 0.76
        if r_end > r_start + 0.02:
            rm = 0.5 * (r_start + r_end)
            length = r_end - r_start
            t = Matrix.Translation((rm * math.cos(ang), rm * math.sin(ang), 0.011)) @ Euler((0.0, 0.0, ang)).to_matrix().to_4x4()
            add_box(bm_brass, (length, 0.10, 0.006), t)

    for deg in PIER_ANGLES_DEG:
        ang = math.radians(deg)
        r_start = INLAY_R_OUT + 0.004
        r_end = PIER_RADIUS - 0.375  # pier octagonal plinth radius is 0.37
        rm = 0.5 * (r_start + r_end)
        length = r_end - r_start
        t = Matrix.Translation((rm * math.cos(ang), rm * math.sin(ang), 0.011)) @ Euler((0.0, 0.0, ang)).to_matrix().to_4x4()
        add_box(bm_brass, (length, 0.088, 0.006), t)

    # Short inner compass tick bars pointing inward from inner sanctuary ring toward pedestal
    for deg in [0.0, 60.0, 120.0, 180.0, 240.0, 300.0]:
        ang = math.radians(deg)
        r_start = 1.725
        r_end = INLAY_R_IN - 0.004
        rm = 0.5 * (r_start + r_end)
        length = r_end - r_start
        t = Matrix.Translation((rm * math.cos(ang), rm * math.sin(ang), 0.011)) @ Euler((0.0, 0.0, ang)).to_matrix().to_4x4()
        add_box(bm_brass, (length, 0.070, 0.006), t)

    create_mesh_object("Dais_Basalt", bm_stone, mat_basalt, col, smooth=True, auto_smooth_deg=32.0)
    create_mesh_object("Dais_Trim", bm_trim, mat_trim, col, smooth=True, auto_smooth_deg=32.0)
    create_mesh_object("Dais_Brass_Inlay", bm_brass, mat_brass, col, smooth=True, auto_smooth_deg=32.0)


def build_button_pads(col, mat_brass, mat_basalt, mat_trim) -> None:
    bm_brass = bmesh.new()
    bm_dark = bmesh.new()
    bm_trim = bmesh.new()

    for bname, bx, by, emit_col, emit_str in BUTTON_SPECS:
        # Outer beveled brass collar (R=0.662..0.760)
        add_annulus(bm_brass, 0.662, 0.760, 0.006, 0.032, segments=32, bevel=0.007, center=(bx, by))
        # Dark recessed stone channel (R=0.502..0.660)
        add_annulus(bm_dark, 0.502, 0.660, 0.006, 0.016, segments=32, bevel=0.0, center=(bx, by))
        # Dark inner medallion (R=0.142..0.358)
        add_annulus(bm_trim, 0.142, 0.358, 0.006, 0.022, segments=32, bevel=0.0, center=(bx, by))
        # Raised beveled brass center boss (R=0.0..0.140, z <= 0.044)
        add_revolved_profile(
            bm_brass,
            [(0.140, 0.008), (0.140, 0.028), (0.112, 0.044), (0.045, 0.044)],
            segments=24,
            cap_bottom=False,
            transform=Matrix.Translation((bx, by, 0.0)),
        )

        # Vivid glowing concentric accent ring (R=0.360..0.500)
        bm_glow = bmesh.new()
        add_annulus(bm_glow, 0.360, 0.500, 0.009, 0.030, segments=32, bevel=0.005, center=(bx, by))
        mat_glow = make_principled_mat(
            f"Mat_Btn_{bname}",
            base_color=emit_col,
            roughness=0.16,
            emission_color=emit_col,
            emission_strength=emit_str,
        )
        create_mesh_object(f"Button_Glow_{bname}", bm_glow, mat_glow, col, smooth=True, auto_smooth_deg=45.0)

    create_mesh_object("Buttons_Brass", bm_brass, mat_brass, col, smooth=True, auto_smooth_deg=32.0)
    create_mesh_object("Buttons_Channel", bm_dark, mat_basalt, col, smooth=True, auto_smooth_deg=32.0)
    create_mesh_object("Buttons_Medallion", bm_trim, mat_trim, col, smooth=True, auto_smooth_deg=32.0)


def build_lantern_piers(col, mat_basalt, mat_trim, mat_brass, mat_gold_glow) -> None:
    bm_stone = bmesh.new()
    bm_trim = bmesh.new()
    bm_brass = bmesh.new()
    bm_glow = bmesh.new()

    oct_off = math.pi / 8.0
    for deg in PIER_ANGLES_DEG:
        ang = math.radians(deg)
        px = PIER_RADIUS * math.cos(ang)
        py = PIER_RADIUS * math.sin(ang)
        t = Matrix.Translation((px, py, 0.0)) @ Euler((0.0, 0.0, ang)).to_matrix().to_4x4()

        # Chamfered octagonal stone plinth seated squarely inside R=4.47 flat deck
        add_revolved_profile(
            bm_trim,
            [(0.370, 0.008), (0.370, 0.16), (0.335, 0.235)],
            segments=8,
            angle_offset=oct_off,
            cap_bottom=False,
            transform=t,
        )
        # Brass plinth collar molding
        add_revolved_profile(
            bm_brass,
            [(0.320, 0.238), (0.320, 0.285), (0.285, 0.312)],
            segments=8,
            angle_offset=oct_off,
            cap_bottom=False,
            transform=t,
        )
        # Tapered octagonal basalt column
        add_revolved_profile(
            bm_stone,
            [(0.260, 0.315), (0.236, 0.800), (0.210, 1.380)],
            segments=8,
            angle_offset=oct_off,
            cap_bottom=False,
            transform=t,
        )
        # Brass mid-band ring
        add_revolved_profile(
            bm_brass,
            [(0.252, 0.785), (0.266, 0.815), (0.266, 0.855), (0.248, 0.880)],
            segments=8,
            angle_offset=oct_off,
            cap_bottom=False,
            cap_top=False,
            transform=t,
        )
        # Turned brass capital molding
        add_revolved_profile(
            bm_brass,
            [(0.222, 1.383), (0.295, 1.435), (0.330, 1.495), (0.330, 1.540), (0.282, 1.568)],
            segments=8,
            angle_offset=oct_off,
            cap_bottom=False,
            transform=t,
        )
        # 4 slender brass corner lantern struts (embedded slightly into capital/cap, cap=False -> 0 Z-fights)
        for k in range(4):
            sa = ang + math.radians(45.0 + k * 90.0)
            p0 = Vector((px + 0.175 * math.cos(sa), py + 0.175 * math.sin(sa), 1.555))
            p1 = Vector((px + 0.175 * math.cos(sa), py + 0.175 * math.sin(sa), 1.998))
            add_rod_between(bm_brass, p0, p1, 0.018, 0.016, segments=6, cap=False)

        # Warm glowing gold crystal lantern finial
        add_bipyramid(bm_glow, Vector((px, py, 1.775)), radius=0.122, half_height=0.175, sides=6, angle_offset=ang)

        # Stepped brass pyramid lantern cap & tiny orb finial
        add_revolved_profile(
            bm_brass,
            [(0.275, 1.985), (0.238, 2.025), (0.140, 2.115), (0.042, 2.195), (0.060, 2.240), (0.018, 2.295)],
            segments=8,
            angle_offset=oct_off,
            transform=t,
        )

    create_mesh_object("Piers_Basalt", bm_stone, mat_basalt, col, smooth=False)
    create_mesh_object("Piers_Trim", bm_trim, mat_trim, col, smooth=False)
    create_mesh_object("Piers_Brass", bm_brass, mat_brass, col, smooth=True, auto_smooth_deg=32.0)
    create_mesh_object("Piers_Lantern_Glow", bm_glow, mat_gold_glow, col, smooth=False)


def build_pedestal_and_buttresses(col, mat_basalt, mat_trim, mat_brass) -> None:
    bm_stone = bmesh.new()
    bm_trim = bmesh.new()
    bm_brass = bmesh.new()

    oct_off = math.pi / 8.0

    # Stepped octagonal basalt base
    add_revolved_profile(
        bm_trim,
        [(1.56, 0.004), (1.56, 0.17), (1.42, 0.25)],
        segments=8,
        angle_offset=oct_off,
    )
    add_revolved_profile(
        bm_stone,
        [(1.36, 0.254), (1.36, 0.44), (1.18, 0.56)],
        segments=8,
        angle_offset=oct_off,
    )
    # Brass base trim collar
    add_revolved_profile(
        bm_brass,
        [(1.21, 0.564), (1.23, 0.615), (1.06, 0.680)],
        segments=16,
    )
    # Waisted octagonal stone shaft
    add_revolved_profile(
        bm_stone,
        [
            (0.98, 0.684),
            (0.84, 0.960),
            (0.72, 1.260),
            (0.76, 1.560),
            (0.92, 1.880),
        ],
        segments=8,
        angle_offset=oct_off,
    )
    # Brass waist molding belt
    add_revolved_profile(
        bm_brass,
        [(0.77, 1.215), (0.83, 1.245), (0.83, 1.295), (0.77, 1.325)],
        segments=16,
    )
    # Broad stepped octagonal stone & brass capital (z = 1.884 .. 2.350)
    add_revolved_profile(
        bm_trim,
        [(0.98, 1.884), (1.14, 2.020), (1.18, 2.180), (1.12, 2.260)],
        segments=8,
        angle_offset=oct_off,
    )
    add_revolved_profile(
        bm_brass,
        [(1.16, 2.264), (1.18, 2.305), (1.04, 2.352)],
        segments=24,
    )

    # 3 Sweeping arched stone-and-brass flying buttresses at 30, 150, 270 deg (strictly inside R=2.27!)
    for deg in PIER_ANGLES_DEG:
        ang = math.radians(deg)
        ca, sa = math.cos(ang), math.sin(ang)
        t_foot = Matrix.Translation((1.96 * ca, 1.96 * sa, 0.0)) @ Euler((0.0, 0.0, ang)).to_matrix().to_4x4()
        # Buttress foot plinth (outer radius 1.96 + 0.24 = 2.20 < 2.27 inner inlay!)
        add_revolved_profile(
            bm_trim,
            [(0.24, 0.004), (0.24, 0.14), (0.19, 0.22)],
            segments=8,
            angle_offset=oct_off,
            transform=t_foot,
        )
        # Sweeping arch curve points (stone core + brass spine)
        steps = 8
        pts_stone = []
        pts_brass = []
        for s in range(steps + 1):
            u = s / steps
            r_s = 1.96 * (1.0 - u) + 0.88 * u + 0.22 * math.sin(math.pi * u)
            z_s = 0.20 * (1.0 - u) + 2.08 * u + 0.34 * math.sin(math.pi * u)
            pts_stone.append(Vector((r_s * ca, r_s * sa, z_s)))
            r_b = r_s + 0.075
            z_b = z_s + 0.065
            pts_brass.append(Vector((r_b * ca, r_b * sa, z_b)))

        for s in range(steps):
            r_thick = 0.115 * (1.0 - 0.22 * (s / steps))
            add_rod_between(bm_stone, pts_stone[s], pts_stone[s + 1], r_thick, r_thick * 0.96, segments=6, cap=False)
            add_rod_between(bm_brass, pts_brass[s], pts_brass[s + 1], 0.042, 0.039, segments=6, cap=False)

        # Anchor collar at top where buttress meets pedestal capital
        add_rod_between(
            bm_brass,
            Vector((0.86 * ca, 0.86 * sa, 2.02)),
            Vector((1.06 * ca, 1.06 * sa, 2.16)),
            0.095,
            0.075,
            segments=8,
        )

    create_mesh_object("Pedestal_Basalt", bm_stone, mat_basalt, col, smooth=False)
    create_mesh_object("Pedestal_Trim", bm_trim, mat_trim, col, smooth=False)
    create_mesh_object("Pedestal_Brass", bm_brass, mat_brass, col, smooth=True, auto_smooth_deg=32.0)


def build_armillary_and_beacon(col, mat_brass, mat_crystal, mat_gold_glow) -> None:
    bm_brass = bmesh.new()
    bm_crystal = bmesh.new()
    bm_gold = bmesh.new()

    c = ASTROLABE_CENTER

    # 1. Heavy turned brass gimbal cradle bolted to pedestal top (z = 2.354 .. 2.75)
    add_revolved_profile(
        bm_brass,
        [
            (0.86, 2.354),
            (0.86, 2.430),
            (0.68, 2.495),
            (0.54, 2.585),
            (0.46, 2.665),
            (0.52, 2.710),
            (0.40, 2.765),
            (0.26, 2.860),
            (0.22, 3.040),
        ],
        segments=32,
    )

    # 2. Outer primary meridian ring (R = 2.70) aligned along X-axis (XZ plane, y=0)
    # Rotating local XY circle by +90 deg around X maps XY -> XZ plane.
    m_outer = Matrix.Translation(c) @ Euler((math.pi / 2.0, 0.0, 0.0)).to_matrix().to_4x4()
    prof_outer = add_beveled_rect_profile(hw=0.095, hh=0.115, ch=0.025)
    add_profiled_ring(bm_brass, R_OUTER_MERIDIAN, prof_outer, segments=48, transform=m_outer)

    # 12 brass degree tick bosses around outer meridian ring
    for i in range(12):
        th = 2.0 * math.pi * i / 12.0
        # Skip bottom (270 deg) and top (90 deg) where cradle & beacon spire bolt in
        if i in (3, 9):
            continue
        p_local = Vector(((R_OUTER_MERIDIAN + 0.11) * math.cos(th), (R_OUTER_MERIDIAN + 0.11) * math.sin(th), 0.0))
        p_world = m_outer @ p_local
        m_boss = (
            Matrix.Translation(p_world)
            @ Euler((math.pi / 2.0, 0.0, 0.0)).to_matrix().to_4x4()
            @ Euler((0.0, 0.0, th)).to_matrix().to_4x4()
        )
        add_box(bm_brass, (0.09, 0.08, 0.25), m_boss)

    # 3. Secondary orthogonal meridian ring (R = 2.32) aligned along Y-axis (YZ plane, x=0)
    # Rotating local XY circle by +90 deg around Y maps XY -> YZ plane.
    m_second = Matrix.Translation(c) @ Euler((0.0, math.pi / 2.0, 0.0)).to_matrix().to_4x4()
    prof_second = add_beveled_rect_profile(hw=0.082, hh=0.096, ch=0.022)
    add_profiled_ring(bm_brass, R_SECOND_MERIDIAN, prof_second, segments=44, transform=m_second)

    # Sturdy turned brass collar hubs bridging outer meridian (z=5.35+-2.70) to secondary meridian (z=5.35+-2.32)
    add_rod_between(bm_brass, Vector((0.0, 0.0, c.z - R_OUTER_MERIDIAN - 0.06)), Vector((0.0, 0.0, c.z - R_SECOND_MERIDIAN + 0.08)), 0.155, 0.135, segments=12)
    add_rod_between(bm_brass, Vector((0.0, 0.0, c.z + R_SECOND_MERIDIAN - 0.08)), Vector((0.0, 0.0, c.z + R_OUTER_MERIDIAN + 0.06)), 0.135, 0.165, segments=12)

    # 4. Tilted ecliptic band (R = 1.98, tilted 28 deg around Y-axis)
    # Intersects YZ plane cleanly at (0, +-1.98, c.z) -> physically bolted to secondary meridian!
    e_ecl = Euler((0.0, math.radians(ECLIPTIC_TILT_DEG), 0.0))
    m_ecl = Matrix.Translation(c) @ e_ecl.to_matrix().to_4x4()
    prof_ecl = add_beveled_rect_profile(hw=0.068, hh=0.105, ch=0.020)
    add_profiled_ring(bm_brass, R_ECLIPTIC, prof_ecl, segments=40, transform=m_ecl)

    # Two chunky brass pivot axle housings & bolt collars pinning ecliptic to secondary meridian along +-Y
    for sgn in (-1.0, 1.0):
        p_in = Vector((0.0, sgn * (R_ECLIPTIC - 0.04), c.z))
        p_out = Vector((0.0, sgn * (R_SECOND_MERIDIAN + 0.08), c.z))
        add_rod_between(bm_brass, p_in, p_out, 0.115, 0.115, segments=10)
        p_c0 = Vector((0.0, sgn * (R_ECLIPTIC + 0.07), c.z))
        p_c1 = Vector((0.0, sgn * (R_ECLIPTIC + 0.14), c.z))
        add_rod_between(bm_brass, p_c0, p_c1, 0.145, 0.145, segments=10)

    # 12 delicate rune tick bosses on outer rim of ecliptic band
    for i in range(12):
        if i in (0, 3, 6, 9):
            continue
        th = 2.0 * math.pi * i / 12.0
        p_local = Vector(((R_ECLIPTIC + 0.08) * math.cos(th), (R_ECLIPTIC + 0.08) * math.sin(th), 0.0))
        m_boss = m_ecl @ Matrix.Translation(p_local) @ Euler((0.0, 0.0, th)).to_matrix().to_4x4()
        add_box(bm_brass, (0.065, 0.055, 0.16), m_boss)

    # 5. Inner gimbal ring (R = 1.52, rotated 55 deg around ecliptic's local X-axis)
    # Pinned to ecliptic band cleanly along ecliptic's local +-X axis!
    m_inner = m_ecl @ Euler((math.radians(INNER_TILT_DEG), 0.0, 0.0)).to_matrix().to_4x4()
    prof_inner = add_beveled_rect_profile(hw=0.058, hh=0.068, ch=0.016)
    add_profiled_ring(bm_brass, R_INNER_GIMBAL, prof_inner, segments=36, transform=m_inner)

    # Two orthogonal brass pivot bearings pinning inner gimbal ring to ecliptic band
    for sgn in (-1.0, 1.0):
        p_in = m_ecl @ Vector((sgn * (R_INNER_GIMBAL - 0.04), 0.0, 0.0))
        p_out = m_ecl @ Vector((sgn * (R_ECLIPTIC + 0.05), 0.0, 0.0))
        add_rod_between(bm_brass, p_in, p_out, 0.082, 0.082, segments=8)
        p_c0 = m_ecl @ Vector((sgn * (R_INNER_GIMBAL + 0.06), 0.0, 0.0))
        p_c1 = m_ecl @ Vector((sgn * (R_INNER_GIMBAL + 0.13), 0.0, 0.0))
        add_rod_between(bm_brass, p_c0, p_c1, 0.112, 0.112, segments=8)

    # 6. Central vertical brass emitter spindle (continuous cradle -> crystal -> beacon spire)
    add_rod_between(bm_brass, Vector((0.0, 0.0, 2.75)), Vector((0.0, 0.0, 4.30)), 0.072, 0.058, segments=12, cap=False)
    add_rod_between(bm_brass, Vector((0.0, 0.0, 6.40)), Vector((0.0, 0.0, 8.32)), 0.058, 0.072, segments=12, cap=False)

    # Lower & upper polar crystal mounting hubs + 4 curved claws each
    for z_hub, z_tip, sgn in [(4.30, 4.92, 1.0), (6.40, 5.78, -1.0)]:
        add_revolved_profile(
            bm_brass,
            [(0.18, z_hub - 0.08 * sgn), (0.24, z_hub), (0.16, z_hub + 0.10 * sgn)],
            segments=12,
        )
        for k in range(4):
            ca = math.radians(45.0 + k * 90.0)
            p0 = Vector((0.14 * math.cos(ca), 0.14 * math.sin(ca), z_hub + 0.02 * sgn))
            pm = Vector((0.52 * math.cos(ca), 0.52 * math.sin(ca), z_hub + 0.24 * sgn))
            p1 = Vector((0.46 * math.cos(ca), 0.46 * math.sin(ca), z_tip))
            add_rod_between(bm_brass, p0, pm, 0.036, 0.030, segments=6, cap=False)
            add_rod_between(bm_brass, pm, p1, 0.030, 0.018, segments=6, cap=False)

    # 7. Radiant Sky-Portal Crystal Core (faceted octagonal bipyramid)
    add_bipyramid(bm_crystal, c, radius=0.72, half_height=1.15, sides=8, angle_offset=math.pi / 8.0)

    # Warm sculpted antique-gold metallic equatorial filigree belt wrapping the crystal core
    prof_belt = add_beveled_rect_profile(hw=0.045, hh=0.072, ch=0.014)
    add_profiled_ring(bm_brass, 0.77, prof_belt, segments=24, transform=Matrix.Translation(c))
    for k in range(8):
        ka = 2.0 * math.pi * k / 8.0
        p0 = Vector((0.77 * math.cos(ka), 0.77 * math.sin(ka), c.z))
        m_p = Matrix.Translation(p0) @ Euler((0.0, 0.0, ka)).to_matrix().to_4x4() @ Euler((math.pi / 4.0, 0.0, 0.0)).to_matrix().to_4x4()
        add_box(bm_brass, (0.088, 0.078, 0.17), m_p)

    # 8. Crowned Sky-Portal beacon spire (z = 8.05 .. 9.50)
    add_revolved_profile(
        bm_brass,
        [(0.28, 7.98), (0.34, 8.08), (0.34, 8.20), (0.22, 8.32), (0.14, 8.46)],
        segments=20,
    )
    # 4 flaring crown prongs framing the warm glowing gold beacon orb at z = 8.92
    for k in range(4):
        ka = math.radians(k * 90.0)
        p0 = Vector((0.22 * math.cos(ka), 0.22 * math.sin(ka), 8.22))
        pm = Vector((0.40 * math.cos(ka), 0.40 * math.sin(ka), 8.68))
        p1 = Vector((0.22 * math.cos(ka), 0.22 * math.sin(ka), 9.16))
        add_rod_between(bm_brass, p0, pm, 0.036, 0.028, segments=6, cap=False)
        add_rod_between(bm_brass, pm, p1, 0.028, 0.016, segments=6, cap=False)

    # Warm glowing gold top beacon orb
    bmesh.ops.create_icosphere(
        bm_gold,
        subdivisions=2,
        radius=0.23,
        matrix=Matrix.Translation((0.0, 0.0, 8.92)),
    )

    # Slender tapered brass finial needle rising to z = 9.50 (embedded cleanly at z=8.42, cap=False -> 0 Z-fights)
    add_rod_between(bm_brass, Vector((0.0, 0.0, 8.42)), Vector((0.0, 0.0, 9.50)), 0.048, 0.008, segments=10, cap=False)

    create_mesh_object("Armillary_Brass", bm_brass, mat_brass, col, smooth=True, auto_smooth_deg=32.0)
    create_mesh_object("Crystal_Core", bm_crystal, mat_crystal, col, smooth=False)
    create_mesh_object("Beacon_Gold_Glow", bm_gold, mat_gold_glow, col, smooth=True, auto_smooth_deg=45.0)


# ---------------------------------------------------------------------------
# World, Lighting, Cameras, & Render Setup
# ---------------------------------------------------------------------------
def setup_world_and_lights(scene: bpy.types.Scene) -> None:
    world = bpy.data.worlds.new("Twilight_Sky")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")

    # Deep rich twilight-navy zenith fading to cool twilight horizon glow behind the lower dais
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.065, 0.082, 0.125, 1.0)
    e_mid = ramp.color_ramp.elements.new(0.22)
    e_mid.color = (0.036, 0.048, 0.082, 1.0)
    ramp.color_ramp.elements[2].position = 0.72
    ramp.color_ramp.elements[2].color = (0.018, 0.024, 0.045, 1.0)

    map_r = nt.nodes.new("ShaderNodeMapRange")
    map_r.inputs["From Min"].default_value = -0.15
    map_r.inputs["From Max"].default_value = 0.85
    map_r.inputs["To Min"].default_value = 0.0
    map_r.inputs["To Max"].default_value = 1.0

    bg.inputs["Strength"].default_value = 1.05
    nt.links.new(tex_coord.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], map_r.inputs["Value"])
    nt.links.new(map_r.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    light_col = bpy.data.collections.new("Lighting")
    scene.collection.children.link(light_col)

    def add_area_light(name, loc, target, energy, color, size):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.color = color
        ld.size = size
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        direction = Vector(target) - Vector(loc)
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        light_col.objects.link(lo)

    def add_point_light(name, loc, energy, color, radius):
        ld = bpy.data.lights.new(name=name, type="POINT")
        ld.energy = energy
        ld.color = color
        ld.shadow_soft_size = radius
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        light_col.objects.link(lo)

    # Practical cyan beacon glow right at the crystal core
    add_point_light("Light_Crystal_Beacon", (0.0, 0.0, 5.35), 220.0, (0.08, 0.85, 1.00), 0.35)
    # Practical warm gold top beacon orb glow
    add_point_light("Light_Top_Beacon", (0.0, 0.0, 8.92), 65.0, (1.00, 0.78, 0.34), 0.22)

    # Warm studio key light from front-right elevated
    add_area_light("Light_Key_Warm", (10.5, -9.5, 10.5), (0.0, 0.0, 3.2), 1050.0, (1.00, 0.90, 0.76), 4.5)
    # Cool twilight rim light from back-left to separate dark basalt edges
    add_area_light("Light_Rim_Cool", (-10.0, 8.5, 7.5), (0.0, 0.0, 2.8), 720.0, (0.60, 0.78, 1.00), 5.0)
    # Soft front-left fill to read dark steps clearly
    add_area_light("Light_Fill_Soft", (-8.5, -9.0, 4.5), (0.0, 0.0, 1.0), 260.0, (0.76, 0.84, 1.00), 5.5)


def setup_render_engine(scene: bpy.types.Scene) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    scene.cycles.samples = 144
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.008
    scene.cycles.max_bounces = 2
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 1
    scene.cycles.transmission_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.sample_clamp_direct = 5.0
    scene.cycles.sample_clamp_indirect = 1.2
    scene.cycles.blur_glossy = 2.0

    scene.render.resolution_x = 600
    scene.render.resolution_y = 600
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    scene.view_settings.view_transform = "Filmic"
    scene.view_settings.look = "Medium High Contrast"
    scene.view_settings.exposure = 0.15


def make_camera(
    name: str,
    location: tuple[float, float, float],
    target: tuple[float, float, float],
    cam_type: str = "PERSP",
    lens: float = 38.0,
    ortho_scale: float = 11.4,
    up_axis: str = "Y",
) -> bpy.types.Object:
    cd = bpy.data.cameras.new(name=name)
    cd.type = cam_type
    if cam_type == "PERSP":
        cd.lens = lens
    else:
        cd.ortho_scale = ortho_scale
    cd.clip_start = 0.1
    cd.clip_end = 100.0
    co = bpy.data.objects.new(name, cd)
    co.location = location
    direction = Vector(target) - Vector(location)
    co.rotation_euler = direction.to_track_quat("-Z", up_axis).to_euler()
    bpy.context.scene.collection.objects.link(co)
    return co


def render_four_views(scene: bpy.types.Scene, render_dir: Path) -> None:
    render_dir.mkdir(parents=True, exist_ok=True)
    views = [
        (
            "hero_3q.png",
            make_camera(
                "Cam_Hero",
                location=(9.8, -11.4, 7.6),
                target=(0.0, 0.0, 3.85),
                cam_type="PERSP",
                lens=34.0,
            ),
        ),
        (
            "top_down.png",
            make_camera(
                "Cam_TopDown",
                location=(0.0, 0.0, 18.0),
                target=(0.0, 0.0, 0.0),
                cam_type="ORTHO",
                ortho_scale=11.4,
                up_axis="Y",
            ),
        ),
        (
            "side_elev.png",
            make_camera(
                "Cam_SideElev",
                location=(18.0, 0.0, 4.55),
                target=(0.0, 0.0, 4.55),
                cam_type="ORTHO",
                ortho_scale=11.4,
                up_axis="Y",
            ),
        ),
        (
            "button_closeup.png",
            make_camera(
                "Cam_ButtonCloseup",
                location=(2.35, -8.30, 2.30),
                target=(-0.15, -1.85, 0.30),
                cam_type="PERSP",
                lens=31.0,
            ),
        ),
    ]
    for filename, cam in views:
        scene.camera = cam
        scene.render.filepath = str(render_dir / filename)
        bpy.ops.render.render(write_still=True)


# ---------------------------------------------------------------------------
# CLI & Main Entry
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-glb", type=Path, required=True)
    ap.add_argument("--render-dir", type=Path, required=True)
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    clear_scene()
    scene = bpy.context.scene

    geo_col = bpy.data.collections.new("Landmark_Geometry")
    scene.collection.children.link(geo_col)

    # Clean carved dark basalt & trim (NO blotchy TexNoise)
    mat_basalt = make_principled_mat(
        "Mat_Dark_Basalt",
        base_color=(0.040, 0.044, 0.052),
        metallic=0.0,
        roughness=0.62,
        specular=0.45,
    )
    mat_trim = make_principled_mat(
        "Mat_Basalt_Trim",
        base_color=(0.078, 0.085, 0.098),
        metallic=0.0,
        roughness=0.55,
        specular=0.48,
    )
    mat_brass = make_principled_mat(
        "Mat_Antique_Brass",
        base_color=(0.86, 0.64, 0.24),
        metallic=0.88,
        roughness=0.26,
        specular=0.60,
    )
    mat_gold_glow = make_principled_mat(
        "Mat_Gold_Beacon_Glow",
        base_color=(1.00, 0.74, 0.20),
        metallic=0.35,
        roughness=0.14,
        emission_color=(1.00, 0.72, 0.18),
        emission_strength=4.2,
    )
    mat_crystal = make_crystal_core_mat("Mat_Crystal_Core")

    build_dais_and_inlays(geo_col, mat_basalt, mat_trim, mat_brass)
    build_button_pads(geo_col, mat_brass, mat_basalt, mat_trim)
    build_lantern_piers(geo_col, mat_basalt, mat_trim, mat_brass, mat_gold_glow)
    build_pedestal_and_buttresses(geo_col, mat_basalt, mat_trim, mat_brass)
    build_armillary_and_beacon(geo_col, mat_brass, mat_crystal, mat_gold_glow)

    # Export only Landmark_Geometry objects to GLB 2.0
    bpy.ops.object.select_all(action="DESELECT")
    for obj in geo_col.objects:
        if obj.type == "MESH":
            obj.select_set(True)

    args.out_glb.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(args.out_glb),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
    )

    setup_world_and_lights(scene)
    setup_render_engine(scene)
    render_four_views(scene, args.render_dir)


if __name__ == "__main__":
    main()
