"""Photoreal P4 clip (Cycles): connected cars on I-5 through downtown San Diego, a 28 GHz roadside beam tracking a
car, a truck cutting the link, and the AI switching beams before it happens. Driven by 10_video/video_data.json
(prep_video_data.py: real SUMO trajectories, real ray-traced beam powers, real AI decisions on the held-out
southern part of the corridor). Text / graphs are added by composite.py using screen_points.json.

Timeline (30 fps, 1800 frames = 60 s of simulated traffic, 1 step = 100 ms = 3 frames):
  A    1- 240  aerial establishing shot of the corridor at golden hour
  B  241- 660  chase view of the hero car, its serving beam (orange = AI choice)
  C  661-1140  the blockage: truck between car and roadside unit; AI switches early
  D 1141-1560  high view: many connected cars, each with its beam
  E 1561-1800  orbit behind the results card

Run (Blender 5.x):
  blender -b -P 10_video/make_clip_real.py -- --preview      # stills, half resolution
  blender -b -P 10_video/make_clip_real.py                   # frames -> renders_real/ (resumable)
"""
import json
import math
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
V = json.load(open(ARGS[ARGS.index("--data") + 1] if "--data" in ARGS else HERE / "video_data.json"))
PREVIEW = "--preview" in ARGS
STILL = int(ARGS[ARGS.index("--still") + 1]) if "--still" in ARGS else None
SAMPLES = int(ARGS[ARGS.index("--samples") + 1]) if "--samples" in ARGS else 40
PCT = int(ARGS[ARGS.index("--pct") + 1]) if "--pct" in ARGS else 100
FSTEP = int(ARGS[ARGS.index("--fstep") + 1]) if "--fstep" in ARGS else 1
OUT = HERE / "renders_real"
FPS, N, FPSTEP = 30, 1800, 3
A0, B0, C0, D0, E0 = 1, 241, 661, 1141, 1561
rnd = random.Random(4)


def f_of(step):
    return 1 + FPSTEP * step


# ============================================================================ materials
def pbr(name, color, rough=0.5, metal=0.0, emit=0.0, alpha=1.0, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if coat:
        b.inputs["Coat Weight"].default_value = coat
    if emit:
        b.inputs["Emission Color"].default_value = (*color, 1)
        b.inputs["Emission Strength"].default_value = emit
    if alpha < 1:
        b.inputs["Alpha"].default_value = alpha
    return m


def noisy(name, color, rough, scale=20.0, var=0.25, bump=0.2):
    m = pbr(name, color, rough)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = scale
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*(c * (1 - var) for c in color), 1)
    ramp.color_ramp.elements[1].color = (*(min(1, c * (1 + var)) for c in color), 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"]); nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = bump
    nt.links.new(nz.outputs["Fac"], bp.inputs["Height"]); nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


def facade_mat():
    """Window grid on vertical walls, per-building wall colour, some lit windows, gravel roofs (as in P1)."""
    m = bpy.data.materials.new("facade")
    m.use_nodes = True
    nt = m.node_tree
    N_, L_ = nt.nodes, nt.links
    out = N_["Material Output"]
    N_.remove(N_["Principled BSDF"])
    geo = N_.new("ShaderNodeNewGeometry")
    up = N_.new("ShaderNodeCombineXYZ"); up.inputs[2].default_value = 1.0
    cr = N_.new("ShaderNodeVectorMath"); cr.operation = "CROSS_PRODUCT"
    L_.new(geo.outputs["Normal"], cr.inputs[0]); L_.new(up.outputs[0], cr.inputs[1])
    nm = N_.new("ShaderNodeVectorMath"); nm.operation = "NORMALIZE"; L_.new(cr.outputs[0], nm.inputs[0])
    dt = N_.new("ShaderNodeVectorMath"); dt.operation = "DOT_PRODUCT"
    L_.new(nm.outputs[0], dt.inputs[0]); L_.new(geo.outputs["Position"], dt.inputs[1])
    sep = N_.new("ShaderNodeSeparateXYZ"); L_.new(geo.outputs["Position"], sep.inputs[0])
    sepn = N_.new("ShaderNodeSeparateXYZ"); L_.new(geo.outputs["Normal"], sepn.inputs[0])

    def math_(op, a, b=None, v=None):
        n = N_.new("ShaderNodeMath"); n.operation = op
        L_.new(a, n.inputs[0])
        if b is not None:
            L_.new(b, n.inputs[1])
        elif v is not None:
            n.inputs[1].default_value = v
        return n.outputs[0]
    u = math_("DIVIDE", dt.outputs["Value"], v=2.6)
    w = math_("DIVIDE", sep.outputs["Z"], v=3.6)
    fu, fw = math_("FRACT", u), math_("FRACT", w)
    win = math_("MULTIPLY", math_("GREATER_THAN", fu, v=0.14), math_("LESS_THAN", fu, v=0.86))
    win = math_("MULTIPLY", win, math_("GREATER_THAN", fw, v=0.24))
    win = math_("MULTIPLY", win, math_("LESS_THAN", fw, v=0.88))
    vert = math_("LESS_THAN", math_("ABSOLUTE", sepn.outputs["Z"]), v=0.5)
    win = math_("MULTIPLY", win, vert)
    win = math_("MULTIPLY", win, math_("GREATER_THAN", sep.outputs["Z"], v=1.5))
    bpos0 = N_.new("ShaderNodeVectorMath"); bpos0.operation = "SNAP"
    L_.new(geo.outputs["Position"], bpos0.inputs[0]); bpos0.inputs[1].default_value = (40, 40, 1000)
    bn0 = N_.new("ShaderNodeTexWhiteNoise"); bn0.noise_dimensions = "3D"; L_.new(bpos0.outputs[0], bn0.inputs["Vector"])
    mull = math_("LESS_THAN", fw, v=0.06)                                   # floor slab lines on glass towers
    tower = math_("MULTIPLY", math_("GREATER_THAN", bn0.outputs["Value"], v=0.68), vert)
    curtain = math_("MULTIPLY", tower, math_("SUBTRACT", mull, v=1.0))        # mull - 1 = -1 on glass, 0 on slab
    curtain = math_("ABSOLUTE", curtain)
    win = math_("MAXIMUM", win, curtain)
    cell = N_.new("ShaderNodeCombineXYZ")
    L_.new(math_("FLOOR", u), cell.inputs[0]); L_.new(math_("FLOOR", w), cell.inputs[1])
    wn = N_.new("ShaderNodeTexWhiteNoise"); wn.noise_dimensions = "3D"; L_.new(cell.outputs[0], wn.inputs["Vector"])
    lit = math_("GREATER_THAN", wn.outputs["Value"], v=0.8)
    bpos = N_.new("ShaderNodeVectorMath"); bpos.operation = "SNAP"
    L_.new(geo.outputs["Position"], bpos.inputs[0]); bpos.inputs[1].default_value = (40, 40, 1000)
    bn = N_.new("ShaderNodeTexWhiteNoise"); bn.noise_dimensions = "3D"; L_.new(bpos.outputs[0], bn.inputs["Vector"])
    ramp = N_.new("ShaderNodeValToRGB"); ramp.color_ramp.interpolation = "CONSTANT"
    cols = [(0.42, 0.37, 0.30), (0.20, 0.21, 0.23), (0.52, 0.47, 0.40), (0.33, 0.20, 0.14), (0.58, 0.56, 0.52)]
    els = ramp.color_ramp.elements
    els[0].position = 0.0; els[0].color = (*cols[0], 1)
    els[1].position = 0.2; els[1].color = (*cols[1], 1)
    for k, c in enumerate(cols[2:]):
        e = els.new(0.4 + 0.2 * k); e.color = (*c, 1)
    L_.new(bn.outputs["Value"], ramp.inputs["Fac"])
    wall = N_.new("ShaderNodeBsdfPrincipled")
    L_.new(ramp.outputs["Color"], wall.inputs["Base Color"]); wall.inputs["Roughness"].default_value = 0.85
    glass = N_.new("ShaderNodeBsdfPrincipled")
    glass.inputs["Base Color"].default_value = (0.05, 0.08, 0.11, 1)
    glass.inputs["Roughness"].default_value = 0.03
    glass.inputs["Metallic"].default_value = 0.9
    glass.inputs["Emission Color"].default_value = (1.0, 0.72, 0.42, 1)
    L_.new(math_("MULTIPLY", lit, v=2.0), glass.inputs["Emission Strength"])
    mix = N_.new("ShaderNodeMixShader")
    L_.new(win, mix.inputs[0]); L_.new(wall.outputs[0], mix.inputs[1]); L_.new(glass.outputs[0], mix.inputs[2])
    roof = N_.new("ShaderNodeBsdfPrincipled")
    roof.inputs["Base Color"].default_value = (0.25, 0.25, 0.25, 1); roof.inputs["Roughness"].default_value = 0.95
    mix2 = N_.new("ShaderNodeMixShader")
    L_.new(vert, mix2.inputs[0]); L_.new(roof.outputs[0], mix2.inputs[1]); L_.new(mix.outputs[0], mix2.inputs[2])
    L_.new(mix2.outputs[0], out.inputs["Surface"])
    return m


def ground_mat():
    """Urban ground: patches of dry grass, dirt and concrete lots (large-scale noise), fine grain bump."""
    m = pbr("ground", (0.2, 0.2, 0.2), 0.9)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    big = nt.nodes.new("ShaderNodeTexNoise"); big.inputs["Scale"].default_value = 0.012; big.inputs["Detail"].default_value = 6
    nt.links.new(tc.outputs["Object"], big.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    e = ramp.color_ramp.elements
    e[0].position = 0.30; e[0].color = (0.07, 0.085, 0.04, 1)      # dry grass
    e[1].position = 0.62; e[1].color = (0.16, 0.16, 0.155, 1)      # concrete / paving
    e2 = e.new(0.42); e2.color = (0.075, 0.075, 0.08, 1)            # old asphalt lots
    nt.links.new(big.outputs["Fac"], ramp.inputs["Fac"]); nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    fine = nt.nodes.new("ShaderNodeTexNoise"); fine.inputs["Scale"].default_value = 3.0
    nt.links.new(tc.outputs["Object"], fine.inputs["Vector"])
    bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.3
    nt.links.new(fine.outputs["Fac"], bp.inputs["Height"]); nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


def trees(V):
    """Palms and street trees along the outside of both carriageways (instances of 3 prototypes)."""
    leaf = noisy("leaf", (0.035, 0.075, 0.02), 0.65, scale=6, var=0.45, bump=0.8)
    leaf.node_tree.nodes["Principled BSDF"].inputs["Subsurface Weight"].default_value = 0.15
    bark = noisy("bark", (0.16, 0.12, 0.08), 0.9, scale=10, var=0.3, bump=0.4)
    protos = []

    def blob(loc, scale, subdiv=3, strength=0.9):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=subdiv, radius=1.0, location=loc)
        o = bpy.context.active_object
        o.scale = scale
        bpy.ops.object.transform_apply(location=False, scale=True)
        d = o.modifiers.new("d", "DISPLACE")
        tex = bpy.data.textures.new("tt", "VORONOI"); tex.noise_scale = 0.35; d.texture = tex; d.strength = strength
        bpy.ops.object.modifier_apply(modifier="d")
        o.data.materials.append(leaf)
        return o

    for kind in range(3):
        parts = []
        if kind == 0:      # palm: tall thin trunk, 12 drooping fronds
            bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.22, depth=12, location=(0, 0, 6))
            tr_ = bpy.context.active_object; tr_.data.materials.append(bark); parts.append(tr_)
            for j in range(12):
                a = 2 * math.pi * j / 12 + rnd.uniform(-0.15, 0.15)
                bpy.ops.mesh.primitive_cube_add(size=1.0)
                fr = bpy.context.active_object
                fr.scale = (2.4, 0.45, 0.04)
                bpy.ops.object.transform_apply(scale=True)
                for v_ in fr.data.vertices:              # droop: bend down with distance from the trunk
                    u = v_.co.x + 1.2
                    v_.co.z -= 0.22 * u * u
                    v_.co.y *= max(0.25, 1 - abs(v_.co.x) / 2.4)
                fr.location = (1.2 * math.cos(a), 1.2 * math.sin(a), 12.0)
                fr.rotation_euler = (0, -0.25, a)
                bpy.ops.object.transform_apply(location=True, rotation=True)
                fr.data.materials.append(leaf); parts.append(fr)
        else:              # street tree: clump of 5 irregular blobs on a short trunk
            h = 4.0 + kind
            bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.25, depth=h, location=(0, 0, h / 2))
            tr_ = bpy.context.active_object; tr_.data.materials.append(bark); parts.append(tr_)
            for j in range(5):
                a = 2 * math.pi * j / 5
                r_ = 1.6 if j else 0
                parts.append(blob((r_ * math.cos(a), r_ * math.sin(a), h + 1.2 + rnd.uniform(-0.4, 0.8)),
                                  (2.0 + kind * 0.4, 2.0 + kind * 0.4, 1.6 + kind * 0.3)))
            parts.append(blob((0, 0, h + 2.4), (2.2, 2.2, 1.8)))
        bpy.ops.object.select_all(action="DESELECT")
        for o in parts:
            o.select_set(True)
        bpy.context.view_layer.objects.active = parts[0]
        bpy.ops.object.join()
        can = bpy.context.active_object
        can.location = (0, 0, -1000); can.hide_render = True
        protos.append(can)
    other = {"nb": V["sb"], "sb": V["nb"]}
    lw, nl = 3.7, 4
    n = 0
    for k in ("nb", "sb"):
        pts = V[k]
        oth = [Vector((x, y, 0)) for x, y in other[k]]
        dense = []
        for q0, q1 in zip(oth[:-1], oth[1:]):
            for u in np.linspace(0, 1, 12):
                dense.append(q0.lerp(q1, float(u)))
        acc = 0.0
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            t_ = Vector((x1 - x0, y1 - y0, 0)); L = t_.length
            if L < 1e-3:
                continue
            t_.normalize(); rgt = Vector((t_.y, -t_.x, 0))
            s = rnd.uniform(0, 12)
            while s < L:
                pos = Vector((x0, y0, 0)) + t_ * s + rgt * (nl * lw + 7 + rnd.uniform(0, 9))
                if min((pos - q).length for q in dense) > nl * lw + 6:
                    ob = bpy.data.objects.new(f"tree{n}", protos[rnd.choice([0, 0, 1, 2])].data)
                    ob.location = pos; ob.rotation_euler.z = rnd.uniform(0, 6.28)
                    sc_ = rnd.uniform(0.8, 1.2); ob.scale = (sc_, sc_, sc_)
                    bpy.context.collection.objects.link(ob); n += 1
                s += rnd.uniform(12, 22)
    return n


# ============================================================================ geometry
class MB:
    def __init__(self):
        self.v, self.f, self.mi = [], [], []

    def quad(self, a, b, c, d, mat=0):
        o = len(self.v)
        self.v += [tuple(a), tuple(b), tuple(c), tuple(d)]
        self.f.append((o, o + 1, o + 2, o + 3)); self.mi.append(mat)

    def box(self, cx, cy, cz, sx, sy, sz, mat=0, yaw=0.0):
        ch, sh = math.cos(yaw), math.sin(yaw)
        o = len(self.v)
        for dz in (-0.5, 0.5):
            for dx, dy in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
                x, y = dx * sx, dy * sy
                self.v.append((cx + ch * x - sh * y, cy + sh * x + ch * y, cz + dz * sz))
        for q in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
            self.f.append(tuple(o + i for i in q)); self.mi.append(mat)

    def cyl(self, cx, cy, z0, r, h, seg=16, mat=0, axis="z", yaw=0.0):
        o = len(self.v)
        ch, sh = math.cos(yaw), math.sin(yaw)
        for zz in (0, h):
            for k in range(seg):
                a = 2 * math.pi * k / seg
                if axis == "z":
                    self.v.append((cx + r * math.cos(a), cy + r * math.sin(a), z0 + zz))
                else:   # wheel: axis across the vehicle (local y)
                    lx, ly, lz = r * math.cos(a), -h / 2 + zz, r * math.sin(a)
                    self.v.append((cx + ch * lx - sh * ly, cy + sh * lx + ch * ly, z0 + lz))
        for k in range(seg):
            k1 = (k + 1) % seg
            self.f.append((o + k, o + k1, o + seg + k1, o + seg + k)); self.mi.append(mat)
        self.f.append(tuple(o + seg + k for k in range(seg))); self.mi.append(mat)
        self.f.append(tuple(o + k for k in reversed(range(seg)))); self.mi.append(mat)

    def build(self, name, mats, smooth=False):
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.v, [], self.f)
        me.update()
        for m in mats:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", self.mi)
        if smooth:
            me.shade_smooth()
        ob = bpy.data.objects.new(name, me)
        bpy.context.collection.objects.link(ob)
        return ob


def import_ply(path, mat):
    bpy.ops.wm.ply_import(filepath=str(path))
    ob = bpy.context.selected_objects[0]
    ob.data.materials.clear(); ob.data.materials.append(mat)
    return ob


def ribbon(mb, pts, off0, off1, z, mat):
    """Strip to the right of a polyline (direction of travel), between lateral offsets off0..off1."""
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        t = Vector((x1 - x0, y1 - y0, 0))
        if t.length < 1e-3:
            continue
        t.normalize()
        rgt = Vector((t.y, -t.x, 0))
        a, b = Vector((x0, y0, z)), Vector((x1, y1, z))
        mb.quad(a + rgt * off0, b + rgt * off0, b + rgt * off1, a + rgt * off1, mat)


def dashes(mb, pts, off, z, mat, dash=3.0, gap=9.0, w=0.15):
    acc = 0.0
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        t = Vector((x1 - x0, y1 - y0, 0))
        L = t.length
        if L < 1e-3:
            continue
        t.normalize()
        rgt = Vector((t.y, -t.x, 0))
        s = (-acc) % (dash + gap)
        while s < L:
            e = min(L, s + dash)
            a = Vector((x0, y0, z)) + t * s + rgt * off
            b = Vector((x0, y0, z)) + t * e + rgt * off
            mb.quad(a - rgt * w / 2, b - rgt * w / 2, b + rgt * w / 2, a + rgt * w / 2, mat)
            s += dash + gap
        acc += L


def vehicle_proto(kind, paint, mats):
    """kind 0 car, 1 van, 2 truck. Local frame: +x forward, z up, centred on the vehicle."""
    mb = MB()
    if kind == 2:
        mb.box(-1.3, 0, 2.45, 9.3, 2.55, 3.1, 1)                 # white trailer
        mb.box(4.3, 0, 1.9, 2.3, 2.45, 2.6, 0)                   # cab (paint)
        mb.box(5.42, 0, 2.3, 0.05, 2.1, 1.0, 2)                  # windscreen
        mb.box(-1.0, 0, 0.75, 10, 1.0, 0.35, 3)                  # chassis
        for x in (-5.0, -3.8, 2.0, 4.6):
            for y in (-1.05, 1.05):
                mb.cyl(x, y, 0.5, 0.5, 0.35, seg=14, mat=3, axis="y")
    else:
        L, W, H = (4.6, 1.85, 1.5) if kind == 0 else (5.9, 2.0, 2.4)
        body_h = H * 0.55
        mb.box(0, 0, 0.3 + body_h / 2, L, W, body_h, 0)
        cab_l = L * (0.52 if kind == 0 else 0.75)
        mb.box(-L * 0.05 if kind == 0 else -L * 0.08, 0, 0.3 + body_h + (H - body_h - 0.3) / 2, cab_l, W * 0.92,
               H - body_h - 0.3, 2 if kind == 0 else 0)
        if kind == 1:
            mb.box(L * 0.32, 0, 0.3 + body_h + 0.35, 0.05, W * 0.85, 0.6, 2)
        for x in (-L * 0.32, L * 0.32):
            for y in (-W / 2 + 0.15, W / 2 - 0.15):
                mb.cyl(x, y, 0.33, 0.33, 0.25, seg=14, mat=3, axis="y")
        mb.box(L / 2 - 0.02, W * 0.33, 0.75, 0.04, 0.3, 0.12, 4)    # headlights
        mb.box(L / 2 - 0.02, -W * 0.33, 0.75, 0.04, 0.3, 0.12, 4)
        mb.box(-L / 2 + 0.02, W * 0.35, 0.8, 0.04, 0.3, 0.1, 5)     # tail lights
        mb.box(-L / 2 + 0.02, -W * 0.35, 0.8, 0.04, 0.3, 0.1, 5)
    ob = mb.build(f"proto_{kind}_{paint}", [mats["paint"][paint], mats["trailer"], mats["glass"], mats["tyre"],
                                             mats["head"], mats["tail"]])
    ob.hide_render = True
    ob.location = (0, 0, -1000)
    return ob


# ============================================================================ animation helpers
def fcurve_keys(ob, path, index, frames, values, interp="LINEAR"):
    ob.animation_data_create()
    if ob.animation_data.action is None:
        ob.animation_data.action = bpy.data.actions.new(ob.name + "_act")
    act = ob.animation_data.action
    try:
        fc = act.fcurves.new(path, index=index)
    except Exception:
        # Blender 5 layered actions: use keyframe_insert once to create the channel, then fill it
        ob.keyframe_insert(path, index=index, frame=frames[0])
        fc = next(c for c in iter_fcurves(ob) if c.data_path == path and c.array_index == index)
        fc.keyframe_points.clear()
    fc.keyframe_points.add(len(frames))
    co = [0.0] * (2 * len(frames))
    co[0::2] = frames
    co[1::2] = values
    fc.keyframe_points.foreach_set("co", co)
    for kp in fc.keyframe_points:
        kp.interpolation = interp
    fc.update()


def iter_fcurves(ob):
    act = ob.animation_data.action
    if hasattr(act, "fcurves") and len(act.fcurves):
        return list(act.fcurves)
    out = []
    for layer in getattr(act, "layers", []):
        for strip in layer.strips:
            for cb in strip.channelbags:
                out += list(cb.fcurves)
    return out


def set_interp(kind):
    bpy.context.preferences.edit.keyframe_new_interpolation_type = kind


def key_cam(cam, tgt, f, loc, look, lens=None):
    set_interp("BEZIER")
    cam.location = loc; cam.keyframe_insert("location", frame=f)
    tgt.location = look; tgt.keyframe_insert("location", frame=f)
    if lens:
        cam.data.lens = lens; cam.data.keyframe_insert("lens", frame=f)


def cone(name, mat, r_end=1.0, segs=32):
    """Unit cone: apex at origin, opening along +z to radius r_end at z = 1."""
    mb = MB()
    o = 0
    mb.v.append((0, 0, 0))
    for k in range(segs):
        a = 2 * math.pi * k / segs
        mb.v.append((r_end * math.cos(a), r_end * math.sin(a), 1.0))
    for k in range(segs):
        mb.f.append((0, 1 + k, 1 + (k + 1) % segs)); mb.mi.append(0)
    ob = mb.build(name, [mat], smooth=True)
    ob.rotation_mode = "QUATERNION"
    return ob


# ============================================================================ main
def setup(sc):
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for dev in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = dev
            prefs.get_devices()
            ok = False
            for d_ in prefs.devices:
                d_.use = d_.type == dev
                ok = ok or d_.use
            if ok:
                break
        except Exception:
            continue
    sc.cycles.device = "GPU"
    sc.cycles.samples = 16 if PREVIEW else SAMPLES
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.03
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 4
    sc.cycles.diffuse_bounces = 2
    sc.cycles.glossy_bounces = 2
    sc.render.use_persistent_data = True
    sc.render.fps = FPS
    sc.frame_start, sc.frame_end = 1, N
    sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
    sc.render.resolution_percentage = 50 if PREVIEW else PCT
    sc.frame_step = FSTEP
    sc.view_settings.view_transform = "AgX"
    for look in ("AgX - Punchy", "AgX - Medium High Contrast"):
        try:
            sc.view_settings.look = look
            break
        except Exception:
            continue
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    sky = w.node_tree.nodes.new("ShaderNodeTexSky")
    for st in ("MULTIPLE_SCATTERING", "NISHITA", "SINGLE_SCATTERING", "HOSEK_WILKIE"):
        try:
            sky.sky_type = st
            break
        except Exception:
            continue
    try:
        sky.sun_elevation = math.radians(14); sky.sun_rotation = math.radians(250)
    except Exception:
        pass
    w.node_tree.links.new(sky.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.3
    sun = bpy.data.lights.new("sun", "SUN"); sun.energy = 2.4; sun.angle = math.radians(1.0); sun.color = (1.0, 0.8, 0.6)
    so = bpy.data.objects.new("sun", sun); so.rotation_euler = (math.radians(76), 0, math.radians(250 - 180))
    sc.collection.objects.link(so)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    setup(sc)
    sd = ROOT / "02_scene/sd/meshes"
    import_ply(sd / "buildings.ply", facade_mat())
    g = import_ply(sd / "ground.ply", ground_mat())
    g.location.z = -0.02
    if (sd / "overpasses.ply").exists():
        import_ply(sd / "overpasses.ply", noisy("deck", (0.52, 0.50, 0.47), 0.8, scale=3, var=0.15))
    # freeway: asphalt, shoulders, markings, jersey barrier
    asphalt = noisy("asphalt", (0.04, 0.04, 0.045), 0.75, scale=80, var=0.4, bump=0.25)
    paint_w = pbr("paint_w", (0.85, 0.85, 0.8), 0.5)
    paint_y = pbr("paint_y", (0.9, 0.7, 0.1), 0.5)
    barrier = noisy("barrier", (0.62, 0.60, 0.56), 0.8, scale=5, var=0.15)
    mb = MB()
    lw = 3.7
    nl = 4
    for k in ("nb", "sb"):
        pts = V[k]
        ribbon(mb, pts, -1.5, nl * lw + 3.0, 0.03, 0)
        ribbon(mb, pts, -1.2, -1.05, 0.035, 2)                 # yellow inner edge line
        ribbon(mb, pts, nl * lw + 0.3, nl * lw + 0.45, 0.035, 1)
        for i in range(1, nl):
            dashes(mb, pts, i * lw, 0.035, 1)
    mb.build("freeway", [asphalt, paint_w, paint_y])
    mb = MB()
    for k in ("nb", "sb"):
        pts = V[k]
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            t = Vector((x1 - x0, y1 - y0, 0))
            L = t.length
            if L < 1e-3:
                continue
            t.normalize(); rgt = Vector((t.y, -t.x, 0))
            c = (Vector((x0, y0, 0)) + Vector((x1, y1, 0))) / 2 - rgt * 2.0
            mb.box(c.x, c.y, 0.45, L + 0.05, 0.5, 0.9, 0, yaw=math.atan2(t.y, t.x))
    for x, y in V["pillars"]:
        mb.cyl(x, y, 0.0, 0.7, V["deck_z"], seg=16, mat=0)
    mb.build("barriers", [barrier])
    # roadside units: pole + two panels
    pole = pbr("pole", (0.55, 0.56, 0.58), 0.4, 0.8)
    panel = pbr("panel", (0.9, 0.9, 0.92), 0.35)
    mb = MB()
    for s in V["sites"]:
        mb.cyl(s["x"], s["y"], 0, 0.18, s["z"] + 0.8, seg=12, mat=0)
        for yaw in s["sectors_yaw_deg"]:
            a = math.radians(yaw)
            mb.box(s["x"] + 0.35 * math.cos(a), s["y"] + 0.35 * math.sin(a), s["z"], 0.12, 0.45, 0.6, 1, yaw=a)
    mb.build("rsus", [pole, panel])
    print("trees:", trees(V))
    # vehicles
    paints = [(0.9, 0.9, 0.9), (0.03, 0.03, 0.035), (0.55, 0.57, 0.6), (0.45, 0.03, 0.03), (0.05, 0.12, 0.35),
              (0.3, 0.32, 0.34), (0.95, 0.95, 0.97)]
    mats = {"paint": [pbr(f"paint{i}", c, 0.25, 0.4, coat=1.0) for i, c in enumerate(paints)],
            "trailer": noisy("trailer", (0.9, 0.9, 0.9), 0.4, scale=2, var=0.1, bump=0.05),
            "glass": pbr("veh_glass", (0.02, 0.025, 0.03), 0.05, 0.3), "tyre": pbr("tyre", (0.02, 0.02, 0.02), 0.8),
            "head": pbr("head", (1, 0.97, 0.9), 0.2, emit=6.0), "tail": pbr("tail", (0.9, 0.02, 0.02), 0.3, emit=4.0)}
    protos = {}
    vehicles = []
    for i, veh in enumerate(V["vehicles"]):
        key = (veh["type"], veh["paint"] % len(paints))
        if key not in protos:
            protos[key] = vehicle_proto(*key, mats)
        ob = bpy.data.objects.new(f"veh{i}", protos[key].data)
        sc.collection.objects.link(ob)
        S = len(veh["x"])
        frames = [f_of(s) for s in range(S)]
        xs, ys = veh["x"], veh["y"]
        zs = [0.0 if o else -200.0 for o in veh["on"]]
        hs, prev = [], None
        for h in veh["h"]:
            h = h if h is not None else (prev or 0.0)
            if prev is not None:      # unwrap so the interpolation never spins
                while h - prev > math.pi:
                    h -= 2 * math.pi
                while h - prev < -math.pi:
                    h += 2 * math.pi
            hs.append(h); prev = h
        fcurve_keys(ob, "location", 0, frames, xs)
        fcurve_keys(ob, "location", 1, frames, ys)
        fcurve_keys(ob, "location", 2, frames, zs, "CONSTANT")
        fcurve_keys(ob, "rotation_euler", 2, frames, hs)
        vehicles.append(ob)
    # beams: hero AI beam (orange), reactive last-beam (white), plus beams of other connected cars (section D)
    H = V["hero"]
    ai_m = pbr("beam_ai", (1.0, 0.42, 0.05), 0.5, emit=5.0, alpha=0.2)
    re_m = pbr("beam_re", (0.9, 0.95, 1.0), 0.5, emit=1.0, alpha=0.12)
    ot_m = pbr("beam_other", (0.2, 0.7, 1.0), 0.5, emit=4.0, alpha=0.25)
    beams = [("beam_ai", H["ai"], ai_m, 0.045), ("beam_reactive", H["reactive"], re_m, 0.04)]
    for j, ob_ in enumerate(V["others"]):
        beams.append((f"beam_o{j}", ob_, ot_m, 0.05))
    for name, track, m, half in beams:
        cn = cone(name, m, r_end=half)
        S = len(track["src"])
        frames, vals = [], {k: [] for k in ("lx", "ly", "lz", "qw", "qx", "qy", "qz", "s")}
        for s_ in range(S):
            src, d, L = track["src"][s_], track["dir"][s_], track["len"][s_]
            frames.append(f_of(s_))
            if src is None or d is None:
                src, d, L = (0, 0, -300), (0, 0, 1), 0.001
            q = Vector((0, 0, 1)).rotation_difference(Vector(d).normalized())
            for k_, v_ in zip(("lx", "ly", "lz"), src):
                vals[k_].append(v_)
            for k_, v_ in zip(("qw", "qx", "qy", "qz"), q):
                vals[k_].append(v_)
            vals["s"].append(L)
        for i_, k_ in enumerate(("lx", "ly", "lz")):
            fcurve_keys(cn, "location", i_, frames, vals[k_], "CONSTANT")
        for i_, k_ in enumerate(("qw", "qx", "qy", "qz")):
            fcurve_keys(cn, "rotation_quaternion", i_, frames, vals[k_], "CONSTANT")
        for i_ in range(3):
            fcurve_keys(cn, "scale", i_, frames, [L_ if i_ == 2 else L_ for L_ in vals["s"]], "CONSTANT")
        show = track.get("show", [A0, N])
        cn.hide_render = True
        cn.keyframe_insert("hide_render", frame=1)
        cn.hide_render = False
        cn.keyframe_insert("hide_render", frame=show[0])
        cn.hide_render = True
        cn.keyframe_insert("hide_render", frame=show[1])
    # camera
    cd = bpy.data.cameras.new("cam"); cd.lens = 28; cd.clip_end = 5000
    cam = bpy.data.objects.new("cam", cd); sc.collection.objects.link(cam); sc.camera = cam
    tgt = bpy.data.objects.new("look", None); sc.collection.objects.link(tgt)
    c = cam.constraints.new("TRACK_TO"); c.target = tgt; c.track_axis, c.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"
    cx, cy = V["centre"]
    key_cam(cam, tgt, A0, (cx + 380, cy - 700, 260), (cx, cy - 80, 0), 32)
    key_cam(cam, tgt, B0 - 1, (cx + 220, cy - 420, 160), (cx, cy - 250, 0), 32)
    hx, hy, hh = H["x"], H["y"], H["h"]

    def hero_at(st):
        st = max(0, min(len(hx) - 1, st))
        return hx[st], hy[st], hh[st] or 0.0
    for f in range(B0, D0, 15):                                    # chase camera (behind, above, slightly right)
        st = (f - 1) // FPSTEP
        x, y, h = hero_at(st)
        back, up, side = (28, 13, -9) if f < C0 else (34, 22, -18)
        loc = (x - back * math.cos(h) + side * math.sin(h), y - back * math.sin(h) - side * math.cos(h), up)
        x2, y2, _ = hero_at(st + 15)
        key_cam(cam, tgt, f, loc, (x2, y2, 2.0), 30 if f < C0 else 26)
    x, y, h = hero_at((D0 - 1) // FPSTEP)
    key_cam(cam, tgt, D0, (x + 160, y - 260, 210), (x, y + 60, 0), 30)
    key_cam(cam, tgt, E0 - 1, (x + 60, y - 300, 240), (x, y + 140, 0), 30)
    key_cam(cam, tgt, E0, (cx + 300, cy - 600, 300), (cx, cy, 0), 32)
    key_cam(cam, tgt, N, (cx + 500, cy - 380, 300), (cx, cy, 0), 32)
    # screen positions for the compositor
    pts_series = {"hero": H, "blocker": V.get("blocker")}
    sp = {}
    for f in range(1, N + 1):
        sc.frame_set(f)
        row = {}
        st = (f - 1) // FPSTEP
        for k, tr_ in pts_series.items():
            if tr_ is None or st >= len(tr_["x"]) or not tr_["on"][st]:
                continue
            v = world_to_camera_view(sc, cam, Vector((tr_["x"][st], tr_["y"][st], 2.0 if k == "hero" else 4.5)))
            if v.z > 0 and 0 <= v.x <= 1 and 0 <= v.y <= 1:
                row[k] = [round(v.x * 1920, 1), round((1 - v.y) * 1080, 1)]
        for s in V["sites"]:
            v = world_to_camera_view(sc, cam, Vector((s["x"], s["y"], s["z"] + 1)))
            if v.z > 0 and 0 <= v.x <= 1 and 0 <= v.y <= 1:
                row[f"rsu{s['id']}"] = [round(v.x * 1920, 1), round((1 - v.y) * 1080, 1)]
        sp[f] = row
    if "--data" not in ARGS:
        json.dump(sp, open(HERE / "screen_points.json", "w"))
        bpy.ops.wm.save_as_mainfile(filepath=str(HERE / "clip_real.blend"))
    OUT.mkdir(exist_ok=True)
    sc.render.image_settings.file_format = "PNG"
    if PREVIEW or STILL:
        for f in ([STILL] if STILL else (120, 400, 700, 900, 1100, 1350, 1700)):
            sc.frame_set(f)
            sc.render.filepath = str(OUT / f"{'smoke' if '--data' in ARGS else 'preview'}_{f:04d}.png")
            bpy.ops.render.render(write_still=True)
        return
    sc.render.filepath = str(OUT / "frame_")
    sc.render.use_overwrite = False
    sc.render.use_placeholder = True
    bpy.ops.render.render(animation=True)


main()
