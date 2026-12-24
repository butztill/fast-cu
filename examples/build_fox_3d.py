"""Build a stylized 3D anthro fox matching our KolourPaint fox in Blender 5.x."""

import math
import traceback
from pathlib import Path

LOG_PATH = str(Path(__file__).resolve().parent / "blender_build.log")


def log(msg):
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")


def main():
    import bpy
    from mathutils import Vector

    open(LOG_PATH, "w", encoding="utf-8").close()
    log(f"Blender version: {bpy.app.version_string}")

    # Clear existing objects without destroying UI/context
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    scene = bpy.context.scene

    def make_mat(name, rgba, roughness=0.55, metallic=0.0, emission=None, emission_strength=0.0):
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            if "Base Color" in bsdf.inputs:
                bsdf.inputs["Base Color"].default_value = rgba
            if "Roughness" in bsdf.inputs:
                bsdf.inputs["Roughness"].default_value = roughness
            if "Metallic" in bsdf.inputs:
                bsdf.inputs["Metallic"].default_value = metallic
            if emission is not None and "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = emission
                if "Emission Strength" in bsdf.inputs:
                    bsdf.inputs["Emission Strength"].default_value = emission_strength
        return mat

    def _get_active():
        obj = bpy.context.active_object
        if obj is None and bpy.context.selected_objects:
            obj = bpy.context.selected_objects[0]
        return obj

    def set_smooth(obj):
        if obj and obj.type == "MESH":
            for poly in obj.data.polygons:
                poly.use_smooth = True

    def add_subsurf(obj, levels=1):
        if obj and obj.type == "MESH":
            mod = obj.modifiers.new(name="Subsurf", type="SUBSURF")
            mod.levels = levels
            mod.render_levels = levels

    def assign_mat(obj, mat):
        if obj is None or mat is None:
            return
        if obj.data.materials:
            obj.data.materials[0] = mat
        else:
            obj.data.materials.append(mat)

    def add_sphere(name, loc, scale, mat, rot=(0, 0, 0), subsurf=2):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=1.0, location=loc, rotation=rot)
        obj = _get_active()
        obj.name = name
        obj.scale = scale
        assign_mat(obj, mat)
        set_smooth(obj)
        if subsurf > 0:
            add_subsurf(obj, subsurf)
        return obj

    def add_cone(name, loc, r1, r2, depth, mat, rot=(0, 0, 0), scale=(1, 1, 1), verts=24):
        bpy.ops.mesh.primitive_cone_add(vertices=verts, radius1=r1, radius2=r2, depth=depth, location=loc, rotation=rot)
        obj = _get_active()
        obj.name = name
        obj.scale = scale
        assign_mat(obj, mat)
        set_smooth(obj)
        add_subsurf(obj, 1)
        return obj

    def add_cyl(name, loc, radius, depth, mat, rot=(0, 0, 0), scale=(1, 1, 1), verts=28):
        bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth, location=loc, rotation=rot)
        obj = _get_active()
        obj.name = name
        obj.scale = scale
        assign_mat(obj, mat)
        set_smooth(obj)
        return obj

    def add_torus(name, loc, major_r, minor_r, mat, rot=(0, 0, 0), scale=(1, 1, 1)):
        bpy.ops.mesh.primitive_torus_add(
            major_segments=36, minor_segments=18, major_radius=major_r, minor_radius=minor_r, location=loc, rotation=rot
        )
        obj = _get_active()
        obj.name = name
        obj.scale = scale
        assign_mat(obj, mat)
        set_smooth(obj)
        return obj

    def make_curve_tube(name, points, radii, mat, bevel_res=6):
        curve_data = bpy.data.curves.new(name=name, type="CURVE")
        curve_data.dimensions = "3D"
        curve_data.resolution_u = 16
        curve_data.bevel_depth = 1.0
        curve_data.bevel_resolution = bevel_res
        if hasattr(curve_data, "use_fill_caps"):
            curve_data.use_fill_caps = True

        spline = curve_data.splines.new("POLY")
        spline.points.add(len(points) - 1)
        for i, (pt, r) in enumerate(zip(points, radii, strict=True)):
            spline.points[i].co = (pt[0], pt[1], pt[2], 1.0)
            spline.points[i].radius = r

        obj = bpy.data.objects.new(name, curve_data)
        bpy.context.collection.objects.link(obj)
        assign_mat(obj, mat)
        return obj

    # --- MATERIALS ---
    mat_orange = make_mat("FoxOrange", (0.95, 0.36, 0.04, 1.0), roughness=0.62)
    mat_cream = make_mat("FoxCream", (0.98, 0.94, 0.88, 1.0), roughness=0.68)
    mat_ear_inner = make_mat("EarInner", (0.98, 0.72, 0.56, 1.0), roughness=0.65)
    mat_ear_tip = make_mat("EarTip", (0.14, 0.08, 0.06, 1.0), roughness=0.6)
    mat_red = make_mat("ScarfRed", (0.86, 0.08, 0.10, 1.0), roughness=0.72)
    mat_blue = make_mat("JacketBlue", (0.06, 0.22, 0.92, 1.0), roughness=0.58)
    mat_dark = make_mat("DarkTrim", (0.05, 0.05, 0.07, 1.0), roughness=0.35)
    mat_eye_white = make_mat("EyeWhite", (0.99, 0.99, 1.0, 1.0), roughness=0.18)
    mat_eye_glint = make_mat("EyeGlint", (1.0, 1.0, 1.0, 1.0), roughness=0.05, emission=(1, 1, 1, 1), emission_strength=2.5)
    mat_nose = make_mat("NoseBlack", (0.03, 0.03, 0.04, 1.0), roughness=0.22)
    mat_floor = make_mat("StudioFloor", (0.09, 0.11, 0.17, 1.0), roughness=0.75)

    # --- HEAD ---
    add_sphere("Head", (0, 0, 2.35), (0.68, 0.62, 0.58), mat_orange)
    for side in (-1, 1):
        add_cone(f"CheekTuftTop_{side}", (side * 0.72, 0.05, 2.18), 0.24, 0.03, 0.52, mat_orange, rot=(0, side * 1.38, -side * 0.15))
        add_cone(f"CheekTuftBot_{side}", (side * 0.64, 0.10, 2.02), 0.20, 0.03, 0.44, mat_orange, rot=(0, side * 1.55, -side * 0.20))

    add_cone("ForeheadTuft1", (-0.05, 0.20, 2.92), 0.16, 0.02, 0.36, mat_orange, rot=(0.25, -0.22, 0))
    add_cone("ForeheadTuft2", (0.10, 0.18, 2.86), 0.13, 0.02, 0.30, mat_orange, rot=(0.25, 0.30, 0))

    # Muzzle & nose & smile
    add_sphere("MuzzleBridge", (0, 0.52, 2.19), (0.28, 0.36, 0.20), mat_orange)
    add_sphere("MuzzleCream", (0, 0.55, 2.06), (0.30, 0.34, 0.18), mat_cream)
    add_sphere("Nose", (0, 0.88, 2.19), (0.11, 0.09, 0.08), mat_nose, subsurf=1)
    make_curve_tube(
        "Smile",
        [(-0.20, 0.73, 2.04), (-0.10, 0.82, 1.98), (0.0, 0.85, 2.02), (0.10, 0.82, 1.98), (0.20, 0.73, 2.04)],
        [0.018] * 5,
        mat_dark,
    )

    # Big pointed ears
    for side in (-1, 1):
        add_cone(
            f"EarOuter_{side}",
            (side * 0.48, -0.02, 3.06),
            0.29,
            0.04,
            0.92,
            mat_orange,
            rot=(0.08, side * 0.30, 0),
            scale=(0.88, 0.48, 1.0),
        )
        add_cone(
            f"EarInner_{side}",
            (side * 0.48, 0.09, 3.01),
            0.18,
            0.025,
            0.66,
            mat_ear_inner,
            rot=(0.08, side * 0.30, 0),
            scale=(0.82, 0.25, 1.0),
        )
        add_cone(
            f"EarTip_{side}", (side * 0.61, 0.01, 3.44), 0.10, 0.02, 0.26, mat_ear_tip, rot=(0.08, side * 0.30, 0), scale=(0.88, 0.48, 1.0)
        )

    # Eyes & brows
    for side in (-1, 1):
        add_sphere(f"EyeWhite_{side}", (side * 0.26, 0.54, 2.42), (0.14, 0.09, 0.17), mat_eye_white, subsurf=1)
        add_sphere(f"EyePupil_{side}", (side * 0.26, 0.61, 2.42), (0.075, 0.05, 0.11), mat_dark, subsurf=1)
        add_sphere(f"EyeGlint_{side}", (side * 0.23, 0.655, 2.47), (0.028, 0.02, 0.032), mat_eye_glint, subsurf=1)
        make_curve_tube(
            f"Brow_{side}",
            [(side * 0.12, 0.58, 2.63), (side * 0.27, 0.57, 2.68), (side * 0.42, 0.50, 2.60)],
            [0.026, 0.032, 0.024],
            mat_dark,
        )

    # --- NECK, SCARF & CHEST FLUFF ---
    add_cyl("Neck", (0, 0, 1.78), 0.22, 0.38, mat_orange)
    add_torus("Scarf", (0, 0.02, 1.69), 0.33, 0.11, mat_red, scale=(1.05, 1.0, 0.85))
    add_cone("ScarfEnd", (-0.22, 0.38, 1.44), 0.10, 0.06, 0.46, mat_red, rot=(0.15, 0.18, 0), scale=(1.0, 0.35, 1.0))

    add_cone("ChestFluffCenter", (0, 0.42, 1.38), 0.22, 0.03, 0.42, mat_cream, rot=(math.pi - 0.18, 0, 0), scale=(0.9, 0.45, 1.0))
    add_cone("ChestFluffL", (-0.16, 0.38, 1.44), 0.14, 0.03, 0.32, mat_cream, rot=(math.pi - 0.15, 0.28, 0), scale=(0.8, 0.45, 1.0))
    add_cone("ChestFluffR", (0.16, 0.38, 1.44), 0.14, 0.03, 0.32, mat_cream, rot=(math.pi - 0.15, -0.28, 0), scale=(0.8, 0.45, 1.0))

    # --- TORSO (BLUE JACKET) & ARMS ---
    add_sphere("Torso", (0, 0, 1.08), (0.58, 0.42, 0.68), mat_blue)
    add_cyl("Zipper", (0, 0.41, 1.02), 0.028, 0.96, mat_dark, scale=(1.0, 0.45, 1.0))

    make_curve_tube(
        "ArmLeft",
        [(-0.50, 0.0, 1.45), (-0.72, 0.02, 1.08), (-0.74, 0.08, 0.62)],
        [0.19, 0.16, 0.15],
        mat_blue,
    )
    add_sphere("PawLeft", (-0.74, 0.10, 0.48), (0.16, 0.14, 0.18), mat_orange)

    make_curve_tube(
        "ArmRight",
        [(0.50, 0.0, 1.45), (0.86, 0.08, 1.24), (1.12, 0.16, 1.48), (1.18, 0.18, 1.92)],
        [0.19, 0.16, 0.14, 0.13],
        mat_blue,
    )
    add_sphere("PawRight", (1.18, 0.18, 2.08), (0.17, 0.12, 0.19), mat_orange)
    for i, fx in enumerate((-0.11, -0.04, 0.04, 0.11)):
        add_sphere(f"Finger_{i}", (1.18 + fx, 0.18, 2.26 + (0.03 if i in (1, 2) else 0.0)), (0.042, 0.042, 0.075), mat_orange, subsurf=1)

    # --- LEGS & FEET ---
    for side in (-1, 1):
        add_cyl(f"Leg_{side}", (side * 0.25, 0.0, 0.34), 0.17, 0.68, mat_dark)
        add_sphere(f"Foot_{side}", (side * 0.25, 0.16, 0.08), (0.18, 0.28, 0.10), mat_orange)

    # --- BIG BUSHY TAIL ---
    tail_pts = [
        (0.0, -0.34, 0.62),
        (-0.35, -0.58, 0.66),
        (-0.82, -0.72, 0.92),
        (-1.12, -0.62, 1.40),
        (-1.20, -0.45, 1.92),
        (-1.05, -0.30, 2.34),
    ]
    tail_radii = [0.16, 0.30, 0.42, 0.44, 0.34, 0.16]
    make_curve_tube("TailOrange", tail_pts, tail_radii, mat_orange, bevel_res=10)
    add_cone("TailTipWhite", (-0.98, -0.24, 2.48), 0.25, 0.03, 0.52, mat_cream, rot=(0.30, 0.48, 0))

    # --- FLOOR ---
    bpy.ops.mesh.primitive_circle_add(vertices=64, radius=12.0, fill_type="NGON", location=(0, 0, 0))
    floor = _get_active()
    floor.name = "Floor"
    assign_mat(floor, mat_floor)

    # --- WORLD & LIGHTS ---
    world = bpy.data.worlds.new("FoxWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.04, 0.05, 0.11, 1.0)
        bg.inputs["Strength"].default_value = 0.9

    def add_area_light(name, loc, target, energy, color, size):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.color = color
        ldata.size = size
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = loc
        lobj.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        return lobj

    add_area_light("KeyLight", (3.8, 4.5, 4.8), (0, 0, 1.7), 650, (1.0, 0.94, 0.86), 3.0)
    add_area_light("FillLight", (-4.2, 3.2, 2.8), (0, 0, 1.7), 260, (0.68, 0.82, 1.0), 3.5)
    add_area_light("RimLight", (-1.8, -4.4, 4.2), (0, 0, 1.9), 420, (0.75, 0.86, 1.0), 2.5)

    # --- CAMERA ---
    cam_data = bpy.data.cameras.new("FoxCamera")
    cam_data.lens = 45
    cam_obj = bpy.data.objects.new("FoxCamera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = (0.9, 6.2, 2.25)
    cam_obj.rotation_euler = (Vector((-0.05, 0.0, 1.65)) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj

    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    space.shading.type = "MATERIAL"
                    space.region_3d.view_perspective = "CAMERA"
                    space.overlay.show_overlays = False

    out_path = str(Path(__file__).resolve().parent / "anthro_fox.blend")
    bpy.ops.wm.save_as_mainfile(filepath=out_path)
    log(f"SUCCESS: Saved {out_path}")


try:
    main()
except Exception:
    log(traceback.format_exc())
