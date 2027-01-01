# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Random scripts like the ones that agents write. Prints what they read, and the whole scene at the end.
`deferred_update_test.py` runs this in Blender.
"""

import hashlib
import random
import sys

import bpy
from mathutils import Matrix, Vector

first, count = (int(a) for a in sys.argv[-2:])
OPS = bpy.ops


def num(v):
    return [round(float(x), 9) for x in v]


def show(*a):
    print('\nFZ', *a, flush=True)


def update():
    bpy.context.view_layer.update()


def add(r):
    kind = r.randrange(16)
    at = [r.uniform(-9, 9) for _ in range(3)]
    rot = [r.choice([0, 0, r.uniform(-3, 3)]) for _ in range(3)]
    k = dict(location=at, rotation=rot)
    if kind == 0: OPS.mesh.primitive_cube_add(size=r.uniform(.1, 3), **k)
    elif kind == 1: OPS.mesh.primitive_uv_sphere_add(segments=r.randint(3, 9), ring_count=r.randint(3, 6), **k)
    elif kind == 2: OPS.mesh.primitive_cylinder_add(vertices=r.randint(3, 9), depth=r.uniform(.1, 3), **k)
    elif kind == 3: OPS.mesh.primitive_cone_add(vertices=r.randint(3, 9), **k)
    elif kind == 4: OPS.mesh.primitive_plane_add(**k)
    elif kind == 5: OPS.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=4, **k)
    elif kind == 6: OPS.mesh.primitive_ico_sphere_add(subdivisions=1, **k)
    elif kind == 7: OPS.mesh.primitive_circle_add(vertices=5, **k)
    elif kind == 8: OPS.object.empty_add(type=r.choice(['PLAIN_AXES', 'CUBE']), **k)
    elif kind == 9: OPS.object.light_add(type=r.choice(['POINT', 'SUN', 'AREA']), **k)
    elif kind == 10: OPS.object.camera_add(**k)
    elif kind == 11: OPS.object.text_add(**k)
    elif kind == 12: OPS.mesh.primitive_torus_add(major_segments=5, minor_segments=4, **k)
    elif kind == 13: OPS.mesh.primitive_monkey_add(**k)
    elif kind == 14:
        me = bpy.data.meshes.new('own'); me.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
        o = bpy.data.objects.new('own', me); bpy.context.collection.objects.link(o)
        if r.random() < .5: bpy.context.view_layer.objects.active = o
    else:
        o = pick(r)
        if o:
            c = o.copy(); c.location.x += 1; bpy.context.collection.objects.link(c)


def settings(modifiers):
    """Also the results that an update writes into them. How long it took is never the same."""
    return [(p.identifier, getattr(m, p.identifier)) for m in modifiers for p in m.bl_rna.properties
            if p.type in {'INT', 'FLOAT', 'BOOLEAN', 'ENUM'} and not p.is_array and p.identifier != 'execution_time']


def pick(r, kind=None):
    all_objects = [o for o in bpy.data.objects if kind is None or o.type == kind]
    return r.choice(all_objects) if all_objects else None


def change(r, keep):
    o = bpy.context.object if r.random() < .7 else pick(r)
    if o is None: return
    # Blender only updates the active scene, so a changed object of another one has no right answer to compare with.
    if o.name not in bpy.context.scene.objects: return
    w = r.randrange(38)
    if w in (14, 15, 20, 21, 24, 28): update()  # These look at the scene to decide what to do.
    if w == 0: o.name = r.choice(['wall', 'roof', 'a'])
    elif w == 1: o.location = [r.uniform(-5, 5) for _ in range(3)]
    elif w == 2: o.scale = [r.uniform(.1, 3) for _ in range(3)]
    elif w == 3: o.rotation_euler = [r.uniform(-3, 3) for _ in range(3)]
    elif w == 4: o.location.z += 1.5
    elif w == 5: o.rotation_euler[2] = .7
    elif w == 6 and o.type == 'MESH':
        m = bpy.data.materials.new('m'); m.use_nodes = True
        m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (r.random(), .2, .3, 1); o.data.materials.append(m)
    elif w == 7 and o.type == 'MESH':
        m = o.modifiers.new('b', r.choice(['BEVEL', 'SUBSURF', 'SOLIDIFY', 'ARRAY', 'TRIANGULATE']))
        if m and m.type == 'BEVEL': m.width = .05; m.segments = 2
    elif w == 8 and o.type == 'MESH': OPS.object.shade_smooth()
    elif w == 9: OPS.object.shade_flat()
    elif w == 10 and o.type == 'MESH': OPS.object.modifier_add(type='BEVEL')
    elif w == 11 and o.type == 'MESH': OPS.object.material_slot_add()
    elif w == 12 and o.type == 'MESH' and o.data.vertices: o.data.vertices[0].co.x += .5
    elif w == 13:
        p = pick(r)
        if p and p != o and p.parent is None: o.parent = p
    elif w == 14:
        p = pick(r)
        if p and p != o: c = o.constraints.new('COPY_LOCATION'); c.target = p
    elif w == 15: o.hide_viewport = r.random() < .5
    elif w == 16: o.select_set(r.random() < .5)
    elif w == 17: o.dimensions = [r.uniform(.5, 2) for _ in range(3)]
    elif w == 18: o.matrix_world = Matrix.Translation((1, 2, 3)) @ Matrix.Rotation(.5, 4, 'X')
    elif w == 19: OPS.object.select_all(action=r.choice(['SELECT', 'DESELECT', 'INVERT']))
    elif w == 20 and o.type == 'MESH' and o.data.users == 1:
        OPS.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o
        if o.visible_get(): OPS.object.transform_apply(location=False, rotation=True, scale=True)
    elif w == 21 and o.modifiers and o.visible_get() and o.data.users == 1:
        bpy.context.view_layer.objects.active = o; OPS.object.modifier_apply(modifier=o.modifiers[0].name)
    elif w == 22:
        o.keyframe_insert('location', frame=1); o.location.x += 4; o.keyframe_insert('location', frame=20)
    elif w == 23: bpy.context.scene.frame_set(r.randint(1, 20))
    elif w == 24:
        d = o.driver_add('scale', 0).driver; v = d.variables.new(); v.type = 'TRANSFORMS'; v.targets[0].id = pick(r); d.expression = 'var + 1'
    elif w == 25 and len(bpy.data.objects) > 3: keep.clear(); bpy.data.objects.remove(o)
    elif w == 26:
        c = bpy.data.collections.new('c'); bpy.context.scene.collection.children.link(c); c.objects.link(o)
    elif w == 27: o['tag'] = r.random()
    elif w == 28 and o.type == 'MESH' and len([x for x in bpy.data.objects if x.type == 'MESH']) > 2:
        OPS.object.select_all(action='DESELECT'); q = pick(r, 'MESH'); q.select_set(True); o.select_set(True); bpy.context.view_layer.objects.active = o
        keep.clear()
        if o.visible_get() and q.visible_get(): OPS.object.join()
    elif w == 29: OPS.object.duplicate()
    elif w == 30: keep['matrix'] = o.matrix_world
    elif w == 31: keep['graph'] = bpy.context.evaluated_depsgraph_get()
    elif w == 32: keep['loc'] = o.location; keep['box'] = o.bound_box
    elif w == 33 and o.type == 'MESH':
        OPS.object.mode_set(mode='EDIT')
        try: OPS.mesh.select_all(action='SELECT'); OPS.mesh.primitive_cube_add(size=.3); OPS.mesh.subdivide()
        finally: OPS.object.mode_set(mode='OBJECT')
    elif w == 34 and o.type == 'MESH':
        OPS.object.modifier_add(type=r.choice(['DECIMATE', 'SURFACE_DEFORM', 'MULTIRES']))
        if r.random() < .5: show('modifier', settings(bpy.context.object.modifiers[-1:]))
    elif w == 35: keep['objects'] = bpy.context.evaluated_depsgraph_get().objects
    elif w == 36:  # Another scene, which nothing updates after this.
        scene = bpy.data.scenes.get('other') or bpy.data.scenes.new('other')
        override = bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0])
        if r.random() < .5: add(r)
        with override: add(r)
    elif w == 37 and 'handled' not in keep:
        keep['handled'] = handled = []
        if r.random() < .5: add(r)
        bpy.app.handlers.depsgraph_update_post.append(lambda *_: handled.append(1))


def read(r, keep):
    """Reads something twice: as it is, and after an update."""
    state = r.getstate(); show('A'); read_once(r, keep); update(); r.setstate(state); show('B'); read_once(r, keep)


def read_once(r, keep):
    o = bpy.context.object if r.random() < .6 else pick(r)
    w = r.randrange(20)
    if w == 0: show('active', bpy.context.object and bpy.context.object.name)
    elif w == 1: show('selected', sorted(x.name for x in bpy.context.selected_objects))
    elif w == 2: show('names', [x.name for x in bpy.data.objects])
    elif w == 3: show('scene', [x.name for x in bpy.context.scene.objects])
    elif w == 11 and 'matrix' in keep: show('kept matrix', [num(x) for x in keep['matrix']])
    elif w == 12 and 'graph' in keep: show('kept graph', sorted((i.object.name, i.is_instance) for i in keep['graph'].object_instances))
    elif w == 13 and 'loc' in keep: show('kept loc', num(keep['loc']), num(keep['box'][3]))
    elif w == 14: show('layer', [x.name for x in bpy.context.view_layer.objects], [x.name for x in bpy.context.visible_objects])
    elif w == 17 and 'objects' in keep: show('kept objects', sorted(x.name for x in keep['objects']))
    elif w == 18 and 'handled' in keep: show('handled', bool(keep['handled']))
    elif o is None: return
    elif w == 19: show('settings', settings(o.modifiers))
    elif w == 4: show('world', o.name, [num(x) for x in o.matrix_world])
    elif w == 5: show('size', o.name, num(o.dimensions), [num(x) for x in o.bound_box])
    elif w == 6: show('local', o.name, num(o.location), num(o.scale), num(o.rotation_euler), [num(x) for x in o.matrix_local])
    elif w == 7 and o.type == 'MESH': show('mesh', o.name, len(o.data.vertices), len(o.data.polygons), [p.use_smooth for p in o.data.polygons][:5], [m and m.name for m in o.data.materials])
    elif w == 8 and o.type == 'MESH':
        e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()); show('evaluated', o.name, len(e.data.vertices), num(e.matrix_world.translation))
    elif w == 9: show('flags', o.name, o.select_get(), o.visible_get(), o.hide_viewport, [m.name for m in o.modifiers], [s.name for s in o.material_slots])
    elif w == 10 and o.type == 'MESH' and len(o.data.polygons) and o.visible_get(): show('ray', bpy.context.scene.ray_cast(bpy.context.evaluated_depsgraph_get(), Vector((0, 0, 50)), Vector((0, 0, -1)))[0:4:3])
    elif w == 15: show('modifiers', [(m.name, m.type, m.is_active) for m in o.modifiers])
    elif w == 16: show('path', o.path_resolve('matrix_world').translation[:] if r.random() < .5 else o.location[:])


def final():
    sha = hashlib.sha256(); g = bpy.context.evaluated_depsgraph_get()
    for o in bpy.data.objects:
        row = [o.name, o.type, o.parent and o.parent.name, [num(x) for x in o.matrix_world], num(o.location), num(o.scale), num(o.dimensions), o.select_get() if o.name in bpy.context.view_layer.objects else None, [m.type for m in o.modifiers], sorted(c.name for c in o.users_collection)]
        if o.type == 'MESH':
            e = o.evaluated_get(g).data; row += [[num(v.co) for v in e.vertices], [tuple(p.vertices) for p in e.polygons]]
        sha.update(repr(row).encode()); show('final', o.name, hashlib.sha256(repr(row).encode()).hexdigest()[:10])
    show('end', len(bpy.data.objects), sha.hexdigest()[:16])


for seed in range(first, first + count):
    r = random.Random(seed); keep = {}
    bpy.ops.wm.read_factory_settings(use_empty=seed % 3 > 0)
    show('SEED', seed)
    for _ in range(r.randint(5, 45)):
        x = r.random()
        try:
            if x < .45: add(r)
            elif x < .8: change(r, keep)
            else: read(r, keep)
        except (RuntimeError, ReferenceError, TypeError, AttributeError) as e:
            show('error', type(e).__name__, str(e)[:120])
    final()
