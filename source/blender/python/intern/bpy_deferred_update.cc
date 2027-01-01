/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pythonintern
 */

#include <Python.h>

#include <cstdlib>

#include "BLI_index_range.hh"
#include "BLI_string.hh"
#include "BLI_threads.hh"

#include "DNA_ID.h"
#include "DNA_object_types.h"

#include "BKE_anim_data.hh"
#include "BKE_context.hh"
#include "BKE_global.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "bpy_capi_utils.hh"
#include "bpy_deferred_update.hh"
#include "bpy_operator_function.hh"

namespace blender {

bool bpy_deferred_update_pending = false;

/** The Python functions that run with each update. Handlers must see every update. */
static PyObject *handler_lists[2] = {nullptr, nullptr};

static bool has_update_handlers()
{
  if (!handler_lists[0]) {
    PyObject *app = PyImport_ImportModule("bpy.app.handlers");
    if (!app) {
      PyErr_Clear();
      return true;
    }
    handler_lists[0] = PyObject_GetAttrString(app, "depsgraph_update_pre");
    handler_lists[1] = PyObject_GetAttrString(app, "depsgraph_update_post");
    Py_DECREF(app);
  }
  for (PyObject *list : handler_lists) {
    if (!list || !PyList_Check(list) || PyList_GET_SIZE(list) != 0) {
      PyErr_Clear();
      return true;
    }
  }
  return false;
}

void bpy_deferred_update_run()
{
  if (!BLI_thread_is_main()) {
    return;
  }
  bpy_deferred_update_pending = false;
  bContext *C = BPY_context_get();
  if (!C) {
    return;
  }
  /* There were no handlers when the operator ran. Any that were added since must not run for it. */
  PyObject *error_type, *error_value, *error_traceback;
  PyErr_Fetch(&error_type, &error_value, &error_traceback);
  PyObject *handlers[2];
  for (const int i : IndexRange(2)) {
    handlers[i] = PyList_GetSlice(handler_lists[i], 0, PY_SSIZE_T_MAX);
    PyList_SetSlice(handler_lists[i], 0, PY_SSIZE_T_MAX, nullptr);
  }
  bpy_op_view_layer_update(C);
  for (const int i : IndexRange(2)) {
    PyList_SetSlice(handler_lists[i], 0, 0, handlers[i]);
    Py_XDECREF(handlers[i]);
  }
  PyErr_Restore(error_type, error_value, error_traceback);
}

bool bpy_deferred_update_supports_operator(bContext *C, const char *idname)
{
#ifdef WITH_BLOOD
  static const bool is_disabled = getenv("BLOODCLAY_UPDATE_EACH_CALL") != nullptr;
#else
  const bool is_disabled = true;
#endif
  if (is_disabled || !G.background || !BLI_thread_is_main()) {
    return false;
  }
  /* These add an object, or only change flags, names and settings. None of them reads a result of
   * the update, such as a world matrix or an evaluated mesh. */
  const bool adds_mesh = STR_ELEM(idname,
                                  "MESH_OT_primitive_plane_add",
                                  "MESH_OT_primitive_cube_add",
                                  "MESH_OT_primitive_circle_add",
                                  "MESH_OT_primitive_cylinder_add",
                                  "MESH_OT_primitive_cone_add",
                                  "MESH_OT_primitive_grid_add",
                                  "MESH_OT_primitive_monkey_add",
                                  "MESH_OT_primitive_uv_sphere_add",
                                  "MESH_OT_primitive_ico_sphere_add");
  if (!adds_mesh && !STR_ELEM(idname,
                              "OBJECT_OT_empty_add",
                              "OBJECT_OT_light_add",
                              "OBJECT_OT_camera_add",
                              "OBJECT_OT_text_add",
                              "OBJECT_OT_shade_smooth",
                              "OBJECT_OT_shade_flat",
                              "OBJECT_OT_modifier_add",
                              "OBJECT_OT_material_slot_add"))
  {
    return false;
  }
  return CTX_data_view_layer(C) && CTX_data_mode_enum(C) == CTX_MODE_OBJECT &&
         !has_update_handlers();
}

bool bpy_deferred_update_is_independent(const PointerRNA &ptr, const char *name)
{
  if (ptr.type == nullptr) {
    return false;
  }
  if (has_update_handlers()) {
    /* They were added after the operator. Update before anything changes that they should see. */
    return false;
  }
  if (ptr.type == RNA_Context) {
    return STR_ELEM(name, "object", "active_object", "scene", "collection", "view_layer");
  }
  if (ptr.type == RNA_BlendData) {
    return true;
  }
  const char *type = RNA_struct_identifier(ptr.type);
  if (STRPREFIX(type, "BlendData")) {
    return STREQ(name, "new");
  }
  const ID *id = ptr.owner_id;
  if (id == nullptr || BKE_animdata_from_id(id) != nullptr) {
    /* The update writes animated values back. */
    return false;
  }
  switch (GS(id->name)) {
    case ID_OB:
      if (ptr.type == RNA_Object) {
        return STR_ELEM(name,
                        "name",
                        "type",
                        "data",
                        "location",
                        "rotation_euler",
                        "scale",
                        "modifiers",
                        "material_slots",
                        "active_material",
                        "parent",
                        "hide_render");
      }
      if (ptr.type == RNA_ObjectModifiers) {
        return STREQ(name, "new");
      }
      if (ptr.type == RNA_MaterialSlot) {
        return STREQ(name, "material");
      }
      if (RNA_struct_is_a(ptr.type, RNA_Modifier) && !STREQ(name, "is_active")) {
        /* The update writes results into some of the others, such as `face_count` of Decimate. */
        PointerRNA modifier = ptr;
        PropertyRNA *prop = RNA_struct_find_property(&modifier, name);
        return prop && (RNA_property_flag(prop) & PROP_EDITABLE);
      }
      return false;
    case ID_ME:
      if (ptr.type == RNA_Mesh) {
        return STR_ELEM(name, "name", "materials", "vertices", "edges", "loops", "polygons");
      }
      if (ptr.type == RNA_IDMaterials) {
        return STR_ELEM(name, "append", "clear");
      }
      return ELEM(ptr.type, RNA_MeshVertex, RNA_MeshEdge, RNA_MeshLoop, RNA_MeshPolygon);
    case ID_GR:
      if (ptr.type == RNA_Collection) {
        return STR_ELEM(name, "name", "objects", "children");
      }
      return ELEM(ptr.type, RNA_CollectionObjects, RNA_CollectionChildren) && STREQ(name, "link");
    case ID_LA:
    case ID_CA:
      return !STR_ELEM(name, "animation_data_create", "animation_data_clear", "view_frame");
    case ID_MA:
    case ID_NT:
      /* Also nodes, sockets and links. */
      return !STR_ELEM(name, "animation_data_create", "animation_data_clear");
    default:
      return false;
  }
}

}  // namespace blender
