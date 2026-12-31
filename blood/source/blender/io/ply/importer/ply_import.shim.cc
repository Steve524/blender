/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `ply_import.blood`. Has the elements of the header, and makes the objects. */

#include <array>
#include <string>
#include <utility>

#include "BKE_context.hh"
#include "BKE_layer.hh"
#include "BKE_lib_id.hh"
#include "BKE_library.hh"
#include "BKE_mesh.hh"
#include "BKE_object.hh"
#include "BKE_report.hh"

#include "DNA_collection_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"

#include "BLI_math_matrix_c.hh"
#include "BLI_math_rotation_c.hh"
#include "BLI_memory_utils.hh"
#include "BLI_set.hh"
#include "BLI_span.hh"
#include "BLI_string.hh"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_build.hh"

#include "ply_data.hh"
#include "ply_import.hh"

#include "BKE_pointcloud.hh"
#include "ply_import_buffer.hh"
#include "ply_import_data.hh"
#include "ply_import_gsplat.hh"
#include "ply_import_mesh.hh"

#include "CLG_log.h"

#include "blender_blood.h"

namespace blender {

static CLG_LogRef LOG = {"io.ply"};

namespace io::ply {

/* The values in `ply_import.blood`. */
static_assert(NONE == 0 && CHAR == 1 && UCHAR == 2 && SHORT == 3 && USHORT == 4 && INT == 5 &&
              UINT == 6 && FLOAT == 7 && DOUBLE == 8);
static_assert(ASCII == 0 && BINARY_LE == 1 && BINARY_BE == 2);

enum { LINE_OTHER = 0, LINE_FORMAT = 1, LINE_ELEMENT = 2, LINE_PROPERTY = 3, LINE_END = 4 };

/* In the order of the errors in `ply_import.blood`. */
static const char *header_errors[] = {
    nullptr,
    "Invalid PLY header.",
    "Unknown format.",
    "Invalid element count.",
    "Property without element.",
    "No end_header.",
};

const char *read_header(PlyReadBuffer &file, PlyHeader &r_header)
{
  Span<char> text = file.read_line();
  const auto text_data = [&]() { return reinterpret_cast<const uint8_t *>(text.data()); };
  if (const int error = bld_ply_import_is_ply(text_data(), size_t(text.size()))) {
    return header_errors[error];
  }

  blender_io_ply_header_Line line = {};
  while (line.kind != LINE_END) {
    text = file.read_line();
    line = {};
    if (const int error = bld_ply_import_header_line(
            text_data(), size_t(text.size()), !r_header.elements.is_empty(), &line))
    {
      return header_errors[error];
    }
    const auto name = [&]() {
      return std::string(text.data() + line.name_start, size_t(line.name_end - line.name_start));
    };
    if (line.kind == LINE_FORMAT) {
      r_header.type = PlyFormatType(line.value_type);
    }
    else if (line.kind == LINE_ELEMENT) {
      PlyElement element;
      element.name = name();
      element.count = line.count;
      r_header.elements.append(std::move(element));
    }
    else if (line.kind == LINE_PROPERTY) {
      PlyProperty property;
      property.name = name();
      property.type = PlyDataTypes(line.value_type);
      property.count_type = PlyDataTypes(line.count_type);
      r_header.elements.last().properties.append(std::move(property));
    }
  }

  file.after_header(r_header.type != PlyFormatType::ASCII);
  for (PlyElement &el : r_header.elements) {
    el.calc_stride();
  }
  return nullptr;
}

static void report_exception(const PLYImportParams &import_params,
                             const StringRefNull ob_name,
                             const std::exception &ex)
{
  /* Read buffer errors for malformed files, or allocation failure for huge counts. */
  CLOG_ERROR(&LOG, "PLY Importer: %s: %s", ob_name.c_str(), ex.what());
  BKE_reportf(
      import_params.reports, RPT_ERROR, "PLY Importer: %s: %s", ob_name.c_str(), ex.what());
}

static std::unique_ptr<PlyData> read_ply_to_data(const PLYImportParams &import_params,
                                                 const StringRefNull ob_name)
{
  try {
    /* Parse header. */
    PlyReadBuffer file(import_params.filepath, 64 * 1024);

    PlyHeader header;
    const char *err = read_header(file, header);
    if (err != nullptr) {
      CLOG_ERROR(&LOG, "PLY Importer: %s: %s", ob_name.c_str(), err);
      BKE_reportf(import_params.reports, RPT_ERROR, "PLY Importer: %s: %s", ob_name.c_str(), err);
      return nullptr;
    }

    /* Parse actual file data. */
    std::unique_ptr<PlyData> data = import_ply_data(file, header);
    if (data == nullptr) {
      CLOG_ERROR(&LOG, "PLY Importer: failed importing %s, unknown error", ob_name.c_str());
      BKE_report(
          import_params.reports, RPT_ERROR, "PLY Importer: failed importing, unknown error");
      return nullptr;
    }
    if (!data->error.empty()) {
      CLOG_ERROR(
          &LOG, "PLY Importer: failed importing %s: %s", ob_name.c_str(), data->error.c_str());
      BKE_reportf(import_params.reports,
                  RPT_ERROR,
                  "PLY Importer: failed importing %s: %s",
                  ob_name.c_str(),
                  data->error.c_str());
      return nullptr;
    }
    if (!data->warning.empty()) {
      CLOG_WARN(&LOG, "PLY Importer: %s: %s", ob_name.c_str(), data->warning.c_str());
      BKE_reportf(import_params.reports,
                  RPT_WARNING,
                  "PLY Importer: %s: %s",
                  ob_name.c_str(),
                  data->warning.c_str());
    }
    if (data->vertices.is_empty()) {
      CLOG_ERROR(&LOG, "PLY Importer: file %s contains no vertices", ob_name.c_str());
      BKE_report(import_params.reports, RPT_ERROR, "PLY Importer: failed importing, no vertices");
      return nullptr;
    }

    return data;
  }
  catch (const std::exception &ex) {
    report_exception(import_params, ob_name, ex);
    return nullptr;
  }
}

static bool is_data_gaussian_splat(const PlyData &data)
{
  /* If PLY is not just vertices, it is not a gaussian splat.
   *
   * Ignore possible vertex normals, as some gaussian splats in the PLY format include vertex
   * normals. For example, spz_to_ply writes vertex normals explaining that some applications
   * require them to present (they are written as (0, 0, 0)).
   */
  if (!data.edges.is_empty() || !data.face_vertices.is_empty() || !data.face_sizes.is_empty() ||
      !data.uv_coordinates.is_empty())
  {
    return false;
  }

  Set<std::string> attr_names;
  for (const PlyCustomAttribute &attr : data.vertex_custom_attr) {
    attr_names.add(attr.name);
  }

  constexpr auto required_attr_names = std::to_array<const char *>({"f_dc_0",
                                                                    "f_dc_1",
                                                                    "f_dc_2",
                                                                    "opacity",
                                                                    "scale_0",
                                                                    "scale_1",
                                                                    "scale_2",
                                                                    "rot_0",
                                                                    "rot_1",
                                                                    "rot_2",
                                                                    "rot_3"});
  for (const char *required_attr_name : required_attr_names) {
    if (!attr_names.contains(required_attr_name)) {
      return false;
    }
  }

  /* TODO(sergey): Check the f_rest_<i> attributes are consistent? */

  return true;
}

/* File base name used for object and object-data. */
static std::string get_datablock_name(const StringRefNull filepath)
{
  char datablock_name[FILE_MAX];
  STRNCPY(datablock_name, BLI_path_basename(filepath.c_str()));
  BLI_path_extension_strip(datablock_name);
  return std::string(datablock_name);
}

Mesh *import_mesh(const PLYImportParams &import_params)
{
  const std::string datablock_name = get_datablock_name(import_params.filepath);
  try {
    std::unique_ptr<PlyData> data = read_ply_to_data(import_params, datablock_name);
    if (!data) {
      return nullptr;
    }
    return convert_ply_to_mesh(*data, import_params);
  }
  catch (const std::exception &ex) {
    report_exception(import_params, datablock_name, ex);
    return nullptr;
  }
}

PointCloud *import_point_cloud(const PLYImportParams &import_params)
{
  const std::string datablock_name = get_datablock_name(import_params.filepath);
  try {
    std::unique_ptr<PlyData> data = read_ply_to_data(import_params, datablock_name);
    if (!data) {
      return nullptr;
    }
    if (!is_data_gaussian_splat(*data)) {
      return nullptr;
    }
    return convert_gsplat_ply_to_point_cloud(*data, import_params);
  }
  catch (const std::exception &ex) {
    report_exception(import_params, datablock_name, ex);
    return nullptr;
  }
}

bke::GeometrySet import_geometry_set(const PLYImportParams &import_params)
{
  const std::string datablock_name = get_datablock_name(import_params.filepath);
  try {
    std::unique_ptr<PlyData> data = read_ply_to_data(import_params, datablock_name);
    if (!data) {
      return bke::GeometrySet();
    }

    /* Free the geometry if an exception is thrown before the geometry set owns it. */
    Mesh *mesh = nullptr;
    PointCloud *point_cloud = nullptr;
    BLI_SCOPED_DEFER([&]() {
      if (mesh) {
        BKE_id_free(nullptr, mesh);
      }
      if (point_cloud) {
        BKE_id_free(nullptr, point_cloud);
      }
    });

    if (is_data_gaussian_splat(*data)) {
      point_cloud = convert_gsplat_ply_to_point_cloud(*data, import_params);
      bke::GeometrySet geometry = bke::GeometrySet::from_pointcloud(point_cloud);
      point_cloud = nullptr;
      return geometry;
    }
    mesh = convert_ply_to_mesh(*data, import_params);
    bke::GeometrySet geometry = bke::GeometrySet::from_mesh(mesh);
    mesh = nullptr;
    return geometry;
  }
  catch (const std::exception &ex) {
    report_exception(import_params, datablock_name, ex);
    return bke::GeometrySet();
  }
}

void importer_main(bContext *C, const PLYImportParams &import_params)
{
  Main *bmain = CTX_data_main(C);
  Scene *scene = CTX_data_scene(C);
  ViewLayer *view_layer = CTX_data_view_layer(C);
  importer_main(bmain, scene, view_layer, import_params);
}

static void importer_main_impl(Main *bmain,
                               Scene *scene,
                               ViewLayer *view_layer,
                               const PLYImportParams &import_params,
                               const std::string &datablock_name)
{
  std::unique_ptr<PlyData> data = read_ply_to_data(import_params, datablock_name);
  if (!data) {
    return;
  }

  ObjectType ob_type = OB_EMPTY;
  ID *ob_data = nullptr;
  Mesh *mesh = nullptr;
  Mesh *mesh_in_main = nullptr;
  PointCloud *point_cloud = nullptr;
  /* Free the geometry if an exception like std::bad_alloc is thrown before moving it to Main. */
  BLI_SCOPED_DEFER([&]() {
    if (mesh) {
      BKE_id_free(nullptr, mesh);
    }
    if (point_cloud) {
      BKE_id_free(nullptr, point_cloud);
    }
  });

  if (is_data_gaussian_splat(*data)) {
    point_cloud = convert_gsplat_ply_to_point_cloud(*data, import_params);
    if (!point_cloud) {
      return;
    }
    PointCloud *point_cloud_in_main = BKE_pointcloud_add(bmain, datablock_name.c_str());
    ob_type = OB_POINTCLOUD;
    ob_data = id_cast<ID *>(point_cloud_in_main);
    BKE_pointcloud_nomain_to_pointcloud(std::exchange(point_cloud, nullptr), point_cloud_in_main);
  }
  else {
    mesh = convert_ply_to_mesh(*data, import_params);
    if (!mesh) {
      return;
    }
    ob_type = OB_MESH;
    mesh_in_main = BKE_mesh_add(bmain, datablock_name.c_str());
    ob_data = id_cast<ID *>(mesh_in_main);
    /* Delay conversion of mesh to mesh_in_main until the object is known. */
  }

  BLI_assert(ob_data);
  BLI_assert(ob_type != OB_EMPTY);

  /* Create mesh and do all prep work. */
  BKE_view_layer_base_deselect_all(*bmain, scene, view_layer);
  LayerCollection *lc = BKE_layer_collection_get_active_editable(view_layer);
  if (!ID_IS_EDITABLE(lc->collection)) {
    BKE_report(import_params.reports,
               RPT_WARNING,
               "Could not find an editable collection in current scene, imported data will not be "
               "instantiated");
  }
  Object *obj = BKE_object_add_only_object(bmain, ob_type, datablock_name.c_str());
  obj->data = ob_data;
  BKE_collection_object_add(bmain, lc->collection, obj);
  BKE_view_layer_synced_ensure(*bmain, scene, view_layer);
  if (Base *base = BKE_view_layer_base_find(view_layer, obj)) {
    /* `base` will be nullptr if the Object could not be instantiated in the current viewlayer. */
    BKE_view_layer_base_select_and_set_active(view_layer, base);
  }

  if (ob_type == OB_MESH) {
    BLI_assert(mesh);
    BLI_assert(mesh_in_main);
    BKE_mesh_nomain_to_mesh(std::exchange(mesh, nullptr), mesh_in_main, obj);
  }

  /* Object matrix and finishing up. */
  float global_scale = import_params.global_scale;
  if ((scene->unit.system != USER_UNIT_NONE) && import_params.use_scene_unit) {
    global_scale /= scene->unit.scale_length;
  }
  float scale_vec[3] = {global_scale, global_scale, global_scale};
  float obmat3x3[3][3];
  unit_m3(obmat3x3);
  float obmat4x4[4][4];
  unit_m4(obmat4x4);
  /* +Y-forward and +Z-up are the Blender's default axis settings. */
  mat3_from_axis_conversion(
      IO_AXIS_Y, IO_AXIS_Z, import_params.forward_axis, import_params.up_axis, obmat3x3);
  copy_m4_m3(obmat4x4, obmat3x3);
  rescale_m4(obmat4x4, scale_vec);
  /* Note that this applies rot/scale on the object level, it does not affect the geometry.
   * Meaning, it works correctly for both meshes and gaussian splats without anything else needed
   * to transform the spherical harmonics. */
  BKE_object_apply_mat4(obj, obmat4x4, true, false);

  DEG_id_tag_update(&lc->collection->id, ID_RECALC_SYNC_TO_EVAL);
  int flags = ID_RECALC_TRANSFORM | ID_RECALC_GEOMETRY | ID_RECALC_ANIMATION |
              ID_RECALC_BASE_FLAGS;
  DEG_id_tag_update_ex(bmain, &obj->id, flags);
  DEG_id_tag_update(&scene->id, ID_RECALC_BASE_FLAGS);
  DEG_relations_tag_update(bmain);
}

void importer_main(Main *bmain,
                   Scene *scene,
                   ViewLayer *view_layer,
                   const PLYImportParams &import_params)
{
  const std::string datablock_name = get_datablock_name(import_params.filepath);
  try {
    importer_main_impl(bmain, scene, view_layer, import_params, datablock_name);
  }
  catch (const std::exception &ex) {
    report_exception(import_params, datablock_name, ex);
  }
}

}  // namespace io::ply
}  // namespace blender
