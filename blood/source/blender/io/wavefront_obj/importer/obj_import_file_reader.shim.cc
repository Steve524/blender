/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `obj_import_file_reader.blood`. Has the files, the geometry and the materials. */

#include <algorithm>
#include <cstddef>

#include "BKE_report.hh"

#include "BLI_array.hh"
#include "BLI_fileops.hh"
#include "BLI_map.hh"
#include "BLI_math_color_c.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_mmap.hh"
#include "BLI_path_utils.hh"
#include "BLI_string.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#include "obj_export_mtl.hh"
#include "obj_import_file_reader.hh"

#include "CLG_log.h"

#include "blender_blood.h"

namespace blender {

static CLG_LogRef LOG = {"io.obj"};

namespace io::obj {

using std::string;

using BloodCorner = blender_io_obj_reader_Corner;
using BloodFace = blender_io_obj_reader_Face;
using BloodColor = blender_io_obj_reader_Color;
using BloodWarning = blender_io_obj_reader_Warning;
using BloodState = blender_io_obj_reader_State;
using BloodProperty = blender_io_obj_reader_Property;

static_assert(sizeof(FaceCorner) == sizeof(BloodCorner));
static_assert(offsetof(FaceCorner, uv_vert_index) == offsetof(BloodCorner, uv));
static_assert(sizeof(FaceElem) == sizeof(BloodFace));
static_assert(offsetof(FaceElem, material_index) == offsetof(BloodFace, material));
static_assert(offsetof(FaceElem, shaded_smooth) == offsetof(BloodFace, smooth));
static_assert(offsetof(FaceElem, start_index_) == offsetof(BloodFace, start));

/* The values in `obj_import_file_reader.blood`. */
enum {
  EVENT_DONE = 0,
  EVENT_FULL,
  EVENT_VERTEX_COLORS,
  EVENT_FACE_MATERIAL,
  EVENT_OBJECT,
  EVENT_GROUP,
  EVENT_USEMTL,
  EVENT_MTLLIB,
  EVENT_MRGB,
  EVENT_CURVE_TYPE,
  EVENT_CURVE_TYPE_UNSUPPORTED,
  EVENT_CURVE_DEGREE,
  EVENT_CURVE_INDICES,
  EVENT_CURVE_PARAMETERS,
  EVENT_UNKNOWN,
};

static const uint8_t *text_data(const StringRef str)
{
  return reinterpret_cast<const uint8_t *>(str.data());
}

#define ARG_TEXT(str) text_data(str), size_t((str).size())

/**
 * Based on the properties of the given Geometry instance, create a new Geometry instance
 * or return the previous one.
 */
static Geometry *create_geometry(Geometry *const prev_geometry,
                                 const eGeometryType new_type,
                                 StringRef name,
                                 Vector<std::unique_ptr<Geometry>> &r_all_geometries)
{
  auto new_geometry = [&]() {
    r_all_geometries.append(std::make_unique<Geometry>());
    Geometry *g = r_all_geometries.last().get();
    g->geom_type_ = new_type;
    g->geometry_name_ = name.is_empty() ? "New object" : name;
    return g;
  };

  if (prev_geometry && prev_geometry->geom_type_ == GEOM_MESH) {
    /* After the creation of a Geometry instance, at least one element has been found in the OBJ
     * file that indicates that it is a mesh (faces or edges). */
    if (!prev_geometry->face_elements_.is_empty() || !prev_geometry->edges_.is_empty()) {
      return new_geometry();
    }
    if (new_type == GEOM_MESH) {
      /* A Geometry created initially with a default name now found its name. */
      prev_geometry->geometry_name_ = name;
      return prev_geometry;
    }
    if (new_type == GEOM_CURVE) {
      /* The object originally created is not a mesh now that curve data
       * follows the vertex coordinates list. */
      prev_geometry->geom_type_ = GEOM_CURVE;
      return prev_geometry;
    }
  }

  return new_geometry();
}

/** Arrays that Blood writes the elements to, until they are added to the geometry. */
struct ElementBuffer {
  Array<float3> vertices = Array<float3>(4096);
  Array<float2> uvs = Array<float2>(4096);
  Array<float3> normals = Array<float3>(4096);
  Array<BloodColor> colors = Array<BloodColor>(4096);
  Array<BloodColor> weights = Array<BloodColor>(4096);
  Array<FaceElem> faces = Array<FaceElem>(4096);
  Array<BloodWarning> warnings = Array<BloodWarning>(64);
  /* These grow for a line that needs more. */
  Array<FaceCorner> corners = Array<FaceCorner>(16384);
  Array<int2> edges = Array<int2>(4096);
  Array<int> used_vertices = Array<int>(16384);

  void grow()
  {
    corners.reinitialize(corners.size() * 2);
    edges.reinitialize(edges.size() * 2);
    used_vertices.reinitialize(used_vertices.size() * 2);
    warnings.reinitialize(warnings.size() * 2);
  }

  int read(const StringRef data, BloodState &state)
  {
#define ARG_ARRAY(type, array, components) \
  reinterpret_cast<type *>((array).data()), size_t((array).size()) * components
    return bld_obj_reader_read(ARG_TEXT(data),
                               &state,
                               ARG_ARRAY(float, vertices, 3),
                               ARG_ARRAY(float, uvs, 2),
                               ARG_ARRAY(float, normals, 3),
                               ARG_ARRAY(BloodColor, colors, 1),
                               ARG_ARRAY(BloodColor, weights, 1),
                               ARG_ARRAY(BloodCorner, corners, 1),
                               ARG_ARRAY(BloodFace, faces, 1),
                               ARG_ARRAY(int, edges, 2),
                               ARG_ARRAY(int, used_vertices, 1),
                               ARG_ARRAY(BloodWarning, warnings, 1));
#undef ARG_ARRAY
  }
};

static void log_warning(const BloodWarning &warning)
{
  switch (warning.kind) {
    case 0:
      CLOG_WARN(&LOG,
                "Invalid vertex index %i (valid range [0, %zu))",
                warning.index,
                size_t(warning.size));
      break;
    case 1:
      CLOG_WARN(&LOG, "Skipping invalid OBJ polyline.");
      break;
    case 2:
      CLOG_WARN(&LOG,
                "Invalid vertex index %i (valid range [0, %zu)), ignoring face",
                warning.index,
                size_t(warning.size));
      break;
    case 3:
      CLOG_WARN(&LOG,
                "Invalid UV index %i (valid range [0, %zu)), ignoring face",
                warning.index,
                size_t(warning.size));
      break;
    case 4:
      CLOG_WARN(&LOG,
                "Invalid normal index %i (valid range [0, %zu)), ignoring face",
                warning.index,
                size_t(warning.size));
      break;
  }
}

/** Move the elements to the geometry, so that the buffer is empty. */
static void add_elements(ElementBuffer &buffer,
                         BloodState &state,
                         Geometry *geom,
                         GlobalVertices &r_global_vertices)
{
  r_global_vertices.vertices.extend(buffer.vertices.as_span().take_front(state.vertices_num));
  r_global_vertices.uv_vertices.extend(buffer.uvs.as_span().take_front(state.uvs_num));
  /* Normals can be printed with only several digits in the file,
   * making them ever-so-slightly non unit length. Make sure they are
   * normalized. */
  for (float3 &normal : buffer.normals.as_mutable_span().take_front(state.normals_num)) {
    normalize_v3(normal);
  }
  r_global_vertices.vert_normals.extend(buffer.normals.as_span().take_front(state.normals_num));
  for (const BloodColor &color : buffer.colors.as_span().take_front(state.colors_num)) {
    const float3 srgb(color.r, color.g, color.b);
    float3 linear;
    srgb_to_linearrgb_v3_v3(linear, srgb);
    r_global_vertices.set_vertex_color(color.vertex, linear);
  }
  for (const BloodColor &weight : buffer.weights.as_span().take_front(state.weights_num)) {
    r_global_vertices.set_vertex_weight(weight.vertex, weight.r);
  }

  geom->face_corners_.extend(buffer.corners.as_span().take_front(state.corners_num));
  geom->face_elements_.extend(buffer.faces.as_span().take_front(state.faces_num));
  geom->total_corner_ += int64_t(state.corners_num);
  geom->has_invalid_faces_ |= state.has_invalid_faces;
  geom->has_vertex_groups_ |= state.has_vertex_groups;
  geom->edges_.extend(buffer.edges.as_span().take_front(state.edges_num));
  for (const int index : buffer.used_vertices.as_span().take_front(state.used_vertices_num)) {
    geom->track_vertex_index(index);
  }
  for (const BloodWarning &warning : buffer.warnings.as_span().take_front(state.warnings_num)) {
    log_warning(warning);
  }

  state.vertices_num = state.uvs_num = state.normals_num = 0;
  state.colors_num = state.weights_num = 0;
  state.corners_num = state.faces_num = state.edges_num = 0;
  state.used_vertices_num = state.warnings_num = 0;
  state.has_invalid_faces = state.has_vertex_groups = false;
}

static void geom_add_mrgb_colors(const StringRef text, GlobalVertices &r_global_vertices)
{
  /* MRGB color extension, in the form of
   * "#MRGB MMRRGGBBMMRRGGBB ..."
   * http://paulbourke.net/dataformats/obj/colour.html */
  Array<uint32_t> values(text.size() / 8 + 1);
  const size_t values_num = bld_obj_reader_mrgb(
      ARG_TEXT(text), values.data(), size_t(values.size()));
  for (const uint32_t value : values.as_span().take_front(int64_t(values_num))) {
    uchar srgb[4];
    srgb[0] = (value >> 16) & 0xFF;
    srgb[1] = (value >> 8) & 0xFF;
    srgb[2] = value & 0xFF;
    srgb[3] = 0xFF;
    float linear[4];
    srgb_to_linearrgb_uchar4(linear, srgb);
    r_global_vertices.mrgb_block.append(float3(linear[0], linear[1], linear[2]));
  }
}

static void geom_add_curve_vertex_indices(Geometry *geom,
                                          const StringRef text,
                                          const GlobalVertices &global_vertices)
{
  Array<int> indices(text.size() + 1);
  const size_t indices_num = bld_obj_reader_curve_indices(ARG_TEXT(text),
                                                          size_t(global_vertices.vertices.size()),
                                                          geom->nurbs_element_.range,
                                                          2,
                                                          indices.data(),
                                                          size_t(indices.size()));
  geom->nurbs_element_.curv_indices.extend(indices.as_span().take_front(int64_t(indices_num)));
}

static void geom_add_curve_parameters(Geometry *geom, const StringRef text)
{
  Array<float> values(text.size() + 1);
  uint64_t values_num = 0;
  const int status = bld_obj_reader_curve_parameters(
      ARG_TEXT(text), values.data(), size_t(values.size()), &values_num);
  geom->nurbs_element_.parm.extend(values.as_span().take_front(int64_t(values_num)));
  if (status == 1) {
    CLOG_ERROR(&LOG, "Invalid OBJ curve parm line");
  }
  else if (status == 2) {
    /* Skip the same white-space as Blood. */
    const char *p = std::find_if(text.begin(), text.end(), [](const char c) { return c > ' '; });
    CLOG_WARN(&LOG, "OBJ curve surfaces are not supported, found '%c'", *p);
  }
  else if (status == 3) {
    CLOG_ERROR(&LOG, "OBJ curve parm line has invalid number");
  }
}

static void geom_update_group(const StringRef rest_line, string &r_group_name)
{
  if (rest_line.find("off") != string::npos || rest_line.find("null") != string::npos ||
      rest_line.find("default") != string::npos)
  {
    /* Set group for future elements like faces or curves to empty. */
    r_group_name = "";
    return;
  }
  r_group_name = rest_line;
}

OBJParser::OBJParser(const OBJImportParams &import_params)
    : import_params_(import_params), file_data_(FileContents::from_path(import_params.filepath))
{
  if (!file_data_) {
    CLOG_ERROR(&LOG, "Cannot read from OBJ file:'%s'.", import_params_.filepath);
    BKE_reportf(import_params_.reports,
                RPT_ERROR,
                "OBJ Import: Cannot open file '%s'",
                import_params_.filepath);
    return;
  }
}

/* Special case: if there were no faces/edges in any geometries,
 * treat all the vertices as a point cloud. */
static void use_all_vertices_if_no_faces(Geometry *geom,
                                         const Span<std::unique_ptr<Geometry>> all_geometries,
                                         const GlobalVertices &global_vertices)
{
  if (!global_vertices.vertices.is_empty() && geom && geom->geom_type_ == GEOM_MESH) {
    if (std::all_of(all_geometries.begin(),
                    all_geometries.end(),
                    [](const std::unique_ptr<Geometry> &g) { return g->get_vertex_count() == 0; }))
    {
      geom->track_all_vertices(global_vertices.vertices.size());
    }
  }
}

/** Get the text of a line with backslashes, which continues on the next line. */
StringRef OBJParser::read_next_obj_line(StringRef &buffer)
{
  line_buffer_.resize(256);
  while (true) {
    const size_t size = bld_obj_reader_join_line(ARG_TEXT(buffer),
                                                 0,
                                                 reinterpret_cast<uint8_t *>(line_buffer_.data()),
                                                 line_buffer_.size());
    const bool fits = size <= line_buffer_.size();
    line_buffer_.resize(size);
    if (fits) {
      return line_buffer_;
    }
  }
}

void OBJParser::parse_string_buffer(StringRef &buffer_str,
                                    Vector<std::unique_ptr<Geometry>> &r_all_geometries,
                                    GlobalVertices &r_global_vertices,
                                    Geometry *&curr_geom)
{
  /* State variables: once set, they remain the same for the remaining
   * elements in the object. The others are in the state for Blood. */
  string state_group_name;
  string state_material_name;

  BloodState state{};
  state.group = -1;
  state.material = -1;
  state.all_vertices = uint64_t(r_global_vertices.vertices.size());
  state.all_uvs = uint64_t(r_global_vertices.uv_vertices.size());
  state.all_normals = uint64_t(r_global_vertices.vert_normals.size());

  const auto new_object = [&](const StringRef name) {
    state.smooth = false;
    state_group_name = "";
    /* Reset object-local material index that's used in face information.
     * NOTE: do not reset the material name; that has to carry over
     * into the next object if needed. */
    state.material = -1;
    curr_geom = create_geometry(curr_geom, GEOM_MESH, name, r_all_geometries);
  };

  ElementBuffer buffer;
  while (true) {
    state.first_corner = curr_geom->face_corners_.size();
    state.has_color_block = !r_global_vertices.mrgb_block.is_empty();
    /* If we don't have a material index assigned yet, the next face has to get one.
     * It means "usemtl" state came from the previous object. */
    state.needs_material = state.material == -1 && !state_material_name.empty() &&
                           curr_geom->material_indices_.is_empty();

    const uint64_t old_at = state.at;
    const int event = buffer.read(buffer_str, state);
    add_elements(buffer, state, curr_geom, r_global_vertices);

    /* The text of the line, for the events that have one. */
    StringRef text;
    if (event >= EVENT_OBJECT) {
      StringRef line = buffer_str.drop_prefix(int64_t(state.line_start));
      if (state.is_joined) {
        line = read_next_obj_line(line);
      }
      text = line.substr(int64_t(state.text_start), int64_t(state.text_end - state.text_start));
    }

    switch (event) {
      case EVENT_DONE:
        buffer_str = StringRef(buffer_str.end(), buffer_str.end());
        return;
      case EVENT_FULL:
        if (state.at == old_at) {
          /* Not even one line did fit. */
          buffer.grow();
        }
        break;
      case EVENT_VERTEX_COLORS:
        r_global_vertices.flush_mrgb_block();
        break;
      case EVENT_FACE_MATERIAL:
        curr_geom->material_indices_.add_new(state_material_name, 0);
        curr_geom->material_order_.append(state_material_name);
        state.material = 0;
        break;
      case EVENT_OBJECT:
        if (import_params_.use_split_objects) {
          new_object(text);
        }
        break;
      case EVENT_GROUP:
        if (import_params_.use_split_groups) {
          new_object(text);
        }
        else {
          geom_update_group(text, state_group_name);
          int new_index = curr_geom->group_indices_.size();
          state.group = curr_geom->group_indices_.lookup_or_add(state_group_name, new_index);
          if (new_index == state.group) {
            curr_geom->group_order_.append(state_group_name);
          }
        }
        break;
      case EVENT_USEMTL: {
        state_material_name = text;
        int new_mat_index = curr_geom->material_indices_.size();
        state.material = curr_geom->material_indices_.lookup_or_add(state_material_name,
                                                                    new_mat_index);
        if (new_mat_index == state.material) {
          curr_geom->material_order_.append(state_material_name);
        }
        break;
      }
      case EVENT_MTLLIB:
        add_mtl_library(text);
        break;
      case EVENT_MRGB:
        geom_add_mrgb_colors(text, r_global_vertices);
        break;
      case EVENT_CURVE_TYPE:
        curr_geom = create_geometry(curr_geom, GEOM_CURVE, state_group_name, r_all_geometries);
        curr_geom->nurbs_element_.group_ = state_group_name;
        break;
      case EVENT_CURVE_TYPE_UNSUPPORTED:
        CLOG_WARN(&LOG, "Curve type not supported: '%s'", string(text).c_str());
        break;
      case EVENT_CURVE_DEGREE:
        curr_geom->nurbs_element_.degree = bld_obj_reader_curve_degree(ARG_TEXT(text));
        break;
      case EVENT_CURVE_INDICES:
        geom_add_curve_vertex_indices(curr_geom, text, r_global_vertices);
        break;
      case EVENT_CURVE_PARAMETERS:
        geom_add_curve_parameters(curr_geom, text);
        break;
      case EVENT_UNKNOWN:
        CLOG_WARN(&LOG, "OBJ element not recognized: '%s'", string(text).c_str());
        break;
    }
  }
}

void OBJParser::parse(Vector<std::unique_ptr<Geometry>> &r_all_geometries,
                      GlobalVertices &r_global_vertices)
{
  if (!file_data_) {
    return;
  }

  /* Use the filename as the default name given to the initial object. */
  char ob_name[FILE_MAXFILE];
  STRNCPY(ob_name, BLI_path_basename(import_params_.filepath));
  BLI_path_extension_strip(ob_name);

  Geometry *curr_geom = create_geometry(nullptr, GEOM_MESH, ob_name, r_all_geometries);

  StringRef buffer_str{file_data_->data()};
  OBJParser::parse_string_buffer(buffer_str, r_all_geometries, r_global_vertices, curr_geom);

  r_global_vertices.flush_mrgb_block();
  use_all_vertices_if_no_faces(curr_geom, r_all_geometries, r_global_vertices);
  add_default_mtl_library();
}

Span<string> OBJParser::mtl_libraries() const
{
  return mtl_libraries_;
}

void OBJParser::add_mtl_library(StringRef path)
{
  /* Remove any quotes from start and end (#67266, #97794). */
  if (path.size() > 2 && path.startswith("\"") && path.endswith("\"")) {
    path = path.drop_prefix(1).drop_suffix(1);
  }

  if (!mtl_libraries_.contains(path)) {
    mtl_libraries_.append(path);
  }
}

void OBJParser::add_default_mtl_library()
{
  /* Add any existing `.mtl` file that's with the same base name as the `.obj` file
   * into candidate `.mtl` files to search through. This is not technically following the
   * spec, but the old python importer was doing it, and there are user files out there
   * that contain "mtllib bar.mtl" for a foo.obj, and depend on finding materials
   * from foo.mtl (see #97757). */
  char mtl_file_path[FILE_MAX];
  STRNCPY(mtl_file_path, import_params_.filepath);
  BLI_path_extension_replace(mtl_file_path, ".mtl");
  if (BLI_exists(mtl_file_path)) {
    char mtl_file_base[FILE_MAX];
    BLI_path_split_file_part(mtl_file_path, mtl_file_base);
    add_mtl_library(mtl_file_base);
  }
}

MTLParser::MTLParser(StringRefNull mtl_library, StringRefNull obj_filepath)
{
  char obj_file_dir[FILE_MAXDIR];
  BLI_path_split_dir_part(obj_filepath.data(), obj_file_dir);
  BLI_path_join(MutableCStr(mtl_file_path_, FILE_MAX), obj_file_dir, mtl_library.data());

  /* Normalize the path to handle different paths pointing to the same file */
  BLI_path_normalize(mtl_file_path_);

  BLI_path_split_dir_part(mtl_file_path_, MutableCStr(mtl_dir_path_, FILE_MAXDIR));
}

static void set_texture_map(const BloodProperty &property,
                            const StringRef buffer,
                            MTLMaterial *material,
                            const char *mtl_dir_path)
{
  MTLTexMap &tex_map = material->tex_map_of_type(MTLTexMapType(property.texture));
  tex_map.mtl_dir_path = mtl_dir_path;
  if (property.has_translation) {
    tex_map.translation = float3(property.translation);
  }
  if (property.has_scale) {
    tex_map.scale = float3(property.scale);
  }
  if (property.has_normal_strength) {
    material->normal_strength = property.normal_strength;
  }
  if (property.is_sphere) {
    tex_map.projection_type = SHD_PROJ_SPHERE;
  }
  for (uint64_t i = 0; i < property.bad_projections_num; i++) {
    const StringRef rest = buffer.drop_prefix(int64_t(property.bad_projections[i]));
    const int64_t newline = rest.find('\n');
    CLOG_WARN(&LOG,
              "Only the 'sphere' MTL projection type is supported, found: '%s'",
              string(newline == StringRef::not_found ? rest : rest.substr(0, newline)).c_str());
  }
  tex_map.image_path = buffer.substr(int64_t(property.text_start),
                                     int64_t(property.text_end - property.text_start));
}

/** Set a number or color. The index is the one of the names in `obj_import_file_reader.blood`. */
static void set_material_value(MTLMaterial *material, const int index, const float values[3])
{
  const float3 color(values);
  switch (index) {
    case 0:
      material->spec_exponent = values[0];
      break;
    case 1:
      material->ambient_color = color;
      break;
    case 2:
      material->color = color;
      break;
    case 3:
      material->spec_color = color;
      break;
    case 4:
      material->emission_color = color;
      break;
    case 5:
      material->ior = values[0];
      break;
    case 6:
      material->alpha = values[0];
      break;
    case 7:
      /* Some files incorrectly use a float (#60135). */
      material->illum_mode = int(values[0]);
      break;
    case 8:
      material->roughness = values[0];
      break;
    case 9:
      material->metallic = values[0];
      break;
    case 10:
      material->sheen = values[0];
      break;
    case 11:
      material->cc_thickness = values[0];
      break;
    case 12:
      material->cc_roughness = values[0];
      break;
    case 13:
      material->aniso = values[0];
      break;
    case 14:
      material->aniso_rot = values[0];
      break;
    case 15:
      material->transmit_color = color;
      break;
  }
}

void MTLParser::parse_and_store(Map<string, std::unique_ptr<MTLMaterial>> &r_materials)
{
  const std::optional<Vector<char>> buffer = BLI_file_read_text_as_mem(mtl_file_path_);
  if (!buffer) {
    CLOG_ERROR(&LOG, "OBJ import: cannot read from MTL file: '%s'", mtl_file_path_);
    return;
  }

  MTLMaterial *material = nullptr;
  const StringRef text(buffer->data(), buffer->size());
  uint64_t at = 0;
  BloodProperty property{};
  while (true) {
    bld_obj_reader_mtl_read(ARG_TEXT(text), &at, &property);
    if (property.kind == 4) {
      return;
    }
    const StringRef value = text.substr(int64_t(property.text_start),
                                        int64_t(property.text_end - property.text_start));
    if (property.kind == 1) {
      /* Always try to get or create the material, even if it already exists */
      material =
          r_materials.lookup_or_add(string(value), std::make_unique<MTLMaterial>()).get();
    }
    else if (material == nullptr) {
      continue;
    }
    else if (property.kind == 2) {
      set_texture_map(property, text, material, mtl_dir_path_);
    }
    else if (property.kind == 3) {
      CLOG_WARN(&LOG, "MTL texture map type not supported: '%s'", string(value).c_str());
    }
    else {
      set_material_value(material, property.kind - 10, property.values);
    }
  }
}

}  // namespace io::obj
}  // namespace blender
