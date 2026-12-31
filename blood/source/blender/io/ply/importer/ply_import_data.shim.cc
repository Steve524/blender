/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `ply_import_data.blood`. Has the file and the resulting arrays, and picks the
 * attributes to import. */

#include <algorithm>
#include <cstddef>
#include <exception>

#include "ply_data.hh"
#include "ply_import_buffer.hh"
#include "ply_import_data.hh"

#include "BKE_anonymous_attribute_id.hh"
#include "BKE_attribute.hh"

#include "BLI_color_types.hh"
#include "BLI_set.hh"
#include "BLI_string_ref.hh"

#include "CLG_log.h"

#include "blender_blood.h"

namespace blender {

static CLG_LogRef LOG = {"io.ply"};

namespace io::ply {

using BloodSource = blender_io_ply_reader_Source;
using BloodProperty = blender_io_ply_reader_Property;
using BloodAttribute = blender_io_ply_reader_Attribute;
using BloodLayout = blender_io_ply_reader_VertexLayout;

/* The values in `ply_import_data.blood`. */
static_assert(NONE == 0 && CHAR == 1 && UCHAR == 2 && SHORT == 3 && USHORT == 4 && INT == 5 &&
              UINT == 6 && FLOAT == 7 && DOUBLE == 8 && PLY_TYPE_COUNT == 9);
static_assert(ASCII == 0 && BINARY_LE == 1 && BINARY_BE == 2);
static_assert(sizeof(ColorGeometry4b) == 4);
static_assert(sizeof(std::pair<int, int>) == 2 * sizeof(int));

/* In the order of the errors in `ply_import_data.blood`. The second one is an exception. */
static const char *error_messages[] = {
    nullptr,
    nullptr,
    "Could not read row of ASCII property",
    "Could not read row of binary property",
    "Vertex/Edge element contains list properties, this is not supported",
    "Could not read face property",
    "Could not read face size",
    "Invalid face size, must be between 1 and 255",
    "Could not read face vertex indices",
    "Could not read tristrips size",
    "Invalid tristrips size",
    "Could not read tristrips",
    "Could not read element",
};

void add_custom_attribute(bke::MutableAttributeAccessor &attributes,
                          const PlyCustomAttribute &attr)
{
  /* If a byte color attribute happens to have one of built-in attribute names,
   * we should not add it as byte color; add the attribute as floats. */
  if (attr.type().is<ColorGeometry4b>() && attributes.is_builtin(attr.name)) {
    const Span<ColorGeometry4b> colors = attr.data().typed<ColorGeometry4b>();
    const char *suffixes[] = {"_r", "_g", "_b", "_a"};
    for (const int channel : IndexRange(4)) {
      attributes.add<float>(
          attr.name + suffixes[channel],
          bke::AttrDomain::Point,
          bke::AttributeInitVArray(VArray<float>::from_func(colors.size(), [=](const int64_t i) {
            return float(reinterpret_cast<const uint8_t *>(&colors[i])[channel]);
          })));
    }
    return;
  }
  attributes.add(attr.name,
                 bke::AttrDomain::Point,
                 bke::cpp_type_to_attribute_type(attr.type()),
                 bke::AttributeInitVArray(GVArray::from_span(attr.data())));
}

void PlyElement::calc_stride()
{
  stride = 0;
  for (PlyProperty &p : properties) {
    if (p.count_type != PlyDataTypes::NONE) {
      stride = 0;
      return;
    }
    stride += data_type_size[p.type];
  }
}

static int get_index(const PlyElement &element, StringRef property)
{
  for (int i = 0, n = int(element.properties.size()); i != n; i++) {
    const PlyProperty &prop = element.properties[i];
    if (prop.name == property) {
      return i;
    }
  }
  return -1;
}

/** The file and the result, for the functions that Blood calls. */
struct ReadContext {
  PlyReadBuffer &file;
  PlyData &data;
  Span<char> line;
  /** An exception can't pass through Blood, so keep it until Blood has returned. */
  std::exception_ptr exception;

  static ReadContext &from(const uint64_t ctx)
  {
    return *reinterpret_cast<ReadContext *>(ctx);
  }

  static int64_t next_line(const uint64_t ctx)
  {
    ReadContext &self = from(ctx);
    try {
      const std::optional<Span<char>> line = self.file.try_read_line();
      self.line = line.value_or(Span<char>());
      return line ? line->size() : -1;
    }
    catch (...) {
      self.exception = std::current_exception();
      return -2;
    }
  }

  static void copy_line(const uint64_t ctx, uint8_t *dst, const size_t size)
  {
    memcpy(dst, from(ctx).line.data(), size);
  }

  static bool read_bytes(const uint64_t ctx, uint8_t *dst, const size_t size)
  {
    return from(ctx).file.read_bytes(dst, size);
  }

  static void add_faces(const uint64_t ctx,
                        const uint32_t *vertices,
                        const size_t vertices_num,
                        const uint32_t *sizes,
                        const size_t sizes_num)
  {
    PlyData &data = from(ctx).data;
    data.face_vertices.extend(Span<uint32_t>(vertices, int64_t(vertices_num)));
    data.face_sizes.extend(Span<uint32_t>(sizes, int64_t(sizes_num)));
  }

  static void ignore_face(const uint64_t /*ctx*/, const int face, const uint32_t size)
  {
    if (size == 0) {
      CLOG_WARN(&LOG, "PLY Importer: ignoring face %i (missing vertex indices)", face);
    }
    else {
      CLOG_WARN(&LOG, "PLY Importer: ignoring face %i (%u vertices)", face, size);
    }
  }

  BloodSource source(const PlyHeader &header)
  {
    BloodSource source{};
    source.ctx = reinterpret_cast<uint64_t>(this);
    source.next_line = reinterpret_cast<uint64_t>(&next_line);
    source.copy_line = reinterpret_cast<uint64_t>(&copy_line);
    source.read_bytes = reinterpret_cast<uint64_t>(&read_bytes);
    source.add_faces = reinterpret_cast<uint64_t>(&add_faces);
    source.ignore_face = reinterpret_cast<uint64_t>(&ignore_face);
    source.format = header.type;
    return source;
  }

  /** Get the message for a result of Blood, or null on success. */
  const char *finish(const int status) const
  {
    if (exception) {
      std::rethrow_exception(exception);
    }
    return error_messages[status];
  }
};

static Vector<BloodProperty> get_properties(const PlyElement &element)
{
  Vector<BloodProperty> properties;
  for (const PlyProperty &prop : element.properties) {
    properties.append({prop.type, prop.count_type});
  }
  return properties;
}

#define ARG_PROPERTIES(properties) (properties).data(), size_t((properties).size())

/** The memory after the end of an empty vector, for `count` elements that are added later. */
template<typename T, typename ComponentT, typename VectorT>
static std::pair<ComponentT *, size_t> reserved_memory(VectorT &vector,
                                                       const int64_t count,
                                                       const bool use)
{
  if (!use) {
    return {nullptr, 0};
  }
  vector.reserve(count);
  return {reinterpret_cast<ComponentT *>(vector.data()),
          size_t(count) * sizeof(T) / sizeof(ComponentT)};
}

static const char *load_vertex_element(PlyReadBuffer &file,
                                       const PlyHeader &header,
                                       const PlyElement &element,
                                       PlyData *data)
{
  /* Figure out vertex component indices. */
  BloodLayout layout = {};
  const auto find = [&](int *r_indices, const Span<const char *> names) {
    bool found_all = true;
    for (const int i : names.index_range()) {
      r_indices[i] = get_index(element, names[i]);
      found_all &= r_indices[i] >= 0;
    }
    return found_all;
  };
  const bool has_vertex = find(layout.position, {"x", "y", "z"});
  const bool has_color = find(layout.color, {"red", "green", "blue"});
  const bool has_normal = find(layout.normal, {"nx", "ny", "nz"});
  const bool has_uv = find(layout.uv, {"s", "t"});
  find(&layout.alpha, {"alpha"});

  if (!has_vertex) {
    return "Vertex positions are not present in the file";
  }

  /* Indices of PLY properties that make up each custom attribute: one for float attributes,
   * or red/green/blue/alpha for byte colors (alpha is -1 when not present). */
  Vector<int4> custom_attr_indices;
  Vector<int> custom_props;
  for (const int prop_idx : element.properties.index_range()) {
    const PlyProperty &prop = element.properties[prop_idx];
    bool is_standard = ELEM(
        prop.name, "x", "y", "z", "nx", "ny", "nz", "red", "green", "blue", "alpha", "s", "t");
    if (is_standard || prop.count_type != PlyDataTypes::NONE) {
      continue;
    }
    /* Skip names that are empty or reserved for internal attributes. */
    if (prop.name.empty() || !bke::allow_procedural_attribute_access(prop.name) ||
        bke::attribute_name_is_anonymous(prop.name))
    {
      continue;
    }
    custom_props.append(prop_idx);
  }

  /* Find a custom property by name and type. */
  auto find_custom_prop = [&](const StringRef name, const PlyDataTypes type) -> int {
    for (const int prop_idx : custom_props) {
      const PlyProperty &prop = element.properties[prop_idx];
      if ((prop.name == name) && ELEM(type, NONE, prop.type)) {
        return prop_idx;
      }
    }
    return -1;
  };

  /* Byte color attributes are exported as `<name>_r`, `<name>_g`, `<name>_b`, `<name>_a` `uchar`
   * properties; turn them back into byte color attributes. Alpha is optional. */
  Set<int> color_props;
  for (const int prop_idx : custom_props) {
    const StringRef name = element.properties[prop_idx].name;
    if (element.properties[prop_idx].type != UCHAR || !name.endswith("_r")) {
      continue;
    }
    const StringRef base = name.drop_known_suffix("_r");
    const int g = find_custom_prop(base + "_g", UCHAR);
    const int b = find_custom_prop(base + "_b", UCHAR);
    const int a = find_custom_prop(base + "_a", UCHAR);
    if (base.is_empty() || g < 0 || b < 0 || find_custom_prop(base, NONE) >= 0) {
      continue;
    }
    custom_attr_indices.append({prop_idx, g, b, a});
    data->vertex_custom_attr.append(
        PlyCustomAttribute(base, element.count, CPPType::get<ColorGeometry4b>()));
    color_props.add_multiple({prop_idx, g, b, a});
  }
  for (const int prop_idx : custom_props) {
    if (!color_props.contains(prop_idx)) {
      custom_attr_indices.append({prop_idx, -1, -1, -1});
      data->vertex_custom_attr.append(
          PlyCustomAttribute(element.properties[prop_idx].name, element.count));
    }
  }

  const int64_t count = element.count;
  const auto [positions, positions_num] = reserved_memory<float3, float>(
      data->vertices, count, true);
  const auto [colors, colors_num] = reserved_memory<float4, float>(
      data->vertex_colors, count, has_color);
  const auto [normals, normals_num] = reserved_memory<float3, float>(
      data->vertex_normals, count, has_normal);
  const auto [uvs, uvs_num] = reserved_memory<float2, float>(
      data->uv_coordinates, count, has_uv);

  Vector<BloodAttribute> attributes;
  for (const int64_t i : custom_attr_indices.index_range()) {
    const int4 indices = custom_attr_indices[i];
    attributes.append({uint64_t(data->vertex_custom_attr[i].data_for_write().data()),
                       indices.x,
                       indices.y,
                       indices.z,
                       indices.w});
  }

  const Vector<BloodProperty> properties = get_properties(element);
  ReadContext context{file, *data};
  const BloodSource source = context.source(header);
  uint64_t read_num = 0;
  const int status = bld_ply_reader_vertices(&source,
                                             ARG_PROPERTIES(properties),
                                             &layout,
                                             uint64_t(count),
                                             positions,
                                             positions_num,
                                             normals,
                                             normals_num,
                                             colors,
                                             colors_num,
                                             uvs,
                                             uvs_num,
                                             ARG_PROPERTIES(attributes),
                                             &read_num);
  /* The values are in the reserved memory already. */
  data->vertices.increase_size_by_unchecked(int64_t(read_num));
  data->vertex_colors.increase_size_by_unchecked(has_color ? int64_t(read_num) : 0);
  data->vertex_normals.increase_size_by_unchecked(has_normal ? int64_t(read_num) : 0);
  data->uv_coordinates.increase_size_by_unchecked(has_uv ? int64_t(read_num) : 0);
  return context.finish(status);
}

static const char *load_face_element(PlyReadBuffer &file,
                                     const PlyHeader &header,
                                     const PlyElement &element,
                                     PlyData *data)
{
  int prop_index = get_index(element, "vertex_indices");
  if (prop_index < 0) {
    prop_index = get_index(element, "vertex_index");
  }
  if (prop_index < 0 && element.properties.size() == 1) {
    prop_index = 0;
  }
  if (prop_index < 0) {
    return "Face element does not contain vertex indices property";
  }
  const PlyProperty &prop = element.properties[prop_index];
  if (prop.count_type == PlyDataTypes::NONE) {
    return "Face element vertex indices property must be a list";
  }

  data->face_vertices.reserve(int64_t(element.count) * 3);
  data->face_sizes.reserve(element.count);

  const Vector<BloodProperty> properties = get_properties(element);
  ReadContext context{file, *data};
  const BloodSource source = context.source(header);
  return context.finish(bld_ply_reader_faces(
      &source, ARG_PROPERTIES(properties), uint64_t(prop_index), element.count));
}

static const char *load_tristrips_element(PlyReadBuffer &file,
                                          const PlyHeader &header,
                                          const PlyElement &element,
                                          PlyData *data)
{
  if (element.count != 1) {
    return "Tristrips element should contain one row";
  }
  if (element.properties.size() != 1) {
    return "Tristrips element should contain one property";
  }
  const PlyProperty &prop = element.properties[0];
  if (prop.count_type == PlyDataTypes::NONE) {
    return "Tristrips element property must be a list";
  }

  const BloodProperty property = {prop.type, prop.count_type};
  ReadContext context{file, *data};
  const BloodSource source = context.source(header);
  return context.finish(bld_ply_reader_strip(&source, &property));
}

static const char *load_edge_element(PlyReadBuffer &file,
                                     const PlyHeader &header,
                                     const PlyElement &element,
                                     PlyData *data)
{
  int prop_vertex1 = get_index(element, "vertex1");
  int prop_vertex2 = get_index(element, "vertex2");
  if (prop_vertex1 < 0 || prop_vertex2 < 0) {
    return "Edge element does not contain vertex1 and vertex2 properties";
  }

  const int64_t count = element.count;
  const int64_t old_size = data->edges.size();
  data->edges.reserve(old_size + count);
  const Vector<BloodProperty> properties = get_properties(element);
  ReadContext context{file, *data};
  const BloodSource source = context.source(header);
  uint64_t read_num = 0;
  const int status = bld_ply_reader_edges(
      &source,
      ARG_PROPERTIES(properties),
      prop_vertex1,
      prop_vertex2,
      uint64_t(count),
      reinterpret_cast<int *>(data->edges.data() + old_size),
      size_t(count) * 2,
      &read_num);
  data->edges.increase_size_by_unchecked(int64_t(read_num));
  return context.finish(status);
}

static const char *skip_element(PlyReadBuffer &file,
                                const PlyHeader &header,
                                const PlyElement &element,
                                PlyData *data)
{
  const Vector<BloodProperty> properties = get_properties(element);
  ReadContext context{file, *data};
  const BloodSource source = context.source(header);
  return context.finish(
      bld_ply_reader_skip(&source, ARG_PROPERTIES(properties), element.count));
}

std::unique_ptr<PlyData> import_ply_data(PlyReadBuffer &file, PlyHeader &header)
{
  std::unique_ptr<PlyData> data = std::make_unique<PlyData>();

  bool got_vertex = false, got_face = false, got_tristrips = false, got_edge = false;
  for (const PlyElement &element : header.elements) {
    /* Binary rows can't be read with unknown property types, as their size is unknown.
     * Elements without rows read nothing, so they don't matter. */
    const bool has_unknown_type = header.type != PlyFormatType::ASCII && element.count > 0 &&
                                  std::any_of(element.properties.begin(),
                                              element.properties.end(),
                                              [](const PlyProperty &prop) {
                                                return prop.type == PlyDataTypes::NONE;
                                              });
    const bool is_known_element = ELEM(element.name, "vertex", "face", "tristrips", "edge");
    if (has_unknown_type && is_known_element) {
      data->error = "Unknown property type";
      return data;
    }

    const char *error = nullptr;
    if (!is_known_element) {
      /* Elements that are skipped don't affect the geometry. When they can't be
       * read, stop reading and keep the elements read so far. */
      if (has_unknown_type) {
        data->warning = "Unknown property type in element \"" + element.name +
                        "\", skipping remaining elements";
        break;
      }
      if (skip_element(file, header, element, data.get()) != nullptr) {
        data->warning = "Could not read element \"" + element.name +
                        "\", skipping remaining elements";
        break;
      }
    }
    else if (element.name == "vertex") {
      if (got_vertex) {
        /* Vertex arrays are sized per element, so multiple vertex elements would mismatch. */
        data->error = "Multiple vertex elements are not supported";
        return data;
      }
      error = load_vertex_element(file, header, element, data.get());
      got_vertex = true;
    }
    else if (element.name == "face") {
      error = load_face_element(file, header, element, data.get());
      got_face = true;
    }
    else if (element.name == "tristrips") {
      error = load_tristrips_element(file, header, element, data.get());
      got_tristrips = true;
    }
    else if (element.name == "edge") {
      error = load_edge_element(file, header, element, data.get());
      got_edge = true;
    }
    if (error != nullptr) {
      data->error = error;
      return data;
    }
    if (got_vertex && got_face && got_tristrips && got_edge) {
      /* We have parsed all the elements we'd need, skip the rest. */
      break;
    }
  }

  return data;
}

}  // namespace io::ply
}  // namespace blender
