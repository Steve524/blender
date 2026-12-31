/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `node_geo_blur_attribute.blood`: sockets, fields, attributes, threads and
 * registration. */

#include "BLI_array.hh"
#include "BLI_generic_array.hh"
#include "BLI_index_mask.hh"
#include "BLI_index_range.hh"
#include "BLI_span.hh"
#include "BLI_task.hh"
#include "BLI_virtual_array.hh"

#include "BKE_attribute_math.hh"
#include "BKE_curves.hh"
#include "BKE_geometry_fields.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_mapping.hh"

#include "NOD_rna_define.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "RNA_enum_types.hh"

#include "NOD_socket_search_link.hh"

#include "node_geometry_util.hh"

#include "mesh_util.hh"

namespace blender::nodes::node_geo_blur_attribute_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_default_layout();
  const bNode *node = b.node_or_null();

  if (node != nullptr) {
    const eCustomDataType data_type = eCustomDataType(node->custom1);
    b.add_input(data_type, "Value"_ustr)
        .structure_type(StructureType::Field)
        .hide_value()
        .is_default_link_socket();
    b.add_output(data_type, "Value"_ustr)
        .structure_type(StructureType::Field)
        .propagate_references()
        .align_with_previous();
  }
  b.add_input<decl::Int>("Iterations"_ustr)
      .default_value(1)
      .min(0)
      .description("How many times to blur the values for all elements");
  b.add_input<decl::Float>("Weight"_ustr)
      .default_value(1.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(1.0f)
      .structure_type(StructureType::Field)
      .description("Relative mix weight of neighboring elements");
}

static void node_layout(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "data_type", UI_ITEM_NONE, "", ICON_NONE);
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  node->custom1 = CD_PROP_FLOAT;
}

static void node_gather_link_searches(GatherLinkSearchOpParams &params)
{
  const bke::bNodeType &node_type = params.node_type();
  const NodeDeclaration &declaration = *node_type.static_declaration;

  /* Weight and Iterations inputs don't change based on the data type. */
  search_link_ops_for_declarations(params, declaration.inputs);

  const std::optional<eCustomDataType> new_node_type = bke::socket_type_to_custom_data_type(
      params.other_socket().type);
  if (!new_node_type.has_value()) {
    return;
  }
  eCustomDataType fixed_data_type = *new_node_type;
  if (fixed_data_type == CD_PROP_STRING) {
    return;
  }
  if (fixed_data_type == CD_PROP_QUATERNION) {
    fixed_data_type = CD_PROP_FLOAT3;
  }
  if (fixed_data_type == CD_PROP_FLOAT4X4) {
    /* Don't implement matrix blurring for now. */
    return;
  }
  if (fixed_data_type == CD_PROP_BOOL) {
    /* This node does not support boolean sockets, use integer instead. */
    fixed_data_type = CD_PROP_INT32;
  }
  params.add_item(IFACE_("Value"), [node_type, fixed_data_type](LinkSearchOpParams &params) {
    bNode &node = params.add_node(node_type);
    node.custom1 = fixed_data_type;
    params.update_and_connect_available_socket(node, "Value"_ustr);
  });
}

static void build_vert_to_vert_by_edge_map(const Span<int2> edges,
                                           const int verts_num,
                                           Array<int> &r_offsets,
                                           Array<int> &r_indices)
{
  bke::mesh::build_vert_to_edge_map(edges, verts_num, r_offsets, r_indices);
  threading::parallel_for(IndexRange(verts_num), 2048, [&](const IndexRange range) {
    bld_node_blur_attribute_verts_from_edges(BLOOD_EDGES(edges),
                                             BLOOD_SPAN(r_offsets),
                                             range.start(),
                                             range.size(),
                                             BLOOD_SPAN(r_indices));
  });
}

static void build_edge_to_edge_by_vert_map(const Span<int2> edges,
                                           const int verts_num,
                                           Array<int> &r_offsets,
                                           Array<int> &r_indices)
{
  Array<int> vert_to_edge_offsets;
  Array<int> vert_to_edge_indices;
  bke::mesh::build_vert_to_edge_map(edges, verts_num, vert_to_edge_offsets, vert_to_edge_indices);

  r_offsets = Array<int>(edges.size() + 1, 0);
  threading::parallel_for(edges.index_range(), 1024, [&](const IndexRange range) {
    bld_node_blur_attribute_count_edge_neighbors(BLOOD_EDGES(edges),
                                                 BLOOD_SPAN(vert_to_edge_offsets),
                                                 range.start(),
                                                 r_offsets.data() + range.start(),
                                                 range.size());
  });
  const OffsetIndices offsets = offset_indices::accumulate_counts_to_offsets(r_offsets);
  r_indices.reinitialize(offsets.total_size());

  threading::parallel_for(edges.index_range(), 1024, [&](const IndexRange range) {
    bld_node_blur_attribute_find_edge_neighbors(BLOOD_EDGES(edges),
                                                BLOOD_SPAN(vert_to_edge_offsets),
                                                BLOOD_SPAN(vert_to_edge_indices),
                                                BLOOD_SPAN(r_offsets),
                                                range.start(),
                                                range.size(),
                                                BLOOD_SPAN(r_indices));
  });
}

static void build_face_to_face_by_edge_map(const OffsetIndices<int> faces,
                                           const Span<int> corner_edges,
                                           const int edges_num,
                                           Array<int> &r_offsets,
                                           Array<int> &r_indices)
{
  const Span<int> face_offsets = faces.is_empty() ? Span<int>() : faces.data();
  Array<int> edge_to_face_offsets;
  Array<int> edge_to_face_indices;
  bke::mesh::build_edge_to_face_map(
      faces, corner_edges, edges_num, edge_to_face_offsets, edge_to_face_indices);

  r_offsets = Array<int>(faces.size() + 1, 0);
  threading::parallel_for(faces.index_range(), 4096, [&](const IndexRange range) {
    bld_node_blur_attribute_count_face_neighbors(BLOOD_SPAN(face_offsets),
                                                 BLOOD_SPAN(corner_edges),
                                                 BLOOD_SPAN(edge_to_face_offsets),
                                                 range.start(),
                                                 r_offsets.data() + range.start(),
                                                 range.size());
  });
  const OffsetIndices<int> offsets = offset_indices::accumulate_counts_to_offsets(r_offsets);
  r_indices.reinitialize(offsets.total_size());

  threading::parallel_for(faces.index_range(), 1024, [&](const IndexRange range) {
    bld_node_blur_attribute_find_face_neighbors(BLOOD_SPAN(face_offsets),
                                                BLOOD_SPAN(corner_edges),
                                                BLOOD_SPAN(edge_to_face_offsets),
                                                BLOOD_SPAN(edge_to_face_indices),
                                                BLOOD_SPAN(r_offsets),
                                                range.start(),
                                                range.size(),
                                                BLOOD_SPAN(r_indices));
  });
}

static void build_corner_to_corner_by_vert_map(const GroupedSpan<int> vert_to_corner_map,
                                               const OffsetIndices<int> faces,
                                               const Span<int> corner_verts,
                                               const int corners_num,
                                               Array<int> &r_offsets,
                                               Array<int> &r_indices)
{
  const Span<int> face_offsets = faces.is_empty() ? Span<int>() : faces.data();
  const Span<int> vert_offsets = vert_to_corner_map.offsets.data();
  r_offsets = Array<int>(corners_num + 1, 0);
  threading::parallel_for(IndexRange(corners_num), 4096, [&](const IndexRange range) {
    bld_node_blur_attribute_count_corner_neighbors(BLOOD_SPAN(corner_verts),
                                                   BLOOD_SPAN(vert_offsets),
                                                   range.start(),
                                                   r_offsets.data() + range.start(),
                                                   range.size());
  });
  const OffsetIndices<int> offsets = offset_indices::accumulate_counts_to_offsets(r_offsets);
  r_indices.reinitialize(offsets.total_size());

  threading::parallel_for(faces.index_range(), 4096, [&](const IndexRange range) {
    bld_node_blur_attribute_find_corner_neighbors(BLOOD_SPAN(face_offsets),
                                                  BLOOD_SPAN(corner_verts),
                                                  BLOOD_SPAN(vert_offsets),
                                                  BLOOD_SPAN(vert_to_corner_map.data),
                                                  BLOOD_SPAN(r_offsets),
                                                  range.start(),
                                                  range.size(),
                                                  BLOOD_SPAN(r_indices));
  });
}

static GroupedSpan<int> create_mesh_map(const Mesh &mesh,
                                        const AttrDomain domain,
                                        Array<int> &r_offsets,
                                        Array<int> &r_indices)
{
  switch (domain) {
    case AttrDomain::Point:
      build_vert_to_vert_by_edge_map(mesh.edges(), mesh.verts_num, r_offsets, r_indices);
      break;
    case AttrDomain::Edge:
      build_edge_to_edge_by_vert_map(mesh.edges(), mesh.verts_num, r_offsets, r_indices);
      break;
    case AttrDomain::Face:
      build_face_to_face_by_edge_map(
          mesh.faces(), mesh.corner_edges(), mesh.edges_num, r_offsets, r_indices);
      break;
    case AttrDomain::Corner:
      build_corner_to_corner_by_vert_map(mesh.vert_to_corner_map(),
                                         mesh.faces(),
                                         mesh.corner_verts(),
                                         mesh.corners_num,
                                         r_offsets,
                                         r_indices);
      break;
    default:
      BLI_assert_unreachable();
      break;
  }
  return {OffsetIndices<int>(r_offsets), r_indices};
}

template<typename T>
static Span<T> blur_on_mesh_exec(const Span<float> neighbor_weights,
                                 const GroupedSpan<int> neighbors_map,
                                 const int iterations,
                                 const MutableSpan<T> buffer_a,
                                 const MutableSpan<T> buffer_b)
{
  /* Source is set to buffer_b even though it is actually in buffer_a because the loop below starts
   * with swapping both. */
  MutableSpan<T> src = buffer_b;
  MutableSpan<T> dst = buffer_a;
  const Span<int> offsets = neighbors_map.offsets.data();

  for ([[maybe_unused]] const int64_t iteration : IndexRange(iterations)) {
    std::swap(src, dst);
    threading::parallel_for(dst.index_range(), 1024, [&](const IndexRange range) {
      if constexpr (std::is_same_v<T, int>) {
        bld_node_blur_attribute_blur_ints(src.data(),
                                          src.size(),
                                          BLOOD_SPAN(neighbor_weights),
                                          BLOOD_SPAN(offsets),
                                          BLOOD_SPAN(neighbors_map.data),
                                          range.start(),
                                          dst.data() + range.start(),
                                          range.size());
      }
      else {
        constexpr int64_t channels = sizeof(T) / sizeof(float);
        bld_node_blur_attribute_blur(reinterpret_cast<const float *>(src.data()),
                                     src.size() * channels,
                                     channels,
                                     BLOOD_SPAN(neighbor_weights),
                                     BLOOD_SPAN(offsets),
                                     BLOOD_SPAN(neighbors_map.data),
                                     range.start(),
                                     reinterpret_cast<float *>(dst.data() + range.start()),
                                     range.size() * channels);
      }
    });
  }

  return dst;
}

template<typename Func> static void to_static_type_for_blur(const CPPType &type, const Func &func)
{
  type.to_static_type<int, float, float3, ColorGeometry4f>([&]<typename T>() { func(T()); });
}

static GSpan blur_on_mesh(const Mesh &mesh,
                          const AttrDomain domain,
                          const int iterations,
                          const Span<float> neighbor_weights,
                          const GMutableSpan buffer_a,
                          const GMutableSpan buffer_b)
{
  Array<int> neighbor_offsets;
  Array<int> neighbor_indices;
  const GroupedSpan<int> neighbors_map = create_mesh_map(
      mesh, domain, neighbor_offsets, neighbor_indices);

  GSpan result_buffer;
  to_static_type_for_blur(buffer_a.type(), [&](auto dummy) {
    using T = decltype(dummy);
    result_buffer = blur_on_mesh_exec<T>(
        neighbor_weights, neighbors_map, iterations, buffer_a.typed<T>(), buffer_b.typed<T>());
  });
  return result_buffer;
}

template<typename T>
static Span<T> blur_on_curve_exec(const bke::CurvesGeometry &curves,
                                  const Span<float> neighbor_weights,
                                  const int iterations,
                                  const MutableSpan<T> buffer_a,
                                  const MutableSpan<T> buffer_b)
{
  MutableSpan<T> src = buffer_b;
  MutableSpan<T> dst = buffer_a;

  const Span<int> offsets = curves.points_by_curve().data();
  const VArraySpan<bool> cyclic = curves.cyclic();
  const uint8_t *cyclic_ptr = reinterpret_cast<const uint8_t *>(cyclic.data());

  for ([[maybe_unused]] const int iteration : IndexRange(iterations)) {
    std::swap(src, dst);
    threading::parallel_for(curves.curves_range(), 256, [&](const IndexRange range) {
      if constexpr (std::is_same_v<T, int>) {
        bld_node_blur_attribute_blur_curves_ints(src.data(),
                                                 src.size(),
                                                 BLOOD_SPAN(neighbor_weights),
                                                 BLOOD_SPAN(offsets),
                                                 cyclic_ptr,
                                                 cyclic.size(),
                                                 range.start(),
                                                 range.size(),
                                                 dst.data(),
                                                 dst.size());
      }
      else {
        constexpr int64_t channels = sizeof(T) / sizeof(float);
        bld_node_blur_attribute_blur_curves(reinterpret_cast<const float *>(src.data()),
                                            src.size() * channels,
                                            channels,
                                            BLOOD_SPAN(neighbor_weights),
                                            BLOOD_SPAN(offsets),
                                            cyclic_ptr,
                                            cyclic.size(),
                                            range.start(),
                                            range.size(),
                                            reinterpret_cast<float *>(dst.data()),
                                            dst.size() * channels);
      }
    });
  }

  return dst;
}

static GSpan blur_on_curves(const bke::CurvesGeometry &curves,
                            const int iterations,
                            const Span<float> neighbor_weights,
                            const GMutableSpan buffer_a,
                            const GMutableSpan buffer_b)
{
  GSpan result_buffer;
  to_static_type_for_blur(buffer_a.type(), [&](auto dummy) {
    using T = decltype(dummy);
    result_buffer = blur_on_curve_exec<T>(
        curves, neighbor_weights, iterations, buffer_a.typed<T>(), buffer_b.typed<T>());
  });
  return result_buffer;
}

class BlurAttributeFieldInput final : public bke::GeometryFieldInput {
 private:
  const Field<float> weight_field_;
  const GField value_field_;
  const int iterations_;

 public:
  BlurAttributeFieldInput(Field<float> weight_field, GField value_field, const int iterations)
      : bke::GeometryFieldInput(value_field.cpp_type(), "Blur Attribute"),
        weight_field_(std::move(weight_field)),
        value_field_(std::move(value_field)),
        iterations_(iterations)
  {
  }

  fn::FieldInputValues get_values_for_context(const bke::GeometryFieldContext &context,
                                              const IndexMask & /*mask*/) const final
  {
    const int64_t domain_size = context.attributes()->domain_size(context.domain());

    GArray<> buffer_a(*type_, domain_size);

    FieldEvaluator evaluator(context, domain_size);

    evaluator.add_with_destination(value_field_, buffer_a.as_mutable_span());
    evaluator.add(weight_field_);
    evaluator.evaluate();

    /* Blurring does not make sense with a less than 2 elements. */
    if (domain_size <= 1) {
      return GVArray::from_garray(std::move(buffer_a));
    }

    if (iterations_ <= 0) {
      return GVArray::from_garray(std::move(buffer_a));
    }

    VArraySpan<float> neighbor_weights = evaluator.get_evaluated<float>(1);
    GArray<> buffer_b(*type_, domain_size);

    GSpan result_buffer = buffer_a.as_span();
    switch (context.type()) {
      case GeometryComponent::Type::Mesh:
        if (ELEM(context.domain(),
                 AttrDomain::Point,
                 AttrDomain::Edge,
                 AttrDomain::Face,
                 AttrDomain::Corner))
        {
          if (const Mesh *mesh = context.mesh()) {
            result_buffer = blur_on_mesh(
                *mesh, context.domain(), iterations_, neighbor_weights, buffer_a, buffer_b);
          }
        }
        break;
      case GeometryComponent::Type::Curve:
      case GeometryComponent::Type::GreasePencil:
        if (context.domain() == AttrDomain::Point) {
          if (const bke::CurvesGeometry *curves = context.curves_or_strokes()) {
            result_buffer = blur_on_curves(
                *curves, iterations_, neighbor_weights, buffer_a, buffer_b);
          }
        }
        break;
      default:
        break;
    }

    BLI_assert(ELEM(result_buffer.data(), buffer_a.data(), buffer_b.data()));
    if (result_buffer.data() == buffer_a.data()) {
      return GVArray::from_garray(std::move(buffer_a));
    }
    return GVArray::from_garray(std::move(buffer_b));
  }

  void foreach_recursive_field(FunctionRef<void(const GField &)> fn) const override
  {
    fn(weight_field_);
    fn(value_field_);
  }

  void hash_unique(UniqueHashBytes &hash, fn::FieldHashDeep &deep_hash_cache) const override
  {
    static constexpr int8_t id = 0;
    hash.add(&id);
    hash.add(deep_hash_cache.ensure(weight_field_));
    hash.add(deep_hash_cache.ensure(value_field_));
    hash.add(iterations_);
  }

  std::optional<AttrDomain> preferred_domain(const GeometryComponent &component) const override
  {
    return bke::try_detect_field_domain(component, value_field_);
  }
};

static void node_geo_exec(GeoNodeExecParams params)
{
  const int iterations = params.extract_input<int>("Iterations"_ustr);
  Field<float> weight_field = params.extract_input<Field<float>>("Weight"_ustr);

  GField value_field = params.extract_input<GField>("Value"_ustr);
  params.set_output<GField>("Value"_ustr,
                            GField::from_input<BlurAttributeFieldInput>(
                                std::move(weight_field), std::move(value_field), iterations));
}

static void node_rna(StructRNA *srna)
{
  RNA_def_node_enum(
      srna,
      "data_type",
      "Data Type",
      "",
      rna_enum_attribute_type_items,
      NOD_inline_enum_accessors(custom1),
      CD_PROP_FLOAT,
      [](bContext * /*C*/,
         PointerRNA * /*ptr*/,
         PropertyRNA * /*prop*/,
         Vector<EnumPropertyItem> &r_items) -> Span<EnumPropertyItem> {
        return enum_items_filter(
            rna_enum_attribute_type_items,
            [](const EnumPropertyItem &item) {
              return ELEM(item.value, CD_PROP_FLOAT, CD_PROP_FLOAT3, CD_PROP_COLOR, CD_PROP_INT32);
            },
            r_items);
      });
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeBlurAttribute"_ustr, GEO_NODE_BLUR_ATTRIBUTE);
  ntype.ui_name = "Blur Attribute";
  ntype.ui_description = "Mix attribute values of neighboring elements";
  ntype.enum_name_legacy = "BLUR_ATTRIBUTE";
  ntype.nclass = NODE_CLASS_ATTRIBUTE;
  ntype.initfunc = node_init;
  ntype.declare = node_declare;
  ntype.draw_buttons = node_layout;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.gather_link_search_ops = node_gather_link_searches;
  bke::node_register_type(ntype);

  node_rna(ntype.rna_ext.srna);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_blur_attribute_cc
