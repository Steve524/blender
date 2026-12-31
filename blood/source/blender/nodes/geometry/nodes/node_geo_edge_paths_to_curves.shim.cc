/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `node_geo_edge_paths_to_curves.blood`: sockets, fields, attributes, threads and
 * registration. */

#include "BKE_curves.hh"

#include "DNA_mesh_types.h"

#include "GEO_foreach_geometry.hh"
#include "GEO_mesh_to_curve.hh"

#include "node_geometry_util.hh"

#include "mesh_util.hh"

namespace blender::nodes::node_geo_edge_paths_to_curves_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Mesh"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("Edges to convert to curves");
  b.add_input<decl::Bool>("Start Vertices"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field();
  b.add_input<decl::Int>("Next Vertex Index"_ustr)
      .default_value(-1)
      .hide_value()
      .evaluated_geometry_field();
  b.add_output<decl::Geometry>("Curves"_ustr).propagate_all_geometry();
}

static Curves *edge_paths_to_curves_convert(const Mesh &mesh,
                                            const IndexMask &start_verts_mask,
                                            const Span<int> next_indices,
                                            const AttributeFilter &attribute_filter)
{
  Array<int> start_verts(start_verts_mask.size());
  start_verts_mask.to_indices<int>(start_verts);

  Vector<int> vert_indices;
  Vector<int> curve_offsets(start_verts.size());
  Array<uint8_t> visited(mesh.verts_num, uint8_t(0));

  blender_nodes_geo_edge_paths_to_curves_Progress progress = {};
  while (progress.starts < size_t(start_verts.size())) {
    /* A path has at most every vertex once. */
    vert_indices.resize(std::max<int64_t>(progress.points * 2, progress.points + mesh.verts_num));
    bld_node_edge_paths_to_curves(BLOOD_SPAN(start_verts),
                                  BLOOD_SPAN(next_indices),
                                  &progress,
                                  BLOOD_SPAN(visited),
                                  BLOOD_SPAN(vert_indices),
                                  BLOOD_SPAN(curve_offsets));
  }
  vert_indices.resize(progress.points);
  curve_offsets.resize(progress.curves);

  if (vert_indices.is_empty()) {
    return nullptr;
  }
  Curves *curves_id = bke::curves_new_nomain(geometry::create_curve_from_vert_indices(
      mesh.attributes(), vert_indices, curve_offsets, IndexRange(0), attribute_filter));
  return curves_id;
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Mesh"_ustr);

  geometry::foreach_real_geometry(geometry_set, [&](GeometrySet &geometry_set) {
    const Mesh *mesh = geometry_set.get_mesh();
    if (mesh == nullptr) {
      geometry_set.keep_only({GeometryComponent::Type::Edit});
      return;
    }

    const bke::MeshFieldContext context{*mesh, AttrDomain::Point};
    fn::FieldEvaluator evaluator{context, mesh->verts_num};
    evaluator.add(params.get_input<Field<int>>("Next Vertex Index"_ustr));
    evaluator.add(params.get_input<Field<bool>>("Start Vertices"_ustr));
    evaluator.evaluate();
    const VArraySpan<int> next_vert = evaluator.get_evaluated<int>(0);
    IndexMask start_verts = evaluator.get_evaluated_as_mask(1);

    if (start_verts.is_empty()) {
      geometry_set.keep_only({GeometryComponent::Type::Edit});
      return;
    }

    geometry_set.replace_curves(edge_paths_to_curves_convert(
        *mesh, start_verts, next_vert, params.get_attribute_filter("Curves"_ustr)));
    geometry_set.keep_only({GeometryComponent::Type::Curve, GeometryComponent::Type::Edit});
  });

  params.set_output("Curves"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeEdgePathsToCurves"_ustr, GEO_NODE_EDGE_PATHS_TO_CURVES);
  ntype.ui_name = "Edge Paths to Curves";
  ntype.ui_description = "Output curves following paths across mesh edges";
  ntype.enum_name_legacy = "EDGE_PATHS_TO_CURVES";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.default_width = bke::NodeWidth::_160;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_edge_paths_to_curves_cc
