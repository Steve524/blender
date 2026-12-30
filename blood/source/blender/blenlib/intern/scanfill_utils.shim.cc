/* SPDX-FileCopyrightText: 2012 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `scanfill_utils.blood`. */

#include "scanfill_arrays.hh"

namespace blender {

using namespace scanfill_arrays;

struct IsectFinishData {
  ScanFillContext &sf_ctx;
  Arrays &arrays;
  ListBaseT<ScanFillVert> &remvertbase;
  ListBaseT<ScanFillEdge> &remedgebase;
};

static void finish(const uint64_t user_data,
                   const Vert *verts,
                   const size_t verts_num,
                   const Edge *edges,
                   const size_t edges_num,
                   const blender_scanfill_utils_IsectResult *result)
{
  IsectFinishData &data = *reinterpret_cast<IsectFinishData *>(user_data);
  ScanFillContext &sf_ctx = data.sf_ctx;
  Arrays &arrays = data.arrays;
  const Span<Vert> verts_span(verts, int64_t(verts_num));
  const Span<Edge> edges_span(edges, int64_t(edges_num));

  arrays.write_back(sf_ctx, verts_span, edges_span);
  sf_ctx.fillvertbase.clear_no_delete();
  sf_ctx.filledgebase.clear_no_delete();
  const Span<ScanFillVert *> vert_ptrs = arrays.vert_ptrs;
  const Span<ScanFillEdge *> edge_ptrs = arrays.edge_ptrs;
  append_list(sf_ctx.fillvertbase, vert_ptrs, verts_span, result->verts);
  append_list(sf_ctx.filledgebase, edge_ptrs, edges_span, result->edges);
  append_list(data.remvertbase, vert_ptrs, verts_span, result->verts_removed);
  append_list(data.remedgebase, edge_ptrs, edges_span, result->edges_removed);
  sf_ctx.poly_nr = SF_POLY_UNSET;
}

bool BLI_scanfill_calc_self_isect(ScanFillContext *sf_ctx,
                                  ListBaseT<ScanFillVert> *remvertbase,
                                  ListBaseT<ScanFillEdge> *remedgebase)
{
  if (sf_ctx->poly_nr == SF_POLY_UNSET) [[unlikely]] {
    return false;
  }
  Arrays arrays(*sf_ctx);
  IsectFinishData data{*sf_ctx, arrays, *remvertbase, *remedgebase};
  blender_scanfill_utils_IsectResult result{
      arrays.vert_list, arrays.edge_list, {NONE, NONE}, {NONE, NONE}};
  return bld_scanfill_utils_calc_self_isect(arrays.verts.data(),
                                            size_t(arrays.verts.size()),
                                            arrays.edges.data(),
                                            size_t(arrays.edges.size()),
                                            &result,
                                            sf_ctx->poly_nr,
                                            uint64_t(&finish),
                                            uint64_t(&data));
}

}  // namespace blender
