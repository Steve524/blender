/* SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `scanfill.blood`. */

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "scanfill_arrays.hh"

namespace blender {

using namespace scanfill_arrays;

/** `FillSortVert` in `scanfill.blood`. */
struct SortVert {
  float x, y;
  uint32_t vert;
};

/** `FillFace` in `scanfill.blood`. */
struct Face {
  uint32_t v1, v2, v3;
};

ScanFillVert *BLI_scanfill_vert_add(ScanFillContext *sf_ctx, const float vec[3])
{
  ScanFillVert *sf_v = BLI_memarena_calloc<ScanFillVert>(sf_ctx->arena);
  BLI_addtail(&sf_ctx->fillvertbase, sf_v);
  std::memcpy(sf_v->co, vec, sizeof(sf_v->co));
  sf_v->poly_nr = sf_ctx->poly_nr;
  return sf_v;
}

ScanFillEdge *BLI_scanfill_edge_add(ScanFillContext *sf_ctx, ScanFillVert *v1, ScanFillVert *v2)
{
  ScanFillEdge *sf_ed = BLI_memarena_calloc<ScanFillEdge>(sf_ctx->arena);
  BLI_addtail(&sf_ctx->filledgebase, sf_ed);
  sf_ed->v1 = v1;
  sf_ed->v2 = v2;
  sf_ed->poly_nr = sf_ctx->poly_nr;
  return sf_ed;
}

void BLI_scanfill_begin_arena(ScanFillContext *sf_ctx, MemArena *arena)
{
  *sf_ctx = {};
  sf_ctx->poly_nr = SF_POLY_UNSET;
  sf_ctx->arena = arena;
}

void BLI_scanfill_begin(ScanFillContext *sf_ctx)
{
  BLI_scanfill_begin_arena(sf_ctx, BLI_memarena_new(BLI_SCANFILL_ARENA_SIZE, __func__));
}

static void clear_lists(ScanFillContext *sf_ctx)
{
  sf_ctx->fillvertbase.clear_no_delete();
  sf_ctx->filledgebase.clear_no_delete();
  sf_ctx->fillfacebase.clear_no_delete();
}

void BLI_scanfill_end(ScanFillContext *sf_ctx)
{
  BLI_memarena_free(sf_ctx->arena);
  sf_ctx->arena = nullptr;
  clear_lists(sf_ctx);
}

void BLI_scanfill_end_arena(ScanFillContext *sf_ctx, MemArena *arena)
{
  BLI_memarena_clear(arena);
  clear_lists(sf_ctx);
}

/* The sort stays here: the order of vertices at the same position depends on the C library. */
static void sort_verts(SortVert *verts, const size_t verts_num)
{
  qsort(verts, verts_num, sizeof(SortVert), [](const void *a_p, const void *b_p) {
    const SortVert &a = *static_cast<const SortVert *>(a_p);
    const SortVert &b = *static_cast<const SortVert *>(b_p);
    if (a.y != b.y) {
      return (a.y < b.y) ? 1 : (a.y > b.y) ? -1 : 0;
    }
    return (a.x > b.x) ? 1 : (a.x < b.x) ? -1 : 0;
  });
}

struct FinishData {
  ScanFillContext &sf_ctx;
  Arrays &arrays;
  size_t faces_num = 0;
};

static void finish(const uint64_t user_data,
                   const Vert *verts,
                   const size_t verts_num,
                   const Edge *edges,
                   const size_t edges_num,
                   const Face *faces,
                   const size_t faces_num,
                   const blender_scanfill_FillResult *result)
{
  FinishData &data = *reinterpret_cast<FinishData *>(user_data);
  ScanFillContext &sf_ctx = data.sf_ctx;
  Arrays &arrays = data.arrays;
  const Span<Vert> verts_span(verts, int64_t(verts_num));
  const Span<Edge> edges_span(edges, int64_t(edges_num));

  arrays.write_back(sf_ctx, verts_span, edges_span);
  sf_ctx.fillvertbase.clear_no_delete();
  sf_ctx.filledgebase.clear_no_delete();
  append_list(sf_ctx.fillvertbase, arrays.vert_ptrs.as_span(), verts_span, result->verts);
  append_list(sf_ctx.filledgebase, arrays.edge_ptrs.as_span(), edges_span, result->edges);
  for (size_t i = 0; i < faces_num; i++) {
    ScanFillFace *face = BLI_memarena_alloc<ScanFillFace>(sf_ctx.arena);
    face->v1 = arrays.vert_ptrs[faces[i].v1];
    face->v2 = arrays.vert_ptrs[faces[i].v2];
    face->v3 = arrays.vert_ptrs[faces[i].v3];
    BLI_addtail(&sf_ctx.fillfacebase, face);
  }
  sf_ctx.poly_nr = result->poly_nr;
  data.faces_num = faces_num;
  if (result->search_errors) {
    printf("Error in search edge: %u edges\n", result->search_errors);
  }
}

unsigned int BLI_scanfill_calc_ex(ScanFillContext *sf_ctx,
                                  const int flag,
                                  const float nor_proj[3])
{
  Arrays arrays(*sf_ctx);
  FinishData data{*sf_ctx, arrays};
  blender_scanfill_FillResult result{arrays.vert_list, arrays.edge_list, sf_ctx->poly_nr, 0};
  bld_scanfill_calc(arrays.verts.data(),
                    size_t(arrays.verts.size()),
                    arrays.edges.data(),
                    size_t(arrays.edges.size()),
                    &result,
                    flag,
                    nor_proj,
                    nor_proj ? 3 : 0,
                    uint64_t(&sort_verts),
                    uint64_t(&finish),
                    uint64_t(&data));
  return uint(data.faces_num);
}

unsigned int BLI_scanfill_calc(ScanFillContext *sf_ctx, const int flag)
{
  return BLI_scanfill_calc_ex(sf_ctx, flag, nullptr);
}

}  // namespace blender
