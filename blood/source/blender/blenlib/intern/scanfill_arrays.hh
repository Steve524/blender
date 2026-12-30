/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/* Copies the linked lists of a #ScanFillContext to arrays for `scanfill.blood` and
 * `scanfill_utils.blood`, and back. */

#include <cstring>

#include "BLI_listbase.hh"
#include "BLI_memarena.hh"
#include "BLI_scanfill.hh"
#include "BLI_vector.hh"

#include "blender_blood.h"

namespace blender::scanfill_arrays {

using Vert = blender_scanfill_FillVert;
using Edge = blender_scanfill_FillEdge;
using List = blender_scanfill_FillList;

static constexpr uint32_t NONE = uint32_t(-1);

struct Arrays {
  Vector<ScanFillVert *, 64> vert_ptrs;
  Vector<ScanFillEdge *, 64> edge_ptrs;
  Vector<Vert, 64> verts;
  Vector<Edge, 64> edges;
  /** Vertices that aren't in the list of the context are only used by edges. */
  List vert_list;
  List edge_list;

  static List list_of_all(const int64_t num)
  {
    return num ? List{0, uint32_t(num - 1)} : List{NONE, NONE};
  }

  uint32_t add_vert(ScanFillVert *v)
  {
    const uint32_t index = uint32_t(vert_ptrs.size());
    vert_ptrs.append(v);
    Vert vert;
    std::memcpy(vert.co, v->co, sizeof(vert.co));
    vert.x = v->xy[0];
    vert.y = v->xy[1];
    vert.merge = NONE;
    vert.next = NONE;
    vert.prev = NONE;
    vert.poly_nr = v->poly_nr;
    vert.edge_count = v->edge_count;
    vert.f = v->f;
    vert.user_flag = v->user_flag;
    verts.append(vert);
    /* Remember the index in the vertex itself, the constructor puts the coordinate back. */
    std::memcpy(&v->xy[0], &index, sizeof(index));
    return index;
  }

  uint32_t vert_index(ScanFillVert *v)
  {
    uint32_t index;
    std::memcpy(&index, &v->xy[0], sizeof(index));
    if (index < vert_ptrs.size() && vert_ptrs[index] == v) {
      return index;
    }
    return this->add_vert(v);
  }

  explicit Arrays(ScanFillContext &sf_ctx)
  {
    for (ScanFillVert &v : sf_ctx.fillvertbase) {
      const uint32_t index = this->add_vert(&v);
      if (index != 0) {
        verts[index].prev = index - 1;
        verts[index - 1].next = index;
      }
    }
    vert_list = list_of_all(verts.size());
    for (ScanFillEdge &e : sf_ctx.filledgebase) {
      const uint32_t index = uint32_t(edges.size());
      Edge edge;
      edge.v1 = this->vert_index(e.v1);
      edge.v2 = this->vert_index(e.v2);
      edge.next = NONE;
      edge.prev = NONE;
      if (index != 0) {
        edge.prev = index - 1;
        edges[index - 1].next = index;
      }
      edge.poly_nr = e.poly_nr;
      edge.f = e.f;
      edge.user_flag = e.user_flag;
      edges.append(edge);
      edge_ptrs.append(&e);
    }
    edge_list = list_of_all(edges.size());
    for (const int64_t i : verts.index_range()) {
      vert_ptrs[i]->xy[0] = verts[i].x;
    }
  }

  /** Update the vertices and edges, and add the new ones. */
  void write_back(ScanFillContext &sf_ctx, const Span<Vert> new_verts, const Span<Edge> new_edges)
  {
    for (const int64_t i : new_verts.index_range()) {
      const Vert &vert = new_verts[i];
      if (i == vert_ptrs.size()) {
        ScanFillVert *v = BLI_memarena_alloc<ScanFillVert>(sf_ctx.arena);
        v->tmp.p = nullptr;
        v->keyindex = 0;
        vert_ptrs.append(v);
      }
      ScanFillVert *v = vert_ptrs[i];
      std::memcpy(v->co, vert.co, sizeof(vert.co));
      v->xy[0] = vert.x;
      v->xy[1] = vert.y;
      v->poly_nr = vert.poly_nr;
      v->edge_count = vert.edge_count;
      v->f = vert.f;
      v->user_flag = vert.user_flag;
      if (vert.merge != NONE) {
        v->tmp.v = vert_ptrs[vert.merge];
      }
    }
    for (const int64_t i : new_edges.index_range()) {
      const Edge &edge = new_edges[i];
      if (i == edge_ptrs.size()) {
        ScanFillEdge *e = BLI_memarena_alloc<ScanFillEdge>(sf_ctx.arena);
        e->tmp.c = 0;
        edge_ptrs.append(e);
      }
      ScanFillEdge *e = edge_ptrs[i];
      e->v1 = vert_ptrs[edge.v1];
      e->v2 = vert_ptrs[edge.v2];
      e->poly_nr = edge.poly_nr;
      e->f = edge.f;
      e->user_flag = edge.user_flag;
    }
  }
};

/** Append a list of array items to `listbase`. */
template<typename T, typename Item>
static void append_list(ListBaseT<T> &listbase,
                        const Span<T *> ptrs,
                        const Span<Item> items,
                        const List &list)
{
  for (uint32_t i = list.first; i != NONE; i = items[i].next) {
    BLI_addtail(&listbase, ptrs[i]);
  }
}

}  // namespace blender::scanfill_arrays
