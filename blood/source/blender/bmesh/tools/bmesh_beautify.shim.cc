/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `bmesh_beautify.blood`. Reads the triangles and rotates the edges.
 *
 * The cost of a single edge is too short to pay for the call to Blood. So this includes the
 * upstream file as it is, and uses that for it. */

#include "bmesh_beautify.hh"
#include "bmesh.hh"

namespace blender {

[[maybe_unused]] static void upstream_beautify_fill(BMesh *bm,
                                                    BMEdge **edge_array,
                                                    int edge_array_len,
                                                    short flag,
                                                    short method,
                                                    short oflag_edge,
                                                    short oflag_face);

}  // namespace blender

#define BM_mesh_beautify_fill upstream_beautify_fill
#include "tools/bmesh_beautify.cc"
#undef BM_mesh_beautify_fill

#include "blender_blood.h"

namespace blender {

/* `Quad` in Blood. Only callbacks use it, so it isn't in `blender_blood.h`. */
struct BloodQuad {
  blender_vec3_V3 co[4];
  int32_t verts[4];
  int32_t edges[4];
  int32_t is_folded;
  int32_t same_tag;
};

static_assert(VERT_RESTRICT_TAG == 1 && EDGE_RESTRICT_DEGENERATE == 2);

struct BeautifyData {
  BMesh *bm;
  BMEdge **edge_array;
  int edge_array_len;
  short oflag_edge;
  short oflag_face;
};

static void set_verts(
    BloodQuad *quad, const BMVert *v1, const BMVert *v2, const BMVert *v3, const BMVert *v4)
{
  const BMVert *verts[4] = {v1, v2, v3, v4};
  for (int i = 0; i < 4; i++) {
    copy_v3_v3(&quad->co[i].x, verts[i]->co);
    quad->verts[i] = BM_elem_index_get(verts[i]);
  }
  quad->is_folded = v1 == v3;
  quad->same_tag = BM_elem_flag_test(v1, BM_ELEM_TAG) == BM_elem_flag_test(v3, BM_ELEM_TAG);
}

/* The index of an edge that can rotate, or -1. */
static int edge_index(const BeautifyData &data, const BMEdge *e)
{
  const int index = BM_elem_index_get(e);
  return (index >= 0 && index < data.edge_array_len && e == data.edge_array[index]) ? index : -1;
}

static void quad_from_edge(const BeautifyData &data, const BMEdge *e, BloodQuad *r_quad)
{
  const BMLoop *l_a = e->l;
  const BMLoop *l_b = l_a->radial_next;
  BLI_assert(BM_edge_is_manifold(e) && l_a->f->len == 3 && l_b->f->len == 3);
  set_verts(r_quad, l_a->prev->v, l_a->v, l_b->prev->v, l_a->next->v);
  r_quad->edges[0] = edge_index(data, l_a->next->e);
  r_quad->edges[1] = edge_index(data, l_a->prev->e);
  r_quad->edges[2] = edge_index(data, l_b->next->e);
  r_quad->edges[3] = edge_index(data, l_b->prev->e);
}

/* Called from Blood. */
static void quad_fn(uint64_t userdata, int32_t edge, BloodQuad *r_quad)
{
  const BeautifyData &data = *reinterpret_cast<const BeautifyData *>(userdata);
  quad_from_edge(data, data.edge_array[edge], r_quad);
}

/* Called from Blood. */
static bool rotate_fn(uint64_t userdata, int32_t edge, BloodQuad *r_quad)
{
  const BeautifyData &data = *reinterpret_cast<const BeautifyData *>(userdata);
  BMesh *bm = data.bm;
  BMEdge *e = BM_edge_rotate(bm, data.edge_array[edge], false, BM_EDGEROT_CHECK_EXISTS);
  if (e == nullptr) [[unlikely]] {
    return false;
  }
  /* maintain the index array */
  data.edge_array[edge] = e;
  BM_elem_index_set(e, edge);
  if (data.oflag_edge) {
    BMO_edge_flag_enable(bm, e, data.oflag_edge);
  }
  if (data.oflag_face) {
    BMO_face_flag_enable(bm, e->l->f, data.oflag_face);
    BMO_face_flag_enable(bm, e->l->radial_next->f, data.oflag_face);
  }
  quad_from_edge(data, e, r_quad);
  return true;
}

void BM_mesh_beautify_fill(BMesh *bm,
                           BMEdge **edge_array,
                           const int edge_array_len,
                           const short flag,
                           const short method,
                           const short oflag_edge,
                           const short oflag_face)
{
  for (int i = 0; i < edge_array_len; i++) {
    BM_elem_index_set(edge_array[i], i); /* set_dirty */
  }
  bm->elem_index_dirty |= BM_EDGE;

  const BeautifyData data = {bm, edge_array, edge_array_len, oflag_edge, oflag_face};
  const blender_bmesh_beautify_Callbacks callbacks = {
      uint64_t(quad_fn), uint64_t(rotate_fn), uint64_t(&data)};
  bld_bmesh_beautify_fill(edge_array_len, flag, method, &callbacks);
}

}  // namespace blender
