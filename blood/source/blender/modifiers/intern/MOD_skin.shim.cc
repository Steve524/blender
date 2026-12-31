/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_skin.blood`: everything that changes the topology of the `BMesh`. */

#include <algorithm>

#include "MEM_guardedalloc.h"

#include "BLI_array.hh"
#include "BLI_heap_simple.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_utildefines.hh"
#include "BLI_vector.hh"

#include "BLT_translation.hh"

#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"
#include "DNA_modifier_types.h"
#include "DNA_screen_types.h"

#include "BKE_attribute_legacy_convert.hh"
#include "BKE_deform.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_mapping.hh"
#include "BKE_modifier.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "WM_types.hh" /* For skin mark clear operator UI. */

#include "MOD_ui_common.hh"

#include "bmesh.hh"

#include "mod_math.hh"

namespace blender {

using SkinNode = blender_skin_Node;

static_assert(sizeof(blender_mod_math_V2) == sizeof(float2));

#define BLOOD_RADIUS(span) \
  reinterpret_cast<const blender_mod_math_V2 *>((span).data()), size_t((span).size())

/** The vertices of a #blender_skin_Frame, and how they fit in the hull. Two for each vertex. */
struct Frame {
  BMVert *verts[4];
  /* For hull frames, whether each vertex is detached or not */
  bool inside_hull[4];
  /* Whether any part of the frame (corner or edge) is detached */
  bool detached;
};

struct SkinOutput {
  BMesh *bm;
  SkinModifierData *smd;
  int mat_nr;
};

static void vert_face_normal_mark_set(BMVert *v)
{
  BMIter iter;
  BMFace *f;
  BM_ITER_ELEM (f, &iter, v, BM_FACES_OF_VERT) {
    f->no[0] = FLT_MAX;
  }
}

static void vert_face_normal_mark_update(BMVert *v)
{
  BMIter iter;
  BMFace *f;
  BM_ITER_ELEM (f, &iter, v, BM_FACES_OF_VERT) {
    if (f->no[0] == FLT_MAX) {
      BM_face_normal_update(f);
    }
  }
}

/**
 * Recalculate the normals of all faces connected to `verts`.
 */
static void vert_array_face_normal_update(BMVert **verts, int verts_len)
{
  for (int i = 0; i < verts_len; i++) {
    vert_face_normal_mark_set(verts[i]);
  }

  for (int i = 0; i < verts_len; i++) {
    vert_face_normal_mark_update(verts[i]);
  }
}

#ifdef WITH_BULLET

/* Returns true if the frame is filled by precisely two faces (and
 * outputs those faces to fill_faces), otherwise returns false. */
static bool skin_frame_find_contained_faces(const Frame *frame, BMFace *fill_faces[2])
{
  BMEdge *diag;

  /* See if the frame is bisected by a diagonal edge */
  diag = BM_edge_exists(frame->verts[0], frame->verts[2]);
  if (!diag) {
    diag = BM_edge_exists(frame->verts[1], frame->verts[3]);
  }

  if (diag) {
    return BM_edge_face_pair(diag, &fill_faces[0], &fill_faces[1]);
  }

  return false;
}

#endif

/* Returns true if hull is successfully built, false otherwise */
static bool build_hull(SkinOutput *so, Frame **frames, int totframe)
{
#ifdef WITH_BULLET
  BMesh *bm = so->bm;
  BMOperator op;
  BMIter iter;
  BMOIter oiter;
  BMVert *v;
  BMFace *f;
  BMEdge *e;
  int i, j;

  BM_mesh_elem_hflag_disable_all(bm, BM_VERT, BM_ELEM_TAG, false);

  for (i = 0; i < totframe; i++) {
    for (j = 0; j < 4; j++) {
      BM_elem_flag_enable(frames[i]->verts[j], BM_ELEM_TAG);
    }
  }

  /* Deselect all faces so that only new hull output faces are
   * selected after the operator is run */
  BM_mesh_elem_hflag_disable_all(bm, BM_ALL_NOLOOP, BM_ELEM_SELECT, false);

  BMO_op_initf(
      bm, &op, (BMO_FLAG_DEFAULTS & ~BMO_FLAG_RESPECT_HIDE), "convex_hull input=%hv", BM_ELEM_TAG);
  BMO_op_exec(bm, &op);

  if (BMO_error_occurred_at_level(bm, BMO_ERROR_CANCEL)) {
    BMO_op_finish(bm, &op);
    return false;
  }

  /* Apply face attributes to hull output */
  BMO_ITER (f, &oiter, op.slots_out, "geom.out", BM_FACE) {
    BM_face_normal_update(f);
    if (so->smd->flag & MOD_SKIN_SMOOTH_SHADING) {
      BM_elem_flag_enable(f, BM_ELEM_SMOOTH);
    }
    f->mat_nr = so->mat_nr;
  }

  /* Mark interior frames */
  BMO_ITER (v, &oiter, op.slots_out, "geom_interior.out", BM_VERT) {
    for (i = 0; i < totframe; i++) {
      Frame *frame = frames[i];

      for (j = 0; j < 4; j++) {
        if (frame->verts[j] == v) {
          frame->inside_hull[j] = true;
          frame->detached = true;
          break;
        }
      }
    }
  }

  /* Also mark frames as interior if an edge is not in the hull */
  for (i = 0; i < totframe; i++) {
    Frame *frame = frames[i];

    if (!frame->detached && (!BM_edge_exists(frame->verts[0], frame->verts[1]) ||
                             !BM_edge_exists(frame->verts[1], frame->verts[2]) ||
                             !BM_edge_exists(frame->verts[2], frame->verts[3]) ||
                             !BM_edge_exists(frame->verts[3], frame->verts[0])))
    {
      frame->detached = true;
    }
  }

  /* Remove triangles that would fill the original frames -- skip if
   * frame is partially detached */
  BM_mesh_elem_hflag_disable_all(bm, BM_ALL_NOLOOP, BM_ELEM_TAG, false);
  for (i = 0; i < totframe; i++) {
    Frame *frame = frames[i];
    if (!frame->detached) {
      BMFace *fill_faces[2];

      /* Check if the frame is filled by precisely two
       * triangles. If so, delete the triangles and their shared
       * edge. Otherwise, give up and mark the frame as
       * detached. */
      if (skin_frame_find_contained_faces(frame, fill_faces)) {
        BM_elem_flag_enable(fill_faces[0], BM_ELEM_TAG);
        BM_elem_flag_enable(fill_faces[1], BM_ELEM_TAG);
      }
      else {
        frame->detached = true;
      }
    }
  }

  /* Check if removing triangles above will create wire triangles,
   * mark them too */
  BMO_ITER (e, &oiter, op.slots_out, "geom.out", BM_EDGE) {
    bool is_wire = true;
    BM_ITER_ELEM (f, &iter, e, BM_FACES_OF_EDGE) {
      if (!BM_elem_flag_test(f, BM_ELEM_TAG)) {
        is_wire = false;
        break;
      }
    }
    if (is_wire) {
      BM_elem_flag_enable(e, BM_ELEM_TAG);
    }
  }

  BMO_op_finish(bm, &op);

  BM_mesh_delete_hflag_tagged(bm, BM_ELEM_TAG, BM_EDGE | BM_FACE);

  return true;
#else
  UNUSED_VARS(so, frames, totframe);
  return false;
#endif
}

static Vector<Frame *> collect_hull_frames(const int v,
                                           const Span<SkinNode> nodes,
                                           MutableSpan<Frame> frames,
                                           const GroupedSpan<int> emap,
                                           const Span<int2> edges)
{
  Vector<Frame *> hull_frames;
  for (const int e : emap[v]) {
    const int other = bke::mesh::edge_other_vert(edges[e], v);
    /* Can't have adjacent branch nodes yet */
    if (nodes[other].frames_num) {
      hull_frames.append(&frames[other * 2]);
    }
  }
  return hull_frames;
}

/* Take a Mesh and subdivide its edges to keep skin nodes
 * reasonably close. */
static Mesh *subdivide_base(const Mesh *orig)
{
  const bke::AttributeAccessor orig_attributes = orig->attributes();
  const VArraySpan<float2> orig_radius = *orig_attributes.lookup_or_default<float2>(
      "skin_modifier_radius", bke::AttrDomain::Point, float2(0.25f));
  const VArraySpan<bool> orig_loose = *orig_attributes.lookup_or_default<bool>(
      "skin_modifier_loose", bke::AttrDomain::Point, false);
  const Array<uint8_t> loose{Span<bool>(orig_loose)};
  const Span<float3> orig_positions = orig->vert_positions();
  const Span<int2> orig_edges = orig->edges();
  const Span<MDeformVert> orig_dverts = orig->deform_verts();
  const int orig_verts_num = orig->verts_num;

  Array<int> subdivisions(orig->edges_num);
  const int new_num = bld_skin_count_subdivisions(BLOOD_V3(orig_positions),
                                                  BLOOD_RADIUS(orig_radius),
                                                  BLOOD_SPAN(loose),
                                                  BLOOD_EDGES(orig_edges),
                                                  BLOOD_SPAN(subdivisions));

  Mesh *result = BKE_mesh_new_nomain_from_template(
      orig, orig_verts_num + new_num, orig->edges_num + new_num, 0, 0);

  MutableSpan<float3> positions = result->vert_positions_for_write();
  MutableSpan<int2> edges = result->edges_for_write();
  bke::SpanAttributeWriter<float2> radius =
      result->attributes_for_write().ensure_for_write_span<float2>("skin_modifier_radius",
                                                                   bke::AttrDomain::Point);
  MutableSpan<MDeformVert> dverts;
  if (!orig_dverts.is_empty()) {
    dverts = result->deform_verts_for_write();
  }

  bke::LegacyMeshInterpolator vert_interp(*orig, *result, bke::AttrDomain::Point);
  vert_interp.copy(0, 0, orig_verts_num);

  Array<float> factors(new_num);
  bld_skin_subdivide(BLOOD_EDGES(orig_edges),
                     BLOOD_SPAN(subdivisions),
                     BLOOD_RADIUS(orig_radius),
                     BLOOD_V3(positions),
                     reinterpret_cast<blender_mod_math_V2 *>(radius.span.data()),
                     size_t(radius.span.size()),
                     BLOOD_EDGES(edges),
                     BLOOD_SPAN(factors));
  radius.finish();

  if (!orig_dverts.is_empty()) {
    int new_vert = 0;
    for (const int i : orig_edges.index_range()) {
      const MDeformVert &dv1 = orig_dverts[orig_edges[i][0]];
      const MDeformVert &dv2 = orig_dverts[orig_edges[i][1]];
      for ([[maybe_unused]] const int j : IndexRange(subdivisions[i])) {
        /* Only want vertex groups used by both vertices */
        for (const MDeformWeight &dw1 : Span(dv1.dw, dv1.totweight)) {
          for (const MDeformWeight &dw2 : Span(dv2.dw, dv2.totweight)) {
            if (dw1.def_nr == dw2.def_nr) {
              const float weight = math::interpolate(dw1.weight, dw2.weight, factors[new_vert]);
              if (weight > 0) {
                BKE_defvert_add_index_notest(
                    &dverts[orig_verts_num + new_vert], dw1.def_nr, weight);
              }
              break;
            }
          }
        }
        new_vert++;
      }
    }
  }

  return result;
}

/* Can be either quad or triangle */
static void add_poly(SkinOutput *so, BMVert *v1, BMVert *v2, BMVert *v3, BMVert *v4)
{
  BMVert *verts[4] = {v1, v2, v3, v4};
  BMFace *f;

  BLI_assert(!ELEM(v1, v2, v3, v4));
  BLI_assert(!ELEM(v2, v3, v4));
  BLI_assert(v3 != v4);
  BLI_assert(v1 && v2 && v3);

  f = BM_face_create_verts(so->bm, verts, v4 ? 4 : 3, nullptr, BM_CREATE_NO_DOUBLE, true);
  BM_face_normal_update(f);
  if (so->smd->flag & MOD_SKIN_SMOOTH_SHADING) {
    BM_elem_flag_enable(f, BM_ELEM_SMOOTH);
  }
  f->mat_nr = so->mat_nr;
}

static void output_frame_verts(BMesh *bm,
                               const Span<SkinNode> nodes,
                               const MDeformVert *input_dvert,
                               MutableSpan<Frame> frames)
{
  for (const int v : nodes.index_range()) {
    for (const int i : IndexRange(nodes[v].frames_num)) {
      const blender_skin_Frame &src = nodes[v].frames[i];
      for (const int j : IndexRange(4)) {
        if (src.merge_frame[j] != -1) {
          continue;
        }
        BMVert *vert = BM_vert_create(bm, &src.co[j].x, nullptr, BM_CREATE_NOP);
        frames[v * 2 + i].verts[j] = vert;
        if (input_dvert) {
          MDeformVert *dv = static_cast<MDeformVert *>(
              CustomData_bmesh_get(&bm->vdata, vert->head.data, CD_MDEFORMVERT));
          BLI_assert(dv->totweight == 0);
          BKE_defvert_copy(dv, &input_dvert[v]);
        }
      }
    }
  }
  /* Merged corners share the vertex of another frame. */
  for (const int v : nodes.index_range()) {
    for (const int i : IndexRange(nodes[v].frames_num)) {
      const blender_skin_Frame &src = nodes[v].frames[i];
      for (const int j : IndexRange(4)) {
        if (src.merge_frame[j] != -1) {
          frames[v * 2 + i].verts[j] = frames[src.merge_frame[j]].verts[src.merge_corner[j]];
        }
      }
    }
  }
}

/* Reduce the face down to 'n' corners by collapsing the edges;
 * returns the new face.
 *
 * The orig_verts should contain the vertices of 'f'
 */
static BMFace *collapse_face_corners(BMesh *bm, BMFace *f, int n, BMVert **orig_verts)
{
  int orig_len = f->len;

  BLI_assert(n >= 3);
  BLI_assert(f->len > n);
  if (f->len <= n) {
    return f;
  }

  /* Collapse shortest edge for now */
  while (f->len > n) {
    BMFace *vf;
    BMEdge *shortest_edge;
    BMVert *v_safe, *v_merge;
    BMOperator op;
    BMIter iter;
    int i;
    BMOpSlot *slot_targetmap;

    shortest_edge = BM_face_find_shortest_loop(f)->e;
    BMO_op_initf(bm, &op, (BMO_FLAG_DEFAULTS & ~BMO_FLAG_RESPECT_HIDE), "weld_verts");

    slot_targetmap = BMO_slot_get(op.slots_in, "targetmap");

    /* NOTE: could probably calculate merges in one go to be
     * faster */

    v_safe = shortest_edge->v1;
    v_merge = shortest_edge->v2;
    mid_v3_v3v3(v_safe->co, v_safe->co, v_merge->co);
    BMO_slot_map_elem_insert(&op, slot_targetmap, v_merge, v_safe);
    BMO_op_exec(bm, &op);
    BMO_op_finish(bm, &op);

    /* Find the new face */
    f = nullptr;
    BM_ITER_ELEM (vf, &iter, v_safe, BM_FACES_OF_VERT) {
      bool wrong_face = false;

      for (i = 0; i < orig_len; i++) {
        if (orig_verts[i] == v_merge) {
          orig_verts[i] = nullptr;
        }
        else if (orig_verts[i] && !BM_vert_in_face(orig_verts[i], vf)) {
          wrong_face = true;
          break;
        }
      }

      if (!wrong_face) {
        f = vf;
        break;
      }
    }

    BLI_assert(f);
  }

  return f;
}

/* Choose a good face to merge the frame with, used in case the frame
 * is completely inside the hull. */
static BMFace *skin_hole_target_face(BMesh *bm, const Frame *frame)
{
  BMFace *f;
  BMIter iter;
  Vector<BMFace *> faces;
  Vector<float3> positions;
  Vector<int> offsets;
  offsets.append(0);
  BM_ITER_MESH (f, &iter, bm, BM_FACES_OF_MESH) {
    const BMLoop *l_first = BM_FACE_FIRST_LOOP(f);
    const BMLoop *l_iter = l_first;
    do {
      positions.append(l_iter->v->co);
    } while ((l_iter = l_iter->next) != l_first);
    faces.append(f);
    offsets.append(int(positions.size()));
  }
  float3 corners[4];
  for (const int i : IndexRange(4)) {
    corners[i] = frame->verts[i]->co;
  }
  const int target = bld_skin_target_face(
      blood_v3(corners), 4, BLOOD_V3(positions), BLOOD_SPAN(offsets));
  return target == -1 ? nullptr : faces[target];
}

static void skin_fix_hole_no_good_verts(BMesh *bm, Frame *frame, BMFace *split_face)
{
  BMFace *f;
  BMVert *verts[4];
  BMOIter oiter;
  BMOperator op;
  int i, best_order[4];
  BMOpSlot *slot_targetmap;

  BLI_assert(split_face->len >= 3);

  /* Extrude the split face */
  BM_mesh_elem_hflag_disable_all(bm, BM_FACE, BM_ELEM_TAG, false);
  BM_elem_flag_enable(split_face, BM_ELEM_TAG);
  BMO_op_initf(bm,
               &op,
               (BMO_FLAG_DEFAULTS & ~BMO_FLAG_RESPECT_HIDE),
               "extrude_discrete_faces faces=%hf",
               BM_ELEM_TAG);
  BMO_op_exec(bm, &op);

  /* Update split face (should only be one new face created
   * during extrusion) */
  split_face = nullptr;
  BMO_ITER (f, &oiter, op.slots_out, "faces.out", BM_FACE) {
    BLI_assert(!split_face);
    split_face = f;
  }

  BMO_op_finish(bm, &op);

  Vector<BMVert *> vert_buf;

  if (split_face->len == 3) {
    BMEdge *longest_edge;

    /* Need at least four ring edges, so subdivide longest edge if
     * face is a triangle */
    longest_edge = BM_face_find_longest_loop(split_face)->e;

    BM_mesh_elem_hflag_disable_all(bm, BM_EDGE, BM_ELEM_TAG, false);
    BM_elem_flag_enable(longest_edge, BM_ELEM_TAG);

    BMO_op_callf(bm,
                 BMO_FLAG_DEFAULTS,
                 "subdivide_edges edges=%he cuts=%i quad_corner_type=%i",
                 BM_ELEM_TAG,
                 1,
                 SUBD_CORNER_STRAIGHT_CUT);
  }
  else if (split_face->len > 4) {
    /* Maintain a dynamic vert array containing the split_face's
     * vertices, avoids frequent allocations in #collapse_face_corners(). */
    vert_buf.reinitialize(split_face->len);

    /* Get split face's verts */
    BM_iter_as_array(bm,
                     BM_VERTS_OF_FACE,
                     split_face,
                     reinterpret_cast<void **>(vert_buf.data()),
                     split_face->len);

    /* Earlier edge split operations may have turned some quads
     * into higher-degree faces */
    split_face = collapse_face_corners(bm, split_face, 4, vert_buf.data());
  }

  /* `split_face` should now be a quad. */
  BLI_assert(split_face->len == 4);

  /* Account for the highly unlikely case that it's not a quad. */
  if (split_face->len != 4) {
    /* Reuse `vert_buf` for updating normals. */
    vert_buf.reinitialize(split_face->len);
    BM_iter_as_array(bm,
                     BM_FACES_OF_VERT,
                     split_face,
                     reinterpret_cast<void **>(vert_buf.data()),
                     split_face->len);

    vert_array_face_normal_update(vert_buf.data(), split_face->len);
    return;
  }

  /* Get split face's verts */
  // BM_iter_as_array(bm, BM_VERTS_OF_FACE, split_face, (void **)verts, 4);
  BM_face_as_array_vert_quad(split_face, verts);
  float3 from[4], to[4];
  for (i = 0; i < 4; i++) {
    from[i] = verts[i]->co;
    to[i] = frame->verts[i]->co;
  }
  bld_skin_bridge_order(blood_v3(from), 4, blood_v3(to), 4, best_order, 4);

  /* Delete split face and merge */
  BM_face_kill(bm, split_face);
  BMO_op_init(bm, &op, (BMO_FLAG_DEFAULTS & ~BMO_FLAG_RESPECT_HIDE), "weld_verts");
  slot_targetmap = BMO_slot_get(op.slots_in, "targetmap");
  for (i = 0; i < 4; i++) {
    BMO_slot_map_elem_insert(&op, slot_targetmap, verts[i], frame->verts[best_order[i]]);
  }
  BMO_op_exec(bm, &op);
  BMO_op_finish(bm, &op);

  vert_array_face_normal_update(frame->verts, 4);
}

/* If the frame has some vertices that are inside the hull (detached)
 * and some attached, duplicate the attached vertices and take the
 * whole frame off the hull. */
static void skin_hole_detach_partially_attached_frame(BMesh *bm, Frame *frame)
{
  int i, attached[4], totattached = 0;

  /* Get/count attached frame corners */
  for (i = 0; i < 4; i++) {
    if (!frame->inside_hull[i]) {
      attached[totattached++] = i;
    }
  }

  /* Detach everything */
  for (i = 0; i < totattached; i++) {
    BMVert **av = &frame->verts[attached[i]];
    (*av) = BM_vert_create(bm, (*av)->co, *av, BM_CREATE_NOP);
  }
}

static void hull_merge_triangles(SkinOutput *so, const SkinModifierData *smd)
{
  BMIter iter;
  BMEdge *e;

  /* Edges may be tagged by earlier operations,
   * clear them as tagged edges are deleted, see: #165789. */
  BM_mesh_elem_hflag_disable_all(so->bm, BM_EDGE | BM_FACE, BM_ELEM_TAG, false);

  struct Candidate {
    BMEdge *edge;
    BMVert *quad[4];
  };
  Vector<Candidate> candidates;
  Vector<blender_skin_TrianglePair> pairs;
  BM_ITER_MESH (e, &iter, so->bm, BM_EDGES_OF_MESH) {
    BMFace *adj[2];

    /* Only care if the edge is used by exactly two triangles */
    if (!BM_edge_face_pair(e, &adj[0], &adj[1]) || adj[0]->len != 3 || adj[1]->len != 3) {
      continue;
    }
    BLI_assert(BM_face_is_normal_valid(adj[0]));
    BLI_assert(BM_face_is_normal_valid(adj[1]));
    BMVert *tri[2][3];
    BM_face_as_array_vert_tri(adj[0], tri[0]);
    BM_face_as_array_vert_tri(adj[1], tri[1]);
    blender_skin_TrianglePair pair = {};
    for (const int i : IndexRange(6)) {
      BMVert *v = tri[i / 3][i % 3];
      pair.verts[i] = uint64_t(v);
      copy_v3_v3(&pair.co[i].x, v->co);
    }
    copy_v3_v3(&pair.normal1.x, adj[0]->no);
    copy_v3_v3(&pair.normal2.x, adj[1]->no);
    pair.edge[0] = uint64_t(e->v1);
    pair.edge[1] = uint64_t(e->v2);
    candidates.append({e, {}});
    pairs.append(pair);
  }

  const Span<blender_skin_TrianglePair> pairs_span = pairs;
  Array<blender_skin_PairScore> scores(pairs.size(), blender_skin_PairScore{});
  bld_skin_score_pairs(BLOOD_SPAN(pairs_span), smd->symmetry_axes, BLOOD_SPAN(scores));

  HeapSimple *heap = BLI_heapsimple_new();
  for (const int i : candidates.index_range()) {
    if (scores[i].valid) {
      for (const int j : IndexRange(4)) {
        candidates[i].quad[j] = reinterpret_cast<BMVert *>(pairs[i].verts[scores[i].quad[j]]);
      }
      BLI_heapsimple_insert(heap, -scores[i].score, &candidates[i]);
    }
  }

  while (!BLI_heapsimple_is_empty(heap)) {
    BMFace *adj[2];
    const Candidate &candidate = *static_cast<Candidate *>(BLI_heapsimple_pop_min(heap));

    if (BM_edge_face_pair(candidate.edge, &adj[0], &adj[1])) {
      /* If both triangles still free, and if they don't already
       * share a border with another face, output as a quad */
      if (!BM_elem_flag_test(adj[0], BM_ELEM_TAG) && !BM_elem_flag_test(adj[1], BM_ELEM_TAG) &&
          !BM_face_share_face_check(adj[0], adj[1]))
      {
        add_poly(so, UNPACK4(candidate.quad));
        BM_elem_flag_enable(adj[0], BM_ELEM_TAG);
        BM_elem_flag_enable(adj[1], BM_ELEM_TAG);
        BM_elem_flag_enable(candidate.edge, BM_ELEM_TAG);
      }
    }
  }

  BLI_heapsimple_free(heap, nullptr);

  BM_mesh_delete_hflag_tagged(so->bm, BM_ELEM_TAG, BM_EDGE | BM_FACE);
}

static void skin_fix_hull_topology(BMesh *bm, MutableSpan<Frame> frames)
{
  for (Frame &frame : frames) {
    if (!frame.detached) {
      continue;
    }
    skin_hole_detach_partially_attached_frame(bm, &frame);
    if (BMFace *target_face = skin_hole_target_face(bm, &frame)) {
      skin_fix_hole_no_good_verts(bm, &frame, target_face);
    }
  }
}

static void skin_smooth_hulls(BMesh *bm, const Span<Frame> frames, const float smoothing)
{
  if (smoothing == 0.0f) {
    return;
  }

  BMIter iter, eiter;
  BMVert *v;
  BMEdge *e;
  BM_mesh_elem_index_ensure(bm, BM_VERT);
  Array<float3> positions(bm->totvert);
  Array<uint8_t> is_frame(bm->totvert, 0);
  Array<int> offsets(bm->totvert + 1);
  Vector<int> neighbors;
  int i;
  BM_ITER_MESH_INDEX (v, &iter, bm, BM_VERTS_OF_MESH, i) {
    positions[i] = v->co;
    offsets[i] = int(neighbors.size());
    BM_ITER_ELEM (e, &eiter, v, BM_EDGES_OF_VERT) {
      neighbors.append(BM_elem_index_get(BM_edge_other_vert(e, v)));
    }
  }
  offsets.last() = int(neighbors.size());
  for (const Frame &frame : frames) {
    for (const BMVert *vert : frame.verts) {
      if (vert) {
        is_frame[BM_elem_index_get(vert)] = 1;
      }
    }
  }

  Array<float3> smoothed(bm->totvert);
  bld_skin_smooth(BLOOD_V3(positions),
                  BLOOD_SPAN(is_frame),
                  BLOOD_SPAN(offsets),
                  BLOOD_SPAN(neighbors),
                  smoothing,
                  BLOOD_V3(smoothed));
  BM_ITER_MESH_INDEX (v, &iter, bm, BM_VERTS_OF_MESH, i) {
    copy_v3_v3(v->co, smoothed[i]);
  }

  BMFace *f;
  BM_ITER_MESH (f, &iter, bm, BM_FACES_OF_MESH) {
    BM_face_normal_update(f);
  }
}

/* Closes the ends, and connects all neighboring frames. */
static void skin_output_quads(SkinOutput *so,
                              const Span<SkinNode> nodes,
                              const Span<Frame> frames,
                              const Span<int2> edges)
{
  Array<float3> positions(frames.size() * 4, float3(0.0f));
  for (const int i : positions.index_range()) {
    if (const BMVert *vert = frames[i / 4].verts[i % 4]) {
      positions[i] = vert->co;
    }
  }
  Array<blender_skin_Quad> quads(nodes.size() * 6 + edges.size() * 4, blender_skin_Quad{});
  const int64_t quads_num = int64_t(bld_skin_output_quads(
      BLOOD_SPAN(nodes), BLOOD_EDGES(edges), BLOOD_V3(positions), BLOOD_SPAN(quads)));
  for (const blender_skin_Quad &quad : quads.as_span().take_front(quads_num)) {
    BMVert *verts[4];
    for (const int i : IndexRange(4)) {
      verts[i] = frames[quad.corners[i] / 4].verts[quad.corners[i] % 4];
    }
    add_poly(so, UNPACK4(verts));
  }
}

enum eSkinErrorFlag {
  SKIN_ERROR_NO_VALID_ROOT = (1 << 0),
  SKIN_ERROR_HULL = (1 << 1),
};
ENUM_OPERATORS(eSkinErrorFlag);

static BMesh *build_skin(const Span<SkinNode> nodes,
                         const GroupedSpan<int> emap,
                         const Span<int2> edges,
                         const MDeformVert *input_dvert,
                         SkinModifierData *smd,
                         eSkinErrorFlag *r_error)
{
  SkinOutput so;

  so.smd = smd;
  BMeshCreateParams create_params{};
  create_params.use_toolflags = true;
  so.bm = BM_mesh_create(&bm_mesh_allocsize_default, &create_params);
  so.mat_nr = 0;

  /* BMESH_TODO: bumping up the stack level (see MOD_array.cc) */
  BM_mesh_elem_toolflags_ensure(so.bm);
  BMO_push(so.bm, nullptr);
  bmesh_edit_begin(so.bm, BMOpTypeFlag(0));

  if (input_dvert) {
    BM_data_layer_add(so.bm, &so.bm->vdata, CD_MDEFORMVERT);
  }

  Array<Frame> frames(nodes.size() * 2, Frame{});
  output_frame_verts(so.bm, nodes, input_dvert, frames);

  for (const int v : nodes.index_range()) {
    if (!nodes[v].frames_num) {
      Vector<Frame *> hull_frames = collect_hull_frames(v, nodes, frames, emap, edges);
      if (!build_hull(&so, hull_frames.data(), int(hull_frames.size()))) {
        *r_error |= SKIN_ERROR_HULL;
      }
    }
  }

  /* Merge triangles here in the hope of providing better target
   * faces for skin_fix_hull_topology() to connect to */
  hull_merge_triangles(&so, smd);

  /* Using convex hulls may not generate a nice manifold mesh. Two
   * problems can occur: an input frame's edges may be inside the
   * hull, and/or an input frame's vertices may be inside the hull.
   *
   * General fix to produce manifold mesh: for any frame that is
   * partially detached, first detach it fully, then find a suitable
   * existing face to merge with. (Note that we do this after
   * creating all hull faces, but before creating any other
   * faces).
   */
  skin_fix_hull_topology(so.bm, frames);

  skin_smooth_hulls(so.bm, frames, smd->branch_smoothing);

  skin_output_quads(&so, nodes, frames, edges);
  hull_merge_triangles(&so, smd);

  bmesh_edit_end(so.bm, BMOpTypeFlag(0));
  BMO_pop(so.bm);

  return so.bm;
}

static void skin_set_orig_indices(Mesh *mesh)
{
  int *orig = static_cast<int *>(
      CustomData_add_layer(&mesh->face_data, CD_ORIGINDEX, CD_CONSTRUCT, mesh->faces_num));
  std::fill_n(orig, mesh->faces_num, ORIGINDEX_NONE);
}

/*
 * 0) Subdivide edges (in caller)
 * 1) Generate good edge matrices (uses root nodes)
 * 2) Generate node frames
 * 3) Output vertices and polygons from frames, connections, and hulls
 */
static Mesh *base_skin(Mesh *origmesh, SkinModifierData *smd, eSkinErrorFlag *r_error)
{
  const bke::AttributeAccessor attributes = origmesh->attributes();
  const VArraySpan<float2> radius = *attributes.lookup_or_default<float2>(
      "skin_modifier_radius", bke::AttrDomain::Point, float2(0.25f));
  const VArraySpan<bool> is_root = *attributes.lookup_or_default<bool>(
      "skin_modifier_root", bke::AttrDomain::Point, false);
  const Array<uint8_t> roots{Span<bool>(is_root)};
  const Span<float3> positions = origmesh->vert_positions();
  const Span<int2> edges = origmesh->edges();

  Array<int> map_offsets;
  Array<int> map_indices;
  const GroupedSpan<int> vert_to_edge = bke::mesh::build_vert_to_edge_map(
      edges, origmesh->verts_num, map_offsets, map_indices);

  Array<SkinNode> nodes(origmesh->verts_num, SkinNode{});
  if (!bld_skin_build_nodes(BLOOD_V3(positions),
                            BLOOD_RADIUS(radius),
                            BLOOD_SPAN(roots),
                            BLOOD_EDGES(edges),
                            BLOOD_SPAN(map_offsets),
                            BLOOD_SPAN(map_indices),
                            BLOOD_SPAN(nodes)))
  {
    *r_error |= SKIN_ERROR_NO_VALID_ROOT;
  }

  BMesh *bm = build_skin(
      nodes, vert_to_edge, edges, origmesh->deform_verts().data(), smd, r_error);
  Mesh *result = BKE_mesh_from_bmesh_for_eval_nomain(bm, nullptr, origmesh);
  BM_mesh_free(bm);

  skin_set_orig_indices(result);

  return result;
}

static Mesh *final_skin(SkinModifierData *smd, Mesh *mesh, eSkinErrorFlag *r_error)
{
  Mesh *result;

  /* Skin vertex radius attribute is required. */
  if (!mesh->attributes().contains("skin_modifier_radius")) {
    return mesh;
  }

  mesh = subdivide_base(mesh);
  result = base_skin(mesh, smd, r_error);

  BKE_id_free(nullptr, mesh);
  return result;
}

static ModifierData *new_data()
{
  SkinModifierData *smd = MEM_new<SkinModifierData>(__func__);

  /* Enable in editmode by default. */
  smd->modifier.mode |= eModifierMode_Editmode;
  return &smd->modifier;
}

static Mesh *modify_mesh(ModifierData *md, const ModifierEvalContext *ctx, Mesh *mesh)
{
  eSkinErrorFlag error = eSkinErrorFlag(0);
  Mesh *result = final_skin(reinterpret_cast<SkinModifierData *>(md), mesh, &error);

  if (error & SKIN_ERROR_NO_VALID_ROOT) {
    error &= ~SKIN_ERROR_NO_VALID_ROOT;
    BKE_modifier_set_error(
        ctx->object,
        md,
        "No valid root vertex found (you need one per mesh island you want to skin)");
  }
  if (error & SKIN_ERROR_HULL) {
    error &= ~SKIN_ERROR_HULL;
    BKE_modifier_set_error(ctx->object, md, "Hull error");
  }
  BLI_assert(error == 0);

  if (result == nullptr) {
    return mesh;
  }
  return result;
}

static void required_data_mask(ModifierData * /*md*/, CustomData_MeshMasks *r_cddata_masks)
{
  r_cddata_masks->vmask |= CD_MASK_MDEFORMVERT;
}

static void panel_draw(const bContext * /*C*/, Panel *panel)
{
  ui::Layout &layout = *panel->layout;
  const ui::eUI_Item_Flag toggles_flag = ui::ITEM_R_TOGGLE | ui::ITEM_R_FORCE_BLANK_DECORATE;

  PointerRNA ob_ptr;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, &ob_ptr);

  PointerRNA op_ptr;

  layout.use_property_split_set(true);

  layout.prop(ptr, "branch_smoothing", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  ui::Layout *row = &layout.row(true, IFACE_("Symmetry"));
  row->prop(ptr, "use_x_symmetry", toggles_flag, std::nullopt, ICON_NONE);
  row->prop(ptr, "use_y_symmetry", toggles_flag, std::nullopt, ICON_NONE);
  row->prop(ptr, "use_z_symmetry", toggles_flag, std::nullopt, ICON_NONE);

  layout.prop(ptr, "use_smooth_shade", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  row = &layout.row(false);
  row->op("OBJECT_OT_skin_armature_create", IFACE_("Create Armature"), ICON_NONE);
  row->op("MESH_OT_customdata_skin_add", std::nullopt, ICON_NONE);

  row = &layout.row(false);
  op_ptr = row->op("OBJECT_OT_skin_loose_mark_clear",
                   IFACE_("Mark Loose"),
                   ICON_NONE,
                   wm::OpCallContext::ExecDefault,
                   UI_ITEM_NONE);
  RNA_enum_set(&op_ptr, "action", 0); /* SKIN_LOOSE_MARK */
  op_ptr = row->op("OBJECT_OT_skin_loose_mark_clear",
                   IFACE_("Clear Loose"),
                   ICON_NONE,
                   wm::OpCallContext::ExecDefault,
                   UI_ITEM_NONE);
  RNA_enum_set(&op_ptr, "action", 1); /* SKIN_LOOSE_CLEAR */

  layout.op("OBJECT_OT_skin_root_mark", IFACE_("Mark Root"), ICON_NONE);
  layout.op("OBJECT_OT_skin_radii_equalize", IFACE_("Equalize Radii"), ICON_NONE);

  modifier_error_message_draw(layout, ptr);
}

static void panel_register(ARegionType *region_type)
{
  modifier_panel_register(region_type, eModifierType_Skin, panel_draw);
}

ModifierTypeInfo modifierType_Skin = {
    /*idname*/ "Skin",
    /*name*/ N_("Skin"),
    /*struct_name*/ "SkinModifierData",
    /*struct_size*/ sizeof(SkinModifierData),
    /*srna*/ &RNA_SkinModifier,
    /*type*/ ModifierTypeType::Constructive,
    /*flags*/ eModifierTypeFlag_AcceptsMesh | eModifierTypeFlag_SupportsEditmode,
    /*icon*/ ICON_MOD_SKIN,

    /*new_data*/ new_data,
    /*copy_data*/ BKE_modifier_copy_data_default<SkinModifierData>,
    /*free_data*/ BKE_modifier_free_data_default<SkinModifierData>,

    /*deform_verts*/ nullptr,
    /*deform_matrices*/ nullptr,
    /*deform_verts_EM*/ nullptr,
    /*deform_matrices_EM*/ nullptr,
    /*modify_mesh*/ modify_mesh,
    /*modify_geometry_set*/ nullptr,

    /*required_data_mask*/ required_data_mask,
    /*is_disabled*/ nullptr,
    /*update_depsgraph*/ nullptr,
    /*depends_on_time*/ nullptr,
    /*depends_on_normals*/ nullptr,
    /*foreach_ID_link*/ nullptr,
    /*foreach_tex_link*/ nullptr,
    /*free_runtime_data*/ nullptr,
    /*panel_register*/ panel_register,
    /*blend_write*/ nullptr,
    /*blend_read*/ nullptr,
    /*foreach_cache*/ nullptr,
    /*foreach_working_space_color*/ nullptr,
};

/** \} */

}  // namespace blender
