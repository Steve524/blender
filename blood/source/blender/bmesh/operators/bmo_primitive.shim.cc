/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `bmo_primitive.blood`. Adds the shapes to the mesh. */

#include "MEM_guardedalloc.h"

#include "BLI_array.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_rotation_c.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_vector.hh"

#include "BKE_customdata.hh"

#include "bmesh.hh"
#include "intern/bmesh_operators_private.hh"

#include "blender_blood.h"

namespace blender {

using BloodVec = blender_vec3_V3;
using BloodMat = blender_vec3_M4;
using BloodVec2 = blender_bmo_primitive_Vec2;
using BloodFace = blender_bmo_primitive_Face;

static_assert(QUADSPHERE_METHOD_EQUI_ANGULAR_EVEN_AREA == 0 && QUADSPHERE_METHOD_EQUI_ANGULAR == 1);

#define VERT_MARK 1

#define EDGE_ORIG 1
#define EDGE_MARK 2

#define FACE_MARK 1
#define FACE_NEW 2

static BloodVec *ptr(MutableSpan<float3> v)
{
  return reinterpret_cast<BloodVec *>(v.data());
}

static BloodVec2 *ptr(MutableSpan<float2> v)
{
  return reinterpret_cast<BloodVec2 *>(v.data());
}

static const BloodMat *ptr(const float mat[4][4])
{
  return reinterpret_cast<const BloodMat *>(mat);
}

/* The offset of the UV layer, or -1 if there should be no UVs. */
static int get_uv_offset(BMesh *bm, BMOperator *op)
{
  return BMO_slot_bool_get(op->slots_in, "calc_uvs") ?
             CustomData_get_offset(&bm->ldata, CD_PROP_FLOAT2) :
             -1;
}

static BMVert *add_vert(BMesh *bm, const float3 &co)
{
  BMVert *v = BM_vert_create(bm, co, nullptr, BM_CREATE_NOP);
  BMO_vert_flag_enable(bm, v, VERT_MARK);
  return v;
}

static void transform_marked_verts(BMesh *bm, const float mat[4][4])
{
  BMIter iter;
  BMVert *v;
  BM_ITER_MESH (v, &iter, bm, BM_VERTS_OF_MESH) {
    if (BMO_vert_flag_test(bm, v, VERT_MARK)) {
      mul_m4_v3(mat, v->co);
    }
  }
}

static void set_uvs(BMFace *f, const float2 *uvs, const int cd_loop_uv_offset)
{
  BMLoop *l = BM_FACE_FIRST_LOOP(f);
  for (int i = 0; i < f->len; i++, l = l->next) {
    copy_v2_v2(BM_ELEM_CD_GET_FLOAT_P(l, cd_loop_uv_offset), uvs[i]);
  }
}

/* The corners of all faces with a flag, in order of the faces in the mesh. */
struct FlaggedFaces {
  Vector<BMFace *> faces;
  Vector<int> offsets = {0};
  Array<float3> coords;
  Array<float2> uvs;
  int cd_loop_uv_offset;

  FlaggedFaces(BMesh *bm,
               const short oflag,
               const int cd_loop_uv_offset,
               const bool use_coords = true)
      : cd_loop_uv_offset(cd_loop_uv_offset)
  {
    BLI_assert(cd_loop_uv_offset != -1); /* caller is responsible for giving us UVs */
    faces.reserve(bm->totface);
    offsets.reserve(bm->totface + 1);
    coords.reinitialize(use_coords ? bm->totloop : 0);
    BMIter iter;
    BMFace *f;
    int corner = 0;
    BM_ITER_MESH (f, &iter, bm, BM_FACES_OF_MESH) {
      if (BMO_face_flag_test(bm, f, oflag)) {
        if (use_coords) {
          const BMLoop *l = BM_FACE_FIRST_LOOP(f);
          for (int i = 0; i < f->len; i++, l = l->next) {
            copy_v3_v3(coords[corner + i], l->v->co);
          }
        }
        corner += f->len;
        faces.append(f);
        offsets.append(corner);
      }
    }
    uvs.reinitialize(corner);
  }

  void write_uvs() const
  {
    for (const int i : faces.index_range()) {
      set_uvs(faces[i], uvs.data() + offsets[i], cd_loop_uv_offset);
    }
  }
};

/* Adds quads and triangles, with the edges they need. */
static BMFace *add_face(BMesh *bm, const Span<BMVert *> verts, const BloodFace &face)
{
  return BM_face_create_quad_tri(bm,
                                 verts[face.v[0]],
                                 verts[face.v[1]],
                                 verts[face.v[2]],
                                 face.v[3] == -1 ? nullptr : verts[face.v[3]],
                                 nullptr,
                                 BM_CREATE_NOP);
}

void bmo_create_grid_exec(BMesh *bm, BMOperator *op)
{
  BMOpSlot *slot_verts_out = BMO_slot_get(op->slots_out, "verts.out");

  const float size = BMO_slot_float_get(op->slots_in, "size");
  const uint xtot = max_ii(1, BMO_slot_int_get(op->slots_in, "x_segments"));
  const uint ytot = max_ii(1, BMO_slot_int_get(op->slots_in, "y_segments"));
  const int cd_loop_uv_offset = get_uv_offset(bm, op);
  float mat[4][4];
  BMO_slot_mat4_get(op->slots_in, "matrix", mat);

  Array<float3> coords((xtot + 1) * (ytot + 1));
  Array<BloodFace> faces(xtot * ytot);
  bld_bmo_primitive_grid(
      xtot, ytot, size, ptr(mat), ptr(coords), coords.size(), faces.data(), faces.size());

  BMO_slot_buffer_alloc(op, op->slots_out, "verts.out", coords.size());
  MutableSpan<BMVert *> verts(reinterpret_cast<BMVert **>(slot_verts_out->data.buf),
                              coords.size());
  for (const int i : coords.index_range()) {
    verts[i] = add_vert(bm, coords[i]);
  }
  for (const BloodFace &face : faces) {
    BMFace *f = add_face(bm, verts, face);
    if (cd_loop_uv_offset != -1) {
      BMO_face_flag_enable(bm, f, FACE_MARK);
    }
  }
  if (cd_loop_uv_offset != -1) {
    BM_mesh_calc_uvs_grid(bm, xtot, ytot, FACE_MARK, cd_loop_uv_offset);
  }
}

void BM_mesh_calc_uvs_grid(BMesh *bm,
                           const uint x_segments,
                           const uint y_segments,
                           const short oflag,
                           const int cd_loop_uv_offset)
{
  FlaggedFaces data(bm, oflag, cd_loop_uv_offset, false);
  bld_bmo_primitive_grid_uvs(x_segments,
                             y_segments,
                             data.offsets.data(),
                             data.offsets.size(),
                             ptr(data.uvs),
                             data.uvs.size());
  data.write_uvs();
}

void bmo_create_quadsphere_exec(BMesh *bm, BMOperator *op)
{
  BMOpSlot *slot_verts_out = BMO_slot_get(op->slots_out, "verts.out");

  const float radius = BMO_slot_float_get(op->slots_in, "radius");
  /* Quads along each cube edge. */
  const int seg = max_ii(1, BMO_slot_int_get(op->slots_in, "segments"));
  const int cd_loop_uv_offset = get_uv_offset(bm, op);
  float mat[4][4];
  BMO_slot_mat4_get(op->slots_in, "matrix", mat);

  /* The first and last layers of vertices are full, those between are a ring. */
  Array<float3> coords((seg + 1) * (seg + 1) * 2 + seg * 4 * (seg - 1));
  Array<BloodFace> faces(seg * seg * 6);
  Array<float2> uvs(cd_loop_uv_offset != -1 ? faces.size() * 4 : 0);
  bld_bmo_primitive_quadsphere(seg,
                               BMO_slot_int_get(op->slots_in, "method"),
                               radius,
                               ptr(mat),
                               ptr(coords),
                               coords.size(),
                               faces.data(),
                               faces.size(),
                               ptr(uvs),
                               uvs.size());

  BMO_slot_buffer_alloc(op, op->slots_out, "verts.out", coords.size());
  MutableSpan<BMVert *> verts(reinterpret_cast<BMVert **>(slot_verts_out->data.buf),
                              coords.size());
  for (const int i : coords.index_range()) {
    verts[i] = BM_vert_create(bm, coords[i], nullptr, BM_CREATE_NOP);
  }
  for (const int i : faces.index_range()) {
    BMFace *f = add_face(bm, verts, faces[i]);
    if (cd_loop_uv_offset != -1) {
      set_uvs(f, &uvs[i * 4], cd_loop_uv_offset);
    }
  }
}

void bmo_create_uvsphere_exec(BMesh *bm, BMOperator *op)
{
  const float radius = BMO_slot_float_get(op->slots_in, "radius");
  /* Prevent zero U/V (crashes). If default permanents were supported 3 would make more sense. */
  const int seg = std::max(1, BMO_slot_int_get(op->slots_in, "u_segments"));
  const int tot = std::max(1, BMO_slot_int_get(op->slots_in, "v_segments"));
  const int cd_loop_uv_offset = get_uv_offset(bm, op);
  float mat[4][4];
  BMO_slot_mat4_get(op->slots_in, "matrix", mat);

  /* One segment first. Going in this direction, then edge extruding, makes normals face outward */
  Array<float3> profile(tot + 1);
  bld_bmo_primitive_uvsphere_profile(radius, ptr(profile), profile.size());
  BMVert *preveve = nullptr;
  for (const float3 &co : profile) {
    BMVert *eve = add_vert(bm, co);
    if (preveve) {
      BMEdge *e = BM_edge_create(bm, preveve, eve, nullptr, BM_CREATE_NOP);
      BMO_edge_flag_enable(bm, e, EDGE_ORIG);
    }
    preveve = eve;
  }

  /* extrude and rotate; negative phi to make normals face outward */
  const float axis[3] = {0, 0, 1};
  float cmat[3][3];
  axis_angle_to_mat3(cmat, axis, -(M_PI * 2) / seg);

  BMOperator bmop, prevop;
  for (int a = 0; a < seg; a++) {
    if (a) {
      BMO_op_initf(bm, &bmop, op->flag, "extrude_edge_only edges=%S", &prevop, "geom.out");
      BMO_op_exec(bm, &bmop);
      BMO_op_finish(bm, &prevop);
    }
    else {
      BMO_op_initf(bm, &bmop, op->flag, "extrude_edge_only edges=%fe", EDGE_ORIG);
      BMO_op_exec(bm, &bmop);
    }

    BMO_slot_buffer_flag_enable(bm, bmop.slots_out, "geom.out", BM_VERT, VERT_MARK);
    BMO_op_callf(bm,
                 op->flag,
                 "rotate cent=%v matrix=%m3 verts=%S",
                 &profile.last().x,
                 cmat,
                 &bmop,
                 "geom.out");

    prevop = bmop;
  }
  BMO_op_finish(bm, &bmop);

  const float merge_distance = bld_bmo_primitive_uvsphere_merge_distance(
      radius, tot, reinterpret_cast<const blender_rotation_M3 *>(cmat));
  BMO_op_callf(bm, op->flag, "remove_doubles verts=%fv dist=%f", VERT_MARK, merge_distance);

  if (cd_loop_uv_offset != -1) {
    /* We cannot tag faces for UVs computing above,
     * so we have to do it now, based on all its vertices being tagged. */
    BMIter iter;
    BMFace *f;
    BM_ITER_MESH (f, &iter, bm, BM_FACES_OF_MESH) {
      BMIter liter;
      BMLoop *l;
      bool valid = true;
      BM_ITER_ELEM (l, &liter, f, BM_LOOPS_OF_FACE) {
        if (!BMO_vert_flag_test(bm, l->v, VERT_MARK)) {
          valid = false;
          break;
        }
      }
      if (valid) {
        BMO_face_flag_enable(bm, f, FACE_MARK);
      }
    }
    BM_mesh_calc_uvs_sphere(bm, FACE_MARK, cd_loop_uv_offset);
  }

  /* Now apply the inverse matrix. */
  transform_marked_verts(bm, mat);

  BMO_slot_buffer_from_enabled_flag(bm, op, op->slots_out, "verts.out", BM_VERT, VERT_MARK);
}

void bmo_create_icosphere_exec(BMesh *bm, BMOperator *op)
{
  const float radius = BMO_slot_float_get(op->slots_in, "radius");
  const int subdiv = BMO_slot_int_get(op->slots_in, "subdivisions");
  const int cd_loop_uv_offset = get_uv_offset(bm, op);
  float mat[4][4];
  BMO_slot_mat4_get(op->slots_in, "matrix", mat);

  Array<float3, 0> coords(12);
  Array<BloodFace, 0> faces(20);
  Array<float2, 0> uvs(60);
  bld_bmo_primitive_icosahedron(radius,
                                ptr(coords),
                                coords.size(),
                                faces.data(),
                                faces.size(),
                                ptr(uvs),
                                uvs.size());
  Array<BMVert *> verts(coords.size());
  for (const int i : coords.index_range()) {
    verts[i] = add_vert(bm, coords[i]);
  }
  for (const int i : faces.index_range()) {
    BMFace *f = add_face(bm, verts, faces[i]);
    BMIter liter;
    BMLoop *l;
    BM_ITER_ELEM (l, &liter, f, BM_LOOPS_OF_FACE) {
      BMO_edge_flag_enable(bm, l->e, EDGE_MARK);
    }
    /* Set the UVs here, the iteration order of the faces is not guaranteed,
     * so it's best to set the UVs right after the face is created. */
    if (cd_loop_uv_offset != -1) {
      set_uvs(f, &uvs[i * 3], cd_loop_uv_offset);
    }
  }

  if (subdiv > 1) {
    BMOperator bmop;

    BMO_op_initf(bm,
                 &bmop,
                 op->flag,
                 "subdivide_edges edges=%fe "
                 "smooth=%f "
                 "cuts=%i "
                 "use_grid_fill=%b use_sphere=%b",
                 EDGE_MARK,
                 radius,
                 (1 << (subdiv - 1)) - 1,
                 true,
                 true);

    BMO_op_exec(bm, &bmop);
    BMO_slot_buffer_flag_enable(bm, bmop.slots_out, "geom.out", BM_VERT, VERT_MARK);
    BMO_slot_buffer_flag_enable(bm, bmop.slots_out, "geom.out", BM_EDGE, EDGE_MARK);
    BMO_op_finish(bm, &bmop);
  }

  /* must transform after because of sphere subdivision */
  transform_marked_verts(bm, mat);

  BMO_slot_buffer_from_enabled_flag(bm, op, op->slots_out, "verts.out", BM_VERT, VERT_MARK);
}

void BM_mesh_calc_uvs_sphere(BMesh *bm, const short oflag, const int cd_loop_uv_offset)
{
  FlaggedFaces data(bm, oflag, cd_loop_uv_offset);
  bld_bmo_primitive_sphere_uvs(data.offsets.data(),
                               data.offsets.size(),
                               ptr(data.coords),
                               data.uvs.size(),
                               ptr(data.uvs),
                               data.uvs.size());
  data.write_uvs();
}

void bmo_create_monkey_exec(BMesh *bm, BMOperator *op)
{
  const int cd_loop_uv_offset = get_uv_offset(bm, op);
  float mat[4][4];
  BMO_slot_mat4_get(op->slots_in, "matrix", mat);

  Array<float3, 0> coords(271 * 2);
  Array<BloodFace, 0> faces(250 * 2);
  Array<float2, 0> uvs(1968);
  const int verts_num = bld_bmo_primitive_monkey(ptr(mat),
                                                 ptr(coords),
                                                 coords.size(),
                                                 faces.data(),
                                                 faces.size(),
                                                 ptr(uvs),
                                                 uvs.size());
  Array<BMVert *> verts(verts_num);
  for (const int i : verts.index_range()) {
    verts[i] = add_vert(bm, coords[i]);
  }
  int corner = 0;
  for (const BloodFace &face : faces) {
    BMFace *f = add_face(bm, verts, face);
    /* Set the UVs here, the iteration order of the faces is not guaranteed,
     * so it's best to set the UVs right after the face is created. */
    if (cd_loop_uv_offset != -1) {
      set_uvs(f, &uvs[corner], cd_loop_uv_offset);
      corner += f->len;
    }
  }

  BMO_slot_buffer_from_enabled_flag(bm, op, op->slots_out, "verts.out", BM_VERT, VERT_MARK);
}

void bmo_create_circle_exec(BMesh *bm, BMOperator *op)
{
  const float radius = BMO_slot_float_get(op->slots_in, "radius");
  const int segs = BMO_slot_int_get(op->slots_in, "segments");
  const bool cap_ends = BMO_slot_bool_get(op->slots_in, "cap_ends");
  const bool cap_tris = BMO_slot_bool_get(op->slots_in, "cap_tris");
  const int cd_loop_uv_offset = get_uv_offset(bm, op);

  if (!segs) {
    return;
  }

  float mat[4][4];
  BMO_slot_mat4_get(op->slots_in, "matrix", mat);

  BMVert *cent1 = nullptr;
  if (cap_ends) {
    float3 vec(0.0f);
    mul_m4_v3(mat, vec);
    cent1 = add_vert(bm, vec);
  }
  if (segs < 0) {
    return;
  }

  Array<float3> coords(segs);
  bld_bmo_primitive_circle(radius, ptr(mat), ptr(coords), coords.size());

  BMVert *firstv1 = nullptr;
  BMVert *lastv1 = nullptr;
  for (const float3 &co : coords) {
    BMVert *v1 = add_vert(bm, co);
    if (lastv1) {
      BM_edge_create(bm, v1, lastv1, nullptr, BM_CREATE_NOP);
      if (cap_ends) {
        BMFace *f = BM_face_create_quad_tri(
            bm, cent1, lastv1, v1, nullptr, nullptr, BM_CREATE_NOP);
        BMO_face_flag_enable(bm, f, FACE_NEW);
      }
    }
    else {
      firstv1 = v1;
    }
    lastv1 = v1;
  }

  BM_edge_create(bm, firstv1, lastv1, nullptr, eBMCreateFlag(0));

  if (cap_ends) {
    BMFace *f = BM_face_create_quad_tri(
        bm, cent1, lastv1, firstv1, nullptr, nullptr, BM_CREATE_NOP);
    BMO_face_flag_enable(bm, f, FACE_NEW);

    if (cd_loop_uv_offset != -1) {
      BM_mesh_calc_uvs_circle(bm, mat, radius, FACE_NEW, cd_loop_uv_offset);
    }
  }

  if (!cap_tris) {
    BMO_op_callf(bm, op->flag, "dissolve_faces faces=%ff", FACE_NEW);
  }

  BMO_slot_buffer_from_enabled_flag(bm, op, op->slots_out, "verts.out", BM_VERT, VERT_MARK);
}

void BM_mesh_calc_uvs_circle(
    BMesh *bm, float mat[4][4], const float radius, const short oflag, const int cd_loop_uv_offset)
{
  float inv_mat[4][4];
  invert_m4_m4(inv_mat, mat);

  FlaggedFaces data(bm, oflag, cd_loop_uv_offset);
  bld_bmo_primitive_circle_uvs(radius,
                               ptr(inv_mat),
                               ptr(data.coords),
                               data.uvs.size(),
                               ptr(data.uvs),
                               data.uvs.size());
  data.write_uvs();
}

/* Merges the vertices at one end of a cone. */
static void collapse_cone_end(BMesh *bm,
                              BMVert *center,
                              const Span<BMFace *> side_faces,
                              const bool is_first)
{
  if (center) {
    BM_vert_kill(bm, center);
  }
  for (BMFace *f : side_faces) {
    BMLoop *l = BM_FACE_FIRST_LOOP(f);
    l = is_first ? l->prev : l->next;
    BM_edge_collapse(bm, l->e, l->v, true, true);
  }
}

void bmo_create_cone_exec(BMesh *bm, BMOperator *op)
{
  const float rad1 = BMO_slot_float_get(op->slots_in, "radius1");
  const float rad2 = BMO_slot_float_get(op->slots_in, "radius2");
  const float depth_half = 0.5f * BMO_slot_float_get(op->slots_in, "depth");
  const int segs = BMO_slot_int_get(op->slots_in, "segments");
  const bool cap_ends = BMO_slot_bool_get(op->slots_in, "cap_ends");
  const bool cap_tris = BMO_slot_bool_get(op->slots_in, "cap_tris");
  const int cd_loop_uv_offset = get_uv_offset(bm, op);

  if (segs <= 0) {
    return;
  }

  float mat[4][4];
  BMO_slot_mat4_get(op->slots_in, "matrix", mat);

  BMVert *cent1 = nullptr;
  BMVert *cent2 = nullptr;
  if (cap_ends) {
    float3 vec(0.0f, 0.0f, -depth_half);
    mul_m4_v3(mat, vec);
    cent1 = add_vert(bm, vec);
    vec = float3(0.0f, 0.0f, depth_half);
    mul_m4_v3(mat, vec);
    cent2 = add_vert(bm, vec);
  }

  Array<float3> coords(segs * 2);
  bld_bmo_primitive_cone(rad1, rad2, depth_half, ptr(mat), ptr(coords), coords.size());

  const auto add_cone_face = [&](BMVert *v1, BMVert *v2, BMVert *v3, BMVert *v4) {
    BMFace *f = BM_face_create_quad_tri(bm, v1, v2, v3, v4, nullptr, BM_CREATE_NOP);
    if (cd_loop_uv_offset != -1) {
      BMO_face_flag_enable(bm, f, FACE_MARK);
    }
    if (!v4) {
      BMO_face_flag_enable(bm, f, FACE_NEW);
    }
    return f;
  };

  Array<BMFace *> side_faces(segs - 1);
  BMVert *firstv1 = nullptr, *firstv2 = nullptr, *lastv1 = nullptr, *lastv2 = nullptr;
  for (int i = 0; i < segs; i++) {
    BMVert *v1 = add_vert(bm, coords[i * 2]);
    BMVert *v2 = add_vert(bm, coords[i * 2 + 1]);
    if (i) {
      if (cap_ends) {
        add_cone_face(cent1, lastv1, v1, nullptr);
        add_cone_face(cent2, v2, lastv2, nullptr);
      }
      side_faces[i - 1] = add_cone_face(lastv1, lastv2, v2, v1);
    }
    else {
      firstv1 = v1;
      firstv2 = v2;
    }
    lastv1 = v1;
    lastv2 = v2;
  }
  if (cap_ends) {
    add_cone_face(cent1, lastv1, firstv1, nullptr);
    add_cone_face(cent2, firstv2, lastv2, nullptr);
  }
  add_cone_face(lastv1, lastv2, firstv2, firstv1);

  if (cd_loop_uv_offset != -1) {
    BM_mesh_calc_uvs_cone(bm, mat, rad2, rad1, segs, cap_ends, FACE_MARK, cd_loop_uv_offset);
  }

  if (rad1 == 0.0f) {
    collapse_cone_end(bm, cent1, side_faces, true);
  }
  if (rad2 == 0.0f) {
    collapse_cone_end(bm, cent2, side_faces, false);
  }

  if (!cap_tris) {
    BMO_op_callf(bm, op->flag, "dissolve_faces faces=%ff", FACE_NEW);
  }

  BMO_slot_buffer_from_enabled_flag(bm, op, op->slots_out, "verts.out", BM_VERT, VERT_MARK);
}

void BM_mesh_calc_uvs_cone(BMesh *bm,
                           float mat[4][4],
                           const float radius_top,
                           const float radius_bottom,
                           const int segments,
                           const bool cap_ends,
                           const short oflag,
                           const int cd_loop_uv_offset)
{
  /* Transform the up-vector like we did the cone itself, without location. */
  float3 local_up(0.0f, 0.0f, 1.0f);
  mul_mat3_m4_v3(mat, local_up);
  /* Remove global scaling. */
  normalize_v3(local_up);

  float inv_mat[4][4];
  invert_m4_m4(inv_mat, mat);

  FlaggedFaces data(bm, oflag, cd_loop_uv_offset);
  Array<float3> normals(data.faces.size());
  for (const int i : data.faces.index_range()) {
    BMFace *f = data.faces[i];
    if (!(f->len == 4 && radius_top && radius_bottom)) {
      BM_face_normal_update(f);
    }
    copy_v3_v3(normals[i], f->no);
  }
  bld_bmo_primitive_cone_uvs(radius_top,
                             radius_bottom,
                             segments,
                             cap_ends,
                             ptr(inv_mat),
                             ptr(MutableSpan(&local_up, 1)),
                             data.offsets.data(),
                             data.offsets.size(),
                             ptr(normals),
                             normals.size(),
                             ptr(data.coords),
                             data.uvs.size(),
                             ptr(data.uvs),
                             data.uvs.size());
  data.write_uvs();
}

void bmo_create_cube_exec(BMesh *bm, BMOperator *op)
{
  const int cd_loop_uv_offset = get_uv_offset(bm, op);
  float mat[4][4];
  BMO_slot_mat4_get(op->slots_in, "matrix", mat);

  float3 coords[8];
  BloodFace faces[6] = {};
  bld_bmo_primitive_cube(BMO_slot_float_get(op->slots_in, "size"),
                         ptr(mat),
                         ptr(MutableSpan(coords, 8)),
                         8,
                         faces,
                         6);
  BMVert *verts[8];
  for (int i = 0; i < 8; i++) {
    verts[i] = add_vert(bm, coords[i]);
  }
  for (const BloodFace &face : faces) {
    BMFace *f = add_face(bm, Span(verts, 8), face);
    if (cd_loop_uv_offset != -1) {
      BMO_face_flag_enable(bm, f, FACE_MARK);
    }
  }
  if (cd_loop_uv_offset != -1) {
    BM_mesh_calc_uvs_cube(bm, FACE_MARK);
  }

  BMO_slot_buffer_from_enabled_flag(bm, op, op->slots_out, "verts.out", BM_VERT, VERT_MARK);
}

void BM_mesh_calc_uvs_cube(BMesh *bm, const short oflag)
{
  FlaggedFaces data(bm, oflag, CustomData_get_offset(&bm->ldata, CD_PROP_FLOAT2), false);
  bld_bmo_primitive_cube_uvs(
      data.offsets.data(), data.offsets.size(), ptr(data.uvs), data.uvs.size());
  data.write_uvs();
}

}  // namespace blender
