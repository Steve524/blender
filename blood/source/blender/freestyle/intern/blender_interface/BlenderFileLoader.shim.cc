/* SPDX-FileCopyrightText: 2008-2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `BlenderFileLoader.blood`: the objects of the scene, the materials and the nodes for
 * Freestyle. Blood makes and clips the triangles. `testDegenerateTriangle` is not here, because
 * nothing uses it. */

#include "BlenderFileLoader.h"

#include "DNA_layer_types.h"
#include "DNA_meshdata_types.h"

#include "BLI_math_geom_c.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_utildefines.hh"

#include "BKE_attribute.hh"
#include "BKE_customdata.hh"
#include "BKE_global.hh"
#include "BKE_mesh.hh"
#include "BKE_object.hh"

#include <sstream>

#include "blender_blood.h"

using blender::float3;
using blender::Span;

namespace Freestyle {

BlenderFileLoader::BlenderFileLoader(blender::Render *re,
                                     blender::ViewLayer *view_layer,
                                     blender::Depsgraph *depsgraph)
{
  _re = re;
  _depsgraph = depsgraph;
  _Scene = nullptr;
  _numFacesRead = 0;
#if 0
  _minEdgeSize = DBL_MAX;
#endif
  _smooth = (view_layer->freestyle_config.flags & blender::FREESTYLE_FACE_SMOOTHNESS_FLAG) != 0;
  _pRenderMonitor = nullptr;
}

BlenderFileLoader::~BlenderFileLoader()
{
  _Scene = nullptr;
}

NodeGroup *BlenderFileLoader::Load()
{
  if (blender::G.debug & blender::G_DEBUG_FREESTYLE) {
    cout << "\n===  Importing triangular meshes into Blender  ===" << endl;
  }

  // creation of the scene root node
  _Scene = new NodeGroup;

  if (_re->clip_start < 0.0f) {
    // Adjust clipping start/end and set up a Z offset when the viewport preview
    // is used with the orthographic view.  In this case, _re->clip_start is negative,
    // while Freestyle assumes that imported mesh data are in the camera coordinate
    // system with the view point located at origin [bug #36009].
    _z_near = -0.001f;
    _z_offset = _re->clip_start + _z_near;
    _z_far = -_re->clip_end + _z_offset;
  }
  else {
    _z_near = -_re->clip_start;
    _z_far = -_re->clip_end;
    _z_offset = 0.0f;
  }

  int id = 0;
  const blender::eEvaluationMode eval_mode = blender::DEG_get_mode(_depsgraph);

  using blender::DEG_iterator_objects_end;
  using blender::DEGObjectIterData;
  using blender::Object;

  blender::DEGObjectIterSettings deg_iter_settings{};
  deg_iter_settings.depsgraph = _depsgraph;
  deg_iter_settings.flags = blender::DEG_ITER_OBJECT_FLAG_LINKED_DIRECTLY |
                            blender::DEG_ITER_OBJECT_FLAG_LINKED_VIA_SET |
                            blender::DEG_ITER_OBJECT_FLAG_VISIBLE |
                            blender::DEG_ITER_OBJECT_FLAG_DUPLI;

  DEG_OBJECT_ITER_BEGIN (&deg_iter_settings, ob) {
    if (_pRenderMonitor && _pRenderMonitor->testBreak()) {
      break;
    }

    if ((ob->base_flag & (blender::BASE_HOLDOUT | blender::BASE_INDIRECT_ONLY)) ||
        (ob->visibility_flag & blender::OB_HOLDOUT))
    {
      continue;
    }

    if (!(BKE_object_visibility(ob, eval_mode) & blender::OB_VISIBLE_SELF)) {
      continue;
    }

    /* Evaluated meta-balls will appear as mesh objects in the iterator. */
    if (ob->type == blender::OB_MBALL) {
      continue;
    }

    blender::Mesh *mesh = BKE_object_to_mesh(nullptr, ob, false);

    if (mesh) {
      insertShapeNode(ob, mesh, ++id);
      BKE_object_to_mesh_clear(ob);
    }
  }
  DEG_OBJECT_ITER_END;

  // Return the built scene.
  return _Scene;
}

using BloodV3 = blender_vec3_V3;
using BloodM4 = blender_vec3_M4;
static_assert(sizeof(BloodV3) == sizeof(float3));
static_assert(sizeof(BloodM4) == sizeof(float[4][4]));

/** The materials that are used, in the order in which Blood finds them. */
struct Materials {
  blender::Object *ob;
  NodeShape *shape;
  vector<blender::Material *> materials;
  vector<FrsMaterial> frs_materials;
  /** Stays the same for a face without a material. */
  FrsMaterial last;
};

/* Called by Blood. Gives the index in the list for a material index of a face. */
static uint32_t find_material(const uint64_t userdata, const int32_t material_index)
{
  Materials &m = *reinterpret_cast<Materials *>(userdata);
  blender::Material *mat = BKE_object_material_get(m.ob, material_index + 1);
  if (mat) {
    m.last.setLine(mat->line_col[0], mat->line_col[1], mat->line_col[2], mat->line_col[3]);
    m.last.setDiffuse(mat->r, mat->g, mat->b, 1.0f);
    m.last.setSpecular(mat->specr, mat->specg, mat->specb, 1.0f);
    m.last.setShininess(128.0f);
    m.last.setPriority(mat->line_priority);
  }
  for (size_t i = 0; i < m.materials.size(); i++) {
    if (m.materials[i] == mat) {
      return uint32_t(i);
    }
  }
  if (m.materials.empty()) {
    m.shape->setFrsMaterial(m.last);
  }
  m.materials.push_back(mat);
  m.frs_materials.push_back(m.last);
  return uint32_t(m.materials.size() - 1);
}

template<typename T> static size_t len(const Span<T> span)
{
  return size_t(span.size());
}

/* Blood reads `bool` as bytes, it would check all of them on each call otherwise. */
static const uint8_t *as_bytes(const Span<bool> span)
{
  return reinterpret_cast<const uint8_t *>(span.data());
}

void BlenderFileLoader::insertShapeNode(blender::Object *ob, blender::Mesh *mesh, int id)
{
  using namespace blender;
  char *name = ob->id.name + 2;

  const Span<float3> vert_positions = mesh->vert_positions();
  const OffsetIndices mesh_polys = mesh->faces();
  const Span<int> corner_verts = mesh->corner_verts();

  // Compute loop triangles
  int tottri = poly_to_tri_count(mesh->faces_num, mesh->corners_num);
  blender::int3 *corner_tris = MEM_new_array_uninitialized<blender::int3>(size_t(tottri),
                                                                          __func__);
  blender::bke::mesh::corner_tris_calc(
      vert_positions, mesh_polys, corner_verts, {corner_tris, tottri});
  const Span<int> tri_faces = mesh->corner_tri_faces();
  const Span<blender::float3> corner_normals = mesh->corner_normals();
  const bke::AttributeAccessor attributes = mesh->attributes();

  // Get other mesh data
  const VArraySpan<bool> fed = *attributes.lookup_or_default<bool>(
      "freestyle_edge", bke::AttrDomain::Edge, false);
  const VArraySpan<bool> ffa = *attributes.lookup_or_default<bool>(
      "freestyle_face", bke::AttrDomain::Face, false);

  // Compute view matrix
  Object *ob_camera_eval = DEG_get_evaluated(_depsgraph, RE_GetCamera(_re));
  float viewinv[4][4], viewmat[4][4];
  RE_GetCameraModelMatrix(_re, ob_camera_eval, viewinv);
  invert_m4_m4(viewmat, viewinv);

  // Compute matrix including camera transform
  float obmat[4][4], nmat[4][4];
  mul_m4_m4m4(obmat, viewmat, ob->object_to_world().ptr());
  invert_m4_m4(nmat, obmat);
  transpose_m4(nmat);

  // We count the number of triangles after the clipping by the near and far view
  // planes is applied (NOTE: mesh vertices are in the camera coordinate system).
  const blender_freestyle_loader_Clip clip = {_z_offset, _z_near, _z_far};
  const BloodM4 &matrix = reinterpret_cast<const BloodM4 &>(obmat);
  const BloodV3 *positions = reinterpret_cast<const BloodV3 *>(vert_positions.data());
  const auto *tris = reinterpret_cast<const int32_t (*)[3]>(corner_tris);
  const uint numFaces = bld_freestyle_loader_count(&clip,
                                                   &matrix,
                                                   positions,
                                                   len(vert_positions),
                                                   corner_verts.data(),
                                                   len(corner_verts),
                                                   tris,
                                                   size_t(tottri));
  if (numFaces == 0) {
    MEM_delete(corner_tris);
    return;
  }

  // We allocate memory for the meshes to be imported
  NodeGroup *currentMesh = new NodeGroup;
  NodeShape *shape = new NodeShape;

  uint vSize = 3 * 3 * numFaces;
  float *vertices = new float[vSize];
  uint nSize = vSize;
  float *normals = new float[nSize];
  uint *numVertexPerFaces = new uint[numFaces];

  IndexedFaceSet::TRIANGLES_STYLE *faceStyle = new IndexedFaceSet::TRIANGLES_STYLE[numFaces];
  uint i;
  for (i = 0; i < numFaces; i++) {
    faceStyle[i] = IndexedFaceSet::TRIANGLES;
    numVertexPerFaces[i] = 3;
  }

  IndexedFaceSet::FaceEdgeMark *faceEdgeMarks = new IndexedFaceSet::FaceEdgeMark[numFaces];

  uint viSize = 3 * numFaces;
  uint *VIndices = new uint[viSize];
  uint niSize = viSize;
  uint *NIndices = new uint[niSize];
  uint *MIndices = new uint[viSize];  // Material Indices

  // Each corner of a triangle has its own vertex, until those are cleaned below.
  for (i = 0; i < viSize; i++) {
    VIndices[i] = i * 3;
    NIndices[i] = i * 3;
  }

  const VArraySpan<int> material_indices = *attributes.lookup_or_default<int>(
      "material_index", bke::AttrDomain::Face, 0);
  const VArraySpan<bool> sharp_faces = *attributes.lookup_or_default<bool>(
      "sharp_face", bke::AttrDomain::Face, false);
  const Span<int2> edges = mesh->edges();
  const Span<int> corner_edges = mesh->corner_edges();

  Materials materials = {ob, shape};
  blender_freestyle_loader_Bounds bounds = {};
  static_assert(sizeof(IndexedFaceSet::FaceEdgeMark) == 1);
  bld_freestyle_loader_load(&clip,
                            &matrix,
                            &reinterpret_cast<const BloodM4 &>(nmat),
                            positions,
                            len(vert_positions),
                            reinterpret_cast<const int32_t (*)[2]>(edges.data()),
                            len(edges),
                            corner_verts.data(),
                            len(corner_verts),
                            corner_edges.data(),
                            len(corner_edges),
                            tris,
                            size_t(tottri),
                            tri_faces.data(),
                            len(tri_faces),
                            reinterpret_cast<const BloodV3 *>(corner_normals.data()),
                            _smooth ? len(corner_normals) : 0,
                            as_bytes(fed),
                            len(Span<bool>(fed)),
                            as_bytes(ffa),
                            len(Span<bool>(ffa)),
                            as_bytes(sharp_faces),
                            len(Span<bool>(sharp_faces)),
                            material_indices.data(),
                            len(Span<int>(material_indices)),
                            uint64_t(find_material),
                            uint64_t(&materials),
                            reinterpret_cast<BloodV3 *>(vertices),
                            viSize,
                            reinterpret_cast<BloodV3 *>(normals),
                            viSize,
                            faceEdgeMarks,
                            numFaces,
                            MIndices,
                            viSize,
                            &bounds);
  _numFacesRead += numFaces;
  const vector<FrsMaterial> &meshFrsMaterials = materials.frs_materials;

  MEM_delete(corner_tris);

  // We might have several times the same vertex. We want a clean
  // shape with no real-vertex. Here, we are making a cleaning pass.
  float *cleanVertices = nullptr;
  uint cvSize;
  uint *cleanVIndices = nullptr;

  GeomCleaner::CleanIndexedVertexArray(
      vertices, vSize, VIndices, viSize, &cleanVertices, &cvSize, &cleanVIndices);

  float *cleanNormals = nullptr;
  uint cnSize;
  uint *cleanNIndices = nullptr;

  GeomCleaner::CleanIndexedVertexArray(
      normals, nSize, NIndices, niSize, &cleanNormals, &cnSize, &cleanNIndices);

  // format materials array
  FrsMaterial **marray = new FrsMaterial *[meshFrsMaterials.size()];
  uint mindex = 0;
  for (const FrsMaterial &material : meshFrsMaterials) {
    marray[mindex] = new FrsMaterial(material);
    ++mindex;
  }

  // deallocates memory:
  delete[] vertices;
  delete[] normals;
  delete[] VIndices;
  delete[] NIndices;

  // Fix for degenerated triangles
  // A degenerate triangle is a triangle such that
  // 1) A and B are in the same position in the 3D space; or
  // 2) the distance between point P and line segment AB is zero.
  // Only those degenerate triangles in the second form are resolved here
  // by adding a small offset to P, whereas those in the first form are
  // addressed later in WShape::MakeFace().
  const uint64_t flat_num = bld_freestyle_loader_fix_flat(
      cleanVertices, cvSize, cleanVIndices, viSize);
  if (flat_num > 0 && (blender::G.debug & blender::G_DEBUG_FREESTYLE)) {
    printf("Warning: Object %s contains %lu degenerated triangle%s (strokes may be incorrect)\n",
           name,
           ulong(flat_num),
           (flat_num > 1) ? "s" : "");
  }

  IndexedFaceSet *rep;
  rep = new IndexedFaceSet(cleanVertices,
                           cvSize,
                           cleanNormals,
                           cnSize,
                           marray,
                           meshFrsMaterials.size(),
                           nullptr,
                           0,
                           numFaces,
                           numVertexPerFaces,
                           faceStyle,
                           faceEdgeMarks,
                           cleanVIndices,
                           viSize,
                           cleanNIndices,
                           niSize,
                           MIndices,
                           viSize,
                           nullptr,
                           0,
                           0);
  // sets the id of the rep
  rep->setId(Id(id, 0));
  rep->setName(ob->id.name + 2);
  rep->setLibraryPath(ob->id.lib ? ob->id.lib->filepath : "");

  const BBox<Vec3r> bbox = BBox<Vec3r>(Vec3r(bounds.min.x, bounds.min.y, bounds.min.z),
                                       Vec3r(bounds.max.x, bounds.max.y, bounds.max.z));
  rep->setBBox(bbox);
  shape->AddRep(rep);

  currentMesh->AddChild(shape);
  _Scene->AddChild(currentMesh);
}

} /* namespace Freestyle */
