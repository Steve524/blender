/* SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `armature_deform.blood`. Finds the bones of the vertex groups. */

#include <cstddef>
#include <optional>

#include "CLG_log.h"

#include "MEM_guardedalloc.h"

#include "DNA_action_types.h"
#include "DNA_armature_types.h"
#include "DNA_lattice_types.h"
#include "DNA_listBase.h"
#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"
#include "DNA_object_types.h"

#include "BLI_listbase.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_rotation_c.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_task.hh"
#include "BLI_task_c.hh"

#include "BKE_action.hh"
#include "BKE_armature.hh"
#include "BKE_customdata.hh"
#include "BKE_deform.hh"
#include "BKE_editmesh.hh"
#include "BKE_lattice.hh"
#include "BKE_mesh.hh"
#include "BKE_pose.hh"

#include "blender_blood.h"

namespace blender {

static CLG_LogRef LOG = {"geom.armature_deform"};

using BloodVec = blender_vec3_V3;
using BloodMat = blender_vec3_M4;
using BloodBone = blender_armature_deform_Bone;
using BloodVert = blender_deform_weights_Vert;

static_assert(sizeof(MDeformVert) == sizeof(BloodVert));
static_assert(sizeof(DualQuat) == 100 && offsetof(DualQuat, scale_weight) == 96);
static_assert(sizeof(Mat4) == 64 && sizeof(float3x3) == 36);

/* Same as `Segment` in Blood, which is not in the header. */
struct BoneSegment {
  int32_t index;
  float blend;
};

static BloodVec get_vec3(const float v[3])
{
  return {v[0], v[1], v[2]};
}

float distfactor_to_bone(const float3 &position,
                         const float3 &head,
                         const float3 &tail,
                         const float radius_head,
                         const float radius_tail,
                         const float falloff_distance)
{
  return bld_armature_deform_envelope(reinterpret_cast<const BloodVec *>(&position),
                                      reinterpret_cast<const BloodVec *>(&head),
                                      reinterpret_cast<const BloodVec *>(&tail),
                                      radius_head,
                                      radius_tail,
                                      falloff_distance);
}

namespace bke {

struct ArmatureDeformParams {
  MutableSpan<float3> vert_coords;
  std::optional<MutableSpan<float3x3>> vert_deform_mats;
  std::optional<Span<float3>> vert_coords_prev;

  /* Bones for envelopes, and then the bones of vertex groups. */
  Vector<PChanBone> channels;
  Vector<BloodBone> bones;
  /* Maps vertex group index (def_nr) to bones, or -1.
   * Vertex groups used for deform can be different from the target object vertex groups list,
   * the def_nr needs to be mapped to the correct pose channel first. */
  Array<int> group_bones;

  blender_armature_deform_Params blood = {};

  int add_bone(const PChanBone channel)
  {
    const Bone &bone = *channel.bone;
    const bPoseChannel &pchan = *channel.pchan;
    BloodBone data = {};
    data.head = get_vec3(bone.arm_head);
    data.tail = get_vec3(bone.arm_tail);
    data.radius_head = bone.rad_head;
    data.radius_tail = bone.rad_tail;
    data.falloff = bone.dist;
    data.weight = bone.weight;
    data.multiply_envelope = bone.flag & BONE_MULT_VG_ENV;
    data.use_deform = !(bone.flag & BONE_NO_DEFORM);
    data.use_segments = bone.segments > 1 && pchan.runtime.bbone_segments == bone.segments;
    data.mat = uint64_t(&pchan.chan_mat);
    data.quat = uint64_t(&pchan.runtime.deform_dual_quat);
    data.segment_mats = uint64_t(pchan.runtime.bbone_deform_mats);
    data.segment_quats = uint64_t(pchan.runtime.bbone_dual_quats);
    this->channels.append(channel);
    return this->bones.append_and_get_index(data);
  }

  /* Deforms the vertices in the range. `dverts` can have fewer items, or none. */
  void deform(const IndexRange range, const Span<MDeformVert> dverts) const
  {
    blender_armature_deform_Params p = this->blood;
    p.userdata = uint64_t(this);
    bld_armature_deform_points(
        &p,
        this->bones.data(),
        this->bones.size(),
        this->group_bones.data(),
        this->group_bones.size(),
        reinterpret_cast<const BloodVert *>(dverts.data()),
        dverts.size(),
        this->vert_coords_prev ?
            reinterpret_cast<const BloodVec *>(this->vert_coords_prev->slice(range).data()) :
            nullptr,
        this->vert_coords_prev ? range.size() : 0,
        this->vert_deform_mats ? uint64_t(this->vert_deform_mats->slice(range).data()) : 0,
        reinterpret_cast<BloodVec *>(this->vert_coords.slice(range).data()),
        range.size());
  }
};

/* Called from Blood. */
static BoneSegment segment_fn(uint64_t userdata, int32_t bone, const BloodVec *co)
{
  const auto &params = *reinterpret_cast<const ArmatureDeformParams *>(userdata);
  BoneSegment segment = {};
  BKE_pchan_bbone_deform_segment_index(
      params.channels[bone], &co->x, &segment.index, &segment.blend);
  return segment;
}

static ArmatureDeformParams get_armature_deform_params(
    const Object &ob_arm,
    const Object &ob_target,
    const ListBaseT<bDeformGroup> *defbase,
    MutableSpan<float3> vert_coords,
    std::optional<Span<float3>> vert_coords_prev,
    std::optional<MutableSpan<float3x3>> vert_deform_mats,
    const int deformflag,
    StringRefNull defgrp_name,
    const bool try_use_dverts)
{
  const bool dverts_supported = BKE_object_supports_vertex_groups(&ob_target);

  /* TODO(Sybren): call the still-to-be-written function to assert that the pose is up to date. The
   * armature deform code doesn't use pchan->bone_get(object) but rather takes the armature (for
   * speed), and so cannot assert this itself. */

  bArmature *armature = id_cast<bArmature *>(ob_arm.data);
  ArmatureDeformParams deform_params;
  deform_params.vert_coords = vert_coords;
  deform_params.vert_deform_mats = vert_deform_mats;
  deform_params.vert_coords_prev = vert_coords_prev;

  blender_armature_deform_Params &p = deform_params.blood;
  p.use_quats = bool(deformflag & ARM_DEF_QUATERNION);
  p.invert_mask = bool(deformflag & ARM_DEF_INVERT_VGROUP);
  p.use_groups = try_use_dverts && dverts_supported && (deformflag & ARM_DEF_VGROUP);
  p.segment_fn = uint64_t(segment_fn);

  if (p.use_groups) {
    BKE_pose_ensure_bone_indices(ob_arm);
  }
  if (deformflag & ARM_DEF_ENVELOPE) {
    for (bPoseChannel &pchan : ob_arm.pose->chanbase) {
      deform_params.add_bone({&pchan, pchan.bone_get(*armature)});
    }
    p.envelope_bones = deform_params.bones.size();
  }
  if (p.use_groups) {
    deform_params.group_bones = Array<int>(defbase->count(), -1);
    for (const auto [i, dg] : (defbase)->enumerate()) {
      bPoseChannel *pchan = BKE_pose_channel_find_name(ob_arm.pose, dg.name);
      /* Exclude non-deforming bones. */
      Bone *bone = pchan ? pchan->bone_get(*armature) : nullptr;
      if (pchan && !(bone->flag & BONE_NO_DEFORM)) {
        deform_params.group_bones[i] = deform_params.add_bone({pchan, bone});
      }
    }
  }

  /* Index of singular vertex group, if used. */
  p.mask_group = dverts_supported ? BKE_defgroup_name_index(defbase, defgrp_name) : -1;

  /* TODO using the existing matrices directly is better, but fails tests because old code was
   * doing a double-inverse of the object matrix, leading to small differences on the order of
   * 10^-5. Test data needs to be updated if the transforms change. */
  const float4x4 armature_to_target = ob_target.world_to_object() * ob_arm.object_to_world();
  const float4x4 target_to_armature = math::invert(armature_to_target);
  p.from_armature = *reinterpret_cast<const BloodMat *>(&armature_to_target);
  p.to_armature = *reinterpret_cast<const BloodMat *>(&target_to_armature);

  return deform_params;
}

static void armature_deform_coords(const Object &ob_arm,
                                   const Object &ob_target,
                                   const ListBaseT<bDeformGroup> *defbase,
                                   const MutableSpan<float3> vert_coords,
                                   const std::optional<MutableSpan<float3x3>> vert_deform_mats,
                                   const int deformflag,
                                   const std::optional<Span<float3>> vert_coords_prev,
                                   StringRefNull defgrp_name,
                                   const std::optional<Span<MDeformVert>> dverts)
{
  const ArmatureDeformParams deform_params = get_armature_deform_params(ob_arm,
                                                                        ob_target,
                                                                        defbase,
                                                                        vert_coords,
                                                                        vert_coords_prev,
                                                                        vert_deform_mats,
                                                                        deformflag,
                                                                        defgrp_name,
                                                                        dverts.has_value());

  const Span<MDeformVert> used_dverts = dverts.value_or(Span<MDeformVert>());
  threading::parallel_for(vert_coords.index_range(), 32, [&](const IndexRange range) {
    deform_params.deform(range, used_dverts.slice_safe(range.start(), range.size()));
  });
}

struct ArmatureEditMeshUserdata {
  int cd_dvert_offset = -1;
  ArmatureDeformParams deform_params;
};

static void armature_vert_task_editmesh(void *__restrict userdata,
                                        MempoolIterData *iter,
                                        const TaskParallelTLS *__restrict /*tls*/)
{
  const ArmatureEditMeshUserdata &data = *static_cast<const ArmatureEditMeshUserdata *>(userdata);
  BMVert *v = reinterpret_cast<BMVert *>(iter);
  Span<MDeformVert> dverts;
  if (data.deform_params.blood.use_groups) {
    dverts = {static_cast<const MDeformVert *>(BM_ELEM_CD_GET_VOID_P(v, data.cd_dvert_offset)), 1};
  }
  data.deform_params.deform(IndexRange(BM_elem_index_get(v), 1), dverts);
}

static void armature_deform_editmesh(const Object &ob_arm,
                                     const Object &ob_target,
                                     const ListBaseT<bDeformGroup> *defbase,
                                     const MutableSpan<float3> vert_coords,
                                     const std::optional<MutableSpan<float3x3>> vert_deform_mats,
                                     const int deformflag,
                                     const std::optional<Span<float3>> vert_coords_prev,
                                     StringRefNull defgrp_name,
                                     const BMesh &bm_target,
                                     const int cd_dvert_offset)
{
  ArmatureDeformParams deform_params = get_armature_deform_params(ob_arm,
                                                                  ob_target,
                                                                  defbase,
                                                                  vert_coords,
                                                                  vert_coords_prev,
                                                                  vert_deform_mats,
                                                                  deformflag,
                                                                  defgrp_name,
                                                                  cd_dvert_offset >= 0);

  ArmatureEditMeshUserdata data{};
  data.cd_dvert_offset = cd_dvert_offset;
  data.deform_params = std::move(deform_params);

  BMesh *bm = const_cast<BMesh *>(&bm_target);

  /* While this could cause an extra loop over mesh data, in most cases this will
   * have already been properly set. */
  BM_mesh_elem_index_ensure(bm, BM_VERT);

  TaskParallelSettings settings;
  BLI_parallel_mempool_settings_defaults(&settings);
  BLI_task_parallel_mempool(bm->vpool, &data, armature_vert_task_editmesh, &settings);
}

static bool verify_armature_deform_valid(const Object &ob_arm)
{
  /* Not supported in armature edit mode or without pose data. */
  const bArmature *arm = id_cast<const bArmature *>(ob_arm.data);
  if (arm->edbo || (ob_arm.pose == nullptr)) {
    return false;
  }
  if ((ob_arm.pose->flag & POSE_RECALC) != 0) {
    CLOG_ERROR(&LOG,
               "Trying to evaluate influence of armature '%s' which needs Pose recalc!",
               ob_arm.id.name);
    BLI_assert_unreachable();
  }
  return true;
}

}  // namespace bke

void BKE_armature_deform_coords_with_curves(const Object &ob_arm,
                                            const Object &ob_target,
                                            const ListBaseT<bDeformGroup> *defbase,
                                            MutableSpan<float3> vert_coords,
                                            std::optional<Span<float3>> vert_coords_prev,
                                            std::optional<MutableSpan<float3x3>> vert_deform_mats,
                                            Span<MDeformVert> dverts,
                                            int deformflag,
                                            StringRefNull defgrp_name)
{
  if (!bke::verify_armature_deform_valid(ob_arm)) {
    return;
  }

  /* Vertex groups must be provided explicitly, cannot rely on object vertex groups since this is
   * used for Grease Pencil layers as well. */
  BLI_assert(dverts.size() == vert_coords.size());

  bke::armature_deform_coords(ob_arm,
                              ob_target,
                              defbase,
                              vert_coords,
                              vert_deform_mats,
                              deformflag,
                              vert_coords_prev,
                              defgrp_name,
                              dverts);
}

void BKE_armature_deform_coords_with_mesh(const Object &ob_arm,
                                          const Object &ob_target,
                                          MutableSpan<float3> vert_coords,
                                          std::optional<Span<float3>> vert_coords_prev,
                                          std::optional<MutableSpan<float3x3>> vert_deform_mats,
                                          int deformflag,
                                          StringRefNull defgrp_name,
                                          const Mesh *me_target)
{
  if (!bke::verify_armature_deform_valid(ob_arm)) {
    return;
  }

  /* Note armature modifier on legacy curves calls this, so vertex groups are not guaranteed to
   * exist. */
  const ID *id_target = static_cast<const ID *>(ob_target.data);
  const ListBaseT<bDeformGroup> *defbase = nullptr;
  if (me_target) {
    /* Use the vertex groups from the evaluated mesh that is being deformed. */
    defbase = BKE_id_defgroup_list_get(&me_target->id);
  }
  else if (BKE_id_supports_vertex_groups(id_target)) {
    /* Take the vertex groups from the original object data. */
    defbase = BKE_id_defgroup_list_get(id_target);
  }

  Span<MDeformVert> dverts;
  if (ob_target.type == OB_MESH) {
    if (me_target == nullptr) {
      me_target = id_cast<const Mesh *>(ob_target.data);
    }
    dverts = me_target->deform_verts();
  }
  else if (ob_target.type == OB_LATTICE) {
    const Lattice *lt = id_cast<const Lattice *>(ob_target.data);
    if (lt->dvert != nullptr) {
      dverts = Span<MDeformVert>(lt->dvert, lt->pntsu * lt->pntsv * lt->pntsw);
    }
  }

  std::optional<Span<MDeformVert>> dverts_opt;
  if ((me_target && !me_target->deform_verts().is_empty()) || dverts.size() == vert_coords.size())
  {
    dverts_opt = dverts;
  }

  bke::armature_deform_coords(ob_arm,
                              ob_target,
                              defbase,
                              vert_coords,
                              vert_deform_mats,
                              deformflag,
                              vert_coords_prev,
                              defgrp_name,
                              dverts_opt);
}

void BKE_armature_deform_coords_with_editmesh(
    const Object &ob_arm,
    const Object &ob_target,
    MutableSpan<float3> vert_coords,
    std::optional<Span<float3>> vert_coords_prev,
    std::optional<MutableSpan<float3x3>> vert_deform_mats,
    int deformflag,
    StringRefNull defgrp_name,
    const BMesh &bm_target)
{
  if (!bke::verify_armature_deform_valid(ob_arm)) {
    return;
  }

  const ListBaseT<bDeformGroup> *defbase = BKE_id_defgroup_list_get(
      static_cast<const ID *>(ob_target.data));
  const int cd_dvert_offset = CustomData_get_offset(&bm_target.vdata, CD_MDEFORMVERT);
  bke::armature_deform_editmesh(ob_arm,
                                ob_target,
                                defbase,
                                vert_coords,
                                vert_deform_mats,
                                deformflag,
                                vert_coords_prev,
                                defgrp_name,
                                bm_target,
                                cd_dvert_offset);
}

}  // namespace blender
