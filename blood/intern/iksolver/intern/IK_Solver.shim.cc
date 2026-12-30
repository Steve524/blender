/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of the IK solver. Keeps the tree of segments that Blender builds, and passes it to
 * Blood as arrays. */

#include "../extern/IK_solver.h"

#include <Eigen/Core>
#include <Eigen/SVD>

#include <cstdio>
#include <vector>

#include "blender_blood.h"

using BloodV3 = blender_ik_FloatV3;
using BloodM3 = blender_ik_FloatM3;
static_assert(sizeof(BloodV3) == sizeof(float[3]));
static_assert(sizeof(BloodM3) == sizeof(float[3][3]));

namespace {

struct Segment {
  blender_ik_Segment data = {};

  Segment *parent = nullptr;
  /* The newest child, which links to the one before. */
  Segment *child = nullptr;
  Segment *sibling = nullptr;
  /* A bone that rotates and moves is two segments. This is the one that moves. */
  Segment *composite = nullptr;

  void remove_child(Segment *seg)
  {
    for (Segment **link = &child; *link; link = &(*link)->sibling) {
      if (*link == seg) {
        *link = seg->sibling;
        return;
      }
    }
  }

  void set_parent(Segment *new_parent)
  {
    if (parent == new_parent) {
      return;
    }
    if (parent) {
      parent->remove_child(this);
    }
    if (new_parent) {
      sibling = new_parent->child;
      new_parent->child = this;
    }
    parent = new_parent;
  }

  /* The segment where the bone ends. */
  Segment *tip()
  {
    return composite ? composite : this;
  }

  ~Segment()
  {
    if (parent) {
      parent->remove_child(this);
    }
    for (Segment *seg = child; seg; seg = seg->sibling) {
      seg->parent = nullptr;
    }
  }
};

struct Solver {
  blender_ik_Solver data = {};
  Segment *root = nullptr;
  Segment *pole_tip = nullptr;
  std::vector<blender_ik_Task> tasks;
  /* The segment of each task. */
  std::vector<Segment *> tips;
};

/* The segment and axis that `axis` means, or null when the bone does not have it. */
Segment *segment_for_axis(IK_Segment *seg, int &axis)
{
  Segment *segment = static_cast<Segment *>(seg);
  if (axis < IK_TRANS_X) {
    return segment;
  }
  axis -= IK_TRANS_X;
  const auto is_translational = [](const Segment *s) { return s->data.kind == 5; };
  if (is_translational(segment)) {
    return segment;
  }
  return segment->composite && is_translational(segment->composite) ? segment->composite : nullptr;
}

/* Parents come before their children. */
void collect_segments(Segment *segment, const int parent, std::vector<Segment *> &r_segments)
{
  const int index = int(r_segments.size());
  segment->data.parent = parent;
  r_segments.push_back(segment);
  for (Segment *child = segment->child; child; child = child->sibling) {
    collect_segments(child, index, r_segments);
  }
}

int index_of(const std::vector<Segment *> &segments, const Segment *segment)
{
  for (size_t i = 0; i < segments.size(); i++) {
    if (segments[i] == segment) {
      return int(i);
    }
  }
  return -1;
}

/* `Eigen.svd` in `IK_QJacobian.blood`. */
bool svd(int32_t rows,
         int32_t columns,
         const double *a,
         size_t /*a_len*/,
         double *u,
         size_t /*u_len*/,
         double *w,
         size_t /*w_len*/,
         double *v,
         size_t /*v_len*/)
{
  using Eigen::Map;
  using Eigen::MatrixXd;
  using Eigen::VectorXd;
  try {
    const Eigen::JacobiSVD<MatrixXd> result(Map<const MatrixXd>(a, rows, columns),
                                            Eigen::ComputeThinU | Eigen::ComputeThinV);
    Map<MatrixXd>(u, rows, columns) = result.matrixU();
    Map<VectorXd>(w, columns) = result.singularValues();
    Map<MatrixXd>(v, columns, columns) = result.matrixV();
  }
  catch (...) {
    fprintf(stderr, "IK Exception\n");
    return false;
  }
  return true;
}

}  // namespace

IK_Segment *IK_CreateSegment(int flag)
{
  Segment *rotate = new Segment();
  Segment *translate = new Segment();
  const bool has_rotate = bld_ik_segment_init(&rotate->data, flag, false);
  const bool has_translate = bld_ik_segment_init(&translate->data, flag >> 3, true);

  if (!has_translate) {
    /* Without any axes this is a segment that does not move. */
    delete translate;
    return rotate;
  }
  if (!has_rotate) {
    delete rotate;
    return translate;
  }
  /* Make it seem from the interface as if the rotation and translation segment are one. */
  rotate->composite = translate;
  translate->set_parent(rotate);
  return rotate;
}

void IK_FreeSegment(IK_Segment *seg)
{
  Segment *segment = static_cast<Segment *>(seg);
  delete segment->composite;
  delete segment;
}

void IK_SetParent(IK_Segment *seg, IK_Segment *parent)
{
  Segment *segment = static_cast<Segment *>(seg);
  segment->set_parent(parent ? static_cast<Segment *>(parent)->tip() : nullptr);
}

void IK_SetTransform(
    IK_Segment *seg, float start[3], float rest[][3], float basis[][3], float length)
{
  Segment *segment = static_cast<Segment *>(seg);
  bld_ik_segment_set_transform(&segment->data,
                               reinterpret_cast<const BloodV3 *>(start),
                               reinterpret_cast<const BloodM3 *>(rest),
                               reinterpret_cast<const BloodM3 *>(basis),
                               segment->composite ? 0.0f : length);
  if (segment->composite) {
    bld_ik_segment_set_length(&segment->composite->data, length);
  }
}

void IK_SetLimit(IK_Segment *seg, IK_SegmentAxis axis, float lmin, float lmax)
{
  int local_axis = axis;
  if (Segment *segment = segment_for_axis(seg, local_axis)) {
    bld_ik_segment_set_limit(&segment->data, local_axis, lmin, lmax);
  }
}

void IK_SetStiffness(IK_Segment *seg, IK_SegmentAxis axis, float stiffness)
{
  if (stiffness < 0.0f) {
    return;
  }
  int local_axis = axis;
  if (Segment *segment = segment_for_axis(seg, local_axis)) {
    bld_ik_segment_set_stiffness(&segment->data, local_axis, stiffness);
  }
}

void IK_GetBasisChange(IK_Segment *seg, float basis_change[][3])
{
  bld_ik_segment_basis_change(&static_cast<Segment *>(seg)->data,
                              reinterpret_cast<BloodM3 *>(basis_change));
}

void IK_GetTranslationChange(IK_Segment *seg, float *translation_change)
{
  bld_ik_segment_translation_change(&static_cast<Segment *>(seg)->tip()->data,
                                    reinterpret_cast<BloodV3 *>(translation_change));
}

IK_Solver *IK_CreateSolver(IK_Segment *root)
{
  if (root == nullptr) {
    return nullptr;
  }
  Solver *solver = new Solver();
  bld_ik_solver_init(&solver->data);
  solver->root = static_cast<Segment *>(root);
  return solver;
}

void IK_FreeSolver(IK_Solver *solver)
{
  delete static_cast<Solver *>(solver);
}

void IK_SolverAddGoal(IK_Solver *solver, IK_Segment *tip, float goal[3], float weight)
{
  if (solver == nullptr || tip == nullptr) {
    return;
  }
  Solver *qsolver = static_cast<Solver *>(solver);
  blender_ik_Task task = {};
  bld_ik_task_location(&task, reinterpret_cast<const BloodV3 *>(goal), weight);
  qsolver->tasks.push_back(task);
  qsolver->tips.push_back(static_cast<Segment *>(tip)->tip());
}

void IK_SolverAddGoalOrientation(IK_Solver *solver, IK_Segment *tip, float goal[][3], float weight)
{
  if (solver == nullptr || tip == nullptr) {
    return;
  }
  Solver *qsolver = static_cast<Solver *>(solver);
  blender_ik_Task task = {};
  bld_ik_task_orientation(&task, reinterpret_cast<const BloodM3 *>(goal), weight);
  qsolver->tasks.push_back(task);
  qsolver->tips.push_back(static_cast<Segment *>(tip)->tip());
}

void IK_SolverSetPoleVectorConstraint(IK_Solver *solver,
                                      IK_Segment *tip,
                                      float goal[3],
                                      float polegoal[3],
                                      float poleangle,
                                      int getangle)
{
  if (solver == nullptr || tip == nullptr) {
    return;
  }
  Solver *qsolver = static_cast<Solver *>(solver);
  bld_ik_solver_set_pole(&qsolver->data,
                         reinterpret_cast<const BloodV3 *>(goal),
                         reinterpret_cast<const BloodV3 *>(polegoal),
                         poleangle,
                         getangle != 0);
  qsolver->pole_tip = static_cast<Segment *>(tip)->tip();
}

float IK_SolverGetPoleAngle(IK_Solver *solver)
{
  return solver ? static_cast<Solver *>(solver)->data.pole_angle : 0.0f;
}

int IK_Solve(IK_Solver *solver, float /*tolerance*/, int max_iterations)
{
  if (solver == nullptr) {
    return 0;
  }
  Solver *qsolver = static_cast<Solver *>(solver);

  std::vector<Segment *> segments;
  collect_segments(qsolver->root, -1, segments);
  std::vector<blender_ik_Segment> data;
  data.reserve(segments.size());
  for (const Segment *segment : segments) {
    data.push_back(segment->data);
  }

  for (size_t i = 0; i < qsolver->tasks.size(); i++) {
    qsolver->tasks[i].segment = index_of(segments, qsolver->tips[i]);
    if (qsolver->tasks[i].segment == -1) {
      return 0;
    }
  }
  if (qsolver->pole_tip) {
    qsolver->data.pole_tip = index_of(segments, qsolver->pole_tip);
    if (qsolver->data.pole_tip == -1) {
      return 0;
    }
  }

  const bool solved = bld_ik_solve(uint64_t(svd),
                                   &qsolver->data,
                                   data.data(),
                                   data.size(),
                                   qsolver->tasks.data(),
                                   qsolver->tasks.size(),
                                   max_iterations);

  for (size_t i = 0; i < segments.size(); i++) {
    segments[i]->data = data[i];
  }
  return solved ? 1 : 0;
}
