/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `FitCurve.blood`. `FitCubic` is not here, because only the C++ version of this file
 * used it. */

#include "intern/geometry/FitCurve.h"

#include "blender_blood.h"

namespace Freestyle {

static_assert(sizeof(blender_fit_curve_Vec2) == sizeof(Vector2));

FitCurveWrapper::~FitCurveWrapper()
{
  _vertices.clear();
}

void FitCurveWrapper::DrawBezierCurve(int n, Vector2 *curve)
{
  _vertices.insert(_vertices.end(), curve, curve + n + 1);
}

void FitCurveWrapper::FitCurve(std::vector<Vec2d> &data, std::vector<Vec2d> &oCurve, double error)
{
  std::vector<Vector2> d(data.size());
  for (size_t i = 0; i < data.size(); ++i) {
    d[i][0] = data[i][0];
    d[i][1] = data[i][1];
  }

  FitCurve(d.data(), int(d.size()), error);

  for (const Vector2 &v : _vertices) {
    oCurve.emplace_back(v.x(), v.y());
  }
}

void FitCurveWrapper::FitCurve(Vector2 *d, int nPts, double error)
{
  std::vector<Vector2> curves(size_t(nPts) * 4);
  const size_t num = bld_FitCurve_fit(reinterpret_cast<const blender_fit_curve_Vec2 *>(d),
                                      nPts,
                                      error,
                                      reinterpret_cast<blender_fit_curve_Vec2 *>(curves.data()),
                                      curves.size());
  if (num != 0) {
    DrawBezierCurve(int(num) - 1, curves.data());
  }
}

} /* namespace Freestyle */
