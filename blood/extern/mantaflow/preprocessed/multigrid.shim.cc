/* SPDX-FileCopyrightText: 2011 Tobias Pfaff, Nils Thuerey
 *
 * SPDX-License-Identifier: Apache-2.0 */

/** \file
 * The steps are in multigrid.blood. This has the class, which sets up the levels and calls them.
 */

#include "kernel_shim.hh"

#include "multigrid.h"

#include <algorithm>
#include <atomic>
#include <cstddef>

#define FOR_LVL(IDX, LVL) for (int IDX = 0; IDX < mb[LVL].size(); IDX++)

#define FOR_VEC_MINMAX(VEC, MIN, MAX) \
  Vec3i VEC; \
  const Vec3i VEC##__min = (MIN), VEC##__max = (MAX); \
  for (VEC.z = VEC##__min.z; VEC.z <= VEC##__max.z; VEC.z++) \
    for (VEC.y = VEC##__min.y; VEC.y <= VEC##__max.y; VEC.y++) \
      for (VEC.x = VEC##__min.x; VEC.x <= VEC##__max.x; VEC.x++)

#define FOR_VECLIN_MINMAX(VEC, LIN, MIN, MAX) \
  Vec3i VEC; \
  int LIN = 0; \
  const Vec3i VEC##__min = (MIN), VEC##__max = (MAX); \
  for (VEC.z = VEC##__min.z; VEC.z <= VEC##__max.z; VEC.z++) \
    for (VEC.y = VEC##__min.y; VEC.y <= VEC##__max.y; VEC.y++) \
      for (VEC.x = VEC##__min.x; VEC.x <= VEC##__max.x; VEC.x++, LIN++)

#define MG_TIMINGS(X)
// #define MG_TIMINGS(X) X

using namespace std;
namespace Manta {

/* The parts of a level. */
template<typename T> static T *list(std::vector<T> &values)
{
  return values.empty() ? nullptr : values.data();
}
template<typename T> static const T *list(const std::vector<T> &values)
{
  return values.empty() ? nullptr : values.data();
}
#define LIST(values) list(values), (values).size()
#define LIST_PART(values) (list(values) + begin), num
#define KINDS(values) reinterpret_cast<const uint8_t *>(list(values)), (values).size()
#define MUTABLE_KINDS(values) reinterpret_cast<uint8_t *>(list(values)), (values).size()
#define LEVEL(l) \
  blender_manta_multigrid_Level{mSize[l].x, \
                                mSize[l].y, \
                                mSize[l].z, \
                                (l) == 0 ? mStencilSize0 : mStencilSize, \
                                mIs3D, \
                                (l) == 0}

// ----------------------------------------------------------------------------
// GridMg methods
//
// Illustration of 27-point stencil indices
// y     | z = -1    z = 0      z = 1
// ^     | 6  7  8,  15 16 17,  24 25 26
// |     | 3  4  5,  12 13 14,  21 22 23
// o-> x | 0  1  2,   9 10 11,  18 19 20
//
// Symmetric storage with only 14 entries per vertex
// y     | z = -1    z = 0      z = 1
// ^     | -  -  -,   2  3  4,  11 12 13
// |     | -  -  -,   -  0  1,   8  9 10
// o-> x | -  -  -,   -  -  -,   5  6  7

GridMg::GridMg(const Vec3i &gridSize)
    : mNumPreSmooth(1),
      mNumPostSmooth(1),
      mCoarsestLevelAccuracy(Real(1E-8)),
      mTrivialEquationScale(Real(1E-6)),
      mIsASet(false),
      mIsRhsSet(false)
{
  MG_TIMINGS(MuTime time;)

  // 2D or 3D mode
  mIs3D = (gridSize.z > 1);
  mDim = mIs3D ? 3 : 2;
  mStencilSize = mIs3D ? 14 : 5;  // A has a full 27-point stencil on levels > 0
  mStencilSize0 = mIs3D ? 4 : 3;  // A has a 7-point stencil on level 0
  mStencilMin = Vec3i(-1, -1, mIs3D ? -1 : 0);
  mStencilMax = Vec3i(1, 1, mIs3D ? 1 : 0);

  // Create level 0 (=original grid)
  mSize.push_back(gridSize);
  mPitch.push_back(Vec3i(1, mSize.back().x, mSize.back().x * mSize.back().y));
  int n = mSize.back().x * mSize.back().y * mSize.back().z;

  mA.push_back(std::vector<Real>(n * mStencilSize0));
  mx.push_back(std::vector<Real>(n));
  mb.push_back(std::vector<Real>(n));
  mr.push_back(std::vector<Real>(n));
  mType.push_back(std::vector<VertexType>(n));
  mCGtmp1.push_back(std::vector<double>());
  mCGtmp2.push_back(std::vector<double>());
  mCGtmp3.push_back(std::vector<double>());
  mCGtmp4.push_back(std::vector<double>());

  debMsg("GridMg::GridMg level 0: " << mSize[0].x << " x " << mSize[0].y << " x " << mSize[0].z
                                    << " x ",
         2);

  // Create coarse levels >0
  for (int l = 1; l <= 100; l++) {
    if (mSize[l - 1].x <= 5 && mSize[l - 1].y <= 5 && mSize[l - 1].z <= 5)
      break;
    if (n <= 1000)
      break;

    mSize.push_back((mSize[l - 1] + 2) / 2);
    mPitch.push_back(Vec3i(1, mSize.back().x, mSize.back().x * mSize.back().y));
    n = mSize.back().x * mSize.back().y * mSize.back().z;

    mA.push_back(std::vector<Real>(n * mStencilSize));
    mx.push_back(std::vector<Real>(n));
    mb.push_back(std::vector<Real>(n));
    mr.push_back(std::vector<Real>(n));
    mType.push_back(std::vector<VertexType>(n));
    mCGtmp1.push_back(std::vector<double>());
    mCGtmp2.push_back(std::vector<double>());
    mCGtmp3.push_back(std::vector<double>());
    mCGtmp4.push_back(std::vector<double>());

    debMsg("GridMg::GridMg level " << l << ": " << mSize[l].x << " x " << mSize[l].y << " x "
                                   << mSize[l].z << " x ",
           2);
  }

  // Additional memory for CG on coarsest level
  mCGtmp1.back() = std::vector<double>(n);
  mCGtmp2.back() = std::vector<double>(n);
  mCGtmp3.back() = std::vector<double>(n);
  mCGtmp4.back() = std::vector<double>(n);

  MG_TIMINGS(debMsg("GridMg: Allocation done in " << time.update(), 1);)

  // Precalculate coarsening paths:
  // (V) <--restriction-- (U) <--A_{l-1}-- (W) <--interpolation-- (N)
  Vec3i p7stencil[7] = {Vec3i(0, 0, 0),
                        Vec3i(-1, 0, 0),
                        Vec3i(1, 0, 0),
                        Vec3i(0, -1, 0),
                        Vec3i(0, 1, 0),
                        Vec3i(0, 0, -1),
                        Vec3i(0, 0, 1)};
  Vec3i V(1, 1, 1);  // reference coarse grid vertex at (1,1,1)
  FOR_VEC_MINMAX(U, V * 2 + mStencilMin, V * 2 + mStencilMax)
  {
    for (int i = 0; i < 1 + 2 * mDim; i++) {
      Vec3i W = U + p7stencil[i];
      FOR_VEC_MINMAX(N, W / 2, (W + 1) / 2)
      {
        int s = dot(N, Vec3i(1, 3, 9));

        if (s >= 13) {
          CoarseningPath path;
          path.N = N - 1;                  // offset of N on coarse grid
          path.U = U - V * 2;              // offset of U on fine grid
          path.W = W - V * 2;              // offset of W on fine grid
          path.sc = s - 13;                // stencil index corresponding to V<-N on coarse grid
          path.sf = (i + 1) / 2;           // stencil index corresponding to U<-W on coarse grid
          path.inUStencil = (i % 2 == 0);  // fine grid stencil entry stored at U or W?
          path.rw = Real(1) /
                    Real(1 << ((U.x % 2) + (U.y % 2) + (U.z % 2)));  // restriction weight V<-U
          path.iw = Real(1) /
                    Real(1 << ((W.x % 2) + (W.y % 2) + (W.z % 2)));  // interpolation weight W<-N
          mCoarseningPaths0.push_back(path);
        }
      }
    }
  }

  auto pathLess = [](const GridMg::CoarseningPath &p1, const GridMg::CoarseningPath &p2) {
    if (p1.sc == p2.sc)
      return dot(p1.U + 1, Vec3i(1, 3, 9)) < dot(p2.U + 1, Vec3i(1, 3, 9));
    return p1.sc < p2.sc;
  };
  std::sort(mCoarseningPaths0.begin(), mCoarseningPaths0.end(), pathLess);
}

void GridMg::setA(const Grid<Real> *pA0,
                  const Grid<Real> *pAi,
                  const Grid<Real> *pAj,
                  const Grid<Real> *pAk)
{
  MG_TIMINGS(MuTime time;)

  // Copy level 0
  NumberKernel("knCopyA", mx[0].size(), [&](const size_t begin, const size_t num) {
    bld_multigrid_copy_matrix(begin,
                              num,
                              LIST(mA[0]),
                              GRID(*pA0),
                              GRID(*pAi),
                              GRID(*pAj),
                              GRID_OR_NONE(mIs3D ? pAk : nullptr));
  });

  // Determine active vertices and scale trivial equations
  std::atomic<int> found = 0;
  const blender_manta_multigrid_Level base = LEVEL(0);
  NumberKernel("knActivateVertices", mType[0].size(), [&](const size_t begin, const size_t num) {
    found |= bld_multigrid_activate(
        &base, begin, num, MUTABLE_KINDS(mType[0]), LIST(mA[0]), mTrivialEquationScale);
  });
  const bool nonZeroStencilSumFound = found & 1;
  const bool trivialEquationsFound = found & 2;

  if (trivialEquationsFound)
    debMsg("GridMg::setA: Found at least one trivial equation", 2);

  // Sanity check: if all rows of A sum up to 0 --> A doesn't have full rank (opposite direction
  // isn't necessarily true)
  if (!nonZeroStencilSumFound)
    debMsg(
        "GridMg::setA: Found constant mode: A*1=0! A does not have full rank and multigrid may "
        "not converge. (forgot to fix a pressure value?)",
        1);

  // Create coarse grids and operators on levels >0
  for (int l = 1; l < mA.size(); l++) {
    MG_TIMINGS(time.get();)
    genCoarseGrid(l);
    MG_TIMINGS(debMsg("GridMg: Generated level " << l << " in " << time.update(), 1);)
    genCoraseGridOperator(l);
    MG_TIMINGS(debMsg("GridMg: Generated operator " << l << " in " << time.update(), 1);)
  }

  mIsASet = true;
  mIsRhsSet = false;  // invalidate rhs
}

void GridMg::setRhs(const Grid<Real> &rhs)
{
  assertMsg(mIsASet, "GridMg::setRhs Error: A has not been set.");
  NumberKernel("knSetRhs", mb[0].size(), [&](const size_t begin, const size_t num) {
    bld_multigrid_set_rhs(LIST_PART(mb[0]),
                          PART(rhs),
                          reinterpret_cast<const uint8_t *>(mType[0].data()) + begin,
                          num,
                          mTrivialEquationScale);
  });
  mIsRhsSet = true;
}

template<class T> struct knSet : public KernelBase {
  knSet(std::vector<T> &data, T value) : KernelBase(data.size()), data(data), value(value)
  {
    runMessage();
    run();
  }
  inline void op(IndexInt idx, std::vector<T> &data, T value) const
  {
    data[idx] = value;
  }
  inline std::vector<T> &getArg0()
  {
    return data;
  }
  typedef std::vector<T> type0;
  inline T &getArg1()
  {
    return value;
  }
  typedef T type1;
  void runMessage()
  {
    debMsg("Executing kernel knSet ", 3);
    debMsg("Kernel range" << " size " << size << " ", 4);
  };
  void operator()(const tbb::blocked_range<IndexInt> &__r) const
  {
    for (IndexInt idx = __r.begin(); idx != (IndexInt)__r.end(); idx++)
      op(idx, data, value);
  }
  void run()
  {
    tbb::parallel_for(tbb::blocked_range<IndexInt>(0, size), *this);
  }
  std::vector<T> &data;
  T value;
};

template<class T> struct knCopyToVector : public KernelBase {
  knCopyToVector(std::vector<T> &dst, const Grid<T> &src)
      : KernelBase(dst.size()), dst(dst), src(src)
  {
    runMessage();
    run();
  }
  inline void op(IndexInt idx, std::vector<T> &dst, const Grid<T> &src) const
  {
    dst[idx] = src[idx];
  }
  inline std::vector<T> &getArg0()
  {
    return dst;
  }
  typedef std::vector<T> type0;
  inline const Grid<T> &getArg1()
  {
    return src;
  }
  typedef Grid<T> type1;
  void runMessage()
  {
    debMsg("Executing kernel knCopyToVector ", 3);
    debMsg("Kernel range" << " size " << size << " ", 4);
  };
  void operator()(const tbb::blocked_range<IndexInt> &__r) const
  {
    for (IndexInt idx = __r.begin(); idx != (IndexInt)__r.end(); idx++)
      op(idx, dst, src);
  }
  void run()
  {
    tbb::parallel_for(tbb::blocked_range<IndexInt>(0, size), *this);
  }
  std::vector<T> &dst;
  const Grid<T> &src;
};

template<class T> struct knCopyToGrid : public KernelBase {
  knCopyToGrid(const std::vector<T> &src, Grid<T> &dst)
      : KernelBase(src.size()), src(src), dst(dst)
  {
    runMessage();
    run();
  }
  inline void op(IndexInt idx, const std::vector<T> &src, Grid<T> &dst) const
  {
    dst[idx] = src[idx];
  }
  inline const std::vector<T> &getArg0()
  {
    return src;
  }
  typedef std::vector<T> type0;
  inline Grid<T> &getArg1()
  {
    return dst;
  }
  typedef Grid<T> type1;
  void runMessage()
  {
    debMsg("Executing kernel knCopyToGrid ", 3);
    debMsg("Kernel range" << " size " << size << " ", 4);
  };
  void operator()(const tbb::blocked_range<IndexInt> &__r) const
  {
    for (IndexInt idx = __r.begin(); idx != (IndexInt)__r.end(); idx++)
      op(idx, src, dst);
  }
  void run()
  {
    tbb::parallel_for(tbb::blocked_range<IndexInt>(0, size), *this);
  }
  const std::vector<T> &src;
  Grid<T> &dst;
};

Real GridMg::doVCycle(Grid<Real> &dst, const Grid<Real> *src)
{
  MG_TIMINGS(MuTime timeSmooth; MuTime timeCG; MuTime timeI; MuTime timeR; MuTime timeTotal;
             MuTime time;)
  MG_TIMINGS(timeSmooth.clear(); timeCG.clear(); timeI.clear(); timeR.clear();)

  assertMsg(mIsASet && mIsRhsSet, "GridMg::doVCycle Error: A and/or rhs have not been set.");

  const int maxLevel = int(mA.size()) - 1;

  if (src) {
    knCopyToVector<Real>(mx[0], *src);
  }
  else {
    knSet<Real>(mx[0], Real(0));
  }

  for (int l = 0; l < maxLevel; l++) {
    MG_TIMINGS(time.update();)
    for (int i = 0; i < mNumPreSmooth; i++) {
      smoothGS(l, false);
    }

    MG_TIMINGS(timeSmooth += time.update();)

    calcResidual(l);
    restrict(l + 1, mr[l], mb[l + 1]);

    knSet<Real>(mx[l + 1], Real(0));

    MG_TIMINGS(timeR += time.update();)
  }

  MG_TIMINGS(time.update();)
  solveCG(maxLevel);
  MG_TIMINGS(timeCG += time.update();)

  for (int l = maxLevel - 1; l >= 0; l--) {
    MG_TIMINGS(time.update();)
    interpolate(l, mx[l + 1], mr[l]);

    NumberKernel("knAddAssign", mx[l].size(), [&](const size_t begin, const size_t num) {
      bld_multigrid_add(LIST_PART(mx[l]), LIST_PART(mr[l]));
    });

    MG_TIMINGS(timeI += time.update();)

    for (int i = 0; i < mNumPostSmooth; i++) {
      smoothGS(l, true);
    }
    MG_TIMINGS(timeSmooth += time.update();)
  }

  calcResidual(0);
  Real res = calcResidualNorm(0);

  knCopyToGrid<Real>(mx[0], dst);

  MG_TIMINGS(debMsg("GridMg: Finished VCycle in "
                        << timeTotal.update() << " (smoothing: " << timeSmooth
                        << ", CG: " << timeCG << ", R: " << timeR << ", I: " << timeI << ")",
                    1);)

  return res;
}

// Determine active cells on coarse level l from active cells on fine level l-1
// while ensuring a full-rank interpolation operator (see Section 3.3 in [1]).
void GridMg::genCoarseGrid(int l)
{
  const blender_manta_multigrid_Level fine = LEVEL(l - 1), coarse = LEVEL(l);
  // a list of vertices for each number of free interpolation vertices, max 8 (or 4 in 2D)
  const size_t num = mType[l - 1].size() + 9;
  std::vector<int> key(num, -1), last(num, -1), next(num, -1);
  bld_multigrid_choose_cells(&fine,
                             &coarse,
                             KINDS(mType[l - 1]),
                             MUTABLE_KINDS(mType[l]),
                             LIST(key),
                             LIST(last),
                             LIST(next));
}

// Calculate A_l on coarse level l from A_{l-1} on fine level l-1 using
// Galerkin-based coarsening, i.e., compute A_l = R * A_{l-1} * I.
void GridMg::genCoraseGridOperator(int l)
{
  static_assert(sizeof(CoarseningPath) == sizeof(blender_manta_multigrid_Path));
  static_assert(offsetof(CoarseningPath, inUStencil) ==
                offsetof(blender_manta_multigrid_Path, is_at_first));
  const blender_manta_multigrid_Level fine = LEVEL(l - 1), coarse = LEVEL(l);
  std::vector<blender_manta_multigrid_Step> steps;
  if (l == 1) {
    steps.resize(mCoarseningPaths0.size());
    bld_multigrid_prepare_paths(
        &fine,
        &coarse,
        reinterpret_cast<const blender_manta_multigrid_Path *>(mCoarseningPaths0.data()),
        mCoarseningPaths0.size(),
        steps.data(),
        steps.size());
  }
  // for each coarse grid vertex V
  NumberKernel("knGenCoarseGridOperator", mx[l].size(), [&](const size_t begin, const size_t num) {
    if (l == 1) {
      bld_multigrid_coarsen_base(
          &fine,
          &coarse,
          begin,
          num,
          KINDS(mType[l - 1]),
          KINDS(mType[l]),
          LIST(mA[l - 1]),
          LIST(mA[l]),
          reinterpret_cast<const blender_manta_multigrid_Path *>(mCoarseningPaths0.data()),
          mCoarseningPaths0.size(),
          steps.data(),
          steps.size());
    }
    else {
      bld_multigrid_coarsen(&fine,
                            &coarse,
                            begin,
                            num,
                            KINDS(mType[l - 1]),
                            KINDS(mType[l]),
                            LIST(mA[l - 1]),
                            LIST(mA[l]));
    }
  });
}

void GridMg::smoothGS(int l, bool reversedOrder)
{
  // Multicolor Gauss-Seidel with two colors for the 5/7-point stencil on level 0
  // and with four/eight colors for the 9/27-point stencil on levels > 0.
  // Each bit stands for a cell of a 2x2x2 block, in the order x, y, z.
  std::vector<int> colors;
  if (l == 0) {
    colors = mIs3D ? std::vector<int>{0b01101001, 0b10010110} : std::vector<int>{0b1001, 0b0110};
  }
  else {
    for (int i = 0; i < (mIs3D ? 8 : 4); i++) {
      colors.push_back(1 << i);
    }
  }
  if (reversedOrder) {
    std::reverse(colors.begin(), colors.end());
  }

  // Divide grid into 2x2 blocks for parallelization
  const Vec3i blockSize = (mSize[l] + 1) / 2;
  const blender_manta_multigrid_Level level = LEVEL(l);
  for (const int color : colors) {
    NumberKernel(
        "knSmoothColor",
        IndexInt(blockSize.x) * blockSize.y * blockSize.z,
        [&](const size_t begin, const size_t num) {
          bld_multigrid_smooth(
              &level, begin, num, color, LIST(mx[l]), LIST(mb[l]), KINDS(mType[l]), LIST(mA[l]));
        });
  }
}

void GridMg::calcResidual(int l)
{
  const blender_manta_multigrid_Level level = LEVEL(l);
  NumberKernel("knCalcResidual", mr[l].size(), [&](const size_t begin, const size_t num) {
    bld_multigrid_residual(
        &level, begin, num, LIST(mr[l]), LIST(mx[l]), LIST(mb[l]), KINDS(mType[l]), LIST(mA[l]));
  });
}

Real GridMg::calcResidualNorm(int l)
{
  const Real res = IndexReduce::run_num(
      "knResidualNormSumSqr",
      mr[l].size(),
      Real(0),
      [&](const size_t begin, const size_t num, const Real sum) {
        return bld_multigrid_sum_squares(LIST_PART(mr[l]),
                                         reinterpret_cast<const uint8_t *>(mType[l].data()) +
                                             begin,
                                         num,
                                         sum);
      },
      [](const Real a, const Real b) { return a + b; });

  return std::sqrt(res);
}

// Standard conjugate gradients with Jacobi preconditioner
// Notes: Always run at double precision. Not parallelized since
//        coarsest level is assumed to be small.
void GridMg::solveCG(int l)
{
  const blender_manta_multigrid_Level level = LEVEL(l);
  const blender_manta_multigrid_Solved solved = bld_multigrid_solve(&level,
                                                                    LIST(mx[l]),
                                                                    LIST(mb[l]),
                                                                    KINDS(mType[l]),
                                                                    LIST(mA[l]),
                                                                    mCoarsestLevelAccuracy,
                                                                    LIST(mCGtmp1[l]),
                                                                    LIST(mCGtmp2[l]),
                                                                    LIST(mCGtmp3[l]),
                                                                    LIST(mCGtmp4[l]));

  if (solved.steps == 10000) {
    debMsg("GridMg::solveCG Warning: Reached maximum number of CG iterations", 1);
  }
  else {
    debMsg("GridMg::solveCG Info: Reached residual " << solved.residual << " in " << solved.steps
                                                     << " iterations",
           2);
  }
}

void GridMg::restrict(int l_dst, const std::vector<Real> &src, std::vector<Real> &dst) const
{
  const int l = l_dst;
  const blender_manta_multigrid_Level fine = LEVEL(l - 1), coarse = LEVEL(l);
  NumberKernel("knRestrict", dst.size(), [&](const size_t begin, const size_t num) {
    bld_multigrid_restrict(
        &fine, &coarse, begin, num, LIST(dst), LIST(src), KINDS(mType[l - 1]), KINDS(mType[l]));
  });
}

void GridMg::interpolate(int l_dst, const std::vector<Real> &src, std::vector<Real> &dst) const
{
  const int l = l_dst;
  const blender_manta_multigrid_Level fine = LEVEL(l), coarse = LEVEL(l + 1);
  NumberKernel("knInterpolate", dst.size(), [&](const size_t begin, const size_t num) {
    bld_multigrid_interpolate(
        &fine, &coarse, begin, num, LIST(dst), LIST(src), KINDS(mType[l]), KINDS(mType[l + 1]));
  });
}

};  // namespace Manta
