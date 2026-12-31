/* SPDX-FileCopyrightText: 2011 Tobias Pfaff, Nils Thuerey
 *
 * SPDX-License-Identifier: Apache-2.0 */

/** \file
 * Runs kernels of the Mantaflow solver that are written in Blood.
 *
 * It splits the cells like the kernels that Mantaflow generates, and calls a function with each
 * range of them.
 */

#pragma once

#include "grid.h"
#include "kernel.h"
#include "particle.h"

#include "blender_blood.h"

#include <initializer_list>
#include <memory>

namespace Manta {

static_assert(sizeof(Real) == sizeof(float), "The Blood kernels only support single precision");

/* Every slice is a pointer and a size. */

inline size_t cells_num(const GridBase &grid)
{
  return size_t(grid.getSizeX()) * size_t(grid.getSizeY()) * size_t(grid.getSizeZ());
}

template<typename T> struct BloodType {
  using type = T;
};
template<> struct BloodType<Vec3> {
  using type = blender_manta_Vec3;
};

template<typename T> typename BloodType<T>::type *blood_data(Grid<T> &grid)
{
  return reinterpret_cast<typename BloodType<T>::type *>(&grid[0]);
}

/* Grids only give copies of their values if they are constant. */
template<typename T> const typename BloodType<T>::type *blood_data(const Grid<T> &grid)
{
  return blood_data(const_cast<Grid<T> &>(grid));
}

#define GRID(grid) blood_data(grid), cells_num(grid)
/** The same for a pointer that can be null. Then there are no cells. */
#define GRID_OR_NONE(grid) \
  ((grid) ? blood_data(*(grid)) : nullptr), ((grid) ? cells_num(*(grid)) : 0)
/* Blood doesn't change a list that is also passed as another argument, while C++ kernels can get
 * the same grid twice. */

template<typename A, typename B> bool is_same_grid(const Grid<A> *a, const Grid<B> *b)
{
  return a && b && static_cast<const void *>(blood_data(*a)) == blood_data(*b);
}
inline bool has_same_grid(const std::initializer_list<const Grid<Real> *> grids)
{
  for (const Grid<Real> *const *a = grids.begin(); a != grids.end(); a++) {
    for (const Grid<Real> *const *b = a + 1; b != grids.end(); b++) {
      if (is_same_grid(*a, *b)) {
        return true;
      }
    }
  }
  return false;
}
/** No cells if a kernel changes the grid `changed` in place. */
#define GRID_UNLESS_SAME(grid, changed) \
  (is_same_grid(&(grid), &(changed)) ? nullptr : blood_data(grid)), \
      (is_same_grid(&(grid), &(changed)) ? 0 : cells_num(grid))

/**
 * A copy of a grid if it is the same as one of the `others`, or else the grid itself. This is for
 * kernels that only look at the same cell of both, or that write values which the others replace.
 */
template<typename T> class SeparateGrid {
  std::unique_ptr<Grid<T>> copy;
  Grid<T> *grid;

 public:
  template<typename... Others>
  SeparateGrid(const Grid<T> *grid, const Grid<Others> *...others)
      : grid(const_cast<Grid<T> *>(grid))
  {
    if ((is_same_grid(grid, others) || ...)) {
      copy = std::make_unique<Grid<T>>(*grid);
      this->grid = copy.get();
    }
  }
  Grid<T> *get() const
  {
    return grid;
  }
  Grid<T> &operator*() const
  {
    return *grid;
  }
};

/** The cells that a part of an #IndexKernel is for. */
#define PART(grid) (blood_data(grid) + begin), num
#define PART_OR_NONE(grid) ((grid) ? blood_data(*(grid)) + begin : nullptr), ((grid) ? num : 0)

inline const blender_manta_Particle *blood_particles(const BasicParticleSystem &parts)
{
  static_assert(sizeof(BasicParticleData) == sizeof(blender_manta_Particle));
  return parts.size() ? reinterpret_cast<const blender_manta_Particle *>(&parts[0]) : nullptr;
}
template<typename T> typename BloodType<T>::type *blood_values(ParticleDataImpl<T> &data)
{
  return data.size() ? reinterpret_cast<typename BloodType<T>::type *>(&data[0]) : nullptr;
}
template<typename T>
const typename BloodType<T>::type *blood_values(const ParticleDataImpl<T> &data)
{
  return blood_values(const_cast<ParticleDataImpl<T> &>(data));
}

/** All particles of a system, or all values of particle data. */
#define PARTICLES(parts) blood_particles(parts), size_t((parts).size())
#define MUTABLE_PARTICLES(parts) \
  const_cast<blender_manta_Particle *>(blood_particles(parts)), size_t((parts).size())
#define VALUES(data) blood_values(data), size_t((data).size())
#define VALUES_OR_NONE(data) \
  ((data) ? blood_values(*(data)) : nullptr), ((data) ? size_t((data)->size()) : 0)

inline blender_manta_Vec3 blood_vec(const Vec3 &v)
{
  return {v.x, v.y, v.z};
}

inline blender_manta_Size blood_size(const GridBase &grid)
{
  return {grid.getSizeX(), grid.getSizeY(), grid.getSizeZ(), int(grid.getStrideZ())};
}

/** Loops over the cells that are at least `border` away from the end of the grid. */
struct CellKernel : public KernelBase {
  template<typename Fn>
  CellKernel(const char *name, const GridBase &grid, const int border, const Fn &fn)
      : KernelBase(&grid, border)
  {
    debMsg("Executing kernel " << name << " ", 3);
    debMsg("Kernel range" << " x " << maxX << " y " << maxY << " z " << minZ << " - " << maxZ
                          << " ",
           4);
    const bool along_z = maxZ > 1;
    const blender_manta_Size size = blood_size(grid);
    tbb::parallel_for(along_z ? tbb::blocked_range<IndexInt>(minZ, maxZ) :
                                tbb::blocked_range<IndexInt>(border, maxY),
                      [&](const tbb::blocked_range<IndexInt> &r) {
                        const blender_manta_Range range = {
                            size, border, maxX, maxY, along_z, int(r.begin()), int(r.end())};
                        fn(range);
                      });
  }
};

/** Loops over all cells, with the first index and the number of cells of each part. */
struct IndexKernel : public KernelBase {
  template<typename Fn>
  IndexKernel(const char *name, const GridBase &grid, const Fn &fn) : KernelBase(&grid, 0)
  {
    debMsg("Executing kernel " << name << " ", 3);
    debMsg("Kernel range" << " x " << maxX << " y " << maxY << " z " << minZ << " - " << maxZ
                          << " ",
           4);
    tbb::parallel_for(tbb::blocked_range<IndexInt>(0, size),
                      [&](const tbb::blocked_range<IndexInt> &r) {
                        fn(size_t(r.begin()), size_t(r.end() - r.begin()));
                      });
  }
};

/** Loops over numbers up to `size`, for example of particles. */
struct NumberKernel : public KernelBase {
  template<typename Fn>
  NumberKernel(const char *name, const IndexInt num, const Fn &fn) : KernelBase(num)
  {
    debMsg("Executing kernel " << name << " ", 3);
    debMsg("Kernel range" << " size " << size << " ", 4);
    tbb::parallel_for(tbb::blocked_range<IndexInt>(0, size),
                      [&](const tbb::blocked_range<IndexInt> &r) {
                        fn(size_t(r.begin()), size_t(r.end() - r.begin()));
                      });
  }
};

/**
 * Loops over cells like #CellKernel and collects a result. `fn` continues from the result of the
 * cells before the range, so that sums are rounded like in C++.
 */
template<typename Result, typename Fn, typename Join> struct CellReduceBody : public KernelBase {
  const blender_manta_Range &whole;
  const Result &start;
  const Fn &fn;
  const Join &join_results;
  Result result;

  CellReduceBody(const KernelBase &base,
                 const blender_manta_Range &whole,
                 const Result &start,
                 const Fn &fn,
                 const Join &join_results)
      : KernelBase(base),
        whole(whole),
        start(start),
        fn(fn),
        join_results(join_results),
        result(start)
  {
  }
  CellReduceBody(CellReduceBody &o, tbb::split)
      : KernelBase(o),
        whole(o.whole),
        start(o.start),
        fn(o.fn),
        join_results(o.join_results),
        result(o.start)
  {
  }
  void operator()(const tbb::blocked_range<IndexInt> &r)
  {
    blender_manta_Range range = whole;
    range.begin = int(r.begin());
    range.end = int(r.end());
    fn(range, result);
  }
  void join(const CellReduceBody &o)
  {
    join_results(result, o.result);
  }
};

struct CellReduce : public KernelBase {
  CellReduce(const GridBase &grid, const int border) : KernelBase(&grid, border) {}

  template<typename Result, typename Fn, typename Join>
  static Result run(const char *name,
                    const GridBase &grid,
                    const int border,
                    const Result &start,
                    const Fn &fn,
                    const Join &join)
  {
    const CellReduce base(grid, border);
    debMsg("Executing kernel " << name << " ", 3);
    debMsg("Kernel range" << " x " << base.maxX << " y " << base.maxY << " z " << base.minZ
                          << " - " << base.maxZ << " ",
           4);
    const bool along_z = base.maxZ > 1;
    const blender_manta_Range whole = {
        blood_size(grid), border, base.maxX, base.maxY, along_z, 0, 0};
    CellReduceBody<Result, Fn, Join> body(base, whole, start, fn, join);
    tbb::parallel_reduce(along_z ? tbb::blocked_range<IndexInt>(base.minZ, base.maxZ) :
                                   tbb::blocked_range<IndexInt>(border, base.maxY),
                         body);
    return body.result;
  }
};

/** Loops over all cells like #IndexKernel, and collects a result like #CellReduce. */
struct IndexReduce {
  template<typename Result, typename Fn, typename Join> struct Body {
    const Result &start;
    const Fn &fn;
    const Join &join_results;
    Result result;

    Body(const Result &start, const Fn &fn, const Join &join_results)
        : start(start), fn(fn), join_results(join_results), result(start)
    {
    }
    Body(Body &o, tbb::split) : Body(o.start, o.fn, o.join_results) {}
    void operator()(const tbb::blocked_range<IndexInt> &r)
    {
      result = fn(size_t(r.begin()), size_t(r.end() - r.begin()), result);
    }
    void join(const Body &o)
    {
      result = join_results(result, o.result);
    }
  };

  /** `fn` gets the result so far, and returns the one with a part of the cells in it. */
  template<typename Result, typename Fn, typename Join>
  static Result run_num(
      const char *name, const IndexInt num, const Result &start, const Fn &fn, const Join &join)
  {
    debMsg("Executing kernel " << name << " ", 3);
    Body<Result, Fn, Join> body(start, fn, join);
    tbb::parallel_reduce(tbb::blocked_range<IndexInt>(0, num), body);
    return body.result;
  }

  template<typename Result, typename Fn, typename Join>
  static Result run(
      const char *name, const GridBase &grid, const Result &start, const Fn &fn, const Join &join)
  {
    return run_num(name, IndexInt(cells_num(grid)), start, fn, join);
  }
};

}  // namespace Manta
