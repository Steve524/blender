/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* C++ side of `sort.blood`. */

#include "bvh/sort.h"

#include "util/task.h"

#include "sort.hh"

CCL_NAMESPACE_BEGIN

/* `job_end` is the last one. */
static void sort_threaded(TaskPool *task_pool,
                          const cycles_boundbox_Reference *refs,
                          const int size,
                          cycles_bvh_sort_Key *keys,
                          const int job_start,
                          const int job_end)
{
  if (job_end - job_start < BVH_SORT_THRESHOLD) {
    /* Number of reference low enough, faster to finish the job
     * in one thread rather than to spawn more threads. */
    if (job_start < job_end) {
      bld_bvh_sort_keys(refs, size, keys + job_start, job_end + 1 - job_start);
    }
    return;
  }
  int start = job_start;
  int end = job_end;
  while (start < end) {
    int left = 0;
    int right = 0;
    bld_bvh_sort_step(refs, size, keys + start, end + 1 - start, &left, &right);
    left += start;
    right += start;
    /* We only create one new task here to reduce downside effects of latency in TaskScheduler.
     * So generally current thread keeps working on the left part of the array, and we create new
     * task for the right side. However, if there's nothing to be done in the left side of the
     * array we don't create any tasks and make it so current thread works on the right side. */
    if (start < right) {
      if (left < end) {
        task_pool->push([task_pool, refs, size, keys, left, end] {
          sort_threaded(task_pool, refs, size, keys, left, end);
        });
      }
      end = right;
    }
    else {
      start = left;
    }
  }
}

void bvh_sort_keys(const BVHReference *refs, const int size, cycles_bvh_sort_Key *keys)
{
  const cycles_boundbox_Reference *blood_refs = to_blood(const_cast<BVHReference *>(refs));
  if (size < BVH_SORT_THRESHOLD) {
    /* It is important to not use any mutex if array is small enough, otherwise we end up in
     * situation when we're going to sleep far too often. */
    bld_bvh_sort_keys(blood_refs, size, keys, size);
  }
  else {
    TaskPool task_pool;
    sort_threaded(&task_pool, blood_refs, size, keys, 0, size - 1);
    task_pool.wait_work();
  }
}

void bvh_reference_sort(const int start,
                        const int end,
                        BVHReference *data,
                        const int dim,
                        const BVHUnaligned *unaligned_heuristic,
                        const Transform *aligned_space)
{
  const int size = end - start;
  if (size < 2) {
    return;
  }
  BVHReference *refs = data + start;
  const vector<BoundBox> aligned = aligned_bounds(refs, size, unaligned_heuristic, aligned_space);

  cycles_bvh_sort_Key few[256];
  vector<cycles_bvh_sort_Key> many;
  cycles_bvh_sort_Key *keys = few;
  if (size > 256) {
    many.resize(size);
    keys = many.data();
  }
  bld_bvh_sort_fill(to_blood(refs),
                    size,
                    to_blood(const_cast<BoundBox *>(aligned.data())),
                    aligned.size(),
                    dim,
                    true,
                    keys,
                    size);
  bvh_sort_keys(refs, size, keys);
  bld_bvh_sort_apply(to_blood(refs), size, keys, size);
}

CCL_NAMESPACE_END
