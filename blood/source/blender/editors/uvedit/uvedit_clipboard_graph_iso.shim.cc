/* SPDX-FileCopyrightText: 2019 Stefano Quer
 * SPDX-FileCopyrightText: 2022 Blender Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

/* C++ side of `uvedit_clipboard_graph_iso.blood`: the graph that `uvedit_clipboard.cc` fills in.
 */

#include <algorithm>

#include "BLI_array.hh"
#include "BLI_assert.hh"

#include "MEM_guardedalloc.h"

#include "uvedit_clipboard_graph_iso.hh"

#include "blender_blood.h"

namespace blender {

GraphISO::GraphISO(int n)
{
  this->n = n;
  label = MEM_new_array_uninitialized<uint>(n, __func__);
  adjmat = MEM_new_array_uninitialized<uint8_t *>(std::max(n, 1), __func__);
  /* All rows are in one allocation, for Blood. */
  adjmat[0] = MEM_new_array_zeroed<uint8_t>(size_t(n) * size_t(n), __func__);
  for (int i = 1; i < n; i++) {
    adjmat[i] = adjmat[0] + size_t(n) * size_t(i);
  }
  degree = nullptr;
}

GraphISO::~GraphISO()
{
  MEM_delete(adjmat[0]);
  MEM_delete(adjmat);
  MEM_delete(label);
}

void GraphISO::add_edge(int v, int w)
{
  BLI_assert(v != w);
  adjmat[v][w] = 1;
  adjmat[w][v] = 1;
}

static size_t adjacent_num(const GraphISO &g)
{
  return size_t(g.n) * size_t(g.n);
}

/** Uses the sort of the standard library, since the order of vertices with the same degree
 * matters. */
static Array<int> vertices_by_degree(const GraphISO &g)
{
  Array<uint> degrees(g.n, 0);
  bld_uvedit_clipboard_graph_iso_degrees(
      g.adjmat[0], adjacent_num(g), degrees.data(), degrees.size());
  Array<int> order(g.n);
  for (const int i : order.index_range()) {
    order[i] = i;
  }
  std::sort(order.begin(), order.end(), [&](const int a, const int b) {
    return degrees[a] < degrees[b];
  });
  return order;
}

bool ED_uvedit_clipboard_maximum_common_subgraph(
    GraphISO *g0, GraphISO *g1, int solution[][2], int *solution_length, bool *r_search_abandoned)
{
  if (bld_uvedit_clipboard_graph_iso_is_same(g0->adjmat[0],
                                             adjacent_num(*g0),
                                             g0->label,
                                             g0->n,
                                             g1->adjmat[0],
                                             adjacent_num(*g1),
                                             g1->label,
                                             g1->n))
  {
    for (int i = 0; i < g0->n; i++) {
      solution[i][0] = i;
      solution[i][1] = i;
    }
    *solution_length = g0->n;
    return true;
  }

  const int min_size = std::min(g0->n, g1->n);
  if (min_size >= UINT8_MAX - 2) {
    return false;
  }

  const Array<int> order_0 = vertices_by_degree(*g0);
  const Array<int> order_1 = vertices_by_degree(*g1);
  blender_uvedit_graph_iso_Result result = {};
  const bool found = bld_uvedit_clipboard_graph_iso_search(g0->adjmat[0],
                                                           adjacent_num(*g0),
                                                           g0->label,
                                                           g0->n,
                                                           order_0.data(),
                                                           order_0.size(),
                                                           g1->adjmat[0],
                                                           adjacent_num(*g1),
                                                           g1->label,
                                                           g1->n,
                                                           order_1.data(),
                                                           order_1.size(),
                                                           solution,
                                                           min_size,
                                                           &result);
  *solution_length = result.num;
  if (result.is_abandoned) {
    *r_search_abandoned = true;
  }
  return found;
}

}  // namespace blender
