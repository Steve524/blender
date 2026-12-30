/* SPDX-FileCopyrightText: 2014 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `astar.blood`. Owns the memory of the graph and solution. */

#include <algorithm>
#include <cfloat>
#include <cstddef>

#include "BLI_astar.hh"
#include "BLI_listbase.hh"
#include "BLI_memarena.hh"

#include "blender_blood.h"

namespace blender {

/** `AstarLink` and `AstarListItem` in `astar.blood`. */
static_assert(sizeof(BLI_AStarGNLink) == 24 && offsetof(BLI_AStarGNLink, cost) == 8);
static_assert(sizeof(LinkData) == 24 && offsetof(LinkData, data) == 16);
static_assert(sizeof(BLI_AStarGNode) == sizeof(blender_astar_AstarNode));

void BLI_astar_node_init(BLI_AStarGraph *as_graph, const int node_index, void *custom_data)
{
  as_graph->nodes[node_index].custom_data = custom_data;
}

void BLI_astar_node_link_add(BLI_AStarGraph *as_graph,
                             const int node1_index,
                             const int node2_index,
                             const float cost,
                             void *custom_data)
{
  MemArena *mem = as_graph->mem;
  BLI_AStarGNLink *link = BLI_memarena_alloc<BLI_AStarGNLink>(mem);
  *link = {{node1_index, node2_index}, cost, custom_data};

  LinkData *ld = BLI_memarena_alloc<LinkData>(mem, 2);
  ld[0].data = ld[1].data = link;
  BLI_addtail(&as_graph->nodes[node1_index].neighbor_links, &ld[0]);
  BLI_addtail(&as_graph->nodes[node2_index].neighbor_links, &ld[1]);
}

int BLI_astar_node_link_other_node(BLI_AStarGNLink *lnk, const int idx)
{
  return (lnk->nodes[0] == idx) ? lnk->nodes[1] : lnk->nodes[0];
}

void BLI_astar_solution_init(BLI_AStarGraph *as_graph,
                             BLI_AStarSolution *as_solution,
                             void *custom_data)
{
  if (as_solution->mem == nullptr) {
    as_solution->mem = BLI_memarena_new(BLI_MEMARENA_STD_BUFSIZE, __func__);
  }
  /* else memarena should be cleared */

  MemArena *mem = as_solution->mem;
  const size_t node_num = size_t(as_graph->node_num);
  as_solution->steps = 0;
  as_solution->prev_nodes = BLI_memarena_alloc<int>(mem, node_num);
  as_solution->prev_links = BLI_memarena_alloc<BLI_AStarGNLink *>(mem, node_num);
  as_solution->custom_data = custom_data;
  as_solution->g_costs = BLI_memarena_alloc<float>(mem, node_num);
  as_solution->g_steps = BLI_memarena_alloc<int>(mem, node_num);
  /* Blood tracks the nodes that are done itself, so `done_nodes` isn't used. */
}

void BLI_astar_solution_clear(BLI_AStarSolution *as_solution)
{
  if (as_solution->mem) {
    BLI_memarena_clear(as_solution->mem);
  }
  as_solution->steps = 0;
  as_solution->prev_nodes = nullptr;
  as_solution->prev_links = nullptr;
  as_solution->custom_data = nullptr;
  as_solution->g_costs = nullptr;
  as_solution->g_steps = nullptr;
}

void BLI_astar_solution_free(BLI_AStarSolution *as_solution)
{
  if (as_solution->mem) {
    BLI_memarena_free(as_solution->mem);
    as_solution->mem = nullptr;
  }
}

void BLI_astar_graph_init(BLI_AStarGraph *as_graph, const int node_num, void *custom_data)
{
  if (as_graph->mem == nullptr) {
    as_graph->mem = BLI_memarena_new(BLI_MEMARENA_STD_BUFSIZE, __func__);
  }
  /* else memarena should be cleared */

  as_graph->node_num = node_num;
  as_graph->nodes = BLI_memarena_calloc<BLI_AStarGNode>(as_graph->mem, size_t(node_num));
  as_graph->custom_data = custom_data;
}

void BLI_astar_graph_free(BLI_AStarGraph *as_graph)
{
  if (as_graph->mem) {
    BLI_memarena_free(as_graph->mem);
    as_graph->mem = nullptr;
  }
}

bool BLI_astar_graph_solve(BLI_AStarGraph *as_graph,
                           const int node_index_src,
                           const int node_index_dst,
                           astar_f_cost f_cost_cb,
                           BLI_AStarSolution *r_solution,
                           const int max_steps)
{
  r_solution->steps = 0;
  std::fill_n(r_solution->g_costs, as_graph->node_num, FLT_MAX);
  r_solution->prev_nodes[node_index_src] = -1;
  r_solution->g_costs[node_index_src] = 0.0f;
  r_solution->g_steps[node_index_src] = 0;
  if (node_index_src == node_index_dst) {
    return true;
  }
  const int steps = bld_astar_solve(
      reinterpret_cast<const blender_astar_AstarNode *>(as_graph->nodes),
      as_graph->node_num,
      node_index_src,
      node_index_dst,
      max_steps,
      r_solution->prev_nodes,
      reinterpret_cast<uint64_t *>(r_solution->prev_links),
      r_solution->g_costs,
      r_solution->g_steps,
      uint64_t(as_graph),
      uint64_t(r_solution),
      uint64_t(f_cost_cb));
  r_solution->steps = steps;
  return steps != 0;
}

}  // namespace blender
