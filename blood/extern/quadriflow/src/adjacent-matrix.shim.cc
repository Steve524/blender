/* SPDX-FileCopyrightText: 2018 Jingwei Huang, Yichao Zhou, Matthias Niessner, Jonathan Shewchuk and
 * Leonidas Guibas
 *
 * SPDX-License-Identifier: MIT */

/* C++ side of `adjacent-matrix.blood`. */

#include "adjacent-matrix.hpp"
#include "dedge.hpp"

#include "blender_blood.h"

namespace qflow {

void generate_adjacency_matrix_uniform(const MatrixXi& F, const VectorXi& V2E, const VectorXi& E2E,
                                       const VectorXi& nonManifold, AdjacentMatrix& adj) {
    std::vector<uint32_t> offsets(V2E.size() + 1);
    std::vector<int> neighbors(size_t(E2E.size()) * 2);
    bld_qflow_find_neighbors(reinterpret_cast<const int(*)[3]>(F.data()), F.cols(), V2E.data(), V2E.size(),
                             E2E.data(), E2E.size(), offsets.data(), offsets.size(), neighbors.data(),
                             neighbors.size());
    adj.resize(V2E.size());
    for (size_t i = 0; i < adj.size(); ++i) {
        adj[i].insert(adj[i].end(), neighbors.begin() + offsets[i], neighbors.begin() + offsets[i + 1]);
    }
}

} // namespace qflow
