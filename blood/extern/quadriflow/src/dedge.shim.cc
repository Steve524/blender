/* SPDX-FileCopyrightText: 2018 Jingwei Huang, Yichao Zhou, Matthias Niessner, Jonathan Shewchuk and
 * Leonidas Guibas
 *
 * SPDX-License-Identifier: MIT */

/* C++ side of `dedge.blood`. Leaves out `remove_nonmanifold`, which nothing uses. */

#include "dedge.hpp"

#include <stdexcept>

#include "blender_blood.h"

namespace qflow {

static void link_edges(const int* faces, size_t faces_num, int corners, size_t vertices_num,
                       int* first_edge, int* opposite, VectorXi& boundary, VectorXi& nonManifold) {
    boundary.resize(vertices_num);
    nonManifold.resize(vertices_num);
    if (!bld_qflow_link_edges(faces, faces_num, corners, first_edge, vertices_num, opposite, faces_num,
                              boundary.data(), vertices_num, nonManifold.data(), vertices_num)) {
        throw std::runtime_error("Mesh data contains an out-of-bounds vertex reference!");
    }
}

bool compute_direct_graph(MatrixXd& V, MatrixXi& F, VectorXi& V2E, VectorXi& E2E, VectorXi& boundary,
                          VectorXi& nonManifold) {
    V2E.resize(V.cols());
    E2E.resize(F.size());
    link_edges(F.data(), F.size(), F.rows(), V.cols(), V2E.data(), E2E.data(), boundary, nonManifold);
    return true;
}

void compute_direct_graph_quad(std::vector<Vector3d>& V, std::vector<Vector4i>& F, std::vector<int>& V2E,
                               std::vector<int>& E2E, VectorXi& boundary, VectorXi& nonManifold) {
    V2E.resize(V.size());
    E2E.resize(F.size() * 4);
    link_edges(reinterpret_cast<const int*>(F.data()), F.size() * 4, 4, V.size(), V2E.data(), E2E.data(),
               boundary, nonManifold);
}

} // namespace qflow
