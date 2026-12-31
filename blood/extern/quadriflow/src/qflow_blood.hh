/* SPDX-FileCopyrightText: 2018 Jingwei Huang, Yichao Zhou, Matthias Niessner, Jonathan Shewchuk and
 * Leonidas Guibas
 *
 * SPDX-License-Identifier: MIT */

/* Gives the matrices and lists of QuadriFlow to Blood. */

#pragma once

#include <cstdint>
#include <vector>

#include "adjacent-matrix.hpp"
#include "field-math.hpp"

#include "blender_blood.h"

namespace qflow {

/** The links of all vertices behind each other, and where those of each vertex start. */
struct FlatLinks {
    std::vector<blender_qflow_Link> links;
    std::vector<uint32_t> offsets;

    FlatLinks(const AdjacentMatrix& adj) {
        size_t num = 0;
        for (auto& i : adj) num += i.size();
        links.reserve(num);
        offsets.reserve(adj.size() + 1);
        offsets.push_back(0);
        for (auto& i : adj) {
            for (auto& link : i) links.push_back({link.id, link.weight});
            offsets.push_back(uint32_t(links.size()));
        }
    }
};

inline std::vector<int> flatten(const std::vector<std::vector<int>>& phases) {
    std::vector<int> r;
    for (auto& p : phases) r.insert(r.end(), p.begin(), p.end());
    return r;
}

inline const double (*vectors(const MatrixXd& m))[3] {
    return reinterpret_cast<const double(*)[3]>(m.data());
}

inline double (*vectors(MatrixXd& m))[3] {
    return reinterpret_cast<double(*)[3]>(m.data());
}

inline const double (*pairs(const MatrixXd& m))[2] {
    return reinterpret_cast<const double(*)[2]>(m.data());
}

inline const int (*pairs(const MatrixXi& m))[2] {
    return reinterpret_cast<const int(*)[2]>(m.data());
}

inline const double (*vectors(const std::vector<Vector3d>& v))[3] {
    static_assert(sizeof(Vector3d) == sizeof(double[3]));
    return reinterpret_cast<const double(*)[3]>(v.data());
}

inline const int (*pairs(const std::vector<DEdge>& v))[2] {
    static_assert(sizeof(DEdge) == sizeof(int[2]));
    return reinterpret_cast<const int(*)[2]>(v.data());
}

inline const int (*pairs(const std::vector<Vector2i>& v))[2] {
    return reinterpret_cast<const int(*)[2]>(v.data());
}

inline int (*pairs(std::vector<Vector2i>& v))[2] {
    return reinterpret_cast<int(*)[2]>(v.data());
}

inline const int (*triples(const std::vector<Vector3i>& v))[3] {
    return reinterpret_cast<const int(*)[3]>(v.data());
}

inline int (*pairs(MatrixXi& m))[2] {
    return reinterpret_cast<int(*)[2]>(m.data());
}

inline int (*triples(std::vector<Vector3i>& v))[3] {
    return reinterpret_cast<int(*)[3]>(v.data());
}

} // namespace qflow
