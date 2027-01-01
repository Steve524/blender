# SPDX-FileCopyrightText: 2027 Bloodclay Authors
#
# SPDX-License-Identifier: Apache-2.0

"""
Array work for the exporter. Every function here gives the same bytes as the slower code it replaced.

Arrays of vectors are N rows by 3 columns. Numpy is slow when it works along the 3, so this goes column by column.
"""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..com.gltf2_blender_utils import fast_structured_np_unique


def run_all(func, items, size):
    """
    [func(i) for i in items], on several threads when there are enough rows (size) to make up for starting them.
    func must only do numpy work: Blender data can't be used from other threads.
    """
    workers = min(len(items), os.process_cpu_count() or 1, 8)
    if workers < 2 or size < 20000:
        return [func(i) for i in items]
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(func, items))


def shape_key_normals(key_block):
    """key_block.normals_split_get(), as an array that can't be changed"""
    if not key_block.id_data.user.loops:
        return np.empty(0, dtype=np.float32)
    return np.frombuffer(key_block.normals_split_get_vector(), dtype=np.float32)


def zup2yup(array):
    """x,y,z -> x,z,-y"""
    y = array[:, 1].copy()
    array[:, 1] = array[:, 2]
    np.multiply(y, -1, out=array[:, 2])


def normalize_vecs(vectors):
    norms = vectors[:, 0] * vectors[:, 0]
    norms += vectors[:, 1] * vectors[:, 1]
    norms += vectors[:, 2] * vectors[:, 2]
    np.sqrt(norms, out=norms)
    norms[norms == 0] = 1  # Leave these as they are.
    for i in range(3):
        vectors[:, i] /= norms


def nonzero_rows(array):
    """np.any(array, axis=1)"""
    result = array[:, 0] != 0
    for i in range(1, array.shape[1]):
        result |= array[:, i] != 0
    return result


def min_max(array):
    """np.amin and np.amax with axis=0, as lists"""
    columns = [array[:, i] for i in range(array.shape[1])]
    return [c.min().item() for c in columns], [c.max().item() for c in columns]


def clear_negative_zeros(dots):
    """-0.0 and 0.0 are the same value with different bytes. Make them equal, so that unique_dots sees no difference."""
    for name in dots.dtype.names:
        if dots.dtype[name].kind == 'f':
            column = dots[name]
            column[column == 0] = 0


def unique_dots(dots, apart, order, corners=None, is_plain=False):
    """
    Find the dots that differ from each other. Same order as fast_structured_np_unique, which sorts whole dots by their
    bytes. With many shape keys a dot is hundreds of bytes, but nearly all dots are decided by the first few.

    dots: structured array, without negative zeros.
    apart: {name: N by 3 float array}, for fields that are too big to keep inside dots.
    order: names of the fields, also the ones in apart. Fields that are only in dots come after them.
    corners: which dots to use, and how often. None is every dot once.
    is_plain: an add-on can have changed the types. Nothing is in apart then.

    Return the index of one dot for each different dot, and for each corner its place in that list.
    """
    if is_plain or dots.dtype.itemsize % 4:
        used = dots if corners is None else dots[corners]
        _, first, inverse = fast_structured_np_unique(used, return_index=True, return_inverse=True)
        return first if corners is None else corners[first], inverse

    if corners is None:
        rows = np.arange(len(dots))
    else:
        used = np.zeros(len(dots), dtype=bool)
        used[corners] = True
        rows = np.flatnonzero(used)

    # See everything as columns of 32 bits, most important first.
    words = dots.view(np.uint32).reshape(len(dots), dots.dtype.itemsize // 4)
    blocks = [words, *(array.view(np.uint32) for array in apart.values())]
    columns = []
    for name in [*order, *(n for n in dots.dtype.names if n not in order)]:
        if name in apart:
            columns.extend(apart[name].view(np.uint32).T)
        elif dots.dtype.fields[name][1] % 4 == 0:  # Four bytes of a color share one column.
            columns.append(words[:, dots.dtype.fields[name][1] // 4])
    if len(columns) == 2:
        columns.reverse()  # fast_structured_np_unique sees 8 bytes as one number, and its last bytes count most.

    # Sort by the first two columns.
    key = columns[0][rows].astype(np.uint64)
    if len(columns) > 1:
        key = (key << 32) | columns[1][rows]
    sort = np.argsort(key)
    rows = rows[sort]
    key = key[sort]
    is_new = np.ones(len(rows), dtype=bool)
    is_new[1:] = key[1:] != key[:-1]

    # Look for dots that are equal to the one before in those two columns, but not in the others.
    same = np.flatnonzero(~is_new)
    this, previous = rows[same], rows[same - 1]

    def differs(block):
        a, b = block.take(this, axis=0), block.take(previous, axis=0)
        result = a[:, 0] != b[:, 0]
        for i in range(1, a.shape[1]):
            result |= a[:, i] != b[:, i]
        return result

    different = np.zeros(len(same), dtype=bool)
    if len(same) and len(columns) > 2:
        for result in run_all(differs, blocks, len(same)):
            different |= result

    if different.any():
        # Sort the groups that have such dots by the other columns too.
        group = np.cumsum(is_new) - 1
        unfinished = np.zeros(group[-1] + 1, dtype=bool)
        unfinished[group[same[different]]] = True
        places = np.flatnonzero(unfinished[group])
        part = rows[places]
        group = group[places]
        columns = columns[2:]

        while columns:
            same_group = group[1:] == group[:-1]

            def splits(column):
                value = column[part]
                return bool((same_group & (value[1:] != value[:-1])).any())

            splitting = run_all(splits, columns, len(part))
            if True not in splitting:
                break
            i = splitting.index(True)
            key = (group.astype(np.uint64) << 32) | columns[i][part]
            sort = np.argsort(key)
            part = part[sort]
            key = key[sort]
            group = np.zeros(len(part), dtype=np.int64)
            group[1:] = np.cumsum(key[1:] != key[:-1])
            columns = columns[i + 1:]

        rows[places] = part
        is_new[places[1:]] = group[1:] != group[:-1]

    place = np.empty(len(dots), dtype=np.int64)
    place[rows] = np.cumsum(is_new) - 1
    return rows[is_new], place if corners is None else place[corners]


def joints_and_weights(vertices, group_to_joint, min_influence, no_joint):
    """
    Joints and weights of each vertex, with the highest weight first. Both are V by (4 * number of joint sets).
    Vertices without any joint get no_joint. Also return whether there are such vertices.
    """
    groups = [[(g.group, g.weight) for g in v.groups] for v in vertices]
    counts = np.fromiter(map(len, groups), np.int64, len(groups))
    vertex = np.repeat(np.arange(len(groups)), counts)
    group = np.fromiter((g for gs in groups for g, _ in gs), np.int64, len(vertex))
    weight = np.fromiter((w for gs in groups for _, w in gs), np.float64, len(vertex))

    # Unknown groups, and groups that are not a joint, are -1.
    to_joint = np.array([-1 if j is None else j for j in group_to_joint] + [-1], dtype=np.int64)
    joint = to_joint[np.minimum(group, len(to_joint) - 1)]
    keep = ~(weight <= min_influence) & (joint >= 0)
    vertex, joint, weight = vertex[keep], joint[keep], weight[keep]
    sort = np.lexsort((-weight, vertex))  # Equal weights stay in the same order.
    vertex, joint, weight = vertex[sort], joint[sort], weight[sort]

    counts = np.bincount(vertex, minlength=len(groups))
    unassigned = np.flatnonzero(counts == 0)
    max_influences = max(counts.max(initial=0), 1 if len(unassigned) else 0)
    width = (int(max_influences) + 3) // 4 * 4

    joints = np.zeros((len(groups), width), dtype=np.int64)
    weights = np.zeros((len(groups), width), dtype=np.float32)
    column = np.arange(len(vertex)) - (np.cumsum(counts) - counts)[vertex]
    joints[vertex, column] = joint
    weights[vertex, column] = weight
    if len(unassigned):
        joints[unassigned, 0] = no_joint
        weights[unassigned, 0] = 1.0
    return joints, weights, len(unassigned) > 0
