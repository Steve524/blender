/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pythonintern
 *
 * Bloodclay: updates the scene after an operator only when something can depend on it.
 *
 * Python updates the whole scene after every `bpy.ops` call. Adding 1,000 objects with one call
 * each rebuilt the dependency graph 1,000 times, for all objects so far. Without a window, a few
 * operators that only add or select things now leave that for later. The update runs before
 * anything else that Python does, except for a short list of things that it can't change. So what
 * isn't on the list is slower, but never wrong.
 */

#pragma once

#include "RNA_types.hh"

namespace blender {

struct bContext;
struct wmOperatorType;

/** An update was left for later. Only read this through the functions below. */
extern bool bpy_deferred_update_pending;

/** Runs the update that was left for later. */
void bpy_deferred_update_run();

/** If the update can't change what this operator does, and can wait until after it. */
[[nodiscard]] bool bpy_deferred_update_supports_operator(bContext *C, const char *idname);

/** If the update can't change this property or function, and isn't changed by using it now. */
[[nodiscard]] bool bpy_deferred_update_is_independent(const PointerRNA &ptr,
                                                      const char *identifier);

/** Call this before Python uses a property or function of `ptr`. Without a name, it always runs. */
inline void bpy_deferred_update_ensure(const PointerRNA &ptr, const char *identifier)
{
  if (bpy_deferred_update_pending) [[unlikely]] {
    if (!identifier || !bpy_deferred_update_is_independent(ptr, identifier)) {
      bpy_deferred_update_run();
    }
  }
}

}  // namespace blender
