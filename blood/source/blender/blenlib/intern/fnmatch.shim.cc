/* SPDX-FileCopyrightText: 1991, 1992, 1993, 1996, 1997 Free Software Foundation, Inc.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `fnmatch.blood`. */

#ifdef WIN32

#  ifndef _GNU_SOURCE
#    define _GNU_SOURCE 1
#  endif

#  include <cstring>

#  include "BLI_fnmatch.hh"

#  include "blender_blood.h"

/* The values used in `fnmatch.blood`. */
static_assert(FNM_FILE_NAME == 1 && FNM_NOESCAPE == 2 && FNM_PERIOD == 4 && FNM_LEADING_DIR == 8 &&
              FNM_CASEFOLD == 16 && FNM_NOMATCH == 1);

int fnmatch(const char *pattern, const char *string, int flags)
{
  return bld_fnmatch_fnmatch(reinterpret_cast<const uint8_t *>(pattern),
                             strlen(pattern),
                             reinterpret_cast<const uint8_t *>(string),
                             strlen(string),
                             flags);
}

#endif /* WIN32 */
