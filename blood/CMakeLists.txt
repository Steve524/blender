# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# Builds every `.blood` file here into one shared library, `blender_blood`.
# See `blood/README.md`.

find_program(BLOOD_EXECUTABLE blood HINTS "$ENV{LOCALAPPDATA}/Programs/Blood/bin" "$ENV{HOME}/.blood/bin")
# Without `NO_CMAKE_PATH` the prebuilt libraries would offer their own SYCL-only Clang.
find_program(BLOOD_CLANG NAMES clang clang-22 clang-21 clang-20 clang-19 clang-18 clang-17 clang-16 HINTS "$ENV{ProgramFiles}/LLVM/bin" NO_CMAKE_PATH)
mark_as_advanced(BLOOD_EXECUTABLE BLOOD_CLANG)
if(NOT BLOOD_EXECUTABLE OR NOT BLOOD_CLANG)
  message(FATAL_ERROR
    "WITH_BLOOD needs the Blood compiler and Clang 16+. "
    "Install them, set BLOOD_EXECUTABLE and BLOOD_CLANG, or use -DWITH_BLOOD=OFF for the C++ code."
  )
endif()

file(GLOB_RECURSE _blood_sources CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.blood)

set(_header ${CMAKE_CURRENT_BINARY_DIR}/blender_blood.h)
set(_library ${CMAKE_CURRENT_BINARY_DIR}/${CMAKE_SHARED_LIBRARY_PREFIX}blender_blood${CMAKE_SHARED_LIBRARY_SUFFIX})
set(_outputs ${_library} ${_header})
if(WIN32)
  set(_link_library ${CMAKE_CURRENT_BINARY_DIR}/blender_blood.lib)
  list(APPEND _outputs ${_link_library})
else()
  set(_link_library ${_library})
endif()

# Tests and build-time tools need the library beside them. Visual Studio adds a folder per configuration.
set(_tools_dir ${EXECUTABLE_OUTPUT_PATH})
if(GENERATOR_IS_MULTI_CONFIG)
  set(_tools_dir ${EXECUTABLE_OUTPUT_PATH}/$<CONFIG>)
endif()
set(_tests_dir ${TESTS_OUTPUT_DIR})
if(UNIX AND NOT APPLE)
  # Linux programs look in `lib` beside them instead, in the build and install folders alike.
  # Blender only sets this up when it uses its prebuilt libraries.
  string(APPEND _tools_dir "/lib")
  string(APPEND _tests_dir "/lib")
  set(CMAKE_SKIP_BUILD_RPATH FALSE PARENT_SCOPE)
  foreach(_rpath CMAKE_BUILD_RPATH CMAKE_INSTALL_RPATH)
    if(NOT "$ORIGIN/lib" IN_LIST ${_rpath})
      set(${_rpath} ${${_rpath}} "$ORIGIN/lib" PARENT_SCOPE)
    endif()
  endforeach()
endif()

# Blood targets AVX2 by default. Blender itself only needs SSE4.2.
set(_blood_env BLOOD_CC=${BLOOD_CLANG})
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  list(APPEND _blood_env BLOOD_CPU=x86-64-v2)
endif()

add_custom_command(
  OUTPUT ${_outputs}
  COMMAND ${CMAKE_COMMAND} -E env ${_blood_env}
    ${BLOOD_EXECUTABLE} --db ${CMAKE_CURRENT_BINARY_DIR}/store
    build blender --release --emit cdylib --emit-header ${_header} -o ${_library}
  DEPENDS ${_blood_sources}
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  COMMENT "Building Blood sources"
  VERBATIM
)
# Copies on every build, so a second Visual Studio configuration gets the library too.
add_custom_target(blender_blood_build
  COMMAND ${CMAKE_COMMAND} -E make_directory ${_tools_dir} ${_tests_dir}
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_library} ${_tools_dir}
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_library} ${_tests_dir}
  DEPENDS ${_outputs}
  VERBATIM
)

add_library(blender_blood INTERFACE)
target_include_directories(blender_blood INTERFACE ${CMAKE_CURRENT_BINARY_DIR})
if(UNIX AND NOT APPLE)
  # Blood sets no SONAME. Say so, or programs would record this folder's path and only start from here.
  add_library(blender_blood_shared SHARED IMPORTED GLOBAL)
  set_target_properties(blender_blood_shared PROPERTIES
    IMPORTED_LOCATION ${_library}
    IMPORTED_NO_SONAME TRUE
  )
  set(_link_library blender_blood_shared)
endif()
target_link_libraries(blender_blood INTERFACE ${_link_library})
add_dependencies(blender_blood blender_blood_build)

# Upstream files with a speedup of ours, which they only use `#ifdef WITH_BLOOD`. So the C++ build stays like upstream.
set(BLOOD_SPEEDUPS
  source/blender/blenkernel/intern/lib_id.cc
  source/blender/blenkernel/intern/mesh_remap.cc
  source/blender/bmesh/intern/bmesh_interp.cc
  source/blender/io/usd/intern/usd_hierarchy_iterator.cc
  source/blender/io/usd/intern/usd_writer_abstract.cc
  source/blender/python/intern/bpy_deferred_update.cc
  source/blender/python/intern/bpy_rna_array.cc
  CACHE INTERNAL ""
)

# Called by `blender_add_lib`. Replaces each source that has a port with its shim:
# `source/a/b.cc` becomes `blood/source/a/b.shim.cc`.
function(blood_swap_sources sources_var ported_var)
  set(_result "")
  set(_ported FALSE)
  foreach(_src ${${sources_var}})
    get_filename_component(_abs ${_src} ABSOLUTE)
    file(RELATIVE_PATH _rel ${CMAKE_SOURCE_DIR} ${_abs})
    string(REGEX REPLACE "\\.(c|cc|cpp)$" ".shim.cc" _shim "${CMAKE_SOURCE_DIR}/blood/${_rel}")
    if(_shim MATCHES "\\.shim\\.cc$" AND EXISTS ${_shim})
      # Lets a shim include the private headers beside the upstream file.
      get_filename_component(_dir ${_abs} DIRECTORY)
      set_property(SOURCE ${_shim} APPEND PROPERTY INCLUDE_DIRECTORIES ${_dir})
      list(APPEND _result ${_shim})
      set(_ported TRUE)
    else()
      if(_rel IN_LIST BLOOD_SPEEDUPS)
        set_property(SOURCE ${_src} APPEND PROPERTY COMPILE_DEFINITIONS WITH_BLOOD)
      endif()
      list(APPEND _result ${_src})
    endif()
  endforeach()
  set(${sources_var} "${_result}" PARENT_SCOPE)
  set(${ported_var} ${_ported} PARENT_SCOPE)
endfunction()

if(WIN32)
  install(FILES ${_library} DESTINATION ".")
elseif(APPLE)
  install(FILES ${_library} DESTINATION "Blender.app/Contents/Resources/lib")
elseif(WITH_INSTALL_PORTABLE)
  install(FILES ${_library} DESTINATION "lib")
else()
  # Beside `bin/blender`, where its `$ORIGIN/lib` points.
  install(FILES ${_library} DESTINATION "bin/lib")
endif()
