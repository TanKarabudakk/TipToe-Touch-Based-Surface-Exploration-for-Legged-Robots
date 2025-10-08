#----------------------------------------------------------------
# Generated CMake target import file for configuration "Release".
#----------------------------------------------------------------

# Commands may need to know the format version.
set(CMAKE_IMPORT_FILE_VERSION 1)

# Import target "asl" for configuration "Release"
set_property(TARGET asl APPEND PROPERTY IMPORTED_CONFIGURATIONS RELEASE)
set_target_properties(asl PROPERTIES
  IMPORTED_LOCATION_RELEASE "${_IMPORT_PREFIX}/lib/libasl.so"
  IMPORTED_SONAME_RELEASE "libasl.so"
  )

list(APPEND _cmake_import_check_targets asl )
list(APPEND _cmake_import_check_files_for_asl "${_IMPORT_PREFIX}/lib/libasl.so" )

# Import target "asl2" for configuration "Release"
set_property(TARGET asl2 APPEND PROPERTY IMPORTED_CONFIGURATIONS RELEASE)
set_target_properties(asl2 PROPERTIES
  IMPORTED_LOCATION_RELEASE "${_IMPORT_PREFIX}/lib/libasl2.so"
  IMPORTED_SONAME_RELEASE "libasl2.so"
  )

list(APPEND _cmake_import_check_targets asl2 )
list(APPEND _cmake_import_check_files_for_asl2 "${_IMPORT_PREFIX}/lib/libasl2.so" )

# Commands beyond this point should not need to know the version.
set(CMAKE_IMPORT_FILE_VERSION)
