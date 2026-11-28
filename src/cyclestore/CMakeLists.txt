add_library(dfkv_cyclestore_coverage_index STATIC src/coverage_index.cc)
target_include_directories(dfkv_cyclestore_coverage_index
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(dfkv_cyclestore_coverage_index PUBLIC
  $<$<CONFIG:Debug>:DFKV_CYCLESTORE_ENFORCE_WRITER_DOMAIN=1>)

if(DFKV_BUILD_TESTS)
  add_executable(cyclestore_coverage_index_test test/coverage_index_test.cc)
  target_link_libraries(cyclestore_coverage_index_test
    PRIVATE dfkv_cyclestore_coverage_index GTest::gtest_main)
  gtest_discover_tests(cyclestore_coverage_index_test
    PROPERTIES LABELS cyclestore_s1)

  add_executable(cyclestore_coverage_index_diff test/coverage_index_diff_main.cc)
  target_link_libraries(cyclestore_coverage_index_diff
    PRIVATE dfkv_cyclestore_coverage_index)

  find_program(DFKV_CYCLESTORE_PYTHON3 NAMES python3)
  if(NOT DFKV_CYCLESTORE_PYTHON3)
    message(FATAL_ERROR "DFKV_BUILD_CYCLESTORE tests require python3")
  endif()
  add_test(NAME cyclestore_s0_oracle
    COMMAND ${DFKV_CYCLESTORE_PYTHON3} -m unittest test_cycle_store_oracle
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/test/python)
  set_tests_properties(cyclestore_s0_oracle PROPERTIES LABELS cyclestore_s1)

  add_test(NAME cyclestore_s1_differential
    COMMAND ${DFKV_CYCLESTORE_PYTHON3}
            ${CMAKE_CURRENT_SOURCE_DIR}/test/cyclestore_s1_diff.py
            --binary $<TARGET_FILE:cyclestore_coverage_index_diff>
            --artifacts ${CMAKE_CURRENT_BINARY_DIR}/diff-artifacts
            --summary ${CMAKE_CURRENT_BINARY_DIR}/diff-summary.json)
  set_tests_properties(cyclestore_s1_differential PROPERTIES
    LABELS cyclestore_s1
    ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/test/python")
endif()
