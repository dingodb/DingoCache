add_library(dfkv_cyclestore_coverage_index STATIC src/coverage_index.cc)
target_include_directories(dfkv_cyclestore_coverage_index
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(dfkv_cyclestore_coverage_index PUBLIC
  $<$<CONFIG:Debug>:DFKV_CYCLESTORE_ENFORCE_WRITER_DOMAIN=1>)

set(CYCLESTORE_DEPS_STAGING "$ENV{CYCLESTORE_DEPS_STAGING}" CACHE PATH
  "Hermetic CycleStore dependency staging directory")
if(NOT CYCLESTORE_DEPS_STAGING)
  message(FATAL_ERROR
    "DFKV_BUILD_CYCLESTORE=ON requires CYCLESTORE_DEPS_STAGING "
    "(or the same-named environment variable on the first configure)")
endif()
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/BuildBraftStack.cmake")
cyclestore_import_private_deps("${CYCLESTORE_DEPS_STAGING}")

add_library(dfkv_cyclestore_core STATIC
  src/records.cc
  src/journal.cc
  src/store_rocksdb.cc
  src/fsm.cc
  src/fsm_commit.cc
  src/fsm_gc.cc)
target_include_directories(dfkv_cyclestore_core
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(dfkv_cyclestore_core
  PUBLIC dfkv_cyclestore_coverage_index CycleStoreDeps::rocksdb
          CycleStoreDeps::crypto ZLIB::ZLIB)

file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/proto")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/proto/cycle_store.proto" CYCLE_PROTO_CONTENT)
string(REPLACE "syntax = \"proto3\";"
  "syntax = \"proto3\";\noption cc_generic_services = true;"
  CYCLE_PROTO_CONTENT "${CYCLE_PROTO_CONTENT}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/proto/cycle_store.proto" "${CYCLE_PROTO_CONTENT}")

add_custom_command(
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/cycle_store.pb.cc" "${CMAKE_CURRENT_BINARY_DIR}/cycle_store.pb.h"
  COMMAND CycleStoreDeps::protoc
  ARGS "--cpp_out=${CMAKE_CURRENT_BINARY_DIR}"
       "-I${CMAKE_CURRENT_BINARY_DIR}/proto"
       "${CMAKE_CURRENT_BINARY_DIR}/proto/cycle_store.proto"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/proto/cycle_store.proto"
  VERBATIM)
add_custom_command(
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/raft_control.pb.cc" "${CMAKE_CURRENT_BINARY_DIR}/raft_control.pb.h"
  COMMAND CycleStoreDeps::protoc
  ARGS "--cpp_out=${CMAKE_CURRENT_BINARY_DIR}"
       "-I${CMAKE_CURRENT_SOURCE_DIR}/test" "-I${CMAKE_CURRENT_BINARY_DIR}/proto"
       "${CMAKE_CURRENT_SOURCE_DIR}/test/raft_control.proto"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/test/raft_control.proto"
           "${CMAKE_CURRENT_BINARY_DIR}/proto/cycle_store.proto"
  VERBATIM)

add_library(dfkv_cyclestore_raft STATIC
  src/raft_node.cc
  src/fsm_raft.cc
  src/cycle_service.cc
  test/raft_test_fsm.cc
  ${CMAKE_CURRENT_BINARY_DIR}/cycle_store.pb.cc
  ${CMAKE_CURRENT_BINARY_DIR}/raft_control.pb.cc)
target_include_directories(dfkv_cyclestore_raft PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/test
  ${CMAKE_CURRENT_BINARY_DIR})
target_compile_options(dfkv_cyclestore_raft PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(dfkv_cyclestore_raft
  PUBLIC dfkv_cyclestore_core CycleStoreDeps::stack)

add_executable(dfkv_cycle_controller src/controller_main.cc)
target_compile_options(dfkv_cycle_controller PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(dfkv_cycle_controller PRIVATE dfkv_cyclestore_raft)

# S4 evidence-reuse measurement helpers. These are never registered as CTest
# workloads: the Python driver owns a bounded three-replica scenario and emits
# its complete raw distribution instead of a performance-gate verdict.
add_executable(cyclestore_persistent_client test/persistent_cycle_client.cc)
target_include_directories(cyclestore_persistent_client PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(cyclestore_persistent_client PRIVATE dfkv_cyclestore_raft)
add_executable(cyclestore_store_perf_audit test/store_perf_audit_main.cc)
target_link_libraries(cyclestore_store_perf_audit PRIVATE dfkv_cyclestore_core)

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

  # These live outside src/cyclestore only by repository convention. The root
  # generic test glob excludes them; their include/link scope belongs here.
  set(CYCLESTORE_TEST_DIR "${CMAKE_SOURCE_DIR}/test/cyclestore")
  foreach(component records journal fsm store)
    add_executable(cyclestore_${component}_test
      ${CYCLESTORE_TEST_DIR}/${component}_test.cc)
    target_include_directories(cyclestore_${component}_test
      PRIVATE ${CYCLESTORE_TEST_DIR})
    target_link_libraries(cyclestore_${component}_test
      PRIVATE dfkv_cyclestore_core)
    add_test(NAME CycleStoreS2.${component}
      COMMAND cyclestore_${component}_test)
    set_tests_properties(CycleStoreS2.${component} PROPERTIES
      LABELS cyclestore_s2 TIMEOUT 120)
  endforeach()

  add_executable(cyclestore_fsm_diff ${CYCLESTORE_TEST_DIR}/fsm_diff_main.cc)
  target_link_libraries(cyclestore_fsm_diff PRIVATE dfkv_cyclestore_core)
  add_test(NAME CycleStoreS2.FullDifferential
    COMMAND ${DFKV_CYCLESTORE_PYTHON3}
            ${CYCLESTORE_TEST_DIR}/fsm_s2_diff.py
            --binary $<TARGET_FILE:cyclestore_fsm_diff>
            --artifacts ${CMAKE_CURRENT_BINARY_DIR}/fsm-diff-artifacts)
  set_tests_properties(CycleStoreS2.FullDifferential PROPERTIES
    LABELS cyclestore_s2 TIMEOUT 600)

  add_test(NAME CycleStoreS2.CapabilityDifferential
    COMMAND ${DFKV_CYCLESTORE_PYTHON3}
            ${CYCLESTORE_TEST_DIR}/capability_diff.py
            --binary $<TARGET_FILE:cyclestore_fsm_diff>
            --artifacts ${CMAKE_CURRENT_BINARY_DIR}/capability-diff-artifacts)
  set_tests_properties(CycleStoreS2.CapabilityDifferential PROPERTIES
    LABELS cyclestore_s2 TIMEOUT 180)

  add_executable(cyclestore_snapshot_binding_test test/raft_snapshot_binding_test.cc)
  target_link_libraries(cyclestore_snapshot_binding_test PRIVATE dfkv_cyclestore_raft)
  add_test(NAME CycleStoreS3.SnapshotIdentity
    COMMAND $<TARGET_FILE:cyclestore_snapshot_binding_test>
            ${CMAKE_CURRENT_BINARY_DIR}/snapshot-binding-review01)
  set_tests_properties(CycleStoreS3.SnapshotIdentity PROPERTIES
    LABELS cyclestore_s3 TIMEOUT 60)

  add_executable(raft_snapshot_evidence test/raft_snapshot_evidence.cc)
  target_link_libraries(raft_snapshot_evidence PRIVATE dfkv_cyclestore_raft)

  add_test(NAME CycleStoreS3.RealStoreFaults
    COMMAND ${DFKV_CYCLESTORE_PYTHON3}
            ${CMAKE_CURRENT_SOURCE_DIR}/test/raft_fault_integration_test.py
            --binary $<TARGET_FILE:dfkv_cycle_controller>
            --root ${CMAKE_CURRENT_BINARY_DIR}/evidence-store-faults)
  set_tests_properties(CycleStoreS3.RealStoreFaults PROPERTIES
    LABELS cyclestore_s3 TIMEOUT 180)

  add_test(NAME CycleStoreS3.RealThreeReplica
    COMMAND ${DFKV_CYCLESTORE_PYTHON3}
            ${CMAKE_CURRENT_SOURCE_DIR}/test/raft_integration_test.py
            --binary $<TARGET_FILE:dfkv_cycle_controller>
            --root ${CMAKE_CURRENT_BINARY_DIR}/evidence-s3-scaffold)
  add_test(NAME CycleStoreS3.BusinessIntegration
    COMMAND ${DFKV_CYCLESTORE_PYTHON3}
            ${CMAKE_CURRENT_SOURCE_DIR}/test/raft_business_integration_test.py
            --binary $<TARGET_FILE:dfkv_cycle_controller>
            --root ${CMAKE_CURRENT_BINARY_DIR}/evidence-s3-business)
  set_tests_properties(CycleStoreS3.RealThreeReplica CycleStoreS3.BusinessIntegration
    PROPERTIES LABELS cyclestore_s3 TIMEOUT 240)
endif()
