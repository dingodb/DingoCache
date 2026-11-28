include_guard(GLOBAL)

# Import the hermetic static dependency stack produced by deps/build_deps.sh.
# This module creates no build/download side effects in the parent project.
function(cyclestore_import_private_deps staging_dir)
    set(prefix "${staging_dir}/install")
    if(NOT EXISTS "${prefix}/include/braft/raft.h" OR
       NOT EXISTS "${prefix}/include/rocksdb/db.h")
        message(FATAL_ERROR
            "CycleStore dependency staging is incomplete: ${prefix}. "
            "Run src/cyclestore/deps/build_deps.sh first.")
    endif()

    find_package(Threads REQUIRED)
    find_package(ZLIB REQUIRED)

    function(_cyclestore_static_library target filename)
        if(filename MATCHES "/")
            set(location "${prefix}/${filename}")
        else()
            set(location "${prefix}/lib/${filename}")
        endif()
        add_library("${target}" STATIC IMPORTED GLOBAL)
        set_target_properties("${target}" PROPERTIES
            IMPORTED_LOCATION "${location}"
            INTERFACE_INCLUDE_DIRECTORIES "${prefix}/include")
    endfunction()

    _cyclestore_static_library(CycleStoreDeps::gflags libgflags.a)
    _cyclestore_static_library(CycleStoreDeps::protobuf libprotobuf.a)
    set_property(TARGET CycleStoreDeps::protobuf PROPERTY
        INTERFACE_LINK_LIBRARIES "Threads::Threads;ZLIB::ZLIB")

    add_executable(CycleStoreDeps::protoc IMPORTED GLOBAL)
    set_target_properties(CycleStoreDeps::protoc PROPERTIES
        IMPORTED_LOCATION "${prefix}/bin/protoc")

    _cyclestore_static_library(CycleStoreDeps::leveldb libleveldb.a)
    set_property(TARGET CycleStoreDeps::leveldb PROPERTY
        INTERFACE_LINK_LIBRARIES "Threads::Threads")

    _cyclestore_static_library(CycleStoreDeps::crypto lib64/libcrypto.a)
    set_property(TARGET CycleStoreDeps::crypto PROPERTY
        INTERFACE_LINK_LIBRARIES "Threads::Threads;${CMAKE_DL_LIBS}")
    _cyclestore_static_library(CycleStoreDeps::ssl lib64/libssl.a)
    set_property(TARGET CycleStoreDeps::ssl PROPERTY
        INTERFACE_LINK_LIBRARIES "CycleStoreDeps::crypto")

    _cyclestore_static_library(CycleStoreDeps::brpc libbrpc.a)
    set_property(TARGET CycleStoreDeps::brpc PROPERTY
        INTERFACE_LINK_LIBRARIES
            "CycleStoreDeps::gflags;CycleStoreDeps::protobuf;CycleStoreDeps::leveldb;CycleStoreDeps::ssl;CycleStoreDeps::crypto;Threads::Threads;ZLIB::ZLIB;${CMAKE_DL_LIBS};rt")

    _cyclestore_static_library(CycleStoreDeps::braft libbraft.a)
    set_property(TARGET CycleStoreDeps::braft PROPERTY
        INTERFACE_LINK_LIBRARIES
            "CycleStoreDeps::brpc;CycleStoreDeps::gflags;CycleStoreDeps::protobuf;CycleStoreDeps::leveldb;CycleStoreDeps::ssl;CycleStoreDeps::crypto;Threads::Threads;ZLIB::ZLIB;${CMAKE_DL_LIBS};rt")

    _cyclestore_static_library(CycleStoreDeps::rocksdb librocksdb.a)
    set_property(TARGET CycleStoreDeps::rocksdb PROPERTY
        INTERFACE_LINK_LIBRARIES "Threads::Threads;${CMAKE_DL_LIBS};rt")

    add_library(CycleStoreDeps::stack INTERFACE IMPORTED GLOBAL)
    set_property(TARGET CycleStoreDeps::stack PROPERTY
        INTERFACE_LINK_LIBRARIES "CycleStoreDeps::braft;CycleStoreDeps::rocksdb")
endfunction()
