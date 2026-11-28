# Locked, mutually validated dependency set for the CycleStore CPU controller.
# COMMIT is the commit peeled from the annotated/lightweight release tag.
# SHA256 authenticates the exact source tarball used by deps/build_deps.sh.
# Protobuf 3.20.3 predates protobuf's mandatory external Abseil dependency;
# therefore this stack does not introduce a separate Abseil build.

set(CYCLESTORE_GFLAGS_VERSION "2.2.2")
set(CYCLESTORE_GFLAGS_COMMIT "e171aa2d15ed9eb17054558e0b3a6a413bb01067")
set(CYCLESTORE_GFLAGS_URL "https://codeload.github.com/gflags/gflags/tar.gz/refs/tags/v2.2.2")
set(CYCLESTORE_GFLAGS_SHA256 "34af2f15cf7367513b352bdcd2493ab14ce43692d2dcd9dfc499492966c64dcf")

set(CYCLESTORE_PROTOBUF_VERSION "3.20.3")
set(CYCLESTORE_PROTOBUF_COMMIT "fe271ab76f2ad2b2b28c10443865d2af21e27e0e")
set(CYCLESTORE_PROTOBUF_URL "https://codeload.github.com/protocolbuffers/protobuf/tar.gz/refs/tags/v3.20.3")
set(CYCLESTORE_PROTOBUF_SHA256 "9c0fd39c7a08dff543c643f0f4baf081988129a411b977a07c46221793605638")

set(CYCLESTORE_LEVELDB_VERSION "1.23")
set(CYCLESTORE_LEVELDB_COMMIT "99b3c03b3284f5886f9ef9a4ef703d57373e61be")
set(CYCLESTORE_LEVELDB_URL "https://codeload.github.com/google/leveldb/tar.gz/refs/tags/1.23")
set(CYCLESTORE_LEVELDB_SHA256 "9a37f8a6174f09bd622bc723b55881dc541cd50747cbd08831c2a82d620f6d76")

set(CYCLESTORE_OPENSSL_VERSION "3.0.16")
set(CYCLESTORE_OPENSSL_COMMIT "fa1e5dfb142bb1c26c3c38a10aafa7a095df52e5")
set(CYCLESTORE_OPENSSL_URL "https://codeload.github.com/openssl/openssl/tar.gz/refs/tags/openssl-3.0.16")
set(CYCLESTORE_OPENSSL_SHA256 "9642aa3d97ac37da45dadabb3b576f399016acdb1df5d0e2751733e1cdf9f328")

set(CYCLESTORE_BRPC_VERSION "1.8.0")
set(CYCLESTORE_BRPC_COMMIT "df31bf51f08ca6afa59ef3b4f3749bf20ebd1858")
set(CYCLESTORE_BRPC_URL "https://codeload.github.com/apache/brpc/tar.gz/refs/tags/1.8.0")
set(CYCLESTORE_BRPC_SHA256 "13ffb2f1f57c679379a20367c744b3e597614a793ec036cd7580aae90798019d")

set(CYCLESTORE_BRAFT_VERSION "1.1.2")
set(CYCLESTORE_BRAFT_COMMIT "d12de388c97998f5ccd5cb97ed0da728815ef438")
set(CYCLESTORE_BRAFT_URL "https://codeload.github.com/baidu/braft/tar.gz/refs/tags/v1.1.2")
set(CYCLESTORE_BRAFT_SHA256 "bb3705f61874f8488e616ae38464efdec1a20610ddd6cd82468adc814488f14e")

set(CYCLESTORE_ROCKSDB_VERSION "8.11.4")
set(CYCLESTORE_ROCKSDB_COMMIT "5c2be544f5509465957706c955b6d623e889ac4e")
set(CYCLESTORE_ROCKSDB_URL "https://codeload.github.com/facebook/rocksdb/tar.gz/refs/tags/v8.11.4")
set(CYCLESTORE_ROCKSDB_SHA256 "1b84c7d7214360fd536349917c57ebd5030d5b4fc214a343ba628b0c6e3d2711")
