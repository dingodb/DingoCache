#!/usr/bin/env bash
# Build the locked CycleStore dependency stack into one private prefix.
set -euo pipefail
export HISTFILE=/dev/null
set +o history

usage() {
    echo "Usage: CYCLESTORE_DEPS_STAGING=<path> $0 [--only name,...]" >&2
    echo "Dependencies: gflags,openssl,protobuf,leveldb,brpc,braft,rocksdb" >&2
}

ONLY=""
while (($#)); do
    case "$1" in
        --only) ONLY=${2:?missing --only value}; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) usage; exit 2 ;;
    esac
done
: "${CYCLESTORE_DEPS_STAGING:?set CYCLESTORE_DEPS_STAGING to an empty/private path}"
STAGING=$CYCLESTORE_DEPS_STAGING
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CMAKE_DIR=$(cd -- "$SCRIPT_DIR/../cmake" && pwd)
PREFIX=$STAGING/install
LOG_DIR=${CYCLESTORE_DEPS_LOG_DIR:-$STAGING/logs}
JOBS=${CYCLESTORE_DEPS_JOBS:-32}
if ! [[ "$JOBS" =~ ^[0-9]+$ ]] || ((JOBS < 1 || JOBS > 32)); then
    echo "CYCLESTORE_DEPS_JOBS must be in [1,32]" >&2
    exit 2
fi
mkdir -p "$STAGING/downloads" "$STAGING/sources" "$STAGING/build" \
    "$PREFIX" "$STAGING/.status" "$LOG_DIR"
ENV_FILE=$STAGING/deps-versions.env
cmake -DCYCLESTORE_DEPS_CMAKE_DIR="$CMAKE_DIR" \
    -DCYCLESTORE_VERSION_ENV="$ENV_FILE" -P "$SCRIPT_DIR/export_versions.cmake"
# shellcheck source=/dev/null
source "$ENV_FILE"
METRICS=$STAGING/build-metrics.tsv
if [[ ! -e "$METRICS" ]]; then
    printf 'dependency\tversion\tcommit\tsha256\tstatus\tseconds\tinstall_bytes\tstaging_bytes\tstaging_delta_bytes\tlog\n' > "$METRICS"
fi

bytes() { du -sb "$1" | cut -f1; }
run_nice() { nice -n 10 "$@"; }
download() {
    local name=$1 url=$2 sha=$3 archive=$STAGING/downloads/$1.tar.gz
    if [[ -f "$archive" ]] && ! printf '%s  %s\n' "$sha" "$archive" | sha256sum -c --status; then
        local invalid=$archive.invalid-$(date -u +%Y%m%dT%H%M%SZ)
        mv "$archive" "$invalid"
        echo "checksum mismatch retained at $invalid" >&2
    fi
    if [[ ! -f "$archive" ]]; then
        echo "download url=$url"
        curl -fL --retry 4 --retry-all-errors --retry-delay 2 \
            --connect-timeout 20 --max-time 480 \
            -o "$archive.part" "$url"
        printf '%s  %s\n' "$sha" "$archive.part" | sha256sum -c
        mv "$archive.part" "$archive"
    fi
    printf '%s  %s\n' "$sha" "$archive" | sha256sum -c
}
prepare() {
    local name=$1 version=$2 url=$3 sha=$4 archive_dir=${5:-}
    local root=$STAGING/sources/${archive_dir:-$name-$version}
    download "$name" "$url" "$sha"
    if [[ ! -d "$root" ]]; then
        tar -xzf "$STAGING/downloads/$name.tar.gz" -C "$STAGING/sources"
    fi
    [[ -d "$root" ]] || { echo "missing extracted source $root" >&2; return 1; }
}
configure() { run_nice cmake -S "$1" -B "$2" -G Ninja "${@:3}"; }
compile() { run_nice cmake --build "$1" --parallel "$JOBS" "${@:2}"; }
install_tree() { run_nice cmake --install "$1"; }
common_cmake=("-DCMAKE_BUILD_TYPE=Release" "-DCMAKE_INSTALL_PREFIX=$PREFIX"
    "-DCMAKE_INSTALL_LIBDIR=lib" "-DCMAKE_PREFIX_PATH=$PREFIX"
    "-DCMAKE_INCLUDE_PATH=$PREFIX/include" "-DCMAKE_LIBRARY_PATH=$PREFIX/lib"
    "-DCMAKE_POSITION_INDEPENDENT_CODE=ON"
    "-DCMAKE_EXPORT_NO_PACKAGE_REGISTRY=ON"
    "-DCMAKE_FIND_PACKAGE_NO_PACKAGE_REGISTRY=ON")

build_gflags() {
    prepare gflags "$CYCLESTORE_GFLAGS_VERSION" "$CYCLESTORE_GFLAGS_URL" "$CYCLESTORE_GFLAGS_SHA256"
    local src=$STAGING/sources/gflags-$CYCLESTORE_GFLAGS_VERSION b=$STAGING/build/gflags
    configure "$src" "$b" "${common_cmake[@]}" -DBUILD_SHARED_LIBS=OFF \
        -DBUILD_TESTING=OFF -DGFLAGS_BUILD_TESTING=OFF \
        -DREGISTER_BUILD_DIR=OFF -DREGISTER_INSTALL_PREFIX=OFF
    compile "$b"
    install_tree "$b"
}
build_protobuf() {
    prepare protobuf "$CYCLESTORE_PROTOBUF_VERSION" "$CYCLESTORE_PROTOBUF_URL" "$CYCLESTORE_PROTOBUF_SHA256"
    local src=$STAGING/sources/protobuf-$CYCLESTORE_PROTOBUF_VERSION b=$STAGING/build/protobuf
    configure "$src/cmake" "$b" "${common_cmake[@]}" -DBUILD_SHARED_LIBS=OFF \
        -Dprotobuf_BUILD_SHARED_LIBS=OFF -Dprotobuf_BUILD_TESTS=OFF \
        -Dprotobuf_WITH_ZLIB=ON
    compile "$b"
    install_tree "$b"
}
build_leveldb() {
    prepare leveldb "$CYCLESTORE_LEVELDB_VERSION" "$CYCLESTORE_LEVELDB_URL" "$CYCLESTORE_LEVELDB_SHA256"
    local src=$STAGING/sources/leveldb-$CYCLESTORE_LEVELDB_VERSION b=$STAGING/build/leveldb
    configure "$src" "$b" "${common_cmake[@]}" -DBUILD_SHARED_LIBS=OFF \
        -DLEVELDB_BUILD_TESTS=OFF -DLEVELDB_BUILD_BENCHMARKS=OFF
    compile "$b"
    install_tree "$b"
}
build_openssl() {
    prepare openssl "$CYCLESTORE_OPENSSL_VERSION" "$CYCLESTORE_OPENSSL_URL" \
        "$CYCLESTORE_OPENSSL_SHA256" "openssl-openssl-$CYCLESTORE_OPENSSL_VERSION"
    local src=$STAGING/sources/openssl-openssl-$CYCLESTORE_OPENSSL_VERSION b=$STAGING/build/openssl
    if [[ ! -f "$b/Makefile" ]]; then
        mkdir -p "$b"
        (cd "$b" && run_nice "$src/Configure" linux-x86_64 \
            "--prefix=$PREFIX" "--openssldir=$PREFIX/ssl" \
            no-shared no-module no-tests)
    fi
    run_nice make -C "$b" -j"$JOBS"
    run_nice make -C "$b" install_sw
}
build_brpc() {
    prepare brpc "$CYCLESTORE_BRPC_VERSION" "$CYCLESTORE_BRPC_URL" "$CYCLESTORE_BRPC_SHA256"
    local src=$STAGING/sources/brpc-$CYCLESTORE_BRPC_VERSION b=$STAGING/build/brpc
    PATH=$PREFIX/bin:$PATH configure "$src" "$b" "${common_cmake[@]}" \
        -DBUILD_SHARED_LIBS=OFF -DBUILD_BRPC_TOOLS=OFF -DBUILD_UNIT_TESTS=OFF \
        -DDOWNLOAD_GTEST=OFF -DWITH_GLOG=OFF -DWITH_DEBUG_SYMBOLS=OFF \
        -DWITH_SNAPPY=OFF -DWITH_RDMA=OFF -DWITH_THRIFT=OFF \
        -DOPENSSL_ROOT_DIR="$PREFIX" -DProtobuf_PROTOC_EXECUTABLE="$PREFIX/bin/protoc"
    compile "$b" --target brpc-static
    install_tree "$b"
}
build_braft() {
    prepare braft "$CYCLESTORE_BRAFT_VERSION" "$CYCLESTORE_BRAFT_URL" "$CYCLESTORE_BRAFT_SHA256"
    local src=$STAGING/sources/braft-$CYCLESTORE_BRAFT_VERSION b=$STAGING/build/braft
    PATH=$PREFIX/bin:$PATH configure "$src" "$b" "${common_cmake[@]}" \
        -DBRPC_WITH_GLOG=OFF -DWITH_DEBUG_SYMBOLS=OFF -DBUILD_UNIT_TESTS=OFF \
        -DOPENSSL_ROOT_DIR="$PREFIX" -DProtobuf_PROTOC_EXECUTABLE="$PREFIX/bin/protoc" \
        "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG -D__const__=__unused__" \
        "-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG -D__const__=__unused__"
    compile "$b" --target braft-static braft-shared
    install_tree "$b"
}
build_rocksdb() {
    prepare rocksdb "$CYCLESTORE_ROCKSDB_VERSION" "$CYCLESTORE_ROCKSDB_URL" "$CYCLESTORE_ROCKSDB_SHA256"
    local src=$STAGING/sources/rocksdb-$CYCLESTORE_ROCKSDB_VERSION b=$STAGING/build/rocksdb
    configure "$src" "$b" "${common_cmake[@]}" -DROCKSDB_BUILD_SHARED=OFF \
        -DWITH_GFLAGS=OFF -DWITH_LIBURING=OFF -DWITH_SNAPPY=OFF -DWITH_ZLIB=OFF \
        -DWITH_BZ2=OFF -DWITH_LZ4=OFF -DWITH_ZSTD=OFF -DWITH_JEMALLOC=OFF \
        -DWITH_TESTS=OFF -DWITH_BENCHMARK_TOOLS=OFF -DWITH_TOOLS=OFF \
        -DFAIL_ON_WARNINGS=OFF -DPORTABLE=1
    CCACHE_DISABLE=1 compile "$b" --target rocksdb
    install_tree "$b"
}

for name in gflags openssl protobuf leveldb brpc braft rocksdb; do
    if [[ -n "$ONLY" && ",$ONLY," != *",$name,"* ]]; then continue; fi
    upper=$(printf '%s' "$name" | tr '[:lower:]' '[:upper:]')
    version_var=CYCLESTORE_${upper}_VERSION
    commit_var=CYCLESTORE_${upper}_COMMIT
    sha_var=CYCLESTORE_${upper}_SHA256
    log=$LOG_DIR/dfkv-cyclestore-deps-$name.log
    if [[ -f "$STAGING/.status/$name.done" ]]; then
        echo "SKIP_BUILT dependency=$name log=$log"
        continue
    fi
    before=$(bytes "$STAGING")
    started=$(date +%s)
    echo "BUILD_BEGIN dependency=$name version=${!version_var} utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) jobs=$JOBS"
    set +e
    (set -e; "build_$name") 2>&1 | tee -a "$log"
    rc=${PIPESTATUS[0]}
    set -e
    ended=$(date +%s)
    after=$(bytes "$STAGING")
    status=PASS
    ((rc == 0)) || status=FAIL
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$name" "${!version_var}" "${!commit_var}" "${!sha_var}" "$status" \
        "$((ended-started))" "$(bytes "$PREFIX")" "$after" "$((after-before))" "$log" >> "$METRICS"
    echo "BUILD_END dependency=$name status=$status exit=$rc seconds=$((ended-started)) staging_delta_bytes=$((after-before))"
    ((rc == 0)) || exit "$rc"
    date -u +%Y-%m-%dT%H:%M:%SZ > "$STAGING/.status/$name.done"
done
