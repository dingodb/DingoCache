#include "xfer/dfkv_xfer_c_api.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>

#include "utils/log.h"
#include "xfer/xfer_engine.h"

using dfkv::xfer::Engine;
using dfkv::xfer::EngineOptions;

namespace {

template <class Result, class Fn>
Result NoThrow(Result failure, Fn&& fn) noexcept {
  try {
    return fn();
  } catch (...) {
    try {
      DFKV_LOG_ERROR("dfkv xfer C ABI operation failed with an exception");
    } catch (...) {
    }
    return failure;
  }
}

void CopyErr(const std::string& msg, char* err, size_t err_len) {
  if (err == nullptr || err_len == 0) return;
  const size_t n = std::min(msg.size(), err_len - 1);
  std::memcpy(err, msg.data(), n);
  err[n] = '\0';
}

bool ApplyOption(const std::string& key, const std::string& value, EngineOptions* o) {
  char* end = nullptr;
  const unsigned long long v = std::strtoull(value.c_str(), &end, 10);
  if (value.empty() || *end != '\0') return false;
  if (key == "port") {
    if (v > 65535) return false;
    o->port = static_cast<uint16_t>(v);
  }
  else if (key == "qps_per_rail") o->qps_per_rail = v;
  else if (key == "slice_bytes") o->slice_bytes = v;
  else if (key == "max_lanes") o->max_lanes = v;
  else if (key == "timeout_ms") {
    if (v == 0 || v > 3600000) return false;
    o->timeout_ms = static_cast<int>(v);
  }
  else if (key == "enable_ipc") o->enable_ipc = v != 0;
  else if (key == "ipc_streams") o->ipc_streams = v;
  else if (key == "force_dmabuf") o->force_dmabuf = v != 0;
  else if (key == "ipc_min_bytes") o->ipc_min_bytes = v;
  else return false;
  return true;
}

bool ParseOptions(const char* options, EngineOptions* o, std::string* err) {
  if (options == nullptr) return true;
  std::string s(options);
  size_t start = 0;
  while (start < s.size()) {
    size_t comma = s.find(',', start);
    std::string item = s.substr(start, comma == std::string::npos ? std::string::npos
                                                                 : comma - start);
    start = comma == std::string::npos ? s.size() : comma + 1;
    if (item.empty()) continue;
    const size_t eq = item.find('=');
    if (eq == std::string::npos ||
        !ApplyOption(item.substr(0, eq), item.substr(eq + 1), o)) {
      *err = "invalid dfkv xfer option '" + item + "'";
      return false;
    }
  }
  return true;
}

Engine* E(dfkv_xfer_t e) { return static_cast<Engine*>(e); }

}  // namespace

extern "C" {

dfkv_xfer_t dfkv_xfer_create(const char* hostname, const char* rails,
                             const char* options, char* err, size_t err_len) {
  return NoThrow<dfkv_xfer_t>(nullptr, [&]() -> dfkv_xfer_t {
    EngineOptions o;
    if (hostname != nullptr && *hostname != '\0') o.hostname = hostname;
    if (rails != nullptr && *rails != '\0') o.rails.push_back(rails);
    std::string why;
    if (!ParseOptions(options, &o, &why)) {
      CopyErr(why, err, err_len);
      return nullptr;
    }
    auto engine = Engine::Create(o, &why);
    if (!engine) {
      CopyErr(why, err, err_len);
      return nullptr;
    }
    return engine.release();
  });
}

void dfkv_xfer_destroy(dfkv_xfer_t e) {
  NoThrow(0, [&] {
    delete E(e);
    return 0;
  });
}

int dfkv_xfer_session_id(dfkv_xfer_t e, char* out, size_t out_len) {
  return NoThrow(-1, [&] {
    if (e == nullptr || out == nullptr || out_len == 0) return -1;
    const std::string& id = E(e)->session_id();
    if (id.size() + 1 > out_len) return -1;
    std::memcpy(out, id.c_str(), id.size() + 1);
    return static_cast<int>(id.size());
  });
}

int dfkv_xfer_register(dfkv_xfer_t e, uint64_t ptr, uint64_t len) {
  return NoThrow(-1, [&] { return e == nullptr ? -1 : E(e)->Register(ptr, len); });
}

int dfkv_xfer_deregister(dfkv_xfer_t e, uint64_t ptr) {
  return NoThrow(-1, [&] { return e == nullptr ? -1 : E(e)->Deregister(ptr); });
}

int dfkv_xfer_batch_write(dfkv_xfer_t e, const char* peer, const uint64_t* src,
                          const uint64_t* dst, const uint64_t* len,
                          uint64_t count) {
  return NoThrow(-1, [&] {
    if (e == nullptr || peer == nullptr) return -1;
    if (count != 0 && (src == nullptr || dst == nullptr || len == nullptr)) return -1;
    return E(e)->BatchWrite(peer, src, dst, len, static_cast<size_t>(count));
  });
}

int dfkv_xfer_probe(dfkv_xfer_t e, const char* peer) {
  return NoThrow(-1, [&] {
    return e == nullptr || peer == nullptr ? -1 : E(e)->Probe(peer);
  });
}

int dfkv_xfer_stats(dfkv_xfer_t e, uint64_t* out, size_t n) {
  return NoThrow(-1, [&] {
    if (e == nullptr || out == nullptr) return -1;
    const dfkv::xfer::EngineStats st = E(e)->Stats();
    const uint64_t v[] = {st.batches,    st.rdma_bytes, st.rdma_writes, st.ipc_bytes,
                          st.ipc_copies, st.failures,   st.sessions,    st.lanes};
    const size_t m = std::min(n, sizeof(v) / sizeof(v[0]));
    std::memcpy(out, v, m * sizeof(uint64_t));
    return static_cast<int>(m);
  });
}

}  // extern "C"
