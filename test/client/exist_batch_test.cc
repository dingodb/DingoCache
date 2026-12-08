// kExistBatch (op 27): BatchExist asks each node once per kExistBatchMaxKeys
// keys instead of once per key, over TCP, and falls back to the per-key
// probe on a node that lacks the op (a release before 2.46).
#include <gtest/gtest.h>

#include <atomic>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "cache/kv_node_server.h"
#include "client/kv_client.h"
#include "transport/tcp_transport.h"
#include "transport/wire.h"

namespace fs = std::filesystem;
using namespace dfkv;  // NOLINT

namespace {

struct Node {
  fs::path dir;
  std::unique_ptr<KvNodeServer> srv;
  std::string addr;
  explicit Node(const std::string& tag) {
    dir = fs::temp_directory_path() / ("dfkv_exist_batch_" + tag);
    fs::remove_all(dir);
    fs::create_directories(dir);
    srv = std::make_unique<KvNodeServer>(dir.string(), 1ull << 30);
    EXPECT_EQ(srv->Start(0), Status::kOk);
    addr = "127.0.0.1:" + std::to_string(srv->port());
  }
  ~Node() {
    srv->Stop();
    fs::remove_all(dir);
  }
  uint64_t Counter(const std::string& series) const {
    const std::string text = srv->MetricsText();
    const size_t at = text.find("\n" + series + " ");
    if (at == std::string::npos) return 0;
    return std::stoull(text.substr(at + series.size() + 2));
  }
};

// A node of a release without op 27, as the client sees it.
class NoExistBatchTransport final : public TcpTransport {
 public:
  std::atomic<int> batch_calls{0};
  std::atomic<int> exist_calls{0};
  Status ExistBatch(const std::string&, uint64_t, uint64_t,
                    const std::string&, std::string*) override {
    ++batch_calls;
    return Status::kInvalid;
  }
  Status Exist(const std::string& node, const BlockKey& key,
               bool* exist) override {
    ++exist_calls;
    return TcpTransport::Exist(node, key, exist);
  }
};

std::vector<std::string> PutEveryThird(KVClient& c, size_t n) {
  std::vector<std::string> keys;
  const std::string v(32, 'v');
  for (size_t i = 0; i < n; ++i) {
    keys.push_back("k-" + std::to_string(i));
    if (i % 3 == 0) {
      EXPECT_TRUE(c.Put(keys.back(), v.data(), v.size())) << i;
    }
  }
  return keys;
}

}  // namespace

TEST(ExistBatchTcp, OneRequestPerThousandKeysAndExactAnswers) {
  Node node("tcp");
  KVClient c({{"n", node.addr}}, "exist-batch/ns");
  const std::vector<std::string> keys = PutEveryThird(c, 2500);
  const uint64_t hits_before = node.Counter("dfkv_exist_hit_total");
  const std::vector<bool> hit = c.BatchExist(keys);
  ASSERT_EQ(hit.size(), keys.size());
  for (size_t i = 0; i < keys.size(); ++i) EXPECT_EQ(hit[i], i % 3 == 0) << i;
  // 2500 keys of one tenant on one node: ceil(2500 / 1024) requests.
  EXPECT_EQ(node.Counter("dfkv_exist_batch_requests_total"), 3u);
  EXPECT_EQ(node.Counter("dfkv_exist_hit_total") - hits_before, 834u);
  EXPECT_EQ(node.Counter("dfkv_exist_miss_total"), 1666u);
}

TEST(ExistBatchTcp, ANodeWithoutTheOpIsProbedKeyByKeyAndNotAskedAgain) {
  Node node("old");
  NoExistBatchTransport t;
  KVClient c({{"n", node.addr}}, "exist-batch/ns", &t);
  const std::vector<std::string> keys = PutEveryThird(c, 50);
  for (int round = 0; round < 2; ++round) {
    const std::vector<bool> hit = c.BatchExist(keys);
    for (size_t i = 0; i < keys.size(); ++i)
      EXPECT_EQ(hit[i], i % 3 == 0) << round << " " << i;
  }
  EXPECT_EQ(t.batch_calls.load(), 1) << "the verdict is remembered";
  EXPECT_EQ(t.exist_calls.load(), 100);
  EXPECT_EQ(node.Counter("dfkv_exist_batch_requests_total"), 0u);
  // kInvalid from a node without the op does not mark it bad.
  EXPECT_EQ(c.MetricsSnapshot().find("dfkv_client_peer_marked_bad_total 1"),
            std::string::npos);
}

// On a node without retention (DFKV_RETAIN_ENABLE=0) REFRESH degrades to an
// existence probe: batched too.
TEST(ExistBatchTcp, RefreshWithoutRetentionIsABatchedProbe) {
  ::setenv("DFKV_RETAIN_ENABLE", "0", 1);
  Node node("refresh");
  ::unsetenv("DFKV_RETAIN_ENABLE");
  KVClient c({{"n", node.addr}}, "exist-batch/ns");
  const std::vector<std::string> keys = PutEveryThird(c, 300);
  KVClient::RetainRequest req;
  req.mode = kRetainModeRefresh;
  req.no_debounce = true;
  std::vector<uint8_t> out(keys.size(), 0xff);
  c.BatchRetain(keys, req, out.data());
  for (size_t i = 0; i < keys.size(); ++i)
    EXPECT_EQ(out[i], i % 3 == 0 ? KVClient::kRetHitUnprotected
                                 : KVClient::kRetMiss)
        << i;
  EXPECT_EQ(node.Counter("dfkv_exist_batch_requests_total"), 1u);
}

TEST(ExistBatchTcp, AMalformedRequestIsInvalidAndKeepsTheConnection) {
  Node node("malformed");
  TcpTransport t;
  const BlockKey keys[2] = {{1, 2, 7}, {3, 4, 7}};
  std::string payload = EncodeExistBatchPayload(keys, 2);
  std::string out;
  // The declared count disagrees with the payload.
  net::PutU32(&payload[0], 3);
  EXPECT_EQ(t.ExistBatch(node.addr, 7, 2, payload, &out), Status::kInvalid);
  // Truncated.
  EXPECT_EQ(t.ExistBatch(node.addr, 7, 2, payload.substr(0, 20), &out),
            Status::kInvalid);
  EXPECT_EQ(node.Counter("dfkv_exist_batch_requests_total"), 0u);
  payload = EncodeExistBatchPayload(keys, 2);
  ASSERT_EQ(t.ExistBatch(node.addr, 7, 2, payload, &out), Status::kOk);
  EXPECT_EQ(out, std::string(2, static_cast<char>(Status::kNotFound)));
}
