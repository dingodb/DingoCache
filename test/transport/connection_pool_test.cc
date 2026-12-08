// TDD R8 — TcpTransport connection pooling + server keep-alive.
// Many sequential requests over one transport must REUSE connections (not dial
// per call), and survive a stale pooled connection.
#include "cache/kv_node_server.h"
#include "client/key_map.h"
#include "transport/tcp_transport.h"

#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace dfkv;  // NOLINT

namespace {
struct Node {
  fs::path dir;
  std::unique_ptr<KvNodeServer> srv;
  std::string addr;
};
std::unique_ptr<Node> Start(const std::string& tag) {
  auto n = std::make_unique<Node>();
  n->dir = fs::temp_directory_path() / ("dfkv_pool_" + tag);
  fs::remove_all(n->dir);
  fs::create_directories(n->dir);
  n->srv = std::make_unique<KvNodeServer>(n->dir.string(), 1ull << 30);
  EXPECT_EQ(n->srv->Start(0), Status::kOk);
  n->addr = "127.0.0.1:" + std::to_string(n->srv->port());
  return n;
}

uint64_t MetricValue(const std::string& text, const std::string& name) {
  const std::string marker = "\n" + name + " ";
  const size_t pos = text.find(marker);
  EXPECT_NE(pos, std::string::npos) << text;
  if (pos == std::string::npos) return 0;
  return std::stoull(text.substr(pos + marker.size()));
}

int UnusedLoopbackPort() {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  EXPECT_GE(fd, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  EXPECT_EQ(::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
  socklen_t len = sizeof(addr);
  EXPECT_EQ(::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len), 0);
  const int port = ntohs(addr.sin_port);
  ::close(fd);
  return port;
}

// A real keep-alive TCP peer whose valid Range replies are released explicitly
// after each complete request arrives. This makes pool occupancy deterministic
// without delaying or replacing any transport code under test.
class GatedRangeServer {
 public:
  GatedRangeServer() {
    lfd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (::bind(lfd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0)
      return;
    if (::listen(lfd_, 4) != 0) return;
    socklen_t len = sizeof(addr);
    if (::getsockname(lfd_, reinterpret_cast<sockaddr*>(&addr), &len) != 0)
      return;
    port_ = ntohs(addr.sin_port);
    thread_ = std::thread([this] { Serve(); });
  }

  ~GatedRangeServer() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stopping_ = true;
    }
    cv_.notify_all();
    if (lfd_ >= 0) {
      ::shutdown(lfd_, SHUT_RDWR);
      ::close(lfd_);
    }
    {
      std::lock_guard<std::mutex> lk(connection_mu_);
      if (fd_ >= 0) ::shutdown(fd_, SHUT_RDWR);
    }
    if (thread_.joinable()) thread_.join();
    if (fd_ >= 0) ::close(fd_);
  }

  int port() const { return port_; }

  bool WaitForRequest(size_t count) {
    std::unique_lock<std::mutex> lk(mu_);
    return cv_.wait_for(lk, std::chrono::seconds(5),
                        [&] { return requests_ >= count || stopping_; }) &&
           requests_ >= count;
  }

  void ReleaseNext() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      ++releases_;
    }
    cv_.notify_all();
  }

  size_t RequestCount() const {
    std::lock_guard<std::mutex> lk(mu_);
    return requests_;
  }

 private:
  void Serve() {
    const int accepted = ::accept(lfd_, nullptr, nullptr);
    if (accepted < 0) return;
    {
      std::lock_guard<std::mutex> lk(connection_mu_);
      std::lock_guard<std::mutex> state_lk(mu_);
      if (stopping_) {
        ::close(accepted);
        return;
      }
      fd_ = accepted;
    }

    for (;;) {
      char prefix[kReqPrefix];
      if (!net::ReadAll(accepted, prefix, kReqPrefix)) return;
      ReqFields request;
      if (!DecodeReq(prefix, &request) ||
          request.op != static_cast<uint8_t>(WireOp::kRange) ||
          request.payload_len != 0)
        return;

      size_t number = 0;
      {
        std::unique_lock<std::mutex> lk(mu_);
        number = ++requests_;
        cv_.notify_all();
        cv_.wait(lk, [&] { return stopping_ || releases_ >= number; });
        if (stopping_) return;
      }

      const std::string body(request.length, 'r');
      char response[kRespPrefix];
      EncodeResp(response, Status::kOk, body.size(), body.size());
      if (!net::WriteAll(accepted, response, kRespPrefix) ||
          !net::WriteAll(accepted, body.data(), body.size()))
        return;
    }
  }

  int lfd_ = -1;
  int port_ = 0;
  int fd_ = -1;
  std::thread thread_;
  mutable std::mutex mu_;
  std::mutex connection_mu_;
  std::condition_variable cv_;
  size_t requests_ = 0;
  size_t releases_ = 0;
  bool stopping_ = false;
};
}  // namespace

TEST(ConnectionPool, SequentialRequestsReuseOneConnection) {
  auto n = Start("reuse");
  TcpTransport t;
  std::string v(256, 'p');
  const int N = 100;
  for (int i = 0; i < N; ++i) {
    BlockKey bk = ToBlockKey("test/model", "k" + std::to_string(i));
    ASSERT_EQ(t.Cache(n->addr, bk, v.data(), v.size()), Status::kOk);
  }
  for (int i = 0; i < N; ++i) {
    BlockKey bk = ToBlockKey("test/model", "k" + std::to_string(i));
    std::string out;
    ASSERT_EQ(t.Range(n->addr, bk, 0, v.size(), &out), Status::kOk);
    ASSERT_EQ(out, v);
  }
  // 200 ops over one transport -> connections reused, far fewer than 200 accepts
  EXPECT_LE(n->srv->AcceptCount(), 4u) << "accepts=" << n->srv->AcceptCount();
  n->srv->Stop();
}

TEST(ConnectionPool, CorrectnessAcrossManyKeys) {
  auto n = Start("correct");
  TcpTransport t;
  for (int i = 0; i < 50; ++i) {
    BlockKey bk = ToBlockKey("test/model", "c" + std::to_string(i));
    std::string v = "val_" + std::to_string(i);
    ASSERT_EQ(t.Cache(n->addr, bk, v.data(), v.size()), Status::kOk);
  }
  for (int i = 0; i < 50; ++i) {
    BlockKey bk = ToBlockKey("test/model", "c" + std::to_string(i));
    bool e = false;
    ASSERT_EQ(t.Exist(n->addr, bk, &e), Status::kOk);
    EXPECT_TRUE(e);
    std::string out;
    ASSERT_EQ(t.Range(n->addr, bk, 0, 64, &out), Status::kOk);
    EXPECT_EQ(out, "val_" + std::to_string(i));
  }
  n->srv->Stop();
}

TEST(ConnectionPool, DeviceDestinationsUseStagedPublication) {
  auto n = Start("device_destination");
  TcpTransport t;
  const BlockKey key = ToBlockKey("test/model", "device_destination");
  const std::string value = "abcdefgh";
  ASSERT_EQ(t.Cache(n->addr, key, value.data(), value.size()), Status::kOk);
  const uint64_t accepts = n->srv->AcceptCount();

  std::string device_destination(value.size(), '!');
  std::vector<uint64_t> value_lengths;
  const auto device_status = t.RangeInto(
      n->addr, {key},
      {RangeDst{device_destination.data(), device_destination.size(),
                DestinationMemoryKind::kDevice}},
      &value_lengths);
  ASSERT_EQ(device_status.size(), 1u);
  // A destination this process cannot publish to is its own failure, not
  // the node's (kIOError would cool the node).
  EXPECT_EQ(device_status[0], Status::kInvalid);
  ASSERT_EQ(value_lengths.size(), 1u);
  EXPECT_EQ(value_lengths[0], 0u);  // no length next to a local kInvalid
  EXPECT_EQ(device_destination, std::string(value.size(), '!'));

  std::string host_segment(3, '!');
  std::string device_segment(value.size() - host_segment.size(), '!');
  const RangeDstMulti mixed_destination{{
      RangeDstSegment{host_segment.data(), host_segment.size()},
      RangeDstSegment{device_segment.data(), device_segment.size(),
                      DestinationMemoryKind::kDevice},
  }};
  std::vector<size_t> out_lengths;
  const auto mixed_status =
      t.RangeIntoMulti(n->addr, {key}, {mixed_destination}, &out_lengths);
  ASSERT_EQ(mixed_status.size(), 1u);
  EXPECT_EQ(mixed_status[0], Status::kInvalid);
  ASSERT_EQ(out_lengths.size(), 1u);
  EXPECT_EQ(out_lengths[0], 0u);
  EXPECT_EQ(host_segment, value.substr(0, host_segment.size()));
  EXPECT_EQ(device_segment, std::string(device_segment.size(), '!'));

  std::string host_destination(value.size(), '!');
  const auto host_status = t.RangeInto(
      n->addr, {key},
      {RangeDst{host_destination.data(), host_destination.size()}},
      &value_lengths);
  ASSERT_EQ(host_status.size(), 1u);
  EXPECT_EQ(host_status[0], Status::kOk);
  EXPECT_EQ(host_destination, value);
  EXPECT_EQ(n->srv->AcceptCount(), accepts);
  n->srv->Stop();
}

TEST(ConnectionPool, SurvivesStalePooledConnection) {
  // Put via transport, restart the server (old pooled fd is now stale), then a
  // new request must transparently reconnect (retry once) — not hard-fail.
  auto n = Start("stale");
  TcpTransport t;
  BlockKey bk = ToBlockKey("test/model", "warm");
  std::string v(64, 'w');
  ASSERT_EQ(t.Cache(n->addr, bk, v.data(), v.size()), Status::kOk);  // pools a conn
  // bounce the server on the SAME port to invalidate the pooled connection
  int port = n->srv->port();
  n->srv->Stop();
  n->srv.reset();  // gives up the cache directory's lock
  n->srv = std::make_unique<KvNodeServer>(n->dir.string(), 1ull << 30);
  ASSERT_EQ(n->srv->Start(port), Status::kOk);
  // existing data reloaded from disk; request must reconnect through stale fd
  std::string out;
  EXPECT_EQ(t.Range(n->addr, bk, 0, v.size(), &out), Status::kOk);
  EXPECT_EQ(out, v);
  EXPECT_EQ(
      MetricValue(
          t.MetricsText(),
          "dfkv_transport_pool_retirements_total{reason=\"error\"}"),
      1u);
  n->srv->Stop();
}

namespace {
// kBurstCalls concurrent 4 MiB PUTs released at the same instant.
constexpr size_t kBurstCalls = 12;
void RunBurst(TcpTransport* t, const std::string& addr) {
  std::string value(4u << 20, 'a');
  std::vector<Status> statuses(kBurstCalls, Status::kIOError);
  std::mutex start_mu;
  std::condition_variable start_cv;
  size_t ready = 0;
  bool go = false;
  std::vector<std::thread> threads;
  threads.reserve(kBurstCalls);
  for (size_t i = 0; i < kBurstCalls; ++i) {
    threads.emplace_back([&, i] {
      {
        std::unique_lock<std::mutex> lk(start_mu);
        ++ready;
        start_cv.notify_all();
        start_cv.wait(lk, [&] { return go; });
      }
      const BlockKey key =
          ToBlockKey("test/model", "parallel-" + std::to_string(i));
      statuses[i] = t->Cache(addr, key, value.data(), value.size());
    });
  }
  {
    std::unique_lock<std::mutex> lk(start_mu);
    start_cv.wait(lk, [&] { return ready == kBurstCalls; });
    go = true;
  }
  start_cv.notify_all();
  for (auto& thread : threads) thread.join();
  for (Status status : statuses) EXPECT_EQ(status, Status::kOk);
}
}  // namespace

// The pool never holds more than max_connections. With idle retirement out of
// the picture nothing is ever closed, so the number of connections the server
// accepted IS the peak, and the bound can be asserted exactly. (With a short
// idle timeout a connection that sits idle for a moment during the burst is
// legitimately retired and redialed, and the accept count exceeds the bound
// while the pool never does; that is the next test.)
TEST(ConnectionPool, ConcurrentLoadGrowsToBoundAndReuses) {
  auto n = Start("adaptive-grow");
  EndpointPoolOptions options;
  options.min_connections = 1;
  options.max_connections = 3;
  options.idle_timeout_ms = 60000;
  options.acquire_timeout_ms = 10000;
  TcpTransport t(options);

  RunBurst(&t, n->addr);

  const size_t accepts_after_burst = n->srv->AcceptCount();
  EXPECT_GE(accepts_after_burst, 2u);
  EXPECT_LE(accepts_after_burst, options.max_connections);
  std::string metrics = t.MetricsText();
  EXPECT_EQ(MetricValue(metrics, "dfkv_transport_pool_connections"),
            accepts_after_burst);
  EXPECT_EQ(MetricValue(metrics, "dfkv_transport_pool_inflight"), 0u);
  EXPECT_EQ(MetricValue(metrics, "dfkv_transport_pool_selections_total"),
            kBurstCalls);
  EXPECT_EQ(MetricValue(
                metrics,
                "dfkv_transport_pool_retirements_total{reason=\"idle\"}"),
            0u);
  EXPECT_EQ(MetricValue(
                metrics,
                "dfkv_transport_pool_retirements_total{reason=\"error\"}"),
            0u);

  // Steady-state calls reuse existing sockets: no connection per operation.
  for (size_t i = 0; i < 20; ++i) {
    bool exists = false;
    EXPECT_EQ(t.Exist(n->addr,
                      ToBlockKey("test/model",
                                 "parallel-" + std::to_string(i % kBurstCalls)),
                      &exists),
              Status::kOk);
    EXPECT_TRUE(exists);
  }
  EXPECT_EQ(n->srv->AcceptCount(), accepts_after_burst);
  n->srv->Stop();
}

// Idle connections are retired opportunistically at the next acquisition, down
// to the warm minimum. A retirement may already happen during the burst, so
// the accept count is not bounded here; the accounting is: every connection
// ever opened beyond the minimum has been retired as idle.
TEST(ConnectionPool, IdleConnectionsRetireDownToTheWarmMinimum) {
  auto n = Start("adaptive-shrink");
  EndpointPoolOptions options;
  options.min_connections = 1;
  options.max_connections = 3;
  options.idle_timeout_ms = 2;
  options.acquire_timeout_ms = 10000;
  TcpTransport t(options);

  RunBurst(&t, n->addr);

  // Every connection the burst dialed has completed a call, so the server has
  // accepted them all and no dial is in flight.
  const size_t accepts_after_burst = n->srv->AcceptCount();
  EXPECT_GE(accepts_after_burst, 2u);  // the pool did grow
  std::string metrics = t.MetricsText();
  EXPECT_LE(MetricValue(metrics, "dfkv_transport_pool_connections"),
            options.max_connections);
  EXPECT_EQ(MetricValue(metrics, "dfkv_transport_pool_inflight"), 0u);

  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  bool exists = false;
  EXPECT_EQ(t.Exist(n->addr, ToBlockKey("test/model", "parallel-0"), &exists),
            Status::kOk);
  EXPECT_TRUE(exists);
  // The call was served by the connection that was kept: retiring everything
  // and dialing again would also end with one connection, but with one more
  // accept.
  EXPECT_EQ(n->srv->AcceptCount(), accepts_after_burst);
  metrics = t.MetricsText();
  EXPECT_EQ(MetricValue(metrics, "dfkv_transport_pool_connections"),
            options.min_connections);
  EXPECT_EQ(MetricValue(
                metrics,
                "dfkv_transport_pool_retirements_total{reason=\"error\"}"),
            0u);
  EXPECT_EQ(
      MetricValue(
          metrics,
          "dfkv_transport_pool_retirements_total{reason=\"idle\"}"),
      accepts_after_burst - options.min_connections);
  n->srv->Stop();
}

TEST(ConnectionPool, AcquireDeadlineIsLocalResourceExhaustionForBothReadShapes) {
  GatedRangeServer server;
  const std::string node = "127.0.0.1:" + std::to_string(server.port());
  EndpointPoolOptions options;
  options.max_connections = 1;
  options.acquire_timeout_ms = 200;
  TcpTransport t(options);
  t.set_timeouts(1000, 5000);
  const BlockKey key = ToBlockKey("test/model", "acquire-deadline");
  const std::string expected(16, 'r');

  Status held_status = Status::kIOError;
  std::string held_out;
  std::thread held([&] {
    held_status = t.Range(node, key, 0, expected.size(), &held_out);
  });
  const bool string_request_received = server.WaitForRequest(1);
  EXPECT_TRUE(string_request_received);
  Status string_deadline_status = Status::kIOError;
  auto started = std::chrono::steady_clock::now();
  if (string_request_received) {
    std::string blocked_out;
    string_deadline_status = t.Range(node, key, 0, expected.size(), &blocked_out);
  }
  const auto string_wait = std::chrono::steady_clock::now() - started;
  EXPECT_EQ(server.RequestCount(), 1u);
  EXPECT_EQ(MetricValue(t.MetricsText(), "dfkv_transport_pool_inflight"), 1u);
  server.ReleaseNext();
  held.join();
  ASSERT_TRUE(string_request_received);
  EXPECT_EQ(string_deadline_status, Status::kResourceExhausted);
  EXPECT_GE(string_wait, std::chrono::milliseconds(200));
  EXPECT_EQ(held_status, Status::kOk);
  EXPECT_EQ(held_out, expected);

  Status held_into_status = Status::kIOError;
  std::string held_into_out(expected.size(), '!');
  std::vector<uint64_t> held_into_lengths;
  std::thread held_into([&] {
    const auto statuses = t.RangeInto(
        node, {key}, {RangeDst{held_into_out.data(), held_into_out.size()}},
        &held_into_lengths);
    if (statuses.size() == 1) held_into_status = statuses[0];
  });
  const bool into_request_received = server.WaitForRequest(2);
  EXPECT_TRUE(into_request_received);
  std::vector<Status> into_deadline_statuses;
  std::vector<uint64_t> into_deadline_lengths;
  std::string into_deadline_out(expected.size(), '!');
  started = std::chrono::steady_clock::now();
  if (into_request_received) {
    into_deadline_statuses = t.RangeInto(
        node, {key},
        {RangeDst{into_deadline_out.data(), into_deadline_out.size()}},
        &into_deadline_lengths);
  }
  const auto into_wait = std::chrono::steady_clock::now() - started;
  EXPECT_EQ(server.RequestCount(), 2u);
  server.ReleaseNext();
  held_into.join();
  ASSERT_TRUE(into_request_received);
  ASSERT_EQ(into_deadline_statuses.size(), 1u);
  EXPECT_EQ(into_deadline_statuses[0], Status::kResourceExhausted);
  EXPECT_GE(into_wait, std::chrono::milliseconds(200));
  ASSERT_EQ(into_deadline_lengths.size(), 1u);
  EXPECT_EQ(into_deadline_lengths[0], 0u);
  EXPECT_EQ(into_deadline_out, std::string(expected.size(), '!'));
  EXPECT_EQ(held_into_status, Status::kOk);
  ASSERT_EQ(held_into_lengths.size(), 1u);
  EXPECT_EQ(held_into_lengths[0], expected.size());
  EXPECT_EQ(held_into_out, expected);

  Status recovery_status = Status::kIOError;
  std::string recovery_out;
  std::thread recovery([&] {
    recovery_status = t.Range(node, key, 0, expected.size(), &recovery_out);
  });
  const bool recovery_request_received = server.WaitForRequest(3);
  EXPECT_TRUE(recovery_request_received);
  server.ReleaseNext();
  recovery.join();
  ASSERT_TRUE(recovery_request_received);
  EXPECT_EQ(recovery_status, Status::kOk);
  EXPECT_EQ(recovery_out, expected);
  EXPECT_EQ(server.RequestCount(), 3u);

  const std::string metrics = t.MetricsText();
  EXPECT_EQ(MetricValue(metrics, "dfkv_transport_pool_connections"), 1u);
  EXPECT_EQ(MetricValue(metrics, "dfkv_transport_pool_inflight"), 0u);
  EXPECT_EQ(MetricValue(metrics, "dfkv_transport_pool_selections_total"), 3u);
  EXPECT_EQ(MetricValue(
                metrics,
                "dfkv_transport_pool_retirements_total{reason=\"error\"}"),
            0u);
  EXPECT_EQ(MetricValue(metrics, "dfkv_transport_pool_backoff_events_total"),
            0u);
  EXPECT_EQ(
      MetricValue(metrics, "dfkv_transport_pool_backoff_suppressed_total"),
      0u);
}

TEST(ConnectionPool, FailedDialEntersBackoffAndSuppressesImmediateRetry) {
  // The windows are wide on purpose: the second call of each pair must land
  // inside the backoff the first one started (200 ms, then 400 ms), and the
  // sleep between the pairs must outlast the first backoff. A few milliseconds
  // are not enough under a sanitizer on a loaded machine.
  EndpointPoolOptions options;
  options.max_connections = 4;
  options.backoff_base_ms = 200;
  options.backoff_max_ms = 800;
  TcpTransport t(options);
  t.set_timeouts(50, 50);
  const std::string node =
      "127.0.0.1:" + std::to_string(UnusedLoopbackPort());
  bool exists = false;
  EXPECT_EQ(t.Exist(node, ToBlockKey("test/model", "down"), &exists),
            Status::kIOError);
  EXPECT_EQ(t.Exist(node, ToBlockKey("test/model", "down"), &exists),
            Status::kIOError);
  std::this_thread::sleep_for(std::chrono::milliseconds(250));
  EXPECT_EQ(t.Exist(node, ToBlockKey("test/model", "down"), &exists),
            Status::kIOError);
  EXPECT_EQ(t.Exist(node, ToBlockKey("test/model", "down"), &exists),
            Status::kIOError);

  const std::string metrics = t.MetricsText();
  EXPECT_EQ(MetricValue(metrics, "dfkv_transport_pool_connections"), 0u);
  EXPECT_EQ(MetricValue(metrics, "dfkv_transport_pool_backoff_endpoints"), 1u);
  EXPECT_EQ(MetricValue(metrics, "dfkv_transport_pool_backoff_events_total"),
            2u);
  EXPECT_EQ(
      MetricValue(metrics, "dfkv_transport_pool_backoff_suppressed_total"),
      2u);
}
