#ifndef DFKV_CYCLESTORE_CYCLE_SERVICE_H_
#define DFKV_CYCLESTORE_CYCLE_SERVICE_H_

#include <cstdint>
#include <functional>
#include <string>

#include <brpc/channel.h>

#include "cycle_store.pb.h"
#include "cyclestore/fsm.h"

namespace dfkv::cyclestore {

class CycleRaftFsm;
class RaftNode;

FamilyKey FamilyFromProto(const v1::FamilyKey& family);
LookupCommand LookupCommandFromProto(const v1::LookupRequest& request,
                                     std::uint64_t apply_index,
                                     std::uint64_t term,
                                     std::int64_t issued_at_ms);
CommitCommand CommitCommandFromProto(const v1::CommitRequest& request,
                                     std::uint64_t apply_index,
                                     std::uint64_t term,
                                     std::int64_t accepted_at_ms);
v1::LookupResponse LookupResponseFromFsm(const LookupResult& result,
                                         TtlClass requested_ttl);
v1::CommitResponse CommitResponseFromFsm(const CommitResult& result,
                                         bool has_final_receipt);

// Production CycleStore RPC surface. First token issuance is replicated apply;
// an existing operation is executed as a replicated READ_BARRIER. Both paths
// complete only with the immutable result generated inside on_apply.
class CycleServiceImpl final : public v1::CycleStore {
 public:
  CycleServiceImpl(RaftNode* node, CycleRaftFsm* fsm,
                   std::function<std::int64_t()> authoritative_now);

  void Lookup(google::protobuf::RpcController* controller,
              const v1::LookupRequest* request,
              v1::LookupResponse* response,
              google::protobuf::Closure* done) override;
  void Commit(google::protobuf::RpcController* controller,
              const v1::CommitRequest* request,
              v1::CommitResponse* response,
              google::protobuf::Closure* done) override;

 private:
  RaftNode* node_;
  CycleRaftFsm* fsm_;
  std::function<std::int64_t()> authoritative_now_;
};

struct CycleClientOptions {
  std::string address;
  std::string operation;  // "lookup" or "commit"
  std::string request_json_path;
  int timeout_ms = 10000;
};

// Same-binary CLI used by the real-process harness. It invokes the public
// Lookup/Commit stubs and prints the ordinary protobuf JSON response.
int RunCycleClient(const CycleClientOptions& options);

}  // namespace dfkv::cyclestore

#endif  // DFKV_CYCLESTORE_CYCLE_SERVICE_H_
