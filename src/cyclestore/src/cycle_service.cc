#include "cyclestore/cycle_service.h"

#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <utility>

#include <brpc/closure_guard.h>
#include <brpc/controller.h>
#include <butil/logging.h>
#include <google/protobuf/util/json_util.h>

#include "cyclestore/fsm_raft.h"
#include "cyclestore/raft_node.h"

namespace dfkv::cyclestore {
namespace {

Bytes BytesFromString(const std::string& value) {
  return Bytes(value.begin(), value.end());
}

template <std::size_t N>
std::string RawBytes(const std::array<std::uint8_t, N>& value) {
  return std::string(reinterpret_cast<const char*>(value.data()), value.size());
}

v1::TtlClass TtlToProto(TtlClass ttl) {
  return static_cast<v1::TtlClass>(static_cast<std::uint8_t>(ttl));
}

TtlClass TtlFromProto(v1::TtlClass ttl) {
  return static_cast<TtlClass>(static_cast<std::uint8_t>(ttl));
}

void FamilyToProto(const FamilyKey& source, v1::FamilyKey* destination) {
  destination->set_scope_id(source.scope_id);
  destination->set_cache_domain_id(source.cache_domain_id);
  destination->set_family_root_hash(source.family_root_hash.data(),
                                    source.family_root_hash.size());
}

NodeRefRecord NodeRefFromProto(const v1::NodeRef& source) {
  NodeRefRecord destination;
  const auto copy = [](const std::string& input, auto* output) {
    if (input.size() == output->size()) {
      std::copy(input.begin(), input.end(), output->begin());
    }
  };
  copy(source.node_id(), &destination.node_id);
  copy(source.node_incarnation(), &destination.node_incarnation);
  destination.page_hash = BytesFromString(source.page_hash());
  destination.depth = source.depth();
  return destination;
}

void NodeRefToProto(const NodeRefRecord& source, v1::NodeRef* destination) {
  destination->set_node_id(RawBytes(source.node_id));
  destination->set_node_incarnation(RawBytes(source.node_incarnation));
  destination->set_page_hash(source.page_hash.data(), source.page_hash.size());
  destination->set_depth(source.depth);
}

PathEvidenceRecord PathFromProto(const v1::PathEvidence& source) {
  PathEvidenceRecord destination;
  destination.pages.reserve(source.pages_size());
  for (const v1::PageEvidence& page : source.pages()) {
    PageEvidenceRecord record;
    record.page_hash = BytesFromString(page.page_hash());
    record.depth = page.depth();
    record.physical_evidence_digest = BytesFromString(page.physical_evidence_digest());
    destination.pages.push_back(std::move(record));
  }
  destination.has_expected_tip = source.has_expected_tip();
  if (destination.has_expected_tip) {
    destination.expected_tip = NodeRefFromProto(source.expected_tip());
  }
  return destination;
}

EvidenceCapabilityRecord CapabilityFromProto(const v1::EvidenceCapability& source) {
  EvidenceCapabilityRecord destination;
  destination.schema_version = source.schema_version();
  destination.family = FamilyFromProto(source.family());
  destination.data_epoch = source.data_epoch();
  destination.family_incarnation = source.family_incarnation();
  destination.root_generation = source.root_generation();
  destination.root_locked_ttl = TtlFromProto(source.root_locked_ttl());
  destination.expected_tip = NodeRefFromProto(source.expected_tip());
  const auto copy_digest = [](const std::string& input, Digest* output) {
    if (input.size() == output->size())
      std::copy(input.begin(), input.end(), output->begin());
  };
  copy_digest(source.canonical_path_digest(), &destination.canonical_path_digest);
  copy_digest(source.complete_page_evidence_digest(),
              &destination.complete_page_evidence_digest);
  destination.validated_apply_index = source.validated_apply_index();
  destination.page_count = source.page_count();
  return destination;
}

void CapabilityToProto(const EvidenceCapabilityRecord& source,
                       v1::EvidenceCapability* destination) {
  destination->set_schema_version(source.schema_version);
  FamilyToProto(source.family, destination->mutable_family());
  destination->set_data_epoch(source.data_epoch);
  destination->set_family_incarnation(source.family_incarnation);
  destination->set_root_generation(source.root_generation);
  destination->set_root_locked_ttl(TtlToProto(source.root_locked_ttl));
  NodeRefToProto(source.expected_tip, destination->mutable_expected_tip());
  destination->set_canonical_path_digest(RawBytes(source.canonical_path_digest));
  destination->set_complete_page_evidence_digest(
      RawBytes(source.complete_page_evidence_digest));
  destination->set_validated_apply_index(source.validated_apply_index);
  destination->set_page_count(source.page_count);
}

void TokenToProto(const LookupToken& source, TtlClass requested_ttl,
                  v1::LookupResponse* response) {
  const Bytes canonical = EncodeLookupToken(source);
  response->mutable_token()->set_canonical_payload(canonical.data(), canonical.size());
  response->mutable_token()->set_token_auth("");
  response->mutable_token()->set_auth_key_id(0);
  v1::LookupTokenPayload* token = response->mutable_payload();
  FamilyToProto(source.family, token->mutable_family());
  token->set_operation_id(source.operation_id);
  token->set_family_incarnation(source.family_incarnation);
  token->set_data_epoch(source.data_epoch);
  token->set_canonical_path_digest(RawBytes(source.canonical_path_digest));
  token->set_complete_page_evidence_digest(RawBytes(source.complete_page_evidence_digest));
  token->set_read_root_generation(source.read_root_generation);
  token->set_read_root_expire_at_ms(source.read_root_expire_at_ms);
  token->set_read_root_locked_ttl(TtlToProto(source.read_root_locked_ttl));
  const auto* requested_ttl_field =
      token->GetDescriptor()->FindFieldByName("requested_ttl");
  if (requested_ttl_field != nullptr) {
    token->GetReflection()->SetEnumValue(token, requested_ttl_field,
                                         static_cast<int>(requested_ttl));
  }
  token->set_intent(static_cast<v1::LookupIntent>(static_cast<std::uint8_t>(source.intent)));
  if (source.has_expected_tip) {
    NodeRefToProto(source.expected_tip, token->mutable_expected_tip());
  }
  NodeRefToProto(source.anchor, token->mutable_anchor());
  token->set_read_apply_index(source.read_apply_index);
  token->set_issued_at_ms(source.issued_at_ms);
  token->set_prefill_not_after_ms(source.prefill_not_after_ms);
  token->set_commit_not_after_ms(source.commit_not_after_ms);
  token->set_alive_depth(source.alive_depth);
  response->set_authoritative_now_ms(source.issued_at_ms);
}

void SetLookupUnavailable(v1::LookupResponse* response) {
  response->Clear();
  response->set_result(v1::UNAVAILABLE);
  response->set_shadow_only(true);
  response->set_no_replication(false);
}

void SetCommitUnavailable(v1::CommitResponse* response) {
  response->Clear();
  response->set_transport_error(v1::UNAVAILABLE);
  response->set_shadow_only(true);
  response->set_no_replication(false);
}

}  // namespace

FamilyKey FamilyFromProto(const v1::FamilyKey& family) {
  return FamilyKey{family.scope_id(), family.cache_domain_id(),
                   BytesFromString(family.family_root_hash())};
}

LookupCommand LookupCommandFromProto(const v1::LookupRequest& request,
                                     std::uint64_t apply_index,
                                     std::uint64_t term,
                                     std::int64_t issued_at_ms) {
  LookupCommand command;
  command.family = FamilyFromProto(request.family());
  command.operation_id = request.operation_id();
  command.path = PathFromProto(request.path());
  if (request.has_evidence_capability())
    command.evidence_capability = CapabilityFromProto(request.evidence_capability());
  command.requested_ttl = TtlFromProto(request.requested_ttl());
  command.apply_index = apply_index;
  command.term = term;
  command.issued_at_ms = issued_at_ms;
  command.linearizable = true;
  command.leader_known = true;
  return command;
}

CommitCommand CommitCommandFromProto(const v1::CommitRequest& request,
                                     std::uint64_t apply_index,
                                     std::uint64_t term,
                                     std::int64_t accepted_at_ms) {
  CommitCommand command;
  command.canonical_lookup_token = BytesFromString(request.token().canonical_payload());
  command.path = PathFromProto(request.path());
  if (request.has_evidence_capability())
    command.evidence_capability = CapabilityFromProto(request.evidence_capability());
  command.prefill_completed_at_ms = request.prefill_completed_at_ms();
  command.apply_index = apply_index;
  command.term = term;
  command.accepted_at_ms = accepted_at_ms;
  return command;
}

v1::LookupResponse LookupResponseFromFsm(const LookupResult& result,
                                          TtlClass requested_ttl) {
  v1::LookupResponse response;
  response.set_result(static_cast<v1::CycleResult>(static_cast<std::uint32_t>(result.result)));
  if (result.has_token) TokenToProto(result.token, requested_ttl, &response);
  if (result.evidence_capability.has_value())
    CapabilityToProto(*result.evidence_capability, response.mutable_evidence_capability());
  response.set_evidence_fallback_required(result.evidence_fallback_required);
  response.set_shadow_only(true);
  response.set_no_replication(false);
  return response;
}

v1::CommitResponse CommitResponseFromFsm(const CommitResult& result,
                                          bool has_final_receipt) {
  v1::CommitResponse response;
  if (result.evidence_fallback_required ||
      (result.result == FsmResult::kInvalidEvidence && !has_final_receipt)) {
    response.set_transport_error(v1::INVALID_EVIDENCE);
    response.set_evidence_fallback_required(result.evidence_fallback_required);
    response.set_shadow_only(true);
    response.set_no_replication(false);
    return response;  // Never manufacture a receipt shadowing a durable FINAL.
  }
  response.set_transport_error(has_final_receipt ? v1::RESULT_UNSPECIFIED
                                                 : v1::UNAVAILABLE);
  if (has_final_receipt) {
    v1::CommitReceipt* output = response.mutable_receipt();
    output->set_outcome(static_cast<v1::CycleResult>(
        static_cast<std::uint32_t>(result.result)));
    const CommitReceiptRecord& receipt = result.receipt;
    output->set_logical_commit_applied(receipt.logical_commit_applied);
    output->set_billing_eligible_for_new_cycle(
        receipt.billing_eligible_for_new_cycle);
    output->set_root_generation(receipt.root_generation);
    output->set_observed_current_generation(receipt.observed_current_generation);
    output->set_accepted_at_ms(receipt.accepted_at_ms);
    output->set_apply_index(receipt.apply_index);
    output->set_locked_ttl(TtlToProto(receipt.locked_ttl));
    output->set_lease_id(RawBytes(receipt.lease_id));
    output->set_lease_expire_at_ms(receipt.lease_expire_at_ms);
    output->set_new_node_count(receipt.new_node_count);
    output->set_path_digest(RawBytes(receipt.path_digest));
    output->set_receipt_digest(RawBytes(receipt.receipt_digest));
  }
  response.set_receipt_replayed(has_final_receipt && result.receipt_replayed);
  if (result.evidence_capability.has_value())
    CapabilityToProto(*result.evidence_capability, response.mutable_evidence_capability());
  response.set_evidence_fallback_required(result.evidence_fallback_required);
  response.set_shadow_only(true);
  response.set_no_replication(false);
  return response;
}

CycleServiceImpl::CycleServiceImpl(
    RaftNode* node, CycleRaftFsm* fsm,
    std::function<std::int64_t()> authoritative_now)
    : node_(node), fsm_(fsm), authoritative_now_(std::move(authoritative_now)) {}

void CycleServiceImpl::Lookup(google::protobuf::RpcController*,
                               const v1::LookupRequest* request,
                               v1::LookupResponse* response,
                               google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  if (node_->leader_term() < 0) {
    SetLookupUnavailable(response);
    return;
  }
  const braft::NodeStatus status = node_->get_status();
  const std::int64_t issued_at = authoritative_now_();
  const std::string payload = CycleRaftFsm::EncodeLookup(*request, issued_at);
  RaftResult result;
  const bool duplicate = fsm_->HasOperation(FamilyFromProto(request->family()),
                                             request->operation_id());
  const int rc = duplicate
      ? node_->read_barrier(payload, status.term, 10000, &result)
      : node_->apply(payload, status.term, 10000, &result);
  if (rc != 0) {
    LOG(WARNING) << "CYCLE_LOOKUP_UNAVAILABLE detail=" << result.status.error_cstr()
                 << " duplicate=" << duplicate;
    SetLookupUnavailable(response);
    return;
  }
  if (!response->ParseFromString(result.response.to_string())) {
    SetLookupUnavailable(response);
  }
}

void CycleServiceImpl::Commit(google::protobuf::RpcController*,
                               const v1::CommitRequest* request,
                               v1::CommitResponse* response,
                               google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  if (node_->leader_term() < 0) {
    SetCommitUnavailable(response);
    return;
  }
  const braft::NodeStatus status = node_->get_status();
  const std::int64_t accepted_at = authoritative_now_();
  const std::string payload = CycleRaftFsm::EncodeCommit(*request, accepted_at);
  RaftResult result;
  const int rc = node_->apply(payload, status.term, 10000, &result);
  if (rc != 0) {
    LOG(WARNING) << "CYCLE_COMMIT_UNAVAILABLE detail=" << result.status.error_cstr();
    SetCommitUnavailable(response);
    return;
  }
  if (!response->ParseFromString(result.response.to_string())) {
    SetCommitUnavailable(response);
  }
}

int RunCycleClient(const CycleClientOptions& options) {
  std::ifstream input(options.request_json_path);
  if (!input) {
    LOG(ERROR) << "cannot open request JSON " << options.request_json_path;
    return 2;
  }
  const std::string json((std::istreambuf_iterator<char>(input)),
                         std::istreambuf_iterator<char>());
  brpc::Channel channel;
  brpc::ChannelOptions channel_options;
  if (channel.Init(options.address.c_str(), &channel_options) != 0) return 1;
  brpc::Controller controller;
  controller.set_timeout_ms(options.timeout_ms);
  std::string output;
  google::protobuf::util::JsonPrintOptions print_options;
  print_options.add_whitespace = false;
  print_options.always_print_primitive_fields = true;

  if (options.operation == "lookup") {
    v1::LookupRequest request;
    const auto parse = google::protobuf::util::JsonStringToMessage(json, &request);
    if (!parse.ok()) {
      LOG(ERROR) << "invalid LookupRequest JSON: " << parse;
      return 2;
    }
    v1::LookupResponse response;
    v1::CycleStore_Stub stub(&channel);
    stub.Lookup(&controller, &request, &response, nullptr);
    if (controller.Failed()) SetLookupUnavailable(&response);
    const auto status = google::protobuf::util::MessageToJsonString(
        response, &output, print_options);
    if (!status.ok()) return 1;
  } else if (options.operation == "commit") {
    v1::CommitRequest request;
    const auto parse = google::protobuf::util::JsonStringToMessage(json, &request);
    if (!parse.ok()) {
      LOG(ERROR) << "invalid CommitRequest JSON: " << parse;
      return 2;
    }
    v1::CommitResponse response;
    v1::CycleStore_Stub stub(&channel);
    stub.Commit(&controller, &request, &response, nullptr);
    if (controller.Failed()) SetCommitUnavailable(&response);
    const auto status = google::protobuf::util::MessageToJsonString(
        response, &output, print_options);
    if (!status.ok()) return 1;
  } else {
    return 2;
  }
  std::cout << output << "\n";
  return 0;
}

}  // namespace dfkv::cyclestore
