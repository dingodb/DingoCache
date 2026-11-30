#include "cyclestore/fsm.h"
#include "records_test_support.h"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace dfkv::cyclestore {
namespace {
namespace fs = std::filesystem;

bool StoreOk(const StoreStatus& status) {
  if (!status.ok()) std::printf("STORE ERROR: %s: %s\n", StoreErrorName(status.error), status.detail.c_str());
  return status.ok();
}

struct TempDirectory {
  TempDirectory() {
    path = fs::current_path() / ("dfkv-cyclestore-s2-fsm-" + std::to_string(::getpid()));
    fs::create_directories(path);
  }
  ~TempDirectory() { std::error_code error; fs::remove_all(path, error); }
  fs::path path;
};

FamilyKey TestFamily() { return FamilyKey{"scope", "domain", {'r', 'o', 'o', 't'}}; }
Bytes Label(const char* text) { return Bytes(text, text + std::char_traits<char>::length(text)); }
PathEvidenceRecord Path(const std::vector<std::string>& labels) {
  PathEvidenceRecord path;
  FamilyKey family = TestFamily();
  for (std::size_t depth = 0; depth < labels.size(); ++depth) {
    Bytes hash = depth == 0 ? family.family_root_hash : Label(labels[depth].c_str());
    path.pages.push_back(PageEvidenceRecord{hash, static_cast<std::uint32_t>(depth),
                                            Bytes{static_cast<std::uint8_t>(depth + 1)}});
  }
  return path;
}

struct Fixture {
  Fixture() { Restart(true); }
  void Restart(bool initialize = false) {
    fault_store = nullptr;
    machine.reset();
    OpenStoreOptions options;
    options.path = (temp.path / "db").string();
    options.initialize_new = initialize;
    std::unique_ptr<Store> store;
    const StoreStatus store_status = Store::Open(options, &store);
    if (!store_status.ok()) std::printf("OPEN STORE: %s: %s\n", StoreErrorName(store_status.error), store_status.detail.c_str());
    if (!test::suite.Check(store_status.ok(), "open FSM store", __FILE__, __LINE__)) return;
    FsmConfig config;
    Store* const fault_target = store.get();
    std::unique_ptr<CycleStateMachine> opened;
    const StoreStatus fsm_status = CycleStateMachine::Open(std::move(store), config, &opened);
    if (!fsm_status.ok()) {
      std::printf("OPEN FSM: %s\n", fsm_status.detail.c_str());
      std::fflush(stdout);
    }
    if (!test::suite.Check(fsm_status.ok(), "open FSM", __FILE__, __LINE__)) return;
    fault_store = opened ? fault_target : nullptr;
    machine = std::move(opened);
    if (machine) next_index = machine->MetaForTest().last_applied_index + 1;
  }
  LookupResult Lookup(const std::string& operation, const PathEvidenceRecord& path,
                      std::int64_t now, TtlClass ttl = TtlClass::k5m,
                      const FamilyKey& family = TestFamily()) {
    LookupCommand command;
    command.family = family;
    command.operation_id = operation;
    command.path = path;
    command.requested_ttl = ttl;
    command.apply_index = next_index;
    command.term = 7;
    command.issued_at_ms = now;
    LookupResult result = machine->IssueLookup(command);
    if (result.result == FsmResult::kUnavailable || result.result == FsmResult::kClockUnavailable)
      std::printf("LOOKUP %s: %s (%s)\n", operation.c_str(), FsmResultName(result.result), result.detail.c_str());
    if (result.result == FsmResult::kOk)
      CHECK(machine->MetaForTest().last_applied_index == command.apply_index);
    next_index = machine->MetaForTest().last_applied_index + 1;
    return result;
  }
  LookupResult Read(const std::string& operation, const PathEvidenceRecord& path,
                    std::int64_t now, TtlClass ttl = TtlClass::k5m) {
    LookupCommand command;
    command.family = TestFamily();
    command.operation_id = operation;
    command.path = path;
    command.requested_ttl = ttl;
    command.apply_index = next_index;
    command.term = 7;
    command.issued_at_ms = now;
    return machine->ReadLookup(command);
  }
  CommitResult Commit(const LookupToken& token, const PathEvidenceRecord& path,
                      std::uint64_t prefill, std::int64_t accepted) {
    CommitCommand command;
    command.canonical_lookup_token = EncodeLookupToken(token);
    command.path = path;
    command.prefill_completed_at_ms = prefill;
    command.apply_index = next_index;
    command.term = 7;
    command.accepted_at_ms = accepted;
    CommitResult result = machine->ApplyCommit(command);
    if (result.result == FsmResult::kUnavailable || result.result == FsmResult::kClockUnavailable)
      std::printf("COMMIT %s: %s (%s)\n", token.operation_id.c_str(), FsmResultName(result.result), result.detail.c_str());
    if (result.result != FsmResult::kClockUnavailable && result.result != FsmResult::kUnavailable)
      CHECK(machine->MetaForTest().last_applied_index == command.apply_index);
    next_index = machine->MetaForTest().last_applied_index + 1;
    return result;
  }
  LookupResult LookupCapability(const std::string& operation,
                                      const EvidenceCapabilityRecord& capability,
                                      std::int64_t now, TtlClass ttl = TtlClass::k5m) {
    LookupCommand command;
    command.family = capability.family;
    command.operation_id = operation;
    command.evidence_capability = capability;
    command.requested_ttl = ttl;
    command.apply_index = next_index;
    command.term = 7;
    command.issued_at_ms = now;
    LookupResult result = machine->IssueLookup(command);
    next_index = machine->MetaForTest().last_applied_index + 1;
    return result;
  }
  LookupResult ReadCapability(const std::string& operation,
                              const EvidenceCapabilityRecord& capability,
                              std::int64_t now, TtlClass ttl = TtlClass::k5m) {
    LookupCommand command;
    command.family = capability.family;
    command.operation_id = operation;
    command.evidence_capability = capability;
    command.requested_ttl = ttl;
    command.apply_index = next_index;
    command.term = 7;
    command.issued_at_ms = now;
    command.linearizable = true;
    command.leader_known = true;
    return machine->ReadLookup(command);
  }
  CommitResult CommitCapability(const LookupToken& token,
                                const EvidenceCapabilityRecord& capability,
                                std::uint64_t prefill, std::int64_t accepted) {
    CommitCommand command;
    command.canonical_lookup_token = EncodeLookupToken(token);
    command.evidence_capability = capability;
    command.prefill_completed_at_ms = prefill;
    command.apply_index = next_index;
    command.term = 7;
    command.accepted_at_ms = accepted;
    CommitResult result = machine->ApplyCommit(command);
    next_index = machine->MetaForTest().last_applied_index + 1;
    return result;
  }
  FsmResult Collect(std::int64_t now, bool drop = false) {
    GcCommand command;
    command.family = TestFamily();
    command.drop_fence = drop;
    command.apply_index = next_index;
    command.term = 7;
    command.now_ms = now;
    const FsmResult result = machine->Collect(command);
    if (result == FsmResult::kUnavailable)
      std::printf("COLLECT: %s\n", machine->LastErrorForTest().c_str());
    if (result != FsmResult::kClockUnavailable)
      CHECK(machine->MetaForTest().last_applied_index == command.apply_index);
    next_index = machine->MetaForTest().last_applied_index + 1;
    return result;
  }
  TempDirectory temp;
  std::unique_ptr<CycleStateMachine> machine;
  Store* fault_store = nullptr;  // Non-owning; machine owns the Store.
  std::uint64_t next_index = 1;
};

void CheckToken(const LookupResult& lookup) { CHECK(lookup.has_token); CHECK(lookup.shadow_only); CHECK(lookup.no_replication); }

void TestMissingTtlIsBusinessInvalid() {
  Fixture fixture;
  const auto path = Path({"root", "a"});
  const auto missing = fixture.Lookup("required-ttl", path, 0, TtlClass::kUnspecified);
  CHECK(missing.result == FsmResult::kInvalidEvidence);
  CHECK(!missing.has_token);
  CHECK(missing.detail == "requested TTL must be explicitly supported");
  CHECK(fixture.machine->MetaForTest().last_applied_index == 0);
  CHECK(!fixture.machine->ProjectionForTest(TestFamily()).present);

  const auto valid = fixture.Lookup("required-ttl", path, 0);
  REQUIRE(valid.result == FsmResult::kOk);
  CHECK(fixture.machine->MetaForTest().last_applied_index == 1);
  const auto missing_duplicate = fixture.Read("required-ttl", path, 0, TtlClass::kUnspecified);
  CHECK(missing_duplicate.result == FsmResult::kInvalidEvidence);
  CHECK(!missing_duplicate.has_token);
  const auto duplicate = fixture.Read("required-ttl", path, 0);
  REQUIRE(duplicate.result == FsmResult::kOk);
  CHECK(EncodeLookupToken(duplicate.token) == EncodeLookupToken(valid.token));
  REQUIRE(fixture.Commit(valid.token, path, 0, 0).result == FsmResult::kRootCycleCreated);
  CHECK(fixture.machine->ValidateInvariantsForTest());
}

void TestDuplicatePersistentUniqueKeyIsInvalidBeforeProduce() {
  Fixture fixture;
  const auto duplicate_path = Path({"root", "x", "x"});
  const auto invalid = fixture.Lookup("duplicate-key", duplicate_path, 0);
  CHECK(invalid.result == FsmResult::kInvalidEvidence);
  CHECK(!invalid.has_token);
  CHECK(invalid.detail == "path contains a duplicate persistent unique-index key");
  CHECK(fixture.machine->MetaForTest().last_applied_index == 0);
  CHECK(!fixture.machine->ProjectionForTest(TestFamily()).present);

  const auto valid_path = Path({"root", "x"});
  const auto valid = fixture.Lookup("valid-after-duplicate", valid_path, 0);
  REQUIRE(valid.result == FsmResult::kOk);
  REQUIRE(fixture.Commit(valid.token, valid_path, 0, 0).result == FsmResult::kRootCycleCreated);
  CHECK(fixture.machine->ProjectionForTest(TestFamily()).operations.size() == 1);
  CHECK(!fixture.machine->LookupForTest(TestFamily(), "duplicate-key").has_token);
  std::vector<StoredRecord> unique_records;
  REQUIRE(StoreOk(fixture.fault_store->ScanRecords(
      RecordKind::kNodeUniqueIndex, &unique_records)));
  CHECK(unique_records.size() == 2);
  fixture.Restart();
  REQUIRE(fixture.machine != nullptr);
  CHECK(fixture.machine->ValidateInvariantsForTest());
  CHECK(fixture.machine->ProjectionForTest(TestFamily()).operations.size() == 1);
}

void TestBootstrapDuplicateReadAndRecovery() {
  Fixture fixture;
  const auto path = Path({"root", "a"});
  const LookupResult lookup = fixture.Lookup("bootstrap", path, 0);
  REQUIRE(lookup.result == FsmResult::kOk);
  CheckToken(lookup);
  CHECK(lookup.alive_depth == -1);
  CHECK(lookup.token.intent == LookupIntent::kCreateNextRoot);
  const LookupResult duplicate = fixture.Read("bootstrap", path, 50);
  REQUIRE(duplicate.result == FsmResult::kOk);
  CHECK(EncodeLookupToken(duplicate.token) == EncodeLookupToken(lookup.token));
  const CommitResult commit = fixture.Commit(lookup.token, path, 0, 0);
  REQUIRE(commit.result == FsmResult::kRootCycleCreated);
  CHECK(commit.receipt.logical_commit_applied);
  CHECK(commit.receipt.billing_eligible_for_new_cycle);
  CHECK(commit.receipt.new_node_count == 2);
  CHECK(commit.receipt.root_generation == 1);
  CHECK(fixture.machine->ValidateInvariantsForTest());
  fixture.Restart();
  REQUIRE(fixture.machine != nullptr);
  REQUIRE(fixture.machine->ValidateInvariantsForTest());
  bool found = false;
  const CommitReceiptRecord recovered = fixture.machine->ReceiptForTest(TestFamily(), "bootstrap", &found);
  REQUIRE(found);
  CHECK(recovered.receipt_digest == commit.receipt.receipt_digest);
  const CommitResult replay = fixture.Commit(lookup.token, path, 0, 500000);
  CHECK(replay.receipt_replayed);
  CHECK(replay.receipt.receipt_digest == commit.receipt.receipt_digest);
  CHECK(replay.receipt.accepted_at_ms == 0);
}

void TestBranchesLateRenewAndCreateRace() {
  Fixture fixture;
  const auto a = Path({"root", "a"});
  const auto b = Path({"root", "b"});
  const auto first = fixture.Lookup("bootstrap", a, 0);
  REQUIRE(first.result == FsmResult::kOk);
  REQUIRE(fixture.Commit(first.token, a, 0, 0).result == FsmResult::kRootCycleCreated);
  const auto branch = fixture.Lookup("branch", b, 10000);
  REQUIRE(fixture.Commit(branch.token, b, 10000, 10000).result == FsmResult::kPathCoverageCreated);
  const auto late_renew = fixture.Lookup("late-renew", a, 299000);
  const auto late_a = fixture.Lookup("late-a", a, 301000);
  CHECK(late_a.alive_depth == 0);
  const auto late_b = fixture.Lookup("late-b", b, 301000);
  CHECK(late_b.alive_depth == 1);
  const auto dead_create = fixture.Lookup("dead-create", b, 311000);
  CHECK(dead_create.token.intent == LookupIntent::kCreateNextRoot);
  REQUIRE(fixture.Commit(late_renew.token, a, 320000, 320000).result == FsmResult::kRenewed);
  const auto rejected = fixture.Commit(dead_create.token, b, 321000, 321000);
  CHECK(rejected.result == FsmResult::kConflict);
  CHECK(fixture.machine->ValidateInvariantsForTest());
}

void TestTwoCreatorsOneWinner() {
  Fixture fixture;
  const auto a = Path({"root", "a"});
  const auto b = Path({"root", "b"});
  const auto first = fixture.Lookup("bootstrap", a, 0);
  REQUIRE(fixture.Commit(first.token, a, 0, 0).result == FsmResult::kRootCycleCreated);
  const auto old = fixture.Lookup("old", a, 299000);
  const auto winner_token = fixture.Lookup("winner", b, 301000);
  const CommitResult winner = fixture.Commit(winner_token.token, b, 301000, 301000);
  CHECK(winner.result == FsmResult::kRootCycleCreated);
  const CommitResult loser = fixture.Commit(old.token, a, 320000, 320000);
  CHECK(loser.result == FsmResult::kConflict);
  const CommitResult replay = fixture.Commit(old.token, a, 320000, 320000);
  CHECK(replay.receipt_replayed);
  CHECK(replay.receipt.receipt_digest == loser.receipt.receipt_digest);
  CHECK(fixture.machine->ValidateInvariantsForTest());
}

void TestDeadlinesNegativeReceiptAndMutationFence() {
  Fixture fixture;
  const auto path = Path({"root", "a"});
  const auto source = fixture.Lookup("bootstrap", path, 0);
  REQUIRE(fixture.Commit(source.token, path, 0, 0).result == FsmResult::kRootCycleCreated);
  const auto late = fixture.Lookup("late", path, 250000);
  const CommitResult expired = fixture.Commit(late.token, path, 380000, 381000);
  CHECK(expired.result == FsmResult::kExpired);
  const CommitResult expired_replay = fixture.Commit(late.token, path, 380000, 381000);
  CHECK(expired_replay.receipt_replayed);
  CHECK(expired_replay.receipt.receipt_digest == expired.receipt.receipt_digest);
  const auto no_lease = fixture.machine->ValidateInvariantsForTest();
  CHECK(no_lease);

  LookupToken mutated = source.token;
  ++mutated.read_root_generation;
  const CommitResult mismatch = fixture.Commit(mutated, path, 0, 500000);
  CHECK(mismatch.result == FsmResult::kOperationIdConflict);
  const CommitResult original = fixture.Commit(source.token, path, 0, 500001);
  CHECK(original.receipt_replayed);
  CHECK(original.receipt.root_generation == 1);
  CHECK(original.receipt.apply_index == 2);
}

void TestMalformedFullReplayCannotReplaceFinalReceipt() {
  Fixture fixture;
  const auto path = Path({"root", "a"});
  const auto lookup = fixture.Lookup("full-final-conflict", path, 0);
  REQUIRE(lookup.result == FsmResult::kOk);
  const auto original = fixture.Commit(lookup.token, path, 0, 0);
  REQUIRE(original.result == FsmResult::kRootCycleCreated);

  PathEvidenceRecord wrong_root = path;
  wrong_root.pages.front().page_hash = Label("wrong-root");
  PathEvidenceRecord non_contiguous = path;
  non_contiguous.pages.back().depth = 7;
  const PathEvidenceRecord* malformed_inputs[] = {nullptr, &wrong_root, &non_contiguous};
  for (const PathEvidenceRecord* malformed : malformed_inputs) {
    const PathEvidenceRecord empty;
    const PathEvidenceRecord& input = malformed == nullptr ? empty : *malformed;
    const auto conflict = fixture.Commit(lookup.token, input, 0, 700000);
    CHECK(conflict.result == FsmResult::kOperationIdConflict);
    CHECK(!conflict.receipt_replayed);
    CHECK(!conflict.evidence_fallback_required);
    bool found = false;
    const auto durable = fixture.machine->ReceiptForTest(
        TestFamily(), "full-final-conflict", &found);
    REQUIRE(found);
    CHECK(durable.receipt_digest == original.receipt.receipt_digest);
    CHECK(durable.logical_commit_applied);
    const auto replay = fixture.Commit(lookup.token, path, 0, 700001);
    CHECK(replay.result == FsmResult::kRootCycleCreated);
    CHECK(replay.receipt_replayed);
    CHECK(replay.receipt.receipt_digest == original.receipt.receipt_digest);
  }
  CHECK(fixture.machine->ValidateInvariantsForTest());
}

void TestIllegalPrefillProducesStableFinal() {
  Fixture fixture;
  const auto path = Path({"root", "a"});
  const auto lookup = fixture.Lookup("invalid-prefill", path, 0);
  REQUIRE(lookup.result == FsmResult::kOk);
  const auto invalid = fixture.Commit(lookup.token, path, 1, 0);
  CHECK(invalid.result == FsmResult::kInvalidEvidence);
  CHECK(invalid.receipt.logical_commit_applied == false);
  CHECK(fixture.machine->MetaForTest().last_applied_index == 2);
  CHECK(fixture.machine->ProjectionForTest(TestFamily()).fence.receipt_barrier_highwater_ms == 300000);
  const auto corrected = fixture.Commit(lookup.token, path, 0, 0);
  CHECK(corrected.result == FsmResult::kOperationIdConflict);
  CHECK(corrected.receipt.logical_commit_applied == false);
  const auto checkpoint_path = fixture.temp.path / "invalid-prefill-checkpoint";
  CheckpointInfo checkpoint;
  REQUIRE(StoreOk(fixture.machine->CheckpointForTest(checkpoint_path.string(), &checkpoint)));
  fixture.Restart();
  const auto after_restart = fixture.Commit(lookup.token, path, 0, 0);
  CHECK(after_restart.result == FsmResult::kOperationIdConflict);
  bool found = false;
  const auto terminal = fixture.machine->ReceiptForTest(TestFamily(), "invalid-prefill", &found);
  REQUIRE(found);
  CHECK(terminal.logical_commit_applied == false);
  OpenStoreOptions options;
  options.path = checkpoint_path.string();
  std::unique_ptr<Store> store;
  REQUIRE(StoreOk(Store::Open(options, &store)));
  std::unique_ptr<CycleStateMachine> snapshot;
  REQUIRE(StoreOk(CycleStateMachine::Open(std::move(store), FsmConfig{}, &snapshot)));
  bool snapshot_found = false;
  const auto snapshot_terminal = snapshot->ReceiptForTest(TestFamily(), "invalid-prefill", &snapshot_found);
  REQUIRE(snapshot_found);
  CHECK(snapshot_terminal.receipt_digest == terminal.receipt_digest);
}

void TestSameHashDifferentParentNeverBorrowsCoverage() {
  Fixture fixture;
  const auto ax = Path({"root", "a", "x"});
  const auto b = Path({"root", "b"});
  const auto bx = Path({"root", "b", "x"});
  const auto initial = fixture.Lookup("ax", ax, 0);
  REQUIRE(fixture.Commit(initial.token, ax, 0, 0).result == FsmResult::kRootCycleCreated);
  const auto branch = fixture.Lookup("b", b, 1);
  REQUIRE(fixture.Commit(branch.token, b, 1, 1).result == FsmResult::kPathCoverageCreated);
  const auto expected_family_id = ComputeFamilyId(TestFamily());
  REQUIRE(expected_family_id && *expected_family_id != Digest{});
  std::vector<StoredRecord> records;
  REQUIRE(StoreOk(fixture.fault_store->ScanRecords(RecordKind::kNode, &records)));
  CHECK(records.size() == 4);
  for (const auto& stored : records) {
    NodeRecord record;
    NodeRecordKey key;
    std::string error;
    REQUIRE(DecodeNodeRecordKey(stored.key, &key, &error));
    REQUIRE(DecodeNodeRecord(stored.value, &record, &error));
    CHECK(EncodeFamilyKey(key.family) == EncodeFamilyKey(TestFamily()));
    CHECK(record.family_id == *expected_family_id);
  }
  REQUIRE(StoreOk(fixture.fault_store->ScanRecords(RecordKind::kNodeUniqueIndex, &records)));
  CHECK(records.size() == 4);
  for (const auto& stored : records) {
    NodeUniqueIndex record;
    std::string error;
    REQUIRE(DecodeNodeUniqueIndex(stored.value, &record, &error));
    CHECK(record.family_id == *expected_family_id);
  }
  const auto wrong_lineage = fixture.Lookup("bx", bx, 2);
  CHECK(wrong_lineage.result == FsmResult::kEvidenceConflict);
  CHECK(!wrong_lineage.has_token);
  CHECK(wrong_lineage.alive_depth == -1);
  const auto by = fixture.Lookup("by", Path({"root", "b", "y"}), 2);
  REQUIRE(by.result == FsmResult::kOk);
  CHECK(by.alive_depth == 1);
  fixture.Restart();
  const auto recovered_lineage = fixture.Lookup("bx-after-restart", bx, 3);
  CHECK(recovered_lineage.result == FsmResult::kEvidenceConflict);
  CHECK(!recovered_lineage.has_token);
  CHECK(fixture.machine->ValidateInvariantsForTest());
}

void TestUnknownFamilyFinalRestartAndTokenState() {
  Fixture fixture;
  const auto a = Path({"root", "a"});
  const auto lookup = fixture.Lookup("model", a, 0);
  LookupToken stale = lookup.token;
  stale.operation_id = "unknown-family";
  stale.family.scope_id = "different-scope";
  const auto negative = fixture.Commit(stale, a, 0, 0);
  CHECK(negative.result == FsmResult::kStaleLookupToken);
  const auto read = fixture.Lookup("unknown-family", a, 1, TtlClass::k5m, stale.family);
  CHECK(!read.has_token);
  CHECK(read.result != FsmResult::kOk);
  CHECK(fixture.machine->ProjectionForTest(stale.family).present);
  CHECK(fixture.machine->ProjectionForTest(stale.family).operations.size() == 1);
  CHECK(fixture.machine->ProjectionForTest(stale.family).leases.empty());
  CHECK(fixture.machine->ProjectionForTest(stale.family).fence.current_root_generation == 0);
  fixture.Restart();
  CHECK(fixture.machine->ValidateInvariantsForTest());
  CHECK(fixture.machine->ProjectionForTest(stale.family).operations.size() == 1);
  const auto replay = fixture.Lookup("unknown-family", a, 2, TtlClass::k5m, stale.family);
  CHECK(!replay.has_token);
  CHECK(fixture.machine->ProjectionForTest(stale.family).leases.empty());
  const auto checkpoint_path = fixture.temp.path / "unknown-family-checkpoint";
  CheckpointInfo checkpoint;
  REQUIRE(StoreOk(fixture.machine->CheckpointForTest(checkpoint_path.string(), &checkpoint)));
  OpenStoreOptions options;
  options.path = checkpoint_path.string();
  std::unique_ptr<Store> store;
  REQUIRE(StoreOk(Store::Open(options, &store)));
  std::unique_ptr<CycleStateMachine> snapshot;
  REQUIRE(StoreOk(CycleStateMachine::Open(std::move(store), FsmConfig{}, &snapshot)));
  CHECK(snapshot->ProjectionForTest(stale.family).fence.current_root_generation == 0);
  CommitCommand command;
  command.canonical_lookup_token = EncodeLookupToken(stale);
  command.path = a;
  command.prefill_completed_at_ms = 0;
  command.accepted_at_ms = 0;
  command.apply_index = snapshot->MetaForTest().last_applied_index + 1;
  command.term = 7;
  const CommitResult snapshot_replay = snapshot->ApplyCommit(command);
  CHECK(snapshot_replay.result == FsmResult::kStaleLookupToken);
  CHECK(snapshot_replay.receipt_replayed);
  CHECK(snapshot->ProjectionForTest(stale.family).leases.empty());
  CHECK(snapshot->ProjectionForTest(stale.family).nodes.size() == 1);  // conceptual root only
}

void TestReceiptBarrierExactProgressionAndRecovery() {
  constexpr std::int64_t t0 = 100000;
  Fixture fixture;
  const auto a = Path({"root", "a"});
  const auto initial = fixture.Lookup("barrier-positive", a, t0);
  REQUIRE(initial.result == FsmResult::kOk);
  REQUIRE(fixture.Commit(initial.token, a, t0, t0).result == FsmResult::kRootCycleCreated);
  CHECK(fixture.machine->ProjectionForTest(TestFamily()).fence.receipt_barrier_highwater_ms ==
        t0 + 300000);

  const auto negative = fixture.Lookup("barrier-negative", a, t0 + 250001);
  REQUIRE(negative.result == FsmResult::kOk);
  REQUIRE(fixture.Commit(negative.token, a, t0 + 320002, t0 + 320001).result ==
          FsmResult::kInvalidEvidence);
  CHECK(fixture.machine->ProjectionForTest(TestFamily()).fence.receipt_barrier_highwater_ms ==
        t0 + 620001);

  const auto next = fixture.Lookup("barrier-next-positive", a, t0 + 401000);
  REQUIRE(next.result == FsmResult::kOk);
  REQUIRE(fixture.Commit(next.token, a, t0 + 402000, t0 + 402000).result ==
          FsmResult::kRootCycleCreated);
  CHECK(fixture.machine->ProjectionForTest(TestFamily()).fence.receipt_barrier_highwater_ms ==
        t0 + 702000);
  fixture.Restart();
  CHECK(fixture.machine->ProjectionForTest(TestFamily()).fence.receipt_barrier_highwater_ms ==
        t0 + 702000);
  const auto checkpoint_path = fixture.temp.path / "receipt-barrier-checkpoint";
  CheckpointInfo checkpoint;
  REQUIRE(StoreOk(fixture.machine->CheckpointForTest(checkpoint_path.string(), &checkpoint)));
  OpenStoreOptions options;
  options.path = checkpoint_path.string();
  std::unique_ptr<Store> store;
  REQUIRE(StoreOk(Store::Open(options, &store)));
  std::unique_ptr<CycleStateMachine> snapshot;
  REQUIRE(StoreOk(CycleStateMachine::Open(std::move(store), FsmConfig{}, &snapshot)));
  CHECK(snapshot->ProjectionForTest(TestFamily()).fence.receipt_barrier_highwater_ms ==
        t0 + 702000);
}

void TestStoreAndDerivedFaultRecovery() {
  Fixture fixture;
  const auto a = Path({"root", "a"});
  const auto extended = Path({"root", "a", "a2"});
  const auto initial = fixture.Lookup("write-fault", a, 0);
  REQUIRE(initial.result == FsmResult::kOk);
  fixture.fault_store->InjectFailureForTest(StoreFault::kWrite);
  const CommitResult write_failed = fixture.Commit(initial.token, a, 0, 0);
  CHECK(write_failed.result == FsmResult::kUnavailable);
  CHECK(fixture.machine->MetaForTest().last_applied_index == 1);
  bool found = false;
  fixture.machine->ReceiptForTest(TestFamily(), "write-fault", &found);
  CHECK(!found);
  CHECK(fixture.machine->ProjectionForTest(TestFamily()).leases.empty());
  const CommitResult committed = fixture.Commit(initial.token, a, 0, 0);
  REQUIRE(committed.result == FsmResult::kRootCycleCreated);
  CHECK(committed.receipt.apply_index == 2);
  CHECK(fixture.machine->ProjectionForTest(TestFamily()).fence.receipt_barrier_highwater_ms == 300000);

  const auto extension = fixture.Lookup("derive-link", extended, 1);
  REQUIRE(extension.result == FsmResult::kOk);
  fixture.fault_store->InjectFailureForTest(StoreFault::kDeriveLink);
  const CommitResult link_failed = fixture.Commit(extension.token, extended, 1, 1);
  CHECK(link_failed.result == FsmResult::kUnavailable);
  CHECK(fixture.machine->MetaForTest().last_applied_index == 4);
  CHECK(fixture.machine->LastErrorForTest().find("derived Link") != std::string::npos);
  CHECK(fixture.Lookup("blocked-before-recovery", extended, 2).result == FsmResult::kUnavailable);
  CHECK(fixture.Commit(extension.token, extended, 1, 1).result == FsmResult::kUnavailable);
  CHECK(fixture.machine->MetaForTest().last_applied_index == 4);
  fixture.Restart();
  const CommitReceiptRecord durable_link = fixture.machine->ReceiptForTest(
      TestFamily(), "derive-link", &found);
  REQUIRE(found);
  CHECK(durable_link.logical_commit_applied);
  CHECK(durable_link.apply_index == 4);
  CHECK(fixture.machine->ProjectionForTest(TestFamily()).nodes.size() == 3);
  CHECK(fixture.machine->ValidateInvariantsForTest());
  const CommitResult link_replay = fixture.Commit(extension.token, extended, 1, 1);
  CHECK(link_replay.receipt_replayed);
  CHECK(link_replay.receipt.receipt_digest == durable_link.receipt_digest);

  fixture.fault_store->InjectFailureForTest(StoreFault::kDerivePrune);
  CHECK(fixture.Collect(1000000) == FsmResult::kUnavailable);
  CHECK(fixture.machine->MetaForTest().last_applied_index == 6);
  CHECK(fixture.machine->LastErrorForTest().find("derived PruneLeaf") != std::string::npos);
  fixture.Restart();
  CHECK(fixture.machine->ValidateInvariantsForTest());
  const auto fresh = fixture.Lookup("fresh-after-derived-fault", extended, 1000000);
  REQUIRE(fresh.result == FsmResult::kOk);
  const CommitResult fresh_commit = fixture.Commit(fresh.token, extended, 1000000, 1000000);
  REQUIRE(fresh_commit.result == FsmResult::kRootCycleCreated);
  CHECK(fresh_commit.receipt.root_generation == 2);
  CHECK(fixture.machine->ProjectionForTest(TestFamily()).fence.receipt_barrier_highwater_ms == 1300000);

  const auto read_fault = fixture.Lookup("read-meta-after-write", extended, 1000001);
  REQUIRE(read_fault.result == FsmResult::kOk);
  fixture.fault_store->InjectFailureForTest(StoreFault::kReadMetaAfterWrite);
  const CommitResult read_failed = fixture.Commit(read_fault.token, extended, 1000001, 1000001);
  CHECK(read_failed.result == FsmResult::kUnavailable);
  CHECK(fixture.machine->MetaForTest().last_applied_index == 9);
  fixture.Restart();
  CHECK(fixture.machine->MetaForTest().last_applied_index == 10);
  const CommitReceiptRecord durable_read = fixture.machine->ReceiptForTest(
      TestFamily(), "read-meta-after-write", &found);
  REQUIRE(found);
  CHECK(durable_read.apply_index == 10);
  const CommitResult read_replay = fixture.Commit(read_fault.token, extended, 1000001, 1000001);
  CHECK(read_replay.receipt_replayed);
  CHECK(read_replay.receipt.receipt_digest == durable_read.receipt_digest);
  CHECK(fixture.machine->ProjectionForTest(TestFamily()).fence.receipt_barrier_highwater_ms == 1300001);
}

FamilyKey SecondFamily() { return FamilyKey{"scope", "domain-b", {'r', 'o', 'o', 't'}}; }

LookupResult LookupForFamily(Fixture& fixture, const FamilyKey& family,
                             const std::string& operation, std::int64_t now) {
  LookupCommand command;
  command.family = family;
  command.operation_id = operation;
  command.path = Path({"root", "a"});
  command.requested_ttl = TtlClass::k5m;
  command.apply_index = fixture.next_index++;
  command.term = 7;
  command.issued_at_ms = now;
  LookupResult result = fixture.machine->IssueLookup(command);
  if (result.result == FsmResult::kOk)
    CHECK(fixture.machine->MetaForTest().last_applied_index == command.apply_index);
  return result;
}

CommitResult CommitForFamily(Fixture& fixture, const FamilyKey& family,
                             const LookupToken& token, std::int64_t accepted) {
  (void)family;
  CommitCommand command;
  command.canonical_lookup_token = EncodeLookupToken(token);
  command.path = Path({"root", "a"});
  command.prefill_completed_at_ms = accepted;
  command.accepted_at_ms = accepted;
  command.apply_index = fixture.next_index++;
  command.term = 7;
  CommitResult result = fixture.machine->ApplyCommit(command);
  CHECK(fixture.machine->MetaForTest().last_applied_index == command.apply_index);
  return result;
}

FsmResult CollectForFamily(Fixture& fixture, const FamilyKey& family,
                           std::int64_t now, bool drop, std::uint32_t limit) {
  GcCommand command;
  command.family = family;
  command.drop_fence = drop;
  command.batch_limit = limit;
  command.apply_index = fixture.next_index++;
  command.term = 7;
  command.now_ms = now;
  const FsmResult result = fixture.machine->Collect(command);
  CHECK(fixture.machine->MetaForTest().last_applied_index == command.apply_index);
  return result;
}

void TestBoundedExpiryQueueAndFamilyFenceLifecycle() {
  Fixture fixture;
  REQUIRE(LookupForFamily(fixture, TestFamily(), "a", 0).result == FsmResult::kOk);
  CHECK(CommitForFamily(fixture, TestFamily(),
                        fixture.machine->LookupForTest(TestFamily(), "a").token, 0).result ==
        FsmResult::kRootCycleCreated);
  REQUIRE(LookupForFamily(fixture, SecondFamily(), "b", 0).result == FsmResult::kOk);
  CHECK(CommitForFamily(fixture, SecondFamily(),
                        fixture.machine->LookupForTest(SecondFamily(), "b").token, 0).result ==
        FsmResult::kRootCycleCreated);

  std::vector<StoredRecord> initial_scan;
  REQUIRE(StoreOk(fixture.fault_store->ScanRecords(RecordKind::kExpiryIndex, &initial_scan)));
  std::size_t before_a = 0, before_b = 0;
  for (const auto& item : initial_scan) {
    ExpiryIndexKey key;
    std::string error;
    REQUIRE(DecodeExpiryIndexKey(item.key, &key, &error));
    if (EncodeFamilyKey(key.family) == EncodeFamilyKey(TestFamily())) ++before_a;
    if (EncodeFamilyKey(key.family) == EncodeFamilyKey(SecondFamily())) ++before_b;
  }
  CHECK(CollectForFamily(fixture, TestFamily(), 1000000, true, 1) == FsmResult::kCollected);
  std::vector<StoredRecord> limited_scan;
  REQUIRE(StoreOk(fixture.fault_store->ScanRecords(RecordKind::kExpiryIndex, &limited_scan)));
  std::size_t remaining_a = 0, remaining_b = 0;
  for (const auto& item : limited_scan) {
    ExpiryIndexKey key;
    std::string error;
    REQUIRE(DecodeExpiryIndexKey(item.key, &key, &error));
    if (EncodeFamilyKey(key.family) == EncodeFamilyKey(TestFamily())) ++remaining_a;
    if (EncodeFamilyKey(key.family) == EncodeFamilyKey(SecondFamily())) ++remaining_b;
  }
  CHECK(remaining_a > 0);
  CHECK(remaining_a + 1 == before_a);
  CHECK(remaining_b == before_b);
  fixture.Restart();  // Continue the same bounded queue from durable halfway state.
  CHECK(fixture.machine->ValidateInvariantsForTest());

  bool dropped = false;
  for (int batch = 0; batch < 12; ++batch) {
    const FsmResult result = CollectForFamily(fixture, TestFamily(), 1000000, true, 1);
    CHECK(result == FsmResult::kCollected || result == FsmResult::kFenceDropped);
    if (result == FsmResult::kFenceDropped) {
      dropped = true;
      break;
    }
  }
  REQUIRE(dropped);
  CHECK(fixture.machine->ProjectionForTest(TestFamily()).fence.family_incarnation == 2);
  CHECK(fixture.machine->ProjectionForTest(TestFamily()).operations.empty());
  CHECK(fixture.machine->ProjectionForTest(SecondFamily()).present);

  std::vector<StoredRecord> expiry;
  fixture.machine.reset();
  std::unique_ptr<Store> store;
  OpenStoreOptions options;
  options.path = (fixture.temp.path / "db").string();
  REQUIRE(StoreOk(Store::Open(options, &store)));
  REQUIRE(StoreOk(store->ScanRecords(RecordKind::kExpiryIndex, &expiry)));
  CHECK(!expiry.empty());
  for (const auto& item : expiry) {
    ExpiryIndexKey key;
    std::string error;
    REQUIRE(DecodeExpiryIndexKey(item.key, &key, &error));
    CHECK(EncodeFamilyKey(key.family) == EncodeFamilyKey(SecondFamily()));
    store->InjectFailureForTest(StoreFault::kNone);
  }
  store.reset();
  fixture.Restart();
  CHECK(fixture.machine->ValidateInvariantsForTest());
  bool dropped_b = false;
  for (int batch = 0; batch < 12; ++batch) {
    const FsmResult result = CollectForFamily(fixture, SecondFamily(), 1600001, true, 2);
    CHECK(result == FsmResult::kCollected || result == FsmResult::kFenceDropped);
    if (result == FsmResult::kFenceDropped) {
      dropped_b = true;
      break;
    }
  }
  REQUIRE(dropped_b);
  CHECK(fixture.machine->ProjectionForTest(SecondFamily()).fence.family_incarnation == 2);
}

void TestShardGcPreservesOtherFamilyBarrier() {
  Fixture fixture;
  const FamilyKey& target = SecondFamily();
  REQUIRE(LookupForFamily(fixture, TestFamily(), "held-commit", 0).result == FsmResult::kOk);
  CHECK(CommitForFamily(fixture, TestFamily(),
                        fixture.machine->LookupForTest(TestFamily(), "held-commit").token, 0).result ==
        FsmResult::kRootCycleCreated);
  REQUIRE(LookupForFamily(fixture, target, "target-commit", 0).result == FsmResult::kOk);
  CHECK(CommitForFamily(fixture, target,
                        fixture.machine->LookupForTest(target, "target-commit").token, 0).result ==
        FsmResult::kRootCycleCreated);
  REQUIRE(LookupForFamily(fixture, TestFamily(), "held-token", 650000).result == FsmResult::kOk);

  for (int batch = 0; batch < 20; ++batch) {
    CHECK(CollectForFamily(fixture, target, 700000, false, 1) == FsmResult::kCollected);
  }
  CHECK(fixture.machine->ProjectionForTest(target).leases.empty());
  const auto held = fixture.machine->ProjectionForTest(TestFamily());
  CHECK(held.leases.size() == 1);
  CHECK(held.operations.size() == 2);
  const auto held_token = fixture.machine->LookupForTest(TestFamily(), "held-token");
  CHECK(held_token.result == FsmResult::kOk);
  CHECK(held_token.has_token);
  CHECK(fixture.machine->ValidateInvariantsForTest());
}

void TestLockedTtl() {
  Fixture fixture;
  const auto a = Path({"root", "a"});
  const auto b = Path({"root", "b"});
  const auto initial = fixture.Lookup("bootstrap", a, 0);
  REQUIRE(fixture.Commit(initial.token, a, 0, 0).result == FsmResult::kRootCycleCreated);
  const auto ttl_switch = fixture.Lookup("switch-early", b, 100000, TtlClass::k1h);
  CHECK(ttl_switch.result == FsmResult::kTtlConflict);
  CHECK(fixture.machine->MetaForTest().last_applied_index == 2);
  CHECK(fixture.next_index == 3);
  const auto after_negative = fixture.Lookup("after-negative", b, 100000, TtlClass::k5m);
  REQUIRE(after_negative.result == FsmResult::kOk);
  CHECK(fixture.machine->MetaForTest().last_applied_index == 3);
  const auto ttl_after = fixture.Lookup("switch-after", b, 301000, TtlClass::k1h);
  REQUIRE(ttl_after.result == FsmResult::kOk);
  CHECK(fixture.Commit(ttl_after.token, b, 301000, 301000).receipt.locked_ttl == TtlClass::k1h);
}

void TestEpochAndReadBarriers() {
  Fixture fixture;
  const auto path = Path({"root", "a"});
  const auto initial = fixture.Lookup("initial", path, 0);
  REQUIRE(fixture.Commit(initial.token, path, 0, 0).result == FsmResult::kRootCycleCreated);
  const auto token = fixture.Lookup("epoch-old", path, 1);
  EpochCommand epoch;
  epoch.expected_epoch = 1;
  epoch.apply_index = fixture.next_index++;
  epoch.term = 7;
  epoch.now_ms = 2;
  CHECK(fixture.machine->AdvanceDataEpoch(epoch) == FsmResult::kEpochAdvanced);
  CHECK(fixture.Commit(token.token, path, 2, 2).result == FsmResult::kStaleLookupToken);
  LookupCommand stale;
  stale.family = TestFamily();
  stale.operation_id = "stale-follower";
  stale.path = path;
  stale.requested_ttl = TtlClass::k5m;
  stale.issued_at_ms = 2;
  stale.apply_index = fixture.next_index;
  stale.linearizable = false;
  CHECK(fixture.machine->IssueLookup(stale).result == FsmResult::kUnavailable);
  stale.linearizable = true;
  stale.leader_known = false;
  CHECK(fixture.machine->ReadLookup(stale).result == FsmResult::kUnavailable);
}

void TestTokenExpirySurvivesDataEpochWithoutRestart() {
  Fixture fixture;
  const auto path = Path({"root", "a"});
  REQUIRE(fixture.Lookup("never-committed", path, 0).result == FsmResult::kOk);
  EpochCommand epoch;
  epoch.expected_epoch = 1;
  epoch.apply_index = fixture.next_index++;
  epoch.term = 7;
  epoch.now_ms = 1;
  CHECK(fixture.machine->AdvanceDataEpoch(epoch) == FsmResult::kEpochAdvanced);
  REQUIRE(fixture.Lookup("second-never-committed", path, 2).result == FsmResult::kOk);
  epoch.expected_epoch = 2;
  epoch.apply_index = fixture.next_index++;
  epoch.now_ms = 3;
  CHECK(fixture.machine->AdvanceDataEpoch(epoch) == FsmResult::kEpochAdvanced);
  epoch.expected_epoch = 3;
  epoch.apply_index = fixture.next_index++;
  epoch.now_ms = 4;
  CHECK(fixture.machine->AdvanceDataEpoch(epoch) == FsmResult::kEpochAdvanced);
  CHECK(fixture.Collect(500000) == FsmResult::kCollected);
  CHECK(fixture.machine->ProjectionForTest(TestFamily()).operations.empty());
  fixture.Restart();
  CHECK(fixture.machine->ProjectionForTest(TestFamily()).operations.empty());
}

void TestWrongPathRequiresNewOperation() {
  Fixture fixture;
  const auto a = Path({"root", "a"});
  const auto b = Path({"root", "b"});
  const auto wrong = fixture.Lookup("wrong-path", a, 0);
  CHECK(fixture.Commit(wrong.token, b, 0, 0).result == FsmResult::kEvidenceConflict);
  CHECK(fixture.Commit(wrong.token, a, 0, 0).result == FsmResult::kOperationIdConflict);
  CHECK(fixture.Commit(wrong.token, b, 0, 0).result == FsmResult::kOperationIdConflict);
  const auto fresh = fixture.Lookup("fresh-path", a, 1);
  REQUIRE(fresh.result == FsmResult::kOk);
  CHECK(fixture.Commit(fresh.token, a, 1, 1).result == FsmResult::kRootCycleCreated);
}

void TestPruneBarrierAndFenceIncarnationReset() {
  Fixture fixture;
  const auto a = Path({"root", "a"});
  const auto initial = fixture.Lookup("bootstrap", a, 0);
  REQUIRE(fixture.Commit(initial.token, a, 0, 0).result == FsmResult::kRootCycleCreated);
  const auto renewal = fixture.Lookup("renewal", a, 299000);
  CHECK(fixture.Collect(301000) == FsmResult::kBarrierHeld);
  REQUIRE(fixture.Commit(renewal.token, a, 301000, 301000).result == FsmResult::kRenewed);
  CHECK(fixture.Collect(902000) == FsmResult::kCollected);
  CHECK(fixture.machine->ValidateInvariantsForTest());
  const auto post_prune = fixture.Lookup("post-prune", a, 903000);
  REQUIRE(post_prune.result == FsmResult::kOk);
  CHECK(fixture.Commit(post_prune.token, a, 903000, 903000).result == FsmResult::kRootCycleCreated);
}

void TestFamilyDropRejectsOldIncarnation() {
  Fixture fixture;
  const auto a = Path({"root", "a"});
  const auto initial = fixture.Lookup("bootstrap", a, 0);
  REQUIRE(fixture.Commit(initial.token, a, 0, 0).result == FsmResult::kRootCycleCreated);
  const auto historical = fixture.Lookup("historical", a, 0);
  CHECK(fixture.Collect(1000000, true) == FsmResult::kFenceDropped);
  CHECK(fixture.Commit(historical.token, a, 1000000, 1000000).result == FsmResult::kStaleLookupToken);
  const auto fresh = fixture.Lookup("fresh", a, 1000000);
  REQUIRE(fresh.result == FsmResult::kOk);
  CHECK(fresh.token.family_incarnation == 2);
  CHECK(fixture.Commit(fresh.token, a, 1000000, 1000000).result == FsmResult::kRootCycleCreated);
  CHECK(fixture.machine->MetaForTest().data_epoch == 1);
  fixture.Restart();
  CHECK(fixture.machine->ValidateInvariantsForTest());
}

void TestCapabilityHotReuseReplayAndRecovery() {
  Fixture fixture;
  const auto path = Path({"root", "a"});
  const auto cold = fixture.Lookup("cap-cold", path, 0);
  REQUIRE(cold.result == FsmResult::kOk);
  const auto cold_commit = fixture.Commit(cold.token, path, 0, 0);
  REQUIRE(cold_commit.result == FsmResult::kRootCycleCreated);
  REQUIRE(cold_commit.evidence_capability.has_value());
  const auto capability = *cold_commit.evidence_capability;

  const auto hot = fixture.LookupCapability("cap-hot", capability, 1000);
  REQUIRE(hot.result == FsmResult::kOk);
  CHECK(hot.token.canonical_path_digest == cold.token.canonical_path_digest);
  CHECK(hot.token.complete_page_evidence_digest ==
        cold.token.complete_page_evidence_digest);
  const auto renewed = fixture.CommitCapability(hot.token, capability, 1000, 1000);
  REQUIRE(renewed.result == FsmResult::kRenewed);
  CHECK(renewed.receipt.new_node_count == 0);
  REQUIRE(renewed.evidence_capability.has_value());
  const auto duplicate = fixture.LookupCapability("cap-hot", capability, 1001);
  REQUIRE(duplicate.result == FsmResult::kOk);
  CHECK(EncodeLookupToken(duplicate.token) == EncodeLookupToken(hot.token));
  const auto replay = fixture.CommitCapability(hot.token, capability, 1000, 2000);
  CHECK(replay.receipt_replayed);
  CHECK(replay.receipt.receipt_digest == renewed.receipt.receipt_digest);
  const auto repeated_replay = fixture.CommitCapability(hot.token, capability, 1000, 2001);
  CHECK(repeated_replay.receipt_replayed);
  CHECK(repeated_replay.receipt.receipt_digest == renewed.receipt.receipt_digest);

  fixture.Restart();
  const auto recovered_replay = fixture.CommitCapability(hot.token, capability, 1000, 2001);
  REQUIRE(recovered_replay.receipt_replayed);
  CHECK(recovered_replay.receipt.receipt_digest == renewed.receipt.receipt_digest);
  const auto recovered = fixture.LookupCapability("cap-recovered",
                                                   *renewed.evidence_capability, 2000);
  REQUIRE(recovered.result == FsmResult::kOk);
  const auto recovered_commit = fixture.CommitCapability(
      recovered.token, *renewed.evidence_capability, 2000, 2000);
  CHECK(recovered_commit.result == FsmResult::kRenewed);
  CheckpointInfo checkpoint;
  REQUIRE(StoreOk(fixture.machine->CheckpointForTest(
      (fixture.temp.path / "capability-checkpoint").string(), &checkpoint)));
  REQUIRE(StoreOk(Store::VerifyCheckpoint(
      (fixture.temp.path / "capability-checkpoint").string(), checkpoint)));
  const auto refreshed_full = fixture.Lookup("cap-hot-later-full", path, 3000);
  REQUIRE(refreshed_full.result == FsmResult::kOk);
  const auto replay_after_refresh = fixture.CommitCapability(
      hot.token, capability, 1000, 3000);
  CHECK(replay_after_refresh.receipt_replayed);
  CHECK(replay_after_refresh.receipt.receipt_digest == renewed.receipt.receipt_digest);
  const auto changed_replay = fixture.CommitCapability(
      hot.token, capability, 1001, 3001);
  CHECK(changed_replay.result == FsmResult::kOperationIdConflict);
  CHECK(fixture.machine->ValidateInvariantsForTest());

}

void TestCapabilityLateFinalWatermarkOrigin() {
  Fixture fixture;
  const auto path = Path({"root", "a"});
  const auto late_cold = fixture.Lookup("late-cap-cold", path, 0);
  REQUIRE(late_cold.result == FsmResult::kOk);
  REQUIRE(fixture.Commit(late_cold.token, path, 0, 0).result ==
          FsmResult::kRootCycleCreated);
  const auto late_hot = fixture.Lookup("late-cap-hot", path, 1000);
  REQUIRE(late_hot.result == FsmResult::kOk);
  REQUIRE(late_hot.evidence_capability.has_value());
  const auto original_hot_capability = *late_hot.evidence_capability;
  const auto late_commit = fixture.Commit(late_hot.token, path, 1000, 1000);
  REQUIRE(late_commit.result == FsmResult::kRenewed);
  REQUIRE(late_commit.evidence_capability.has_value());
  REQUIRE(late_commit.evidence_capability->validated_apply_index >
          late_hot.token.read_apply_index);
  const auto late_replay = fixture.CommitCapability(
      late_hot.token, *late_commit.evidence_capability, 1000, 2000);
  CHECK(late_replay.result == FsmResult::kInvalidEvidence);
  CHECK(late_replay.evidence_fallback_required);
  CHECK(!late_replay.receipt_replayed);
  CHECK(!late_replay.evidence_capability.has_value());
  CHECK(late_replay.receipt.receipt_digest != late_commit.receipt.receipt_digest);
  const auto original_replay = fixture.CommitCapability(
      late_hot.token, original_hot_capability, 1000, 2000);
  REQUIRE(original_replay.receipt_replayed);
  CHECK(original_replay.receipt.receipt_digest == late_commit.receipt.receipt_digest);
  const auto repeated_original_replay = fixture.CommitCapability(
      late_hot.token, original_hot_capability, 1000, 2001);
  REQUIRE(repeated_original_replay.receipt_replayed);
  CHECK(repeated_original_replay.receipt.receipt_digest == late_commit.receipt.receipt_digest);
  CHECK(fixture.machine->ValidateInvariantsForTest());
}

void TestCapabilityRejectsForgeryAndStaleGeneration() {
  Fixture fixture;
  const auto path = Path({"root", "a"});
  const auto initial = fixture.Lookup("cap-forgery-cold", path, 0);
  const auto initial_commit = fixture.Commit(initial.token, path, 0, 0);
  REQUIRE(initial_commit.evidence_capability.has_value());
  const auto original = *initial_commit.evidence_capability;

  auto forged = original;
  forged.validated_apply_index -= 1;
  CHECK(fixture.LookupCapability("old-validation-point", forged, 1000)
            .evidence_fallback_required);
  forged = original;
  forged.expected_tip.node_incarnation[0] ^= 1;
  CHECK(fixture.LookupCapability("old-incarnation", forged, 1000)
            .evidence_fallback_required);
  forged = original;
  forged.canonical_path_digest[0] ^= 1;
  CHECK(fixture.LookupCapability("unknown-digest", forged, 1000)
            .evidence_fallback_required);
  forged = original;
  forged.family.cache_domain_id = "other-domain";
  CHECK(fixture.LookupCapability("other-family", forged, 1000)
            .evidence_fallback_required);
  forged = original;
  forged.root_locked_ttl = TtlClass::k1h;
  CHECK(fixture.LookupCapability("wrong-ttl", forged, 1000)
            .evidence_fallback_required);

  CHECK(fixture.LookupCapability("expired-capability", original, 301000)
            .evidence_fallback_required);
  const auto next = fixture.Lookup("cap-next-root", path, 301000);
  REQUIRE(next.result == FsmResult::kOk);
  REQUIRE(next.evidence_capability.has_value());
  const auto replay_capability = *next.evidence_capability;
  const auto next_commit = fixture.Commit(next.token, path, 301000, 301000);
  REQUIRE(next_commit.result == FsmResult::kRootCycleCreated);
  CHECK(next_commit.receipt.new_node_count == 0);
  REQUIRE(next_commit.evidence_capability.has_value());
  CHECK(next_commit.evidence_capability->root_generation == 2);
  CHECK(fixture.LookupCapability("old-root-generation", original, 302000)
            .evidence_fallback_required);
  const auto old_commit = fixture.CommitCapability(next.token, replay_capability, 301000, 302000);
  REQUIRE(old_commit.receipt_replayed);
  CHECK(old_commit.result == next_commit.result);
  CHECK(old_commit.receipt.receipt_digest == next_commit.receipt.receipt_digest);
  CHECK(old_commit.receipt.accepted_at_ms == next_commit.receipt.accepted_at_ms);
  CHECK(old_commit.receipt.apply_index == next_commit.receipt.apply_index);
  CHECK(!old_commit.evidence_fallback_required);
  const auto old_lookup = fixture.ReadCapability("cap-next-root", replay_capability, 302000);
  REQUIRE(old_lookup.result == FsmResult::kOk);
  CHECK(EncodeLookupToken(old_lookup.token) == EncodeLookupToken(next.token));
  REQUIRE(old_lookup.evidence_capability.has_value());
  CHECK(SameEvidenceCapability(*old_lookup.evidence_capability, replay_capability));
  CHECK(!old_lookup.evidence_fallback_required);

  auto changed_read = replay_capability;
  --changed_read.validated_apply_index;
  const auto forged_cached_lookup = fixture.ReadCapability(
      "cap-next-root", changed_read, 302000);
  CHECK(forged_cached_lookup.result == FsmResult::kInvalidEvidence);
  CHECK(forged_cached_lookup.evidence_fallback_required);
  CHECK(!forged_cached_lookup.has_token);
  CHECK(!forged_cached_lookup.evidence_capability.has_value());

  fixture.Restart();
  const auto recovered_old_lookup = fixture.ReadCapability(
      "cap-next-root", replay_capability, 302000);
  REQUIRE(recovered_old_lookup.result == FsmResult::kOk);
  CHECK(EncodeLookupToken(recovered_old_lookup.token) == EncodeLookupToken(next.token));
  REQUIRE(recovered_old_lookup.evidence_capability.has_value());
  CHECK(SameEvidenceCapability(*recovered_old_lookup.evidence_capability, replay_capability));
  const auto forged_recovered_lookup = fixture.ReadCapability(
      "cap-next-root", changed_read, 302000);
  CHECK(forged_recovered_lookup.result == FsmResult::kInvalidEvidence);
  CHECK(forged_recovered_lookup.evidence_fallback_required);
  CHECK(!forged_recovered_lookup.has_token);

  auto changed_validation = original;
  --changed_validation.validated_apply_index;
  const auto bad_validation_replay = fixture.CommitCapability(
      next.token, changed_validation, 301000, 302000);
  CHECK(bad_validation_replay.result == FsmResult::kInvalidEvidence);
  CHECK(bad_validation_replay.evidence_fallback_required);
  CHECK(!bad_validation_replay.receipt_replayed);
  const auto unchanged_validation_replay = fixture.CommitCapability(
      next.token, replay_capability, 301000, 302001);
  CHECK(unchanged_validation_replay.receipt_replayed);
  CHECK(unchanged_validation_replay.receipt.receipt_digest ==
        next_commit.receipt.receipt_digest);

  auto wrong_digest = original;
  wrong_digest.complete_page_evidence_digest[0] ^= 1;
  const auto bad_replay = fixture.CommitCapability(next.token, wrong_digest, 301000, 302000);
  CHECK(bad_replay.result == FsmResult::kInvalidEvidence);
  CHECK(bad_replay.evidence_fallback_required);
  CHECK(!bad_replay.receipt_replayed);
  const auto bad_lookup = fixture.ReadCapability("cap-next-root", wrong_digest, 302000);
  CHECK(bad_lookup.result == FsmResult::kInvalidEvidence);
  CHECK(bad_lookup.evidence_fallback_required);
  CHECK(!bad_lookup.has_token);

  const auto other_evidence = Path({"root", "b"});
  const auto other_path = fixture.Lookup("capability-other-path", other_evidence, 302000);
  REQUIRE(other_path.result == FsmResult::kOk);
  const auto other_commit = fixture.Commit(other_path.token, other_evidence, 302000, 302000);
  REQUIRE(other_commit.evidence_capability.has_value());
  const auto crossed_replay = fixture.CommitCapability(
      next.token, *other_commit.evidence_capability, 301000, 302000);
  CHECK(crossed_replay.result == FsmResult::kOperationIdConflict);
  CHECK(!crossed_replay.receipt_replayed);
  const auto crossed_lookup = fixture.ReadCapability(
      "cap-next-root", *other_commit.evidence_capability, 302000);
  CHECK(crossed_lookup.result == FsmResult::kOperationIdConflict);
  CHECK(!crossed_lookup.has_token);

  EpochCommand epoch;
  epoch.expected_epoch = 1;
  epoch.apply_index = fixture.next_index;
  epoch.term = 7;
  epoch.now_ms = 303000;
  REQUIRE(fixture.machine->AdvanceDataEpoch(epoch) == FsmResult::kEpochAdvanced);
  fixture.next_index = fixture.machine->MetaForTest().last_applied_index + 1;
  CHECK(fixture.LookupCapability("old-data-epoch", *next_commit.evidence_capability,
                                 304000).evidence_fallback_required);
}

void TestCapabilitySamePathCrossOperationOriginAfterRecovery() {
  Fixture fixture;
  const auto path = Path({"root", "a"});
  const auto bootstrap = fixture.Lookup("cap-origin-bootstrap", path, 0);
  REQUIRE(bootstrap.result == FsmResult::kOk);
  REQUIRE(fixture.Commit(bootstrap.token, path, 0, 0).result == FsmResult::kRootCycleCreated);
  const auto victim = fixture.Lookup("cap-origin-victim", path, 1000);
  REQUIRE(victim.result == FsmResult::kOk);
  REQUIRE(victim.evidence_capability.has_value());
  const auto victim_capability = *victim.evidence_capability;
  const auto victim_commit = fixture.Commit(victim.token, path, 1000, 1000);
  REQUIRE(victim_commit.result == FsmResult::kRenewed);
  REQUIRE(victim_commit.evidence_capability.has_value());

  // Commit the donor last so its capability is the live persisted value;
  // there is no replacement or stale-value rejection to mask FINAL origin.
  const auto donor = fixture.Lookup("cap-origin-donor", path, 1000);
  REQUIRE(donor.result == FsmResult::kOk);
  const auto donor_commit = fixture.Commit(donor.token, path, 1000, 1000);
  REQUIRE(donor_commit.result == FsmResult::kRenewed);
  REQUIRE(donor_commit.evidence_capability.has_value());
  const auto donor_capability = *donor_commit.evidence_capability;

  const auto projection = fixture.machine->ProjectionForTest(TestFamily());
  const OperationRecord* donor_record = nullptr;
  const OperationRecord* victim_record = nullptr;
  for (const auto& candidate : projection.operations) {
    if (!candidate.has_issued_token) continue;
    if (candidate.token.operation_id == donor.token.operation_id)
      donor_record = &candidate.record;
    if (candidate.token.operation_id == victim.token.operation_id)
      victim_record = &candidate.record;
  }
  REQUIRE(donor_record != nullptr);
  REQUIRE(victim_record != nullptr);
  REQUIRE(!donor_record->issued_capability_encoding.empty());
  REQUIRE(!donor_record->final_capability_encoding.empty());
  REQUIRE(!victim_record->issued_capability_encoding.empty());
  REQUIRE(!victim_record->final_capability_encoding.empty());
  const Bytes donor_encoding = EncodeEvidenceCapability(donor_capability);
  const Bytes victim_encoding = EncodeEvidenceCapability(victim_capability);
  REQUIRE(donor_encoding != victim_encoding);
  REQUIRE(donor_record->issued_capability_encoding == donor_encoding ||
          donor_record->final_capability_encoding == donor_encoding);
  REQUIRE(victim_record->issued_capability_encoding == victim_encoding ||
          victim_record->final_capability_encoding == victim_encoding);
  REQUIRE(victim_record->issued_capability_encoding != donor_encoding &&
          victim_record->final_capability_encoding != donor_encoding);
  REQUIRE(donor_record->issued_capability_encoding != victim_encoding &&
          donor_record->final_capability_encoding != victim_encoding);

  const auto live_borrowed = fixture.CommitCapability(
      victim.token, donor_capability, 1000, 3000);
  CHECK(live_borrowed.result == FsmResult::kInvalidEvidence);
  CHECK(live_borrowed.evidence_fallback_required);
  CHECK(!live_borrowed.receipt_replayed);
  CHECK(!live_borrowed.evidence_capability.has_value());
  CHECK(live_borrowed.receipt.receipt_digest != victim_commit.receipt.receipt_digest);
  const auto live_authentic = fixture.CommitCapability(
      victim.token, victim_capability, 1000, 3001);
  REQUIRE(live_authentic.receipt_replayed);
  CHECK(live_authentic.receipt.receipt_digest == victim_commit.receipt.receipt_digest);
  REQUIRE(live_authentic.evidence_capability.has_value());
  CHECK(SameEvidenceCapability(*live_authentic.evidence_capability, victim_capability));

  const auto replacement = fixture.Lookup("cap-origin-replacement", path, 301000);
  REQUIRE(replacement.result == FsmResult::kOk);
  const auto replacement_commit = fixture.Commit(replacement.token, path, 301000, 301000);
  REQUIRE(replacement_commit.result == FsmResult::kRootCycleCreated);
  REQUIRE(replacement_commit.receipt.root_generation == 2);
  fixture.Restart();

  const auto borrowed = fixture.CommitCapability(
      victim.token, donor_capability, 1000, 302000);
  CHECK(borrowed.result == FsmResult::kInvalidEvidence);
  CHECK(borrowed.evidence_fallback_required);
  CHECK(!borrowed.receipt_replayed);
  CHECK(!borrowed.evidence_capability.has_value());
  CHECK(borrowed.receipt.receipt_digest != victim_commit.receipt.receipt_digest);

  const auto authentic = fixture.CommitCapability(
      victim.token, victim_capability, 1000, 302001);
  REQUIRE(authentic.result == victim_commit.result);
  CHECK(authentic.receipt_replayed);
  CHECK(!authentic.evidence_fallback_required);
  CHECK(authentic.receipt.receipt_digest == victim_commit.receipt.receipt_digest);
  CHECK(authentic.receipt.accepted_at_ms == victim_commit.receipt.accepted_at_ms);
  CHECK(authentic.receipt.apply_index == victim_commit.receipt.apply_index);
  REQUIRE(authentic.evidence_capability.has_value());
  CHECK(SameEvidenceCapability(*authentic.evidence_capability, victim_capability));

  const auto reversed = fixture.CommitCapability(
      donor.token, victim_capability, 1000, 302002);
  CHECK(reversed.result == FsmResult::kInvalidEvidence);
  CHECK(reversed.evidence_fallback_required);
  CHECK(!reversed.receipt_replayed);
  CHECK(!reversed.evidence_capability.has_value());
  CHECK(reversed.receipt.receipt_digest != donor_commit.receipt.receipt_digest);
  CHECK(fixture.machine->ValidateInvariantsForTest());
}

void TestCapabilityLegacyFinalRequiresFullReplay() {
  Fixture fixture;
  const auto path = Path({"root", "a"});
  const auto initial = fixture.Lookup("legacy-final", path, 0);
  const auto initial_commit = fixture.Commit(initial.token, path, 0, 0);
  REQUIRE(initial_commit.result == FsmResult::kRootCycleCreated);
  REQUIRE(initial_commit.evidence_capability.has_value());
  const auto capability = *initial_commit.evidence_capability;
  const auto legacy_digest = ComputeCommitInputDigest(
      EncodeLookupToken(initial.token), path, 0);
  REQUIRE(legacy_digest.has_value());
  auto projection = fixture.machine->ProjectionForTest(TestFamily());
  OperationRecord* operation = nullptr;
  for (auto& candidate : projection.operations) {
    if (candidate.has_issued_token && candidate.token.operation_id == "legacy-final")
      operation = &candidate.record;
  }
  REQUIRE(operation != nullptr);
  operation->commit_input_digest = *legacy_digest;
  operation->commit_input_semantic_v2 = false;
  operation->issued_capability_encoding.clear();
  operation->final_capability_encoding.clear();
  JournalEntry rewrite;
  rewrite.apply_index = fixture.next_index;
  rewrite.term = 7;
  rewrite.command_ordinal = 1;
  rewrite.mutations.push_back({RecordKind::kOperation,
      EncodeOperationRecordKey(OperationRecordKey{TestFamily(), "legacy-final"}),
      false, EncodeOperationRecord(*operation)});
  REQUIRE(StoreOk(fixture.fault_store->ApplyLocalBatch(rewrite)));
  fixture.Restart();
  const auto legacy_short_read = fixture.ReadCapability("legacy-final", capability, 1000);
  CHECK(legacy_short_read.result == FsmResult::kInvalidEvidence);
  CHECK(legacy_short_read.evidence_fallback_required);
  CHECK(!legacy_short_read.has_token);
  const auto legacy_full_read = fixture.Read("legacy-final", path, 1000);
  REQUIRE(legacy_full_read.result == FsmResult::kOk);
  CHECK(EncodeLookupToken(legacy_full_read.token) == EncodeLookupToken(initial.token));
  const auto short_replay = fixture.CommitCapability(initial.token, capability, 0, 1000);
  CHECK(short_replay.result == FsmResult::kInvalidEvidence);
  CHECK(short_replay.evidence_fallback_required);
  CHECK(!short_replay.receipt_replayed);
  const auto full_replay = fixture.Commit(initial.token, path, 0, 1000);
  REQUIRE(full_replay.receipt_replayed);
  CHECK(full_replay.receipt.receipt_digest == initial_commit.receipt.receipt_digest);
}

void TestCapabilityLineagePruneAndSideIsolation() {
  Fixture fixture;
  const auto ax = Path({"root", "a", "x"});
  const auto bx = Path({"root", "b", "x"});
  const auto by = Path({"root", "b", "y"});
  const auto first = fixture.Lookup("lineage-a", ax, 0);
  REQUIRE(fixture.Commit(first.token, ax, 0, 0).result == FsmResult::kRootCycleCreated);
  const auto a_cap_lookup = fixture.Lookup("lineage-a-known", ax, 1000);
  const auto a_cap_commit = fixture.Commit(a_cap_lookup.token, ax, 1000, 1000);
  REQUIRE(a_cap_commit.evidence_capability.has_value());
  const auto a_capability = *a_cap_commit.evidence_capability;

  const auto wrong_lineage = fixture.Lookup("lineage-b-same-x", bx, 1000);
  CHECK(wrong_lineage.result == FsmResult::kEvidenceConflict);
  CHECK(!wrong_lineage.evidence_capability.has_value());
  const auto side = fixture.Lookup("lineage-b-y", by, 1000);
  const auto side_commit = fixture.Commit(side.token, by, 1000, 1000);
  REQUIRE(side_commit.evidence_capability.has_value());
  auto confused = a_capability;
  confused.expected_tip = side_commit.evidence_capability->expected_tip;
  CHECK(fixture.LookupCapability("cross-side-tip", confused, 2000)
            .evidence_fallback_required);

  REQUIRE(fixture.Collect(1000000) == FsmResult::kCollected);
  std::vector<StoredRecord> stored_capabilities;
  REQUIRE(StoreOk(fixture.fault_store->ScanRecords(
      RecordKind::kEvidenceCapability, &stored_capabilities)));
  CHECK(stored_capabilities.empty());
  CHECK(fixture.LookupCapability("pruned-a", a_capability, 1000001)
            .evidence_fallback_required);

  // Restart before any same-hash rebuild: durable revocation, not merely the
  // live map, must reject the old short path and prevent FINAL substitution.
  fixture.Restart();
  stored_capabilities.clear();
  REQUIRE(StoreOk(fixture.fault_store->ScanRecords(
      RecordKind::kEvidenceCapability, &stored_capabilities)));
  CHECK(stored_capabilities.empty());
  CHECK(fixture.LookupCapability("pruned-a-after-restart", a_capability, 1000001)
            .evidence_fallback_required);
  CHECK(fixture.CommitCapability(a_cap_lookup.token, a_capability, 1000, 1000001)
            .evidence_fallback_required);
  bool old_final_found = true;
  (void)fixture.machine->ReceiptForTest(TestFamily(), "lineage-a-known", &old_final_found);
  CHECK(!old_final_found);

  CheckpointInfo pruned_checkpoint;
  const fs::path checkpoint_path = fixture.temp.path / "pruned-capability-checkpoint";
  REQUIRE(StoreOk(fixture.machine->CheckpointForTest(checkpoint_path.string(),
                                                      &pruned_checkpoint)));
  const fs::path loaded_path = fixture.temp.path / "pruned-capability-loaded";
  fs::copy(checkpoint_path, loaded_path,
           fs::copy_options::recursive | fs::copy_options::overwrite_existing);
  OpenStoreOptions loaded_options;
  loaded_options.path = loaded_path.string();
  std::unique_ptr<Store> loaded_store;
  REQUIRE(StoreOk(Store::Open(loaded_options, &loaded_store)));
  std::unique_ptr<CycleStateMachine> loaded_machine;
  REQUIRE(StoreOk(CycleStateMachine::Open(std::move(loaded_store), FsmConfig{},
                                           &loaded_machine)));
  LookupCommand loaded_short;
  loaded_short.family = TestFamily();
  loaded_short.operation_id = "pruned-a-after-snapshot-load";
  loaded_short.evidence_capability = a_capability;
  loaded_short.requested_ttl = TtlClass::k5m;
  loaded_short.issued_at_ms = 1000001;
  loaded_short.apply_index = loaded_machine->MetaForTest().last_applied_index + 1;
  loaded_short.term = 7;
  CHECK(loaded_machine->IssueLookup(loaded_short).evidence_fallback_required);
  old_final_found = true;
  (void)loaded_machine->ReceiptForTest(TestFamily(), "lineage-a-known", &old_final_found);
  CHECK(!old_final_found);

  const auto old_full_replay = fixture.Commit(a_cap_lookup.token, ax, 1000, 1000001);
  CHECK(old_full_replay.result == FsmResult::kStaleLookupToken);
  CHECK(!old_full_replay.receipt_replayed);
  CHECK(old_full_replay.receipt.new_node_count == 0);
  CHECK(!old_full_replay.receipt.logical_commit_applied);
  const auto rebuilt = fixture.Lookup("rebuilt-a", ax, 1000001);
  const auto rebuilt_commit = fixture.Commit(rebuilt.token, ax, 1000001, 1000001);
  REQUIRE(rebuilt_commit.result == FsmResult::kRootCycleCreated);
  CHECK(fixture.LookupCapability("late-old-capability", a_capability, 1000002)
            .evidence_fallback_required);
  CHECK(fixture.machine->ValidateInvariantsForTest());
}

}  // namespace
}  // namespace dfkv::cyclestore

int main() {
  using namespace dfkv::cyclestore;
  test::suite.Case("MissingTtlIsBusinessInvalid", TestMissingTtlIsBusinessInvalid);
  test::suite.Case("DuplicatePersistentUniqueKeyIsInvalidBeforeProduce", TestDuplicatePersistentUniqueKeyIsInvalidBeforeProduce);
  test::suite.Case("BootstrapDuplicateReadAndRecovery", TestBootstrapDuplicateReadAndRecovery);
  test::suite.Case("BranchesLateRenewAndCreateRace", TestBranchesLateRenewAndCreateRace);
  test::suite.Case("TwoCreatorsOneWinner", TestTwoCreatorsOneWinner);
  test::suite.Case("DeadlinesNegativeReceiptAndMutationFence", TestDeadlinesNegativeReceiptAndMutationFence);
  test::suite.Case("MalformedFullReplayCannotReplaceFinalReceipt", TestMalformedFullReplayCannotReplaceFinalReceipt);
  test::suite.Case("IllegalPrefillProducesStableFinal", TestIllegalPrefillProducesStableFinal);
  test::suite.Case("SameHashDifferentParentNeverBorrowsCoverage", TestSameHashDifferentParentNeverBorrowsCoverage);
  test::suite.Case("UnknownFamilyFinalRestartAndTokenState", TestUnknownFamilyFinalRestartAndTokenState);
  test::suite.Case("ReceiptBarrierExactProgressionAndRecovery", TestReceiptBarrierExactProgressionAndRecovery);
  test::suite.Case("StoreAndDerivedFaultRecovery", TestStoreAndDerivedFaultRecovery);
  test::suite.Case("BoundedExpiryQueueAndFamilyFenceLifecycle", TestBoundedExpiryQueueAndFamilyFenceLifecycle);
  test::suite.Case("ShardGcPreservesOtherFamilyBarrier", TestShardGcPreservesOtherFamilyBarrier);
  test::suite.Case("LockedTtl", TestLockedTtl);
  test::suite.Case("EpochAndReadBarriers", TestEpochAndReadBarriers);
  test::suite.Case("TokenExpirySurvivesDataEpochWithoutRestart", TestTokenExpirySurvivesDataEpochWithoutRestart);
  test::suite.Case("WrongPathRequiresNewOperation", TestWrongPathRequiresNewOperation);
  test::suite.Case("PruneBarrierAndFenceIncarnationReset", TestPruneBarrierAndFenceIncarnationReset);
  test::suite.Case("FamilyDropRejectsOldIncarnation", TestFamilyDropRejectsOldIncarnation);
  test::suite.Case("CapabilityHotReuseReplayAndRecovery", TestCapabilityHotReuseReplayAndRecovery);
  test::suite.Case("CapabilityLateFinalWatermarkOrigin", TestCapabilityLateFinalWatermarkOrigin);
  test::suite.Case("CapabilityRejectsForgeryAndStaleGeneration", TestCapabilityRejectsForgeryAndStaleGeneration);
  test::suite.Case("CapabilitySamePathCrossOperationOriginAfterRecovery", TestCapabilitySamePathCrossOperationOriginAfterRecovery);
  test::suite.Case("CapabilityLegacyFinalRequiresFullReplay", TestCapabilityLegacyFinalRequiresFullReplay);
  test::suite.Case("CapabilityLineagePruneAndSideIsolation", TestCapabilityLineagePruneAndSideIsolation);
  return test::suite.Finish();
}
