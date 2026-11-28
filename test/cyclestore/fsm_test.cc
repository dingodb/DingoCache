#include "cyclestore/fsm.h"
#include "records_test_support.h"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace dfkv::cyclestore {
namespace {
namespace fs = std::filesystem;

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
    machine.reset();
    OpenStoreOptions options;
    options.path = (temp.path / "db").string();
    options.initialize_new = initialize;
    std::unique_ptr<Store> store;
    const StoreStatus store_status = Store::Open(options, &store);
    if (!store_status.ok()) std::printf("OPEN STORE: %s: %s\n", StoreErrorName(store_status.error), store_status.detail.c_str());
    if (!test::suite.Check(store_status.ok(), "open FSM store", __FILE__, __LINE__)) return;
    FsmConfig config;
    std::unique_ptr<CycleStateMachine> opened;
    const StoreStatus fsm_status = CycleStateMachine::Open(std::move(store), config, &opened);
    if (!fsm_status.ok()) {
      std::printf("OPEN FSM: %s\n", fsm_status.detail.c_str());
      std::fflush(stdout);
    }
    if (!test::suite.Check(fsm_status.ok(), "open FSM", __FILE__, __LINE__)) return;
    machine = std::move(opened);
  }
  LookupResult Lookup(const std::string& operation, const PathEvidenceRecord& path,
                      std::int64_t now, TtlClass ttl = TtlClass::k5m) {
    LookupCommand command;
    command.family = TestFamily();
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
    if (result.result != FsmResult::kClockUnavailable && result.result != FsmResult::kInvalidEvidence)
      CHECK(machine->MetaForTest().last_applied_index == command.apply_index);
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
  std::uint64_t next_index = 1;
};

void CheckToken(const LookupResult& lookup) { CHECK(lookup.has_token); CHECK(lookup.shadow_only); CHECK(lookup.no_replication); }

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

}  // namespace
}  // namespace dfkv::cyclestore

int main() {
  using namespace dfkv::cyclestore;
  test::suite.Case("BootstrapDuplicateReadAndRecovery", TestBootstrapDuplicateReadAndRecovery);
  test::suite.Case("BranchesLateRenewAndCreateRace", TestBranchesLateRenewAndCreateRace);
  test::suite.Case("TwoCreatorsOneWinner", TestTwoCreatorsOneWinner);
  test::suite.Case("DeadlinesNegativeReceiptAndMutationFence", TestDeadlinesNegativeReceiptAndMutationFence);
  test::suite.Case("LockedTtl", TestLockedTtl);
  test::suite.Case("EpochAndReadBarriers", TestEpochAndReadBarriers);
  test::suite.Case("WrongPathRequiresNewOperation", TestWrongPathRequiresNewOperation);
  test::suite.Case("PruneBarrierAndFenceIncarnationReset", TestPruneBarrierAndFenceIncarnationReset);
  test::suite.Case("FamilyDropRejectsOldIncarnation", TestFamilyDropRejectsOldIncarnation);
  return test::suite.Finish();
}
