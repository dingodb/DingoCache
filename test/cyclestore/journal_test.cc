#include "cyclestore/journal.h"

#include "records_test_support.h"

#include <cerrno>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace dfkv::cyclestore {
namespace {

struct TempJournal {
  explicit TempJournal(const char* label) : path(test::TempPath(label)) {}
  ~TempJournal() { ::unlink(path.c_str()); }
  std::string path;
};

JournalEntry Entry(std::uint64_t index, std::uint64_t term, std::uint8_t command_tag) {
  JournalEntry entry;
  entry.apply_index = index;
  entry.term = term;
  entry.command_ordinal = static_cast<std::uint32_t>(index);
  entry.command = {command_tag, 0, 0xff};
  return entry;
}

FamilyFence Fence(std::uint64_t generation) {
  FamilyFence fence;
  fence.current_root_generation = generation;
  fence.highest_generation = generation;
  fence.current_root_locked_ttl = TtlClass::k5m;
  fence.current_root_locked_ttl_ms = 300000;
  fence.root_expire_at_highwater_ms = static_cast<std::int64_t>(generation * 1000);
  fence.last_commit_seq = generation;
  return fence;
}

RecordMutation FamilyMutation(std::uint64_t generation) {
  FamilyKey family{"scope", "domain", {0, 0xff}};
  return RecordMutation{RecordKind::kFamilyFence, EncodeFamilyFenceKey(family), false,
                        EncodeFamilyFence(Fence(generation))};
}

RecordMutation NodeMutation(std::uint64_t generation, bool erase = false) {
  FamilyKey family{"scope", "domain", {0, 0xff}};
  NodeRecordKey key{family, DeriveNodeId(family, BirthIdentity{1, 1, generation, 1}, {0xaa}).value()};
  NodeRecord node;
  node.node_incarnation = DeriveNodeIncarnation(key.family, BirthIdentity{1, 1, generation, 1}, {0xaa}).value();
  node.page_hash = {0xaa};
  node.depth = static_cast<std::uint32_t>(generation);
  return RecordMutation{RecordKind::kNode, EncodeNodeRecordKey(key), erase,
                        erase ? Bytes{} : EncodeNodeRecord(node)};
}

RecordMutation MetaMutation(std::uint64_t index, std::uint64_t term) {
  ShardMeta meta;
  meta.last_applied_index = index;
  meta.last_applied_term = term;
  meta.data_epoch = 1;
  meta.next_command_ordinal = index + 1;
  meta.recovery_state = RecoveryState::kReady;
  return RecordMutation{RecordKind::kShardMeta, EncodeShardMetaKey(), false, EncodeShardMeta(meta)};
}

Bytes ReadFile(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  return Bytes(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

Bytes RawFrame(const Bytes& payload) {
  Bytes frame;
  for (int shift = 24; shift >= 0; shift -= 8) {
    frame.push_back(static_cast<std::uint8_t>(payload.size() >> shift));
  }
  const std::uint32_t crc = Crc32(payload.data(), payload.size());
  for (int shift = 24; shift >= 0; shift -= 8) frame.push_back(static_cast<std::uint8_t>(crc >> shift));
  frame.insert(frame.end(), payload.begin(), payload.end());
  return frame;
}

void TestCrcVectorAndFrameRoundTrip() {
  const Bytes input{'1', '2', '3', '4', '5', '6', '7', '8', '9'};
  CHECK(Crc32(input.data(), input.size()) == 0xcbf43926u);
  CHECK(Crc32(nullptr, 0) == 0);
  JournalEntry entry = Entry(1, 7, 4);
  entry.mutations = {FamilyMutation(1), NodeMutation(1), MetaMutation(1, 7)};
  const Bytes canonical = EncodeJournalEntry(entry);
  REQUIRE(!canonical.empty());
  JournalEntry decoded;
  std::string error;
  REQUIRE(DecodeJournalEntry(canonical, &decoded, &error));
  CHECK(EncodeJournalEntry(decoded) == canonical);
  CHECK(decoded.apply_index == 1);
  CHECK(decoded.term == 7);
  CHECK(decoded.command_ordinal == 1);
  CHECK(decoded.command == entry.command);
  CHECK(decoded.mutations.size() == 3);
  const Bytes frame = EncodeJournalFrame(entry);
  CHECK(frame.size() == canonical.size() + 8);
  Bytes trailing = canonical;
  trailing.push_back(0);
  CHECK(!DecodeJournalEntry(trailing, &decoded, &error));
  entry.mutations.push_back(entry.mutations.front());
  CHECK(EncodeJournalEntry(entry).empty());
}

struct FsyncObservation {
  int file_calls = 0;
  int directory_calls = 0;
  bool fail_directory = false;
};

FsyncObservation fsync_observation;

int RecordingFsync(int fd) {
  struct stat metadata {};
  if (::fstat(fd, &metadata) != 0) return -1;
  if (S_ISDIR(metadata.st_mode)) {
    ++fsync_observation.directory_calls;
    if (fsync_observation.fail_directory) {
      errno = EIO;
      return -1;
    }
  } else {
    CHECK(S_ISREG(metadata.st_mode));
    ++fsync_observation.file_calls;
  }
  return ::fsync(fd);
}

void TestNewJournalSyncsParentDirectory() {
  TempJournal temp("create-parent-fsync");
  JournalIssue issue;
  fsync_observation = {};
  REQUIRE(AppendJournalEntryForTesting(temp.path, Entry(1, 7, 4), &issue, RecordingFsync));
  CHECK(fsync_observation.file_calls == 1);
  CHECK(fsync_observation.directory_calls == 1);

  REQUIRE(AppendJournalEntryForTesting(temp.path, Entry(2, 7, 5), &issue, RecordingFsync));
  CHECK(fsync_observation.file_calls == 2);
  CHECK(fsync_observation.directory_calls == 1);

  TempJournal failure("create-parent-fsync-failure");
  fsync_observation = {};
  fsync_observation.fail_directory = true;
  CHECK(!AppendJournalEntryForTesting(failure.path, Entry(1, 7, 4), &issue, RecordingFsync));
  CHECK(issue.status == JournalStatus::kIoError);
  CHECK(!issue.detail.empty());
  CHECK(fsync_observation.file_calls == 1);
  CHECK(fsync_observation.directory_calls == 1);
  const JournalReadResult persisted = ReadJournal(failure.path);
  REQUIRE(persisted.ok());
  CHECK(persisted.entries.size() == 1);
}

void TestAppendReadAndDeterministicReplay() {
  TempJournal temp("append-replay");
  REQUIRE(!test::FileExists(temp.path));
  JournalEntry first = Entry(1, 7, 4);
  first.mutations = {FamilyMutation(1), NodeMutation(1), MetaMutation(1, 7)};
  JournalEntry second = Entry(2, 7, 5);
  second.mutations = {FamilyMutation(2), NodeMutation(1, true), MetaMutation(2, 7)};
  JournalEntry third = Entry(3, 8, 6);
  third.mutations = {FamilyMutation(3), NodeMutation(3), MetaMutation(3, 8)};
  JournalIssue issue;
  REQUIRE(AppendJournalEntry(temp.path, first, &issue));
  REQUIRE(AppendJournalEntry(temp.path, second, &issue));
  REQUIRE(AppendJournalEntry(temp.path, third, &issue));
  const JournalReadResult read = ReadJournal(temp.path);
  REQUIRE(read.ok());
  CHECK(read.entries.size() == 3);
  CHECK(read.valid_bytes == ReadFile(temp.path).size());
  for (std::size_t i = 0; i < read.entries.size(); ++i) {
    const JournalEntry* expected = i == 0 ? &first : (i == 1 ? &second : &third);
    CHECK(EncodeJournalEntry(read.entries[i]) == EncodeJournalEntry(*expected));
  }

  const std::vector<JournalEntry> with_duplicates = {first, second, first, third, second, third};
  ReplayState state;
  REQUIRE(ReplayJournal(with_duplicates, &state, &issue));
  CHECK(state.last_applied_index == 3);
  CHECK(state.last_applied_term == 8);
  CHECK(state.records.size() == 3);  // meta, fence, new node; deleted node absent
  const Digest digest = CanonicalReplayDigest(state);
  CHECK(state.applied_entry_canonical.size() == 3);
  REQUIRE(ReplayJournal(with_duplicates, &state, &issue));
  CHECK(CanonicalReplayDigest(state) == digest);
  CHECK(state.applied_entry_canonical.size() == 3);
  REQUIRE(ReplayJournal({third}, &state, &issue));
  CHECK(CanonicalReplayDigest(state) == digest);

  ReplayState repeated;
  REQUIRE(ReplayJournal(with_duplicates, &repeated, &issue));
  CHECK(CanonicalReplayDigest(repeated) == digest);
  CHECK(repeated.records == state.records);
  ReplayState without_duplicates;
  REQUIRE(ReplayJournal(read.entries, &without_duplicates, &issue));
  CHECK(CanonicalReplayDigest(without_duplicates) == digest);
}

void TestCapabilityMutationRoundTripAndReplay() {
  EvidenceCapabilityRecord capability;
  capability.schema_version = 1;
  capability.family = FamilyKey{"scope", "domain", {0, 0xff}};
  capability.canonical_path_digest.fill(0x5a);
  capability.expected_tip.depth = 0;
  capability.page_count = 1;
  capability.validated_apply_index = 1;
  RecordMutation put{RecordKind::kEvidenceCapability,
      EncodeEvidenceCapabilityKey(EvidenceCapabilityKey{
          capability.family, capability.canonical_path_digest}),
      false, EncodeEvidenceCapability(capability)};
  JournalEntry first = Entry(1, 7, 4);
  first.mutations = {put, MetaMutation(1, 7)};
  JournalEntry second = Entry(2, 7, 5);
  RecordMutation erase = put;
  erase.erase = true;
  erase.value.clear();
  second.mutations = {erase, MetaMutation(2, 7)};

  TempJournal temp("capability-round-trip");
  JournalIssue issue;
  REQUIRE(AppendJournalEntry(temp.path, first, &issue));
  REQUIRE(AppendJournalEntry(temp.path, second, &issue));
  const JournalReadResult read = ReadJournal(temp.path);
  REQUIRE(read.ok());
  REQUIRE(read.entries.size() == 2);
  CHECK(read.entries[0].mutations[0].kind == RecordKind::kEvidenceCapability);
  EvidenceCapabilityRecord decoded;
  std::string error;
  REQUIRE(DecodeEvidenceCapability(read.entries[0].mutations[0].value, &decoded, &error));
  CHECK(decoded.canonical_path_digest == capability.canonical_path_digest);
  CHECK(decoded.validated_apply_index == 1);

  Bytes record_key = put.key;
  record_key.insert(record_key.begin(), static_cast<std::uint8_t>(RecordKind::kEvidenceCapability));
  ReplayState before_erase;
  REQUIRE(ReplayJournal({read.entries[0]}, &before_erase, &issue));
  CHECK(before_erase.records.find(record_key) != before_erase.records.end());
  ReplayState after_erase;
  REQUIRE(ReplayJournal(read.entries, &after_erase, &issue));
  CHECK(after_erase.records.find(record_key) == after_erase.records.end());
  CHECK(after_erase.last_applied_index == 2);
}

void TestTruncatedHeaderAndPayloadPreserveValidPrefix() {
  JournalEntry first = Entry(1, 7, 4);
  first.mutations = {FamilyMutation(1), MetaMutation(1, 7)};
  JournalEntry second = Entry(2, 7, 5);
  second.mutations = {FamilyMutation(2), MetaMutation(2, 7)};
  const Bytes first_frame = EncodeJournalFrame(first);
  const Bytes second_frame = EncodeJournalFrame(second);
  for (const std::size_t second_size : {std::size_t{3}, second_frame.size() - 1}) {
    TempJournal temp(second_size == 3 ? "truncated-header" : "truncated-payload");
    Bytes bytes = first_frame;
    bytes.insert(bytes.end(), second_frame.begin(),
                 second_frame.begin() + static_cast<std::ptrdiff_t>(second_size));
    REQUIRE(test::WriteBytes(temp.path, bytes));
    const JournalReadResult read = ReadJournal(temp.path);
    CHECK(!read.ok());
    CHECK(read.issue.status == JournalStatus::kTruncatedTail);
    CHECK(read.issue.byte_offset == first_frame.size());
    CHECK(read.valid_bytes == first_frame.size());
    CHECK(read.entries.size() == 1);
    CHECK(EncodeJournalEntry(read.entries.front()) == EncodeJournalEntry(first));
    JournalIssue issue;
    CHECK(!AppendJournalEntry(temp.path, second, &issue));
    CHECK(issue.status == JournalStatus::kTruncatedTail);
    CHECK(ReadFile(temp.path) == bytes);
  }
}

void TestCrcMismatchAndMalformedFrameAreNotRepaired() {
  JournalEntry first = Entry(1, 7, 4);
  first.mutations = {FamilyMutation(1), MetaMutation(1, 7)};
  JournalEntry second = Entry(2, 7, 5);
  second.mutations = {FamilyMutation(2), MetaMutation(2, 7)};
  const Bytes first_frame = EncodeJournalFrame(first);
  const Bytes second_frame = EncodeJournalFrame(second);
  TempJournal corrupt("crc-mismatch");
  Bytes bytes = first_frame;
  Bytes torn = second_frame;
  torn.back() ^= 0x80;
  bytes.insert(bytes.end(), torn.begin(), torn.end());
  REQUIRE(test::WriteBytes(corrupt.path, bytes));
  JournalReadResult read = ReadJournal(corrupt.path);
  CHECK(read.issue.status == JournalStatus::kCrcMismatch);
  CHECK(read.valid_bytes == first_frame.size());
  CHECK(read.entries.size() == 1);
  JournalIssue issue;
  CHECK(!AppendJournalEntry(corrupt.path, second, &issue));
  CHECK(ReadFile(corrupt.path) == bytes);

  TempJournal malformed("zero-length");
  REQUIRE(test::WriteBytes(malformed.path, Bytes(8, 0)));
  read = ReadJournal(malformed.path);
  CHECK(read.issue.status == JournalStatus::kMalformedFrame);
  CHECK(read.valid_bytes == 0);
  CHECK(read.entries.empty());

  TempJournal version("bad-version-valid-crc");
  Bytes payload = EncodeJournalEntry(first);
  REQUIRE(payload.size() > 4);
  payload[3] ^= 1;
  REQUIRE(test::WriteBytes(version.path, RawFrame(payload)));
  read = ReadJournal(version.path);
  CHECK(read.issue.status == JournalStatus::kMalformedEntry);
  CHECK(read.entries.empty());
}

void TestValueFieldMutationSurvivesFrameCrcButFailsRecordDecode() {
  TempJournal temp("field-mutation");
  FamilyKey family{"scope", "domain", {0x00}};
  OperationRecord operation;
  operation.canonical_lookup_token_payload = {1, 2, 3};
  Bytes value = EncodeOperationRecord(operation);
  REQUIRE(value.size() > 5);
  value[4] = static_cast<std::uint8_t>(OperationState::kFinal);
  JournalEntry changed = Entry(1, 7, 4);
  changed.mutations = {RecordMutation{RecordKind::kOperation,
                                      EncodeOperationRecordKey(OperationRecordKey{family, "op"}),
                                      false, value},
                       MetaMutation(1, 7)};
  REQUIRE(test::WriteBytes(temp.path, EncodeJournalFrame(changed)));
  const JournalReadResult read = ReadJournal(temp.path);
  REQUIRE(read.ok());
  REQUIRE(read.entries.size() == 1);
  OperationRecord decoded;
  std::string error;
  CHECK(!DecodeOperationRecord(read.entries[0].mutations[0].value, &decoded, &error));
  CHECK(!error.empty());
  ShardMeta meta;
  REQUIRE(DecodeShardMeta(read.entries[0].mutations[1].value, &meta, &error));
  CHECK(meta.last_applied_index == 1);
}

void TestReplayConflictsAndHolesHaveNoMutation() {
  JournalEntry first = Entry(1, 7, 4);
  first.mutations = {FamilyMutation(1), MetaMutation(1, 7)};
  JournalEntry second = Entry(2, 7, 5);
  second.mutations = {FamilyMutation(2), NodeMutation(2), MetaMutation(2, 7)};
  ReplayState state;
  JournalIssue issue;
  REQUIRE(ReplayJournal({first, second}, &state, &issue));
  const Digest before = CanonicalReplayDigest(state);
  const auto records_before = state.records;

  JournalEntry conflicting = second;
  conflicting.command[0] ^= 1;
  conflicting.mutations = {FamilyMutation(99)};
  CHECK(!ReplayJournal({conflicting}, &state, &issue));
  CHECK(issue.status == JournalStatus::kApplyIndexConflict);
  CHECK(CanonicalReplayDigest(state) == before);
  CHECK(state.records == records_before);

  JournalEntry hole = Entry(4, 7, 6);
  hole.mutations = {FamilyMutation(4)};
  CHECK(!ReplayJournal({hole}, &state, &issue));
  CHECK(CanonicalReplayDigest(state) == before);
  CHECK(state.records == records_before);

  JournalEntry old = first;
  REQUIRE(ReplayJournal({old}, &state, &issue));
  CHECK(CanonicalReplayDigest(state) == before);
  JournalEntry duplicate_batch = Entry(3, 7, 7);
  duplicate_batch.mutations = {FamilyMutation(3), FamilyMutation(4)};
  CHECK(!ReplayJournal({duplicate_batch}, &state, &issue));
  CHECK(issue.status == JournalStatus::kMalformedEntry);
  CHECK(CanonicalReplayDigest(state) == before);
  CHECK(state.records == records_before);
}

void TestEmptyJournalAndIoErrors() {
  TempJournal empty("empty");
  REQUIRE(test::WriteBytes(empty.path, {}));
  const JournalReadResult read = ReadJournal(empty.path);
  CHECK(read.ok());
  CHECK(read.entries.empty());
  CHECK(read.valid_bytes == 0);
  const JournalReadResult missing = ReadJournal(empty.path + ".absent");
  CHECK(missing.issue.status == JournalStatus::kIoError);
  CHECK(std::string(JournalStatusName(JournalStatus::kCrcMismatch)) == "crc_mismatch");
}

}  // namespace
}  // namespace dfkv::cyclestore

int main() {
  using namespace dfkv::cyclestore;
  test::suite.Case("CrcVectorAndFrameRoundTrip", TestCrcVectorAndFrameRoundTrip);
  test::suite.Case("NewJournalSyncsParentDirectory", TestNewJournalSyncsParentDirectory);
  test::suite.Case("AppendReadAndDeterministicReplay", TestAppendReadAndDeterministicReplay);
  test::suite.Case("CapabilityMutationRoundTripAndReplay", TestCapabilityMutationRoundTripAndReplay);
  test::suite.Case("TruncatedHeaderAndPayloadPreserveValidPrefix", TestTruncatedHeaderAndPayloadPreserveValidPrefix);
  test::suite.Case("CrcMismatchAndMalformedFrameAreNotRepaired", TestCrcMismatchAndMalformedFrameAreNotRepaired);
  test::suite.Case("ValueFieldMutationSurvivesFrameCrcButFailsRecordDecode", TestValueFieldMutationSurvivesFrameCrcButFailsRecordDecode);
  test::suite.Case("ReplayConflictsAndHolesHaveNoMutation", TestReplayConflictsAndHolesHaveNoMutation);
  test::suite.Case("EmptyJournalAndIoErrors", TestEmptyJournalAndIoErrors);
  return test::suite.Finish();
}
