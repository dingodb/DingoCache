#pragma once

#include "cyclestore/records.h"

#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace dfkv::cyclestore {

inline constexpr std::uint32_t kJournalSchemaVersion = 1;

enum class JournalStatus {
  kOk,
  kIoError,
  kTruncatedTail,
  kCrcMismatch,
  kMalformedFrame,
  kMalformedEntry,
  kApplyIndexConflict,
};

struct JournalIssue {
  JournalStatus status = JournalStatus::kOk;
  std::uint64_t byte_offset = 0;
  std::string detail;
};

struct RecordMutation {
  RecordKind kind = RecordKind::kShardMeta;
  Bytes key;
  bool erase = false;
  Bytes value;
};

inline constexpr std::int64_t kNoAuthoritativeTime =
    std::numeric_limits<std::int64_t>::min();

struct JournalEntry {
  std::uint64_t apply_index = 0;
  std::uint64_t term = 0;
  std::uint32_t command_ordinal = 0;
  std::int64_t authoritative_time_ms = kNoAuthoritativeTime;
  std::uint32_t new_node_count = 0;
  std::uint32_t new_lease_count = 0;
  std::uint64_t data_epoch = 0;  // Zero preserves the previous epoch.
  Bytes command;
  std::vector<RecordMutation> mutations;
};

struct JournalReadResult {
  JournalIssue issue;
  std::vector<JournalEntry> entries;
  std::uint64_t valid_bytes = 0;

  bool ok() const { return issue.status == JournalStatus::kOk; }
};

struct ReplayState {
  std::uint64_t last_applied_index = 0;
  std::uint64_t last_applied_term = 0;
  std::map<std::uint64_t, Bytes> applied_entry_canonical;
  std::map<Bytes, Bytes> records;
};

Bytes EncodeJournalEntry(const JournalEntry& entry);
bool DecodeJournalEntry(const Bytes& encoded, JournalEntry* entry, std::string* error);
Bytes EncodeJournalFrame(const JournalEntry& entry);
std::uint32_t Crc32(const std::uint8_t* data, std::size_t size);

// Reading never repairs or discards a bad tail. valid_bytes identifies the
// proven prefix; appending is refused until an explicit recovery decision.
JournalReadResult ReadJournal(const std::string& path);
bool AppendJournalEntry(const std::string& path, const JournalEntry& entry,
                        JournalIssue* issue);
// Unit-test fault injection for the file and parent-directory fsync calls.
// Production callers use AppendJournalEntry and the real fsync syscall.
bool AppendJournalEntryForTesting(const std::string& path, const JournalEntry& entry,
                                  JournalIssue* issue, int (*fsync_fn)(int fd));

// Replay applies each entry as one all-or-nothing batch. Identical duplicate
// entries are idempotent; conflicting indexes, holes, and batch conflicts fail.
bool ReplayJournal(const std::vector<JournalEntry>& entries, ReplayState* state,
                   JournalIssue* issue);
Digest CanonicalReplayDigest(const ReplayState& state);
const char* JournalStatusName(JournalStatus status);

}  // namespace dfkv::cyclestore
