#include "cyclestore/journal.h"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <set>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace dfkv::cyclestore {
namespace {

constexpr std::size_t kMaxJournalPayload = 64 * 1024 * 1024;
constexpr std::size_t kMaxMutations = 1000000;

void Put32(Bytes* out, std::uint32_t value) {
  for (int shift = 24; shift >= 0; shift -= 8) out->push_back(static_cast<std::uint8_t>(value >> shift));
}
void Put64(Bytes* out, std::uint64_t value) {
  for (int shift = 56; shift >= 0; shift -= 8) out->push_back(static_cast<std::uint8_t>(value >> shift));
}
void PutI64(Bytes* out, std::int64_t value) {
  Put64(out, static_cast<std::uint64_t>(value) ^ (std::uint64_t{1} << 63));
}
void PutLP(Bytes* out, const Bytes& value) {
  if (value.size() > std::numeric_limits<std::uint32_t>::max()) return;
  Put32(out, static_cast<std::uint32_t>(value.size()));
  out->insert(out->end(), value.begin(), value.end());
}

class Cursor {
 public:
  explicit Cursor(const Bytes& bytes) : bytes_(bytes) {}
  bool U8(std::uint8_t* value) {
    if (pos_ == bytes_.size()) return false;
    *value = bytes_[pos_++];
    return true;
  }
  bool U32(std::uint32_t* value) {
    if (bytes_.size() - pos_ < 4) return false;
    *value = 0;
    for (int i = 0; i < 4; ++i) *value = (*value << 8) | bytes_[pos_++];
    return true;
  }
  bool U64(std::uint64_t* value) {
    if (bytes_.size() - pos_ < 8) return false;
    *value = 0;
    for (int i = 0; i < 8; ++i) *value = (*value << 8) | bytes_[pos_++];
    return true;
  }
  bool I64(std::int64_t* value) {
    std::uint64_t encoded = 0;
    if (!U64(&encoded)) return false;
    *value = static_cast<std::int64_t>(encoded ^ (std::uint64_t{1} << 63));
    return true;
  }
  bool LP(Bytes* value) {
    std::uint32_t size = 0;
    if (!U32(&size) || size > kMaxJournalPayload || size > bytes_.size() - pos_) return false;
    value->assign(bytes_.begin() + static_cast<std::ptrdiff_t>(pos_),
                  bytes_.begin() + static_cast<std::ptrdiff_t>(pos_ + size));
    pos_ += size;
    return true;
  }
  bool Count(std::uint32_t* count) { return U32(count) && *count <= kMaxMutations; }
  bool End() const { return pos_ == bytes_.size(); }
 private:
  const Bytes& bytes_;
  std::size_t pos_ = 0;
};

std::uint32_t Load32(const std::uint8_t bytes[4]) {
  std::uint32_t value = 0;
  for (int i = 0; i < 4; ++i) value = (value << 8) | bytes[i];
  return value;
}

bool ValidKind(std::uint8_t kind) {
  return kind >= static_cast<std::uint8_t>(RecordKind::kShardMeta) &&
      kind <= static_cast<std::uint8_t>(RecordKind::kEvidenceCapability);
}

Bytes MutationMapKey(const RecordMutation& mutation) {
  Bytes key;
  key.reserve(mutation.key.size() + 1);
  key.push_back(static_cast<std::uint8_t>(mutation.kind));
  key.insert(key.end(), mutation.key.begin(), mutation.key.end());
  return key;
}

bool SetIssue(JournalIssue* issue, JournalStatus status, std::uint64_t offset,
              const std::string& detail) {
  if (issue != nullptr) {
    issue->status = status;
    issue->byte_offset = offset;
    issue->detail = detail;
  }
  return false;
}

bool WriteAll(int fd, const Bytes& bytes, JournalIssue* issue) {
  std::size_t offset = 0;
  while (offset < bytes.size()) {
    const ssize_t written = ::write(fd, bytes.data() + offset, bytes.size() - offset);
    if (written < 0) {
      if (errno == EINTR) continue;
      return SetIssue(issue, JournalStatus::kIoError, offset, std::strerror(errno));
    }
    if (written == 0) return SetIssue(issue, JournalStatus::kIoError, offset, "short journal write");
    offset += static_cast<std::size_t>(written);
  }
  return true;
}

}  // namespace

std::uint32_t Crc32(const std::uint8_t* data, std::size_t size) {
  std::uint32_t crc = 0xffffffffu;
  for (std::size_t i = 0; i < size; ++i) {
    crc ^= data[i];
    for (int bit = 0; bit < 8; ++bit) crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
  }
  return crc ^ 0xffffffffu;
}

Bytes EncodeJournalEntry(const JournalEntry& entry) {
  if (entry.apply_index == 0 || entry.command_ordinal == 0 ||
      entry.mutations.size() > kMaxMutations) return {};
  Bytes out;
  Put32(&out, kJournalSchemaVersion);
  Put64(&out, entry.apply_index);
  Put64(&out, entry.term);
  Put32(&out, entry.command_ordinal);
  PutI64(&out, entry.authoritative_time_ms);
  Put32(&out, entry.new_node_count);
  Put32(&out, entry.new_lease_count);
  Put64(&out, entry.data_epoch);
  if (entry.command.size() > kMaxJournalPayload) return {};
  PutLP(&out, entry.command);
  Put32(&out, static_cast<std::uint32_t>(entry.mutations.size()));
  std::set<Bytes> unique_keys;
  for (const auto& mutation : entry.mutations) {
    const auto kind = static_cast<std::uint8_t>(mutation.kind);
    if (!ValidKind(kind) || mutation.key.empty() || mutation.key.size() > kMaxJournalPayload ||
        mutation.value.size() > kMaxJournalPayload || (mutation.erase && !mutation.value.empty())) return {};
    const Bytes map_key = MutationMapKey(mutation);
    if (!unique_keys.insert(map_key).second) return {};
    out.push_back(kind);
    out.push_back(mutation.erase ? 1 : 0);
    PutLP(&out, mutation.key);
    if (!mutation.erase) PutLP(&out, mutation.value);
  }
  return out;
}

bool DecodeJournalEntry(const Bytes& encoded, JournalEntry* entry, std::string* error) {
  if (entry == nullptr) {
    if (error != nullptr) *error = "null journal entry output";
    return false;
  }
  Cursor cursor(encoded);
  std::uint32_t version = 0;
  std::uint32_t mutation_count = 0;
  if (!cursor.U32(&version) || version != kJournalSchemaVersion ||
      !cursor.U64(&entry->apply_index) || !cursor.U64(&entry->term) ||
      !cursor.U32(&entry->command_ordinal) || !cursor.I64(&entry->authoritative_time_ms) ||
      !cursor.U32(&entry->new_node_count) || !cursor.U32(&entry->new_lease_count) ||
      !cursor.U64(&entry->data_epoch) ||
      entry->apply_index == 0 || entry->command_ordinal == 0 || !cursor.LP(&entry->command) ||
      !cursor.Count(&mutation_count)) {
    if (error != nullptr) *error = "malformed journal entry header";
    return false;
  }
  entry->mutations.clear();
  entry->mutations.reserve(mutation_count);
  std::set<Bytes> unique_keys;
  for (std::uint32_t i = 0; i < mutation_count; ++i) {
    RecordMutation mutation;
    std::uint8_t kind = 0;
    std::uint8_t erase = 0;
    if (!cursor.U8(&kind) || !ValidKind(kind) || !cursor.U8(&erase) || erase > 1 ||
        !cursor.LP(&mutation.key) || mutation.key.empty()) {
      if (error != nullptr) *error = "malformed journal mutation";
      return false;
    }
    mutation.kind = static_cast<RecordKind>(kind);
    mutation.erase = erase != 0;
    if (!mutation.erase && !cursor.LP(&mutation.value)) {
      if (error != nullptr) *error = "truncated journal mutation value";
      return false;
    }
    if (!unique_keys.insert(MutationMapKey(mutation)).second) {
      if (error != nullptr) *error = "duplicate mutation key in atomic entry";
      return false;
    }
    entry->mutations.push_back(std::move(mutation));
  }
  if (!cursor.End()) {
    if (error != nullptr) *error = "trailing journal entry bytes";
    return false;
  }
  return true;
}

Bytes EncodeJournalFrame(const JournalEntry& entry) {
  const Bytes payload = EncodeJournalEntry(entry);
  if (payload.empty() || payload.size() > kMaxJournalPayload) return {};
  Bytes frame;
  frame.reserve(payload.size() + 8);
  Put32(&frame, static_cast<std::uint32_t>(payload.size()));
  Put32(&frame, Crc32(payload.data(), payload.size()));
  frame.insert(frame.end(), payload.begin(), payload.end());
  return frame;
}

JournalReadResult ReadJournal(const std::string& path) {
  JournalReadResult result;
  std::ifstream input(path, std::ios::binary);
  if (!input) return SetIssue(&result.issue, JournalStatus::kIoError, 0, "cannot open journal"), result;
  std::uint64_t offset = 0;
  for (;;) {
    std::uint8_t header[8];
    input.read(reinterpret_cast<char*>(header), sizeof(header));
    const std::streamsize header_bytes = input.gcount();
    if (header_bytes == 0) {
      if (input.bad()) SetIssue(&result.issue, JournalStatus::kIoError, offset, "journal header read failed");
      result.valid_bytes = offset;
      return result;
    }
    if (header_bytes != static_cast<std::streamsize>(sizeof(header))) {
      SetIssue(&result.issue, JournalStatus::kTruncatedTail, offset, "partial journal frame header");
      result.valid_bytes = offset;
      return result;
    }
    const std::uint32_t payload_size = Load32(header);
    if (payload_size == 0 || payload_size > kMaxJournalPayload) {
      SetIssue(&result.issue, JournalStatus::kMalformedFrame, offset, "invalid journal payload length");
      result.valid_bytes = offset;
      return result;
    }
    Bytes payload(payload_size);
    input.read(reinterpret_cast<char*>(payload.data()), payload_size);
    if (input.gcount() != static_cast<std::streamsize>(payload_size)) {
      SetIssue(&result.issue, JournalStatus::kTruncatedTail, offset, "partial journal frame payload");
      result.valid_bytes = offset;
      return result;
    }
    if (Crc32(payload.data(), payload.size()) != Load32(header + 4)) {
      SetIssue(&result.issue, JournalStatus::kCrcMismatch, offset, "journal frame CRC mismatch");
      result.valid_bytes = offset;
      return result;
    }
    JournalEntry entry;
    std::string error;
    if (!DecodeJournalEntry(payload, &entry, &error)) {
      SetIssue(&result.issue, JournalStatus::kMalformedEntry, offset, error);
      result.valid_bytes = offset;
      return result;
    }
    result.entries.push_back(std::move(entry));
    offset += sizeof(header) + payload_size;
    result.valid_bytes = offset;
  }
}

namespace {

bool AppendJournalEntryImpl(const std::string& path, const JournalEntry& entry,
                            JournalIssue* issue, int (*fsync_fn)(int)) {
  if (issue != nullptr) *issue = JournalIssue{};
  const Bytes frame = EncodeJournalFrame(entry);
  if (frame.empty()) return SetIssue(issue, JournalStatus::kMalformedEntry, 0, "invalid journal entry");

  int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_APPEND, 0644);
  const bool created = fd >= 0;
  if (fd < 0 && errno == EEXIST) {
    const JournalReadResult existing = ReadJournal(path);
    if (!existing.ok()) {
      if (issue != nullptr) *issue = existing.issue;
      return false;
    }
    fd = ::open(path.c_str(), O_WRONLY | O_APPEND, 0644);
  }
  if (fd < 0) return SetIssue(issue, JournalStatus::kIoError, 0, std::strerror(errno));
  bool ok = WriteAll(fd, frame, issue);
  if (ok && fsync_fn(fd) != 0) ok = SetIssue(issue, JournalStatus::kIoError, 0, std::strerror(errno));
  if (ok && created) {
    const std::size_t separator = path.find_last_of('/');
    const std::string parent = separator == std::string::npos
                                   ? "."
                                   : (separator == 0 ? "/" : path.substr(0, separator));
    const int parent_fd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (parent_fd < 0) {
      ok = SetIssue(issue, JournalStatus::kIoError, 0, std::strerror(errno));
    } else {
      // Some filesystems, notably NFS configurations, do not support directory
      // fsync. Report that failure rather than acknowledge a durable create.
      if (fsync_fn(parent_fd) != 0)
        ok = SetIssue(issue, JournalStatus::kIoError, 0, std::strerror(errno));
      if (::close(parent_fd) != 0 && ok)
        ok = SetIssue(issue, JournalStatus::kIoError, 0, std::strerror(errno));
    }
  }
  if (::close(fd) != 0 && ok) ok = SetIssue(issue, JournalStatus::kIoError, 0, std::strerror(errno));
  return ok;
}

}  // namespace

bool AppendJournalEntry(const std::string& path, const JournalEntry& entry, JournalIssue* issue) {
  return AppendJournalEntryImpl(path, entry, issue, &::fsync);
}

bool AppendJournalEntryForTesting(const std::string& path, const JournalEntry& entry,
                                  JournalIssue* issue, int (*fsync_fn)(int)) {
  return AppendJournalEntryImpl(path, entry, issue, fsync_fn);
}

bool ReplayJournal(const std::vector<JournalEntry>& entries, ReplayState* state, JournalIssue* issue) {
  if (issue != nullptr) *issue = JournalIssue{};
  if (state == nullptr) return SetIssue(issue, JournalStatus::kApplyIndexConflict, 0, "null replay state");
  for (const auto& proposed : entries) {
    const Bytes canonical = EncodeJournalEntry(proposed);
    if (canonical.empty()) return SetIssue(issue, JournalStatus::kMalformedEntry, 0, "invalid replay entry");
    const auto prior = state->applied_entry_canonical.find(proposed.apply_index);
    if (prior != state->applied_entry_canonical.end()) {
      if (prior->second == canonical) continue;
      return SetIssue(issue, JournalStatus::kApplyIndexConflict, proposed.apply_index,
                      "rewritten journal entry at existing apply index");
    }
    if (proposed.apply_index <= state->last_applied_index) {
      return SetIssue(issue, JournalStatus::kApplyIndexConflict, proposed.apply_index,
                      "missing journal history for prior apply index");
    }
    if (proposed.apply_index != state->last_applied_index + 1) {
      return SetIssue(issue, JournalStatus::kApplyIndexConflict, proposed.apply_index,
                      "journal apply index hole or out-of-order entry");
    }
    JournalEntry entry;
    std::string error;
    if (!DecodeJournalEntry(canonical, &entry, &error))
      return SetIssue(issue, JournalStatus::kMalformedEntry, proposed.apply_index, error);
    // Validation above is exhaustive, so these map updates form an atomic batch
    // with respect to all semantic errors; no failure is possible halfway through.
    for (const auto& mutation : entry.mutations) {
      const Bytes key = MutationMapKey(mutation);
      if (mutation.erase) state->records.erase(key);
      else state->records[key] = mutation.value;
    }
    state->applied_entry_canonical.emplace(entry.apply_index, canonical);
    state->last_applied_index = entry.apply_index;
    state->last_applied_term = entry.term;
  }
  return true;
}

Digest CanonicalReplayDigest(const ReplayState& state) {
  Bytes canonical;
  Put32(&canonical, kJournalSchemaVersion);
  Put64(&canonical, state.last_applied_index);
  Put64(&canonical, state.last_applied_term);
  Put64(&canonical, state.records.size());
  for (const auto& record : state.records) {
    PutLP(&canonical, record.first);
    PutLP(&canonical, record.second);
  }
  return Sha256(canonical);
}

const char* JournalStatusName(JournalStatus status) {
  switch (status) {
    case JournalStatus::kOk: return "ok";
    case JournalStatus::kIoError: return "io_error";
    case JournalStatus::kTruncatedTail: return "truncated_tail";
    case JournalStatus::kCrcMismatch: return "crc_mismatch";
    case JournalStatus::kMalformedFrame: return "malformed_frame";
    case JournalStatus::kMalformedEntry: return "malformed_entry";
    case JournalStatus::kApplyIndexConflict: return "apply_index_conflict";
  }
  return "unknown";
}

}  // namespace dfkv::cyclestore
