#include "cyclestore/records.h"

#include <algorithm>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <utility>

namespace dfkv::cyclestore {
namespace {

constexpr std::size_t kMaxBlobBytes = 64 * 1024 * 1024;
constexpr std::size_t kMaxCollectionItems = 1000000;

bool Fail(std::string* error, const char* message) {
  if (error != nullptr) *error = message;
  return false;
}

class Writer {
 public:
  void U8(std::uint8_t value) { bytes_.push_back(value); }
  void Bool(bool value) { U8(value ? 1 : 0); }
  void U16(std::uint16_t value) {
    bytes_.push_back(static_cast<std::uint8_t>(value >> 8));
    bytes_.push_back(static_cast<std::uint8_t>(value));
  }
  void U32(std::uint32_t value) {
    for (int shift = 24; shift >= 0; shift -= 8) {
      bytes_.push_back(static_cast<std::uint8_t>(value >> shift));
    }
  }
  void U64(std::uint64_t value) {
    for (int shift = 56; shift >= 0; shift -= 8) {
      bytes_.push_back(static_cast<std::uint8_t>(value >> shift));
    }
  }
  void I64(std::int64_t value) {
    U64(static_cast<std::uint64_t>(value) ^ (std::uint64_t{1} << 63));
  }
  void Raw(const std::uint8_t* data, std::size_t size) {
    if (size == 0) return;
    if (data == nullptr) {
      valid_ = false;
      return;
    }
    bytes_.insert(bytes_.end(), data, data + size);
  }
  void LP(const std::uint8_t* data, std::size_t size) {
    if (size > kMaxBlobBytes || size > std::numeric_limits<std::uint32_t>::max()) {
      valid_ = false;
      U32(0);
      return;
    }
    U32(static_cast<std::uint32_t>(size));
    Raw(data, size);
  }
  void LP(const Bytes& value) { LP(value.data(), value.size()); }
  void LP(const std::string& value) {
    LP(reinterpret_cast<const std::uint8_t*>(value.data()), value.size());
  }
  void Id(const Id128& value) { Raw(value.data(), value.size()); }
  void DigestValue(const Digest& value) { Raw(value.data(), value.size()); }
  void Ttl(TtlClass value) { U8(static_cast<std::uint8_t>(value)); }
  void Count(std::size_t value) {
    if (value > kMaxCollectionItems || value > std::numeric_limits<std::uint32_t>::max()) {
      valid_ = false;
      U32(0);
      return;
    }
    U32(static_cast<std::uint32_t>(value));
  }
  Bytes Finish() { return valid_ ? std::move(bytes_) : Bytes{}; }

 private:
  bool valid_ = true;
  Bytes bytes_;
};

class Reader {
 public:
  explicit Reader(const Bytes& bytes) : data_(bytes.data()), size_(bytes.size()) {}

  bool U8(std::uint8_t* value) { return Raw(value, 1); }
  bool Bool(bool* value) {
    std::uint8_t encoded = 0;
    if (!U8(&encoded) || encoded > 1) return Invalid();
    *value = encoded != 0;
    return true;
  }
  bool U16(std::uint16_t* value) {
    std::uint8_t bytes[2];
    if (!Raw(bytes, sizeof(bytes))) return false;
    *value = static_cast<std::uint16_t>((bytes[0] << 8) | bytes[1]);
    return true;
  }
  bool U32(std::uint32_t* value) {
    std::uint8_t bytes[4];
    if (!Raw(bytes, sizeof(bytes))) return false;
    *value = 0;
    for (std::uint8_t byte : bytes) *value = (*value << 8) | byte;
    return true;
  }
  bool U64(std::uint64_t* value) {
    std::uint8_t bytes[8];
    if (!Raw(bytes, sizeof(bytes))) return false;
    *value = 0;
    for (std::uint8_t byte : bytes) *value = (*value << 8) | byte;
    return true;
  }
  bool I64(std::int64_t* value) {
    std::uint64_t encoded = 0;
    if (!U64(&encoded)) return false;
    *value = static_cast<std::int64_t>(encoded ^ (std::uint64_t{1} << 63));
    return true;
  }
  bool Raw(std::uint8_t* output, std::size_t size) {
    if (!valid_ || size > size_ - pos_) return Invalid();
    std::memcpy(output, data_ + pos_, size);
    pos_ += size;
    return true;
  }
  bool LP(std::uint8_t const** data, std::uint32_t* size) {
    if (!U32(size) || *size > kMaxBlobBytes || *size > size_ - pos_) return Invalid();
    *data = data_ + pos_;
    pos_ += *size;
    return true;
  }
  bool LP(Bytes* value) {
    const std::uint8_t* data = nullptr;
    std::uint32_t size = 0;
    if (!LP(&data, &size)) return false;
    value->assign(data, data + size);
    return true;
  }
  bool LP(std::string* value) {
    const std::uint8_t* data = nullptr;
    std::uint32_t size = 0;
    if (!LP(&data, &size)) return false;
    value->assign(reinterpret_cast<const char*>(data), size);
    return true;
  }
  bool Id(Id128* value) { return Raw(value->data(), value->size()); }
  bool DigestValue(Digest* value) { return Raw(value->data(), value->size()); }
  bool Ttl(TtlClass* value) {
    std::uint8_t encoded = 0;
    if (!U8(&encoded)) return false;
    if (encoded > static_cast<std::uint8_t>(TtlClass::k1h)) return Invalid();
    *value = static_cast<TtlClass>(encoded);
    return true;
  }
  bool Count(std::uint32_t* value) {
    return U32(value) && *value <= kMaxCollectionItems ? true : Invalid();
  }
  bool End() const { return valid_ && pos_ == size_; }
  bool valid() const { return valid_; }
  bool Invalid() {
    valid_ = false;
    return false;
  }

 private:
  const std::uint8_t* data_;
  std::size_t size_;
  std::size_t pos_ = 0;
  bool valid_ = true;
};

bool ReadFamily(Reader* reader, FamilyKey* family) {
  return reader->LP(&family->scope_id) && reader->LP(&family->cache_domain_id) &&
         reader->LP(&family->family_root_hash);
}

void WriteFamily(Writer* writer, const FamilyKey& family) {
  writer->LP(family.scope_id);
  writer->LP(family.cache_domain_id);
  writer->LP(family.family_root_hash);
}

bool HasPrefix(const Bytes& encoded, std::uint8_t prefix) {
  return !encoded.empty() && encoded.front() == prefix;
}

bool BeginValue(Reader* reader, std::string* error) {
  std::uint32_t version = 0;
  if (!reader->U32(&version)) return Fail(error, "missing record schema version");
  if (version != kRecordSchemaVersion) return Fail(error, "unsupported record schema version");
  return true;
}

bool EndValue(const Reader& reader, std::string* error) {
  if (!reader.valid()) return Fail(error, "malformed or truncated record");
  if (!reader.End()) return Fail(error, "trailing record bytes");
  return true;
}

void WriteReceipt(Writer* w, const CommitReceiptRecord& r) {
  w->U32(r.outcome);
  w->Bool(r.logical_commit_applied);
  w->Bool(r.billing_eligible_for_new_cycle);
  w->U64(r.root_generation);
  w->U64(r.observed_current_generation);
  w->U64(r.accepted_at_ms);
  w->U64(r.apply_index);
  w->Ttl(r.locked_ttl);
  w->Id(r.lease_id);
  w->I64(r.lease_expire_at_ms);
  w->U32(r.new_node_count);
  w->DigestValue(r.path_digest);
  w->DigestValue(r.receipt_digest);
}

bool ReadReceipt(Reader* r, CommitReceiptRecord* out) {
  return r->U32(&out->outcome) && r->Bool(&out->logical_commit_applied) &&
         r->Bool(&out->billing_eligible_for_new_cycle) && r->U64(&out->root_generation) &&
         r->U64(&out->observed_current_generation) && r->U64(&out->accepted_at_ms) &&
         r->U64(&out->apply_index) && r->Ttl(&out->locked_ttl) && r->Id(&out->lease_id) &&
         r->I64(&out->lease_expire_at_ms) && r->U32(&out->new_node_count) &&
         r->DigestValue(&out->path_digest) && r->DigestValue(&out->receipt_digest);
}

void WriteManifest(Writer* w, const std::vector<CheckpointManifestEntry>& manifest) {
  w->Count(manifest.size());
  for (const auto& entry : manifest) {
    w->LP(entry.path);
    w->U64(entry.size_bytes);
    w->DigestValue(entry.sha256);
  }
}

bool ReadManifest(Reader* r, std::vector<CheckpointManifestEntry>* manifest) {
  std::uint32_t count = 0;
  if (!r->Count(&count)) return false;
  manifest->clear();
  manifest->reserve(count);
  for (std::uint32_t i = 0; i < count; ++i) {
    CheckpointManifestEntry entry;
    if (!r->LP(&entry.path) || !r->U64(&entry.size_bytes) ||
        !r->DigestValue(&entry.sha256)) return false;
    manifest->push_back(std::move(entry));
  }
  return true;
}

void WriteNodeRef(Writer* w, const NodeRefRecord& node) {
  w->Id(node.node_id);
  w->Id(node.node_incarnation);
  w->LP(node.page_hash);
  w->U32(node.depth);
}

void WritePath(Writer* w, const PathEvidenceRecord& path, bool complete) {
  w->Count(path.pages.size());
  for (const auto& page : path.pages) {
    w->LP(page.page_hash);
    w->U32(page.depth);
    if (complete) w->LP(page.physical_evidence_digest);
  }
  w->Bool(path.has_expected_tip);
  if (path.has_expected_tip) WriteNodeRef(w, path.expected_tip);
}

std::optional<Digest> DomainDigest(const char* domain, const Bytes& body) {
  if (body.empty()) return std::nullopt;
  Writer w;
  w.LP(reinterpret_cast<const std::uint8_t*>(domain), std::strlen(domain));
  w.LP(body);
  const Bytes encoded = w.Finish();
  if (encoded.empty()) return std::nullopt;
  return Sha256(encoded);
}

constexpr std::uint32_t kSha256Initial[8] = {
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
};

constexpr std::uint32_t kSha256Round[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
    0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

std::uint32_t RotateRight(std::uint32_t value, unsigned bits) {
  return (value >> bits) | (value << (32 - bits));
}

void Sha256Transform(std::uint32_t state[8], const std::uint8_t block[64]) {
  std::uint32_t words[64];
  for (int i = 0; i < 16; ++i) {
    words[i] = (static_cast<std::uint32_t>(block[i * 4]) << 24) |
               (static_cast<std::uint32_t>(block[i * 4 + 1]) << 16) |
               (static_cast<std::uint32_t>(block[i * 4 + 2]) << 8) |
               static_cast<std::uint32_t>(block[i * 4 + 3]);
  }
  for (int i = 16; i < 64; ++i) {
    const std::uint32_t s0 = RotateRight(words[i - 15], 7) ^
                             RotateRight(words[i - 15], 18) ^ (words[i - 15] >> 3);
    const std::uint32_t s1 = RotateRight(words[i - 2], 17) ^
                             RotateRight(words[i - 2], 19) ^ (words[i - 2] >> 10);
    words[i] = words[i - 16] + s0 + words[i - 7] + s1;
  }
  std::uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
  std::uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
  for (int i = 0; i < 64; ++i) {
    const std::uint32_t s1 = RotateRight(e, 6) ^ RotateRight(e, 11) ^ RotateRight(e, 25);
    const std::uint32_t choice = (e & f) ^ (~e & g);
    const std::uint32_t t1 = h + s1 + choice + kSha256Round[i] + words[i];
    const std::uint32_t s0 = RotateRight(a, 2) ^ RotateRight(a, 13) ^ RotateRight(a, 22);
    const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
    const std::uint32_t t2 = s0 + majority;
    h = g; g = f; f = e; e = d + t1;
    d = c; c = b; b = a; a = t1 + t2;
  }
  state[0] += a; state[1] += b; state[2] += c; state[3] += d;
  state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

}  // namespace

Digest Sha256(const std::uint8_t* data, std::size_t size) {
  std::uint32_t state[8];
  std::copy(std::begin(kSha256Initial), std::end(kSha256Initial), state);
  std::size_t offset = 0;
  while (size - offset >= 64) {
    Sha256Transform(state, data + offset);
    offset += 64;
  }
  std::uint8_t tail[128] = {};
  const std::size_t remaining = size - offset;
  if (remaining != 0) std::memcpy(tail, data + offset, remaining);
  tail[remaining] = 0x80;
  const std::size_t tail_size = remaining < 56 ? 64 : 128;
  const std::uint64_t bit_size = static_cast<std::uint64_t>(size) * 8;
  for (int i = 0; i < 8; ++i) {
    tail[tail_size - 1 - i] = static_cast<std::uint8_t>(bit_size >> (i * 8));
  }
  Sha256Transform(state, tail);
  if (tail_size == 128) Sha256Transform(state, tail + 64);
  Digest digest{};
  for (int i = 0; i < 8; ++i) {
    for (int j = 0; j < 4; ++j) {
      digest[i * 4 + j] = static_cast<std::uint8_t>(state[i] >> (24 - j * 8));
    }
  }
  return digest;
}

Digest Sha256(const Bytes& data) { return Sha256(data.data(), data.size()); }

std::string HexDigest(const Digest& digest) {
  std::ostringstream out;
  out << std::hex << std::setfill('0');
  for (std::uint8_t byte : digest) out << std::setw(2) << static_cast<unsigned>(byte);
  return out.str();
}

std::optional<Digest> ComputeFamilyId(const FamilyKey& family) {
  return DomainDigest("cyclestore.family_id.v1", EncodeFamilyKey(family));
}

std::optional<Digest> ComputeNodePathDigest(const Digest& parent_path_digest,
                                            const Bytes& page_hash) {
  static const std::string domain = "cyclestore.node_path.v1";
  Writer w;
  w.Raw(reinterpret_cast<const std::uint8_t*>(domain.data()), domain.size());
  w.DigestValue(parent_path_digest);
  w.LP(page_hash);
  const Bytes encoded = w.Finish();
  if (encoded.empty()) return std::nullopt;
  return Sha256(encoded);
}

Bytes EncodeFamilyKey(const FamilyKey& family) {
  Writer w;
  WriteFamily(&w, family);
  return w.Finish();
}

bool DecodeFamilyKey(const Bytes& encoded, FamilyKey* family, std::string* error) {
  Reader r(encoded);
  if (!ReadFamily(&r, family)) return Fail(error, "malformed family key");
  if (!r.End()) return Fail(error, "trailing family key bytes");
  return true;
}

Bytes EncodeShardMetaKey() { return Bytes{'S'}; }
Bytes EncodeCheckpointLatestKey() { return Bytes{'C', 'L', 'A', 'T', 'E', 'S', 'T'}; }

Bytes EncodeCheckpointKey(std::uint64_t snapshot_index) {
  Writer w; w.U8('C'); w.U64(snapshot_index); return w.Finish();
}

Bytes EncodeFamilyFenceKey(const FamilyKey& family) {
  Writer w; w.U8('F'); WriteFamily(&w, family); return w.Finish();
}
Bytes EncodeNodeRecordKey(const NodeRecordKey& key) {
  Writer w; w.U8('N'); WriteFamily(&w, key.family); w.Id(key.node_id); return w.Finish();
}
Bytes EncodeNodeUniqueKey(const NodeUniqueKey& key) {
  Writer w; w.U8('U'); WriteFamily(&w, key.family); w.LP(key.page_hash); return w.Finish();
}
Bytes EncodeLeaseRecordKey(const LeaseRecordKey& key) {
  Writer w; w.U8('L'); WriteFamily(&w, key.family); w.Id(key.lease_id); return w.Finish();
}
Bytes EncodeOperationRecordKey(const OperationRecordKey& key) {
  Writer w; w.U8('O'); WriteFamily(&w, key.family); w.LP(key.operation_id); return w.Finish();
}
Bytes EncodeExpiryIndexKey(const ExpiryIndexKey& key) {
  Writer w; w.U8('X'); w.I64(key.gc_at_ms); w.U8(static_cast<std::uint8_t>(key.type));
  WriteFamily(&w, key.family); w.LP(key.object_key); w.Id(key.incarnation); return w.Finish();
}
Bytes EncodeEvidenceCapabilityKey(const EvidenceCapabilityKey& key) {
  Writer w; w.U8('V'); WriteFamily(&w, key.family);
  w.DigestValue(key.canonical_path_digest); return w.Finish();
}

bool DecodeCheckpointKey(const Bytes& encoded, std::uint64_t* snapshot_index, std::string* error) {
  if (!HasPrefix(encoded, 'C') || encoded.size() != 9) return Fail(error, "invalid checkpoint key");
  Reader r(encoded); std::uint8_t prefix = 0;
  if (!r.U8(&prefix) || !r.U64(snapshot_index) || !r.End()) return Fail(error, "invalid checkpoint key");
  return true;
}
bool DecodeFamilyFenceKey(const Bytes& encoded, FamilyKey* family, std::string* error) {
  if (!HasPrefix(encoded, 'F')) return Fail(error, "invalid family key prefix");
  Reader r(encoded); std::uint8_t prefix = 0;
  if (!r.U8(&prefix) || !ReadFamily(&r, family) || !r.End()) return Fail(error, "malformed family fence key");
  return true;
}
bool DecodeNodeRecordKey(const Bytes& encoded, NodeRecordKey* key, std::string* error) {
  if (!HasPrefix(encoded, 'N')) return Fail(error, "invalid node key prefix");
  Reader r(encoded); std::uint8_t prefix = 0;
  if (!r.U8(&prefix) || !ReadFamily(&r, &key->family) || !r.Id(&key->node_id) || !r.End())
    return Fail(error, "malformed node key");
  return true;
}
bool DecodeNodeUniqueKey(const Bytes& encoded, NodeUniqueKey* key, std::string* error) {
  if (!HasPrefix(encoded, 'U')) return Fail(error, "invalid node unique key prefix");
  Reader r(encoded); std::uint8_t prefix = 0;
  if (!r.U8(&prefix) || !ReadFamily(&r, &key->family) || !r.LP(&key->page_hash) || !r.End())
    return Fail(error, "malformed node unique key");
  return true;
}
bool DecodeLeaseRecordKey(const Bytes& encoded, LeaseRecordKey* key, std::string* error) {
  if (!HasPrefix(encoded, 'L')) return Fail(error, "invalid lease key prefix");
  Reader r(encoded); std::uint8_t prefix = 0;
  if (!r.U8(&prefix) || !ReadFamily(&r, &key->family) || !r.Id(&key->lease_id) || !r.End())
    return Fail(error, "malformed lease key");
  return true;
}
bool DecodeOperationRecordKey(const Bytes& encoded, OperationRecordKey* key, std::string* error) {
  if (!HasPrefix(encoded, 'O')) return Fail(error, "invalid operation key prefix");
  Reader r(encoded); std::uint8_t prefix = 0;
  if (!r.U8(&prefix) || !ReadFamily(&r, &key->family) || !r.LP(&key->operation_id) || !r.End())
    return Fail(error, "malformed operation key");
  return true;
}
bool DecodeExpiryIndexKey(const Bytes& encoded, ExpiryIndexKey* key, std::string* error) {
  if (!HasPrefix(encoded, 'X')) return Fail(error, "invalid expiry key prefix");
  Reader r(encoded); std::uint8_t prefix = 0; std::uint8_t type = 0;
  if (!r.U8(&prefix) || !r.I64(&key->gc_at_ms) || !r.U8(&type) || type < 1 || type > 4 ||
      !ReadFamily(&r, &key->family) || !r.LP(&key->object_key) || !r.Id(&key->incarnation) || !r.End())
    return Fail(error, "malformed expiry key");
  key->type = static_cast<ExpiryType>(type);
  return true;
}
bool DecodeEvidenceCapabilityKey(const Bytes& encoded, EvidenceCapabilityKey* key,
                                 std::string* error) {
  if (!HasPrefix(encoded, 'V')) return Fail(error, "invalid capability key prefix");
  Reader r(encoded); std::uint8_t prefix = 0;
  if (!r.U8(&prefix) || !ReadFamily(&r, &key->family) ||
      !r.DigestValue(&key->canonical_path_digest) || !r.End())
    return Fail(error, "malformed evidence capability key");
  return true;
}

Bytes EncodeShardMeta(const ShardMeta& r) {
  Writer w; w.U32(kRecordSchemaVersion); w.U64(r.last_applied_index); w.U64(r.last_applied_term);
  w.U64(r.data_epoch); w.I64(r.last_accepted_wall_time_ms); w.U64(r.next_command_ordinal);
  w.U64(r.next_node_ordinal); w.U64(r.next_lease_ordinal); w.U8(static_cast<std::uint8_t>(r.recovery_state));
  return w.Finish();
}
bool DecodeShardMeta(const Bytes& encoded, ShardMeta* out, std::string* error) {
  Reader r(encoded); if (!BeginValue(&r, error)) return false; std::uint8_t state = 0;
  if (!r.U64(&out->last_applied_index) || !r.U64(&out->last_applied_term) || !r.U64(&out->data_epoch) ||
      !r.I64(&out->last_accepted_wall_time_ms) || !r.U64(&out->next_command_ordinal) ||
      !r.U64(&out->next_node_ordinal) || !r.U64(&out->next_lease_ordinal) || !r.U8(&state) || state > 2)
    return Fail(error, "malformed shard meta");
  out->recovery_state = static_cast<RecoveryState>(state); return EndValue(r, error);
}

Bytes EncodeCheckpoint(const Checkpoint& r) {
  Writer w; w.U32(kRecordSchemaVersion); w.U64(r.shard_id); w.U64(r.data_epoch);
  w.U64(r.last_included_index); w.U64(r.last_included_term); w.I64(r.last_accepted_wall_time_ms);
  WriteManifest(&w, r.manifest); w.U64(r.graph_highwater); w.U64(r.lease_highwater);
  w.U64(r.fence_highwater); w.U64(r.token_highwater); w.U64(r.receipt_highwater);
  w.I64(r.prune_highwater_ms); w.DigestValue(r.index_rebuild_digest); return w.Finish();
}
bool DecodeCheckpoint(const Bytes& encoded, Checkpoint* out, std::string* error) {
  Reader r(encoded); if (!BeginValue(&r, error)) return false;
  if (!r.U64(&out->shard_id) || !r.U64(&out->data_epoch) || !r.U64(&out->last_included_index) ||
      !r.U64(&out->last_included_term) || !r.I64(&out->last_accepted_wall_time_ms) ||
      !ReadManifest(&r, &out->manifest) || !r.U64(&out->graph_highwater) ||
      !r.U64(&out->lease_highwater) || !r.U64(&out->fence_highwater) ||
      !r.U64(&out->token_highwater) || !r.U64(&out->receipt_highwater) ||
      !r.I64(&out->prune_highwater_ms) || !r.DigestValue(&out->index_rebuild_digest))
    return Fail(error, "malformed checkpoint");
  return EndValue(r, error);
}

Bytes EncodeFamilyFence(const FamilyFence& r) {
  Writer w; w.U32(kRecordSchemaVersion); w.U64(r.data_epoch); w.U64(r.family_incarnation);
  w.U64(r.current_root_generation); w.U64(r.highest_generation); w.Ttl(r.current_root_locked_ttl);
  w.U64(r.current_root_locked_ttl_ms); w.I64(r.root_expire_at_highwater_ms); w.U64(r.last_commit_seq);
  w.I64(r.last_accepted_wall_time_ms); w.I64(r.max_issued_commit_not_after_ms);
  w.I64(r.token_barrier_highwater_ms); w.I64(r.receipt_barrier_highwater_ms);
  w.I64(r.lease_barrier_highwater_ms); w.I64(r.prune_barrier_highwater_ms); w.I64(r.final_fence_gc_at_ms);
  return w.Finish();
}
bool DecodeFamilyFence(const Bytes& encoded, FamilyFence* out, std::string* error) {
  Reader r(encoded); if (!BeginValue(&r, error)) return false;
  if (!r.U64(&out->data_epoch) || !r.U64(&out->family_incarnation) ||
      !r.U64(&out->current_root_generation) || !r.U64(&out->highest_generation) ||
      !r.Ttl(&out->current_root_locked_ttl) || !r.U64(&out->current_root_locked_ttl_ms) ||
      !r.I64(&out->root_expire_at_highwater_ms) || !r.U64(&out->last_commit_seq) ||
      !r.I64(&out->last_accepted_wall_time_ms) || !r.I64(&out->max_issued_commit_not_after_ms) ||
      !r.I64(&out->token_barrier_highwater_ms) || !r.I64(&out->receipt_barrier_highwater_ms) ||
      !r.I64(&out->lease_barrier_highwater_ms) || !r.I64(&out->prune_barrier_highwater_ms) ||
      !r.I64(&out->final_fence_gc_at_ms)) return Fail(error, "malformed family fence");
  return EndValue(r, error);
}

Bytes EncodeNodeRecord(const NodeRecord& r) {
  Writer w; w.U32(kRecordSchemaVersion); w.Id(r.node_incarnation); w.LP(r.page_hash);
  w.Id(r.parent_node_id); w.Id(r.parent_incarnation); w.U32(r.depth); w.DigestValue(r.family_id);
  w.U64(r.child_count); w.U64(r.birth_apply_index); w.U64(r.birth_data_epoch);
  w.U64(r.birth_family_incarnation); w.U32(r.birth_command_ordinal); w.DigestValue(r.path_digest);
  w.U8(r.prune_state); w.I64(r.node_gc_at_ms); return w.Finish();
}
bool DecodeNodeRecord(const Bytes& encoded, NodeRecord* out, std::string* error) {
  Reader r(encoded); if (!BeginValue(&r, error)) return false;
  if (!r.Id(&out->node_incarnation) || !r.LP(&out->page_hash) || !r.Id(&out->parent_node_id) ||
      !r.Id(&out->parent_incarnation) || !r.U32(&out->depth) || !r.DigestValue(&out->family_id) ||
      !r.U64(&out->child_count) || !r.U64(&out->birth_apply_index) || !r.U64(&out->birth_data_epoch) ||
      !r.U64(&out->birth_family_incarnation) || !r.U32(&out->birth_command_ordinal) ||
      !r.DigestValue(&out->path_digest) || !r.U8(&out->prune_state) || !r.I64(&out->node_gc_at_ms))
    return Fail(error, "malformed node record");
  return EndValue(r, error);
}

Bytes EncodeNodeUniqueIndex(const NodeUniqueIndex& r) {
  Writer w; w.U32(kRecordSchemaVersion); w.Id(r.node_id); w.Id(r.node_incarnation);
  w.Id(r.parent_node_id); w.DigestValue(r.family_id); w.DigestValue(r.path_digest); return w.Finish();
}
bool DecodeNodeUniqueIndex(const Bytes& encoded, NodeUniqueIndex* out, std::string* error) {
  Reader r(encoded); if (!BeginValue(&r, error)) return false;
  if (!r.Id(&out->node_id) || !r.Id(&out->node_incarnation) || !r.Id(&out->parent_node_id) ||
      !r.DigestValue(&out->family_id) || !r.DigestValue(&out->path_digest))
    return Fail(error, "malformed node unique index");
  return EndValue(r, error);
}

Bytes EncodeLeaseRecord(const LeaseRecord& r) {
  Writer w; w.U32(kRecordSchemaVersion); w.U64(r.root_generation); w.Ttl(r.root_locked_ttl);
  w.U64(r.root_locked_ttl_ms); w.Id(r.tip_node_id); w.Id(r.tip_node_incarnation);
  w.DigestValue(r.path_digest); w.I64(r.expire_at_ms); w.I64(r.accepted_at_ms); w.U64(r.apply_index);
  w.I64(r.lease_gc_at_ms); return w.Finish();
}
bool DecodeLeaseRecord(const Bytes& encoded, LeaseRecord* out, std::string* error) {
  Reader r(encoded); if (!BeginValue(&r, error)) return false;
  if (!r.U64(&out->root_generation) || !r.Ttl(&out->root_locked_ttl) ||
      !r.U64(&out->root_locked_ttl_ms) || !r.Id(&out->tip_node_id) ||
      !r.Id(&out->tip_node_incarnation) || !r.DigestValue(&out->path_digest) ||
      !r.I64(&out->expire_at_ms) || !r.I64(&out->accepted_at_ms) || !r.U64(&out->apply_index) ||
      !r.I64(&out->lease_gc_at_ms)) return Fail(error, "malformed lease record");
  return EndValue(r, error);
}

Bytes EncodeOperationRecord(const OperationRecord& r) {
  Writer w; w.U32(kRecordSchemaVersion); w.U8(static_cast<std::uint8_t>(r.state));
  w.Ttl(r.requested_ttl); w.LP(r.canonical_lookup_token_payload); w.LP(r.token_auth); w.U32(r.auth_key_id);
  w.DigestValue(r.lookup_input_digest); w.DigestValue(r.commit_input_digest);
  w.Bool(r.has_final_receipt); if (r.has_final_receipt) WriteReceipt(&w, r.final_receipt);
  w.I64(r.receipt_final_state_at_ms); w.I64(r.receipt_gc_at_ms); w.U64(r.token_apply_index);
  w.Bool(r.token_expired); w.Bool(r.commit_input_semantic_v2);
  w.LP(r.issued_capability_encoding); w.LP(r.final_capability_encoding); return w.Finish();
}
bool DecodeOperationRecord(const Bytes& encoded, OperationRecord* out, std::string* error) {
  Reader r(encoded); if (!BeginValue(&r, error)) return false; std::uint8_t state = 0;
  if (!r.U8(&state) || (state != 1 && state != 2) || !r.Ttl(&out->requested_ttl) ||
      !r.LP(&out->canonical_lookup_token_payload) ||
      !r.LP(&out->token_auth) || !r.U32(&out->auth_key_id) || !r.DigestValue(&out->lookup_input_digest) ||
      !r.DigestValue(&out->commit_input_digest) || !r.Bool(&out->has_final_receipt))
    return Fail(error, "malformed operation record");
  out->commit_input_semantic_v2 = false;
  out->issued_capability_encoding.clear();
  out->final_capability_encoding.clear();
  out->state = static_cast<OperationState>(state);
  if (out->has_final_receipt && !ReadReceipt(&r, &out->final_receipt))
    return Fail(error, "malformed final receipt");
  if (!r.I64(&out->receipt_final_state_at_ms) || !r.I64(&out->receipt_gc_at_ms) ||
      !r.U64(&out->token_apply_index) || !r.Bool(&out->token_expired))
    return Fail(error, "malformed operation watermarks");
  if (out->state == OperationState::kFinal && !out->has_final_receipt)
    return Fail(error, "final operation missing receipt");
  if (out->state == OperationState::kTokenIssued && out->has_final_receipt)
    return Fail(error, "token operation has premature receipt");
  if (!r.End() && !r.Bool(&out->commit_input_semantic_v2))
    return Fail(error, "malformed operation input version");
  if (!r.End() && (!r.LP(&out->issued_capability_encoding) ||
                   !r.LP(&out->final_capability_encoding)))
    return Fail(error, "malformed operation capability history");
  EvidenceCapabilityRecord capability;
  if ((!out->issued_capability_encoding.empty() &&
       !DecodeEvidenceCapability(out->issued_capability_encoding, &capability, error)) ||
      (!out->final_capability_encoding.empty() &&
       !DecodeEvidenceCapability(out->final_capability_encoding, &capability, error)))
    return Fail(error, "malformed operation capability history");
  return EndValue(r, error);
}

Bytes EncodeExpiryIndex(const ExpiryIndex& r) {
  Writer w; w.U32(kRecordSchemaVersion); w.U64(r.generation); w.U64(r.data_epoch);
  w.I64(r.expected_gc_at_ms); w.U64(r.object_apply_index); return w.Finish();
}
bool DecodeExpiryIndex(const Bytes& encoded, ExpiryIndex* out, std::string* error) {
  Reader r(encoded); if (!BeginValue(&r, error)) return false;
  if (!r.U64(&out->generation) || !r.U64(&out->data_epoch) ||
      !r.I64(&out->expected_gc_at_ms) || !r.U64(&out->object_apply_index))
    return Fail(error, "malformed expiry index");
  return EndValue(r, error);
}

Bytes EncodeEvidenceCapability(const EvidenceCapabilityRecord& c) {
  Writer w; w.U32(kRecordSchemaVersion); w.U32(c.schema_version);
  WriteFamily(&w, c.family); w.U64(c.data_epoch); w.U64(c.family_incarnation);
  w.U64(c.root_generation); w.Ttl(c.root_locked_ttl); WriteNodeRef(&w, c.expected_tip);
  w.DigestValue(c.canonical_path_digest); w.DigestValue(c.complete_page_evidence_digest);
  w.U64(c.validated_apply_index); w.U32(c.page_count); return w.Finish();
}
bool SameEvidenceCapability(const EvidenceCapabilityRecord& left,
                            const EvidenceCapabilityRecord& right) {
  return left.schema_version == right.schema_version &&
         left.family.scope_id == right.family.scope_id &&
         left.family.cache_domain_id == right.family.cache_domain_id &&
         left.family.family_root_hash == right.family.family_root_hash &&
         left.data_epoch == right.data_epoch &&
         left.family_incarnation == right.family_incarnation &&
         left.root_generation == right.root_generation &&
         left.root_locked_ttl == right.root_locked_ttl &&
         left.expected_tip.node_id == right.expected_tip.node_id &&
         left.expected_tip.node_incarnation == right.expected_tip.node_incarnation &&
         left.expected_tip.page_hash == right.expected_tip.page_hash &&
         left.expected_tip.depth == right.expected_tip.depth &&
         left.canonical_path_digest == right.canonical_path_digest &&
         left.complete_page_evidence_digest == right.complete_page_evidence_digest &&
         left.validated_apply_index == right.validated_apply_index &&
         left.page_count == right.page_count;
}

bool DecodeEvidenceCapability(const Bytes& encoded, EvidenceCapabilityRecord* out,
                              std::string* error) {
  Reader r(encoded); if (!BeginValue(&r, error)) return false;
  if (!r.U32(&out->schema_version) || out->schema_version != 1 ||
      !ReadFamily(&r, &out->family) || !r.U64(&out->data_epoch) ||
      !r.U64(&out->family_incarnation) || !r.U64(&out->root_generation) ||
      !r.Ttl(&out->root_locked_ttl)) return Fail(error, "malformed evidence capability");
  out->expected_tip = NodeRefRecord{};
  if (!r.Id(&out->expected_tip.node_id) || !r.Id(&out->expected_tip.node_incarnation) ||
      !r.LP(&out->expected_tip.page_hash) || !r.U32(&out->expected_tip.depth) ||
      !r.DigestValue(&out->canonical_path_digest) ||
      !r.DigestValue(&out->complete_page_evidence_digest) ||
      !r.U64(&out->validated_apply_index) || !r.U32(&out->page_count) ||
      out->validated_apply_index == 0 || out->page_count == 0 ||
      out->expected_tip.depth + 1 != out->page_count)
    return Fail(error, "malformed evidence capability payload");
  return EndValue(r, error);
}

Bytes EncodeCanonicalPathEvidence(const PathEvidenceRecord& path) {
  Writer w; w.U32(kRecordSchemaVersion); WritePath(&w, path, false); return w.Finish();
}
Bytes EncodeCompletePageEvidence(const PathEvidenceRecord& path) {
  Writer w; w.U32(kRecordSchemaVersion); WritePath(&w, path, true); return w.Finish();
}
std::optional<Digest> ComputeCanonicalPathDigest(const PathEvidenceRecord& path) {
  return DomainDigest("cyclestore.canonical_path.v1", EncodeCanonicalPathEvidence(path));
}
std::optional<Digest> ComputeCompletePageEvidenceDigest(const PathEvidenceRecord& path) {
  return DomainDigest("cyclestore.complete_page_evidence.v1", EncodeCompletePageEvidence(path));
}
std::optional<Digest> ComputeLookupInputDigest(const FamilyKey& family,
                                               const std::string& operation_id,
                                               const PathEvidenceRecord& path,
                                               TtlClass requested_ttl) {
  const Bytes canonical_path = EncodeCanonicalPathEvidence(path);
  const Bytes complete_evidence = EncodeCompletePageEvidence(path);
  if (canonical_path.empty() || complete_evidence.empty()) return std::nullopt;
  Writer w; WriteFamily(&w, family); w.LP(operation_id);
  w.LP(canonical_path); w.LP(complete_evidence); w.Ttl(requested_ttl);
  return DomainDigest("cyclestore.lookup_input.v1", w.Finish());
}
std::optional<Digest> ComputeCommitInputDigest(const Bytes& canonical_lookup_token_payload,
                                               const PathEvidenceRecord& path,
                                               std::uint64_t prefill_completed_at_ms) {
  const Bytes canonical_path = EncodeCanonicalPathEvidence(path);
  const Bytes complete_evidence = EncodeCompletePageEvidence(path);
  if (canonical_path.empty() || complete_evidence.empty()) return std::nullopt;
  Writer w; w.LP(canonical_lookup_token_payload); w.LP(canonical_path);
  w.LP(complete_evidence); w.U64(prefill_completed_at_ms);
  return DomainDigest("cyclestore.commit_input.v1", w.Finish());
}
std::optional<Digest> ComputeLookupInputDigest(
    const FamilyKey& family, const std::string& operation_id,
    const Digest& canonical_path_digest, const Digest& complete_page_evidence_digest,
    TtlClass requested_ttl) {
  Writer w; WriteFamily(&w, family); w.LP(operation_id);
  w.DigestValue(canonical_path_digest); w.DigestValue(complete_page_evidence_digest);
  w.Ttl(requested_ttl);
  return DomainDigest("cyclestore.lookup_input.v2", w.Finish());
}
std::optional<Digest> ComputeCommitInputDigest(
    const Bytes& canonical_lookup_token_payload, const Digest& canonical_path_digest,
    const Digest& complete_page_evidence_digest, std::uint64_t prefill_completed_at_ms) {
  Writer w; w.LP(canonical_lookup_token_payload);
  w.DigestValue(canonical_path_digest); w.DigestValue(complete_page_evidence_digest);
  w.U64(prefill_completed_at_ms);
  return DomainDigest("cyclestore.commit_input.v2", w.Finish());
}

std::optional<Id128> DeriveNodeId(const FamilyKey& family, const BirthIdentity& birth,
                                  const Bytes& page_hash) {
  Writer w; WriteFamily(&w, family); w.U64(birth.data_epoch); w.U64(birth.family_incarnation);
  w.U64(birth.apply_index); w.U32(birth.command_ordinal); w.LP(page_hash);
  const std::optional<Digest> digest = DomainDigest("cyclestore.node_id.v1", w.Finish());
  if (!digest) return std::nullopt;
  Id128 id{}; std::copy_n(digest->begin(), id.size(), id.begin()); return id;
}
std::optional<Id128> DeriveNodeIncarnation(const FamilyKey& family, const BirthIdentity& birth,
                                           const Bytes& page_hash) {
  Writer w; WriteFamily(&w, family); w.U64(birth.data_epoch); w.U64(birth.family_incarnation);
  w.U64(birth.apply_index); w.U32(birth.command_ordinal); w.LP(page_hash);
  const std::optional<Digest> digest = DomainDigest("cyclestore.node_incarnation.v1", w.Finish());
  if (!digest) return std::nullopt;
  Id128 id{}; std::copy_n(digest->begin(), id.size(), id.begin()); return id;
}
std::optional<Id128> DeriveLeaseId(const FamilyKey& family, const BirthIdentity& birth,
                                   const Id128& tip_node_id, std::uint64_t lease_ordinal) {
  Writer w; WriteFamily(&w, family); w.U64(birth.data_epoch); w.U64(birth.family_incarnation);
  w.U64(birth.apply_index); w.U32(birth.command_ordinal); w.Id(tip_node_id); w.U64(lease_ordinal);
  const std::optional<Digest> digest = DomainDigest("cyclestore.lease_id.v1", w.Finish());
  if (!digest) return std::nullopt;
  Id128 id{}; std::copy_n(digest->begin(), id.size(), id.begin()); return id;
}

bool TryFinalFenceReset(FamilyFence* fence, const FinalFenceResetGuard& guard, std::string* error) {
  if (fence == nullptr) return Fail(error, "null family fence");
  const std::int64_t now = guard.authoritative_now_ms;
  if (fence->root_expire_at_highwater_ms > now) return Fail(error, "root still alive");
  if (now <= fence->max_issued_commit_not_after_ms || now <= fence->prune_barrier_highwater_ms ||
      now <= fence->token_barrier_highwater_ms || now <= fence->receipt_barrier_highwater_ms ||
      now <= fence->lease_barrier_highwater_ms || now < fence->final_fence_gc_at_ms)
    return Fail(error, "token, receipt, lease, prune, or fence barrier held");
  if (!guard.no_leases) return Fail(error, "leases remain");
  if (!guard.no_issued_tokens) return Fail(error, "issued tokens remain");
  if (!guard.no_final_receipts) return Fail(error, "final receipts remain");
  if (!guard.root_only_graph) return Fail(error, "non-root graph nodes remain");
  if (fence->family_incarnation == std::numeric_limits<std::uint64_t>::max())
    return Fail(error, "family incarnation exhausted");
  ++fence->family_incarnation;
  fence->current_root_generation = 0;
  fence->current_root_locked_ttl = TtlClass::kUnspecified;
  fence->current_root_locked_ttl_ms = 0;
  fence->root_expire_at_highwater_ms = 0;
  fence->last_commit_seq = 0;
  fence->max_issued_commit_not_after_ms = 0;
  fence->token_barrier_highwater_ms = 0;
  fence->receipt_barrier_highwater_ms = 0;
  fence->lease_barrier_highwater_ms = 0;
  fence->prune_barrier_highwater_ms = 0;
  fence->final_fence_gc_at_ms = 0;
  fence->last_accepted_wall_time_ms = std::max(fence->last_accepted_wall_time_ms, now);
  return true;
}

}  // namespace dfkv::cyclestore
