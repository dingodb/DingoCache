// Durable placement history kept inside each cache directory (STO-36).
// The record is separate from every engine's data format; all engines ignore
// its two reserved names. Writes atomically replace the record and sync both
// the file and its directory before the disk may serve.
#ifndef DFKV_DISK_RING_RECORD_H_
#define DFKV_DISK_RING_RECORD_H_

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace dfkv {

inline constexpr const char* kDiskRingRecordName = ".dfkv-ring";
inline constexpr const char* kDiskRingTempName = ".dfkv-ring.tmp";
inline constexpr uint32_t kDiskRingFormatVersion = 1;
using DiskNodeId = std::array<uint8_t, 16>;

struct DiskRingRecord {
  bool present = false;
  bool valid = false;
  DiskNodeId node_id{};
  uint64_t epoch = 0;
  uint32_t weight = 0;
  bool pass_incomplete = false;
  uint64_t slab_epoch = 0;
  std::vector<std::string> members;
  std::string error;
};

bool IsDiskRingRecordName(const std::string& name);
std::string DiskRingRecordPath(const std::string& dir);
DiskRingRecord ReadDiskRingRecord(const std::string& dir);
// Strict parsing of one complete versioned record, with no pathname or IO.
DiskRingRecord DecodeDiskRingRecordBytes(const std::string& bytes);
bool WriteDiskRingRecord(const std::string& dir, const DiskRingRecord& record,
                         std::string* error);
bool NewDiskNodeId(DiskNodeId* id, std::string* error);
std::string DiskNodeIdText(const DiskNodeId& id);

}  // namespace dfkv

#endif  // DFKV_DISK_RING_RECORD_H_
