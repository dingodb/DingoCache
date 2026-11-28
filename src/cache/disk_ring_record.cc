#include "cache/disk_ring_record.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <limits>
#include <set>
#include <system_error>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "utils/crc32c.h"

namespace dfkv {
namespace {

namespace fs = std::filesystem;
constexpr size_t kHeaderBytes = 64;
constexpr size_t kMaxRecordBytes = 16ull << 20;
constexpr uint32_t kPassIncomplete = 1;

void Put32(uint32_t value, size_t at, std::string* out) {
  for (unsigned shift = 0; shift != 32; shift += 8)
    (*out)[at++] = static_cast<char>((value >> shift) & 0xff);
}
void Put64(uint64_t value, size_t at, std::string* out) {
  for (unsigned shift = 0; shift != 64; shift += 8)
    (*out)[at++] = static_cast<char>((value >> shift) & 0xff);
}
uint32_t Get32(const char* bytes, size_t at) {
  uint32_t value = 0;
  for (unsigned shift = 0; shift != 32; shift += 8)
    value |= static_cast<uint32_t>(
                 static_cast<unsigned char>(bytes[at++]))
             << shift;
  return value;
}
uint64_t Get64(const char* bytes, size_t at) {
  uint64_t value = 0;
  for (unsigned shift = 0; shift != 64; shift += 8)
    value |= static_cast<uint64_t>(
                 static_cast<unsigned char>(bytes[at++]))
             << shift;
  return value;
}

DiskRingRecord Invalid(std::string error) {
  DiskRingRecord record;
  record.present = true;
  record.error = std::move(error);
  return record;
}

bool ReadExactly(int fd, char* out, size_t size) {
  size_t done = 0;
  while (done < size) {
    const ssize_t n = ::read(fd, out + done, size - done);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    done += static_cast<size_t>(n);
  }
  return true;
}

bool WriteExactly(int fd, const char* data, size_t size) {
  size_t done = 0;
  while (done < size) {
    const ssize_t n = ::write(fd, data + done, size - done);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    done += static_cast<size_t>(n);
  }
  return true;
}

bool SyncDirectory(const std::string& dir, std::string* error) {
  const int fd =
      ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) {
    *error = "cannot open cache directory for fsync: " +
             std::string(std::strerror(errno));
    return false;
  }
  const bool ok = ::fsync(fd) == 0;
  const int saved = errno;
  const bool closed = ::close(fd) == 0;
  if (!ok || !closed) {
    *error = "cannot fsync cache directory: " +
             std::string(std::strerror(ok ? errno : saved));
    return false;
  }
  return true;
}

DiskRingRecord Decode(const std::string& bytes) {
  if (bytes.size() < kHeaderBytes + 4)
    return Invalid("truncated header");
  const char* data = bytes.data();
  if (std::memcmp(data, "DFKR", 4) != 0) return Invalid("bad magic");
  if (Get32(data, 4) != kDiskRingFormatVersion)
    return Invalid("unsupported format version");
  const uint32_t total = Get32(data, 8);
  if (total != bytes.size()) return Invalid("length mismatch");
  if (Get32(data, 56) != 0) return Invalid("nonzero reserved field");
  if (Get32(data, total - 4) != Crc32c(data, total - 4))
    return Invalid("checksum mismatch");

  DiskRingRecord record;
  record.present = true;
  record.weight = Get32(data, 12);
  record.epoch = Get64(data, 16);
  std::copy_n(data + 24, record.node_id.size(), record.node_id.begin());
  const uint32_t flags = Get32(data, 40);
  if ((flags & ~kPassIncomplete) != 0) return Invalid("unknown flags");
  record.pass_incomplete = (flags & kPassIncomplete) != 0;
  const uint32_t member_count = Get32(data, 44);
  record.slab_epoch = Get64(data, 48);
  if (record.weight == 0 || record.weight > 64 || record.epoch == 0 ||
      member_count == 0)
    return Invalid("invalid weight, epoch, or empty membership");

  size_t at = kHeaderBytes;
  std::set<std::string> unique;
  for (uint32_t i = 0; i < member_count; ++i) {
    if (at > total - 4 || total - 4 - at < 4)
      return Invalid("truncated member length");
    const uint32_t length = Get32(data, at);
    at += 4;
    if (length == 0 || at > total - 4 || length > total - 4 - at)
      return Invalid("truncated member");
    std::string member(data + at, length);
    at += length;
    if (member.find('\0') != std::string::npos || !unique.insert(member).second)
      return Invalid("invalid or duplicate member");
    record.members.push_back(std::move(member));
  }
  if (at != total - 4) return Invalid("trailing member bytes");
  record.valid = true;
  return record;
}

}  // namespace

DiskRingRecord DecodeDiskRingRecordBytes(const std::string& bytes) {
  return Decode(bytes);
}

bool IsDiskRingRecordName(const std::string& name) {
  return name == kDiskRingRecordName || name == kDiskRingTempName;
}

std::string DiskRingRecordPath(const std::string& dir) {
  return (fs::path(dir) / kDiskRingRecordName).string();
}

DiskRingRecord ReadDiskRingRecord(const std::string& dir) {
  const std::string path = DiskRingRecordPath(dir);
  struct stat st {};
  if (::lstat(path.c_str(), &st) != 0) {
    if (errno == ENOENT) return DiskRingRecord{};
    return Invalid("cannot inspect record: " +
                   std::string(std::strerror(errno)));
  }
  if (!S_ISREG(st.st_mode)) return Invalid("record is not a regular file");
  if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) > kMaxRecordBytes)
    return Invalid("record is too large");

  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0)
    return Invalid("cannot open record: " +
                   std::string(std::strerror(errno)));
  std::string bytes(static_cast<size_t>(st.st_size), '\0');
  const bool read_ok = ReadExactly(fd, bytes.data(), bytes.size());
  const int saved = errno;
  char extra;
  const ssize_t trailing = read_ok ? ::read(fd, &extra, 1) : -1;
  const bool close_ok = ::close(fd) == 0;
  if (!read_ok || trailing != 0 || !close_ok)
    return Invalid("cannot read complete record: " +
                   std::string(std::strerror(read_ok ? errno : saved)));
  return Decode(bytes);
}

bool WriteDiskRingRecord(const std::string& dir, const DiskRingRecord& record,
                         std::string* error) {
  if (record.members.empty() || record.weight == 0 || record.weight > 64 ||
      record.epoch == 0) {
    *error = "refusing to write an invalid ring record";
    return false;
  }
  size_t size = kHeaderBytes + 4;
  std::set<std::string> unique;
  for (const auto& member : record.members) {
    if (member.empty() || member.find('\0') != std::string::npos ||
        member.size() > std::numeric_limits<uint32_t>::max() ||
        !unique.insert(member).second) {
      *error = "refusing to write an invalid ring member";
      return false;
    }
    size += 4 + member.size();
  }
  if (size > kMaxRecordBytes || size > std::numeric_limits<uint32_t>::max()) {
    *error = "ring record is too large";
    return false;
  }

  std::string bytes(size, '\0');
  std::memcpy(bytes.data(), "DFKR", 4);
  Put32(kDiskRingFormatVersion, 4, &bytes);
  Put32(static_cast<uint32_t>(size), 8, &bytes);
  Put32(record.weight, 12, &bytes);
  Put64(record.epoch, 16, &bytes);
  std::copy(record.node_id.begin(), record.node_id.end(), bytes.begin() + 24);
  Put32(record.pass_incomplete ? kPassIncomplete : 0, 40, &bytes);
  Put32(static_cast<uint32_t>(record.members.size()), 44, &bytes);
  Put64(record.slab_epoch, 48, &bytes);
  size_t at = kHeaderBytes;
  for (const auto& member : record.members) {
    Put32(static_cast<uint32_t>(member.size()), at, &bytes);
    at += 4;
    std::memcpy(bytes.data() + at, member.data(), member.size());
    at += member.size();
  }
  Put32(Crc32c(bytes.data(), size - 4), size - 4, &bytes);

  const std::string path = DiskRingRecordPath(dir);
  const std::string tmp = (fs::path(dir) / kDiskRingTempName).string();
  const int fd = ::open(tmp.c_str(),
                        O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW,
                        0644);
  if (fd < 0) {
    *error = "cannot open " + tmp + ": " + std::strerror(errno);
    return false;
  }
  bool ok = WriteExactly(fd, bytes.data(), bytes.size());
  int saved = errno;
  if (::fsync(fd) != 0) {
    ok = false;
    saved = errno;
  }
  if (::close(fd) != 0) {
    ok = false;
    saved = errno;
  }
  if (ok && ::rename(tmp.c_str(), path.c_str()) != 0) {
    ok = false;
    saved = errno;
  }
  if (!ok) {
    *error = "cannot durably write " + path + ": " + std::strerror(saved);
    return false;
  }
  return SyncDirectory(dir, error);
}

bool NewDiskNodeId(DiskNodeId* id, std::string* error) {
  const int fd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    *error = "cannot open /dev/urandom: " + std::string(std::strerror(errno));
    return false;
  }
  const bool ok = ReadExactly(fd, reinterpret_cast<char*>(id->data()), id->size());
  const int saved = errno;
  const bool closed = ::close(fd) == 0;
  if (!ok || !closed) {
    *error = "cannot read a node instance id: " +
             std::string(std::strerror(ok ? errno : saved));
    return false;
  }
  return true;
}

std::string DiskNodeIdText(const DiskNodeId& id) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string text(id.size() * 2, '0');
  for (size_t i = 0; i < id.size(); ++i) {
    text[i * 2] = kHex[id[i] >> 4];
    text[i * 2 + 1] = kHex[id[i] & 0xf];
  }
  return text;
}

}  // namespace dfkv
