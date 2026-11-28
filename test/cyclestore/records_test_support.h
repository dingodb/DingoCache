#pragma once

#include "cyclestore/records.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace dfkv::cyclestore::test {

class Suite {
 public:
  void Case(const char* name, const std::function<void()>& test) {
    const int failed_before = assertions_failed_;
    current_case_ = name;
    test();
    if (assertions_failed_ == failed_before) {
      ++pass_;
      std::printf("[PASS] %s\n", name);
    } else {
      ++fail_;
      std::printf("[FAIL] %s\n", name);
    }
  }

  bool Check(bool condition, const char* expression, const char* file, int line) {
    ++assertions_;
    if (condition) return true;
    ++assertions_failed_;
    std::printf("CHECK FAILED: %s (%s:%d, case=%s)\n", expression, file, line, current_case_);
    return false;
  }

  int Finish() const {
    std::printf("PASS=%d SKIP=0 FAIL=%d ASSERTIONS=%d\n", pass_, fail_, assertions_);
    return fail_ == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
  }

 private:
  int pass_ = 0;
  int fail_ = 0;
  int assertions_ = 0;
  int assertions_failed_ = 0;
  const char* current_case_ = "";
};

inline Suite suite;

inline Bytes BytesFromHex(const std::string& hex) {
  Bytes bytes;
  if (hex.size() % 2 != 0) return {};
  bytes.reserve(hex.size() / 2);
  for (std::size_t i = 0; i < hex.size(); i += 2) {
    const auto digit = [](char c) -> unsigned {
      if (c >= '0' && c <= '9') return static_cast<unsigned>(c - '0');
      if (c >= 'a' && c <= 'f') return static_cast<unsigned>(c - 'a' + 10);
      if (c >= 'A' && c <= 'F') return static_cast<unsigned>(c - 'A' + 10);
      std::abort();
    };
    bytes.push_back(static_cast<std::uint8_t>((digit(hex[i]) << 4) | digit(hex[i + 1])));
  }
  return bytes;
}

inline std::string TempPath(const char* label) {
  return std::string("dfkv-cyclestore-s2-") + label + "-" + std::to_string(::getpid()) + ".journal";
}

inline bool WriteBytes(const std::string& path, const Bytes& bytes) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  output.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  output.close();
  return static_cast<bool>(output);
}

inline bool FileExists(const std::string& path) {
  struct stat metadata {};
  return ::stat(path.c_str(), &metadata) == 0;
}

}  // namespace dfkv::cyclestore::test

#define CHECK(...) \
  do { ::dfkv::cyclestore::test::suite.Check(static_cast<bool>((__VA_ARGS__)), #__VA_ARGS__, __FILE__, __LINE__); } while (false)
#define REQUIRE(...) \
  do { if (!::dfkv::cyclestore::test::suite.Check(static_cast<bool>((__VA_ARGS__)), #__VA_ARGS__, __FILE__, __LINE__)) return; } while (false)
