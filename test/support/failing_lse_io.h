// An lse::IoBackend over the real system calls whose writes fail with EIO
// while a test says so: the way tests fail a log store for good (any failed
// write does) at a chosen moment.
#ifndef DFKV_TEST_SUPPORT_FAILING_LSE_IO_H_
#define DFKV_TEST_SUPPORT_FAILING_LSE_IO_H_

#include <cerrno>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

#include "cache/lse_io.h"

namespace dfkv {

class FailingLseIo : public lse::IoBackend {
 public:
  // `fail` is asked on every write; true fails it. Empty: no write fails.
  void SetFail(std::function<bool()> fail) {
    std::lock_guard<std::mutex> lock(mu_);
    fail_ = std::move(fail);
  }
  // Every write fails while armed.
  void Arm(bool armed) {
    SetFail(armed ? std::function<bool()>([] { return true; })
                  : std::function<bool()>());
  }

  int Open(const std::string& path, int flags, mode_t mode) override {
    return sys_->Open(path, flags, mode);
  }
  int Close(int fd) override { return sys_->Close(fd); }
  ssize_t Pwritev(int fd, const struct iovec* iov, int n, off_t offset,
                  bool dsync) override {
    if (Failing()) {
      errno = EIO;
      return -1;
    }
    return sys_->Pwritev(fd, iov, n, offset, dsync);
  }
  ssize_t Pread(int fd, void* buf, size_t len, off_t offset) override {
    return sys_->Pread(fd, buf, len, offset);
  }
  int Fdatasync(int fd) override { return sys_->Fdatasync(fd); }
  int Fsync(int fd) override { return sys_->Fsync(fd); }
  int Fallocate(int fd, off_t offset, off_t len) override {
    return sys_->Fallocate(fd, offset, len);
  }
  int Ftruncate(int fd, off_t len) override { return sys_->Ftruncate(fd, len); }
  int Rename(const std::string& from, const std::string& to) override {
    return sys_->Rename(from, to);
  }
  int Mkdir(const std::string& path, mode_t mode) override {
    return sys_->Mkdir(path, mode);
  }
  int Unlink(const std::string& path) override { return sys_->Unlink(path); }

 private:
  bool Failing() {
    std::lock_guard<std::mutex> lock(mu_);
    return fail_ && fail_();
  }
  std::mutex mu_;
  std::function<bool()> fail_;
  std::unique_ptr<lse::IoBackend> sys_ = lse::MakeSystemIoBackend();
};

}  // namespace dfkv

#endif  // DFKV_TEST_SUPPORT_FAILING_LSE_IO_H_
