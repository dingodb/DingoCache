#include "raft_test_fsm.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <utility>

#include <braft/storage.h>
#include <braft/util.h>
#include <brpc/closure_guard.h>
#include <butil/logging.h>
#include <rocksdb/utilities/checkpoint.h>

#include "cyclestore/raft_node.h"

namespace dfkv {
namespace cyclestore {
namespace test {
namespace {

namespace fs = std::filesystem;

constexpr const char* kMetaHistory = "history";
constexpr const char* kMetaRecordCount = "record_count";
constexpr const char* kMetaBarrierCount = "barrier_count";
constexpr const char* kMetaAppliedIndex = "last_applied_index";
constexpr const char* kMetaAppliedTerm = "last_applied_term";

std::string encode_number(int64_t value) {
    return std::to_string(value);
}

std::string applied_summary(const RaftTestState& state) {
    return "history=" + state.history +
           ";records=" + std::to_string(state.record_count) +
           ";barriers=" + std::to_string(state.barrier_count) +
           ";last_applied_index=" +
           std::to_string(state.last_applied_index) +
           ";last_applied_term=" +
           std::to_string(state.last_applied_term);
}

}  // namespace

RaftTestState::RaftTestState()
    : record_count(0),
      barrier_count(0),
      last_applied_index(0),
      last_applied_term(0),
      snapshot_saves(0),
      snapshot_loads(0) {}

std::string RaftTestState::summary() const {
    return applied_summary(*this) +
           ";snapshot_saves=" + std::to_string(snapshot_saves) +
           ";snapshot_loads=" + std::to_string(snapshot_loads);
}

RaftTestFsm::RaftTestFsm(std::string db_path)
    : db_path_(std::move(db_path)) {}

RaftTestFsm::~RaftTestFsm() {
    std::lock_guard<std::mutex> lock(mutex_);
    close_database_locked();
}

int RaftTestFsm::open() {
    std::lock_guard<std::mutex> lock(mutex_);
    return open_database_locked();
}

RaftTestState RaftTestFsm::state() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return state_;
}

void RaftTestFsm::on_apply(braft::Iterator& iter) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (; iter.valid(); iter.next()) {
        braft::AsyncClosureGuard guard(iter.done());
        RaftClosure* completion = dynamic_cast<RaftClosure*>(iter.done());
        RaftCommandType type;
        butil::IOBuf payload;
        if (!decode_raft_command(iter.data(), &type, &payload)) {
            butil::Status status(EINVAL, "invalid S3 scaffold command");
            iter.set_error_and_rollback(1, &status);
            return;
        }

        if (iter.index() <= state_.last_applied_index) {
            if (iter.index() == state_.last_applied_index &&
                iter.term() != state_.last_applied_term) {
                butil::Status status(EIO, "persisted apply identity mismatch");
                iter.set_error_and_rollback(1, &status);
                return;
            }
            if (completion != nullptr) {
                std::string response = applied_summary(state_) +
                    ";idempotent_skip_index=" + std::to_string(iter.index());
                butil::IOBuf response_buf;
                response_buf.append(response);
                completion->complete_applied(iter.index(), iter.term(),
                                             response_buf);
            }
            LOG(INFO) << "CYCLE_APPLY_IDEMPOTENT_SKIP index=" << iter.index()
                      << " term=" << iter.term()
                      << " persisted_last_applied=" << state_.last_applied_index;
            continue;
        }

        RaftTestState next = state_;
        next.last_applied_index = iter.index();
        next.last_applied_term = iter.term();
        rocksdb::WriteBatch batch;
        const std::string command = payload.to_string();
        if (type == RaftCommandType::kApply) {
            next.history = next.history.empty()
                ? command : next.history + "," + command;
            ++next.record_count;
            batch.Put(handles_[2], "record-" + std::to_string(iter.index()),
                      command);
            batch.Put(handles_[1], kMetaHistory, next.history);
            batch.Put(handles_[1], kMetaRecordCount,
                      encode_number(next.record_count));
        } else {
            ++next.barrier_count;
            batch.Put(handles_[1], kMetaBarrierCount,
                      encode_number(next.barrier_count));
        }
        batch.Put(handles_[1], kMetaAppliedIndex,
                  encode_number(next.last_applied_index));
        batch.Put(handles_[1], kMetaAppliedTerm,
                  encode_number(next.last_applied_term));

        rocksdb::WriteOptions options;
        options.sync = true;
        const rocksdb::Status write_status = db_->Write(options, &batch);
        if (!write_status.ok()) {
            butil::Status status(EIO, "test FSM RocksDB write failed: %s",
                                  write_status.ToString().c_str());
            iter.set_error_and_rollback(1, &status);
            return;
        }
        state_ = next;
        std::string response = applied_summary(next);
        response += ";read_apply_index=" + std::to_string(iter.index());
        response += ";read_apply_term=" + std::to_string(iter.term());
        if (completion != nullptr) {
            butil::IOBuf response_buf;
            response_buf.append(response);
            completion->complete_applied(iter.index(), iter.term(),
                                         response_buf);
        }
        LOG(INFO) << "CYCLE_APPLY kind="
                  << (type == RaftCommandType::kApply ? "APPLY" : "READ_BARRIER")
                  << " index=" << iter.index() << " term=" << iter.term()
                  << " records=" << next.record_count
                  << " barriers=" << next.barrier_count;
    }
}

void RaftTestFsm::on_snapshot_save(braft::SnapshotWriter* writer,
                                    braft::Closure* done) {
    brpc::ClosureGuard guard(done);
    std::lock_guard<std::mutex> lock(mutex_);
    const fs::path snapshot_db = fs::path(writer->get_path()) / "db";
    std::error_code ec;
    rocksdb::Checkpoint* checkpoint = nullptr;
    rocksdb::Status status = rocksdb::Checkpoint::Create(db_.get(),
                                                          &checkpoint);
    if (!status.ok()) {
        done->status().set_error(EIO, "create checkpoint object: %s",
                                 status.ToString().c_str());
        return;
    }
    std::unique_ptr<rocksdb::Checkpoint> checkpoint_guard(checkpoint);
    status = checkpoint->CreateCheckpoint(snapshot_db.string());
    if (!status.ok()) {
        done->status().set_error(EIO, "create RocksDB checkpoint: %s",
                                 status.ToString().c_str());
        return;
    }

    std::vector<std::string> checkpoint_files;
    for (fs::recursive_directory_iterator it(snapshot_db, ec), end;
         !ec && it != end; it.increment(ec)) {
        if (!it->is_regular_file()) {
            continue;
        }
        const std::string rel = "db/" +
            fs::relative(it->path(), snapshot_db, ec).generic_string();
        if (ec || writer->add_file(rel) != 0) {
            done->status().set_error(EIO, "add checkpoint file %s",
                                     rel.c_str());
            return;
        }
        checkpoint_files.push_back(rel);
        LOG(INFO) << "CYCLE_SNAPSHOT_SAVE_FILE file=" << rel;
    }
    if (ec) {
        done->status().set_error(EIO, "enumerate RocksDB checkpoint");
        return;
    }

    const fs::path manifest = fs::path(writer->get_path()) /
                              "snapshot_manifest.txt";
    {
        std::ofstream output(manifest, std::ios::trunc);
        output << "format=cyclestore-s3-test-fsm-v1\n"
               << "column_families=default,meta,records\n"
               << "records=" << state_.record_count << "\n"
               << "barriers=" << state_.barrier_count << "\n"
               << "last_applied_index=" << state_.last_applied_index << "\n"
               << "last_applied_term=" << state_.last_applied_term << "\n"
               << "history=" << state_.history << "\n";
        for (const std::string& file : checkpoint_files) {
            output << "file=" << file << "\n";
        }
        if (!output.good()) {
            done->status().set_error(EIO, "write test snapshot manifest");
            return;
        }
    }
    if (writer->add_file("snapshot_manifest.txt") != 0) {
        done->status().set_error(EIO, "add test snapshot manifest");
        return;
    }
    ++state_.snapshot_saves;
    LOG(INFO) << "CYCLE_SNAPSHOT_SAVE path=" << writer->get_path()
              << " column_families=default,meta,records files="
              << (checkpoint_files.size() + 1)
              << " last_applied_index=" << state_.last_applied_index
              << " saves=" << state_.snapshot_saves;
}

int RaftTestFsm::on_snapshot_load(braft::SnapshotReader* reader) {
    std::lock_guard<std::mutex> lock(mutex_);
    LOG(INFO) << "CYCLE_SNAPSHOT_LOAD_BEGIN path=" << reader->get_path();
    std::vector<std::string> files;
    reader->list_files(&files);
    if (std::find(files.begin(), files.end(), "snapshot_manifest.txt") ==
            files.end() ||
        std::find(files.begin(), files.end(), "db/CURRENT") == files.end()) {
        LOG(ERROR) << "CYCLE_SNAPSHOT_LOAD_MISSING_MANIFEST_OR_DB";
        return -1;
    }
    for (const std::string& file : files) {
        LOG(INFO) << "CYCLE_SNAPSHOT_LOAD_FILE file=" << file;
    }

    const int64_t previous_saves = state_.snapshot_saves;
    const int64_t previous_loads = state_.snapshot_loads;
    close_database_locked();
    std::error_code ec;
    if (fs::exists(db_path_, ec)) {
        const auto nonce = std::chrono::steady_clock::now()
                               .time_since_epoch().count();
        const std::string backup = db_path_ + ".pre_snapshot." +
                                   std::to_string(nonce);
        fs::rename(db_path_, backup, ec);
        if (ec) {
            LOG(ERROR) << "CYCLE_SNAPSHOT_LOAD_BACKUP_FAILED error="
                       << ec.message();
            return -1;
        }
        LOG(INFO) << "CYCLE_SNAPSHOT_LOAD_BACKUP path=" << backup;
    }
    fs::create_directories(db_path_, ec);
    if (ec) {
        LOG(ERROR) << "CYCLE_SNAPSHOT_LOAD_MKDIR_FAILED error="
                   << ec.message();
        return -1;
    }
    fs::copy(fs::path(reader->get_path()) / "db", fs::path(db_path_),
             fs::copy_options::recursive | fs::copy_options::overwrite_existing,
             ec);
    if (ec) {
        LOG(ERROR) << "CYCLE_SNAPSHOT_LOAD_COPY_FAILED error=" << ec.message();
        return -1;
    }
    if (open_database_locked() != 0) {
        LOG(ERROR) << "CYCLE_SNAPSHOT_LOAD_OPEN_FAILED";
        return -1;
    }
    state_.snapshot_saves = previous_saves;
    state_.snapshot_loads = previous_loads + 1;
    LOG(INFO) << "CYCLE_SNAPSHOT_LOAD_DONE path=" << reader->get_path()
              << " last_applied_index=" << state_.last_applied_index
              << " records=" << state_.record_count
              << " loads=" << state_.snapshot_loads;
    return 0;
}

void RaftTestFsm::on_leader_start(int64_t term) {
    LOG(INFO) << "CYCLE_LEADER_START term=" << term;
}

void RaftTestFsm::on_leader_stop(const butil::Status& status) {
    LOG(INFO) << "CYCLE_LEADER_STOP status=" << status;
}

void RaftTestFsm::on_error(const braft::Error& error) {
    LOG(ERROR) << "CYCLE_RAFT_ERROR " << error;
}

void RaftTestFsm::on_shutdown() {
    LOG(INFO) << "CYCLE_FSM_SHUTDOWN";
}

void RaftTestFsm::close_database_locked() {
    if (db_ != nullptr) {
        for (rocksdb::ColumnFamilyHandle* handle : handles_) {
            db_->DestroyColumnFamilyHandle(handle);
        }
    }
    handles_.clear();
    db_.reset();
}

int RaftTestFsm::open_database_locked() {
    rocksdb::Options options;
    options.create_if_missing = true;
    options.create_missing_column_families = true;
    std::vector<rocksdb::ColumnFamilyDescriptor> descriptors = {
        {rocksdb::kDefaultColumnFamilyName, rocksdb::ColumnFamilyOptions()},
        {"meta", rocksdb::ColumnFamilyOptions()},
        {"records", rocksdb::ColumnFamilyOptions()},
    };
    std::vector<rocksdb::ColumnFamilyHandle*> handles;
    rocksdb::DB* db = nullptr;
    std::error_code ec;
    fs::create_directories(db_path_, ec);
    if (ec) {
        return EIO;
    }
    const rocksdb::Status status = rocksdb::DB::Open(
        options, db_path_, descriptors, &handles, &db);
    if (!status.ok()) {
        LOG(ERROR) << "CYCLE_ROCKSDB_OPEN_FAILED path=" << db_path_
                   << " error=" << status.ToString();
        return EIO;
    }
    db_.reset(db);
    handles_ = std::move(handles);
    return load_meta_locked();
}

int RaftTestFsm::load_meta_locked() {
    state_ = RaftTestState();
    try {
        rocksdb::ReadOptions options;
        auto read_string = [this, &options](const char* key,
                                            std::string* value) {
            const rocksdb::Status status = db_->Get(
                options, handles_[1], key, value);
            return status.ok() || status.IsNotFound();
        };
        std::string value;
        if (!read_string(kMetaHistory, &state_.history) ||
            !read_string(kMetaRecordCount, &value)) {
            return EIO;
        }
        if (!value.empty()) state_.record_count = std::stoll(value);
        value.clear();
        if (!read_string(kMetaBarrierCount, &value)) return EIO;
        if (!value.empty()) state_.barrier_count = std::stoll(value);
        value.clear();
        if (!read_string(kMetaAppliedIndex, &value)) return EIO;
        if (!value.empty()) state_.last_applied_index = std::stoll(value);
        value.clear();
        if (!read_string(kMetaAppliedTerm, &value)) return EIO;
        if (!value.empty()) state_.last_applied_term = std::stoll(value);
    } catch (const std::exception& e) {
        LOG(ERROR) << "CYCLE_ROCKSDB_META_INVALID error=" << e.what();
        return EIO;
    }
    LOG(INFO) << "CYCLE_ROCKSDB_OPEN path=" << db_path_
              << " " << state_.summary();
    return 0;
}

}  // namespace test
}  // namespace cyclestore
}  // namespace dfkv
