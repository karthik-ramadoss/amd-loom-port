// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_FILE_SNAPSHOT_H_
#define LOOM_PORT_LIB_LOOM_FILE_SNAPSHOT_H_

#include <array>
#include <cstdint>
#include <cstdio>

namespace hrx::loom {

struct FileSnapshot {
  uint64_t volume = 0, file_id = 0, size = 0;
  std::array<int64_t, 4> write_and_change_time{};

  bool operator==(const FileSnapshot &other) const {
    return volume == other.volume && file_id == other.file_id &&
           size == other.size &&
           write_and_change_time == other.write_and_change_time;
  }
};

// Retrieve metadata from the opened regular file without changing its offset.
bool ReadFileSnapshot(FILE *file, FileSnapshot *snapshot);

} // namespace hrx::loom
#endif
