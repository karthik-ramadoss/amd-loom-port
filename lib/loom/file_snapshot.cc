// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom/file_snapshot.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#else
#include <sys/stat.h>
#endif

namespace hrx::loom {
bool ReadFileSnapshot(FILE *file, FileSnapshot *snapshot) {
#ifdef _WIN32
  const int fd = _fileno(file);
  if (fd < 0)
    return false;
  HANDLE handle = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
  BY_HANDLE_FILE_INFORMATION identity{};
  FILE_BASIC_INFO times{};
  if (handle == INVALID_HANDLE_VALUE || GetFileType(handle) != FILE_TYPE_DISK ||
      !GetFileInformationByHandle(handle, &identity) ||
      (identity.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
      !GetFileInformationByHandleEx(handle, FileBasicInfo, &times,
                                    sizeof(times)))
    return false;
  *snapshot = {identity.dwVolumeSerialNumber,
               (uint64_t(identity.nFileIndexHigh) << 32) |
                   identity.nFileIndexLow,
               (uint64_t(identity.nFileSizeHigh) << 32) | identity.nFileSizeLow,
               {times.LastWriteTime.QuadPart, 0, times.ChangeTime.QuadPart, 0}};
#else
  struct stat info {};
  if (fstat(fileno(file), &info) || !S_ISREG(info.st_mode) || info.st_size < 0)
    return false;
#if defined(__APPLE__)
  const auto modified = info.st_mtimespec;
  const auto changed = info.st_ctimespec;
#else
  const auto modified = info.st_mtim;
  const auto changed = info.st_ctim;
#endif
  *snapshot = {
      uint64_t(info.st_dev),
      uint64_t(info.st_ino),
      uint64_t(info.st_size),
      {modified.tv_sec, modified.tv_nsec, changed.tv_sec, changed.tv_nsec}};
#endif
  return true;
}

} // namespace hrx::loom
