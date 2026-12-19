#pragma once

#include <string>

namespace vortex::storage {

    // Forces the file's contents from the OS cache onto the disk.
    // Throws std::runtime_error if the file can't be opened or flushed.
    void SyncFile(const std::string& path);
}