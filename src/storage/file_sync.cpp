#include "vortex/storage/file_sync.hpp"
#include <stdexcept>

#ifdef _WIN32
    #define WIN32_LEAN_AND_MEAN
    #define NOMINMAX
    #include <windows.h>
#else
    #include <fcntl.h>     // open
    #include <unistd.h>    // fsync, close
#endif

namespace vortex::storage {
    #ifdef _WIN32
        void SyncFile(const std::string& path) 
        {
            // Share everything: the file may still be open elsewhere in this process
            // (WalWriter keeps its stream open). FlushFileBuffers flushes the file's
            // cache as a whole, so bytes written through that other handle are included.
            HANDLE h = CreateFileA(path.c_str(), GENERIC_WRITE,
                 FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h == INVALID_HANDLE_VALUE)
                throw std::runtime_error("SyncFile: cannot open file");
            const BOOL ok = FlushFileBuffers(h);
            CloseHandle(h);
            if (!ok)
                throw std::runtime_error("SyncFile: flush failed");
        }
    #else
        void SyncFile(const std::string& path)
        {
            const int fd = ::open(path.c_str(), O_WRONLY);
            if (fd < 0)
                throw std::runtime_error("SyncFile: cannot open file");

            const int rc = ::fsync(fd);
            ::close(fd);
            if (rc != 0)
                throw std::runtime_error("SyncFile: flush failed");
        }
    #endif
}