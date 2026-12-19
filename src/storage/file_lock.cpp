#include "vortex/storage/file_lock.hpp"

#include <cstdint>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
    #define WIN32_LEAN_AND_MEAN
    #define NOMINMAX
    #include <windows.h>
#else
    #include <fcntl.h>      // open
    #include <sys/file.h>   // flock
    #include <unistd.h>     // close
#endif

namespace vortex::storage {

#ifdef _WIN32

    FileLock::FileLock(const std::string& path)
    {
        // Share mode 0: while this handle is open, nobody else can open the file.
        // On Windows that alone is the lock.
        HANDLE h = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, /*share*/ 0, nullptr,
                               OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            if (GetLastError() == ERROR_SHARING_VIOLATION)
                throw std::runtime_error("Database is in use by another process");
            throw std::runtime_error("FileLock: cannot open lock file");
        }
        m_handle = h;
    }

    void FileLock::Release()
    {
        if (m_handle) {
            CloseHandle(static_cast<HANDLE>(m_handle));
            m_handle = nullptr;
        }
    }

#else

    FileLock::FileLock(const std::string& path)
    {
        const int fd = ::open(path.c_str(), O_RDWR | O_CREAT, 0644);
        if (fd < 0)
            throw std::runtime_error("FileLock: cannot open lock file");

        // Opening doesn't block anyone on Linux, so lock explicitly.
        // LOCK_NB: fail at once instead of waiting for the other process.
        if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
            ::close(fd);
            throw std::runtime_error("Database is in use by another process");
        }
        m_handle = reinterpret_cast<void*>(static_cast<std::intptr_t>(fd) + 1);
    }

    void FileLock::Release()
    {
        if (m_handle) {
            const auto fd = static_cast<int>(reinterpret_cast<std::intptr_t>(m_handle) - 1);
            ::close(fd);    // closing the descriptor also releases the lock
            m_handle = nullptr;
        }
    }

#endif

    FileLock::~FileLock()
    {
        Release();
    }

    FileLock::FileLock(FileLock&& other) noexcept
        : m_handle(std::exchange(other.m_handle, nullptr))
    {}

    FileLock& FileLock::operator=(FileLock&& other) noexcept
    {
        if (this != &other) {
            Release();                                         // give up our own lock first
            m_handle = std::exchange(other.m_handle, nullptr);
        }
        return *this;
    }
}
