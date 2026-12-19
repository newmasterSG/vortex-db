#pragma once
#include <string>

namespace vortex::storage {

    // Holds an exclusive OS lock on one file for as long as the object lives.
    // A second FileLock on the same file (in this or any other process) throws.
    // The OS releases the lock when the process exits, even after a crash, so a
    // crashed program never leaves the database locked forever.
    class FileLock {
    public:
        // Creates the file if it's missing, then locks it.
        explicit FileLock(const std::string& path);
        ~FileLock();

        // One owner only: no copies (two owners would both release it).
        // Moving hands the lock over and leaves the source empty.
        FileLock(const FileLock&) = delete;
        FileLock& operator=(const FileLock&) = delete;
        FileLock(FileLock&& other) noexcept;
        FileLock& operator=(FileLock&& other) noexcept;

        bool IsHeld() const { return m_handle != nullptr; }

    private:
        void Release();

        // Windows: the HANDLE. Linux: the file descriptor + 1 (so fd 0 isn't "empty").
        void* m_handle = nullptr;
    };
}
