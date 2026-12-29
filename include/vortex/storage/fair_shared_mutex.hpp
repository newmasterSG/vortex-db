#pragma once
#include <atomic>
#include <shared_mutex>

namespace vortex::storage {
    // A std::shared_mutex that readers can't keep a writer out of.
    //
    // std::shared_mutex doesn't say who goes first. On Linux new readers may enter
    // while a writer waits, so with searches always running there is never a moment
    // without readers, and writes almost stop (about one per second when measured).
    //
    // Here new readers wait while a writer is in line. It only has to wait for the
    // readers already inside. Once it has the lock, waiting readers line up behind
    // it as usual, so they get their turn between two writes.
    //
    // Works with std::unique_lock and std::shared_lock. Not recursive: a thread that
    // already holds it, even as a reader, must not lock it again.
    class FairSharedMutex {
        public:
            void lock()
            {
                m_waitingWriters.fetch_add(1);
                m_mutex.lock();
                if (m_waitingWriters.fetch_sub(1) == 1)     // that was the last one in line
                    m_waitingWriters.notify_all();
            }
            void unlock() { m_mutex.unlock(); }

            void lock_shared()
            {
                // wait(n) sleeps while the value is still n; it may have changed to
                // another number of writers, so check again.
                for (int n = m_waitingWriters.load(); n > 0; n = m_waitingWriters.load())
                    m_waitingWriters.wait(n);
                m_mutex.lock_shared();
            }
            void unlock_shared() { m_mutex.unlock_shared(); }

        private:
            std::shared_mutex m_mutex;
            std::atomic<int>  m_waitingWriters {0};
    };
}
