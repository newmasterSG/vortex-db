#include <gtest/gtest.h>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include "vortex/storage/file_lock.hpp"

namespace fs = std::filesystem;
using vortex::storage::FileLock;

// A second FileLock in the same process is refused exactly like one from another
// process: on Windows by the share mode, on Linux because flock locks per open file.

class FileLockTest : public ::testing::Test {
protected:
    fs::path path;
    fs::path other;

    void SetUp() override {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        const std::string base = std::string("vortex_FileLockTest_") + info->name();
        path  = fs::temp_directory_path() / (base + ".lock");
        other = fs::temp_directory_path() / (base + "_other.lock");
        fs::remove(path);
        fs::remove(other);
    }

    void TearDown() override {
        fs::remove(path);
        fs::remove(other);
    }
};

TEST_F(FileLockTest, CreatesTheFileAndHoldsTheLock) {
    FileLock lock(path.string());
    EXPECT_TRUE(lock.IsHeld());
    EXPECT_TRUE(fs::exists(path));
}

TEST_F(FileLockTest, SecondLockOnTheSameFileThrows) {
    FileLock first(path.string());
    try {
        FileLock second(path.string());
        FAIL() << "second lock should have been refused";
    }
    catch (const std::runtime_error& e) {
        EXPECT_STREQ(e.what(), "Database is in use by another process");
    }
}

TEST_F(FileLockTest, ReleasedWhenDestroyed) {
    { FileLock first(path.string()); }
    EXPECT_NO_THROW(FileLock again(path.string()));
}

TEST_F(FileLockTest, AnExistingFileCanBeLocked) {
    { FileLock first(path.string()); }   // leaves the file behind, like after a crash
    ASSERT_TRUE(fs::exists(path));
    EXPECT_NO_THROW(FileLock again(path.string()));
}

TEST_F(FileLockTest, DifferentFilesDontBlockEachOther) {
    FileLock a(path.string());
    EXPECT_NO_THROW(FileLock b(other.string()));
}

TEST_F(FileLockTest, MoveHandsTheLockOver) {
    std::optional<FileLock> moved;
    {
        FileLock original(path.string());
        moved.emplace(std::move(original));
        EXPECT_FALSE(original.IsHeld());
        EXPECT_TRUE(moved->IsHeld());
    }   // the moved-from object is destroyed: the lock must still be held

    EXPECT_THROW(FileLock(path.string()), std::runtime_error);

    moved.reset();                       // the new owner releases it
    EXPECT_NO_THROW(FileLock(path.string()));
}

TEST_F(FileLockTest, MoveAssignReleasesTheOldLock) {
    FileLock a(path.string());
    FileLock b(other.string());

    a = std::move(b);                    // a gives up `path`, takes over `other`
    EXPECT_TRUE(a.IsHeld());
    EXPECT_FALSE(b.IsHeld());

    EXPECT_NO_THROW(FileLock(path.string()));         // free again
    EXPECT_THROW(FileLock(other.string()), std::runtime_error);   // now held by a
}

TEST_F(FileLockTest, LockingADirectoryThrows) {
    fs::create_directory(path);
    EXPECT_THROW(FileLock(path.string()), std::runtime_error);
    fs::remove(path);
}
