#pragma once

#include <vortex/core/collection.hpp>
#include <string>

namespace vortex::storage {
class CollectionStorage {
    private:
       static void EnsureStreamIsGood(const std::ios& stream);

    public:
        static void Save(
        const core::Collection& collection,
        const std::string& path
    );

    static core::Collection Load(
        const std:: string& path
    );
};
}
