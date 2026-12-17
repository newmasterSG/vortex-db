#pragma once
#include <cstdint>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace vortex::storage::io {

    template <typename T>
    void writePod(std::ostream& out, const T& value)
    {
        static_assert(std::is_trivially_copyable_v<T>, "write requires a trivially copyable type");
        out.write(reinterpret_cast<const char*>(&value), sizeof(T));
        if (!out)
            throw std::runtime_error("binary_io: write failed");
    }

    template <typename T>
    T readPod(std::istream& in) 
    {
        static_assert(std::is_trivially_copyable_v<T>, "readPod requires a trivially copyable type");
        T value {};
        in.read(reinterpret_cast<char*>(&value), sizeof(T));
        if (!in) 
            throw std::runtime_error("binary_io: unexpected end of stream");

        return value;
    }

    // Bulk versions for contiguous arrays (e.g. vector<float>)
    template <typename T>
    void writeArray(std::ostream& out, const T* data, std::size_t count)
    {
        static_assert(std::is_trivially_copyable_v<T>);
        out.write(reinterpret_cast<const char*>(data), 
                    static_cast<std::streamsize>(count * sizeof(T)));
        if (!out)
            throw std::runtime_error("binary_io: write failed");
    }

    template <typename T>
    void readArray(std::istream& in, T* data, std::size_t count)
    {
        static_assert(std::is_trivially_copyable_v<T>);
        in.read(reinterpret_cast<char*>(data),
                static_cast<std::streamsize>(count * sizeof(T)));
        if (!in)
            throw std::runtime_error("binary_io: unexpected end of stream");
    }

    // Strings: [uint32 byte length][bytes], no terminator.
    // maxBytes guards both sides: we never write what we would refuse to read, and a
    // corrupt length in a file cannot make us allocate gigabytes.
    inline void writeString(std::ostream& out, const std::string& s, std::uint32_t maxBytes)
    {
        if (s.size() > maxBytes)
            throw std::length_error("binary_io: string too long");
        writePod(out, static_cast<std::uint32_t>(s.size()));
        writeArray(out, s.data(), s.size());
    }

    inline std::string readString(std::istream& in, std::uint32_t maxBytes)
    {
        const auto length = readPod<std::uint32_t>(in);
        if (length > maxBytes)
            throw std::runtime_error("binary_io: string length exceeds limit");

        std::string s(length, '\0');
        readArray(in, s.data(), s.size());
        return s;
    }
}