#pragma once

#include <string>
#include <vector>
#include "vector.hpp"

namespace vortex::core {

    // A condition on a vector's metadata, for filtered search:
    //
    //   Filter::And({ Filter::Gt("year", 2020), Filter::Eq("lang", "en") })
    //
    // Rules:
    //   - Numbers compare by value: int 2020 equals double 2020.0.
    //   - Strings compare with strings (Lt/Gt are alphabetical, by byte).
    //   - Bools only support Eq / Ne / In.
    //   - A missing field, or a value of a type that can't be compared, makes the
    //     condition false. That includes Ne: {"year": "abc"} is not "!= 2020",
    //     it's simply not comparable. Use Not(Eq(...)) to also match missing fields.
    //   - And({}) matches everything, Or({}) matches nothing.
    class Filter
    {
    public:
        // Matches every vector (the default: no filtering).
        Filter() = default;
        static Filter All() { return Filter{}; }

        static Filter Eq(std::string field, Value value);
        static Filter Ne(std::string field, Value value);
        static Filter Lt(std::string field, Value value);
        static Filter Le(std::string field, Value value);
        static Filter Gt(std::string field, Value value);
        static Filter Ge(std::string field, Value value);
        static Filter In(std::string field, std::vector<Value> values);   // equal to any of them
        static Filter Exists(std::string field);

        static Filter And(std::vector<Filter> filters);
        static Filter Or(std::vector<Filter> filters);
        static Filter Not(Filter filter);

        bool Matches(const Metadata& metadata) const;

        // True for All(): lets search skip the filter entirely.
        bool IsAll() const { return m_op == Op::All; }

    private:
        enum class Op { All, Eq, Ne, Lt, Le, Gt, Ge, In, Exists, And, Or, Not };

        Filter(Op op, std::string field, std::vector<Value> values, std::vector<Filter> children = {});

        Op                  m_op = Op::All;
        std::string         m_field;
        std::vector<Value>  m_values;      // one value for comparisons, several for In
        std::vector<Filter> m_children;    // And / Or / Not
    };
}
