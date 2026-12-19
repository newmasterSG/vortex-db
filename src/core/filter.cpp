#include "vortex/core/filter.hpp"

#include <cmath>
#include <optional>
#include <utility>

namespace vortex::core {
    namespace {
        // How two values relate. Unequal = different, but with no order
        // (two different bools, or a NaN).
        enum class Cmp { Less, Equal, Greater, Unequal };

        std::optional<double> AsNumber(const Value& v)
        {
            if (const auto* i = std::get_if<std::int64_t>(&v)) return static_cast<double>(*i);
            if (const auto* d = std::get_if<double>(&v))       return *d;
            return std::nullopt;
        }

        template <typename T>
        Cmp Order(const T& a, const T& b)
        {
            if (a < b) return Cmp::Less;
            if (b < a) return Cmp::Greater;
            return Cmp::Equal;
        }

        // nullopt = these two values can't be compared at all (different kinds).
        std::optional<Cmp> Compare(const Value& a, const Value& b)
        {
            // Two ints: compare exactly (a double can't hold every int64).
            const auto* ia = std::get_if<std::int64_t>(&a);
            const auto* ib = std::get_if<std::int64_t>(&b);
            if (ia && ib) return Order(*ia, *ib);

            const auto na = AsNumber(a);
            const auto nb = AsNumber(b);
            if (na && nb) {
                if (std::isnan(*na) || std::isnan(*nb)) return Cmp::Unequal;
                return Order(*na, *nb);
            }

            const auto* sa = std::get_if<std::string>(&a);
            const auto* sb = std::get_if<std::string>(&b);
            if (sa && sb) return Order(*sa, *sb);

            const auto* ba = std::get_if<bool>(&a);
            const auto* bb = std::get_if<bool>(&b);
            if (ba && bb) return *ba == *bb ? Cmp::Equal : Cmp::Unequal;

            return std::nullopt;
        }
    }

    Filter::Filter(Op op, std::string field, std::vector<Value> values, std::vector<Filter> children)
        : m_op(op)
        , m_field(std::move(field))
        , m_values(std::move(values))
        , m_children(std::move(children))
    {}

    Filter Filter::Eq(std::string f, Value v) { return Filter(Op::Eq, std::move(f), {std::move(v)}); }
    Filter Filter::Ne(std::string f, Value v) { return Filter(Op::Ne, std::move(f), {std::move(v)}); }
    Filter Filter::Lt(std::string f, Value v) { return Filter(Op::Lt, std::move(f), {std::move(v)}); }
    Filter Filter::Le(std::string f, Value v) { return Filter(Op::Le, std::move(f), {std::move(v)}); }
    Filter Filter::Gt(std::string f, Value v) { return Filter(Op::Gt, std::move(f), {std::move(v)}); }
    Filter Filter::Ge(std::string f, Value v) { return Filter(Op::Ge, std::move(f), {std::move(v)}); }

    Filter Filter::In(std::string f, std::vector<Value> values)
    {
        return Filter(Op::In, std::move(f), std::move(values));
    }

    Filter Filter::Exists(std::string f) { return Filter(Op::Exists, std::move(f), {}); }

    Filter Filter::And(std::vector<Filter> filters) { return Filter(Op::And, {}, {}, std::move(filters)); }
    Filter Filter::Or(std::vector<Filter> filters)  { return Filter(Op::Or,  {}, {}, std::move(filters)); }
    Filter Filter::Not(Filter filter)
    {
        std::vector<Filter> one;
        one.push_back(std::move(filter));
        return Filter(Op::Not, {}, {}, std::move(one));
    }

    bool Filter::Matches(const Metadata& metadata) const
    {
        switch (m_op) {
            case Op::All: return true;

            case Op::And:
                for (const Filter& f : m_children)
                    if (!f.Matches(metadata)) return false;
                return true;

            case Op::Or:
                for (const Filter& f : m_children)
                    if (f.Matches(metadata)) return true;
                return false;

            case Op::Not:
                return !m_children.front().Matches(metadata);

            default:
                break;   // the field conditions below
        }

        const auto it = metadata.find(m_field);
        if (it == metadata.end())
            return false;                               // missing field: no condition holds
        if (m_op == Op::Exists)
            return true;

        const Value& actual = it->second;

        if (m_op == Op::In) {
            for (const Value& v : m_values) {
                const auto c = Compare(actual, v);
                if (c && *c == Cmp::Equal) return true;
            }
            return false;
        }

        const auto c = Compare(actual, m_values.front());
        if (!c)
            return false;                               // e.g. a string compared with a number

        const bool ordering = m_op == Op::Lt || m_op == Op::Le || m_op == Op::Gt || m_op == Op::Ge;
        if (ordering && std::holds_alternative<bool>(actual))
            return false;                               // bools have no order

        switch (m_op) {
            case Op::Eq: return *c == Cmp::Equal;
            case Op::Ne: return *c != Cmp::Equal;
            case Op::Lt: return *c == Cmp::Less;
            case Op::Le: return *c == Cmp::Less    || *c == Cmp::Equal;
            case Op::Gt: return *c == Cmp::Greater;
            case Op::Ge: return *c == Cmp::Greater || *c == Cmp::Equal;
            default:     return false;
        }
    }
}
