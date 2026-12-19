#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include "vortex/core/filter.hpp"

using namespace vortex::core;

namespace {
    const Metadata kArticle{
        {"year",     Value{std::int64_t{2022}}},
        {"rating",   Value{4.5}},
        {"lang",     Value{std::string("en")}},
        {"featured", Value{true}},
    };
}

// ── Basics ──────────────────────────────────────────────────────────────────

TEST(FilterTest, DefaultMatchesEverything) {
    EXPECT_TRUE(Filter{}.IsAll());
    EXPECT_TRUE(Filter::All().Matches(kArticle));
    EXPECT_TRUE(Filter::All().Matches(Metadata{}));
}

TEST(FilterTest, ConditionsAreNotAll) {
    EXPECT_FALSE(Filter::Eq("year", std::int64_t{1}).IsAll());
    EXPECT_FALSE(Filter::And({}).IsAll());
}

// ── Numbers ─────────────────────────────────────────────────────────────────

TEST(FilterTest, IntComparisons) {
    EXPECT_TRUE (Filter::Eq("year", std::int64_t{2022}).Matches(kArticle));
    EXPECT_FALSE(Filter::Eq("year", std::int64_t{2021}).Matches(kArticle));
    EXPECT_TRUE (Filter::Ne("year", std::int64_t{2021}).Matches(kArticle));
    EXPECT_FALSE(Filter::Ne("year", std::int64_t{2022}).Matches(kArticle));
    EXPECT_TRUE (Filter::Gt("year", std::int64_t{2020}).Matches(kArticle));
    EXPECT_FALSE(Filter::Gt("year", std::int64_t{2022}).Matches(kArticle));
    EXPECT_TRUE (Filter::Ge("year", std::int64_t{2022}).Matches(kArticle));
    EXPECT_TRUE (Filter::Lt("year", std::int64_t{2023}).Matches(kArticle));
    EXPECT_FALSE(Filter::Lt("year", std::int64_t{2022}).Matches(kArticle));
    EXPECT_TRUE (Filter::Le("year", std::int64_t{2022}).Matches(kArticle));
}

TEST(FilterTest, IntAndDoubleCompareByValue) {
    EXPECT_TRUE (Filter::Eq("year", 2022.0).Matches(kArticle));
    EXPECT_TRUE (Filter::Gt("year", 2021.5).Matches(kArticle));
    EXPECT_TRUE (Filter::Lt("rating", std::int64_t{5}).Matches(kArticle));
    EXPECT_TRUE (Filter::Gt("rating", std::int64_t{4}).Matches(kArticle));
    EXPECT_FALSE(Filter::Eq("rating", std::int64_t{4}).Matches(kArticle));
}

TEST(FilterTest, LargeIntsCompareExactly) {
    // These two differ by 1, but are the same number once converted to double.
    const std::int64_t big = (std::int64_t{1} << 53) + 1;
    const Metadata m{{"n", Value{big}}};
    EXPECT_FALSE(Filter::Eq("n", std::int64_t{big - 1}).Matches(m));
    EXPECT_TRUE (Filter::Gt("n", std::int64_t{big - 1}).Matches(m));
}

TEST(FilterTest, NanMatchesNoOrderButIsUnequal) {
    const Metadata m{{"x", Value{std::numeric_limits<double>::quiet_NaN()}}};
    EXPECT_FALSE(Filter::Eq("x", 1.0).Matches(m));
    EXPECT_TRUE (Filter::Ne("x", 1.0).Matches(m));
    EXPECT_FALSE(Filter::Lt("x", 1.0).Matches(m));
    EXPECT_FALSE(Filter::Gt("x", 1.0).Matches(m));
}

// ── Strings and bools ───────────────────────────────────────────────────────

TEST(FilterTest, Strings) {
    EXPECT_TRUE (Filter::Eq("lang", "en").Matches(kArticle));
    EXPECT_FALSE(Filter::Eq("lang", "de").Matches(kArticle));
    EXPECT_TRUE (Filter::Ne("lang", "de").Matches(kArticle));
    EXPECT_TRUE (Filter::Lt("lang", "fr").Matches(kArticle));   // alphabetical
    EXPECT_TRUE (Filter::Gt("lang", "de").Matches(kArticle));
}

TEST(FilterTest, StringLiteralIsAStringNotABool) {
    // In older C++ a const char* could silently become `true`.
    EXPECT_FALSE(Filter::Eq("featured", "yes").Matches(kArticle));
    EXPECT_TRUE (Filter::Eq("lang", "en").Matches(kArticle));
}

TEST(FilterTest, BoolsSupportEqualityOnly) {
    EXPECT_TRUE (Filter::Eq("featured", true).Matches(kArticle));
    EXPECT_FALSE(Filter::Eq("featured", false).Matches(kArticle));
    EXPECT_TRUE (Filter::Ne("featured", false).Matches(kArticle));
    EXPECT_FALSE(Filter::Lt("featured", true).Matches(kArticle));
    EXPECT_FALSE(Filter::Le("featured", true).Matches(kArticle));
    EXPECT_FALSE(Filter::Ge("featured", true).Matches(kArticle));
}

// ── Missing fields and wrong types ──────────────────────────────────────────

TEST(FilterTest, MissingFieldMatchesNoCondition) {
    EXPECT_FALSE(Filter::Eq("author", "bob").Matches(kArticle));
    EXPECT_FALSE(Filter::Ne("author", "bob").Matches(kArticle));
    EXPECT_FALSE(Filter::Gt("author", std::int64_t{0}).Matches(kArticle));
    EXPECT_FALSE(Filter::In("author", {Value{std::string("bob")}}).Matches(kArticle));
}

TEST(FilterTest, NotEqMatchesMissingField) {
    EXPECT_TRUE(Filter::Not(Filter::Eq("author", "bob")).Matches(kArticle));
}

TEST(FilterTest, WrongTypeMatchesNoCondition) {
    EXPECT_FALSE(Filter::Eq("year", "2022").Matches(kArticle));          // string vs int
    EXPECT_FALSE(Filter::Ne("year", "2022").Matches(kArticle));
    EXPECT_FALSE(Filter::Gt("lang", std::int64_t{0}).Matches(kArticle));
    EXPECT_FALSE(Filter::Eq("featured", std::int64_t{1}).Matches(kArticle));   // bool vs int
}

TEST(FilterTest, Exists) {
    EXPECT_TRUE (Filter::Exists("lang").Matches(kArticle));
    EXPECT_FALSE(Filter::Exists("author").Matches(kArticle));
}

// ── In ──────────────────────────────────────────────────────────────────────

TEST(FilterTest, In) {
    EXPECT_TRUE (Filter::In("lang", {Value{std::string("de")}, Value{std::string("en")}}).Matches(kArticle));
    EXPECT_FALSE(Filter::In("lang", {Value{std::string("de")}, Value{std::string("fr")}}).Matches(kArticle));
    EXPECT_TRUE (Filter::In("year", {Value{2021.0}, Value{2022.0}}).Matches(kArticle));   // numbers by value
    EXPECT_FALSE(Filter::In("lang", {}).Matches(kArticle));
}

// ── And / Or / Not ──────────────────────────────────────────────────────────

TEST(FilterTest, AndOrNot) {
    const Filter recentEnglish = Filter::And({
        Filter::Gt("year", std::int64_t{2020}),
        Filter::Eq("lang", "en"),
    });
    EXPECT_TRUE(recentEnglish.Matches(kArticle));

    const Filter oldOrGerman = Filter::Or({
        Filter::Lt("year", std::int64_t{2000}),
        Filter::Eq("lang", "de"),
    });
    EXPECT_FALSE(oldOrGerman.Matches(kArticle));
    EXPECT_TRUE(Filter::Not(oldOrGerman).Matches(kArticle));

    const Filter nested = Filter::And({
        recentEnglish,
        Filter::Or({Filter::Eq("featured", false), Filter::Ge("rating", 4.0)}),
    });
    EXPECT_TRUE(nested.Matches(kArticle));
}

TEST(FilterTest, EmptyAndIsTrueEmptyOrIsFalse) {
    EXPECT_TRUE (Filter::And({}).Matches(kArticle));
    EXPECT_FALSE(Filter::Or({}).Matches(kArticle));
}
