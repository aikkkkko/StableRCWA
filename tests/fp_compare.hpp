// 测试里“两条等价计算路径结果相同”的比较。
// 不融合乘加（a*b+c 合成 fma）时要求逐位相同。融合时，同一段源码的两份副本可以融合得不一样，
// 末位可能不同（见 include/stablercwa/eig_qr.hpp 开头的说明），所以在会融合的目标上按相对误差比较。
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

// __FMA__：带 FMA 的 x86 目标（Ubuntu 26.04 的 GCC 默认就是 x86-64-v3）。GCC 在 aarch64 上也默认融合。
#if defined(__FMA__) || (defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__))
constexpr bool kFmaMayContract = true;
#else
constexpr bool kFmaMayContract = false;
#endif

constexpr double kFmaTolerance = 1e-10;

// 有些检查要求两个结果不同（例如确认某个选项真的生效了），这些仍按逐位比较：写成 BITS_DIFFER(same_bits(a, b))。
inline bool fp_exact_only = false;
template <class F>
bool bits_differ(F&& same) {
    fp_exact_only = true;
    const bool result = !same();
    fp_exact_only = false;
    return result;
}
#define BITS_DIFFER(...) bits_differ([&] { return static_cast<bool>(__VA_ARGS__); })

inline bool same_value(double a, double b) {
    if (std::memcmp(&a, &b, sizeof a) == 0) return true;
    if (!kFmaMayContract || fp_exact_only) return false;
    if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
    return std::abs(a - b) <= kFmaTolerance * (std::max)({1.0, std::abs(a), std::abs(b)});
}

// 一段全部由 double 组成的内存（double、std::complex<double> 以及由它们组成的结构的数组）。
inline bool same_data(const void* a, const void* b, std::size_t bytes) {
    const unsigned char* p = static_cast<const unsigned char*>(a);
    const unsigned char* q = static_cast<const unsigned char*>(b);
    for (std::size_t k = 0; k + sizeof(double) <= bytes; k += sizeof(double)) {
        double x, y;
        std::memcpy(&x, p + k, sizeof x);
        std::memcpy(&y, q + k, sizeof y);
        if (!same_value(x, y)) return false;
    }
    return true;
}
