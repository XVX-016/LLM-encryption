// CPU slot simulation. test_heads.py compares the decoded scores with dense QK.
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int rows = 32, width = 64, block = 64, slots = 8192;
constexpr int diagonals = 2 * rows - 1;
using Lanes = std::vector<double>;
using Heads = std::array<Lanes, 2>;

int wrap(int index) {
    return (index + slots) % slots;
}

// Add a left rotation, reading every lane before overwriting the destination.
void add_rotated(Lanes& dst, const Lanes& src, int offset) {
    Lanes sum(slots);
    for (int i = 0; i < slots; ++i)
        sum[i] = dst[i] + src[wrap(i + offset)];
    dst.swap(sum);
}

Lanes scores(const Lanes& q, const Lanes& k, int shift) {
    Lanes result(slots);
    for (int i = 0; i < slots; ++i)
        result[i] = q[i] * k[wrap(i + shift)];
    for (int step = 1; step < width; step *= 2)
        add_rotated(result, result, block * step);
    return result;
}

Lanes pack(const Heads& q, const Heads& k, int shift) {
    auto first = scores(q[0], k[0], shift);
    auto second = scores(q[1], k[1], shift);
    auto pair = first;
    add_rotated(pair, second, rows);
    // Before masking, padding must prevent either head contaminating the other.
    for (int r = 0; r < rows; ++r) {
        if (pair[r] != first[r] || pair[slots - rows + r] != second[r])
            throw std::runtime_error("head overlap at shift " + std::to_string(shift));
    }
    std::fill(pair.begin() + rows, pair.end() - rows, 0.0);
    return pair;
}
} // namespace

int main() {
    // Keep the original lane-isolation fixture separate from the fold fixture.
    Heads q, k;
    for (int h = 0; h < 2; ++h) {
        q[h].resize(slots);
        k[h].resize(slots);
        for (int c = 0; c < width; ++c)
            for (int r = 0; r < rows; ++r) {
                int index = c * rows + r;
                q[h][c * block + r] = std::sin(index + h);
                k[h][c * block + r] = std::cos(index * .1 + h);
            }
    }
    for (int shift = 1 - rows; shift < rows; ++shift)
        pack(q, k, shift);

    for (int h = 0; h < 2; ++h) {
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < width; ++c) {
                int index = (h * rows + r) * width + c;
                q[h][c * block + r] = std::sin(index * .231);
                k[h][c * block + r] = std::sin((index + 2 * rows * width) * .231);
            }
    }

    std::vector<Lanes> folded;
    for (int shift = 1 - rows; shift < rows; ++shift)
        folded.push_back(pack(q, k, shift));
    // Each stage joins adjacent groups. The unmatched final group stays intact.
    for (int step = 1; step < diagonals; step *= 2)
        for (int i = 0; i + step < diagonals; i += 2 * step)
            add_rotated(folded[i], folded[i + step], block * step);

    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (int h = 0; h < 2; ++h)
        for (int r = 0; r < rows; ++r)
            for (int j = 0; j < rows; ++j) {
                int diagonal = j - r + rows - 1;
                std::cout << folded[0][wrap(r - h * rows - diagonal * block)] << '\n';
            }
}
