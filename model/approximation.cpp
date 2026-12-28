// CPU calculations for the T2.3 and T2.4 plaintext approximation experiments.
// The reported depths describe evaluation schedules, not CKKS parameters.
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
template<class T>
T read(const char* name) {
    T value;
    if (!(std::cin >> value) || !std::isfinite(value))
        throw std::invalid_argument(std::string("missing or invalid ") + name);
    return value;
}

int positive(const char* name) {
    int value = read<int>(name);
    if (value <= 0)
        throw std::invalid_argument(std::string(name) + " must be positive");
    return value;
}

struct Interval {
    double low;
    double high;

    double largest_magnitude() const {
        return std::max(std::abs(low), std::abs(high));
    }
    bool contains(Interval other) const {
        return low <= other.low && other.high <= high;
    }
};

Interval read_interval() {
    Interval bounds{read<double>("lower endpoint"), read<double>("upper endpoint")};
    if (bounds.low > bounds.high)
        throw std::invalid_argument("reversed interval");
    return bounds;
}

// A degree-d polynomial has d+1 coefficients. The final block can be
// incomplete. Clenshaw consumes one level for each subsequent block.
struct PolynomialDepth {
    int blocks;
    int baby_depth;

    int total() const { return baby_depth + blocks - 1; }
};

PolynomialDepth polynomial_depth(int degree, int block) {
    int levels = 0;
    for (int remaining = block - 1; remaining > 0; remaining >>= 1)
        ++levels;
    return {degree / block + 1, levels};
}

void report_depth() {
    const int layers = positive("encoder layer count");
    const int degree = positive("GELU degree");
    const int block = positive("GELU block width");
    const auto gelu = polynomial_depth(degree, block);
    const auto mode = read<int>("normalization mode");
    int inv_depth = 0;
    int norm_depth;
    if (mode == 0) {
        const int iterations = positive("Newton iteration count");
        // The initial guess is constant. Subsequent updates use three
        // levels each, plus the initial variance square and final product.
        norm_depth = 1 + 3 * (iterations - 1) + 1;
    } else if (mode == 1) {
        const int inv_degree = positive("inverse square root degree");
        const int inv_block = positive("inverse square root block width");
        inv_depth = polynomial_depth(inv_degree, inv_block).total();
        // Mean scaling, variance square, polynomial, final normalization.
        norm_depth = 1 + 1 + inv_depth + 1;
    } else {
        throw std::invalid_argument("unknown normalization mode");
    }

    const int attention = 1;  // one square in both attention variants
    const int per_layer = 2 * norm_depth + gelu.total() + attention;
    std::cout << "{\"gelu\":" << gelu.total()
              << ",\"attention\":" << attention
              << ",\"invsqrt\":" << inv_depth
              << ",\"layernorm\":" << norm_depth
              << ",\"layer\":" << per_layer
              << ",\"total\":" << static_cast<long long>(layers) * per_layer << "}\n";
}

void gelu_interval() {
    const int count = positive("GELU interval count");
    double magnitude = 0.0;
    for (int i = 0; i < count; ++i)
        magnitude = std::max(magnitude, read_interval().largest_magnitude());
    // Keep the historical 25 percent headroom and even endpoints.
    std::cout << std::max(16.0, 2.0 * std::ceil(1.25 * magnitude / 2.0)) << '\n';
}

void normalization_specs() {
    const double low_factor = read<double>("lower variance multiplier");
    const double high_factor = read<double>("upper variance multiplier");
    const double alpha = read<double>("initialization constant");
    const int nodes = read<int>("interpolation node count");
    const int count = read<int>("number of modules");
    if (count < 0 || nodes < 0)
        throw std::invalid_argument("negative count");
    std::vector<double> coordinates(nodes);
    for (auto& u : coordinates) {
        u = read<double>("Chebyshev coordinate");
        if (std::abs(u) > 1)
            throw std::invalid_argument("node outside [-1,1]");
    }
    // Input order is the module order. Names stay in the Python model.
    for (int i = 0; i < count; ++i) {
        const auto calibration = read_interval();
        const Interval interval{std::max(low_factor * calibration.low, 1e-8),
                                high_factor * calibration.high};
        if (interval.high <= interval.low)
            throw std::invalid_argument("empty normalization interval");
        std::cout << "{\"var_min_cal\":" << calibration.low
                  << ",\"var_max_cal\":" << calibration.high
                  << ",\"var_min_interval\":" << interval.low
                  << ",\"var_max_interval\":" << interval.high
                  << ",\"init_guess\":" << alpha / std::sqrt(interval.high);
        if (nodes) {
            // Keep the original NumPy node generation and least-squares
            // solver. Map those same nodes into each module's interval.
            const double center = 0.5 * (interval.low + interval.high);
            const double radius = 0.5 * (interval.high - interval.low);
            std::cout << ",\"variance_nodes\":[";
            for (int j = 0; j < nodes; ++j) {
                if (j) std::cout << ',';
                std::cout << center + radius * coordinates[j];
            }
            std::cout << ']';
        }
        std::cout << "}\n";
    }
}

void check_margins() {
    const double range = read<double>("attention range");
    const double radius = read<double>("GELU radius");
    const int count = read<int>("measurement count");
    bool attention_ok = true;
    bool gelu_ok = true;
    bool norm_ok = true;
    std::vector<double> spans;
    for (int i = 0; i < count; ++i) {
        const int kind = read<int>("measurement kind");
        const auto samples = read_interval();
        switch (kind) {
        case 0:
            spans.push_back(samples.high - samples.low);
            attention_ok &= spans.back() <= 0.8 * range;
            break;
        case 1:
            gelu_ok &= samples.largest_magnitude() <= 0.8 * radius;
            break;
        case 2:
            norm_ok &= read_interval().contains(samples);
            break;
        default:
            throw std::invalid_argument("unknown margin measurement");
        }
    }
    std::cout << std::boolalpha
              << "{\"attention_span_ok\":" << attention_ok
              << ",\"gelu_margin_ok\":" << gelu_ok
              << ",\"layernorm_margin_ok\":" << norm_ok
              << ",\"attention_spans\":[";
    for (std::size_t i = 0; i < spans.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << spans[i];
    }
    std::cout << "]}\n";
}
} // namespace

int main(int argc, char** argv) try {
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
    const std::string command = argc == 2 ? argv[1] : "";
    if (command == "depth")
        report_depth();
    else if (command == "gelu")
        gelu_interval();
    else if (command == "norm")
        normalization_specs();
    else if (command == "margins")
        check_margins();
    else
        throw std::invalid_argument("expected depth, gelu, norm or margins");
    std::string extra;
    if (std::cin >> extra)
        throw std::invalid_argument("extra calibration input");
    return 0;
} catch (const std::exception& error) {
    std::cerr << "approximation: " << error.what() << '\n';
    return 1;
}
