// Plaintext cyclic-slot simulator for the T3.0 packing experiments.
// This program operates on public test vectors. It does no encryption.
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <list>
#include <iterator>
#include <utility>
#include <type_traits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Slots = std::vector<double>;
using Shifts = std::vector<int>;
using Keys = std::set<int>;

int positive(const char* arg) {
    std::size_t end;
    int value = std::stoi(arg, &end);
    if (arg[end] || value <= 0)
        throw std::invalid_argument("expected a positive integer");
    return value;
}

template<class Container>
void write_line(const Container& values) {
    for (const auto value : values)
        std::cout << value << ' ';
    std::cout << '\n';
}

struct Plan {
    int slots;
    int step;

    Keys keys() const {
        Keys result;
        for (int r = 1; r < std::min(slots, step); ++r)
            result.insert(r);
        for (int g = step; g < slots; g += step)
            result.insert(g);
        return result;
    }

    // The sequence counts rotations, including repetitions. Keys count only
    // distinct shifts. A hoisted projection reuses babies across output tiles.
    Shifts hoisted_schedule(int columns) const {
        Shifts sequence;
        for (int r = 1; r < std::min(slots, step); ++r)
            sequence.push_back(r);
        for (int col = 0; col < columns; col += slots)
            for (int g = step; g < slots; g += step)
                sequence.push_back(g);
        return sequence;
    }
};

struct SharedPlan {
    int step = 0;
    Keys keys;
};

SharedPlan choose_step(const Keys& dimensions) {
    if (dimensions.empty())
        throw std::invalid_argument("missing contraction dimensions");
    SharedPlan best;
    // Ascending traversal keeps the smallest step when counts tie.
    for (int b = 1; b <= *dimensions.rbegin(); ++b) {
        Keys combined;
        for (int n : dimensions) {
            const auto shifts = Plan{n, b}.keys();
            combined.insert(shifts.begin(), shifts.end());
        }
        if (!best.step || combined.size() < best.keys.size())
            best = {b, std::move(combined)};
    }
    return best;
}

// Positive rotations use the same direction as numpy.roll.
Slots rotate(const Slots& input, int shift) {
    const int n = static_cast<int>(input.size());
    int first = (n - shift % n) % n;
    Slots output(n);
    std::rotate_copy(input.begin(), input.begin() + first, input.end(), output.begin());
    return output;
}

struct Matrix {
    int rows;
    int columns;
    Slots weights;

    // Each output chunk starts at slot zero, even for a short final chunk.
    Slots diagonal(int start, int shift) const {
        Slots result(rows);
        int width = std::min(rows, columns - start);
        for (int j = 0; j < width; ++j) {
            int i = (j + rows - shift) % rows;
            result[j] = weights[static_cast<std::size_t>(i) * columns + start + j];
        }
        return result;
    }
};

struct Product {
    Slots values;
    Shifts rotations;
};

Product naive(const Slots& x, const Matrix& matrix) {
    Product product;
    int n = matrix.rows;
    for (int start = 0; start < matrix.columns; start += n) {
        Slots y(n);
        for (int shift = 0; shift < n; ++shift) {
            auto d = matrix.diagonal(start, shift);
            if (std::all_of(d.begin(), d.end(), [](double v) { return v == 0; }))
                continue;
            auto rotated = rotate(x, shift);
            if (shift)
                product.rotations.push_back(shift);
            for (int j = 0; j < n; ++j)
                y[j] += d[j] * rotated[j];
        }
        int width = std::min(n, matrix.columns - start);
        product.values.insert(product.values.end(), y.begin(), y.begin() + width);
    }
    return product;
}

Product blocked(const Slots& x, const Matrix& matrix, int step, bool hoist) {
    Product product;
    int n = matrix.rows;
    std::vector<Slots> babies;
    for (int start = 0; start < matrix.columns; start += n) {
        if (start == 0 || !hoist) {
            babies.clear();
            for (int r = 0; r < std::min(step, n); ++r) {
                babies.push_back(rotate(x, r));
                if (r)
                    product.rotations.push_back(r);
            }
        }

        Slots y(n);
        for (int g = 0; g < n; g += step) {
            Slots inner(n);
            for (int r = 0; r < step && g + r < n; ++r) {
                // Inverse rotation of the public diagonal compensates for
                // the giant rotation applied to the entire partial sum.
                auto d = rotate(matrix.diagonal(start, g + r), -g);
                for (int j = 0; j < n; ++j)
                    inner[j] += d[j] * babies[r][j];
            }
            if (g) {
                inner = rotate(inner, g);
                product.rotations.push_back(g);
            }
            for (int j = 0; j < n; ++j)
                y[j] += inner[j];
        }
        int width = std::min(n, matrix.columns - start);
        product.values.insert(product.values.end(), y.begin(), y.begin() + width);
    }
    return product;
}

// The list is ordered least to most recently used. Iterators stay valid
// across splice, so a hit changes recency without reallocating the key.
class ResidentKeys {
    std::size_t capacity;
    std::list<int> recency;
    std::map<int, std::list<int>::iterator> locations;

public:
    explicit ResidentKeys(int limit) : capacity(limit) {}

    bool access(int key) {
        auto it = locations.find(key);
        if (it != locations.end()) {
            recency.splice(recency.end(), recency, it->second);
            return true;
        }
        if (locations.size() == capacity) {
            locations.erase(recency.front());
            recency.pop_front();
        }
        recency.push_back(key);
        locations.emplace(key, std::prev(recency.end()));
        return false;
    }

    std::size_t size() const { return locations.size(); }
};

// Output records use the same metrics as the original T3.0 JSONL archives.
// Strings here are fixed printable labels, never user-supplied JSON.
using Counts = std::map<int, int>;

struct Record {
    std::ostream& out = std::cout;
    Record(const char* task, const char* metric) {
        out << R"({"milestone":"M3")";
        field("task", task);
        field("metric", metric);
    }
    void name(const char* key) {
        out << ',' << std::quoted(key) << ':';
    }
    void field(const char* key, const char* value) {
        name(key);
        out << std::quoted(value);
    }
    template<class Number>
    void field(const char* key, Number value) {
        name(key);
        out << value;
    }
    template<class Container>
    void array(const char* key, const Container& values) {
        name(key);
        out << '[';
        bool first = true;
        for (const auto& item : values) {
            if (!first) out << ',';
            first = false;
            if constexpr (std::is_integral_v<typename Container::value_type>)
                out << item;
            else
                out << std::quoted(item);
        }
        out << ']';
    }
    void counts(const char* key, const Counts& values) {
        name(key);
        out << '{';
        bool first = true;
        for (const auto& [shift, count] : values) {
            if (!first) out << ',';
            first = false;
            out << std::quoted(std::to_string(shift)) << ':' << count;
        }
        out << '}';
    }
    void finish(const char* notes) {
        field("notes", notes);
        out << "}\n";
    }
};

struct Operation {
    const char* name;
    const char* kind;
    int contraction;
    int columns;
    int instances;
    const char* shape;
};

constexpr Operation layer[] = {
    {"Q_proj", "linear", 128, 128, 1, "X[32x128] @ Wq[128x128]"},
    {"K_proj", "linear", 128, 128, 1, "X[32x128] @ Wk[128x128]"},
    {"V_proj", "linear", 128, 128, 1, "X[32x128] @ Wv[128x128]"},
    {"QK^T_scores", "attention", 64, 32, 2, "per head Q_h[32x64] @ K_h^T[64x32]"},
    {"scores_x_V", "attention", 32, 64, 2, "per head A_h[32x32] @ V_h[32x64]"},
    {"attn_out_dense", "linear", 128, 128, 1, "ctx[32x128] @ Wo[128x128]"},
    {"ffn_up", "linear", 128, 512, 1, "X[32x128] @ W1[128x512]"},
    {"ffn_down", "linear", 512, 128, 1, "H[32x512] @ W2[512x128]"},
};

void describe(Record& record, const Operation& op, int step) {
    record.field("op", op.name);
    record.field("kind", op.kind);
    record.field("shape_note", op.shape);
    record.field("contraction_dim", op.contraction);
    record.field("output_dim", op.columns);
    record.field("instances", op.instances);
    record.field("bsgs_baby_step", step);
}

void describe_layer(Record& record) {
    record.field("model", "prajjwal1/bert-tiny");
    record.field("seq_len", 32);
    record.field("hidden", 128);
    record.field("heads", 2);
    record.field("head_dim", 64);
    record.field("intermediate", 512);
}

// Per-operation rotation cardinality and simultaneous key residency are
// different quantities: repeated heads count twice only in the former.
struct KeyTotals {
    Keys shifts;
    std::size_t per_op_sum = 0;

    void include(const Keys& keys, int instances) {
        shifts.insert(keys.begin(), keys.end());
        per_op_sum += keys.size() * instances;
    }
};

void report_shifts() {
    KeyTotals naive_total, blocked_total;
    for (const auto& op : layer) {
        const auto best = choose_step({op.contraction});
        Keys naive_keys;
        for (int i = 1; i < op.contraction; ++i)
            naive_keys.insert(i);
        naive_total.include(naive_keys, op.instances);
        blocked_total.include(best.keys, op.instances);

        Record row("T3.0", "rotation_shift_count");
        describe(row, op, best.step);
        row.field("naive_shift_count_per_instance", naive_keys.size());
        row.field("bsgs_shift_count_per_instance", best.keys.size());
        row.field("naive_shift_count_total", naive_keys.size() * op.instances);
        row.field("bsgs_shift_count_total", best.keys.size() * op.instances);
        row.array("naive_shifts", naive_keys);
        row.array("bsgs_shifts", best.keys);
        row.finish("distinct nonzero rotation shifts; k=0 needs no key; "
                   "attention QK^T and scores*V are encrypted*encrypted in real use, "
                   "so only the rotation schedule is counted here");
    }

    Record summary("T3.0", "layer_rotation_shift_union");
    describe_layer(summary);
    summary.field("naive_union_shift_count", naive_total.shifts.size());
    summary.field("bsgs_union_shift_count", blocked_total.shifts.size());
    summary.field("naive_per_op_sum", naive_total.per_op_sum);
    summary.field("bsgs_per_op_sum", blocked_total.per_op_sum);
    summary.array("naive_union_shifts", naive_total.shifts);
    summary.array("bsgs_union_shifts", blocked_total.shifts);
    summary.field("known_multiplicative_depth_without_nonlinearities", 6);
    summary.array("pending_depth_terms", std::vector<std::string>{
        "softmax", "gelu", "layernorm_after_attention", "layernorm_after_ffn"});
    summary.field("depth_notes",
        "Known matmul/projection levels: QKV projections 1; QK^T 1; "
        "scores*V 1; out dense 1; FFN up 1; FFN down 1 = 6. "
        "Nonlinear depth pending: M2 polynomial approximations (T2.2) not yet implemented. "
        "Residual adds are free; attention scale 1/sqrt(64) assumed folded into Q weights.");
    summary.out << "}\n";
}

struct Schedule {
    Shifts ordered;
    Counts frequency;

    void append(const Shifts& shifts, int instances) {
        for (int instance = 0; instance < instances; ++instance) {
            ordered.insert(ordered.end(), shifts.begin(), shifts.end());
            for (int shift : shifts)
                ++frequency[shift];
        }
    }
};

void report_operation(const Operation& op, const Plan& plan, const Shifts& shifts) {
    Schedule schedule;
    schedule.append(shifts, op.instances);
    Record row("T3.0b", "hoisted_bsgs_op_schedule");
    describe(row, op, plan.step);
    row.field("output_chunks_per_instance", (op.columns + op.contraction - 1) / op.contraction);
    row.field("hr_rotate_count_per_instance", shifts.size());
    row.field("hr_rotate_count_total", schedule.ordered.size());
    row.counts("hr_counts_by_shift", schedule.frequency);
    row.array("ordered_hr_sequence_per_instance", shifts);
    row.finish("plaintext schedule only; hoisted baby rotations once per instance, "
               "reused across output chunks; giant rotations repeated per chunk in ascending q; "
               "shift 0 needs no HRotate or key");
}

void report_shared_step(const Keys& dimensions) {
    const auto best = choose_step(dimensions);
    Counts sizes;
    for (int n : dimensions)
        sizes[n] = static_cast<int>(Plan{n, best.step}.keys().size());
    Record row("T3.0b", "shared_bsgs_step_union");
    row.array("contraction_dims", dimensions);
    row.field("shared_baby_step", best.step);
    row.field("shared_giant_step", best.step);
    row.field("union_size", best.keys.size());
    row.array("union_shifts", best.keys);
    row.counts("per_dim_shift_counts", sizes);
    row.finish("same baby-step b and giant-step b used for all contraction dims; "
               "union of shifts over dims 32,64,128,512; b chosen to minimize union size");
}

constexpr long long mib = 1024 * 1024;

struct TransferModel {
    bool revised;
    const char* task;
    long long key_bytes;
    double ms_per_load;
};

void check_cache_edges() {
    // Check hits, eviction order and a cache larger than the working set.
    const Shifts trace{1, 2, 1, 3, 2, 1, 4, 5, 1, 4};
    for (int capacity : {1, 2, 3, 4, 5, 10}) {
        ResidentKeys cache(capacity);
        Shifts reference;
        for (int key : trace) {
            auto found = std::find(reference.begin(), reference.end(), key);
            bool hit = found != reference.end();
            if (cache.access(key) != hit)
                throw std::logic_error("LRU hit mismatch");
            if (hit)
                reference.erase(found);
            else if (reference.size() == static_cast<std::size_t>(capacity))
                reference.erase(reference.begin());
            reference.push_back(key);
            if (cache.size() != reference.size())
                throw std::logic_error("LRU occupancy mismatch");
        }
    }
}

void report_cache(const Schedule& schedule, const TransferModel& model, int low, int high) {
    if (low > high)
        throw std::invalid_argument("minimum capacity exceeds maximum");
    for (long long k = low; k <= high; ++k) {
        ResidentKeys cache(static_cast<int>(k));
        long long loads = 0;
        for (int shift : schedule.ordered)
            if (!cache.access(shift))
                ++loads;
        const auto bytes = loads * model.key_bytes;
        Record row(model.task, "lru_key_cache");
        row.field("capacity_keys", k);
        row.field("sequence_length", schedule.ordered.size());
        row.field("key_loads", loads);
        row.field("cache_hits", schedule.ordered.size() - loads);
        row.field("bytes_per_key_mib", model.key_bytes / mib);
        row.field("total_bytes", bytes);
        row.field("total_mib", bytes / mib);
        row.field("ms_per_load", model.ms_per_load);
        row.field("total_ms", loads * model.ms_per_load);
        if (model.revised) {
            row.field("unique_shift_count", schedule.frequency.size());
            row.field("bytes_per_key", model.key_bytes);
            row.field("resident_key_bytes", k * model.key_bytes);
            row.field("resident_key_mib", k * model.key_bytes / mib);
            row.field("final_cache_size", cache.size());
            row.finish("cold LRU cache over the ordered HRotate shift sequence; each miss loads "
                       "one 116 MiB key; cost=9 ms/load (T3.0c redo)");
        } else {
            row.field("total_gib", static_cast<double>(bytes) / (1024 * mib));
            row.finish("cold LRU cache over the ordered HRotate shift sequence; each miss loads "
                       "one 256 MiB key; cost=20.93 ms/load from T1.5 256 MiB pinned H2D median");
        }
    }
}

void report_hoisted(const TransferModel& model, int low, int high) {
    check_cache_edges();
    Schedule schedule;
    Keys dimensions;
    std::vector<std::string> names;
    for (const auto& op : layer) {
        dimensions.insert(op.contraction);
        names.emplace_back(op.name);
        const auto best = choose_step({op.contraction});
        const Plan plan{op.contraction, best.step};
        const auto one = plan.hoisted_schedule(op.columns);
        if (Keys(one.begin(), one.end()) != best.keys)
            throw std::logic_error("hoisted schedule disagrees with rotation set");
        schedule.append(one, op.instances);
        if (!model.revised)
            report_operation(op, plan, one);
    }

    Record row(model.task, "hoisted_bsgs_layer_schedule");
    describe_layer(row);
    row.field("total_hr_rotates", schedule.ordered.size());
    row.field("unique_shift_count", schedule.frequency.size());
    row.counts("hr_counts_by_shift", schedule.frequency);
    // The Python reference uses this trace to verify every simulated capacity.
    row.array("ordered_hr_sequence", schedule.ordered);
    if (model.revised) {
        row.field("bytes_per_key", model.key_bytes);
        row.field("ms_per_load", model.ms_per_load);
        row.finish("plaintext schedule only; redo of T3.0b with 116 MB keys and 9 ms/load");
    } else {
        row.array("ordered_ops", names);
        row.finish("plaintext only; T3.0 op abstraction and bsgs_best n; hoisted baby rotations "
                   "once per op instance across output chunks; attention heads run sequentially; "
                   "shift 0 needs no HRotate or key");
    }
    report_cache(schedule, model, low, high);
    if (!model.revised)
        report_shared_step(dimensions);
}

Slots read_values(std::size_t count) {
    Slots values(count);
    for (double& value : values)
        if (!(std::cin >> value) || !std::isfinite(value))
            throw std::invalid_argument("missing or invalid matrix input");
    return values;
}

void project(const std::string& mode, int n, int m, int b) {
    Slots x = read_values(n);
    Matrix matrix{n, m, read_values(static_cast<std::size_t>(n) * m)};
    Product result;
    if (mode == "naive")
        result = naive(x, matrix);
    else if (mode == "blocked" || mode == "hoisted")
        result = blocked(x, matrix, b, mode == "hoisted");
    else
        throw std::invalid_argument("invalid projection mode");
    write_line(result.values);
    write_line(result.rotations);
}
} // namespace

int main(int argc, char** argv) try {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
    const std::string command = argc > 1 ? argv[1] : "";
    if (command == "report" && argc == 4) {
        report_shifts();
    } else if (command == "reportb" && argc == 4) {
        report_hoisted({false, "T3.0b", 256 * mib, 20.93}, positive(argv[2]), positive(argv[3]));
    } else if (command == "reportc" && argc == 4) {
        report_hoisted({true, "T3.0c", 116 * mib, 9.0}, positive(argv[2]), positive(argv[3]));
    } else if (command == "project" && argc == 6) {
        project(argv[2], positive(argv[3]), positive(argv[4]), positive(argv[5]));
    } else {
        throw std::invalid_argument("expected report, reportb, reportc or project");
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << "slot simulator: " << error.what() << '\n';
    return 1;
}
