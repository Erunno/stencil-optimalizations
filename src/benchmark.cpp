#include "stencil/automata.hpp"
#include "stencil/implementation.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace stencil;

struct Options {
    std::string automaton = "life";
    std::optional<std::uint32_t> states;
    std::size_t width = 1024;
    std::size_t height = 1024;
    std::size_t iterations = 10;
    std::size_t warmup = 1;
    std::size_t runs = 3;
    std::uint32_t seed = 42;
    Border border = Border::zero;
    std::string grid_file;
    std::string csv_file;
    std::vector<std::string> implementations;
    bool validate = false;
    bool list = false;
    bool help = false;
};

struct Measurements {
    Implementation implementation;
    std::vector<double> samples;
};

template <typename Number>
Number parse_number(std::string_view text, std::string_view option) {
    Number value{};
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) {
        throw std::invalid_argument("Invalid value for " + std::string(option));
    }
    return value;
}

Options parse_options(int argc, char **argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument = argv[index];
        if (argument == "--help" || argument == "-h") { options.help = true; continue; }
        if (argument == "--list") { options.list = true; continue; }
        if (argument == "--validate") { options.validate = true; continue; }
        if (index + 1 >= argc) throw std::invalid_argument("Missing value for " + std::string(argument));
        const std::string_view value = argv[++index];
        if (argument == "--rule") options.automaton = value;
        else if (argument == "--states") options.states = parse_number<std::uint32_t>(value, argument);
        else if (argument == "--width") options.width = parse_number<std::size_t>(value, argument);
        else if (argument == "--height") options.height = parse_number<std::size_t>(value, argument);
        else if (argument == "--iterations") options.iterations = parse_number<std::size_t>(value, argument);
        else if (argument == "--warmup") options.warmup = parse_number<std::size_t>(value, argument);
        else if (argument == "--runs") options.runs = parse_number<std::size_t>(value, argument);
        else if (argument == "--seed") options.seed = parse_number<std::uint32_t>(value, argument);
        else if (argument == "--grid-file") options.grid_file = value;
        else if (argument == "--csv") options.csv_file = value;
        else if (argument == "--impl") options.implementations.emplace_back(value);
        else if (argument == "--boundary") {
            if (value == "zero") options.border = Border::zero;
            else if (value == "wrap") options.border = Border::wrap;
            else throw std::invalid_argument("Boundary must be zero or wrap");
        } else {
            throw std::invalid_argument("Unknown option: " + std::string(argument));
        }
    }
    return options;
}

Grid load_grid(const Options &options, Rule rule) {
    validate_dimensions(options.width, options.height);
    Grid grid{options.width, options.height, std::vector<std::uint32_t>(options.width * options.height)};
    if (!options.grid_file.empty()) {
        std::ifstream input(options.grid_file);
        if (!input) throw std::runtime_error("Could not open grid file: " + options.grid_file);
        for (auto &cell : grid.cells) {
            std::string value;
            if (!(input >> value)) throw std::runtime_error("Grid file has too few cells");
            cell = parse_number<std::uint32_t>(value, "grid cell");
        }
        std::string extra;
        if (input >> extra) throw std::runtime_error("Grid file has too many cells");
    } else {
        std::mt19937 random(options.seed);
        std::uniform_int_distribution<std::uint32_t> state(0, rule.states - 1);
        for (auto &cell : grid.cells) cell = state(random);
    }
    validate_grid(grid, rule);
    return grid;
}

void check_result(const Grid &actual, const Grid &expected, std::string_view implementation) {
    if (actual.width != expected.width || actual.height != expected.height ||
        actual.cells.size() != expected.cells.size()) {
        throw std::runtime_error("Incorrect result dimensions for " + std::string(implementation));
    }
    for (std::size_t index = 0; index < actual.cells.size(); ++index) {
        if (actual.cells[index] != expected.cells[index]) {
            throw std::runtime_error("Validation failed for " + std::string(implementation) + " at (" +
                                     std::to_string(index % expected.width) + ", " +
                                     std::to_string(index / expected.width) + "): expected " +
                                     std::to_string(expected.cells[index]) + ", got " +
                                     std::to_string(actual.cells[index]));
        }
    }
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const auto middle = values.size() / 2;
    return values.size() % 2 == 0 ? (values[middle - 1] + values[middle]) / 2 : values[middle];
}

std::string csv_field(std::string_view value) {
    if (value.find_first_of(",\"\r\n") == std::string_view::npos) return std::string(value);
    std::string result = "\"";
    for (const char character : value) {
        if (character == '"') result += '"';
        result += character;
    }
    return result + '"';
}

void write_csv(const Options &options, Rule rule, const std::vector<Measurements> &measurements,
               std::string_view device) {
#ifdef __VERSION__
    constexpr std::string_view compiler = __VERSION__;
#else
    constexpr std::string_view compiler = "unknown";
#endif
    std::ofstream output(options.csv_file);
    if (!output) throw std::runtime_error("Could not open CSV file: " + options.csv_file);
    output << "implementation,timer,automaton,states,width,height,boundary,seed,grid_file,iterations,warmup,runs,"
              "run,milliseconds,device,compiler\n";
    output << std::setprecision(12);
    for (const auto &measurement : measurements) {
        const auto &implementation = measurement.implementation;
        for (std::size_t index = 0; index < measurement.samples.size(); ++index) {
            output << csv_field(implementation.name) << ',' << implementation.timer << ','
                   << automaton_name(rule.automaton) << ',' << rule.states << ',' << options.width << ','
                   << options.height << ',' << (options.border == Border::wrap ? "wrap" : "zero") << ','
                   << options.seed << ',' << csv_field(options.grid_file) << ',' << options.iterations << ','
                   << options.warmup << ',' << options.runs << ',' << index + 1 << ','
                   << measurement.samples[index] << ','
                   << csv_field(implementation.timer == "cuda-events" ? device : "CPU") << ','
                   << csv_field(compiler) << '\n';
        }
    }
    if (!output) throw std::runtime_error("Failed to write CSV file: " + options.csv_file);
}

}  // namespace

int main(int argc, char **argv) {
    try {
        const Options options = parse_options(argc, argv);
        const auto available = all_implementations();
        if (options.help) {
            std::cout << "Usage: stencil_bench [--rule NAME] [--states N] [--width N] [--height N]\n"
                         "  [--iterations N] [--warmup N] [--runs N] [--seed N] [--boundary zero|wrap]\n"
                         "  [--grid-file PATH] [--impl NAME ...] [--validate] [--csv PATH] [--list]\n";
            return 0;
        }
        if (options.list) {
            for (const auto &implementation : available) {
                std::cout << implementation.name;
                if (implementation.rule) {
                    std::cout << " (" << automaton_name(implementation.rule->automaton) << ", "
                              << implementation.rule->states << " states)";
                }
                std::cout << '\n';
            }
            return 0;
        }
        const auto automaton = parse_automaton(options.automaton);
        const Rule rule{automaton, options.states.value_or(default_states(automaton))};
        validate_rule(rule);
        if (options.iterations == 0 || options.runs == 0) {
            throw std::invalid_argument("Iterations and measurement runs must be positive");
        }
        if (options.warmup > std::numeric_limits<std::size_t>::max() - options.runs) {
            throw std::invalid_argument("Too many warmup and measurement runs");
        }
        std::vector<Measurements> measurements;
        const auto requested =
            options.implementations.empty() ? std::vector<std::string>{"cpu"} : options.implementations;
        for (const auto &name : requested) {
            const auto found =
                std::find_if(available.begin(), available.end(), [&](const auto &item) { return item.name == name; });
            if (found == available.end()) throw std::invalid_argument("Unknown implementation: " + name);
            if (found->rule && (found->rule->automaton != rule.automaton || found->rule->states != rule.states)) {
                throw std::invalid_argument("Implementation does not match the selected rule and state count: " +
                                            name);
            }
            if (std::any_of(measurements.begin(), measurements.end(),
                            [&](const auto &item) { return item.implementation.name == name; })) {
                throw std::invalid_argument("Duplicate implementation: " + name);
            }
            measurements.push_back({*found, {}});
        }
        const Grid input = load_grid(options, rule);
        std::optional<Grid> expected;
        if (options.validate) expected = evolve_reference(input, rule, options.border, options.iterations);
        for (std::size_t round = 0; round < options.warmup + options.runs; ++round) {
            for (auto &measurement : measurements) {
                const auto result =
                    measurement.implementation.run(input, rule, options.border, options.iterations);
                if (expected) check_result(result.grid, *expected, measurement.implementation.name);
                if (round >= options.warmup) measurement.samples.push_back(result.milliseconds);
            }
        }
        std::string device;
#ifdef STENCIL_HAS_CUDA
        if (std::any_of(measurements.begin(), measurements.end(),
                        [](const auto &item) { return item.implementation.timer == "cuda-events"; })) {
            device = cuda_device_name();
        }
#endif
        std::cout << "rule=" << automaton_name(rule.automaton) << " states=" << rule.states
                  << " grid=" << options.width << 'x' << options.height
                  << " boundary=" << (options.border == Border::wrap ? "wrap" : "zero")
                  << " iterations=" << options.iterations << " warmup=" << options.warmup
                  << " runs=" << options.runs << '\n';
        if (!device.empty()) std::cout << "device=" << device << '\n';
        std::cout << "implementation\ttimer\tmean_ms\tmedian_ms\tms_per_iteration\tps_per_cell\tspeedup\n";
        std::cout << std::fixed << std::setprecision(6);
        const double cell_updates = static_cast<double>(options.iterations) * static_cast<double>(options.width) *
                                    static_cast<double>(options.height);
        for (const auto &measurement : measurements) {
            const auto baseline = std::find_if(measurements.begin(), measurements.end(), [&](const auto &item) {
                return item.implementation.timer == measurement.implementation.timer;
            });
            const double middle = median(measurement.samples);
            const double mean = std::accumulate(measurement.samples.begin(), measurement.samples.end(), 0.0) /
                                static_cast<double>(measurement.samples.size());
            std::cout << measurement.implementation.name << '\t' << measurement.implementation.timer << '\t' << mean
                      << '\t' << middle << '\t' << middle / static_cast<double>(options.iterations) << '\t'
                      << middle * 1e9 / cell_updates << '\t'
                      << (middle == 0 ? 0 : median(baseline->samples) / middle) << '\n';
        }
        if (!options.csv_file.empty()) write_csv(options, rule, measurements, device);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "stencil_bench: " << error.what() << '\n';
        return 1;
    }
}
