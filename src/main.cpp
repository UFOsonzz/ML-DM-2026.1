#include "accelerate.hpp"
#include "detector.hpp"
#include "features.hpp"
#include <chrono>
#include <filesystem>
#include <iostream>
#include <sstream>
using namespace helmet;
using Clock = std::chrono::steady_clock;
struct Sample {
    int label;
    std::string path;
};
std::vector<Sample> manifest(const std::string &path) {
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("Cannot read manifest: " + path);
    std::vector<Sample> out;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream row(line);
        int y;
        std::string name;
        if (!(row >> y >> std::quoted(name)))
            throw std::runtime_error("Bad manifest row");
        if (y != 1 && y != -1)
            throw std::runtime_error("Expected labels +/-1");
        auto p = std::filesystem::path(name);
        if (p.is_relative())
            p = std::filesystem::path(path).parent_path() / p;
        out.push_back({y, p.string()});
    }
    if (out.empty())
        throw std::runtime_error("Empty manifest");
    return out;
}
void usage() {
    std::cerr << "helmet_cli extract MANIFEST CACHE MODE HEAD_MODEL\nhelmet_cli fit CACHE MODEL "
                 "C\nhelmet_cli score CACHE MODEL\n"
              << "helmet_cli train MANIFEST MODEL C [plain UNUSED]\n"
              << "helmet_cli classify MANIFEST MODEL MODE HEAD_MODEL\n"
              << "helmet_cli detect IMAGE.pgm HEAD_MODEL HELMET_MODEL MODE [THRESHOLD [MIN_HEAD "
                 "MAX_HEAD [MAX_BOXES [ASPECTS_CSV]]]]\n"
              << "helmet_cli benchmark IMAGE.pgm HEAD_MODEL HELMET_MODEL MODE [REPEATS]\n";
}
int main(int argc, char **argv) try {
    if (argc < 2) {
        usage();
        return 2;
    }
    std::cout << std::setprecision(9);
    std::string command = argv[1];
    if (command == "rescore") {
        if (argc != 7)
            throw std::runtime_error("rescore IMAGE HEAD_MODEL HELMET_MODEL MODE PROPOSALS");
        auto im = image::read_pgm(argv[2]);
        auto helmet = LinearSVM::load(argv[4], 1764);
        parse_mode(argv[5]);
        std::ifstream input(argv[6]);
        if (!input)
            throw std::runtime_error("Missing proposals");
        std::vector<Detection> rows;
        Detection d;
        while (input >> d.box.x >> d.box.y >> d.box.w >> d.box.h >> d.head_score) {
            if (!std::isfinite(d.box.x + d.box.y + d.box.w + d.box.h + d.head_score) ||
                d.box.w <= 0 || d.box.h <= 0)
                throw std::runtime_error("Invalid proposal");
            rows.push_back(d);
        }
        if (!input.eof())
            throw std::runtime_error("Malformed proposals");
#pragma omp parallel for schedule(static) if (rows.size() > 32)
        for (std::size_t i = 0; i < rows.size(); ++i) {
            auto &v = rows[i];
            auto b = v.box;
            auto patch = image::crop_resize(im, b.x, b.y, b.w, b.h, 64, 64);
            v.helmet_score = helmet.score(describe(patch));
            v.label = std::abs(v.helmet_score) < .15f ? 0 : (v.helmet_score > 0 ? 1 : -1);
        }
        for (auto &v : rows)
            std::cout << v.box.x << '\t' << v.box.y << '\t' << v.box.w << '\t' << v.box.h << '\t'
                      << v.head_score << '\t' << v.helmet_score << '\t' << v.label << '\n';
        return 0;
    }
    if (command == "fit" || command == "score") {
        if ((command == "fit" && argc != 5) || (command == "score" && argc != 4)) {
            usage();
            return 2;
        }
        auto data = FeatureData::load(argv[2]);
        if (command == "fit") {
            LinearSVM model(HeadLayout::dimensions);
            auto r = model.fit(data.x, data.y, std::stof(argv[4]));
            model.save(argv[3]);
            std::cout << "{\"samples\":" << data.y.size() << ",\"epochs\":" << r.epochs
                      << ",\"objective\":" << r.objective << ",\"duality_gap\":" << r.gap
                      << ",\"projected_gradient\":" << r.projected_gradient
                      << ",\"converged\":" << (r.converged ? "true" : "false") << "}\n";
        } else {
            auto model = LinearSVM::load(argv[3], HeadLayout::dimensions);
            for (std::size_t i = 0; i < data.y.size(); ++i)
                std::cout << data.y[i] << '\t'
                          << model.score(std::span(data.x).subspan(i * HeadLayout::dimensions,
                                                                   HeadLayout::dimensions))
                          << '\n';
        }
        return 0;
    }
    if (command == "train" || command == "classify" || command == "extract") {
        if ((command == "train" && argc != 5 && argc != 7) ||
            (command == "classify" && argc != 6) || (command == "extract" && argc != 6)) {
            usage();
            return 2;
        }
        auto samples = manifest(argv[2]);

        if (command == "train" && argc == 7)
            parse_mode(argv[5]);
        if (command == "classify" || command == "extract")
            parse_mode(argv[4]);
        std::vector<float> x(samples.size() * HeadLayout::dimensions);
        std::vector<int> y(samples.size());
        // Bound decoded image memory.
        for (std::size_t begin = 0; begin < samples.size(); begin += 256) {
            std::size_t end = std::min(begin + 256, samples.size());
            std::vector<image::Gray> patches;
            patches.reserve(end - begin);
            for (std::size_t i = begin; i < end; ++i) {
                auto im = image::read_pgm(samples[i].path);
                patches.push_back(
                    image::crop_resize(im, 0, 0, float(im.width), float(im.height), 64, 64));
            }
#pragma omp parallel for schedule(static)
            for (std::size_t i = begin; i < end; ++i) {
                auto f = describe(patches[i - begin]);
                std::copy(f.begin(), f.end(), x.begin() + i * HeadLayout::dimensions);
                y[i] = samples[i].label;
            }
        }
        if (command == "extract") {
            FeatureData{std::move(x), std::move(y)}.save(argv[3]);
            return 0;
        }
        if (command == "train") {
            LinearSVM model(HeadLayout::dimensions);
            auto r = model.fit(x, y, std::stof(argv[4]));
            model.save(argv[3]);
            std::cout << "{\"samples\":" << y.size() << ",\"epochs\":" << r.epochs
                      << ",\"objective\":" << r.objective << ",\"duality_gap\":" << r.gap
                      << ",\"projected_gradient\":" << r.projected_gradient
                      << ",\"converged\":" << (r.converged ? "true" : "false") << "}\n";
        } else {
            auto model = LinearSVM::load(argv[3], HeadLayout::dimensions);
            for (std::size_t i = 0; i < y.size(); ++i)
                std::cout << y[i] << '\t'
                          << model.score(std::span(x).subspan(i * HeadLayout::dimensions,
                                                              HeadLayout::dimensions))
                          << '\n';
        }
        return 0;
    }
    if (command == "detect" || command == "benchmark") {
        if (argc < 6 || argc > 11) {
            usage();
            return 2;
        }
        auto im = image::read_pgm(argv[2]);
        Detector d{LinearSVM::load(argv[3], HeadLayout::dimensions),
                   LinearSVM::load(argv[4], HeadLayout::dimensions), parse_mode(argv[5])};
        if (command == "detect") {
            if (argc >= 7)
                d.threshold = std::stof(argv[6]);
            if (!std::isfinite(d.threshold))
                throw std::runtime_error("Invalid threshold");
            if (argc >= 9) {
                d.min_head = std::stoi(argv[7]);
                d.max_head = std::stoi(argv[8]);
            }
            if (argc >= 10) {
                int cap = std::stoi(argv[9]);
                if (cap < 0)
                    throw std::runtime_error("Negative detection cap");
                d.max_detections = cap;
            }
            if (argc == 11) {
                d.aspect_ratios.clear();
                std::stringstream ss(argv[10]);
                std::string v;
                while (std::getline(ss, v, ','))
                    d.aspect_ratios.push_back(std::stof(v));
                if (d.aspect_ratios.empty())
                    throw std::runtime_error("Empty aspect ratios");
            }
            for (auto &v : d.run(im))
                std::cout << v.box.x << '\t' << v.box.y << '\t' << v.box.w << '\t' << v.box.h
                          << '\t' << v.head_score << '\t' << v.helmet_score << '\t' << v.label
                          << '\n';
        } else {
            int repeats = argc >= 7 ? std::stoi(argv[6]) : 20;
            if (repeats < 2 || repeats > 10000)
                throw std::runtime_error("Benchmark repeats must be 2..10000");
            (void)d.run(im);
            std::vector<double> ms;
            std::size_t count = 0;
            for (int i = 0; i < repeats; ++i) {
                auto start = Clock::now();
                auto boxes = d.run(im);
                ms.push_back(
                    std::chrono::duration<double, std::milli>(Clock::now() - start).count());
                count += boxes.size();
            }
            double mean = std::accumulate(ms.begin(), ms.end(), 0.) / ms.size();
            std::sort(ms.begin(), ms.end());
            auto quantile = [&](double q) { return ms[std::size_t(std::ceil(q * ms.size())) - 1]; };
            std::cout << "{\"width\":" << im.width << ",\"height\":" << im.height
                      << ",\"threads\":" << accelerator::get_max_threads()
                      << ",\"repeats\":" << repeats << ",\"mean_ms\":" << mean
                      << ",\"p95_ms\":" << quantile(.95) << ",\"p99_ms\":" << quantile(.99)
                      << ",\"fps\":" << 1000 / mean
                      << ",\"mean_detections\":" << double(count) / repeats << "}\n";
        }
        return 0;
    }
    usage();
    return 2;
} catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
}
