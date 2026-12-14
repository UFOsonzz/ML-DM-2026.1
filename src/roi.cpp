#include "features.hpp"
#include "region_proposal.hpp"
#include <chrono>
#include <iostream>
#include <sstream>
using namespace helmet;
struct Truth {
    Box box;
    int label;
};
struct Frame {
    std::string pgm, ppm;
    std::vector<Truth> truth;
};
std::vector<Frame> frames(const std::string &path) {
    std::ifstream f(path);
    if (!f)
        throw std::runtime_error("Cannot read ROI manifest");
    std::vector<Frame> out;
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream row(line);
        Frame r;
        int n{};
        if (!(row >> std::quoted(r.pgm) >> std::quoted(r.ppm) >> n) || n < 0 || n > 1000)
            throw std::runtime_error("Bad ROI manifest");
        for (int i = 0; i < n; ++i) {
            Truth t;
            if (!(row >> t.box.x >> t.box.y >> t.box.w >> t.box.h >> t.label) ||
                !(t.box.w > 0 && t.box.h > 0))
                throw std::runtime_error("Bad ROI truth");
            r.truth.push_back(t);
        }
        out.push_back(std::move(r));
    }
    if (out.empty())
        throw std::runtime_error("Empty ROI manifest");
    return out;
}
int main(int argc, char **argv) try {
    if (argc < 2)
        throw std::runtime_error("roi_cli extract|score|detect ...");
    std::string mode = argv[1];
    std::cout << std::setprecision(9);
    if (mode == "extract") {
        if (argc != 5)
            throw std::runtime_error("extract MANIFEST FEATURES HEAD_OR_DASH");
        auto rs = frames(argv[2]);
        bool mining = std::string(argv[4]) != "-";
        auto head = mining ? LinearSVM::load(argv[4], 1764) : LinearSVM(1764);
        std::vector<FeatureData> parts(rs.size());
        std::vector<int> counts(rs.size()), covered(rs.size());
#pragma omp parallel for schedule(dynamic, 1)
        for (std::size_t i = 0; i < rs.size(); ++i) {
            auto &r = rs[i];
            auto gray = image::read_pgm(r.pgm);
            auto color = ColorImage::read(r.ppm);
            auto boxes = RegionProposer{}(color, gray.width, gray.height);
            counts[i] = int(boxes.size());
            struct Sample {
                Box box;
                float value;
            };
            std::vector<Sample> positive, negative;
            for (auto box : boxes) {
                float best = 0;
                for (auto t : r.truth)
                    best = std::max(best, iou(box, t.box));
                if (best >= .5f)
                    positive.push_back({box, best});
                else if (best < .2f)
                    negative.push_back({box, 0});
            }
            std::mt19937 rng(42 + i);
            std::shuffle(negative.begin(), negative.end(), rng);
            if (mining) {
                for (auto &s : negative)
                    s.value = head.score(proposal_feature(gray, s.box));
                std::stable_sort(negative.begin(), negative.end(),
                                 [](auto a, auto b) { return a.value > b.value; });
            }
            std::stable_sort(positive.begin(), positive.end(),
                             [](auto a, auto b) { return a.value > b.value; });
            auto add = [&](Box box, int label) {
                auto feature = proposal_feature(gray, box);
                parts[i].y.push_back(label);
                parts[i].x.insert(parts[i].x.end(), feature.begin(), feature.end());
            };
            for (auto t : r.truth) {
                covered[i] += std::any_of(boxes.begin(), boxes.end(),
                                          [&](Box b) { return iou(b, t.box) >= .5f; });
                add(t.box, 1);
            }
            // Localization negatives deliberately include partial heads with IoU<.2.
            for (std::size_t j = 0; j < std::min<std::size_t>(12, positive.size()); ++j)
                add(positive[j].box, 1);
            for (std::size_t j = 0; j < std::min<std::size_t>(mining ? 32 : 24, negative.size());
                 ++j)
                add(negative[j].box, -1);
        }
        FeatureData data;
        for (auto &p : parts) {
            data.x.insert(data.x.end(), p.x.begin(), p.x.end());
            data.y.insert(data.y.end(), p.y.begin(), p.y.end());
        }
        data.save(argv[3]);
        std::cout << "{\"frames\":" << rs.size() << ",\"samples\":" << data.y.size()
                  << ",\"positive\":" << std::count(data.y.begin(), data.y.end(), 1)
                  << ",\"gt_covered_iou50\":" << std::accumulate(covered.begin(), covered.end(), 0)
                  << ",\"proposals\":" << std::accumulate(counts.begin(), counts.end(), 0LL)
                  << "}\n";
        return 0;
    }
    if (mode == "score") {
        if (argc != 6)
            throw std::runtime_error("score MANIFEST OUTPUT HEAD HELMET");
        auto rs = frames(argv[2]);
        auto head = LinearSVM::load(argv[4], 1764), helmet = LinearSVM::load(argv[5], 1764);
        std::vector<std::string> output(rs.size());
#pragma omp parallel for schedule(dynamic, 1)
        for (std::size_t i = 0; i < rs.size(); ++i) {
            auto gray = image::read_pgm(rs[i].pgm);
            auto color = ColorImage::read(rs[i].ppm);
            auto boxes = RegionProposer{}(color, gray.width, gray.height);
            std::ostringstream row;
            row << std::setprecision(9);
            for (auto box : boxes) {
                auto h = proposal_feature(gray, box);
                float s = head.score(h), c = helmet.score(h);
                row << i << ' ' << box.x << ' ' << box.y << ' ' << box.w << ' ' << box.h << ' ' << s
                    << ' ' << c << ' '
                    << (std::abs(c) < .15f ? 0
                        : c > 0            ? 1
                                           : -1)
                    << '\n';
            }
            output[i] = std::move(row).str();
        }
        std::ofstream out(argv[3]);
        for (auto &s : output)
            out << s;
        if (!out)
            throw std::runtime_error("Cannot write scores");
        return 0;
    }
    if (mode == "detect") {
        if (argc != 7)
            throw std::runtime_error("detect GRAY_PGM RGB_PPM HEAD HELMET THRESHOLD");
        auto gray = image::read_pgm(argv[2]);
        auto color = ColorImage::read(argv[3]);
        auto head = LinearSVM::load(argv[4], 1764), helmet = LinearSVM::load(argv[5], 1764);
        float threshold = std::stof(argv[6]);
        auto boxes = RegionProposer{}(color, gray.width, gray.height);
        std::vector<Detection> scored(boxes.size()), candidates;
#pragma omp parallel for schedule(static)
        for (std::size_t i = 0; i < boxes.size(); ++i) {
            auto h = proposal_feature(gray, boxes[i]);
            float s = head.score(h), c = helmet.score(h);
            scored[i] = {boxes[i], s, c, std::abs(c) < .15f ? 0 : c > 0 ? 1 : -1};
        }
        for (auto d : scored)
            if (d.head_score >= threshold)
                candidates.push_back(d);
        for (auto d : nms(std::move(candidates), .3f, 3))
            std::cout << d.box.x << ' ' << d.box.y << ' ' << d.box.w << ' ' << d.box.h << ' '
                      << d.head_score << ' ' << d.helmet_score << ' ' << d.label << '\n';
        return 0;
    }
    throw std::runtime_error("Unknown ROI command");
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
