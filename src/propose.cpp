#include "detector.hpp"
#include <iomanip>
#include <iostream>
#include <sstream>
int main(int argc, char **argv) try {
    if (argc != 4 && argc != 7)
        throw std::runtime_error(
            "propose_cli IMAGE.pgm HEAD_MODEL THRESHOLD [MIN_HEIGHT MAX_HEIGHT ASPECTS_CSV]");
    auto im = image::read_pgm(argv[1]);
    auto head = helmet::LinearSVM::load(argv[2], helmet::HeadLayout::dimensions);
    helmet::Detector detector{head, head, helmet::Mode::plain};
    detector.threshold = std::stof(argv[3]);
    if (!std::isfinite(detector.threshold))
        throw std::runtime_error("Invalid threshold");
    if (argc == 7) {
        detector.min_head = std::stoi(argv[4]);
        detector.max_head = std::stoi(argv[5]);
        detector.aspect_ratios.clear();
        std::stringstream ratios(argv[6]);
        std::string value;
        while (std::getline(ratios, value, ','))
            detector.aspect_ratios.push_back(std::stof(value));
        if (detector.aspect_ratios.empty())
            throw std::runtime_error("Empty aspect ratios");
    }
    std::cout << std::setprecision(9);
    for (auto &d : detector.proposals(im))
        std::cout << d.box.x << ' ' << d.box.y << ' ' << d.box.w << ' ' << d.box.h << ' '
                  << d.head_score << '\n';
} catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
}
