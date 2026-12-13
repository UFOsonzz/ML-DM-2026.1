#include "enhanced.hpp"
#include "enhanced_io.hpp"
#include <iostream>
#include <sstream>

using namespace helmet;
using namespace helmet::enhanced;

namespace {
struct Frame {
  std::string gray, color;
  std::vector<Box> boxes;
};
std::vector<Frame> frames(const std::string &name) {
  std::ifstream file(name);
  if (!file)
    throw std::runtime_error("Cannot open hybrid ROI manifest");
  std::vector<Frame> result;
  std::string line;
  while (std::getline(file, line)) {
    std::istringstream row(line);
    Frame frame;
    int count{};
    if (!(row >> std::quoted(frame.gray) >> std::quoted(frame.color) >> count) ||
        count < 0 || count > 100000)
      throw std::runtime_error("Invalid hybrid ROI manifest");
    for (int i = 0; i < count; ++i) {
      Box box;
      if (!(row >> box.x >> box.y >> box.w >> box.h) ||
          !std::isfinite(box.x + box.y + box.w + box.h) ||
          box.x < 0 || box.y < 0 || box.w <= 0 || box.h <= 0)
        throw std::runtime_error("Invalid hybrid ROI box");
      frame.boxes.push_back(box);
    }
    std::string extra;
    if (row >> extra)
      throw std::runtime_error("Extra hybrid manifest fields");
    result.push_back(std::move(frame));
  }
  return result;
}
} // namespace

int main(int argc, char **argv) try {
  if (argc != 6 || std::string(argv[1]) != "score")
    throw std::runtime_error(
        "hybrid_features_cli score MANIFEST HOG_MODEL RICH_MODEL OUTPUT");
  auto input = frames(argv[2]);
  auto hog = LinearSVM::load(argv[3], hog_dim);
  auto rich = LinearSVM::load(argv[4], hog_dim + color_dim + lbp_dim);
  std::ofstream output(argv[5]);
  if (!output)
    throw std::runtime_error("Cannot write hybrid scores");
  for (std::size_t begin = 0; begin < input.size(); begin += 16) {
    auto end = std::min(input.size(), begin + 16);
    std::vector<std::string> results(end - begin), errors(end - begin);
#pragma omp parallel for schedule(dynamic, 1)
    for (std::size_t i = begin; i < end; ++i) {
      try {
        std::ostringstream text;
        text << std::setprecision(9);
        if (!input[i].boxes.empty()) {
          auto gray = image::read_pgm(input[i].gray);
          auto color = read_color(input[i].color);
          if (gray.width != color.width || gray.height != color.height)
            throw std::runtime_error("Gray/RGB coordinates differ");
          for (std::size_t j = 0; j < input[i].boxes.size(); ++j) {
            auto box = input[i].boxes[j];
            if (box.x + box.w > gray.width + .01f ||
                box.y + box.h > gray.height + .01f)
              throw std::runtime_error("Hybrid ROI exceeds image bounds");
            auto feature = rich_feature(gray, color, box);
            text << i << ' ' << j << ' '
                 << hog.score(std::span(feature).subspan(hog_dim, hog_dim))
                 << ' '
                 << rich.score(std::span(feature).subspan(hog_dim)) << '\n';
          }
        }
        results[i - begin] = std::move(text).str();
      } catch (const std::exception &e) {
        errors[i - begin] = e.what();
      }
    }
    for (std::size_t i = 0; i < results.size(); ++i) {
      if (!errors[i].empty())
        throw std::runtime_error(errors[i]);
      output << results[i];
    }
    std::cerr << "ROI features " << end << '/' << input.size() << '\n';
  }
  if (!output)
    throw std::runtime_error("Hybrid scores write failed");
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
