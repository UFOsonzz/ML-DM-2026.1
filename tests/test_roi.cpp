#include "region_proposal.hpp"
#include <iostream>
using namespace helmet;
void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
int main() try {
  ColorImage im{64, 64, std::vector<image::RGBPixel>(64 * 64, {10, 10, 10})};
  for (int y = 8; y < 40; ++y)
    for (int x = 20; x < 40; ++x)
      im.pixels[y * 64 + x] = {220, 20, 30};
  auto boxes = RegionProposer{}(im, 128, 128);
  auto repeat = RegionProposer{}(im, 128, 128);
  require(!boxes.empty() && boxes.size() == repeat.size(),
          "Deterministic proposal count");
  float best = 0;
  for (std::size_t i = 0; i < boxes.size(); ++i) {
    auto a = boxes[i], b = repeat[i];
    require(a.x == b.x && a.y == b.y && a.w == b.w && a.h == b.h,
            "Deterministic geometry");
    require(a.x >= 0 && a.y >= 0 && a.w > 0 && a.h > 0 && a.x + a.w <= 128 &&
                a.y + a.h <= 128,
            "Proposal bounds");
    best = std::max(best, iou(a, {40, 16, 40, 64}));
  }
  require(best > .99f, "Segmentation must recover isolated colored region and "
                       "coordinate scaling");
  ColorImage flat{16, 16, std::vector<image::RGBPixel>(256, {0, 0, 0})};
  require(!RegionProposer{}(flat, 64, 64).empty(),
          "Constant image must remain valid");
  bool rejected = false;
  try {
    RegionProposer{}(ColorImage{2, 2, {}}, 64, 64);
  } catch (const std::exception &) {
    rejected = true;
  }
  require(rejected, "Invalid storage rejected");
  std::vector<Detection> ds{{{0, 0, 20, 20}, 2, 0, 1},
                            {{1, 1, 20, 20}, 1, 0, 1},
                            {{50, 50, 10, 10}, .5, 0, -1}};
  auto kept = nms(ds, .3f, 3);
  require(kept.size() == 2, "Cap three must allow fewer boxes");
  require(nms({}, .3f, 3).empty(), "Zero candidates yields zero boxes");
  std::cout << "ROI proposal tests passed\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
