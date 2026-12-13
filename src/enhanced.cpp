#include "enhanced.hpp"
#include "enhanced_io.hpp"
#include <atomic>
#include <chrono>
#include <fcntl.h>
#include <iostream>
#include <map>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif
using namespace helmet;
using namespace helmet::enhanced;
namespace {
struct Truth {
  Box box;
  int label;
};
struct Frame {
  std::string gray, color;
  std::vector<Truth> heads;
  std::vector<Box> bikes;
};
std::vector<Frame> load_frames(const std::string &path) {
  std::ifstream input(path);
  if (!input)
    throw std::runtime_error("Missing enhanced manifest");
  std::vector<Frame> out;
  std::string line;
  while (std::getline(input, line)) {
    std::istringstream row(line);
    Frame r;
    int nh{}, nb{};
    if (!(row >> std::quoted(r.gray) >> std::quoted(r.color) >> nh) || nh < 0 ||
        nh > 1000)
      throw std::runtime_error("Bad enhanced frame");
    for (int i = 0; i < nh; ++i) {
      Truth t;
      if (!(row >> t.box.x >> t.box.y >> t.box.w >> t.box.h >> t.label) ||
          t.box.w <= 0 || t.box.h <= 0 || std::abs(t.label) != 1)
        throw std::runtime_error("Bad head annotation");
      r.heads.push_back(t);
    }
    if (!(row >> nb) || nb < 0 || nb > 1000)
      throw std::runtime_error("Bad bike count");
    for (int i = 0; i < nb; ++i) {
      Box b;
      if (!(row >> b.x >> b.y >> b.w >> b.h) || b.w <= 0 || b.h <= 0)
        throw std::runtime_error("Bad bike annotation");
      r.bikes.push_back(b);
    }
    out.push_back(std::move(r));
  }
  if (out.empty())
    throw std::runtime_error("Empty enhanced manifest");
  return out;
}
struct Samples {
  std::vector<float> x;
  std::vector<int> y;
  int dimensions;
  explicit Samples(int d) : dimensions(d) {};
  void add(std::span<const float> f, int label) {
    if (int(f.size()) != dimensions)
      throw std::runtime_error("Sample dimensions");
    y.push_back(label);
    x.insert(x.end(), f.begin(), f.end());
  }
};
struct Writer {
  std::string name;
  int dimensions;
  std::size_t count = 0;
  std::ofstream labels, features;
  Writer(std::string p, int d)
      : name(std::move(p)), dimensions(d),
        labels(name + ".labels.tmp", std::ios::binary),
        features(name + ".features.tmp", std::ios::binary) {
    if (!labels || !features)
      throw std::runtime_error("Cannot create feature streams");
  }
  void append(const Samples &s) {
    if (s.dimensions != dimensions)
      throw std::runtime_error("Writer dimensions");
    labels.write(reinterpret_cast<const char *>(s.y.data()),
                 s.y.size() * sizeof(int));
    features.write(reinterpret_cast<const char *>(s.x.data()),
                   s.x.size() * sizeof(float));
    count += s.y.size();
  }
  void finish() {
    labels.close();
    features.close();
    std::ofstream out(name + ".tmp", std::ios::binary);
    std::uint64_t header[3] = {0x454e48414e434531ULL, count,
                               std::uint64_t(dimensions)};
    out.write(reinterpret_cast<const char *>(header), 24);
    for (const auto &suffix : {".labels.tmp", ".features.tmp"}) {
      std::ifstream part(name + suffix, std::ios::binary);
      if (part.peek() != std::char_traits<char>::eof())
        out << part.rdbuf();
    }
    out.close();
    if (!out)
      throw std::runtime_error("Feature stream write failure");
    std::filesystem::rename(name + ".tmp", name);
    std::filesystem::remove(name + ".labels.tmp");
    std::filesystem::remove(name + ".features.tmp");
  }
};
struct Mapped {
  int fd = -1;
  void *memory = MAP_FAILED;
  std::size_t bytes = 0, n = 0, d = 0;
  explicit Mapped(const std::string &path) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0)
      throw std::runtime_error("Cannot map feature cache");
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 24) {
      ::close(fd);
      fd = -1;
      throw std::runtime_error("Bad feature cache size");
    }
    bytes = std::size_t(st.st_size);
    memory = ::mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    if (memory == MAP_FAILED) {
      ::close(fd);
      fd = -1;
      throw std::runtime_error("mmap failed");
    }
    auto header = static_cast<const std::uint64_t *>(memory);
    n = header[1];
    d = header[2];
    if (header[0] != 0x454e48414e434531ULL || !n || n > 10000000 || !d ||
        d > 10000 || bytes != 24 + n * 4 + n * d * 4) {
      ::munmap(memory, bytes);
      ::close(fd);
      memory = MAP_FAILED;
      fd = -1;
      throw std::runtime_error("Bad enhanced feature cache");
    }
  }
  ~Mapped() {
    if (memory != MAP_FAILED)
      ::munmap(memory, bytes);
    if (fd >= 0)
      ::close(fd);
  }
  Mapped(const Mapped &) = delete;
  Mapped &operator=(const Mapped &) = delete;
  std::span<const int> labels() const {
    return {
        reinterpret_cast<const int *>(static_cast<const char *>(memory) + 24),
        n};
  }
  std::span<const float> features() const {
    return {reinterpret_cast<const float *>(static_cast<const char *>(memory) +
                                            24 + 4 * n),
            n * d};
  }
};
struct Model {
  std::string role, id;
  int offset;
  LinearSVM svm;
};
std::vector<Model> load_models(const std::string &path) {
  std::ifstream f(path);
  if (!f)
    throw std::runtime_error("Cannot read model bank");
  std::vector<Model> out;
  std::string role, id, file;
  int offset{}, d{};
  while (f >> role >> std::quoted(id) >> offset >> d >> std::quoted(file)) {
    if ((role != "global" && role != "small" && role != "bike" &&
         role != "helmet") ||
        offset < 0 || d <= 0 || offset + d > rich_dim)
      throw std::runtime_error("Invalid model bank");
    if (role != "helmet" && (offset != 0 || d != hog_dim))
      throw std::runtime_error("Head/bike model dimensions");
    auto p = std::filesystem::path(file);
    if (p.is_relative())
      p = std::filesystem::path(path).parent_path() / p;
    out.push_back({role, id, offset, LinearSVM::load(p.string(), d)});
  }
  if (!f.eof())
    throw std::runtime_error("Malformed model bank");
  return out;
}
using Key = std::array<float, 4>;
Key key(Box b) { return {b.x, b.y, b.w, b.h}; }
struct Row {
  Box box;
  bool small, fine;
  std::uint64_t all_mask = 0, coarse_mask = 0;
  std::vector<float> heads, helmets;
};
struct BikeRow {
  Box box;
  std::vector<float> scores;
};
struct Scan {
  std::vector<Row> rows;
  std::vector<BikeRow> bikes;
  std::vector<std::size_t> head_models, bike_models, helmet_models;
  std::size_t proposals = 0, coarse = 0;
  std::vector<int> covered50, covered75, coarse50;
};
Scan scan_frame(const Frame &frame, const std::vector<Model> &bank,
                bool high_resolution, bool classifiers) {
  auto gray = image::read_pgm(frame.gray);
  auto color = read_color(frame.color);
  auto candidates = propose(color, gray.width, gray.height, high_resolution);
  Scan out;
  out.proposals = candidates.heads.size();
  out.coarse = candidates.coarse_count;
  for (std::size_t i = 0; i < bank.size(); ++i) {
    if (bank[i].role == "global" || bank[i].role == "small")
      out.head_models.push_back(i);
    else if (bank[i].role == "bike")
      out.bike_models.push_back(i);
    else
      out.helmet_models.push_back(i);
  }
  if (out.head_models.size() > 60)
    throw std::runtime_error("Too many head models");
  std::vector<std::vector<float>> head_scores(
      candidates.heads.size(),
      std::vector<float>(out.head_models.size(), -1e9f));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
  for (std::size_t i = 0; i < candidates.heads.size(); ++i) {
    auto b = candidates.heads[i];
    bool small = extent(b) <= 96;
    auto h = head_feature(gray, b, small);
    for (std::size_t j = 0; j < out.head_models.size(); ++j) {
      auto &model = bank[out.head_models[j]];
      if (model.role == "global" || small)
        head_scores[i][j] = model.svm.score(h);
    }
  }
  std::map<Key, std::size_t> lookup;
  for (std::size_t i = 0; i < candidates.heads.size(); ++i)
    lookup.emplace(key(candidates.heads[i]), i);
  std::vector<std::uint64_t> all_mask(candidates.heads.size()),
      coarse_mask(candidates.heads.size());
  for (std::size_t j = 0; j < out.head_models.size(); ++j) {
    bool small_expert = bank[out.head_models[j]].role == "small";
    for (bool coarse_only : {false, true})
      for (bool large_only : {false, true}) {
        if (small_expert && large_only)
          continue;
        std::vector<Detection> ranked;
        for (std::size_t i = 0; i < candidates.heads.size(); ++i) {
          auto b = candidates.heads[i];
          if ((small_expert && extent(b) > 96) ||
              (large_only && extent(b) <= 96) ||
              (coarse_only && candidates.fine[i]))
            continue;
          ranked.push_back({b, head_scores[i][j], 0, 0});
        }
        for (auto d : nms(std::move(ranked), .3f, 64)) {
          auto i = lookup.at(key(d.box));
          (coarse_only ? coarse_mask[i] : all_mask[i]) |= std::uint64_t(1) << j;
        }
      }
  }
  for (std::size_t i = 0; i < candidates.heads.size(); ++i)
    if (all_mask[i] || coarse_mask[i]) {
      Row row{candidates.heads[i],
              extent(candidates.heads[i]) <= 96,
              bool(candidates.fine[i]),
              all_mask[i],
              coarse_mask[i],
              head_scores[i],
              {}};
      if (classifiers && !out.helmet_models.empty()) {
        auto f = rich_feature(gray, color, row.box);
        for (auto index : out.helmet_models) {
          const auto &m = bank[index];
          row.helmets.push_back(m.svm.score(
              std::span(f).subspan(m.offset, m.svm.weights.size())));
        }
      }
      out.rows.push_back(std::move(row));
    }
  if (!out.bike_models.empty()) {
    std::vector<std::vector<float>> scores(
        candidates.bikes.size(), std::vector<float>(out.bike_models.size()));
    std::map<Key, std::size_t> ids;
    for (std::size_t i = 0; i < candidates.bikes.size(); ++i)
      ids.emplace(key(candidates.bikes[i]), i);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
    for (std::size_t i = 0; i < candidates.bikes.size(); ++i) {
      auto h = head_feature(gray, candidates.bikes[i], false);
      for (std::size_t j = 0; j < out.bike_models.size(); ++j)
        scores[i][j] = bank[out.bike_models[j]].svm.score(h);
    }
    std::set<std::size_t> keep;
    for (std::size_t j = 0; j < out.bike_models.size(); ++j) {
      std::vector<Detection> rows;
      for (std::size_t i = 0; i < candidates.bikes.size(); ++i)
        rows.push_back({candidates.bikes[i], scores[i][j], 0, 0});
      for (auto d : nms(std::move(rows), .3f, 10))
        keep.insert(ids.at(key(d.box)));
    }
    for (auto i : keep)
      out.bikes.push_back({candidates.bikes[i], scores[i]});
  }
  for (auto gt : frame.heads) {
    float best = 0, coarse = 0;
    for (std::size_t i = 0; i < candidates.heads.size(); ++i) {
      float overlap = iou(gt.box, candidates.heads[i]);
      best = std::max(best, overlap);
      if (!candidates.fine[i])
        coarse = std::max(coarse, overlap);
    }
    out.covered50.push_back(best >= .5f);
    out.covered75.push_back(best >= .75f);
    out.coarse50.push_back(coarse >= .5f);
  }
  return out;
}
struct Extracted {
  Samples global{hog_dim}, small{hog_dim}, helmet{rich_dim}, bike{hog_dim};
  int covered = 0, gt = 0, proposals = 0, conflicts = 0;
};
Extracted extract_frame(const Frame &frame, std::size_t seed,
                        const std::vector<Model> &models, bool mining) {
  Extracted out;
  auto gray = image::read_pgm(frame.gray);
  auto color = read_color(frame.color);
  auto candidates = propose(color, gray.width, gray.height, true);
  out.proposals = int(candidates.heads.size());
  out.gt = int(frame.heads.size());
  std::vector<bool> clean(frame.heads.size(), true);
  for (std::size_t i = 0; i < frame.heads.size(); ++i)
    for (std::size_t j = i + 1; j < frame.heads.size(); ++j)
      if (frame.heads[i].label != frame.heads[j].label &&
          iou(frame.heads[i].box, frame.heads[j].box) >= .5f)
        clean[i] = clean[j] = false;
  for (std::size_t i = 0; i < frame.heads.size(); ++i) {
    auto b = frame.heads[i].box;
    if (b.w / b.h < .25f || b.w / b.h > 1.8f)
      clean[i] = false;
  }
  for (bool c : clean)
    out.conflicts += !c;
  std::vector<std::vector<std::pair<float, Box>>> positives(frame.heads.size());
  std::vector<Box> negatives, small_negatives;
  for (auto b : candidates.heads) {
    float best = 0;
    for (std::size_t i = 0; i < frame.heads.size(); ++i) {
      float overlap = iou(b, frame.heads[i].box);
      best = std::max(best, overlap);
      if (overlap >= .55f)
        positives[i].push_back({overlap, b});
    }
    if (best < .2f) {
      negatives.push_back(b);
      if (extent(b) <= 96)
        small_negatives.push_back(b);
    }
  }
  for (std::size_t i = 0; i < frame.heads.size(); ++i) {
    out.covered += !positives[i].empty();
    if (mining)
      continue;
    auto gt = frame.heads[i];
    auto h = head_feature(gray, gt.box, extent(gt.box) <= 96);
    out.global.add(h, 1);
    if (extent(gt.box) <= 96)
      out.small.add(h, 1);
    if (extent(gt.box) < 32) {
      for (int k = 0; k < 7; ++k) {
        auto b = gt.box;
        float dx = (k & 1 ? .04f : -.04f) * b.w,
              dy = (k & 2 ? .04f : -.04f) * b.h, scale = k & 4 ? 1.08f : .94f;
        b.x += dx - (scale - 1) * b.w / 2;
        b.y += dy - (scale - 1) * b.h / 2;
        b.w *= scale;
        b.h *= scale;
        auto jitter = head_feature(gray, b, true);
        out.global.add(jitter, 1);
        out.small.add(jitter, 1);
      }
    }

    if (clean[i]) {
      out.helmet.add(rich_feature(gray, color, gt.box), gt.label);
      out.helmet.add(rich_feature(gray, color, gt.box, true), gt.label);
      out.helmet.add(
          rich_feature(gray, color, gt.box, false, i % 2 ? .85f : 1.15f),
          gt.label);
    }
    auto &p = positives[i];
    std::stable_sort(p.begin(), p.end(),
                     [](auto a, auto b) { return a.first > b.first; });
    for (std::size_t j = 0; j < std::min<std::size_t>(6, p.size()); ++j) {
      auto [overlap, b] = p[j];
      auto feature = head_feature(gray, b, extent(b) <= 96);
      for (int repeat = 0; repeat < (extent(gt.box) < 32 ? 4 : 1); ++repeat) {
        out.global.add(feature, 1);
        if (extent(b) <= 96)
          out.small.add(feature, 1);
      }
      if (clean[i] && overlap >= .6f)
        out.helmet.add(rich_feature(gray, color, b), gt.label);
    }
  }
  std::mt19937 random(42 + std::uint32_t(seed));
  auto background_samples = [&](std::vector<Box> &boxes, Samples &destination,
                                const std::string &role, int limit) {
    std::shuffle(boxes.begin(), boxes.end(), random);
    std::vector<std::pair<float, Box>> ranked;
    if (mining) {
      auto model = std::find_if(models.begin(), models.end(),
                                [&](const Model &m) { return m.role == role; });
      if (model == models.end())
        throw std::runtime_error("Missing mining model");
      for (auto b : boxes)
        ranked.push_back(
            {model->svm.score(head_feature(
                 gray, b,
                 role == "small" || (role == "global" && extent(b) <= 96))),
             b});
      std::stable_sort(ranked.begin(), ranked.end(),
                       [](auto a, auto b) { return a.first > b.first; });
    }
    for (std::size_t j = 0; j < std::min<std::size_t>(limit, boxes.size());
         ++j) {
      auto b = mining ? ranked[j].second : boxes[j];
      destination.add(head_feature(gray, b,
                                   role == "small" ||
                                       (role == "global" && extent(b) <= 96)),
                      -1);
    }
  };
  background_samples(negatives, out.global, "global", mining ? 16 : 24);
  background_samples(small_negatives, out.small, "small", mining ? 16 : 24);
  std::vector<Box> bike_negatives;
  std::vector<std::vector<std::pair<float, Box>>> bike_positive(
      frame.bikes.size());
  for (auto b : candidates.bikes) {
    float best = 0;
    for (std::size_t i = 0; i < frame.bikes.size(); ++i) {
      float overlap = iou(b, frame.bikes[i]);
      best = std::max(best, overlap);
      if (overlap >= .5f)
        bike_positive[i].push_back({overlap, b});
    }
    if (best < .2f)
      bike_negatives.push_back(b);
  }
  if (!mining)
    for (std::size_t i = 0; i < frame.bikes.size(); ++i) {
      out.bike.add(head_feature(gray, frame.bikes[i], false), 1);
      auto &ps = bike_positive[i];
      std::stable_sort(ps.begin(), ps.end(),
                       [](auto a, auto b) { return a.first > b.first; });
      for (std::size_t j = 0; j < std::min<std::size_t>(6, ps.size()); ++j)
        out.bike.add(head_feature(gray, ps[j].second, false), 1);
    }
  // Missing bike annotations are not evidence that an image is bike-free.
  if (!frame.bikes.empty())
    background_samples(bike_negatives, out.bike, "bike", 16);
  return out;
}
void extract(const std::vector<Frame> &frames, const std::string &folder,
             const std::vector<Model> &bank, bool mining) {
  std::filesystem::create_directories(folder);
  Writer global(folder + "/global.hog", hog_dim),
      small(folder + "/small.hog", hog_dim),
      helmet(folder + "/helmet.hog", rich_dim),
      bike(folder + "/bike.hog", hog_dim);
  long long gt = 0, covered = 0, proposals = 0, conflicts = 0;
  for (std::size_t begin = 0; begin < frames.size(); begin += 16) {
    std::size_t end = std::min(begin + 16, frames.size());
    std::vector<std::unique_ptr<Extracted>> results(end - begin);
    std::vector<std::string> errors(end - begin);
#pragma omp parallel for schedule(dynamic, 1)
    for (std::size_t i = begin; i < end; ++i)
      try {
        results[i - begin] = std::make_unique<Extracted>(
            extract_frame(frames[i], i, bank, mining));
      } catch (const std::exception &e) {
        errors[i - begin] = e.what();
      }
    for (std::size_t i = 0; i < results.size(); ++i) {
      if (!errors[i].empty())
        throw std::runtime_error(errors[i]);
      auto &r = *results[i];
      global.append(r.global);
      small.append(r.small);
      helmet.append(r.helmet);
      bike.append(r.bike);
      gt += r.gt;
      covered += r.covered;
      proposals += r.proposals;
      conflicts += r.conflicts;
    }
    std::cerr << "Features " << end << '/' << frames.size() << '\n';
  }
  global.finish();
  small.finish();
  helmet.finish();
  bike.finish();
  std::cout << "{\"frames\":" << frames.size() << ",\"gt\":" << gt
            << ",\"gt_covered_iou55\":" << covered
            << ",\"proposals\":" << proposals
            << ",\"conflicting_head_labels_skipped_for_classifier\":"
            << conflicts << ",\"global_samples\":" << global.count
            << ",\"small_samples\":" << small.count
            << ",\"helmet_samples\":" << helmet.count
            << ",\"bike_samples\":" << bike.count << "}\n";
}
void write_scan(const std::vector<Frame> &frames,
                const std::vector<Model> &bank, const std::string &path,
                bool hires) {
  std::ofstream output(path);
  if (!output)
    throw std::runtime_error("Cannot write enhanced scan");
  for (std::size_t begin = 0; begin < frames.size(); begin += 16) {
    std::size_t end = std::min(begin + 16, frames.size());
    std::vector<std::string> results(end - begin), errors(end - begin);
#pragma omp parallel for schedule(dynamic, 1)
    for (std::size_t i = begin; i < end; ++i)
      try {
        auto s = scan_frame(frames[i], bank, hires, true);
        std::ostringstream out;
        out << std::setprecision(9);
        out << "G " << i << ' ' << s.proposals << ' ' << s.coarse << ' '
            << s.covered50.size();
        for (std::size_t j = 0; j < s.covered50.size(); ++j)
          out << ' ' << s.covered50[j] << ' ' << s.covered75[j] << ' '
              << s.coarse50[j];
        out << '\n';
        for (auto &r : s.rows) {
          out << "H " << i << ' ' << r.box.x << ' ' << r.box.y << ' ' << r.box.w
              << ' ' << r.box.h << ' ' << r.small << ' ' << r.fine << ' '
              << r.all_mask << ' ' << r.coarse_mask;
          for (float v : r.heads)
            out << ' ' << v;
          for (float v : r.helmets)
            out << ' ' << v;
          out << '\n';
        }
        for (auto &r : s.bikes) {
          out << "B " << i << ' ' << r.box.x << ' ' << r.box.y << ' ' << r.box.w
              << ' ' << r.box.h;
          for (float v : r.scores)
            out << ' ' << v;
          out << '\n';
        }
        if (!s.helmet_models.empty()) {
          auto gray = image::read_pgm(frames[i].gray);
          auto color = read_color(frames[i].color);
          for (std::size_t j = 0; j < frames[i].heads.size(); ++j) {
            auto f = rich_feature(gray, color, frames[i].heads[j].box);
            out << "O " << i << ' ' << j << ' ' << frames[i].heads[j].label;
            for (auto index : s.helmet_models) {
              auto &m = bank[index];
              out << ' '
                  << m.svm.score(
                         std::span(f).subspan(m.offset, m.svm.weights.size()));
            }
            out << '\n';
          }
        }
        results[i - begin] = std::move(out).str();
      } catch (const std::exception &e) {
        errors[i - begin] = e.what();
      }
    for (std::size_t i = 0; i < results.size(); ++i) {
      if (!errors[i].empty())
        throw std::runtime_error(errors[i]);
      output << results[i];
    }
    std::cerr << "Scan " << end << '/' << frames.size() << '\n';
  }
  if (!output)
    throw std::runtime_error("Enhanced scan write failure");
}
} // namespace
int main(int argc, char **argv) try {
  std::cout << std::setprecision(9);
  if (argc < 2)
    throw std::runtime_error("enhanced_cli extract|mine|fit|scan|detect ...");
  std::string command = argv[1];
  if (command == "extract" || command == "mine") {
    if ((command == "extract" && argc != 4) || (command == "mine" && argc != 5))
      throw std::runtime_error(
          "extract MANIFEST DIRECTORY | mine MANIFEST DIRECTORY BANK");
    extract(load_frames(argv[2]), argv[3],
            command == "mine" ? load_models(argv[4]) : std::vector<Model>{},
            command == "mine");
    return 0;
  }
  if (command == "fit") {
    if (argc != 8)
      throw std::runtime_error("fit CACHE MODEL OFFSET DIM COST EPOCHS");
    Mapped cache(argv[2]);
    int offset = std::stoi(argv[4]), dim = std::stoi(argv[5]);
    if (offset < 0 || dim <= 0 || std::size_t(offset + dim) > cache.d)
      throw std::runtime_error("Feature slice bounds");
    std::vector<float> packed;
    std::span<const float> x = cache.features();
    if (offset != 0 || std::size_t(dim) != cache.d) {
      packed.resize(cache.n * dim);
      for (std::size_t i = 0; i < cache.n; ++i)
        std::copy_n(x.data() + i * cache.d + offset, dim,
                    packed.data() + i * dim);
      x = packed;
    }
    LinearSVM model(dim);
    auto r =
        model.fit(x, cache.labels(), std::stof(argv[6]), std::stoi(argv[7]));
    model.save(argv[3]);
    std::cout << "{\"samples\":" << cache.n << ",\"dimensions\":" << dim
              << ",\"epochs\":" << r.epochs << ",\"objective\":" << r.objective
              << ",\"duality_gap\":" << r.gap
              << ",\"projected_gradient\":" << r.projected_gradient
              << ",\"converged\":" << (r.converged ? "true" : "false") << "}\n";
    return 0;
  }
  if (command == "scan") {
    if (argc != 6)
      throw std::runtime_error("scan MANIFEST BANK OUTPUT HIRES");
    write_scan(load_frames(argv[2]), load_models(argv[3]), argv[4],
               std::stoi(argv[5]) != 0);
    return 0;
  }
  if (command == "detect") {
    if (argc != 16)
      throw std::runtime_error(
          "detect GRAY RGB BANK GLOBAL_ID SMALL_ID HELMET_ID BIKE_ID GLOBAL_T "
          "SMALL_T HELMET_T PENALTY BIKE_T SMALL_ENABLE HIRES");
    auto bank = load_models(argv[4]);
    bool small_enable = std::stoi(argv[14]) != 0,
         hires = std::stoi(argv[15]) != 0;
    float gt = std::stof(argv[9]), st = std::stof(argv[10]),
          ct = std::stof(argv[11]), penalty = std::stof(argv[12]),
          bt = std::stof(argv[13]);
    auto find = [&](const std::vector<std::size_t> &ids,
                    const std::string &id) {
      for (std::size_t j = 0; j < ids.size(); ++j)
        if (bank[ids[j]].id == id)
          return int(j);
      throw std::runtime_error("Selected model absent: " + id);
    };
    Frame f{argv[2], argv[3], {}, {}};
    auto result = scan_frame(f, bank, hires, false);
    int gi = find(result.head_models, argv[5]),
        si = small_enable ? find(result.head_models, argv[6]) : -1,
        ci = find(result.helmet_models, argv[7]),
        bi = penalty > 0 ? find(result.bike_models, argv[8]) : -1;
    std::vector<Detection> candidates;
    for (const auto &row : result.rows) {
      int index = small_enable && row.small ? si : gi;
      auto mask = hires ? row.all_mask : row.coarse_mask;
      if (!(mask & (std::uint64_t(1) << index)))
        continue;
      float score = row.heads[index] - (small_enable && row.small ? st : gt);
      bool supported = bi < 0;
      if (bi >= 0)
        for (const auto &b : result.bikes)
          if (b.scores[bi] >= bt && rider_support(row.box, b.box)) {
            supported = true;
            break;
          }
      if (!supported)
        score -= penalty;
      if (score >= 0)
        candidates.push_back({row.box, score, 0, 0});
    }
    auto kept = nms(std::move(candidates), .3f, 3);
    auto gray = image::read_pgm(f.gray);
    auto color = read_color(f.color);
    const auto &classifier = bank[result.helmet_models[ci]];
    for (auto d : kept) {
      auto feature = rich_feature(gray, color, d.box);
      d.helmet_score = classifier.svm.score(std::span(feature).subspan(
          classifier.offset, classifier.svm.weights.size()));
      d.label = d.helmet_score >= ct ? 1 : -1;
      std::cout << d.box.x << ' ' << d.box.y << ' ' << d.box.w << ' ' << d.box.h
                << ' ' << d.head_score << ' ' << d.helmet_score << ' '
                << d.label << '\n';
    }
    return 0;
  }
  throw std::runtime_error("Unknown enhanced command");
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
