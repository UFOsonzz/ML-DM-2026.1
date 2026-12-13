#pragma once
#include "HOG.hpp"
#include "SVM.hpp"
#include <queue>
#include <unordered_map>
namespace helmet {
struct Box { float x{},y{},w{},h{}; };
inline float iou(Box a,Box b) {
    float intersection=std::max(0.f,std::min(a.x+a.w,b.x+b.w)-std::max(a.x,b.x))*std::max(0.f,std::min(a.y+a.h,b.y+b.h)-std::max(a.y,b.y));
    float area=a.w*a.h+b.w*b.h-intersection;
    return area>0?intersection/area:0;
}
using Feature=HeadLayout::Feature;
using Map=std::array<float,HeadLayout::rows*HeadLayout::cols>;
inline Map contribution(const Feature& h,const LinearSVM& head) {
    if(head.weights.size()!=h.size()) throw std::runtime_error("Contribution dimensions");
    Map c{};
    for(std::size_t i=0;i<c.size();++i) c[i]=dot(std::span(h).subspan(i*36,36),std::span(head.weights).subspan(i*36,36));
    return c;
}
inline Map attention_map(const Feature& h,const LinearSVM& head) {
    auto raw=contribution(h,head); Map map{};
    constexpr int n=HeadLayout::cols;
    constexpr float kernel[3]={1,2,1};
    for(int y=0;y<n;++y) for(int x=0;x<n;++x) {
        for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx)
            map[y*n+x]+=kernel[dy+1]*kernel[dx+1]*std::max(0.f,raw[std::clamp(y+dy,0,n-1)*n+std::clamp(x+dx,0,n-1)])/16;
    }
    auto [lo,hi]=std::minmax_element(map.begin(),map.end()); float base=*lo,range=*hi-base;
    if(range<1e-6f) map.fill(1.f);
    else for(float& v:map) v=(v-base)/range;
    return map;
}
inline Feature soft_attention(Feature h,const LinearSVM& head,float epsilon=.2f) {
    if(epsilon<0 || epsilon>1) throw std::runtime_error("Attention epsilon must be in [0,1]");
    auto map=attention_map(h,head);
    for(std::size_t b=0;b<map.size();++b) for(int k=0;k<36;++k) h[b*36+k]*=epsilon+(1-epsilon)*map[b];
    return h;
}
inline Box hard_roi(const Feature& h,const LinearSVM& head) {
    auto map=attention_map(h,head);
    if(*std::min_element(map.begin(),map.end())==1) return {0,0,64,64};
    constexpr int n=7; std::array<bool,49> mask{},dilated{},closed{},seen{};
    for(int i=0;i<49;++i) mask[i]=map[i]>=.5f;
    for(int y=0;y<n;++y) for(int x=0;x<n;++x)
        for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx)
            dilated[y*n+x]=dilated[y*n+x] || mask[std::clamp(y+dy,0,n-1)*n+std::clamp(x+dx,0,n-1)];
    closed.fill(true);
    for(int y=0;y<n;++y) for(int x=0;x<n;++x)
        for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx)
            closed[y*n+x]=closed[y*n+x] && dilated[std::clamp(y+dy,0,n-1)*n+std::clamp(x+dx,0,n-1)];
    Box best{0,0,64,64}; float distance=1e9;
    for(int i=0;i<49;++i) if(closed[i] && !seen[i]) {
        std::queue<int> q; q.push(i); seen[i]=true;
        int xmin=6,xmax=0,ymin=6,ymax=0,count=0; float sx=0,sy=0;
        while(!q.empty()) {
            int p=q.front();q.pop(); int x=p%n,y=p/n;
            xmin=std::min(xmin,x);xmax=std::max(xmax,x);ymin=std::min(ymin,y);ymax=std::max(ymax,y);sx+=x;sy+=y;++count;
            for(auto [dx,dy]:std::array<std::pair<int,int>,4>{{{1,0},{-1,0},{0,1},{0,-1}}}) {
                int xx=x+dx,yy=y+dy;
                if(xx>=0 && xx<n && yy>=0 && yy<n && closed[yy*n+xx] && !seen[yy*n+xx]) { seen[yy*n+xx]=true;q.push(yy*n+xx); }
            }
        }
        float d=std::pow(sx/count-3,2)+std::pow(sy/count-3,2);
        if(count>=3 && d<distance) {
            float w=(xmax-xmin+2)*8,hp=(ymax-ymin+2)*8;
            float x=std::max(0.f,xmin*8-.15f*w),y=std::max(0.f,ymin*8-.15f*hp);
            best={x,y,std::min(64.f,(xmax+2)*8+.15f*w)-x,std::min(64.f,(ymax+2)*8+.15f*hp)-y}; distance=d;
        }
    }
    return best;
}
enum class Mode { plain,soft,hard };
inline Mode parse_mode(const std::string& name) {
    if(name=="plain") return Mode::plain;
    if(name=="soft") return Mode::soft;
    if(name=="hard") return Mode::hard;
    throw std::runtime_error("Mode must be plain, soft or hard");
}
inline Feature transform(const image::Gray& patch,const LinearSVM& head,Mode mode) {
    auto h=describe(patch);
    if(mode==Mode::soft) return soft_attention(h,head);
    if(mode==Mode::hard) { auto r=hard_roi(h,head); return describe(image::crop_resize(patch,r.x,r.y,r.w,r.h,64,64)); }
    return h;
}
struct Detection { Box box;float head_score{},helmet_score{};int label{}; };
inline std::vector<Detection> nms(std::vector<Detection> candidates,float threshold=.3f,std::size_t limit=0) {
    if(!(threshold>=0 && threshold<=1))throw std::runtime_error("NMS threshold must be in [0,1]");
    std::stable_sort(candidates.begin(),candidates.end(),[](auto& a,auto& b){return a.head_score>b.head_score;});
    std::vector<Detection> out;
    // A positive IoU requires an intersection, hence a shared spatial bucket.
    // This preserves greedy NMS ordering while skipping disjoint comparisons.
    std::unordered_map<std::uint64_t,std::vector<std::size_t>> buckets;
    std::vector<std::size_t> seen(candidates.size(),0);
    auto key=[](int x,int y){return (std::uint64_t(std::uint32_t(x))<<32)|std::uint32_t(y);};
    std::size_t stamp=0;
    for(auto c:candidates) {
        ++stamp;bool keep=true;
        int x0=int(std::floor(c.box.x/64)),y0=int(std::floor(c.box.y/64));
        int x1=int(std::floor((c.box.x+c.box.w)/64)),y1=int(std::floor((c.box.y+c.box.h)/64));
        for(int y=y0;y<=y1 && keep;++y)for(int x=x0;x<=x1 && keep;++x){
            auto found=buckets.find(key(x,y));if(found==buckets.end())continue;
            for(auto index:found->second)if(seen[index]!=stamp){
                seen[index]=stamp;
                if(iou(c.box,out[index].box)>threshold){keep=false;break;}
            }
        }
        if(keep){
            auto index=out.size();out.push_back(c);
            if(limit && out.size()>=limit)break;
            for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x)buckets[key(x,y)].push_back(index);
        }
    }
    return out;
}
struct PyramidLevel {
    int width{},height{};
    float sx{},sy{};
    Box box(int x,int y) const { return {x*8*sx,y*8*sy,64*sx,64*sy}; }
};
inline std::vector<PyramidLevel> pyramid_levels(const image::Gray& im,int minimum,int maximum,float step,std::span<const float> ratios) {
    if(!(step>1) || !std::isfinite(step) || minimum<8 || maximum<minimum || ratios.empty()) throw std::runtime_error("Invalid pyramid settings");
    std::vector<PyramidLevel> levels;
    for(float ratio:ratios) {
        if(!std::isfinite(ratio) || ratio<.2f || ratio>5.f) throw std::runtime_error("Invalid aspect ratio");
        for(float size=float(minimum);size<=maximum && size<=im.height && size*ratio<=im.width;size*=step) {
            int w=std::max(64,int(std::lround(im.width*64/(size*ratio)))),h=std::max(64,int(std::lround(im.height*64/size)));
            levels.push_back({w,h,float(im.width)/w,float(im.height)/h});
        }
    }
    return levels;
}
inline image::Gray pyramid_image(const image::Gray& im,const PyramidLevel& level) {
    return image::crop_resize(im,0,0,float(im.width),float(im.height),level.width,level.height);
}
inline Feature proposal_feature(const image::Gray& im,Box b) {
    return describe(image::crop_resize(im,b.x,b.y,b.w,b.h,64,64));
}
struct Detector {
    LinearSVM head,helmet;
    Mode mode=Mode::soft;
    float threshold=0,unknown_margin=.15f,pyramid_step=1.2f;
    int min_head=24,max_head=256;
    std::size_t max_detections=0; // Zero preserves unlimited proposals for mining.
    std::size_t proposal_limit=0;
    std::vector<float> aspect_ratios{1.f};
    std::vector<Detection> proposals(const image::Gray& im) const {
        auto levels=pyramid_levels(im,min_head,max_head,pyramid_step,aspect_ratios);
        std::vector<std::vector<Detection>> per_scale(levels.size());
        #pragma omp parallel for schedule(dynamic,1)
        for(std::size_t level=0;level<levels.size();++level) {
            auto resized=pyramid_image(im,levels[level]);
            HogGrid grid(resized);
            for(int y=0;y+7<=grid.rows;++y) for(int x=0;x+7<=grid.cols;++x) {
                float s=grid.score(x,y,head.weights,head.bias);
                if(s>=threshold) per_scale[level].push_back({levels[level].box(x,y),s,0,0});
            }
        }
        std::vector<Detection> candidates;
        for(auto& c:per_scale) candidates.insert(candidates.end(),c.begin(),c.end());
        // Preliminary head NMS bounds expensive ROI recomputation; final boxes retain head extent.
        return nms(std::move(candidates),.3f,proposal_limit);
    }
    std::vector<Detection> run(const image::Gray& im) const {
        auto result=proposals(im);
        if(max_detections && result.size()>max_detections) result.resize(max_detections);
        #pragma omp parallel for schedule(static) if(result.size()>32)
        for(std::size_t i=0;i<result.size();++i) {
            auto& d=result[i]; auto b=d.box;
            auto patch=image::crop_resize(im,b.x,b.y,b.w,b.h,64,64);
            d.helmet_score=helmet.score(transform(patch,head,mode));
            d.label=std::abs(d.helmet_score)<unknown_margin?0:(d.helmet_score>0?1:-1);
        }
        return result;
    }
};
}
