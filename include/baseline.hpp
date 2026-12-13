#pragma once
#include "detector.hpp"
namespace helmet {
// M0: three independently trained one-vs-rest linear SVMs share one HOG pyramid.
inline std::vector<Detection> baseline_detect(const image::Gray& im,const LinearSVM& helmet,const LinearSVM& bare,const LinearSVM& background,float threshold=0) {
    std::vector<float> sizes;
    for(float side=24;side<=256 && side<=std::min(im.width,im.height);side*=1.2f) sizes.push_back(side);
    std::vector<std::vector<Detection>> found(sizes.size());
    #pragma omp parallel for schedule(dynamic,1)
    for(std::size_t level=0;level<sizes.size();++level) {
        int w=int(std::lround(im.width*64/sizes[level])),h=int(std::lround(im.height*64/sizes[level]));
        auto scaled=image::crop_resize(im,0,0,float(im.width),float(im.height),w,h);HogGrid grid(scaled);
        float sx=float(im.width)/w,sy=float(im.height)/h;
        for(int y=0;y+7<=grid.rows;++y) for(int x=0;x+7<=grid.cols;++x) {
            float a=grid.score(x,y,helmet.weights,helmet.bias),b=grid.score(x,y,bare.weights,bare.bias);
            float bg=grid.score(x,y,background.weights,background.bias),confidence=std::max(a,b)-bg;
            if(confidence>=threshold) found[level].push_back({{x*8*sx,y*8*sy,64*sx,64*sy},confidence,a-b,a>=b?1:-1});
        }
    }
    std::vector<Detection> all;
    for(auto& rows:found)all.insert(all.end(),rows.begin(),rows.end());
    return nms(std::move(all));
}
}
