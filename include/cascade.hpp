#pragma once
#include "detector.hpp"
namespace helmet {
struct VerifiedDetection { Detection detection; float verifier_score{}; };
inline std::vector<VerifiedDetection> verify_proposals(const image::Gray& im,std::vector<Detection> proposals,const LinearSVM& verifier,const LinearSVM& classifier,std::size_t limit=100) {
    if(proposals.size()>limit)proposals.resize(limit);
    std::vector<VerifiedDetection> out(proposals.size());
    #pragma omp parallel for schedule(static) if(proposals.size()>16)
    for(std::size_t i=0;i<proposals.size();++i) {
        auto f=proposal_feature(im,proposals[i].box);auto d=proposals[i];d.helmet_score=classifier.score(f);
        d.label=std::abs(d.helmet_score)<.15f?0:(d.helmet_score>0?1:-1);
        out[i]={d,verifier.score(f)};
    }
    return out;
}
inline std::vector<Detection> cascade_select(std::span<const VerifiedDetection> proposals,float verifier_threshold,float alpha,std::size_t cap=3) {
    if(!std::isfinite(verifier_threshold) || !std::isfinite(alpha) || alpha<0 || cap==0 || cap>3) throw std::runtime_error("Invalid cascade selection");
    std::vector<Detection> survivors;
    for(auto& row:proposals)if(row.verifier_score>=verifier_threshold) {
        auto d=row.detection;d.head_score+=alpha*row.verifier_score;survivors.push_back(d);
    }
    auto out=nms(std::move(survivors));if(out.size()>cap)out.resize(cap);return out;
}
}
