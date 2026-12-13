#pragma once
#include "detector.hpp"
namespace helmet {
// Optional M2 prior. Fit only from real paired head/torso annotations on train.
struct SpatialPrior {
    std::array<double,2> mean{};
    std::array<double,3> inverse_covariance{1,0,1};
    static SpatialPrior fit(std::span<const std::array<double,2>> offsets,double ridge=1e-3) {
        if(offsets.size()<3 || !(ridge>0))throw std::runtime_error("Prior needs >=3 paired examples and positive ridge");
        SpatialPrior p;
        for(auto x:offsets)for(int j=0;j<2;++j){if(!std::isfinite(x[j]))throw std::runtime_error("Nonfinite offset");p.mean[j]+=x[j]/offsets.size();}
        double a=ridge,b=0,c=ridge;
        for(auto x:offsets){double dx=x[0]-p.mean[0],dy=x[1]-p.mean[1];a+=dx*dx/(offsets.size()-1);b+=dx*dy/(offsets.size()-1);c+=dy*dy/(offsets.size()-1);}
        double det=a*c-b*b;p.inverse_covariance={c/det,-b/det,a/det};return p;
    }
    double distance(Box head,Box torso) const {
        if(torso.w<=0 || torso.h<=0)throw std::runtime_error("Invalid torso");
        double x=(head.x+head.w/2-torso.x-torso.w/2)/torso.w-mean[0];
        double y=(head.y+head.h/2-torso.y-torso.h/2)/torso.h-mean[1];
        return inverse_covariance[0]*x*x+2*inverse_covariance[1]*x*y+inverse_covariance[2]*y*y;
    }
};
struct ScoreCalibration {
    float mean{},scale=1;
    float operator()(float score)const {if(!(scale>0))throw std::runtime_error("Invalid calibration scale");return (score-mean)/scale;}
};
inline std::vector<Detection> apply_spatial_prior(std::vector<Detection> heads,std::span<const Detection> torsos,const SpatialPrior& prior,ScoreCalibration head_calibration,ScoreCalibration torso_calibration,float alpha=.25f,float lambda=.1f) {
    for(auto& head:heads) {
        float base=head_calibration(head.head_score),best=-std::numeric_limits<float>::infinity();
        for(auto& torso:torsos) {
            double distance=prior.distance(head.box,torso.box);
            if(distance<=9)best=std::max(best,base+alpha*torso_calibration(torso.head_score)-lambda*float(distance)/2);
        }
        // Missing/occluded torso does not eliminate independent head evidence.
        head.head_score=std::isfinite(best)?best:base;
    }
    return nms(std::move(heads));
}
}
