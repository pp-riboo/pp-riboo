// Match the printed truck and helicopter, rectify the front and score its visible packaging.
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <set>
#include <tuple>
#include <vector>

namespace {
float readFloat(const unsigned char* data) {
    float value;
    std::memcpy(&value,data,sizeof(value));
    return value;
}

bool suggest(const unsigned char* jpeg,int length,const unsigned char* model,int size) {
    constexpr int width=480, height=360, features=11, header=8+4*(features+2);
    if (!jpeg || !model || length<4 || size<header || std::memcmp(model,"BXP1",4)) return false;
    int n;
    std::memcpy(&n,model+4,4);
    if(n<8 || n>4096 || size!=header+n*137) return false;
    std::vector<cv::Point2f> ref;
    std::vector<unsigned char> zones;
    cv::Mat descriptors(n,128,CV_32F);
    for(int i=0;i<n;i++) {
        const auto* row=model+header+i*137;
        ref.emplace_back(readFloat(row),readFloat(row+4));
        zones.push_back(row[8]);
        if(zones.back()!=1 && zones.back()!=2) return false;
        for(int d=0;d<128;d++) descriptors.at<float>(i,d)=row[9+d];
    }
    cv::Mat bytes(1,length,CV_8U,const_cast<unsigned char*>(jpeg));
    cv::Mat photo=cv::imdecode(bytes,cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
    if(photo.empty()) return false;
    double scale=700.0/std::max(photo.cols,photo.rows);
    if(scale<1) cv::resize(photo,photo,cv::Size(),scale,scale,cv::INTER_AREA);
    cv::Mat gray,desc;
    cv::cvtColor(photo,gray,cv::COLOR_BGR2GRAY);
    std::vector<cv::KeyPoint> points;
    cv::SIFT::create(1400,3,.024)->detectAndCompute(gray,cv::noArray(),points,desc);
    if(points.size()<8) return false;
    std::vector<std::vector<cv::DMatch>> neighbors;
    cv::BFMatcher(cv::NORM_L2).knnMatch(descriptors,desc,neighbors,2);
    std::vector<std::tuple<float,int,int>> ratios;
    for(const auto& pair:neighbors) {
        if(pair.size()!=2 || pair[0].distance>=.77f*pair[1].distance) continue;
        ratios.emplace_back(pair[0].distance/pair[1].distance,pair[0].queryIdx,pair[0].trainIdx);
    }
    std::sort(ratios.begin(),ratios.end());
    std::set<int> used;
    std::vector<cv::Point2f> source,dest;
    std::vector<int> label;
    for(const auto& [ratio,i,j]:ratios) {
        if(!used.insert(j).second) continue;
        source.push_back(ref[i]);dest.push_back(points[j].pt);label.push_back(zones[i]);
    }
    if(source.size()<8) return false;
    cv::Mat inliers;
    auto matrix=cv::findHomography(source,dest,cv::RANSAC,3.2,inliers,1800,.995);
    if(matrix.empty()) return false;
    std::vector<cv::Point2f> corners{{0,0},{width-1,0},{width-1,height-1},{0,height-1}},quad;
    cv::perspectiveTransform(corners,quad,matrix);
    for(auto p:quad) if(!std::isfinite(p.x) || !std::isfinite(p.y) ||
        std::max(std::abs(p.x),std::abs(p.y))>5*std::max(photo.cols,photo.rows)) return false;
    if(!cv::isContourConvex(quad) || cv::contourArea(quad,true)<.009*photo.total()) return false;
    std::array<std::set<std::pair<int,int>>,2> cells;
    std::vector<cv::Point2f> support,hull;
    for(size_t i=0;i<source.size();i++) {
        if(!inliers.at<unsigned char>(int(i))) continue;
        support.push_back(source[i]);
        cells[label[i]-1].emplace(int(source[i].x/16),int(source[i].y/16));
    }
    if(cells[0].size()<2 || cells[1].size()<2) return false;
    cv::convexHull(support,hull);
    cv::Mat shrink=(cv::Mat_<double>(3,3)<<.1,0,0,0,.1,0,0,0,1);
    cv::Mat aligned,visible,warp=shrink*matrix.inv();
    cv::warpPerspective(photo,aligned,warp,{48,36});
    cv::warpPerspective(cv::Mat::ones(photo.size(),CV_8U),visible,warp,{48,36},cv::INTER_NEAREST);
    auto fraction=[&](int kind,cv::Rect r) {
        int have=0,match=0;
        for(int y=r.y;y<r.br().y;y++) for(int x=r.x;x<r.br().x;x++) {
            if(!visible.at<unsigned char>(y,x)) continue;
            auto pix=aligned.at<cv::Vec3b>(y,x);
            int b=pix[0],g=pix[1],red=pix[2];
            bool sky=b>red+.035*255 && g>red+.018*255;
            bool sand=red>b+.04*255 && red>g-.03*255;
            have++;match+=(kind==0?sky:kind==1?sand:(sky||sand));
        }
        return have?double(match)/have:0.;
    };
    double x[features]={std::log1p(cells[0].size()),std::log1p(cells[1].size()),std::log1p(support.size()),
        double(support.size())/source.size(),std::min(1.,6.*cv::contourArea(hull)/(width*height)),
        fraction(0,{12,3,24,7}),fraction(1,{5,27,30,7}),fraction(1,{7,12,9,6}),
        fraction(1,{39,15,8,11}),fraction(2,{10,2,27,30}),cv::mean(visible)[0]};
    double score=readFloat(model+8+4*features);
    for(int i=0;i<features;i++) score+=readFloat(model+8+4*i)*x[i];
    return score>=readFloat(model+12+4*features);
}
}

extern "C" __attribute__((visibility("default"))) int riboo_box_pose(
    const unsigned char* jpeg,int length,const unsigned char* model,int size) {
    try {return suggest(jpeg,length,model,size)?1:0;}
    catch(...) {return 0;}
}
