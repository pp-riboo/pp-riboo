// Android implementation of the reviewed 31146 site comparison. Top-left image coordinates.
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

using namespace cv;
using std::vector;
using std::array;
extern "C" const unsigned char riboo_anchors[];

struct Anchor {
    int step, h, w;
    vector<Point2f> site, points;
    Mat features;
};

static const vector<Anchor>& anchors() {
    static const vector<Anchor> bank = []() {
        vector<Anchor> result;
        auto cursor=riboo_anchors;
        auto integer=[&](){int value; std::memcpy(&value,cursor,4); cursor+=4; return value;};
        auto points=[&](int size){
            vector<Point2f> out(size);
            std::memcpy(out.data(),cursor,size*8); cursor+=size*8; return out;
        };
        int records=integer();
        for(int i=0;i<records;i++){
            Anchor a;
            a.step=integer(); a.h=integer(); a.w=integer();
            int sites=integer(), count=integer();
            a.site=points(sites); a.points=points(count);
            Mat bytes(count,128,CV_8U,const_cast<unsigned char*>(cursor));
            bytes.convertTo(a.features,CV_32F); cursor+=count*128;
            result.push_back(std::move(a));
        }
        return result;
    }();
    return bank;
}

static Mat cropTruck(const Mat& img, Rect2d& bounds) {
    Mat small,hsv,dark,saturated,mask,labels,stats,centers;
    const double ratio=480./std::max(img.cols,img.rows);
    resize(img,small,Size(),ratio,ratio,ratio<1?INTER_AREA:INTER_CUBIC);
    cvtColor(small,hsv,COLOR_BGR2HSV);
    inRange(hsv,Scalar(0,0,0),Scalar(180,255,117),dark);
    inRange(hsv,Scalar(0,86,0),Scalar(180,255,214),saturated);
    bitwise_or(dark,saturated,mask);
    mask.rowRange(0,int(mask.rows*.265)).setTo(0);
    mask.rowRange(int(mask.rows*.84),mask.rows).setTo(0);
    morphologyEx(mask,mask,MORPH_CLOSE,Mat::ones(7,7,CV_8U));
    const int n=connectedComponentsWithStats(mask,labels,stats,centers);
    int best=0,area=0;
    for(int i=1;i<n;i++){
        const double x=centers.at<double>(i,0)/mask.cols,y=centers.at<double>(i,1)/mask.rows;
        int size=stats.at<int>(i,CC_STAT_AREA);
        if(std::abs(x-.5)<.44 && y>.32 && y<.78 && size>.003*mask.total() && size>area){best=i;area=size;}
    }
    if(!best)return {};
    const int* s=stats.ptr<int>(best);
    auto x=[&](double n){return std::clamp(n/mask.cols,0.,1.);};
    auto y=[&](double n){return std::clamp(n/mask.rows,0.,1.);};
    Point2d lo(x(s[0]-.09*s[2]),y(s[1]-.12*s[3]));
    Point2d hi(x(s[0]+1.09*s[2]),y(s[1]+1.12*s[3]));
    bounds=Rect2d(lo,hi);
    Rect pixel(Point(cvRound(lo.x*img.cols),cvRound(lo.y*img.rows)),Point(cvRound(hi.x*img.cols),cvRound(hi.y*img.rows)));
    if(pixel.width<5 || pixel.height<5)return {};
    Mat cropped=img(pixel);
    const double down=720./std::max(cropped.rows,cropped.cols);
    if(down>=1)return cropped;
    Mat resized; resize(cropped,resized,Size(),down,down,INTER_AREA); return resized;
}

struct Fit { double score=0, scale=0; vector<Point2f> xy; };
static Fit registerSite(const Anchor& a,const vector<KeyPoint>& kp,const Mat& desc,Size target){
    Fit fit;
    vector<vector<DMatch>> pairs;
    BFMatcher(NORM_L2).knnMatch(a.features,desc,pairs,2);
    vector<DMatch> matches;
    for(auto& p:pairs)if(p.size()==2 && p[0].distance<.74*p[1].distance)matches.push_back(p[0]);
    std::stable_sort(matches.begin(),matches.end(),[](auto& x,auto& y){return x.distance<y.distance;});
    vector<bool> used(kp.size());
    Point2f center; for(auto p:a.site)center+=p; center*=1.f/a.site.size();
    struct Pair{Point2f from,to; double d;};
    vector<Pair> local;
    for(auto& m:matches){
        if(used[m.trainIdx])continue;
        used[m.trainIdx]=true;
        auto p=a.points[m.queryIdx];
        local.push_back({p,kp[m.trainIdx].pt,std::hypot((p.x-center.x)/a.w,(p.y-center.y)/a.h)});
    }
    if(local.size()<10)return fit;
    std::stable_sort(local.begin(),local.end(),[](auto& x,auto& y){return x.d<y.d;});
    if(local.size()>60)local.resize(60);
    vector<Point2f> from,to,hull,in;
    for(auto& m:local){from.push_back(m.from);to.push_back(m.to);}
    Mat mask, affine=estimateAffine2D(from,to,mask,RANSAC,std::max(2.8,.012*std::max(target.width,target.height)),2000,.995);
    if(affine.empty())return fit;
    vector<double> near;
    for(size_t i=0;i<local.size();i++)if(mask.ptr<uchar>()[i]){in.push_back(from[i]);near.push_back(local[i].d);}
    double fraction=double(in.size())/local.size();
    if(in.size()<9 || fraction<.42 || near[3]>.27)return fit;
    Mat linear=affine.colRange(0,2),sv;
    SVD::compute(linear,sv);
    if(determinant(linear)<=0 || sv.at<double>(0)>2.2*sv.at<double>(1))return fit;
    convexHull(in,hull); if(contourArea(hull)<.014*a.w*a.h)return fit;
    vector<Point2f> xy; transform(a.site,xy,affine);
    for(auto p:xy)if(p.x<0||p.y<0||p.x>=target.width||p.y>=target.height)return fit;
    fit.xy=xy;fit.scale=mean(sv)[0];fit.score=in.size()*std::sqrt(fraction)/(1+.75*(near[0]+near[1]+near[2]+near[3]));
    return fit;
}

static double neutralDisk(const Mat& bgr,Point2f pt,double r){
    int hit=0, count=0;
    for(int y=std::max(0,int(pt.y-r));y<=std::min(bgr.rows-1,int(pt.y+r));y++)
        for(int x=std::max(0,int(pt.x-r));x<=std::min(bgr.cols-1,int(pt.x+r));x++){
            if((x-pt.x)*(x-pt.x)+(y-pt.y)*(y-pt.y)>=r*r)continue;
            auto v=bgr.at<Vec3b>(y,x);
            hit+=std::max({v[0],v[1],v[2]})-std::min({v[0],v[1],v[2]})<45 && int(v[0])+v[1]+v[2]>276;
            count++;
        }
    return count?double(hit)/count:0;
}

static int compareSurface(int step,const Mat& bgr,const vector<Point2f>& xy,double radius){
    if(step==11){
        auto a=neutralDisk(bgr,xy[0],radius),b=neutralDisk(bgr,xy[1],radius),c=neutralDisk(bgr,xy[2],radius);
        if(std::max(a,b)<.28 && c>.65)return 1;
        if(std::min(a,b)>.70 && c<.35)return 2;
        if(std::min(a,b)>.70 && c>.75)return 0;
        return -1;
    }
    vector<Point2f> corners={{0,0},{89,0},{89,25},{0,25}};
    Mat patch,gray;
    warpPerspective(bgr,patch,getPerspectiveTransform(xy,corners),Size(90,26));
    int red=0;
    for(int y=4;y<22;y++)for(int x=4;x<86;x++){
        auto p=patch.at<Vec3b>(y,x); red+=int(p[2])-p[1]>35;
    }
    if(red<=.72*18*82)return -1;
    cvtColor(patch,gray,COLOR_BGR2GRAY);
    vector<int> diff;
    for(int y=5;y<22;y++)for(int x=4;x<80;x++)diff.push_back(std::abs(int(gray.at<uchar>(y,x+6))-gray.at<uchar>(y,x)));
    std::sort(diff.begin(),diff.end());
    double i=.85*(diff.size()-1),contrast=diff[int(i)]*(1-(i-int(i)))+diff[int(std::ceil(i))]*(i-int(i));
    return contrast>10?1:contrast<6?0:-1;
}

extern "C" __attribute__((visibility("default"))) int reviewed_site(const unsigned char* jpg,int length,int step,float* box){
    try{
        if(!jpg || !box || length<32 || (step!=11 && step!=40))return -1;
        Mat frame=imdecode(Mat(1,length,CV_8U,const_cast<unsigned char*>(jpg)),IMREAD_COLOR);
        if(frame.empty())return -1;
        Rect2d bounds; Mat crop=cropTruck(frame,bounds);
        if(crop.empty())return -1;
        auto sift=SIFT::create(1400,3,.016);
        vector<double> scales={1.};
        int extent=std::max(crop.rows,crop.cols);
        if(step==11 && extent>550)scales.push_back(480./extent);
        Fit best;double radius=0;
        for(double ratio:scales){
            Mat scaled=crop,gray,desc;
            if(ratio!=1.)resize(crop,scaled,Size(),ratio,ratio,INTER_AREA);
            cvtColor(scaled,gray,COLOR_BGR2GRAY);
            vector<KeyPoint> kp; sift->detectAndCompute(gray,noArray(),kp,desc);
            if(kp.size()<4)continue;
            for(const auto& a:anchors())if(a.step==step){
                auto fit=registerSite(a,kp,desc,scaled.size());
                if(fit.score<=best.score)continue;
                for(auto& p:fit.xy)p*=1./ratio;
                radius=fit.scale/ratio*std::min(a.h,a.w)*.025;
                best=std::move(fit);
            }
        }
        if(best.xy.empty())return -1;
        int state=compareSurface(step,crop,best.xy,radius);
        if(state<0)return -1;
        double l=1,t=1,r=0,b=0;
        for(auto p:best.xy){double x=p.x/crop.cols,y=p.y/crop.rows;l=std::min(l,x);r=std::max(r,x);t=std::min(t,y);b=std::max(b,y);}
        l=std::max(0.,l-.035);t=std::max(0.,t-.035);r=std::min(1.,r+.035);b=std::min(1.,b+.035);
        box[0]=bounds.x+l*bounds.width;box[1]=bounds.y+t*bounds.height;
        box[2]=(r-l)*bounds.width;box[3]=(b-t)*bounds.height;
        return state;
    }catch(const std::exception&){return -1;}
}
