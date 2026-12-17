// On-device inference for one isolated part. No network or filesystem I/O.
#include <onnxruntime_cxx_api.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <mutex>
#include <vector>

namespace {
constexpr int side = 168, classes = 87;
std::mutex gate;
std::unique_ptr<Ort::Env> env;
std::unique_ptr<Ort::Session> session;

float median(std::vector<unsigned char>& values) {
    const auto halfway=values.begin()+values.size()/2;
    std::nth_element(values.begin(), halfway, values.end());
    if(values.size()%2) return *halfway;
    return (*halfway + *std::max_element(values.begin(), halfway))*.5f;
}

cv::Mat tile(const cv::Mat& im) {
    if(im.rows<8 || im.cols<8) return {};
    std::array<std::vector<unsigned char>,3> borders;
    auto add=[&](int y,int x){ auto p=im.at<cv::Vec3b>(y,x);
        for(int c=0;c<3;++c)borders[c].push_back(p[c]); };
    for(int x=0;x<im.cols;++x){add(0,x);add(im.rows-1,x);}
    for(int y=0;y<im.rows;++y){add(y,0);add(y,im.cols-1);}
    cv::Vec3f background(median(borders[0]),median(borders[1]),median(borders[2]));
    cv::Mat distance(im.size(),CV_32F);
    for(int y=0;y<im.rows;++y)for(int x=0;x<im.cols;++x){
        cv::Vec3f delta=cv::Vec3f(im.at<cv::Vec3b>(y,x))-background;
        distance.at<float>(y,x)=std::sqrt(delta.dot(delta));
    }
    std::vector<float> values(distance.begin<float>(),distance.end<float>());
    size_t k=(values.size()-1)*.8;
    std::nth_element(values.begin(),values.begin()+k,values.end());
    cv::Mat mask=distance>std::clamp(values[k]*.49f,21.f,56.f);
    cv::morphologyEx(mask,mask,cv::MORPH_CLOSE,cv::Mat::ones(3,3,CV_8U));
    cv::Mat labels,stats,centers;
    int n=cv::connectedComponentsWithStats(mask,labels,stats,centers);
    if(n<2)return {};
    int best=1;
    for(int i=2;i<n;++i)if(stats.at<int>(i,4)>stats.at<int>(best,4))best=i;
    const int *r=stats.ptr<int>(best);
    if(r[4]<=.02*im.total() || std::min(r[2],r[3])<=5)return {};
    int pad=std::max(3,cvRound(.055*std::max(r[2],r[3])));
    cv::Rect box=cv::Rect(r[0]-pad,r[1]-pad,r[2]+2*pad,r[3]+2*pad)&cv::Rect(0,0,im.cols,im.rows);
    cv::Mat gray,small;
    cv::cvtColor(im(box),gray,cv::COLOR_BGR2GRAY);
    double scale=152./std::max(gray.rows,gray.cols);
    cv::resize(gray,small,cv::Size(std::max(1,cvRound(gray.cols*scale)),std::max(1,cvRound(gray.rows*scale))),0,0,
               scale<1?cv::INTER_AREA:cv::INTER_LINEAR);
    std::vector<unsigned char> edge;
    for(int x=0;x<small.cols;++x){edge.push_back(small.at<uchar>(0,x));edge.push_back(small.at<uchar>(small.rows-1,x));}
    for(int y=0;y<small.rows;++y){edge.push_back(small.at<uchar>(y,0));edge.push_back(small.at<uchar>(y,small.cols-1));}
    cv::Mat out(side,side,CV_8U,cv::Scalar(static_cast<int>(median(edge))));
    small.copyTo(out(cv::Rect((side-small.cols)/2,(side-small.rows)/2,small.cols,small.rows)));
    return out;
}
}

extern "C" __attribute__((visibility("default"))) int loose_parts_version(){return 1;}

extern "C" __attribute__((visibility("default"))) int loose_parts(const unsigned char* model,int modelSize,
    const unsigned char* jpeg,int size,float* output) {
    try {
        if(!jpeg || !output || size<=0 || size>32*1024*1024)return -1;
        std::lock_guard<std::mutex> lock(gate);
        cv::Mat im=cv::imdecode(cv::Mat(1,size,CV_8U,const_cast<unsigned char*>(jpeg)),cv::IMREAD_COLOR);
        if(im.empty())return -1;
        cv::Mat frame=tile(im);
        if(frame.empty())return 0;
        if(!session){
            if(!model || modelSize<=0)return -1;
            env=std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_ERROR,"parts");
            Ort::SessionOptions options;
            options.SetIntraOpNumThreads(2);
            options.SetInterOpNumThreads(1);
            session=std::make_unique<Ort::Session>(*env,model,modelSize,options);
        }
        cv::Mat rotated;
        cv::rotate(frame,rotated,cv::ROTATE_90_COUNTERCLOCKWISE);
        std::vector<float> inputs(2*side*side);
        for(int i=0;i<side*side;++i){inputs[i]=frame.data[i];inputs[side*side+i]=rotated.data[i];}
        const int64_t shape[]={2,side,side};
        auto memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
        auto tensor=Ort::Value::CreateTensor<float>(memory,inputs.data(),inputs.size(),shape,3);
        const char* in[]={"gray"},*out[]={"logits"};
        auto values=session->Run(Ort::RunOptions{nullptr},in,&tensor,1,out,1);
        if(values[0].GetTensorTypeAndShapeInfo().GetElementCount()!=classes)return -1;
        const float* scores=values[0].GetTensorData<float>();
        for(int i=0;i<classes;++i){if(!std::isfinite(scores[i]))return -1;output[i]=scores[i];}
        return 1;
    } catch(const std::exception&){return -1;}
}
