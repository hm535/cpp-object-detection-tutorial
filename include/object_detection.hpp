#include <iostream>
#include <string>
#include <format>
#include <unordered_set>

#include <opencv2/opencv.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudawarping.hpp>

#ifndef OBJECT_DETECTION_HPP_
#define OBJECT_DETECTION_HPP_

using namespace std;

static float confThreshold = 0.25;
static float scoreThreshold = 0.45;
static float nmsThreshold = 0.50;

struct Detection
{
    int class_id{0};
    string class_name{};
    float conf{0.0};
    cv::Rect box{}; //x, y, width, height
};


int letterboxResize(const cv::Mat& input_frame,
            cv::Mat& output_blob,
            const cv::Size& new_size = cv::Size(640, 640));

int runYoloObjectDetection(const cv::Mat& input_blob,
                        cv::dnn::Net& net,
                        cv::Mat& outputs);

int postProcessPredictions(cv::Mat& predictions,
                    const std::vector<std::string>& classes,
                    const cv::Size& original_size,
                    const unordered_set<int>& interested_classes,
                    std::vector<Detection>& detections);

#endif //OBJECT_DETECTION_HPP_