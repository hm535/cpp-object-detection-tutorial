#include <iostream>
#include <string>
#include <format>
#include <cstdlib>
#include <unordered_map>
#include <unordered_set>
#include <filesystem>

#include <opencv2/opencv.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudawarping.hpp>

#include "utils.hpp"
#include "object_detection.hpp"

using namespace std;

int main(int argc, char* argv[])
{
    // const cv::String build_info = cv::getBuildInformation();
    // cout << build_info << endl;

    // check if CUDA devices are found
    int cuda_device_count = cv::cuda::getCudaEnabledDeviceCount();
    cout << format("Number of CUDA devices found: {}\n", cuda_device_count);
    bool is_cuda = cuda_device_count > 0 ? true : false;

    // get home dir
    filesystem::path HOME_DIR(getenv("HOME"));

    // read config file
    unordered_map<string, string> config;
    readConfigFile(argv[1], config);

    // load onnx model
    cv::dnn::Net model;
    string model_path(HOME_DIR / config["model"]);
    cout << format("Using model from: {}\n", model_path);
    loadOnnxModel(model_path, is_cuda, model);

    // load class names
    vector<string> class_names;
    string class_path(HOME_DIR / config["classes"]);
    loadClassList(class_path, class_names);

    string video_path(HOME_DIR / config["video"]);
    cout << format("Processing video from: {}\n", video_path);

    cv::VideoCapture cap(video_path);

    if (!cap.isOpened()) {
        cerr << format("Error: Could not open video file {}\n", config["video"]);
    }

    const int FPS = cap.get(cv::CAP_PROP_FPS);
    const int FRAME_WIDTH = cap.get(cv::CAP_PROP_FRAME_WIDTH);
    const int FRAME_HEIGHT = cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    const float WAITKEY_DURATION = 1000./FPS;

    cout << format("FPS of Video: {}\n", FPS);
    cout << format("Frame Width: {}\n", FRAME_WIDTH);
    cout << format("Frame Height: {}\n", FRAME_HEIGHT);

    cv::Size original_size(FRAME_WIDTH, FRAME_HEIGHT);
    unordered_set<int> interested_classes = {0, 1, 2, 3, 5, 8};

    cv::namedWindow("Object Detection", cv::WINDOW_AUTOSIZE);

    while(true) {
        // read next frame 
        cv::Mat raw_frame;
        cap >> raw_frame;

        // break at end of video
        if (raw_frame.empty()) break;

        // letterbox, resize, and normalize
        cv::Mat blob_frame;
        letterboxResize(raw_frame, blob_frame);

        cv::Mat predictions;
        runYoloObjectDetection(blob_frame, model, predictions);

        vector<Detection> detections;
        postProcessPredictions(predictions, class_names, original_size, 
                            interested_classes, detections);

        for (Detection d : detections) {
            cv::rectangle(raw_frame, d.box, cv::Scalar(0,0,255), 2);
        }

        cv::imshow("Object Detection", raw_frame);
        cv::waitKey(WAITKEY_DURATION);
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}