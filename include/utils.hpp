#include <iostream>
#include <string>
#include <unordered_map>
#include <filesystem>
#include <fstream>
#include <format>

#include <opencv2/opencv.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudawarping.hpp>

#ifndef UTILS_HPP
#define UTILS_HPP

using namespace std;

/**
 * Read config file
 */
int readConfigFile(const string& filepath,
                   unordered_map<string, string>& config_map);

/**
 * Load onnx model
 */
int loadOnnxModel(const string model_path,
                bool is_cuda,
                cv::dnn::Net& model);


int loadClassList(const string filepath,
                vector<string>& class_list);

# endif // UTILS_HPP