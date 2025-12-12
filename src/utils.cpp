#include "utils.hpp"

int readConfigFile(const string& filepath,
                    unordered_map<string, string>& config_map)
{
    ifstream file(filepath);

    // check if file is opened successfully
    if (!file.is_open()) {
        cerr << format("Error: could not open config file: {}\n", filepath);
        return -1;
    }

    string line;
    while(getline(file, line)) {
        // skip empty lines and comments
        if (line.empty() || line[0] == '#' || line[0] == '[') {
            continue; 
        }

        size_t delimiter_pos = line.find('=');
        // skip invalid lines
        if (delimiter_pos == string::npos) {
            cout << format("Warning: Invalid line in config file: {}\n", line);
            continue; 
        }

        string key = line.substr(0, delimiter_pos);
        string value = line.substr(delimiter_pos + 1);

        config_map[key] = value;
    }

    file.close();
    return 0;
}


int loadOnnxModel(const string model_path,
                bool is_cuda,
                cv::dnn::Net& model)
{
    model = cv::dnn::readNetFromONNX(model_path);

    if (is_cuda) {
        cout << "Using CUDA Backend\n";
        model.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
        model.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA);
    }
    else {
        cout << "Using CPU Backend\n";
        model.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        model.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    }
    return 0;
}


int loadClassList(const string filepath,
                vector<string>& class_list)
{
    ifstream ifs(filepath);
    string line;
    while(getline(ifs, line)) {
        class_list.push_back(line);
    }
    ifs.close();
    return 0;
}