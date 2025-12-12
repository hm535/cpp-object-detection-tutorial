#include "object_detection.hpp"

int letterboxResize(const cv::Mat& input_frame,
                cv::Mat& output_blob,
                const cv::Size& new_size)
{
    int max_dim = MAX(input_frame.cols, input_frame.rows);
    cv::Mat padded_frame = cv::Mat::zeros(max_dim, max_dim, CV_8UC3);
    input_frame.copyTo(padded_frame(cv::Rect(0, 0, input_frame.cols, input_frame.rows)));

    cv::dnn::blobFromImage(
        padded_frame,
        output_blob,
        1.0/255.0,
        new_size,
        cv::Scalar(0),
        true,
        false,
        CV_32F
    );

    return 0;
}


int runYoloObjectDetection(const cv::Mat& input_blob,
                        cv::dnn::Net& net,
                        cv::Mat& outputs)
{
    net.setInput(input_blob);

    vector<cv::Mat> predictions;
    net.forward(predictions, net.getUnconnectedOutLayersNames());

    outputs = predictions[0];

    return 0;
}


int postProcessPredictions(cv::Mat& predictions,
                    const std::vector<std::string>& classes,
                    const cv::Size& original_size,
                    const unordered_set<int>& interested_classes,
                    std::vector<Detection>& detections)
{
    int rows = predictions.size[2];
    int dims = predictions.size[1];

    predictions = predictions.reshape(1, dims);
    cv::transpose(predictions, predictions);

    float* data = (float*)predictions.data;

    vector<int> class_ids;
    vector<float> confs;
    vector<cv::Rect> boxes;

    for (int i = 0; i < rows; i++)
    {
        float* class_scores = data + 4;
        cv::Mat scores(1, classes.size(), CV_32FC1, class_scores);
        
        cv::Point class_id;
        double max_class_score;

        cv::minMaxLoc(scores, 0, &max_class_score, 0, &class_id);

        if (max_class_score > scoreThreshold && 
            interested_classes.contains(class_id.x))
            // classes for car, bus, and truck based on coco.txt
        {
            confs.push_back(max_class_score);
            class_ids.push_back(class_id.x);
            
            float w = data[2]; // width
            float h = data[3]; // height
            float x = data[0] - 0.5*w; // convert center x to top left x
            float y = data[1] - 0.5*h; // convert center y to top left y

            float scale = MAX(original_size.width / 640., original_size.height / 640.);

            // bouding boxes are based on 640 x 640 image. Scale back to original size
            int left = int(x * scale);
            int top = int(y * scale);
            int width = w*scale;
            int height = h*scale;

            boxes.push_back(cv::Rect(left, top, width, height));
        }
        data += dims;
    }

    // Run NMS suppression to remove duplicate bounding boxes
    std::vector<int> nms_result;
    cv::dnn::NMSBoxes(boxes, confs, scoreThreshold, nmsThreshold, nms_result);

    for (unsigned long i = 0; i < nms_result.size(); i++)
    {
        int idx = nms_result[i];
        
        Detection detection;
        detection.class_id = class_ids[idx];
        detection.conf = confs[idx];
        detection.class_name = classes[detection.class_id];
        detection.box = boxes[idx];

        detections.push_back(detection);
    }
    return 0;
}