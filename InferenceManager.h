// InferenceManager.h
#pragma once
#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp> 
#include <string>
#include <memory>
#include <vector>

// 定义检测结果结构体
struct Detection {
    int class_id;       // 类别ID
    float confidence;   // 置信度
    cv::Rect box;       // 边界框 (x, y, width, height)
    std::string className; // 类别名称 (可选，如果映射表存在)
};

class InferenceManager {
private:
    std::unique_ptr<Ort::Session> session_;
    Ort::Env env_;
    Ort::MemoryInfo memory_info_;
    
    // 模型参数 (YOLOv5s 默认)
    const int input_width_ = 640;
    const int input_height_ = 640;
    const float conf_threshold_ = 0.45f; // 置信度阈值
    const float iou_threshold_ = 0.50f;  // NMS 阈值
    
    // 类别名称列表 (COCO 数据集 80类)
    std::vector<std::string> class_names_ = {
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        // ... (你需要补全 COCO 80类，或者加载你的自定义类别)
        // 为了演示简略，这里只列出部分
    };

    InferenceManager();

    // 内部辅助函数
    std::vector<float> preprocess(const cv::Mat& image, float& ratio, int& dw, int& dh);
    std::vector<Detection> postprocess(const std::vector<float>& output, const std::vector<int64_t>& shape, float ratio, int dw, int dh);

public:
    static InferenceManager& getInstance() {
        static InferenceManager instance;
        return instance;
    }

    void loadModel(const std::string& model_path);

    // 接口直接接收 OpenCV 图像，返回结构化的检测结果
    std::vector<Detection> infer(const cv::Mat& input_image);
};