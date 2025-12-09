// InferenceManager.cc
#include "InferenceManager.h"
#include <drogon/drogon.h>

InferenceManager::InferenceManager() 
    : env_(ORT_LOGGING_LEVEL_WARNING, "AITrackingService"),
      memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {}

void InferenceManager::loadModel(const std::string& model_path) {
    LOG_INFO << "Starting ONNX Runtime model loading (GPU Mode)...";
    Ort::SessionOptions session_options;

    // 1. 依然保持低 CPU 占用，把 CPU 留给图片解码和网络 IO
    session_options.SetIntraOpNumThreads(1); 
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    // 2. 强制配置 CUDA
    OrtCUDAProviderOptions cuda_options;
    cuda_options.device_id = 0; // 使用 0 号显卡
    // cuda_options.arena_extend_strategy = 0; // 可选：显存策略
    // cuda_options.gpu_mem_limit = 2 * 1024 * 1024 * 1024; // 可选：限制显存占用 2GB

    try {
        session_options.AppendExecutionProvider_CUDA(cuda_options);
    } catch (const Ort::Exception& e) {
        LOG_FATAL << "Failed to configure CUDA provider: " << e.what();
        // 既然是为了跑 GPU，如果 CUDA 失败，应该直接终止程序，而不是降级到 CPU
        throw; 
    }

    session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), session_options);
    LOG_INFO << "Model loaded successfully on GPU!";
}

// 1. 预处理：Letterbox (保持宽高比缩放) + HWC -> CHW + 归一化
std::vector<float> InferenceManager::preprocess(const cv::Mat& img, float& ratio, int& dw, int& dh) {
    // Step 1: Letterbox resize
    // 目的是把图片缩放到 640x640，同时保持长宽比，不足的地方填充灰色
    int w = img.cols;
    int h = img.rows;
    float scale = std::min((float)input_width_ / w, (float)input_height_ / h);
    ratio = scale; // 记录缩放比例，用于后续还原坐标
    
    int new_w = std::round(w * scale);
    int new_h = std::round(h * scale);
    
    dw = (input_width_ - new_w) / 2;
    dh = (input_height_ - new_h) / 2;

    cv::Mat resized_img;
    cv::resize(img, resized_img, cv::Size(new_w, new_h));
    
    // 填充边界
    cv::Mat padded_img;
    cv::copyMakeBorder(resized_img, padded_img, 
        dh, input_height_ - new_h - dh, 
        dw, input_width_ - new_w - dw, 
        cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114)
    );

    // Step 2: HWC -> CHW, BGR -> RGB, Normalize 0-1
    // ONNX Runtime 需要 float 数组，并且维度顺序是 [Batch, Channels, Height, Width]
    std::vector<float> input_tensor_values;
    input_tensor_values.resize(1 * 3 * input_height_ * input_width_);

    // 归一化并改变布局
    // 这是一个相对耗时的操作，OpenCV 的 blobFromImage 也可以做，但为了展示细节我们手动写
    for (int c = 0; c < 3; c++) {
        for (int i = 0; i < input_height_; i++) {
            for (int j = 0; j < input_width_; j++) {
                // padded_img 是 BGR，我们需要 RGB (所以 c=0 取 B->2, c=1 取 G->1, c=2 取 R->0 ?)
                // YOLOv5 通常使用 RGB 训练。OpenCV 默认是 BGR。
                // 像素值索引: (i * input_width_ + j) * 3 + (2 - c) 
                // 2-c 实现了 BGR 到 RGB 的转换
                float val = padded_img.at<cv::Vec3b>(i, j)[2 - c]; 
                input_tensor_values[c * input_height_ * input_width_ + i * input_width_ + j] = val / 255.0f;
            }
        }
    }
    return input_tensor_values;
}

// 2. 后处理：解析 YOLO 输出 -> NMS -> 还原坐标
std::vector<Detection> InferenceManager::postprocess(const std::vector<float>& output, 
    const std::vector<int64_t>& shape, float ratio, 
    int dw, int dh) {

    std::vector<int> class_ids;
    std::vector<float> confidences;
    std::vector<cv::Rect> boxes;

    // Output Shape: [1, 25200, 85] (Batch, Anchors, xywh+obj+classes)
    int anchors = shape[1]; // 25200
    int dimensions = shape[2]; // 85

    // 遍历每一个 Anchor
    for (int i = 0; i < anchors; ++i) {
        const float* row_ptr = output.data() + i * dimensions;
        
        float obj_conf = row_ptr[4]; 
        if (obj_conf < conf_threshold_) continue;

        // 找出类别得分最高的
        float max_class_score = 0;
        int max_class_id = -1;
        for (int j = 5; j < dimensions; ++j) {
            if (row_ptr[j] > max_class_score) {
                max_class_score = row_ptr[j];
                max_class_id = j - 5;
            }
        }

        // 最终得分 = 有物体概率 * 属于某类别的概率
        float final_score = obj_conf * max_class_score;
        if (final_score >= conf_threshold_) {
            // 解析坐标 (cx, cy, w, h) -> 相对于 640x640 模型输入的
            float cx = row_ptr[0];
            float cy = row_ptr[1];
            float w = row_ptr[2];
            float h = row_ptr[3];

            // 还原坐标到原图
            // 1. 去掉 padding
            float r_cx = (cx - dw) / ratio;
            float r_cy = (cy - dh) / ratio;
            float r_w = w / ratio;
            float r_h = h / ratio;

            // 2. 转为左上角 x, y
            int left = (int)(r_cx - r_w / 2);
            int top = (int)(r_cy - r_h / 2);
            int width = (int)r_w;
            int height = (int)r_h;

            class_ids.push_back(max_class_id);
            confidences.push_back(final_score);
            boxes.push_back(cv::Rect(left, top, width, height));
        }
    }

    // NMS (非极大值抑制) - 去重
    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, confidences, conf_threshold_, iou_threshold_, indices);

    std::vector<Detection> results;
    for (int idx : indices) {
        Detection det;
        det.class_id = class_ids[idx];
        det.confidence = confidences[idx];
        det.box = boxes[idx];
        if(det.class_id < class_names_.size()) {
            det.className = class_names_[det.class_id];
        } else {
            det.className = "unknown";
        }
        results.push_back(det);
    }
    return results;
}

std::vector<Detection> InferenceManager::infer(const cv::Mat& input_image) {
    if (!session_ || input_image.empty()) return {};

    float ratio;
    int dw, dh;
    
    // 1. 预处理
    std::vector<float> input_data = preprocess(input_image, ratio, dw, dh);
    std::vector<int64_t> input_shape = {1, 3, input_height_, input_width_};

    // 2. ONNX Runtime 推理
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info_, input_data.data(), input_data.size(), input_shape.data(), input_shape.size()
    );

    const char* input_names[] = {"images"}; 
    const char* output_names[] = {"output0"}; 

    try {
        auto output_tensors = session_->Run(
            Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1
        );

        float* floatarr = output_tensors[0].GetTensorMutableData<float>();
        auto output_info = output_tensors[0].GetTensorTypeAndShapeInfo();
        std::vector<int64_t> output_shape = output_info.GetShape();
        
        std::vector<float> raw_output(floatarr, floatarr + output_info.GetElementCount());

        // 3. 后处理
        return postprocess(raw_output, output_shape, ratio, dw, dh);

    } catch (const Ort::Exception& e) {
        LOG_ERROR << "Inference Failed: " << e.what();
        return {};
    }
}