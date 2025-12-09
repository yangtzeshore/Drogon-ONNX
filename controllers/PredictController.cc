#include "PredictController.h"
#include "../InferenceManager.h"
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>
#include <drogon/drogon.h>
#include <future> // 引入 std::async

using json = nlohmann::json;

// 在类中定义一个 atomic 计数器
std::atomic<int> active_tasks{0};
const int MAX_PARALLEL_INFERENCE = 4; // 根据显存大小决定

void PredictController::asyncHandleHttpRequest(const HttpRequestPtr& req, std::function<void (const HttpResponsePtr &)> &&callback)
{
    // 1. 解析 Multipart (I/O 线程)
    drogon::MultiPartParser fileParser;
    if (fileParser.parse(req) != 0 || fileParser.getFiles().empty()) {
        auto resp = HttpResponse::newHttpResponse();
        resp->setStatusCode(k400BadRequest);
        resp->setBody("Please upload an image file");
        callback(resp);
        return;
    }

    if (active_tasks >= MAX_PARALLEL_INFERENCE) {
        auto resp = HttpResponse::newHttpResponse();
        resp->setStatusCode(k503ServiceUnavailable); // 告诉压测工具：我过载了
        callback(resp);
        return;
    }
    active_tasks++;

    auto& imageFile = fileParser.getFiles()[0];
    auto fileContent = std::make_shared<std::vector<char>>(
        imageFile.fileData(), 
        imageFile.fileData() + imageFile.fileLength()
    );

    // 2. 使用 std::async 投递到系统线程池进行 CPU 密集计算
    // std::launch::async 确保立即在另一个线程中运行，不阻塞当前的 I/O Event Loop
    std::async(std::launch::async, [fileContent, callback = std::move(callback)]() {
        try {
            // --- 计算线程开始 ---
            
            // 解码
            cv::Mat img = cv::imdecode(*fileContent, cv::IMREAD_COLOR);
            if (img.empty()) {
                auto resp = HttpResponse::newHttpResponse();
                resp->setStatusCode(k400BadRequest);
                resp->setBody("Failed to decode image");
                callback(resp);
                return;
            }

            auto start_time = std::chrono::steady_clock::now();
            // 推理
            auto results = InferenceManager::getInstance().infer(img);
            auto end_time = std::chrono::steady_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count();
            LOG_DEBUG << "Inference completed in " << duration << "ms";

            // 构造结果
            json response_json;
            response_json["status"] = "success";
            json detections = json::array();
            for(const auto& det : results) {
                json j_det;
                j_det["label"] = det.className;
                j_det["confidence"] = det.confidence;
                j_det["box"] = {{"x", det.box.x}, {"y", det.box.y}, {"w", det.box.width}, {"h", det.box.height}};
                detections.push_back(j_det);
            }
            response_json["predictions"] = detections;

            auto resp = HttpResponse::newHttpResponse();
            resp->setContentTypeCode(CT_APPLICATION_JSON);
            resp->setBody(response_json.dump());
            
            // 异步发送响应
            callback(resp);
            
            // --- 计算线程结束 ---
        } catch (const std::exception& e) {
            auto resp = HttpResponse::newHttpResponse();
            resp->setStatusCode(k500InternalServerError);
            resp->setBody(e.what());
            callback(resp);
        }
        
        active_tasks--;
    });
}