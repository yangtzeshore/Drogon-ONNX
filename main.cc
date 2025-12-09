#include <drogon/drogon.h>
#include "InferenceManager.h"

int main() {
    const std::string MODEL_PATH = "/app/cxx/yolov5/yolov5s.onnx"; 
    
    // 1. 加载模型 (耗时操作，启动前完成)
    InferenceManager::getInstance().loadModel(MODEL_PATH);
    
    // 2. 获取 CPU 核心数，配置并发参数
    unsigned int num_cores = std::thread::hardware_concurrency();
    
    // 设置 I/O 线程数。
    // 作为一个计算密集型服务，I/O 线程不需要太多，核心数的一半或者固定 4-8 个通常足够。
    // 剩下的算力留给 compute threads。
    drogon::app().setThreadNum(num_cores > 0 ? num_cores : 4);
    
    // 设置客户端最大连接数，防止服务过载
    drogon::app().setClientMaxBodySize(10 * 1024 * 1024); // 10MB
    
    drogon::app().addListener("0.0.0.0", 8080);
    LOG_INFO << "Server starting with " << drogon::app().getThreadNum() << " threads.";
    
    drogon::app().run();
    return 0;
}