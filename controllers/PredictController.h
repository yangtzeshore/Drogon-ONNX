#pragma once
#include <drogon/HttpSimpleController.h>

using namespace drogon;

class PredictController : public drogon::HttpSimpleController<PredictController>
{
  public:
    void asyncHandleHttpRequest(const HttpRequestPtr& req, std::function<void (const HttpResponsePtr &)> &&callback) override;
    
    PATH_LIST_BEGIN
    // 绑定到 POST /api/predict
    PATH_ADD("/api/predict", Post);
    PATH_LIST_END
};
