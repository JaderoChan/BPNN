#include "train_thread.h"

TrainThread::TrainThread(QObject* parent)
    : QThread(parent)
{}

void TrainThread::configure(
    bpnn_params_t* params, const QVector<double>& ins, const QVector<double>& labels,
    double learnRate, uint32_t epochs, double esp, const QVector<double>& curveXSamples)
{
    params_        = params;
    ins_           = ins;
    labels_        = labels;
    sampleNum_     = ins.size(); // = labels.size()
    learnRate_     = learnRate;
    epochs_        = epochs;
    esp_           = esp;
    curveXSamples_ = curveXSamples;

    stopFlag_.store(false);
    timer_.restart();
}

void TrainThread::run()
{
    bpnn_train(
        params_, ins_.constData(), labels_.constData(), static_cast<uint32_t>(sampleNum_),
        learnRate_, BPNN_LOSS_FN_MSE, epochs_, esp_,
        nullptr, nullptr, &epochCallback, this);
    emit trainFinished(stopFlag_.load());
}

void TrainThread::epochCallback(
    uint32_t epoch, uint32_t epochs, double currLoss, double lossDelta,
    const bpnnet_t* net, bool* stop, void* userdata)
{
    TrainThread* worker = static_cast<TrainThread*>(userdata);

    *stop = worker->stopFlag_.load();

    constexpr qint64 EMIT_INTERVAL = 100;
    if (worker->timer_.elapsed() < EMIT_INTERVAL && epoch != epochs)
        return;
    worker->timer_.restart();

    const QVector<double>& xs = worker->curveXSamples_;
    QVector<double> ys(xs.size());
    for (size_t i = 0; i < xs.size(); ++i)
        bpnn_predict(net->params, &xs[i], &ys[i]);

    emit worker->epochDone(
        static_cast<int>(epoch), static_cast<int>(epochs),
        currLoss, lossDelta, xs, ys);
}
