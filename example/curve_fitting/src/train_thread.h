#pragma once

#include <atomic>

#include <qelapsedtimer.h>
#include <qobject.h>
#include <qthread.h>
#include <qvector.h>

#include <bpnn.h>

class TrainThread : public QThread
{
    Q_OBJECT

public:
    explicit TrainThread(QObject* parent = nullptr);

    void configure(
        bpnn_params_t* params, const QVector<double>& ins, const QVector<double>& labels,
        double learnRate, uint32_t epochs, double esp, const QVector<double>& curveXSamples);

    void stop() { stopFlag_.store(true); }

signals:
    void epochDone(
        int epoch, int epochs, double currLoss, double lossDelta,
        QVector<double> xs, QVector<double> ys);
    void trainFinished(bool isStopped);

protected:
    void run() override;

private:
    static void epochCallback(
        uint32_t epoch, uint32_t epochs, double currLoss, double lossDelta,
        const bpnnet_t* net, bool* stop, void* userdata);

    bpnn_params_t*    params_     = nullptr;
    QVector<double>   ins_;
    QVector<double>   labels_;
    int               sampleNum_  = 0;
    double            learnRate_  = 0.01;
    uint32_t          epochs_     = 100000;
    double            esp_        = 0.0;
    QVector<double>   curveXSamples_;

    std::atomic<bool> stopFlag_{false};
    QElapsedTimer     timer_;
};
