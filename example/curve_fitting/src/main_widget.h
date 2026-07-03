#pragma once

#include <qcombobox.h>
#include <qlabel.h>
#include <qpushbutton.h>
#include <qspinbox.h>
#include <qvector.h>
#include <qwidget.h>

#include <bpnn.h>
#include "plot_widget.h"
#include "train_thread.h"

class MainWidget : public QWidget
{
    Q_OBJECT

public:
    explicit MainWidget(QWidget* parent = nullptr);
    ~MainWidget();

protected:
    bool eventFilter(QObject* obj, QEvent* event) override;

private slots:
    // 散点管理
    void onGeneratePreset();
    void onAddScatterDialog();
    void onScatterPointAdded(double x, double y);
    void onRemoveSelectedScatters();
    void onClearAllScatters();

    // 模型管理
    void onRandomizeModel();
    void onOpenModel();
    void onSaveModel();

    // 训练控制
    void onStartTrain();
    void onStopTrain();

    // 处理训练线程信号
    void onEpochDone(
        int epoch, int epochs, double loss, double lossDelta,
        QVector<double> xs, QVector<double> ys);
    void onTrainFinished(bool isStopped);

    // 推理预测
    void onPredict();

    // X 范围发生变化时刷新曲线
    void onXRangeChanged(double, double);

private:
    void setupTrainGroupUi(QWidget* parent);
    void setupPredictGroupUi(QWidget* parent);
    void setupUi();

    void refreshCurve();
    QVector<double> generateCurveXSamples(int count = 360) const;
    void syncScatters();
    void updateButtonStates();
    bpnn_activation_fn_t selectedHideFn() const;

    static QString activationFnName(bpnn_activation_fn_t fn);

    // 训练区 UI
    PlotWidget*     plotWgt_;
    QListWidget*    scattersWgt_;
    QLabel*         scatterCountLabel_;
    QComboBox*      presetCombo_;
    QSpinBox*       presetCountSpin_;
    QSpinBox*       hideNumSpin_;
    QComboBox*      hideFnCombo_;
    QLabel*         modelInfoLabel_;
    QSpinBox*       epochsSpin_;
    QDoubleSpinBox* lrSpin_;
    QDoubleSpinBox* espSpin_;
    QPushButton*    randomizeBtn_;
    QPushButton*    openModelBtn_;
    QPushButton*    saveModelBtn_;
    QPushButton*    trainBtn_;
    QPushButton*    stopBtn_;
    QLabel*         epochStatusLabel_;
    QLabel*         lossStatusLabel_;
    QLabel*         deltaStatusLabel_;

    // 预测区 UI
    QDoubleSpinBox* predictXSpin_;
    QPushButton*    predictBtn_;
    QLabel*         predictYLabel_;

    // 数据
    QVector<double> scatterXs_;
    QVector<double> scatterYs_;
    bpnn_params_t   params_   = {};
    bool            hasModel_ = false;

    // 训练线程
    TrainThread*    trainThread_ = nullptr;
    bool            isTraining_  = false;
};
