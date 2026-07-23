#include "main_widget.h"

#include <cmath>
#include <cstddef>
#include <random>

#include <qdialog.h>
#include <qevent.h>
#include <qfontdatabase.h>
#include <qframe.h>
#include <qgroupbox.h>
#include <qlayout.h>
#include <qmessagebox.h>
#include <qstyle.h>

// 深色主题样式表
static const char* DARK_STYLESHEET = R"(
QWidget {
    background-color: #1e1e1e;
    color: #d4d4d4;
    font-size: 13px;
}
QGroupBox {
    border: 1px solid #454545;
    border-radius: 4px;
    margin-top: 12px;
    padding-top: 2px;
    font-weight: bold;
    color: #9ab8e0;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0 6px;
    left: 8px;
}
QPushButton {
    background-color: #2d2d2d;
    border: 1px solid #555555;
    border-radius: 4px;
    padding: 4px 12px;
    color: #d4d4d4;
}
QPushButton:hover  { background-color: #3a3a3a; border-color: #787878; }
QPushButton:pressed { background-color: #252525; }
QPushButton:disabled { color: #5a5a5a; border-color: #404040; }
QPushButton:checked { background-color: #1a4a7a; border-color: #4a8ab8; color: #ffffff; }
QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: #2a2a2a;
    border: 1px solid #505050;
    border-radius: 4px;
    padding: 4px 12px;
    color: #d4d4d4
}
QSpinBox::up-button, QDoubleSpinBox::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button {
    background-color: #353535;
    border: none;
    width: 16px;
}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {
    background-color: #454545;
}
QComboBox::drop-down { border: none; background-color: #353535; width: 16px; }
QComboBox QAbstractItemView {
    background-color: #2a2a2a;
    border: 1px solid #505050;
    selection-background-color: #1a4a7a;
    color: #d4d4d4;
}
QListWidget {
    background-color: #242424;
    border: 1px solid #454545;
    border-radius: 4px;
    color: #d4d4d4;
}
QListWidget::item:selected { background-color: #1a4a7a; color: #ffffff; }
QListWidget::item:hover     { background-color: #2e3a4e; }
QScrollArea { border: none; background: transparent; }
QScrollBar:vertical {
    background: #242424; width: 8px; border-radius: 4px;
}
QScrollBar::handle:vertical {
    background: #555555; border-radius: 4px; min-height: 16px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal {
    background: #242424; height: 8px; border-radius: 4px;
}
QScrollBar::handle:horizontal {
    background: #555555; border-radius: 4px; min-width: 16px;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QLabel { color: #d4d4d4; background: transparent; }
QFrame[frameShape="4"], QFrame[frameShape="5"] { color: #454545; }
)";

MainWidget::MainWidget(QWidget* parent)
    : QWidget(parent)
{
    setStyleSheet(DARK_STYLESHEET);
    setupUi();
    updateButtonStates();
}

MainWidget::~MainWidget()
{
    if (trainThread_)
    {
        if (trainThread_->isRunning())
        {
            trainThread_->stop();
            trainThread_->wait(5000);
        }
        delete trainThread_;
        trainThread_ = nullptr;
    }
    bpnn_params_destroy(&params_);
}

bool MainWidget::eventFilter(QObject* obj, QEvent* event)
{
    if (event->type() == QEvent::Wheel)
    {
        event->ignore();
        return true;
    }
    return QWidget::eventFilter(obj, event);
}

// =======
// 散点管理
// =======

void MainWidget::onGeneratePreset()
{
    const int    fn    = presetCombo_->currentIndex();
    const int    count = presetCountSpin_->value();
    const double xMin  = plotWgt_->xLower();
    const double xMax  = plotWgt_->xUpper();

    // ln(x) 要求 x > 0
    if (fn == 1 && xMax <= 0.0)
    {
        QMessageBox::warning(
            this, "Warning",
            "ln(x) requires x > 0. Please adjust the X range to include positive values.");
        return;
    }

    const double effXMin = (fn == 1) ? qMax(xMin, 1e-6) : xMin;
    if (effXMin >= xMax)
    {
        QMessageBox::warning(
            this, "Warning",
            "Effective X range is empty. Please adjust the X range.");
        return;
    }

    // 在有效 x 范围内均匀随机采样
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<double> dist(effXMin, xMax);

    scatterXs_.reserve(scatterXs_.size() + count);
    scatterYs_.reserve(scatterYs_.size() + count);
    for (int i = 0; i < count; ++i)
    {
        const double x = dist(rng);
        double y = 0.0;
        switch (fn)
        {
            case 0: y = std::sin(x);  break; // sin(x)
            case 1: y = std::log(x);  break; // ln(x)
            case 2: y = x * x;        break; // x^2
        }
        scatterXs_.append(x);
        scatterYs_.append(y);
    }

    syncScatters();
    plotWgt_->setScatterPoints(scatterXs_, scatterYs_);
    updateButtonStates();
}

void MainWidget::onAddScatterDialog()
{
    QDialog dlg(this);
    dlg.setWindowTitle("Add Scatter Point");
    dlg.setFixedSize(260, 130);

    QFormLayout* form = new QFormLayout(&dlg);
    form->setContentsMargins(16, 12, 16, 12);
    form->setSpacing(8);

    QDoubleSpinBox* xSpin = new QDoubleSpinBox(&dlg);
    xSpin->setRange(-1e6, 1e6);
    xSpin->setDecimals(6);
    xSpin->setValue(0.0);
    xSpin->setSingleStep(0.1);
    form->addRow("X:", xSpin);

    QDoubleSpinBox* ySpin = new QDoubleSpinBox(&dlg);
    ySpin->setRange(-1e6, 1e6);
    ySpin->setDecimals(6);
    ySpin->setValue(0.0);
    ySpin->setSingleStep(0.1);
    form->addRow("Y:", ySpin);

    QDialogButtonBox* btns = new QDialogButtonBox(
        QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &dlg);
    connect(btns, &QDialogButtonBox::accepted, &dlg, &QDialog::accept);
    connect(btns, &QDialogButtonBox::rejected, &dlg, &QDialog::reject);
    form->addRow(btns);

    if (dlg.exec() == QDialog::Accepted)
        onScatterPointAdded(xSpin->value(), ySpin->value());
}

void MainWidget::onScatterPointAdded(double x, double y)
{
    scatterXs_.append(x);
    scatterYs_.append(y);
    syncScatters();
    plotWgt_->setScatterPoints(scatterXs_, scatterYs_);
    updateButtonStates();
}

void MainWidget::onRemoveSelectedScatters()
{
    const QList<QListWidgetItem*> selected = scattersWgt_->selectedItems();
    if (selected.isEmpty()) return;

    QVector<int> indices;
    indices.reserve(selected.size());
    for (QListWidgetItem* item : selected)
        indices.append(scattersWgt_->row(item));
    std::sort(indices.begin(), indices.end(), std::greater<int>());

    const size_t n = scatterXs_.size();
    for (int idx : indices)
    {
        if (idx >= 0 && idx < n)
        {
            scatterXs_.removeAt(idx);
            scatterYs_.removeAt(idx);
        }
    }

    syncScatters();
    plotWgt_->setScatterPoints(scatterXs_, scatterYs_);
    updateButtonStates();
}

void MainWidget::onClearAllScatters()
{
    if (scatterXs_.isEmpty() || scatterYs_.isEmpty())
        return;

    const auto ret = QMessageBox::question(
        this, "Confirm", "Clear all scatter points?", QMessageBox::Yes | QMessageBox::No);
    if (ret != QMessageBox::Yes) return;

    scatterXs_.clear();
    scatterYs_.clear();
    syncScatters();
    plotWgt_->setScatterPoints(scatterXs_, scatterYs_);
    updateButtonStates();
}

// =======
// 模型管理
// =======

void MainWidget::onRandomizeModel()
{
    bpnn_params_destroy(&params_);
    params_ = {};

    const bpnn_activation_fn_t hideFn  = selectedHideFn();
    const int             hideNum = hideNumSpin_->value();

    if (!bpnn_params_construct_v1(&params_, hideFn, BPNN_ACT_FN_LINEAR, 1, hideNum, 1))
    {
        QMessageBox::critical(this, "Error", "Failed to construct model parameters.");
        hasModel_ = false;
        updateButtonStates();
        return;
    }
    bpnn_params_randomize(&params_);

    hasModel_ = true;
    modelInfoLabel_->setText(
        QString("1 - %1 - 1  |  %2 -> Linear")
        .arg(hideNum)
        .arg(activationFnName(hideFn)));

    refreshCurve();
    updateButtonStates();

    qInfo(
        "Model randomized: %d hidden nodes, %s activation.",
        hideNum, qPrintable(activationFnName(hideFn)));
}

void MainWidget::onOpenModel()
{
    const QString path = QFileDialog::getOpenFileName(
        this, "Open Model File", QString(),
        "Neural Network Model (*.np);;All Files (*)");
    if (path.isEmpty()) return;

    bpnn_params_t tmp = {};
    if (!bpnn_params_load_from_file(&tmp, path.toLocal8Bit().constData()))
    {
        QMessageBox::critical(this, "Error", "Failed to load model from:\n" + path);
        bpnn_params_destroy(&tmp);
        return;
    }

    // 验证模型是否兼容
    if (tmp.in_num != 1 || tmp.out_num != 1)
    {
        QMessageBox::warning(this, "Incompatible Model",
            QString(
                "Loaded model has %1 input(s) and %2 output(s).\n"
                "Curve fitting requires a 1-to-1 regression model.")
            .arg(tmp.in_num).arg(tmp.out_num));
        bpnn_params_destroy(&tmp);
        return;
    }

    bpnn_params_destroy(&params_);
    params_ = tmp;
    hasModel_ = true;

    // 同步更新 UI
    hideNumSpin_->setValue(static_cast<int>(params_.hide_num));
    switch (params_.hide_fn)
    {
        case BPNN_ACT_FN_SIGMOID:    hideFnCombo_->setCurrentIndex(0); break;
        case BPNN_ACT_FN_TANH:       hideFnCombo_->setCurrentIndex(1); break;
        case BPNN_ACT_FN_RELU:       hideFnCombo_->setCurrentIndex(2); break;
        case BPNN_ACT_FN_LEAKY_RELU: hideFnCombo_->setCurrentIndex(3); break;
        case BPNN_ACT_FN_LINEAR:     hideFnCombo_->setCurrentIndex(4); break;
        default: break;
    }

    modelInfoLabel_->setText(
        QString("1 - %1 - 1  |  %2 -> Linear")
        .arg(params_.hide_num)
        .arg(activationFnName(params_.hide_fn)));

    refreshCurve();
    updateButtonStates();

    qInfo("Model loaded from '%s'.", qPrintable(path));
}

void MainWidget::onSaveModel()
{
    if (!hasModel_ || !bpnn_params_valid(&params_))
        return;

    const QString defaultName = QString("1-%1-1-%2-linear-mse.np")
        .arg(params_.hide_num).arg(activationFnName(params_.hide_fn));

    const QString path = QFileDialog::getSaveFileName(
        this, "Save Model File", defaultName, "Neural Network Model (*.np);;All Files (*)");
    if (path.isEmpty()) return;

    if (!bpnn_params_save_to_file(&params_, path.toLocal8Bit().constData()))
    {
        QMessageBox::critical(this, "Error", "Failed to save model to:\n" + path);
        return;
    }

    qInfo("Model saved to '%s'.", qPrintable(path));
}

// =======
// 训练控制
// =======

void MainWidget::onStartTrain()
{
    if (scatterXs_.isEmpty() || scatterYs_.isEmpty())
    {
        QMessageBox::warning(this, "No Data", "Please add scatter points as training data first.");
        return;
    }

    if (!hasModel_ || !bpnn_params_valid(&params_))
    {
        QMessageBox::warning(this, "No Model", "Please randomize or open a model before training.");
        return;
    }

    // 清理上一次的线程
    if (trainThread_)
    {
        trainThread_->wait();
        delete trainThread_;
        trainThread_ = nullptr;
    }

    // 创建新的训练线程
    trainThread_ = new TrainThread();
    trainThread_->configure(
        &params_, scatterXs_, scatterYs_,
        lrSpin_->value(), static_cast<uint32_t>(epochsSpin_->value()), espSpin_->value(),
        generateCurveXSamples());

    connect(trainThread_, &TrainThread::epochDone,
            this, &MainWidget::onEpochDone, Qt::QueuedConnection);
    connect(trainThread_, &TrainThread::trainFinished,
            this, &MainWidget::onTrainFinished, Qt::QueuedConnection);

    isTraining_ = true;
    updateButtonStates();

    epochStatusLabel_->setText("Starting...");
    lossStatusLabel_->setText("—");
    deltaStatusLabel_->setText("—");

    trainThread_->start();

    qInfo(
        "Training started: epochs=%d, lr=%g, esp=%g, samples=%lld.",
        epochsSpin_->value(), lrSpin_->value(), espSpin_->value(),
        static_cast<long long>(scatterXs_.size()));
}

void MainWidget::onStopTrain()
{
    if (!isTraining_ || !trainThread_)
        return;

    trainThread_->stop();
    stopBtn_->setEnabled(false);
    qInfo("Train stopped.");
}

// ==============
// 处理训练线程信号
// ==============

void MainWidget::onEpochDone(
    int epoch, int epochs, double loss, double lossDelta,
    QVector<double> xs, QVector<double> ys)
{
    epochStatusLabel_->setText(QString("%1 / %2").arg(epoch).arg(epochs));
    lossStatusLabel_->setText(QString::number(loss, 'f', 6));
    deltaStatusLabel_->setText(isnan(lossDelta) ? "NaN" : QString::number(lossDelta, 'f', 6));
    plotWgt_->setModelCurve(xs, ys);
}

void MainWidget::onTrainFinished(bool isStopped)
{
    isTraining_ = false;
    updateButtonStates();

    const QString suffix = isStopped ? " [stopped]" : " [done]";
    epochStatusLabel_->setText(epochStatusLabel_->text() + suffix);

    qInfo("Training %s.", isStopped ? "stopped by user" : "completed normally");
}

// =======
// 推理预测
// =======

void MainWidget::onPredict()
{
    if (!hasModel_ || !bpnn_params_valid(&params_))
        return;

    const double x = predictXSpin_->value();
    double y = 0.0;
    if (!bpnn_predict(&params_, &x, &y))
    {
        predictYLabel_->setText("Y = [error]");
        return;
    }
    predictYLabel_->setText(QString("Y = %1").arg(y, 6, 'f', 6));
}

// =====================
// X 范围发生变化时刷新曲线
// =====================

void MainWidget::onXRangeChanged(double, double)
{
    if (hasModel_ && !isTraining_)
        refreshCurve();
}

// =======
// 界面函数
// =======

void MainWidget::setupTrainGroupUi(QWidget* parent)
{
    QHBoxLayout* hl = new QHBoxLayout(parent);
    hl->setContentsMargins(8, 8, 8, 8);
    hl->setSpacing(8);

    plotWgt_ = new PlotWidget(parent);
    hl->addWidget(plotWgt_, 1);

    QScrollArea* scroll = new QScrollArea(parent);
    scroll->setWidgetResizable(true);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    scroll->setVerticalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    scroll->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Expanding);

    QWidget* panel = new QWidget(scroll);
    panel->setStyleSheet("background: transparent;");
    scroll->setWidget(panel);

    QVBoxLayout* pl = new QVBoxLayout(panel);
    pl->setContentsMargins(4, 4, 4, 4);
    pl->setSpacing(8);

    // ----- 数据管理组 -----
    QGroupBox* dataGroup = new QGroupBox("Data", panel);
    QVBoxLayout* dgl = new QVBoxLayout(dataGroup);
    dgl->setSpacing(8);

    // 散点数量提示
    scatterCountLabel_ = new QLabel("0 points", dataGroup);
    scatterCountLabel_->setStyleSheet("color: #8a8a8a; font-size: 11px;");
    dgl->addWidget(scatterCountLabel_);

    // 散点列表
    scattersWgt_ = new QListWidget(dataGroup);
    scattersWgt_->setMaximumHeight(140);
    scattersWgt_->setSelectionMode(QAbstractItemView::ExtendedSelection);
    auto fixedFont = QFontDatabase::systemFont(QFontDatabase::FixedFont);
    fixedFont.setPointSize(10);
    scattersWgt_->setFont(fixedFont);
    dgl->addWidget(scattersWgt_);

    // Remove Selected 按钮
    QPushButton* removeBtn = new QPushButton(
        style()->standardIcon(QStyle::SP_DialogDiscardButton), "Remove Selected", dataGroup);
    connect(removeBtn, &QPushButton::clicked, this, &MainWidget::onRemoveSelectedScatters);
    dgl->addWidget(removeBtn);

    // 预设散点生成子组
    QGroupBox* presetGroup = new QGroupBox("Preset Scatter", dataGroup);
    QGridLayout* pgl = new QGridLayout(presetGroup);
    pgl->setSpacing(5);

    pgl->addWidget(new QLabel("Function:", presetGroup), 0, 0);
    presetCombo_ = new QComboBox(presetGroup);
    presetCombo_->addItems({"sin(x)", "ln(x)", "x²"});
    pgl->addWidget(presetCombo_, 0, 1);

    pgl->addWidget(new QLabel("Count:", presetGroup), 1, 0);
    presetCountSpin_ = new QSpinBox(presetGroup);
    presetCountSpin_->setRange(2, 100000);
    presetCountSpin_->setValue(100);
    presetCountSpin_->setSingleStep(10);
    pgl->addWidget(presetCountSpin_, 1, 1);

    QPushButton* genBtn = new QPushButton(
        style()->standardIcon(QStyle::SP_BrowserReload), "Generate", presetGroup);
    connect(genBtn, &QPushButton::clicked, this, &MainWidget::onGeneratePreset);
    pgl->addWidget(genBtn, 2, 0, 1, 2);
    dgl->addWidget(presetGroup);

    // 手动添加与清除按钮行
    QHBoxLayout* addRow = new QHBoxLayout();
    QPushButton* addDlgBtn = new QPushButton(
        style()->standardIcon(QStyle::SP_FileDialogNewFolder), "Add Point...", dataGroup);
    connect(addDlgBtn, &QPushButton::clicked, this, &MainWidget::onAddScatterDialog);
    addRow->addWidget(addDlgBtn);

    QPushButton* clearAllBtn = new QPushButton(
        style()->standardIcon(QStyle::SP_DialogResetButton), "Clear All", dataGroup);
    connect(clearAllBtn, &QPushButton::clicked, this, &MainWidget::onClearAllScatters);
    addRow->addWidget(clearAllBtn);
    dgl->addLayout(addRow);

    pl->addWidget(dataGroup);

    // ----- 模型配置组 -----
    QGroupBox* modelGroup = new QGroupBox("Model", panel);
    QVBoxLayout* mgl = new QVBoxLayout(modelGroup);
    mgl->setSpacing(6);

    QFormLayout* mfl = new QFormLayout();
    mfl->setSpacing(5);
    mfl->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);

    hideNumSpin_ = new QSpinBox(modelGroup);
    hideNumSpin_->setRange(1, 2048);
    hideNumSpin_->setValue(128);
    mfl->addRow("Hidden Nodes:", hideNumSpin_);

    hideFnCombo_ = new QComboBox(modelGroup);
    hideFnCombo_->addItems({"Sigmoid", "Tanh", "ReLU", "Leaky ReLU", "Linear"});
    mfl->addRow("Hidden Fn:", hideFnCombo_);

    // 固定配置提示（输出层和损失函数不可更改）
    QLabel* fixedLabel = new QLabel("Output: Linear  |  Loss: MSE", modelGroup);
    fixedLabel->setStyleSheet("color: #6a8a6a; font-size: 11px;");
    mfl->addRow(fixedLabel);
    mgl->addLayout(mfl);

    // 模型操作按钮
    QHBoxLayout* mbl = new QHBoxLayout();
    mbl->setSpacing(4);
    auto makeModelBtn = [&](QStyle::StandardPixmap icon, const QString& text, const QString& tip)
    {
        QPushButton* btn = new QPushButton(modelGroup);
        btn->setIcon(style()->standardIcon(icon));
        btn->setIconSize(QSize(18, 18));
        btn->setText(text);
        btn->setToolTip(tip);
        return btn;
    };
    randomizeBtn_ = makeModelBtn(QStyle::SP_BrowserReload, "Randomize",
        "Randomize model weights with current settings");
    openModelBtn_  = makeModelBtn(QStyle::SP_DialogOpenButton, "Open",
        "Open model from .np file");
    saveModelBtn_  = makeModelBtn(QStyle::SP_DialogSaveButton, "Save",
        "Save current model to .np file");
    connect(randomizeBtn_, &QPushButton::clicked, this, &MainWidget::onRandomizeModel);
    connect(openModelBtn_, &QPushButton::clicked, this, &MainWidget::onOpenModel);
    connect(saveModelBtn_, &QPushButton::clicked, this, &MainWidget::onSaveModel);
    mbl->addWidget(randomizeBtn_);
    mbl->addWidget(openModelBtn_);
    mbl->addWidget(saveModelBtn_);
    mbl->addStretch();
    mgl->addLayout(mbl);

    // 当前模型信息标签
    modelInfoLabel_ = new QLabel("No model", modelGroup);
    modelInfoLabel_->setStyleSheet("color: #7a7a9a; font-size: 11px; font-style: italic;");
    mgl->addWidget(modelInfoLabel_);

    pl->addWidget(modelGroup);

    // ----- 训练配置组 -----
    QGroupBox* trainConfigGroup = new QGroupBox("Training", panel);
    QVBoxLayout* tcgl = new QVBoxLayout(trainConfigGroup);
    tcgl->setSpacing(6);

    QFormLayout* tcfl = new QFormLayout();
    tcfl->setSpacing(5);
    tcfl->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);

    epochsSpin_ = new QSpinBox(trainConfigGroup);
    epochsSpin_->setRange(1, 1'000'000'000);
    epochsSpin_->setValue(1'000'000);
    epochsSpin_->setSingleStep(10'000);
    tcfl->addRow("Epochs:", epochsSpin_);

    lrSpin_ = new QDoubleSpinBox(trainConfigGroup);
    lrSpin_->setRange(1e-6, 100.0);
    lrSpin_->setValue(0.001);
    lrSpin_->setDecimals(6);
    lrSpin_->setSingleStep(0.0001);
    tcfl->addRow("Learn Rate:", lrSpin_);

    espSpin_ = new QDoubleSpinBox(trainConfigGroup);
    espSpin_->setRange(0.0, 1.0);
    espSpin_->setValue(0.0);
    espSpin_->setDecimals(6);
    espSpin_->setSingleStep(1e-6);
    tcfl->addRow("Precision:", espSpin_);
    tcgl->addLayout(tcfl);

    // Train / Stop
    QHBoxLayout* trainBtnRow = new QHBoxLayout();
    trainBtn_ = new QPushButton(
        style()->standardIcon(QStyle::SP_MediaPlay), "Train", trainConfigGroup);
    stopBtn_ = new QPushButton(
        style()->standardIcon(QStyle::SP_MediaStop), "Stop", trainConfigGroup);
    trainBtn_->setToolTip("Start training");
    stopBtn_->setToolTip("Stop training");
    connect(trainBtn_, &QPushButton::clicked, this, &MainWidget::onStartTrain);
    connect(stopBtn_,  &QPushButton::clicked, this, &MainWidget::onStopTrain);
    trainBtnRow->addWidget(trainBtn_);
    trainBtnRow->addWidget(stopBtn_);
    tcgl->addLayout(trainBtnRow);

    // 训练状态子组
    QGroupBox* statusGroup = new QGroupBox("Status", trainConfigGroup);
    QFormLayout* sfl = new QFormLayout(statusGroup);
    sfl->setSpacing(4);
    epochStatusLabel_  = new QLabel("—", statusGroup);
    lossStatusLabel_   = new QLabel("—", statusGroup);
    deltaStatusLabel_  = new QLabel("—", statusGroup);
    epochStatusLabel_->setStyleSheet("color: #a8c8f0; font-family: monospace;");
    lossStatusLabel_->setStyleSheet("color: #e0c080; font-family: monospace;");
    deltaStatusLabel_->setStyleSheet("color: #e0c080; font-family: monospace;");
    sfl->addRow("Epoch:", epochStatusLabel_);
    sfl->addRow("Loss:",  lossStatusLabel_);
    sfl->addRow("Delta:", deltaStatusLabel_);
    sfl->setFormAlignment(Qt::AlignLeft);
    tcgl->addWidget(statusGroup);

    pl->addWidget(trainConfigGroup);
    pl->addStretch();

    hl->addWidget(scroll, 0);

    // Connects
    connect(plotWgt_, &PlotWidget::scatterPointAdded, this, &MainWidget::onScatterPointAdded);
    connect(plotWgt_, &PlotWidget::xRangeChanged, this, &MainWidget::onXRangeChanged);
}

void MainWidget::setupPredictGroupUi(QWidget* parent)
{
    QHBoxLayout* l = new QHBoxLayout(parent);
    l->setContentsMargins(12, 0, 12, 0);
    l->setSpacing(12);

    l->addWidget(new QLabel("X:", parent));

    predictXSpin_ = new QDoubleSpinBox(parent);
    predictXSpin_->setRange(-1e6, 1e6);
    predictXSpin_->setDecimals(6);
    predictXSpin_->setValue(0.0);
    predictXSpin_->setSingleStep(0.1);
    predictXSpin_->setFixedWidth(120);
    l->addWidget(predictXSpin_);

    predictBtn_ = new QPushButton(parent);
    predictBtn_->setIcon(style()->standardIcon(QStyle::SP_ArrowRight));
    predictBtn_->setText("Predict");
    predictBtn_->setFixedWidth(100);
    connect(predictBtn_, &QPushButton::clicked, this, &MainWidget::onPredict);
    l->addWidget(predictBtn_);

    // 分隔线
    QFrame* sep = new QFrame(parent);
    sep->setFrameShape(QFrame::VLine);
    l->addWidget(sep);

    predictYLabel_ = new QLabel(parent);
    predictYLabel_->setText("Y = —");
    predictYLabel_->setStyleSheet(
        "font-size: 15px; font-weight: bold; color: #8ec4e8;"
        "min-width: 200px;");
    l->addWidget(predictYLabel_);

    l->addStretch();
}

void MainWidget::setupUi()
{
    setWindowTitle("Curve Fitting GUI");

    QVBoxLayout* l = new QVBoxLayout(this);
    l->setContentsMargins(10, 10, 10, 10);
    l->setSpacing(8);

    // 训练区
    QGroupBox* trainGroup = new QGroupBox("Model Training", this);
    setupTrainGroupUi(trainGroup);
    l->addWidget(trainGroup, 1);

    // 预测区
    QGroupBox* predictGroup = new QGroupBox("Model Prediction", this);
    predictGroup->setFixedHeight(60);
    setupPredictGroupUi(predictGroup);
    l->addWidget(predictGroup, 0);

    // 禁用所有下拉框与 spinbox 的滚轮事件
    presetCombo_->installEventFilter(this);
    presetCountSpin_->installEventFilter(this);
    hideNumSpin_->installEventFilter(this);
    hideFnCombo_->installEventFilter(this);
    epochsSpin_->installEventFilter(this);
    lrSpin_->installEventFilter(this);
    espSpin_->installEventFilter(this);
    predictXSpin_->installEventFilter(this);
}

// =======
// 辅助函数
// =======

void MainWidget::refreshCurve()
{
    if (!hasModel_ || !bpnn_params_valid(&params_))
        return;

    const QVector<double> xs = generateCurveXSamples();
    QVector<double> ys(xs.size());
    for (size_t i = 0; i < xs.size(); ++i)
        bpnn_predict(&params_, &xs[i], &ys[i]);
    plotWgt_->setModelCurve(xs, ys);
}

QVector<double> MainWidget::generateCurveXSamples(int count) const
{
    const double xMin = plotWgt_->xLower();
    const double xMax = plotWgt_->xUpper();
    if (count < 2 || xMax <= xMin) return {};

    QVector<double> xs(count);
    for (size_t i = 0; i < count; ++i)
        xs[i] = xMin + (xMax - xMin) * i / (count - 1);
    return xs;
}

void MainWidget::syncScatters()
{
    scattersWgt_->clear();
    const size_t n = scatterXs_.size();
    for (size_t i = 0; i < n; ++i)
        scattersWgt_->addItem(
            QString("[%1, %2]")
            .arg(scatterXs_[i], 6, 'f', 6).arg(scatterYs_[i], 6, 'f', 6));

    scatterCountLabel_->setText(QString("%1 point%2").arg(n).arg(n == 1 ? "" : "s"));
}

void MainWidget::updateButtonStates()
{
    const bool hasData = !scatterXs_.isEmpty() && !scatterYs_.isEmpty();

    randomizeBtn_->setEnabled(!isTraining_);
    openModelBtn_->setEnabled(!isTraining_);
    saveModelBtn_->setEnabled(hasModel_ && !isTraining_);

    trainBtn_->setEnabled(hasModel_ && !isTraining_ && hasData);
    stopBtn_->setEnabled(isTraining_);

    predictBtn_->setEnabled(hasModel_ && !isTraining_);
}

bpnn_activation_fn_t MainWidget::selectedHideFn() const
{
    switch (hideFnCombo_->currentIndex())
    {
        case 0:  return BPNN_ACT_FN_SIGMOID;
        case 1:  return BPNN_ACT_FN_TANH;
        case 2:  return BPNN_ACT_FN_RELU;
        case 3:  return BPNN_ACT_FN_LEAKY_RELU;
        case 4:  return BPNN_ACT_FN_LINEAR;
        default: return BPNN_ACT_FN_SIGMOID;
    }
}

QString MainWidget::activationFnName(bpnn_activation_fn_t fn)
{
    switch (fn)
    {
        case BPNN_ACT_FN_SIGMOID:    return "sigmoid";
        case BPNN_ACT_FN_TANH:       return "tanh";
        case BPNN_ACT_FN_RELU:       return "relu";
        case BPNN_ACT_FN_LEAKY_RELU: return "leaky_relu";
        case BPNN_ACT_FN_LINEAR:     return "linear";
        default:                return "unknown";
    }
}
