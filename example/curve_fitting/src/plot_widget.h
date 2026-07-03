#pragma once

#include <qevent.h>
#include <qlabel.h>
#include <qtoolbutton.h>
#include <qvector.h>
#include <qwidget.h>

#include "qcustomplot.h"

class PlotWidget : public QWidget
{
    Q_OBJECT

public:
    explicit PlotWidget(QWidget* parent = nullptr);

    // 设置散点
    void setScatterPoints(const QVector<double>& xs, const QVector<double>& ys);
    // 更新模型预测曲线
    void setModelCurve(const QVector<double>& xs, const QVector<double>& ys);
    // 清除模型预测曲线
    void clearModelCurve();

    double xLower() const;
    double xUpper() const;

signals:
    void scatterPointAdded(double x, double y);
    void xRangeChanged(double lower, double upper);

protected:
    bool eventFilter(QObject* obj, QEvent* event) override;

    void onMouseMoved(QMouseEvent* event);
    void onMousePressed(QMouseEvent* event);
    void onCenterViewClicked();
    void onClickAddToggled(bool checked);

private:
    void setupUi();

    QCustomPlot     plot_;
    QCPGraph*       scatterGraph_ = nullptr;
    QCPGraph*       curveGraph_   = nullptr;

    QLabel          coordLabel_;
    QToolButton     centerViewBtn_;
    QToolButton     clickAddBtn_;
};
