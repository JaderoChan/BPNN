#include "plot_widget.h"

#include <cmath>

#include <qlayout.h>

PlotWidget::PlotWidget(QWidget* parent)
    : QWidget(parent)
{
    setupUi();
}

void PlotWidget::setScatterPoints(const QVector<double>& xs, const QVector<double>& ys)
{
    scatterGraph_->setData(xs, ys);
    plot_.replot();
}

void PlotWidget::setModelCurve(const QVector<double>& xs, const QVector<double>& ys)
{
    curveGraph_->setData(xs, ys);
    plot_.replot();
}

void PlotWidget::clearModelCurve()
{
    curveGraph_->data().clear();
    plot_.replot();
}

double PlotWidget::xLower() const
{
    return plot_.xAxis->range().lower;
}

double PlotWidget::xUpper() const
{
    return plot_.xAxis->range().upper;
}

bool PlotWidget::eventFilter(QObject* obj, QEvent* event)
{
    if (obj == &plot_ && event->type() == QEvent::Leave)
        coordLabel_.setText("[-, -]");
    return QWidget::eventFilter(obj, event);
}

void PlotWidget::onMouseMoved(QMouseEvent* event)
{
    if (plot_.axisRect()->rect().contains(event->pos()))
    {
        const double x = plot_.xAxis->pixelToCoord(event->position().x());
        const double y = plot_.yAxis->pixelToCoord(event->position().y());
        coordLabel_.setText(QString("[%1, %2]").arg(x, 6, 'f', 6).arg(y, 6, 'f', 6));
    }
    else
    {
        coordLabel_.setText("[-, -]");
    }
}

void PlotWidget::onMousePressed(QMouseEvent* event)
{
    if (!clickAddBtn_.isChecked())                     return;
    if (event->button() != Qt::LeftButton)                return;
    if (!plot_.axisRect()->rect().contains(event->pos())) return;

    const double x = plot_.xAxis->pixelToCoord(event->position().x());
    const double y = plot_.yAxis->pixelToCoord(event->position().y());
    emit scatterPointAdded(x, y);
}

void PlotWidget::onCenterViewClicked()
{
    if (scatterGraph_->dataCount() > 0)
    {
        double minX = INFINITY, maxX = -INFINITY, minY = INFINITY, maxY = -INFINITY;
        for (const auto& pt : *scatterGraph_->data().data())
        {
            minX = qMin(minX, pt.key);
            maxX = qMax(maxX, pt.key);
            minY = qMin(minY, pt.value);
            maxY = qMax(maxY, pt.value);
        }

        const double xPad = qMax((maxX - minX) * 0.1, 0.5);
        const double yPad = qMax((maxY - minY) * 0.1, 0.5);
        plot_.xAxis->setRange(minX - xPad, maxX + xPad);
        plot_.yAxis->setRange(minY - yPad, maxY + yPad);
    }
    else
    {
        plot_.xAxis->setRange(-6.0, 6.0);
        plot_.yAxis->setRange(-6.0, 6.0);
    }

    plot_.replot();
}

void PlotWidget::onClickAddToggled(bool checked)
{
    if (checked)
    {
        plot_.setCursor(Qt::CrossCursor);
        plot_.setInteraction(QCP::iRangeDrag, false);
    }
    else
    {
        plot_.setCursor(Qt::ArrowCursor);
        plot_.setInteraction(QCP::iRangeDrag, true);
    }
}

void PlotWidget::setupUi()
{
    // QCustomPlot
    plot_.setInteractions(QCP::iRangeDrag | QCP::iRangeZoom);
    plot_.installEventFilter(this);
    plot_.setMouseTracking(true);

    plot_.xAxis->setRange(-6.0, 6.0);
    plot_.yAxis->setRange(-6.0, 6.0);
    plot_.xAxis->setLabel("X");
    plot_.yAxis->setLabel("Y");

    // 设置外观
    plot_.setBackground(QBrush(QColor("#1c1c1c")));
    plot_.axisRect()->setBackground(QColor("#222222"));

    const QColor axisColor("#a0a0a0");
    for (auto* axis : {plot_.xAxis, plot_.xAxis2, plot_.yAxis, plot_.yAxis2})
    {
        axis->setBasePen(QPen(axisColor));
        axis->setTickPen(QPen(axisColor));
        axis->setSubTickPen(QPen(QColor("#646464")));
        axis->setTickLabelColor(axisColor);
        axis->setLabelColor(axisColor);
        axis->grid()->setPen(QPen(QColor("#464646"), 1.0, Qt::DotLine));
        axis->grid()->setSubGridPen(QPen(QColor("#323232"), 1.0, Qt::DotLine));
        axis->grid()->setSubGridVisible(true);
        axis->grid()->setZeroLinePen(QPen(QColor("#6e6e6e")));
    }

    // 散点 Graph
    scatterGraph_ = plot_.addGraph();
    scatterGraph_->setName("Samples");
    scatterGraph_->setLineStyle(QCPGraph::lsNone);
    scatterGraph_->setScatterStyle(QCPScatterStyle(
        QCPScatterStyle::ssCircle, QPen(QColor("#ffaa00")), QBrush(QColor("#ffaa00")), 6.0));

    // 曲线 Graph
    curveGraph_ = plot_.addGraph();
    curveGraph_->setName("Model Curve");
    curveGraph_->setPen(QPen(QColor("#0099ff"), 2.0));

    // 图例
    plot_.legend->setVisible(true);
    plot_.legend->setBrush(QBrush(QColor(40, 40, 40, 180)));
    plot_.legend->setTextColor(QColor(200, 200, 200));
    plot_.legend->setBorderPen(QPen(QColor(80, 80, 80)));
    plot_.axisRect()->insetLayout()->setInsetAlignment(0, Qt::AlignTop | Qt::AlignRight);

    // QCustomPlot connects
    connect(&plot_, &QCustomPlot::mouseMove, this, &PlotWidget::onMouseMoved);
    connect(&plot_, &QCustomPlot::mousePress, this, &PlotWidget::onMousePressed);
    connect(plot_.xAxis, QOverload<const QCPRange&>::of(&QCPAxis::rangeChanged), this,
        [=](const QCPRange& newRange) { emit xRangeChanged(newRange.lower, newRange.upper); });

    // Toolbar
    QWidget* toolbar = new QWidget(this);
    toolbar->setObjectName("plotToolbar");
    toolbar->setStyleSheet(
        "QWidget#plotToolbar { background: #1a1a1a; border-top: 1px solid #404040; }"
        "QLabel { color: #aaaaaa; background: transparent; }"
        "QToolButton {"
        "  background: #2a2a2a; color: #cccccc; border: 1px solid #505050;"
        "  border-radius: 3px; padding: 2px 8px; }"
        "QToolButton:hover  { background: #3a3a3a; border-color: #707070; }"
        "QToolButton:pressed { background: #1e1e1e; }"
        "QToolButton:checked { background: #1a4a7a; border-color: #4a8ab8; color: #ffffff; }"
    );
    {
        QHBoxLayout* l = new QHBoxLayout(toolbar);
        l->setContentsMargins(9, 6, 9, 6);
        l->setSpacing(6);

        // Coord label
        coordLabel_.setText("[-, -]");
        coordLabel_.setStyleSheet(
            "color: #00ccff; font-family: monospace;"
            "min-width: 200px; background: transparent;"
        );

        // Center view button
        centerViewBtn_.setText("Center View");
        connect(&centerViewBtn_, &QToolButton::clicked, this, &PlotWidget::onCenterViewClicked);

        // Click add button
        clickAddBtn_.setText("Click-Add");
        clickAddBtn_.setCheckable(true);
        connect(&clickAddBtn_, &QToolButton::toggled, this, &PlotWidget::onClickAddToggled);

        l->addWidget(&coordLabel_);
        l->addStretch();
        l->addWidget(&centerViewBtn_);
        l->addWidget(&clickAddBtn_);
    }

    QVBoxLayout* l = new QVBoxLayout(this);
    l->setContentsMargins(0, 0, 0, 0);
    l->setSpacing(0);
    l->addWidget(&plot_, 1);
    l->addWidget(toolbar, 0);
}
