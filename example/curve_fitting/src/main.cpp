#include <qapplication.h>
#include <qstyle.h>
#include <qstylefactory.h>

#include "main_widget.h"

#define APP_NAME "Curve Fitting GUI"

static void setDarkStyle()
{
    QPalette dark;
    dark.setColor(QPalette::Window, QColor(53, 53, 53));
    dark.setColor(QPalette::WindowText, Qt::white);
    dark.setColor(QPalette::Base, QColor(35, 35, 35));
    dark.setColor(QPalette::AlternateBase, QColor(53, 53, 53));
    dark.setColor(QPalette::ToolTipBase, Qt::white);
    dark.setColor(QPalette::ToolTipText, Qt::white);
    dark.setColor(QPalette::Text, Qt::white);
#if QT_VERSION >= QT_VERSION_CHECK(5, 12, 0)
    dark.setColor(QPalette::PlaceholderText, QColor(255, 255, 255, 168));
#endif
    dark.setColor(QPalette::Button, QColor(53, 53, 53));
    dark.setColor(QPalette::ButtonText, Qt::white);
    dark.setColor(QPalette::BrightText, Qt::red);
    dark.setColor(QPalette::Link, QColor(42, 130, 218));
    dark.setColor(QPalette::Highlight, QColor(42, 130, 218));
    dark.setColor(QPalette::HighlightedText, Qt::black);

    qApp->setPalette(dark);
}

int main(int argc, char* argv[])
{
    QApplication a(argc, argv);
    a.setApplicationName(APP_NAME);
    a.setApplicationDisplayName(APP_NAME);
    setDarkStyle();

    MainWidget w;
    w.setMinimumSize(1200, 900);
    w.show();

    return a.exec();
}
