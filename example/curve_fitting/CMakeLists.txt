project(curve_fitting LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(QT NAMES Qt5 Qt6 REQUIRED COMPONENTS Widgets PrintSupport)
find_package(Qt${QT_VERSION_MAJOR} REQUIRED COMPONENTS Widgets PrintSupport)

set(
    SRCS
    src/qcustomplot.h
    src/qcustomplot.cpp
    src/plot_widget.h
    src/plot_widget.cpp
    src/train_thread.h
    src/train_thread.cpp
    src/main_widget.h
    src/main_widget.cpp
    src/main.cpp
)

qt_standard_project_setup()
qt_add_executable(${PROJECT_NAME} ${SRCS})

target_link_libraries(
    ${PROJECT_NAME} PRIVATE
    Qt${QT_VERSION_MAJOR}::Widgets
    Qt${QT_VERSION_MAJOR}::PrintSupport
    bpnn)
