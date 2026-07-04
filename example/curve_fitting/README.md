# BPNN Curve Fitting

[**中文简体** | [English](README_EN.md)]

> PAIGC

基于 BPNN 库实现的曲线拟合示例，提供可交互的 Qt GUI 界面，支持实时训练可视化。

## 网络结构

使用 MSE 作为损失函数，输出层固定使用 Linear 激活函数，隐藏层激活函数可自由选择：

| 层 | 节点数 |
| --- | --- |
| 输入层 | 1（X 值） |
| 隐藏层 | 可配置（默认 128） |
| 输出层 | 1（预测 Y 值） |

## 依赖

| 依赖 | 说明 |
| --- | --- |
| Qt（Qt5/Qt6） | 提供 GUI 框架（Widgets、PrintSupport） |
| [QCustomPlot](https://www.qcustomplot.com/) | 曲线与散点可视化（已内置于源码） |

## 构建

构建本示例需要在构建环境中提供 **Qt**（Qt5/Qt6）。

```sh
cmake -B build -DBPNN_BUILD_EXAMPLE=ON -DBUILD_CURVE_FITTING_EXAMPLE=ON
cmake --build build -j --config=Release
```

## 使用

### 散点管理

- **预设生成**：从下拉列表选择预设函数（`sin(x)`、`ln(x)`、`x²`），指定数量后点击「Generate」即可在当前 X 轴范围内随机生成散点。
- **手动添加**：点击「Add」按钮，在弹出对话框中输入 X、Y 值以添加单个散点；或在图表上开启「点击添加」模式后直接点击坐标系添加散点。
- **删除散点**：在列表中选中条目后点击「Remove Selected」删除所选散点，或点击「Clear All」清除全部。

### 模型管理

- **随机初始化**：在设置隐藏层节点数与激活函数后，点击「Randomize」创建一个随机初始化的模型。
- **加载模型**：点击「Open」加载已保存的 `.np` 模型文件。
- **保存模型**：训练完成后点击「Save」将当前模型参数保存到 `.np` 文件。

> 模型文件要求输入/输出均为 1 节点（即 1-N-1 结构），否则加载时将提示不兼容。

### 训练

配置训练轮数、学习率、收敛阈值（ESP）后，点击「Train」开始训练。训练过程中：

- 图表实时更新当前拟合曲线
- 状态栏显示当前轮次、损失值及损失变化量
- 可随时点击「Stop」中止训练

### 预测

在「预测」区域输入任意 X 值，点击「Predict」即可得到当前模型的预测 Y 值。

## 截图

![screenshot](images/screenshot.png)
