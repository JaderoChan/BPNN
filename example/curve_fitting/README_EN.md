# BPNN Curve Fitting

[[中文简体](README.md) | **English**]

> This document was translated by AI.

An interactive curve fitting example based on the BPNN library, featuring a Qt GUI with real-time training visualization.

## Network Architecture

MSE is used as the loss function. The output layer uses a fixed Linear activation function; the hidden layer activation function is configurable.

| Layer | Nodes |
| --- | --- |
| Input | 1 (X value) |
| Hidden | Configurable (default 128) |
| Output | 1 (predicted Y value) |

## Dependencies

| Dependency | Description |
| --- | --- |
| Qt (Qt5/Qt6) | GUI framework (Widgets, PrintSupport) |
| [QCustomPlot](https://www.qcustomplot.com/) | Curve and scatter visualization (bundled in source) |

## Build

Building this example requires **Qt** (Qt5 or Qt6) available in the build environment.

```sh
cmake -B build -DBPNN_BUILD_EXAMPLE=ON -DBUILD_CURVE_FITTING_EXAMPLE=ON
cmake --build build -j --config=Release
```

## Usage

### Scatter Point Management

- **Preset generation**: Select a preset function (`sin(x)`, `ln(x)`, `x²`) from the drop-down list, set the count, and click **Generate** to randomly sample scatter points within the current X-axis range.
- **Manual add**: Click **Add** to enter X and Y values in a dialog, or enable the click-to-add mode on the plot and click directly on the coordinate system.
- **Remove**: Select entries in the list and click **Remove Selected**, or click **Clear All** to remove all scatter points.

### Model Management

- **Randomize**: After configuring the hidden node count and activation function, click **Randomize** to create a randomly initialized model.
- **Load**: Click **Open** to load a previously saved `.np` model file.
- **Save**: After training, click **Save** to persist the current model parameters to a `.np` file.

> The model file must have exactly 1 input and 1 output node (i.e., a 1-N-1 structure); otherwise an incompatibility warning is shown on load.

### Training

Set the number of epochs, learning rate, and convergence threshold (ESP), then click **Train** to start. During training:

- The plot updates in real time to show the current fitted curve.
- The status bar displays the current epoch, loss value, and loss delta.
- Click **Stop** at any time to interrupt training.

### Prediction

Enter any X value in the **Predict** panel and click **Predict** to obtain the model's predicted Y value.

## Screenshots

![screenshot](images/screenshot.png)
