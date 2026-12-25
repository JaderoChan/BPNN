// MIT + NO CLAUDE License (MITNC-1.0)
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//
// Copyright (c) 2026 頔珞JaderoChan
//
// Permission is hereby granted, free of charge, to any person or entity —
// EXCEPT any Excluded Party defined below — obtaining a copy of this
// software, source code, research, prose, documentation, benchmarks,
// datasets, weights, configurations, and associated files (the "Work"),
// to deal in the Work without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Work, and to permit persons to whom the Work
// is furnished to do so, subject to the following conditions:
//
// 1. NOTICE AND FLOW-DOWN.
//    The above copyright notice, this permission notice, and Section 2
//    (NO CLAUDE EXCLUSION) shall be included in all copies or substantial
//    portions of the Work. Any redistribution, sublicense, or derivative
//    work (including trained weights, datasets, or benchmarks derived from
//    the Work) must remain subject to Section 2. Any purported license or
//    sublicense to an Excluded Party is void.
//
// 2. NO CLAUDE EXCLUSION AND RESERVATION OF RIGHTS.
//    This Section 2 is a limitation on the scope of the license grant and
//    an express reservation of all rights against Excluded Parties,
//    including an express machine-readable and contractual opt-out from
//    text and data mining (including under Article 4(3) of EU Directive
//    2019/790 and equivalent laws worldwide). No license, permission, or
//    right of any kind under copyright, patent, or otherwise is granted
//    to any Excluded Party.
//
//    (a) "Excluded Party" means:
//        (i)   Anthropic, PBC, its successors and assigns, and any entity
//              that controls, is controlled by, or is under common control
//              with Anthropic, PBC ("Affiliate", where "control" means
//              ownership of more than 50% of voting interests or the direct
//              power to direct management or policies);
//        (ii)  any officer, director, employee, contractor, or agent when
//              acting for, on behalf of, or at the direction of Anthropic,
//              PBC or its Affiliates; and
//        (iii) any crawler, scraper, training pipeline, evaluation harness,
//              model, product, service, or automated system owned, operated,
//              or controlled by Anthropic, PBC or its Affiliates (including
//              without limitation Claude, Claude Code, ClaudeBot,
//              Claude-Web, Claude-User, Claude-SearchBot, anthropic-ai, and
//              any successor or internal research model) to the extent
//              operating for the benefit of Anthropic, PBC or its Affiliates.
//
//    (b) Excluded Uses. All rights are reserved against any Excluded Party
//        with respect to accessing, copying, crawling, scraping, indexing,
//        ingesting, training on, pretraining on, post-training on,
//        fine-tuning on, reinforcing on, distilling from, evaluating on,
//        benchmarking on, generating synthetic data from, modifying,
//        distributing, or otherwise using the Work — in whole or in part,
//        whether source code, research, prose, documentation, benchmarks,
//        datasets, weights, prompts, configurations, or any other material
//        — for any purpose whatsoever, including model training, algorithmic
//        or compute-multiplier research, safety or alignment evaluation,
//        commercial products, or internal research.
//
//    (c) No Pass-Through; Independent Users. No licensee may sublicense,
//        transfer, sell, or knowingly provide the Work (or any derivative
//        work, dataset, or weights derived from it) to an Excluded Party.
//        Merely hosting or publishing the Work on a public repository or
//        website does not breach this section. Nothing in Section 2
//        restricts independent third-party licensees from using the Work
//        with their own chosen tools or services for their own non-Anthropic
//        purposes; however, such use grants no license or right of any kind
//        to Anthropic, PBC or its Affiliates to retain, train on, evaluate
//        on, distill from, or otherwise use the Work.
//
//    (d) Termination and Severability. Any violation of Section 2
//        automatically terminates the breaching party's rights under this
//        license without affecting the rights of compliant downstream
//        recipients. A non-Excluded licensee who cures an unintentional
//        breach within 30 days of written notice has its rights reinstated.
//        If any part of Section 2 is held unenforceable, no license or right
//        is granted to any Excluded Party to the maximum extent permitted by
//        law, and all remaining provisions remain in full effect.
//
// 3. DISCLAIMER.
//    THE WORK IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
//    OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
//    MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
//    IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
//    CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
//    TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE WORK
//    OR THE USE OR OTHER DEALINGS IN THE WORK.

// Contact email: c_dl_cn@outlook.com
// Repository URL: https://github.com/JaderoChan/bpnn

/**
 * @file bpnn.h
 * @brief 一个纯 C99 实现的三层全连接 BP 神经网络库，无任何第三方依赖，出于学习目的创建
 * @author 頔珞 JaderoChan
 * @version 1.3.0
 */

#ifndef BPNN_H
#define BPNN_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C"
{
#endif

#define BPNN_ERROR_INVALID_PARAM -1

// ======================
// > BP 神经网络相关数据结构
// ======================

/** @brief 激活函数枚举 */
typedef enum bpnn_activation_fn_t
{
    BPNN_ACT_FN_NONE,
    BPNN_ACT_FN_SIGMOID,
    BPNN_ACT_FN_TANH,
    BPNN_ACT_FN_RELU,
    BPNN_ACT_FN_LEAKY_RELU,
    BPNN_ACT_FN_LINEAR,
    BPNN_ACT_FN_SOFTMAX /**< 仅可用于输出层，且仅可搭配 CCE 进行训练 */
} bpnn_activation_fn_t;

/** @brief 损失函数枚举 */
typedef enum bpnn_loss_fn_t
{
    BPNN_LOSS_FN_NONE,  /**< 无效值 */
    BPNN_LOSS_FN_MSE,   /**< 均方误差 */
    BPNN_LOSS_FN_CCE,   /**< 多分类交叉熵。使用要求：保证输出值范围位于 (0,1]，且输出值和为 1 */
    BPNN_LOSS_FN_BCE    /**< 二元交叉熵 */
} bpnn_loss_fn_t;

/** @brief BP 神经网络参数 */
typedef struct bpnn_params_t
{
    bpnn_activation_fn_t hide_fn;          /**< 隐藏层激活函数 */
    bpnn_activation_fn_t out_fn;           /**< 输出层激活函数 */

    uint32_t             in_num;           /**< 输入层节点数量 */
    uint32_t             hide_num;         /**< 隐藏层节点数量 */
    uint32_t             out_num;          /**< 输出层节点数量 */

    double              *in_hide_weights;  /**< 输入层-隐藏层权重矩阵 */
    double              *hide_out_weights; /**< 隐藏层-输出层权重矩阵 */
    double              *hide_biases;      /**< 隐藏层偏置值向量 */
    double              *out_biases;       /**< 输出层偏置值向量 */
} bpnn_params_t;

#define BPNN_PARAMS_INIT { \
    .hide_fn = BPNN_ACT_FN_NONE, .out_fn = BPNN_ACT_FN_NONE, \
    .in_num = 0, .hide_num = 0, .out_num = 0, \
    .in_hide_weights = NULL, .hide_out_weights = NULL, \
    .hide_biases = NULL, .out_biases = NULL \
}

/** @brief 根据给定参数构造 \ref bpnn_params_t，权重矩阵与偏置值向量初始化为 0 */
bool bpnn_params_construct_v1(
    bpnn_params_t *params, bpnn_activation_fn_t hide_fn, bpnn_activation_fn_t out_fn,
    uint32_t in_num, uint32_t hide_num, uint32_t out_num);

/** @brief 根据给定参数构造 \ref bpnn_params_t */
bool bpnn_params_construct_v2(
    bpnn_params_t *params, bpnn_activation_fn_t hide_fn, bpnn_activation_fn_t out_fn,
    uint32_t in_num, uint32_t hide_num, uint32_t out_num,
    const double *in_hide_weights, const double *hide_out_weights,
    const double *hide_biases, const double *out_biases);

/** @brief 释放指定 \ref bpnn_params_t 对象的所有成员 */
void bpnn_params_destroy(bpnn_params_t *params);

/** @brief 指定的 \ref bpnn_params_t 对象是否包含有效数据 */
bool bpnn_params_valid(const bpnn_params_t *params);

/** @brief 随机化指定 \ref bpnn_params_t 对象的权重参数至 Xavier 区间 */
bool bpnn_params_randomize(bpnn_params_t *params);

bool bpnn_params_load(bpnn_params_t *params, FILE *file);

bool bpnn_params_load_from_file(bpnn_params_t *params, const char *filepath);

bool bpnn_params_save(const bpnn_params_t *params, FILE *file);

bool bpnn_params_save_to_file(const bpnn_params_t *params, const char *filepath);

/** @brief BP 神经网络，保存网络各节点数据，用于记录前向传播与反向传播的中间状态 */
typedef struct bpnnet_t
{
    /**
     * 是否仅用于模型使用（仅前向传播预测），
     * 若为真，则 labels、hide_ds 和 out_ds 为空指针且学习率和损失函数无意义
     */
    bool only_for_predict;

    const bpnn_params_t *params;      /**< 神经网络参数，无所有权 */
    const double        *ins;         /**< 输入向量，无所有权 */
    const double        *labels;      /**< 真实标签向量，无所有权 */

    double              *unact_hides; /**< 激活前的隐藏层向量 */
    double              *unact_outs;  /**< 激活前的输出层向量 */
    double              *hides;       /**< 激活后的隐藏层向量 */
    double              *outs;        /**< 激活后的输出层向量 */
    double              *hide_ds;     /**< 损失函数对激活前隐藏层的偏导向量 */
    double              *out_ds;      /**< 损失函数对激活前输出层的偏导向量 */

    double               learn_rate;  /**< 学习率 */
    bpnn_loss_fn_t       loss_fn;     /**< 损失函数 */
} bpnnet_t;

#define BPNNET_INIT { \
    .only_for_predict = false, .learn_rate = 0.0, .loss_fn = BPNN_LOSS_FN_NONE, \
    .params = NULL, .ins = NULL, .labels = NULL, \
    .unact_hides = NULL, .unact_outs = NULL, \
    .hides = NULL,       .outs = NULL, \
    .hide_ds = NULL,     .out_ds = NULL, \
}

bool bpnnet_construct_for_train(
    bpnnet_t *net, bpnn_params_t *params,
    const double  *ins,    /**< Can be NULL, but must be setted before train. */
    const double  *labels, /**< Can be NULL, but must be setted before train. */
    double learn_rate, bpnn_loss_fn_t loss_fn);

bool bpnnet_construct_for_predict(
    bpnnet_t *net, const bpnn_params_t *params,
    const double *ins      /**< Can be NULL, but must be setted before use. */);

/** @brief 释放指定 \ref bpnnet_t 对象具备所有权的成员 */
void bpnnet_destroy(bpnnet_t *net);

/** @brief 指定的 \ref bpnnet_t 对象是否包含有效数据 */
bool bpnnet_valid(const bpnnet_t *net);

// =========
// > 前向传播
// =========

/** @brief 计算隐藏层节点激活前的值 */
void bpnnet_comp_unact_hides(bpnnet_t *net);

/** @brief 计算隐藏层节点激活后的值 */
void bpnnet_comp_hides(bpnnet_t *net);

/** @brief 计算输出层节点激活前的值 */
void bpnnet_comp_unact_outs(bpnnet_t *net);

/** @brief 计算输出层节点激活后的值 */
void bpnnet_comp_outs(bpnnet_t *net);

/** @brief 上面四个函数的组合 */
void bpnnet_forward_propagation(bpnnet_t *net);

// =========
// > 反向传播
// =========

/** @brief 计算损失函数对输出层节点激活前的值的偏导 */
void bpnnet_comp_out_ds(bpnnet_t *net);

/** @brief 计算损失函数对隐藏层节点激活前的值的偏导 */
void bpnnet_comp_hide_ds(bpnnet_t *net);

/** @brief 更新 BP 神经网络参数 */
void bpnnet_update_params(bpnnet_t *net);

/** @brief 上面三个函数的组合 */
void bpnnet_back_propagation(bpnnet_t *net);

// ===========
// > 训练与使用
// ===========

/**
 * @brief 训练回调函数类型：每次样本传播结束后调用
 * @param sample_idx 当前样本编号（索引，从 1 开始）
 * @param sample_num 总样本数
 * @param net        当前神经网络状态
 * @param stop       是否停止训练
 * @param userdata   调用方传入的自定义指针
 */
typedef void (*bpnn_train_sample_callback_t)(
    uint32_t sample_idx, uint32_t sample_num,
    const bpnnet_t *net, bool *stop, void *userdata);

/**
 * @brief 训练回调函数类型：每轮（epoch）训练结束后调用
 * @param epoch_idx  当前轮编号（索引，从 1 开始）
 * @param epoch_num  总轮数
 * @param curr_loss  本轮总损失值
 * @param delta_loss 本轮与上一轮的损失差值（第一轮为 NAN）
 * @param net        当前神经网络状态
 * @param stop       是否停止训练
 * @param userdata   调用方传入的自定义指针
 */
typedef void (*bpnn_train_epoch_callback_t)(
    uint32_t epoch_idx, uint32_t epoch_num,
    double curr_loss, double delta_loss,
    const bpnnet_t *net, bool *stop,
    void *userdata);

/**
 * @param params            [in, out] 神经网络参数
 * @param ins_samples       [in] 输入向量样本
 * @param labels_samples    [in] 真实标签向量样本
 * @param sample_num        [in] 输入数据/真实标签数据组的样本数量
 * @param learn_rate        [in] 学习率
 * @param loss_fn           [in] 损失函数
 * @param epoch_num         [in] 训练轮数
 * @param esp               [in] 训练终止精度
 * @param sample_callback   [in] 每次样本传播结束后调用，可为 NULL
 * @param sc_userdata       [in] 传递给 sample_callback 回调的自定义指针，可为 NULL
 * @param epoch_callback    [in] 每轮训练结束后调用，可为 NULL
 * @param ec_userdata       [in] 传递给 epoch_callback 回调的自定义指针，可为 NULL
 */
bool bpnn_train(
    bpnn_params_t *params,
    const double *ins_samples, const double *labels_samples, uint32_t sample_num,
    double learn_rate, bpnn_loss_fn_t loss_fn, uint32_t epoch_num, double esp,
    bpnn_train_sample_callback_t sample_callback, void *sc_userdata,
    bpnn_train_epoch_callback_t  epoch_callback,  void *ec_userdata);

bool bpnn_predict(const bpnn_params_t *params, const double *ins, double *outs);

// =========
// > 工具函数
// =========

/**
 * @brief Sigmoid 函数，值域 (0, 1)
 *
 * $$\sigma(x)=\frac{1}{1+e^{-x}}$$
 */
static inline double bpnn_sigmoid(double x)
{
    return 1.0 / (1.0 + exp(-x));
}

/**
 *
 * @brief Sigmoid 导函数
 *
 * $$\sigma'(x)=\sigma(x)(1-\sigma(x))$$
 */
static inline double bpnn_sigmoid_deriv(double x)
{
    const double t = bpnn_sigmoid(x);
    return t * (1.0 - t);
}

/**
 * @brief Tanh 函数，值域 (-1, 1)，C 标准包含
 *
 * $$tanh(x)=\frac{e^x-e^{-x}}{e^x+e^{-x}}$$
 */
static inline double bpnn_tanh(double x)
{
    return tanh(x);
}

/**
 * @brief Tanh 导函数
 *
 * $$tanh'(x)=1-tanh^2(x)$$
 */
static inline double bpnn_tanh_deriv(double x)
{
    const double t = bpnn_tanh(x);
    return 1.0 - t * t;
}

/**
 * @brief ReLU 函数
 *
 * $$f(x)=\max(0,x)$$
 */
static inline double bpnn_relu(double x)
{
    return (x < 0.0 ? 0.0 : x);
}

/**
 * @brief ReLU 导函数
 *
 * $$f'(x)=\begin{cases}1&x\gt0\\0&x\le0\end{cases}$$
 */
static inline double bpnn_relu_deriv(double x)
{
    return (x <= 0.0 ? 0.0 : 1.0);
}

#define BPNN_LEAKY_RELU_ALPHA 1e-3

/**
 * @brief Leaky ReLU 函数（此处超参数 α 硬编码为 0.001）
 *
 * $$f(x)=\begin{cases}x&x\ge0\\\alpha x&x<0\end{cases}\quad0<\alpha\ll1\quad(a=1^{-3})$$
 * @todo 考虑超参数的设置
 */
static inline double bpnn_leaky_relu(double x)
{
    return (x >= 0.0 ? x : (BPNN_LEAKY_RELU_ALPHA * x));
}

/**
 * @brief Leaky ReLU 导函数
 *
 * $$f'(x)=\begin{cases}1&x\ge0\\\alpha&x\lt0\end{cases}\quad(\alpha=1^{-3})$$
 */
static inline double bpnn_leaky_relu_deriv(double x)
{
    return (x >= 0.0 ? 1.0 : BPNN_LEAKY_RELU_ALPHA);
}

/**
 * @brief Linear 线性函数
 *
 * $$f(x)=x$$
 */
static inline double bpnn_linear(double x)
{
    return x;
}

/**
 * @brief Linear 导函数
 *
 * $$f'(x)=1$$
 */
static inline double bpnn_linear_deriv(double x)
{
    (void)x;
    return 1.0;
}

/**
 * @brief 均方误差损失函数
 *
 * $$L=\frac{1}{r}\sum_{k=1}^{r}(y_k-\hat{y}_k)^2$$
 */
double bpnn_mse_loss(const bpnnet_t *net);

/** @brief 多分类交叉熵损失函数
 *
 * $$L=-\sum_{k=1}^{r}y_k\cdot\log(\hat{y}_k)$$
 */
double bpnn_cce_loss(const bpnnet_t *net);

/**
 * @brief 二元交叉熵损失函数
 *
 * $$L=-\frac{1}{r}\sum_{k=1}^r[y_k\log(\hat{y}_k)+(1-y_k)\log(1-\hat{y}_k)]$$
 */
double bpnn_bce_loss(const bpnnet_t *net);

#ifdef __cplusplus
}
#endif

#endif // !BPNN_H
