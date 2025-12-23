// Copyright (c) 2023 Tecorigin Co., Ltd. All rights reserved.
//
// NOTICE TO LICENSE:
// This source code and/or documentation ("Licensed Deliverables") are subject
// to TECORIGIN intellectual property rights under CHINA and
// international Copyright laws.
//
// These Licensed Deliverables contained herein is PROPRIETARY and CONFIDENTIAL
// to TECORIGIN and is being provided under the terms and conditions of a
// form of TECORIGIN software license agreement by and between TECORIGIN and
// Licensee ("License Agreement") or electronically accepted by Licensee.
//
// Notwithstanding any terms or conditions to the contrary in the License
// Agreement, reproduction or disclosure of the Licensed Deliverables to any
// third party without the express written consent of TECORIGIN is prohibited.
//
// NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE LICENSE
// AGREEMENT, TECORIGIN MAKES NO REPRESENTATION ABOUT THE SUITABILITY OF THESE
// LICENSED DELIVERABLES FOR ANY PURPOSE.  IT IS PROVIDED "AS IS" WITHOUT
// EXPRESS OR IMPLIED WARRANTY OF ANY KIND. TECORIGIN DISCLAIMS ALL WARRANTIES
// WITH REGARD TO THESE LICENSED DELIVERABLES, INCLUDING ALL IMPLIED WARRANTIES
// OF MERCHANTABILITY,NONINFRINGEMENT, AND FITNESS FOR A PARTICULAR PURPOSE.
//
// NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE LICENSE
// AGREEMENT, IN NO EVENT SHALL TECORIGIN BE LIABLE FOR ANY SPECIAL, INDIRECT,
// INCIDENTAL, OR CONSEQUENTIAL DAMAGES, OR ANY DAMAGES WHATSOEVER RESULTING
// FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT,
// NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH
// THE USE OR PERFORMANCE OF THESE LICENSED DELIVERABLES.

#ifndef CUSTOM_INCLUDE_TECOCUSTOM_H_
#define CUSTOM_INCLUDE_TECOCUSTOM_H_

#define TECOCUSTOM_MAJOR 2
#define TECOCUSTOM_MINOR 3
#define TECOCUSTOM_PATCHLEVEL 0

#define TECOCUSTOM_VERSION \
    (TECOCUSTOM_MAJOR * 10000 + TECOCUSTOM_MINOR * 100 + TECOCUSTOM_PATCHLEVEL)

#define TECOCUSTOM_DIM_MAX 8

#include <sdaa_runtime.h>

#ifndef TECOCUSTOMWINAPI
#ifdef _WIN32
#define TECOCUSTOMWINAPI __stdcall
#else
#define TECOCUSTOMWINAPI
#endif
#endif

#if defined(__cplusplus)
extern "C" {
#endif

struct tecocustomContext;
typedef struct tecocustomContext *tecocustomHandle_t;
typedef struct tecocustomFilterStruct *tecocustomFilterDescriptor_t;
typedef struct tecocustomTensorStruct *tecocustomTensorDescriptor_t;
typedef struct tecocustomTensorListStruct *tecocustomTensorListDescriptor_t;

typedef struct tecocustomConvolutionStruct *tecocustomConvolutionDescriptor_t;
typedef struct tecocustomActivationStruct *tecocustomActivationDescriptor_t;

/*
 * TECOCUSTOM return codes
 */
typedef enum {
    TECOCUSTOM_STATUS_SUCCESS = 0,
    TECOCUSTOM_STATUS_NOT_INITIALIZED = 1,
    TECOCUSTOM_STATUS_ALLOC_FAILED = 2,
    TECOCUSTOM_STATUS_BAD_PARAM = 3,
    TECOCUSTOM_STATUS_INTERNAL_ERROR = 4,
    TECOCUSTOM_STATUS_INVALID_VALUE = 5,
    TECOCUSTOM_STATUS_ARCH_MISMATCH = 6,
    TECOCUSTOM_STATUS_MAPPING_ERROR = 7,
    TECOCUSTOM_STATUS_EXECUTION_FAILED = 8,
    TECOCUSTOM_STATUS_NOT_SUPPORTED = 9,
    TECOCUSTOM_STATUS_LICENSE_ERROR = 10,
    TECOCUSTOM_STATUS_RUNTIME_PREREQUISITE_MISSING = 11,
    TECOCUSTOM_STATUS_RUNTIME_IN_PROGRESS = 12,
    TECOCUSTOM_STATUS_RUNTIME_FP_OVERFLOW = 13,
} tecocustomStatus_t;

size_t TECOCUSTOMWINAPI tecocustomGetVersion(void);
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomCreate(tecocustomHandle_t *handle);
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomDestroy(tecocustomHandle_t handle);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSetStream(tecocustomHandle_t handle,
                                                        sdaaStream_t streamId);
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGetStream(tecocustomHandle_t handle,
                                                        sdaaStream_t *streamId);

/*
 * TECOCUSTOM data type
 */
typedef enum {
    TECOCUSTOM_DATA_FLOAT = 0,
    TECOCUSTOM_DATA_HALF = 1,
    TECOCUSTOM_DATA_INT8 = 2,
    TECOCUSTOM_DATA_INT16 = 3,
    TECOCUSTOM_DATA_INT32 = 4,
    TECOCUSTOM_DATA_INT64 = 5,
    TECOCUSTOM_DATA_UINT8 = 6,
    TECOCUSTOM_DATA_BOOL = 7,
    TECOCUSTOM_DATA_DOUBLE = 8,
    TECOCUSTOM_DATA_BFLOAT16 = 9,
} tecocustomDataType_t;

/*
 * TECOCUSTOM data type
 */
typedef enum {
    TECOCUSTOM_TENSOR_NCHW = 0, /* row major (wStride = 1, hStride = w) */
    TECOCUSTOM_TENSOR_NHWC = 1, /* feature maps interleaved (cStride = 1) */
    TECOCUSTOM_TENSOR_CHWN =
        2, /* each image point is vector of element of C, vector length in data type */
    TECOCUSTOM_TENSOR_NWHC = 3,
    TECOCUSTOM_TENSOR_NCDHW = 4,
    TECOCUSTOM_TENSOR_NDHWC = 5,
    TECOCUSTOM_TENSOR_CDHWN = 6,
} tecocustomTensorFormat_t;

/*
 * TECOCUSTOM math type
 */

typedef enum {
    TECOCUSTOM_DEFAULT_MATH = 0,
    TECOCUSTOM_TENSOR_ACC_MATH = 1,
    TECOCUSTOM_TENSOR_ACC_MATH_ALLOW_CONVERSION = 2,
} tecocustomMathType_t;

/*
 * tecocustom propagate Nan
 */

typedef enum {
    TECOCUSTOM_NOT_PROPAGATE_NAN = 0,
    TECOCUSTOM_PROPAGATE_NAN = 1,
} tecocustomNanPropagation_t;

/*
 * TECOCUSTOM model mode type
 */

typedef enum {
    TECOCUSTOM_MODEL_TRAINING = 0,  // Default training mode
    TECOCUSTOM_MODEL_INFER = 1
} tecocustomModelMode_t;

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSetModelMode(tecocustomHandle_t handle,
                                                           tecocustomModelMode_t mode);
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGetModelMode(tecocustomHandle_t handle,
                                                           tecocustomModelMode_t *mode);

/*
 * Tensor Descriptor Start
 */
/* Create an instance of a generic Tensor descriptor */
tecocustomStatus_t TECOCUSTOMWINAPI
tecocustomCreateTensorDescriptor(tecocustomTensorDescriptor_t *tensorDesc);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSetTensor4dDescriptor(
    tecocustomTensorDescriptor_t tensorDesc, tecocustomTensorFormat_t format,
    tecocustomDataType_t dataType, /* image data type */
    int n,                         /* number of inputs (batch size) */
    int c,                         /* number of input feature maps */
    int h,                         /* height of input section */
    int w);                        /* width of input section */

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSetTensor4dDescriptorEx(
    tecocustomTensorDescriptor_t tensorDesc, tecocustomDataType_t dataType, /* image data type */
    int n, /* number of inputs (batch size) */
    int c, /* number of input feature maps */
    int h, /* height of input section */
    int w, /* width of input section */
    int nStride, int cStride, int hStride, int wStride);

tecocustomStatus_t TECOCUSTOMWINAPI
tecocustomGetTensor4dDescriptor(const tecocustomTensorDescriptor_t tensorDesc,
                                tecocustomDataType_t *dataType, /* image data type */
                                int *n,                         /* number of inputs (batch size) */
                                int *c,                         /* number of input feature maps  */
                                int *h,                         /* height of input section */
                                int *w,                         /* width of input section */
                                int *nStride, int *cStride, int *hStride, int *wStride);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSetTensorNdDescriptor(
    tecocustomTensorDescriptor_t tensorDesc, tecocustomDataType_t dataType, int nbDims,
    const int dimA[], const int strideA[]);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSetTensorNdDescriptorEx(
    tecocustomTensorDescriptor_t tensorDesc, tecocustomTensorFormat_t format,
    tecocustomDataType_t dataType, int nbDims, const int dimA[]);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGetTensorNdDescriptor(
    const tecocustomTensorDescriptor_t tensorDesc, int nbDimsRequested,
    tecocustomDataType_t *dataType, int *nbDims, int dimA[], int strideA[]);

/* Destroy an instance of Tensor4d descriptor */
tecocustomStatus_t TECOCUSTOMWINAPI
tecocustomDestroyTensorDescriptor(tecocustomTensorDescriptor_t tensorDesc);
/*
 * Tensor Descriptor End
 */

/*
 * TensorList Descriptor Start
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomCreateTensorListDescriptor(
    tecocustomTensorListDescriptor_t *tensorListDesc, int tensorNum);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSetTensorList4dDescriptor(
    tecocustomTensorListDescriptor_t tensorListDesc, int tensorIndex,
    tecocustomTensorFormat_t format, tecocustomDataType_t dataType, int n, int c, int h, int w);
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSetTensorList4dDescriptorEx(
    tecocustomTensorListDescriptor_t tensorListDesc, int tensorIndex, tecocustomDataType_t dataType,
    int n, int c, int h, int w, int nStride, int cStride, int hStride, int wStride);
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGetTensorList4dDescriptor(
    tecocustomTensorListDescriptor_t tensorListDesc, int tensorIndex,
    tecocustomDataType_t *dataType, int *n, int *c, int *h, int *w, int *nStride, int *cStride,
    int *hStride, int *wStride);
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSetTensorListNdDescriptor(
    tecocustomTensorListDescriptor_t tensorListDesc, int tensorIndex, tecocustomDataType_t dataType,
    int nbDims, const int dimA[], const int strideA[]);
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSetTensorListNdDescriptorEx(
    tecocustomTensorListDescriptor_t tensorListDesc, int tensorIndex,
    tecocustomTensorFormat_t format, tecocustomDataType_t dataType, int nbDims, const int dimA[]);
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGetTensorListNdDescriptor(
    const tecocustomTensorListDescriptor_t tensorListDesc, int tensorIndex, int nbDimsRequested,
    tecocustomDataType_t *dataType, int *nbDims, int dimA[], int strideA[]);
tecocustomStatus_t TECOCUSTOMWINAPI
tecocustomDestroyTensorListDescriptor(tecocustomTensorListDescriptor_t tensorListDesc);
/*
 * TensorList Descriptor End
 */

/*
 * Filter Descriptor Start
 */
/* Create an instance of FilterStruct */
tecocustomStatus_t TECOCUSTOMWINAPI
tecocustomCreateFilterDescriptor(tecocustomFilterDescriptor_t *filterDesc);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSetFilter4dDescriptor(
    tecocustomFilterDescriptor_t filterDesc, tecocustomDataType_t dataType, /* image data type */
    tecocustomTensorFormat_t format, int k, /* number of output feature maps */
    int c,                                  /* number of input feature maps */
    int h,                                  /* height of each input filter */
    int w);                                 /* width of  each input filter */

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGetFilter4dDescriptor(
    const tecocustomFilterDescriptor_t filterDesc,
    tecocustomDataType_t *dataType,           /* image data type */
    tecocustomTensorFormat_t *format, int *k, /* number of output feature maps */
    int *c,                                   /* number of input feature maps */
    int *h,                                   /* height of each input filter */
    int *w);                                  /* width of  each input filter */

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSetFilterNdDescriptor(
    tecocustomFilterDescriptor_t filterDesc, tecocustomDataType_t dataType, /* image data type */
    tecocustomTensorFormat_t format, int nbDims, const int filterDimA[]);

tecocustomStatus_t TECOCUSTOMWINAPI
tecocustomGetFilterNdDescriptor(const tecocustomFilterDescriptor_t filterDesc, int nbDimsRequested,
                                tecocustomDataType_t *dataType, /* image data type */
                                tecocustomTensorFormat_t *format, int *nbDims, int filterDimA[]);

tecocustomStatus_t TECOCUSTOMWINAPI
tecocustomDestroyFilterDescriptor(tecocustomFilterDescriptor_t filterDesc);

/*
 * Filter Descriptor End
 */

/*
 * Activation Descriptor Start
 */
typedef enum {
    TECOCUSTOM_ACTIVATION_SIGMOID = 0,
    TECOCUSTOM_ACTIVATION_RELU = 1,
    TECOCUSTOM_ACTIVATION_GELU = 2,
    TECOCUSTOM_ACTIVATION_SWIGLU = 3,
    TECOCUSTOM_ACTIVATION_TANH = 4,
    TECOCUSTOM_ACTIVATION_CLIPPED_RELU = 5,
    TECOCUSTOM_ACTIVATION_ELU = 6,
    TECOCUSTOM_ACTIVATION_IDENTITY = 7,
    TECOCUSTOM_ACTIVATION_SIGMOID_TAB = 8,
    TECOCUSTOM_ACTIVATION_ELU_TAB = 9,
    TECOCUSTOM_ACTIVATION_TANH_TAB = 10,
    TECOCUSTOM_ACTIVATION_LEAKYRELU = 11,
    TECOCUSTOM_ACTIVATION_SELU = 12,
    TECOCUSTOM_ACTIVATION_RELU6 = 13,
    TECOCUSTOM_ACTIVATION_SILU = 14,
    TECOCUSTOM_ACTIVATION_GELU_APPROXIMATE = 15,
    // accurate mode: do not use v128 or v16 inferface
    TECOCUSTOM_ACTIVATION_TANH_ACCURATE = 16,
    TECOCUSTOM_ACTIVATION_GELU_ACCURATE = 17,
    TECOCUSTOM_ACTIVATION_GELU_APPROXIMATE_ACCURATE = 18,
    TECOCUSTOM_ACTIVATION_SIGMOID_PRECISION = 19,
    TECOCUSTOM_ACTIVATION_SILU_TAB = 20,
    TECOCUSTOM_ACTIVATION_GELU_TAB = 21,
    TECOCUSTOM_ACTIVATION_ERF = 22,
    TECOCUSTOM_ACTIVATION_ERF_TAB = 23,
    TECOCUSTOM_ACTIVATION_MISH_INFERENCE = 24,
    TECOCUSTOM_ACTIVATION_HARDSWISH = 25,
    TECOCUSTOM_ACTIVATION_HARDSIGMOID = 26,
} tecocustomActivationMode_t;

tecocustomStatus_t TECOCUSTOMWINAPI
tecocustomCreateActivationDescriptor(tecocustomActivationDescriptor_t *activationDesc);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSetActivationDescriptor(
    tecocustomActivationDescriptor_t activationDesc, tecocustomActivationMode_t mode,
    tecocustomNanPropagation_t reluNanOpt,
    double coef); /* ceiling for clipped RELU, alpha for ELU */

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGetActivationDescriptor(
    const tecocustomActivationDescriptor_t activationDesc, tecocustomActivationMode_t *mode,
    tecocustomNanPropagation_t *reluNanOpt,
    double *coef); /* ceiling for clipped RELU, alpha for ELU */

tecocustomStatus_t TECOCUSTOMWINAPI
tecocustomDestroyActivationDescriptor(tecocustomActivationDescriptor_t activationDesc);

/*
 * Activation Descriptor End
 */

/*
 * Convolution Start
 */
/*
 *  convolution mode
 */
typedef enum {
    TECOCUSTOM_CONVOLUTION = 0,
    TECOCUSTOM_CROSS_CORRELATION = 1,
} tecocustomConvolutionMode_t;

/*
 *  convolution reorder type
 */
typedef enum {
    TECOCUSTOM_NO_REORDER = 0,
    TECOCUSTOM_FILTER_6D_REORDER = 1,
} tecocustomReorderType_t;

/* Create an instance of convolution descriptor */
tecocustomStatus_t TECOCUSTOMWINAPI
tecocustomCreateConvolutionDescriptor(tecocustomConvolutionDescriptor_t *convDesc);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSetConvolutionMathType(
    tecocustomConvolutionDescriptor_t convDesc, tecocustomMathType_t mathType);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGetConvolutionMathType(
    tecocustomConvolutionDescriptor_t convDesc, tecocustomMathType_t *mathType);

tecocustomStatus_t TECOCUSTOMWINAPI
tecocustomSetConvolutionGroupCount(tecocustomConvolutionDescriptor_t convDesc, int groupCount);

tecocustomStatus_t TECOCUSTOMWINAPI
tecocustomGetConvolutionGroupCount(tecocustomConvolutionDescriptor_t convDesc, int *groupCount);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSetConvolutionReorderType(
    tecocustomConvolutionDescriptor_t convDesc, tecocustomReorderType_t reorderType);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGetConvolutionReorderType(
    tecocustomConvolutionDescriptor_t convDesc, tecocustomReorderType_t *reorderType);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSetConvolution2dDescriptor(
    tecocustomConvolutionDescriptor_t convDesc, int pad_h, /* zero-padding height */
    int pad_w,                                             /* zero-padding width */
    int u,                                                 /* vertical filter stride */
    int v,                                                 /* horizontal filter stride */
    int dilation_h, /* filter dilation in the vertical dimension */
    int dilation_w, /* filter dilation in the horizontal dimension */
    tecocustomConvolutionMode_t mode, tecocustomDataType_t computeType);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGetConvolution2dDescriptor(
    const tecocustomConvolutionDescriptor_t convDesc, int *pad_h, /* zero-padding height */
    int *pad_w,                                                   /* zero-padding width */
    int *u,                                                       /* vertical filter stride */
    int *v,                                                       /* horizontal filter stride */
    int *dilation_h, /* filter dilation in the vertical dimension */
    int *dilation_w, /* filter dilation in the horizontal dimension */
    tecocustomConvolutionMode_t *mode, tecocustomDataType_t *computeType);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGetConvolution2dForwardOutputDim(
    const tecocustomConvolutionDescriptor_t convDesc,
    const tecocustomTensorDescriptor_t inputTensorDesc,
    const tecocustomFilterDescriptor_t filterDesc, int *n, int *c, int *h, int *w);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSetConvolutionNdDescriptor(
    tecocustomConvolutionDescriptor_t convDesc, int arrayLength, /* nbDims-2 size */
    const int padA[], const int filterStrideA[], const int dilationA[],
    tecocustomConvolutionMode_t mode, tecocustomDataType_t computeType); /* convolution data type */

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGetConvolutionNdDescriptor(
    const tecocustomConvolutionDescriptor_t convDesc, int arrayLengthRequested, int *arrayLength,
    int padA[], int filterStrideA[], int dilationA[], tecocustomConvolutionMode_t *mode,
    tecocustomDataType_t *computeType); /* convolution data type */

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGetConvolutionNdForwardOutputDim(
    const tecocustomConvolutionDescriptor_t convDesc,
    const tecocustomTensorDescriptor_t inputTensorDesc,
    const tecocustomFilterDescriptor_t filterDesc, int nbDims, int tensorOuputDimA[]);

/* Destroy an instance of convolution descriptor */
tecocustomStatus_t TECOCUSTOMWINAPI
tecocustomDestroyConvolutionDescriptor(tecocustomConvolutionDescriptor_t convDesc);

/*
 * Convolution End
 */

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomAmpUpdateScale(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t growthTrackerDesc,
    const void *growthTracker, const tecocustomTensorDescriptor_t foundInfDesc,
    const void *foundInf, const tecocustomTensorDescriptor_t currentScaleDesc, void *currentScale,
    double growthFactor, double backoffFactor, int growthInterval);

tecocustomStatus_t TECOCUSTOMWINAPI
tecocustomFusedRmsprop(tecocustomHandle_t handle, const tecocustomTensorDescriptor_t gradsDesc,
                       const void *grads, const tecocustomTensorDescriptor_t paramsDesc,
                       void *params, const tecocustomTensorDescriptor_t squareAvgsDesc,
                       void *squareAvgs, const tecocustomTensorDescriptor_t gradAvgsDesc,
                       void *gradAvgs, const tecocustomTensorDescriptor_t momentumBufferListDesc,
                       void *momentumBufferList, const float lr, const float alpha, const float eps,
                       const float weightDecay, const float momentum, const bool centered);

typedef enum {
    /* bnScale, bnBias tensor dims are 1xCxHxWx.. (one value per CHW...-slice,
       normalized over N slice) */
    TECOCUSTOM_BATCHNORM_PER_ACTIVATION_SBN = 0,

    /* bnScale, bnBias tensor dims are 1xCx1x1 (one value per C-dim normalized
       over Nx1xHxW subtensors) */
    TECOCUSTOM_BATCHNORM_SPATIAL_SBN = 1,

    /*
     * bnScale, bnBias tensor dims are 1xCx1x1 (one value per C-dim normalized
     * over Nx1xHxW subtensors). May be faster than TECOCUSTOM_BATCHNORM_SPATIAL but
     * imposes some limits on the range of values
     */
    TECOCUSTOM_BATCHNORM_SPATIAL_PERSISTENT_SBN = 2,
} tecocustomSyncBatchNormMode_t;

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSyncBatchNormalizationBackward(
    tecocustomHandle_t handle, const tecocustomSyncBatchNormMode_t mode, const void *alphaDataDiff,
    const void *betaDataDiff, const void *alphaParamDiff, const void *betaParamDiff,
    const tecocustomTensorDescriptor_t xDesc, /* same desc for x, dx, dy */
    const void *x, const tecocustomTensorDescriptor_t dyDesc, const void *dy,
    const tecocustomTensorDescriptor_t dxDesc, void *dx,
    const tecocustomTensorDescriptor_t savedMeanDesc, const void *savedMean,
    const tecocustomTensorDescriptor_t savedInvVarianceDesc, const void *savedInvVariance,
    const tecocustomTensorDescriptor_t bnScaleDesc, const void *bnScale,
    const tecocustomTensorDescriptor_t globalSumDyDesc, const void *globalSumDy,
    const tecocustomTensorDescriptor_t globalSumDyxmuDesc, const void *globalSumDyxmu,
    const double epsilon);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSyncBatchNormalizationForward(
    tecocustomHandle_t handle, tecocustomSyncBatchNormMode_t mode, const void *alpha,
    const void *beta, const tecocustomTensorDescriptor_t xDesc, const void *x,
    const tecocustomTensorDescriptor_t yDesc, void *y,
    const tecocustomTensorDescriptor_t bnScaleDesc, const void *bnScale,
    const tecocustomTensorDescriptor_t bnBiasDesc, const void *bnBias,
    const tecocustomTensorDescriptor_t resultRunningMeanDesc, void *resultRunningMean,
    const tecocustomTensorDescriptor_t resultRunningVarianceDesc, void *resultRunningVariance,
    const tecocustomTensorDescriptor_t saveMeanDesc, const void *saveMean,
    const tecocustomTensorDescriptor_t saveVarianceDesc, const void *saveVariance,
    const tecocustomTensorDescriptor_t saveInvVarianceDesc, const void *saveInvVariance,
    double epsilon, double exponentialAverageFactor);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSyncBNMeanVar(
    tecocustomHandle_t handle, tecocustomSyncBatchNormMode_t mode,
    const tecocustomTensorDescriptor_t xDesc, const void *x,
    const tecocustomTensorDescriptor_t sumXDesc, void *sumX,
    const tecocustomTensorDescriptor_t sumXsquareDesc, void *sumXsquare, const double epsilon);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSyncBNScaleBiasBackward_1(
    tecocustomHandle_t handle, const tecocustomSyncBatchNormMode_t mode,
    const tecocustomTensorDescriptor_t xDesc, /* same desc for x, dx, dy */
    const void *x, const tecocustomTensorDescriptor_t dyDesc, const void *dy,
    /* Same epsilon as forward pass */
    const tecocustomTensorDescriptor_t savedMeanDesc, const void *savedMean,
    const tecocustomTensorDescriptor_t savedInvVarianceDesc, const void *savedInvVariance,
    const tecocustomTensorDescriptor_t dBnScaleResultDesc, void *dBnScaleResult,
    const tecocustomTensorDescriptor_t dBnBiasResultDesc, void *dBnBiasResult,
    const tecocustomTensorDescriptor_t sumDyResultDesc, void *sumDyResult,
    const tecocustomTensorDescriptor_t sumDyxmuResultDesc, void *sumDyxmuResult,
    const double epsilon);
tecocustomStatus_t TECOCUSTOMWINAPI
tecocustomScaleWithBias(tecocustomHandle_t handle, const void *scale, const void *bias,
                        const bool biasAfterScale, const tecocustomTensorDescriptor_t xDesc,
                        const void *x, const tecocustomTensorDescriptor_t yDesc, void *y);
/**
 * @brief computes the sum of input, residual and bias after broadcasting
 * @param handle handle to the Tecocustom library
 * @param input the shape of input is (1, S, B, H)
 * @param bias the shape of bias is (1, 1, 1, H)
 * @param residual the shape of residual is (1, S, B, H)
 * @param out the shape of out is (1, S, B, H)
 * @param p preserved parameter
 * @return tecocustomStatus_t
 */

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomBiasDropoutForward(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t inputDesc, const void *input,
    const tecocustomTensorDescriptor_t biasDesc, const void *bias,
    const tecocustomTensorDescriptor_t residualDesc, const void *residual,
    const tecocustomTensorDescriptor_t outDesc, void *out, float p);

/**
 * @brief computes the backward of biasdropout
 * @param handle handle to the Tecocustom library
 * @param gradOut the shape of grad_out is (1, S, B, H)
 * @param gradInput the shape of grad_input is (1, S, B, H)
 * @param gradBias the shape of grad_bias is (1, 1, 1, H)
 * @param gradResidual the shape of grad_residual is (1, S, B, H)
 * @param p preserved parameter
 * @return tecocustomStatus_t
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomBiasDropoutBackward(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t gradOutDesc, const void *gradOut,
    const tecocustomTensorDescriptor_t gradInputDesc, void *gradInput,
    const tecocustomTensorDescriptor_t gradBiasDesc, void *gradBias,
    const tecocustomTensorDescriptor_t gradResidualDesc, void *gradResidual, float p);

/**
 * @brief Get tecocustomFusedNorm op workspace param's size
 * @param workSpaceSizeInByte pointer to workspace size
 * @param nTotal the number of input tensor
 * @return tecocustomStatus_t
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGetNormWorkspaceSize(size_t *workSpaceSizeInByte,
                                                                   size_t nTotal);
/**
 * @brief Calculate the norm of multiple sets of tensors
 * @param handle handle to the Tecocustom library
 * @param size the set of tensor sizes in the input and output
 * @param devVec the list of input tensor
 * @param retNorm return grad_sum
 * @param maxNormGrad scalar, max_norm_grad
 * @return tecocustomStatus_t
 */
tecocustomStatus_t TECOCUSTOMWINAPI
tecocustomFusedNorm(tecocustomHandle_t handle, const tecocustomTensorDescriptor_t sizeDesc,
                    const void *size, const tecocustomTensorListDescriptor_t devVecDesc,
                    void **devVec, const tecocustomTensorDescriptor_t retNormDesc, void *retNorm,
                    void *workspace, const double maxNormGrad);

/**
 * @brief Calculate the value of rms_norm
 * @param handle handle to the Tecocustom library
 * @param x the input Tensor
 * @param gamma the weight Tensor to affine output
 * @param beta the bias Tensor to affine output
 * @param residual the residual input to fused
 * @param bias the previous layers's bias to fused
 * @param out the output tensor
 * @param residualOut the residual output to fused
 * @param inVar the var output to fused
 * @param epsilon a small float number to avoid divide 0
 * @param beginNormAxis the begin axis to normalize
 * @param quantScale the quant scale
 * @param quantRoundType the quant round type
 * @param quantMaxBound the quant max bound to clip
 * @param quantMinBound the quant min bound to clip
 * @return tecocustomStatus_t
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomFusedRMSNorm(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t xDesc, const void *x,
    const tecocustomTensorDescriptor_t gammaDesc, const void *gamma,
    const tecocustomTensorDescriptor_t betaDesc, const void *beta,
    const tecocustomTensorDescriptor_t residualDesc, const void *residual,
    const tecocustomTensorDescriptor_t biasDesc, const void *bias,
    const tecocustomTensorDescriptor_t outDesc, void *out,
    const tecocustomTensorDescriptor_t residualOutDesc, void *residualOut,
    const tecocustomTensorDescriptor_t inVarDesc, void *inVar, const float epsilon,
    const int beginNormAxis, const float quantScale = -1, const float quantRoundType = 0,
    const float quantMaxBound = 0, const float quantMinBound = 0);

/**
 * @brief Calculate the value of bias_act
 * @param handle handle to the Tecocustom library
 * @param x the input Tensor
 * @param bias the input bias Tensor. If it is None, no bias addition would be performed. Otherwise,
 * the bias will be added before activation function
 * @param dequantScales the dequantization scale tensor
 * @param shift the shift tensor, used to shift the input tensor before activation function
 * @param smooth the smooth tensor, used to smooth the input tensor before activation function
 * @param out the output tensor
 * @param act_mode the activation method, specify the activation function to be used
 * @param quantScale the quant scale
 * @param quantRoundType the quant round type
 * @param quantMaxBound the quant max bound to clip
 * @param quantMinBound the quant min bound to clip
 * @return tecocustomStatus_t
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomFusedBiasAct(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t xDesc, const void *x,
    const tecocustomTensorDescriptor_t biasDesc, const void *bias,
    const tecocustomTensorDescriptor_t dequantScalesDesc, const void *dequantScales,
    const tecocustomTensorDescriptor_t shiftDesc, const void *shift,
    const tecocustomTensorDescriptor_t smoothDesc, const void *smooth,
    const tecocustomTensorDescriptor_t outDesc, void *out, const tecocustomActivationMode_t actMode,
    const float quantScale = -1, const float quantRoundType = 0, const float quantMaxBound = 0,
    const float quantMinBound = 0);
/**
 * @brief computes the value of lars_optimizer, r50 fusion-specific operator, supporting only one
 * specific shape.
 * @param handle handle to the Tecocustom library
 * @param grad Pointer to the gradients, containing the loss function's gradient with respect to the
 * weights for the current batch
 * @param weight Pointer to the model weights, representing the parameters being trained
 * @param buffer Buffer for storing intermediate calculations, can hold information like the
 * previous weight updates
 * @param weightDecay scalar, Weight decay factor
 * @param momentum scalar, Momentum factor
 * @param eeta scalar, hyperparameter representing the confidence in parameter changes during an
 * update for each layer
 * @param lr scalar, Represents the current learning rate
 * @param eps scalar, Small constant for preventing division by zero
 * @param isFirst scalar, Flag indicating whether this is the first update
 * @return tecocustomStatus_t
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomResnet50IntelLarsOptimizer(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t gradDesc, const void *grad,
    const tecocustomTensorDescriptor_t weightDesc, void *weight,
    const tecocustomTensorDescriptor_t bufferDesc, void *buffer, const float weightDecay,
    const float momentum, const float eeta, const float lr, const float eps, bool isFirst);

/**
 * @brief Apply rotary position embeddings to query (q) and key (k) tensors.
 * @param handle handle to the Tecocustom library
 * @param q The query tensor of shape (bs, seq_len, q_head_nums, size_per_head)
 * @param k The key tensor of shape (bs, seq_len, k_head_nums, size_per_head)
 * @param sin A tensor of shape (seq_len, size_per_head)
 * @param cos A tensor of shape(seq_len, size_per_head)
 * @param qOut The query output tensor of shape (bs, seq_len, q_head_nums, size_per_head)
 * @param kOut The key output tensor of shape (bs, seq_len, k_head_nums, size_per_head)
 * @param embeddingDim Scalar, the dimensionality of the embedding vectors.it determines the size
 * of the positional embeddings.
 * @param useInHalfMode Scalar, use_in_half_mode = true, q/k be consider as first part = [0,
 * half_embedding_dim), second part = [half_embedding_dim, embedding_dim);use_in_half_mode = false,
 * q/k be consider as first part = {0,2,4,6,8,...}, second part = {1,3,5,7,9,...}
 * @param useOutHalfMode Scalar, use_out_half_mode = true, q_out/k_out be consider as first part
 * = [0, half_embedding_dim), second part = [half_embedding_dim, embedding_dim);use_out_half_mode =
 * false, q_out/k_out be consider as first part = {0,2,4,6,8,...}, second part = {1,3,5,7,9,...}
 * @return tecocustomStatus_t
 */
tecocustomStatus_t TECOCUSTOMWINAPI
tecocustomRotaryEmbeddingExt(tecocustomHandle_t handle, const tecocustomTensorDescriptor_t qDesc,
                             const void *q, const tecocustomTensorDescriptor_t kDesc, const void *k,
                             const tecocustomTensorDescriptor_t sinDesc, const void *sin,
                             const tecocustomTensorDescriptor_t cosDesc, const void *cos,
                             const tecocustomTensorDescriptor_t qOutDesc, void *qOut,
                             const tecocustomTensorDescriptor_t kOutDesc, void *kOut,
                             const int embeddingDim, bool useInHalfMode, bool useOutHalfMode);

/**
 * @brief Apply rotary position embeddings backward to query (q) and key (k) tensors.
 * @param handle handle to the Tecocustom library
 * @param dqOut The gradient of the output with respect to the query tensor (q), shape is (bs,
 * seq_len, q_head_nums, size_per_head)
 * @param dkOut The gradient of the output with respect to the key tensor (k), shape is (bs,
 * seq_len, k_head_nums, size_per_head)
 * @param sin A tensor of shape (seq_len, size_per_head)
 * @param cos A tensor of shape(seq_len, size_per_head)
 * @param dq An intermediate tensor representing the gradients with respect to the query tensor
 * (q), This tensor will be updated to reflect the gradients after applying the backward operation,
 * shape is (bs, seq_len, q_head_nums, size_per_head)
 * @param dk An intermediate tensor representing the gradients with respect to the key tensor (k),
 * This tensor will be updated to reflect the gradients after applying the backward operation, shape
 * is (bs, seq_len, k_head_nums, size_per_head)
 * @param embeddingDim Scalar, the dimensionality of the embedding vectors.it determines the size
 * of the positional embeddings.
 * @param useInHalfMode Scalar, use_in_half_mode = true, dq_out/dk_out be consider as first part
 * = [0, half_embedding_dim), second part = [half_embedding_dim, embedding_dim);use_in_half_mode =
 * false, dq_out/dk_out be consider as first part = {0,2,4,6,8,...}, second part = {1,3,5,7,9,...}
 * @param useOutHalfMode Scalar, use_out_half_mode = true, d_q/d_k be consider as first part
 * = [0, half_embedding_dim), second part = [half_embedding_dim, embedding_dim);use_out_half_mode =
 * false,  d_q/d_k be consider as first part = {0,2,4,6,8,...}, second part = {1,3,5,7,9,...}
 * @return tecocustomStatus_t
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomRotaryEmbeddingExtBackward(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t dqOutDesc, const void *dqOut,
    const tecocustomTensorDescriptor_t dkOutDesc, const void *dkOut,
    const tecocustomTensorDescriptor_t sinDesc, const void *sin,
    const tecocustomTensorDescriptor_t cosDesc, const void *cos,
    const tecocustomTensorDescriptor_t dqDesc, void *dq, const tecocustomTensorDescriptor_t dkDesc,
    void *dk, const int embeddingDim, bool useInHalfMode, bool useOutHalfMode);

/**
 * @brief computes the value of ema_optimizer
 * @param handle handle to the Tecocustom library
 * @param ema the list of ema tensor
 * @param msd the list of msd tensor
 * @param size the set of tensor sizes in the ema and msd
 * @param weightDecay Scalar, weight decay coefficient
 * @return tecocustomStatus_t
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomEmaOptimizer(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t sizeDesc, const void *size,
    const tecocustomTensorListDescriptor_t emaDesc, void **ema,
    const tecocustomTensorListDescriptor_t msdDesc, void **msd, const float weightDecay);

/**
 * @brief verify whether tensor list contains invalid value, if not, perform scaling
 * @param handle handle to the Tecocustom library
 * @param size the set of tensor sizes in the input and output
 * @param scalar Scalar, output = input / scalar when no invalid value
 * @param devVec the list of input tensor
 * @param devVecOut the list of output tensor
 * @param devRet true when contains invalid value, otherwise false
 * @return tecocustomStatus_t
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomFusedVSCheckInvalidOut(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t sizeDesc, const void *size,
    const tecocustomTensorDescriptor_t scalarDesc, const void *scalar,
    const tecocustomTensorListDescriptor_t devVecDesc, void **devVec,
    const tecocustomTensorListDescriptor_t devVecOutDesc, void **devVecOut,
    const tecocustomTensorDescriptor_t devRetDesc, void *devRet);

/**
 * @brief verify whether tensor list contains invalid value and perform scaling
 * @param handle handle to the Tecocustom library
 * @param size the set of tensor sizes in the input and output
 * @param devVec the list of input/output tensor
 * @param devRet 1.0 when contains invalid value, otherwise 0.0
 * @param scalar Scalar, output = input * scalar
 * @return tecocustomStatus_t
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomFusedVSCheckInvalid(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t sizeDesc, const void *size,
    const tecocustomTensorListDescriptor_t devVecDesc, void **devVec,
    const tecocustomTensorDescriptor_t devRetDesc, void *devRet, const float scalar);

/**
 * @brief computes the gelu of biasbackward
 * @param handle handle to the Tecocustom library
 * @param input the format of input is ND
 * @param bias the format of bias is ND
 * @param outGrad the format of out_grad is ND
 * @param inputGrad the format of input_grad is ND
 * @param biasGrad the format of bias_grad is ND
 * @return tecocustomStatus_t
 */

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomBiasGeluBackward(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t inputDesc, const void *input,
    const tecocustomTensorDescriptor_t biasDesc, const void *bias,
    const tecocustomTensorDescriptor_t outGradDesc, const void *outGrad,
    const tecocustomTensorDescriptor_t inputGradDesc, void *inputGrad,
    const tecocustomTensorDescriptor_t biasGradDesc, void *biasGrad);

/**
 * @brief compute the value of fusedbiasgelu
 * @param handle handle to the Tecocustom library
 * @param act output, ND format
 * @param bias input, ND format
 * @param input input, ND format
 * @param forceHalfOut whether the result is saved in half
 * @return tecocustomStatus_t
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomBiasGeluForward(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t inputDesc, const void *input,
    const tecocustomTensorDescriptor_t biasDesc, const void *bias,
    const tecocustomTensorDescriptor_t actDesc, void *act, bool forceHalfOut);

/**
 * @brief Get tecocustomLambOptimizer op workspace param's size
 * @param workspaceSize pointer to workspace size
 * @param nTotal the number of input tensor
 * @return tecocustomStatus_t
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGetLambOptimizerWorkspaceSize(size_t *workspaceSize,
                                                                            size_t nTotal);
/**
 * @brief Computes the update for the LAMB (Layer-wise Adaptive Moments optimizer for Batch
 * training) optimizer
 * @param sizeDesc Descriptor for the size tensor
 * @param size Tensor containing the sizes of each parameter
 * @param handle Handle to the Tecocustom library
 * @param wDesc Descriptor for the weights tensors
 * @param vecW List of weight tensors
 * @param gDesc Descriptor for the gradient tensors
 * @param vecG List of gradient tensors
 * @param expAvgDesc Descriptor for the first moment (mean) tensors
 * @param expAvg List of first moment tensors
 * @param avgSqDesc Descriptor for the second moment (uncentered variance) tensors
 * @param expAvgSq List of second moment tensors
 * @param adamStepDesc Descriptor for the adam step tensors
 * @param adamStep List of adam step tensors

 * @param workspaceDesc Descriptor for the workspace tensor
 * @param workspace Workspace memory for temporary calculations
 * @param nowstep Current optimization step
 * @param lr Learning rate
 * @param beta1 Exponential decay rate for the first moment estimates
 * @param beta2 Exponential decay rate for the second moment estimates
 * @param eps Small constant for numerical stability
 * @param weightDecay Weight decay coefficient
 * @param clamp Clipping threshold for the trust ratio
 * @param adam Boolean flag to use Adam instead of AdamW
 * @param debias Boolean flag to perform bias correction
 * @return tecocustomStatus_t Status of the operation
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomLambOptimizer(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t sizeDesc, const void *size,
    const tecocustomTensorListDescriptor_t vecWDesc, void **vecW,
    const tecocustomTensorListDescriptor_t vecGDesc, void **vecG,
    const tecocustomTensorListDescriptor_t expAvgDesc, void **expAvg,
    const tecocustomTensorListDescriptor_t expAvgSqDesc, void **expAvgSq,
    const tecocustomTensorListDescriptor_t adamStepDesc, void **adamStep, void *workspace,
    const int nowstep, const float lr, const float beta1, const float beta2, const float eps,
    const float weightDecay, const float clamp, const bool adam, const bool debias);

/**
 * @brief Combine the current gradient with the last update information for the current update.
 * @param g the format of g is ND
 * @param p the format of p is ND
 * @param v the format of v is ND
 * @param lr scalar, learning rate
 * @param muF scalar, momentum parameter
 * @param coeff scalar, decay coefficient
 * @param useNesterov bool, whether to use momentum parameter
 * @param l2Decay bool, whether to use a decay coefficient
 */

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomMomentum(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t lrDesc, const void *lr,
    const tecocustomTensorDescriptor_t gDesc, const void *g,
    const tecocustomTensorDescriptor_t pDesc, void *p, const tecocustomTensorDescriptor_t vDesc,
    void *v, const float muF, const float coeff, bool useNesterov, bool l2Decay);
/**
 * @brief compute the value of groupAdam
 * @param handle handle to the Tecocustom library
 * @param nTotal  ND format, the size of each vec
 * @param vecG  each vec_g[i] is ND format
 * @param vecP  each vec_p[i] is ND format
 * @param vecM  each vec_m[i] is ND format
 * @param vecV  each vec_v[i] is ND format
 * @param beta1 Exponential decay rate for the first moment estimates
 * @param beta2 Exponential decay rate for the second moment estimates
 * @param beta1Correction beta1 coefficient
 * @param beta2Correction beta2 coefficient
 * @param epsilon Small constant for numerical stability
 * @param lr  Learning rate
 * @param decay decay coefficient
 * @param adamMode 0 or 1
 * @return tecocustomStatus_t
 */
tecocustomStatus_t TECOCUSTOMWINAPI
tecocustomGroupAdam(tecocustomHandle_t handle, const tecocustomTensorDescriptor_t nTotalDesc,
                    const void *nTotal, const tecocustomTensorListDescriptor_t vecGDesc,
                    void **vecG, const tecocustomTensorListDescriptor_t vecPDesc, void **vecP,
                    const tecocustomTensorListDescriptor_t vecMDesc, void **vecM,
                    const tecocustomTensorListDescriptor_t vecVDesc, void **vecV, const float beta1,
                    const float beta2, const float beta1Correction, const float beta2Correction,
                    const float epsilon, const float lr, const float decay, bool adamMode);

/**
 * @brief computes the value of MergedMomentum
 * @param handle handle to the Tecocustom library
 * @param lr learning rate
 * @param coeff decay coefficient
 * @param l2Decay whether to use a decay coefficient
 * @param size containing the sizes of each parameter
 * @param g the list of g tensor
 * @param p the list of p tensor
 * @param v the list of v tensor
 * @param muF momentum parameter
 * @param useNesterov whether to use momentum parameter
 * @return tecocustomStatus_t
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomMergedMomentum(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t lrDesc, const void *lr,
    const tecocustomTensorDescriptor_t coeffDesc, const void *coeff,
    const tecocustomTensorDescriptor_t l2DecayDesc, const void *l2Decay,
    const tecocustomTensorDescriptor_t sizeDesc, const void *size,
    const tecocustomTensorListDescriptor_t gDesc, void **g,
    const tecocustomTensorListDescriptor_t pDesc, void **p,
    const tecocustomTensorListDescriptor_t vDesc, void **v, const float muF, bool useNesterov);
/**
 * @brief compute the value of groupadamamsgrad
 * @param handle handle to the Tecocustom library
 * @param nTotal  ND format, the size of each vec
 * @param vecG  each vec_g[i] is ND format
 * @param vecP  each vec_p[i] is ND format
 * @param vecM  each vec_m[i] is ND format
 * @param vecV  each vec_v[i] is ND format
 * @param vecMaxV  each vec_max_v[i] is ND format
 * @param beta1 Exponential decay rate for the first moment estimates
 * @param beta2 Exponential decay rate for the second moment estimates
 * @param beta1Correction beta1 coefficient
 * @param beta2Correction beta2 coefficient
 * @param epsilon Small constant for numerical stability
 * @param lr  Learning rate
 * @param decay decay coefficient
 * @param adamMode 0 or 1
 * @return tecocustomStatus_t
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGroupAdamAmsgrad(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t nTotalDesc, const void *nTotal,
    const tecocustomTensorListDescriptor_t vecGDesc, void **vecG,
    const tecocustomTensorListDescriptor_t vecPDesc, void **vecP,
    const tecocustomTensorListDescriptor_t vecMDesc, void **vecM,
    const tecocustomTensorListDescriptor_t vecVDesc, void **vecV,
    const tecocustomTensorListDescriptor_t vecMaxVDesc, void **vecMaxV, const float beta1,
    const float beta2, const float beta1Correction, const float beta2Correction,
    const float epsilon, const float lr, const float decay, bool adamMode);

/**
 * @brief Get tecocustomLarsOptimizer op workspace param's size
 * @param workspaceSize pointer to workspace size
 * @param nTotal the number of input tensor
 * @return tecocustomStatus_t
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGetLarsOptimizerWorkspaceSize(size_t *workspaceSize,
                                                                            size_t nTotal);

/**
 * @brief computes the value of LarsOptimizer
 * @param handle handle to the Tecocustom library
 * @param size containing the sizes of each parameter
 * @param g the list of g tensor
 * @param p the list of p tensor
 * @param v the list of v tensor
 * @param workspace the format of v is ND
 * @param weightDecay scalar, Weight decay factor
 * @param momentum scalar, Momentum factor
 * @param eta scalar, hyperparameter representing the confidence changes during an update for each
 * layer
 * @param dampening scalar, adjusting the magnitude of updates in the iterative process.
 * @param nesterov bool, whether to use momentum parameter
 * @param epsilon scalar, the safety factor ensures the stability of numerical computations
 * @param lr scalar, Represents the current learning rate
 * @return tecocustomStatus_t
 */

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomLarsOptimizer(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t sizeDesc, const void *size,
    const tecocustomTensorListDescriptor_t gDesc, void **g,
    const tecocustomTensorListDescriptor_t pDesc, void **p,
    const tecocustomTensorListDescriptor_t vDesc, void **v, void *workspace,
    const float weightDecay, const float momentum, const float eta, const float dampening,
    const bool nesterov, const float epsilon, const float lr);
/**
 * @brief compute the value of mergedadam
 * @param handle handle to the Tecocustom library
 * @param lr  list of learning rate
 * @param nTotal  ND format, the size of each vec
 * @param beta1Correction list of beta1 coefficient
 * @param beta2Correction list of beta2 coefficient
 * @param vecG  each vec_g[i] is ND format
 * @param vecP  each vec_p[i] is ND format
 * @param vecM  each vec_m[i] is ND format
 * @param vecV  each vec_v[i] is ND format
 * @param beta1 Exponential decay rate for the first moment estimates
 * @param beta2 Exponential decay rate for the second moment estimates
 * @param epsilon Small constant for numerical stability
 * @param decay decay coefficient
 * @param adamMode 0 or 1
 * @return tecocustomStatus_t
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomMergedAdam(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t lrDesc, const void *lr,
    const tecocustomTensorDescriptor_t nTotalDesc, const void *nTotal,
    const tecocustomTensorDescriptor_t beta1CorrectionDesc, const void *beta1Correction,
    const tecocustomTensorDescriptor_t beta2CorrectionDesc, const void *beta2Correction,
    const tecocustomTensorListDescriptor_t vecGDesc, void **vecG,
    const tecocustomTensorListDescriptor_t vecPDesc, void **vecP,
    const tecocustomTensorListDescriptor_t vecMDesc, void **vecM,
    const tecocustomTensorListDescriptor_t vecVDesc, void **vecV, const float beta1,
    const float beta2, const float epsilon, const float decay, bool adamMode);

/**
 * @brief compute the value of swigluactivateforward
 * @param handle handle to the Tecocustom library
 * @param src  input, the format is 4D
 * @param dst  output, the format is 4D
 * @return tecocustomStatus_t
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSwigluActivateForward(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t srcDesc, const void *src,
    const tecocustomTensorDescriptor_t dstDesc, void *dst);

/**
 * @brief Computes the outputs for the Adamw optimizer operation.
 * @param handle Handle to the Tecocustom library.
 * @param paramDesc Descriptor for the parameter tensor.
 * @param param Pointer to the parameter tensor.
 * @param gradDesc Descriptor for the gradient tensor.
 * @param grad Pointer to the gradient tensor.
 * @param moment1Desc Descriptor for the first moment tensor.
 * @param moment1 Pointer to the first moment tensor.
 * @param moment2Desc Descriptor for the second moment tensor.
 * @param moment2 Pointer to the second moment tensor.
 * @param beta1PowDesc Descriptor for the tensor holding the power of beta1.
 * @param beta1Pow Pointer to the tensor holding the power of beta1.
 * @param beta2PowDesc Descriptor for the tensor holding the power of beta2.
 * @param beta2Pow Pointer to the tensor holding the power of beta2.
 * @param lrDesc Descriptor for the learning rate tensor.
 * @param lr Pointer to the learning rate tensor.
 * @param paramOutDesc Descriptor for the output parameter tensor.
 * @param paramOut Pointer to the output parameter tensor.
 * @param moment1OutDesc Descriptor for the output first moment tensor.
 * @param moment1Out Pointer to the output first moment tensor.
 * @param moment2OutDesc Descriptor for the output second moment tensor.
 * @param moment2Out Pointer to the output second moment tensor.
 * @param beta1OutDesc Descriptor for the tensor holding the updated beta1 power.
 * @param beta1Out Pointer to the tensor holding the updated beta1 power.
 * @param beta2OutDesc Descriptor for the tensor holding the updated beta2 power.
 * @param beta2Out Pointer to the tensor holding the updated beta2 power.
 * @param beta1 Scalar value for the beta1 coefficient.
 * @param beta2 Scalar value for the beta2 coefficient.
 * @param eps Scalar value for the epsilon parameter to prevent division by zero.
 * @param deviceScale Integer representing the scale of the device.
 * @param lrRatio Ratio applied to the learning rate, allowing for adjustment based on external
 * factors or conditions.
 * @param coeff Coefficient used to scale the weight decay term or other regularization factors
 * within the AdamW optimizer.
 * @param isAdam Select AdamW optimizer or Adam optimizer.
 * @return tecocustomStatus_t Status of the computation.
 */

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomPdGeneralAdamOut(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t paramDesc, const void *param,
    const tecocustomTensorDescriptor_t gradDesc, const void *grad,
    const tecocustomTensorDescriptor_t moment1Desc, const void *moment1,
    const tecocustomTensorDescriptor_t moment2Desc, const void *moment2,
    const tecocustomTensorDescriptor_t beta1PowDesc, const void *beta1Pow,
    const tecocustomTensorDescriptor_t beta2PowDesc, const void *beta2Pow,
    const tecocustomTensorDescriptor_t lrDesc, const void *lr,
    const tecocustomTensorDescriptor_t paramOutDesc, void *paramOut,
    const tecocustomTensorDescriptor_t moment1OutDesc, void *moment1Out,
    const tecocustomTensorDescriptor_t moment2OutDesc, void *moment2Out,
    const tecocustomTensorDescriptor_t beta1OutDesc, void *beta1Out,
    const tecocustomTensorDescriptor_t beta2OutDesc, void *beta2Out, const float beta1,
    const float beta2, const float eps, int deviceScale, float lrRatio, float coeff, bool isAdam);
/**
 * @brief computes the value of SwigluActivateBackward
 * @param handle handle to the Tecocustom library
 * @param gradSrc the shape of grad_src is (1, S, B, 2H)
 * @param gradDst the shape of grad_dst is (1, S, B, H)
 * @param src the shape of src is (1, S, B, 2H)
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSwigluActivateBackward(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t gradDstDesc, const void *gradDst,
    const tecocustomTensorDescriptor_t srcDesc, const void *src,
    const tecocustomTensorDescriptor_t gradSrcDesc, void *gradSrc);

/**
 * @brief Get tecocustomGemmOptim op workspace param's size
 * @param workSpaceSizeInByte pointer to workspace size
 * @param nTotal the number of input tensor
 * @return tecocustomStatus_t
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGemmOptimWorkspaceSize(size_t *workSpaceSizeInByte,
                                                                     const unsigned M,
                                                                     const unsigned N,
                                                                     const unsigned K);

/**
 * @brief computes the value of GemmOpt
 * @param handle handle to the Tecocustom library
 * @param matADesc Descriptor for the matA tensor, the shape is (M, K)
 * @param matBDesc Descriptor for the matB tensor, the shape is (K, N)
 * @param matCDesc Descriptor for the matC tensor, the shape is (M, N)
 * @param isformatA whether matA is format
 * @param isformatB whether matB is format
 */
tecocustomStatus_t TECOCUSTOMWINAPI
tecocustomGemmOptim(tecocustomHandle_t handle, const tecocustomTensorDescriptor_t matADesc,
                    const void *matA, const tecocustomTensorDescriptor_t matBDesc, const void *matB,
                    const tecocustomTensorDescriptor_t matCDesc, void *matC, void *workspace,
                    bool isformatA, bool isformatB);

/*
 * @brief format matrix A in GEMM
 * @param handle handle to the Tecocustom library
 * @param src pointer to the unformatted tensor
 * @param dst pointer to the formatted tensor
 * @param N the dimensions of the other matrix
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGemmOptimFormatA(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t srcDesc, const void *src,
    const tecocustomTensorDescriptor_t dstDesc, void *dst, int64_t N);

/*
 * @brief format Matrix B in GEMM
 * @param handle handle to the Tecocustom library
 * @param src pointer to the unformatted tensor
 * @param dst pointer to the formatted tensor
 * @param M the dimensions of the other matrix
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGemmOptimFormatB(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t srcDesc, const void *src,
    const tecocustomTensorDescriptor_t dstDesc, void *dst, int64_t M);

/*
 * @brief Executes the Stochastic Gradient Descent (SGD) optimizer with optional momentum and
 * Nesterov updates.
 * @param handle Handle to the Tecocustom library context.
 * @param sizeDesc Tensor descriptor representing the size of the tensors.
 * @param size Pointer to the size information of the tensors.
 * @param vecPDesc Tensor list descriptor for the parameters (weights) to be updated.
 * @param vecP Pointer to the list of parameter tensors (weights).
 * @param vecGDesc Tensor list descriptor for the gradients of the parameters.
 * @param vecG Pointer to the list of gradient tensors.
 * @param vecVDesc Tensor list descriptor for the velocity (momentum) buffers, used when momentum is
 * enabled.
 * @param vecV Pointer to the list of velocity (momentum) tensors.
 * @param lr Learning rate for the SGD optimizer.
 * @param momentum Momentum factor for the optimizer.
 * @param dampening Dampening factor for momentum.
 * @param weightDecay Weight decay factor (L2 regularization) applied to the parameters.
 * @param nesterov Boolean flag indicating whether to use Nesterov accelerated gradient.
 * @param isFirst Boolean flag indicating if this is the first iteration of optimization.
 */

tecocustomStatus_t TECOCUSTOMWINAPI
tecocustomSgdOptimizer(tecocustomHandle_t handle, const tecocustomTensorDescriptor_t sizeDesc,
                       const void *size, const tecocustomTensorListDescriptor_t vecPDesc,
                       void **vecP, const tecocustomTensorListDescriptor_t vecGDesc, void **vecG,
                       const tecocustomTensorListDescriptor_t vecVDesc, void **vecV, const float lr,
                       const float momentum, const float dampening, const float weightDecay,
                       const bool nesterov, const bool isFirst);

/**
 * @brief Get the workspace size for the forward pass of FlashAttention.
 * @param workspaceSize Pointer to the workspace size.
 * @param qSeqlen Length of the query sequence.
 * @param kvSeqlen Length of the key-value sequence.
 * @param batchSize Number of batches.
 * @param numHeads Number of attention heads.
 * @param sizePerHead Size per attention head.
 * @return tecocustomStatus_t Status of the operation.
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGetFlashAttentionForwardWorkspaceSize(
    size_t *workspaceSize, int qSeqlen, int kvSeqlen, int batchSize, int numHeads,
    int qkSizePerHead, int vSizePerHead);

/**
 * @brief Get the workspace size for the backward pass of FlashAttention.
 * @param workspaceSize Pointer to the workspace size.
 * @param qSeqlen Length of the query sequence.
 * @param kvSeqlen Length of the key-value sequence.
 * @param batchSize Number of batches.
 * @param numHeads Number of attention heads.
 * @param headGroup Group size for attention heads.
 * @param sizePerHead Size per attention head.
 * @return tecocustomStatus_t Status of the operation.
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGetFlashAttentionBackwardWorkspaceSize(
    size_t *workspaceSize, int qSeqlen, int kvSeqlen, int batchSize, int numHeads, int headGroup,
    int qkSizePerHead, int vSizePerHead);

/**
 * @brief Get the save info size for the forward pass of FlashAttention.
 * @param saveInfoSize Pointer to the save info size.
 * @param qSeqlen Length of the query sequence.
 * @param kvSeqlen Length of the key-value sequence.
 * @param batchSize Number of batches.
 * @param numHeads Number of attention heads.
 * @return tecocustomStatus_t Status of the operation.
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGetFlashAttentionForwardSaveInfoSize(
    int *saveInfoSize, int qSeqlen, int kvSeqlen, int batchSize, int numHeads);
/*
 * @brief Computes the Flash Attention Forward pass.
 * @param handle handle to the Tecocustom library
 * @param q_data_desc Tensor descriptor for the query tensor, which has the shape
 * @param q_data Pointer to the query data
 * @param k_data_desc Tensor descriptor for the key tensor, which has the shape
 * @param k_data Pointer to the key data
 * @param v_data_desc Tensor descriptor for the value tensor, which has the shape
 * @param v_data Pointer to the value data
 * @param o_data_desc Tensor descriptor for the output tensor, which has the shape
 * @param o_data Pointer to the output data
 * @param fwd_tempo_space_desc Tensor descriptor for temporary space used during forward pass
 * @param fwd_tempo_space Pointer to the temporary space used during the forward pass
 * @param train_info_ptr_desc Tensor descriptor for training information
 * @param train_info_ptr Pointer to the training information
 * @param attn_bias_desc Tensor descriptor for the attention bias, which may have the shape
 * @param attn_bias Pointer to the attention bias data
 * @param q_ld Leading dimension for the query tensor
 * @param q_stride Stride between consecutive query sequences
 * @param q_batch_ld Leading dimension for the query batch
 * @param k_ld Leading dimension for the key tensor
 * @param k_stride Stride between consecutive key sequences
 * @param k_batch_ld Leading dimension for the key batch
 * @param v_ld Leading dimension for the value tensor
 * @param v_stride Stride between consecutive value sequences
 * @param v_batch_ld Leading dimension for the value batch
 * @param batch_size Number of batches
 * @param q_seq_len Sequence length of the query
 * @param kv_seq_len Sequence length of the key and value
 * @param size_per_head Size of each attention head
 * @param num_heads Number of attention heads
 * @param o_ld Leading dimension for the output tensor
 * @param o_stride Stride between consecutive output sequences
 * @param o_batch_ld Leading dimension for the output batch
 * @param qk_scalar Scaling factor for the query-key dot product
 * @param head_groups Number of head groups (used in multi-query or grouped-query attention)
 * @param is_training Boolean indicating whether the model is in training mode
 * @param attn_bias_stride Stride for the attention bias
 * @param is_mask_up_triangle Boolean indicating if upper triangular mask is applied
 * @param is_alibi Boolean indicating if "alibi" bias is used in attention
 * @param head_begin Starting index of the head range
 * @param total_head_num Total number of heads in the attention mechanism
 * @param q_offset_logic_ Query offset logic
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomFlashAttentionForward(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t qDataDesc, const void *qData,
    const tecocustomTensorDescriptor_t kDataDesc, const void *kData,
    const tecocustomTensorDescriptor_t vDataDesc, const void *vData,
    const tecocustomTensorDescriptor_t oDataDesc, void *oData,
    const tecocustomTensorDescriptor_t fwdTempoSpaceDesc, const void *fwdTempoSpace,
    const tecocustomTensorDescriptor_t trainInfoPtrDesc, void *trainInfoPtr,
    const tecocustomTensorDescriptor_t attnBiasDesc, const void *attnBias, const int qld,
    const int qStride, const int qBatchld, const int kld, const int kStride, const int kBatchld,
    const int vld, const int vStride, const int vBatchld, const int batchSize, const int qSeqlen,
    const int kvSeqlen, const int qkSizePerHead, const int vSizePerHead, const int numHeads,
    const int old, const int oStride, const int oBatchld, const float qkScalar,
    const int headGroups, const bool isTraining, const int attnBiasStride,
    const bool isMaskUpTriangle, const bool isAlibi, const int headBegin, const int totalHeadNum,
    const int qOffsetLogic_, const float clip_value, const bool pvc_k_flag, const bool pvc_v_flag);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGetFlashAttentionLayout(
    int seq_len, int batch_size, int num_heads, int size_per_head, const void *origin_data,
    void *layout_data, int seq_len_stride, int batch_size_stride, int num_heads_stride,
    int shuffle_size, tecocustomDataType_t D_type, sdaaStream_t stream);

/**
 * @brief Computes the Flash Attention Backward pass.
 * @param handle Handle to the Tecocustom library, which manages resources and kernel launches.
 * @param qDataDesc Tensor descriptor for the query tensor, describing the shape and data type.
 * @param qData Pointer to the query tensor data.
 * @param kDataDesc Tensor descriptor for the key tensor, describing the shape and data type.
 * @param kData Pointer to the key tensor data.
 * @param vDataDesc Tensor descriptor for the value tensor, describing the shape and data type.
 * @param vData Pointer to the value tensor data.
 * @param dqDataDesc Tensor descriptor for the gradient of the query tensor (dQ), describing the
 * shape and data type.
 * @param dqData Pointer to the gradient of the query tensor data.
 * @param dkDataDesc Tensor descriptor for the gradient of the key tensor (dK), describing the shape
 * and data type.
 * @param dkData Pointer to the gradient of the key tensor data.
 * @param dvDataDesc Tensor descriptor for the gradient of the value tensor (dV), describing the
 * shape and data type.
 * @param dvData Pointer to the gradient of the value tensor data.
 * @param doDataDesc Tensor descriptor for the gradient of the output tensor (dO), describing the
 * shape and data type.
 * @param doData Pointer to the gradient of the output tensor data.
 * @param fwdTempoSpaceDesc Tensor descriptor for the temporary space used during the forward pass.
 * @param fwdTempoSpace Pointer to the temporary space used during the forward pass.
 * @param trainInfoPtrDesc Tensor descriptor for training information, which contains auxiliary
 * information for backpropagation.
 * @param trainInfoPtr Pointer to the training information used during backward computation.
 * @param attnBiasDesc Tensor descriptor for the attention bias, which describes its shape and type.
 * @param attnBias Pointer to the attention bias tensor, applied during the attention calculation.
 * @param qld Leading dimension for the query tensor, typically the size of the last dimension
 * (sequence length).
 * @param qStride Stride between consecutive query sequences.
 * @param qBatchld Leading dimension for the query tensor when using batch processing.
 * @param kld Leading dimension for the key tensor, typically the size of the last dimension
 * (sequence length).
 * @param kStride Stride between consecutive key sequences.
 * @param kBatchld Leading dimension for the key tensor when using batch processing.
 * @param vld Leading dimension for the value tensor, typically the size of the last dimension
 * (sequence length).
 * @param vStride Stride between consecutive value sequences.
 * @param vBatchld Leading dimension for the value tensor when using batch processing.
 * @param dqld Leading dimension for the gradient of the query tensor (dQ).
 * @param dqStride Stride between consecutive gradients of query sequences.
 * @param dqBatchld Leading dimension for the gradient of the query tensor (dQ) when using batch
 * processing.
 * @param dkld Leading dimension for the gradient of the key tensor (dK).
 * @param dkStride Stride between consecutive gradients of key sequences.
 * @param dkBatchld Leading dimension for the gradient of the key tensor (dK) when using batch
 * processing.
 * @param dvld Leading dimension for the gradient of the value tensor (dV).
 * @param dvStride Stride between consecutive gradients of value sequences.
 * @param dvBatchld Leading dimension for the gradient of the value tensor (dV) when using batch
 * processing.
 * @param batchSize Number of batches.
 * @param qSeqlen Sequence length of the query tensor.
 * @param kvSeqlen Sequence length of the key and value tensors.
 * @param sizePerHead Size of each attention head (dimensionality of per-head attention).
 * @param numHeads Number of attention heads.
 * @param dold Leading dimension for the gradient of the output tensor (dO).
 * @param doStride Stride between consecutive gradients of output sequences.
 * @param doBatchld Leading dimension for the gradient of the output tensor (dO) when using batch
 * processing.
 * @param qkScalar Scalar applied to the query-key dot product during attention (typically 1 /
 * sqrt(sizePerHead)).
 * @param headGroups Number of head groups, used in multi-query or grouped-query attention
 * mechanisms.
 * @param isTraining Boolean flag indicating whether the model is in training mode (true if
 * training, false if inference).
 * @param attnBiasStride Stride for the attention bias tensor, indicating spacing between
 * consecutive sequences.
 * @param isMaskUpTriangle Boolean indicating whether an upper triangular mask (causal mask) is
 * applied to the attention.
 * @param isAlibi Boolean flag indicating if "alibi" bias is used, which biases attention scores
 * based on relative positions.
 * @param headBegin Starting index of the head range to process in the attention mechanism (useful
 * in multi-head setups).
 * @param totalHeadNum Total number of heads in the attention mechanism.
 * @param qOffsetLogic_ Query offset logic, indicating how query data is logically offset for
 * different heads or batches.
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomFlashAttentionBackward(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t qDataDesc, const void *qData,
    const tecocustomTensorDescriptor_t kDataDesc, const void *kData,
    const tecocustomTensorDescriptor_t vDataDesc, const void *vData,
    const tecocustomTensorDescriptor_t dqDataDesc, void *dqData,
    const tecocustomTensorDescriptor_t dkDataDesc, void *dkData,
    const tecocustomTensorDescriptor_t dvDataDesc, void *dvData,
    const tecocustomTensorDescriptor_t doDataDesc, const void *doData,
    const tecocustomTensorDescriptor_t bkdTempoSpaceDesc, const void *bkdTempoSpace,
    const tecocustomTensorDescriptor_t trainInfoPtrDesc, const void *trainInfoPtr,
    const tecocustomTensorDescriptor_t attnBiasDesc, const void *attnBias, const int qld,
    const int qStride, const int qBatchld, const int kld, const int kStride, const int kBatchld,
    const int vld, const int vStride, const int vBatchld, const int dqld, const int dqStride,
    const int dqBatchld, const int dkld, const int dkStride, const int dkBatchld, const int dvld,
    const int dvStride, const int dvBatchld, const int batchSize, const int qSeqlen,
    const int kvSeqlen, const int qkSizePerHead, const int vSizePerHead, const int numHeads,
    const int dold, const int doStride, const int doBatchld, const float qkScalar,
    const int headGroups, const bool isTraining, const int attnBiasStride,
    const bool isMaskUpTriangle, const bool isAlibi, const int headBegin, const int totalHeadNum,
    const int qOffsetLogic_, const float clip_value, const bool pvc_k_flag, const bool pvc_v_flag);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomFusedLayerNorm(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t xDesc, const void *x,
    const tecocustomTensorDescriptor_t biasDesc, const void *bias,
    const tecocustomTensorDescriptor_t residualDesc, const void *residual,
    const tecocustomTensorDescriptor_t gammaDesc, const void *gamma,
    const tecocustomTensorDescriptor_t betaDesc, const void *beta,
    const tecocustomTensorDescriptor_t outDesc, void *out,
    const tecocustomTensorDescriptor_t residualOutDesc, void *residualOut,
    const tecocustomTensorDescriptor_t meanDesc, void *mean,
    const tecocustomTensorDescriptor_t varianceDesc, void *variance, const float epsilon,
    const float residualAlpha, const int beginNormAxis, const float quantScale = -1,
    const int quantRoundType = 0, const float quantMaxBound = 0, const float quantMinBound = 0);
/**
 * @brief Cluster points index within a radius.
 * @param handle Handle to the Tecocustom library, which manages resources and kernel launches.
 * @param newXYZDesc Tensor descriptor for the newXYZ tensor, describing the shape and data type.
 * @param newXYZ input and  the shape is (b, m, 3)
 * @param xyzDesc Tensor descriptor for the idx tensor, describing the shape and data type.
 * @param xyz input and the shape is (b, n, 3).
 * @param idxDesc Tensor descriptor for the dix tensor, describing the shape and data type.
 * @param idx output and the shape is (b,m,nsample).
 * @param radius distance radius
 * @return tecocustomStatus_t Status of the operation.
 */
tecocustomStatus_t TECOCUSTOMWINAPI
tecocustomBallQuery(tecocustomHandle_t handle, const tecocustomTensorDescriptor_t newXYZDesc,
                    const void *newXYZ, const tecocustomTensorDescriptor_t xyzDesc, const void *xyz,
                    const tecocustomTensorDescriptor_t idxDesc, void *idx, const float radius);

/**
 * @brief Group points by given indices.
 * @param handle Handle to the Tecocustom library, which manages resources and kernel launches.
 * @param pointsDesc Tensor descriptor for the points tensor, describing the shape and data type.
 * @param points input and  the shape is (b, c, n)
 * @param idxDesc Tensor descriptor for the idx tensor, describing the shape and data type.
 * @param idx input and the shape is (b, npoints, nsample).
 * @param outDesc Tensor descriptor for the out tensor, describing the shape and data type.
 * @param out output and the shape is (b,c, m, nsample)
 * @return tecocustomStatus_t Status of the operation.
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomGroupingOperation(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t pointsDesc, const void *points,
    const tecocustomTensorDescriptor_t idxDesc, const void *idx,
    const tecocustomTensorDescriptor_t outDesc, void *out);
/**
 * @brief Get the save info size for the Gather Points.
 * @param handle Handle to the Tecocustom library, which manages resources and kernel launches.
 * @param pointsDesc Tensor descriptor for the points tensor, describing the shape and data type.
 * @param points input and  the shape is (b,c,n)
 * @param idxDesc Tensor descriptor for the idx tensor, describing the shape and data type.
 * @param idx input and the shape is (b,m).
 * @param outDesc Tensor descriptor for the out tensor, describing the shape and data type.
 * @param out output and the shape is (b,c,m).
 * @return tecocustomStatus_t Status of the operation.
 */
tecocustomStatus_t TECOCUSTOMWINAPI
tecocustomGatherPoints(tecocustomHandle_t handle, const tecocustomTensorDescriptor_t pointsDesc,
                       const void *points, const tecocustomTensorDescriptor_t idxDesc,
                       const void *idx, const tecocustomTensorDescriptor_t outDesc, void *out);

/**
 * @brief Finds the three nearest neighbors for each point in 'unknown' from points in 'known'.
 * @param unknown Tensor of shape (b, n, 3) representing unknown points.
 * @param known Tensor of shape (b, m, 3) representing known points.
 * @param dist2 Tensor of shape (b, n, 3) containing squared distances to the three nearest
 * neighbors.
 * @param idx Tensor of shape (b, n, 3) containing indices of the three nearest neighbors.
 * @return tecocustomStatus_t
 */
tecocustomStatus_t TECOCUSTOMWINAPI
tecocustomThreeNN(tecocustomHandle_t handle, const tecocustomTensorDescriptor_t unknownDesc,
                  const void *unknown, const tecocustomTensorDescriptor_t knownDesc,
                  const void *known, const tecocustomTensorDescriptor_t dist2Desc, void *dist2,
                  const tecocustomTensorDescriptor_t idxDesc, void *idx);

/**
 * @brief Performs three-point interpolation
 * @param points Tensor of shape (b, c, m) representing the input points.
 * @param idx Tensor of shape (b, n, 3) representing the indices.
 * @param weight Tensor of shape (b, n, 3) representing the weights.
 * @param out Tensor of shape (b, c, n) representing the interpolated output.
 * @return tecocustomStatus_t
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomThreeInterpolate(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t pointsDesc, const void *points,
    const tecocustomTensorDescriptor_t idxDesc, const void *idx,
    const tecocustomTensorDescriptor_t weightDesc, const void *weight,
    const tecocustomTensorDescriptor_t outDesc, void *out);

/**
 * @brief fusion yolo head structure, supported yolo 8, yolo9,yolo10,yolo11
 * @param handle Handle to the Tecocustom library, which manages resources and kernel launches.
 * @param xDesc Tensor descriptor for input.
 * @param sub_0_0Desc Tensor descriptor for sub param.
 * @param add_1_0Desc Tensor descriptor for add param.
 * @param disable_add_0_1 set 1 for yolo10.
 * @param disable_sub_1_1 set 1 for yolo10.
 * @param div_0_2 set 1 for yolo10.
 * @param mul_1_2Desc Tensor descriptor for mul param.
 * @param index_class class index for channel.
 * @param yDesc Tensor descriptor for output.
 * @return tecocustomStatus_t Status of the operation.
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomYoloHead(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t xDesc, const void *x,
    const tecocustomTensorDescriptor_t sub_0_0Desc, const void *sub_0_0,
    const tecocustomTensorDescriptor_t add_1_0Desc, const void *add_1_0, int disable_add_0_1,
    int disable_sub_1_1, float div_0_2, const tecocustomTensorDescriptor_t mul_1_2Desc,
    const void *mul_1_2, int index_class, const tecocustomTensorDescriptor_t yDesc, void *y);

/**
 * @brief Adjust the scores of selected words.
 * @param preIds The sequence of predicted word IDs, which is the sequence of words currently
 * generated by the model.
 * @param penaltyScores Used to adjust the scores of specific words to control the quality of the
 * generated text.
 * @param frequencyScores Frequency scores, used to adjust the scores based on the frequency of
 * words.
 * @param presenceScores Used to adjust the scores based on the number of times a word appears in
 * the current context.
 * @param temperatures Temperature parameters, used to control the intensity of score adjustment.
 * @param badTokens A list of IDs for undesirable words, used to make stricter adjustments to the
 * scores of specific undesirable words.
 * @param curLen The length of the current generated sequence, used to determine if the minimum
 * generation length has been reached.
 * @param minLen The minimum generation length, used to ensure that the generated text reaches a
 * certain length.
 * @param eosTokenId The ID of the end-of-sequence token, used to determine the end of the generated
 * sequence.
 * @param logits The original log probability scores output by the model.
 */
tecocustomStatus_t TECOCUSTOMWINAPI tecocustomTokenPenaltyMultiScoresV2(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t preIdsDesc, const void *preIds,
    const tecocustomTensorDescriptor_t penaltyScoresDesc, const void *penaltyScores,
    const tecocustomTensorDescriptor_t frequencyScoresDesc, const void *frequencyScores,
    const tecocustomTensorDescriptor_t presenceScoresDesc, const void *presenceScores,
    const tecocustomTensorDescriptor_t temperaturesDesc, const void *temperatures,
    const tecocustomTensorDescriptor_t badTokensDesc, const void *badTokens,
    const tecocustomTensorDescriptor_t curLenDesc, const void *curLen,
    const tecocustomTensorDescriptor_t minLenDesc, const void *minLen,
    const tecocustomTensorDescriptor_t eosTokenIdDesc, const void *eosTokenId,
    const tecocustomTensorDescriptor_t logitsDesc, void *logits);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSelectiveScan(
    tecocustomHandle_t handle, const tecocustomTensorDescriptor_t uDesc, const void *u,
    const tecocustomTensorDescriptor_t deltaDesc, void *delta,
    const tecocustomTensorDescriptor_t ADesc, void *A, const tecocustomTensorDescriptor_t BDesc,
    void *B, tecocustomTensorDescriptor_t CDesc, void *C, tecocustomTensorDescriptor_t DDesc,
    void *D, tecocustomTensorDescriptor_t deltaBiasDesc, void *deltaBias,
    tecocustomTensorDescriptor_t xDesc, void *x, tecocustomTensorDescriptor_t outDesc, void *out,
    const bool enable_softplus, tecocustomTensorDescriptor_t zDesc = nullptr, void *z = nullptr,
    tecocustomTensorDescriptor_t outzDesc = nullptr, void *outz = nullptr);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomAddAxpy(
    tecocustomHandle_t handle, const void *alpha, const tecocustomTensorDescriptor_t aDesc,
    const void *a, const tecocustomTensorDescriptor_t yDesc, const void *y,
    const tecocustomTensorDescriptor_t cDesc, void *c);

tecocustomStatus_t TECOCUSTOMWINAPI tecocustomSelectiveScanBackward(
    tecocustomHandle_t handle,
    const tecocustomTensorDescriptor_t uDesc, const void *u,
    const tecocustomTensorDescriptor_t deltaDesc, const void *delta,
    const tecocustomTensorDescriptor_t ADesc, const void *A,
    const tecocustomTensorDescriptor_t BDesc, const void *B,
    const tecocustomTensorDescriptor_t CDesc, const void *C,
    const tecocustomTensorDescriptor_t DDesc, const void *D,
    const tecocustomTensorDescriptor_t deltaBiasDesc, const void *deltaBias,
    const tecocustomTensorDescriptor_t zDesc, const void *z,
    const tecocustomTensorDescriptor_t outDesc, const void *Out,
    const tecocustomTensorDescriptor_t dOutDesc, const void *dOut,
    const tecocustomTensorDescriptor_t xDesc, const void *x,
    const tecocustomTensorDescriptor_t duDesc, void *du,
    const tecocustomTensorDescriptor_t dDeltaDesc, void *dDelta,
    const tecocustomTensorDescriptor_t dADesc, void *dA,
    const tecocustomTensorDescriptor_t dBDesc, void *dB,
    const tecocustomTensorDescriptor_t dCDesc, void *dC,
    const tecocustomTensorDescriptor_t dDDesc, void *dD,
    const tecocustomTensorDescriptor_t dDeltaBiasDesc, void *dDeltaBias,
    const tecocustomTensorDescriptor_t dZDesc, void *dZ,
    const tecocustomTensorDescriptor_t outZDesc, void *outZ,
    bool kDeltaSoftplus);
#if defined(__cplusplus)
}
#endif

#endif  // CUSTOM_INCLUDE_TECOCUSTOM_H_
