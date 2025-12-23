#ifndef CUSTOM_INCLUDE_BUILTIN_TYPE_H_
#define CUSTOM_INCLUDE_BUILTIN_TYPE_H_

#include "custom/common/tensor.h"
#include "custom/include/tecocustom.h"
#include "custom/include/tecocustom_ext.h"

// #ifdef DNN_INCLUDE_TECOCUSTOM_H_
// #else
typedef struct tecocustomContext tecocustomHandle;
typedef struct tecocustomTensorStruct tecocustomTensorDescriptor;
typedef struct tecocustomConvolutionStruct tecocustomConvolutionDescriptor;
typedef struct tecocustomActivationStruct tecocustomActivationDescriptor;
typedef struct tecocustomResidualConvParamStruct tecocustomResidualConvParamDescriptor;
typedef struct tecocustomShortcutConvParamStruct tecocustomShortcutConvParamDescriptor;

struct tecocustomContext {
    int slave_group_num;  // slave group number
    int slave_core_num;   // slave core number
    int slave_ldm_size;   // slave ldm size
    sdaaStream_t stream;
    tecocustomModelMode_t model_mode;
};

struct tecocustomActivationStruct {
    tecocustomActivationMode_t mode;
    tecocustomNanPropagation_t reluNanOpt;
    double coef;
    void *tab_A, *tab_B;
};

/*
 * Convolution start
 */

struct tecocustomConvolutionStruct {
    int pad_h;      /* zero-padding height */
    int pad_w;      /* zero-padding width */
    int u;          /* vertical filter stride */
    int v;          /* horizontal filter stride */
    int dilation_h; /* filter dilation in the vertical dimension */
    int dilation_w; /* filter dilation in the horizontal dimension */
    int groupCount;
    int arrayLength;
    int *padA;
    int *filterStrideA;
    int *dilationA;
    tecocustomConvolutionMode_t mode;
    tecocustomDataType_t dataType;
    tecocustomMathType_t mathType;
    tecocustomReorderType_t reorderType;
};
/*
 * Convolution End
 */

/*
 * residual_block Start
 */
struct tecocustomResidualConvParamStruct {
    void *w[TECOCUSTOM_MAX_RESIDUAL_CONV_NUM] = {nullptr, nullptr, nullptr};
    void *bias[TECOCUSTOM_MAX_RESIDUAL_CONV_NUM] = {nullptr, nullptr, nullptr};

    tecocustomTensorDescriptor_t xDesc[TECOCUSTOM_MAX_RESIDUAL_CONV_NUM] = {nullptr, nullptr,
                                                                            nullptr};
    tecocustomFilterDescriptor_t wDesc[TECOCUSTOM_MAX_RESIDUAL_CONV_NUM] = {nullptr, nullptr,
                                                                            nullptr};
    tecocustomTensorDescriptor_t biasDesc[TECOCUSTOM_MAX_RESIDUAL_CONV_NUM] = {nullptr, nullptr,
                                                                               nullptr};
    tecocustomTensorDescriptor_t yDesc[TECOCUSTOM_MAX_RESIDUAL_CONV_NUM] = {nullptr, nullptr,
                                                                            nullptr};
    tecocustomConvolutionDescriptor_t convDesc[TECOCUSTOM_MAX_RESIDUAL_CONV_NUM] = {
        nullptr, nullptr, nullptr};
    tecocustomActivationDescriptor_t actDesc[TECOCUSTOM_MAX_RESIDUAL_CONV_NUM] = {nullptr, nullptr,
                                                                                  nullptr};
};

struct tecocustomShortcutConvParamStruct {
    void *w = nullptr;
    void *bias = nullptr;

    tecocustomTensorDescriptor_t xDesc = nullptr;
    tecocustomFilterDescriptor_t wDesc = nullptr;
    tecocustomTensorDescriptor_t biasDesc = nullptr;
    tecocustomTensorDescriptor_t yDesc = nullptr;
    tecocustomConvolutionDescriptor_t convDesc = nullptr;
    tecocustomActivationDescriptor_t actDesc = nullptr;
};

struct tecocustomResidualBlockForwardParamsPackStruct {
    tecocustomResidualBlockMode_t residual_mode;
    int residual_conv_num;
    // add z
    tecocustomTensorDescriptor_t zDesc = nullptr;
    void *z = nullptr;
    // residual branch
    tecocustomResidualConvParamStruct *residualConvDesc;
    // shortcut branch
    tecocustomShortcutConvParamStruct *shortcutConvDesc = nullptr;
};
/*
 * residual_block End
 */

#endif  // CUSTOM_INCLUDE_BUILTIN_TYPE_H_
