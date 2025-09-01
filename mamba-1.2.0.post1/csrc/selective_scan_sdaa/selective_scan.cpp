/******************************************************************************
 * Copyright (c) 2023, Tri Dao.
 ******************************************************************************/

// #include <c10/cuda/CUDAGuard.h>
// #include <c10/cuda/CUDAStream.h>
// #include <torch/python.h>
#include <ATen/ATen.h>
#include <ATen/AccumulateType.h>
#include <torch/library.h>
#include <torch/extension.h>
#include <torch_sdaa/sdaa_extension.h>
#include <c10/sdaa/SDAAGuard.h>
#include <tecocustom.h>
// #include "selective_scan.h"

#define CHECK_SHAPE(x, ...) TORCH_CHECK(x.sizes() == at::IntArrayRef({__VA_ARGS__}), #x " must have shape (" #__VA_ARGS__ ")")

std::vector<at::Tensor>
selective_scan_fwd(const at::Tensor &u, const at::Tensor &delta,
                  const at::Tensor &A, const at::Tensor &B, const at::Tensor &C,
                  const c10::optional<at::Tensor> &D_,
                  const c10::optional<at::Tensor> &z_,
                  const c10::optional<at::Tensor> &delta_bias_,
                  bool delta_softplus) {
  auto input_type = u.scalar_type();
  TORCH_CHECK(input_type == at::kFloat || input_type == at::kHalf);
  TORCH_CHECK(input_type == delta.scalar_type());
  TORCH_CHECK(input_type == A.scalar_type());

  const bool is_variable_B = B.dim() >= 3;
  const bool is_variable_C = C.dim() >= 3;

  TORCH_CHECK(input_type == B.scalar_type());
  TORCH_CHECK(input_type == C.scalar_type());
  TORCH_CHECK(u.is_privateuseone());
  TORCH_CHECK(delta.is_privateuseone());
  TORCH_CHECK(A.is_privateuseone());
  TORCH_CHECK(B.is_privateuseone());
  TORCH_CHECK(C.is_privateuseone());

  TORCH_CHECK(u.stride(-1) == 1 || u.size(-1) == 1);
  TORCH_CHECK(delta.stride(-1) == 1 || delta.size(-1) == 1);

  const auto sizes = u.sizes();
  const int batch_size = sizes[0];
  const int dim = sizes[1];
  const int seqlen = sizes[2];
  const int dstate = A.size(1);
  const int n_groups = is_variable_B ? B.size(1) : 1;

  CHECK_SHAPE(u, batch_size, dim, seqlen);
  CHECK_SHAPE(delta, batch_size, dim, seqlen);
  CHECK_SHAPE(A, dim, dstate);

  if (!is_variable_B) {
      CHECK_SHAPE(B, dim, dstate);
  } else {
      CHECK_SHAPE(B, batch_size, n_groups, dstate, seqlen);
      TORCH_CHECK(B.stride(-1) == 1 || B.size(-1) == 1);
  }
  if (!is_variable_C) {
      CHECK_SHAPE(C, dim, dstate);
  } else {
      CHECK_SHAPE(C, batch_size, n_groups, dstate, seqlen);
      TORCH_CHECK(C.stride(-1) == 1 || C.size(-1) == 1);
  }


  if (D_.has_value()) {
      auto D = D_.value();
      TORCH_CHECK(D.scalar_type() == at::kFloat);
      TORCH_CHECK(D.is_privateuseone());
      TORCH_CHECK(D.stride(-1) == 1 || D.size(-1) == 1);
      CHECK_SHAPE(D, dim);
  }

  if (delta_bias_.has_value()) {
      auto delta_bias = delta_bias_.value();
      TORCH_CHECK(delta_bias.scalar_type() == at::kFloat);
      TORCH_CHECK(delta_bias.is_privateuseone());
      TORCH_CHECK(delta_bias.stride(-1) == 1 || delta_bias.size(-1) == 1);
      CHECK_SHAPE(delta_bias, dim);
  }

  at::Tensor z, out_z;
  const bool has_z = z_.has_value();
  if (has_z) {
      z = z_.value();
      TORCH_CHECK(z.scalar_type() == input_type);
      TORCH_CHECK(z.is_privateuseone());
      TORCH_CHECK(z.stride(-1) == 1 || z.size(-1) == 1);
      CHECK_SHAPE(z, batch_size, dim, seqlen);
      out_z = at::empty_like(z);
  } 

  // seqlen / (core_nums * chunk_size)
  const int chunk_size = 512;
  const int n_chunks = (seqlen + chunk_size - 1) / chunk_size;  

  // at::Tensor out = torch::empty_like(u);
  // Right now u has BHL layout and delta has HBL layout, and we want out to have HBL layout
  at::Tensor out = at::empty_like(delta);
  at::Tensor x;
  x = at::empty({2, batch_size, n_chunks, dstate, dim},
        u.options().dtype(at::kFloat)).contiguous();

  // u, delta: [B D L] => [B L D] 
  auto u_c = u.permute({0, 2, 1}).contiguous(); 
  auto delta_c = delta.permute({0, 2, 1}).contiguous();
  // A: [D N] => [N D]
  auto A_c = A.permute({1, 0}).contiguous();
  // B, C:[D N] => [N D] or [B G N L]
  at::Tensor B_c;
  at::Tensor C_c;
  if (!is_variable_B) { 
    B_c = B.permute({1, 0}).contiguous();
  } else {
    B_c = B.contiguous();
  } 
  if (!is_variable_C) { 
    C_c = C.permute({1, 0}).contiguous();
  } else {
    C_c = C.contiguous();
  } 

  // D [D]
  at::Tensor D;
  if (D_.has_value()) {
    D = D_.value();
  } else {
    D = at::zeros({dim}, u.options());
  }

  // z [B D L] => [B L D]
  at::Tensor z_c;
  if (z_.has_value()){
    z_c = z.permute({0, 2, 1}).contiguous();
  } else {
    z = at::ones_like(u);  
    z_c = z.permute({0, 2, 1}).contiguous();
  }

  // deltaBias [D]
  at::Tensor deltaBias;
  if (delta_bias_.has_value()) {
    deltaBias = delta_bias_.value();
  } else {
    deltaBias = at::zeros({dim}, u.options());
  }

  int uDim[3] = {batch_size, seqlen, dim}; 
  int deltaDim[3] = {batch_size, seqlen, dim};
  int ADim[2] = {dstate, dim};

  auto B_dims = B_c.sizes();
  int64_t B_nDims = B_dims.size();
  int BDim[TECOCUSTOM_DIM_MAX];
  for (int i = 0; i < B_nDims; ++i) {
    BDim[i] = static_cast<int>(B_dims[i]);
  }
  auto C_dims = C_c.sizes();
  int64_t C_nDims = C_dims.size();
  int CDim[TECOCUSTOM_DIM_MAX];
  for (int i = 0; i < C_nDims; ++i) {
    CDim[i] = static_cast<int>(C_dims[i]);
  } // in size
  
  int DDim[1] = {dim};
  int zDim[3] = {batch_size, seqlen, dim};
  int deltaBiasDim[1] = {dim};
  int xDim[5] = {2, batch_size, n_chunks, dstate, dim};
  int outDim[3] = {batch_size, seqlen, dim};
  
  int Stride[5] = {0};
  
  void* sdaa_u_data = u_c.data_ptr();
  void* sdaa_delta_data = delta_c.data_ptr();
  void* sdaa_A_data = A_c.data_ptr();
  void* sdaa_B_data = B_c.data_ptr();
  void* sdaa_C_data = C_c.data_ptr();
  void* sdaa_D_data = D.data_ptr();
  void* sdaa_z_data = z_c.data_ptr();
  void* sdaa_deltaBias_data = deltaBias.data_ptr();
  void* sdaa_x_data = x.data_ptr();
  void* sdaa_out_data = out.data_ptr();

  tecocustomHandle_t tecocustomHandle;
  tecocustomCreate(&tecocustomHandle);

  sdaaStream_t stream;
  sdaaStreamCreate(&stream);
  tecocustomSetStream(tecocustomHandle, stream);

  tecocustomDataType_t inputdataType = TECOCUSTOM_DATA_FLOAT;
  if (u.dtype() == at::kHalf) {
      inputdataType = TECOCUSTOM_DATA_HALF;
  }
  tecocustomDataType_t weightdataType = inputdataType;
  /*
  tecocustomDataType_t weightdataType = TECOCUSTOM_DATA_FLOAT;
  if (delta.dtype() == at::kHalf) {
      weightdataType = TECOCUSTOM_DATA_HALF;
  }
  */

  tecocustomTensorDescriptor_t uDesc;
  tecocustomTensorDescriptor_t deltaDesc;
  tecocustomTensorDescriptor_t ADesc;
  tecocustomTensorDescriptor_t BDesc;
  tecocustomTensorDescriptor_t CDesc;
  tecocustomTensorDescriptor_t DDesc;
  tecocustomTensorDescriptor_t zDesc;
  tecocustomTensorDescriptor_t deltaBiasDesc;
  tecocustomTensorDescriptor_t xDesc;
  tecocustomTensorDescriptor_t outDesc;

  tecocustomCreateTensorDescriptor(&uDesc);
  tecocustomCreateTensorDescriptor(&deltaDesc);
  tecocustomCreateTensorDescriptor(&ADesc);
  tecocustomCreateTensorDescriptor(&BDesc);
  tecocustomCreateTensorDescriptor(&CDesc);
  tecocustomCreateTensorDescriptor(&DDesc);
  tecocustomCreateTensorDescriptor(&zDesc);
  tecocustomCreateTensorDescriptor(&deltaBiasDesc);
  tecocustomCreateTensorDescriptor(&xDesc);
  tecocustomCreateTensorDescriptor(&outDesc);
  
  tecocustomSetTensorNdDescriptor(uDesc, inputdataType, 3, uDim, Stride);
  tecocustomSetTensorNdDescriptor(deltaDesc, inputdataType, 3, deltaDim, Stride);
  tecocustomSetTensorNdDescriptor(ADesc, weightdataType, 2, ADim, Stride);
  tecocustomSetTensorNdDescriptor(BDesc, inputdataType, static_cast<int>(B_nDims), BDim, Stride);
  tecocustomSetTensorNdDescriptor(CDesc, inputdataType, static_cast<int>(C_nDims), CDim, Stride);
  tecocustomSetTensorNdDescriptor(DDesc, TECOCUSTOM_DATA_FLOAT, 1, DDim, Stride);
  tecocustomSetTensorNdDescriptor(zDesc, inputdataType, 3, zDim, Stride);
  tecocustomSetTensorNdDescriptor(deltaBiasDesc, TECOCUSTOM_DATA_FLOAT, 1, deltaBiasDim, Stride);
  tecocustomSetTensorNdDescriptor(xDesc, TECOCUSTOM_DATA_FLOAT, 5, xDim, Stride);
  tecocustomSetTensorNdDescriptor(outDesc, inputdataType, 3, outDim, Stride);

  tecocustomStatus_t status = tecocustomSelectiveScan(tecocustomHandle, 
    uDesc, sdaa_u_data, deltaDesc, sdaa_delta_data, ADesc, sdaa_A_data, BDesc, sdaa_B_data,
    CDesc, sdaa_C_data, DDesc, sdaa_D_data, deltaBiasDesc, sdaa_deltaBias_data, xDesc, sdaa_x_data, 
    outDesc, sdaa_out_data, delta_softplus, zDesc, sdaa_z_data);
  
  if (status != TECOCUSTOM_STATUS_SUCCESS) {
    TORCH_CHECK(false, "tecocustomSelectiveScan failed with status: ", status);
  }

//  out = out.permute({0, 2, 1}).contiguous();

  std::vector<at::Tensor> result = {out, x};
  if (has_z) { result.push_back(out_z); }
  return result;
}

std::vector<at::Tensor>
selective_scan_bwd(const at::Tensor &u, const at::Tensor &delta,
                  const at::Tensor &A, const at::Tensor &B, const at::Tensor &C,
                  const c10::optional<at::Tensor> &D_,
                  const c10::optional<at::Tensor> &z_,
                  const c10::optional<at::Tensor> &delta_bias_,
                  const at::Tensor &dout,
                  const c10::optional<at::Tensor> &x_,
                  const c10::optional<at::Tensor> &out_,
                  c10::optional<at::Tensor> &dz_,
                  bool delta_softplus,
                  bool recompute_out_z) {
    std::cout << "in kernel" << std::endl;
  
    auto input_type = u.scalar_type();
    auto weight_type = A.scalar_type();
    TORCH_CHECK(input_type == at::kFloat || input_type == at::kHalf);
    TORCH_CHECK(weight_type == input_type);

    const bool is_variable_B = B.dim() >= 3;
    const bool is_variable_C = C.dim() >= 3;
//    const bool is_complex = weight_type == at::ScalarType::ComplexFloat;

    TORCH_CHECK(delta.scalar_type() == input_type);
    TORCH_CHECK(B.scalar_type() == (!is_variable_B ? weight_type : input_type));
    TORCH_CHECK(C.scalar_type() == (!is_variable_C ? weight_type : input_type));
    TORCH_CHECK(dout.scalar_type() == input_type);
    TORCH_CHECK(u.is_privateuseone());
    TORCH_CHECK(delta.is_privateuseone());
    TORCH_CHECK(A.is_privateuseone());
    TORCH_CHECK(B.is_privateuseone());
    TORCH_CHECK(C.is_privateuseone());
    TORCH_CHECK(dout.is_privateuseone());
    TORCH_CHECK(u.stride(-1) == 1 || u.size(-1) == 1);
    TORCH_CHECK(delta.stride(-1) == 1 || delta.size(-1) == 1);
    TORCH_CHECK(dout.stride(-1) == 1 || dout.size(-1) == 1);

    const auto sizes = u.sizes();
    const int batch_size = sizes[0];
    const int dim = sizes[1];
    const int seqlen = sizes[2];
    const int dstate = A.size(1);
    const int n_groups = is_variable_B ? B.size(1) : 1;

    TORCH_CHECK(dstate <= 256, "selective_scan only supports state dimension <= 256");

    CHECK_SHAPE(u, batch_size, dim, seqlen);
    CHECK_SHAPE(delta, batch_size, dim, seqlen);
    CHECK_SHAPE(A, dim, dstate);
    if (!is_variable_B) {
        CHECK_SHAPE(B, dim, dstate);
    } else {
        CHECK_SHAPE(B, batch_size, n_groups, dstate, seqlen);
        TORCH_CHECK(B.stride(-1) == 1 || B.size(-1) == 1);
    }
    if (!is_variable_C) {
        CHECK_SHAPE(C, dim, dstate);
    } else {
        CHECK_SHAPE(C, batch_size, n_groups, dstate, seqlen);
        TORCH_CHECK(C.stride(-1) == 1 || C.size(-1) == 1);
    }
    CHECK_SHAPE(dout, batch_size, dim, seqlen);

    at::Tensor D;
    if (D_.has_value()) {
        D = D_.value();
        TORCH_CHECK(D.scalar_type() == at::kFloat);
        TORCH_CHECK(D.is_privateuseone());
        TORCH_CHECK(D.stride(-1) == 1 || D.size(-1) == 1);
        CHECK_SHAPE(D, dim);
    } else {
      D = at::zeros({dim}, u.options());
    }

    at::Tensor deltaBias;
    if (delta_bias_.has_value()) {
        deltaBias = delta_bias_.value();
        TORCH_CHECK(deltaBias.scalar_type() == at::kFloat);
        TORCH_CHECK(deltaBias.is_privateuseone());
        TORCH_CHECK(deltaBias.stride(-1) == 1 || deltaBias.size(-1) == 1);
        CHECK_SHAPE(deltaBias, dim);
    } else {
      deltaBias = at::zeros({dim}, u.options());
    }

    at::Tensor z, out, dz, out_z;
    const bool has_z = z_.has_value();
    if (has_z) {
        z = z_.value();
        TORCH_CHECK(z.scalar_type() == input_type);
        TORCH_CHECK(z.is_privateuseone());
        TORCH_CHECK(z.stride(-1) == 1 || z.size(-1) == 1);
        CHECK_SHAPE(z, batch_size, dim, seqlen);

        TORCH_CHECK(out_.has_value());
        out = out_.value();
        TORCH_CHECK(out.scalar_type() == input_type);
        TORCH_CHECK(out.is_privateuseone());
        TORCH_CHECK(out.stride(-1) == 1 || out.size(-1) == 1);
        CHECK_SHAPE(out, batch_size, dim, seqlen);

        if (dz_.has_value()) {
            dz = dz_.value();
            TORCH_CHECK(dz.scalar_type() == input_type);
            TORCH_CHECK(dz.is_privateuseone());
            TORCH_CHECK(dz.stride(-1) == 1 || dz.size(-1) == 1);
            CHECK_SHAPE(dz, batch_size, dim, seqlen);
        } else {
            dz = at::empty_like(z);
        }
//        if (recompute_out_z) {
        out_z = at::empty_like(out);  
//        }
    } else {
      z = at::zeros_like(u);
      out = at::zeros_like(z);
    }

    const int chunk_size = 512;
    const int n_chunks = (seqlen + chunk_size - 1) / chunk_size;

    TORCH_CHECK(x_.has_value());
    auto x = x_.value();
    TORCH_CHECK(x.scalar_type() == at::kFloat);
    TORCH_CHECK(x.is_privateuseone());
    TORCH_CHECK(x.is_contiguous());
    CHECK_SHAPE(x, 2, batch_size, n_chunks, dstate, dim); // 2, batch_size, n_chunks, dstate, dim 

    at::Tensor du = at::empty_like(u);
    at::Tensor ddelta = at::empty_like(delta);
    at::Tensor dA = at::zeros_like(A);
    at::Tensor dB = !is_variable_B ? at::zeros_like(B) : at::zeros_like(B, B.options().dtype(at::kFloat));
    at::Tensor dC = !is_variable_C ? at::zeros_like(C) : at::zeros_like(C, C.options().dtype(at::kFloat));
    at::Tensor dD = at::zeros_like(D);
    at::Tensor ddeltaBias = at::zeros_like(deltaBias);

    int uDim[3] = {batch_size, seqlen, dim}; 
    int deltaDim[3] = {batch_size, seqlen, dim};
    int ADim[2] = {dstate, dim}; 
    auto B_dims = B.sizes();
    int64_t B_nDims = B_dims.size();
    int BDim[TECOCUSTOM_DIM_MAX];
    for (int i = 0; i < B_nDims; ++i) {
      BDim[i] = static_cast<int>(B_dims[i]);
    }
    auto C_dims = C.sizes();
    int64_t C_nDims = C_dims.size();
    int CDim[TECOCUSTOM_DIM_MAX];
    for (int i = 0; i < C_nDims; ++i) {
      CDim[i] = static_cast<int>(C_dims[i]);
    } // in size
    int DDim[1] = {dim};
    int zDim[3] = {batch_size, seqlen, dim};
    int biasDim[1] = {dim};
    int xDim[5] = {2, batch_size, n_chunks, dstate, dim};
    int outDim[3] = {batch_size, seqlen, dim};

    int Stride[5] = {0};

    void* sdaa_u_data = u.data_ptr();
    void* sdaa_delta_data = delta.data_ptr();
    void* sdaa_A_data = A.data_ptr();
    void* sdaa_B_data = B.data_ptr();
    void* sdaa_C_data = C.data_ptr();
    void* sdaa_D_data = D.data_ptr();
    void* sdaa_z_data = z.data_ptr();
    void* sdaa_deltaBias_data = deltaBias.data_ptr();
    void* sdaa_x_data = x.data_ptr();
    void* sdaa_out_data = out.data_ptr();
    void* sdaa_dout_data = dout.data_ptr();

    void* sdaa_du_data = du.data_ptr();
    void* sdaa_ddelta_data = ddelta.data_ptr();
    void* sdaa_dA_data = dA.data_ptr();
    void* sdaa_dB_data = dB.data_ptr();
    void* sdaa_dC_data = dC.data_ptr();
    void* sdaa_dD_data = dD.data_ptr();
    void* sdaa_dz_data = dz.data_ptr();
    void* sdaa_ddeltaBias_data = ddeltaBias.data_ptr();
    void* sdaa_outZ_data = out_z.data_ptr();

    tecocustomHandle_t tecocustomHandle;
    tecocustomCreate(&tecocustomHandle);

    sdaaStream_t stream;
    sdaaStreamCreate(&stream);
    tecocustomSetStream(tecocustomHandle, stream);

    tecocustomDataType_t inputdataType = TECOCUSTOM_DATA_FLOAT;
    if (u.dtype() == at::kHalf) {
        inputdataType = TECOCUSTOM_DATA_HALF;
    }
    tecocustomDataType_t weightdataType = inputdataType;

    tecocustomTensorDescriptor_t uDesc, deltaDesc, ADesc, BDesc, CDesc, DDesc,
    deltaBiasDesc, zDesc, xDesc, outDesc, doutDesc, duDesc, ddeltaDesc, dADesc,
    dBDesc, dCDesc, dDDesc, ddeltaBiasDesc, dzDesc, outZDesc;

    tecocustomCreateTensorDescriptor(&uDesc);
    tecocustomCreateTensorDescriptor(&deltaDesc);
    tecocustomCreateTensorDescriptor(&ADesc);
    tecocustomCreateTensorDescriptor(&BDesc);
    tecocustomCreateTensorDescriptor(&CDesc);
    tecocustomCreateTensorDescriptor(&DDesc);
    tecocustomCreateTensorDescriptor(&zDesc);
    tecocustomCreateTensorDescriptor(&deltaBiasDesc);
    tecocustomCreateTensorDescriptor(&xDesc);
    tecocustomCreateTensorDescriptor(&outDesc);
    tecocustomCreateTensorDescriptor(&doutDesc);

    tecocustomCreateTensorDescriptor(&duDesc);
    tecocustomCreateTensorDescriptor(&ddeltaDesc);
    tecocustomCreateTensorDescriptor(&dADesc);
    tecocustomCreateTensorDescriptor(&dBDesc);
    tecocustomCreateTensorDescriptor(&dCDesc);
    tecocustomCreateTensorDescriptor(&dDDesc);
    tecocustomCreateTensorDescriptor(&dzDesc);
    tecocustomCreateTensorDescriptor(&ddeltaBiasDesc);
    tecocustomCreateTensorDescriptor(&outZDesc);

    tecocustomSetTensorNdDescriptor(uDesc, inputdataType, 3, uDim, Stride);
    tecocustomSetTensorNdDescriptor(deltaDesc, inputdataType, 3, deltaDim, Stride);
    tecocustomSetTensorNdDescriptor(ADesc, weightdataType, 2, ADim, Stride);
    tecocustomSetTensorNdDescriptor(BDesc, inputdataType, static_cast<int>(B_nDims), BDim, Stride);
    tecocustomSetTensorNdDescriptor(CDesc, inputdataType, static_cast<int>(C_nDims), CDim, Stride);
    tecocustomSetTensorNdDescriptor(DDesc, TECOCUSTOM_DATA_FLOAT, 1, DDim, Stride);
    tecocustomSetTensorNdDescriptor(zDesc, inputdataType, 3, zDim, Stride);
    tecocustomSetTensorNdDescriptor(deltaBiasDesc, TECOCUSTOM_DATA_FLOAT, 1, biasDim, Stride);
    tecocustomSetTensorNdDescriptor(xDesc, TECOCUSTOM_DATA_FLOAT, 5, xDim, Stride);
    tecocustomSetTensorNdDescriptor(outDesc, inputdataType, 3, outDim, Stride);
    tecocustomSetTensorNdDescriptor(doutDesc, inputdataType, 3, outDim, Stride);
    
    tecocustomSetTensorNdDescriptor(duDesc, inputdataType, 3, uDim, Stride);
    tecocustomSetTensorNdDescriptor(ddeltaDesc, inputdataType, 3, deltaDim, Stride);
    tecocustomSetTensorNdDescriptor(dADesc, weightdataType, 2, ADim, Stride);
    tecocustomSetTensorNdDescriptor(dBDesc, inputdataType, static_cast<int>(B_nDims), BDim, Stride);
    tecocustomSetTensorNdDescriptor(dCDesc, inputdataType, static_cast<int>(C_nDims), CDim, Stride);
    tecocustomSetTensorNdDescriptor(dDDesc, TECOCUSTOM_DATA_FLOAT, 1, DDim, Stride);
    tecocustomSetTensorNdDescriptor(dzDesc, inputdataType, 3,zDim, Stride);
    tecocustomSetTensorNdDescriptor(ddeltaBiasDesc, TECOCUSTOM_DATA_FLOAT, 1, biasDim, Stride);
    tecocustomSetTensorNdDescriptor(outZDesc, inputdataType, 3, outDim, Stride);

    c10::sdaa::SDAAGuard device_guard{u.device()};
    
    tecocustomSelectiveScanBackward(
      tecocustomHandle, uDesc, sdaa_u_data, deltaDesc, sdaa_delta_data, ADesc, sdaa_A_data, BDesc, sdaa_B_data,
      CDesc, sdaa_C_data, DDesc, sdaa_D_data, deltaBiasDesc, sdaa_deltaBias_data, zDesc, sdaa_z_data, outDesc, sdaa_out_data,
      doutDesc, sdaa_dout_data, xDesc, sdaa_x_data, duDesc, sdaa_du_data, ddeltaDesc, sdaa_ddelta_data, dADesc, sdaa_dA_data,
      dBDesc, sdaa_dB_data, dCDesc, sdaa_dC_data, dDDesc, sdaa_dD_data, ddeltaBiasDesc, sdaa_ddeltaBias_data, 
      dzDesc, sdaa_dz_data, outZDesc, sdaa_outZ_data, delta_softplus);

    std::vector<at::Tensor> result = {du, ddelta, dA, dB.to(B.dtype()), dC.to(C.dtype()), dD, ddeltaBias};
    if (has_z) { result.push_back(dz); }
    if (recompute_out_z) { result.push_back(out_z); }
    return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &selective_scan_fwd, "Selective scan forward");
    m.def("bwd", &selective_scan_bwd, "Selective scan backward");
}
