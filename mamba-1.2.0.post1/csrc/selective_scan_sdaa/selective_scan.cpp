/******************************************************************************
 * Copyright (c) 2023, Tri Dao.
 * SDAA port for selective scan operator.
 ******************************************************************************/

 #include <ATen/ATen.h>
 #include <ATen/AccumulateType.h>
 #include <torch/library.h>
 #include <torch/extension.h>
 #include <torch_sdaa/sdaa_extension.h>
 #include <c10/sdaa/SDAAGuard.h>
 #include <tecocustom.h>
 
 #define CHECK_SHAPE(x, ...) \
     TORCH_CHECK(x.sizes() == at::IntArrayRef({__VA_ARGS__}), \
                 #x " must have shape (" #__VA_ARGS__ ")")
 
 // ============================================================================
 // Helper Functions
 // ============================================================================
 
 inline tecocustomDataType_t get_tecocustom_dtype(at::ScalarType dtype) {
     return (dtype == at::kHalf) ? TECOCUSTOM_DATA_HALF : TECOCUSTOM_DATA_FLOAT;
 }
 
 inline void set_tensor_desc(tecocustomTensorDescriptor_t& desc, 
                            tecocustomDataType_t dtype,
                            const std::vector<int>& dims) {
     int stride[TECOCUSTOM_DIM_MAX] = {0};
     tecocustomCreateTensorDescriptor(&desc);
     tecocustomSetTensorNdDescriptor(desc, dtype, dims.size(), dims.data(), stride);
 }
 
 // ============================================================================
 // Forward Pass
 // ============================================================================
 
 std::vector<at::Tensor>
 selective_scan_fwd(const at::Tensor &u, const at::Tensor &delta,
                    const at::Tensor &A, const at::Tensor &B, const at::Tensor &C,
                    const c10::optional<at::Tensor> &D_,
                    const c10::optional<at::Tensor> &z_,
                    const c10::optional<at::Tensor> &delta_bias_,
                    bool delta_softplus) {
     // Type checks
     auto input_type = u.scalar_type();
     auto weight_type = A.scalar_type();
     TORCH_CHECK(input_type == at::kFloat || input_type == at::kHalf);
     TORCH_CHECK(input_type == delta.scalar_type());
     TORCH_CHECK(weight_type == at::kFloat || weight_type == at::kHalf);
 
     const bool is_variable_B = B.dim() >= 3;
     const bool is_variable_C = C.dim() >= 3;
     const bool has_z = z_.has_value();
 
     TORCH_CHECK(B.scalar_type() == (!is_variable_B ? weight_type : input_type));
     TORCH_CHECK(C.scalar_type() == (!is_variable_C ? weight_type : input_type));
 
     // Device checks
     for (const auto& t : {u, delta, A, B, C}) {
         TORCH_CHECK(t.is_privateuseone());
     }
     TORCH_CHECK(u.stride(-1) == 1 || u.size(-1) == 1);
     TORCH_CHECK(delta.stride(-1) == 1 || delta.size(-1) == 1);
 
     // Get dimensions
     const auto sizes = u.sizes();
     const int batch_size = sizes[0], dim = sizes[1], seqlen = sizes[2];
     const int dstate = A.size(1);
     const int n_groups = is_variable_B ? B.size(1) : 1;
     const int chunk_size = 512;
     const int n_chunks = (seqlen + chunk_size - 1) / chunk_size;
 
     TORCH_CHECK(dstate <= 256, "selective_scan only supports state dimension <= 256");
 
     // Shape checks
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
 
     // Optional tensor checks
     if (D_.has_value()) {
         auto D = D_.value();
         TORCH_CHECK(D.scalar_type() == at::kFloat && D.is_privateuseone());
         TORCH_CHECK(D.stride(-1) == 1 || D.size(-1) == 1);
         CHECK_SHAPE(D, dim);
     }
     if (delta_bias_.has_value()) {
         auto delta_bias = delta_bias_.value();
         TORCH_CHECK(delta_bias.scalar_type() == at::kFloat && delta_bias.is_privateuseone());
         TORCH_CHECK(delta_bias.stride(-1) == 1 || delta_bias.size(-1) == 1);
         CHECK_SHAPE(delta_bias, dim);
     }
     if (has_z) {
         auto z = z_.value();
         TORCH_CHECK(z.scalar_type() == input_type && z.is_privateuseone());
         TORCH_CHECK(z.stride(-1) == 1 || z.size(-1) == 1);
         CHECK_SHAPE(z, batch_size, dim, seqlen);
     }
 
     // Data type setup
     auto inputdataType = get_tecocustom_dtype(input_type);
     auto weightdataType = get_tecocustom_dtype(weight_type);
     auto BdataType = !is_variable_B ? weightdataType : inputdataType;
     auto CdataType = BdataType;
 
     // Prepare tensors with layout transformation: [B D L] => [B L D]
     auto u_c = u.permute({0, 2, 1}).contiguous();
     auto delta_c = delta.permute({0, 2, 1}).contiguous();
     auto A_c = A.permute({1, 0}).contiguous();  // [D N] => [N D]
     auto B_c = is_variable_B ? B.contiguous() : B.permute({1, 0}).contiguous();
     auto C_c = is_variable_C ? C.contiguous() : C.permute({1, 0}).contiguous();
 
     // Allocate output tensors
     at::Tensor x = at::empty({2, batch_size, n_chunks, dstate, dim},
                              u.options().dtype(at::kFloat)).contiguous();
     at::Tensor out = at::empty_like(delta_c);
     at::Tensor z_c, out_z;
 
     if (has_z) {
         z_c = z_.value().permute({0, 2, 1}).contiguous();
         out_z = at::empty_like(out);
     }
 
     // Setup SDAA handle and stream
     tecocustomHandle_t handle;
     sdaaStream_t stream;
     tecocustomCreate(&handle);
     sdaaStreamCreate(&stream);
     tecocustomSetStream(handle, stream);
 
     // Create tensor descriptors
     int stride[TECOCUSTOM_DIM_MAX] = {0};
     tecocustomTensorDescriptor_t uDesc, deltaDesc, ADesc, BDesc, CDesc;
     tecocustomTensorDescriptor_t DDesc, deltaBiasDesc, xDesc, outDesc;
     tecocustomTensorDescriptor_t zDesc = nullptr, outzDesc = nullptr;
 
     tecocustomCreateTensorDescriptor(&uDesc);
     tecocustomCreateTensorDescriptor(&deltaDesc);
     tecocustomCreateTensorDescriptor(&ADesc);
     tecocustomCreateTensorDescriptor(&BDesc);
     tecocustomCreateTensorDescriptor(&CDesc);
     tecocustomCreateTensorDescriptor(&DDesc);
     tecocustomCreateTensorDescriptor(&deltaBiasDesc);
     tecocustomCreateTensorDescriptor(&xDesc);
     tecocustomCreateTensorDescriptor(&outDesc);
 
     // Set descriptor dimensions
     int uDim[3] = {batch_size, seqlen, dim};
     int ADim[2] = {dstate, dim};
     int xDim[5] = {2, batch_size, n_chunks, dstate, dim};
     int DDim[1] = {dim};
 
     tecocustomSetTensorNdDescriptor(uDesc, inputdataType, 3, uDim, stride);
     tecocustomSetTensorNdDescriptor(deltaDesc, inputdataType, 3, uDim, stride);
     tecocustomSetTensorNdDescriptor(ADesc, weightdataType, 2, ADim, stride);
     tecocustomSetTensorNdDescriptor(DDesc, TECOCUSTOM_DATA_FLOAT, 1, DDim, stride);
     tecocustomSetTensorNdDescriptor(deltaBiasDesc, TECOCUSTOM_DATA_FLOAT, 1, DDim, stride);
     tecocustomSetTensorNdDescriptor(xDesc, TECOCUSTOM_DATA_FLOAT, 5, xDim, stride);
     tecocustomSetTensorNdDescriptor(outDesc, inputdataType, 3, uDim, stride);
 
     // Set B/C descriptors based on variable flag
     auto set_BC_desc = [&](tecocustomTensorDescriptor_t& desc, const at::Tensor& t, 
                            tecocustomDataType_t dtype) {
         std::vector<int> dims(t.sizes().begin(), t.sizes().end());
         tecocustomSetTensorNdDescriptor(desc, dtype, dims.size(), dims.data(), stride);
     };
     set_BC_desc(BDesc, B_c, BdataType);
     set_BC_desc(CDesc, C_c, CdataType);
 
     // Setup z descriptors if present
     void* sdaa_z_data = nullptr;
     void* sdaa_outz_data = nullptr;
     if (has_z) {
         tecocustomCreateTensorDescriptor(&zDesc);
         tecocustomCreateTensorDescriptor(&outzDesc);
         tecocustomSetTensorNdDescriptor(zDesc, inputdataType, 3, uDim, stride);
         tecocustomSetTensorNdDescriptor(outzDesc, inputdataType, 3, uDim, stride);
         sdaa_z_data = z_c.data_ptr();
         sdaa_outz_data = out_z.data_ptr();
     }
 
     // Execute forward kernel
     tecocustomStatus_t status = tecocustomSelectiveScan(
         handle,
         uDesc, u_c.data_ptr(),
         deltaDesc, delta_c.data_ptr(),
         ADesc, A_c.data_ptr(),
         BDesc, B_c.data_ptr(),
         CDesc, C_c.data_ptr(),
         DDesc, D_.has_value() ? D_.value().data_ptr() : nullptr,
         deltaBiasDesc, delta_bias_.has_value() ? delta_bias_.value().data_ptr() : nullptr,
         xDesc, x.data_ptr(),
         outDesc, out.data_ptr(),
         delta_softplus,
         zDesc, sdaa_z_data,
         outzDesc, sdaa_outz_data);
 
     TORCH_CHECK(status == TECOCUSTOM_STATUS_SUCCESS,
                 "tecocustomSelectiveScan failed with status: ", status);
 
     // Transform output back: [B L D] => [B D L]
     out = out.permute({0, 2, 1}).contiguous();
     if (has_z) {
         out_z = out_z.permute({0, 2, 1}).contiguous();
         return {out, x, out_z};
     }
     return {out, x};
 }
 
 // ============================================================================
 // Backward Pass
 // ============================================================================
 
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
     // Type checks
     auto input_type = u.scalar_type();
     auto weight_type = A.scalar_type();
     TORCH_CHECK(input_type == at::kFloat || input_type == at::kHalf);
     TORCH_CHECK(weight_type == at::kFloat || input_type == at::kHalf);
 
     const bool is_variable_B = B.dim() >= 3;
     const bool is_variable_C = C.dim() >= 3;
     const bool has_z = z_.has_value();
 
     TORCH_CHECK(delta.scalar_type() == input_type);
     TORCH_CHECK(B.scalar_type() == (!is_variable_B ? weight_type : input_type));
     TORCH_CHECK(C.scalar_type() == (!is_variable_C ? weight_type : input_type));
     TORCH_CHECK(dout.scalar_type() == input_type);
 
     // Device checks
     for (const auto& t : {u, delta, A, B, C, dout}) {
         TORCH_CHECK(t.is_privateuseone());
     }
     TORCH_CHECK(u.stride(-1) == 1 || u.size(-1) == 1);
     TORCH_CHECK(delta.stride(-1) == 1 || delta.size(-1) == 1);
     TORCH_CHECK(dout.stride(-1) == 1 || dout.size(-1) == 1);
 
     // Get dimensions
     const auto sizes = u.sizes();
     const int batch_size = sizes[0], dim = sizes[1], seqlen = sizes[2];
     const int dstate = A.size(1);
     const int n_groups = is_variable_B ? B.size(1) : 1;
     const int chunk_size = 512;
     const int n_chunks = (seqlen + chunk_size - 1) / chunk_size;
 
     TORCH_CHECK(dstate <= 256, "selective_scan only supports state dimension <= 256");
 
     // Shape checks
     CHECK_SHAPE(u, batch_size, dim, seqlen);
     CHECK_SHAPE(delta, batch_size, dim, seqlen);
     CHECK_SHAPE(A, dim, dstate);
     CHECK_SHAPE(dout, batch_size, dim, seqlen);
 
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
 
     // Check x (required for backward)
     TORCH_CHECK(x_.has_value(), "x is required for backward pass");
     auto x = x_.value();
     TORCH_CHECK(x.scalar_type() == at::kFloat && x.is_privateuseone() && x.is_contiguous());
     CHECK_SHAPE(x, 2, batch_size, n_chunks, dstate, dim);
 
     // Data type setup
     auto inputdataType = get_tecocustom_dtype(input_type);
     auto weightdataType = get_tecocustom_dtype(weight_type);
     auto BdataType = !is_variable_B ? weightdataType : inputdataType;
     auto CdataType = BdataType;
 
     // Allocate gradient tensors
     at::Tensor du = at::empty_like(u);
     at::Tensor ddelta = at::empty_like(delta);
     at::Tensor dA = at::zeros_like(A);
     at::Tensor dB = !is_variable_B ? at::zeros_like(B) 
                                    : at::zeros_like(B, B.options().dtype(at::kFloat));
     at::Tensor dC = !is_variable_C ? at::zeros_like(C) 
                                    : at::zeros_like(C, C.options().dtype(at::kFloat));
     at::Tensor dD = at::empty({0}, u.options());
     at::Tensor ddeltaBias = at::empty({0}, u.options());
 
     // Setup descriptor pointers
     int stride[TECOCUSTOM_DIM_MAX] = {0};
     void* sdaa_D_data = nullptr;
     void* sdaa_deltaBias_data = nullptr;
     void* sdaa_dD_data = nullptr;
     void* sdaa_ddeltaBias_data = nullptr;
 
     tecocustomTensorDescriptor_t DDesc = nullptr;
     tecocustomTensorDescriptor_t deltaBiasDesc = nullptr;
     tecocustomTensorDescriptor_t dDDesc = nullptr;
     tecocustomTensorDescriptor_t ddeltaBiasDesc = nullptr;
 
     int DDim[1] = {dim};
 
     // Handle optional D
     if (D_.has_value()) {
         auto D = D_.value();
         TORCH_CHECK(D.scalar_type() == at::kFloat && D.is_privateuseone());
         TORCH_CHECK(D.stride(-1) == 1 || D.size(-1) == 1);
         CHECK_SHAPE(D, dim);
 
         sdaa_D_data = D.data_ptr();
         tecocustomCreateTensorDescriptor(&DDesc);
         tecocustomSetTensorNdDescriptor(DDesc, TECOCUSTOM_DATA_FLOAT, 1, DDim, stride);
 
         dD = at::zeros_like(D);
         sdaa_dD_data = dD.data_ptr();
         tecocustomCreateTensorDescriptor(&dDDesc);
         tecocustomSetTensorNdDescriptor(dDDesc, TECOCUSTOM_DATA_FLOAT, 1, DDim, stride);
     }
 
     // Handle optional delta_bias
     if (delta_bias_.has_value()) {
         auto deltaBias = delta_bias_.value();
         TORCH_CHECK(deltaBias.scalar_type() == at::kFloat && deltaBias.is_privateuseone());
         TORCH_CHECK(deltaBias.stride(-1) == 1 || deltaBias.size(-1) == 1);
         CHECK_SHAPE(deltaBias, dim);
 
         sdaa_deltaBias_data = deltaBias.data_ptr();
         tecocustomCreateTensorDescriptor(&deltaBiasDesc);
         tecocustomSetTensorNdDescriptor(deltaBiasDesc, TECOCUSTOM_DATA_FLOAT, 1, DDim, stride);
 
         ddeltaBias = at::zeros_like(deltaBias);
         sdaa_ddeltaBias_data = ddeltaBias.data_ptr();
         tecocustomCreateTensorDescriptor(&ddeltaBiasDesc);
         tecocustomSetTensorNdDescriptor(ddeltaBiasDesc, TECOCUSTOM_DATA_FLOAT, 1, DDim, stride);
     }
 
     // Handle optional z
     at::Tensor z, dz, out, out_z;
     void* sdaa_z_data = nullptr;
     void* sdaa_dz_data = nullptr;
     void* sdaa_out_data = nullptr;
     void* sdaa_outZ_data = nullptr;
 
     tecocustomTensorDescriptor_t zDesc = nullptr;
     tecocustomTensorDescriptor_t dzDesc = nullptr;
     tecocustomTensorDescriptor_t outZDesc = nullptr;
 
     int zDim[3] = {batch_size, dim, seqlen};
     int outDim[3] = {batch_size, dim, seqlen};
 
     tecocustomTensorDescriptor_t outDesc;
     tecocustomCreateTensorDescriptor(&outDesc);
     tecocustomSetTensorNdDescriptor(outDesc, inputdataType, 3, outDim, stride);
 
     if (has_z) {
         z = z_.value();
         TORCH_CHECK(z.scalar_type() == input_type && z.is_privateuseone());
         TORCH_CHECK(z.stride(-1) == 1 || z.size(-1) == 1);
         CHECK_SHAPE(z, batch_size, dim, seqlen);
 
         TORCH_CHECK(out_.has_value());
         out = out_.value();
         TORCH_CHECK(out.scalar_type() == input_type && out.is_privateuseone());
         TORCH_CHECK(out.stride(-1) == 1 || out.size(-1) == 1);
         CHECK_SHAPE(out, batch_size, dim, seqlen);
 
         sdaa_z_data = z.data_ptr();
         sdaa_out_data = out.data_ptr();
 
         tecocustomCreateTensorDescriptor(&zDesc);
         tecocustomSetTensorNdDescriptor(zDesc, inputdataType, 3, zDim, stride);
 
         // Setup dz
         dz = dz_.has_value() ? dz_.value() : at::empty_like(z).contiguous();
         if (dz_.has_value()) {
             TORCH_CHECK(dz.scalar_type() == input_type && dz.is_privateuseone());
             TORCH_CHECK(dz.stride(-1) == 1 || dz.size(-1) == 1);
             CHECK_SHAPE(dz, batch_size, dim, seqlen);
         }
         sdaa_dz_data = dz.data_ptr();
         tecocustomCreateTensorDescriptor(&dzDesc);
         tecocustomSetTensorNdDescriptor(dzDesc, inputdataType, 3, zDim, stride);
 
         // Setup out_z for recompute
         if (recompute_out_z) {
             out_z = at::empty_like(out).contiguous();
             sdaa_outZ_data = out_z.data_ptr();
             tecocustomCreateTensorDescriptor(&outZDesc);
             tecocustomSetTensorNdDescriptor(outZDesc, inputdataType, 3, outDim, stride);
         }
     }
 
     // Setup SDAA handle and stream
     tecocustomHandle_t handle;
     sdaaStream_t stream;
     tecocustomCreate(&handle);
     sdaaStreamCreate(&stream);
     tecocustomSetStream(handle, stream);
 
     // Create tensor descriptors
     tecocustomTensorDescriptor_t uDesc, deltaDesc, ADesc, BDesc, CDesc, xDesc, doutDesc;
     tecocustomTensorDescriptor_t duDesc, ddeltaDesc, dADesc, dBDesc, dCDesc;
 
     tecocustomCreateTensorDescriptor(&uDesc);
     tecocustomCreateTensorDescriptor(&deltaDesc);
     tecocustomCreateTensorDescriptor(&ADesc);
     tecocustomCreateTensorDescriptor(&BDesc);
     tecocustomCreateTensorDescriptor(&CDesc);
     tecocustomCreateTensorDescriptor(&xDesc);
     tecocustomCreateTensorDescriptor(&doutDesc);
     tecocustomCreateTensorDescriptor(&duDesc);
     tecocustomCreateTensorDescriptor(&ddeltaDesc);
     tecocustomCreateTensorDescriptor(&dADesc);
     tecocustomCreateTensorDescriptor(&dBDesc);
     tecocustomCreateTensorDescriptor(&dCDesc);
 
     // Set descriptor dimensions
     int uDim[3] = {batch_size, dim, seqlen};
     int ADim[2] = {dim, dstate};
     int xDim[5] = {2, batch_size, n_chunks, dstate, dim};
 
     tecocustomSetTensorNdDescriptor(uDesc, inputdataType, 3, uDim, stride);
     tecocustomSetTensorNdDescriptor(deltaDesc, inputdataType, 3, uDim, stride);
     tecocustomSetTensorNdDescriptor(ADesc, weightdataType, 2, ADim, stride);
     tecocustomSetTensorNdDescriptor(xDesc, TECOCUSTOM_DATA_FLOAT, 5, xDim, stride);
     tecocustomSetTensorNdDescriptor(doutDesc, inputdataType, 3, outDim, stride);
     tecocustomSetTensorNdDescriptor(duDesc, inputdataType, 3, uDim, stride);
     tecocustomSetTensorNdDescriptor(ddeltaDesc, inputdataType, 3, uDim, stride);
     tecocustomSetTensorNdDescriptor(dADesc, weightdataType, 2, ADim, stride);
 
     // Set B/C descriptors
     auto set_tensor_desc_from_tensor = [&](tecocustomTensorDescriptor_t& desc, 
                                            const at::Tensor& t, 
                                            tecocustomDataType_t dtype) {
         std::vector<int> dims(t.sizes().begin(), t.sizes().end());
         tecocustomSetTensorNdDescriptor(desc, dtype, dims.size(), dims.data(), stride);
     };
     set_tensor_desc_from_tensor(BDesc, B, BdataType);
     set_tensor_desc_from_tensor(CDesc, C, CdataType);
     set_tensor_desc_from_tensor(dBDesc, B, inputdataType);
     set_tensor_desc_from_tensor(dCDesc, C, inputdataType);
 
     // Execute backward kernel
     c10::sdaa::SDAAGuard device_guard{u.device()};
 
     auto status = tecocustomSelectiveScanBackward(
         handle,
         uDesc, u.data_ptr(),
         deltaDesc, delta.data_ptr(),
         ADesc, A.data_ptr(),
         BDesc, B.data_ptr(),
         CDesc, C.data_ptr(),
         DDesc, sdaa_D_data,
         deltaBiasDesc, sdaa_deltaBias_data,
         zDesc, sdaa_z_data,
         outDesc, sdaa_out_data,
         doutDesc, dout.data_ptr(),
         xDesc, x.data_ptr(),
         duDesc, du.data_ptr(),
         ddeltaDesc, ddelta.data_ptr(),
         dADesc, dA.data_ptr(),
         dBDesc, dB.data_ptr(),
         dCDesc, dC.data_ptr(),
         dDDesc, sdaa_dD_data,
         ddeltaBiasDesc, sdaa_ddeltaBias_data,
         dzDesc, sdaa_dz_data,
         outZDesc, sdaa_outZ_data,
         delta_softplus);
 
     TORCH_CHECK(status == TECOCUSTOM_STATUS_SUCCESS,
                 "tecocustomSelectiveScanBackward failed with status: ", status);
 
     // Build result
     std::vector<at::Tensor> result = {
         du, ddelta, dA, dB.to(B.dtype()), dC.to(C.dtype()), dD, ddeltaBias
     };
     if (has_z) {
         result.push_back(dz);
     }
     if (recompute_out_z && has_z) {
         result.push_back(out_z);
     }
     return result;
 }
 
 // ============================================================================
 // Module Registration
 // ============================================================================
 
 PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
     m.def("fwd", &selective_scan_fwd, "Selective scan forward");
     m.def("bwd", &selective_scan_bwd, "Selective scan backward");
 }