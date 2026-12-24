//! Raw C FFI bindings to `cuda/muse_kernels.cu`.

    use std::ffi::c_void;

    extern "C" {
        pub fn muse_cuda_init(device_id: i32) -> i32;
        pub fn muse_cuda_mem_info(free_bytes: *mut usize, total_bytes: *mut usize) -> i32;
        pub fn muse_cuda_malloc(bytes: usize) -> *mut c_void;
        pub fn muse_cuda_free(ptr: *mut c_void);
        pub fn muse_cuda_host_alloc(bytes: usize) -> *mut c_void;
        pub fn muse_cuda_host_free(ptr: *mut c_void);
        pub fn muse_cuda_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn muse_cuda_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn muse_cuda_h2d_async(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn muse_cuda_d2h_async(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn muse_cuda_d2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn muse_cuda_sync() -> i32;

        pub fn muse_cuda_graph_begin() -> i32;
        pub fn muse_cuda_graph_end() -> *mut c_void;
        pub fn muse_cuda_graph_launch(graph_exec: *mut c_void) -> i32;
        pub fn muse_cuda_graph_destroy(graph_exec: *mut c_void);

        pub fn muse_cuda_gemm(
            d_out: *mut f32,
            d_x: *const f32,
            d_w: *const c_void,
            w_dtype: u32,
            d_bias: *const f32,
            m: i32,
            n: i32,
            k: i32,
        ) -> i32;
        pub fn muse_cuda_gemv_q8_1(
            d_out: *mut f32,
            d_x_q8: *const c_void,
            d_w: *const c_void,
            w_dtype: u32,
            n: i32,
            k: i32,
        ) -> i32;
        pub fn muse_cuda_gemv_pair_q8_1(
            d_out0: *mut f32,
            d_out1: *mut f32,
            d_x_q8: *const c_void,
            d_w0: *const c_void,
            d_w1: *const c_void,
            w_dtype: u32,
            n0: i32,
            n1: i32,
            k: i32,
        ) -> i32;
        pub fn muse_cuda_gemv_qkvg_q8_1(
            d_q: *mut f32,
            d_k: *mut f32,
            d_v: *mut f32,
            d_g: *mut f32,
            d_x_q8: *const c_void,
            d_wq: *const c_void,
            d_wk: *const c_void,
            d_wv: *const c_void,
            d_wg: *const c_void,
            w_dtype: u32,
            n_q: i32,
            n_kv: i32,
            k: i32,
        ) -> i32;
        pub fn muse_cuda_quantize_q8_1(
            d_out_q8: *mut c_void,
            d_x: *const f32,
            m: i32,
            k: i32,
        ) -> i32;
        pub fn muse_cuda_gemm_q8_1(
            d_out: *mut f32,
            d_x_q8: *const c_void,
            d_w: *const c_void,
            w_dtype: u32,
            d_bias: *const f32,
            m: i32,
            n: i32,
            k: i32,
        ) -> i32;
        pub fn muse_cuda_rmsnorm(
            d_out: *mut f32,
            d_x: *const f32,
            d_w: *const f32,
            rows: i32,
            dim: i32,
            eps: f32,
            mode: i32,
            scale: f32,
        ) -> i32;
        pub fn muse_cuda_rmsnorm_q8_1(
            d_out_f32: *mut f32,
            d_out_q8: *mut c_void,
            d_x: *const f32,
            d_w: *const f32,
            dim: i32,
            eps: f32,
            mode: i32,
        ) -> i32;
        pub fn muse_cuda_rmsnorm_q8_1_rows(
            d_out_f32: *mut f32,
            d_out_q8: *mut c_void,
            d_x: *const f32,
            d_w: *const f32,
            rows: i32,
            dim: i32,
            eps: f32,
            mode: i32,
        ) -> i32;
        pub fn muse_cuda_argmax(
            d_out_ids: *mut u32,
            d_logits: *const f32,
            rows: i32,
            vocab: i32,
        ) -> i32;
        pub fn muse_cuda_rmsnorm_add(
            d_residual: *mut f32,
            d_x: *const f32,
            d_w: *const f32,
            rows: i32,
            dim: i32,
            eps: f32,
            mode: i32,
        ) -> i32;
        pub fn muse_cuda_rope(
            d_vec: *mut f32,
            seq_len: i32,
            num_heads: i32,
            head_dim: i32,
            start_pos: i32,
            theta: f32,
            interleaved: i32,
        ) -> i32;
        pub fn muse_cuda_qknorm_rope_kvstore_decode(
            d_q: *mut f32,
            d_k: *mut f32,
            d_v: *const f32,
            d_wq_norm: *const f32,
            d_wk_norm: *const f32,
            d_k_cache: *mut f32,
            d_v_cache: *mut f32,
            num_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            eps: f32,
            qk_scale: f32,
            d_pos: *const i32,
            theta: f32,
            interleaved: i32,
            capacity: i32,
            is_sliding: i32,
        ) -> i32;
        pub fn muse_cuda_kv_store(
            d_k_cache: *mut f32,
            d_v_cache: *mut f32,
            d_k: *const f32,
            d_v: *const f32,
            seq_len: i32,
            kv_dim: i32,
            start_pos: i32,
            capacity: i32,
            is_sliding: i32,
        ) -> i32;
        pub fn muse_cuda_gqa_causal(
            d_out: *mut f32,
            d_q: *const f32,
            d_k: *const f32,
            d_v: *const f32,
            d_k_cache: *const f32,
            d_v_cache: *const f32,
            seq_len: i32,
            num_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            start_pos: i32,
            capacity: i32,
            sliding_window: i32,
            is_sliding: i32,
            scale: f32,
        ) -> i32;
        pub fn muse_cuda_gqa_decode_dpos(
            d_out: *mut f32,
            d_q: *const f32,
            d_k_cache: *const f32,
            d_v_cache: *const f32,
            num_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            d_pos: *const i32,
            capacity: i32,
            sliding_window: i32,
            is_sliding: i32,
            scale: f32,
        ) -> i32;
        pub fn muse_cuda_swiglu(d_gate: *mut f32, d_up: *const f32, n: i32) -> i32;
        pub fn muse_cuda_swiglu_q8_1(
            d_out_f32: *mut f32,
            d_out_q8: *mut c_void,
            d_gate: *const f32,
            d_up: *const f32,
            n: i32,
        ) -> i32;
        pub fn muse_cuda_sigmoid_gate(d_out: *mut f32, d_gate: *const f32, n: i32) -> i32;
        pub fn muse_cuda_sigmoid_gate_q8_1(
            d_out_f32: *mut f32,
            d_out_q8: *mut c_void,
            d_in: *const f32,
            d_gate: *const f32,
            n: i32,
        ) -> i32;
        pub fn muse_cuda_logit_softcap(
            d_logits: *mut f32,
            n: i32,
            output_multiplier: f32,
            softcap: f32,
        ) -> i32;
        pub fn muse_cuda_vision_attention(
            d_out: *mut f32,
            d_q: *const f32,
            d_k: *const f32,
            d_v: *const f32,
            seg_start: i32,
            seg_len: i32,
            num_heads: i32,
            head_dim: i32,
            scale: f32,
        ) -> i32;
        pub fn muse_cuda_vec_add(d_dst: *mut f32, d_src: *const f32, n: i32) -> i32;
        pub fn muse_cuda_gqa_dflash(
            d_out: *mut f32,
            d_q: *const f32,
            d_k_blk: *const f32,
            d_v_blk: *const f32,
            d_k_cache: *const f32,
            d_v_cache: *const f32,
            block_size: i32,
            ctx_len: i32,
            anchor_pos: i32,
            num_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            capacity: i32,
            sliding_window: i32,
            is_sliding: i32,
            is_causal: i32,
            scale: f32,
        ) -> i32;
        pub fn muse_cuda_dflash_grouped_conv(
            d_out: *mut f32,
            d_x: *const f32,
            d_base_kernel: *const f32,
            d_delta: *const f32,
            block_size: i32,
            hidden_size: i32,
            group_size: i32,
            kernel_size: i32,
            base_per_channel: i32,
            delta_offset: i32,
            delta_stride: i32,
        ) -> i32;
    }
