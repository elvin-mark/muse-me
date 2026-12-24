//! Muse-Glimmer ViT-G/14 perception encoder, adapter, projection, and RGB image/video preprocessing.

use crate::model::config::{MuseGlimmerConfig, VisionConfig, VisionLayerType};
use crate::core::error::{Error, Result};
use crate::kernels::{scalar, Backend};
use crate::formats::safetensors::SafetensorsStore;
use crate::core::tensor::{DType, TensorView};

struct VisionLayerBiasNorms {
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    bp: Option<Vec<f32>>,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    bf1: Option<Vec<f32>>,
    bf2: Option<Vec<f32>>,
}

/// Loaded Muse-Glimmer vision encoder state (pre-materialized 1D norms/biases + pos table).
pub struct VisionEncoder {
    pos_table: Vec<f32>,
    pos_side: usize,
    /// Pre-merged 2D F32 patch embedding bytes `[v_hidden, patch_dim]` when loaded from
    /// 4D/split temporal GGUF tensors (`v.patch_embd.weight` + `v.patch_embd.weight.1`).
    merged_patch_embd: Option<(Vec<u8>, [usize; 2])>,
    ln_pre_w: Vec<f32>,
    ln_pre_b: Vec<f32>,
    ln_post_w: Vec<f32>,
    ln_post_b: Vec<f32>,
    layers: Vec<VisionLayerBiasNorms>,
}

impl VisionEncoder {
    /// Load 1D vision norms, biases, and positional embedding table from `store`.
    pub fn load(vcfg: &VisionConfig, store: &SafetensorsStore) -> Result<Self> {
        let pos_tensor = get_vision_tensor(store, "patch_embedder.position_embedding_table.weight")?;
        let pos_rows = pos_tensor.shape[0];
        let pos_side = if pos_rows == vcfg.pos_emb_height * vcfg.pos_emb_width {
            vcfg.pos_emb_height
        } else {
            let side = (pos_rows as f64).sqrt().round() as usize;
            if side * side == pos_rows {
                side
            } else {
                vcfg.pos_emb_height
            }
        };
        let pos_table = pos_tensor.to_f32_vec();

        // Handle 4D/split temporal patch embeddings (e.g. llama.cpp mmproj `v.patch_embd.weight`
        // + `v.patch_embd.weight.1` with shape `[v_hidden, 3, ps, ps]`).
        let w_pe0 = get_vision_tensor(store, "patch_embedder.patch_embedding.weight")?;
        let w_pe1 = try_vision_tensor(store, "patch_embedder.patch_embedding.weight.1");
        let merged_patch_embd = if w_pe0.shape.len() > 2 || w_pe1.is_some() {
            let v_hidden = w_pe0.shape[0];
            let frame_dim: usize = w_pe0.shape[1..].iter().product();
            let f0 = w_pe0.to_f32_vec();
            let (patch_dim, merged_f32) = if let Some(t1) = w_pe1 {
                let f1 = t1.to_f32_vec();
                let frame_dim1: usize = t1.shape[1..].iter().product();
                if t1.shape[0] != v_hidden || frame_dim1 != frame_dim {
                    return Err(Error::Model(format!(
                        "mismatched split patch_embd shapes: {:?} vs {:?}",
                        w_pe0.shape, t1.shape
                    )));
                }
                let pdim = frame_dim * 2;
                let mut out = Vec::with_capacity(v_hidden * pdim);
                for o in 0..v_hidden {
                    out.extend_from_slice(&f0[o * frame_dim..(o + 1) * frame_dim]);
                    out.extend_from_slice(&f1[o * frame_dim..(o + 1) * frame_dim]);
                }
                (pdim, out)
            } else {
                (frame_dim, f0)
            };
            let mut bytes = Vec::with_capacity(merged_f32.len() * 4);
            for v in merged_f32 {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Some((bytes, [v_hidden, patch_dim]))
        } else {
            None
        };

        let ln_pre_w = get_vision_tensor(store, "ln_pre.weight")?.to_f32_vec();
        let ln_pre_b = get_vision_tensor(store, "ln_pre.bias")?.to_f32_vec();
        let ln_post_w = get_vision_tensor(store, "ln_post.weight")?.to_f32_vec();
        let ln_post_b = get_vision_tensor(store, "ln_post.bias")?.to_f32_vec();

        let mut layers = Vec::with_capacity(vcfg.num_hidden_layers);
        for l in 0..vcfg.num_hidden_layers {
            layers.push(VisionLayerBiasNorms {
                norm1_w: get_vision_tensor(store, &format!("layers.{l}.norm1.weight"))?
                    .to_f32_vec(),
                norm1_b: get_vision_tensor(store, &format!("layers.{l}.norm1.bias"))?.to_f32_vec(),
                bq: try_vision_tensor(store, &format!("layers.{l}.attn.q_proj.bias"))
                    .map(|t| t.to_f32_vec()),
                bk: try_vision_tensor(store, &format!("layers.{l}.attn.k_proj.bias"))
                    .map(|t| t.to_f32_vec()),
                bv: try_vision_tensor(store, &format!("layers.{l}.attn.v_proj.bias"))
                    .map(|t| t.to_f32_vec()),
                bp: try_vision_tensor(store, &format!("layers.{l}.attn.proj.bias"))
                    .map(|t| t.to_f32_vec()),
                norm2_w: get_vision_tensor(store, &format!("layers.{l}.norm2.weight"))?
                    .to_f32_vec(),
                norm2_b: get_vision_tensor(store, &format!("layers.{l}.norm2.bias"))?.to_f32_vec(),
                bf1: try_vision_tensor(store, &format!("layers.{l}.mlp.fc1.bias"))
                    .map(|t| t.to_f32_vec()),
                bf2: try_vision_tensor(store, &format!("layers.{l}.mlp.fc2.bias"))
                    .map(|t| t.to_f32_vec()),
            });
        }

        Ok(Self {
            pos_table,
            pos_side,
            merged_patch_embd,
            ln_pre_w,
            ln_pre_b,
            ln_post_w,
            ln_post_b,
            layers,
        })
    }

    /// Encode pre-patchified vision/video inputs through:
    /// `vision_tower -> pixel_shuffle -> vision_adapter -> vision_projection -> perception_emb_norm`.
    ///
    /// Returns `(embeddings [num_merged * text_hidden], num_merged)`.
    pub fn encode_patches(
        &self,
        cfg: &MuseGlimmerConfig,
        store: &SafetensorsStore,
        backend: &Backend,
        pixel_values: &[f32],
        grid_thw: &[[usize; 3]],
    ) -> Result<(Vec<f32>, usize)> {
        let vcfg = cfg
            .vision
            .as_ref()
            .ok_or_else(|| Error::Model("model has no vision_config".into()))?;
        if grid_thw.is_empty() {
            return Err(Error::Model("empty grid_thw".into()));
        }

        let w_pe = if let Some((ref bytes, ref shape)) = self.merged_patch_embd {
            TensorView {
                data: bytes.as_slice(),
                dtype: DType::F32,
                shape: shape.as_slice(),
            }
        } else {
            get_vision_tensor(store, "patch_embedder.patch_embedding.weight")?
        };
        let v_hidden = w_pe.shape[0];
        let patch_dim = w_pe.shape[1];
        let merge_size = vcfg.merge_size;
        let v_num_heads = vcfg.num_attention_heads;
        let v_head_dim = v_hidden / v_num_heads;
        let pos_side = self.pos_side;

        let mut total_patches = 0usize;
        let mut total_frames = 0usize;
        for &[gt, gh, gw] in grid_thw {
            if gt == 0 || gh == 0 || gw == 0 || gh % merge_size != 0 || gw % merge_size != 0 {
                return Err(Error::Model(format!(
                    "invalid grid_thw [{gt}, {gh}, {gw}] for merge_size={merge_size}"
                )));
            }
            total_patches += gt * gh * gw;
            total_frames += gt;
        }
        if pixel_values.len() != total_patches * patch_dim {
            return Err(Error::Model(format!(
                "pixel_values len {} != total_patches({total_patches}) * patch_dim({patch_dim})",
                pixel_values.len()
            )));
        }

        let num_merged = total_patches / (merge_size * merge_size);

        // Build cu_seqlens (per frame) and window_index / cu_window_seqlens
        let mut cu_seqlens = Vec::with_capacity(total_frames + 1);
        cu_seqlens.push(0usize);
        let mut window_index = Vec::with_capacity(total_patches);
        let mut cu_window_seqlens = vec![0usize];
        let mut pos_r = vec![0usize; total_patches];
        let mut pos_c = vec![0usize; total_patches];

        let vit_window = pos_side;
        let mut patch_offset = 0usize;
        for &[gt, gh, gw] in grid_thw {
            for t in 0..gt {
                cu_seqlens.push(cu_seqlens.last().copied().unwrap() + gh * gw);
                for r in 0..gh {
                    for c in 0..gw {
                        let idx = patch_offset + (t * gh + r) * gw + c;
                        pos_r[idx] = r;
                        pos_c[idx] = c;
                    }
                }
            }

            let num_wh = gh.div_ceil(vit_window);
            let num_ww = gw.div_ceil(vit_window);
            for t in 0..gt {
                for wh in 0..num_wh {
                    for ww in 0..num_ww {
                        let mut seg_cnt = 0usize;
                        for ih in 0..vit_window {
                            let r = wh * vit_window + ih;
                            if r >= gh {
                                continue;
                            }
                            for iw in 0..vit_window {
                                let c = ww * vit_window + iw;
                                if c >= gw {
                                    continue;
                                }
                                window_index.push(patch_offset + (t * gh + r) * gw + c);
                                seg_cnt += 1;
                            }
                        }
                        if seg_cnt > 0 {
                            cu_window_seqlens
                                .push(cu_window_seqlens.last().copied().unwrap() + seg_cnt);
                        }
                    }
                }
            }
            patch_offset += gt * gh * gw;
        }

        // 1. Patch embedding linear projection (no bias)
        let mut hidden = vec![0.0f32; total_patches * v_hidden];
        backend.gemm(
            &mut hidden,
            pixel_values,
            &w_pe,
            None,
            total_patches,
            v_hidden,
            patch_dim,
        )?;

        // 2. Bilinear position embedding interpolation (align_corners=False, padding="zeros")
        patch_offset = 0;
        for &[gt, gh, gw] in grid_thw {
            for t in 0..gt {
                for r in 0..gh {
                    let src_h = (r as f64 + 0.5) * (pos_side as f64) / (gh as f64) - 0.5;
                    let fh = src_h.floor() as isize;
                    let mut ht = [fh, fh + 1];
                    let mut hw = [
                        (1.0 - (src_h - fh as f64).abs()).max(0.0),
                        (1.0 - (src_h - (fh + 1) as f64).abs()).max(0.0),
                    ];
                    for a in 0..2 {
                        if ht[a] < 0 || ht[a] >= pos_side as isize {
                            hw[a] = 0.0;
                            ht[a] = ht[a].clamp(0, pos_side as isize - 1);
                        }
                    }
                    for c in 0..gw {
                        let src_w = (c as f64 + 0.5) * (pos_side as f64) / (gw as f64) - 0.5;
                        let fw = src_w.floor() as isize;
                        let mut wt = [fw, fw + 1];
                        let mut ww = [
                            (1.0 - (src_w - fw as f64).abs()).max(0.0),
                            (1.0 - (src_w - (fw + 1) as f64).abs()).max(0.0),
                        ];
                        for b in 0..2 {
                            if wt[b] < 0 || wt[b] >= pos_side as isize {
                                ww[b] = 0.0;
                                wt[b] = wt[b].clamp(0, pos_side as isize - 1);
                            }
                        }
                        let pidx = patch_offset + (t * gh + r) * gw + c;
                        let hrow = &mut hidden[pidx * v_hidden..(pidx + 1) * v_hidden];
                        for a in 0..2 {
                            for b in 0..2 {
                                let w = (hw[a] * ww[b]) as f32;
                                if w == 0.0 {
                                    continue;
                                }
                                let p_idx = ht[a] as usize * pos_side + wt[b] as usize;
                                let prow =
                                    &self.pos_table[p_idx * v_hidden..(p_idx + 1) * v_hidden];
                                for d in 0..v_hidden {
                                    hrow[d] += w * prow[d];
                                }
                            }
                        }
                    }
                }
            }
            patch_offset += gt * gh * gw;
        }

        // 3. ln_pre
        let mut hidden_win = vec![0.0f32; total_patches * v_hidden];
        scalar::layernorm(
            &mut hidden_win,
            &hidden,
            &self.ln_pre_w,
            &self.ln_pre_b,
            total_patches,
            v_hidden,
            vcfg.layer_norm_eps,
        );
        hidden.copy_from_slice(&hidden_win);

        // 4. Reorder hidden states by window_index
        for (i, &orig) in window_index.iter().enumerate() {
            hidden_win[i * v_hidden..(i + 1) * v_hidden]
                .copy_from_slice(&hidden[orig * v_hidden..(orig + 1) * v_hidden]);
        }

        // 5. 2D Axial Vision RoPE: (w + 1, h + 1)
        let spatial_dim = v_head_dim / 2;
        let quarter = spatial_dim / 2;
        let mut cos_buf = vec![0.0f32; total_patches * v_head_dim];
        let mut sin_buf = vec![0.0f32; total_patches * v_head_dim];
        for (i, &orig) in window_index.iter().enumerate() {
            let p0 = (pos_c[orig] + 1) as f64;
            let p1 = (pos_r[orig] + 1) as f64;
            let crow = &mut cos_buf[i * v_head_dim..(i + 1) * v_head_dim];
            let srow = &mut sin_buf[i * v_head_dim..(i + 1) * v_head_dim];
            for j in 0..quarter {
                let inv_freq =
                    1.0 / (vcfg.rope_theta as f64).powf((2 * j) as f64 / spatial_dim as f64);
                let a0 = p0 * inv_freq;
                let a1 = p1 * inv_freq;
                let (s0, c0) = (a0.sin() as f32, a0.cos() as f32);
                let (s1, c1) = (a1.sin() as f32, a1.cos() as f32);
                crow[j] = c0;
                crow[quarter + j] = c1;
                crow[2 * quarter + j] = c0;
                crow[3 * quarter + j] = c1;
                srow[j] = s0;
                srow[quarter + j] = s1;
                srow[2 * quarter + j] = s0;
                srow[3 * quarter + j] = s1;
            }
        }

        // Scratch buffers for vision layers
        let v_inter = vcfg.intermediate_size;
        let mut norm_buf = vec![0.0f32; total_patches * v_hidden];
        let mut q_buf = vec![0.0f32; total_patches * v_hidden];
        let mut k_buf = vec![0.0f32; total_patches * v_hidden];
        let mut v_buf = vec![0.0f32; total_patches * v_hidden];
        let mut attn_buf = vec![0.0f32; total_patches * v_hidden];
        let mut mlp_buf = vec![0.0f32; total_patches * v_inter];
        let v_attn_scale = 1.0f32 / (v_head_dim as f32).sqrt();

        // 6. Vision encoder layers
        for l in 0..vcfg.num_hidden_layers {
            let lmeta = &self.layers[l];
            let is_full = vcfg.layer_types[l] == VisionLayerType::FullAttention;

            scalar::layernorm(
                &mut norm_buf,
                &hidden_win,
                &lmeta.norm1_w,
                &lmeta.norm1_b,
                total_patches,
                v_hidden,
                vcfg.layer_norm_eps,
            );

            let wq = get_vision_tensor(store, &format!("layers.{l}.attn.q_proj.weight"))?;
            let wk = get_vision_tensor(store, &format!("layers.{l}.attn.k_proj.weight"))?;
            let wv = get_vision_tensor(store, &format!("layers.{l}.attn.v_proj.weight"))?;
            let wp = get_vision_tensor(store, &format!("layers.{l}.attn.proj.weight"))?;

            backend.gemm(
                &mut q_buf,
                &norm_buf,
                &wq,
                lmeta.bq.as_deref(),
                total_patches,
                v_hidden,
                v_hidden,
            )?;
            backend.gemm(
                &mut k_buf,
                &norm_buf,
                &wk,
                lmeta.bk.as_deref(),
                total_patches,
                v_hidden,
                v_hidden,
            )?;
            backend.gemm(
                &mut v_buf,
                &norm_buf,
                &wv,
                lmeta.bv.as_deref(),
                total_patches,
                v_hidden,
                v_hidden,
            )?;

            for i in 0..total_patches {
                let crow = &cos_buf[i * v_head_dim..(i + 1) * v_head_dim];
                let srow = &sin_buf[i * v_head_dim..(i + 1) * v_head_dim];
                vision_apply_rope(
                    &mut q_buf[i * v_hidden..(i + 1) * v_hidden],
                    crow,
                    srow,
                    v_num_heads,
                    v_head_dim,
                    vcfg.rope_interleaved,
                );
                vision_apply_rope(
                    &mut k_buf[i * v_hidden..(i + 1) * v_hidden],
                    crow,
                    srow,
                    v_num_heads,
                    v_head_dim,
                    vcfg.rope_interleaved,
                );
            }

            let cu = if is_full {
                &cu_seqlens
            } else {
                &cu_window_seqlens
            };
            let ran_on_cuda = if let Some(ref cuda) = backend.cuda {
                cuda.vision_attention(
                    &mut attn_buf,
                    &q_buf,
                    &k_buf,
                    &v_buf,
                    cu,
                    v_num_heads,
                    v_head_dim,
                    v_attn_scale,
                )
                .is_ok()
            } else {
                false
            };
            if !ran_on_cuda {
                for seg in cu.windows(2) {
                    let seg_start = seg[0];
                    let seg_len = seg[1] - seg_start;
                    if seg_len == 0 {
                        continue;
                    }
                    vision_segment_attention(
                        backend,
                        &mut attn_buf,
                        &q_buf,
                        &k_buf,
                        &v_buf,
                        seg_start,
                        seg_len,
                        v_num_heads,
                        v_head_dim,
                        v_attn_scale,
                    );
                }
            }

            backend.gemm(
                &mut norm_buf,
                &attn_buf,
                &wp,
                lmeta.bp.as_deref(),
                total_patches,
                v_hidden,
                v_hidden,
            )?;
            scalar::vec_add_inplace(&mut hidden_win, &norm_buf);

            scalar::layernorm(
                &mut norm_buf,
                &hidden_win,
                &lmeta.norm2_w,
                &lmeta.norm2_b,
                total_patches,
                v_hidden,
                vcfg.layer_norm_eps,
            );

            let wf1 = get_vision_tensor(store, &format!("layers.{l}.mlp.fc1.weight"))?;
            let wf2 = get_vision_tensor(store, &format!("layers.{l}.mlp.fc2.weight"))?;
            backend.gemm(
                &mut mlp_buf,
                &norm_buf,
                &wf1,
                lmeta.bf1.as_deref(),
                total_patches,
                v_inter,
                v_hidden,
            )?;
            scalar::exact_gelu_inplace(&mut mlp_buf);
            backend.gemm(
                &mut norm_buf,
                &mlp_buf,
                &wf2,
                lmeta.bf2.as_deref(),
                total_patches,
                v_hidden,
                v_inter,
            )?;
            scalar::vec_add_inplace(&mut hidden_win, &norm_buf);
        }

        // 7. Reverse window reordering
        for (i, &orig) in window_index.iter().enumerate() {
            hidden[orig * v_hidden..(orig + 1) * v_hidden]
                .copy_from_slice(&hidden_win[i * v_hidden..(i + 1) * v_hidden]);
        }

        // 8. ln_post
        scalar::layernorm(
            &mut hidden_win,
            &hidden,
            &self.ln_post_w,
            &self.ln_post_b,
            total_patches,
            v_hidden,
            vcfg.layer_norm_eps,
        );

        // 9. Pixel shuffle: group (merge_size x merge_size), permute (0, 2, 1) -> [num_merged, v_hidden * m^2]
        let m2 = merge_size * merge_size;
        let out_hidden = v_hidden * m2;
        let mut merged_buf = vec![0.0f32; num_merged * out_hidden];
        let mut in_off = 0usize;
        let mut out_off = 0usize;
        for &[gt, gh, gw] in grid_thw {
            let mh = gh / merge_size;
            let mw = gw / merge_size;
            for t in 0..gt {
                for br in 0..mh {
                    for bc in 0..mw {
                        let m_idx = out_off + (t * mh + br) * mw + bc;
                        let dst = &mut merged_buf[m_idx * out_hidden..(m_idx + 1) * out_hidden];
                        for ir in 0..merge_size {
                            for ic in 0..merge_size {
                                let sub = ir * merge_size + ic;
                                let r = br * merge_size + ir;
                                let c = bc * merge_size + ic;
                                let pidx = in_off + (t * gh + r) * gw + c;
                                let src = &hidden_win[pidx * v_hidden..(pidx + 1) * v_hidden];
                                for d in 0..v_hidden {
                                    dst[d * m2 + sub] = src[d];
                                }
                            }
                        }
                    }
                }
            }
            in_off += gt * gh * gw;
            out_off += gt * mh * mw;
        }

        // 10. Vision adapter: gelu(fc2(gelu(fc1(x))))
        let w_af1 = store
            .get_any(&[
                "model.vision_adapter.fc1.weight",
                "vision_adapter.fc1.weight",
            ])
            .ok_or_else(|| Error::Model("missing vision_adapter.fc1.weight".into()))?;
        let w_af2 = store
            .get_any(&[
                "model.vision_adapter.fc2.weight",
                "vision_adapter.fc2.weight",
            ])
            .ok_or_else(|| Error::Model("missing vision_adapter.fc2.weight".into()))?;
        let w_vp = store
            .get_any(&["model.vision_projection.weight", "vision_projection.weight"])
            .ok_or_else(|| Error::Model("missing vision_projection.weight".into()))?;

        let proj_hidden = w_af1.shape[0];
        let text_hidden = w_vp.shape[0];

        let mut ad1 = vec![0.0f32; num_merged * proj_hidden];
        let mut ad2 = vec![0.0f32; num_merged * proj_hidden];
        let mut out_embeds = vec![0.0f32; num_merged * text_hidden];

        backend.gemm(
            &mut ad1,
            &merged_buf,
            &w_af1,
            None,
            num_merged,
            proj_hidden,
            out_hidden,
        )?;
        scalar::exact_gelu_inplace(&mut ad1);
        backend.gemm(
            &mut ad2,
            &ad1,
            &w_af2,
            None,
            num_merged,
            proj_hidden,
            proj_hidden,
        )?;
        scalar::exact_gelu_inplace(&mut ad2);

        // 11. Vision projection + perception_emb_norm (weightless RMSNorm with text rms_norm_eps)
        backend.gemm(
            &mut out_embeds,
            &ad2,
            &w_vp,
            None,
            num_merged,
            text_hidden,
            proj_hidden,
        )?;
        scalar::rmsnorm_noscale_inplace(
            &mut out_embeds,
            num_merged,
            text_hidden,
            cfg.text.rms_norm_eps,
        );

        Ok((out_embeds, num_merged))
    }

    /// Preprocess an RGB image `[height, width, 3]` and encode it to `[num_tokens, text_hidden]`.
    pub fn encode_image_rgb(
        &self,
        cfg: &MuseGlimmerConfig,
        store: &SafetensorsStore,
        backend: &Backend,
        rgb: &[u8],
        width: usize,
        height: usize,
    ) -> Result<(Vec<f32>, usize)> {
        let vcfg = cfg
            .vision
            .as_ref()
            .ok_or_else(|| Error::Model("model has no vision_config".into()))?;
        let ps = vcfg.patch_size;
        let pt = vcfg.patch_temporal;
        let ms = vcfg.merge_size;

        let (dst_h, dst_w) = smart_resize(height, width, ps * ms, vcfg.max_image_tokens);
        let chw = resize_rgb_bilinear(rgb, width, height, dst_w, dst_h);

        let gh = dst_h / ps;
        let gw = dst_w / ps;
        let one_frame_dim = 3 * ps * ps;
        let patch_dim = pt * one_frame_dim;
        let mut patches = vec![0.0f32; gh * gw * patch_dim];

        for r in 0..gh {
            for c in 0..gw {
                let dst = &mut patches[(r * gw + c) * patch_dim..(r * gw + c + 1) * patch_dim];
                for ch in 0..3 {
                    for ph in 0..ps {
                        let y = r * ps + ph;
                        for pw in 0..ps {
                            let x = c * ps + pw;
                            dst[(ch * ps + ph) * ps + pw] = chw[(ch * dst_h + y) * dst_w + x];
                        }
                    }
                }
                for t in 1..pt {
                    dst.copy_within(0..one_frame_dim, t * one_frame_dim);
                }
            }
        }

        self.encode_patches(cfg, store, backend, &patches, &[[1, gh, gw]])
    }

    /// Preprocess RGB video frames `[num_frames, height, width, 3]` and encode them.
    /// Returns `(embeddings, num_tokens, grid_t)`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_video_rgb(
        &self,
        cfg: &MuseGlimmerConfig,
        store: &SafetensorsStore,
        backend: &Backend,
        frames_rgb: &[u8],
        num_frames: usize,
        width: usize,
        height: usize,
    ) -> Result<(Vec<f32>, usize, usize)> {
        let vcfg = cfg
            .vision
            .as_ref()
            .ok_or_else(|| Error::Model("model has no vision_config".into()))?;
        if num_frames == 0 {
            return Err(Error::Model("video must have at least 1 frame".into()));
        }
        let ps = vcfg.patch_size;
        let pt = vcfg.patch_temporal;
        let ms = vcfg.merge_size;

        let (dst_h, dst_w) = smart_resize(height, width, ps * ms, vcfg.max_video_frame_tokens);
        let pad_frames = (pt - (num_frames % pt)) % pt;
        let eff_frames = num_frames + pad_frames;
        let grid_t = eff_frames / pt;
        let gh = dst_h / ps;
        let gw = dst_w / ps;

        let frame_chw_elems = 3 * dst_h * dst_w;
        let mut all_chw = vec![0.0f32; eff_frames * frame_chw_elems];
        let src_frame_bytes = width * height * 3;
        for f in 0..num_frames {
            let chw = resize_rgb_bilinear(
                &frames_rgb[f * src_frame_bytes..(f + 1) * src_frame_bytes],
                width,
                height,
                dst_w,
                dst_h,
            );
            all_chw[f * frame_chw_elems..(f + 1) * frame_chw_elems].copy_from_slice(&chw);
        }
        for f in num_frames..eff_frames {
            let src_start = (num_frames - 1) * frame_chw_elems;
            all_chw.copy_within(src_start..src_start + frame_chw_elems, f * frame_chw_elems);
        }

        let one_frame_dim = 3 * ps * ps;
        let patch_dim = pt * one_frame_dim;
        let mut patches = vec![0.0f32; grid_t * gh * gw * patch_dim];

        for gt in 0..grid_t {
            for r in 0..gh {
                for c in 0..gw {
                    let pidx = (gt * gh + r) * gw + c;
                    let dst = &mut patches[pidx * patch_dim..(pidx + 1) * patch_dim];
                    for t in 0..pt {
                        let chw = &all_chw
                            [(gt * pt + t) * frame_chw_elems..(gt * pt + t + 1) * frame_chw_elems];
                        let dst_pt = &mut dst[t * one_frame_dim..(t + 1) * one_frame_dim];
                        for ch in 0..3 {
                            for ph in 0..ps {
                                let y = r * ps + ph;
                                for pw in 0..ps {
                                    let x = c * ps + pw;
                                    dst_pt[(ch * ps + ph) * ps + pw] =
                                        chw[(ch * dst_h + y) * dst_w + x];
                                }
                            }
                        }
                    }
                }
            }
        }

        let (embeds, n_tok) =
            self.encode_patches(cfg, store, backend, &patches, &[[grid_t, gh, gw]])?;
        Ok((embeds, n_tok, grid_t))
    }
}

fn vision_apply_rope(
    vec: &mut [f32],
    cos_row: &[f32],
    sin_row: &[f32],
    num_heads: usize,
    head_dim: usize,
    interleaved: bool,
) {
    let half = head_dim / 2;
    if interleaved {
        for h in 0..num_heads {
            let vh = &mut vec[h * head_dim..(h + 1) * head_dim];
            for k in 0..half {
                let x0 = vh[2 * k];
                let x1 = vh[2 * k + 1];
                let c = cos_row[k];
                let s = sin_row[k];
                vh[2 * k] = x0 * c - x1 * s;
                vh[2 * k + 1] = x1 * c + x0 * s;
            }
        }
    } else {
        for h in 0..num_heads {
            let vh = &mut vec[h * head_dim..(h + 1) * head_dim];
            for j in 0..half {
                let x0 = vh[j];
                let x1 = vh[j + half];
                vh[j] = x0 * cos_row[j] - x1 * sin_row[j];
                vh[j + half] = x1 * cos_row[j + half] + x0 * sin_row[j + half];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn vision_segment_attention(
    backend: &Backend,
    out: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seg_start: usize,
    seg_len: usize,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
) {
    let dim = num_heads * head_dim;
    let out_seg = &mut out[seg_start * dim..(seg_start + seg_len) * dim];
    let out_ptr = out_seg.as_mut_ptr() as usize;
    backend.cpu.pool.parallel_for(seg_len, |row_start, row_end| {
        let mut scores = vec![0.0f32; seg_len];
        for i in row_start..row_end {
            for h in 0..num_heads {
                let h_off = h * head_dim;
                let qi =
                    &q[(seg_start + i) * dim + h_off..(seg_start + i) * dim + h_off + head_dim];
                for j in 0..seg_len {
                    let kj =
                        &k[(seg_start + j) * dim + h_off..(seg_start + j) * dim + h_off + head_dim];
                    scores[j] = backend.dot_f32(qi, kj) * scale;
                }
                scalar::softmax_inplace(&mut scores);
                // SAFETY: each chunk owns rows `row_start..row_end` exclusively within `out_seg`.
                let oi = unsafe {
                    std::slice::from_raw_parts_mut(
                        (out_ptr as *mut f32).add(i * dim + h_off),
                        head_dim,
                    )
                };
                oi.fill(0.0);
                for j in 0..seg_len {
                    let vj =
                        &v[(seg_start + j) * dim + h_off..(seg_start + j) * dim + h_off + head_dim];
                    backend.axpy_f32(oi, vj, scores[j]);
                }
            }
        }
    });
}

/// Aspect-ratio-preserving resize target dimensions divisible by `unit_patch`.
pub fn smart_resize(
    height: usize,
    width: usize,
    unit_patch: usize,
    max_tokens: usize,
) -> (usize, usize) {
    let mut ideal_h = height as f64 / unit_patch as f64;
    let mut ideal_w = width as f64 / unit_patch as f64;
    let ratio = if ideal_h > 0.0 {
        ideal_w / ideal_h
    } else {
        1.0
    };
    if ideal_h * ideal_w > max_tokens as f64 {
        ideal_h = (max_tokens as f64 / ratio).sqrt();
        ideal_w = ideal_h * ratio;
    }

    let hs = [ideal_h.floor() as usize, ideal_h.ceil() as usize];
    let ws = [ideal_w.floor() as usize, ideal_w.ceil() as usize];
    let target_aspect = if width > 0 {
        height as f64 / width as f64
    } else {
        1.0
    };

    let mut best_h = 0usize;
    let mut best_w = 0usize;
    let mut best_err = f64::INFINITY;
    for &ph in &hs {
        for &pw in &ws {
            if ph >= 1 && pw >= 1 && ph * pw <= max_tokens {
                let err = (ph as f64 / pw as f64 - target_aspect).abs();
                if err < best_err {
                    best_err = err;
                    best_h = ph;
                    best_w = pw;
                }
            }
        }
    }
    if best_h == 0 || best_w == 0 {
        best_h = (ideal_h.round() as usize).max(1);
        best_w = (ideal_w.round() as usize).max(1);
    }
    (best_h * unit_patch, best_w * unit_patch)
}

/// Bilinear RGB resize + rescale (`1/255`) + normalize (`mean=0.5, std=0.5`) to CHW `[-1, 1]`.
pub fn resize_rgb_bilinear(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    let mut dst_chw = vec![0.0f32; 3 * dst_h * dst_w];
    for y in 0..dst_h {
        let sy = (y as f64 + 0.5) * (src_h as f64) / (dst_h as f64) - 0.5;
        let y0_i = sy.floor() as isize;
        let wy = sy - y0_i as f64;
        let y0 = y0_i.clamp(0, src_h as isize - 1) as usize;
        let y1 = (y0_i + 1).clamp(0, src_h as isize - 1) as usize;
        for x in 0..dst_w {
            let sx = (x as f64 + 0.5) * (src_w as f64) / (dst_w as f64) - 0.5;
            let x0_i = sx.floor() as isize;
            let wx = sx - x0_i as f64;
            let x0 = x0_i.clamp(0, src_w as isize - 1) as usize;
            let x1 = (x0_i + 1).clamp(0, src_w as isize - 1) as usize;
            for c in 0..3 {
                let p00 = src[(y0 * src_w + x0) * 3 + c] as f64;
                let p01 = src[(y0 * src_w + x1) * 3 + c] as f64;
                let p10 = src[(y1 * src_w + x0) * 3 + c] as f64;
                let p11 = src[(y1 * src_w + x1) * 3 + c] as f64;
                let val =
                    (1.0 - wy) * ((1.0 - wx) * p00 + wx * p01) + wy * ((1.0 - wx) * p10 + wx * p11);
                dst_chw[(c * dst_h + y) * dst_w + x] = ((val / 255.0 - 0.5) / 0.5) as f32;
            }
        }
    }
    dst_chw
}

fn try_vision_tensor<'a>(store: &'a SafetensorsStore, suffix: &str) -> Option<TensorView<'a>> {
    let c1 = format!("model.vision_tower.{suffix}");
    let c2 = format!("vision_tower.{suffix}");
    let c3 = format!("vision.{suffix}");
    store.get_any(&[c1.as_str(), c2.as_str(), c3.as_str(), suffix])
}

fn get_vision_tensor<'a>(store: &'a SafetensorsStore, suffix: &str) -> Result<TensorView<'a>> {
    try_vision_tensor(store, suffix)
        .ok_or_else(|| Error::Model(format!("missing vision weight tensor '{suffix}'")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_respects_unit_patch_and_max_tokens() {
        let (h, w) = smart_resize(1080, 1920, 28, 256);
        assert_eq!(h % 28, 0);
        assert_eq!(w % 28, 0);
        assert!((h / 28) * (w / 28) <= 256);
        assert!(w > h);
    }

    #[test]
    fn resize_rgb_bilinear_normalizes_to_minus_one_to_one() {
        // 2x2 image: all black (0) -> -1.0, all white (255) -> +1.0
        let black = vec![0u8; 2 * 2 * 3];
        let out_b = resize_rgb_bilinear(&black, 2, 2, 2, 2);
        assert!(out_b.iter().all(|&v| (v + 1.0).abs() < 1e-6));

        let white = vec![255u8; 2 * 2 * 3];
        let out_w = resize_rgb_bilinear(&white, 2, 2, 2, 2);
        assert!(out_w.iter().all(|&v| (v - 1.0).abs() < 1e-6));
    }
}
