//! Zero-copy HuggingFace Safetensors loader supporting single and sharded models.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::core::error::{Error, Result};
use crate::formats::gguf::{self, GgufValue, GGUF_MAGIC};
use crate::core::json::JsonValue;
use crate::core::mmap::MmapFile;
use crate::formats::muse_format::MUSE_MAGIC;
use crate::core::tensor::{DType, TensorView};

struct TensorEntry {
    shard_idx: usize,
    dtype: DType,
    shape: Vec<usize>,
    data_start: usize,
    data_end: usize,
}

/// Collection of memory-mapped weight files (`.safetensors`, `.muse`, or `.gguf`).
pub struct SafetensorsStore {
    shards: Vec<MmapFile>,
    entries: Vec<TensorEntry>,
    tensors: HashMap<String, usize>,
    gguf_meta: HashMap<String, GgufValue>,
}

/// O(1) pre-resolved handle to a tensor inside a `SafetensorsStore`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorHandle(usize);

impl SafetensorsStore {
    /// Load all weight shards from a model directory or a single `.safetensors`/`.muse`/`.gguf` file.
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_with_extra(path, &[])
    }

    /// Load weight shards from `path` plus any additional explicit shard files (e.g., an `mmproj` GGUF).
    pub fn open_with_extra(path: &Path, extra_files: &[&Path]) -> Result<Self> {
        let mut shard_paths = discover_shards(path)?;
        for &extra in extra_files {
            if !extra.is_file() {
                return Err(Error::Safetensors(format!(
                    "extra weight file '{}' not found",
                    extra.display()
                )));
            }
            let extra_canon = fs::canonicalize(extra).unwrap_or_else(|_| extra.to_path_buf());
            let already = shard_paths.iter().any(|p| {
                fs::canonicalize(p).unwrap_or_else(|_| p.clone()) == extra_canon
            });
            if !already {
                shard_paths.push(extra.to_path_buf());
            }
        }
        if shard_paths.is_empty() {
            return Err(Error::Safetensors(format!(
                "no .safetensors, .muse, or .gguf files found in '{}'",
                path.display()
            )));
        }

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut entries = Vec::new();
        let mut tensors = HashMap::new();
        let mut gguf_meta = HashMap::new();

        for (shard_idx, spath) in shard_paths.iter().enumerate() {
            let mmap = MmapFile::open(spath)?;
            let bytes = mmap.as_slice();
            if bytes.len() >= 4 && &bytes[0..4] == GGUF_MAGIC {
                let parsed = gguf::parse_gguf(bytes)?;
                let is_mmproj = parsed
                    .meta
                    .get("general.type")
                    .and_then(GgufValue::as_str)
                    == Some("mmproj")
                    || parsed
                        .meta
                        .get("general.architecture")
                        .and_then(GgufValue::as_str)
                        == Some("clip");
                let has_mm1 = parsed.tensors.iter().any(|t| t.name == "mm.1.weight");

                for (k, v) in parsed.meta {
                    if is_mmproj {
                        // Never let an mmproj/clip GGUF overwrite the main LLM's `general.*`
                        // or `tokenizer.*` metadata (e.g. `general.architecture = "muse-glimmer"`).
                        if k.starts_with("clip.") || !gguf_meta.contains_key(&k) {
                            gguf_meta.insert(k, v);
                        }
                    } else {
                        gguf_meta.insert(k, v);
                    }
                }
                for t in parsed.tensors {
                    let idx = entries.len();
                    entries.push(TensorEntry {
                        shard_idx,
                        dtype: t.dtype,
                        shape: t.shape,
                        data_start: t.data_start,
                        data_end: t.data_end,
                    });
                    // llama.cpp's `muse-glimmer-1.5` mmproj uses:
                    //   mm.0.weight -> vision_adapter.fc1
                    //   mm.1.weight -> vision_adapter.fc2
                    //   mm.2.weight -> vision_projection
                    // whereas legacy/synthetic GGUFs use mm.0, mm.2, mm.proj.
                    let alias = if has_mm1 && t.name == "mm.2.weight" {
                        Some("model.vision_projection.weight".to_string())
                    } else {
                        gguf::map_gguf_tensor_name(&t.name)
                    };
                    if let Some(alias) = alias {
                        tensors.insert(alias, idx);
                    }
                    tensors.insert(t.name, idx);
                }
                shards.push(mmap);
                continue;
            }
            let (header_str, data_base) = if bytes.len() >= 16 && &bytes[0..8] == MUSE_MAGIC {
                let header_len = u64::from_le_bytes(
                    bytes[8..16]
                        .try_into()
                        .map_err(|_| Error::Safetensors("invalid .muse header length".into()))?,
                ) as usize;
                let header_end = 16usize
                    .checked_add(header_len)
                    .ok_or_else(|| Error::Safetensors(".muse header length overflow".into()))?;
                let data_base = (header_end + 63) & !63;
                if data_base > bytes.len() {
                    return Err(Error::Safetensors(format!(
                        ".muse header extends past EOF in '{}'",
                        spath.display()
                    )));
                }
                let s = std::str::from_utf8(&bytes[16..header_end]).map_err(|e| {
                    Error::Safetensors(format!(".muse header is not valid UTF-8: {e}"))
                })?;
                (s, data_base)
            } else {
                if bytes.len() < 8 {
                    return Err(Error::Safetensors(format!(
                        "file '{}' is too small to be a safetensors shard",
                        spath.display()
                    )));
                }
                let header_len = u64::from_le_bytes(
                    bytes[0..8]
                        .try_into()
                        .map_err(|_| Error::Safetensors("invalid header length".into()))?,
                ) as usize;
                let data_base = 8usize
                    .checked_add(header_len)
                    .ok_or_else(|| Error::Safetensors("header length overflow".into()))?;
                if data_base > bytes.len() {
                    return Err(Error::Safetensors(format!(
                        "header extends past EOF in '{}'",
                        spath.display()
                    )));
                }
                let s = std::str::from_utf8(&bytes[8..data_base])
                    .map_err(|e| Error::Safetensors(format!("header is not valid UTF-8: {e}")))?;
                (s, data_base)
            };
            let header_json = JsonValue::parse(header_str)?;
            let obj = header_json
                .as_object()
                .ok_or_else(|| Error::Safetensors("header must be a JSON object".into()))?;

            for (name, val) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let dtype_str = val
                    .get("dtype")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| Error::Safetensors(format!("missing dtype for '{name}'")))?;
                let dtype = DType::from_safetensors(dtype_str)?;

                let shape_arr = val
                    .get("shape")
                    .and_then(JsonValue::as_array)
                    .ok_or_else(|| Error::Safetensors(format!("missing shape for '{name}'")))?;
                let mut shape = Vec::with_capacity(shape_arr.len());
                for dim in shape_arr {
                    shape.push(
                        dim.as_usize().ok_or_else(|| {
                            Error::Safetensors(format!("invalid dim in '{name}'"))
                        })?,
                    );
                }

                let offsets = val
                    .get("data_offsets")
                    .and_then(JsonValue::as_array)
                    .ok_or_else(|| {
                        Error::Safetensors(format!("missing data_offsets for '{name}'"))
                    })?;
                if offsets.len() != 2 {
                    return Err(Error::Safetensors(format!(
                        "data_offsets for '{name}' must have 2 elements"
                    )));
                }
                let rel_start = offsets[0]
                    .as_usize()
                    .ok_or_else(|| Error::Safetensors(format!("invalid start offset '{name}'")))?;
                let rel_end = offsets[1]
                    .as_usize()
                    .ok_or_else(|| Error::Safetensors(format!("invalid end offset '{name}'")))?;
                let data_start = data_base + rel_start;
                let data_end = data_base + rel_end;
                if data_end > bytes.len() || data_start > data_end {
                    return Err(Error::Safetensors(format!(
                        "out-of-bounds offsets for '{name}'"
                    )));
                }

                let idx = entries.len();
                entries.push(TensorEntry {
                    shard_idx,
                    dtype,
                    shape,
                    data_start,
                    data_end,
                });
                tensors.insert(name.clone(), idx);
            }

            shards.push(mmap);
        }

        Ok(Self {
            shards,
            entries,
            tensors,
            gguf_meta,
        })
    }

    /// Borrow merged GGUF metadata (non-empty when loaded from `.gguf` files).
    pub fn gguf_meta(&self) -> &HashMap<String, GgufValue> {
        &self.gguf_meta
    }

    /// Resolve a tensor name to an O(1) handle.
    pub fn resolve(&self, name: &str) -> Option<TensorHandle> {
        self.tensors.get(name).copied().map(TensorHandle)
    }

    /// Resolve the first matching candidate tensor name to an O(1) handle.
    pub fn resolve_any(&self, candidates: &[&str]) -> Option<TensorHandle> {
        for &c in candidates {
            if let Some(&idx) = self.tensors.get(c) {
                return Some(TensorHandle(idx));
            }
        }
        None
    }

    /// Borrow a `TensorView` directly from a pre-resolved `TensorHandle` in O(1).
    #[inline]
    pub fn view(&self, handle: TensorHandle) -> TensorView<'_> {
        let entry = &self.entries[handle.0];
        let data = &self.shards[entry.shard_idx].as_slice()[entry.data_start..entry.data_end];
        TensorView {
            data,
            dtype: entry.dtype,
            shape: &entry.shape,
        }
    }

    /// Look up a tensor by exact name.
    pub fn get(&self, name: &str) -> Option<TensorView<'_>> {
        self.resolve(name).map(|h| self.view(h))
    }

    /// Look up a tensor trying a list of candidate names in order.
    pub fn get_any(&self, candidates: &[&str]) -> Option<TensorView<'_>> {
        for &c in candidates {
            if let Some(t) = self.get(c) {
                return Some(t);
            }
        }
        None
    }

    /// Total number of indexed tensors across all shards.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether the store contains no tensors.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Return all indexed tensor names.
    pub fn tensor_names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }
}

fn discover_shards(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut muse_files = Vec::new();
    let mut gguf_files = Vec::new();
    let mut st_files = Vec::new();
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_file() {
            match p.extension().and_then(|e| e.to_str()) {
                Some("muse") => muse_files.push(p),
                Some("gguf") => gguf_files.push(p),
                Some("safetensors") => st_files.push(p),
                _ => {}
            }
        }
    }
    if !muse_files.is_empty() {
        muse_files.sort();
        return Ok(muse_files);
    }
    if !gguf_files.is_empty() {
        gguf_files.sort();
        return Ok(gguf_files);
    }
    st_files.sort();
    Ok(st_files)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::gguf::config_from_gguf;
    use crate::kernels::{Backend, Device};
    use crate::model::vision::VisionEncoder;

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn write_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
        write_gguf_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes()); // string
        write_gguf_str(buf, v);
    }

    fn write_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        write_gguf_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes()); // u32
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn build_gguf(
        kvs: Vec<(&str, std::result::Result<&str, u32>)>,
        tensors: Vec<(&str, &[usize], &[f32])>,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, v) in kvs {
            match v {
                Ok(s) => write_kv_str(&mut buf, k, s),
                Err(n) => write_kv_u32(&mut buf, k, n),
            }
        }
        let mut rel_offset = 0u64;
        for (name, ggml_dims, data) in &tensors {
            write_gguf_str(&mut buf, name);
            buf.extend_from_slice(&(ggml_dims.len() as u32).to_le_bytes());
            for &d in *ggml_dims {
                buf.extend_from_slice(&(d as u64).to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32
            buf.extend_from_slice(&rel_offset.to_le_bytes());
            let nbytes = (data.len() * 4) as u64;
            rel_offset += nbytes.div_ceil(32) * 32;
        }
        let data_base = buf.len().div_ceil(32) * 32;
        buf.resize(data_base, 0);
        for (_, _, data) in &tensors {
            let start = buf.len();
            for &v in *data {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            let padded = (buf.len() - start).div_ceil(32) * 32;
            buf.resize(start + padded, 0);
        }
        buf
    }

    #[test]
    fn merges_text_and_mmproj_gguf_preserving_architecture_and_split_patch_embd() {
        let dir = std::env::temp_dir().join(format!("muse_mmproj_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let text_gguf = build_gguf(
            vec![
                ("general.architecture", Ok("muse-glimmer")),
                ("muse-glimmer.embedding_length", Err(8)),
                ("muse-glimmer.block_count", Err(1)),
                ("muse-glimmer.attention.head_count", Err(2)),
                ("muse-glimmer.attention.head_count_kv", Err(1)),
                ("muse-glimmer.attention.key_length", Err(4)),
            ],
            vec![("token_embd.weight", &[8, 4], &[0.0f32; 32])],
        );

        // Minimal 1-layer ViT with v_hidden=4, v_inter=8, ps=2, merge=2, pos_side=4 (16 rows)
        // and llama.cpp mmproj conventions: general.architecture="clip", general.type="mmproj",
        // mm.0 / mm.1 / mm.2, and split 4D v.patch_embd.weight + v.patch_embd.weight.1
        let mmproj_gguf = build_gguf(
            vec![
                ("general.architecture", Ok("clip")),
                ("general.type", Ok("mmproj")),
                ("clip.vision.embedding_length", Err(4)),
                ("clip.vision.feed_forward_length", Err(8)),
                ("clip.vision.block_count", Err(1)),
                ("clip.vision.attention.head_count", Err(1)),
                ("clip.vision.patch_size", Err(2)),
                ("clip.vision.spatial_merge_size", Err(2)),
            ],
            vec![
                ("v.patch_embd.weight", &[2, 2, 3, 4], &[0.1f32; 48]),
                ("v.patch_embd.weight.1", &[2, 2, 3, 4], &[0.2f32; 48]),
                ("v.position_embd.weight", &[4, 16], &[0.0f32; 64]),
                ("v.pre_ln.weight", &[4], &[1.0f32; 4]),
                ("v.pre_ln.bias", &[4], &[0.0f32; 4]),
                ("v.post_ln.weight", &[4], &[1.0f32; 4]),
                ("v.post_ln.bias", &[4], &[0.0f32; 4]),
                ("v.blk.0.ln1.weight", &[4], &[1.0f32; 4]),
                ("v.blk.0.ln1.bias", &[4], &[0.0f32; 4]),
                ("v.blk.0.attn_q.weight", &[4, 4], &[0.01f32; 16]),
                ("v.blk.0.attn_k.weight", &[4, 4], &[0.01f32; 16]),
                ("v.blk.0.attn_v.weight", &[4, 4], &[0.01f32; 16]),
                ("v.blk.0.attn_out.weight", &[4, 4], &[0.01f32; 16]),
                ("v.blk.0.ln2.weight", &[4], &[1.0f32; 4]),
                ("v.blk.0.ln2.bias", &[4], &[0.0f32; 4]),
                ("v.blk.0.ffn_up.weight", &[4, 8], &[0.01f32; 32]),
                ("v.blk.0.ffn_down.weight", &[8, 4], &[0.01f32; 32]),
                // out_hidden = 4 * 2 * 2 = 16 -> adapter 16->6->6 -> projection 6->8
                ("mm.0.weight", &[16, 6], &[0.01f32; 96]),
                ("mm.1.weight", &[6, 6], &[0.01f32; 36]),
                ("mm.2.weight", &[6, 8], &[0.01f32; 48]),
            ],
        );

        let text_path = dir.join("Muse-Glimmer-test.gguf");
        let mmproj_path = dir.join("mmproj-test.gguf");
        fs::write(&text_path, &text_gguf).unwrap();
        fs::write(&mmproj_path, &mmproj_gguf).unwrap();

        // Test both directory discovery (alphabetical: Muse-Glimmer then mmproj) and explicit extra file
        for store in [
            SafetensorsStore::open(&dir).unwrap(),
            SafetensorsStore::open_with_extra(&text_path, &[mmproj_path.as_path()]).unwrap(),
        ] {
            let cfg = config_from_gguf(store.gguf_meta()).unwrap();
            assert!(cfg.text.norms_precentered);
            assert!(cfg.text.rope_interleaved);
            let vcfg = cfg.vision.as_ref().expect("vision config missing");
            assert_eq!(vcfg.hidden_size, 4);
            assert_eq!(vcfg.intermediate_size, 8);
            assert_eq!(vcfg.merge_size, 2);

            assert_eq!(
                store.get("model.vision_adapter.fc1.weight").unwrap().shape,
                &[6, 16]
            );
            assert_eq!(
                store.get("model.vision_adapter.fc2.weight").unwrap().shape,
                &[6, 6]
            );
            assert_eq!(
                store.get("model.vision_projection.weight").unwrap().shape,
                &[8, 6]
            );

            let vis = VisionEncoder::load(vcfg, &store).unwrap();
            let backend = Backend::new(Device::Cpu, 1).unwrap();
            let rgb = vec![128u8; 4 * 4 * 3];
            let (embeds, n_tok) = vis.encode_image_rgb(&cfg, &store, &backend, &rgb, 4, 4).unwrap();
            assert_eq!(n_tok, 1);
            assert_eq!(embeds.len(), 8);
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
