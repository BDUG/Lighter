//! Native CPU LFM3 text decoder. Checkpoint data only; no remote Python execution.
use crate::native::{HuggingFaceArtifacts, NativeError, NativeModel, NativeResult};
use crate::native_llama::{
    flat_tensor, load_tensors, matrix, rms_norm, rms_norm_heads, silu, softmax, vector, Matrix,
};
use std::collections::{HashMap, VecDeque};

enum Operator {
    Conv {
        input: Matrix,
        output: Matrix,
        weights: Vec<f32>,
        width: usize,
    },
    Attention {
        q: Matrix,
        k: Matrix,
        v: Matrix,
        o: Matrix,
        gate: Matrix,
        qn: Vec<f32>,
        kn: Vec<f32>,
        theta: f32,
        rotated: usize,
        window: Option<usize>,
    },
}
struct Layer {
    op: Operator,
    norm: Vec<f32>,
    post: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    ffn_post: Option<Vec<f32>>,
    w1: Matrix,
    w2: Matrix,
    w3: Matrix,
}
#[derive(Default)]
struct LayerState {
    history: VecDeque<Vec<f32>>,
    keys: VecDeque<Vec<f32>>,
    values: VecDeque<Vec<f32>>,
}
#[derive(Default)]
struct Sequence {
    tokens: Vec<u32>,
    layers: Vec<LayerState>,
    logits: Vec<f32>,
}
/// LFM3 gated convolution, gated GQA, per-layer zero-tail RoPE and sandwich norms.
pub struct NativeLfm3 {
    embedding: Matrix,
    output: Matrix,
    norm: Vec<f32>,
    layers: Vec<Layer>,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    hidden: usize,
    eps: f32,
    max_positions: usize,
    sequences: HashMap<String, Sequence>,
}
fn invalid(text: impl Into<String>) -> NativeError {
    NativeError(text.into())
}
fn add(mut a: Vec<f32>, b: Vec<f32>) -> NativeResult<Vec<f32>> {
    if a.len() != b.len() {
        return Err(invalid("LFM3 residual dimension mismatch"));
    }
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
    Ok(a)
}
fn checked_matrix(
    t: &mut HashMap<String, crate::native_llama::StoredTensor>,
    name: &str,
    rows: usize,
    cols: usize,
) -> NativeResult<Matrix> {
    let m = matrix(t, name)?;
    if m.rows != rows || m.cols != cols {
        return Err(invalid(format!("LFM3 tensor {name} shape mismatch")));
    }
    Ok(m)
}
fn checked_norm(
    t: &mut HashMap<String, crate::native_llama::StoredTensor>,
    name: &str,
    size: usize,
) -> NativeResult<Vec<f32>> {
    let v = vector(t, name)?;
    if v.len() != size {
        return Err(invalid(format!("LFM3 norm {name} shape mismatch")));
    }
    Ok(v)
}
impl NativeLfm3 {
    pub fn load(artifacts: &HuggingFaceArtifacts) -> NativeResult<Self> {
        let c = &artifacts.config;
        let ext = &c.extensions;
        if c.model_type != "lfm3" {
            return Err(invalid("Expected an LFM3 checkpoint"));
        }
        let h = c.hidden_size;
        let heads = c.num_attention_heads;
        let kv = c.num_key_value_heads.unwrap_or(heads);
        let dim = c.head_dim.unwrap_or(if heads > 0 { h / heads } else { 0 });
        if h == 0
            || heads == 0
            || kv == 0
            || heads % kv != 0
            || dim == 0
            || dim % 2 != 0
            || heads.checked_mul(dim) != Some(h)
            || c.intermediate_size == 0
        {
            return Err(invalid("Invalid LFM3 dimensions"));
        }
        let kinds = ext
            .get("layer_types")
            .and_then(|v| v.as_array())
            .ok_or_else(|| invalid("LFM3 requires layer_types"))?;
        if kinds.len() != c.num_hidden_layers {
            return Err(invalid("LFM3 layer_types length mismatch"));
        }
        if ext
            .get("conv_bias")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            return Err(invalid("LFM3 conv_bias is not supported"));
        }
        let width = ext
            .get("conv_L_cache")
            .and_then(|v| v.as_u64())
            .unwrap_or(7) as usize;
        if width == 0 || width > 64 {
            return Err(invalid("Invalid LFM3 convolution width"));
        }
        let eps = ext.get("norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-5) as f32;
        if !eps.is_finite() || eps <= 0.0 {
            return Err(invalid("Invalid LFM3 norm epsilon"));
        }
        let sandwich = ext
            .get("use_sandwich_norm")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let mut t = load_tensors(&artifacts.weights, None)?;
        let embedding = checked_matrix(&mut t, "model.embed_tokens.weight", c.vocab_size, h)?;
        let output = if c.tie_word_embeddings && !t.contains_key("lm_head.weight") {
            embedding.clone()
        } else {
            checked_matrix(&mut t, "lm_head.weight", c.vocab_size, h)?
        };
        let norm = checked_norm(&mut t, "model.embedding_norm.weight", h)?;
        let mut layers = Vec::new();
        for (i, kind) in kinds.iter().enumerate() {
            let p = format!("model.layers.{i}");
            let kind = kind
                .as_str()
                .ok_or_else(|| invalid("Invalid LFM3 layer type"))?;
            let op = match kind {
                "conv" => {
                    let (shape, weights) = flat_tensor(&mut t, &format!("{p}.conv.conv.weight"))?;
                    if shape != vec![h, 1, width] {
                        return Err(invalid("LFM3 convolution shape mismatch"));
                    }
                    Operator::Conv {
                        input: checked_matrix(
                            &mut t,
                            &format!("{p}.conv.in_proj.weight"),
                            3 * h,
                            h,
                        )?,
                        output: checked_matrix(&mut t, &format!("{p}.conv.out_proj.weight"), h, h)?,
                        weights,
                        width,
                    }
                }
                "full_attention" | "sliding_attention" => {
                    let rope = ext
                        .get("rope_parameters")
                        .and_then(|v| v.get(kind))
                        .ok_or_else(|| invalid("Missing per-layer LFM3 RoPE parameters"))?;
                    if rope
                        .get("rope_type")
                        .and_then(|v| v.as_str())
                        .unwrap_or("default")
                        != "default"
                    {
                        return Err(invalid("Only default LFM3 RoPE is supported"));
                    }
                    let theta = rope
                        .get("rope_theta")
                        .and_then(|v| v.as_f64())
                        .ok_or_else(|| invalid("Missing LFM3 rope_theta"))?
                        as f32;
                    let factor = rope
                        .get("partial_rotary_factor")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(1.0);
                    if !theta.is_finite()
                        || theta <= 0.0
                        || !factor.is_finite()
                        || factor <= 0.0
                        || factor > 1.0
                    {
                        return Err(invalid("Invalid LFM3 RoPE parameters"));
                    }
                    let window = if kind == "sliding_attention" {
                        let n = ext
                            .get("sliding_window")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0) as usize;
                        if n == 0 {
                            return Err(invalid("Invalid LFM3 sliding window"));
                        }
                        Some(n)
                    } else {
                        None
                    };
                    Operator::Attention {
                        q: checked_matrix(
                            &mut t,
                            &format!("{p}.self_attn.q_proj.weight"),
                            heads * dim,
                            h,
                        )?,
                        k: checked_matrix(
                            &mut t,
                            &format!("{p}.self_attn.k_proj.weight"),
                            kv * dim,
                            h,
                        )?,
                        v: checked_matrix(
                            &mut t,
                            &format!("{p}.self_attn.v_proj.weight"),
                            kv * dim,
                            h,
                        )?,
                        o: checked_matrix(
                            &mut t,
                            &format!("{p}.self_attn.o_proj.weight"),
                            h,
                            heads * dim,
                        )?,
                        gate: checked_matrix(
                            &mut t,
                            &format!("{p}.self_attn.gate_proj.weight"),
                            heads,
                            h,
                        )?,
                        qn: checked_norm(&mut t, &format!("{p}.self_attn.q_norm.weight"), dim)?,
                        kn: checked_norm(&mut t, &format!("{p}.self_attn.k_norm.weight"), dim)?,
                        theta,
                        rotated: (factor * dim as f64) as usize / 2,
                        window,
                    }
                }
                _ => return Err(invalid("Unsupported LFM3 layer type")),
            };
            layers.push(Layer {
                op,
                norm: checked_norm(&mut t, &format!("{p}.operator_norm.weight"), h)?,
                post: if sandwich {
                    Some(checked_norm(
                        &mut t,
                        &format!("{p}.post_operator_norm.weight"),
                        h,
                    )?)
                } else {
                    None
                },
                ffn_norm: checked_norm(&mut t, &format!("{p}.ffn_norm.weight"), h)?,
                ffn_post: if sandwich {
                    Some(checked_norm(
                        &mut t,
                        &format!("{p}.post_ffn_norm.weight"),
                        h,
                    )?)
                } else {
                    None
                },
                w1: checked_matrix(
                    &mut t,
                    &format!("{p}.feed_forward.w1.weight"),
                    c.intermediate_size,
                    h,
                )?,
                w2: checked_matrix(
                    &mut t,
                    &format!("{p}.feed_forward.w2.weight"),
                    h,
                    c.intermediate_size,
                )?,
                w3: checked_matrix(
                    &mut t,
                    &format!("{p}.feed_forward.w3.weight"),
                    c.intermediate_size,
                    h,
                )?,
            });
        }
        if !t.is_empty() {
            return Err(invalid(format!(
                "Unrecognized LFM3 checkpoint tensors: {}",
                t.len()
            )));
        }
        Ok(Self {
            embedding,
            output,
            norm,
            layers,
            heads,
            kv_heads: kv,
            dim,
            hidden: h,
            eps,
            max_positions: c.max_position_embeddings.unwrap_or(262144),
            sequences: HashMap::new(),
        })
    }
    fn run(&self, tokens: &[u32], state: &mut Sequence) -> NativeResult<Vec<f32>> {
        if tokens.is_empty() || tokens.len() > self.max_positions {
            return Err(invalid("LFM3 prompt is empty or exceeds context"));
        }
        if !tokens.starts_with(&state.tokens) {
            *state = Sequence::default();
        }
        if state.layers.is_empty() {
            state.layers = (0..self.layers.len())
                .map(|_| LayerState::default())
                .collect();
        }
        for (position, &token) in tokens.iter().enumerate().skip(state.tokens.len()) {
            let mut x = self.embedding.row(token as usize)?;
            for (layer, cache) in self.layers.iter().zip(state.layers.iter_mut()) {
                let n = rms_norm(&x, &layer.norm, self.eps)?;
                let mut y = match &layer.op {
                    Operator::Conv {
                        input,
                        output,
                        weights,
                        width,
                    } => {
                        let packed = input.mv(&n)?;
                        let bx = (0..self.hidden)
                            .map(|i| packed[i] * packed[2 * self.hidden + i])
                            .collect();
                        cache.history.push_back(bx);
                        while cache.history.len() > *width {
                            cache.history.pop_front();
                        }
                        let mut value = vec![0.0; self.hidden];
                        let padding = width - cache.history.len();
                        for (channel, out) in value.iter_mut().enumerate() {
                            for (j, row) in cache.history.iter().enumerate() {
                                *out += weights[channel * width + padding + j] * row[channel];
                            }
                            *out *= packed[self.hidden + channel];
                        }
                        output.mv(&value)?
                    }
                    Operator::Attention {
                        q,
                        k,
                        v,
                        o,
                        gate,
                        qn,
                        kn,
                        theta,
                        rotated,
                        window,
                    } => {
                        let mut q = rms_norm_heads(&q.mv(&n)?, qn, self.heads, self.dim, self.eps)?;
                        let mut k =
                            rms_norm_heads(&k.mv(&n)?, kn, self.kv_heads, self.dim, self.eps)?;
                        rotate(&mut q, self.dim, position, *theta, *rotated);
                        rotate(&mut k, self.dim, position, *theta, *rotated);
                        cache.keys.push_back(k);
                        cache.values.push_back(v.mv(&n)?);
                        if let Some(window) = window {
                            while cache.keys.len() > *window {
                                cache.keys.pop_front();
                                cache.values.pop_front();
                            }
                        }
                        let gates = gate.mv(&n)?;
                        let mut attention = vec![0.0; self.heads * self.dim];
                        for head in 0..self.heads {
                            let offset = head * self.dim;
                            let kv_offset = head / (self.heads / self.kv_heads) * self.dim;
                            let mut scores: Vec<f32> = cache
                                .keys
                                .iter()
                                .map(|key| {
                                    q[offset..offset + self.dim]
                                        .iter()
                                        .zip(&key[kv_offset..kv_offset + self.dim])
                                        .map(|(a, b)| a * b)
                                        .sum::<f32>()
                                        / (self.dim as f32).sqrt()
                                })
                                .collect();
                            softmax(&mut scores);
                            for (score, value) in scores.iter().zip(cache.values.iter()) {
                                for j in 0..self.dim {
                                    attention[offset + j] += score * value[kv_offset + j];
                                }
                            }
                            let scale = 1.0 / (1.0 + (-gates[head]).exp());
                            for item in &mut attention[offset..offset + self.dim] {
                                *item *= scale;
                            }
                        }
                        o.mv(&attention)?
                    }
                };
                if let Some(norm) = &layer.post {
                    y = rms_norm(&y, norm, self.eps)?;
                }
                x = add(x, y)?;
                let n = rms_norm(&x, &layer.ffn_norm, self.eps)?;
                let a = layer.w1.mv(&n)?;
                let b = layer.w3.mv(&n)?;
                let z: Vec<f32> = a.into_iter().zip(b).map(|(a, b)| silu(a) * b).collect();
                let mut z = layer.w2.mv(&z)?;
                if let Some(norm) = &layer.ffn_post {
                    z = rms_norm(&z, norm, self.eps)?;
                }
                x = add(x, z)?;
            }
            if position + 1 == tokens.len() {
                state.logits = self.output.mv(&rms_norm(&x, &self.norm, self.eps)?)?;
            }
            state.tokens.push(token);
        }
        Ok(state.logits.clone())
    }
}
fn rotate(values: &mut [f32], dim: usize, position: usize, theta: f32, angles: usize) {
    for head in values.chunks_exact_mut(dim) {
        for i in 0..angles {
            let phase = position as f32 / theta.powf(2.0 * i as f32 / dim as f32);
            let (c, s) = (phase.cos(), phase.sin());
            let (a, b) = (head[i], head[i + dim / 2]);
            head[i] = a * c - b * s;
            head[i + dim / 2] = b * c + a * s;
        }
    }
}
impl NativeModel for NativeLfm3 {
    fn forward(&mut self, id: &str, tokens: &[u32], _: usize) -> NativeResult<Vec<f32>> {
        let mut state = self.sequences.remove(id).unwrap_or_default();
        let result = self.run(tokens, &mut state);
        if result.is_ok() {
            self.sequences.insert(id.into(), state);
        }
        result
    }
    fn remove_sequence(&mut self, id: &str) {
        self.sequences.remove(id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn partial_rope_keeps_zero_frequency_tail_unchanged() {
        let mut values = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        rotate(&mut values, 8, 3, 10000.0, 2);
        assert_eq!(&values[2..4], &[3.0, 4.0]);
        assert_eq!(&values[6..8], &[7.0, 8.0]);
        let (c, s) = (3.0f32.cos(), 3.0f32.sin());
        assert!((values[0] - (c - 5.0 * s)).abs() < 1e-6);
    }
}
