import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass

@dataclass
class Llama4TextConfig:
    vocab_size: int = 202048
    hidden_size: int = 5120 # dimension of each token embedding
    intermediate_size: int = 8192 # projection dimension
    intermediate_size_mlp: int = 16384 # projection dimension in MLP
    num_hidden_layers: int = 48
    num_attention_heads: int = 40
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 4096 * 32
    rms_norm_eps: float = 1e-5
    pad_token_id: int = 200018
    bos_token_id: int = 1
    eos_token_id: int = 2
    rope_theta: float = 500000
    attention_dropout: float = 0.0
    num_experts_per_tok: int = 2
    num_local_expers: int = 16
    use_qk_norm: bool = True
    no_rope_layer_interval: int = 4
    attention_chunk_size: int = 8192
    attn_temperature_tuning: float = 4
    floor_scale: int = 8192
    attn_scale: float = 0.1

@ dataclass
class Llama4VisionConfig:
    hidden_size: int = 768
    num_hidden_layers: int = 34
    num_attention_heads: int = 16
    num_channels: int = 3
    intermediate_size: int = 5632
    vision_output_dim: int = 7680
    image_size: int = 448
    patch_size: int = 14
    norm_eps: float = 1e-5
    pixel_shuffle_ratio: float = 0.5
    projector_input_dim: int = 4096
    projector_output_dim: int = 4096
    projector_dropout: float = 0.0
    attention_dropout: float = 0.0
    rope_theta: float = 10000

class Llama4TextExperts(nn.Module):
    def __init__(self, config):
        super(Llama4TextExperts, self).__init__()
        self.num_experts = config.num_local_expers
        self.intermediate_size = config.intermediate_size
        self.hidden_size = config.hidden_size
        self.expert_dim = config.intermediate_size
        # torch.empty creates empty tensor of given shape
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_size, 2*self.expert_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.expert_dim, self.hidden_size))
        self.act_fn = nn.SiLU()
        nn.init.normal_(self.gate_up_proj)
        nn.init.normal_(self.down_proj)
    
    def forward(self, hidden_states):
        # (num_experts*batch*seq_len, embed_dim) -> (num_experts, batch*seq_len, embed_dim)
        hidden_states = hidden_states.reshape(self.num_experts, -1, self.hidden_size)

        # (num_experts, batch* seq_len, embed_dim) @ (num_experts, embed_dim, 2*expert_dim) -> (num_experts, batch*seq_len, 2*expert_dim)
        gate_up = torch.bmm(hidden_states, self.gate_up_proj)
        # Here techincally instead of num_experts dimensions, only num_experts_per_tok dimension should be there for efficient routing.

        gate, up = gate_up.chunk(2, dim=-1)

        # Values smaller than 0 become closer to 0, values larger than 0 are left unchanged
        gated = up * self.act_fn(gate)

        next_states = torch.bmm(gated, self.down_proj)

        next_states = next_states.view(-1, self.hidden_size)

        return next_states

class Llama4TextMLP(nn.Module):
    def __init__(self, config):
        super(Llama4TextMLP, self).__init__()
        self.config = config
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = nn.SiLU()
    
    def forward(self, x):
        gated = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(gated)

class Llama4TextMoe(nn.Module):
    def __init__(self, config):
        super(Llama4TextMoe, self).__init__()
        self.top_k = config.num_experts_per_tok
        self.hidden_dim = config.hidden_size
        self.num_experts = config.num_local_expers
        self.experts = Llama4TextExperts(config)
        self.router = nn.Linear(config.hidden_size, config.num_local_expers, bias=False)
        self.shared_expert = Llama4TextMLP(config)
    
    def forward(self, hidden_states):
        
        batch_size, seq_len, embed_dim = hidden_states.shape
        
        # (B x S x E) -> (B * S x E) Flattening the batch and sequence dimensions
        hidden_states = hidden_states.view(-1, self.hidden_dim)
        
        router_logits = self.router(hidden_states) # (B*S x num_experts)

        # Pretend each expert will get all tokens
        tokens_per_expert = batch_size * seq_len

        # Get the top k experts for each token
        router_top_value, router_indices = torch.topk(router_logits, self.top_k, dim=-1)
        
        # Create a matrix of negative infinity for masking and scatter the top k values into the router_scores matrix
        # torch.full_like creates a tensor with the same shape as router_logits filled with -inf
        router_scores = torch.full_like(router_logits, float("-inf")).scatter_(dim=1, index=router_indices, src=router_top_value).transpose(0, 1)
        
        # Updating router_indices -> 0 to num tokens, repeated for every expert.
        router_indices = torch.arange(tokens_per_expert, device=hidden_states.device).unsqueeze(0).expand(router_scores.size(0), -1)
        
        # Grab embeddings with these indices, but we have an embed dimension as well
        router_indices = router_indices.reshape(-1, 1).expand(-1, self.hidden_dim)

        # Scale our router weights
        router_scores = torch.sigmoid(router_scores.float()).to(hidden_states.dtype)

        # Gather our hidden states by our router indices
        router_in = torch.gather(
            input=hidden_states,
            dim=0,
            index=router_indices
        )

        router_in = router_in * router_scores.reshape(-1, 1)
        # Mixture of Experts forward pass
        router_out = self.experts(router_in)

        # Shared Expert
        shared_expert_out = self.shared_expert(hidden_states)

        # Scatter_add to add outputs from different experts to the shared expert output
        shared_expert_out.scatter_add_(dim=0, index=router_indices, src=router_out)
        return shared_expert_out

class Llama4TextRotaryEmbedding(nn.Module):
    def __init__(self, config, device=None):
        super(Llama4TextRotaryEmbedding, self).__init__()

        self.config = config
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        inv_freq = self._compute_default_rope_parameters(self.config, device=device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _compute_default_rope_parameters(self, config, device):
        base = config.rope_theta
        head_dim = config.head_dim

        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).to(device=device, dtype=torch.float)/head_dim))
        return inv_freq
    
    @torch.no_grad()
    def forward(self, x, position_ids):
        # (Batch x Head dim/2 x 1)
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        
        # Position (B x 1 x L)
        position_ids_expanded = position_ids[:, None, :].float()

        # Not doing this operation in mix precision
        with torch.autocast(device_type=x.device.type, enabled=False):
            freqs = (inv_freq_expanded @ position_ids_expanded)
            
            freqs = freqs.transpose(1, 2)

            # Convert our data to polar coordinates
            freqs_cis = torch.polar(abs=torch.ones_like(freqs), angle=freqs)
            
        return freqs_cis
    
def apply_rotary_embeddings(xq, xk, freqs_cis):
    xq_split = xq.float().reshape(*xq.shape[:-1], -1, 2)
    xk_split = xk.float().reshape(*xk.shape[:-1], -1, 2)

    # We chunked it like:
    # [e0, e1]
    # [e2, e3]
    # [e4, e5]
    # [e6, e7]
    # ...

    # now we want to rotate each of these 2dim vector by our complex freqs_cis.
    # [e0+j*e1]
    # [e2+j*e3]
    # [e4+j*e5]
    # ...
    
    # (batch, seq_len, num_heads, emb_dim)
    xq_split = torch.view_as_complex(xq_split)
    xk_split = torch.view_as_complex(xk_split)

    xq_out = xq_split * freqs_cis[:, :, None, :] # None is to match the dimensions
    xk_out = xk_split * freqs_cis[:, :, None, :]
    
    # Dimensions what we started with
    xq_out = torch.view_as_real(xq_out).flatten(3)
    xk_out = torch.view_as_real(xk_out).flatten(3)

    return xq_out.type_as(xq), xk_out.type_as(xk)

class Llama4TextL2Norm(nn.Module):
    def __init__(self, eps=1e-6):
        super(Llama4TextL2Norm, self).__init__()
        self.eps = eps
    
    def norm(self, x):
        # We want to do x/sqrt((x**2)).mean()
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
    
    def forward(self, x):
        return self.norm(x.float()).type_as(x)

class Llama4TextRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super(Llama4TextRMSNorm, self).__init__()

        self.eps = eps
        self.hidden_size = hidden_size
        self.weight = nn.Parameter(torch.ones(hidden_size))
    
    def forward(self, x):
        output = self.norm(x.float()).type_as(x)
        return output * self.weight

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

class KVCache:
    def __init__(self, config):
        self.seen_tokens = 0
        self.key_cache = [torch.tensor([]) for _ in range(config.num_hidden_layers)]
        self.value_cache = [torch.tensor([]) for _ in range(config.num_hidden_layers)]
    
    def __repr__(self):
        return f"DynamnicCache(Num_Layers: {len(self.key_cache)} | Cached tokens: {self.key_cache[0].shape[2]})"
    
    def update(self, key_states, value_states, layer_idx):
        # (B x H X L x E)
        if layer_idx == 0:
            # Increment by the number of new key/value tokens appended for this update.
            # key_states shape: (batch, heads, seq_len, embed_dim)
            self.seen_tokens += key_states.shape[-2]
        self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
        self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)

        return self.key_cache[layer_idx], self.value_cache[layer_idx]
    
    def get_seq_len(self, layer_idx=0):
        return self.key_cache[layer_idx].shape[-2] if self.key_cache[layer_idx].numel() != 0 else 0
    
class Llama4TextAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super(Llama4TextAttention, self).__init__()

        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.attn_scale = config.attn_scale
        self.floor_scale = config.floor_scale
        self.attn_temperature_tuning = config.attn_temperature_tuning
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        # Apply rope on every 4th layer only
        self.use_rope = int((layer_idx+1) % 4 == 0)

        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads*self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads*self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads*self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_attention_heads*self.head_dim, config.hidden_size, bias=False)

        if self.config.use_qk_norm and self.use_rope:
            self.qk_norm = Llama4TextL2Norm()
        else:
            self.qk_norm = None
    
    def repeat_KV(self, hidden_states, n_rep):
        batch, heads, seq_len, embed_dim = hidden_states.shape
        hidden_states = hidden_states[:, :, None, :, :].expand(batch, heads, n_rep, seq_len, embed_dim)
        hidden_states = hidden_states.reshape(batch, heads*n_rep, seq_len, embed_dim)
        return hidden_states

    def forward(
            self,
            hidden_states,
            position_embeddings=None,
            attention_mask=None,
            past_key_value=None,
            cache_position=None
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).reshape(hidden_shape)
        key_states = self.k_proj(hidden_states).reshape(hidden_shape)
        value_states = self.v_proj(hidden_states).reshape(hidden_shape).transpose(1, 2)
        
        if self.use_rope:
            query_states, key_states = apply_rotary_embeddings(query_states, key_states, position_embeddings.to(query_states.device))

        if self.qk_norm is not None:
            query_states = self.qk_norm(query_states)
            key_states = self.qk_norm(key_states)
        
        cache_position = cache_position.unsqueeze(0).expand(hidden_states.shape[0], -1)
        if self.attn_temperature_tuning and not self.use_rope:
            attn_scales = (
                torch.log(torch.floor((cache_position.float() + 1.0) / self.floor_scale) + 1.0) * self.attn_scale + 1.0
            )
            attn_scales = attn_scales.view((*input_shape, 1, 1))
            query_states = (query_states * attn_scales).to(query_states.dtype)
        
        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)

        if past_key_value is not None:
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx)
        
        # Grouped Query Attention
        # Query: (Batch x Attention Heads x L x E)
        # Key: (Batch x KV Heads x L x E)
        # Value: (Batch x KV Heads x L x E)
        
        key_states = self.repeat_KV(key_states, n_rep=self.num_key_value_groups)
        value_states = self.repeat_KV(value_states, n_rep=self.num_key_value_groups)
        
        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * self.scaling
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, :key_states.shape[-2]]
            attn_weights = attn_weights + causal_mask
        
        attn_weights = nn.functional.softmax(attn_weights.float(), dim=-1).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).flatten(2)
        
        attn_output = self.o_proj(attn_output)

        return attn_output

class Llama4TextDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super(Llama4TextDecoderLayer, self).__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.self_attn = Llama4TextAttention(config, layer_idx)
        # We will do chunk attention on layers which are not divisible by 4
        # And for layers divisible by 4, we will be doing full causal attention
        self.use_chunked_attention = int((layer_idx+1) % 4 != 0)
        self.feed_forward = Llama4TextMoe(config)
        self.input_layernorm = Llama4TextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Llama4TextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    
    def forward(
            self,
            hidden_states,
            attention_mask=None,
            chunk_causal_mask=None,
            past_key_value=None,
            cache_position=None,
            position_embeddings=None
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        
        if self.use_chunked_attention and chunk_causal_mask is not None:
            attention_mask = chunk_causal_mask
        
        attention_states = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            cache_position=cache_position
        )

        

        hidden_states = residual + attention_states

        residual = hidden_states
        
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.feed_forward(hidden_states)
        hidden_states = residual + hidden_states.view(residual.shape)

        return hidden_states

class Llama4TextModel(nn.Module):
    def __init__(self, config):
        super(Llama4TextModel, self).__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=self.padding_idx)

        self.layers = nn.ModuleList(
            [
                Llama4TextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.norm = Llama4TextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Llama4TextRotaryEmbedding(config)

    def forward(
            self,
            input_ids=None,
            input_embeds=None,
            attention_mask=None,
            position_ids=None,
            past_key_value=None,
            cache_position=None
    ):
        # import pdb; pdb.set_trace()
        if past_key_value is None:
            past_key_value = KVCache(self.config)

        if input_embeds is None:
            hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = input_embeds
        
        if cache_position is None:
            past_seen_tokens = past_key_value.get_seq_len()
            cache_position = torch.arange(past_seen_tokens, past_seen_tokens+hidden_states.shape[1], device=hidden_states.device)
        
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
        
        # Update our Causal Mask
        causal_mask, chunked_attention_mask = self.update_causal_mask(attention_mask, hidden_states, cache_position)

        freq_cis = self.rotary_emb(hidden_states, position_ids)
        
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                attention_mask,
                chunked_attention_mask if chunked_attention_mask is not None else causal_mask,
                past_key_value,
                cache_position,
                freq_cis
            )
        
        hidden_states = self.norm(hidden_states)
        return hidden_states, past_key_value
    
    def prepare_4d_causal_attention_mask_with_cache_position(
            self,
            attention_mask,
            sequence_length,
            cache_position,
            batch_size,
            dtype,
            device
    ):
        
        # Filled with very large negative numbers (similar to -infinity)
        causal_mask = torch.full(
            (sequence_length, sequence_length), fill_value=torch.finfo(dtype).min, dtype=dtype, device=device
        )

        if sequence_length != 1:
            causal_mask = torch.triu(causal_mask, diagonal=1)
        
        causal_mask *= torch.arange(sequence_length, device=device) > cache_position.to(device).reshape(-1, 1)
        
        # Causal mask right now is seq x seq, we need to add extra dimensions for batch and heads
        causal_mask = causal_mask[None, None, :, :].expand(batch_size, 1, -1, -1)
        
        if attention_mask is not None:
            causal_mask = causal_mask.clone()
            mask_length = attention_mask.shape[-1]
            padding_mask = causal_mask[:, :, :, :mask_length] + attention_mask[:, None, None, :].to(device)
            padding_mask = (padding_mask==0)
            causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(padding_mask, torch.finfo(dtype).min)

        return causal_mask

    def create_chunked_attention_mask(
            self,
            attention_chunk_size,
            start,
            end,
            device
    ):
        block_pos = torch.abs(
            (torch.arange(start, end).unsqueeze(0)//attention_chunk_size) -
            (torch.arange(start, end).unsqueeze(1)//attention_chunk_size)
        )
        tok_pos = torch.arange(start, end).unsqueeze(0) - torch.arange(start, end).unsqueeze(1)
        
        mask = (block_pos == 0) & (tok_pos <= 0)
        
        return mask.to(device)

    def update_causal_mask(
            self,
            attention_mask,
            input_tensor,
            cache_position
    ):
        seq_len = input_tensor.shape[1]
        attention_chunk_size = self.config.attention_chunk_size
        start_cache_pos = cache_position[0]

        condition1 = start_cache_pos >= attention_chunk_size
        condition2 = (start_cache_pos < attention_chunk_size) & (start_cache_pos + seq_len > attention_chunk_size)

        key_length = torch.where(
            condition1,
            attention_chunk_size + seq_len - 1,
            torch.where(condition2, start_cache_pos+seq_len, attention_chunk_size)
        )

        causal_mask = self.prepare_4d_causal_attention_mask_with_cache_position(
            attention_mask,
            sequence_length=seq_len,
            cache_position=cache_position,
            batch_size=input_tensor.shape[0],
            dtype=input_tensor.dtype,
            device=input_tensor.device
        )

        chunked_attention_mask = None
        if seq_len > self.config.attention_chunk_size:
            chunked_attention_mask = self.create_chunked_attention_mask(
                self.config.attention_chunk_size,
                start=start_cache_pos,
                end=start_cache_pos+key_length,
                device=input_tensor.device
            )
            chunked_attention_mask = chunked_attention_mask & attention_mask
            chunked_attention_mask = (
                chunked_attention_mask[None, None, :, :]
                .to(input_tensor.dtype)
                .masked_fill(chunked_attention_mask, torch.finfo(input_tensor.dtype).min)
            )
        
        return causal_mask, chunked_attention_mask


class Llama4ForCausalLLM(nn.Module):
    def __init__(self, config):
        super(Llama4ForCausalLLM, self).__init__()
        self.model = Llama4TextModel(config)
        self.vocab_size = config.vocab_size
        # Adding language modelling head at the top
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size)

    def forward(
            self,
            input_ids = None,
            input_embeds = None,
            attention_mask = None,
            position_ids = None,
            past_key_value = None
    ):
        outputs, past_key_value = self.model(
            input_ids,
            input_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value
        )
        
        logits = self.lm_head(outputs)
        return logits, past_key_value

class Llama4VisionMLP(nn.Module):
    def __init__(self, config):
        super(Llama4VisionMLP, self).__init__()
        self.config = config
        self.activation_fn = nn.GELU()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=True)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=True)

    def forward(self, hidden_states):
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.activation_fn(hidden_states)
        hidden_states = self.fc2(hidden_states)
        
        return hidden_states

class Llama4VisionMLP2(nn.Module):
    def __init__(self, in_features, out_features, config):
        super(Llama4VisionMLP2, self).__init__()

        self.config = config
        self.activation_fn = nn.GELU()
        self.fc1 = nn.Linear(in_features, out_features, bias=False)
        self.fc2 = nn.Linear(out_features, out_features, bias=False)
        self.dropout = nn.Dropout(config.projector_dropout)
    
    def forward(self, hidden_states):
        hidden_states = self.activation_fn(self.fc1(hidden_states))
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.activation_fn(self.fc2(hidden_states))
        return hidden_states

class Llama4MultimodalProjection(nn.Module):
    def __init__(self, vision_config, text_config):
        super(Llama4MultimodalProjection, self).__init__()

        self.linear_1 = nn.Linear(
            vision_config.projector_output_dim,
            text_config.hidden_size,
            bias=False
        )

    def forward(self, x):
        return self.linear_1(x)

class Llama4VisionPixelShuffle(nn.Module):
    def __init__(self, config):
        super(Llama4VisionPixelShuffle, self).__init__()
        # Ratio, how you are moving pixels from channel to spatial resolution

        self.pixel_shuffle_ratio = config.pixel_shuffle_ratio
        self.inner_dim = int(config.hidden_size//(self.pixel_shuffle_ratio**2))
        self.output_dim = config.projector_output_dim

        self.mlp = Llama4VisionMLP2(self.inner_dim, self.output_dim, config)

    def pixel_shuffle(self, x):
        
        batch_size, num_patches, embed_dim = x.shape
        patch_size = int(num_patches ** 0.5)

        x = x.reshape(batch_size, patch_size, patch_size, -1)
        
        batch_size, height, width, channels = x.shape
        x = x.reshape(batch_size, height, int(width*self.pixel_shuffle_ratio), int(channels/self.pixel_shuffle_ratio))
        
        x = x.transpose(1, 2)
        x = x.reshape(batch_size, int(width*self.pixel_shuffle_ratio), int(height*self.pixel_shuffle_ratio), int(channels/self.pixel_shuffle_ratio**2))
        
        x = x.permute(0, 2, 1, 3)
        x = x.reshape(batch_size, -1, x.shape[-1])
        
        return x
    
    def forward(self, x):
        
        shuffled = self.pixel_shuffle(x)
        proj = self.mlp(shuffled)
        return proj

class Llama4VisionRotaryEmbedding(nn.Module):
    def __init__(self, config):
        super(Llama4VisionRotaryEmbedding, self).__init__()
        index = config.image_size // config.patch_size
        image_index = torch.arange(index**2, dtype=torch.int32).reshape(index**2, 1)
        image_index = torch.cat([image_index, torch.tensor([-2]).reshape(-1, 1)], dim=0)
        
        x_coord = image_index % index
        y_coord = image_index // index
        
        freq_dim = config.hidden_size // config.num_attention_heads // 2

        rope_freq = 1.0 / (config.rope_theta ** (torch.arange(0, freq_dim, 2)[:(freq_dim//2)]/freq_dim))
        
        freqs_x = ((x_coord + 1)[...,None] * rope_freq[None, None, :]).repeat_interleave(2, dim=-1)
        freqs_y = ((y_coord + 1)[...,None] * rope_freq[None, None, :]).repeat_interleave(2, dim=-1)
        
        freqs = torch.cat([freqs_x, freqs_y], dim=-1)[..., ::2]
        freqs = freqs.masked_fill(image_index.reshape(-1, 1, 1) < 0, 0)
        
        self.freq_cis = torch.view_as_complex(torch.stack([torch.cos(freqs), torch.sin(freqs)], dim=-1))

    def forward(self, x):
        return self.freq_cis.to(x.device)

def vision_apply_rotary_emb(query, key, freq_cis):
    query_ = torch.view_as_complex(query.float().reshape(*query.shape[:-1], -1, 2))
    key_= torch.view_as_complex(key.float().reshape(*key.shape[:-1], -1, 2))

    freq_cis = freq_cis.unsqueeze(0)

    query_out = torch.view_as_real(query_ * freq_cis).flatten(3)
    key_out = torch.view_as_real(key_ * freq_cis).flatten(3)

    return query_out.type_as(query), key_out.type_as(key)

class Llama4VisionAttention(nn.Module):
    def __init__(self, config):
        super(Llama4VisionAttention, self).__init__()

        self.config = config
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_key_value_groups = 1
        self.attention_dropout = config.attention_dropout

        self.q_proj = nn.Linear(self.embed_dim, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.embed_dim, self.num_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.embed_dim, self.num_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.embed_dim, bias=True)
    
    def forward(
            self,
            hidden_states,
            freq_cis
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shapes = (*input_shape, -1, self.head_dim)
        query_states = self.q_proj(hidden_states).view(hidden_shapes)
        key_states = self.k_proj(hidden_states).view(hidden_shapes)
        value_states = self.v_proj(hidden_states).view(hidden_shapes)

        query_states, key_states = vision_apply_rotary_emb(query_states, key_states, freq_cis)

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        attn_output = F.scaled_dot_product_attention(query_states, key_states, value_states)
        
        attn_output = attn_output.transpose(1, 2).flatten(2)
        
        return attn_output

class Llama4VisionEncoderLayer(nn.Module):
    def __init__(self, config):
        super(Llama4VisionEncoderLayer, self).__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Llama4VisionAttention(config)
        self.mlp = Llama4VisionMLP(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size)

    def forward(self, hidden_states, freq_ci):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states, freq_ci
        )
        hidden_states = hidden_states + residual
        
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = hidden_states + residual

        return hidden_states
    
class Llama4VisionEncoder(nn.Module):
    def __init__(self, config):
        super(Llama4VisionEncoder, self).__init__()
        self.config = config
        self.layers = nn.ModuleList(
            [
                Llama4VisionEncoderLayer(config) for _ in range(config.num_hidden_layers)
            ]
        )
    
    def forward(self, hidden_states, freq_cis):
        for layer in self.layers:
            hidden_states = layer(hidden_states, freq_cis)
        return hidden_states

class Llama4UnfoldConvolution(nn.Module):
    def __init__(self, config):
        super(Llama4UnfoldConvolution, self).__init__()
        self.unfold = nn.Unfold(kernel_size=config.patch_size, stride=config.patch_size)
        
        self.linear = nn.Linear(config.num_channels*config.patch_size**2, config.hidden_size, bias=False)
    
    def forward(self, x):
        unfolded = self.unfold(x).transpose(-1, -2)

        x = self.linear(unfolded)
        return x    

class Llama4VisionModel(nn.Module):
    def __init__(self, config):
        super(Llama4VisionModel, self).__init__()
        self.num_patches = (config.image_size // config.patch_size)**2 + 1 # +1 for extra CLS token

        self.patch_embeddings = Llama4UnfoldConvolution(config)

        self.class_embeddings = nn.Parameter(torch.randn(config.hidden_size))

        self.positional_embedding_vlm = nn.Parameter(torch.randn(self.num_patches, config.hidden_size))

        self.rotary_embed = Llama4VisionRotaryEmbedding(config)

        # LayerNorm
        self.layernorm_pre = nn.LayerNorm(config.hidden_size)
        self.layernorm_post = nn.LayerNorm(config.hidden_size)

        # Encoders
        self.model = Llama4VisionEncoder(config)
        self.vision_adapter = Llama4VisionPixelShuffle(config)

    def forward(self, pixel_values):
        
        batch_size, num_channels, height, width = pixel_values.shape

        patch_embed = self.patch_embeddings(pixel_values)

        batch_size, num_patches, embed_dim = patch_embed.shape

        cls_token = self.class_embeddings.expand(batch_size, 1, embed_dim)

        hidden_states = torch.cat([patch_embed, cls_token], dim=1)

        num_patches += 1 # CLS token

        hidden_states = hidden_states + self.positional_embedding_vlm

        hidden_states = self.layernorm_pre(hidden_states)

        freqs = self.rotary_embed(hidden_states)

        output = self.model(hidden_states, freqs)

        output = self.layernorm_post(output)

        output = output[:, :-1]

        adapted = self.vision_adapter(output)

        return adapted

class Llama4ConditionalGeneration(nn.Module):
    def __init__(
            self,
            vision_config,
            text_config,
            boi_token_index=200080,
            eoi_token_index=200081,
            image_token_index=200092
    ):
        super(Llama4ConditionalGeneration, self).__init__()
        self.vision_model = Llama4VisionModel(vision_config)
        self.multi_modal_projector = Llama4MultimodalProjection(vision_config, text_config)
        self.language_model = Llama4ForCausalLLM(text_config)

        self.vocab_size = text_config.vocab_size
        self.pad_token_id = text_config.pad_token_id
        self.boi_token_index = boi_token_index
        self.eoi_token_index = eoi_token_index
        self.image_token_index = image_token_index
    
    def forward(
            self,
            input_ids,
            pixel_values=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None
    ):
        token_embeddings = self.language_model.model.embed_tokens(input_ids)
        
        # If we have a picture
        if pixel_values is not None:
            # (batch, num_image_patches, embed_dim)
            image_features = self.vision_model(pixel_values)
            text_embed_shape = token_embeddings.shape

            # Flattening of the image
            image_flat = image_features.reshape(-1, image_features.shape[-1])
            
            proj_image_flat = self.multi_modal_projector(image_flat)
            special_image_mask = (input_ids == self.image_token_index).unsqueeze(-1)
            final_mask = special_image_mask.to(token_embeddings.device)

            token_embeddings = token_embeddings.view(-1, token_embeddings.size(-1))
            
            final_mask_1d = final_mask.squeeze(-1).reshape(-1)
            
            num_tokens_to_fill = final_mask.sum()
            
            assert num_tokens_to_fill == proj_image_flat.shape[0]

            # tokens x emb_dim
            # tokens = (image1 tokens, text tokens, image2 tokens, text tokens, image3 tokens, text tokens, ...)

            expanded_mask = final_mask_1d.unsqueeze(-1).expand(-1, token_embeddings.shape[-1])
            
            # Lets us pass in a mask. Expanded mask identifies where do I want to copy and where not want to copy
            # copy proj_image_flat corresponding to expanded mask sequentially
            token_embeddings.masked_scatter_(expanded_mask, proj_image_flat)

            token_embeddings = token_embeddings.reshape(text_embed_shape)


        # Pass to language model
        outputs, past_key_values = self.language_model(
            input_embeds=token_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_values
        )
        
        return outputs, past_key_values

if __name__ == "__main__":
    text_config = Llama4TextConfig(hidden_size=768, 
                                   intermediate_size=768*4, 
                                   intermediate_size_mlp=768*4, 
                                   num_hidden_layers=2)
                                   
    vision_config = Llama4VisionConfig(image_size=448,
                                       patch_size=14, 
                                       num_hidden_layers=2)
    
    model = Llama4ConditionalGeneration(vision_config, text_config)

    input_ids = torch.randint(0,200000, size=(4,2048))   
    prepend_image_tokens = torch.tensor([200080] + [200092 for _ in range(256)] + [200081], dtype=torch.long).unsqueeze(0).expand(4,-1)
    input_ids = torch.cat([prepend_image_tokens, input_ids], dim=-1)
    
    pixel_values = torch.randn(4,3,448,448)
    
    ### Pass Initial input and Get Cached Key/Value ##
    outputs, cache = model(input_ids, pixel_values)

    ### Get your Next token Prediction ###
    print("First Token Prediction")
    pred_next_token = outputs[:, -1].argmax(axis=-1, keepdims=True)
    print(pred_next_token)

    # Pass in new tokens (and KV cache) to predict again the next token
    print("Second token prediction ...")
    outputs, cache = model(pred_next_token, past_key_values=cache)
    pred_next_token = outputs[:, -1].argmax(axis=-1, keepdims=True)
    print(pred_next_token)