import json, os, sys, torch
from transformers import AutoConfig
from transformers.models.qwen4_moe import configuration_qwen4_moe as C, modeling_qwen4_moe as M
out = sys.argv[1]
torch.manual_seed(0)
cfg = C.Qwen4MoeTextConfig(
    vocab_size=512, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
    head_dim=32, linear_conv_kernel_dim=4, linear_key_head_dim=int(os.environ.get("LIN_DIM", 16)), linear_value_head_dim=int(os.environ.get("LIN_DIM", 16)),
    linear_num_key_heads=2, linear_num_value_heads=4, moe_intermediate_size=32, shared_expert_intermediate_size=32,
    num_experts_per_tok=2, num_experts=8, hc_count=4, hc_lowrank=int(os.environ.get("HC_LOW", 16)), ple_layer_ids=[2], ple_embed_dim=32,
    ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=1000,
    make_ngram_vocab_size_divisible_by=16, seed=1234, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16,
    indexer_budget=8, indexer_compress_ratio=4, output_gate_type="sigmoid", eos_token_id=1, bos_token_id=1,
    rope_parameters={"rope_type":"default","rope_theta":10000000.0,"partial_rotary_factor":0.25,"mrope_section":[1,1,2],"mrope_interleaved":True},
    max_position_embeddings=256, tie_word_embeddings=False, norm_topk_prob=True,
)
m = M.Qwen4MoeForCausalLM(cfg).eval()
with torch.no_grad():
    for n, p in m.named_parameters():
        if p.dim() == 1 and p.numel() > 1 and 'norm' in n: p.copy_(torch.randn_like(p) * 0.1)
        elif 'A_log' in n or 'dt_bias' in n: pass
        else: p.copy_(torch.randn_like(p) * (0.15 if p.dim() > 1 else 0.1))
# SNAP=1: every matrix whose rows are blocks of 32 takes values the GPU's Q8 keeps exactly (blocks of 32
# int8 values with an f16 scale, max|w| / 127), and the routers' and the embeddings' bf16 ones, so that the
# GPU's weights are the f32 reference's own (tests/qwen4_vs_cpu.rs)
if os.environ.get("SNAP"):
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "embed_tokens" in n or n.endswith("mlp.gate.weight"):
                p.copy_(p.to(torch.bfloat16).float())
            elif p.dim() >= 2 and p.shape[-1] % 32 == 0:
                b = p.reshape(-1, 32)
                sc = (b.abs().amax(1, keepdim=True) / 127).to(torch.float16).float()
                q = torch.where(sc > 0, (b / sc.clamp_min(1e-30)).round().clamp(-127, 127), torch.zeros_like(b))
                p.copy_((q * sc).reshape(p.shape))
# written by hand, with the names and shapes of the real checkpoint (`save_pretrained` splits the
# experts into one tensor each): the language model under `model.language_model.`, the experts fused,
# the n-gram table in one piece (the real one is 128 shards)
import os
from safetensors.torch import save_file
os.makedirs(out, exist_ok=True)
sd = {}
for k, v in m.state_dict().items():
    k = k if k.startswith("lm_head") else k.replace("model.", "model.language_model.", 1)
    sd[k] = v.contiguous().clone()
save_file(sd, out + "/model.safetensors", metadata={"format": "pt"})
td = cfg.to_dict()
td["layer_types"] = ["full_attention" if t == "indexed_attention" else t for t in td["layer_types"]]
json.dump({"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe", "tie_word_embeddings": False, "text_config": td}, open(out + "/config.json", "w"), indent=1)
ids = torch.randint(2, 512, (1, 40))
ids[0, 17] = 1  # an eos in the middle (the n-gram context restarts there)
layer_out = []
hooks = [l.register_forward_hook(lambda mod, a, o: layer_out.append(o.detach().float().flatten().tolist())) for l in m.model.layers]
with torch.no_grad():
    r = m(ids)
json.dump({"ids": ids[0].tolist(), "layers": layer_out, "logits": r.logits[0].float().tolist()}, open(out + "/golden.json", "w"))
print(cfg.layer_types, [p for p in m.state_dict().keys()][:40], sum(p.numel() for p in m.parameters()))
