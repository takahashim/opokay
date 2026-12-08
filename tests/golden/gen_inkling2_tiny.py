"""A tiny random Inkling 2 Mini (`inkling2_loop`) with HF transformers (main), its weights and the outputs to check opokay's.

Usage: python gen_inkling2_tiny.py OUT_DIR   (needs transformers main with inkling2_loop, torch)

Writes OUT_DIR/config.json, model.safetensors (the names of `Inkling2LoopForCausalLM`, f32) and golden.json: the ids,
each layer visit's output hidden state (in the order the visits run, the looped layers three times), the
final logits of every position. The sizes are small but every part is there: sliding and full layers, the
loop (3 passes over layers 2..5), blocks of 2 layers, dynamic convolutions, the relative bias past its extent,
the window shorter than the prompt, clipping that triggers, the log scale from position 8.
"""
import json, os, sys, torch
from transformers.models.inkling2_loop import configuration_inkling2_loop as C, modeling_inkling2_loop as M

out = sys.argv[1]
torch.manual_seed(0)
N_LAYERS = 8
cfg = C.Inkling2LoopTextConfig(
    vocab_size=512, unpadded_vocab_size=500, hidden_size=64, num_hidden_layers=N_LAYERS,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
    sliding_window_size=8, d_rel=4, rel_extent=16, log_scaling_n_floor=8, log_scaling_alpha=0.5,
    layer_types=["hybrid_sliding" if i % 2 == 0 else "hybrid" for i in range(N_LAYERS)],
    max_position_embeddings=256, rms_norm_eps=1e-6, conv_kernel_size=4, moe_intermediate_size=32,
    n_routed_experts=8, num_experts_per_tok=2, route_scale=8.0, qk_l2_clip_threshold=3.0, rel_l2_clip_threshold=1.0,
    n_layers_per_attn_res_block=2, mlp_gate_softcap=4.0, mlp_up_softcap=25.0, final_logit_softcapping=30.0,
    loop_layer_index_start=2, loop_layer_index_end=6, loop_num_passes=3, loop_gate_rank=8, eos_token_id=1,
)
m = M.Inkling2LoopForCausalLM(cfg).eval()
with torch.no_grad():
    for n, p in m.named_parameters():
        if n.endswith(".scale") or n.endswith("layernorm.weight") or n.endswith("norm.weight"):
            p.copy_(1 + 0.1 * torch.randn_like(p))
        elif "query" in n or n.endswith("proj") or "static_weight" in n:
            p.copy_(torch.randn_like(p) * 0.5)
        else:
            p.copy_(torch.randn_like(p) * (0.15 if p.dim() > 1 else 0.1))
    for n, b in m.named_buffers():
        if "e_score_correction_bias" in n:
            b.copy_(torch.randn_like(b) * 0.1)
os.makedirs(out, exist_ok=True)
from safetensors.torch import save_file
sd = {k: v.contiguous().clone() for k, v in m.state_dict().items()}
save_file(sd, out + "/model.safetensors", metadata={"format": "pt"})
json.dump({"architectures": ["Inkling2LoopForCausalLM"], "model_type": "inkling2_loop_text", **cfg.to_dict()}, open(out + "/config.json", "w"), indent=1)
ids = torch.randint(2, 500, (1, 40))
visits = []
hooks = [l.register_forward_hook(lambda mod, a, o: visits.append(o.detach().float().flatten().tolist())) for l in m.model.layers]
with torch.no_grad():
    r = m(ids)
json.dump({"ids": ids[0].tolist(), "visits": visits, "logits": r.logits[0].float().tolist()}, open(out + "/golden.json", "w"))
print(len(visits), "visits;", sum(p.numel() for p in m.parameters()), "parameters")
print([k for k in sd.keys()][:60])
print(r.logits.shape)
