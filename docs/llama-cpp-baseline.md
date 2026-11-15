# llama.cpp での基準 (Qwen3.8-27B)

yaxen の実装前に、llama.cpp で同じモデルを動かして取った値。2026-11-15、この 1 台で測定。

## 環境

- llama.cpp: `7d7f028` (2026-11-08)、`-DGGML_VULKAN=ON -DGGML_NATIVE=ON`、Release。
  チェックアウトは `~/git/llama.cpp`、ビルドは `build-vulkan/`。
- デバイス: Radeon 780M (RADV PHOENIX)、`uma: 1`、`fp16: 1`、`int dot: 0`、`matrix cores: KHR_coopmat`、warp size 64。
- モデル: `unsloth/Qwen3.8-27B-GGUF` の `Qwen3.8-27B-UD-Q4_K_M.gguf` (15.42 GiB、16,564,259,744 バイト)。

## 速度 (`llama-bench -ngl 99 -p 512 -n 64 -r 2`)

| テスト | tok/s |
|---|---|
| pp512 (プリフィル) | 95.14 |
| tg64 (デコード) | 4.72 |

`llama-cli` で 128 トークンを生成したときの表示は、プロンプト 15.7 tok/s (短いので参考値)、生成 4.7 tok/s。
デコードは「重み 15.4 GiB ÷ 帯域」の見積もり (上限 約 5 tok/s) とほぼ一致した。yaxen が
超える目標は、同じ重みでデコード 4.7 tok/s、プリフィル 95 tok/s。

## 出力の確認

`-st --reasoning off --temp 0 --seed 1`、プロンプト「東京の特徴を三つ、簡潔に挙げてください。」で、
番号付きの 3 項目が自然な日本語で出た。yaxen の最初の一致確認は、同じ形式のプロンプトの greedy 出力と、
小さい Qwen3.5 での HF の logits で行う。

## GGUF の中身 (UD-Q4_K_M)

- `general.architecture = qwen35`、`block_count = 65` (64 層 + MTP の 1 層 `blk.64.*`、テンソル名は `nextn.*`)、866 テンソル。
- `qwen35.ssm.*`: `conv_kernel 4`、`state_size 128`、`group_count 16`、`time_step_rank 48`、`inner_size 6144`。
- `qwen35.rope.dimension_count 64`、`rope.dimension_sections [11, 11, 10, 0]`、`rope.freq_base 1e7`、`full_attention_interval 4`。
- トークナイザ: `tokenizer.ggml.model = gpt2`、`tokenizer.ggml.pre = qwen35`。

テンソル (形は GGUF の `[入力, 出力]` の順):

| 層 | テンソル |
|---|---|
| 共通 | `token_embd.weight` Q4_K `[5120, 248320]`、`output.weight` Q6_K、`output_norm.weight` F32 |
| 線形 attention (`blk.0` など) | `attn_norm`、`attn_qkv` `[5120, 10240]` (q 2048 + k 2048 + v 6144)、`attn_gate` `[5120, 6144]` (z)、`ssm_alpha`/`ssm_beta` `[5120, 48]`、`ssm_conv1d` F32 `[4, 10240]`、`ssm_a` F32 `[48]`、`ssm_dt.bias` F32 `[48]`、`ssm_norm` F32 `[128]`、`ssm_out` `[6144, 5120]`、`post_attention_norm`、`ffn_{gate,up,down}` |
| full attention (`blk.3` など) | `attn_norm`、`attn_q` `[5120, 12288]` (Q 24×256 とゲート 24×256)、`attn_k`/`attn_v` `[5120, 1024]`、`attn_q_norm`/`attn_k_norm` F32 `[256]`、`attn_output` `[6144, 5120]`、`post_attention_norm`、`ffn_*` |

### 量子化型の内訳 (UD-Q4_K_M)

| 型 | テンソル数 | 容量 |
|---|---|---|
| IQ4_XS | 142 | 5.30 GiB |
| Q5_K | 142 | 4.87 GiB |
| Q4_K | 74 | 2.93 GiB |
| Q6_K | 28 | 1.68 GiB |
| IQ4_NL | 9 | 0.40 GiB |
| Q8_0 | 107 | 0.08 GiB |
| Q3_K | 2 | 0.07 GiB |
| IQ3_S | 2 | 0.07 GiB |
| F32 | 360 | 0.01 GiB |

**問題:** yaxus から引き継いだ重みの形式は Q8_0、Q4_0、Q6_K、Q4_K、Q3_K、Q2_K だけで、ほかの型は
Q8 に変換して読む。この GGUF は約 10.6 GiB (69%) が IQ4_XS・Q5_K・IQ4_NL・IQ3_S なので、
そのまま読むと約 25 GiB に膨らみ、デコードも 3 tok/s 前後に落ちると見込まれる (未測定)。
対処は、(a) IQ4_XS、Q5_K などのカーネルを足す、(b) Q4_K と Q6_K だけの普通の Q4_K_M を
使う (`llama-quantize` で bf16 から作る場合は約 55 GB の元重みが要る)、のどちらか。

## llama.cpp の変換器 (`conversion/qwen.py`) が HF の重みに行う変形

yaxen が safetensors を読むなら同じ変形が、GGUF を読むなら「変形済み」の前提が要る。

- `A_log` → `ssm_a = -exp(A_log)`。`dt_bias` → `ssm_dt.bias`。`conv1d.weight` は squeeze して `[4, 10240]`。
- `linear_attn.norm.weight` 以外の `*norm.weight` には **+1** が足されている (RMSNorm は `(1 + w) * x` の形)。
  q_norm、k_norm、`input_layernorm`、`post_attention_layernorm`、最終 norm が対象。
  yaxus が llama.cpp の変換器の足したオフセットを読み込み時に引き戻すのと同じ種類の処理。
- **V ヘッドの並べ替え** (`linear_num_key_heads != linear_num_value_heads` のとき。ここでは 16 と 48、比 3):
  HF は V ヘッドを K ヘッドごとにまとめた順 (grouped、`[G0_v0, G0_v1, G0_v2, G1_v0, ...]`) で持つ。
  GGUF は tiled 順 (`[G0_v0, G1_v0, ..., G0_v1, ...]`) に並べ替えてある。対象は
  `in_proj_qkv` の V 行、`in_proj_z` の行、`in_proj_a`/`in_proj_b` の行、`A_log`、`dt_bias`、
  `conv1d` の V チャネル、`out_proj` の列。GGUF では V ヘッド `h` が K ヘッド `h % 16` に対応し、
  safetensors では `h // 3` に対応する。
- mrope: `rope.dimension_sections [11, 11, 10, 0]`。テキストだけなら位置が 3 成分とも同じで、通常の RoPE と一致する。
