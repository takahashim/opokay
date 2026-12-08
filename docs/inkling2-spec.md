# Inkling 2 Mini (`inkling2_loop`) の仕様メモ

2026-12-09 に、HF transformers の `modeling_inkling2_loop.py` (venv `~/.venvs/tfmain`、transformers の main)、
llama.cpp-new の `src/models/inkling2.cpp` / `inkling2-loop.cpp` / `conversion/inkling2.py` を読んで書いた。
**opokay の実装はこのメモの式に従い、HF の出力と照合する** (HISTORY 8.132 から)。

## 規模と配置

- Thinking Machines Lab の Inkling 2 Mini (2026-11-20、Apache 2.0)。マルチモーダルの MoE、物理 24 層、総 26.4B、活性約 3.4B。
- `thinkingmachines/Inkling-2-Mini` (HF、NVFP4 + MXFP8、約 19.5 GB、`mtp.safetensors` 0.64 GB は別) と
  `ggml-org/Inkling-2-Mini-GGUF` (`IQ4_NL` 17.63 GB、`Q8_0` 27.82 GB、`BF16` 52.23 GB、`NVFP4` 17.63 GB、`mmproj-*`、`imatrix.gguf`)。
- GGUF の型 (IQ4_NL のファイルのヘッダを範囲指定で読んだ): **エキスパート (`ffn_gate_up_exps`、`ffn_down_exps`) だけが IQ4_NL**。
  それ以外の行列 (埋め込み、出力、Q / K / V / O、ゲート、`attn_rel`、`attn_sink_proj`、K / V の動的畳み込みの射影) は **Q8_0**、
  小さいもの (ノルム、畳み込み、ルータ、クエリ、ループの制御) は F32。FP8 の型はない。つまり新しい型は IQ4_NL だけ。
- 設定 (`config.json`): hidden 2304、24 層、24 ヘッド / 8 KV ヘッド、head_dim 128、語彙 201,024 (埋め込みは 201,024 行、実際の語彙は 200,058)、
  `d_rel` 16、`rel_extent` 1024、窓 1024、`sconv_kernel_size` 4、`n_layers_per_attn_res_block` 6、128 エキスパート中 8、エキスパートの中間幅 1152、
  `route_scale` 8、ループ `core_start` 6、`core_end` 18、`num_passes` 3、`gate_rank` 64、`final_logit_softcapping` 30、
  `qk_l2_clip_threshold` 22.627417 (= 16√2)、`rel_l2_clip_threshold` 8、`log_scaling_n_floor` 8192、`alpha` 0.1。RoPE は使わない。
- 層の種類: `local_layer_ids` (0〜4、6〜10、12〜16、18〜22) が窓つき (`hybrid_sliding`)、5、11、17、23 が全文 (`hybrid`)。窓つきの層は 6 層のうち 5 つ。

## 1 層の計算 (`ip` = 物理層の番号、`il` = 訪問の番号)

隠れ状態 `h` と、ブロックの状態の列 `blocks` (6 層ごとの先頭で、その層の**入力**を積む) を持つ。

1. `inpSA = h`。**深さ方向の attention** (`attention_input`、`ip > 0` の層だけ): `[norm(blocks…), norm(h)]` を積んだ行列 `S` (各行を重みなしの RMSNorm、eps 1e-6)
   に対し、学習済みの query (窓つき: 1 本、全文: Q・K・V の 3 本、F32) で `softmax(S · q / √2304)` を取り、`S` の重み付き和を入力にする。
   窓つきの層は 3 つの入力が同じ、全文の層は Q・K・V 用に別々。`ip = 0` は `h` そのまま。
2. (ループの 2 回目以降) 各入力に **メッセージのゲート**: `gate = down([rmsnorm(x); rmsnorm(m)])` (2304×2 → 64)、
   `forget = tanh(Wf · gate)`、`gain = tanh(Wg · gate)`、`x' = (1 − forget) ⊙ x + gain ⊙ m`。Q・K・V・MoE の 4 本。
3. 入力ノルム (窓つき: `input_layernorm` 1 つ、全文: Q・K・V 別の `q/k/v_input_layernorm`、重みつき RMSNorm、eps 1e-6)。
4. **attention** (後述)。出力は `o_proj(attn ⊙ sigmoid(gate_proj(入力)))`、そのあと **畳み込み** (`post_attention_convolution`、カーネル 4、チャネルごと)。
5. 残差: `ip % 6 == 0` の層は、`blocks` に `inpSA` を積み、残差を足さない (`h = conv の出力` のまま、mlp の入力用に `blocks` へ `inpSA` が入る)。
   それ以外は `h = inpSA + conv の出力`。
6. **MoE の入力**: 深さ方向の attention (`mlp_input`、query 1 本、`[norm(blocks…), norm(h)]`)。ループの 2 回目以降は MoE のメッセージのゲート。
7. `post_attention_layernorm` → MoE (後述) → 畳み込み (`post_mlp_convolution`) → `h = h(手順 5 の値) + MoE の出力`。
8. 最後に `final_input` (query 1 本の深さ方向の attention、`blocks` と最終の `h`)、`norm` (重みつき RMSNorm)、`lm_head`、`30 · tanh(x / 30)`、先頭 200,058 だけ使う。

ブロックの状態は、HF では層の呼び出しのあとに `decoder_layer.is_block_boundary` なら **層の入力** を積む (層の中でも `mlp_input` 用に同じ値を使う)。

## ループ

- 物理層 0〜5 を 1 回、6〜17 を **3 回 (同じ重み、パスごとに別の KV と畳み込みの状態)**、18〜23 を 1 回。訪問は 48。
- どのパスも 6 層目の入力 (前奏の出力) から始め、`blocks` も前奏のものに戻す。1 回目のパスのあと、2 回目からは **メッセージ**を作る:
  `previous_blocks` = 1 回目のパスで積んだブロックのうち前奏の分と最初の 1 つを除いたもの (`blocks[num_pre + 1:]`)、`previous_h` = 前のパスの出力。
  `message_input` (物理層ごとに 4 本の query、F32) で `[norm(previous_blocks…), norm(previous_h)]` に深さ方向の attention をかけ、Q・K・V・MoE の 4 つのメッセージにする。
  メッセージは**前のパス**の `blocks` と出力から作る (3 回目のパスは 2 回目のパスのもの)。
- 前奏の重み (6 層目より前) と後奏の重みは 1 回だけ使う。

## attention

- Q: `x → Wq (3072)` → ヘッドごとに `scale` (24 × 128、F32) をかけて L2 クリップ (しきい値 22.627) 。全文の層は、さらに `τ = 1 + 0.1 · ln(max((pos + 1) / 8192, 1))` をかける。
- K: `x → Wk (1024)` → **畳み込み** → ヘッドごとに L2 クリップ (しきい値 22.627、scale なし)。V: `x → Wv` → 畳み込み → 重みなし RMSNorm (eps 1e-6)。
  畳み込みは 窓つきの層で **チャネルごとの静的な重み** (カーネル 4、`(h + conv) / √(4 + 1)`)、全文の層で **静的な重み + トークンごとの動的な重み** (K / V のヘッドごとに 4 本、
  入力から `weight_proj` (2304 → 8 × 4) で出す。`(h + conv) / √(2 · 4 + 1)`)。**ラグ 0 が現在のトークン**。
- 相対位置のバイアス: `R = linear(x)` (2304 → 24 × 16) をヘッドごとに `scale` (24 × 16) をかけて L2 クリップ (しきい値 8) (全文の層は τ もかける)。
  `bias[q, k] = R[q] · proj[:, d]` (`proj` は 16 × `rel_extent`、窓つきは 1024、全文も 1024)、`d = pos_q − pos_k`、`d` が [0, extent) の外ならバイアスは 0。
- **シンク**: `t = sink_proj(x)` (2304 → 24、クエリごと、ヘッドごと)。logit は `q·k/√128 + bias`、これに値が 0 の余分な logit `t` を足して softmax (確率のうち `t` の分は捨てる)。
- 出力ゲート: `attn ⊙ sigmoid(gate_proj(入力))` (入力は Q の入力) → `o_proj`。
- 窓つきの層は直近 1024 トークンだけ (`d < 1024`)。全文の層は全部のキー (バイアスは距離 1024 未満だけ)。
- **KV の量** (トークンあたり、f16 で K と V): 窓つき 1 層 4 KB。全文 4 層 × 3 パスの 12 訪問。窓つきも 3 パスのうち 2 つがループ内 (訪問ごとに別の KV)。

## 畳み込みの状態

`k_conv`、`v_conv`、`attn_post_conv`、`ffn_post_conv` の 4 つがカーネル 4 のチャネルごとの因果畳み込みで、各訪問が直前 3 トークンの入力を持つ。

## MoE

- ルータ (F32): `scores = sigmoid(Wr · x)`、選ぶのは `scores + e_score_correction_bias` の上位 8、重みは選んだ `scores` を `Σ + 1e-20` で割り、`route_scale` (8) をかける。共有エキスパートなし。
- エキスパート: `gate_up = W (2304 → 2 × 1152) · x`、`gate`、`up` に分け、`act = 4 · tanh(gate / 4) · sigmoid(gate) · 25 · tanh(up / 25)`、`down (1152 → 2304)`。出力は重みつき和 (F32 で足す)。
- (`mlp_gate_softcap` 4、`mlp_up_softcap` 25。sigmoid は**生の** gate に、ソフトキャップは線形の gate と up に。)

## 入力

- 埋め込み → 重みつき RMSNorm (eps 1e-6) してから最初の層へ (`embed_norm`)。

## 対象外 (いまのところ)

- 画像 (vision tower、`mmproj`)、MTP (3 層、`markov_head`)、可変ループ (`TML-d24-varloop-research`)。

## 検証の手順

1. HF の極小の乱数モデル (`tests/golden/gen_inkling2_tiny.py`、transformers main) の出力と、opokay の CPU 参照実装を 1e-6 台で照合する (Qwen4 と同じ作り方)。
2. 実物の GGUF (Q8_0 または IQ4_NL) の perplexity を llama.cpp-new (`~/git/llama.cpp-new`、Vulkan) と照合する。
3. GPU の各演算を CPU と照合する。
