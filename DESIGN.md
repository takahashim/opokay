# yaxen 設計メモ

yaxus (PLaMo 3 翻訳サーバ) のエンジンを引き継ぎ、汎用の LLM 推論エンジンにする。
最初の対象は `Qwen/Qwen3.8-27B` の Q4_K_M。yaxus の設計と計測の記録は
[docs/from-yaxus](docs/from-yaxus) にそのまま残してある (§番号は yaxus の DESIGN.md を指す)。

## 1. 実行マシン

yaxus と同じ。Ryzen 7 8745H / Radeon 780M、60 GiB (GPU と共有、GTT 上限 約 31 GiB)、
DDR5-5600 2 チャネル。GPU の読み出し実測上限は 82〜84 GB/s (yaxus 経緯 11.27)。
デコードは帯域律速なので、速さはほぼ「重み総バイト数 ÷ 帯域」で決まる。

## 2. 対象モデル

`Qwen/Qwen3.8-27B` (`model_type: qwen3_5`、GGUF の architecture は `qwen35`)。密なモデルで MoE ではない。
`config.json` と `model.safetensors.index.json` から確認した値:

| 項目 | 値 |
|---|---|
| 層数 | 64 (`linear_attention` 48 + `full_attention` 16。`full_attention_interval = 4`) |
| hidden_size / intermediate_size | 5120 / 17408 (SwiGLU、gate/up/down が別テンソル) |
| vocab_size | 248320 (`lm_head` は embedding と非共有) |
| full attention | Q 24 ヘッド、KV 4 ヘッド、head_dim 256、`attn_output_gate`、q_norm/k_norm |
| RoPE | `partial_rotary_factor 0.25` (256 次元のうち 64 次元)、theta 1e7、mrope (interleaved、section 11/11/10) |
| Gated DeltaNet | V 48 ヘッド、QK 16 ヘッド、ヘッド次元 128、`linear_conv_kernel_dim 4`、状態は f32 (`mamba_ssm_dtype`) |
| 付属 | 画像・動画の encoder (27 層)、MTP 層 1 つ |
| 最大長 | 262144 |

safetensors のテンソル名 (言語モデル側): 線形 attention 層は `linear_attn.{in_proj_qkv, in_proj_z,
in_proj_a, in_proj_b, conv1d, A_log, dt_bias, norm, out_proj}`、full attention 層は
`self_attn.{q_proj, k_proj, v_proj, o_proj, q_norm, k_norm}`。

GGUF 側のテンソル名と型、llama.cpp の変換器が行う変形 (V ヘッドの並べ替え、norm の +1 など) は
[docs/llama-cpp-baseline.md](docs/llama-cpp-baseline.md) に記録した。要点:

- `block_count` は 65 で、最後の `blk.64.*` は MTP 層 (`nextn.*`)。読み込みでは無視してよい。
- 線形 attention 層は `attn_qkv`、`attn_gate` (z)、`ssm_{alpha,beta,conv1d,a,dt.bias,norm,out}`、
  full attention 層は `attn_{q,k,v,output,q_norm,k_norm}`。FFN は両方に `ffn_{gate,up,down}`。
- V ヘッドは GGUF では tiled 順に並べ替え済み。safetensors (grouped 順) を直接読むなら同じ並べ替えが要る。
- **UD-Q4_K_M は IQ4_XS、IQ4_NL、IQ3_S が約 38%、Q5_K が約 32% を占める。** yaxen は IQ 系の型を
  読めず (`GgmlType` に無い)、Q5_K は読めるが GPU のカーネルが無く Q8 に変換される。
  Q4_K と Q6_K だけでできた `lmstudio-community/Qwen3.8-27B-GGUF` の Q4_K_M (15.65 GiB) なら、
  既存のカーネルだけで動く。方針は §5。

### 速度の見込み

Q4_K_M 約 15.4 GiB を 82 GB/s で読むと、デコードの上限は約 5 tok/s。llama.cpp (Vulkan) の実測は
デコード 4.53 tok/s、プリフィル (512 トークン) 86.6 tok/s (lmstudio-community の Q4_K_M)。これが yaxen の基準。線形 attention 層の状態は系列の長さによらず一定で、KV は 16 層分だけなので、
長いコンテキストでも KV は小さい。

## 3. yaxus から変えるところ

重い順。

1. **Gated DeltaNet 層。** 因果 conv1d (kernel 4) と、そのバッファ。q/k の L2 正規化。ゲート
   (`beta = sigmoid(b)`、`g = -exp(A_log) * softplus(a + dt_bias)`)。ヘッドごとの 128×128 状態を
   持つ delta rule の再帰更新。ゲート付き RMSNorm (`silu(z)`)。デコード (1 行) は単純。
   プリフィルは逐次だと遅いので、chunked 版 (WY 表現) の GPU カーネルが要る。CPU の基準実装にも
   同じものが要る。
2. **状態の管理 (§3.3、§3.4 の前提が崩れる)。** 再帰状態は位置で巻き戻せず、途中の位置でフォークも
   できない。プレフィックス再利用は状態のスナップショットを持つ形に、投機的デコードの
   `truncate` は「検証の前に保存して戻す」形に変える。
3. **attention。** head_dim 256、Q のゲート (`q_proj` の出力が 2 倍)、partial RoPE (64 次元)。
   `Backend::attention` が plamo3 の形 (qkv 融合の分割など) を前提にしているので、トレイトの
   切り方を見直す。mrope はテキストだけなら位置が 3 成分とも同じで、通常の RoPE と一致する。
4. **トークナイザとプロンプト。** 語彙 248k のバイトレベル BPE と、ChatML 系のチャットテンプレート
   (thinking の有無)。いまの `yaxen-tokenizer` は PLaMo 用。
5. **サンプリング。** yaxus は greedy 固定 (§10)。Qwen の thinking モードは greedy だと繰り返しに
   陥りやすいので、温度・top-p などのサンプリングが要る。
6. **メモリ。** 埋め込み表 248320×5120 は bf16 で約 2.5 GB で、wgpu の 1 バッファ上限
   (2047 MiB) を超える。GGUF の埋め込みが Q4_K なら既存の `embed_q4k` の経路で足りるはず。
   テンソルの型を確認する。
7. **対象外 (当面)。** 画像・動画 (mmproj)、MTP 層。

## 4. 進め方

1. (済) llama.cpp (Vulkan) で Q4_K_M を動かし、速度と出力を記録した ([docs/llama-cpp-baseline.md](docs/llama-cpp-baseline.md))。
2. 開発は同じ `qwen35` の小さいモデル (Qwen3.5-0.8B / 2B) で行う。27B の HF 参照実装は
   bf16 で約 55 GB あり、この RAM では動かせない。小さいモデルなら HF の logits と突き合わせられる。
3. 順番: (a) CPU バックエンドで GGUF 読み込み、DeltaNet、attention の変更 → (b) HF との
   logits 一致 → (c) トークナイザ、チャットテンプレート、サンプリング → (d) GPU カーネル
   (デコード、次にプリフィルの chunked 版) → (e) 27B、状態のスナップショット (再利用・投機)。
4. yaxus の PLaMo 3 の経路は、回帰テストとして最後まで通す。

## 5. 未決

- 量子化型の扱い: `lmstudio-community` の Q4_K_M (Q4_K + Q6_K) で進める。UD (unsloth) との差は PPL で約 2%
  (docs/llama-cpp-baseline.md)。この差のために IQ4_XS と Q5_K の読み込みとカーネルを足すかは、動いてから判断する (§2)。
- 用途 (翻訳の後処理か、汎用チャットか) と、サーバ API の形。
- yaxus との共通部分 (GGUF、量子化、デバイス層) を共有クレートに切り出すか。形が固まってから決める。
- GitHub への公開と、リポジトリの名前空間。
