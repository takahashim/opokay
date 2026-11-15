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
   (thinking の有無)。いまの `yaxen-tokenizer` は PLaMo 用。(済、§7)
5. **サンプリング。** yaxus は greedy 固定 (§10)。Qwen の thinking モードは greedy だと繰り返しに
   陥りやすいので、温度・top-p などのサンプリングが要る。(済、§7)
6. **メモリ。** 埋め込み表 248320×5120 は bf16 で約 2.5 GB で、wgpu の 1 バッファ上限
   (2047 MiB) を超える。GGUF の埋め込みが Q4_K なら既存の `embed_q4k` の経路で足りるはず。
   テンソルの型を確認する。
7. **対象外 (当面)。** 画像・動画 (mmproj)、MTP 層。

## 4. 進め方

1. (済) llama.cpp (Vulkan) で Q4_K_M を動かし、速度と出力を記録した ([docs/llama-cpp-baseline.md](docs/llama-cpp-baseline.md))。
2. 開発は同じ `qwen35` の小さいモデル (Qwen3.5-0.8B / 2B) で行う。27B の HF 参照実装は
   bf16 で約 55 GB あり、この RAM では動かせない。小さいモデルなら HF の logits と突き合わせられる。
3. 順番: (a) CPU バックエンドで GGUF 読み込み、DeltaNet、attention の変更 (済、§6) → (b) HF との
   logits 一致 (済、§6) → (c) トークナイザ、チャットテンプレート、サンプリング (済、§7) → (d) GPU カーネル
   (デコード、次にプリフィルの chunked 版) → (e) 27B、状態のスナップショット (再利用・投機)。
4. yaxus の PLaMo 3 の経路は、回帰テストとして最後まで通す。

## 5. 未決

- 量子化型の扱い: `lmstudio-community` の Q4_K_M (Q4_K + Q6_K) で進める。UD (unsloth) との差は PPL で約 2%
  (docs/llama-cpp-baseline.md)。この差のために IQ4_XS と Q5_K の読み込みとカーネルを足すかは、動いてから判断する (§2)。
- 用途 (翻訳の後処理か、汎用チャットか) と、サーバ API の形。
- yaxus との共通部分 (GGUF、量子化、デバイス層) を共有クレートに切り出すか。形が固まってから決める。
- GitHub への公開と、リポジトリの名前空間。

## 6. CPU 参照実装 (`yaxen-qwen35`)

`Backend` トレイトの `attention` が PLaMo 3 の構造とページ式 KV に結びついており、DeltaNet には系列ごとの
再帰状態が要るがトレイトにはその置き場が無い。そこで、トレイトに演算を足す前に、`Backend` を使わない
単独の f32 CPU 実装を作った (`crates/yaxen-qwen35`、`src` で約 820 行)。GPU の段階でこれを基準にし、
必要な演算とトレイトの形はそのときに決める。

**検証 (すべて `cargo test --release -p yaxen-qwen35 -- --ignored`)。**

| モデル | 形式 | 結果 |
|---|---|---|
| Qwen3.5-0.8B | safetensors (bf16) | 隠れ状態の相対誤差 < 2e-6、上位 20 logits の絶対誤差 < 2e-5、全位置の argmax と greedy 32 トークンが 4 ケースとも一致 |
| Qwen3.5-0.8B | GGUF BF16 | 同上 (テンソル名、norm の +1、`ssm_a`、conv の配置を含む) |
| Qwen3.5-4B (K 16 / V 32) | safetensors (bf16) | 同上 (grouped 順) |
| Qwen3.5-4B | GGUF Q8_0 | 隠れ状態 約 3e-3、最後の位置の argmax は 4 ケースとも一致、全位置では 97〜100% 一致 (Q8_0 の誤差の範囲) |

- 系列を 1 回で流しても、1・100・残りに分けて流しても、logits はビット単位で同じ (`pieces_equal_whole`)。
  状態 (conv の窓、再帰行列、KV) の引き継ぎとデコード (1 トークンずつ) が正しい。
- **V ヘッドの順序の証拠** (`gguf_value_heads_are_tiled`): 4B の GGUF を tiled で読むと上位 20 logits の最大誤差は
  7.9e-2、grouped で読むと 15.5 (約 200 倍)。GGUF は tiled、safetensors は grouped で、実装は
  `Config::key_head` の対応だけで切り替える (重みの並べ替えはしない)。

**確認できた計算式 (HF の `modeling_qwen3_5.py` と一致)。** GPU 実装の仕様として使う。

- RMSNorm は `x / sqrt(mean(x²) + eps) * (1 + w)`。ただし DeltaNet 内のゲート付き RMSNorm
  (`linear_attn.norm`、重みは f32) は `w` をそのまま使い、`silu(z)` を掛ける。
- full attention の `q_proj` の出力は、ヘッドごとに `[q (head_dim), gate (head_dim)]` の並び
  (前半が全ヘッドの q、ではない)。`q_norm` と `k_norm` はヘッドごと。RoPE は各ヘッドの先頭 `rotary_dim` (=64) 次元に
  half-split (`i` と `i + 32` の対) で掛ける。出力は `sigmoid(gate)` を掛けてから `o_proj`。
- DeltaNet: `qkv = in_proj_qkv(x)` を q、k、v の順に分け (`key_dim`、`key_dim`、`value_dim`)、q、k、v を連結した
  チャネルに kernel 4 の depthwise 因果 conv (バイアスなし) と SiLU。q と k は L2 正規化 (eps 1e-6)、q は
  さらに `1/sqrt(k_head_dim)`。`beta = sigmoid(b)`、`g = -exp(A_log) * softplus(a + dt_bias)`。
  状態 `S[k_dim, v_dim]` に対し `S *= exp(g); delta = (v - Sᵀk) * beta; S += k deltaᵀ; o = Sᵀq`。
- 状態の大きさ: DeltaNet 層あたり、conv が `conv_dim × (kernel - 1)`、再帰が `v_heads × k_dim × v_dim` (f32)。
  27B で 48 層 × (10240×3 + 48×128×128) × 4 B ≒ 160 MB。
- 隠れ状態の列は HF の `hidden_states` と同じ並び (埋め込みの出力、各層の出力、最後は最終 norm の出力)。

**未実装・制限。**

- 重みは bf16 (mmap から借用)。それ以外 (GGUF の Q8_0 など) は f32 に展開するので、27B の量子化 GGUF は
  この実装では動かせない (f32 で 100 GB を超える)。27B は GPU 実装の段階で扱う。
- 速さは考えていない。`examples/timing.rs` の実測 (Ryzen 7 8745H、f32 の CPU、bf16 の重みを借用): 0.8B は
  プリフィル 256 トークンで 177 tok/s、デコード 27 tok/s。4B は 28 tok/s、6 tok/s (bf16 8.4 GB を 166 ms で読むので
  メモリ帯域は約 50 GB/s)。
- トークナイザ、チャットテンプレート、サンプリングは未着手 (§3 の 4、5)。入力はトークン ID。
- DeltaNet のプリフィルは 1 トークンずつの再帰。chunked 版 (WY 表現) は GPU の段階で作る。

## 7. トークナイザ、チャットテンプレート、サンプリング (`yaxen-qwen35`)

文字列からトークン ID、ID から文字列までを、HF に頼らず Rust だけで行う。`examples/chat.rs` が全部をつなぐ
(`cargo run --release -p yaxen-qwen35 --example chat -- MODEL [PROMPT]`。小さいモデル向けの CPU 版)。

- **トークナイザ** (`tokenizer.rs`): HF の `tokenizer.json` と GGUF 内蔵の語彙 (`tokenizer.ggml.*`、`gpt2` + `qwen35`)
  のどちらからでも作れる。手順は、追加トークン (`<|im_start|>`、`<think>` など 33 個) を最左最長で切り出す →
  残りを NFC に正規化 → 正規表現で分割 (`tokenizer.json` と同じ式、`fancy-regex`) → GPT-2 のバイト表で
  文字にして BPE (最小ランク、同順位は左) でマージ。復号はバイトに戻して UTF-8 (不正は U+FFFD)。
  `StreamDecoder` は、複数トークンにまたがる文字の途中を出さずに待つ。
- **検証:** 36 個のテキスト (空、空白の並び、改行、数字、省略形、絵文字、結合文字、全角、特殊トークンを含む文など) の
  ID と復号が HF の 3.8 と 3.5 のトークナイザ、および GGUF 内蔵のものと一致する (`tests/tokenizer.rs`)。
  さらにランダムな Unicode 40,000 件と実ファイル 372 断片で不一致 0 (`fuzz_tokenizer_qwen35.py`)。
  **例外:** U+05C8、U+05C9。HF の `tokenizers` より新しい Unicode で割り当てられた結合文字で、
  yaxen の `unicode-normalization` (Unicode 18) は結合文字の後でこれを並べ替え、HF は並べ替えない。
  実用上は現れない文字なので、新しい Unicode に従う。
- **チャットテンプレート** (`chat.rs`): Qwen3.8-27B の `chat_template.jinja` を手で移した。system、user、assistant
  (推論 `reasoning_content` つき) に対応し、`enable_thinking`、`reasoning_effort` (xhigh、medium、low)、
  `preserve_thinking`、`add_generation_prompt` を扱う。16 の会話で HF の出力と文字列で一致する。
  **未対応:** ツール定義とツール呼び出し、画像・動画。
- **サンプラー** (`sampler.rs`): 繰り返しペナルティ、presence ペナルティ、温度、top-k、top-p、min-p。既定は
  Qwen3.8 の `generation_config.json` (温度 1.0、top-k 20、top-p 0.95)。温度 0 は greedy。乱数は seed
  で決まるので、実行は再現する。
- 動作確認: 4B で「東京の特徴を三つ」に自然な日本語で答える。0.8B で thinking を有効にすると、テンプレートの
  「Reasoning effort is set to xhigh」を読んで考え始める。GGUF 内蔵のトークナイザだけでも複数ターンの会話ができる。

