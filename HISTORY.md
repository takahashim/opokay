# opokay 開発の経緯

設計と実装の記録を、書いた順に残したもの。現在の設計は [DESIGN.md](DESIGN.md) にある。

- 節番号は、もとの設計メモ (DESIGN.md、2026-11-15 作成) のままにしている。本文中の「§8.12」「§8.1 の 2」などの参照は、
  このファイルの節を指す。§1 と §2 も書いた時点の記述として残す (今の前提は DESIGN.md §1)。
- 各節は書いた時点の記述で、後から書き換えない。後の節で方針や結果が変わったものは、その節に書いてある (たとえば §2 と
  §8.14 の「Q5_K は Q8 に変換する」は §8.17 で、§8.1 の attention の形は §8.12 と §8.19 で変わった)。
- yaxus の記録は [docs/from-yaxus](docs/from-yaxus) にある (そこでの「11.20」などは yaxus の HISTORY.md の節)。
- 新しい記録は末尾に 8.20 から足す。
- 8.68 までは旧名 yaxen で書いている (2026-11-20 に opokay に改名、8.69)。crate は `yaxen-model` が `opokay-core`、
  `yaxen-qwen35` が `opokay-model`、`yaxen-backend-gpu` が `opokay-gpu`、`yaxen` が `opokay`、環境変数は `YAXEN_*` が `OPOKAY_*`。

---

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
   プリフィルも逐次の再帰カーネルで足りることを測って確かめた (§8.1 の 2)。chunked 版 (WY 表現) は作らない。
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
   (§8) → (e) 27B、状態のスナップショット (再利用・投機)。
4. PLaMo 3 の経路は当面は保守しない (§8.9 の決定)。共有のカーネルや `Backend` を qwen35 のために変えてよく、
   PLaMo のテストが壊れても直さない。邪魔になったコードは消す。PLaMo は yaxus に残っている。

## 5. 未決

- 量子化型の扱い: `lmstudio-community` の Q4_K_M (Q4_K + Q6_K) で進める。UD (unsloth) との差は PPL で約 2%
  (docs/llama-cpp-baseline.md)。この差のために IQ4_XS と Q5_K の読み込みとカーネルを足すかは、動いてから判断する (§2)。
- 用途は汎用チャット (§8.9 の決定)。サーバ API の形は指定なし。P3 の CLI の後に決める。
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
- DeltaNet のプリフィルは 1 トークンずつの再帰。GPU も同じ逐次の形にする (§8.1 の 2)。

**`QwenOps` への組み替え (2026-11-15)。** forward は `Model<B: QwenOps>` (`model.rs`) になり、上の計算は
`Cpu` (`cpu.rs`) が `QwenOps` として持つ。KV はページ式 (`yaxen_model::KvCache`、GPU と同じ)、DeltaNet の状態は
スロットに置く。組み替えの前後で、logits (全位置)、各層の隠れ状態、ページ境界をまたぐ分割、greedy のビットが
0.8B (safetensors) と 4B (GGUF Q8_0) で一致した (`examples/bits.rs` のダイジェスト)。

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

## 8. GPU 実装の設計案

§6 の CPU 参照実装を基準に、27B の Q4_K_M を 780M で動かすための設計。数字のうち「見積もり」と書いたものは測っていない。

### 8.1 要点

1. **トレイトは qwen35 用に新しく作る。** yaxus の `yaxen_model::Backend` は PLaMo 3 の層 (qkv 融合、サンドイッチ norm、SWA)
   の形をしていた。PLaMo の経路は消した (§8.10) ので、`yaxen-qwen35` に qwen35 用のトレイト `QwenOps` を定義し、
   `yaxen-backend-gpu` がそれを実装する。行列積、RMSNorm、埋め込み、argmax などのカーネルは `GpuBackend` の固有メソッドとして残っている。
2. **DeltaNet のプリフィルは逐次の再帰カーネルで足りる (実測、2026-11-15)。** chunked 版 (WY 表現) は作らない。
   `crates/yaxen-backend-gpu/examples/deltanet_recurrence.rs` で、27B の形 (V 48 / K 16) の再帰だけを測った
   (V ヘッドごとに 1 ワークグループ、256 スレッド、状態はレジスタ)。CPU の式との相対誤差は 5e-7。
   1 層の時間は 1 トークンで 0.09 ms、512 トークンで 3.5 ms (1 ステップ 6.8 µs)。
   64 層の 27B に当てはめると、512 トークンのプリフィルで 48 層 × 3.5 ms ≒ 0.17 s (llama.cpp のプリフィル約 5.9 s の約 3%)、
   デコードで 1 トークン 4.2 ms (約 220 ms の約 2%。状態 3 MB/層 の読み書きで、これより縮まない)。
   - 見積もり (1 ステップ 1 µs) より 7 倍遅い。理由は 2 つ。(a) 1 層の状態 3 MB が 780M のレジスタファイル
     (仕様からの計算で 12 CU × 2 SIMD × 128 KB、約 3 MB) と同じ大きさで、48 ワークグループが同時に常駐できない (RADV の表示で SIMD あたり 4 wave)。
     ヘッド数を 4、16、48、96 にすると 1 ステップは 1.8、3.7、7.9、15.7 µs (`vec4` 化の前) で、16 を超えるとほぼ比例する。
     (b) 1 ステップに 4 回の `workgroupBarrier` と、読み込みの待ち。
   - **WGSL の落とし穴:** レジスタ配列 (`var st: array<f32, 64>`) をループ変数で引くと、Mesa は 1 回の参照を
     64 個の比較と選択の連鎖にする (スクラッチには出ないので、統計では気づかない)。ループを Rust 側で展開して添字を定数にすると、
     44 µs が 7.9 µs になった。k と q を LDS から `vec4` で読むと 6.8 µs。wgpu のループ回数チェックの有無は効かない
     (外すと 44 µs が 59 µs になった)。ISA は `RADV_DEBUG=shaders,shaderstats` で見られる。
3. **状態は「KV のページ」と「DeltaNet の状態スロット」の 2 種類。** KV は今のページ式のまま、どの位置でも
   フォーク・切り詰めができる。DeltaNet の状態 (1 系列 157 MB) はスロット単位で持ち、プレフィックス再利用は
   決まった位置 (プロンプトの終わりと、生成の終わり) のスナップショットからだけ行う。
4. **投機の巻き戻しは「更新ログ」で行う。** delta rule の 1 トークンの更新は rank-1 (`S ← e^g S + k δᵀ`) なので、
   検証パスでは状態を書き換えずに各行の `(k, δ, e^g)` を記録し、採用した n 行分だけ後から適用する。
   状態のコピーは要らず、ログは 1 トークンあたり約 2.4 MB。
5. **エンジンは qwen35 用に新しく作る。** yaxus の `Engine` は greedy 固定で、PLaMo の `Model` と KV の前提に
   結びついている。サンプリング、停止トークン、状態スロットを持つ小さなスケジューラから始め、
   複数系列のバッチと投機は後の段階で足す。

### 8.2 クレートとトレイト

```
yaxen-model        GGUF・safetensors・量子化・KV のページ管理
yaxen-qwen35       Config、CPU 参照、トークナイザ、テンプレート、サンプラー
                   + QwenOps トレイト、Model<B: QwenOps> (CPU 参照とは別の、バックエンド汎用の forward)
                   + 状態スロット、スケジューラ
yaxen-backend-gpu  カーネルと GpuBackend の固有メソッド、それを使う QwenOps の実装。yaxen-qwen35 に依存する
```

`QwenOps` の演算 (行優先 `[rows, cols]` の f32 活性、1 パスは複数系列の行を含んでよい):

| 演算 | 内容 | GPU |
|---|---|---|
| `embed`、`rmsnorm` (offset 1)、`matmul`、`matmul_glu`、`select_rows`、`argmax_rows`、`to_host` | 既存と同じ | 既存のカーネル |
| `add_rmsnorm` | `x += d; return rmsnorm(x)` (post-norm なし) | `add_norm` の変種 |
| `gated_attention` | q と gate の分離、q/k の RMSNorm、部分 RoPE (256 次元中 64)、KV への書き込み、因果 GQA、`sigmoid(gate)` を掛ける | `qk_rope` と attention を head_dim 256 に一般化 |
| `deltanet` | conv (状態つき) + SiLU、q/k の L2 正規化、`g` と `beta`、再帰、ゲート付き RMSNorm | 新規 3〜4 カーネル |
| `commit_states(n)` | 更新ログの先頭 n 行を状態に適用 (投機の検証のとき) | 新規 |

- **重みの読み込み:** `ffn_gate` と `ffn_up` は lmstudio 版で全層 Q4_K なので、行を連結して `matmul_glu` に渡す。
  `ssm_alpha` と `ssm_beta` (各 48 行、Q4_K) も連結する。`attn_qkv` は層によって Q6_K と Q4_K、`attn_gate` (z) は
  Q4_K なので、連結しない。MTP 層 (`blk.64`) は読まない。
- **PassMeta** に、行ごとの状態スロット番号と「系列内の何行目か」を足す。再帰カーネルは (系列, V ヘッド) ごとに
  1 ワークグループで、その系列の行を順に処理する。

### 8.3 カーネル

- **行列積:** Q4_K、Q6_K、Q8_0 の GEMV/GEMM はそのまま使う。新しい形状 (K=5120、N=17408 など) は既存の plan で決まる。
- **attention:** 既存のカーネルは `HEAD_DIM = 128` を前提にしている。256 に一般化する。タイル版は K/V を LDS に載せるので、
  LDS が倍要る (128 で 38 KB 必要とあり、256 では 76 KB 前後。780M の 64 KB を超える)。タイルのキー数を半分にする。
- **DeltaNet:**
  1. `conv_silu`: q/k/v 連結の 10240 チャネル × (状態の 3 行 + パスの行)。状態の更新も行う。
  2. `l2norm_gates`: q と k の L2 正規化 (q は `1/√128` も)、`g = -exp(A_log)·softplus(a + dt_bias)`、`β = sigmoid(b)`。
  3. `recurrence`: (系列, V ヘッド) ごとに 1 ワークグループ (256 スレッド)。128×128 の状態をレジスタに分けて持つ
     (1 スレッド 64 個)。行ごとに `S *= e^g`、`Sᵀk` (ワークグループ内リダクション)、`S += kδᵀ`、`o = Sᵀq`。
     検証パスでは状態を書き戻さず、`(k, δ, e^g)` をログに書く。
  4. `gated_norm`: V ヘッドごとの RMSNorm × w × `silu(z)`。
- **数値:** 再帰と状態は f32。行列積の活性の丸め (int16 の 2 プレーン) は yaxus と同じ。

### 8.4 状態管理

1 系列の状態 = full attention 16 層の KV (ページ) + DeltaNet 48 層の状態 (conv 10240×3 と 再帰 48×128×128、f32)。

- **DeltaNet の状態スロット:** 1 スロット 157 MB を `--state-slots` 個 (既定 8) 確保する。生きている系列が 1 つずつ持つ。
- **スナップショット:** プロンプトのプリフィルが終わったときと、生成が終わったときに、その時点の状態をスロットにコピーして
  トークン列と組で LRU に置く。新しいプロンプトがスナップショットのトークン列で始まるなら、そのスロットをコピーし、KV は
  今のページ共有でフォークして、残りだけプリフィルする。
  - 会話の次のターンは、前のターンのプロンプト (`...<|im_start|>assistant\n<think>\n` まで) で始まる
    (`preserve_thinking` が既定の true のとき)。生成した答えをテンプレートで描き直すとトークン列が変わることがあるが、
    プロンプトの終わりのスナップショットなら影響を受けない。
  - 途中の位置からのフォークはできない (KV はできるが DeltaNet の状態が無い)。
- **投機の巻き戻し:** 8.1 の更新ログ。conv の状態は、パスの入力行 (qkv) が活性に残っているので、採用した行数から作り直す。
- **切り詰め (`truncate`):** 直前のパスの範囲内だけ、更新ログで可能。それより前に戻すにはスナップショットが要る。

### 8.5 メモリの見積もり (GTT 上限 約 31 GiB)

| 項目 | 大きさ |
|---|---|
| 重み (lmstudio Q4_K_M) | 15.65 GiB (うち MTP 層は読まない) |
| KV (16 層 × 1024 × K/V × f32 = 128 KB/トークン) | 32k トークンで 4 GiB |
| DeltaNet の状態スロット (157 MB × 8) | 1.25 GiB |
| 活性 (512 行のプリフィル) と logits (最後の行だけ) | 1 GiB 未満 |
| 合計 | 約 22 GiB |

1 バッファの上限 2047 MiB に触れる最大のテンソルは `output.weight` (Q6_K、約 1.0 GB)。KV は層ごとのバッファなので
32k トークンで 128 MB。KV を f16 にすれば半分になるが、yaxus で取り消した経緯 (11.20) があるので、まず f32 で始める。

### 8.6 サンプリングと読み戻し

最初は最後の行の logits (248320 個の f32、約 1 MB) をホストに読み戻し、`Sampler` で選ぶ。4.5 tok/s では
1 トークンあたり 1 MB の読み戻しは無視できる (UMA)。複数系列や投機で読み戻しが効いてきたら、GPU 上の top-k を足す。

### 8.7 検証

- **GPU 対 CPU 参照:** f32 のカーネル (`--prefill-precision f32 --decode-precision f32`) で 0.8B と 4B の safetensors を流し、
  `yaxen-qwen35` の CPU 参照と隠れ状態・logits を比べる (目標: 相対誤差 1e-4)。整数の経路は argmax の一致率で見る。
- **27B 対 llama.cpp:** 同じ lmstudio の Q4_K_M で、perplexity (llama.cpp の値は 5.7681) と greedy の出力を比べる。
  perplexity を出す小さなツールを作る。
- **状態:** 一括と分割のプリフィルが一致すること (CPU と同じテスト)、スナップショットからの再開が最初からと一致すること、
  更新ログでの巻き戻しが「採用した行だけを流した」状態と一致すること。

### 8.8 段階と完了の条件

| 段階 | 内容 | 完了の条件 |
|---|---|---|
| P1 | `QwenOps`、`Model<B>`、GPU の新規カーネル (f32)、1 系列の生成 | 0.8B と 4B が GPU で CPU 参照と一致。再帰カーネルの時間を測る |
| P2 | 量子化の経路で 27B | 27B が動き、perplexity と greedy が llama.cpp と揃う。デコード 4.53 tok/s、プリフィル 86.6 tok/s と比べる |
| P3 | 状態スロット、スナップショット、複数系列のスケジューラ、CLI | 会話の 2 ターン目がプレフィックスを再利用する。複数系列を同時に進められる |
| P4 | 投機的デコード (0.8B を下書きに。語彙とトークナイザが同じことは確認済み) | 出力が変わらずに速くなる (サンプリング時は受理の規則を確率的にする) |

### 8.9 決定 (2026-11-15、ユーザー)

- **PLaMo の経路は残さない。** 当面は無視する (将来は別に考える)。`Backend` と `Engine` を qwen35 のために
  作り変えてよく、共有カーネルを変えるときに PLaMo のテストを通す必要はない。
- **投機的デコードでは、seed による再現性は要らない。** 温度つきのサンプリングで投機をするとき、同じ seed でも
  出力が投機なしと変わってよい (受理の規則は speculative sampling で確率的に正しくする)。
- **用途は汎用チャット。** サーバ API の形は指定なし (OpenAI 互換の `/v1/chat/completions` にする)。
- **開発の中心は Qwen3.5-9B の Q4_K_M (2026-11-15)。** 27B のデコード 4.7 tok/s は thinking つきの対話には遅い (1,000
  トークン考えると約 3.5 分、見積もり)。いったん 4B (Q8_0、15.5 tok/s) にし、同じ世代の 9B (`lmstudio-community/
  Qwen3.5-9B-GGUF`、5.63 GB) に移した (§8.14)。27B は節目の検証と投機的デコードの対象にする。

### 8.10 PLaMo の経路を消した (2026-11-15)

§8.9 の決定を受けて、P1 の前に消した。git の履歴と yaxus には残っている。

- 消したもの: `yaxen-tokenizer` (PLaMo のトークナイザ)、`yaxen-backend-cpu` (PLaMo の CPU バックエンド)、`yaxen-model` の
  `Config`、`Model`、`Engine` (スケジューラ、ヒント、応答キャッシュ)、`Backend`/`SyncReadback`/`AsyncReadback`、GGUF の
  PLaMo 用の読み替え (`Gguf::config`、`vocab`、`weights`)、PLaMo の golden とその生成スクリプト、GPU の `vs_cpu` テスト
  (PLaMo のモデルで GPU と CPU を比べていた)。
- GPU 側: `Backend` の実装は `GpuBackend` の固有メソッドになった。attention は前処理 (`qk_rope`: 融合 qkv の分割、q/k の
  norm、全次元の RoPE、K/V の書き込み) と sliding/full の RoPE 表を消し、ページ式 KV を読む核 (`Gpu::attend`、per-row・split・
  tile のカーネル) だけを残した。qwen35 の前処理 (q とゲートの分離、部分 RoPE、head_dim 256) は P1 で作る。
  `new_kv` は `(層数, kv_dim, ページ数)` を取る。`reserve_activations` は PLaMo の形だったので消した。
- 残したもの: `yaxen-model` の GGUF・safetensors・量子化・`KvCache` (`append` と `PassRows` は qwen35 のスケジューラ用に公開した)、
  GPU のカーネル単体テスト (`tests/kernels.rs`、ホスト側の参照と比べる)。Metal と WebGPU (wasm) の経路は PLaMo に依存しないので残した
  (wasm32 のビルドは通る)。

### 8.11 P1 の結果 (2026-11-15)

- **形:** `QwenOps` (`yaxen-qwen35/src/backend.rs`) と `Model<B>` (`model.rs`)。CPU 参照は `Cpu` (`cpu.rs`)、GPU は
  `yaxen_backend_gpu::QwenGpu` (`src/qwen/`)。1 パスは複数の系列を含んでよく (`Model::forward_batch`)、系列の行の並び
  (run) ごとに DeltaNet の状態スロットを持つ。§8.2 の案と違うところ: `add_rmsnorm` は GPU では `add` と `rmsnorm` の 2 回、
  `ssm_beta` と `ssm_alpha` は `[b; a]` に、`ffn_gate` と `ffn_up` は `[gate; up]` に連結して 1 本の行列にした
  (`TensorRef::stack_rows`、ファイルの型のまま)。投機用の更新ログ (`commit_states`) は P4 で足す。
- **GPU の新しいカーネル** (`qwen/shaders.rs`、すべて f32): conv+SiLU、conv の状態の更新、q/k の L2 正規化、ゲート、
  再帰 (§8.1 の 2 で測ったもの)、ゲート付き RMSNorm、q/k の norm と部分 RoPE と K/V の書き込み、head_dim 256 の
  attention (行×ヘッドごとに 1 ワークグループ、256 キーずつの online softmax。タイル版は P2)。
  qwen の GPU 実装は native のみ (`to_host` が同期のため)。カーネルの文字列は wasm でもビルドし、ループ検査と naga の検証に掛ける。
- **検証** (`cargo test --release -p yaxen-backend-gpu --test qwen_vs_cpu -- --ignored --nocapture`、GPU は f32 の経路):

| モデル | 隠れ状態 (層ごとの相対誤差) | logits | argmax (40 位置) | greedy 16 |
|---|---|---|---|---|
| 0.8B safetensors | 1.3〜1.5e-6 | 1.7e-6 | 40/40 | 一致 |
| 4B safetensors (K 16 / V 32、grouped) | 2.1〜2.9e-6 | 1.9e-6 | 40/40 | 一致 |
| 4B GGUF Q8_0 (tiled) | 0.8〜1.5e-3 | 6.7e-4 | 40/40 | 一致 |

  分割 (1、129、170 トークン、ページ境界をまたぐ) とデコード 4 歩も同じ誤差。GGUF の誤差は層 0 から 1.5e-3 あり、GPU が
  埋め込み表を bf16 に丸めるため。2 系列を 1 パスで流した logits は単独のときとビット単位で同じ。
- **速さ** (`examples/qwen_timing.rs`、512 トークン、計測 1 回):

| モデル | 経路 | プリフィル | デコード |
|---|---|---|---|
| 0.8B | f32 | 926 tok/s | 42 tok/s |
| 0.8B | 既定 (bf16 → Q8、整数カーネル) | 1,270 tok/s | 71 tok/s |
| 4B | f32 (bf16) | 173 tok/s | 8.9 tok/s |
| 4B GGUF Q8_0 | 既定 | 258 tok/s | 15.5 tok/s |

  4B Q8_0 のデコードは 4.47 GB を 64 ms で読む計算で約 70 GB/s (上限 82〜84 GB/s)。**既定の経路 (整数カーネル) の出力は
  CPU とまだ比べていない** (P2 で行う)。

### 8.12 P2: 27B (2026-11-15)

`lmstudio-community/Qwen3.8-27B-GGUF` の Q4_K_M (Q4_K 433、Q6_K 65、F32 353 テンソル。`ffn_gate`/`ffn_up` と
`ssm_beta`/`ssm_alpha` は全層で同じ Q4_K なので連結できる) が、変更なしで読み込めて動いた。読み込み 14〜18 s、
最大 RSS 16.4 GB。

- **出力:** 「東京の特徴を三つ、簡潔に挙げてください。」(thinking なし、greedy) の答えが llama.cpp (`llama-cli -st
  --reasoning off --temp 0`) と一字一句同じ (当時の `examples/qwen_chat.rs`、今は `yaxen chat --greedy`)。
- **perplexity** (`examples/qwen_ppl.rs`、llama-perplexity と同じ切り方: 512 トークンのチャンクを空の状態から流し、
  後半 255 トークンを採点)。`tests/golden/corpus/*.txt` を名前順に連結した 65,107 バイト (16,136 トークン、31 チャンク)。
  llama.cpp の値も同じファイルで測り直した (前の 5.7681 は連結の順序が違うファイル)。

| | PPL |
|---|---|
| llama.cpp (Vulkan) | 5.5196 ± 0.155 |
| yaxen、GEMM int16 | 5.5142 ± 0.155 |
| yaxen、GEMM int8 (既定) | 5.5182 ± 0.155 |

  チャンクごとの累積値も 31 個すべてで llama.cpp と 0.4% 以内。
- **既定の経路の精度** (`YAXEN_GPU_TUNED=1` の `qwen_vs_cpu`): 4B Q8_0 で logits の相対誤差 6.9e-4、argmax 40/40、
  greedy 16/16 (f32 の経路とほぼ同じ)。0.8B safetensors は bf16 を Q8 にするので 1.4e-2、greedy は 3/16 で分かれる。
- **速さ** (`qwen_timing`、512 トークン、計測 1 回):

| | プリフィル | デコード |
|---|---|---|
| llama.cpp (pp512 / tg64) | 86.6 tok/s | 4.53 tok/s |
| yaxen、int16 (`--gemm int16`) | 59.6 tok/s | 4.7 tok/s |
| yaxen、int8 (既定) | 92.0 tok/s | 4.7 tok/s |

  - プリフィルの GEMM は、780M に整数の内積命令が無いので int16 (2 プレーン) は重い。int8 (1 プレーン) で 1.5 倍。
    行列コアの f16 (`coop`) は 39.7 tok/s で、どちらより遅い。
  - attention は最初の per-row 版 (行×q ヘッドごとに K/V を読み直す) が 512 トークンで 1.74 s (プリフィルの約 2 割)
    だった。(行, KV ヘッド) ごとに 1 ワークグループで、KV ヘッドを共有する 6 つの q ヘッドをまとめて処理し、キーの内積を
    8 レーンで分ける形 (`qwen::shaders::attention`、ヘッドのループは展開) にして 0.36 s。
  - DeltaNet のカーネルは合計 0.33 s (うち再帰 0.25 s)。
- **既定の GEMM は int8** (ユーザーの決定、2026-11-15。`Tuning::radeon_780m`)。
- **長い文脈** (`qwen_timing`、27B):

| 文脈 | プリフィル | デコード (分割なし) | デコード (split-K) |
|---|---|---|---|
| 512 | 91.7 tok/s | 214 ms | 211 ms |
| 4,096 | 69.6 tok/s | 258 ms | 219 ms |
| 16,384 | 38.0 tok/s | 411 ms | 245 ms |

  - デコードの 1 行のパスでは attention が KV ヘッド数 (4) のワークグループしか使わなかった。キーを `span` (256 以上) ずつ
    ワークグループに分け (約 256 ワークグループになるまで)、部分の (最大, 和, 出力) を `ATTN_COMBINE` で合わせる。
    16k で残る 33 ms は f32 の KV の読み出し (16 層 × 16k × 1024 × 2 × 4 B = 2.1 GB、80 GB/s で 27 ms) とほぼ同じ。
    KV を f16 にすれば半分になる。
  - 長いプロンプトは `Model::chunk` (512) 行ずつのパスに分けて流す (FFN の活性 512 × 34816 × 4 B が 1 バッファの上限の
    内に収まるように)。分けても logits は 1 パスと同じ。
  - 長い文脈のプリフィルは attention が重い (16k で約 250 s と見積もり: 512 行の各パスで 2048 ワークグループが
    それぞれ全部のキーを読む)。数行ぶんのクエリで K/V の読み出しを共有する形が要る。
  - PLaMo の attention のカーネル (`ops/attention.rs` の `attend`、head_dim 128) は使っていない。

### 8.13 P3: スナップショット (2026-11-15)

- `Model::snapshot(&State)` はその時点の状態を残す: DeltaNet の状態スロットを別のスロットに写し (`QwenOps::copy_slot`。
  GPU では同じバッファ内のコピーができないので 1 スロット分の作業バッファを経由)、KV は系列をフォークしてページを共有する
  (使いかけの最後のページだけ写す)。`Model::resume(prompt)` は、トークン列が `prompt` の先頭と一致する最長の
  スナップショットから系列を作る (少なくとも 1 トークンは残す)。`Options::snapshots` 個まで LRU で持ち、状態スロットや
  KV が足りなくなると古いものから捨てる。
- `repl::run` はプロンプトの終わりと答えの終わりでスナップショットを取る。27B で 2 ターン目のプロンプト 174 トークンの
  うち 146 (1 ターン目のプロンプト 24 + 答え 122) を再利用し、28 トークンだけ流した。答えをテンプレートで描き直した
  トークン列が生成したものと一致したので、答えの終わりのスナップショットが使えた。
- 検証: スナップショットから再開した logits は、最初から流したものと GPU でも CPU でもビット単位で同じ
  (`resumed_from_a_snapshot_matches_fresh`、130 トークンで取って使いかけのページの複写も通る)。
- **エンジン** (`yaxen-qwen35/src/engine.rs`): 要求を受け付け、プロンプトを `Model::chunk` ずつ流し、その合間に生成中の
  全系列を 1 パスで 1 トークンずつ進める。要求ごとにサンプラーと停止トークンを持ち、トークンは sink に送る (sink が `false`
  を返すと打ち切り)。プロンプトは `resume` で始め、プロンプトの終わりと答えの終わり (停止トークンで終わったとき) で
  スナップショットを取る。テスト (`tests/engine.rs`、CPU の 0.8B): 2 つを並べた greedy が単独と同じ、続きのプロンプトが
  スナップショットから 150 トークンを再利用して最初からと同じ。
- **`yaxen` コマンド** (`crates/yaxen`): `yaxen chat MODEL` (`repl` の対話) と `yaxen serve MODEL`。サーバは OpenAI 互換の
  `/v1/chat/completions` (SSE のストリーミング、thinking は `reasoning_content`、`reasoning_effort` で切り替え) と
  `/v1/models`。axum。モデルとエンジンは専用のスレッドが持ち、要求とトークンはチャンネルで渡す。クライアントが切れると
  打ち切る。ツール呼び出しと画像は未対応。
- 4B Q8_0 で確かめたこと: 2 ターン目の 49 トークンのうち 26 を再利用 (`cached_tokens`)。同時に 2 要求 (28 + 39 トークン)
  が 2.7 s (1 要求 28 トークンは 1.8 s)。
- 残り: プロンプトのプリフィル中は他の系列のデコードが 512 トークンごとに挟まるだけ (同じパスに混ぜていない)。
  要求の `stop` (文字列) は未対応。

### 8.14 Qwen3.5-9B (2026-11-15)

- 構成は 4B と同じ形 (32 層、hidden 4096、full attention 16 / 4 ヘッド、head_dim 256、DeltaNet K 16 / V 32、ヘッド次元 128)。
  lmstudio の Q4_K_M は Q4_K 204、Q6_K 22、F32 177、**Q5_K 24** (DeltaNet 層の `attn_qkv`)。Q5_K は当初 GPU のカーネルが
  無く Q8 に変換して持った (§8.17 で Q5_K のまま読むようにした)。MTP 層は GGUF に入っていない (HF の safetensors には `mtp.*` が 15 テンソルある)。
- 速さ (`qwen_timing`、512 トークン): プリフィル 291.5 tok/s、デコード 13.6 tok/s (読み込み 6.1 s)。
- perplexity (コーパス、§8.12 と同じファイル): yaxen 6.9470 ± 0.208、llama.cpp 6.9505 ± 0.208。チャンクごとの累積値の差は
  最大 0.13%。27B (5.51) との差は大きい。
- 「東京の特徴を三つ」の greedy は、2 項目目の途中 (「浅草寺」/「浅草」) まで llama.cpp と同じで、そこから分かれる。
  Q5_K を Q8 に変換している差 (と活性の丸め) と考える: PPL が揃っているのでバグではない。
- **語彙を削る案の見積もり** (トークナイザの 248,044 語を文字種で分けた): ASCII と記号だけ 51.8%、漢字 21.5%、キリル 7.5%、
  アクセント付きラテン 5.8%、アラビア 3.6%、ハングル 2.7%、タイ 2.3%、かな 1.4%。日本語に無い漢字 (JIS X 0213 外) か
  注音を含む「明らかな中国語」は 21,601 語 (8.7%)。出力行列 (Q6_K 0.83 GB) は 1 トークンで読む量の約 14% なので、中国語を
  落としてデコードは約 1%、日本語と英語以外を全部落としても約 4% 速くなるだけ (見積もり)。出力行列の Q4_K 化 (約 5%) や
  MTP (1.3〜1.6 倍の見込み) の方が効く。
- **語彙を削るのは後回し** (ユーザーの決定、2026-11-15)。
- MTP の重み (`mtp.*`、bf16 で約 0.49 GB と見積もり) は HF の safetensors の 3 シャード (00002 に 3、00003 に 2、00004 に 10) に
  分かれている。シャード全体は約 14 GB なので、ヘッダの位置から MTP のテンソルだけを範囲指定で取り寄せる案。

### 8.15 MTP による自己投機 (2026-11-15、設計中)

- **計算** (llama.cpp `src/models/qwen35.cpp` の `graph_mtp` と `common/speculative.cpp` の `draft_mtp` から): 本体の最終 norm 後の
  隠れ状態 `h_p` と次のトークン `x_{p+1}` の埋め込みを、それぞれ `pre_fc_norm_hidden`・`pre_fc_norm_embedding` で RMSNorm し、
  `[e, h]` の順に連結して `mtp.fc` (8192 → 4096) に通す。full attention の 1 層 (本体と同じ形: q とゲート、q/k norm、部分 RoPE、
  MTP 専用の KV) と FFN、`mtp.norm`、本体と共有の出力行列で `x_{p+2}` の logits。組 `(h_p, x_{p+1})` は **位置 p+1** に置く
  (RoPE と KV。位置 0 の項目は無い)。norm はすべて `1 + w` の形 (変換器が +1 する)。
- **重み:** 9B は HF の safetensors の 3 シャードに分かれていたので、範囲指定で `mtp.*` の 15 テンソル (486.6 MB、bf16) だけを
  取り寄せて `~/.cache/yaxen/Qwen3.5-9B-mtp.safetensors` にした。27B の lmstudio の GGUF には `blk.64.nextn.*` として入っている。
- **llama.cpp での受理率** (27B、`llama-server --spec-type draft-mtp --spec-draft-n-max 3`、greedy、thinking なし、200 トークンまで):
  「東京の特徴を三つ」は 68/162 (42%)、6.3 tok/s。「フィボナッチの Python 関数」は 147/156 (94%)、10.7 tok/s。MTP なしは 4.53 tok/s。
- **見積もり (9B):** 下書き 1 つに MTP 層 (bf16 0.49 GB、Q8 なら 0.26 GB) と出力行列 (0.83 GB) を読む。本体 1 回 5.9 GB の 19〜22%。
  27B (16 GB) では 8% で、9B は下書きの相対コストが重い。下書きの数は 1〜2 が良さそう。下書きの出力行列だけ語彙を絞れば
  (検証は全語彙なので出力は変わらない) 下書きのコストが下がる。
- **作るもの:** (1) MTP の読み込み (safetensors と GGUF の nextn) と forward、(2) 検証パスで不採用になった行の巻き戻し
  (DeltaNet の状態を行ごとに控えて戻す、KV は `truncate`)、(3) MTP の KV (位置 p+1 を本体の系列のページで先に確保する)、
  (4) 温度つきのときの受理の規則 (下書きは argmax なので、`p(d)` の確率で受理し、外れたら `d` を除いた分布から引く)。
  まず greedy で受理率を測り、27B では llama.cpp の値と比べる。
- **9B の MTP の下書きの的中率** (`examples/qwen_mtp.rs`、greedy、thinking なし、各 200 トークンまで。本体は普通にデコードし、
  毎ステップ MTP で次の次を下書きして、本体が次に選んだトークンと比べる):

| プロンプト | 的中 | 本体 1 ステップ | MTP 1 ステップ |
|---|---|---|---|
| 東京の特徴を三つ | 93/122 (76%) | 72.3 ms | 14.4 ms |
| フィボナッチの Python 関数 | 190/199 (95%) | 72.6 ms | 14.5 ms |
| 日本の四季 | 124/192 (65%) | 72.5 ms | 14.4 ms |
| TCP と UDP | 169/199 (85%) | 72.6 ms | 14.5 ms |
| 合計 | 576/712 (81%) | | |

  MTP の 1 ステップは本体の 20% (見積もりどおり)。下書き 1 つなら 1 ラウンド (2 行の検証 + MTP) で 1.81 トークン、約 1.45 倍
  (見積もり)。
- 実装: `Model::load_mtp` (safetensors の `mtp.*`、`fc` は列で 2 つに分けて `fc_e · e + fc_h · h`)、`Model::forward_hidden`
  (最終 norm 後の隠れ状態を返す)、`Model::mtp` (位置 p+1 のページを `KvCache::reserve_ahead` で先に確保)。MTP の KV は
  ストアの full attention 層の後ろに 1 層足す。MTP の attention は位置 0 のキーを飛ばす (`gated_attention` の `first_key`)。
- **投機** (`Model::prefill_mtp`、`Model::spec_round`): MTP で `k` 個 (最大 `MAX_CHECKPOINTS` = 3) を下書きし (2 つ目からは
  MTP 自身の隠れ状態で続ける)、直前に選んだトークンと合わせて 1 パスで検証 (`Model::verify`)。採用されなかった行は
  `Model::rollback` で戻す: 検証のパスは DeltaNet の状態を行ごとに控え (`Pass::ckpt`。GPU は conv と再帰のカーネルが
  控えのバッファに書く)、受理した行の後の状態をスロットに写し、KV は `truncate`。次のラウンドの MTP の入力は検証で得た
  本物の隠れ状態。受理は `Sampler::sample_draft` (下書きをその確率で残し、外れたら残りから引く。greedy では一致するか)。
  テスト: 検証 4 トークンを 2 トークンに戻した後の logits が、その 2 トークンだけを流したものと GPU・CPU ともビット単位で同じ
  (`rollback_matches_feeding_the_kept_tokens`)。
- **9B の速さ** (`examples/qwen_spec.rs`、greedy、thinking なし、200 トークンまで。出力はすべて普通の greedy と同じ):

| プロンプト | 普通 | 下書き 1 | 下書き 2 | 下書き 3 |
|---|---|---|---|---|
| 東京の特徴を三つ | 13.9 tok/s | 19.2 (受理 72%) | 20.3 (59%) | 18.7 (43%) |
| フィボナッチの Python 関数 | 13.7 | 21.5 (93%) | 26.0 (90%) | 27.9 (81%) |
| 日本の四季 | 13.8 | 18.3 (66%) | 20.1 (58%) | 18.8 (44%) |
| TCP と UDP | 13.7 | 20.4 (84%) | 22.0 (68%) | 22.4 (59%) |

  日本語で 1.46 倍、英語 1.6 倍、コード 2.0 倍。下書き 2 が全体に良い。
- **エンジンへの組み込み:** MTP があり `Engine::drafts` > 0 のとき、生成中の系列が 1 つだけなら投機する (並んでいれば
  これまでどおり 1 パスで 1 トークンずつ、その系列はもう投機しない)。プリフィルもチャンクごとに MTP を流す。ラウンドの途中で
  停止トークンが出たら、そこで切る (状態が答えより先まで進んでいるので、答えの終わりのスナップショットは取らない)。
  `repl::run` (端末の対話) もエンジンで動かすようにした。`yaxen chat/serve --mtp FILE [--drafts N]` (既定 2)。`load_mtp` は
  チェックポイントのディレクトリも受け付ける (手元の 0.8B と 4B の HF 版には `mtp.*` がある)。
- テスト (`qwen_vs_cpu`、0.8B の HF 版の MTP): MTP の下書きの logits が GPU と CPU で 1.4e-6、エンジンの投機つき greedy が
  GPU・CPU とも普通の greedy と同じトークン。サンプラーの `sample_draft` は分布を変えない (単体テスト)。
- **`yaxen chat` での速さ** (9B、200 トークンまで、計測 1 回。温度 1.0 は Qwen の既定: top-k 20、top-p 0.95):

| | 下書き 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 日本の四季、greedy | 13.7 tok/s | | 19.9 | |
| 日本の四季、温度 1.0 | 13.6 | 16.4 | 15.3 | 13.8 |
| フィボナッチ、温度 1.0 | 13.6 | 20.9 | 24.9 | 29.4 |

  温度つきでは下書きが本体の確率でしか残らないので受理が減り、良い下書きの数が内容で変わる (日本語 1、コード 3)。
  受理率で下書きの数を変える仕組みを足した (下)。
- **下書きの数の自動選択** (`engine::best_drafts`): 系列ごとに下書きの受理を減衰つきで数えて受理率 `a` を推定し、毎ラウンド
  `(1 + a + … + a^k) / (1 + c k)` が最大の `k` (1〜`--drafts`、既定 3) を選ぶ。`c` は下書き 1 つのコスト
  (`Model::draft_cost`: MTP と出力行列のバイト数 ÷ 本体のバイト数 + 4%。9B で 0.30 と出るが、GPU では bf16 の MTP と
  Q5_K が Q8 になるので実測は約 0.24)。9B の 4 プロンプトでの平均 (`yaxen chat`、300 トークン、計測 1 回ずつ):

| | greedy | 温度 1.0 |
|---|---|---|
| 固定 2 (`--drafts 2 --fixed-drafts`) | 22.2 tok/s | 19.8 tok/s |
| 自動 (c = 0.30、既定) | 22.3 | 20.0 |
| 自動 (c = 0.24 / 0.18、実験) | 22.3 / 22.2 | 19.8 / 20.7 |

  **9B では固定 2 との差は計測のばらつきの範囲で、効果は確認できなかった。** 下書きが相対的に安い 27B (c 約 0.1、見積もり)
  では多めに選ぶはずなので、自動のまま残す。
- **27B** (GGUF の `blk.64.nextn` から MTP を読む: `yaxen chat MODEL.gguf --mtp MODEL.gguf`。`eh_proj` は量子化ブロックの境目で
  列を 2 つに分ける `TensorRef::split_cols`、norm は 1 を引く): 下書きの的中 590/719 (82%、日本語 73%・コード 99%)。MTP の 1
  ステップ 17.3 ms、本体 209 ms (8%、`draft_cost` は 0.12)。`yaxen chat`、200 トークンまで、計測 1 回:

| | 投機なし | 固定 2 | 自動 (上限 3) | llama.cpp (MTP、下書き 3) |
|---|---|---|---|---|
| 東京の特徴、greedy | 4.8 tok/s | 8.7 | 8.4 | 6.3 |
| 東京の特徴、温度 1.0 | 4.8 | 7.5 | 7.2 | |
| フィボナッチ、greedy | 4.8 | 11.8 | 14.2 | 10.7 |
| フィボナッチ、温度 1.0 | 4.8 | 11.5 | 13.5 | |

  日本語で 1.8 倍、コードで約 3 倍。llama.cpp の MTP 投機 (§8.15 の上) より速い。自動の選択はコードで固定 2 より 2 割速く、
  日本語では 3〜4% 遅い。

### 8.16 出力行列を軽くする (2026-11-15)

出力行列 (語彙 248,320 行) は毎ステップと MTP の下書きのたびに全部読まれる。`QwenGpu::output_quant` (`yaxen --output-quant`、
`qwen_timing`・`qwen_ppl` の `--output`) で、これだけ別の形式にできる。Q4_K は読み込み時に CPU で量子化し直す
(`quant::quantize_q4_k`、llama.cpp の `quantize_row_q4_K_ref` と同じ手順。Q4_K の GPU カーネルは既存)。

| | デコード | PPL (コーパス) | 読み込み |
|---|---|---|---|
| 9B、Q6_K (ファイルのまま) | 73.6 ms/token | 6.9470 | 6.1 s |
| 9B、Q4 (yaxen 独自、`max/7` の対称) | 70.7 ms | 7.0299 (+1.2%) | |
| 9B、Q4_K | 70.9 ms (3.8% 速い) | 6.9734 (+0.38%) | 12.5 s |
| 27B、Q6_K | 211.3 ms | 5.5182 | 17.8 s |
| 27B、Q4_K | 208.1 ms (1.5% 速い) | 5.5332 (+0.27%) | 35.5 s |

- 9B の MTP つき greedy (`yaxen chat`): 日本語 19.9 → 20.7 tok/s (+4%)、コード 28.5 → 30.7 (+8%)。
- 得るものは小さく (9B で 4〜8%、27B で 1.5%)、PPL が少し悪くなり、読み込みが遅くなる (量子化に 9B で 6 s、27B で 18 s)。
  **既定はファイルのまま**にし、オプションとして残す。読み込みの遅さは、量子化した結果をファイルに置けば無くせる。
- テスト: Q4_K の量子化の往復 (`quant::q4k_tests`)、bf16 から Q4_K にした行列の GPU の行列積がホスト側と合う
  (`kernels::matmul_kernels_match_host`)。

### 8.17 Q5_K の GPU カーネル (2026-11-15)

9B の lmstudio Q4_K_M は DeltaNet 層の `attn_qkv` 24 本が Q5_K で、これまでは Q8 に変換して持っていた。GPU に `Format::Q5K` を
足した: 1 ブロック (256 値) を 44 u32 で持つ (Q4_K と同じヘッダ 4、要素の順の nibble 32、5 ビット目を要素の順に 8。
`ggml::q5k_from_q5_k`)。f32 の読み方 (`W_Q5K`、`W_Q5K_16`) と整数 GEMV・GEMM の形式 (値は 0..31 を 16 引いて int8) は
Q4_K のものに 5 ビット目を足した形。MSL (Metal) には無い (`msl::access` が `None` を返すので Metal では使われない)。

| 9B | Q8 に変換 (前) | Q5_K のまま |
|---|---|---|
| デコード | 73.6 ms/token (13.6 tok/s) | 69.7 ms (14.4 tok/s) |
| プリフィル (512) | 288.6 tok/s | 297.7 tok/s |
| 読み込み | 6.1 s | 4.8 s |
| PPL (コーパス) | 6.9470 | 6.9477 (llama.cpp 6.9505) |

- 「東京の特徴を三つ」の greedy が llama.cpp と一字一句同じになった (§8.14 で分かれていたのは Q8 への変換のため)。
- MTP つき (`yaxen chat --mtp`、200 トークン、計測 1 回): 日本語 greedy 21.5 tok/s (前 19.9)、温度 1.0 17.2、コード greedy 29.2
  (前 28.5)、温度 1.0 29.3。
- テスト: GPU の並びが GGUF の逆量子化と一致 (`ggml::tests::q5k_layout_matches_dequant`)、Q5_K のブロックで全種類の行列積の
  カーネルがホスト側と合う (`kernels::ggml_matmul_kernels_match_host`)。

### 8.18 llama.cpp との速さの比較 (2026-11-15)

同じ GGUF (lmstudio の Q4_K_M)。llama.cpp は `llama-bench -ngl 99` (プリフィルは `-p N`: 空から N トークン、デコードは
`-n 16〜64 -d N`: 文脈 N の後)、yaxen は `examples/qwen_timing.rs` (N トークンのプリフィルの平均と、その後のデコード)。計測 1 回。

| | llama.cpp | yaxen |
|---|---|---|
| 9B プリフィル 512 | 287.8 tok/s | 297.7 |
| 9B プリフィル 4,096 | 283.7 | 207.3 (−27%)、タイル化後 286.1 |
| 9B プリフィル 16,384 | 259.5 | 101.5 (−61%)、タイル化後 215.5 |
| 9B デコード (文脈 512 / 4,096 / 16,384) | 14.39 / 13.75 / 12.74 | 14.4 / 13.7 / 12.0 |
| 27B プリフィル 512 | 86.6 | 91.5 |
| 27B プリフィル 4,096 | 83.6 | 69.6 (−17%)、タイル化後 88.4 |
| 27B プリフィル 16,384 | 76.9 | 38.0 (−51%)、タイル化後 68.0 |
| 27B デコード (文脈 512 / 4,096 / 16,384) | 4.53 / 4.58 / 4.36 | 4.7 / 4.6 / 4.1 |

- デコードは互角 (どちらも帯域で頭打ち)。16k の文脈では yaxen が 6% 遅い (f32 の KV を読む分、§8.12)。
- **プリフィルは長くなるほど yaxen が遅れる。** llama.cpp は 16k でも 512 の 9 割を保つが、yaxen は 3〜4 割に落ちる。attention が
  原因: yaxen は (行, KV ヘッド) ごとにワークグループが全部のキーを読み直す (§8.12)。数行ぶんのクエリで K/V の読み出しを共有する
  (タイル化する) 必要がある。
- MTP の投機を入れると yaxen が速い (27B の greedy で日本語 8.4〜8.7 / コード 14.2 tok/s、llama.cpp の MTP は 6.3 / 10.7)。

### 8.19 プリフィルの attention のタイル化 (2026-11-16)

16 行を超えるパスは `qwen::shaders::attn_tile` を使う (デコードと検証は §8.12 の per-row 版と split-K のまま)。1 ワークグループが
タイル (`MetaBuf::Tiles`: 同じ系列の連続した位置の最大 32 行) と q ヘッド 1 つを受け持つ。K を 32 キーずつワークグループの
メモリに載せてタイルの全行で使い、V は arena から直接読む。レーン `li` は行 `li / 8` の q と出力の 8 vec4 をレジスタに持ち、
部分の内積を同じ行の 8 レーンで subgroup のシャッフルで足すので、各レーンが行の 32 個の得点をレジスタに持つ (キーのループは
展開)。subgroup が無い装置では per-row 版。

経緯 (9B のプリフィル、tok/s):

| | 4,096 | 16,384 |
|---|---|---|
| per-row 版 (前) | 207.3 | 101.5 |
| 1 版: K と V を 16 キーずつワークグループのメモリに、部分和と得点もメモリで (約 50 KB、CU に 1 つ、16 キーごとにバリア 4 回) | 177.1 | 74.0 |
| 2 版: 部分和を subgroup のシャッフルで、V は arena から、K だけ 32 キー (33 KB) | 233.5 | 132.2 |
| 3 版: レーンの受け持ちを `sub, sub + 8, ..` の vec4 に (2 版は連続した 8 vec4 で、同じ行の 8 レーンが 128 バイトおきに読み、ワークグループのメモリで 8 重のバンク衝突) | 286.1 | 215.5 |
| llama.cpp | 283.7 | 259.5 |

- 2 版のプロファイル (8k のプロンプトを 512 ずつ同期して流した) で attention は 1 回 141 ms、約 0.24 TFLOPS だった。原因はバンク
  衝突 (読み出しの並びだけを変えた 3 版で 1.6 倍)。
- 27B: 4,096 で 88.4 tok/s (前 69.6、llama.cpp 83.6)、16,384 で 68.0 (前 38.0、llama.cpp 76.9)。16k の差は 12% まで縮んだ。
- 正しさは変わらない (`qwen_vs_cpu` の 7 テスト: 40 行・130〜512 行のプリフィル、2 系列のパスを含む)。naga の解析と
  ワークグループのメモリの大きさは `kernels::qwen_kernels_parse_and_validate` で見る (WebGPU の検証テストは 32 KiB の装置の
  想定でこのカーネルを含まない。1 版では予約語 `active` に気づけなかった)。

### 8.20 MTP の読み方をテストで固定する、下書きのコスト (2026-11-17)

レビューで受けた指摘: MTP の重みの変換 (名前、norm の `1 + w`) を間違えても検証のおかげで出力は正しいまま、受理率だけが
黙って下がる。公開の測定では Qwen3.5 系の MTP の受理率は 0.66〜0.72、27B・γ=2 で 0.83。

- yaxen の値: greedy で 1 つ目の下書きが次のトークンと一致する割合は 9B で 81% (8.15)、27B で 82%。HF 経路 (9B) と GGUF 経路
  (27B) は別々の規則で読んでいて、どちらも公開値より低くない。
- テスト `mtp_drafts_are_mostly_right` (`qwen_vs_cpu`、0.8B の HF 版、f32 の経路、4 つのチャットのプロンプトを greedy で 64
  トークンずつ) を足した。わざと読み方を間違えたときの値 (一時的にコードを書き換えて測った):

| 読み方 | 一致 |
|---|---|
| 正しい | 173/256 (68%) |
| `fc` の 2 つの半分を逆に | 2/256 (1%) |
| norm を `1 + w` にしない (HF の重みに GGUF の規則を当てた形) | 0/256 (0%) |
| 行を位置 p に置く (正しくは p + 1) | 163/256 (64%) |

  しきい値は 50%。位置を 1 つずらしても RoPE は相対位置しか見ず MTP のキーも同じだけずれるので、ほとんど変わらない
  (llama.cpp と同じ p + 1 の方が高い)。
- 指摘の残り: 巻き戻しは最初から行ごとの状態を控える形 (全状態の復元ではない。8.15)。γ は 1〜3 を実測し (8.15)、受理の割合で
  選ぶ (`best_drafts`)。MTP の bf16 の行列は GPU では Q8 で持っている。
- `Model::draft_cost` を、ファイルのバイト数ではなく backend が持つ形式の大きさ (`QwenOps::stored_bytes`) で計算するようにした:
  9B で 0.30 → 0.27 (実測は MTP 1 ステップが本体の 20% と検証の 1 行 4% で約 0.24)、27B で 0.13。

### 8.21 KV の f16 (2026-11-17)

llama.cpp の KV の既定は f16 (`common.h` の `cache_type_k/v = GGML_TYPE_F16`)。yaxus は f16 化を試して取り消した (yaxus 11.20: CPU
との差がデコードで 8.4e-5 → 5.4e-2、プリフィルの改善は attention の読み直しが原因で、タイル化で対処した)。yaxen では
タイル化 (8.19) の後にオプションとして足した: `QwenGpu::kv_f16` (`yaxen --kv-f16`、`qwen_timing`・`qwen_ppl` の `--kv-f16`、
テストは `YAXEN_KV_F16=1`)。2 値を u32 に詰める (`pack2x16float`。f16 型の機能は使わない)。KV を読み書きする 3 つのカーネル
(`qw_qk_prep`、`qw_attention`、`qw_attn_tile`) に `_kvh` 版を作り、KV の宣言と読み書きだけを差し替える。`qw_qk_prep` は
2 レーンが 1 つの u32 の半分ずつを書くと競合するので、ワークグループのメモリに置いてから 1 レーンが 2 値を書く。

- **精度** (`qwen_vs_cpu`、0.8B、f32 の経路で KV だけ f16): 隠れ状態 2〜5e-4 (f32 の KV では 1.4e-6)、logits 5.0e-4、1,500 トークン
  後のデコード 3.4〜4.1e-4、greedy 16/16、MTP の下書きの一致 68% (同じ)。yaxus の値 (5.4e-2) よりずっと小さい。
- **PPL** (コーパス): 9B 6.9453 (f32 の KV 6.9477)、27B 5.5194 (5.5182、llama.cpp 5.5196)。
- **速さ** (`qwen_timing`、計測 1 回):

| | f32 の KV | f16 の KV |
|---|---|---|
| 9B プリフィル 512 / 4k / 16k | 297.7 / 286.1 / 215.5 | 310.1 / 292.5 / 233.4 |
| 9B デコード、文脈 16k | 83.9 ms | 82.9 ms |
| 27B プリフィル 4k / 16k | 88.4 / 68.0 | 89.4 / 72.2 |
| 27B デコード、文脈 16k | 244.3 ms | 245.0 ms |

- **デコードはほとんど変わらない。** プロファイル (9B、文脈 8k) でデコードの attention は 1 回 956 µs (f32) → 756 µs (f16)。KV の
  読み出しの下限は f32 で約 0.84 ms、f16 で約 0.42 ms (見積もり、80 GB/s) なので、f32 は読み出しで頭打ち、f16 では計算と待ちが
  効く。f16 の K を 1 要素ずつ取り出していたのを 2 要素ずつに直したが、16k で 1 ms ほどしか縮まない (1 トークン 8 層で約 1.6 ms)。
- メモリは KV が半分 (27B の 32k で 4 GiB → 2 GiB)。

### 8.22 KV の既定を f16 に (2026-11-17)

ユーザーの決定。`QwenGpu::new` の既定を `kv_f16 = true` にし、`yaxen` は `--kv-f16` をやめて `--kv-f32` にした。`qwen_timing`・
`qwen_ppl` も既定は f16 で、`--f32` (CPU 参照と比べる経路) と `--kv-f32` のときだけ f32。GPU と CPU の一致テスト (`qwen_vs_cpu`)
は f32 の KV のまま (`YAXEN_KV_F16=1` で f16)。

### 8.23 さらに速くする余地の検討 (2026-11-17)

ユーザーから「実用にはもっと速さが要る」。どこに余地があるかを 9B (Q4_K_M、KV f16) で測った。コードは変えていない
(計測用の example は消した)。

**デコード 1 トークンの内訳** (`YAXEN_PROFILE=1` と `=2`、`qwen_timing` の 16 トークンのプリフィルとデコード): 68.6 ms のうち
CPU 側の記録は 1.8 ms。GPU の時間は層の行列の GEMV が 82.0%、出力行列の GEMV が 14.0% (1 回 10.2 ms)、DeltaNet のカーネル
2.5%、小さい演算 1.1%、attention 0.3%。重みを読む速さは約 73 GB/s で、実測の上限 (82〜84 GB/s) の約 88%。
**1 トークンずつのデコードは機械の上限にほぼ達していて、削れる無駄は無い。**

**下書きの受理** (既定のサンプラー: top-k 20、top-p 0.95。本体の分布からサンプリングした系列に沿って、各ステップで本体の
分布 p と MTP の分布 q を比べた。「いま」は MTP の argmax を p(d) で残す方式、「サンプリング」は下書きを q から引いて
min(1, p/q) で残す方式で、残る確率は Σ min(p, q)):

| 内容 (約 250 ステップ) | 温度 1.0: いま / サンプリング | 温度 0.7: いま / サンプリング |
|---|---|---|
| 日本語の答え (2 問) | 60%、63% / 68%、69% | 62%、67% / 67%、71% |
| 英語の答え | 77% / 80% | 80% / 81% |
| コード | 91% / 93% | 93% / 95% |
| thinking (推論の文) | 94% / 96% | 94% / 96% |

- thinking の区間は下書きがよく当たる (コード並み)。`yaxen chat --think` の実測 (600 トークン、温度 1.0): 投機なし 14.3 tok/s、
  投機あり 21.6 と 25.6 tok/s (2 問)。
- 下書きをサンプリングにしても日本語で +5〜8 ポイント。

**下書きの出力行列を語彙の一部にする案** (ID が N 未満のトークンの割合):

| | N = 8k | 16k | 32k | 64k | 100k | 152k |
|---|---|---|---|---|---|---|
| コーパス (7 言語) | 30.8% | 36.1% | 42.5% | 47.4% | 69.8% | 82.9% |
| 生成した日本語の答え | 16〜25% | 20〜31% | 28〜38% | 34〜41% | 53〜61% | 69〜76% |
| 英語、コード、thinking | 71〜90% | 82〜95% | 91〜96% | 97〜99% | 100% | 100% |

ID の小さい順に切る方法は英語・コード・thinking では効く (32k で 9 割超) が、日本語では使えない (日本語のトークンの 4 分の 1 は
ID 152k 以上にある)。日本語を含めるなら、実際の使用頻度から選ぶか、語彙を絞らずに粗い形式の写しを使う必要がある。

**見積もり** (速さの比 = 1 ラウンドのトークン数 ÷ (1 + c k)。c は下書き 1 つのコストで、いまは約 0.24: MTP の 1 ステップ
14.4 ms のうち出力行列が約 10 ms):

- 下書きの出力行列を 4 分の 1 程度にできれば c は約 0.13。8.15 の受理の実測を当てると、日本語の greedy (k = 2) は 1.47 倍 →
  1.73 倍、コード (k = 3) は 2.0 倍 → 2.47 倍。
- 本体の出力行列も 2 段 (粗い写しで候補を絞り、候補だけ正確に計算) にすれば、デコードの 14% のうち約 10% が削れる。既定の
  サンプラーは上位 20 個しか使わないので、候補に上位 20 個が入っていれば出力は変わらない (入る割合は未計測)。
- 重みそのものを減らす: Q3_K_M (unsloth の 9B で 4.67 GB、Q4_K_M は 5.63 GB) なら約 2 割 (品質は未計測、Q3_K の GPU の
  カーネルはある)。4B は約 2 倍 (品質が下がる)。

### 8.24 出力行列の粗い写し: MTP の下書きと 2 段の出力 (2026-11-17)

8.23 の A1 (下書きを安くする) と B4 (本体の出力行列を 2 段に) を、同じ部品で作った: 出力行列を読み込み時に Q2_K に量子化
し直した写し (9B で 0.33 GB、Q6_K の元は 0.83 GB。`quant::quantize_q2_k` は llama.cpp の `quantize_row_q2_K_ref` の移植、
`TensorRef::requantize` が 4096 行ずつ処理する)。

- **下書き:** MTP は写しで logits を出す (argmax しか使わず、外れても検証で直る)。
- **2 段の出力** (`Model::enable_two_stage_head`): 写しで各行の上位 `CANDIDATES` 個を選び (`top_ids`、ヒープ)、その行だけをホスト
  側でファイルの行 (mmap) から正確に計算する (`TensorRef::row_f32` と内積)。他は `-inf`。サンプラーと受理の判定はそのまま
  使える。`yaxen` は GPU で既定で有効 (`--exact-head` で切る)。perplexity と CPU との比較は全語彙の正確な logits が要るので
  使わない。

**事前の計測** (9B、温度 1.0 の既定のサンプラー、チャット 5 問 955 ステップ。写しを CPU で計算した): MTP の下書きが次のトークン
と一致する割合は正確な出力行列で 79.3%、Q4_K の写しで 78.7%、Q2_K の写しで 76.8%。サンプラーが残す集合 (top-k 20、top-p 0.95)
が写しの上位 C 個に全部入る割合は、Q2_K で C = 32 / 64 / 128 / 256 が 99.9 / 100 / 100 / 100%、Q4_K はすべて 100%。

**候補の数:** ランダムなトークンのプロンプト (分布が平らで写しには厳しい) で、上位 20 個のどれかが候補から漏れた行 (40 行中):

| 写し、候補 | 0.8B | 4B |
|---|---|---|
| Q2_K、128 | 2 | 2 |
| Q2_K、256 | 0 | 1 |
| Q2_K、512 | 0 | 0 |
| Q4_K、128 / 256 | 0 / 0 | 0 / 0 |

Q2_K、512 個にした (Q4_K より GPU で読む量が少ない)。テスト `two_stage_head_keeps_the_top` (0.8B、4B: 上位 20 個が全部候補、
logits の差 1e-6、greedy が同じ)。

**速さ** (9B、計測 1 回):

| | 今まで (`--exact-head`) | 写しあり |
|---|---|---|
| デコード (投機なし、`qwen_timing`) | 69.6 ms (14.4 tok/s) | 65.9 ms (15.2 tok/s) |
| 日本語、greedy / 温度 1.0 (MTP、300 トークン) | 20.1 / 17.7 tok/s | 21.2 / 19.0 |
| コード、greedy / 温度 1.0 | 28.3 / 26.8 | 33.7 / 31.1 |
| thinking (温度 1.0、600 トークン) | 21.6 | 24.8 |

- 日本語の伸び (+5〜7%) は見積もり (+18%) より小さい。写しで下書きの一致が約 2.5 ポイント下がる分と考える。ホスト側の処理は
  同期 1 回あたり約 1.4 ms で、1 ステップの読み戻しは 2 回 (写しの logits と隠れ状態)。
- 9B の「東京の特徴を三つ」の greedy は llama.cpp と一字一句同じのまま。

### 8.25 下書きのサンプリング (2026-11-17)

8.23 の A2。今までの下書きは MTP の argmax で、受理は one-hot の投機的サンプリング (下書きをその確率 `p(d)` で残す) だった。
温度つきでは、下書きを要求のサンプラーで MTP の分布 `q` から引き (`Sampler::draft`、top-k / top-p も同じ)、`min(1, p/q)` で残し、
外れたら `max(0, p − q)` から引く (標準の投機的サンプリング)。受理の割合の期待値は `Σ min(p, q)` で、`p` と `q` が近いほど
one-hot (`p(d)`) より高い。greedy では今までどおり argmax。

- `Model::spec_round` はサンプラーを trait `Speculate` (`draft` と `choose`) で受け取る。`Engine::sampled_drafts` (既定で有効、
  `yaxen --argmax-drafts` で今まで)。
- テスト `sampled_drafts_keep_the_distribution` (`p` = 0.1/0.2/0.7、`q` = 0.5/0.3/0.2 の 4 万回): 出力の頻度は `p`、受理は
  `Σ min(p, q)` = 0.8。9B の greedy (MTP つき) は llama.cpp と一字一句同じのまま。

**速さ** (9B、Q4_K_M、MTP、2 段の出力、温度 1.0 の既定のサンプラー、seed ごとに 1 回):

| | argmax の下書き | 引いた下書き |
|---|---|---|
| 日本の四季 (300 トークン、seed 1/2/3) | 18.9 / 19.4 / 20.9 tok/s | 20.4 / 20.1 / 21.4 |
| リモートワーク (300) | 20.6 / 20.2 / 20.1 | 22.2 / 22.1 / 22.1 |
| Fibonacci のコード (300) | 29.0 / 31.0 / 29.6 | 30.3 / 31.7 / 30.0 |
| 17×23、thinking (600、seed 3/4) | 30.0 / 27.5 | 31.4 / 31.0 |

日本語で +4〜10%、コードで +1〜4%、thinking で +5〜13%。コードは下書きがもともとよく当たる (分布が尖っている) ので差が小さい。

### 8.26 文脈からの下書き (2026-11-17)

8.23 の A3。入力と出力をつないだ列で、最後の 3 トークンが前に現れた最も新しいところの続きを下書きにする (prompt lookup)。

**事前の計測** (9B の greedy の出力を HF のトークナイザで数えた。発火: 直前の n トークンが前に現れる位置の割合、当たり: その
続きが次のトークンと一致する割合):

| | n=2 発火 / 当たり | n=3 | n=4 |
|---|---|---|---|
| 日本語のチャット (188 トークン) | 11% / 29% | 3% / 17% | 1% / 0% |
| コードに型ヒントと docstring を付けて書き直す (500) | 41 / 60 | 32 / 76 | 26 / 82 |
| 文章の要約と原文の引用 (160) | 18 / 43 | 8 / 50 | 4 / 33 |
| thinking (17×23、499) | 44 / 56 | 29 / 56 | 18 / 58 |

n = 3 にした。続きが長くコピーされるところでは 3 個より多く下書きできると効くので、`MAX_CHECKPOINTS` を 3 から 7 にした。
検証のパスの時間 (9B、2 段の出力、20 回の平均): 1 / 2 / 3 / 4 / 5 / 6 / 8 行で 66.4 / 68.6 / 71.8 / 74.8 / 77.8 / 82.3 /
89.9 ms。1 行あたり約 3 ms (`ROW_COST` = 0.045)。チェックポイントのメモリは 9B で約 0.35 GB、27B で約 1 GB (見積もり)。

**作り:**

- `engine::context_drafts(prompt, out, max)`。
- `Model::spec_round` に `given` を足した。文脈の下書きを渡すと、MTP は下書きせずペアを KV に入れるだけ (logits を出さない)。
  下書きは one-hot として同じ受理で検証するので、分布は変わらない。
- ラウンドごとに、MTP の `(1 + a + … + a^k) / (1 + c k)` の最良と、文脈の
  `(1 + a' + … + a'^k) / (1 + c_feed + 0.045 k)` の最良を比べて選ぶ。`a'` (文脈の当たり) は、どちらの下書きを使ったかによらず
  毎ラウンド出たトークンと照らして数える (使わないうちに見積もりが止まらないように)。
- `--context-drafts N` (既定 7、0 で切る)。
- `Model::draft_cost` が粗い写しの大きさで数えていなかったのを直した (9B 0.27 → 0.21)。

**速さ** (9B、MTP、2 段の出力、計測 1 回ずつ):

| | 文脈なし | 文脈あり |
|---|---|---|
| 日本語のチャット、greedy / 温度 1.0 (seed 1, 2) | 21.6 / 20.0, 19.6 | 21.5 / 20.0, 19.6 |
| コードの書き直し (型ヒント)、greedy / 温度 1.0 | 26.8 / 28.7, 25.5 | 28.3 / 28.1, 27.6 |
| 要約と引用、greedy / 温度 1.0 | 22.1 / 22.1, 19.6 | 21.7 / 20.8, 21.2 |
| thinking、greedy / 温度 1.0 | 30.5 / 32.6, 30.9 | 30.1 / 30.9, 30.9 |
| コードの名前の置き換え (全体を出し直す、394 トークン、greedy) | 38.7 | 54.8 |
| 同じ、27B (300 トークン、greedy) | 15.8 | 19.1 |

- greedy の出力はどれも文脈なしと同じ。
- 型ヒントの書き直しでは 186 ラウンド中、文脈の下書きを使ったのは 25 ラウンドで、そのラウンドは平均 4.6 トークン
  (MTP のラウンドは 2.4)。行ごとに書き換わるので、コピーの区間が短い。
- コピーの多い出力 (名前の置き換え) で 9B 1.42 倍、27B 1.21 倍。普通のチャットと thinking では誤差の範囲で変わらない。

### 8.27 Q3_K 以外の量子化: Q4_K_S と IQ4_XS (2026-11-17)

unsloth/Qwen3.5-9B-GGUF の Q4_K_S (5.39 GB) と IQ4_XS (5.17 GB) を取り寄せて比べた (unsloth は imatrix つきで量子化している。
lmstudio-community の Q4_K_M は 5.68 GB)。

**中身** (`GGUFReader`。どれも埋め込みは Q4_K、出力行列は Q6_K):

| | Q4_K | Q5_K | Q6_K | IQ4_XS | 層の重み (出力行列と埋め込みを除く、見積もり) |
|---|---|---|---|---|---|
| Q4_K_M (lmstudio) | 3.55 GB | 0.55 | 1.51 | - | 約 4.21 GB |
| Q4_K_S (unsloth) | 4.11 | 0.43 | 0.83 | - | 約 3.98 |
| IQ4_XS (unsloth) | 0.57 | 0.30 | 0.83 | 3.44 | 約 3.74 |

**IQ4_XS を読めるようにした** (`GgmlType::Iq4Xs`、GPU の `Format::Iq4`、DESIGN §4)。1 ブロック 136 バイト: f16 の `d`、
6 ビットの尺度 × 8 (32 値ごと)、16 個の非線形の値 (`kvalues_iq4nl`) の 4 ビットの番号。値は int8 なので、整数の GEMV と
GEMM にそのまま乗る。

- 番号を値に引く処理が重かった。デコード (9B、512 トークンの後):
  - select で引く版 (1 値あたり約 10 命令): 68.2 ms
  - バイト → 値 2 つの表 (256 個) をワークグループのメモリに置く版: 66.4 ms
  - 表を引かない偽の版 (値は誤り): 61.7 ms
- 表を R 部交互に並べ、レーン `l` が `l % R` 番目を読むようにした。同じ wave のレーンがばらばらの番号を引くとバンクが重なるため。

  | R | 4 | 8 | 16 | 32 |
  |---|---|---|---|---|
  | デコード | 64.2 ms | 64.1 | 61.5 | 71.2 |

  16 部 (16 KB) にした。32 部 (32 KB) では同時に載るワークグループが減る。
- プリフィルの GEMM は表を引かない偽の版でも 284 tok/s で、Q4_K の 316 に届かない。GEMM の表を 1 部に戻しても 273 で変わら
  ないので、同時実行数のせいではない。原因は未解明 (残課題)。

**結果** (9B、2 段の出力。perplexity は 8.20 と同じコーパス 31 チャンク、llama.cpp は `llama-perplexity -c 512 -b 512`、
速さは `llama-bench` の tg128 / pp512。yaxen は `qwen_timing` 512 トークン):

| | yaxen PPL | llama.cpp PPL | yaxen デコード | llama.cpp デコード | yaxen プリフィル | llama.cpp プリフィル |
|---|---|---|---|---|---|---|
| Q4_K_M (lmstudio) | 6.9453 | 6.9505 | 65.7 ms (15.2 tok/s) | 14.41 tok/s | 321 tok/s | 288 |
| Q4_K_S (unsloth) | 6.8741 | 6.8686 | 62.4 ms (16.0) | 15.04 | 317 | 284 |
| IQ4_XS (unsloth) | 6.8866 | 6.8903 | 62.0 ms (16.1) | 15.67 | 270 | 386 |

MTP つきのチャット (300 トークン、日本語 greedy / 温度 1.0 seed 1、コード greedy / 温度 1.0、計測 1 回):

| | 日本語 | コード |
|---|---|---|
| Q4_K_M | 21.5 / 19.9 tok/s | 33.3 / 30.6 |
| Q4_K_S | 22.8 / 21.6 | 32.5 / 35.4 |
| IQ4_XS | 20.6 / 20.9 | 30.8 / 30.4 |

- IQ4_XS の perplexity は llama.cpp と揃い、読み方は正しい。
- いまの yaxen では Q4_K_S が速さでも精度でもいちばん良い。Q4_K_M より perplexity が低いのは imatrix の効果と考える。
- IQ4_XS は 1 行のデコードでは Q4_K_S と並ぶが、プリフィルと MTP つき (検証は複数行の GEMV) では遅い。llama.cpp では IQ4_XS
  のほうが速いので、カーネルに伸びしろがある。

**IQ3_XXS の下調べ** (unsloth の UD-IQ3_XXS、4.02 GB): 中身は IQ3_XXS 2.25 GB (大半の行列)、Q5_K 0.70 (出力行列)、Q3_K 0.44
(埋め込み)、Q6_K 0.33 (`ssm_out`)、IQ4_XS 0.13 (`ffn_down` の 5 層)、IQ2_S 0.07 (`attn_q` と `attn_k` の 6 層)、IQ3_S 0.06
(`attn_output` など)。llama.cpp ではデコード 19.19 tok/s (Q4_K_S の 1.28 倍)、プリフィル 317 tok/s、perplexity 8.4735
(Q4_K_S の 6.8686 より 23% 悪い)。読むには IQ3_XXS、IQ3_S、IQ2_S (格子の表を引く型) が要る。

### 8.28 IQ3_XXS (と IQ3_S、IQ2_S) (2026-11-17)

unsloth の Qwen3.5-9B UD-IQ3_XXS (4.02 GB、中身は 8.27) を読めるようにした。

**手順と確認:**

1. ホストで IQ3_XXS、IQ3_S、IQ2_S を値に戻す (ggml の `dequantize_row_*` の移植、表は `iq_tables.rs`)。値は gguf-py の
   `dequantize` と最大差 0。GPU は当初 Q8 に変換した: 読み込み 25.1 s、デコード 99.2 ms、perplexity 8.4646。
2. IQ3_XXS の GPU の形式 (`Format::Iq3x`)。格子の 1 項目が 4 値で、符号は 7 ビットの番号と偶奇から作る (表は要らない)。
   - デコード: 60.5 ms。表を引かない偽の版は 55.6 ms。
   - 表の写しの数と速さ (計測ごとに ±1.5 ms ぶれる):

     | 写し | 1 | 2 | 4 | 8 | 16 | 32 |
     |---|---|---|---|---|---|---|
     | デコード | 56.8 ms | 57.4 | 55.1、57.2、58.0 | 56.2 | 59.6、60.5 | 69.1 |

     IQ4 (16 部が良かった) と違い、少ないほうが良い。4 部にした。
3. IQ3_S と IQ2_S の GPU の形式。Q8 では `attn_q` (8192×4096、IQ2_S) が 1 回 434 µs、`attn_output` (4096×4096、IQ3_S) が
   219 µs だったのが、172 µs、99 µs になった。

**結果** (9B、2 段の出力。比べる値は 8.27 の Q4_K_S):

| | perplexity (yaxen / llama.cpp) | デコード (yaxen / llama.cpp) | プリフィル 512 (yaxen / llama.cpp) |
|---|---|---|---|
| Q4_K_S | 6.8741 / 6.8686 | 62.4 ms (16.0 tok/s) / 15.04 tok/s | 317 / 284 tok/s |
| UD-IQ3_XXS | 8.4729 / 8.4735 | 53.9〜54.8 ms (18.4) / 19.19 | 283 / 317 |

- greedy の答え (「日本の四季」「リモートワーク」、MTP なし) は llama.cpp と一字一句同じ。
- MTP つきのチャット (300 トークン、greedy / 温度 1.0 seed 1。thinking は 17×23、600 トークン、seed 3):

  | | 日本の四季 | リモートワーク | Fibonacci のコード | thinking |
  |---|---|---|---|---|
  | Q4_K_S | 22.7 / 21.6 tok/s | 22.5 / 22.6 | 32.7 / 35.6 | 31.9 |
  | UD-IQ3_XXS | 25.1 / 25.0 | 26.0 / 23.4 | 34.5 / 35.7 | 32.1 |

  1 行のデコードは 1.15 倍速いが、MTP つきでは日本語で 1.03〜1.16 倍、コードと thinking はほぼ同じ。本体が軽くなった分だけ、
  下書き (MTP 層と出力の粗い写し) のコストの比が上がるためと考える (未確認)。
- 答えの質: llama.cpp の greedy で同じ 2 問を Q4_K_S と並べて読んだ限りでは、どちらも自然な日本語で、内容に目立つ差はない
  (2 問だけの印象)。perplexity は 23% 悪い。

### 8.29 MTP 層を Q4_K に (2026-11-17)

8.28 で UD-IQ3_XXS の MTP つきの伸びが小さかったので、下書きの側を軽くしてみた。MTP 層の行列 (bf16 の safetensors) は
これまで Q8 に変換していた。`Model::load_mtp_as(path, Some(Q4K))` は読み込み時に Q4_K へ量子化し直してから backend に渡す
(`yaxen --mtp-q4k`、qwen_spec の `--mtp-q4k`)。

- 下書き 1 個のコストの見積もり (`draft_cost`、読むバイト数の比): Q4_K_S で 0.293 → 0.268、UD-IQ3_XXS で 0.310 → 0.277。
  残りの大半は出力行列の粗い写し (Q2_K) と検証の 1 行の分で、MTP 層を半分にしても 1 割ほどしか減らない。
- greedy (qwen_spec、200 トークン、2 段の出力、下書き 1/2/3 個) の tok/s、Q8 → Q4_K:

  | | 東京 | Fibonacci | 四季 | TCP/UDP |
  |---|---|---|---|---|
  | Q4_K_S (下書き 2 個) | 24.0 → 25.2 | 31.0 → 31.1 | 22.8 → 22.8 | 27.1 → 27.3 |
  | Q4_K_S (3 個) | 23.1 → 24.9 | 34.4 → 36.5 | 21.5 → 21.7 | 28.1 → 28.7 |
  | UD-IQ3_XXS (2 個) | 24.7 → 25.5 | 33.3 → 34.5 | 25.3 → 25.2 | 28.9 → 29.6 |
  | UD-IQ3_XXS (3 個) | 23.2 → 23.9 | 33.8 → 35.9 | 23.8 → 23.5 | 28.9 → 30.7 |

  出力は Q8 のときと同じ。受理率は 1〜4 ポイント下がる (四季の下書き 1 個では 69% → 60%、65% → 59%)。
- チャット (`yaxen chat`、既定の温度とサンプリングした下書き、3 回ずつ。seed が固定で 3 回とも同じ値になったので、差は
  速さではなく引いた文の違いを含む):

  | | 四季 (300) | Fibonacci (300) | thinking (りんご、400) |
  |---|---|---|---|
  | Q4_K_S、Q8 → Q4_K | 22.0 → 22.1 tok/s | 29.7 → 31.4 | 29.9 → 32.0 |
  | UD-IQ3_XXS、Q8 → Q4_K | 25.4 → 24.5 | 35.2 → 34.5 | 33.0 → 32.1 |

- 結論: greedy で 0〜6% 速くなるが、受理率が少し下がるのでサンプリングでは文によって前後する。既定は Q8 のまま、
  `--mtp-q4k` を選べるようにだけしておく。下書きのコストを大きく減らすには、粗い写しの側 (語彙 248k 行) を小さくする必要がある。

### 8.30 MoE: Qwen3.5-35B-A3B (2026-11-17)

PDF や EPUB の要約に使える大きめのモデルとして、ユーザーの指示で MoE の対応を入れた。Qwen3.5-35B-A3B (unsloth の Q4_K_M、
20.5 GiB、GGUF の architecture `qwen35moe`) は qwen35 と同じ層の並び (DeltaNet と gated attention、40 層) で、FFN だけが
256 個のエキスパート (中間 512) から 8 個を選ぶ MoE と共有エキスパート (中間 512、sigmoid のゲート) に替わる。型はエキスパートの
gate/up が Q4_K、down が Q5_K、共有エキスパートと attention が Q8_0、ルーターが F32、出力が Q6_K。

- 計算は llama.cpp の `qwen35moe` (`build_moe_ffn`、softmax のゲート、選んだ分で正規化、共有エキスパートは sigmoid) に合わせた。
  `QwenOps::moe` を足し、CPU 参照と GPU の両方に書いた。
- GPU (`ops/moe.rs`): ルーター (bf16、`[257, 2048]`、共有エキスパートのゲートの行つき) の積、`moe_route` (上位 8 個と softmax)、
  エキスパートの gate/up (SwiGLU つき) と down を整数の GEMV の変種で、`moe_combine` で重み付きの和。エキスパートの行列は
  `[experts * 行, k]` の 1 本の行列で、GEMV はエキスパートの番号から行の起点を決める。
  - 最初の版は (トークン, エキスパート) の組ごとに 1 行の GEMV だった。デコードはこれで足りるが、プリフィルは組ごとにエキスパートの
    重みを読み直し、perplexity の計測 (全行の logits つき) で 94 tok/s (llama.cpp の pp512 は 388)。
  - 16 行以上のパスでは `moe_tiles8` (1 ワークグループ) が組をエキスパートごとに 8 組ずつのタイルにまとめ (組の順を保つ)、
    タイルごとに重みを 1 回読む: 94 → 234 tok/s。タイル 16 は 512 で 361.7、4k で 332.0 tok/s と、8 (369.5、339.9) より遅かった。
- 正しさ: perplexity (corpus_all、512 のチャンク) は yaxen 4.9545、llama.cpp 4.9546。GPU と CPU 参照のカーネル単体の比較
  (`moe_matches_host`、8192 組を超えるパスを含む) も一致。greedy の答えは「東京の特徴を三つ」で 30 トークンほど同じ後に
  「経済・文化」と「経済・政治」で分かれた (int16 の活性と bf16 のルーターでの僅差の逆転と見る。perplexity は揃う)。
- 速さ (qwen_timing、llama-bench は同じ GGUF):

  | | yaxen | llama.cpp |
  |---|---|---|
  | プリフィル 512 / 4,096 / 12,288 | 369.5 / 339.9 / 270.8 tok/s | 388.5 / 372.2 / - |
  | デコード (文脈 512 / 4k) | 24.7 / 23.3 tok/s | 23.3 (tg128) |

- 要約の試し (坊っちゃん 1〜3 章、12,269 トークン、温度 0.7、thinking なし): yaxen は読み込み 47.1 s (260 tok/s)、生成 19.4 tok/s。
  llama.cpp (llama-server) は 37.3 s (329 tok/s)、21.2 tok/s。同じ課題で 27B (yaxen) は 166 s と 6.5 tok/s、9B は 51 s と 16.1 tok/s。
  内容は 1 回ずつの比較で 27B が最も正確、35B-A3B は筋はおおむね正しいが細部に誤り、9B は本文にない筋を作った。
- 残り: 長いプリフィルの差 (12k で約 2 割)、35B-A3B の MTP 層 (HF の `mtp.*` に MoE の層がある)。

### 8.31 35B-A3B の高速化 (1): デコードの attention、MoE の GEMM の試み (2026-11-17)

- 8.30 のコミットではエキスパートの GEMV のタイルが 16 のままだった (測った 8 より遅い)。8 に戻した。
- 長い文脈の比較 (llama-bench、同じ GGUF): プリフィル 12,288 で llama.cpp 338.8 / yaxen 275.0 tok/s。デコードは文脈 12k で
  llama.cpp 21.60 / yaxen 19.8 tok/s (文脈 512 からの増え方が llama.cpp 3.4 ms、yaxen 10 ms)。
- `YAXEN_PROFILE=2` は同期の間の最初の 2048 ディスパッチ (`profile::MAX_TIMED`) しか測らない。プリフィルを 1 回の呼び出しで
  流すと最初の 2 チャンクほどしか数えないので、qwen_timing に `--sync-chunks` (チャンクごとに同期) を足した。12k のプリフィルの
  内訳 (計測のオーバーヘッドで膨らんだ時間の比): エキスパートの GEMV 40%、プリフィルの attention (`qw_attn_tile`) 26%、
  密な行列の int8 GEMM 18%。
- **デコードの attention** (`qw_attention`): キーの 8 レーンがそれぞれ連続した 32 次元を受け持っていたため、ワークグループの
  メモリの q を 128 バイトおきに読み、8 重のバンク衝突になっていた (8.19 と同じ形)。受け持ちを `sl + 8 i` (f16 は
  `2 sl + 16 i` の対) に変えた。35B-A3B の文脈 12k のデコードが 50.5 → 46.5 ms (19.8 → 21.5 tok/s、llama.cpp 21.6)。
  9B の 16k は 79.2 → 78.2 ms (KV ヘッドが 4 あり、もとから衝突の影響が小さい)。
- **エキスパートの積を int8 GEMM で (やめた):** 組をエキスパートごとに 32 行のタイル (`gemm_int` の tn = 2) に並べ、x の行を
  集めながら量子化し、タイルのエキスパートの行を読む GEMM の変種を書いた。perplexity は 4.9510 (int8 の活性、GEMV の版は
  4.9545)。速さはプリフィル 512 / 4k / 12k で 363.6 / 333.9 / 269.8 tok/s と、タイルの GEMV (369.5 / 339.9 / 275.0) より遅い。
  1 層 (512 行) で gate/up 8.7 ms (GEMV 5.8)、down 5.3 ms (GEMV 7.0)、量子化と並べ替えに約 2 ms。エキスパートあたり平均 16 組
  なので 32 行のタイルは実際の 2.3 倍の行を計算する (GEMM 自体は約 4.6 TOPS 出ている)。差分は残さない。
- 12k での llama.cpp との差 (1 チャンク 0.35 s) のうち約 0.28 s は文脈に比例する: 残りの差の大半はプリフィルの attention
  (12k で 1 層 49 ms、約 1 TFLOPS)。

### 8.32 35B-A3B の高速化 (2): down の GEMV を 16 レーンで 1 行 (2026-11-17)

- 8.31 のプロファイルで、エキスパートの down (`[2048, 512]`、Q5_K) が gate/up (`[1024, 2048]`、Q4_K、バイト数は 1.6 倍) より
  遅かった (プリフィル 1 層 7.0 ms と 5.8 ms、デコード 96 µs と 121 µs)。整数の GEMV は 32 レーンで 1 行、1 レーンが 32 値の
  ブロックを順に受け持つので、K = 512 (16 ブロック) では半分のレーンが遊ぶ。
- `gemv_int::source_moe` に `half` (16 レーンで 1 行、ワークグループで 16 rw 行) を足し、エキスパートの down を K <= 512 で
  これにした (タイルの版とインラインの版の両方)。
- プリフィル down 1 層 (2048 行のチャンクごとの計測) 4.5 ms、デコード down 96 → 78.6 µs。
- qwen_timing (35B-A3B Q4_K_M): プリフィル 512 / 4,096 / 12,288 が 369.5 / 339.9 / 275.3 → 425.9 / 385.1 / 307.2 tok/s
  (llama.cpp 388.5 / 372.2 / 338.8)、デコード (文脈 512) 25.1 → 25.3 tok/s、2 段の出力つきで 26.5 tok/s。perplexity は
  4.9545 のまま。
- (試してやめた) タイルの数: 16 組は 512 / 4k で 414.5 / 375.7 tok/s と、8 組 (425.9 / 385.1) より遅いまま。
- (試してやめた) プリフィルの attention (`qw_attn_tile`) で、スコアの後に V を K の場所 (ワークグループのメモリ) へ載せ替えて
  タイルの全行で読む形: 4k / 12k で 323.5 / 210.5 tok/s (今の形は 385.1 / 307.2)。V は各行がキャッシュから読むほうが速い。

### 8.33 プリフィルの attention を行列コアで (2026-11-17)

12k のプリフィルで llama.cpp との差の大半がプリフィルの attention (`qw_attn_tile`、f32、12k で 1 層 49 ms、約 1 TFLOPS) にあった
(8.31)。ユーザーの指示で 16x16x16 の cooperative matrix (Vulkan の `KHR_coopmat`、f16 の入力と f32 の累積) で書き直した。

- **素の速さ** (`tests/coop_probe.rs`): 780M で `coopMultiplyAdd` は約 12 TFLOPS (ワークグループ 256、累積 4 本)、f32 の FMA は
  5.7 TFLOPS。サブグループは 64 レーン。
- **形** (`qwen::shaders::attn_coop`): (32 行のタイル, q ヘッド) ごとに 128 レーン、32 キーずつ `S = Q Kᵀ` と `O += P V`。O の累積は
  サブグループのレジスタにあって行ごとに掛け直せない (WGSL の行列に要素の操作はない) ので、オンライン softmax をやめ、1 パス目で
  行の最大値を求め、2 パス目でその値に対して `P = exp(S - max)` を取る (S は 2 回計算する)。
- **経過** (4k のプリフィル、`--sync-chunks` の 1 層あたり、前の f32 のタイルは 16.3 ms):
  1. Q、K、V をワークグループのメモリへ写してから行列として読む: 68 ms。行の間隔 512 バイトで 16 行が同じバンク: 264 に
     詰め物をして 49 ms。行列の積を外しても変わらず、KV の読み込みを外すと 24 ms: 写す部分 (f16 の 1 要素ずつの書き込み) が重い。
  2. K と V を arena から直接行列として読む (32 キーのブロックは 1 ページ内の連続したスロット): 11.5 ms。ヘッドを先にディスパッチ
     (同じ KV ヘッドの q ヘッドが並んで走る): 10.7 ms。
  3. (やめた) 64 キーのブロックと S の累積 4 本: 19.9 ms。S の累積 2 本で Q の読み込みを共有: 14.5 ms。KV ヘッドの 8 ヘッドを
     1 ワークグループ (512 レーン、wgpu の既定の上限 256 を上げて) にまとめ K と V を共有: 12.2 ms (レジスタ 248 本、Q を行列で
     16 個持つと wave64 の A 行列は 1 個 8 本)。V をワークグループのメモリに写す: 14.6 ms。
  4. ISA (`RADV_DEBUG=shaders,shaderstats`) で、V の行列の読み込みが 1 レーン 16 回の 16 ビットの読み出し (V はキーの方向に
     飛び飛び) になっていたが、128 ビットの読み込みに置き換えても (値は誤り) 10.7 → 10.0 ms で、律速ではない。レジスタ 256 本、
     ワークグループのメモリ 27.6 KB で SIMD あたり 4 サブグループ。Q を f16 の作業用バッファから行列として読む形にして 9.9 ms
     (レジスタ 96 本、SIMD あたり 10)。占有率を上げても変わらない。
  5. 切り分け: S の積を外すと 5.9 ms、P V を外すと 8.6 ms。S の積の鎖を 4 本に分けても変わらない。律速は行列の読み込み: wave64 の
     行列は 1 レーン 32 バイト (2 重に持つ) で、1 回の積に A と B を 1 回ずつ読むと 4k の 1 呼び出しで約 9 GB、CU のキャッシュの
     帯域で約 4.6 ms。S を「サブグループが次元の一部を受け持ち、4 タイル (2 ストリップ x 2 キー群) を Q と K の行列を 2 回ずつ使って」
     計算し部分和を面ごとに書いて softmax で足す、P V を「V の行列を 2 ストリップで、P の 4 行列をブロックで 1 回」にして 7.0 ms。
- **0 との積が 0 にならない:** f16 の KV で `two_sequences_in_one_pass_match_alone` が落ちた (相対 4.6e-5)。2 本目の系列のあと
  同じ系列をもう一度流すと結果が変わり、同じ長さの別の系列のあとでは変わらない: 系列の長さを超えたスロット (マスクする位置) に
  残る他の系列の V が漏れていた。V の読み込み先を有効なキーに固定すると消え、K では消えない。プローブで、A の 0 の列に対する
  B の行を -3 にすると積が 6e-8 ずれる (+1、1234.5、6e4 ではずれない): この行列コアは 0 との積でも B の値で丸めが変わる。
  `qw_v_tail` が attention の前に、各系列の最後の行から 32 の倍数までの V (書き込みでその系列のページになっている) と、MTP の層の
  位置 0 (書かれない) の V を 0 にする。テストに「別の系列のあとで同じ系列が同じ結果になる」を足した。
- **結果** (qwen_timing、同じ GGUF、llama-bench):

  | | yaxen (前 → 今) | llama.cpp |
  |---|---|---|
  | 35B-A3B プリフィル 512 / 4,096 / 12,288 | 425.9 / 385.1 / 307.2 → 424.8 / 412.4 / 371.3 | 388.5 / 372.2 / 338.8 |
  | 9B (lmstudio Q4_K_M) 512 / 4,096 / 16,384 | (f16 の KV で 16k 233.4) → 311.3 / 305.7 / 279.8 | 287.8 / 283.7 / 259.5 |
  | 9B (unsloth Q4_K_S) 4,096 / 16,384 | 305.4 / 237.5 → 319.0 / 288.1 | |
  | 27B 512 / 4,096 / 16,384 | (f16 の KV で 16k 72.2) → 93.2 / 92.1 / 85.2 | 86.6 / 83.6 / 76.9 |

  perplexity は 35B-A3B 4.9545 → 4.9546、9B (Q4_K_S) 6.8741 → 6.8748 (Q と P の f16 の丸め)。坊っちゃん 1〜3 章の要約
  (12,269 トークン) の読み込みは 35B-A3B で 41.0 → 34.4 s (llama-server 37.3 s)。
- 足したもの: `GpuBackend::debug_time_wgsl` と `debug_run_wgsl` (任意の WGSL の時間と結果、テスト用)、`tests/coop_probe.rs`、
  `YAXEN_ATTN_COOP=0` (前のカーネル)。

### 8.34 PDF と EPUB の要約 (`yaxen summarize`) (2026-11-17)

ユーザーの用途 (日本語の PDF や EPUB の理解と要約) のための仕組み。`yaxen summarize MODEL FILE [-o OUT.md]`。

- 読み込み (`crates/yaxen/src/doc.rs`):
  - PDF は poppler の `pdftotext -enc UTF-8` で、ページ (改ページ文字) ごとの節にする。行は段落につなぎ直す (日本語は改行を
    消し、ラテン文字は空白)。ページの最長の行の 8 割に満たない行 (見出し、段落の終わり) と空行で段落を切る。題は `pdfinfo` の
    Title。文字がページあたり 20 字に満たなければスキャンした PDF とみなし、OCR (NDL OCR-Lite など) の出力のテキストを渡すよう
    案内して止める。
  - EPUB は zip (`zip` クレート 8) の `META-INF/container.xml` → OPF の manifest と spine の順に XHTML を読む。`h1`〜`h5` で章に
    分け (青空文庫の XHTML は章が `h4`)、本文の無い見出しは次の章の題に足す。ルビの読み (`rt`、`rp`)、`script`、`style` は
    落とし、`p`、`br`、`div` などで改行。題は `dc:title`。XML は小さな字句解析で読む (依存を増やさない)。
  - それ以外は UTF-8 のテキスト。
- 要約 (`crates/yaxen/src/summarize.rs`): 節を順に `--part-tokens` (12000) 以下、同じくらいの大きさの部分にまとめる (部分の数を先に
  決める。長い節は段落、行、文字の順で切る)。部分ごとに「話の流れや主張、事実・数値・人物を落とさず 400 字程度」で要約し、部分の
  要約から全体 (800 字程度の段落と 5〜10 項目の箇条書き) を書く。部分の要約が `--part-tokens` を超えれば、半分の大きさの組に分けて
  まとめ直す (段階的)。システムプロンプトで本文にないことを書かないよう指示。温度 0.7、top_p 0.8、top_k 20、thinking なし。
  出力は Markdown (全体、部分ごと)。`--dry-run` で分け方だけを見る。
- 試し (35B-A3B Q4_K_M、2 段の出力):
  - 青空文庫の坊っちゃんの XHTML (ルビ 343 箇所) から作った EPUB: 11 節、56,776 トークン、6 部分 (8.5k〜11.3k)。部分ごとに 30〜46 s、
    全体 43 s、読み込みを含め 5 分 6 秒。筋はおおむね正しいが細部に誤り (「高知を去り」「赤シャツこと校長」など)。
  - 1〜3 章を pycairo で組んだ 11 ページの PDF: 12,174 トークン、2 部分、計 1 分 22 秒 (読み込み 21 s を含む)。
  - 黒い四角だけの PDF は OCR の案内で止まる。

### 8.35 自分のプロンプトで読ませる (`yaxen review`) (2026-11-17)

ユーザーの例: 技術記事の下読み (編集者が読む前に、注目点、価値の候補、想定読者、別の読み方、確かめたいことを幅広く洗い出す
プロンプト)。要約 (`summarize`) とは別のサブコマンドにした (ユーザーの案)。

- `yaxen review MODEL FILE [--prompt PROMPT.md]`: プロンプトをシステムプロンプト、文書 (`doc.rs` の読み込みを共有) をユーザーの
  メッセージにする。既定のプロンプトはユーザーの下読みのもの (`crates/yaxen/src/review_prompt.md`)。`--part-tokens` (16000) に
  収まらない文書は部分ごとに「指示の出力内容の各項目に使えそうな材料 (具体的な記述、主張、例、数値、コード) のメモ」を取らせ、
  メモ全体から指示どおりの出力を作らせる。`summarize.rs` の分割と生成 (`split`、`Gen`) を共有した (システムプロンプトを引数に)。
- Markdown のテキストは最初の `# 見出し` を題にする。
- 試し (35B-A3B、HISTORY 8.33 の節を記事に見立てた 1,887 トークン): 1 回で 4,936 字、109 s、指示の 6 節がそろい、切り分けの実験や
  0 との積の問題など記事の具体的な記述に結びついていた。読み違いもある (試してやめた 512 レーンの形を採用した工夫として挙げる)。
  `--part-tokens 1000` で 3 部分に分けた経路: メモ 3,400〜4,200 字ずつ、全体 4,653 字、計 6 分 20 秒。

### 8.36 GPU の特性の計測 (`tests/gpu_probe.rs`) (2026-11-17)

ユーザーの依頼で、8.33 の `coop_probe` を GPU の特性をまとめて表示するテストに広げた (`gpu_probe`、`coop_probe` は改名)。
Gemma 4 の移植などで設計に迷ったときの参照と、ほかの機械との比較のため。テスト用の口 (`debug_time_wgsl`、`debug_run_wgsl`) が
コンパイルするカーネルに、バインドグループのキャッシュがぶつからないよう 1 つずつ番号を振るようにした。

780M (RADV) の値 (3 回の最良):

| 項目 | 値 |
|---|---|
| メモリの読み出し (512 MiB を vec4 で) | 80.3 GB/s |
| メモリの書き込み | 74.2 GB/s |
| f32 の FMA (vec4、独立な鎖 4 本) | 5.72 TFLOPS |
| f16 の FMA (vec4、`v_pk_fma_f16`) | 6.58 TFLOPS |
| int8 の内積 (`dot4I8Packed` → `v_dot4_i32_iu8`、1 回 4 積和) | 15.1 TOPS |
| 行列コア 16x16x16 (f16 → f32、256 レーン、累積 4 本) | 14.8 TFLOPS |
| ワークグループのメモリ (vec4、隣のレーンが 16 バイト先) | 1.90 TB/s |
| 同じ、128 バイト先 (8 重のバンク衝突) | 0.26 TB/s |
| 空のディスパッチ (1 ワークグループ) | 1.37 µs |

- これまで DESIGN に「整数の内積命令なし」と書いていたのは誤り: ISA に `v_dot4_i32_iu8` があり、`dot4I8Packed` はその 1 命令に
  なる (llama.cpp の `int dot: 0` は Vulkan の拡張 `VK_KHR_shader_integer_dot_product` の有無)。DESIGN を直した。
- f16 は 2 個まとめた演算になるが f32 の 1.15 倍にとどまる (f32 も 2 命令を同時に発行しているためと見る、未確認)。
- 8.33 の行列コアの値 (約 12 TFLOPS) は 1 回の計測。3 回の最良では 14.8。

### 8.37 運用前の確認と Gemma 4 26B-A4B との比較 (2026-11-18)

**確認** (35B-A3B Q4_K_M):

- `yaxen serve` に 3 つの要求を同時に送った greedy の答え (MoE の行をまとめて計算) は、1 つずつ送ったときと一字一句同じ。
- 日本語の bits/char (坊っちゃん全文 89,002 字、llama-perplexity、文脈 2048、トークン数は llama-server の `/tokenize`):

  | | トークン / 字 | PPL | bits/char |
  |---|---|---|---|
  | Qwen3.8-27B Q4_K_M | 0.637 | 23.23 | 2.892 |
  | Qwen3.5-35B-A3B Q4_K_M | 0.637 | 26.21 | 3.003 |
  | Qwen3.5-9B Q4_K_S | 0.637 | 33.98 | 3.241 |

  要約の正確さの印象と同じ順。(坊っちゃんは学習データに含まれている見込みが高く、値そのものより順を見る。)
- 検証の行を増やしたパスの時間 (qwen_timing に `--rows N,..` を足した、2 段の出力、文脈 512):

  | 行 | 1 | 2 | 3 | 4 | 8 |
  |---|---|---|---|---|---|
  | 35B-A3B (MoE) | 37.6 ms | 47.3 (1.24) | 56.8 (1.49) | 65.8 (1.73) | 103.6 (2.72) |
  | 9B (密) | 62.1 | 63.2 (1.01) | 65.2 (1.05) | 66.8 (1.07) | 78.9 (1.27) |

  MoE は行ごとに別のエキスパートを読み、1 行 24% 増える (8.33 の後の見積もり約 3 割)。35B-A3B では MTP や文脈からの下書き
  (今は MTP がないと使われない) の伸びが限られる。
- 3 万トークン: yaxen のプリフィル 301.7 tok/s、その文脈のデコード 17.9 tok/s (llama-bench は 268.7 と 19.04)。GTT の最大
  21.2 GiB (上限 30.3 GiB)。Gemma 4 (13.4 GiB) と同時には載らない。

**Gemma 4 26B-A4B** (google の QAT Q4_0 GGUF、13.43 GiB、Apache-2.0、llama.cpp の `gemma4`):

- 構成: 30 層、窓 1024 の局所 attention 5 層ごとに全文の attention 1 層、ヘッド次元 256 (全文は 512、K と V が共通)、128 個から
  8 個のエキスパート (中間 704) と密な MLP、GELU、logit の softcap 30、語彙 262,144。12B と 31B は密 (MoE なし) で同じ attention、
  E2B と E4B は層ごとの埋め込み入力と KV の共有を持つ。
- 速さ (llama-bench): プリフィル 512 / 4096 が 472.2 / 432.6 tok/s、デコード 27.70 tok/s (35B-A3B は 388.5 / 372.2、23.3)。
- 同じ課題 (llama-server、温度 0.7、top_p 0.9、top_k 40、seed 1、thinking なし):

  | | 35B-A3B | Gemma 4 26B-A4B |
  |---|---|---|
  | 坊っちゃん 1〜3 章の要約 (約 1.2 万トークン) | 67 s、948 字 | 62 s、868 字 |
  | 技術記事の下読み (8.33 の節、review の既定のプロンプト) | 123 s、5,073 字 | 54 s、2,141 字 |

  - 要約: 35B-A3B は本文にない筋 (「ついに授業を放棄して帰宅」) や誤り (山嵐が主人公を「山嵐」と呼ぶ) が混ざる。Gemma は
    誤りが少なく (兄を「女形に憧れ」とした程度)、親父、亭主、生徒も拾った。
  - 下読み: 35B-A3B は項目が多く幅広いが、記事にない作り話 (「6 つのステップ」「12k で 10 ms ほどの短縮」) や関係の薄い論点
    (Swin Transformer) が混ざる。Gemma は短く、どの項目も記事の記述に沿うが、想定読者 3 つなど幅は狭い (プロンプトは「できる
    だけ幅広く」)。
- llama-perplexity で Gemma 4 の PPL を測ると、坊っちゃんで 1574.6、ドイツ語と英語の corpus で 1027 (35B-A3B は 2.98) と桁が
  違う。生成は正常で BOS も付く設定 (`add_bos_token`) なので、計測のほうが Gemma 4 で正しく動いていないと見る (未解決)。
  bits/char は比べられなかった。

### 8.38 Gemma 4 26B-A4B (1): トークナイザ、チャットの形式、CPU の参照 (2026-11-18)

8.37 の比較を受けて、ユーザーの指示で Gemma 4 26B-A4B (google の QAT Q4_0 GGUF) の移植を始めた。エンジン、サーバ、
`summarize`、`review` をそのまま使えるよう、`yaxen-qwen35` の `Model` に Gemma 4 の層を足す形にした。

- 計算 (llama.cpp の `gemma4.cpp` に合わせる): 埋め込みに `sqrt(2816)`。層は 30 (窓 1024 の局所 attention 5 層ごとに全文の
  attention 1 層)。attention の前に RMSNorm、q と k はヘッドごとに重みつきの RMSNorm、v は重みなしの RMSNorm、スコアの
  スケールは 1 (`1/sqrt(d)` を掛けない)、出力のゲートはない。局所の層はヘッド次元 256、KV ヘッド 8、RoPE は theta 1e4 で
  全次元 (NeoX の半分割)。全文の層はヘッド次元 512、KV ヘッド 2、v の射影が無く k の射影 (norm と RoPE の前) を v に使う、
  RoPE は theta 1e6 で `rope_freqs` (先頭 64 対が 1、残りは 1e30 で回らない) が周波数を割る。attention の出力の後に RMSNorm
  して残差。FFN は全層で、密な MLP (GELU、前後に RMSNorm) とエキスパート (128 個から 8 個、中間 704、GELU、エキスパートごとの
  出力の係数 `ffn_down_exps.scale`、前後に RMSNorm) を並べて足し、RMSNorm して残差、層の出力にスカラー
  (`layer_output_scale`) を掛ける。ルーターの入力は `rmsnorm(x) / sqrt(2816) * ffn_gate_inp.scale`。最後の logits は
  `30 tanh(x / 30)`。出力行列は埋め込み (Q6_K) と共有。
- トークナイザ (`tokenizer.rs`、GGUF の `gemma4`): SentencePiece 風の BPE。空白を `▁` にし、改行の連なりとそれ以外の連なりに
  だけ分け、連なりの文字 (語彙に無い文字は `<0xXX>` のバイト) を順位で結合する。改行だけの連なりが語彙にあればそのトークン。
  記号、日本語、改行、絵文字、坊っちゃん 3,000 字を含む 11 の文で llama-server の `/tokenize` と一致。
- チャットの形式 (`chat::Format`): `<bos><|turn>system\n..<turn|>\n<|turn>user\n..<turn|>\n<|turn>model\n`、thinking なしでは
  `<|channel>thought\n<channel|>` を付け、ありではシステムの先頭に `<|think|>`。止めるトークンは `<turn|>` と `<eos>`。思考は
  `<|channel>thought\n..<channel|>`。`repl`、サーバ、`summarize` と `review` が形式を使う。
- `QwenOps` に `attention` (`AttnSpec`: ヘッド、ヘッド次元、窓、どちらの RoPE か、スケール)、`matmul_glu_act` (`Act::Gelu`)、
  `scale` を足し、`moe` をルーターの入力を別に取る形に (共有エキスパートは任意、`act`、`expert_scale`、`shared_gate`)。
  KV の 1 スロットは最も広い層の幅 (`Config::kv_dim`、Gemma は局所の層の 8 x 256)。
- CPU の参照: 26B を f32 にすると 100 GB を超えるので、量子化した行列は行を読むときに展開する (`ops::Data::Quant`)。
  greedy で「東京の特徴を三つ、簡潔に挙げてください。」の 80 トークンが llama.cpp と一字一句同じ (1.1 tok/s)。
- GPU はまだ (Gemma の演算は止まる)。

### 8.39 Gemma 4 26B-A4B (2): GPU (2026-11-18)

8.38 の CPU の参照に続けて、Gemma 4 の演算を GPU に載せた。

- 足したカーネル: `gelu_glu` (GELU の GLU)、`scale` (層の出力のスカラー)、`gm_prep` (q と k の重みつき RMSNorm、v の重みなしの
  RMSNorm、2 種類の RoPE、KV への書き込み。全文の層は k を v にも使う)、`gm_attention_g{G}_d{256,512}` と `gm_attn_combine`
  (デコード型の分割 attention、窓つき)。MoE はルーターの入力を別に取り、GELU、エキスパートごとの係数、共有エキスパートなしに
  対応 (`MoeArgs`)。KV の 1 スロットは最も広い層の幅 (局所の層の 8 x 256)。
- プリフィルの局所の層 (ヘッド次元 256) は行列コアの attention (`qw_attn_coop`) に窓と出力ゲートの有無を足して使う。
- エキスパートの積に整数の GEMM の経路を足した (`gemme1_2`): エキスパートあたり平均 24 組以上のパス (Gemma の 128 個では
  384 行から) で、組をエキスパートごとに 32 組のタイルにまとめ (`moe_tiles32` が各組のタイル内の行も返す)、活性を int8 に丸めて
  密なプリフィルと同じ GEMM で計算する。`moe_combine` はその行の並びから足す。35B-A3B (256 個) は 768 行から使うが速さは
  変わらない (512 / 4,096 で 425.4 / 410.2 tok/s、前は 424.8 / 412.4)。int8 の丸めで host との差は最大値の 0.7〜0.8% (GEMV の
  経路は 0.01% 程度)、テストの許容をこの経路だけ 1.5% にした。
- 不具合 1 つ: 係数の無いモデル (Qwen) で、ルーターのカーネルの係数の束縛に書き込み先の `ids` を渡していた (同じバッファを
  読み書きと読み取りで束縛し wgpu が拒む)。logits を渡すようにした。`tests/kernels` の `moe_matches_host` で見つかった
  (Gemma 版の `gemma_moe_matches_host` も足した)。
- 合っているか:
  - greedy で「東京の特徴を三つ、簡潔に挙げてください。」の 80 トークンが llama.cpp と一字一句同じ。2,399 トークンのプロンプト
    (坊っちゃん) の要約は 2 文目の途中まで同じ (この 2 つは局所の層の行列コアとエキスパートの GEMM を入れる前)。
  - 次のトークンの確率 (`examples/top_probs`、坊っちゃん冒頭の 139 トークン): 1 位「んで」が GPU 0.477、GPU の f32 0.477、
    CPU 0.484、llama.cpp 0.560。上位 5 個の顔ぶれはどれも同じ。1,719 トークン (エキスパートの GEMM を通る) では上位 4 個の
    順が llama.cpp と同じ (1 位「、」が 0.331 と 0.427)。
  - `qwen_vs_cpu` (GPU の f32 の行列積と CPU、40 トークン): 隠れ状態の相対誤差が最終層で 0.1〜0.17、argmax は 33〜38 / 40 で
    一致し、許容 (5e-2) を超える。誤差は特定の行 (層 5 で 1 行だけ 5.7e-2) から始まって広がるので、エキスパートの選択が際どい
    行で入れ替わったものと見る (ルーターの重みを CPU で bf16 に丸めても変わらなかった)。確率で見ると上のとおり揃うので、
    このテストは Gemma では通らないままにした。
- 速さ (`qwen_timing --two-stage`、f16 の KV):

  | | プリフィル 512 / 4,096 (tok/s) | デコード (文脈 512 / 4k) |
  |---|---|---|
  | 局所の層を行列コア、エキスパートは GEMV のタイル (8 組) | 380.7 / 311.2 | 26.6 / 25.1 |
  | エキスパートを GEMM (32 組) | 410.5 / 332.2 | 26.6 / 24.6 |
  | llama.cpp (llama-bench、8.37) | 472.2 / 432.6 | 27.70 |

  - 行列コアを使う前は、2,399 トークンのプロンプトで 192.5 tok/s だった (`yaxen chat` の表示)。
  - GEMV のタイルを 16 組にすると遅くなった (370.6 / 306.0)。
  - 4,096 の内訳 (`YAXEN_PROFILE=2 --sync-chunks`、13.2 s): エキスパートの gate/up の GEMM 24%、全文の層の attention
    (`gm_attention_g8_d512_kvh`、分割型) 18%、エキスパートの down の GEMM 12%、局所の attention (行列コア) 5%。全文の層の
    attention が文脈とともに伸びるので、次はヘッド次元 512 の行列コアの attention。
- `yaxen chat` で日本語の一文の答えが 29.0 tok/s。

### 8.40 Gemma 4: 全文の層の attention を行列コアに、デコードの内訳 (2026-11-18)

- `qw_attn_coop` をヘッド次元で引数化した (`qw_attn_coop_d512`)。16 次元の塊が 32 になり、subgroup ごとの O の累積も倍
  (2 subgroup で 16x16 の行列 32 個)。Gemma 4 の全文の層 (ヘッド 16、KV 2) のプリフィルがこれを通る。
- 速さ (`qwen_timing --two-stage`、f16 の KV、1 回):

  | | プリフィル 512 / 4,096 / 12,288 (tok/s) | デコード (文脈 512 / 4k / 12k) |
  |---|---|---|
  | 8.39 (全文の層は分割型) | 410.5 / 332.2 / - | 26.6 / 24.6 / - |
  | 全文の層も行列コア | 413.8 / 389.3 / 350.9 | 26.4 / 24.9 / 22.7 |
  | llama.cpp (llama-bench、`-fa 1`) | 472.2 / 432.6 / 378.72 | 27.70 / 24.11 (d4096) / - |

- 精度: 行列コアの経路と分割型の経路を CPU (f32) と比べた (坊っちゃんの 1,100 トークン、GPU の行列積は f32、KV は f16)。
  両方とも層ごとの相対誤差が同じ (層 1 で 3.7e-3、層 7 で 2.5e-2、行の中央値も 3.5e-3 / 1.1e-2 で同じ)。行列コアの経路だけが
  離れているわけではない。Gemma 4 は丸めの違いを層ごとに広げるモデルで、GPU の 2 つの経路の間でも最終層では行の中央値で
  0.3 まで開く (Qwen3.5-9B は全層で 1.4e-2 以下)。数行が大きく跳ねるのはエキスパートの選択の入れ替わりと見る。
  - 次のトークンの確率 (1,719 トークン、`top_probs`) の 1 位「、」: 行列コア 0.315、全文の層だけ分割型 0.331、行列コアなし
    0.435、llama.cpp 0.427。1 か所の値はこの程度に揺れる。
  - 分割型のカーネルで q を f16 に丸めても差は変わらず、q の丸めは原因ではない。差は窓の前後の行で同じ大きさで、窓の扱いの
    誤りでもない。
  - `qwen_ppl` (4,096 ずつ 4 区切り、坊っちゃん): 494.8 / 488.5 / 492.4 (誤差 ±23)。区切りの先頭を `<bos>` にすると
    (llama-perplexity と同じ) 1803.6 / 1840.0 / 1793.2 で、llama-perplexity の 1574.6 と同じ桁。Gemma 4 の PPL が高いのは
    yaxen の計算ではなくモデル (か計測の設定) の性質。`qwen_ppl` は Gemma 4 で区切りの先頭を `<bos>` にするようにした。
- テスト `coop_attention_matches_the_other_kernels` (`qwen_vs_cpu`、GPU だけ、1,500 行): 行列コアの有無で層の入力を比べる
  (行の中央値、最初の 8 層で 5e-2 以下)。切り替えは `QwenGpu::coop_attention`。
- デコードの内訳 (`YAXEN_PROFILE=2`、プロンプト 32 トークン、計測中は 62 ms/token に遅くなる。1 トークンあたり):
  エキスパートの gate/up 6.9 ms、down 3.8 ms、密な行列 (attention と MLP) 12.4 ms、出力の粗い写し (Q2_K) 4.4 ms、
  rmsnorm 3.2 ms (1 トークンで約 270 回)、attention 1.4 ms。行列の GEMV は 71〜78 GB/s で読んでいて、読み出しの実測
  80.3 GB/s (8.36) にほぼ達する。出力の粗い写しは 55 GB/s。

### 8.41 MoE のプリフィル: 2,048 行のパスと 64 組のタイル (2026-11-18)

8.40 の後の Gemma 4 のプリフィル (4,096) の内訳では、エキスパートの GEMM が 42% (gate/up 27.8%、down 14.1%) を占めた。
512 行のパスの gate/up は 1 回 13.1 ms で約 2.5 TOPS、同じ int8 の密な GEMM (`gemmint1_8`、128 行のタイル) は 4.4〜5.5 TOPS。
エキスパートの GEMM はタイルが 32 行で読んだ重みを使い回す行が少なく、128 個のエキスパートに平均 32 組では半端なタイルも多い。

- パスの長さ (`Model::chunk`) とタイル (`tn` 2 で 32 組、4 で 64 組、8 で 128 組) を変えて 4,096 トークンを測った (tok/s、1 回):

  | パス \ タイル | 32 | 64 | 128 |
  |---|---|---|---|
  | 512 | 389.1 | 381.1 | |
  | 1,024 | 425.9 | 442.5 | |
  | 2,048 | | 481.5 / 480.9 | 457.8 |
  | 4,096 | | 496.6 | 480.6 |

  12,288 トークンではパス 2,048 で 423.9、4,096 で 438.9。
- Qwen では: 9B (密) はパス 2,048 でも 317.0 → 317.9 で変わらない。35B-A3B は 411.3 → 432.7 (タイル 32)、447.0 (タイル 64)。
- 決めたこと: MoE のモデルはパス 2,048 行 (密なモデルは 512 のまま。速くならないうえ中間のバッファが大きくなり、エンジンで
  並ぶ他の系列を長く待たせる)。エキスパートあたり平均 48 組以上でタイル 64 組 (2,048 行のパスで Gemma は 128 組、35B-A3B は
  64 組)。4,096 行は 2,048 より 3% 速いだけなので採らない。
- 結果 (`qwen_timing --two-stage`):

  | | プリフィル 512 / 4,096 / 12,288 (tok/s) | llama.cpp |
  |---|---|---|
  | Gemma 4 26B-A4B | 407.5 / 476.7 / 422.6 (前は 413.8 / 389.3 / 350.9) | 472.2 / 432.6 / 378.7 |
  | Qwen3.5-35B-A3B | 426.3 / 448.7 / 392.5 (前は 425.4 / 410.2 / 371.3) | 388.5 / 372.2 / 338.8 |

  Gemma の 512 トークン (パス 1 回、エキスパートあたり 32 組) はまだ llama.cpp より 14% 遅い。
- Gemma の `yaxen summarize` (坊っちゃんの冒頭 15,000 字、9,750 トークン、パス 1 回で全体の要約): 59.2 s、最大の常駐 14.2 GB。

### 8.42 短いプリフィル: 偏ったルーティングに 2 種類のタイル、整数の GEMM の重みを 4 ブロックずつ (2026-11-18)

8.41 の後も Gemma 4 の 512 トークンのプリフィルは llama.cpp より 14% 遅かった (407.5 と 472.2 tok/s)。512 行の内訳では
エキスパートの GEMM が 1 層 21.5 ms (gate/up 14.4、down 7.1)。

- **ルーティングの偏り**: 1 回のパスの 4,096 組を数えると、`qwen_timing` の合成トークンでも坊っちゃんの本文 (`qwen_ppl`) でも、
  各層で数個のエキスパートが 400〜500 組 (ほぼ全行) を取り、中央値は 3〜11 組、0 組のものもある。32 組のタイルは 1 層 170〜200 個
  で、偏った少数のエキスパートは同じ重みを 13 回以上読み直し、残りの大半のタイルは行の大部分が空。
- 試したこと (512 トークンの tok/s、1 回ずつ):
  - タイルの形: 1 レーン 4 行 x 8 群 (128 レーン、32 組) が 2 行 x 16 群 (256 レーン) より速い (413 → 426)。4 行 x 4 群
    (64 レーン、16 組) は 210 と大きく遅い。活性の並びをタイルごとに連続させても変わらない (1 層 14.4 → 13.9 ms)。
  - 2 種類のタイル: エキスパートの組をまず 128 組のタイル (密な GEMM と同じ 1 レーン 8 行 x 16 群) で埋め、残りを 32 組に。
    128 組のタイルは 5.6 TOPS 出るが、残り (126 タイルに 2,300 組) が 1 層 10 ms で全体は 436 (変わらず)。
    残りを 64 組、128 組のタイルにすると読む重みは減るが空の行の計算が増えて遅い。
  - 空の行だけのレーンが積を飛ばす: 5%。次のブロックの重みをレジスタに先読み (1〜2 段): 小さく、密な GEMM では遅くなった。
  - マイクロベンチマーク (`tests/kernels.rs` の `gemma_moe_timing`: 128 エキスパート、2816 → 704、512 行、ルーティングを固定)
    で積を外して重みの読み込みだけにすると、1 ブロックずつでは逆に 4 倍遅く (11.4 → 41 ms)、4 ブロックずつでは 6.1 ms (約 66 GB/s、
    帯域に近い)。1 ブロックの段では各行のキャッシュラインの 16 バイトしか使わず、残りを次の 7 段で使う前に、他の重みを流す多数の
    ワークグループに追い出されていたと見る。
- 決めたこと:
  - 整数の GEMM (密もエキスパートも) は 1 回の同期で 4 ブロック (各行 64 バイト) を載せる。9B の 4,096 で 1 / 2 / 4 / 8 ブロック:
    320 / 338 / 346 / 340、Gemma 4 の 512 で 1 / 2 / 4: 426 / 456 / 467 (`--two-stage` なし)。先読みはしない。
  - エキスパートは 128 組のタイルと残りの 32 組のタイル。表 (`moe_tiles_gemm4`) は 32 行のエントリで、大きいタイルは先頭から、
    小さいタイルは末尾から数え、エントリは組数 / 32 + エキスパート数で足りる (先頭に大きいタイルの最大数を取っておく形では
    12,288 行になり、GELU と丸めが 1.5 倍の行を処理した。末尾から数えて 467 → 493)。表はワークグループのアトミックで作る
    (前の 1 スレッドが全部の組をなめる形は 1 層 0.66 ms、今は 0.02 ms)。エキスパート内の組の順はアトミック次第だが、行ごとの
    結果は順に依らない。
- 結果 (`qwen_timing --two-stage`、tok/s、1 回):

  | | 前 (8.41、9B は今日の HEAD) | 今 | llama.cpp |
  |---|---|---|---|
  | Gemma 4 26B-A4B 512 / 4,096 / 12,288 | 407.5 / 476.7 / 422.6 | 489.8 / 536.6 / 465.8 | 472.2 / 432.6 / 378.7 |
  | Qwen3.5-35B-A3B 512 / 4,096 / 12,288 | 426.3 / 448.7 / 392.5 | 434.4 / 517.7 / 443.2 | 388.5 / 372.2 / 338.8 |
  | Qwen3.5-9B Q4_K_S 512 / 4,096 / 16,384 | 323.4 / 317.1 / 288.5 | 336.6 / 329.4 / 298.4 | 283.6 / 278.1 / 255.3 |

  llama.cpp の 9B Q4_K_S は今回測った (`llama-bench -ngl 99 -fa 1 -n 0 -r 1`)。perplexity (坊っちゃん、512 の 8 チャンク) は
  3 つとも前と小数 4 桁まで同じ (Gemma 4689.7976、35B-A3B 25.2061、9B 35.1052。ブロック内の足し方の順は変わらない)。
- Gemma 4 の 512 行のエキスパートの GEMM は 1 層 21.5 → 14.8 ms (32 組のタイル 7.2 + 3.6、128 組 2.6 + 1.4)。残る候補は
  GELU と int8 への丸めを gate/up の GEMM に混ぜること (`gelu_glu` と `xquante1_0` がマイクロベンチマークで 1 層 2 ms ほど)。

### 8.43 GELU と丸めをエキスパートの gate/up の GEMM に、MoE のカーネルを読み込み時に、GEMM の経路を 6 組から (2026-11-18)

- **融合**: gate/up の GEMM (`gemme1_*_gelu`、`_silu`) のワークグループが gate の 32 行と同じ列の up の 32 行を受け持ち、
  ループの後でワークグループのメモリを通して up の値を gate のレーンに渡して `act(gate) * up` を作る。32 列はちょうど丸めの
  1 ブロックなので、同じワークグループで行ごとの最大値と和を取り、down の GEMM が読む int8 の並び (`xq`、`xs`) に書く。
  `gelu_glu` (512 行のパスで 1 層 0.85 ms) と `xquante1_0` (0.6 ms) と、gate/up の出力 (`trows x 2 ff` の f32) が無くなる。
  値と和の順は `xquant` と同じにしたので結果はビット単位で同じ (Gemma と 35B-A3B の perplexity が小数 4 桁まで同じ、カーネル
  単体のテストの誤差も同じ値)。マイクロベンチマーク (`gemma_moe_timing`) で 1 層 19.4 → 17.0 ms。
- **計測の落とし穴**: 融合したのに Gemma の 512 トークンが遅く出た (HEAD 489〜493、融合 475〜480 tok/s、交互に 3 回)。プロファイルの
  カーネルの合計は 60 ms 減っている。`qwen_timing` は 16 トークンで温めてから測るが、16 行のパスはエキスパートの GEMM を通らないので、
  その GEMM のカーネルは計測の中で初めてコンパイルされていた (HEAD で `gemme1_8x16_q4` 27.2 ms、`gemme1_4x8_q4` 9.4 ms。融合した
  ものは長い)。512 トークンで先に温めると、融合なし 520、融合あり 545 tok/s。8.42 までの MoE のプリフィルの値もこのコンパイルを
  含む (llama-bench は先に 1 回流すので、そちらには入らない)。
- **MoE のカーネルを読み込み時に**: `QwenOps::loaded_moe` (既定は何もしない) で GPU にエキスパートの行列を知らせ、`precompile` で
  MoE の 3 つの経路のカーネルをまとめてコンパイルする。エキスパートの行列に対する普通の積のカーネル (使わない) は外した
  (先のコンパイルは 107 → 120 個、168 → 170 ms)。Gemma の 512 トークンは 534.6〜539.3 tok/s。初回にコンパイルされるのは
  attention まわりの 7 個 (計 14 ms ほど) が残る。
- **GEMM の経路のしきい値** (エキスパートあたり平均の組): 24 から下げて測った (tok/s、1 回):

  | | 平均の組 | タイルの GEMV | GEMM |
  |---|---|---|---|
  | Gemma 64 トークン | 4 | 249.6 | 241.3 |
  | Gemma 96 | 6 | 284.4 | 306.7 |
  | Gemma 128 / 256 | 8 / 16 | 305.2 / 360.7 | 358.1 / 455.9 |
  | 35B-A3B 128 / 160 | 4 / 5 | 335.2 / 331.4 | 324.2 / 325.7 |
  | 35B-A3B 192 / 256 | 6 / 8 | 351.9 / 389.7 | 350.3 / 413.2 |
  | 35B-A3B 512 | 16 | 432.6 / 429.2 | 498.5 / 495.9 |

  6 組からにした。35B-A3B の 512 行のパスも int8 の GEMM になり、perplexity (corpus_all、512 のチャンク) は 4.9546 → 4.9574
  (+0.06%、llama.cpp 4.9546。プリフィルの GEMM を int8 にしたときの 27B の +0.07% と同じ程度)、坊っちゃん 8 チャンクでは
  25.2061 → 25.1819。
- 結果 (`qwen_timing --two-stage`、tok/s、1 回):

  | | 8.42 | 今 | llama.cpp |
  |---|---|---|---|
  | Gemma 4 26B-A4B 512 / 4,096 / 12,288 | 489.8 / 536.6 / 465.8 | 539.3 / 546.2 / 479.6 | 472.2 / 432.6 / 378.7 |
  | Qwen3.5-35B-A3B 512 / 4,096 / 12,288 | 434.4 / 517.7 / 443.2 | 490.1 / 549.2 / 472.6 | 388.5 / 372.2 / 338.8 |
  | Qwen3.5-9B Q4_K_S 512 | 336.6 | 337.3 | 283.6 |

  (Gemma の 512 の伸びの多くはコンパイルを計測から外した分。融合そのものは温めた比較で 520 → 545。)

### 8.44 llama.cpp の MoE の行列積との比較 (読んだだけ、2026-11-18)

`~/git/llama.cpp` (`7d7f028`) の Vulkan のバックエンドの `mul_mat_id` を読んだ。

- 同じところ: `count_experts.comp` がエキスパートごとに組を数え、エキスパートごとのタイル (エキスパートと有効な行数) に並べる。
  タイルの最大数は組数 / タイル + エキスパート数 (8.42 と同じ考え)。有効な行数を超える列は warp の単位で計算を飛ばす。
- 違うところ:
  - このビルドは `int dot: 0`。システムの `glslc` (shaderc 2023.8) が `GL_EXT_integer_dot_product` に対応しない (機能テストの
    シェーダーで確かめた) ので、整数の経路 (`mul_mmq`、int8 を行列コアで使う `mul_mmq_cm1`) が入っていない。Gemma 4 などの
    量子化した重みは f16 に戻して行列コアの `mul_mm` で計算している。新しい `glslc` でビルドすれば速くなる可能性がある。
  - タイルの大きさはパスのトークン数で 1 つに決まる (512 トークンなら全エキスパートが 128 行)。大小のタイルを混ぜない。
  - 使われている `mul_mm` は量子化した重みで `BK_STEP 2`。整数の `mul_mmq` は密な積で `BK_STEP 4`、MoE (`MUL_MAT_ID`) で 1。
  - llama-bench の既定は 512 トークンずつ (`-ub 512`)。4,096 以上で llama.cpp が下がるのはそのためかもしれない (確かめていない)。
  - GLU の融合の有無は読んでいない。
- 決めたこと (ユーザー): 比較の相手はこのビルドの llama.cpp (普通に使う形) のままにし、ビルドし直さない。表の llama.cpp の値は
  「整数のドット積なし、`-ub 512`」の条件のもの。

### 8.45 attention と DeltaNet のカーネルを読み込み時に (2026-11-18)

8.43 の後も、Gemma 4 の 4,096 トークンのプリフィルで 7 個のカーネルが初めて使うときにコンパイルされていた (`gm_attn_combine`
24.9 ms、`qw_attn_coop_d512` 7.3 ms など、計 37.5 ms)。35B-A3B では `qw_attention_g8_d256_kvh` (3.0 ms)。`QwenGpu::new_store` で
設定 (層ごとの KV ヘッドとヘッドの大きさ、KV の形式、行列コアの有無) から `attention` と `gated_attention` が選ぶカーネルを
並べてまとめてコンパイルする (Gemma 7 個 7 ms、35B-A3B 1 個 4 ms)。3 つのモデルとも `qwen_timing` で初回のコンパイルは無くなった。

### 8.46 int8 の行列コアの調査 (2026-11-18)

llama.cpp の `mul_mmq_cm1` のように int8 を行列コアで計算できるかを調べた。

- naga 30 の検証器は行列コアの要素を f16 と f32 に限る (`valid/type.rs`)。WGSL には int8 の型も無い。wgpu-hal 30 も行列コアの
  構成の一覧で f16、f32、i32、u32 しか wgpu に伝えない。使うなら GLSL を `glslc` で SPIR-V にして `passthrough-shaders` で渡し、
  `shaderInt8` などの Vulkan の機能を自分で有効にすることになる (Vulkan だけの経路、WebGPU と Metal では使えない)。
- RADV (780M) は int8 の行列コアを出している (ash で `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`: 16x16x16 の
  int8 / uint8 の組み合わせ → int32 / uint32、飽和の有無。`shaderInt8`、`storageBuffer8BitAccess` も 1)。
- 速さ (ash から直接、GLSL を `glslc` で、256 レーン、累積 4 本、16,384 回、384 ワークグループ、8 回、クロックが上がった後):
  int8 の行列コア 13.9 TOPS、f16 の行列コア 12.6 TFLOPS。int8 の `dot4I8Packed` は 15.1 TOPS (8.37)。
- 決めたこと: 採らない (推奨、ユーザーに確認中)。RDNA3 の行列コアは int8 でも f16 と同じくらいで、今の 4 つずつの内積より速く
  ない。今の整数の GEMM (5〜5.6 TOPS) は内積の速さではなく重みの読み込みと準備で頭打ち (8.42)。

### 8.47 行列コアの attention を 1 回の走査に (2026-11-18)

長い文脈のプリフィルで attention の割合は、Gemma 4 の 12,288 トークンで 28.6% (全文の層 19.9%、窓の層 8.7%)、35B-A3B の 12,288 で
20.9%、9B の 16,384 で 12.6% (`YAXEN_PROFILE=2 --sync-chunks`)。どれも約 2.2 TFLOPS (行列コアの上限 12.6〜14.8 の 15〜18%)。

- `qw_attn_coop` はキーを 2 回なめていた (1 回目で行の最大値、2 回目で P と `O += P V`。O の累積は行列コアのレジスタにあり行ごとに
  掛け直せないため)。1 回目を外すと (結果は正しくない) 9B の 4,096 で 1 回 7.16 → 4.75 ms と、1 回目が 3 分の 1。
- 1 回の走査に: ブロックごとに行の最大値を更新し、e^8 倍を超えて増えた行があるブロックだけ、O を 1 枚ずつワークグループの
  メモリに書き出して行ごとに掛けて読み戻す (naga は累積の `coopLoad` も通す)。それ以外は古い最大値に対して P を取る
  (e^8 ≈ 2981 まで、f16 に収まる)。縮めるのはほぼ最初のブロックだけ。
- 1 回の時間 (プロファイル): 9B の 4,096 で 7.16 → 5.45 ms、Gemma の 12,288 で全文の層 178.8 → 127.7 ms、窓の層 15.6 → 11.7 ms。
- 精度: `coop_attention_matches_the_other_kernels` の誤差はほぼ同じ (4 層目 3.2e-3 → 3.3e-3、他は同じ)。perplexity (corpus_all):
  9B の 4,096 のチャンク 8.7897 → 8.7871、35B-A3B の 2,048 のチャンク 5.2516 → 5.2605 (llama.cpp 5.2550。e^8 の代わりに毎回縮める
  と 5.2582、e^2 で 5.2611: 差は縮める幅でなく足し方の順)、Gemma の 2,048 のチャンク 927.28 → 902.27。Gemma の 4,096 のチャンクは
  `qwen_ppl` が全行の logits (2 GiB 超) を取れず測れない (前から)。
- 結果 (`qwen_timing --two-stage`、tok/s、1 回):

  | | 前 | 今 |
  |---|---|---|
  | Gemma 4 4,096 / 12,288 | 546.2 / 479.6 | 581.8 / 519.4 |
  | 35B-A3B 4,096 / 12,288 | 549.2 / 472.6 | 560.4 / 506.5 |
  | 9B 4,096 / 16,384 | 329.4 / 298.4 | 331.6 / 308.8 |

- 残り: 約 3 TFLOPS で、律速は行列の読み込み。KV ヘッドを共有する q ヘッド (Gemma の窓の層 2 個、全文の層 8 個、35B-A3B 8 個、
  9B 4 個) が K と V を別々に読んでいるので、1 つのワークグループで分け合えば読み込みが減る。

### 8.48 行列コアの attention の内訳と、効かなかったこと (2026-11-18)

8.47 の後の `qw_attn_coop` (9B の 4,096、1 回 5.43〜5.46 ms) を、部分を外して測った (結果は正しくない、時間だけ):

| 変えたもの | 1 回 (ms) |
|---|---|
| なし | 5.46 |
| softmax のスカラーの部分 (S の読み出し) を外す | 5.47 |
| S の行の間隔 32 → 33 / 36 / 40 (バンク衝突) | 5.36 / 5.41 / 6.02 |
| S の書き出しを外す (S の計算一式が消える) | 3.94 |
| P V の積を外す (V の読み込みも消える) | 3.37 |
| ループの中で Q / K / V を読まない (ループの外で 1 回) | 5.14 / 4.89 / 4.19 |
| ループの中で Q と K と V を読まない | 3.55 |
| K と V をいつも同じ場所から読む (キャッシュに当たる) | K 5.13、K と V 4.79 |
| V を転置せずに読む (`coopLoad`) | 5.27 |

- 律速はループの中の読み込み命令 (数と待ち) で、メモリから読む量でも V の転置でもない。
- 試して採らなかったこと: (1) Q をレジスタに置く (ヘッド 256、16 個の行列): 7.88 ms。行列コアの行列はレジスタを多く使い、
  同時に動く wave が減ったと見る。(2) V のブロックをワークグループのメモリに読んで (16 ビットずつ、行の間隔 HD + 8) そこから
  行列として読む: 10.76 ms。メモリが 35 KB になり同時に動くワークグループが減った、16 ビットずつの書き込み。(3) KV キャッシュの
  V の並びを変える案は、転置なしで読む上の値から 3% ほどしか見込めないので作らない。
- KV ヘッドの共有も、2 ヘッドぶんの累積でレジスタが倍になり (1) と同じ理由で効かないと見て作らない。

### 8.49 デコード (1): 正規化と残差の融合 (2026-11-18)

Gemma 4 のデコード 1 トークン (文脈 512、37.9 ms、`qwen_timing 32 --two-stage` のプロファイルを 1 トークンに直した値):
エキスパートの GEMV 10.7 ms (約 75 GB/s)、密な GEMV 12.9 ms (約 67 GB/s)、出力の粗い写し (Q2_K) 4.3 ms (約 56 GB/s)、
rmsnorm 3.2 ms (1 トークン 269 回、1 回 11.8 µs)、attention 1.5 ms。読み出しの帯域の上限は 80.3 GB/s (8.37)。

- Gemma 4 の層は行列積の間に小さな処理が 11 回 (rmsnorm 7、足して正規化 1、足し算 2、スケール 1) あった。`QwenOps` に
  既定では今までの組み合わせになる操作を足し、GPU では 1 回のカーネルにする (行を 1 つのワークグループのレジスタに置き
  サブグループで集計する `ADD_NORM_SG` と同じ作り、4,096 列まで):
  - `add_normed_rmsnorm`: attention の出力の正規化、残差への足し込み、FFN の入力の正規化 (`ADD_NORM_SG`)。
  - `rmsnorm2` (`norm2`): ルーター用とエキスパート用の正規化 (同じ行を 2 つの重みで、集計 1 回)。
  - `gemma_tail`: MLP とエキスパートの出力の正規化、その和の正規化、残差、層のスケール、次の層の入力の正規化。
  - Qwen の `add_rmsnorm` も 1 回に (`add_then_norm`、前は足し算と rmsnorm の 2 回)。
  1 層 11 回 → 3 回。ディスパッチは 1 トークン 415 → 277 回、正規化まわりのカーネル時間は約 54 → 21.5 ms (プロファイルの区間)。
- 同じバイナリで切り替えて (2 回ずつ): Gemma 4 のデコード 37.3〜37.4 → 36.0〜36.4 ms (27.5〜27.8 tok/s、llama.cpp 27.70)。
  9B (62 ms 前後) と 35B-A3B (38 ms 前後) は差がばらつきの範囲。
- perplexity: Gemma corpus_all (512) 929.61 → 927.70、坊っちゃん 8 チャンク 4689.80 → 4492.30 (この文章では値が 4,000 台で揺れやすい)、
  9B corpus_all 6.8715 → 6.8717。集計の順が変わっただけ。

### 8.50 デコード (2): 2 段の出力の CPU 側 (2026-11-18)

2 段の出力は、GPU で粗い写しの logits を計算して CPU に読み戻し、CPU で上位 512 個を選び、その行をファイルから f32 に戻して
内積を取る。Gemma 4 (語彙 262,144) の 1 トークンで、GPU の後に直列に: 隠れ状態の読み戻し (2 回目の同期) 0.3〜0.5 ms、上位の
選択 (2 分ヒープ) 0.4〜0.8 ms、512 行の内積 (並列) 0.5〜0.6 ms。

- logits と隠れ状態を 1 回の同期で読む (`QwenOps::to_host2`、GPU では 2 つを 1 つのバッファに写してから読む)。
- 上位の選択 (`top_ids_fast`): 32 個おきの値の中で 32 番目に大きい値を閾値にし、それ以上の値 (約 1,000 個) だけをヒープに通す
  (足りなければ全部)。0.42〜0.48 ms。試して遅かったもの: 32,768 個ずつ並列にヒープ (0.72〜0.85 ms、スレッドを起こす分)、
  512 組の最大値の最小を閾値に (1.1〜1.9 ms、値の低い組が閾値を下げ、多くが残る)。
- Gemma 4 のデコード (文脈 512): 36.0〜36.4 → 35.7〜36.0 ms (27.8〜28.0 tok/s、llama.cpp 27.70)。35B-A3B 37.5 ms。

### 8.51 `summarize` と `review` の記録 (`--log`)、IQ4_XS のプリフィルの測り直し (2026-11-18)

100〜200 タイトルの要約と下読み (35B-A3B、27B、Gemma 4 を比べる予定) に向けて、どこに時間がかかるかとモデルの差を後で集計
できるように、応答ごとの記録を足した。

- `--log FILE.jsonl`: `Gen::ask` の 1 回ごとに 1 行。呼び出しの種類と部分の名前、入力と出力のトークン数、出力の文字数、最初の
  トークンまでの秒数と全体の秒数、読み込みと生成の速さ。どの行にもコマンド、文書、モデル、MTP の有無、温度、thinking、seed、
  部分の大きさ、文書のトークン数、時刻 (温度は f32 の誤差なしに: 0.7)。
- 試した中で見つけた `split` の癖を直した: 部分を閉じるのが「次を足すと目安を超える」だけで決まり、章番号「一」(1 トークン)
  だけの部分ができていた。目安の 4 分の 1 に満たない部分は、上限に収まる限り次とまとめる (坊っちゃんの冒頭 9,743 トークン、
  `--part-tokens 3000`: 5 部分 → 4 部分)。
- 1 回の例: 35B-A3B の `review` (9,399 トークンの文書、1 部分) は全体 137.7 s のうち最初のトークンまで 19.2 s (514 tok/s)、
  生成 2,667 トークンに 118 s (22.5 tok/s)。下読みは出力が長く、時間の 86% が生成。Gemma 4 の `summarize`
  (`--part-tokens 3000`) は部分ごとに読み込み 3〜5 s (約 590 tok/s)、生成 8〜10 s (約 25 tok/s)。
- IQ4_XS のプリフィル (9B、`--two-stage`、512 / 4,096): Q4_K_S 339.6 / 334.0 tok/s に対して 275.0 / 271.6 (-19%)。8.27 の
  317 対 284 (-10%) から開いた。8.42 の 4 ブロックずつの読み込みは IQ4 の GEMM にも入っている (同じ生成コード)。GEMM の表の
  複製は 8.27 のとおり GEMV と同じ 16 部。原因は未解明のまま。

### 8.52 デコード (3): MoE の内訳、検証の行のコスト、文脈からの下書きの見込み (2026-11-18)

- 35B-A3B のデコード (文脈 512、37.7 ms) の内訳 (`YAXEN_PROFILE=2`、1 トークンあたり): Q8_0 の射影 (8192x2048、2048x4096、
  4096x2048) 約 16.6 ms (80〜81 GB/s)、エキスパート約 8.0 ms (74〜78 GB/s)、出力の粗い写し (Q2_K) 2.2 ms (77 GB/s)、DeltaNet の
  再帰 2.3 ms。大きなカーネルの合計は約 31 ms。小さなカーネル (1 回 40 µs 未満) は 1 トークン約 575 回で計 5.4 ms (共有
  エキスパートの GEMV 1.8 ms、`add_then_norm` 0.62、ルーター 0.56、`moe_route` 0.47 など)。カーネルの合計と実時間の差は約 1.3 ms
  で、GPU はほとんど休んでいない。融合で詰められるのは 3〜5% ほどと見る。
- 検証の行を増やしたパス (`qwen_timing --rows`、文脈 512): Gemma 4 は 2 / 3 / 4 / 8 行で 1 行の 1.35 / 1.72 / 2.09 / 3.67 倍
  (1 行 +35%)、35B-A3B は 1.25 / 1.51 / 1.73 / 2.74 倍 (8.37 と同じ)。行ごとに別のエキスパートを読むため。
  (`model::ROW_COST` は 9B の 0.045 で固定。MoE に MTP を付けるならモデルごとの値にする必要がある。)
- 文脈からの下書きを MTP 無しで使ったときの見込み (`examples/ctx_drafts_sim`: 出力のトークン列の上で `context_drafts` をなぞり、
  当たった数と、行のコスト `r` で 1 ラウンド `1 + r k` としたときの速さ。坊っちゃんの冒頭 9,400〜9,900 トークン):

  | | 下書きで当たる | 見つけた下書きを k ≤ 1 / 2 / 4 / 7 個使う | 当たる分だけ使えた場合 (上限) |
  |---|---|---|---|
  | 35B-A3B の `review` (2,687 トークン、r = 0.25) | 4.8〜7.0% | 1.022 / 1.012 / 0.981 / 0.924 倍 | 1.038〜1.055 倍 |
  | Gemma 4 の `summarize` (1,841 トークン、r = 0.35) | 10.3〜17.2% | 1.041 / 1.036 / 0.990 / 0.907 倍 | 1.072〜1.126 倍 |

  要約と下読みの出力は文書をほとんど写さず、MoE では検証の行が高い。この使い方には割に合わないので作らない。

### 8.53 `summarize` と `review` の `--parallel` (2026-11-18)

1 系列のデコードはどのモデルも帯域の上限に近い (8.49〜8.52)。複数の行を 1 回のパスで進めると重みの読み込みを分け合える
(2 行で 1 行の 1.25 倍 (35B-A3B)、1.35 倍 (Gemma 4)、密な 9B は 1.01 倍)。要約と下読みの部分ごとの応答は互いに独立なので、
まとめてエンジンに投げて並べて生成する (`Gen::ask_many`、N はエンジンのスロット、KV に収まる数で頭打ち、スナップショットは 0)。

- 出力は 1 つずつのときとバイト単位で同じ (Gemma 4 と 35B-A3B、坊っちゃんの冒頭 9,743 トークン、`--part-tokens 3000` の 4 部分)。
- Gemma 4 の `summarize` の全体の時間 (モデルの読み込みと最後の全体の要約 23 s を含む): 並行 1 / 2 / 4 で 99.9 / 84.5 / 78.5 s。
- 35B-A3B の `summarize` (`--log` から): 部分の段 58.7 → 38.6 s (並行 4、1.52 倍、出力 1,036 トークン)、全体の要約 34.4 s は同じ。
- 残り: 全体の要約は 1 つの要求で並べられない。複数の文書を 1 つのプロセスで並べて処理すれば、ある文書の全体の要約と別の
  文書の部分を重ねられる (未実装)。MTP の投機は生成中が 1 系列のときだけなので、27B の `--mtp` は並行と同時には効かない。

### 8.54 複数の文書を 1 つのプロセスで並べる、行の結果をパスの組み方によらなくする (2026-11-18)

- `summarize` と `review` は FILE を複数とり (`--out-dir DIR`)、`--parallel N` 冊を同時に進める (`batch.rs`)。文書ごとの処理は
  自分のスレッドで今までの直線のコードのまま動き、`EngineClient` で要求を送って答えを待つ。エンジンは呼んだスレッドに置き、届いた
  要求を入れながら進める。終わった文書から書き、`--skip-existing` で出力のある文書を飛ばす。1 冊の失敗は他を止めない (最後に
  失敗の数でエラー)。表示には文書の名前を付ける。
- 結果 (坊っちゃんの本文から 1.5 万字ずつ 3 冊、`--part-tokens 3000`、それぞれ 4 部分、モデルの読み込みを含む全体の時間):
  Gemma 4 は並行 1 / 3 で 272.3 / 196.7〜198.2 s (1.38 倍)、35B-A3B は 358.8 / 238.1 s (1.51 倍)。
- **8.53 の訂正**: 「出力は 1 つずつのときと同じ」は、そのとき確かめた文書でそうだっただけで、一般には言えなかった。3 冊を
  並べると doc_c の全体の要約が途中から変わった (並行 3 の 2 回は互いに同じ)。行の結果がパスの組み方で変わる所を探して直した:
  - デコードの分割 attention: キーの分割の数と幅をパスの行数と一番長い行から決めていた。行ごとに自分のキーの数から幅を決める
    (`row_span`: 1 行のときと同じ式、ディスパッチの分割数は一番長い行の分、短い行の余りの分割は空で合算では重み 0)。初めに試した
    幅 256 の固定は、文脈 512 の Gemma 4 のデコードで 35.9〜36.0 → 37.1〜37.3 ms と遅くなった (513〜528 キーを 256 + 256 + 数
    キーに分けて、1 つの分割が長い)。幅 128 / 64 の固定は短い文脈で速く (34.7〜35.1 ms) 12,288 で遅い (42.5〜43.2 対 41.8 ms)。
    行ごとの幅で前と同じ速さ (36.1〜36.3 ms、12,288 で 42.3 ms)。
  - MoE のルーター (bf16): 1 行は `gemv1`、2〜16 行は `gemvm` で足し方が違い、ビットが変わる (`f32_rows_do_not_depend_on_the_pass`
    の注のとおり)。16 行まではどの行数でも同じ順で足す `gemv_f32` の GEMV にした (`matmul_rows_alone`、ルーターは約 1 MB で
    速さは変わらない)。
  - 行列コアのプリフィルの attention: V の末尾だけ 0 にしていた。K の末尾も 0 にする (32 キーのブロックの系列より先に前の系列の
    残りがあり、行列コアの丸めに漏れうる、8.33)。
  確認: `decode_rows` (デコードの行の logits が単独と、長さの違う 2 系列とのパスでビット単位で同じ、合間に他のプロンプトを
  読んでも同じ)、`prefill_again` (他のプロンプトの後に読み直しても同じ)、`engine_rows` (エンジンで単独と 8 つの要求と一緒の
  トークンが同じ)。直した後、Gemma 4 の 3 冊は並行 1 と 3 (2 回) で、35B-A3B の 3 冊は並行 1 と 3 で、出力がバイト単位で同じ。
  ただし途中で 1 度、説明のつかない食い違いがあった (K の末尾を 0 にした版で doc_c が違い、そこにエンジンの記録のコードを足した
  だけの版では同じだった)。どの組み合わせでも同じとまでは確かめていない。
- Gemma 4 の corpus_all の perplexity は 927.7031 で 8.49 と同じ (プリフィルの経路は変わらない)。

### 8.55 手元の書籍 6 ファイルでの試行 (2026-11-18)

ユーザーが用意した技術書 (版権のあるもの、5 タイトル。うち 1 つは EPUB と PDF の両方で計 6 ファイル、book_1〜book_6 と呼ぶ。
本文・書名・出力はリポジトリに入れない)。1 冊 2.7〜5.7 万トークン、3〜5 部分。

- 直したこと: PDF の書名が EUC-JP のまま `Title` に入っていて `pdfinfo` が化ける (Latin-1 の文字と U+FFFD) とき、本文の最初の
  行を書名にする。同じ名前で拡張子の違うファイル (book_1.epub と book_1.pdf) は、出力をファイル名ごとにする
  (`book_1.epub.summary.md`)。部分の応答は終わったものから表示し、1 分間どれも終わらないときは書いている途中の数とトークン数を出す。
- `summarize`、6 ファイル (計約 28 万トークン)、`--parallel 3`、モデルの読み込みを含む全体の時間: 35B-A3B 15 分 45 秒 (出力は部分
  7,242、全体 6,883 トークン)、Gemma 4 14 分 21 秒 (5,745、4,578)。全体の要約は 800 字の指定に対し 35B 1,700〜3,200 字、Gemma
  1,300〜1,800 字 (ユーザーはこのままでよいとした)。27B は PDF 2 ファイルで 23 分 47 秒 (1 冊約 12 分、生成は 1 系列あたり 1.2〜4.8 tok/s)。
- Gemma 4 に `--kv-tokens 65536` を付けると GTT が上限 31,030 MiB のうち 29,530 MiB まで埋まり、1 部分に 531〜1,218 s かかった
  (エラーにならず遅くなるだけ)。既定の 32768 でやり直した。
- `review` (既定のプロンプト、`--parallel 3`): Gemma 4 は 6 ファイルで 33 分 21 秒 (1 冊 6〜7 KB)、35B-A3B は 1 時間 8 分 34 秒
  (1 冊 13〜17 KB、生成が長い)。27B は PDF 2 ファイルで 1 時間 24 分 57 秒 (book_2 の全体が 4,034 トークン、945 s)。部分 16,000
  トークンと出力 6,000 トークンで KV に 1 系列しか入らず、27B は 1 つずつ進む。
- 27B の `review` に `--mtp` (lmstudio の GGUF に `blk.64.nextn.*` が入っているので同じファイルを渡す): book_6 の生成が部分で
  4.4 → 6.9〜7.1 tok/s、全体で 4.7 → 9.5 tok/s。応答の時間の和は 2,098 → 1,425 s (1.47 倍)、読み込みを含む全体で 24 分 11 秒。
  27B は生成中が 1 系列なので常に `--mtp` を付けるのがよい。
- 見積もり (この 6 ファイルの速さから): 150 タイトルの `summarize` は 35B-A3B / Gemma 4 で 6〜6.5 時間、27B (MTP なし) で約 30 時間。

### 8.56 27B の `review` を速くする: 出力の長さの指定、2 冊を並べる、複数の系列の投機 (2026-11-19)

8.55 の 27B の `review` (PDF 2 ファイル、book_2 と book_6、1 時間 24 分 57 秒) を速くするために 3 つを入れた。

- `review --chars N` (既定 4000): 出力をおよそ N 字にとプロンプトで頼む (部分のメモは N/2)。結果は部分のメモ 1,666〜2,277 字
  (頼んだのは 2,000)、全体 2,202〜4,168 字 (4,000)。8.55 では book_2 の全体が 7,900 字 (4,034 トークン) だった。
- 投機を生成中の 1 系列に限らず、3 系列 (`SPEC_SEQS`) までまとめてラウンドにする (`Model::spec_rounds`。下書きの MTP も検証も
  全系列の 1 パス、DeltaNet のチェックポイントは系列ごと)。確認: 0.8B (HF、MTP つき) の 3 つの要求を 2 スロットで greedy に
  流し、2 系列のラウンドが 9 回、3 系列が 8 回で、出力がそれぞれ普通の `generate` と同じ (GPU と CPU、
  `speculation_of_many_sequences_matches`)。
- 計測 (27B Q4_K_M、2 ファイル、モデルの読み込みを含む全体の時間、温度 0.7):

  | | 設定 | 全体 | 最大 RSS |
  |---|---|---|---|
  | B | `--parallel 2 --kv-tokens 49152` (MTP なし) | 35 分 59 秒 | 17.4 GB |
  | C | B に `--mtp` (2 系列のラウンド) | 28 分 47 秒 | 17.9 GB |
  | A | `--mtp`、KV は既定の 32768 (1 系列ずつ) | 31 分 38 秒 | 17.7 GB |

  A の生成は部分で 6.7〜7.4 tok/s、全体で 16.1〜18.8 tok/s (部分のメモからの写しが多く、文脈からの下書きが当たる)。並べた C と
  B の生成の速さは、同時に読まれる他のプロンプト (プリフィル 約 88 tok/s) と時間を分け合うので応答ごとには比べられない。
  プロンプトは 2 冊で約 7.3 万トークン、そのプリフィルだけで約 14 分 (見積もり) かかり、どの設定でも全体の半分近くを占める。
  2 系列の投機 (C) は 1 系列ずつ (A) より 9% 速いだけ。
- 失敗: 最初の C は、`cargo build --release -p yaxen -p yaxen-backend-gpu --examples` が example しか作らず、`yaxen` 本体が
  投機の変更の前のままだった (出力のトークン数が B と同じで気づいた)。その記録は捨てて測り直した。

### 8.57 整数の GEMM: 重みの展開を全レーンで、27B のプリフィル 1.08〜1.11 倍 (2026-11-19)

8.56 で 27B の `review` の時間の約半分がプリフィル (87 tok/s) だった。4,096 トークンのプリフィルを `YAXEN_PROFILE=2` で見ると
約 85% が int8 の GEMM (`gemmint1_8`)。単体の計測 (`tests/kernels.rs` の `gemm_int_timing`、27B の形、512 行、40 回の平均) を足した。

- 前: Q4_K 34816x5120 (gate/up) 33.8 ms (5.4 TOPS)、Q4_K 5120x17408 5.38、Q6_K 5120x17408 4.71、Q4_K 10240x5120 4.89、
  Q6_K 10240x5120 4.22 TOPS (int8 の内積の上限は 15.1 TOPS、8.37)。ISA (`RADV_DEBUG=shaders`、wave64、VGPR 128): 4 ブロックの
  1 段に `v_dot4_i32_iu8` 1,024 個、スケールを掛ける f32 の演算 512 個、`v_mul_lo_u32` 52 個など。重みの展開は 256 レーンのうち
  64 レーン (1 つの wave) だけが受け持ち、他はバリアで待っていた。
- 切り分け (結果は正しくない): 展開を外すと gate/up 6.68 TOPS、活性の読み込みを定数にすると 10.40 TOPS、活性を wave で一様な
  番地から読むと (スカラーの読み込みになる) 7.57 TOPS。律速は活性のベクトルの読み込み (16 レーンが同じ値を読む)。
- 入れたこと:
  - 展開を 256 レーン全部に (レーンごとに 1 ブロックの 4 行の u32 の組 1 つ、スケールは `ks` 個): gate/up 5.39 → 5.74 TOPS、
    Q6_K 5120x17408 4.71 → 5.31。
  - 密な GEMM で K の端のブロックを 0 の重みとスケールで埋め、ブロックごとの `if` を外す (1 段が 1 つの基本ブロックになる):
    5.74 → 5.95、Q6_K 10240x5120 4.74 → 4.85。端の確認に K = 1120 (35 ブロック) の Q8_0 と Q4_0 を
    `ggml_matmul_kernels_match_host` に足した。
- 試して残さなかったこと:
  - ワークグループのメモリを 2 面にして次の段を先にレジスタへ読む: −2〜+5% で差なし。
  - 活性も段ごとにワークグループのメモリへ: 3.8 TOPS、群の幅を 1 要素ずらしたバンク衝突よけでも 4.5 TOPS (遅い)。
  - wave32 (`RADV_PERFTEST=cswave32`): 4.6 TOPS。
  - 1,024 レーンのワークグループ (256 出力 x 128 トークン、wave ごとに 8 トークンで活性はスカラーの読み込み、VGPR 74、
    ワークグループのメモリ 40 KB): 5.28 TOPS。次の段の重みの先読みを足しても 5.30、展開を外しても 7.0 で、計算の部分そのものが
    256 レーンの版より遅い。捨てた。
- 結果 (`qwen_timing`、tok/s、1 回、同じセッションで前後):

  | | 前 | 今 |
  |---|---|---|
  | 27B 512 / 4,096 / 16,384 | 97.7 / 95.3 / 90.3 | 107.8 / 105.4 / 98.0 |
  | 9B (Q4_K_S、`--two-stage`) 512 / 4,096 | 339.1 / 333.8 | 338.2 / 332.7 |
  | Gemma 4 512 / 4,096 | 542.2 / 602.7 | 551.0 / 604.1 |
  | 35B-A3B 512 / 4,096 | 490.7 / 558.6 | 490.8 / 567.2 |

  9B は変わらない (27B の大きな行列ほど展開の偏りが効いていた)。足す順は変えていないので、perplexity (corpus_all) は Gemma 4
  927.7031、9B 6.8717 で前と同じ。`kernels` と `qwen_vs_cpu` の GPU テストも通る。
- 残り: 活性の重複した読み込み。1 レーンの出力を 8 個にして活性の読み込みを内積あたり半分にする形 (前に 2B で試した 8 x 8 は
  遅かったが、展開が 1 wave だった頃)、wave の 64 レーンが同じトークンを持つ形をレジスタの数を抑えて作り直す、のどちらか。

### 8.58 整数の GEMM の続き: 効かなかったこと (2026-11-19)

8.57 の後 (gate/up 5.9 TOPS) に試したこと。どれも残していない。

- 1 レーンの出力を 8 個に (ワークグループ 128 出力 x 128 トークン、`YAXEN_OC=2` の試作): 活性の読み込みの命令は内積あたり半分
  (段あたり `buffer_load_b128` 80 個で内積 2,048 個) になり結果も正しいが、VGPR が 128 → 168 に増え、速さは同じか遅い
  (gate/up 5.84、Q6_K 10240x5120 4.82 → 4.52 TOPS)。
- ISA の並びでは、コンパイラは活性の読み込みを 12 個先に出し、その後は内積 16 個ごとに 1 つ読んで待つ。効いているのは読み込みの
  命令の数より待ち時間と占有率 (VGPR) の兼ね合いと見る。8.57 の「活性の読み込みを定数にすると 10.4 TOPS」も、待ちと VGPR が
  消えた分を含む。
- 8.57 の 1,024 レーンの版が伸びなかった理由の見立て: 活性のスカラーの読み込みとワークグループのメモリの読み込みが同じ待ちの
  カウンタ (`lgkmcnt`) を使い、重みを待つたびに活性の読み込みも全部待つ。
- 27B のプリフィルは 8.57 のまま (512 / 4,096 / 16,384 で 107.8 / 105.4 / 98.0 tok/s、llama.cpp 86.6 / 83.6 / 76.9)。これより
  先は、レジスタを増やさずに活性の待ちを隠すカーネルの作り直しが要る。

### 8.59 整数の GEMM の時間の内訳を測り直す: 内積そのものが半分 (2026-11-19)

カーネルの作り直しの前に、時間の内訳を合成カーネルで測った (`tests/gpu_probe.rs` の `gemm_shape_costs`: 今のカーネルと同じ形
(256 レーン、64 出力 x 128 トークン、1 レーン 4 出力 x 8 トークン、160 ブロック、34816x5120 の 512 行と同じ仕事量) を、内積だけ
から部品を 1 つずつ足していく)。

- **8.57 の訂正**: 「活性の読み込みを定数にすると 10.40 TOPS、律速は活性の読み込み」は誤り。定数にした vec4 の 4 成分が同じ値で、
  コンパイラが同じ内積をまとめて内積の数が 4 分の 1 になっていた (重みも定数にすると 17 TOPS、スケールも外すと 28 TOPS と上限の
  15 TOPS を超えて気づいた)。成分ごとに違う定数では、活性の読み込みを外しても 5.92 TOPS (外さないと 5.95) で変わらない。8.58 の
  「読み込みの待ちと占有率の兼ね合い」という見立ても根拠がなくなった。
- 内訳 (1 回のディスパッチ、ms。実カーネルは 30.8 ms、5.9 TOPS):

  | | ms |
  |---|---|
  | 内積だけ (オペランドはレジスタ) | 15.2 (12.0 TOPS) |
  | + スケールの換算 (レジスタから。cvt、mul、fma 2 つを累積ごと、ブロックごと) | 18.4 |
  | 内積 + 重みをワークグループのメモリから | 14.7 |
  | 内積 + 活性をバッファから (16 KB を繰り返し / 実物と同じタイル) | 16.9 / 16.9 |
  | 内積 + 両方の読み込み | 17.0 |
  | + スケールの換算 (レジスタから) | 20.4 |
  | + スケールも読み込む | 22.9 |
  | + 重みの展開 (4 ブロックごと、全レーン、バリア 2 つ) | 26.5 |

  内積そのものが実カーネルの約半分で、この形での上限 (12 TOPS) にいる。重みの読み込み (ワークグループのメモリ) はただ、活性の
  読み込みは約 1.7 ms で、タイルを流しても 16 KB を繰り返し読んでも同じ。実カーネルとプローブの差 約 4 ms は、K と N とトークンの
  端の扱い、番地の計算 (1 段に `v_mul_lo_u32` 52 個、`v_min_u32` 80 個など、内積とスケール以外の命令が約 800 個) の分。
- 重みの展開の 3.7 ms が何かは分かっていない: バリアだけ足しても 22.7 ms (ただ)、展開を読み込みなしの計算値にしても 26.3 ms
  (メモリの読み込みではない)、番地をループの前に計算しておいても 27.9 ms (速くならない)。レジスタは展開の有無で同じ (VGPR 96)。
- 効かなかった形 (プローブ、上限を上げた試作): ワークグループあたり 256 / 512 トークン (512 / 1,024 レーン) は 27.2〜27.5 /
  28.1 ms (128 トークンで 26.4〜26.7)。展開を 1 段先に受け持つ 5 つ目の wave (320 レーン、バッファ 2 面、バリア 1 つ) は 28.2〜29.1 ms。
  活性のバッファをブロックの配列の型にして境界チェックをブロックに 1 回にする: 26.6〜26.8 ms (同じ)。
- 境界チェックを切る (`ShaderRuntimeChecks::bounds_checks = false`、試しただけ): 実カーネル 30.8 → 29.2 ms (5.92 → 6.25 TOPS)、
  プローブの展開つき 26.5 → 24.6〜25.1 ms。入れるなら K の端の先の活性の読み込みを自分で範囲に収める必要がある (今は naga の
  クランプが最後の要素にしている)。
- 見立て: この設計の下限は展開なしのプローブの 22.9 ms (実カーネルの 1.35 倍)、内積だけなら 15.2 ms (2 倍)。確かに取れそうなのは
  実カーネルの余分 約 4 ms (プローブの作りに合わせて書き直す) と境界チェックの 1.5 ms。

### 8.60 整数の GEMM: レジスタを減らす並べ方で 27B のプリフィル 1〜2%、ほかは効かず (2026-11-19)

8.59 の「実カーネルの余分 約 4 ms」を、プローブの作りに合わせて削ろうとした (境界チェックは切らない)。残ったのは小さい改善 1 つ。

- **8.59 の訂正**: 余分の約 4 ms のうち 1.3〜1.5 ms は出力の書き込み (512 x 34816 の f32、71 MB) だった。プローブに同じ書き込みを
  足すと 26.4〜26.6 → 28.0〜28.1 ms。`xquant` も約 0.3 ms (8.56 のプロファイル)。実カーネル 30.8 ms との差は 2.4 ms ほど。
  また、プローブのバッファは中身を入れていない (最初は 0、後の実行は前の実行の残り)。重みを展開する形は 0 のデータだと 24.5 ms、
  他の形の後だと 26.5 ms と変わる。8.59 の「展開を外すと」の実カーネルの計測 (ワークグループのメモリが 0) も同じ理由で速く出ていた。
- 残したこと: K-quant (Q4_K、Q5_K、Q6_K) の密なカーネルで、活性を 4 トークンの組ごとに読んですぐ 16 個の内積に使い、スケールは
  組ごとに使う直前に読み、活性の位置は 1 本のレジスタで進める (トークンの番号は出力のときにレーンの番号から出し直す)。独立な
  演算の順が変わるだけで結果は同じ (9B の perplexity 6.8717、前と同じ)。Q4_K は並べ替え前の VGPR 98 本 (ドライバが 128 本まで
  使う) が 81 本 (96 本) になる。`gemm_int_timing` (512 行、ms、前 → 今、2〜4 回):

  | | 前 | 今 |
  |---|---|---|
  | Q4_K 34816x5120 | 30.75〜31.02 | 30.29〜30.67 |
  | Q4_K 5120x17408 | 15.47〜15.89 | 15.14〜15.43 |
  | Q6_K 5120x17408 | 17.37〜17.59 | 16.94〜17.20 |
  | Q4_K 10240x5120 | 10.00〜10.18 | 9.86〜10.01 |
  | Q6_K 10240x5120 | 11.05〜11.23 | 11.13〜11.31 |
  | Q5_K 10240x5120 | 10.11〜10.72 | 9.82〜9.95 |
  | Q4_0 10240x5120 (入れない) | 9.67〜10.25 | 10.72〜10.74 |
  | Q8_0 10240x5120 (入れない) | 11.76〜12.33 | 13.48〜13.53 |

  27B のプリフィル (`qwen_timing`、前と今のバイナリを交互に、tok/s): 512 / 4,096 / 16,384 で 106.1 / 104.9 / 97.3 → 107.3 / 106.4 /
  99.2。全部の形式に入れた版では Gemma 4 の 4,096 が 645.8 → 616.5 と遅くなった (Q4_0) ので、K-quant に限った。9B の 4,096 は
  370 → 373.6。
- 効かなかったこと (Q4_K 34816x5120、ms):
  - 4 ブロックの段を書き下さずループにする: 30.89 → 31.01。活性のタイルの幅を定数にする: 30.79 (同じ)。
  - 重みの展開の切り分け (結果は正しくない): スケールを計算値に 30.83 → 30.45、重みを計算値に 30.17、両方 28.05 (Q6_K 5120x17408 は
    17.45 → 14.75)。どのワークグループも同じ 4 行を読む (キャッシュに載る) と 30.97 → 29.30 (Q6_K 17.28 → 15.79)。メモリから重みを
    読む分が約 1.7 ms。
  - 段の終わりに次の段の重みを読んでおく (同じ wave): 30.96 → 30.76。読み込みは発行順に返るので (ISA 5.6)、すぐ後の展開の読み込みが
    その後ろで待つ。
  - 次の段の重みを読むだけの 5 つ目の wave (320 レーン): 31.14 → 38.95 (遅い)。
- 同時に載る数 (Mesa 25.2.8 の ACO の計算、`aco_ir.cpp` と `max_suitable_waves`): 780M は wave64 で SIMD あたり VGPR 512 本分、
  割り当ては 8 本刻み、1 wave は 128 本まで、CU あたり 2 SIMD、ワークグループは CU に丸ごと載る数だけ。4 wave のワークグループは
  VGPR 81〜128 本で CU に 2 つ、80 本以下で 3 つ、5 wave なら 1 つ。
  - プローブに生きたレジスタを足して 96 → 128 本にしても同じ (23.1〜23.2 ms、どちらも CU に 2 つ)。
  - スケールの換算を 2 回に分けて 80 本にする (CU に 3 つ) と 34.60 ms と遅い。ドライバが読み込みを前に動かす余地が無くなり、
    L0 のキャッシュ (32 KiB) も 3 つで分け合う。CU に 2 つがよい。
- GPU のクロックと電力 (`hwmon`): 27B の 4,096 トークンのプリフィルの間、sclk は 2,600 MHz のまま (段は 800 / 1,100 / 2,600)、
  53〜56 W、75〜76 度。電力で落ちてはいない。
- 計測の揺れ: 同じコード (8.59 の HEAD) で、9B の 4,096 が 333 tok/s (8.57 のとき) → 370、Gemma 4 が 603 → 645 と、数時間で 1 割
  速くなっていた (27B は 105 のまま)。原因は分からない。前後の比較は同じセッションで交互に測る。

### 8.61 int8 の内積が 12 TOPS に留まる理由: オペランドのレジスタの番号で 1 命令の時間が変わる (2026-11-19)

8.59 の「内積だけ (オペランドはレジスタ) で 15.2 ms、12.0 TOPS」が、単体の内積 (8.36、15.1 TOPS) より 2 割遅い理由を調べた。
`tests/gpu_probe.rs` に `dot_rate_shapes` を足した: 1 レーン 40,960 個の内積 `a += dot4I8Packed(S0, S1)` (`v_dot4_i32_iu8 a, S0, S1, a`
の 1 命令) だけのループで、オペランドの取り方、累積の本数、ループ 1 周の内積の数を変える。ISA は `RADV_DEBUG=shaders` で確かめた
(どの形もループの中は内積 256 個とループの制御だけ)。以下の「サイクル」は 2 x 15.95 / TOPS (15.95 TOPS = 24 SIMD x 64 レーン x
8 演算 x 2,600 MHz / 2 サイクル)。

- **結論**: 内積 1 命令の時間は、3 つのオペランド (S0、S1、累積) がどのレジスタにあるかで 2.0〜4.0 サイクルと変わる。8.59 の
  プローブはレジスタの組み合わせが平均的に悪く、加えて内積 256 個につき 32 個の加算 (重みを変えるための、プローブだけの命令) を
  持っていた。内積の命令そのものの上限が 12 TOPS なのではない。
- **関係なかったもの**:
  - ループ 1 周の内積の数 (4 個と 256 個で 15.75 / 15.78 TOPS)、累積の本数 (4 本と 32 本で同じ)。
  - 値: 同じコードで、オペランドと累積を全部 0 にしても変わらない (15.78 → 15.81、11.46 → 11.48、12.09 → 12.14 TOPS)。
  - クロックと電力: どの形でも sclk は 2,600 MHz、PPT 48〜59 W で、遅い形ほど高いということはない (`hwmon`、0.1 秒ごと)。
  - ワークグループのバリア、ディスパッチの形 (2176 x 1 と 544 x 4)。
- **2 つのオペランドが同じレジスタなら速い**: 累積自身を S0 か S1 にも使う形 (`a += dot(a, c)`、`a += dot(w, a)`、
  `a += dot(a, 別の累積)`) は 15.67〜15.78 TOPS (2.03 サイクル)。8.36 の単体の値はこの形 (`a += dot(a, 定数)`) だった。
- **3 つとも別のレジスタのとき** (GEMM の内積は必ずこれ: 重み、活性、累積)。累積は v2〜v33 に順に並ぶので、S1 に「`far` 本先の
  累積」を使うと S1 と累積のレジスタの番号の差を選べる。S0 は 1 本のレジスタに固定 (TOPS / サイクル):

  | 番号の差 | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 16 |
  |---|---|---|---|---|---|---|---|---|
  | TOPS | 15.67 | 15.72 | 13.98 | 11.46 | 14.05 | 15.68 | 11.45 | 11.47 |
  | サイクル | 2.04 | 2.03 | 2.28 | 2.78 | 2.27 | 2.03 | 2.79 | 2.78 |

  差が 4 の倍数で最も遅く (+0.75 サイクル)、奇数で +0.25、4 で割って 2 余るなら 2 レジスタのときと同じ。差 1 が速いのは別の
  事情 (次の内積が累積として読むレジスタを S1 で読んでいる)。逆に前の内積が書いたばかりの累積を読むと遅い (差 31: 9.12 TOPS、
  コンパイラが `s_delay_alu` を挟む。差 30: 12.64)。
- **S0 のレジスタが変わるたびに余分にかかる** (S0 を 8 / 4 / 2 / 1 個ごとに別のレジスタにする。TOPS):

  | S0 が変わる間隔 | 差 2 | 差 3 | 差 4 |
  |---|---|---|---|
  | 変わらない | 15.72 | 13.98 | 11.46 |
  | 8 個ごと | 15.41 | 13.42 | 11.31 |
  | 4 個ごと | 15.25 | 12.96 | 11.14 |
  | 2 個ごと | 14.72 | 12.05 | 10.79 |
  | 毎回 | 12.81 | 9.34 | 7.91 |

  差 2 の列で 1 回の変更あたり約 0.25 サイクル。毎回変わり差も悪いと 4.0 サイクル (7.91 TOPS、上限の半分)。
- 番号の差だけでは決まらない: 累積を偶数番、奇数番の順に回すと、差 4 が 14.35 TOPS、差 8 が 12.14、差 12 が 11.89 (差 2 は 15.75 の
  まま)。前後の命令との関係も効く。2 レジスタでも差 16 だけは 14.88 TOPS (差 4 は 15.71)。
- 目安の規則: 1 命令 = 2.03 サイクル + (S1 と累積の番号の差が 4 の倍数なら 0.75、奇数なら 0.25) + (S0 が前の内積と違うレジスタ
  なら 0.25)。調べた約 100 通りの大半はこれで 3% 以内に合う (合わないのは、上の例外と S0 が 1〜2 個ごとに変わる形)。仕組みは
  分からない。VGPR ファイルの読み出しが番号の下位 2 ビットで分かれている、といった構造を思わせるが、資料には無く確かめてもいない。
- **8.59 のプローブの内訳** (訂正): 「内積だけ」の形は 1 周に内積 256 個と加算 32 個 (重みを 8 個ごとに変える分) で、実測 680
  サイクル (内積 1 個あたり 2.66)。内積が 2.03 サイクルなら 520、レジスタの組み合わせの分が規則で 72 (差が 4 の倍数 32 個、奇数
  160 個、余り 2 が 64 個、S0 の変更 34 回)、残り 88 が加算 32 個とスカラーの命令。「この形での上限 12 TOPS」は内積の上限では
  なかった。GEMM と同じ 4 x 8 の組み合わせ (`SR`: 12.09 TOPS、`RT`: 12.56) も、番号の組み合わせ次第で変わる値。
- **実カーネル**: レジスタはコンパイラ (ACO) が決め、WGSL からは指定できない。vec4 の読み込みは 4 の倍数の番号から 4 本に入り、
  累積も 4 本ずつ並ぶので、組の 16 個の内積がまとめて同じ差になる (例: `v72 = v64 * v52 + v72`、差 20 で最も遅い組)。Q4_K の
  gate/up のカーネル (1 段 1,024 個の内積) の ISA に規則を当てると: 2 レジスタ 128 個 (ブロックの最初の内積、累積が 0)、差が 4 の
  倍数 392 個、奇数 306 個、余り 2 が 198 個、S0 の変更 456 回で、1 命令 2.50 サイクル (ほかの形のカーネルは 2.38〜2.46)。全部が
  2.03 サイクルなら内積の時間は 14.3 → 11.6 ms 相当で、約 2.7 ms (カーネルの 9%) の余地という見積もり (規則からの計算で、実カーネル
  では確かめていない)。
- 実カーネルで試したこと (残していない): 組の 16 個の内積を書く順 (出力ごと / トークンごと、トークンの順を回す) と、重みと活性の
  どちらを S0 にするかの 9 通り。規則の値は 2.42〜2.57 サイクル、実測は 29.94〜30.61 ms (元は 30.28、シェーダのダンプつきの 1 回ずつ)
  で、この幅では規則の値と実測が対応しなかった。累積の宣言の順を変えても ISA は同じ。レジスタの割り当てを大きく変える手は
  見つけていない。
- 残ること: 割り当てを狙った並べ方の探索 (ISA に規則を当てて点をつける) は、Mesa の版に依存する調整になる。やるかどうかは未決。

### 8.62 内積の並べ方でレジスタの組み合わせを良くする探索: 効かず (2026-11-19)

8.61 の規則 (内積 1 命令 2.03 サイクル + 番号の差と S0 の変更の分) で、実カーネル (Q4_K 34816x5120、512 行) の ISA に点をつけ、
良い割り当てになる書き方を探した。どれも残していない (コードは試すあいだだけ環境変数で切り替えた)。

- 各トークンの累積が受け持つ活性の成分をずらす (累積 j がトークン `(j + r) % 4` を足し、出力でもとに戻す。r = 0〜3): 規則の値
  2.503 / 2.449 / 2.448 / 2.494 サイクル。差が 4 の倍数の内積の数は 392 → 272〜348 で、半分にもならない。
- 組の 16 個 (または 2 組の 32 個) の内積の順を乱数で並べた 50 通り: 規則の値は 2.488〜2.586 サイクル (元の順は 2.503)。
  番号の差の下位 2 ビットがでたらめなら期待値は 2.03 + 0.31 + S0 の変更分で約 2.47 で、どの並べ方もその近くに集まる。コンパイラ
  (ACO) の割り当ては、この並べ方からは番号の差について偶然と変わらない。目標の 2.2 サイクルに近いものは無かった。
- 時間 (交互に 3 回、ms): 元の順 30.28 / 30.32 / 30.46、点が最も良い 2 つ (2.488、2.493) 30.89〜31.37、最も悪い 1 つ (2.586)
  31.46〜31.53。点の悪いものは遅いが、点が良くても順を乱すと元より遅い (乱した順は S0 の連続や読み込みとの重なりを崩す)。
- 見立て: WGSL の書き方で割り当てを狙う手は、今の ACO では効かない。残る手はレジスタを直接決められる経路 (SPIR-V を自分で
  書く、ACO を変える) だけで、どちらも WebGPU の経路から外れる。整数の GEMM のこの方向はここで止める。

### 8.63 プリフィルの一片を生成中の系列のパスに入れる (2026-11-19)

これまでエンジンの 1 ステップは、プリフィル中のプロンプトの 512 トークンのパスと、生成中の系列のパス (投機のラウンドなら
その検証のパス) を別々に流し、重みを 2 回読んでいた。プロンプトの一片を生成中の系列のパスの後ろの run として入れるようにした。

- `Model::forward_batch_with` と `Model::spec_rounds_with` が `Piece` (状態、トークン、最後の行の logits と各行の隠れ状態が
  要るか) を受け取る。一片の行は他の行の後ろ。検証のパスではチェックポイントを取るので、一片の run も store が控える run の
  数 (`Model::spec_seqs`) に数える (控えは run の最初の 7 行だけで、一片の分は使わない)。MTP の入力 (一片の行と次のトークンの
  組) は、パスの後に一片の行の隠れ状態から別に流す (これまでと同じ)。
- `Engine` は、生成中の系列があれば一片をそのパスに入れる (`Engine::mix`、既定。`yaxen` の `--no-mix` で切る)。一片の長さは
  パスの行が合わせて `Model::chunk` (512) になるまで (int8 の GEMM のタイル 128 行を埋める。512 を超えると 5 枚目のタイルが
  要る)。投機のラウンドで系列と一片が `spec_seqs` を超えるとき、生成中の系列が無いときは、これまでどおり別のパス。
  `Engine::mixed_passes` が入れた回数。
- テスト: CPU の 0.8B で 2 要求を並べた greedy が単独と同じ (`tests/engine.rs`、一片が入ったことも確かめる)。GPU と CPU の
  投機 3 要求 (`speculation_of_many_sequences_matches`) に `chunk` 16 の場合を足した (プロンプトが何片にも分かれて検証のパスに
  入る): どれも投機なしの greedy と同じ。GPU のテスト、clippy、wasm の確認も通る。
- 計測 (`examples/engine_mix.rs`: 要求 A が生成している間に要求 B の長いプロンプトを読ませ、B のプロンプトの時間を測る。
  入れる、入れないを交互に。テキストは坊っちゃん):

  | | 入れない | 入れる |
  |---|---|---|
  | 27B (`--mtp`、B 8,020 トークン、2 回ずつ) | 82.94 / 83.33 s (96.7 / 96.2 tok/s) | 80.30 / 81.37 s (99.9 / 98.6 tok/s) |
  | その間に A が出したトークン | 26 / 26 | 28 / 28 |
  | 9B (ヘッドなし、B 4,020 トークン、1 回ずつ) | 11.23 s (358.0 tok/s) | 10.81 s (371.7 tok/s) |

  27B で 2.4〜3.3%、9B で 3.9% 速い。省けたのは 1 片ごとの生成中の系列のパス 1 回分 (重みの読み込み 1 回)。
- 精度: 一片の入ったパスは 25 行以上なので、生成中の系列の行も int8 の GEMM (活性を 8 ビットに丸める、プリフィルと同じ) で
  計算される。入れないときの検証やデコードのパスは int16 の GEMV。このため greedy でも A のトークンが変わることがある
  (27B では 28 トークン目から分かれた。9B は 89 トークンまで同じ)。どちらのトークンも正しい手順で選ばれたもので、投機の
  受理の手順 (分布を変えない) にも影響しない。int8 と int16 の差は 27B の perplexity で +0.07% (DESIGN §4.3)。
- review への効果は、プリフィルと生成が重なる時間の分だけで、全体で 1〜2% と見積もる (測っていない)。

### 8.64 MoE ではプリフィルの一片を混ぜない (2026-11-19)

8.63 を MoE の 2 モデルでも測った (`examples/engine_mix.rs`、B 8,020 トークン、MoE のパスは 2,048 行なので一片は 4 つ、交互に
2 回ずつ):

| | 入れない | 入れる |
|---|---|---|
| Qwen3.5-35B-A3B (Q4_K_M) | 14.53 / 14.56 s | 14.46 / 14.41 s (0.5〜1% 速い) |
| Gemma 4 26B-A4B (Q4_0) | 13.77 / 13.77 s | 14.00 / 13.91 s (1〜1.7% 遅い) |

MoE の生成のパスは使うエキスパートの分しか読まないので、省ける読み込みが小さい。35B-A3B では入れるかどうかで greedy の
トークンも 28 個目から分かれた (8.63 と同じく int8 と int16 の違い)。速さが要るのは 27B なので (ユーザーの判断)、`yaxen` の
`--mix` を `auto` (既定: 密なモデルだけ入れる、`Model::is_moe`)、`on`、`off` にした (8.63 の `--no-mix` は `--mix off`)。

### 8.65 起動時の GPU メモリの警告 (2026-11-19)

`yaxen` (GPU) は、モデルを読み終えた時点で、このプロセスが持つ GPU のバッファ (重み、KV キャッシュ、状態のスロットと
チェックポイント。この時点で全部確保されている) に、パスの一時バッファの分 1.5 GiB と、読み込む前に他のプロセスが使っていた
分を足し、GPU のメモリ (amdgpu の GTT と VRAM の合計、`/sys/class/drm/cardN/device/mem_info_*`) を超えるなら警告する
(`--kv-tokens`、`--slots`、`--snapshots` の今の値を添える)。amdgpu の counter が無い環境では何もしない。

- ドライバはバッファを最初に使うときに割り当てるので、`mem_info_gtt_used` は確保した量を表さない (27B で `--kv-tokens`
  49,152 / 160,000 / 200,000 のとき、読み込み後の使用量は 24.6 / 22.9 / 19.9 GiB と、大きいほど少なかった)。確保し過ぎても
  起動はでき、KV が埋まってきたところで止まるか失敗する。そこで、このプロセスのバッファの量を自分で数える:
  `Dev::storage` と `Dev::upload` で作ったバッファの大きさを足し、最後のハンドルが落ちたら引く (`Buf` が `Arc` の印を持つ。
  `GpuBackend::live_bytes`)。作った量の合計だけでは、MTP の読み込みで作り直す store の分を二重に数えた (49,152 で 26.7 GiB)。
- 27B (`--mtp`、`chat` なので slots 1) のバッファ: `--kv-tokens` 49,152 で 21.9 GiB、100,000 で 25.3 GiB (KV が 1 トークン
  約 70 KB: 16 層 + MTP の 1 層 x kv_dim 1,024 x K と V x f16)。200,000 で 31.8 GiB になり警告が出る。パスの一時バッファは、
  27B の要約 (512 行のパス、2 スロット) の後で約 0.6 GiB 増えていた。GPU のメモリは 32.3 GiB (GTT 30.3 + VRAM 2.0)。

### 8.66 summarize と review でシステムプロンプトの状態を使い回す (2026-11-19)

summarize と review の要求は、どれも同じシステムプロンプト (review の既定の指示は 455 トークン) で始まる。これまでは毎回
読み直していた (スナップショットはプロンプトと答えの終わりで取るので、共通の頭には効かない。しかも両コマンドは `snapshots: 0`)。

- `Request::keep`: プロンプトのこのトークン数の後の状態をスナップショットにする。エンジンは一片をその位置で切り、その後で
  `Model::snapshot` を呼ぶ。後の要求は `resume` でそこから始まる。`keep` のある要求ではプロンプトと答えの終わりのスナップショット
  は取らない (枠を取り合って追い出すため)。
- `Gen::ask_many`: システムプロンプトと空のユーザーメッセージを並べたもののトークン列と、各要求のトークン列の共通の頭を `keep`
  にする。両コマンドのスナップショットの枠を 1 つにした (27B で DeltaNet のスロット 約 150 MB)。
- run log に `reused_tokens` (スナップショットから取って読まなかったトークン) を足し、`prefill_tok_s` は読んだ分で割るようにした。
- テスト: CPU の 0.8B で、`keep` 90 の要求の後に同じ頭の要求が 90 トークンを再利用し、どちらも単独の greedy と同じ
  (`a_kept_beginning_is_reused`、一片の途中に `keep` が来るよう `chunk` 64)。
- 計測 (27B、`--mtp --parallel 2 --kv-tokens 49152 --seed 1`、坊っちゃん 1〜3 章 12,178 トークンを `--part-tokens 4000` で 4 部分
  + 全体、1 回ずつ): 2 つ目以降の 4 要求が 455 トークンずつ再利用。全体の講評 (他と重ならず 1 つで読む) の最初のトークンまで
  42.6 → 38.0 s (4.6 s 短い、27B のプリフィル約 100 tok/s の 455 トークン分)。全体の時間 721.8 → 700.0 s (3%。ただし出力の
  長さが 6,011 と 5,803 トークンで違い、この差には生成の分も入る)。1 要求 4.5 s 前後、1 冊 5 要求で約 18 秒、27B の review の
  1 冊 (8.56 で 15 分前後) の約 2% と見る。
- 1 回目に効かなかった理由の記録: 両コマンドが `snapshots: 0` で始めていたので `Model::snapshot` が何もせず `false` を返していた
  (run log の `reused_tokens` が 0 で気づいた)。

### 8.67 review は 6.4 万トークンまで 1 回で読む、KV は文書から決める (2026-11-19)

27B (`--mtp`) で book_1.pdf (5.6 万トークン) の review を 2 通りで流した (1 回ずつ、他の重い処理なし。モデルの読み込み約 27 s を含む)。

| | 部分に分ける (`--part-tokens 16000 --parallel 2 --kv-tokens 49152`) | 1 回で読む (`--part-tokens 60000 --kv-tokens 70000`) |
|---|---|---|
| 合計 | 1,189.9 s | 1,137.9 s |
| 読んだトークン | 4 部分 58,573 (+ 全体の講評 4,185) | 56,752 |
| 読み込み | 部分の最初は 96 tok/s 前後 | 750.5 s (75.6 tok/s) |
| 生成 | メモ 3,573 + 講評 3,192 トークン (講評は約 19 tok/s) | 1,399 トークン、359 s (3.9 tok/s) |
| 講評の長さ | 6,304 字 | 2,824 字 |

- どちらも `--chars` 4000 (部分のメモは 2,000 字ずつ) を頼んだ。メモから書かせた講評は頼んだ長さを大きく超えた。
- 5.6 万の文脈では読み込みが 16k の約 8 割、生成は短い文脈 (同じ run の全体の講評、約 19 tok/s) の約 5 分の 1 に落ちる。1 回で読む
  方が速かったのは出力が短かったから。MTP の受理率が長い文脈でどう変わったかは見ていない。
- ユーザーが 2 つの講評を見比べた判断: 1 回で読んだもので長さも足りる、部分に分けたものは全体として長すぎる。
- そこで `review --part-tokens` の既定を `auto` にした: 文書のトークン数 (節ごとに数えた和) が 64,000 以下なら 1 回で、超えたら
  16,000 ずつの部分で読む。数を渡せば従来どおりその上限。64,000 は測った 5.6 万の少し上に置いた (それより長い文書で 1 回で読む
  時間と出来はまだ見ていない。27B のバッファは KV 10 万トークンで 25.3 GiB なので、メモリには収まる: 8.65)。
  手元の 6 ファイル (2.7〜5.6 万トークン) はどれも 1 回で読むことになる。
- `--kv-tokens` は `LoadArgs` で `Option` にし (既定 32768 は `LoadArgs::kv`)、`summarize` と `review` では渡さなければ、モデルを
  読み込む前に文書を開いて分け、いちばん長いプロンプト (部分 + 指示 + 512 + 出力の上限、summarize は部分 + 1024 + 出力) x 並べる
  数 (`--parallel` と全文書の部分の数の小さい方) を 1,024 の倍数に切り上げて取る (`summarize::load_for`)。渡したときの検査も、
  `--part-tokens` の上限ではなく実際のいちばん長い部分で見る (前は 5.6 万の文書でも `--part-tokens 60000` から 66,960 を要求した)。
- 確認: 9B で坊っちゃんの冒頭 (3,751 トークン) の review が 1 部分、KV 6,144 で動いた。summarize (`--part-tokens 2000 --parallel 2`)
  は 3 部分、KV 10,240 (2 x 4,954) で動いた。`--kv-tokens 4000` を渡すと必要な 9,708 を示して止まる。

### 8.68 部分のメモから書く全体の講評を短くする (2026-11-20)

8.67 で、部分に分けて読んだ review の全体の講評が長すぎた (`--chars` 4000 を頼んで 6,304 字。1 回で読むと同じ頼み方で
2,824 字)。メモは減らさず、最後の講評だけを短くしたい (ユーザーの判断)。27B (`--mtp`) で book_1.pdf を `--part-tokens 16000
--parallel 2` で読み直した (seed 0、1 回ずつ。部分のメモ 4 つは 3 回とも同じトークン数 1,143 / 879 / 886 / 665)。

| 全体の講評への頼み方 | 出力 | 字数 | 全体の講評の時間 | 合計 |
|---|---|---|---|---|
| 「4000字程度にしてください」(8.67) | 3,192 トークン | 6,304 | 203.7 s | 1,189.9 s |
| 「すべてを盛り込まず、全体にとって重要なものを選んで」「メモの量にかかわらず 4000 字程度に収めて」 | 2,996 | 5,940 | 195.8 s | 1,171.4 s |
| 同じ言い方で 2000 字 (`--chars` の半分) | 1,279 | 2,527 | 156.5 s | 1,139.7 s |

- 言い方を強めても 6% しか縮まなかった。字数を半分にして 1 回で読んだもの (2,824 字) と同じくらいになったので、これを採った
  (`review.rs` の `whole_length`)。1 回で読むときの頼み方は変えていない (8.67 の講評はそのまま)。
- 合計の時間は 1 回で読む方 (1,137.9 s) とほぼ同じになった。部分に分ける方の時間の大半は部分の読み込みとメモの生成。
- 字数はどれも出力ファイル全体 (題名の見出しを含む) の文字数。

### 8.69 opokay に改名 (2026-11-20)

- 名前を yaxen から opokay に変えた (ユーザーの決定)。あわせて、中身とずれていた crate の名前を直した。

  | 旧 | 新 | 中身 |
  |---|---|---|
  | `yaxen` | `opokay` | コマンド (`chat`、`serve`、`summarize`、`review`) |
  | `yaxen-model` | `opokay-core` | GGUF と safetensors、量子化、ページ式の KV (モデルの順伝播は持たないので「model」をやめた) |
  | `yaxen-qwen35` | `opokay-model` | 設定、`QwenOps` と `Model`、エンジン、CPU の参照、トークナイザ、チャット、サンプラー (Gemma 4 と MoE も入っている) |
  | `yaxen-backend-gpu` | `opokay-gpu` | GPU のカーネルと `GpuBackend` (CPU の参照は `opokay-model` にあり、並べる backend がない) |

- 環境変数 `YAXEN_*` は `OPOKAY_*` に (`OPOKAY_PROFILE`、`OPOKAY_DEVICE`、golden の `OPOKAY_QWEN35` など)。9B の MTP 層は
  `~/.cache/opokay/` に移した。HF の参照実装用の venv (`~/.venvs/yaxen-ref`) は動かすと壊れるので名前を残した。
- crate の構成は変えていない (yaxus のように `opokay-core` と `opokay-model` を 1 つにまとめる案は見送った)。`QwenOps`、
  `QwenGpu`、`QwenStore` は Gemma も通るが、型の名前は今回は変えていない。
- 名前を変えただけで、`cargo test --workspace`、clippy、wasm32 の check、HF との一致 (0.8B)、GPU のテストが通る。

### 8.70 書名をモデルに尋ねる、`titles.tsv` (2026-11-20)

ユーザーの技術書 6 ファイル (PDF、book_7〜book_12 と呼ぶ) の summarize と review で、出力の見出しとプロンプトに入る書名が
「はじめに」など本文の最初の行になっていた。PDF の `Title` が入っているのは 1 ファイルだけ (Typst、InDesign、Chromium、Acrobat
で作ったもの)。

- 書名が文書のものでないとき (PDF の `Title` がない、テキストに見出しがない)、読む前にモデルに尋ねる (`summarize::title_of`):
  最初の 4 ページの大きな文字の行 (`pdftotext -bbox-layout` の行の高さが本文の中央値の 1.3 倍以上、大きい順に 8 行まで)、冒頭と
  末尾の 2,500 字 (奥付) を見せ、書名だけを 1 行で答えさせる。greedy、thinking なし。答えが書名らしくなければ推測を残す。
- Gemma 4 で 5 ファイルに 4.8〜19.4 s。3 ファイルは副題まで正しく、1 ファイルは表紙の文字を全部つないだ長すぎるもの、1 ファイルは
  本文の一文 (表紙が画像で奥付にも書名がなく、本文に書名が出てこない)。5 ファイルのうち 2 ファイルは表紙の文字がテキストで取れ、
  3 ファイルは表紙が画像だった。
- モデルでも取れないものがあるので、文書のディレクトリの `titles.tsv` (ファイル名、タブ、書名) を、文書の書名とモデルの答えより
  先に使う。ユーザーが 2 ファイルの書名を決め、すでに出来ていた出力は見出しの行だけを直した (本文はそのまま)。
- Gemma 4 の summarize を `--parallel 3` で流すと KV が 46,080 トークンになり、GTT が上限 31,030 MiB のうち 30,927 MiB まで
  埋まって 1 部分 (11,516 トークン) に 556 s かかった (8.55 と同じ)。`--kv-tokens 32768` (2 系列) では同じ部分が 57 s。
  `scripts/docs.sh` の Gemma 4 は `--kv-tokens 32768`、review は `--part-tokens 24000` (1 回で読むと 5 万トークンを超える)。
  起動時の GPU メモリの警告 (8.65) はこれを捕まえていない。

### 8.71 ネットワークのない名前空間で動かす (2026-11-20)

- 確認: `summarize` と `review` は外へつながない。依存に HTTP のクライアントはなく (axum、hyper、tokio は `serve` の待ち受け
  だけ)、0.8B の CPU の summarize と GPU の review を strace で見て、`socket`、`connect`、`sendto`、`sendmsg`、`bind` は 0 回。
  GGUF のチャットテンプレート (Jinja) は実行しない (テンプレートは `chat.rs` に書いてある)。
- `scripts/docs.sh` は opokay を `bwrap --unshare-net --die-with-parent --dev-bind / /` の中で動かす (ループバックだけ、GPU と
  ファイルはそのまま)。`unshare -rn` は AppArmor (`kernel.apparmor_restrict_unprivileged_userns = 1`) で使えなかった。
  bwrap がなければ止まる (`OPOKAY_ALLOW_NET=1` で外して動かす)。
- 速さは変わらない: 9B (Q4_K_S、MTP なし) の `qwen_timing` 128 トークンで、プリフィル 352.8 / 351.5 tok/s (bwrap なし) と
  352.4 / 351.5 (あり)、デコードはどれも 15.2 tok/s (交互に 2 回ずつ)。

### 8.72 `opokay worker` と Ruby 版の summarize (2026-11-20)

ユーザーの希望: コマンドを Ruby で書き、出力やプロンプトは Ruby で自由にし、重いところは Rust に任せる。

- つなぎ方は 3 つを比べた: ネイティブ拡張 (magnus / rb_sys: GPU の失敗で Ruby ごと落ちる、GVL とスレッド)、`opokay serve` に
  HTTP (ソケットを使う、トークン数とプレフィックスの使い回しと時間の内訳がない)、子プロセスと JSON の行。3 つ目にした (ネット
  ワークを使わない、落ちても Ruby は続けられる、`EngineClient` と同じ形でエンジンに渡せる)。
- `opokay worker` (`worker.rs`): 要求と応答は DESIGN §6。`load` を別にしたのは、KV の大きさを文書を数えてから決めるため
  (summarize と同じ順)。
- Ruby (`ruby/`): `Opokay::Worker`、`Gen`、`Documents`、`RunLog`、`Summarize` (`summarize.rs` のプロンプトと段取りを写した)。
- 確認 (Qwen3.5-0.8B、GPU、温度 0): リポジトリの README の先頭 3,500 字 (1 部分) と DESIGN の先頭 6,000 字 (2 部分、
  `--parallel` 1 と 2)、見出しのないテキスト (書名をモデルに尋ねる) で、Rust の `summarize` と Ruby の `opokay-summarize` の出力が
  バイト単位で同じ。実行ログも時間以外の項目が同じ。部分を 900 トークンにしたときは両方とも同じ所 (部分の要約が短くならない) で
  止まった。
- 並べて生成すると、密なモデルの既定 (`--mix auto` で入れる、8.63) では Rust どうしでも出力が揺れる (プリフィルの一片が生成中の
  パスに入るかどうかが時間で変わり、その行は int8 の活性で計算される)。比べるときは `--mix off`。
- 速さ: 0.8B で 2 文書の要約が Rust 118.5 s、Ruby 123.9 s (1 回ずつ。JSON の行のやり取りはトークンの生成に比べて小さい)。
- テスト: `ruby -Iruby/lib ruby/test/test_worker.rb` (0.8B、CPU、1.5 s: 読み込み前の要求、extract、生成中の文字、
  システムプロンプトの状態の使い回し、打ち切り)。

### 8.73 Ruby 版の review (2026-11-20)

- `ruby/lib/opokay/review.rb` (`review.rs` を写した)、共通部分を `Opokay::Command` に (オプション、読み込む前に文書を開いて分ける、
  KV の大きさ、文書を並べる)。既定のプロンプトは `ruby/lib/opokay/prompts/review.md` (Rust の `review_prompt.md` の写し)。
- 確認 (0.8B、GPU、温度 0、`--mix off`、DESIGN の先頭 6,000 字と見出しのないテキストの 2 文書): 1 回で読む既定、
  `--part-tokens 1500` (部分のメモから全体)、それに `--parallel 2` で、Rust の `review` と出力がバイト単位で同じ。共通部分に
  移した後の summarize (`--part-tokens 2200 --parallel 2`) も同じ。
- `scripts/docs.sh run ... --ruby`: Ruby 版で動かす (bwrap の中で Ruby ごと、worker はパイプだけ)。0.8B (GGUF) の summarize で
  Rust と同じ出力、実行ログに `impl: "ruby"`。

### 8.74 スキャンの PDF と OCR (2026-11-21)

- 書籍が 21 冊増え、うち 2 冊 (book_N、8 ページと 16 ページ、350〜600 dpi の画像) は `pdftotext` で 8 字と 16 字しか取れない。
  多くの文書を渡すと、モデルを読む前に開けない文書が 1 つあるだけで全体が止まっていたので、その文書だけを飛ばして最後に失敗と
  数えるようにした (Rust は `batch::open_all`、Ruby も同じ)。`scripts/docs.sh` も、失敗があっても `both` の後半と一覧の更新まで
  続け、最後に 1 で終わる。
- OCR は NDL OCR-Lite にした (ユーザーの決定。日本語向け、CPU、CC BY 4.0、ONNX のモデルがリポジトリに入っている、約 300 MB、
  venv 約 330 MB)。YomiToku (表や段組みに強い、PyTorch、CC BY-NC-SA) と Tesseract も候補だった。
- `scripts/docs.sh ocr DIR` が `DIR/pdf/ocr/STEM.txt` に書き、opokay はスキャンの PDF の隣にそれがあればページとして読む
  (`doc::ocr_path`)。書名の `titles.tsv`、出力の名前、Ruby 版はそのまま使える。
- 計測 (bwrap の中、ネットワークなし): 8 ページを 150 dpi で 12.6 s (2,101 字)、300 dpi で 15.7 s (2,095 字)、メモリ約 1.3 GB。
  2 冊の本番 (300 dpi): 8 ページ 14 s (2,111 字)、16 ページ 23 s (10,276 字)。OCR の精度はまだ見ていない (ユーザーが見る)。

### 8.75 NDL OCR-Lite を Rust で (opokay-ocr、2026-11-21)

ユーザーの希望: NDL OCR-Lite を Rust から使う。3 案 (ONNX Runtime の `ort`、Rust だけの実行系 `tract`、自前の GPU のカーネル)
から、ユーザーが tract を選んだ。

- tract 0.23.10 で 4 つのモデル (DEIM 4,249 ノード、PARSeq 3 つ) がそのまま読めた。NDL のリポジトリの見本の画像 2 枚で、検出が
  onnxruntime と同じ (44 と 14 個、ラベルと枠が同じ、点数の差は 1e-5 程度)。
- 遅かったのは tract の `GridSample` (点ごとに Vec を作って N 次元で引く)。点が入力の内側に落ちるほど遅く、見本では目立たない
  (検出 1.1 s) が、本のページでは 4.4〜4.9 s。2 次元の bilinear (0 埋め) を自前の op にして、入力の型付きのモデルで差し替えた
  (`grid_sample.rs`)。本のページで 1.2〜2.0 s。onnxruntime は 8 スレッドで 0.39 s。
- 前後の処理を Python から写した: Pillow の bicubic (固定小数点まで、`resize_pil_bicubic`)、OpenCV の `INTER_LINEAR` (横は整数、
  縦は SIMD の行の式 `((S0>>4)*b0>>16 + (S1>>4)*b1>>16 + 2)>>2`、縦は重みを端で切らない、2 分の 1 ちょうどは INTER_AREA)。乱数の
  画像 20 通り (大きさ 7×3〜3562×3562) で Pillow 13.0 と OpenCV 4.11 と 1 画素も違わない。XML の組み立て
  (`convert_to_xml_string3`、添字のずれもそのまま)、読む順番 (XY-cut、`sort_lines` の比べ方は推移律を満たさないので CPython 3.12 の
  ソートの最初の run と二分挿入まで写した (64 個以上は安定ソート)、割注のまとめ、networkx の `all_simple_paths` の順の最短の経路)。
- 確認: 同じ画像 (PNG と PPM) で Python 版の出力と比べた。見本の 4 枚 (223 行) と、スキャンの 2 冊 (book_N、24 ページ、629 行、
  12,336 字) で、行の数、枠、順番、文字がすべて同じ。PDF からは Python 版が pdfium、Rust 版が poppler の `pdftoppm` で画像に
  するので、本の文字は 1.8〜2.5% 違う (画像が違うだけ)。
- 速さ (本の 24 ページ、Gemma の生成と同時): Python 30 s、Rust 76 s (読み込み 22 s、1 ページ約 2.3 s)。読み込みのほとんどは 100 字の
  認識器の最適化 (100 段の復号が展開されて 8,446 ノード、declutter に 16 s)。NNEF に残して読み直す案は、読み直した後の最適化に
  14.7 s かかって得が小さく、やめた。4 つを並べて読む。
- 使い方: `opokay ocr PDF...` (`ocr/STEM.txt` に)、`doc::open` は文字のない PDF でその場で OCR して残す (summarize、review、worker の
  extract)、`scripts/docs.sh ocr` も `opokay ocr` に (Python は使わない)。テストは `--test ndl_samples` (見本の PNG 2 枚、行の数と
  枠と文字のダイジェスト)。

### 8.76 chat --file: 文書について対話する (2026-11-21)

- `opokay chat MODEL --file BOOK` は文書を `doc::open` で開き (summarize と同じ取り出し、スキャンは `ocr/STEM.txt`、`titles.tsv`)、
  本文を「この文書に基づいて答え、根拠の箇所を示し、書かれていないことは推測と明示する」指示とともにシステムプロンプトに入れる
  (`load::file_system`、`--system` があればその後に)。
- KV は `--kv-tokens` がなければ文書のトークン数 + 8,192 (`CHAT_ROOM`) を 1,024 の倍数に (既定の 32,768 より小さくはしない)。
  渡した値が足りなければ要る数を示して止まる。返答の上限は `-n` がなければ 2,048 (`repl::Args::max_new_given`)。
- 確認: 0.8B (CPU、greedy) で 2 章のテキストに 2 問。2 ターン目はシステムプロンプトと前のやり取りの 221 トークンを使い回し、
  新しく読んだのは 21 トークン。
- tbf21 の 27 冊は 1,356〜88,955 トークン。Gemma 4 は KV 32,768 を超えると何倍も遅くなる (8.55) ので、丸ごと入るのは一部。
  長い本は 35B-A3B で読む。(会話の分 8,192 を残すと Gemma に収まるのは 24,576 トークン以下の 8 冊)

### 8.77 Mac (Apple M2、Metal) で動かす (2026-11-22)

ユーザーの希望: Mac でも動かす。決めた範囲は、0.8B〜9B をまず正しく動かすこと (速さの詰めは後)、検証用のダウンロードは
Qwen/Qwen3.5-0.8B (safetensors) だけ。機械は M2 (GPU 10 コア、ユニファイドメモリ 16 GB、Rust 1.99)。27B、35B-A3B、Gemma 26B は
Metal の推奨の作業領域 (16 GB 機で約 3 分の 2) に載らないので対象外。

- **しくみは yaxus から持ってきたもの**: macOS では wgpu の Metal が既定で、`OPOKAY_DEVICE=metal` で wgpu を通さない Metal
  (`dev::metal`、WGSL を naga で MSL に、fast math なし)。Apple 向けの調整 (`Tuning::for_device`) で行列積は f32
  (`msl::gemv2`、`msl::gemm`)。フォークの後に足した qwen35 / Gemma / MoE のカーネルは普通の WGSL なので、そのまま通った。
  行列コアの attention (16x16) は Metal に無く (8x8 だけ)、使われない。
- **直したもの**: clippy 1.99 の新しい指摘 (`chunks_exact` を `as_chunks` に、`ops::dot`。和の順は同じ)。macOS で GPU の
  メモリの警告が黙って出なかったので、`GpuBackend::memory_budget` (Metal の `recommendedMaxWorkingSetSize`) を足し、
  amdgpu の数が無いときはそれと比べる (他のプロセスの分は数えない)。`examples/deltanet_recurrence` が Vulkan 固定だったのを
  macOS では Metal に。実行時に壊れていたものは無かった。
- **テスト** (すべて Mac の上で):
  - `cargo test --workspace`、`RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets` が通る。
  - HF との一致 (CPU、`opokay-model` の ignored): 通る。隠れ状態の相対誤差 1e-6 以下、argmax の違い 0 (Linux と同じ程度)。
  - GPU のカーネルテスト (`tests/kernels.rs`): wgpu の Metal で 13 本すべて (28 分。初回のシェーダのコンパイルと時間を測る 2 本で
    ほとんど)、`OPOKAY_DEVICE=metal` で時間を測る 2 本を除く 11 本すべて (8 分)。
  - `qwen_vs_cpu` (0.8B、wgpu の Metal): f32 の経路で 11 本すべて。logits 1.6e-6、argmax 40/40、1,500 トークンの文脈で 9e-6、
    MTP の下書き 2.0e-6。投機ありと無しで greedy が同じ (1 系列と 3 系列)。wgpu の Metal は fast math でコンパイルするが、
    崩れなかった。
  - `qwen_vs_cpu` の既定の経路 (`OPOKAY_GPU_TUNED=1`): logits 1.8e-2、greedy 3/16 は Linux の記録 (8.12 の 0.8B safetensors、
    1.4e-2、3/16) と同じ程度。`two_stage_head_keeps_the_top` だけ落ちる (3.3e-3、基準 1e-3)。候補の logits を CPU がファイルの
    bf16 の行から計算し、比べる相手の GPU の出力行列は Q8 に丸め直したものなので、差は丸めの分 (f32 の経路では 1.4e-7)。
    Metal のせいではなく、bf16 の checkpoint を既定の経路で回したときのテストの前提の問題 (Linux では未確認)。
- **コマンド**: `opokay chat` (0.8B、greedy) で「東京の特徴を三つ」に 119 トークン、70.2 tok/s。`--mtp` (同じ safetensors) でも
  同じ 119 トークンだが 59.5 tok/s (下書き 1 個が 1 ステップの 0.26。0.8B では割に合わない)。`opokay serve` の `/v1/models` と
  `/v1/chat/completions` が答える。
- **速さ** (`qwen_timing`、0.8B の既定の経路、wgpu の Metal、計測 1〜2 回):

| プリフィル | 512 | 4,096 | 16,384 |
|---|---|---|---|
| tok/s | 1,300 | 920 | 396 |

  デコードは 14.2 ms (70 tok/s)。長いプリフィルが落ちるのは attention が行ごとのカーネル (`QwAttention`) だから。タイル版
  `qw_attn_tile_d256` はワークグループのメモリが 32,896 バイト (K の 32 キー分と `slots` の 128 バイト) で、Apple の 32 KiB を
  128 バイト超える。`slots` を外せば Apple でも使えるが、Vulkan と共通のカーネルなので 780M での計測と合わせて行う。
- 残り: 9B Q4_K_S での確認と計測 (ダウンロードはユーザーの判断で後)、llama.cpp の Metal との比較、Q5_K と IQ4_XS の MSL、
  Apple 向けの `Tuning` の値 (780M のまま)、`scripts/docs.sh` の macOS 対応 (bash 3.2 に無い `mapfile`、`flock`、`bwrap`)。

### 8.78 Mac での高速化の試行 (2026-11-22)

8.77 の続き。0.8B (bf16 → Q8、既定の経路) で、メモリを大きく使わない範囲 (KV は 16k トークンまで) で試した。この Mac は時間帯で
速さが 2 割ほど揺れる (同じバイナリの chat で 60〜87 tok/s) ので、比べるものはバイナリを分けて交互に測った。

**時間の内訳** (`OPOKAY_PROFILE=2`、4,096 トークンのプリフィル): 行ごとの attention (`qw_attention_g4_d256_kvh`) 36%、
`qw_recurrence` 15%、行列積 (`gemmf2_q8`) 合わせて 35%。デコード (32 トークン、2 段の出力): GLU の GEMV 16%、`qw_recurrence`
12% (1 回 119 µs)、粗い出力 (Q2_K) 10%。

**1. attention のタイル版を Apple で (やめた)**: `qw_attn_tile_d256` は workgroup メモリが K の 32 キー分 (32 KiB) と `slots`
(128 バイト) で、Apple の 32 KiB を超える。`slots` を subgroup のシャッフルで配る変種 (レーン `i` がキー `i % 32` の置き場所を
引き、使うレーンが `subgroupShuffle` で受け取る。PV の分岐の外で) を書いた。CPU との一致は通ったが、4,096 トークンで 741〜751 tok/s
と、行ごとのカーネル (910〜920) より 2 割遅い (attention 2,960 ms 対 1,859 ms)。取り消した。

**2. wgpu を通さない Metal**: 512 トークンでプリフィル 1,334〜1,353 tok/s とデコード 15.5〜16.0 ms で、wgpu の Metal (1,258〜1,335、
13.9〜16.0 ms) と揺れの中で同じ (yaxus の記録と同じ)。

**3. DeltaNet の更新をヘッドあたり複数のワークグループに (取り入れた)**: 状態の列 (V の次元) は互いに独立なので、
`qw_recurrence` を (V ヘッド, run, 列のブロック) ごとにした。256 レーンが `COLS` 列 × `256 / COLS` 行群を持ち、列の内積は行群の
順に足す。0.8B は V ヘッドが 16 個で、ヘッドに 1 つでは M2 の GPU が空いていた。

| 列 / ワークグループ | デコード 1 回 | プリフィル 512 行 1 回 |
|---|---|---|
| 128 (これまで) | 100 µs | 1,585 µs |
| 64 | 73 | 996 |
| 32 | 40 | 775 |
| 16 | 42 | 849 |

- Apple では 32 列 (`qwen::shaders::recurrence_cols`)、ほかは 128 列のまま (780M では測っていない。128 列のときの式は前と同じ)。
  パスの大きさでは変えない (変えると検証のパスとデコードで丸めが変わり、投機で greedy が変わる)。
- 確認: `qwen_vs_cpu` の 11 本が通る (f32 の経路、logits 1.6e-6、投機ありと無しで greedy が同じ)。chat の出力は前と一字一句同じ。
- 速さ (交互に): `qwen_timing` のデコード 13.98 → 13.03 ms (4 回の平均、7%)、512 トークンのプリフィル 1,380 → 1,580〜1,610 tok/s、
  4,096 トークン 932〜938 → 1,027〜1,034 tok/s (その後のデコード 14.2 → 12.9 ms)。chat (300 トークン、greedy) 78.4 → 82.9 tok/s
  (5 回の平均)。
- 9B は V ヘッドが 32 個なので、効きは 0.8B より小さいはず (見積もり)。

**4. 2 段の出力**: `qwen_timing --two-stage` ではデコードが遅く出た (13.3 → 16.2 ms) が、chat で交互に測ると 2 段のほうが速い
(84〜87 対 71〜81 tok/s)。Mac でも既定のまま。

**残り**: 長いプリフィルの attention (16k で 396 tok/s。行ごとのカーネルが K/V を行ごとに読み直す)。780M で `qw_recurrence` の列の
分け方を測る (27B は V ヘッド 48 個、9B は 32 個)。

### 8.79 デコードと検証の attention: 系列の行で K と V を 1 回だけ読む (2026-11-22)

XeFlash (Intel Arc B60 の Qwen3.8-27B のエンジン) の長い文脈の attention (複数の行で K/V の読み込みを共有) を参考に、
長い文脈での 27B の生成の遅さ (8.67: 5.6 万トークンで 3.9 tok/s) に手を付けた。

- 27B の 1 パスの時間 (`qwen_timing --rows`、ms): 文脈 512 で 1 / 2 / 4 行 210 / 210 / 216 に対し、16,384 で 236 / 257 / 307 /
  430 (8 行)、49,152 で 279 / 343 / 478 / 754。MTP の検証の行がそれぞれ同じ KV (4.8 万で 1 ステップ約 3 GB: 16 層 x 4 KV
  ヘッド x 256 x K と V x f16) を読み直していた。
- `qw_attention` を (KV ヘッド, 系列の R 行) ごとのワークグループにした (`QwRuns` の run を R 行ずつ、`cpr` 個。R は最大 4 で
  行数から均等に、`attention_rows`)。まとめた行のキーの和集合を、一人のときと同じ 32 キーの区切り (分割 0 は `first`、その後は 32
  の倍数) で進め、行の範囲の外は重み 0 にする。範囲の外の区切りでは max も和も出力も変わらないので、行の結果はどの行と組んでも
  同じビット (テスト `rows_of_a_pass_match_one_at_a_time`: 1,500 トークンの後の 6 行のパスの各行が、1 行ずつと全 logits で同じ。
  f32 と整数のカーネルの両方)。
- カーネルだけの時間 (新しい example `attn_bench`、27B の形、f16 の KV、16 層分の ms) で詰めた。最初の形 (行をまとめただけ、
  内積の部分和を workgroup メモリで足す) は 4 行で 255 → 242、2 行では悪化 (workgroup メモリ 52 KB)。採ったもの:
  - subgroup のある GPU (`_sg`): キーの 8 レーンの内積を shuffle で足し、softmax は (行, ヘッド) ごとに 32 レーン (キーごと) で
    最大と和を shuffle で取る (6 レーンが 32 キーを順に回していた)。
  - V はレーンが 2 次元 (u32 1 つ) ずつ、前半 128 レーンが偶数のキー、後半が奇数のキーを読み、最後に足す (2 レーンが同じ u32 を
    読んでいた)。
  - キーの分割を約 96 ワークグループに (`SG_WGS`。256 より速い: 4.8 万の 1 行で 75 → 61。32〜768 で試し、12 CU の倍数あたりが
    よかった)。
  - 試して採らなかったもの: K を 16 バイトずつ (遅くなる)、V のループの 4 キーずつの展開 (変わらない)、1 区切り 64 キー (変わらないか
    遅い)。
- カーネルの時間 (16 層分、ms、4.8 万キー): 1 行 85 → 59、2 行 139 → 79、4 行 255 → 126、8 行 500 → 204。1 行でも K と V で
  約 3.7 ms / 層 (約 52 GB/s) で、読み出しの上限 (80 GB/s) にはまだ届かない。K だけ、V だけにするとどちらも約 2 ms で、足し算に
  なっている (重ならない)。
- 27B の 1 パス (ms): 16,384 で 227 / 225 / 244 / 292 (1 / 2 / 4 / 8 行)、49,152 で 262 / 258 / 304 / 407。プリフィルは変わらない。
- 27B の review (青空文庫の坊っちゃんの EPUB、56,776 トークン、`--mtp`、`--temp 0`、1 回ずつ): 変更前 1,173 s (読み込み 766 s、
  生成 1,513 トークン 3.7 tok/s)、変更後 990 s (読み込み 762 s、生成 1,300 トークン 5.7 tok/s)。
- 出力は変更前と同じではない (同じ greedy で 1,215 バイト目から分かれた)。足す順が変わった (部分和の木、softmax の和、V の
  半分ずつ) ので丸めが変わり、近い候補で別の方を選ぶことがある。CPU との差 (`long_context_decode_matches_cpu`、0.8B、1,500 トークン
  の後) は変更前と同じ 1.5〜1.8e-6。
- 最初の比較では `opokay` を作り直し忘れ (examples とテストだけ作っていた)、変更前どうしを比べていた。

### 8.80 Qwen2.5 (architecture `qwen2`) を読む (2026-11-29、issue #2)

Ruby の LoRA fine-tuning を Python なしで動かすため、torobi (MLX) が merge して書く HF の配置 (`model.safetensors`、
`config.json`、`tokenizer.json`) の Qwen2.5-Coder-0.5B を opokay で生成できるようにした。確かめたのは Qwen/Qwen2.5-0.5B (base)。
Llama (BOS と `rope_scaling` が別)、LoRA を載せたままの生成、sliding window、速さの詰めはやっていない。

- 設定 (`Config::from_hf_qwen2`、`Config::qwen2`): `model_type: "qwen2"`。層はすべて attention (`LayerKind::Full`)、`head_dim` は
  `hidden_size / heads` (あれば `head_dim`)、RoPE は head 全体 (`rotary_dim = head_dim`)、`rope_theta` はトップか `rope_parameters`。
  `use_sliding_window: true`、`hidden_act` が silu でないもの、`rope_scaling` が default でないものは断る。
- モデル: qwen35 の full attention 層との違いは、q / k / v に bias がある (o にはない)、q / k の norm がない、出力のゲートがない、
  norm の重みが `1 + w` ではなく `w` そのもの (HF の Qwen2RMSNorm)。`Mixer::Full` に `bias` を足し、q / k の norm は `Option`
  に (`QwenOps::gated_attention` の `q_norm` / `k_norm` が `Option`、ゲートの有無は q の幅が `heads * 2 * head_dim` かで決める)。
  bias は新しい演算 `QwenOps::add_bias` で行列積の後に足す。norm は `Source::plain_norm` で読み込み時に 1 を引き、既存の
  `rmsnorm` (`1 + w`) をそのまま使う。`tie_word_embeddings: true` は埋め込みの表をそのまま出力行列に使う (qwen35 の 0.8B と同じ)。
  テンソル名は `model.layers.N...` (qwen35 の `model.language_model.layers.N...` と違う)。
- チャット (`Format::Qwen2`、`render_qwen2`): ChatML、`<think>` なし、停止は `<|im_end|>` と `<|endoftext|>`。system がなければ既定の
  `You are Qwen, created by Alibaba Cloud. You are a helpful assistant.` を入れ、内容は trim しない。HF の Qwen2.5-0.5B-Instruct の
  テンプレートの出力と文字列とトークンで一致 (11 の会話、`tests/golden/qwen2_chat.jsonl`、生成は `gen_chat_qwen2.py`)。
  サーバは思考の終わりがないモデルでは返答を推論に回さない (`Splitter`)。
- GPU: bias は `Add` カーネルに周期 (`period`) を足して (`a[i] += b[i % period]`)。`qw_qk_prep` は q / k の norm を飛ばせて (`plain`)、
  q の行の幅を取る (`qw`)。`qw_attention` と `qw_attn_combine` はゲートを `gated` で切る (ゲートありのときの式は同じ)。
  prefill のタイル版 (`attn_tile`、HD 256 固定) と行列コア版は `gated` かつ `hd == 256` でだけ通る。
- head_dim 64 で見つけた不具合: subgroup 版の `qw_attention` (`_sg`) は V の 256 次元を 128 レーンが 2 次元ずつ受け持つ前提で、
  head_dim が 256 より小さいと `dl >= HD` のレーンが `o` の他のヘッドの出力と workgroup メモリの `qs` の外に書いていた (qwen35 は
  head_dim 256 しかなく、これまで通らなかった)。`dl < HD` のレーンだけが V を足し、書くように直した (256 では何も変わらない)。
  `qwen_kernels_parse_and_validate` に head_dim 64 と 128 を足した。
- 2 段の出力 (`--exact-head` の逆) は Q2_K で行が 256 の倍数でなければ作れず (hidden 896 は 3.5 ブロック)、`opokay chat` が
  「Q2K needs rows of whole blocks of 256」で止まった。`Model::two_stage_head_fits` で、合わなければ厳密な logits にする (メッセージを 1 行)。

確認 (この機械、Radeon 780M、Vulkan):

- CPU の f32 が HF と一致 (`tests/qwen2.rs`、torobi の `test/oracle/qwen2.5-0.5b.forward.json` を `tests/golden/` に写した。
  transformers 5.16.1、f32、CPU): 最終 norm 後の隠れ状態の最大誤差 (最大値に対して) 1.4e-5 と 1.1e-5、上位 10 の logits の誤差
  7.3e-5、次のトークンも同じ。oracle の `input_ids` は 8 トークンで切れている (日本語の入力は HF でも 11 トークン)。テストは
  oracle の ids が encode の先頭と一致することを見る。
- GPU と CPU (`OPOKAY_QWEN35=<Qwen2.5-0.5B のディレクトリ> cargo test --release -p opokay-gpu --test qwen_vs_cpu -- --ignored
  --test-threads 1`): f32 のカーネルで `gpu_matches_cpu` (40 行の隠れ状態の層ごとの誤差 2.5e-6 以下、logits 4.3e-6、全位置の argmax
  と greedy 16 トークンが同じ、130 行をまたぐ分割とデコード 1〜2e-6)、`long_context_decode_matches_cpu` (1,500 トークンの後 1〜2e-6)、
  `chunked_prefill`、`two_sequences_in_one_pass`、`rows_of_a_pass_match_one_at_a_time` (全 logits が同じビット)、`resumed_from_a_snapshot`、
  `rollback` が通る。`OPOKAY_KV_F16=1` では 1e-3 前後 (f16 の KV の丸め)。`OPOKAY_GPU_TUNED=1` (既定の経路) は random の
  トークン列で logits が 6.6e-2 (qwen35 0.8B は 3.0e-2) と、テストの許容 5e-2 を超える。f32 の経路が 1e-6 で合うので量子化の
  誤差と読み、実文の確認は新しいテスト `qwen2_default_gpu_matches_hf` (既定の経路を HF の oracle と比べる): 次のトークンが
  同じで、上位 10 の logits の誤差は 0.09 と 0.25 (最大の logit は 15.7 と 19.2)。
- qwen35 0.8B の `qwen_vs_cpu` (6 テスト) と `opokay-model` の golden は変わらず通る。
- `opokay chat` (greedy、`<|im_start|>` の後に base モデル): CPU は HF の greedy と同じ (`Assistant` の繰り返し)、GPU は別の語から
  始まる。HF の上位 2 つの logits が 13.828 (`Assistant`) と 13.819 (`You`) と僅差で、量子化で入れ替わっただけ。GPU は
  チャットで約 100 tok/s、CPU は約 48 tok/s (どちらも 40 トークンの 1 回きり)。`opokay serve` は返答を content に返す。
- Mac (Metal) の `qwen_vs_cpu`: 8.84 (subgroup 版 attention が Apple で壊れていたのを直した後、両方の経路で通る)。
- Qwen2.5-0.5B 以外 (1.5B 以上は head_dim 128、hidden が 256 の倍数) は動かしていない。subgroup の f16 のカーネルは head_dim が
  32 の倍数を前提にする (64 と 128 は通る)。

### 8.81 worker の tokenize と render の generation_prompt (2026-11-29、issue #3)

学習データのトークン化とテンプレートの描画を opokay の worker に任せるため (学習側は torobi でトークナイザを持たない)。

- `{"op":"tokenize","texts":[...]}` → `{"ids":[[...],...]}`: `count` と同じ `Tokenizer::encode` (追加トークンは 1 つの id、BOS / EOS は足さない)。
- `render` に `"generation_prompt": B` (省略時 true、これまでの動き)。false で assistant の始まりを末尾に付けない。
  `generate` の経路は変えていない。
- どちらもモデルを読む前 (`load` の前) に使える。MODEL に HF のディレクトリを渡すと `tokenizer.json` と `config.json` から
  トークナイザとチャット形式を作る (重みは読まない。Qwen2.5-0.5B で `format: "qwen2"`)。
- 確認: Qwen2.5 の `tokenizer.json` で HF の `tokenizer(text, add_special_tokens=False)` と同じ ids と decode (36 のテキスト: 日本語、
  コード、空白と改行の続き、文中の `<|im_start|>` / `<|im_end|>` など、`tests/golden/qwen2_tokenizer.jsonl`、`gen_tokenizer_qwen35.py` で
  作った。`tests/qwen2.rs::encodes_like_hf`)。worker に直接渡した 3 つのテキストも HF と同じ ids。`generation_prompt: false` の描画は
  `apply_chat_template(add_generation_prompt=False)` と一致 (8.80 の `qwen2_chat.jsonl` の 3 つの会話、worker の単体テスト
  `render_without_the_generation_prompt`)。Ruby の `Worker#tokenize` と `render(generation_prompt:)` を足し、`test_worker.rb` で確かめた。

### 8.82 レビューの修正: Qwen2 の既定の system をテンプレートから読む ほか (2026-11-29)

8.80 と 8.81 のレビューで見つかったものを直した。

- Qwen2 の既定の system プロンプトは、チェックポイントの chat template (`tokenizer_config.json` の `chat_template`、または
  `chat_template.jinja`) から読む (`Config::from_hf_dir`、`chat::qwen2_default_system`、`Format::Qwen2 { system }`)。
  `'<|im_start|>system\n...<|im_end|>\n'` のうち `+ messages[0]['content']` に続かないものの中身を取る。テンプレートに無ければ system の
  ターンを付けず、テンプレート自体がないチェックポイント (merge 済みの fine-tune など) は Qwen2.5 の文にする。Qwen2.5-0.5B
  (base) のテンプレートの既定は `You are a helpful assistant.`、Instruct は `You are Qwen, created by Alibaba Cloud. ...` と違う。
  golden (`qwen2_chat.jsonl`) は Instruct のディレクトリの設定で一致。`Format` は `Copy` のまま (文はプロセスの間 leak して持つ)。
- Qwen2 は `split_reasoning` で分けない (返答に `</think>` という文字列が出ても本文のまま)。
- GPU は head_dim が 32 の倍数でなければ断る (f16 の subgroup カーネルの K のループは 32 次元ずつ)。q と k の norm は両方あるか両方
  ないか。`attention_bytes` が subgroup 版の `pw` を少なく数えていたのを直した。
- worker の `PROTOCOL` を 2 に (Rust と Ruby)。`ready` の `format` は `Format::name`。
- `from_hf_qwen2` は `head_dim` があれば hidden / heads の割り切れを見ない。`attn_bench` の `CUT=v` と `WGS=N` を subgroup 版にも効かせ、
  何にも当たらなければ止める (まだ動かしていない)。`qwen2_default_gpu_matches_hf` は重みがなければ skip。DESIGN の worker の説明を更新。

### 8.83 Ruby の gem: `require "opokay"` は worker だけ、本体は PATH からも (2026-11-29)

他のアプリケーションから `Opokay::Worker` を使うため。そのアプリケーションは、学習側のトークン化と生成を worker に任せる (8.81)。

- `require "opokay"` は `Opokay::Worker` だけを読む。文書のコマンド (`Gen`、`Command`、`Summarize`、`Review` ほか) は
  `require "opokay/commands"` (`ruby/lib/opokay/commands.rb`)。`exe/` の 2 つはこちらを読む。読む順はこれまでと同じ。
- `Worker.bin` は `OPOKAY_BIN` (空なら無いものとする)、なければリポジトリのリリースビルド、なければ PATH の `opokay`。
  これまでは前の 2 つだけで、gem として入れるとリポジトリが無いので見つからなかった。チェックアウトではリリースビルドを
  PATH より先にする (Ruby の側と同じ版の本体)。どれも無ければリリースビルドのパスを返し、エラーはそれと 3 つの手段を言う。
- gemspec の `summary` を worker と文書のコマンドの両方に。
- 起動の失敗: `ready` が来て protocol が違うときだけ「別の版の opokay」と言い、`ready` の前に終わったとき (モデルの
  パスが無いなど) は使った本体の名前と最後の知らせだけを言う (理由は worker の stderr、`log` に出る)。
- `test_worker.rb` は、選ばれた本体がリリースビルドか `OPOKAY_BIN` のときだけ動く (PATH の古い `opokay` で落ちないように)。
  環境変数ではなく選ばれた本体で見るので、`Worker.bin` が無視する空の `OPOKAY_BIN` でも PATH のものは通さない。
- 確認: `ruby/test/test_bin.rb` (モデル不要、6 本): `OPOKAY_BIN`、リリースビルドと PATH の順、PATH だけのとき、
  `require "opokay"` が `Summarize` を読まないこと (別のプロセスで)、起動の失敗の 2 通り (偽の本体で)。
  `test_worker.rb` は Mac (M2) で通る。
  `exe/opokay-summarize`、`opokay-review` の `--help` が出る。
- 本体を gem に入れること (torobi と同じ platform gem) はまだしない。

### 8.84 Mac (Metal) で subgroup 版の attention が壊れていたのを直した (2026-11-29)

HISTORY 8.80 の「未確認: Mac の `qwen_vs_cpu`」を Mac (Apple M2、Metal) で流したところ、Qwen2.5 だけでなく Qwen3.5-0.8B も、
最初の full attention の層から先の隠れ状態が NaN になった (wgpu の Metal も `OPOKAY_DEVICE=metal` も)。8.77 では通っていたので、
attention の書き換え (8.79、コミット `cd2a818`) の前後で切ると、そこからだった。Metal の `subgroups` を切ると 1e-6 で通る。
Linux (Radeon 780M、Vulkan) では通るので、Apple だけで起きる。

- **原因**: `ATTENTION_SG` の 2 か所で、1 つの vec4 の別々の成分を別々の lane が同時に書いていた。`pw[pi / 4u][pi % 4u] = ev;` (softmax の
  重み) と `HALF_STORE` (奇数番目のキーの和を偶数番目の lane に渡す `qs[..][dl % 4u]`)。Apple のコンパイラは成分への書き込みを vec4 全体の
  読み出しと書き戻しにするらしく、同時に書くと互いの成分を消す (AMD では成分ごとのストア)。
- **見つけ方**: `examples/attn_check.rs` (新、CPU の参照との比較。Qwen3.5-0.8B と Qwen2.5-0.5B の形、1 行と 4 行、5〜200 キー、f32 の KV) で
  SG 版だけが 5 キーでも 1e36。カーネルの終わりに `part` / `mst` / `lst` / `pw` を `po` に書かせて CPU と並べると、キーの内積と
  `mst` / `lst` は合い、`pw` だけが 4 成分のうち head 3 だけ正しかった。`pw` を直すと NaN が消え、誤差が 0.07〜1.5 残り、`HALF_STORE`
  を直すと 2〜6e-8 (plain 版と同じ) になった。
- **直し**: `pw` は `array<f32>` (書くときは 1 float、読むときは 4 つから vec4 を作る)。`HALF_STORE` は隣の lane (`li ^ 1`) の値を
  `subgroupShuffleXor` で受け取り、偶数の lane が vec4 を丸ごと書く。ほかのカーネルに同じ形 (workgroup の vec 配列の成分への書き込み) は無い。
- **確認** (Mac、M2): `qwen_vs_cpu` が Qwen3.5-0.8B で 13 本すべて (wgpu の Metal と `OPOKAY_DEVICE=metal`)。Qwen2.5-0.5B は
  `gpu_matches_cpu` (logits 4.8e-6、argmax 40/40)、`long_context_decode_matches_cpu`、`chunked_prefill`、`two_sequences`、`rows_of_a_pass`、
  `resumed_from_a_snapshot`、`rollback`、`qwen2_default_gpu_matches_hf` (上位 10 の logits の誤差 0.078 と 0.263、Linux の記録と同じ程度) が
  両方の経路で通る。
- **未確認**: Linux (Radeon 780M) で、`qwen_vs_cpu` が変わらず通ること、`attn_bench` で速さが落ちていないこと (`pw` の読みが vec4 1 回から
  スカラー 4 回になった)。`opokay chat` と worker での実際の生成を Mac で。

### 8.85 subgroup 版の attention の `pw` は Apple だけスカラーに (2026-11-29)

8.84 で `pw` (キーごとの softmax の重み) を `array<f32>` にして Radeon 780M で `attn_bench` が最大 4% 遅くなった。
原因を切り分けた (27B の形、f16 の KV、各 5 回の中央値、8.84 の前と同じ形のカーネルを基準に 14 通りの平均):

| `pw` | HALF (奇数キーの和の受け渡し) | 平均の差 |
|---|---|---|
| スカラー (8.84) | shuffle (8.84) | +1.7% (最大 +4.0%) |
| vec4 | shuffle (8.84) | +0.2% |
| スカラー | 8.84 の前 | +1.7% |

遅くなったのは `pw` の読みだけで、V を足し込むループが 16 バイトの読み 1 回の代わりにスカラーの読み 4 回になる。HALF の
shuffle は影響がない。

- 直し: `attention_with(.., scalar_pw)`。`scalar_pw` は `Vendor::Apple` だけ true (`qwen_shaders::scalar_pw`、`KernelId::source` が
  デバイスの `caps` で決める)。ほかは 8.84 の前と同じ vec4 の `pw` に戻した (書くのは `pw[pi / 4u][pi % 4u]`、読みは 1 回)。
  HALF の shuffle は両方に残した。`qwen_shaders::attention` は従来どおりスカラー版。
- 試して採らなかった: スカラーで書いてから 1 レーンが vec4 にコピーする案 (barrier が 1 つ増えて、r=4 の行で +6〜12%)。
  1 レーンが 4 つの (行, ヘッド) の重みを持って vec4 を丸ごと書く組み替えは、手間に対して得が小さいので見送った。
- 確認 (Radeon 780M、Vulkan): `attn_bench` の 14 通りの平均が 8.84 の前との差 -0.1% (最大 +0.2%)。`attn_check` はスカラー版と vec4 版の
  どちらも最大誤差 7.7e-8、NaN なし。`qwen_vs_cpu` は 0.8B で 13 本、Qwen2.5-0.5B で 4 本、`tests/kernels.rs` 13 本、単体テスト
  (shader の検証、Apple だけスカラーになること) が通る。
- 未確認: Mac では 8.84 と同じカーネルが選ばれるはずだが (`attention_weights_are_scalars_on_apple_only`)、Mac での `qwen_vs_cpu` はまだ。

### 8.86 `opokay convert`: Qwen2 / Qwen2.5 の HF のディレクトリを GGUF に (Python 無し、2026-11-29)

rpeft (Ruby の LoRA fine-tuning) の `export_gguf` を Python なしで動かすため。rpeft は llama.cpp の `convert_hf_to_gguf.py` を呼んでいる。
学習した adapter を merge したモデル (torobi の `export_model!(merge:)`、HF の配置) を、llama.cpp / Ollama / opokay が読める 1 つの
GGUF にする。`opokay convert HF_DIR -o OUT.gguf [--outtype f32|f16|bf16|q8_0] [--name N] [--no-chat-template]`。

- **仕様は llama.cpp の変換器のソースから** (2026-11-29 の master。変換器は `conversion/` に分かれ、Qwen2 は基底クラスの標準の処理)。
  - メタデータ: `qwen2.{block_count,context_length,embedding_length,feed_forward_length,attention.head_count,head_count_kv,
    layer_norm_rms_epsilon,rope.freq_base}` (`head_dim` が config にあれば `key_length` / `value_length`)、`general.*` (`file_type`、
    `quantization_version` 2、`size_label` は gguf-py の `size_label` と同じ)。
  - テンソル: `token_embd`、`blk.N.{attn_norm,attn_q,attn_k,attn_v,attn_output,ffn_norm,ffn_gate,ffn_up,ffn_down}`、`output_norm`、
    tied でなければ `output`。q / k / v の bias あり、q / k の並べ替えなし。1 次元と `*_norm.weight` は f32、残りは出力の型。Q8_0 は行が 32 の倍数でなければ
    f16 に落とす (変換器と同じ)。
  - 語彙: `gpt2` BPE、`pre` は `qwen2`。トークンはモデルの `vocab_size` まで並べ、tokenizer.json に無い id は `[PAD<id>]` (型 5)。追加トークンは
    `special` か `<|...|>` なら CONTROL (3)、他は USER_DEFINED (4)。merges は文字列でも `[a, b]` の対でも (対の中の空白は U+0120)。bos / eos / pad などの id は
    tokenizer_config.json のトークン名を tokenizer.json の追加トークンから引き、残りは config.json の `*_token_id` (変換器の `SpecialVocab` の順)。
    `add_bos_token` / `add_eos_token` は post_processor が ByteLevel なら false。chat template は `chat_template.jinja`、`chat_template.json`、
    tokenizer_config.json の順 (`--no-chat-template` で外す: rpeft の `chat_template: false`、`gguf_new_metadata.py` が要らなくなる)。
- **知らないものは断る**: model_type が qwen2 以外、`use_sliding_window`、rope scaling (yarn など)、Qwen2 の split の正規表現でない pre-tokenizer
  (`pre = qwen2` と名乗ると llama.cpp が別の切り方をする)、ByteLevel 以外の post_processor、名前の分からないテンソル、config と形が合わない重み。
  どれも何も書かずに理由を言う。出力は既存のファイルを置き換えず、失敗してもファイルを残さない (同じディレクトリに書いてからリンクする)。
- **量子化は gguf-py とビット単位で一致**: `opokay-core::gguf_write` (新) の f16 / bf16 / Q8_0 を、公式の `gguf` パッケージが同じ f32 から作ったバイト列
  (`tests/golden/gguf_quant.json`、`gen_gguf_quant.py`: 普通の重み、小さい値、大きい値、零のブロック、四捨五入の境界、f16 の範囲外、NaN、inf の 1,760 個) と比べる。
- **確認** (Qwen2.5-0.5B、この Mac): f16 に 4.7 秒 (994,156,288 バイト)、Q8_0 に 1.8 秒 (531,067,648 バイト)。公式の `GGUFReader` で
  読める: 290 テンソル (f16 は F16 169 + F32 121、Q8_0 は Q8_0 169 + F32 121)、形は HF の逆順、チェックポイントとの誤差は f16 で 3.6e-7、Q8_0 で 4.0e-3 (最大値に対して)、
  トークン 151,936 個 (型 1: 151,643、3: 20、4: 2、5: 271) が tokenizer.json の語彙と同じ、merges 151,387 個が同じ。
- **llama.cpp の変換器と同じファイル** (llama.cpp `918fe46` (2026-11-28) の `convert_hf_to_gguf.py` を隔離した venv で同じチェックポイントに流し、
  `scripts/diff_gguf.py` で突き合わせた): f32、f16、bf16、Q8_0 のどれも、**290 テンソルの型、形、バイトがすべて一致**。キーと値は 27 個のうち 26 個が
  同じで、違うのは `general.name` と、公式だけが書く `general.finetune` (どちらもディレクトリ名 = HF のキャッシュのスナップショットのハッシュから決まる。
  こちらは `--name`)。f16 のファイルの大きさの差 96 バイトはその 1 キー分。
- **本物の llama.cpp で動く** (同じ `918fe46` を Metal でビルド): `llama-tokenize` が 8 つの文 (日本語、コード、空白の連続、絵文字、`<|im_start|>` などの
  特殊トークン、CRLF) で HF のトークナイザと同じ ids。`llama-completion` の greedy が、5 つのプロンプトのうち 3 つで opokay (HF の f32、CPU) と全文一致
  (f16 も Q8_0 も)。残りの 2 つ (コードの補完と「昔々…」) は途中から別の語になる: f32 の GGUF でも同じなので f16 の丸めではなく、上位 2 つが僅差の所で
  llama.cpp と opokay の数値が分かれた (8.80 の `Assistant` / `You` と同じ現象)。変換のせいではない (テンソルは公式と同じバイト)。
- 手元の注意: 検証用に GGUF を作ると 1 つで 1〜2 GiB で、f32 の公式と自前の 2 つを並べると 4 GiB。ディスクが満杯になって公式の変換が失敗した。
- まだしていないこと: Qwen2.5 の他の大きさ (1.5B 以上の head_dim 128、7B の untied な `output.weight`、分割された safetensors)、Instruct (chat template の
  既定の system)、merge 済みの fine-tune を通した一巡 (torobi の `export_model!(merge:)` → `opokay convert` → llama.cpp)。

### 8.87 `--lora`: LoRA の adapter を、merge せずに読み込み時に重みに足す (2026-11-29)

rpeft の `Adapter#generate` (merge せずに adapter を載せて生成する) のため。これまでは、adapter を base に merge した 1 GB 超のモデルを一度書いてから読んでいた。
`opokay chat|serve|worker MODEL_DIR --lora ADAPTER_DIR` で、MODEL_DIR は Qwen2 / Qwen2.5 の HF のディレクトリ、ADAPTER_DIR は PEFT の形
(`adapter_config.json` と `adapter_model.safetensors`。torobi の `export_adapter!` が書くものも、PEFT が書くものも)。

- **`opokay-core::lora`** (新): 重みの表 (`HashMap<String, TensorRef>`) に adapter を適用する。`W = W0 + (alpha / r) B A` を f32 で計算し、**触った重みは f32 で持つ**
  (bf16 に丸め直すと、adapter の小さな差分が落ちる。増えるのは adapter が触る q / v だけ)。`trainable_token_indices` の行 (`token_adapter.trainable_tokens_delta`、
  PEFT ではテーブルの行そのもの) は、テーブルの行を置き換える。`Model::load_with(path, backend, opts, lora)` が、表を作った直後、`build` の前に呼ぶ
  (`Model::load` は `None` で呼ぶだけ)。GGUF には適用しない (量子化済みの重みには足さない)。
- **知らないものは断る**: `peft_type` が LORA 以外、`use_rslora`、`use_dora`、`bias` が none 以外、`modules_to_save`、層ごとの rank / alpha、`target_modules` が正規表現、
  名前の分からないテンソル、モデルに無い重み、形が合わない行列、片方しかない lora_A / lora_B。どれも名前を挙げて断る。
- **確認**: 手計算の 3×2 (`W + 2 B A`)、PEFT の行の置き換え、bf16 の重みに 1.0 + 0.001 の差分 (bf16 では落ちる) が残ること、断る場合 (5 本、`opokay-core`)。
  実物 (Qwen2.5-0.5B、rpeft-torobi で学習した rank 8 の adapter、greedy 40 トークン、3 つのプロンプト): CPU (f32) は、merge した 2 GB のモデルと base + `--lora` が
  **3 つとも同じ出力** (adapter なしの base は説明文、あると Ruby のコードだけ)。GPU は 3 つ中 2 つが同じで、1 つは別の書き方 (GPU の経路は重みを Q8 にするので、
  f32 の和の最後の桁の違いが量子化の境界で効き、上位 2 つが僅差の所で入れ替わる。8.80 の `Assistant` / `You` と同じ現象)。読み込みは CPU で 3.7 秒
  (merge したモデルは 15.3 秒、merge 自体が別に 10 秒)。
- まだ: serve / summarize / review での使い方の確認、MoE や Qwen3.5 への適用 (名前の規則が違う)。

### 8.88 Qwen2 / Qwen2.5 の GGUF を読む。Qwen2 のトークナイザの分け方を直す (2026-12-02)

rpeft-torobi で学習して merge したモデルを `opokay convert` で GGUF にしたところ、opokay 自身がそれを読めなかった
(`GGUF pre-tokenizer "qwen2" is not supported (expected qwen35)`)。0.1.0 の CHANGELOG は Qwen2 を「HF のディレクトリか GGUF から」動かすと書いていたが、
読めたのはディレクトリだけだった。直したのは 3 か所。

- **設定** (`Config::from_gguf_qwen2`): `general.architecture` が `qwen2` なら `qwen2.*` を読む。head の大きさは `attention.key_length`、なければ
  `embedding_length / head_count`。既定の system prompt は、ファイルの `tokenizer.chat_template` から (無ければ Qwen2.5 のもの)。`from_hf_dir` と同じ。
  rope scaling と sliding window は断る。
- **重み**: llama.cpp の命名で、q / k / v のバイアスは `blk.N.attn_{q,k,v}.bias`、MLP の前の norm は `ffn_norm.weight`
  (Qwen3.5 の GGUF では `post_attention_norm.weight`)。並べ替えは無い (llama.cpp の変換器も Qwen2 の q / k は並べ替えない)。norm は Qwen2 の重みそのもの
  (Qwen3.5 のように 1 を足していない) なので、ディレクトリと同じく 1 を引いて層の `1 + w` に渡す。
- **トークナイザ**: `pre` が `qwen2` なら Qwen2 の正規表現で分ける。

トークナイザを見ていて、もう一つ分かったこと: Qwen2.5 の `tokenizer.json` の pre-tokenizer は `\p{L}+` で、Qwen3.5 の `[\p{L}\p{M}]+` ではない
(結合文字を前の文字に付けない)。opokay はどちらにも Qwen3.5 の正規表現を使っていたので、**HF のディレクトリから読む Qwen2 でも**、NFC で合成されない
結合文字のある文はトークン列が HF と違っていた (Qwen2.5-0.5B、HF の `tokenizers` と比べて、8 つの文のうちタイ語 8 → 6 個、母音記号つきのアラビア語 14 → 9 個が違う。
ヒンディー語、日本語、ロシア語、絵文字は同じ)。BPE の merge は Qwen2 の分け方で学習されているので、分け方が違えば別の id になる。
`tokenizer.json` の pre-tokenizer が名指す正規表現をそのまま使うようにした (名指していなければ Qwen3.5 のもの)。GGUF は `pre` で選ぶ (`qwen35` / `qwen2`)。
rpeft-torobi は学習データのトークン化に opokay の worker を使うので、こちらの方が影響は大きい。

- **確認**: 合成の Qwen2 (1 層) を f32 と Q8_0 の GGUF にして、ディレクトリから読んだものと設定が同じで、logits が f32 では 1e-5、Q8_0 では 2e-2 (最大値に対して)
  以内 (`convert` のテスト。どちらか一方の修正を戻すと落ちる)。golden (`qwen2_tokenizer.jsonl`) にタイ語、アラビア語、ヒンディー語を足した (transformers 5.25.0 で
  作り直し、既存の 36 行は同じ。修正前のコードではタイ語で落ちる)。実物: rpeft-torobi で学習して merge した Qwen2.5-0.5B と、その `opokay convert` (Q8_0) を
  worker で読み、2 つのプロンプトの greedy 20 トークンが同じ、上の 8 つの文のトークン列が同じ (どちらも HF の `tokenizers` と同じ)。

### 8.89 8.88 の見直し (2026-12-02)

8.88 の変更を見直して、5 か所を直した。

- **GGUF の sliding window**: `qwen2.attention.sliding_window` があると断っていたのをやめた。llama.cpp (2026-11-08 のチェックアウト) の変換器は、
  Qwen2 (`Qwen2Model`) にこのキーを書かない (書くのは DFlash の下書きモデルだけ)。llama.cpp の `qwen2` もこれを見ずに全位置を見るので、キーがあっても
  llama.cpp と同じに動く。HF のディレクトリの `use_sliding_window: true` はいまも断る。
- **`pre` の無い GGUF**: `tokenizer.ggml.pre` が無いか空で、`general.architecture` が `qwen2` なら Qwen2 の正規表現で分ける。llama.cpp が
  `pre` を書くようになったのは 2024 年の春 (llama.cpp の PR 6920) で、それより前に変換した Qwen1.5 のファイルにはこのキーが無い。llama.cpp は
  この場合 GPT-2 の正規表現に落とし、「品質が落ちる」と警告する。こちらはモデル自身のトークナイザの分け方にそろえる。
- **tokenizer.json の Split**: 正規表現を使うのは `behavior` が `Isolated` で `invert` が false のときだけにした (それ以外は断る)。
  ほかの behavior では、一致した部分の間の文字列を前後とつなげたり、独立した片として残したりするので、分け方が変わる。
  手元の tokenizer.json (Qwen3.5-0.8B、4B、Qwen3.8-27B、Qwen2.5-0.5B と -Instruct) はどれも `Isolated` / false。
  Qwen3.5 と 3.8 の正規表現は、以前の固定の `PATTERN` と一字一句同じなので、8.88 で tokenizer.json から取るようにしても分け方は変わらない。
- **テスト**: GGUF の `pre` で正規表現を選ぶテストを足した (`qwen2` / `qwen35` / 無し)。`"qwen2" => PATTERN` と書き換えると落ちることを確かめた。
- **既定の system prompt の文字列**: `Box::leak` をしていた 2 か所を `chat::qwen2_default_system` の中にまとめた。同じ文字列は一度しか持たず、
  Qwen2.5 の既定と同じ文字列なら定数を返す。読み込むたびに漏れることはなくなった。

QwQ のように `<think>` を使う qwen2 のファイルも、Qwen2.5 の ChatML として扱う。これはディレクトリから読むときも同じで、8.88 で増えた問題ではないので、
今回は直していない。

### 8.90 Q8 / Q4 / IQ4 の値の行に詰め物: IQ4_XS のプリフィル 1.24 倍 (2026-12-02)

8.27 と 8.51 で原因が分からなかった「IQ4_XS のプリフィルの GEMM が Q4_K より遅い」を調べた。原因は表引きではなく、値の行の間隔
だった。

**切り分け** (`gemm_int_timing` に 9B の形を足して、512 行、ms。表を引かない版と行の間隔を変えた版は計測のためだけで、値は誤り):

| | 24576x4096 | 4096x12288 |
|---|---|---|
| Q4_K | 17.97 | 9.36 |
| IQ4_XS | 21.31 | 10.96 |
| IQ4_XS、表を引かない (nibble をそのまま) | 19.86 | 10.22 |
| 同じく、尺度を定数に | 20.00 | 10.13 |
| IQ4_XS に `lean` の順 (8.60) | 21.52 | 11.92 |
| IQ4_XS、表は引いたまま、行の間隔を 64 バイト広げる | **16.87** | **8.84** |

- ISA (`RADV_DEBUG=shaderstats`): Q4_K は VGPR 96 本 (並べ替え前 81)、LDS 10,240 バイト。IQ4 は VGPR 128 本 (90)、LDS 26,624
  バイト (表 16 KB)。8.60 の規則ではどちらも CU に 2 つで、同時に載る数は同じ。表を引かない版は VGPR と LDS が Q4_K と同じになるが、
  まだ 1 割遅かった。`lean` にすると VGPR 80 本で CU に 3 つの側に入り、かえって遅い (8.60 の Q4_0 と Q8_0 と同じ)。
- 原因: IQ4 の値 (`wq`) は 1 行 K / 2 バイトで、K = 4096 なら 2,048、12,288 なら 6,144 バイト (2 KiB の倍数)。整数の GEMM は
  ワークグループの 64 行の同じ K の位置を一度に読むので、番地が 2 KiB おきに並んでぶつかる (キャッシュのセットかメモリの
  チャネル。どちらかは見ていない)。Q4_K は 1 ブロック 144 バイトで、1 行 2,304 バイト。8.27 の「表を引かない偽の版でも遅い」は
  この分だった。尺度の行の `pad_scales` (yaxus の 11.22、`docs/from-yaxus/HISTORY.md`) と同じ問題だが、yaxus の行列コアの GEMM
  では「重みの行に詰め物をしても改善せず」だった。int8 の GEMM は重みを 64 行まとめてワークグループのメモリに展開するので、重みの
  行の間隔が効く。
- 同じ並びの Q4_0 (K / 2 バイト) と Q8_0 (K バイト) にも効く (64 バイト、512 行): Q4_0 24576x4096 20.10 → 17.30 ms、
  10240x5120 10.19 → 9.84、Q8_0 24576x4096 23.41 → 18.17、10240x5120 12.59 → 10.28。

**入れた形**: Q8、Q4、IQ4 の値の行が 512 バイトの倍数 (128 u32 の倍数) なら、行の後に 128 バイト (32 u32) の 0 を置く
(`weights::pad_rows`、`QROW_PAD`、`QROW_MOD`。WGSL と MSL の `qstride`)。読み込み時に CPU で並べ、カーネルは行の始まりを
`row * qstride(...)` で引く (GEMM、GEMV、整数の GEMV、MoE、MSL の Q8)。計算の順は変わらないので結果のビットも同じ。

- 最初は全部の行に 64 バイトを足した。9B の IQ4_XS のプリフィルは 1.25 倍になったが、Gemma 4 と 35B-A3B のデコードが 2% 遅く
  なった (Gemma 36.0 → 36.9 ms、35B-A3B 37.3 → 38.0)。GEMV を単体で測ると (交互に 2 回)、Q8_0 の K = 2048 / 4096 で 1 行
  +2〜5%、Gemma の Q4_0 K = 2816 (1 行 1,408 バイト、もともと 2 のべきでない) で +3〜6%。64 バイトでは行の始まりが 128 バイトの
  境界からずれる。128 バイトにしても Gemma の K = 2816 は +6% (1,536 バイトは 512 の倍数になる)。それで 512 バイトの倍数の行に
  限った。
- 詰め物の量 (条件つき、GEMV 1 行 / GEMM 512 行、base との差、1〜2 回): 128 バイトで Q8_0 8192x2048 +2.3% / -24%、2048x4096
  +1.9% / -22%、4096x2048 +1.8% / -21%、Q4_0 2816x4096 -18% / -15%、IQ4_XS 24576x4096 -1.6% / -17%、4096x12288 -4.1% / -21%、
  Q4_0 4096x2816 (詰めない) は ±1%。256 バイト、512 バイトも試したが、Q8_0 の 1 行の差は揺れ (±2%) の中で、GEMM は 128 バイトが
  同じか良い。128 バイトにした。

**結果** (`qwen_timing --two-stage`、main のバイナリと交互に 2 回ずつ、tok/s、デコードは文脈 512 または 4,096 の後の ms/token):

| | プリフィル 512 | プリフィル 4,096 | デコード (512 の後) |
|---|---|---|---|
| 9B IQ4_XS | 325 → 404 | 321 → 397 | 61.4 → 58.5 |
| 9B Q4_K_S (Q8_0 は小さい行列だけ) | 382 → 382 | 376 → 376 | 61.6 → 61.7 |
| Gemma 4 26B-A4B (Q4_0) | 589 → 600 | 646 → 656 | 36.0 → 35.3 |
| 35B-A3B Q4_K_M (射影が Q8_0) | 510 → 559 | 600 → 654 | 37.2 → 37.5 |

- 9B の IQ4_XS のプリフィルは Q4_K_S より速くなった (8.27 の llama.cpp の pp512 は 386、測り直していない)。
- 35B-A3B のデコードは 0.8% 遅い (4,096 の後は 38.25 → 38.5 ms)。Q8_0 の射影の GEMV の +2% 前後の分。プリフィルの 9% と引き換え。
- perplexity (8.20 のコーパス、`qwen_ppl`): 9B IQ4_XS 6.8913、Gemma 4 927.7031、35B-A3B 4.9516 で、どれも main と同じ値。
- テスト: GPU のテスト (`ggml_matmul_kernels_match_host` は K = 1536 / 4096 / 8192 / 16384 で Q8 の行を詰め、1120 などで詰めない)、
  `qwen_vs_cpu`、clippy、wasm32 の check が通る。Metal (MSL の Q8) は生成したソースを目で確かめただけで、Mac では動かしていない。
- 残り: MTP つきのチャット (検証は複数行の GEMV) での IQ4_XS と Q4_K_S の比較 (8.27 では IQ4_XS が遅かった)。Mac での確認。

### 8.91 worker の `prompt` への返答を削らない (2026-12-02)

rpeft-torobi を rpeft の Python バックエンドと比べたところ、`prompt` で続きを書かせたときの返答の先頭の空白が落ちていた。
Transformers は ` To find the minimum value...` を返し、opokay は `To find the minimum value...` を返す。worker は返答を
`Format::split_reasoning` に通しており、これがチャットの返答のために前後を `trim` し、`</think>` で thinking を切り分ける。
`messages` の返答ならそれでよいが、`prompt` の続きは、プロンプトにつなげて読む文字列なので、先頭の空白も末尾の改行も本文の一部である。
ストリームの `delta` は削っていないので、つなげたものが `done` の `text` と食い違ってもいた。

**直したこと**: `prompt` で頼まれた返答は、生成したトークンを decode したものをそのまま返す (`worker.rs` の `reply_text`)。
`messages` の返答はこれまでどおり。Ruby の `Worker#submit` の説明にも書いた。

**確かめたこと**: Qwen2.5-0.5B に `User: How do I find the minimum value in an array?\nAssistant:` の続きを greedy で 40 トークン
書かせると、` To find` から始まり、`delta` をつなげたものと `text` が一致する。チャットの返答は前後が削られたまま。
`reply_text` の単体テスト (Qwen2 の空白、Qwen3.5 の `</think>`) を足した。


### 8.92 Apple の GPU でプリフィルの attention を simdgroup 行列で (2026-12-04)

ユーザーの希望: Mac で、wgpu を通す今の作りと MLX (mlx-c) のどちらがよいかを見るため、mlx-lm と比べる。比べた結果、差は長い
プリフィルの attention に集まっていたので、そこを詰めた。機械は M2 (8.77 と同じ)。

**mlx-lm との比較** (Qwen3.5-0.8B、HF の safetensors から。opokay は既定の経路で bf16 を Q8_0 に、mlx-lm 0.32.2 / MLX 0.32.5 は
`mlx_lm convert -q` で 8 ビット (グループ 64) と 4 ビット。どちらも約 8.5 ビット / 重み。`qwen_timing` と `mlx_lm benchmark -g 64`
を交互に 3 回、表は 1〜2 回目。3 回目は両方そろって 1〜3 割遅かった):

| tok/s | opokay (Q8_0) | MLX 8 ビット | MLX 4 ビット | MLX bf16 |
|---|---|---|---|---|
| プリフィル 512 | 1,585 | 1,471〜1,496 | 1,510〜1,522 | 1,580〜1,672 |
| プリフィル 4,096 | 1,208〜1,226 | 1,501〜1,508 | 1,496〜1,502 | 1,729〜1,745 |
| プリフィル 16,384 | 559〜570 | 1,248〜1,271 | 1,244〜1,263 | 1,181〜1,446 |
| デコード (512 の後) | 72〜82 | 82 | 143 | 50〜52 |

短いプリフィルとデコードは Q8 同士で互角、16,384 で MLX が 2.2 倍。16,384 のプリフィルの内訳 (`OPOKAY_PROFILE=2 --sync-chunks`) は
行ごとの attention (`qw_attention_g4_d256_r4_sg_kvh`) が 65% (29 秒のうち 18.9 秒) で、8.77 の残り (長いプリフィルの attention)
がそのまま差だった。MLX の 4 ビットのデコードが速いのは重みが半分だから (opokay の 4 ビットは GGUF で読むが、この Mac に
Qwen3.5 の GGUF が無く比べていない)。

**MSL の attention** (`msl::attn`、`QwAttnMsl`、`AppleTuning::attn_msl`): `qw_attn_coop` と同じ入出力 (32 行のタイル, q ヘッド)
を Metal の 8x8 の simdgroup 行列で。配置は mlx の `steel_attention` (MIT) にならった。

- 128 スレッド (4 simdgroup)。タイルの Q を half でスレッドグループのメモリに、16 キーのブロックの K、続いて V を同じ場所に
  (Q 16.5 KiB + KV 8.25 KiB、行は 8 要素ずつずらしてバンク衝突を避ける)。simdgroup が 8 行ずつ `S = Q Kᵀ` (8x8 を 2 つ、f32) と
  `O += P V` (8 行 x 256 次元を 32 個の f32 行列でレジスタに)。
- 8x8 の行列でレーンが持つ要素の位置 (行 `fm`、列 `fn` と `fn + 1`、MLX の `MMAFrag::get_coord`) を使い、行の最大値と和は
  `simd_shuffle_xor` (1 と 8)、O と和の掛け直しはレーンの上で毎ブロック行う。`qw_attn_coop` の「最大値が e^8 を超えて伸びたら
  ワークグループのメモリを通して掛け直す」は要らない。`thread_elements()` の型は `vec<T, 64>` なので `vec<T, 2>&` に読み替える
  (そのままでは代入できず、MLX も読み替えている)。
- 数えないキー (`first` や窓より前、行の位置や最後の行より後) は確率を選択で 0 にする。系列の終わりより後の V は `qw_v_tail`
  で 0 にしてから読む (0 と NaN の積を避ける)。
- `OPOKAY_ATTN_COOP=0` で切れる (`qw_attn_coop` と同じスイッチ)。Gemma 4 と Qwen2 (ゲートなし、256 以外の次元) には使わない。

**確認**: `coop_attention_matches_the_other_kernels` (1,500 行のパス、行ごとのカーネルと各層の入力を比べる) で、最初の attention
の層までは同じ、その後の中央の行の相対誤差 4e-5〜1.2e-4 (基準 5e-2)。`OPOKAY_GPU_TUNED=1` の `qwen_vs_cpu` は wgpu の Metal と
`OPOKAY_DEVICE=metal` の両方で 12 本が通り、`two_stage_head_keeps_the_top` だけ落ちる (3.3e-3。MSL 版を切っても同じ値で、8.77 に
書いた前からの失敗)。`cargo test --workspace`、clippy、wasm32 の check が通る。

**速さ** (`qwen_timing`、0.8B、`OPOKAY_ATTN_COOP=0` と交互に 3 回):

| プリフィル tok/s | 行ごと | MSL | 比 |
|---|---|---|---|
| 512 | 1,529〜1,679 | 1,712〜1,731 | 約 1.04 |
| 4,096 | 1,193〜1,227 | 1,565〜1,588 | 1.31 |
| 16,384 | 577〜586 | 1,149〜1,165 | 2.0 |

512 と 4,096 は MLX の 8 ビットより速く、16,384 は MLX の約 92%。16,384 の attention は 18.9 秒から 5.1 秒 (全体の 34%) になった。
計算量 (因果の半分、8 ヘッド x 6 層、QKᵀ と PV) から約 1.3 TFLOPS で、M2 の上限 (約 3.6 TFLOPS、見積もり) の 4 割弱。

**残り**: KV ヘッドを共有する 4 つの q ヘッドで K と V のブロックを分け合う (いまは q ヘッドごとに読む)。Gemma 4 (窓つきの 256、
全文の 512)。9B での確認と計測 (この Mac に 9B が無い)。残りの 42% は f32 の GEMM (`gemmf2_q8`)。

### 8.93 Apple の attention: 次元を 2 つの simdgroup に分ける (2026-12-04)

8.92 の続き。ユーザーの希望でさらに詰めた。参考にとユーザーが挙げた trymirai/uzu (MIT)、lithos-ai/lithos-metal (Apache-2.0)、
nektarlabs/inferno (MIT) と、MLX の現行の `steel_attention` を読んだ (調べたのはサブエージェント)。M2 で使える行列の attention は
uzu と MLX にあり、どちらも 256 次元を 2 つの simdgroup に分ける (MLX は `wn = 2`、uzu は `SLICES`)。lithos は M3 以降の Metal 4 の
`tensor_ops` だけ、inferno の prefill はスカラー。

**目標**: MLX の attention だけ (`mx.fast.scaled_dot_product_attention`、0.8B の形、f16、因果、512 行ずつ 16,384 まで) は 6 層で
2.9 秒 (2,048 行ずつで 3.2 秒)。8.92 の版は 4.8〜5.2 秒 (`OPOKAY_PROFILE=2 --sync-chunks`、以下同じ)。

**試したこと** (16,384 トークンの attention の時間。この Mac は長く測り続けると 2〜3 割遅くなるので、比べるものは交互に測った):

- 抜いてみる (結果は正しくない): QKᵀ の積を抜くと 4.78 → 1.67 秒、PV の積を抜くと 2.79 秒、両方抜くと 0.24 秒 (デバイスから
  スレッドグループのメモリへの読み込みは残っている)。時間はスレッドグループのメモリからの `simdgroup_load` と積にある。
- KV ヘッドの 4 つの q ヘッドを 1 つのスレッドグループに (K と V の読み込みを分け合う)、Q をレジスタに: 8 行で 4.81 秒 (7%)。
  16 行は 6.2 秒、32 行 (512 スレッド) は結果が壊れた (スレッドグループの大きさが許される数を超えたと思われる。確かめていない)。
- exp を `fast::exp2` に: 変わらない (4.82〜4.87 秒)。
- K を転置してスレッドグループのメモリに置く (MLX の置き方): 7.6 秒。ばらばらの書き込みが重い。
- simdgroup が 16 行 x 128 次元 (読んだ行列 1 つを積 2 回に使う): 6.9〜7.0 秒。読み出しの回数を減らしても速くならない。
- **simdgroup が 8 行 x 128 次元 (MLX、uzu の形)**: 3.70〜3.83 秒。O の累積が 32 行列から 16 行列になり、同時に載る simdgroup が
  増えるためと見ている (推測)。スレッドグループのヘッドと行は 1 x 16 / 2 x 16 / 4 x 8 / 1 x 32 でほぼ同じ (3.70〜3.81)、
  1 x 16 (128 スレッド) にした。
- その上で、uzu の「最大値が e^8 を超えて伸びたときだけ O を掛け直す」: 変わらない。Q をスレッドグループのメモリに (M2 の MLX の形):
  6.0 秒 (対照 4.5 秒)。どちらも入れない。

**結果** (`msl::Attn`): 1 組の simdgroup が q ヘッド 1 つの 8 行を、それぞれ 128 次元ずつ持つ。S の半分ずつはスレッドグループの
メモリで交換して両方が同じ順で足す。attention の時間は 8.92 の版と交互に 5.20 → 3.70 秒 (1.4 倍)。ただしプリフィル全体
(`qwen_timing`、交互に 3 回) では 16,384 トークンで 1,116〜1,151 → 1,185〜1,200 tok/s (4〜7%)、512 と 4,096 は揺れの中で同じ。
プロファイルの短縮 (1.5 秒) ほどには縮まない (プロファイルはパスを細かく同期させる。理由は確かめていない)。16,384 で mlx-lm の
8 ビット (8.92 で 1,248〜1,271) の約 94%。

**確認**: `coop_attention_matches_the_other_kernels` は 8.92 と同じ誤差 (4e-5〜1.2e-4)。`qwen_vs_cpu`、clippy、wasm32 の check。

**残り**: MLX の attention との差 (3.7 秒対 2.9 秒) はまだある。uzu の BK = 32 (K と V で 1 つの置き場所を使い、V の最初の行列を
QKᵀ の間にレジスタへ読む)。

### 8.94 Gemma 4 E4B を読む: 密な FFN、層ごとの入力、KV の共有 (2026-12-04)

ユーザーの希望: この Mac (M2、16 GB) で現実的な Gemma として E4B を動かす。それまで Gemma 4 は 26B-A4B (MoE) だけで、
エキスパートのないもの (12B、31B) と、層ごとの入力と KV の共有を持つもの (E2B、E4B) は読み込みで断っていた。

**E4B の構成** (google/gemma-4-E4B-it-qat-q4_0-gguf、5.15 GB。GGUF の先頭 25 MB だけを先に取って読んだ): 42 層、hidden 2560、
FFN 10240 (密、GELU)、q 8 ヘッド、KV 2 ヘッド、窓 512 の局所の層 (ヘッド 256) 5 つごとに全文の層 (512、V は K と別)。行列は Q4_0。
- KV の共有 (`attention.shared_kv_layers` = 18): 層 24〜41 に `attn_k` と `attn_v` が無く、局所の層は層 22 の、全文の層は層 23 の
  K と V を読む (llama.cpp の `kv_source_impl`)。
- 層ごとの入力 (`embedding_length_per_layer_input` = 256): `per_layer_token_embd` (語彙 x 10,752 = 42 層 x 256、Q6_K、2.3 GB) の
  トークンの行に `sqrt(256 / 2)` を掛け、埋め込み (`sqrt(hidden)` 倍済み) を `per_layer_model_proj` (F16) で 10,752 に写して 256
  ごとに RMSNorm (eps は `eps * hidden`、重みは `per_layer_proj_norm / sqrt(2)`) したものを足す。層 l は MLP の残差の後で
  `x += rmsnorm(proj · (gelu(inp_gate · x) * 入力[l]), post_norm)`、その後に層の出力のスカラー。
- 出力行列は埋め込み (Q6_K) と共有。ファイルのうち 2.9 GB は引くだけの表で、1 トークンが読む行列は約 2.3 GB。
  手順は llama.cpp の `src/models/gemma4.cpp` (GitHub の master) で確かめた。

**実装**:
- `Config`: `Gemma4::kv_layers` と `kv_source`、`per_layer_dim`、`Config::kv_arenas` (KV の領域は自分の K と V を持つ 24 層分だけ)。
  `head_count_kv` が 1 つの数のときは全層に配る。エキスパートが無ければ `moe` は None (12B と 31B も読み込みは通るはずだが、
  ファイルを持っておらず確かめていない)。
- `QwenOps`: `attention_shared` (K と V を書かずに別の層の領域を読む)、`load_lookup` / `lookup` (ファイルに置いたままの表の行)、
  `reshape`、`gelu_mul_cols`。`Model`: `Ffn::GemmaDense`、`PerLayer`、`PerLayerInputs`、`Mixer::Attn` の `kv` (自分の K の射影と
  norm、または読む層)。
- GPU: 層ごとの表は GPU に載せない (埋め込みと同じ bf16 にすると 5.6 GB)。パスのトークンの行をホストで展開して送る
  (`Weight::Lookup`、512 行で 22 MB)。共有の層は `gm_prep` を q ヘッドのワークグループだけで動かす。`gelu_mul_cols` のカーネル。

**Metal の fast math で GELU が NaN**: GPU で最初は出力がすべて `<pad>` だった。層ごとの値を CPU と比べると、層 1 の MLP の出力で
40 行中 13 行が NaN (その手前までは 4 桁一致)。`gelu_glu` の `tanh` の引数が大きいと、wgpu の Metal (fast math) で NaN になる
(inf / inf と見ている。確かめたのは NaN になることだけ)。`gelu_glu` と `gelu_mul_cols` で引数を ±10 に収めた (f32 では
`tanh(10)` は 1 なので値は変わらない)。Gemma を Mac で動かしたのはこれが初めてで (26B-A4B は載らない)、それまで出なかった。
整数のカーネルの GELU (`gemm_int`、`gemv_int`) は Vulkan で動くもので、触っていない。

**確認** (M2):
- CPU の参照 (`examples/chat`、greedy): 「日本の首都はどこですか。一文で答えてください。」に、思考で `The capital of Japan is Tokyo.`
  (0.2 tok/s)。
- `qwen_vs_cpu` の `gpu_matches_cpu` (`OPOKAY_QWEN35` に E4B): 40 行のパスで各層の入力の相対誤差 1.6e-2 以下、logits 4.3e-3、
  argmax 40/40。3 つに分けたパスも基準の中。デコードの 2 行目が 5.55e-2 で基準 (5e-2) を超えて落ちる (乱数のトークン列。
  Gemma は丸めを層ごとに増幅する、8.40)。このテストは NaN の層を表示していなかったので表示するようにした。
- `opokay chat` (GPU、greedy): 上の質問に `日本の首都は東京です。`、Rust の関数の質問に正しいコードと説明。
- Qwen3.5-0.8B の `qwen_vs_cpu` 13 本、`cargo test --workspace`、clippy、wasm32 の check が通る。
- **llama.cpp との照合はまだ** (この Mac に llama.cpp が無い)。

**速さ** (`qwen_timing --two-stage`、wgpu の Metal、1 回): プリフィル 512 / 4,096 トークンで 198 / 174 tok/s、デコード 20.1 tok/s
(文脈 512 の後。4,096 の後は 14.1)。2,048 トークンの内訳は MLP の行列積 (`gemmcoop_q4`、WGSL の 8x8) が 59%、attention
(行ごとのカーネル) が 15%。行列積は 512 行で約 1.9 TFLOPS。

**残り**: llama.cpp との照合 (greedy と perplexity)。プリフィルで共有の層 (24〜41) を出力の行だけ計算する (llama.cpp の
`prune_shared`。KV を書かない層なので、計算が約 4 割減る見積もり)。Gemma のプリフィルの attention の MSL 版 (8.92 は Qwen だけ)。
長い文脈のデコード。小さな演算の融合 (層あたり 9 回)。E4B の GGUF のチャットテンプレート (2026-07-09 版) は、思考なしのとき
空の思考チャンネルを付けない (`render_gemma4` は 26B-A4B のテンプレートのとおり付ける)。E2B、12B、31B。

### 8.95 E4B: llama.cpp との照合、共有の層の行の省略、テンプレートの空の思考チャンネル (2026-12-04)

8.94 の続き。ユーザーが Mac に llama.cpp を入れた (Homebrew、build 12774、Metal)。26B-A4B は Mac では動かさないが、動くままにする。

**llama.cpp との照合** (同じ GGUF、温度 0。`llama-server` の `/completion` に生のプロンプト、opokay は worker の `prompt`。BOS は
llama.cpp がトークン化で足すので opokay 側の文字列にだけ `<bos>` を付ける):
- 短いプロンプト 4 つ (日本語の質問、Rust の関数、英語の説明、翻訳。各 96 トークン): 4 つとも一字一句同じ。
- 長いプロンプト 2 つ (README の先頭 6,000 字の要約 1,636 トークン、3,500 字 1,157 トークン。opokay では複数のパスに分かれる):
  2 つとも同じ。下の行の省略を入れた後に確かめた。

**共有の層の行の省略** (`Model::pass`): 層 24〜41 は KV を書かないので、後のパスが読むものを何も残さない。logits の要る行
(`out`) だけを層 24 以降に通し (`select_rows` と、選んだ行の `PassMeta` で `begin_pass` をやり直す)、`out` が空のパス
(プリフィルの途中) では層 24 以降を飛ばす。llama.cpp の `prune_shared` と同じ。`trace` と `keep_h` のパス、全行の logits の
パスは全行で計算する。`gemma_layers` は層の範囲を受け取る。

| `qwen_timing --two-stage` (M2、1 回) | 前 (8.94) | 後 | llama-bench (2 回) |
|---|---|---|---|
| プリフィル 512 | 198 tok/s | 327 | 532.3 ± 0.9 |
| プリフィル 4,096 | 174 | 305 | 469.5 ± 1.3 |
| デコード | 20.1 | 21.4 | 27.3 ± 0.2 |

opokay はプリフィルが llama.cpp の 61〜65%、デコードが 78%。8.94 の内訳では MLP の行列積が WGSL の 8x8 のカーネル
(`gemmcoop_q4`) で、Q4_0 を読む MSL の GEMM が無い。attention も行ごとのカーネル。

**チャットテンプレート**: Hugging Face の 26B-A4B と E4B の GGUF のテンプレートはどちらも 2026-07-09 版で、違いは 1 か所。26B-A4B は
思考なしのとき生成の頭に `<|channel>thought\n<channel|>` を付け、E4B は付けない (GGUF の先頭だけを取って diff で見た)。
`Gemma4::empty_thought` を GGUF のテンプレートにその記述があるかで決め (`chat::gemma4_empty_thought`、テンプレートが無ければ
付ける)、`Format::Gemma4 { empty_thought }` にした。26B-A4B はこれまでどおり。E4B で `render` と llama-server の
`/apply-template` を 5 通り (思考の有無、system の有無、複数ターン) 比べ、先頭の `<bos>` (llama.cpp はトークン化で足す) 以外は同じ。

**確認**: `cargo test --workspace`、clippy、wasm32 の check、Qwen3.5-0.8B の `qwen_vs_cpu` 13 本、`ruby/test/test_bin.rb`。
26B-A4B はこの Mac に載らないので動かしていない (変えたのは、テンプレートの判定、`Mixer::Attn` と `gemma_layers` の形、GELU の
`tanh` の引数の上限で、26B-A4B の経路では値が変わらないはず。780M での確認が要る)。

**残り**: llama.cpp との速さの差 (Q4_0 の MSL の GEMM、Gemma のプリフィルの attention、デコード)。perplexity の照合。
780M での 26B-A4B と E4B の確認。

### 8.96 E4B の速さ: Q4_0 を MSL の GEMM で、デコードの attention の分割を細かく (2026-12-04)

8.95 の続き。llama.cpp との差 (プリフィル 61〜65%、デコード 78%) を詰めた。

**Q4_0 の MSL** (`msl::access`): Q4_0 (行ごとに 32 個に 1 つの f16 のスケール、u32 に 8 個のニブル、WGSL の `W_Q4_16` と同じ並び) の
`load8` / `load32` を足した。プリフィルの行列積が WGSL の 8x8 (`gemmcoop_q4`) から `msl::gemm` (`gemmf1_q4`) になる。
`gemv2` (16 行までのパス) には使わない: 1 行のパスは `gemv_f32` のほうが速かった (20480x2560 で 371〜394 µs 対 430 µs、
プロファイルの 1 回あたり)。16 行のパスは `gemv2` が速い (3.2 ms 対 5.4 ms) が、行の値がパスの大きさによらないよう 16 行までは
1 つのカーネルにしている。

**デコードが遅いという指摘 (ユーザー) を調べた**:
- 比べ方が揃っていなかった。opokay のデコードは 512 トークンの後の値、llama-bench の `tg64` は文脈が 64 トークンまでの値。
  文脈 64 では opokay も 39〜47 ms (21〜26 tok/s) だった。
- 文脈が長いと遅くなるのは本物で、512 トークンで約 9 ms 増えていた。デコードの attention (`gm_attention`) は、行のキーを
  「KV ヘッド x 最低 256 キーの区間」ごとのワークグループに分ける (780M で決めた値)。文脈 512 では層あたり 4 ワークグループで、
  M2 の 10 コアが空いていた。区間の最低幅ごとの attention のカーネルの合計 (文脈 512、プリフィル 1 パスとデコード 18 トークン):
  256 / 128 / 64 / 32 で 252 / 201 / 167 / 157 ms。`Tuning::attn_min_span` にして Apple では 64 (1 トークン約 4.7 ms 減)、780M は 256 の
  まま。qwen35 のデコードの attention (`row_span`) も同じ値を使う (`shaders::with_min_span`)。0.8B の 16,384 トークンの後の
  デコードは変わらなかった (15.4〜16.0 ms)。
- wgpu を通さない Metal (`OPOKAY_DEVICE=metal`) でもデコードは同じ (19〜20 tok/s 対 20 tok/s)。1 トークンのカーネルの合計は
  約 41.5 ms (うち MLP の 2 つの行列が 25 ms、約 65 GB/s)、ディスパッチは 636 回。

**結果** (E4B、M2、`qwen_timing --two-stage`、1 回。この日は長く測り続けて揺れが大きい: 同じ条件で 42〜60 ms のこともあった):

| | 8.95 | 後 | llama.cpp |
|---|---|---|---|
| プリフィル 512 | 327 tok/s | 388〜404 | 532 (llama-bench) |
| プリフィル 4,096 | 305 | 328〜370 | 470 (llama-bench) |
| デコード (文脈 64) | | 26.2 | 27.3 (llama-bench `tg64`) |
| デコード (文脈 512) | 21.4 | 24.7 | |
| デコード (文脈 4,096) | 21.6 | 22.0 | 24.7〜25.4 (llama-server、文脈 1,157〜1,636) |

greedy の出力は 6 つのプロンプトで llama.cpp と一字一句同じまま。`qwen_vs_cpu` (0.8B) は f32 の経路 13 本、既定の経路 12 本
(`two_stage_head_keeps_the_top` は前から)。

**残り**: プリフィルは llama.cpp の 73〜79%。`gemv2` の 1 行のパスを速くできれば 16 行までのパスも速い方に揃う。Gemma の
プリフィルの attention の MSL 版。小さな演算の融合 (層あたり 9 回、1 トークン 636 ディスパッチ)。揺れの小さい状態での測り直し。

### 8.97 E4B の速さ (2): f16 のタイル、Gemma のプリフィルの attention を MSL で、Q4_0 の 16 行までのカーネル (2026-12-04)

8.96 の続き (ユーザー: 「でもまだちょっと遅いでしょうか」)。始めに llama.cpp と交互に測り直すと、プリフィル 512 は 417 対 537 tok/s (78%)、
デコード (文脈 64、`--two-stage` なし) は 22.9〜23.8 対 24.7〜25.8 tok/s だった。

**どこに時間があるか** (`qwen_timing` に `--steps N` を足し、`--steps 0` でプリフィルだけのプロファイルを取った): 512 トークンのプリフィル
1.28 秒のうち、Q4_0 の GEMM のカーネルの合計が約 0.95 秒で、これだけで llama.cpp の全体 (0.95 秒) と同じ。attention (行ごとの
`gm_attention`) が約 110 ms、小さな演算が約 57 ms。

**llama.cpp の今の Metal の裏側を読んだ** (build 12774 相当の master): `kernel_mul_mm` は `msl::gemm` が写したのと同じ形 (64 x 32 のタイル、
K を 32 ずつ)。Metal 4 の tensor API の版 (`mul_mm_tensor.metal`) もあるが、起動時のログに `tensor API disabled for pre-M5 and pre-A19
devices` と出て、M2 では使われない。違いは A と B のタイルが half なこと。演算の融合 (`ggml-metal-fusion.cpp`: norm + mul、add の連鎖、
少ない行の MUL_MAT + ADD など) と attention の調整表 (`ggml-metal-tuning.cpp`) が足されている。

**GEMM の切り分け** (`tests/kernels.rs` に `gemm_coop_timing` を足した。Q4_0 20480x2560、512 行、M2):

| | ms |
|---|---|
| f32 のタイル (既定だった) | 21.9 (1.23 T MAC/s) |
| f16 のタイル (`--gemm coopf16`) | 19.5 (1.37 T MAC/s) |
| f32、重みを展開しない (定数) | 20.7 |
| f32、行列の積をしない | 5.3 |
| f32、積の回数は同じで書き先を 4 分の 1 に | 21.8 |
| f16、K の 32 ごとに half で累積してから f32 に足す | 20.3〜20.5 (同じ回の f16 は 19.9〜20.6) |
| f32、活性をデバイスのメモリから直接行列に読む | 24.9〜25.2 (同じ回の f32 は 22.3〜22.5) |

時間は 8x8 の行列の積そのもので、重みの展開や読み込みではない。積の入力を half にすると 11% 速い。Apple の既定を `GemmKind::CoopF16`
にした (llama.cpp と同じ丸め。`--gemm coop` で f32 のタイル)。

**f16 のタイルとパスの行**: `two_sequences_in_one_pass_match_alone` (既定の経路) が落ちた。77 行のパスでは 64 行のタイルの残り 13 行が
`gemv2` (half に丸めない) に行き、単独の 37 行と 40 行のパスではタイルに行くので、同じ行が 1e-5 を超えて違った。f16 のタイルのときは
残りの行もタイルに通す (`MatmulPlan::GemmMsl` の `gemv2` を立てない)。直した後は 0 (ビット単位で同じ)。
E4B の `chunked_prefill_matches_one_pass` は、KV が f32 のとき (テストの既定) 4.1e-4 で 1e-4 を超える: 行ごとの attention はキーの
区間の分け方がパスの行数で変わり、その最後のビットの違いが half への丸めをまたぐ (f32 のタイルでは 7.7e-6)。既定の f16 の KV では
プリフィルの attention が MSL のカーネルで区間に分けないので 0。テストの許容を、既定の (丸めのある) カーネルのときだけ 1e-3 にした。

**Gemma のプリフィルの attention を MSL で** (`msl::attn`): 8.92 のカーネルは窓、スケール、ゲートなしをもともと持っていたので、
`QwenGpu::attend` に枝を足した。全文の層のヘッド 512 のために、次元を 128 ずつ `HD / 128` 個 (2 か 4) の simdgroup に分ける形に
一般化した (S の部分和は同じ順で足す)。ヘッド 512 はキーを 8 個ずつ読む: 16 個では K と V のスレッドグループのメモリが 37,376 バイトで、
上限の 32,768 を超える (コンパイルで弾かれた。wgpu 経由ではエラーの中身が出ないので `OPOKAY_DEVICE=metal` で見た)。
512 トークンのプリフィルで、窓つきの 20 層が約 88 ms から 16.6 ms。`coop_attention_matches_the_other_kernels` を E4B で
(1,500 行、窓 512 の外まで、全文の層を通る): 行ごとのカーネルとの差は行の中央値で最初の 8 層 1.0e-4〜3.3e-4、最後 3.8e-3
(wgpu の Metal と直接の Metal の両方)。

**層ごとの入力の表の先読み**: 表 (2.3 GB) の行はファイルから読む。llama-bench の直後など、ページがメモリに無いと最初の 512 行に
63〜93 ms かかっていた (あれば 3〜7 ms)。`madvise(WILLNEED)` だけでは入らないことがあったので、読み込み時に別のスレッドで表の
ページを読んでおく (`TensorRef::prefetch`)。

**Q4_0 の 16 行までのカーネル** (`msl::gemv2`): 1 行の行列ごとの読み出し (`gemv_single_timing` を足した) は Q6_K 89.5 GB/s、
Q8_0 90.7 GB/s に対し Q4_0 が 75 GB/s。Q4_0 は 1 バイトあたりの重みが多く、展開の計算が律速だった。llama.cpp の
`kernel_mul_mv_q4_0_f32` の考え方 (ニブルを引かずに掛け、ブロックごとに `-8 * (値の和)` を足す) で書いた:

- 16 個の値のブロックごとに `s * (Σ q x - 8 Σ x)`。重み 1 つがシフト、マスク、変換、`fma` で済み、`Σ x` は 4 つの重みの行で共有する。
- 行の値がパスの行数によらない約束 (`f32_rows_do_not_depend_on_the_pass`) があるので、1 行だけ別の計算にはできない。スカラー版を
  そのまま多くの行に使うと累積がレジスタに収まらず遅い (20480x2560、µs、重みの行 4 / 2 / 1 個ずつ: 4 行 1264 / 1002 / 1970、8 行
  4489 / 2466 / 3649、16 行 29109 / 13483 / 7531。`gemv_f32` は 817 / 1144 / 1933)。
- そこで足す順を決めて (ブロック `b` はスライス `b % 32`、ブロックの中は 16 個の `fma` の連鎖、スライスは 2 つずつ足してから木)、
  同じ順を 8x8 の行列でも作った: A にニブルをそのまま、もう 1 つの A に 1 を入れて `Σ x` を同じ連鎖で求め、レーンの上で
  `fma(s, fma(-8, u, c), sum)`。3 行までスカラー、4 行から行列。

| 20480x2560、µs | 1 行 | 2 | 3 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| `gemv_f32` (前) | 423 | 479 | 719 | 817 | 1144 | 1933 |
| `gemv2` (Q4_0) | 375 | 345 | 524 | 819 | 860 | 1660 |

カーネルテスト (`ggml_matmul_kernels_match_host`、`matmul_kernels_match_host`、`f32_rows_do_not_depend_on_the_pass`) は wgpu の Metal と
直接の Metal で通る。E4B のデコードのプロファイルでは、MLP の 2 つの行列が 1 回 401 → 377 µs と 210 → 188 µs、attention の
q と o が 52〜55 → 47〜51 µs (1 トークンで約 2.5 ms)。マスクと、ニブルの位にあわせて先にスケールした値を使う形 (シフトなし) は
1 行で 342〜384 µs と変わらず、3 行で 681 µs と遅かったので採らなかった。

**結果** (E4B、M2、llama.cpp と交互に測った。長く測り続けた日で、機械が熱いと両方とも 2〜3 割落ちる回があった):

| | 始め | 後 | llama.cpp (同じ回) |
|---|---|---|---|
| プリフィル 512 | 417 tok/s | 484〜521 | 499〜540 |
| プリフィル 4,096 | 328〜370 (8.96) | 484〜510 | 459〜475 |
| デコード (文脈 64 から 96 トークン、5 回の中央値。「始め」は 1 行のカーネルだけ前のもの) | 44.6 ms | 42.1 ms | 37.3 ms |

- プリフィルは 512 で llama.cpp とほぼ並び (同じ回の比で 94〜102%)、4,096 では 5〜11% 速い。
- デコードは llama.cpp の 89% (1 行のカーネルが前のものだと 84%)。同じバイナリで新旧の 1 行のカーネルを切り替えて交互に 5 回:
  新 41.2〜43.1 ms、旧 43.2〜46.5 ms、llama.cpp 37.1〜38.1 ms。1 行の Q4_0 は Q8_0 や Q6_K と同じ 85〜90 GB/s になり、残りは小さな演算 (1 トークン 636 ディスパッチ、
  カーネルの合計で約 4.3 ms)、attention (約 2.3 ms)、小さな行列。
- Qwen3.5-0.8B (Q8) のプリフィルも f16 のタイルで速い: 512 で 1,696〜1,725 → 1,782〜1,860 tok/s、4,096 で 1,596〜1,603 → 1,716〜1,728
  (交互に 3 回。mlx-lm の 8 ビットは 8.92 の計測で、512 と 4,096 とも 1,471〜1,508)。
- greedy の出力は 6 つのプロンプトで llama.cpp と一字一句同じまま。

**確認**: `qwen_vs_cpu` は 0.8B で f32 の経路 13 本、既定の経路 12 本 (`two_stage_head_keeps_the_top` は前から)。E4B の既定の経路で
`coop_attention_matches_the_other_kernels`、`rows_of_a_pass_match_one_at_a_time`、`two_sequences_in_one_pass_match_alone`、
`chunked_prefill_matches_one_pass` (KV が f32 で 4.1e-4、f16 で 0)。`cargo test --workspace`、clippy、wasm32 の check。
780M では動かしていない: 変えたのは Apple の `Tuning`、MSL のカーネル、`QwenGpu::attend` の Apple の枝、表の先読み、テストの許容で、
780M の経路の値は変わらないはず。

**残り**: デコードの小さな演算の融合 (llama.cpp は norm + mul、add の連鎖、少ない行の積 + add を 1 つにしている)。GELU を
gate / up の積に入れること、q / k / v を 1 つの行列にすること。perplexity の照合 (f16 のタイルでの値)。780M での 26B-A4B と E4B の確認。

### 8.98 llama.cpp を超えるための計測 (E4B、M2) (2026-12-04)

8.97 の後、E4B (Q4_0) のデコードは llama.cpp の 89%。どこに差があるかを、実装の前に測った (設計の分かれ目を測りで決めるため)。
この日は機械が温まっていて、同じ設定のデコードが 39〜48 ms と揺れた。以下は交互に測った値で、比べるときは最小値か中央値で読む。

**1. llama.cpp 自身のスイッチ** (`llama-bench -p 512 -n 64 -r 2`、3 回交互、tok/s):

| | pp512 | tg64 |
|---|---|---|
| そのまま | 520.8 / 537.4 / 532.3 | 26.16 / 25.97 / 25.84 |
| `GGML_METAL_CONCURRENCY_DISABLE=1` | 491.4 / 524.9 / 532.3 | 24.41 / 25.28 / 26.00 |
| `GGML_METAL_FUSION_DISABLE=1` | 500.0 / 510.5 / 510.8 | 26.13 / 25.58 / 26.29 |
| `GGML_METAL_GRAPH_OPTIMIZE_DISABLE=1` | 531.2 / 529.1 / 531.4 | 25.10 / 25.89 / 26.18 |
| `GGML_METAL_NO_RESIDENCY=1` | 524.8 / 519.0 / 533.4 | 25.88 / 25.30 / 26.53 |

デコードはどれを切っても揺れの範囲。並行ディスパッチ (計画の D6) と residency set はデコードの差の出どころではない。融合を切ると
プリフィルが 2〜5% 落ちる。

**2. opokay のディスパッチを飛ばす** (`OPOKAY_ABLATE`、計測用に足した: ラベル (カーネル名、行列の積は `NxK` も) が接頭辞に
合うディスパッチを記録しない。`only:` を付けるとそれだけを残す。値は壊れる)。`qwen_timing` の文脈 64 のデコード、ms/トークン:

| 残したもの | wgpu の Metal (3 回) | 直接の Metal (5 回) |
|---|---|---|
| 全部 | 45.7 / 39.8 / 39.2 | 39.8 / 46.4 / 44.3 / 48.4 / 44.6 |
| 行列の積だけ (`only:gemv2`) | 37.8 / 37.2 / 37.8 | 35.7 / 40.1 / 35.4 / 40.0 / 36.1 |
| MLP の 2 つの行列だけ | 25.0 / 23.2 / 22.4 | 26.6 / 26.0 / 24.3 / 29.8 / 25.7 |
| Q4_0 の行列だけ | | 29.1 / 31.1 / 32.7 / 33.2 / 36.1 |
| 出力行列 (Q6_K) だけ | 7.4 / 7.6 / 8.1 | 9.7 / 10.3 / 10.1 / 12.0 / 8.4 |
| 何も記録しない | 1.3 / 1.3 / 1.2 | 1.1 / 1.1 / 1.3 / 1.1 / 1.1 |

attention を飛ばすと 36.4〜37.9、小さな演算 (rmsnorm、add、scale、GELU、embed) を飛ばすと 37.1〜42.7 (wgpu、3 回)。
- 1 トークンの行列は MLP 1,858 MB (Q4_0 の gate / up / down を 42 層)、q / o 289 MB、k / v 41 MB、層ごとの入力の 2 つ 31 MB、
  出力行列 550 MB (Q6_K)。`only:nothing` を引いて最小値で読むと、MLP は約 80 GB/s、出力行列は約 75 GB/s、行列全体で約 82 GB/s。
- 行列以外 (attention、小さな演算、GELU) は合わせて 2〜4 ms。行列の積だけで 35〜38 ms かかり、llama.cpp の全体 (37.3〜38.5 ms)
  とほぼ同じ。**差は行列の読み出しの速さにある。**

**3. カーネル単体** (Swift で Metal を直接呼ぶ小さなハーネス、GPU の時間。llama.cpp の `kernel_mul_mv_q4_0_f32` は
`libggml-metal.so` に埋め込まれたソースから写した。opokay の 1 行の Q4_0 は `gemv2_q4` と同じ形):

| µs (GB/s) | llama.cpp | opokay | 読むだけ |
|---|---|---|---|
| 20480x2560 | 327〜349 (84.5〜90.1) | 334〜337 (87.6〜88.3) | 317〜318 (93) |
| 2560x10240 | 163〜185 (79.9〜90.6) | 167〜173 (85.4〜88.2) | 158〜178 |

同じ行列を順に回すとカーネルの速さは並ぶ。`gemv_single_timing` (opokay のテスト、壁時計) では同じカーネルが 374 µs / 185 µs。
- 42 層ぶんの違う行列 (1.86 GB) を 1 トークンとして順に読むと、4 層ぶん (177 MB) のときより遅い: 42 層で 67〜79 GB/s、4 層で
  84〜86 GB/s (GPU の時間、1 回の測り)。読む範囲の広さで落ちる。
- 42 層ぶんで、llama.cpp の形 (係数と値が交互の 18 バイトのブロック、1 行 1 本の流れ) と opokay の形 (値と係数が別のバッファ、
  1 行 2 本の流れ) を 5 回交互に: GPU の時間の中央値で llama.cpp の形 21.2〜23.8 ms、opokay の形 21.5〜24.4 ms (平均で約 4% の差、
  揺れと同じ大きさ)。

**4. パスの行数ごとの時間** (`qwen_timing --rows`、文脈 64、3 回、ms と 1 行に対する比):

| 行 | 1 | 2 | 3 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| ms | 42.2〜46.9 | 43.3〜53.8 | 59.0〜72.3 | 90.1〜96.4 | 99.8〜107.3 | 189.6〜198.2 |
| 比 | 1.00 | 0.95〜1.15 | 1.29〜1.58 | 1.97〜2.22 | 2.13〜2.47 | 4.23〜4.62 |

4 行で跳ねるのは、Q4_0 が 4 行から行列のカーネルになるため (8.97 の表で 3 行 524 µs、4 行 819 µs)。

**5. 2 段の出力のホスト側**: 上位 512 の選択 0.19 ms、候補 512 個の正確な logits (Q6_K の行を CPU で) 1.19 ms (1 トークン、
20 トークンの平均)。デコードの全体では、2 段と正確な出力の差は揺れに埋もれた (`--two-stage` 47.9 / 42.3 / 52.0 ms、正確な出力
45.7 / 41.0 / 46.9 ms)。

**6. 文脈からの下書き** (`ctx_drafts_sim`、E4B の greedy の返答。下書き 1 つの費用を 1 ステップの 0.1 / 0.3 とした速さの倍率。
4 の表で 2 行は 0.95〜1.15、3 行は 1.29〜1.58):

| | 返答 | 下書き 1 個まで | 2 個まで | 7 個まで |
|---|---|---|---|---|
| 会話 (雨の日の過ごし方、607 トークン) | 下書きで 4.8〜7.6% | 1.040 / 1.020 | 1.045 / 1.010 | 1.031 / 0.941 |
| コードの書き直し (関数 2 つの名前の変更、622 トークン) | 41.6〜77.0% | 1.568 / 1.346 | 1.921 / 1.483 | 2.848 / 1.694 |
| 要約 (DESIGN の 2,536 トークンを 300 字に、244 トークン) | 6.6〜11.5% | 1.057 / 1.032 | 1.083 / 1.045 | 1.074 / 0.978 |

**分かったこと**:
- 並行ディスパッチ (D6) は採らない。llama.cpp でもデコードに効いていない。
- デコードの差 (約 2〜5 ms) は、行列以外 (opokay 2〜4 ms) と、モデルの中での行列の読み出し (約 80 GB/s、単体では 88〜90) に
  分かれる。小さな演算の融合 (D3、D1) と attention (D4) は前者を、重みの形は後者を削る。後者の llama.cpp の値は測れていない
  (llama.cpp は演算ごとに飛ばせない)。
- 2 段の出力の候補を GPU で計算する案 (D5b) は、ホストの 1.2 ms が条件 (0.7 ms 以上) を満たす。
- 文脈からの下書きは、コードの書き直しで 1.35〜1.9 倍、会話と要約では数 % (llama-bench の比較には入らない)。

### 8.99 E4B のプリフィルが llama.cpp を超える: 層 23 の省略と GLU の融合 (2026-12-04)

8.98 の計測の後、計画の段階 1 のうち確実な 2 つ。

**P1 KV を持つ最後の層は、logits の要らない行では K と V だけ**。E4B の層 24〜41 は層 22 と 23 の KV を読むだけなので、層 23 の
出力 (attention と MLP) が要るのは logits の要る行だけ。`QwenOps::store_kv` を足し (CPU は `attend` の K / V の書き込みを
`write_kv` に分けたもの、GPU は `GmPrep` を `nh = 0`、グリッド `(nkv, t)` で)、`Model::pass` の省く枝で、全行に in_norm、k、v の積と
`store_kv`、続けて選んだ行だけで層 23 から (層 23 は自分の KV を `attention_shared` で読む、`gemma_layers` の `stored`)。
`trace`、`keep_h`、全行の logits、共有の層の無いモデル (26B-A4B) は前のまま。
- テスト `pruned_pass_matches_all_rows` (40 トークンを最後の行だけと全行で、続けて 2 トークン): CPU はビット単位で同じ、GPU は
  最初の logits が f32 の経路 8.0e-5、既定の経路 3.4e-4 (1 行の積とパスの積の丸めの差)、続く 2 トークンは 0 (K と V が同じビット)。
- 交互に 4 回 (直接の Metal、tok/s): 4,096 は前 494.9〜504.7、後 528.4〜530.5 (+5〜7%)。512 は前 482.0〜521.2、後 505.3〜543.7。

**P2 GLU を `msl::gemm` の書き出しに**。gate / up を積み重ねた行列で、タイルの 64 の重みの行を simdgroup の列ごとに「gate の 16 行、
その up の 16 行」に並べ、ブロック 0、1 が gate、2、3 が up になるようにした。`thread_elements()` の同じ位置が同じ (行, 列) なので、
レーンの上で `act(g) * u` を作って書く (バリアは増えない)。gate と up の和は普通の積と同じ順。SiLU (Qwen) と GELU (Gemma、
`tanh` の引数は ±10 に) の両方 (`msl::GluAct`、`GluPlan::GemmMsl`、`AppleTuning::gemm_glu`)。GELU は融合したカーネルのときだけ
`steps::glu` が受け持ち、ほかは積と `gelu_glu` のまま (780M と 26B-A4B の経路は変わらない)。
- 誤り: 最初は出力の行数を `t` にしていて、タイルが書くパスの先の行 (64 の倍数まで) がプールの次のバッファにはみ出した。0.8B の
  `resumed_from_a_snapshot_matches_fresh` が落ちて気づいた。積と同じ `output_rows(t)` に。
- テスト: `gelu_glu_matches_host` (Q4_0、Q8_0、Q4_K、1〜150 行)、`gemm_glu_rows_do_not_depend_on_the_pass` (300 行のパスの
  行 100〜199 と、その 100 行のパスがビット単位で同じ。普通の積の gate / up からホストで作った値との差は最大値の 1e-6 未満。
  E4B の形 20480x2560 でも同じ)。
- E4B の `chunked_prefill_matches_one_pass` (既定の経路、KV は f32) が 4.3e-4 から 3.4e-3 に。調べると、融合なしでも 64 行ずつに
  区切ると 2.9e-3 (100 行ずつの 4.3e-4 はたまたま小さかった)、融合あり / なしの差そのものが 2.5e-3 (融合は MSL の精確な `tanh`、
  `gelu_glu` は wgpu の fast math)。同じ 1 パスは何度回しても同じビット、150 行ずつと 300 行の 1 パスもビット単位で同じ。
  既定の経路の基準を 5e-3 にした。
- プロファイル (512 トークン): gate / up の積 19.49 ms と `gelu_glu` が、融合で 19.87 ms に。
- 交互に 5 回 (P1 のみ対 P1 + P2、tok/s): 512 は 517.1〜546.5 対 547.4〜553.2、4,096 は 508.6〜534.2 対 512.4〜541.0。
  Qwen3.5-0.8B (SiLU) は 4 回で 512 が 1,836〜1,871 対 1,779〜1,905、4,096 が 1,614〜1,670 対 1,646〜1,714 (揺れの中、損はない)。

**結果** (E4B、M2、直接の Metal、3 回交互、tok/s):

| | 前 (8.98) | 後 | llama.cpp (`llama-bench -r 2`) |
|---|---|---|---|
| プリフィル 512 | 500.2〜523.3 | 541.6〜551.7 | 530.9〜536.6 |
| プリフィル 4,096 | 492.5〜502.2 | 532.1〜538.2 | 447.1〜466.1 (3 回目は 352 ± 118 で除いた) |

- プリフィルは 512 で llama.cpp より 1〜4%、4,096 で 15〜20% 速い。
- greedy の出力は 6 つのプロンプトで llama.cpp と一字一句同じ (wgpu の Metal と直接の Metal)。

**確認**: カーネルテスト 16 本 (wgpu の Metal と直接の Metal)。`qwen_vs_cpu` は 0.8B で f32 の経路 14 本、既定の経路 13 本
(`two_stage_head_keeps_the_top` は前から)。E4B の既定の経路で `coop_attention_matches_the_other_kernels`、
`rows_of_a_pass_match_one_at_a_time`、`two_sequences_in_one_pass_match_alone`、`chunked_prefill_matches_one_pass`、
`pruned_pass_matches_all_rows`、`resumed_from_a_snapshot_matches_fresh`、`rollback_matches_feeding_the_kept_tokens`。
`cargo test --workspace`、clippy、wasm32 の check。780M では動かしていない: P1 は E4B / E2B の値を 780M でも変える
(層 23 の出力の行が 1 行の積に移る) ので、780M での確認をユーザーに頼む。P2 は Apple の `Tuning` と MSL だけ。

### 8.100 2 段の出力の候補を GPU で (2026-12-04)

8.98 の 5 で、2 段の出力のホスト側が 1 トークン約 1.4 ms (上位 512 の選択 0.19 ms、候補の正確な logits 1.19 ms) だった。候補の
logits を GPU で計算するようにした。
- `msl::gemv2` のスカラーのカーネルに、重みの行を `ids[T N + j]` で引く形を足した (`KernelId::Gemv2Gather`、`gemv2g_*`。1 行、
  Q4_0 以外)。計算は普通の 1 行のパスと同じなので、候補の logits は正確な出力行列のものとビット単位で同じ。
- `QwenOps::candidate_logits` (既定は `None`: 今までどおりホストでファイルの行から)、GPU は `Gpu::gathered_logits` (Apple だけ、
  `AppleTuning::gather_head`)。流れは、粗い写しの logits を読み戻し、ホストで上位 512 を選び、id を書いてカーネルを積み、512 個を
  読み戻す (同期が 1 回増える)。
- 前から落ちていた `two_stage_head_keeps_the_top` (0.8B の既定の経路、3.3e-3) が通る: 比べる相手が GPU の出力行列そのものに
  なり、差は 0。E4B でも 0。0.8B の `qwen_vs_cpu` は既定の経路で 14 本すべて通る (wgpu の Metal と直接の Metal)。
- E4B のデコード (文脈 64、`--two-stage`、直接の Metal、5 回交互、ms/トークン。機械が温まっていて揺れが大きい):

| | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| 前 (ホストで計算) | 39.5 | 46.0 | 47.9 | 42.1 | 40.4 |
| 後 (GPU で計算) | 39.0 | 37.8 | 46.1 | 39.5 | 37.9 |
| 正確な出力 (後のバイナリ) | 43.4 | 47.5 | 43.7 | 49.4 | 42.1 |

  5 回とも後のほうが速く、中央値で 42.1 → 39.0 ms。
- `opokay chat` (既定の経路、greedy、256 トークン) と `llama-bench -n 128` を 3 回交互に: 20.8 / 21.8 / 21.7 tok/s 対 22.32 / 21.10 /
  23.04 tok/s (この時間帯は llama.cpp も普段の 26 tok/s から落ちていた)。
- greedy の出力は 6 つのプロンプトで llama.cpp と一字一句同じまま。`cargo test --workspace`、clippy、wasm32 の check
  (wasm32 の `attn_takes` の未使用の警告は 8.97 から)。780M の経路は変わらない (`gather_head` は Apple だけ)。

### 8.101 780M での E4B の確認と、`serve` が E4B の答えを reasoning に入れていた件 (2026-12-04)

PR #19 (gemma-e4b) を 780M (Vulkan) で確かめた。8.95 の「残り」にあった 780M での 26B-A4B と E4B の確認。

**確認** (E4B の QAT Q4_0、`HF_HUB_DISABLE_XET=1` で取得。xet 経由は何度か止まった):
- `cargo test --workspace`、clippy、wasm32 の check、Qwen3.5-0.8B の GPU のテスト (ignored の 17 + 14 本) が通る。26B-A4B の chat も動く (29 tok/s)。
- `qwen_vs_cpu` (`OPOKAY_QWEN35` に E4B): 14 本中 13 本が通る。`gpu_matches_cpu` はデコードの 2 行目が 5.56e-2 で基準 (5e-2) を超える
  (8.94 の M2 の 5.55e-2 と同じ。40 行のパスは各層 1.6e-2 以下、logits 4.33e-3、argmax 40/40)。
- llama.cpp (Vulkan、同じ GGUF) との照合、`/v1/chat/completions` の温度 0 で 5 つのプロンプト: 思考オフは 3 つが一字一句同じ、2 つは
  末尾の空白だけの差 (opokay は `trim_end`)。思考オン (reasoning と content をつなげて) は 4/5 が同じで、1 つが約 280 トークン目で分かれた。
- 速さ (opokay は `qwen_timing --two-stage` の 1 回、llama.cpp は `llama-bench` の 2 回): プリフィル 512 / 4,096 で 1,006 / 1,065 対
  1,120 / 1,096 tok/s、デコード 23.4 / 22.7 対 25.7 tok/s。

**`serve` の不具合**: 思考オン (既定) で E4B が思考チャンネルを開かずに答えると、`Splitter` が出力の先頭から reasoning としていたので、
答え全体が `reasoning_content` に入り `content` が空だった (llama-server は `content`)。E4B のテンプレートはプロンプトに空のチャンネルを
置かず、簡単な質問には思考なしで答える。E4B (`empty_thought: false`) で思考がオンのときは、`<|channel>` が来るまでを答えとし、
来たら reasoning にする (`Splitter::opens`)。開かれていない `<channel|>` は捨てる。

26B-A4B は従来どおり (先頭から reasoning)。最初は Gemma 全部に入れたが、26B-A4B の「17*23は? 考えてから答えて。」(モデルは
`1*23` と読み、思考が `<|channel>` なしで `-thought` から始まる) で思考の本文が content に流れたので、E4B だけにした。

**残り**: 26B-A4B が「17*23」を「1*23」と読む件 (変更前も同じ出力)。

### 8.102 整数 GEMM が K の端数のブロックで NaN を出す件 (26B-A4B の GPU の出力が崩れた原因、2026-12-04)

8.101 で見つけた 26B-A4B の不具合。「17*23は? 考えてから答えて。」(思考あり、greedy) で、CPU と llama.cpp は `<|channel>thought` から
正しく読むが、GPU は `<pad>-thought` で始まり「1*23」と読んだ (main でも同じ。`--kv-f32`、`--exact-head` でも変わらない)。

**切り分け**: `qwen_vs_cpu` に、プロンプトの最後の行の logits と層ごとの誤差 (NaN の数と行) を出す `last_row_of_a_prompt`
(`OPOKAY_PROMPT_IDS`) と、`OPOKAY_GEMM` (プリフィルの GEMM の種類)、`OPOKAY_ALL_LAYERS` を足した。
- f32 のカーネルでは GPU と CPU が合う (logits 相対誤差 2e-4、先頭は 100 = `<|channel>`、2 位と 25 対 10)。実運用の経路 (`tuned`) は
  logits が全部 NaN で、argmax が先頭の ID 0 (`<pad>`) になっていた。
- NaN は層 2 の出力から (29 行中の 3 行)、`OPOKAY_GEMM=int8` のときだけ。`int16`、`coop`、`f32` は出ない。活性化の最大は 100 未満
  (f16 のオーバーフローではない)。
- MoE のカーネルは実機の形 (128 エキスパート、h=2816、29 行) でも NaN を出さない。層 2 の密な MLP の `ffn_down` は K=2112
  (66 ブロック)。
- `ggml_matmul_kernels_match_host` は誤差を `fold(0f32, f32::max)` で取っていて、**NaN を落とす** (`f32::max` は NaN を無視する)。
  有限かの検査を足すと、`Q8_0` K=1120 (35 ブロック) の 40 行と 70 行 (`Int16`、`Int8`) で NaN が出た。

**原因**: 全レーンが重みを運ぶ構成 (`gemm_int::source_moe` の `all`、プリフィルの密な GEMM) は、K が 4 ブロック (`KC`) の
倍数でないとき、K の末尾を超えたブロックを分岐なしで計算する。重みとスケールは 0 だが、`xquant` が書かない活性化の単位と和 (`xs`)
を読み、前のパスが残した値が NaN や inf だと `0 * NaN` で NaN になる。値は何が残っているかで決まるので、データ依存 (層 0、1 では
出ず層 2 で出た) で、1 プレーンの int8 と 2 プレーンの int16 で出方が違った。

**直し**: `xs` の読み出しを、分岐のない構成では `select(vec4(0), xs[..], kb < p.k / 32u)` に (K の末尾を超えたブロックの単位と和が 0)。
分岐のある構成 (MoE など) はそのまま。

**確認**:
- 26B-A4B のトレースに NaN が出ない。先頭は 100 になり、chat が `<|channel>thought\n* Input: "17*23は? ..."` と読む。
- `ggml_matmul_kernels_match_host` (有限の検査つき) が通る。`gemma_moe_matches_host` は 64 エキスパートと 128 エキスパート (h=2816) の
  16〜95 行 (タイル分けの GEMV) を足し、NaN の検査と、外れる行を行数の 1/32 まで許す形にした (上位 8 個目と 9 個目の僅差の反転)。
- 26B-A4B と llama.cpp (Vulkan、同じ GGUF、温度 0、5 つのプロンプト): 思考オフは修正前 0/5 (0〜11 文字目で分かれる) が、3/5 が同じ
  (1 つは末尾の空白だけの差で、残る 2 つは 27、30 文字目)。思考オンは 0/5 のまま (最初の分かれ目が 15→861、95→114 文字目と後ろへ、
  ほかは同じ)。残りは 7 ビットの活性化の丸め (int8) で、NaN とは別。
- 速さ (`qwen_timing`、交互に 3 回): E4B 512 で 1,000 tok/s、26B-A4B 605 tok/s は変わらない。9B Q4_K_S は 381.5 → 379.1 tok/s
  (0.6% 遅い、デコードは同じ)。
- `cargo test --workspace`、clippy、GPU の ignored テスト (カーネル 17、`qwen_vs_cpu` 15、gpu_probe 4)。

**残り**: 26B-A4B の llama.cpp との差 (思考オン 0/5)。int8 を int16 にしたときの一致と速さ。ほかのカーネルのテストにも
`f32::max` で NaN を落とす形が残っていないか。


### 8.103 Apple の GPU で Gemma 4 のデコードの attention を MSL で (2026-12-04)

8.98 の計画の段階 2 の D4。E4B のデコードの attention は、キーを分ける `gm_attention` と、分けた分を合わせる `gm_attn_combine`
の 2 つで、文脈 64 で 1 トークン 3.0〜4.7 ms かかっていた (`OPOKAY_ABLATE` で飛ばした差)。

**カーネル** `msl::AttnDec` (`gm_attn_dec_d{256,512}_h{G}_s{S}[_kvh]`): (q ヘッド, 行) ごとに 1 スレッドグループ。
- キーを 4 つずつのブロックで simdgroup に配る。ブロックの K と V を先に読んでから、キーごとに online softmax を進める。
- simdgroup ごとの結果は、スレッドグループのメモリで決まった順にまとめ、最後の simdgroup が `o` に書く。キーを分けないので
  `gm_attn_combine` は要らない。
- 行ごとに、その行が見るキーの数で選ぶ。`attn_dec_keys` (1,024) を超える行はこのカーネルではすぐ返り、前の分割のカーネルが
  受け持つ (分割のカーネルを先に出す)。パスの `max_pos` では選ばないので、行の値はパスの行数によらない。
- `AppleTuning::attn_dec` で切り替える (Apple の GPU の既定はオン。780M と 26B-A4B の経路は変わらない)。

**決め方** (`OPOKAY_PROFILE=2` の 1 呼び出しの時間):
- ブロックのキーの数 1 / 2 / 4 / 8 で 31.3 / 23.0 / 22.4 / 29.5 µs。4 にした。
- スレッドグループの simdgroup 4 / 8 / 16 で、480 キーの 1 トークン 4.7〜7.8 / 3.6〜5.6 / 4.0〜5.2 ms (分割のカーネル 4.6〜6.2)。
  8 にした。1 スレッドグループに q ヘッドを 2 つ以上まとめると遅かった。

**結果** (M2、E4B、直接の Metal):
- `OPOKAY_ABLATE` で見た attention の重さは、文脈 64 で 1 トークン 3.0〜4.7 ms から約 0.9 ms。
- `qwen_timing` のデコードを前 (8.100) と交互に 10 回: 中央値 43.3 → 37.6 ms、最小 36.5 → 35.3 ms。10 回とも速い。
- greedy の出力は、6 つのプロンプト (短い 4、長い 2) で llama.cpp と一字一句同じ。
- `cargo test --workspace`、clippy、wasm32 の check が通る。

**残り**: E4B の `qwen_vs_cpu` (KV f32 と f16、wgpu の経路) を、最終の形 (simdgroup 8) でまだ流していない。前の形 (simdgroup 4) では
`rows_of_a_pass_match_one_at_a_time` (ビット単位) と `long_context_decode_matches_cpu` が通った。

### 8.104 NaN を落とす比べ方の洗い出しと、端数の K だけの select (2026-12-04)

8.102、8.103 の「残り」。

**`f32::max` で NaN を落とす比べ方**: `fold(0f32, f32::max)` は NaN を無視するので、結果に NaN があっても誤差が小さく出て基準を通る。
カーネルのテスト 7 か所 (`kernels.rs`)、`gpu_probe`、`golden`、example 2 つを `opokay_core::max_abs_diff` (NaN があれば NaN を返す) に替えた。
`m.max(d)` の形のもの (`qwen2.rs`、`qwen_vs_cpu` の top-10 logits、`deltanet_recurrence`) は有限の検査を足した
(`attn_check` は NaN を別に数えていた)。8.102 のあとに全カーネルテストと `qwen_vs_cpu` が通る (NaN の見落としは他に無かった)。

**端数の K だけの select**: 8.102 の `select` は、K が `KC` (4 ブロック) の倍数でも入っていて、9B Q4_K_S のプリフィルを 0.6% 遅くしていた。
`KernelId::GemmInt` に `tail` (K が `KC` ブロックの倍数でない) を持たせ、`select` は `tail` のカーネルだけに入れた (カーネル名は `_tail`)。
プリフィル 512 トークン (tok/s、交互に 4 回): 9B Q4_K_S は修正前 381.2〜382.2、常に select 377.8〜379.4、`tail` のみ 381.5〜382.1 (修正前と同じ)。
26B-A4B は 600.6〜605.5 / 602.2〜603.9 / 605.0〜606.9。26B-A4B のトレースは NaN が出ないまま (`ffn_down` の K=2112 は `tail`)、
`ggml_matmul_kernels_match_host` (K=1120) も通る。

### 8.105 26B-A4B のデコードは帯域の約 85%: 伸ばせる所の見積もり (2026-12-04)

「26B を速くできないか」の調べ。コードは変えていない (780M、`qwen_timing`、文脈 16〜512、2 段の出力なし)。

**デコード 1 トークン**: 38.2 ms (文脈 16)、41.1 ms (文脈 512)。`OPOKAY_ABLATE` で大きな行列積 (`gemvi2_1ix4`、`gemve2_0x4`、
`gemvi2_16x4`) を飛ばすと 5.9 ms が残る (小さなカーネル、ディスパッチの間、CPU)。つまり行列積が約 32 ms。
- 行列積の 1 回あたりは 78〜80 GB/s (エキスパートの gate/up 222 us で 17.8 MB、down 114 us、密な MLP の 4224x2816 が 84 us、
  q/o 82〜85 us)。実測の読み出しの上限は 82〜84 GB/s (8.1)。
- 1 トークンが読む重みは約 2.28 GB (出力行列 Q6_K 0.61、エキスパート 0.80、密な MLP 0.30、attention の射影 0.59 などの見積もり)。
  83 GB/s では 27.5 ms。行列積は上限の約 85%、残りは 5 ms ほど。
- 出力行列 (`gemvi2_1ix4_q6` 262144x2816) は 7.4 ms (17%)。`opokay chat`/`serve` の 2 段の出力 (Q2_K の写し、8.24) では約 0.25 GB で済む。
- 行列積以外の 5.9 ms のうち、カーネルの合計は約 3.3 ms。ディスパッチは 1 トークン 534 回。まとめて減らしても 1% 前後 (見積もり)。

**検証のパス (行数、`qwen_timing --rows`)**: 1 / 2 / 3 / 4 / 6 / 8 行で 40.6 / 54.1 / 70.1 / 85.2 / 117.3 / 153.2 ms (1 行の 0.99 / 1.31
/ 1.70 / 2.07 / 2.84 / 3.71 倍)。MoE は行ごとに別のエキスパートを読むので、1 行増えるごとに約 0.3〜0.4 (密な 9B は 0.045、`ROW_COST`)。

**文脈からの下書き**: エンジンの投機は MTP のヘッドがあるモデルだけ (`spec_on`)。Gemma はヘッドが無いので `--context-drafts` を変えても
速さは同じ (編集の要求で 24.2 対 24.2 tok/s、出力も同じ)。`ctx_drafts_sim` で、Gemma の実際の応答 (温度 0、思考なし) に
行の費用 0.30〜0.37 を当てた見積もり (下書きは見つかった分すべて、k は最大 4):

| 要求 | 下書きで残るトークン | 速さの見積もり |
|---|---|---|
| コードを書き直す (988 → 500 トークン) | 43% | 1.23〜1.30 倍 |
| 文書から引用する (4,168 → 338) | 67% | 1.56〜1.72 倍 |
| 文書の要約 (4,170 → 249) | 2% | 0.95〜0.96 倍 (下書きを出さなければ 1.0) |
| 一般の質問 (39 → 500) | 8% | 0.98〜1.00 倍 |

**Google の Gemma 4 の MTP ドラフタ** (2026-05 公開): 26B-A4B については、検証が別のエキスパートを読むので、並列の弱い機械では
効きにくいと書かれている (Google のドキュメント)。上の行の費用ではこの機械でも同じ事情。

**結論**: デコードの余地は、小さなカーネルの整理の 1〜2% と、コピーの多い要求に限った投機 (1.2〜1.7 倍) だけ。要約、レビュー、
一般のチャットでは、重みの読みが 1 トークンあたりの下限で、ここから先は帯域 (または重みの量) が決める。

**E4B (同じ日、780M、コードは変えていない)**:
- デコード (`qwen_timing`、文脈 512): 2 段の出力で 42.4 ms (23.6 tok/s)、llama.cpp は `-d 512` で 24.24 tok/s (97%)。
  2 段なし・文脈 16 は 44.1 ms。行列積だけ残す (`OPOKAY_ABLATE=only:gemvi2_1ix4`) と 37.9 ms で、約 35 ms が 80 GB/s 前後の読み。
  MLP の 20480x2560 が 361 us (29.5 MB、82 GB/s)、2560x10240 が 186 us (79 GB/s)。デコードは帯域で頭打ち。
- 検証のパス (1 / 2 / 3 / 4 / 8 行): 48.8 / 53.0 / 57.5 / 60.5 / 81.6 ms (1 行の 0.99 / 1.08 / 1.17 / 1.23 / 1.66 倍)。1 行の費用は約 0.08
  (26B-A4B は 0.3〜0.4)。`ctx_drafts_sim` (行の費用 0.08〜0.10、26B の応答 4 種で。E4B 自身の応答ではない) の見積もり:
  引用 2.4〜2.7 倍、コードの書き直し 1.6〜1.65 倍、要約 約 1.0 倍、一般の質問 1.04〜1.06 倍。Gemma にはヘッドが無く投機は動かない (`spec_on`)。
- プリフィル 512: 995〜1,001 tok/s、llama.cpp 1,122 tok/s (89%、26B-A4B の 602 対 472 とは逆)。`--gemm` は int8 1,001 / int16 663 / coop 469。
  行列積だけ残すと 0.43 s (1,188 tok/s 相当)、残りが約 80 ms (16%)。`OPOKAY_ABLATE` で 1 種類ずつ飛ばすと
  gelu_glu 1,028、xquant 1,037、rmsnorm 1,031、add 1,040、attention (`gm_prep`、`gm_att`、`qw_attn`) 1,034 tok/s で、各 3〜4%。
  1 種類をなくしても 1,122 に届かない。llama.cpp との差は行列積 (Q4_0 の整数 GEMM) とこれらの合計で、融合 (rmsnorm と xquant、
  gelu_glu と xquant など) で縮めるなら 30 ms ほど (見積もり、6%)。

**E4B のプリフィルが llama.cpp より遅い理由 (同じ日、`GGML_VK_PERF_LOGGER=1 llama-bench -p 512` との並べ)**:
- llama.cpp は `int dot: 0` (RADV が `integerDotProduct4x8BitPackedSignedAccelerated` を立てない)、`matrix cores: KHR_coopmat` と報告する。
  (この行の最初の版は「Q4_0 の GEMM は f16 の行列コア」と書いたが誤り。下の「行列コアの整数 WMMA」を参照。)
  層 24 以降は 1 行だけ通す (`MUL_MAT_VEC n=1` が 36 回)。opokay と同じ枝刈り。
- 演算ごとの合計 (ms、512 トークン): llama.cpp は全体 454 で、q4_0 の GEMM 360、f16 の層ごとの射影 7.5、GEMV 19.8 (出力行列 7.8 を含む)、
  GLU 19.5、FLASH_ATTN 15.1、RMS_NORM の仲間 約 29。opokay (`OPOKAY_PROFILE=2`、カーネルの時間) は GEMM 約 405、それ以外 約 100、全体 510。
  差 56 ms の内訳は GEMM が約 38、非 GEMM が約 13。
- 大きい GEMM (カーネルの時間): gate/up 相当は opokay の 20480x2560 が 8.85 ms、llama.cpp は 10240x2560 を 2 回で 7.8〜9.0 ms。
  down は 4.34 ms 対 3.9〜4.5 ms。llama.cpp の 1 回目と 2 回目が 10% ほど違う (517 対 454 ms) ので、この差は誤差と同じ大きさ。
  小さい形 (q/o の 2048x2560 など) は同じか opokay が速い。つまり 1 つの形が飛び抜けて遅いのではなく、全体に 1 割ほど。
- GEMM の速さは (2 x 512 x n x k) / 時間 で、opokay の MLP が約 6.1 TFLOPs、llama.cpp が 5.9〜6.9 (9B の Q4_K_S は opokay 約 4.9 だが、
  この形では llama.cpp より速い。理由は未確認)。
- 単体のテスト (`gemm_coop_timing` に Int8 を足して、乱数の重みと入力) は 20480x2560 が 12.9 ms (2.08 T MAC/s) と、実際の
  パスの中 (8.85 ms) より遅く出て、10240x2560 の 2 倍 (8.3 ms) にもならない。値依存の電力で周波数が下がる可能性があり、絶対値は
  実際のパスの中のカーネルの時間で見る。(原因は未確認。)
- `OPOKAY_ABLATE=only:gemmint` の 431 ms は、カーネルの間の隙間と CPU を含むので、llama.cpp の演算の合計とは比べない。

**llama.cpp の行列コアの整数 WMMA (同じ日)**:
- `GGML_VK_PIPELINE_STATS=matmul` で、512 行の Q4_0 に使われるのは `matmul_q4_0_q8_1` (ソースでは `cm1_create_mmq` の `_cm1` 版、RDNA3/4 の
  `use_cm1_int`)。ISA (`RADV_DEBUG=shaders`) に `v_wmma_i32_16x16x16_iu8` が 64 個ある (f16 の `v_wmma_f32_16x16x16_f16` は 96、
  `v_wmma_f16_16x16x16_f16` は 160、ほかのシェーダの分も含む)。つまり llama.cpp は opokay と同じ「活性化を 8 ビットに丸める (q8_1)」方式を、
  ベクトルの dot4 ではなく行列コアの iu8 で動かす。シェーダは VGPR 128、LDS 40,960 B、SIMD あたり 8 wave、命令 1,821 (VALU 726、VOPD 131)。
  タイルは大 128x128、256 スレッド、BK 32 (AMD の large tile、`ggml_vk_amd_large_tile_supported`)。
- opokay からは使えない: naga 30 は協調行列の要素を f16 と f32 に限る (`valid/type.rs`、`MatrixElementNotFloat`)。wgpu の `--gemm coop`
  (f16 の WMMA) は 469 tok/s で、整数 dot4 の 1,000 より遅い。
- 環境変数での切り替え (`llama-bench -p 512`、4 回): 既定 1,122、`GGML_VK_DISABLE_COOPMAT=1` 700、`GGML_VK_DISABLE_FUSION=1` 1,020。
  llama.cpp の融合 (RMS_NORM_MUL_ADD などの 5 種) は 9% (約 45 ms) 効いている。

**E4B のプリフィルの差の内訳 (同じ日、780M、512 トークン)**

調べ方と結果:
1. **同じ形・同じデータの GEMM** (`llama.cpp` の `test-backend-ops perf -o MUL_MAT`、別ディレクトリにビルド、m=4096 n=512 k=14336、
   乱数) とうちの `gemm_coop_timing` (Int8 を足して一時的に測った、3 周目): Q4_0 は llama.cpp 7.01 TFLOPs、opokay 6.46 (9.31 ms、92%)。
   Q8_0 は 4.76 対 5.54、Q4_K は 4.58 対 6.18 で opokay が速い。f16 の重み (行列コア f16) は llama.cpp でも 4.07。
   Q4_0 だけ llama.cpp の整数 WMMA (`v_wmma_i32_16x16x16_iu8`) が優る。
2. **カーネル時間のカテゴリ別の並べ** (opokay は `OPOKAY_PROFILE=2` の合計から、ウォームアップ分 (`gemvi2_1ix4` 80 回のうち 61 回) を引いた。
   両方ともタイムスタンプの合計で、llama.cpp の合計 454 ms は壁時計 456 ms と一致):

   | 分類 | llama.cpp (ms) | opokay (ms) |
   |---|---|---|
   | GEMM (llama.cpp は活性化の量子化を含む) | 367 | 376 + xquant 23 = 399 |
   | GEMV (1 行の層 18 と出力行列 7) | 19.8 | 約 21 |
   | attention とその前処理 (q/k/v の norm、RoPE、KV への書き込み) | 約 22 | 22.8 |
   | norm、足し算、スケール | 約 26 | 32.3 |
   | GLU / gelu | 20.1 | 18.4 |
   | 合計 | 454 | 約 494 |

   差の約 40 ms のうち GEMM と量子化が約 32 ms、norm と足し算が約 6 ms、ほかは同じ。壁時計では 511 対 456 ms で、差 55 ms のうち残りの約 15 ms は
   プロファイルの膨らみ (ディスパッチごとの計時) と層ごとの入力のホスト側 (512 行で 5.9 ms、うち展開 4.2、アップロード 1.6)。
3. **GPU の遊びは無い**: `OPOKAY_PROFILE=2` のカーネル時間の合計 (約 520 ms、ウォームアップ補正前) とパスの壁時計 (0.53 s) がほぼ一致。
4. **提出の間隔** (一時的に `OPOKAY_SUBMIT_FLOPS` で `submit_flops` を上書きして測った、プリフィル 512、tok/s): 既定の 32e9 が 995〜1,000、
   0.25e9 が 1,010、1e9 が 1,007〜1,020、2e9 が 1,014〜1,020、4e9 が 1,015〜1,020、8e9 が 1,007〜1,017、100e9 が 958〜968、1e13 (1 パス 1 回) が 959〜961。
   2e9〜8e9 で +1.8%。小さい間隔ほど GPU が早く動き出す (1 回の提出ではホストの記録 (約 120 ms) が終わるまで GPU が待つ)。ほかのモデルでは未確認。
5. **ISA の比較** (`RADV_DEBUG=shaders`、`tools` は scratchpad の `isa.py`): opokay の Q4_0、`tn` 8、1 plane の `gemm_int` は VGPR 96、LDS 10,240 B、
   SIMD あたり 10 wave、命令 2,538 (VALU 1,864 のうち `v_dot4_i32_iu8` が 1,024 で 55%、`cvt` 128、`fma` 130、`mul` 141、その他 約 440)。
   llama.cpp の `matmul_q4_0_q8_1` は VGPR 128、LDS 40,960 B、SIMD あたり 8 wave、命令 1,821 (VALU 726、VOPD 131)。
   dot4 は 8.61 の通り 2.0〜4.0 サイクル (GEMM のオペランドの並びでは約 2.8、約 11.5 TOPS)。opokay の 6.46 TFLOPs は、ピーク
   15.95 TOPS (2 サイクル) の 40%、約 11.5 TOPS の 56%。dot4 以外の命令を詰めても、dot4 だけで上限が決まる (見積もり)。
6. **llama.cpp の融合**: Vulkan バックエンドの融合は RMS_NORM+MUL、+ADD、+ADD+MUL、+ROPE (+VIEW+SET_ROWS)、UNARY+MUL、ADD の連なり、MUL_MAT+ADD、
   top-k の MoE など。`GGML_VK_DISABLE_FUSION=1` で 1,122 → 1,020 tok/s (9%)。opokay には `add_norm_sg`、`norm2`、`gm_prep`、`gelu_glu` が既にあり、
   llama.cpp にあって opokay に無いのは RMS_NORM+MUL+ADD+MUL (残差の足し算とレイヤーのスカラーを norm に入れる) 程度。
   活性化の量子化を前のカーネルに入れる融合は llama.cpp に無い (MoE の GLU と量子化の融合は opokay に既にある、`glu_epilogue`)。

**結論**: E4B のプリフィルが llama.cpp より約 1 割遅いのは、主に Q4_0 の GEMM (llama.cpp は整数の行列コア iu8、opokay はベクトルの dot4 で、
単体で 8%、パス全体で約 32 ms)。非 GEMM は 6〜8 ms の差。整数の行列コアは naga 30 が受け付けない (f16 と f32 のみ)。

見込める短縮 (見積もり、プリフィル 512、E4B): 提出の間隔 約 18 ms (測定済み)。gelu_glu と量子化の融合 約 12 ms (gate/up の出力 42 MB の読み書きが
消える、`xquant` 23 ms の一部)。rmsnorm と量子化の融合 約 9 ms。残差の足し算とスケールの norm への融合 約 6 ms。dot4 以外の命令を詰める
GEMM 約 10〜20 ms。合わせて 55 ms の差に届く範囲だが、どれも単体では 1〜4%。

### 8.106 提出の間隔と、dense の MLP の gelu_glu と量子化の融合 (2026-12-05)

8.105 の見積もりの上 2 つを実装して測った (780M、プリフィルだけ、`qwen_timing --steps 0`、3 回の tok/s)。

1. **提出の間隔** (`OPOKAY_SUBMIT_FLOPS` で `submit_flops` を上書き)。既定の 32e9 に対し:

   | モデル、トークン | 32e9 | 8e9 | 4e9 | 2e9 |
   |---|---|---|---|---|
   | E4B 512 | 約 999 | 約 1,015 | 約 1,011 | 約 1,019〜1,022 |
   | E4B 4,096 | 約 1,058 | 約 1,060 | 約 1,061 | 約 1,061 |
   | 9B 512 | 約 379 | 約 379 | 約 380 | 約 379 |
   | 9B 4,096 | 約 377 | 約 377 | 約 377 | 約 376.5 |
   | 26B 512 | 約 600 | 約 605 | 約 603 | 約 604.5 |
   | 26B 4,096 | 約 656 | 652 (1 回 580) | 約 654 | 約 653 (2 回) |

   効くのは 512 行の E4B (+1.6〜2%) と 26B (+0.7%)。4,096 行と 9B は変わらない。26B の 4,096 は、測っている途中で `qwen_timing` を作り直したので
   (古いバイナリと新しいバイナリが混ざった可能性がある) 差の有無は言えない。デコード (512 トークンの後の 64 ステップ) は 32e9 と 4e9 で E4B
   48.9 対 48.0 ms、9B 65.8 対 65.1、26B 42.3 対 41.4 (どれも落ちない)。既定を **4e9** にした (AMD のみ。Apple は 32e9 のまま、測っていない)。
   `OPOKAY_SUBMIT_FLOPS` は残した。

2. **gelu_glu と量子化の融合** (`ops::mlp_glu`、`KernelId::GemmGlu`、`gemm_int::source_glu`)。Gemma 4 の dense の MLP (E4B と、26B の共有 MLP) で、
   gate/up の GEMM の終わりに GELU と、down の GEMM が読む int8 の plane への丸めまで行う。MoE の `glu_epilogue` (8.42 の経路) を dense の
   タイル (`source_moe` の `moe` なし) でも使えるようにしただけで、計算は同じ: gate と up を 32 列ずつ、up の値を `ex` 経由で gate の
   レーンへ、GELU、トークンごとの単位と和、plane。`[rows, 2 ff]` の積と `[rows, ff]` の GLU の出力の書き込みと読み込みが消える。
   両方の積が 1 plane の整数 GEMM のときだけ (それ以外は従来の `matmul_glu` と `matmul`)。`OPOKAY_GLU_FUSE=0` で切れる。
   GELU の引数の clamp (±10) は `GELU_GLU` と同じ。

   - **一致**: perplexity は融合の有無で E4B 39.6790 (19,357 トークン)、26B 576.1447 (2,295 予測の短い断片) と全桁が同じ。`qwen_vs_cpu` の
     `gpu_matches_cpu` (E4B) は融合の有無で層ごとの誤差も 4.33e-3 も同じ値 (この設定では融合の有無によらず decode 1 の 5.56e-2 で落ちる。
     融合の前からの失敗で、ここでは調べていない)。ほかの 14 本は通った。
   - **速さ** (512 行、交互に 3 回): E4B 986〜996 → 1,054〜1,061 tok/s (+6.7%)、26B 602〜604 → 607〜610 (+1%)。
     提出の間隔 4e9 と合わせた E4B は 512 で 999 → 1,091〜1,093 (+9.4%)、4,096 で 1,058 → 1,142〜1,145 (+8.1%)。9B (Qwen は
     `matmul_glu` の経路で変わらない) は 512 で 379〜380、4,096 で 377。
     8.105 の見積もり 12 ms に対し、融合だけで 512 行 0.51 → 0.48 s (約 30 ms)。見積もりより効いた理由は調べていない。

残り (8.105 の見積もり): rmsnorm と量子化の融合、残差の足し算とスケールの norm への融合、`gemm_int` の dot4 以外の命令。

融合の後の `OPOKAY_PROFILE=2` (E4B、512 行。2 回の同期の合計なので 1 パスは半分、ディスパッチごとの計時で小さなカーネルは膨らむ): `gemmglu` (gate/up) 207 ms、
down の `gemmint1_8_q4 2560x10240` 104、`xquant1` 14.0 (164 呼び出し)、`rmsnorm` 15.0 (386)、`add` 10.3、`add_norm_sg` 7.4、`scale` 3.6。1 パスでは `xquant`
約 7 ms、`rmsnorm` 約 7.5 ms。rmsnorm と量子化の融合で消えるのはこのうち f32 の行の書き込みと読み込みの分だけなので、8.105 の見積もり 9 ms は
大きすぎで、1 パス 5 ms 前後 (約 1%、見積もり) と見直す。残差の足し算とスケールの norm への融合も同じ規模 (`add` 約 5 ms)。
整数 GEMM (`gemmglu` と `gemmint`) は 397 ms で、ウォームアップのパスの `gemvi` (約 140 ms、表から足した概算) を除いた約 478 ms の約 8 割。次に効くのは `gemm_int` の命令の詰め。

### 8.107 整数 GEMM の dot4 以外の命令を詰める (2026-12-05)

8.105 の ISA 比較 (Q4_0、`tn` 8、1 plane の `gemm_int`、ループ 1 回 = KC 4 ブロック) で dot4 は 1,024 本、dot4 以外の VALU は 840 本
(cvt 128、mul 128、fmac 128 は最小限で、残り 約 450) だった。`gemmint1_8_q4 2560x10240` の時間 (4,528 µs、`OPOKAY_PROFILE=2`) と 24 SIMD、
約 2.7 GHz から 1 ステップ・1 wave あたり約 2,860 サイクルになり、dot4 を 2 サイクル、その他の VALU を 1 サイクルとして数えた 2,048 + 840 = 2,888 と
合う (見積もり、クロックは測っていない)。つまり dot4 以外の命令が時間の約 3 割で、削ると直接効く。

1. **ワークグループ配列の添字の丸め**: naga は動的な添字に `min(idx, len-1)` を入れる。`wl[u * 128 + k * 16 + sn]` は 1 回の読みごとに
   `v_add_nc` + `v_min_u32` + `v_lshl` の 3 命令になっていた (48 読みで約 140 本)。`wl` と `wsl` を 2 次元の配列にして (`wl[u * 8 + k][sn]`、
   `wsl[(…) / 4 + sn][i]`) 丸める添字を `sn` だけにすると、丸めは 1 回で、読みは `ds_load_b128 v, offset:256` のように定数オフセットになった。
   VALU 1,864 → 1,753。
2. **行オフセットのループ外への移動** (Q4_0 と Q8_0): ステージングの `wrow * qstride(p.k / 8u)` と `wr * sstride(p.k / 32u)` (行ごとにステップによらない)
   が毎ステップ `min`、`mul_lo` (4 行と、スケールの行)、`add3` を含めて 約 50 本計算されていた。`IntFmt::rowmul`/`srowmul` の部分を全レーンが
   ステージングするカーネル (`lanes == 256`) でループの前に計算し、`stage_m` と `scale` に渡す。ステージングは約 100 本 → 約 50 本。VGPR は 96 → 128
   (SIMD あたり 10 → 8 wave) になったが、Mesa の見積もり (逆スループット) は 24,680 → 22,216 に下がり、実測も速い。
   - K-quant の行 (`q4k_sm(wr, kb)` など、関数の中で行を掛ける) は文字列の置き換えで持ち上げられない。行の添字だけをループの外に出す版を試すと
     Q4_K 10240x5120 が 9.80 → 10.3 ms、Q6_K 10.74 → 11.5 ms と遅くなったので (レジスタが増える)、戻した。K-quant は 1. だけ。

`gemm_int_timing` (512 行、Q4_0 は E4B の形も足した。3 回の値):

| 行列 | 変更前 | 変更後 |
|---|---|---|
| Q4_0 10240x5120 | 9.3〜9.9 ms | 8.86 ms (6.06 TOPS) |
| Q4_0 20480x2560 (E4B の gate/up) | 10.2 ms | 9.7 ms |
| Q4_0 2560x10240 (E4B の down) | 5.59 ms | 5.34 ms |
| Q8_0 10240x5120 | 9.5〜10.1 ms | 9.08 ms |
| Q4_K 34816x5120 | 30.1 ms | 30.0〜30.3 ms |

モデル全体のプリフィル (tok/s、3 回): E4B 512 行 1,093 → 約 1,147 (+5%)、4,096 行 1,144 → 約 1,199 (+4.8%)。26B-A4B 512 行 約 609 → 約 633 (+4%)、
4,096 行 約 654 → 約 686 (+5%)。9B は 512 行 380 → 381.4、4,096 行 377 → 379 (1. だけ)。perplexity は E4B (39.6790) と 9B (15.2218、300 行の断片)
で変更前と全桁が同じ (演算の順序は変えていない)。

残り: ループの VALU は約 1,570 本で、dot4 1,024、float 384 (cvt、mul、fmac。ブロックと (行、トークン) の組ごとに 3 本で、スケールの積を
先に作る以外に減らす道は見つけていない)、残り 約 165 本 (レジスタの退避に `v_mov` 約 60、ステージング約 50)。dot4 以外を全部なくしても
最大 約 6% (見積もり)。

### 8.108 E4B の `qwen_vs_cpu` の `gpu_matches_cpu` が落ちていた件: GPU は埋め込みを bf16 で持つ (2026-12-05)

E4B (Q4_0 の GGUF) で `gpu_matches_cpu` が main でも落ちていた (decode 1 の logits が 5.56e-2、許容は 5e-2)。8.105 の融合の前後で同じ誤差だったので
(層ごとの値も同じ)、GPU のカーネルの変更ではない。`OPOKAY_ALL_LAYERS=1` で層ごとの誤差を見ると、層 0 (入力の埋め込み) の時点で 1.6e-3 ずれていた。

**原因**: GPU は GGUF の埋め込みテーブルを bf16 に丸めて持つ (Q4_K だけはブロックのまま、`embedding_stays_q4k`)。CPU は
Q6_K のブロックから行を正確に戻す。Gemma 4 は入力の差を層ごとに広げる (8.40 の「最終層で 0.3」) ので、bf16 の丸め (最大 2^-9) が、この比べ方では
許容に近い誤差になる。CPU の `embed` の出力を一時的に bf16 に丸めて測ると、層 0 の誤差は 0.0、最終層の誤差もほぼ半分、decode 1 は
5.56e-2 → 1.63e-2、greedy は 16 トークン一致、テストは通った (残りの 4e-4〜 は f32 のカーネルと CPU の足し算の順の差)。

**直し**: `Cpu::gpu_embedding` (既定 false) を足し、true のとき `load_embedding` で GPU と同じ規則 (Q4_K で行が 256 の倍数でなければ bf16) を判断して
`embed` の行を bf16 に丸める。規則は `TensorRef::embedding_kept_as_q4k` に移して GPU と共有した (単体テストつき)。`qwen_vs_cpu` の `models()` が
`gpu_embedding` を立てる。許容 (lossy の 5e-2) と argmax の一致 (9 割) はそのまま。モデルの出力は変わらない (CPU の既定は丸めない)。

結果 (E4B、`gpu_matches_cpu`): 40 行のパスの logits 4.33e-3 → 2.21e-3 (argmax 40/40 → 39/40)、300 トークンを 3 つに分けた logits 6.5e-4 / 1.7e-3 / 2.9e-3、
decode 2.6e-3 / 1.6e-2 / 1.9e-2 / 1.6e-2。`qwen_vs_cpu` の 15 本すべてが E4B、既定の Qwen3.5-0.8B、9B Q4_K_S (埋め込みが Q4_K なら丸めない側) で通る。

### 8.109 MTP なしの投機: 文脈からの下書きだけで (2026-12-04)

8.98 の計画の段階 3。8.98 の 6 で、E4B の文脈からの下書きは、コードの書き直しで 1.35〜1.9 倍、会話と要約では数 % と見積もった。
これまでの投機は `Engine::spec_on` が MTP の層を要求したので、Gemma 4 と MTP を読まない Qwen3.5 では使われなかった。

**形**:
- `Model::lookup_round`: 最後に選んだトークンと文脈からの下書きを 1 パスで (`ckpt_next` でチェックポイントを取り、`keep_h` なし)、
  サンプラーの `choose` で受理し、`rollback_run` で戻す。MTP の `spec_rounds_with` の検証の部分と同じ。
- エンジンは、MTP の層が無く、生成中の系列が 1 つで、`--drafts` と `--context-drafts` が 0 でないとき、毎ステップ文脈からの下書きを
  探す。下書きが見つかったら、当たる割合 (MTP の投機と同じく、毎ステップ選ばれたトークンと照らして減衰つきで数える) と
  行数ごとのパスの費用から、`(1 + a + … + a^k) / (k + 1 行の費用)` が最大の `k` (0 も含む) を選ぶ。プリフィルの片はこのパスに入れない。
- パスの費用は `engine::PassTimes` が測る: 行数ごとのパスの時間 (モデルの呼び出しの壁時計、ms) を減衰つきで持ち、1 行のパスとの比を
  費用とする。8.98 の 4 の表 (M2 の E4B: 2 行 0.95〜1.15、3 行 1.29〜1.58、4 行 1.97〜2.22) のように形が機種とモデルで違うので、
  決め打ちの表は置かない。各行数の最初の 1 回はシェーダのコンパイルを含みうるので数えない。測っていない行数は、測った中で
  いちばん行の多いものの費用から 1 行ごとに `ROW_COST` を足して見積もり、行の少ないパスより安くはしない。試すのは、試したことのある
  最も長いパスより 1 行長いものまで (下の計測で、測っていない行数を `1 + ROW_COST × 行` と見て 8 行から下へ試していたのを改めた)。

**確認** (CPU、Qwen3.5-0.8B、MTP の層は読まない):
- 繰り返すプロンプト (12 トークンを 6 回) で 40 トークン: 6 ラウンドが下書きを検証し、33 個を受理。出力は普通の greedy と同じ。
  続けて、プロンプトのスナップショットから始める次の問い合わせも、最初から計算したものと同じ (DeltaNet の巻き戻しを含む)。
- 既存の engine のテスト (`side_by_side_matches_alone`、`a_kept_beginning_is_reused`) もこの経路を通って通る。
- `cargo test --workspace`、clippy。

**E4B (M2、直接の Metal、greedy、512 トークンまで)**: llama.cpp との greedy の一致 (6 つのプロンプト) はこの経路でも変わらない
(下書きは 1 系列のときしか入らず、照合の `opokay worker` は 1 系列)。コードの書き直し (665 トークンのプロンプト、関数の引数の名前を
変えて全体を書き直す)、会話 (26 トークン)、要約 (2,544 トークンの文書) の 3 つで、`--context-drafts 0` と既定 (7) を交互に 3 回。
出力は 9 組ともバイト単位で同じ。

- 行数ごとのパスの時間 (要約の 1 回、load が低いとき): 1 行 39.5 ms、2 行 47.8、3 行 66.3、4〜6 行 約 89〜90、7 行 94.7、8 行 98.4。
  2 行は 1 行の 1.2 倍、4 行から 2.2〜2.5 倍で、`ROW_COST` (0.045) の見積もりよりずっと高い。
- 最初の形 (測っていない行数を `1 + ROW_COST × 行` とし、上限を設けない) は、最初に 8 行を選び、各行数を 2 回ずつ測っては 1 つ下へ
  移った。要約は壁時計で 24.7 / 21.3 / 23.9 → 21.0 / 19.0 / 20.1 tok/s (-11〜-16%) と出た。ただしこのときの load average は 5〜22 で、
  下書きなしの同じプロンプトでも 14〜26 tok/s と揺れる。load が低い 1 組では 26.1 対 25.5 (-2%)。
- 揺れに左右されない比べ方として、パスの行数を記録し、上の時間から作った費用 (1 行 1、2 行 1.2、3 行 1.75、4 行以上 2.5) の和で
  トークンを割った (1 トークンあたりの 1 行のパスの数の逆数。下書きなしで 1.0)。2 回ずつ:

  | | 最初の形 | 下から試す形 (いまの形) |
  |---|---|---|
  | コードの書き直し | 1.82 / 1.69 | 1.91 / 1.85 |
  | 会話 | 1.020 / 1.019 | 1.010 / 1.018 |
  | 要約 | 1.020 / 1.020 | 1.010 / 1.010 |

  会話と要約で下書きが当たるのは数 % で (要約の 243 トークンで 1 行のパス 199 回)、得は 1〜2%。3〜8 行を 2 回ずつ試す 12 パス (要約で
  約 1.06 s) は、下から試しても、当たったあとの受理率が高いと上へ登るので残る。1 プロセスで 1 度なので、`serve` と会話の続く `chat`
  では薄まる。
- 壁時計 (下から試す形、交互に 3 回): コードの書き直し 25.2 / 19.5 / 26.3 → 50.8 / 51.1 / 39.4 tok/s (1.5〜2.6 倍)。会話と要約は
  load の揺れ (同じ 1 行のパスが 39.5 ms から 81.8 ms に) より差が小さく、言えない。

**残り**: 会話と要約での壁時計の差 (静かなときに)。780M での確認 (Qwen3.5 で MTP を読まないときもこの経路に入る)。

### 8.110 E4B のデコードの小さな演算の融合と、GELU を gemv2 の書き出しに (2026-12-04)

8.98 の計画の段階 2 の D3 と D1。8.98 の切り分けで、デコードの差のうち行列以外が 2〜4 ms あった。

**D3 小さな演算の融合**: E4B の密な層は、MLP の終わりに `x += rmsnorm(m, post)` (rmsnorm と add の 2 回)、層の終わりに
`x += rmsnorm(e, pl.post)`、`x *= out_scale`、次の層の入力の norm (4 回) と、1 層で 6 回のディスパッチをしていた。
`QwenOps::add_normed_scaled(x, d, wd, scale, next)` (`x = (x + rmsnorm(d, wd)) * scale`、`next` があれば `rmsnorm(x, next)` を返す) に
まとめた。既定の実装は今までの組み合わせのままで (CPU と 780M はこれ)、Apple の GPU (`msl_small`) だけ 1 つの MSL のカーネル
`add_norm_scale_msl` にする。1 層 2 回、42 層で 1 トークン 168 回のディスパッチが減る。
- カーネルは rmsnorm のカーネルと同じ順で足し、`dn` を作ってから `x + dn`、`scale` が 1 でなければ掛ける (`#pragma METAL fp
  contract(off)` で積和の融合を止める)。テスト `add_norm_scale_matches_its_steps` で、1 つずつの rmsnorm、add、scale、rmsnorm と
  ビット単位で同じ (wgpu の Metal と直接の Metal、幅 64 / 2560 / 4352)。なので E4B の logits は D3 では変わらないはず。

**D1 GELU を gemv2 の書き出しに**: 16 行までのパスの GLU は、gemv2 が SiLU だけを書けたので、Gemma 4 では積のあとに
`gelu_glu` を別に出していた。`msl::Gemv2::glu` を `Option<GluAct>` にし、スカラー、Q4_0、行列の 3 つのカーネルで `act(gate) * up`
を書く (式は `msl::gemm` と共通の `GluAct::expr`、tanh の引数は ±10 に収める)。
- テスト `gemv2_gelu_glu_rows_do_not_depend_on_the_pass`: 16 行のパスの行と、1 / 3 / 5 / 8 行のパスの同じ行がビット単位で同じ
  (Q4_0、Q8_0)。積の gate と up からホストで GELU を取った値と、最大値に対して 1e-6 未満。`gelu_glu_matches_host` に 3 行と 16 行を足した。
- 値の変化: 16 行までのパスの GELU が WGSL の `gelu_glu` (wgpu の Metal では fast math の tanh) から MSL の tanh に変わる。プリフィルの
  `msl::gemm` の GLU と同じ式になる。

**残り**: E4B での速さ (デコード、`qwen_timing` を前と交互に) と、`qwen_vs_cpu` と llama.cpp との出力の一致。マシンが空いてから。

### 8.111 Llama ファミリー (PR #32) のレビューで見つけた直しと、確かめたこと (2026-12-05)

PR #32 (Llama 3.x を HF と GGUF から読み、`opokay convert` で書く) を読んで直した点。測ったものと読んだだけのものを分けて残す。

**実物の `tokenizer.json` (unsloth/Llama-3.2-1B-Instruct) で分かったこと**
- `post_processor` は `Sequence` (`ByteLevel` と `TemplateProcessing`) で、`special_tokens[..].id` は文字列 (数値の id は `ids`)。PR の変換は
  これを読めず、本物の Llama 3 を変換できなかった (テストの `tokenizer.json` も同じ誤った形だった)。既知の形だけを読み、他は断るようにした。
- `model.ignore_merges` が true。語彙 128,000 の全トークンにマージだけを当てると、588 個は 1 トークンに戻らない (`lardan`、` jeho` など)。
  それらの語が llama.cpp より細かく切れていたので、`ignore_merges` (GGUF は `llama-bpe`) で語彙にある塊をそのまま 1 トークンにした。
  3 語は実物の語彙の id と一致した。

**そのほか**
- 変換が全テンソルを f32 で先に作っていた (チェックポイントの 2 倍のメモリ)。書き出し時に 1 つずつ作る形に戻した。
- Llama 3.1 以降のチャットテンプレートは、先頭に knowledge と今日の日付の system ターンを出し、各メッセージを trim する。実物の
  Llama-3.2-1B-Instruct のテンプレートで確かめ、`Format::Llama { knowledge }` と `ChatOptions::today` にした (日付は時計の UTC。ローカル時刻ではない)。
- `rms_norm_eps` と `rope_theta` の既定値を HF に合わせた。experts のある Llama の GGUF (Mixtral) は断る。

**確かめたこと**: 極小の Llama (head_dim 64、GQA、2 層、`llama3` scaling、乱数の重み、F32) を `opokay convert` で GGUF にして、`qwen_vs_cpu` の
15 件が GPU と CPU で一致。PR 側は bartowski の Llama-3.2-1B-Instruct Q4_K_M を CPU で読んで greedy の答えを確かめている。
**トークナイザの照合 (2026-12-05)**: llama.cpp の `models/ggml-vocab-llama-bpe.gguf` (語彙だけの GGUF) と、公式の Llama-3.2-1B-Instruct の
`tokenizer.json` で、HF `tokenizers` 0.23.3、llama.cpp (別ディレクトリでビルド、`llama_tokenize` を直接呼ぶ小さなプログラム。BOS なし、特殊トークンの文字列は文字として)、
opokay の `tokenizer.json` 経由と GGUF 経由の 4 つを、同じ 462,939 件で比べた。テキストはこのリポジトリの文書とソース (全体、行、5 行ずつ)、語彙
全トークンの文字列 (そのまま、空白と改行を前に付けた形)、トークン 2〜8 個のランダムな連結 6 万件、境界条件の文字列 (空白の並び、数字、縮約、結合文字、絵文字、
NFD など)。ハーネスは llama.cpp 自身の `.inp` / `.out` の 46 件を 0 件の違いで再現してから使った。
- 直す前: HF と llama.cpp は 462,939 件すべて一致。opokay はどちらの経路も 102 件で食い違い、2 つの経路の間は 0 件。原因は NFC (下)。
- 直した後: 4 つが 462,939 件すべて一致 (違い 0)。
- `ignore_merges` を外すと llama.cpp 自身の 46 件のうち 1 件 (`[34, 91163, 101798]`) が食い違う (この修正の裏づけ)。
- NFC: opokay はバイトレベルの BPE すべてに NFC を掛けていた。Qwen の `tokenizer.json` には NFC の normalizer があるが、Llama 3 のは `null` で、
  llama.cpp の BPE も掛けない。nukta 付きのデーヴァナーガリー文字 (U+095C など) とギリシャ語の tonos 付きの文字がずれた。`normalizer` が NFC のときだけ掛ける
  (GGUF は `tokenizer.ggml.normalizer.nfc`、キーがなければ従来どおり。ただし `llama-bpe` は掛けない)。
- Qwen2.5-0.5B の `tokenizer.json` でも同じ 462,939 件を HF と比べ、違い 0 (直す前後で Qwen の動作は変わらない)。
- 再現: `crates/opokay-model/tests/llama_cpp_vocab.rs` (`matches_llama_cpps_vocab_tests` は llama.cpp の 46 件、`dump_ids_of_a_corpus` は任意のコーパスの id を出す)。
- 範囲外: Gemma 4 の語彙データ (形式が違い、ハーネスが読めない。Gemma の経路は今回触っていない)、`parse_special` ありの特殊トークンの文字列、BOS の付与。

**実モデルの照合 (2026-12-05、unsloth/Llama-3.2-1B-Instruct、bf16 の HF safetensors)**

- **変換**: `opokay convert --outtype f16` (4.6 秒) と llama.cpp の `convert_hf_to_gguf.py --outtype f16` を比べた (gguf-py で)。147 テンソルのうち 146 が
  バイト単位で同じ (q / k の並べ替えを含む)。メタデータは共通のキーがすべて同じで、トークナイザの配列 (語彙、マージ、型) も同じ。違うのは `rope_freqs.weight`
  の 32 要素中 2 つ (3 ulp と 2 ulp、相対 2e-7: llama.cpp は周波数を float32 で、opokay は f64 で計算して丸める) と、llama.cpp だけが書く
  `general.finetune`、`general.sampling.*`、`llama.vocab_size`、`tokenizer.ggml.add_sep_token`。
- **チャットテンプレート**: 実物のテンプレートを HF の `apply_chat_template` (`date_string` を固定) で評価した文字列と、opokay の `render` が 10 会話すべてで一致
  (空の system、前後の空白、複数ターン、日本語、空の user を含む)。サーバに会話を送ったときのプロンプトのトークン数も、HF、opokay、llama.cpp で 14 会話すべて同じ。
- **perplexity** (`qwen_ppl`、llama-perplexity と同じ切り方。BOS を先頭に足してからチャンクに切り、各チャンクの先頭を BOS にする。`qwen_ppl` を Llama に合わせた):

  | | 英語 (llama.cpp の README、1,020 予測) | 日本語 (DESIGN.md、10,200 予測) |
  |---|---|---|
  | HF transformers f32 | 7.9542 | 37.1420 |
  | opokay の f32 経路 (どちらの GGUF でも) | 7.9542 | 37.1420 |
  | opokay の GPU、f32 タイル (`--gemm coop`) | | 37.1536 |
  | opokay の GPU 既定 (プリフィルは int8、opokay 製 / llama.cpp 製の GGUF) | 7.9649 / 7.9706 | 37.1716 / 37.1663 |
  | llama.cpp (Vulkan と CPU が同じ値) | 7.9482 | 37.2069 |

  opokay の f32 経路は HF と 6 桁で一致する。llama.cpp は HF から 0.075% と 0.17% 離れていて、これは llama.cpp の f16 の演算の癖。opokay の GPU 既定は、プリフィルの int8 GEMM で
  日本語が +0.08% (DESIGN §9 の決定の範囲。KV を f32 にしても変わらない)。
- **greedy** (温度 0、14 会話、最大 200 トークン、llama.cpp は Vulkan の `llama-server`、opokay は `opokay serve`): HF f32 と同じ出力だったのは
  opokay の CPU (f32 参照実装) が 14 / 14、llama.cpp が 12 / 14、opokay の GPU 既定が 9 / 14 (応答の前後の空白は除く)。
  分かれた所はどれも上位 2 候補が近い所で、llama.cpp 自身の確率の差が 0.01〜0.08 nats (opokay は 2 位を選ぶ)。会話 12 と 13 は llama.cpp と opokay の GPU が同じ所で HF からずれた
  (12 は 4 文字目、13 は 214 文字目)。opokay の GPU が HF とずれた残り 3 会話 (2、5、11) は、上の int8 のプリフィル GEMM の分。
- 応答の前後の空白は opokay が `trim` する (llama.cpp は先頭の空白を残す)。`completion_tokens` は llama.cpp が終端トークンを数え、opokay は数えない。

**確かめていないこと**: Llama-3.2 以外 (3.1 のテンプレートの knowledge date は 3.2 のテンプレートで見ただけ、8B と 3B)、量子化した Llama (Q4_K_M など。`rope_freqs.weight` と q / k の並べ替えが入った
llama.cpp 製の量子化 GGUF は PR 側が CPU で確かめた)、Mac。

### 8.112 Gemma 4 26B-A4B のプリフィルのプロファイル (780M、2026-12-05)

`summarize` の時間は入力を読むことで決まる (gemma4-26b の 200 文書で、入力 800 万トークンに対して出力 28.3 万トークン)。1 部分 (約 1 万トークン) の
プリフィルを分解した。`qwen_timing MODEL 10000 --sync-chunks --steps 0` (2,048 行のパス 5 つ、KV は f16、既定のカーネル)。

**速さ**: 10,000 トークンで 15.95 秒 (627 tok/s、3 回とも同じ)。文脈の長さで 2,048 トークン 710、6,000 で 668、12,000 で 609 tok/s
(attention の分が文脈とともに増える)。パスの行数は 1,024 で 592、2,048 と 4,096 で 627 (HISTORY 8.41 と同じく 2,048 が下限で足りる)。

**`OPOKAY_PROFILE=2` (GPU の時間、合計 16.06 秒 = 実測と同じで、GPU が詰まっている)**

| 種類 | 時間 | 割合 | カーネル |
|---|---|---|---|
| MoE のエキスパート | 5.12 s | 31.9% | `gemme1_8x16_gelu_q4` 2.10、`gemme1_4x8_gelu_q4` 1.22 (gate / up)、`gemme1_8x16_q4` 1.08、`gemme1_4x8_q4` 0.61 (down) |
| attention | 3.83 s | 23.9% | 全文の層 (ヘッド 512) `qw_attn_coop_d512` 2.43 (5 層、1 回 97 ms)、窓つきの層 `qw_attn_coop` 1.40 (25 層、11.2 ms) |
| 密な行列積 (q/k/v/o、MLP の down) | 3.63 s | 22.6% | `gemmint1_8_q4` |
| 密な MLP の gate + up | 1.05 s | 6.5% | `gemmglu2_8_q4` |
| 他 (norm、RoPE と KV、tail) | 1.09 s | 6.8% | |
| 活性の int8 化 | 0.93 s | 5.8% | `xquante1_32`、`xquant1` |
| MoE の経路と合わせ | 0.42 s | 2.6% | `moe_combine` |

**`OPOKAY_ABLATE` (そのカーネルを飛ばしたときの壁時計。値は壊れる)**: 15.95 s から、attention 12.41 (-3.54 s、22%)、エキスパート 11.24 (-4.71 s、30%)、
密な行列積と gate + up 11.60 (-4.35 s、27%)、小さな演算 (`xquant`、`moe_combine`、`gemma_tail`、`gm_prep`、`add_norm`、`norm2`) 12.88 (-3.07 s、19%)。
4 つの合計は 15.7 s で全体に合う。小さな演算は GPU 時間の合計 (2.18 s) より壁時計で 0.9 s 多く効く (1 パス約 900 のディスパッチの間のつなぎ)。

**理論値との比べ** (見積もり。資料の実測のピーク、int8 の内積 15.1 TOPS、行列コアの int8 13.9 TOPS を約 14 とし、演算数は層の形から数えた。1 トークンの行列積は 3.07 G MAC):
- MoE のエキスパート: 28.6 T 演算を 4.71 s で 6.1 TOPS (ピークの約 43%)。
- 密な行列積と gate + up: 32.9 T 演算を 4.35 s で 7.6 TOPS (約 54%)。
- attention: 約 12.3 T 演算 (窓つき 4.1 + 全文 8.2、1 万トークンの平均のキー数から) を 3.54 s で約 3.5 TFLOPS (約 25%)。全文の層だけで 3.4、窓つきで 2.9 TFLOPS。

**読み**: 一つのカーネルに偏っていない。ピークに近いと言えるカーネルは無く、伸びしろの大きさは attention (約 25%) > エキスパート (約 43%) > 密な行列積 (約 54%)。
小さな演算とつなぎは壁時計で 19% あり、融合 (HISTORY 8.110 と同じ形) の余地がある。パスの行数の変更では得られない。
**未実施**: どれも実装していない。見積もりの得は、attention を 2 倍の効率にできれば約 1.8 s (11%)、小さな演算を半分にして約 1.5 s (10%)、エキスパートを 55% にして約 1.3 s (8%)。


### 8.113 Gemma 4 31B (QAT Q4_0) を 780M で動かす (2026-12-08)

ユーザーの希望で `google/gemma-4-31B-it-qat-q4_0-gguf` の本体 (`gemma-4-31B_q4_0-it.gguf`、17.65 GB、mmproj は取らない) を取って確かめた。
エキスパートなし・KV の共有なしの Gemma 4 の経路 (8.94) で読める見込みだったものを、初めて実物で確かめた記録。

**読み込みで落ちた**: 埋め込み表 (語彙 262,144 x hidden 5,376) の bf16 が 2.8 GB で、wgpu の 1 バッファ上限 2,147,483,647 を超えた
(`Buffer size 2818572288 is greater than the maximum buffer size`)。26B-A4B (hidden 2,816) と E4B (2,560) は収まっていた。
**直し**: bf16 のコピーが `max_binding` を超える表は GPU に載せず、`Weight::EmbeddingHost` (ファイルに置いたまま、パスの行をホストで展開して送る。
E4B の層ごとの入力の `Weight::Lookup` と同じ仕組みで、行を取る `Gpu::host_rows` を共有) にした。行は bf16 に丸める (アップロードした bf16 の表と同じ値で、
CPU の `EmbeddingRows::LikeGpu` とも揃う。表が 1 バッファに載るかどうかでデバイスにより出力が変わらないようにするため)。
最初は `Lookup` に `bf16` のフラグを足したが、置き場所の話と数値の話が混ざるので `EmbeddingHost` に分けた。
丸めなしでも試したが perplexity は llama.cpp からさらに離れた (下。ただしこの測り方は照合に使えない) ので、丸めを残した。丸めそのものが
正しいかは未判定 (llama.cpp は丸めない)。出力側の行列 (`load_output`) は別に Q6_K で載るので変わらない。
テスト: `weights::tests` (載せるかどうかの境界)、`oversized_embedding_rows_match_a_bf16_table` (Q6_K、Q4_0、Q8_0 の表を `EmbeddingHost` で引いた行が、
同じ値を bf16 にして載せた表の行と一致)。

**確認** (780M、`--kv-tokens 4096`):
- `opokay chat`: 「日本の首都は東京です。」。既定の `--kv-tokens 32768` では KV を含めて 47.5 GiB のバッファが要り (警告が出る)、プリフィルが 1 tok/s まで落ちる。
  31B は `--kv-tokens` を小さくして使う (層数 60 で 1 トークンあたりの KV が大きい)。
- 速さ (`qwen_timing`、512 トークン): プリフィル 106 tok/s、デコード 243 ms/token (4.1 tok/s)。llama.cpp (Vulkan、`llama-server`) のデコードは 4.6 tok/s (短い文脈、1 回)。
- greedy (llama.cpp の `/completion`、温度 0、80〜120 トークン、5 つのプロンプト): 3 つは一字一句同じ。2 つは途中で分かれた
  (「簡潔な」対「安全な」、「なあに」対「なに」。候補が近い所に見える。logit の差は見ていない)。26B-A4B は 6 つとも一致していた。
- perplexity (`qwen_ppl` 対 `llama-perplexity`、`HISTORY.md` の 4.8 KB、512 のチャンク 3 つ): 659.8 対 606.1。同じ文で 26B-A4B も 985.0 対 510.4 と大きくずれるので、
  この測り方 (生のテキストへの Gemma) は照合に使えない。31B のずれが特に大きいわけではない、ということだけ言える。

**分かれた 2 例の調べ** (同日): 分かれた所までのトークン列 (テンプレート + 生成済みの部分、`llama-server` の `/tokenize` で作った 39 と 77 トークン) を、
`top_probs` (opokay の GPU、`--f32`、`--cpu`) と llama.cpp (`/completion` の `n_probs`、Vulkan と `-ngl 0` の CPU) に渡して、次のトークンの確率を並べた。

| | 例 1 簡 | 例 1 安全 | 例 2 なに | 例 2 なあ |
|---|---|---|---|---|
| opokay GPU (int8、既定) | 0.4069 | 0.3984 | 0.4696 | 0.4365 |
| opokay GPU `--f32` | 0.4126 | 0.4108 | | |
| opokay CPU | 0.4129 | 0.4104 | 0.4459 | 0.4541 |
| llama.cpp CPU | 0.4082 | 0.4158 | 0.4148 | 0.4905 |
| llama.cpp Vulkan | 0.3840 | 0.4435 | 0.4490 | 0.4492 |

どちらも 1 位と 2 位が 0.02〜0.06 の差の同点に近い所で、opokay は CPU も GPU の f32 も int8 も 0.01〜0.03 の中で一致している。llama.cpp は
自分の CPU と Vulkan の間で、同じ prefill の logit の差が 0.12〜0.17 動く (例 1 は安全が 0.018 から 0.14 リード、例 2 はなあが 0.168 リードから 0.000)。
opokay と llama.cpp の CPU の差 (0.02〜0.15) は、llama.cpp の 2 つのバックエンドの間の差と同じ大きさ。
(例 2 では、llama.cpp の Vulkan が生成中に選んだ「なに」は、同じ列の prefill で見ると同点 (-0.7999 対 -0.8010) で、llama.cpp 自身も決まりきっていない)。
**読み**: 31B の層に opokay だけの値のずれがある兆候は無く、greedy が分かれたのは同点に近い所の丸めの違い。**これは 2 例だけの結果**で、
他の 3 つの一致と合わせても、長い列の一致率や perplexity (8.113 の上で書いたとおり照合に使えない) までは見ていない。

**残り**: `qwen_vs_cpu` (CPU と GPU の 2 つで 35 GB 以上、未実行)。12B、E2B。

### 8.114 `--kv-tokens` の既定を GPU のメモリに収める (2026-12-08)

8.113 の 31B は、既定の `--kv-tokens 32768` では KV が 1 トークン約 0.94 MB (60 層すべてが最も広い層の 4,096 次元 x f16 で、文脈の全長ぶんを確保する。
窓 1024 の層が 50 あっても同じ) で約 30 GiB、重み 17.6 GiB と合わせて 47.5 GiB と、GTT の 32.3 GiB を超え、プリフィルが 1 tok/s まで落ちた。
警告は出るが止まらない。ユーザーの決定で、窓つきの層の KV を絞る設計変更ではなく、既定の大きさを収まる所まで下げる小さな直しにした。

**実装**: `Model::kv_token_bytes` (設定だけから 1 トークンの KV のバイト数、`kv_arenas` x 2 x `kv_dim` x 2 か 4)、`load::fit_kv` (純粋な関数)、
`with_fitted_kv` (`--kv-tokens` が無く、GPU で、GGUF のファイルのとき。重み = ファイルの大きさ + パスの余白 1.5 GiB (`PASS_MARGIN`、初出の記述の 0.75 は誤り) + 他のプロセスが持つ量 + 1 GiB (状態、出力側の写し、
MTP) と、既定の大きさの KV が GPU のメモリを超えるなら、1024 の倍数に切り下げる)。収まるときと、2048 トークンも収まらないときは何もしない (警告が残る)。
worker の `loaded` の `kv_tokens` は、実際に作った大きさ (`engine.model.context()`) を返す。`--kv-tokens` を渡せばそのまま。
テスト: `load::tests` (収まる、31B の形、何も収まらない)。

**確認** (780M): 31B は 14,336 トークンに下がり (表示つき)、警告なしで動く。9B は変化なし。デコードは 4,096 でも 14,336 でも 4.6〜4.7 tok/s (100 トークン、greedy、
2 回ずつ。llama.cpp は 4.6)。最初のパスだけ KV の大きさに比例して遅い (26〜29 トークンで 4,096 は 0.7 秒、10,240 は 0.8、12,288 は 1.0、14,336 は 1.8〜2.0 秒):
確保したバッファへの初回の費用に見える (確かめてはいない)。

**残り**: 窓つきの層の KV を窓の長さに絞る (31B で約 30 GiB が 3.4 GiB の見積もり。KvCache のページ表、prefix の再利用、スナップショット、MTP の巻き戻し、
attention のカーネルに触るので別の設計)。

### 8.115 Gemma 4 31B: GPU 対 CPU と、埋め込みの bf16 丸めの是非 (2026-12-08)

8.113 の残り二つ。どちらも 31B (QAT Q4_0、780M)。

**GPU 対 CPU** (`qwen_vs_cpu` の `gpu_matches_cpu` が見るもの): `qwen_vs_cpu` そのものは動かなかった。`models()` が CPU と GPU のモデルを一緒に持つが、31B の CPU 側は
重みを展開して約 41 GB (anon) 持ち、GPU の 17.6 GB と合わせて 60 GiB を超えて OOM キラーに kill された。そこで同じ比較を 2 段に分けた example
`gpu_vs_cpu_split` を足した (`cpu` が 40 行のパス (各層の入力と logits)、300 トークンの 3 分割、デコード 4 回、greedy 16 トークンをファイルに書き、`gpu` が読んで比べる)。
- f32 の経路 (テストの既定): 隠れ状態の相対誤差は最悪の層 (60) でも 1.0e-5、logits 1.65e-4、argmax 40/40、分割とデコードの logits は 3.6e-6〜9.3e-5、greedy 16/16。基準 (5e-2) を大きく下回る。
  層 0 (埋め込みの行) の誤差は 0 なので、`EmbeddingHost` の行は CPU の `EmbeddingRows::LikeGpu` と同じ値。
- 既定の経路 (`--tuned`、int8 のカーネルと f16 の KV): 隠れ状態は層 4 で 6.2e-3、層 60 で 4.0e-2、logits 5.7e-2 (基準の 5e-2 をわずかに超える。E4B も 5.55e-2 だった、8.94)、
  argmax 38/40、デコードの 3 回目は 1.65e-1、greedy 16/16。活性の int8 化による丸めを Gemma が層ごとに増幅する形で、f32 の経路との差で説明がつく。

**丸めの是非**: 8.113 の greedy が分かれた 2 例とは別に、丸めの有無そのものの影響を測った。llama.cpp (`-ngl 0` の CPU) に 5 つのプロンプトを greedy で 55〜100 トークン生成させ
(`/completion`、`n_probs`)、生成したトークンそれぞれの logprob を基準にした。同じトークン列を opokay に与え (example `score_forced`、教師強制)、各位置の logprob の差 d を
丸めあり・なし (一時的な環境変数で切り替え、コミットしていない) で比べた (419 位置)。

| 経路 | 丸め | mean \|d\| | rms d | max \|d\| |
|---|---|---|---|---|
| f32 | あり | 0.0047 | 0.0161 | 0.206 |
| f32 | なし | 0.0047 | 0.0161 | 0.206 |
| 既定 (int8) | あり | 0.0049 | 0.0147 | 0.141 |
| 既定 (int8) | なし | 0.0055 | 0.0156 | 0.107 |

- f32 では、丸めあり・なしの logprob の差が rms 8e-5 で、llama.cpp との差 (rms 0.016) の 1/200。優劣はつかない (llama.cpp に近いのは 82 位置対 81 位置)。
- 既定の経路では、丸めの有無で logprob が rms 0.020 動く (int8 の境目が変わる)。ただし llama.cpp との距離は mean \|d\| の差が -0.0006 +/- 0.0006 で、優劣は言えない (近いのは 154 位置対 119 位置、
  差のついた 273 位置の 56%)。
- 読み: **丸めは数値の上で測れる差を生まない**。残す理由は数値でなく、(1) 表が 1 バッファに載るかどうかで出力が変わらない (8.113)、(2) CPU の `LikeGpu` と GPU の既存の経路 (26B-A4B、E4B は bf16 の表) と揃う、の 2 つ。
  丸めを外すと (2) が崩れ、小さい表も f32 にする (倍の大きさ) か、経路ごとに値が違うことになる。このまま残す。
- opokay と llama.cpp の CPU の差そのものは小さい: 31B の 419 位置で logprob の差は平均 0.005、rms 0.016、最大 0.21 (f32 経路)。8.113 の greedy が分かれた 2 例はこの範囲の中。

**perplexity を照合に使わない理由の確認**: 生の文章に対する Gemma 4 の perplexity は、HISTORY に既にある llama-perplexity 1574.6 対 qwen_ppl 1803.6 (坊っちゃん、同じ桁) のとおり、llama.cpp との間でも
もともと 1〜2 割から 2 倍ずれる性質だった (8.113 の 26B-A4B の 985 対 510 もこの範囲)。

**examples**: `gpu_vs_cpu_split` (メモリに両方載らないモデルの GPU 対 CPU)、`score_forced` (与えたトークン列の各位置の logprob、他の実装との照合用)。

### 8.116 Gemma 4 31B の summarize (2026-12-08)

ユーザーの用途: 31B でいくつかの書類を `opokay summarize` にかける。`summarize` は `--kv-tokens` を文書から決める (`load_for`) ので、8.114 の自動調整は通らない
(`kv_tokens` が `Some`)。既定の 1 部分 12,000 トークンで、KV は最長の部分と出力から約 15k トークンになる。

**測り方**: リポジトリ内の文章 (HISTORY.md の一部) を、書類の代わりに使った (書類は使っていない)。31B、`--part-tokens` 既定 (12000)、`--parallel` 既定 (1)、greedy ではなく既定の温度。
- 5,955 トークン、1 部分: KV 9,216 トークン。タイトル 36.4 秒、要約 195.5 秒 (1,019 字)。全体 4 分 23 秒 (読み込み 30 秒を含む)。警告なし。
- 11,805 トークン、1 部分: KV 15,360 トークン。タイトル 36.0 秒、要約 264.5 秒 (962 字)。8.114 の警告 (31.5 + 1.5 + 0.1 GiB 対 32.3 GiB) が出たが、遅くはならなかった
  (プリフィル約 100 tok/s、生成約 4.6 tok/s から見た見積もりと合う)。KV は 15,360 のうち約 12.5k しか埋まらないので、これより大きい KV を埋めたときは未確認。

**見積もり** (測っていない): 1 部分 12,000 トークンで約 4.5 分、多い部分の書類は部分の数だけ増え、最後の「全体の要約」の呼び出しが加わる。60k トークンの本なら 5 部分で 25 分前後。
HISTORY 8.55 の 35B-A3B と Gemma 26B-A4B (1 冊 約 2.5 分) の 8〜10 倍。

**注意**: `--parallel 2` や `--part-tokens` を 12,000 より大きくすると KV が 15k を超え、GTT の上限 (32.3 GiB) を超えて遅くなる (8.113: 47.5 GiB で 1 tok/s)。31B の `summarize` は既定のまま、`--parallel 1` で使う。
窓つきの層の KV を絞る設計 (8.114 の残り) が入れば、この制約は緩むが、既定の大きさの `summarize` には要らない。

### 8.117 Llama-3.2-3B-Instruct を確かめる (2026-12-08)

8.111 で未確認だった 3B (hidden 3072、head_dim 128、24 / 8 ヘッド、28 層、`tie_word_embeddings: true`、`llama3` scaling の factor 32)。unsloth/Llama-3.2-3B-Instruct (HF の bf16、6.4 GB)。
コードは変えていない (読めた、動いた)。なお Llama 3.1 は 8B / 70B / 405B、3.2 は 1B / 3B、3.3 は 70B だけで、3.3 の 8B と 3B はない。**8B (3.1) は未**。

- **変換**: `opokay convert --outtype f16` (10.6 秒) と llama.cpp の `convert_hf_to_gguf.py` (gguf-py で比較): 255 テンソルのうち 254 がバイト単位で同じ。違うのは `rope_freqs.weight` の最後の桁 (最大 1.9e-6、
  f32 と f64 の計算の違い、8.111 と同じ)。語彙とマージ、token_type は同じ。llama.cpp だけが書くキーは 8.111 と同じ (`general.finetune`、`general.sampling.*`、`llama.vocab_size`、`tokenizer.ggml.add_sep_token`)。
  (llama.cpp の変換器は、Llama 3 の語彙に入る前に `sentencepiece` を import するので、環境に入れておく必要がある。)
- **チャットテンプレート**: HF の `apply_chat_template` (`date_string` を固定) と opokay の `render` を 6 会話 (system の前後の空白、空の system、空の user、複数ターン、日本語) で比べて 6 つとも一字一句同じ。
  このチェックポイントのテンプレートは Cutting Knowledge Date: December 2023 の 3.1 以降の形。
- **perplexity** (`qwen_ppl`、512 のチャンク、英語は llama.cpp の README の 1,020 予測、日本語は DESIGN.md の 11,220 予測):

  | | 英語 | 日本語 |
  |---|---|---|
  | HF transformers f32 | 6.6289 | 33.0459 |
  | opokay の f32 経路 (HF のディレクトリ) | 6.6291 | 33.0463 |
  | opokay の GPU 既定 (HF のディレクトリ) | 6.6293 | 33.0781 |
  | opokay の GPU 既定 (opokay が変換した f16 の GGUF) | 6.6239 | 33.0848 |
  | llama.cpp (Vulkan、llama.cpp が変換した f16 の GGUF) | 6.6499 | 33.1543 |
  | opokay の GPU 既定 / f32 経路 / llama.cpp (同じ Q8_0 の GGUF、`opokay convert --outtype q8_0`) | 6.6218 / 6.6286 / 6.6202 | 33.0983 / 33.0784 / 33.0832 |

  f32 経路は HF と 4〜5 桁で一致。GPU 既定の日本語は HF から +0.10% (プリフィルの int8 GEMM、8.111 と同じ範囲)。llama.cpp は f16 で HF から +0.32%。
- **greedy** (温度 0、6 プロンプト、100 トークンまで、日本語 3 つ、英語 3 つ、コードを含む): HF f32 と同じ出力だったのは opokay の CPU (f32 参照実装) が 6 / 6、llama.cpp (Vulkan) が 5 / 6、opokay の GPU 既定が 3 / 6。
  分かれたのは日本語 2 つとコード 1 つで、分かれた位置は 3 つとも別 (26、118、122 文字目)。同じプロンプトで llama.cpp が HF と分かれた 1 つは 53 文字目で、opokay の GPU の 26 文字目とは別の所。8.111 の 1B (CPU 14 / 14、llama.cpp 12 / 14、GPU 9 / 14) と同じ傾向で、GPU 既定の差は int8 のプリフィル GEMM の分と読む (確かめていない)。
- **GPU 対 CPU** (`qwen_vs_cpu`、HF のディレクトリ、f32 のカーネル): 15 件のうち 12 件が通る。`gpu_matches_cpu`、`long_context_decode_matches_cpu`、`chunked_prefill`、`two_sequences_in_one_pass`、`rows_of_a_pass`、
  `resumed_from_a_snapshot`、`rollback`、`pruned_pass`、`two_stage_head`、`coop_attention`、`last_row_of_a_prompt`、`qwen2_default_gpu_matches_hf` を含む。
  通らない 3 件 (`mtp_drafts_and_speculation_match`、`mtp_drafts_are_mostly_right`、`speculation_of_many_sequences_matches`) は `mtp.*` テンソルを読むテストで、MTP 層のないチェックポイントでも
  ディレクトリなら読みに行って `tensor mtp.fc.weight missing` で落ちる (Llama 側の不具合ではない。テストは `mtp.*` がなければ skip すべき)。
- **速さ** (1 回ずつ、780M): `opokay chat` で HF のディレクトリ (bf16) は 192 トークンの生成が 21.6 tok/s、Q8_0 の GGUF は 60 トークンで 24.1 tok/s。`qwen_ppl` のプリフィルは 3B の f16 で約 410 tok/s (f32 経路は約 170)。llama.cpp との速さの比較はしていない。

**確かめていないこと**: Llama 3.1 の 8B (テンプレートと長い文脈、rope scaling の factor 8)、K 量子化の Llama (この環境の llama.cpp のビルドに `llama-quantize` がない。bartowski などの 3B の Q4_K_M を
落とせば確かめられる、約 2 GB)、Mac。

### 8.118 Qwen4-35B-A3B の CPU 参照実装 (HF のチェックポイントの形、極小モデルで HF と一致、2026-12-08)

Qwen4-35B-A3B (HF `qwen4_moe`、GGUF `qwen4exp`、2026-12-03 公開) を足す第 1 段階。CPU の参照実装を極小の乱数モデルで HF と照合した。**実物の重みでは動かしていない**
(GGUF は約 35 GB、読み込みと GPU はこの先)。

**構造** (HF の `modeling_qwen4_moe.py` を GitHub の main から取って読んだ。実物の `config.json` と GGUF のメタデータで値を確かめた): 40 層 (DeltaNet 30、attention 10)、hidden 2048、256 エキスパートの MoE (上位 8 個、
共有エキスパートあり、qwen35moe と同じ)。違いは次の 4 つ。
- **Hyper-connections**: 残差が `hc = 4` 本。層ごとに 2 回 (mixer の前と MoE の前)、4 本を grouped RMSNorm (各本 2048 値、重みは `1 + w`) してから、低ランク (256) の積で作るゲートで重みづけて平均した値を
  ブロックの入力にし、ブロックの出力は本ごとの係数 `2 * sigmoid(inject · normed / hc)` で各本に足し戻す。最後は同じ形の混合器 (inject なし) が出力 norm の代わりになる (`output_norm` は無い)。
- **QSA indexer** (attention 層): 4 位置ずつの群 (`ratio`) の生キー (indexer の K、128 次元) の平均を RMS norm し、群の先頭の位置で RoPE したものを群の鍵にする。クエリ (4 ヘッド) は鍵とのスコア
  `Σ_h relu(q_h · k_g) / sqrt(128)` で、手前の完成した群のうち上位 `budget / ratio` (2048 / 4 = 512) 群と、いまの群の途中の位置だけに attend する。**2,048 位置までは全位置を選ぶので、普通の因果 attention と同じ。**
- **PLE** (層 1 だけ): トークンの 3-gram のハッシュ (splitmix64 と素数で決まる掛け率、EOS で文脈が切れる) で 16 ヘッドの表の行を引き、その特徴が 4 本の残差を `sqrt(|g|) * sign(g)` のゲートで調整し、
  dilation 3 の因果 conv (kernel 4、silu) が足される。表は 128 次元 × 1.6 億行 (GGUF では 2 つ目のファイル、11.5 GB の IQ4_NL)。
- DeltaNet の出力 norm のゲートが silu でなく sigmoid、norm の重みはすべて `1 + w`。mrope は、テキストでは 3 つの位置が同じなので通常の RoPE (64 次元、NeoX 型)。

**実装**: `Family::Qwen4(Qwen4)`、`Config::from_hf_qwen4` (`qwen4_moe` と `qwen4_moe_text`、`full_attention` と `indexed_attention` の両方を読む)、`Ple::derive` (HF が設定から導く表の配置とハッシュの定数)。バックエンドは
`Qwen4Ops` (`repeat_cols`、`hc_mix`、`hc_combine`、`ple`、`indexed_attention`。既定は断る、GPU は実装なし)、`Model` は `model/qwen4.rs` の `layers`。CPU の実装は `cpu_qwen4.rs`。
状態は DeltaNet の slot に PLE の conv 9 行と直前 2 トークン、KV の arena の slot ごとに indexer の生キー (`Store::ik`) を持つ (KV のページと一緒にコピーされる)。群の鍵は生キーから毎回作る (参照実装)。
`opokay-core` の `Weights` は I64 のテンソル (HF が重みと一緒に保存するハッシュの定数) を読み飛ばす。

**照合**: `tests/golden/gen_qwen4_tiny.py` が極小モデル (4 層、hidden 64、DeltaNet 3 層と attention 1 層、層 1 に PLE、予算 8 トークン、ratio 4、乱数の重みで norm も乱数) を実物のチェックポイントと
同じ名前と形 (`model.language_model.*`、エキスパートは 3D、表は 1 枚) で書き、HF (transformers 5.28.dev、f32、CPU) の各層の出力 (4 本の残差すべて) と 40 トークンの logits を `golden.json` に出す
(トークン 17 は EOS で、n-gram の文脈が切れる。attention は位置 12 から選ばれた群だけになる)。`crates/opokay-model/tests/qwen4.rs`:
- `matches_hf`: 層ごとの出力の誤差 4.5e-7、4.3e-7、1.0e-6、6.3e-7、logits 9.6e-7 (最大値に対する比)。
- `pieces_match_one_pass`: 一括、13 + 1 + 1 + 5 + 20、1 トークンずつ 40 回、3 + 14 + 2 + 21 のどれでも logits が 9.6e-7 で同じ (DeltaNet と PLE の状態、indexer の鍵が持ち越される)。
- `ple_constants_of_the_real_model`: **実物の規模** (語彙 248,320、基底 1,000 万、seed 1234) で `Ple::derive` が GGUF の `qwen4exp.ple.*` と一致 (掛け率 3 つ、先頭の 4 ヘッドのオフセットと素数、表が 1.6 億行)。
- テストが効いていることの確認 (変えて落ちるか): indexer が全群を選ぶ → 層 3 が 3.7e-1 で落ちる。EOS の文脈切断を外す → 層 1 が 3.0e-1。PLE を飛ばす → 層 1 が 1.1。
- 既存への影響: `cargo test --workspace` と `-p opokay-model -- --ignored` の golden (Qwen3.5-0.8B) が通る。`RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets` も通る。
  (`llama_cpp_vocab` の 3 件は `OPOKAY_LLAMA_CPP_MODELS` が要るので、この変更の前から落ちる。)

**実物の GGUF の形** (unsloth/Qwen4-35B-A3B-GGUF の UD-Q4_K_M の先頭 64 MB を HTTP の Range で取ってヘッダを読んだ。全体は落としていない。次の段階の入力):
- `general.architecture = qwen4exp`、`block_count = 41` (40 + MTP 1)、`rope.dimension_sections = [11, 11, 10, 0]`、`attention.recurrent_layers` (真偽の配列)、`attention.compress_ratios` (attention の層に 4、MTP も 4)、
  `ple.layers = [1]` (0 始まり)、`ple.head_offsets` / `head_vocab_sizes` / `layer_multipliers` はメタデータにある。tokenizer は `gpt2`、pre-tokenizer は `qwen4` (qwen35 とは別)。
- 融合したテンソル: `hc_*_down_inject [8192, 260]` (down 256 行の後に inject 4 行)、`attn_qkv_gate [2048, 12288]` (qkv 8192 行の後に z 4096 行)、`ssm_beta_alpha [2048, 64]` (b の後に a、HF の `ba` と同じ並び)。
  indexer は `indexer.q_proj [2048, 512]` と `k_proj [2048, 128]` に分かれ (HF は 1 つ)、エキスパートは `ffn_gate_exps` / `ffn_up_exps` / `ffn_down_exps` に分かれている。`ffn_gate_inp_shexp` は 1 次元。
- 型: エキスパートの gate / up は IQ4_XS (23)、down は Q5_K (13)、hc・attention・DeltaNet は Q8_0、`ple_key` / `ple_value` / indexer は BF16、`ple_conv1d` は F16。出力は Q8_0、埋め込みは Q5_K。
- 表 `per_layer_token_embd.weight` は 2 つ目のファイルにある (`split.count = 2`)。opokay の `Gguf::open` は分割ファイルをまだ読めない。MTP 層はブロック 40 (`blk.40.nextn.*`)。
- GGUF の norm 重みは `1 + w` を畳み込み済みと llama.cpp が書いている (`s.norm` が 1 を引く) が、indexer と PLE の norm も同じかは実物で確かめる。

**まだないこと**: 実物の GGUF の読み込み (分割ファイル、行の切り出し、`from_gguf`)、tokenizer の pre-tokenizer `qwen4`、チャットテンプレート (`Format::of` は Qwen3.5 のものを仮に使う、HF と未照合)、
GPU (`Qwen4Ops` の既定が断る)、MTP、投機と rollback (PLE の状態と indexer の鍵は `restore_checkpoint` で戻らない)、2,048 位置を超える文脈での実物との照合 (極小モデルの予算 8 でしか選択を確かめていない)、
`indexed_attention` と PLE の速さ (群の鍵を毎回作り直す)。

### 8.119 K-quant の量子化 (Q4_K / Q5_K / Q6_K、混合、imatrix) を `convert` に (2026-12-08)

`llama-quantize` に当たるものが無かった (`quantize.rs` は Q4_K と Q2_K の参照実装だけで、MTP 層と出力行列の読み込み時の写しに使っていた)。`opokay convert` に K-quant を足した。

**量子化器**: `opokay-core/src/quantize.rs` に Q5_K、Q6_K、重要度つき (imatrix) の Q4_K / Q5_K / Q6_K を足した (`quantize_k(型, 値, 1 行の値の数, 重要度)`)。重要度が無ければ llama.cpp の `quantize_row_*_ref`、あれば `quantize_row_*_impl` (`make_qkx3_quants`、`make_qp_quants`、`make_qx_quants`) の写し。
- **llama.cpp のバイトと一致**: `tests/golden/gen_quant.py` が llama.cpp の `libggml-base.so` の `ggml_quantize_chunk` を ctypes で呼び、12 行 × 768 値 (外れ値、全部 0 のブロック、一定のブロックを含む) を Q4_K / Q5_K / Q6_K、重要度なしとありで量子化した結果を `tests/golden/quant/` に置く。`k_quants_are_llama_cpps_bytes` が **6 通りすべて 36 ブロックずつバイト一致** (初回は Q4_K の 2 ブロックが 1 バイトずれた: `f32::max` は 0 と -0 のどちらを返すか決まっておらず、全部 0 のブロックの `dmin` が -0 になっていた。`if v > max` に直して一致)。
- IQ4_NL (型番号 20、32 値 18 バイト、読むだけ) も `ggml.rs` に足した (Qwen4 の n-gram の表の型)。

**型の割り当て** (`--outtype`): `f32`、`f16`、`bf16`、`q8_0`、1 つの型だけ `q4_k` / `q5_k` / `q6_k`、混合 `q4_k_s` / `q4_k_m` / `q5_k_s` / `q5_k_m`。混合は llama.cpp の `llama_tensor_get_type` の、experts の無い密なモデルの分 (`src/llama-quant.cpp` を読んで写した): 出力行列 (tied なら埋め込み) は Q6_K、`attn_v` と `ffn_down` は `use_more_bits` の層 (最初と最後の 1/8 と、残りの 3 層に 1 つ) を Q6_K (S は `attn_v` の最初の 4 層と `ffn_down` の最初の 1/8 を Q5_K)、あとは Q4_K / Q5_K。**写していないもの**: 70B の `attn_v`、falcon、experts の規則。256 で割れない行は llama.cpp では Q5_0 / Q5_1 に落とすが、ここでは Q8_0 (それも無理なら f16)。`general.file_type` は 14〜18 (llama_ftype)。

**imatrix**: `opokay imatrix MODEL TEXT -o OUT.gguf [--ctx 512] [--chunks N]` が、モデル (HF のディレクトリか GGUF) を f32 の CPU で動かし、重みごとに入力の各列の二乗の平均を集める (`Cpu::collecting_imatrix`: `matmul` の入力を、読み込み時に付けた名前で足し合わせる。出力行列も)。1 チャンクごとに別の系列として走らせ、BOS を持つモデル (Llama 3) は各チャンクの先頭に置く。出力は llama.cpp の GGUF 形式 (`NAME.in_sum2`、`NAME.counts`、`imatrix.*`)。`opokay convert --imatrix FILE` と、読み取りは llama.cpp の GGUF 形式と古い `.dat`。

**確かめたこと** (Llama-3.2-1B-Instruct、unsloth の HF チェックポイント): imatrix は `llama.cpp/docs` の 5 つの文書 (約 86 KB) の 512 トークン 12 チャンクで作った (CPU で 74 秒)。113 の重み (16 層 × 7 と、tied の出力)。perplexity は別の 5 つの文書 (約 71 KB、512 トークンの窓、`llama-perplexity` の `-c 512`、誤差は ±0.45 だが同じ窓での比較) で、変換したファイルを **llama.cpp が読んで** 測った:

| 型 | ファイル | perplexity |
|---|---|---|
| f16 | 2.48 GB | 12.949 |
| q8_0 | 1.32 GB | 12.928 |
| q5_k_m (imatrix) | 0.91 GB | 13.004 |
| q4_k_m | 0.81 GB | 13.273 |
| q4_k_m (imatrix) | 0.81 GB | 13.224 |
| q4_k_s | 0.78 GB | 13.504 |
| q4_k_s (imatrix) | 0.78 GB | 13.216 |
| q4_k (全部 Q4_K、imatrix なし) | 0.70 GB | 13.797 |

imatrix で q4_k_s は 13.50 から 13.22 (混合 q4_k_m と並ぶ)、q4_k_m は 13.27 から 13.22。**校正と評価の文書が同じ種類 (英語の技術文書) で小さいので、imatrix の効きを一般には言えない。** 順序 (f16 < q8_0 ≈ q5_k_m < q4_k_m < q4_k_s < q4_k) は 1 つの評価文書でのもの。

**llama.cpp 本物との突き合わせ** (新しい llama.cpp を `~/git/llama.cpp-new` に clone して build した: 12/8 の main (4e79b8616) で、Vulkan、`llama-quantize` / `llama-imatrix` / `llama-perplexity` / `llama-server` つき。古い `~/git/llama.cpp` は触っていない):
- **`llama-quantize` と全テンソルがバイト一致**: 同じ f32 の GGUF (`opokay convert --outtype f32`) を入力にして、`llama-quantize` (Q4_K_M、Q4_K_S、Q5_K_M、imatrix なしと、上の imatrix ありの 5 通り) と `opokay convert --outtype q4_k_m ...` の出力を `gguf-py` で比べた。**147 テンソルすべてで型もバイトも一致** (ファイルの大きさは 192 バイトだけ違う: メタデータ)。型の割り当て (出力 = tied の埋め込みを Q6_K、`attn_v` と `ffn_down`) を含む。
- **imatrix も `llama-imatrix` と揃う**: 同じ文書、`-c 512 --chunks 12` で `llama-imatrix` (CPU) が作った行列と opokay のを、テンソルごとに比べた。**相関は最小 0.9991、中央値 0.99996、列の平均の合計の差は最大 0.5%** (blk.8.attn_output)、中央値 0.07% (BOS の置き方がチャンクの先頭で違う: opokay は BOS の後に 511 トークン、llama.cpp は 512 トークンの先頭を BOS で置き換える)。**`llama-imatrix` は tied の出力行列 (`token_embd.weight`) の項を書かない** (113 に対して 112)。opokay は書き、`convert` はそれを使って Q6_K にする (llama.cpp は重要度なしで量子化する)。

**まだないこと**: MoE と DeltaNet のモデルの型の割り当て (HF からの `convert` は Qwen2 / Llama だけ)、GGUF から GGUF への再量子化、Q2_K / Q3_K / IQ 系を出すこと、imatrix の MoE (エキスパートごとの行列)。

### 8.120 Qwen4-35B-A3B の実物の GGUF を CPU で読んで、llama.cpp と照合 (2026-12-08)

8.118 の CPU の参照実装に、実物の GGUF の読み込みを足し、unsloth/Qwen4-35B-A3B-GGUF の UD-Q4_K_M (2 ファイル、本体 23.7 GB + n-gram の表 11.5 GB、計約 35 GB。ユーザーの了承を得て取得) で llama.cpp と照合した。

**読み込み**: `Gguf::open_split` (`split.count` が 2 以上なら `-NNNNN-of-MMMMM.gguf` の残りを開いてテンソルを足す)、`Config::from_gguf_qwen4` (`qwen4exp.*` のメタデータ: `attention.recurrent_layers`、`compress_ratios`、`hyper_connection.*`、`attention.indexer.*`、`ple.*` の定数と表の配置は GGUF にある値をそのまま)、`IQ4_NL` (表の型、`per_layer_token_embd.weight` は 160,003,584 行 × 128 の IQ4_NL)、融合したテンソルの切り分け (`TensorRef::rows`: `hc_*_down_inject` を down の 256 行と inject の 4 行に、`attn_qkv_gate` を qkv の 8192 行と z の 4096 行に、`ssm_beta_alpha` は b と a のまま、indexer の q と k は積んで 1 つに)、tokenizer の pre-tokenizer `qwen4` (HF の `pretokenize_regex` が Qwen3.5 と同じ式)。norm の重みは llama.cpp が 1 を足しているので読むとき引く (indexer と PLE の norm も `+1`、DeltaNet の `ssm_norm` は足されない)。CPU の MoE をスレッドに散らした (各要素の和の順序は 1 スレッドと同じ)。読み込みは 15 秒、重みは 34,223 MB (表は mmap)。

**照合** (`examples/greedy`、`examples/ppl`。ローカルの llama.cpp は 11/8 版で `qwen4` を知らないので、12/8 の main を別に build して使った、8.119):
- **perplexity** (`llama.cpp/docs` の英語の文書 5 つ、512 トークンでなく指定の窓、前半を飛ばして後半を採点): 窓 128 の 3 チャンクは opokay 5.1572、llama.cpp の CPU 5.1770、Vulkan (層 15 以降のエキスパートだけ CPU) 5.0462。**窓 4,096 の 1 チャンク (2,048 を超えるので indexer が選別する): opokay 3.7346、llama.cpp の CPU 3.7324 (差 0.06%)、Vulkan 3.7599。** llama.cpp 自身の CPU と Vulkan が窓 128 で 2.5% ずれるので、opokay の差はそれより小さい。
- **greedy** (トークン ID を直接渡す。4 つのプロンプト、24 トークンずつ): 1 つは 24 個とも一致 (`Q: What is 17 times 23?\nA:` → 391)、残りの 3 つは 4〜5 トークン目か最初で分かれる。分かれた所の確率は近く (上位 2 つの差 0.05〜0.2、1 つは opokay が 0.5 上)、**llama.cpp の CPU と Vulkan の間でも同じ所で順位が入れ替わる** (3 つの分かれ目のうち 3 つで両者の 1 位が違う)。このモデルは数値のゆれに敏感で、**一字一句の一致は言えない**。
- 速さ (CPU の f32 参照、Ryzen 7 8745H): プリフィル約 7〜8 トークン/秒 (窓 4,096 は 601 秒)、デコード 1 トークン 0.3〜0.4 秒。実用には GPU が要る。

**テスト**: 極小モデルの `cargo test --release -p opokay-model --test qwen4` は GGUF の経路を持たない (HF の形だけ)。GGUF の読み込みは実物でだけ確かめた (35 GB はテストに入れない)。

**まだないこと**: GPU (`Qwen4Ops` の実装)、チャットテンプレート (HF の `tokenizer-compat/chat_template.jinja` と未照合)、MTP (`blk.40.nextn.*`)、投機と rollback (PLE の状態と indexer の鍵)、`opokay chat` / `serve` の対応。

### 8.121 Qwen4-35B-A3B を GPU で (2026-12-08)

8.118、8.120 の CPU の参照実装に、GPU (`QwenGpu` の `Qwen4Ops`) を足した。Radeon 780M で実物の GGUF (UD-Q4_K_M) が動く。**チャットテンプレート、MTP、`chat` / `serve` は未**。

**カーネル** (`qwen/shaders_q4.rs`、いずれも `cpu_qwen4.rs` と同じ式): 残差の流れの複製 (`Q4RepeatCols`)、ハイパー接続 (`Q4GroupNorm`、`Q4HcAct`、`Q4HcMix`、`Q4HcCombine`。低ランクの行列積は既存の GEMV)、PLE (`Q4PleGate`、`Q4PleConv`、`Q4PleState`)、indexer (`Q4IdxPrep`: クエリの正規化と RoPE と生の鍵の保存、`Q4IdxPool`: 4 位置ごとの鍵の平均、`Q4IdxScore`、`Q4IdxSelect`: 上位 512 グループを 8 ビットずつのヒストグラムで選ぶ (同点は小さい番号、昇順で書く)、`Q4IdxAttn`: 選んだ位置とその後ろの端数だけの attention)。DeltaNet の gated norm に `sigmoid(z)` の分岐を足した (`QwGatedNorm` の引数、Qwen3.5 は従来通り silu)。
- PLE の表 (160,003,584 行の IQ4_NL) は GPU に載せず (`Weight::Lookup`)、パスのトークンから 16 行ずつ引く行をホストで読んで (`Gpu::host_tensor`)、key / value の行列積から GPU で行う。畳み込みの状態は GPU (スロットごと)、n-gram の履歴の token id はホストにある (スロットの複製と消去で一緒に動かす)。
- 文脈が 2,051 位置以内 ((予算 / 4 + 1) * 4 - 1) のパスは、どの行も全部の鍵を見るので既存の `gated_attention` (行列コアの attention など) に任せる。それを超えるパスだけ `Q4Idx*`。indexer の生の鍵とプールした鍵は層ごとに GPU の配列 (KV のページと一緒に複製される)。
- MoE の GEMM は、表を作る形式 (IQ4) では 32 対の小さい区画を 8 グループ x 4 行でなく 16 グループ x 2 行にした (`ops/moe.rs` の `small_tile`。元のままだと「表は 256 レーンで埋める」の assert で落ちた。この GGUF のエキスパートは gate / up が IQ4_XS、down が Q5_K)。

**照合**:
- 演算 1 つずつ (`tests/qwen4_vs_cpu.rs`、同じ入力を CPU と GPU に渡す。極小モデル `tests/golden/qwen4_tiny128` = DeltaNet の頭が 128 幅、`hc_lowrank` 32。行列は bf16 のまま、f32 のカーネル): ハイパー接続 1e-7、PLE (7 / 1 / 1 / 5 / 20 / 1 行のパスを続ける) 1e-7、indexed attention (選別が効く位置 12 以降を含む 8 パス) 2e-7、DeltaNet (sigmoid ゲート) 3e-7。
- モデル全体 (同じ極小モデル): 層 0 で 7e-3、ロジットで 5e-3 前後 (パスを 1 行ずつ 150 行続けても 1e-2 以内で増えない)。エキスパートの整数 GEMV が入力を int8 にするので 1e-3 台には揃わない (上の演算単体がそれを除いた確認)。
- 実物 (perplexity、`qwen_ppl`、`--pass 512` は 2,047 行 x 語彙 248,320 のロジットが 1 つのバッファの上限 2 GiB を超えるため): 窓 128 の 3 チャンクは GPU 5.0848 (CPU 5.1572、llama.cpp の CPU 5.1770、Vulkan 5.0462)。**窓 4,096 の 1 チャンク (indexer が選別する) は GPU 3.7578** (CPU 3.7346、llama.cpp の CPU 3.7324、Vulkan 3.7599)。

**速さ** (780M、KV f16、`qwen_timing`、モデルの読み込みは 24.6 秒、GPU の行列は 34,223 MB のファイルのうち表を除いた分): プリフィル 64 / 512 / 4,096 / 12,288 トークンで 192 / 428 / 242 / 169 tok/s、デコードは文脈 64 / 512 / 4,096 / 12,288 で 51.3 / 50.3 / 58.2 / 59.0 ミリ秒 (19.5 / 19.9 / 17.2 / 16.9 tok/s)。2,051 位置を超える所のプリフィルが落ちるのは `Q4IdxAttn` が (行、頭) ごとに 1 ワークグループで鍵を 8 頭分読み直す素朴な版だから (KV の頭ごとにまとめて、行列コアに載せる余地がある)。llama.cpp との速さの比較は未 (35 GB は 780M の GTT に載らない)。

**まだないこと**: チャットテンプレート (`Format::of` が仮)、MTP (`blk.40.nextn.*`)、投機と rollback (PLE の履歴と畳み込みの状態、indexer の鍵の巻き戻し。`restore_checkpoint` は PLE を戻さない)、`chat` / `serve`、2,051 位置以降の attention と選別の速さ、GPU の greedy の llama.cpp との照合 (perplexity だけ)。

### 8.122 Qwen4 のチャットテンプレートと summarize / review (2026-12-08)

`Format::Qwen4` を足した (`chat.rs`)。Qwen4 のテンプレート (GGUF の `tokenizer.chat_template`) は Qwen3.5 のものと別物で、tool と画像を除くと次の形: 先頭に常に `<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n` (effort は xhigh / high / low、思考なしは off)、system と user の turn はそのまま、assistant の turn は履歴でも `<think>{reasoning}</think>{content}` (reasoning と content は trim、`preserve_thinking` が偽なら最後の user より前の reasoning は空)、生成の開始は `<|im_start|>assistant\n<think>` (off なら `</think>` まで)。HF (transformers の main) の `apply_chat_template` が 16 通りの会話 (effort の全値、`enable_thinking`、system が途中にある場合、reasoning の有無と `preserve_thinking`、前後の空白) で出した文字列と**一字一句一致** (`tests/golden/qwen4_chat.jsonl`、作り方は `gen_chat_qwen4.py`、テストは `chat::tests::qwen4_template_matches_hf`)。`--effort` は `high` も受ける (`medium` と同じ。Qwen4 の名前)。opokay の既定の effort (xhigh) は Qwen4 の既定 (high) と違う。ids の照合は未 (HF 側のトークナイザが手元にない。GGUF のトークナイザは 8.120 で llama.cpp と照合済み)。

**summarize / review が動く** (35B-A3B と同じ経路、GPU、MTP なし。文書は llama.cpp の docs の英語の文書 5 つを繋いだ 18,005 トークンで、書籍ではない):
- `summarize` (2 部分に分けて、全体を作る): 部分 1 は 11,986 トークンを 85.9 秒 (プリフィル 160 tok/s)、部分 2 は 6,019 トークンを 45.1 秒 (183 tok/s)、全体は 630 トークンを読んで 17.8 秒 (デコード 31 tok/s は文脈が短く出力が多い分)、合計 3 分 1 秒 (読み込み 30.6 秒を含む)。日本語の要約は文書の内容を押さえていたが、「多种」(簡体字) が 2 回混じった (モデルの癖)。
- `review` (既定のプロンプト、思考なし): 2,649 トークンを読み始めるまで 15.2 秒 (209 tok/s)、1,059 トークンを出して全体 73.3 秒 (デコード 18.2 tok/s)、合計 1 分 51 秒。
- `chat` の 1 回の応答も動く (プロンプト 34 トークン、17.1 tok/s)。
- Qwen4 はデコード 17〜19 tok/s、プリフィルは 12k トークンの一括で 160 tok/s (8.121 の `qwen_timing` の 169 と同じ)。書籍の長さ (数万トークン) では 2,051 位置を超えた所の attention が支配的 (8.121 の残課題)。

**まだないこと**: MTP と投機、Qwen4 に合った thinking の制御 (effort の既定)、書籍での品質の比較 (35B-A3B / Gemma / 27B との)、`serve` の試験。

### 8.123 Qwen4 の索引つき attention を KV ヘッドごとに (2026-12-08)

8.121 の残課題 (2,051 位置を超えた所の attention) を詰めた。`OPOKAY_PROFILE=2 qwen_timing 8192 --steps 0 --sync-chunks` で、8,192 トークンのプリフィル 40.5 秒のうち `q4_idx_attn` が 21.2 秒 (52%、27 回の呼び出しで 1 回 785 ms)、`q4_idx_score` が 3.0 秒 (7%)、`q4_idx_select` は 27 ms。`OPOKAY_ABLATE=q4_idx_attn` で飛ばすと 186 → 390 tok/s で、壁時計でも同じ重さ。

原因: カーネルは (クエリヘッド, 行) ごとに 1 つのワークグループで、同じ KV ヘッドを共有する 8 ヘッド (16 q / 2 kv) が同じ K と V を 8 回読んでいた。KV ヘッドと行ごとのワークグループにし、1 レーンが 1 つのキーを 8 ヘッド分採点 (K は 1 回読む)、重みを出した後は 1 レーンが 1 次元ぶんの 8 ヘッドの出力を持つ (V は 1 回読む) ようにした (`shaders_q4.rs` の `idx_attn(hd, g, f16)`、ヘッドの数ぶんのループは書き下す、HISTORY 8.1 の 2)。キーは 256 個ずつの塊で、塊ごとに最大値を木で取ってオンラインの softmax。`maxk` の引数は不要になり `g` に。

結果 (780M、UD-Q4_K_M、`qwen_timing`):
- `q4_idx_attn` 1 回 785 → 194 ms (4 倍)。8,192 トークンのプリフィルは 44.0 → 29.5 秒 (186 → 278 tok/s)。
- プリフィル 512 / 4,096 / 12,288: 428 / 242 / 169 → 424 / 372 / 285 tok/s (512 は 2,051 位置以内で変わらない)。
- デコード (4,096 の後 16 ステップ) 59.6 ms/トークンで 8.121 の 58〜59 ms と同じ (ワークグループは 2 つになったが、この文脈の長さでは差が出ない。文脈がもっと長いデコードは未測)。
- 演算のテスト (`indexed_attention_matches_cpu`) は 8 通りとも CPU と 1e-7 台のまま。perplexity (4,096 の窓、`--pass 512`) は 3.7429 (CPU 3.7346、llama.cpp 3.7324 / Vulkan 3.7599)。

失敗: 最初の版は Q を共有メモリに積んだ後にバリアがなく、perplexity が実行ごとに 3.7149 〜 3.7272 とゆれた (op のテストは通っていた。ゆれは 1 つのワークグループ内の競合で、テストの形では顔を出さなかった)。バリアを足すと 3 回とも 3.7429。**perplexity を同じ入力で 2〜3 回回して同じ値か見る**のは、カーネルを替えた後の安い競合の検出になる。

続けて `q4_idx_score` (indexer の採点、8,192 で 12%、1 回 110 ms)。各レーンが自分のグループの 128 float のキーを 1 本ずつ読み、レーン間は 512 バイトおきで読みが揃っていなかった。キーを 32 次元ずつ、128 レーンが連続の 32 float を読む形で共有メモリに置き (行は 33 float で、バンクが重ならない)、4 ヘッドの内積を 1 回の読みで進める。ヘッドの数は定数 (`idx_score(ih)`、4 まで、ループは書き下す)。1 回 110 → 25 ms、8,192 のプリフィルは 29.5 → 23.3 秒 (278 → 351 tok/s)。perplexity は 3.7429 のまま (2 回)、op のテストは 6 本とも通る。

最終 (780M、`qwen_timing`): プリフィル 512 / 4,096 / 12,288 = 424 / 392 / 339 tok/s (8.121 では 428 / 242 / 169)。8,192 の内訳は `q4_idx_attn` 5.2 秒 (21%)、`q4_idx_score` 0.7 秒 (3%)、あとは行列積と MoE。デコードの attention (行 1 つ) は KV ヘッドごとの分け方で 2 ワークグループしかないので、長い文脈のデコードでは分割が要るかもしれない (未測)。

### 8.124 Qwen4 の長い文脈のデコード: キーを範囲に分けて並べる (2026-12-08)

8.123 の残り (行が 1 つのデコードの attention) を測った。`qwen_timing MODEL N --steps 16` (N トークンのプリフィルの後の 16 ステップの平均) と、`OPOKAY_ABLATE=q4_idx_attn` で attention を飛ばした場合:

| N | デコード | attention を飛ばすと | 差 |
|---|---|---|---|
| 1,024 | 50.4 ms | 50.6 | 0 (2,051 位置以内は通常の attention) |
| 4,096 | 60.4 | 50.8 | 9.6 |
| 16,384 | 61.0 | 51.2 | 9.8 |
| 32,768 | 61.9 | 52.8 | 9.1 |

差は文脈の長さによらず約 10 ms (選ぶキーが最大 2,051 本で頭打ち)。10 層で 1 層 約 1 ms は、読むバイト数 (1 層で約 4 MB) の帯域の見積もりの 20 倍以上で、ワークグループが 2 つ (KV ヘッド 2 本 x 行 1) で 256 キーの塊を直列に回す遅延が原因。

直し: 行が 16 以下のパス (デコードと投機の検証) では、(KV ヘッド, 行) のキーを塊の範囲 8 つに分け、1 つずつワークグループに渡して (`idx_attn(.., split = true)`)、部分の (出力、最大値、総和) を `q4_idx_merge` で最大値に合わせて足し、出力ゲートを掛ける。行が多いパス (プリフィル) は今まで通り 1 ワークグループ。

結果: デコード 4,096 / 16,384 / 32,768 の後で 60.4 / 61.0 / 61.9 → 53.9 / 53.7 / 56.5 ms (16.6 → 18.6 tok/s)。attention の費用は約 10 → 3 ms。プリフィルは変わらない。

確かめたこと: 極小モデルの予算を 1,200 位置に広げた**長い版の op テスト** (`indexed_attention_long_matches_cpu`、キーが 5 つの塊にまたがり、1 行と 5 行と 16 行のパスが分割の経路) が CPU と 1e-6 以内。元の版 (キー 35 本ほど、塊 1 つ) は分割の範囲が空の部分しか試せない。実物の perplexity は 1 行ずつ (`--pass 1`、4,096 の窓) で分割ありが 3.7566、なしが 3.7473、512 行ずつ (分割なしの経路) が 3.7429。3 つの差 (0.25〜0.4%) は、加算の順が変わると indexer の上位の選び (同点に近い群の入れ替わり) と丸めが動く範囲で、8.123 で見たバリアの欠けのゆれ (0.013) と同じ大きさ。分割の誤りなら CPU との照合 (長い版) に出る。

残り: デコードは文脈が 1,024 のとき 50.5 ms で、attention の分は終わり。1 トークンあたりの残りは MoE と行列積。分割の数 (8) は調整していない。

### 8.125 Qwen4 の索引つき attention のカーネルの中 (2026-12-08)

8.123 / 8.124 の後のプリフィル 4,096 の内訳 (`OPOKAY_PROFILE=2 --sync-chunks`、10.2 秒): `q4_idx_attn` 17% (190 ms/回)、`gemmint q8 8192x2048` 8.5%、`qw_recurrence` 8.1%、`xquant1` 7.6%、HC の要素ごとの演算 (`q4_group_norm`、`q4_hc_combine`、`q4_hc_act`、`q4_hc_mix`) 合わせて 13%、MoE の GEMM が各 2〜4% で並ぶ。デコード (`OPOKAY_PROFILE=2`) は 1 トークン 2.9 GB 弱 (見積もり) の重みの読みで、行列の GEMV が大半 (Q8 の 8192x2048 が 41 回で 9 ms、出力行列 248320x2048 が 6.8 ms で `--two-stage` の既定の `chat` / `serve` では粗い写しで済む、`qwen_timing` は `--two-stage` で 45.8 ms)。

`q4_idx_attn` を 2 段で詰めた (どちらも加算の順は同じで、perplexity は変わらない):
1. Q と重みを vec4 で共有メモリに置いた。K の段は 1 FMA ごとに共有メモリを 1 回読んでいた (Q のスカラ読み) のを、4 次元ごとの `dot` に。V の段の重みは (キー, ヘッド) の順に並べて vec4 で読む。190 → 150 ms/回。
2. 段ごとの時間は、K の読み (グローバル) を落とすと 148 → 84 ms、V の読みを落とすと 148 → 81 ms で、読みの遅延が支配的 (どちらの段も 1 回ごとに「読む → 足す」を直列に回していた)。K は 8 次元ずつ、V は 4 キーずつ先に読んでから足す形にした (キーの端数は重み 0 で足りる: 範囲を越える `slots` は 0、点数は -3e38)。150 → 106 ms/回。

結果 (780M): 4,096 のプリフィル 392 → 425 tok/s、12,288 は 339 → 381 tok/s。デコードの attention の分は約 0.8 ms (attention を飛ばすと 50.8、ありで 51.6 ms)。op のテスト (通常版、長い版) は 1e-6 以内のまま、perplexity は 3.7364 (2 回、同じ)。

**llama.cpp との比較** (同じ日、`~/git/llama.cpp-new` の Vulkan (build 4e79b8616) に `llama-bench` を足してビルド、UD-Q4_K_M、`-p 512,4096 -n 32 -r 1`): pp512 339.8、pp4096 335.3、tg32 19.67 tok/s。opokay は `qwen_timing` でプリフィル 512 / 4,096 = 424 / 425 tok/s (1.25 / 1.27 倍)、デコード 19.4 tok/s (文脈 4,096 の後、全行列の出力)、`--two-stage` (chat と serve の既定) で 21.8 tok/s (文脈 16)。llama.cpp は 1 回ずつの測定。

次に残る塊 (4,096 のプリフィル、`OPOKAY_PROFILE=2`): `gemmint q8` の各形が合わせて約 20%、`qw_recurrence` 8%、`xquant1` 7.6% (hc の 8192 列の入力 `normed` が `down` と `inject` で 2 回丸められる分を含む)、HC の要素ごとの演算 13% (`group_norm` に丸めを足せば `xquant` 2 回分の読みが減る見積もり: 80 回 x 約 3 ms で 2〜3%)。どれも 1 つで 1〜3% で、桁が変わるのはデコードの MTP (blk.40.nextn) の投機。

### 8.126 Qwen4: 同じ入力の行列積で活性値の丸めを共有 (2026-12-08)

`QwenOps::matmul_many(x, &[w..])` を足した (既定は 1 つずつの `matmul`、GPU は `Gpu::matmul_many`): 同じ丸め (`steps::Quantize` が等しい) の積は、最初の積が作った int8 の面 (planes) を使い回す。ビットは 1 つずつ丸めたときと同じ。使い所は DeltaNet の `qkv` / `z` / `ba` (3 つ)、attention の `q` / `k` / `v` / indexer の `qk` (4 つ)、hyper-connection の `down` と `inject` (どちらも 8192 列の `normed`、2 つ)。層あたりの `xquant` が 3〜4 回ぶん減る。

結果 (780M): プリフィル 4,096 が 425 → 約 440 tok/s (3 回: 441.3 / 441.2 / 433.7)。perplexity は 3.7364 のまま、op のテスト 7 本は通る。

試していない: `q4_group_norm` に丸めを足して `normed` の f32 の読みをなくす案 (80 回 x 約 3 ms の見積もりで 2〜3%、丸めの算術を group norm の中にそっくり写す必要がある)。

### 8.127 Qwen4 の MTP の投機 (2026-12-08)

Qwen4-35B-A3B の GGUF (`blk.40.*` と `blk.40.nextn.*`) に入っている MTP ブロックで、投機的デコードを動かした。ブロックは主モデルの層と同じ形 (hyper-connection、索引つき attention と自分の indexer、256 エキスパートの MoE と共有エキスパート) に、入力の `eh_proj` と専用の出力の hyper-connection (`nextn.hc_head_*`) が付く。llama.cpp の `graph_mtp` に合わせて組んだ: 下書きの入力は、主モデルの最後の層の後の 4 本の残差 (`hc * hidden` = 8192 列) 全体を `hnorm` で 1 本の RMS として正規化したものと、トークンの埋め込みを `enorm` で正規化したものを、`eh_proj` (列で `fc_e` / `fc_h` に分けて、本ごとに `fc_e e + fc_h h_s`) で 4 本の残差にし、1 つの Qwen4 の層を通す。出力はその残差を出力の hyper-connection で混ぜて出力行列へ (下書きは 2 段の出力の粗い写し)。連鎖する下書きの次の入力は、層を通った残差。

実装: `model/qwen4.rs` を層ごとの関数 (`layer`、`layers` は残差を返し、`head` が混ぜる) に分け、`Mtp4` を足した。`pass` の `keep_h` は Qwen4 では head を通す前の残差を返す。`load_mtp_q4` が `blk.N.*` を `qwen4_layer` で読む (GGUF のみ。`--mtp` に主モデルと同じファイルを渡す)。KV と indexer の状態は主モデルの全 attention 層の次の 1 層分。`Model::is_moe` が Qwen4 で真になった (`--mix auto` は MoE で入れない、8.64)。`sizes` は Qwen4 の層を数える。

**巻き戻し**: 検証パスの後に採用しなかった分を戻す。DeltaNet は既存の仕組み。Qwen4 の PLE 層の畳み込み状態 (GPU に置く) と n-gram の id の履歴 (ホスト) は、`Pass::ckpt` のパスで各行の後の状態を残す (CPU: `Store::ple_ck`、GPU: `q4_ple_ckpt` で畳み込み状態を、ホストで id を) ようにして `restore_checkpoint` で戻す。indexer の鍵は位置ごとに書き込まれ、使われる前に正しい値で上書きされるので、戻す必要がない (確かめた)。最初の版は id の履歴の計算を、既存のループが履歴を更新した後に置いたため、keep = 1 の巻き戻しだけ次のロジットが 6.6e-3 ずれた (極小モデルで 0.25)。`qwen_rollback` (実物と `RAW_IDS=1` の極小モデル) で見つけ、直した。検証パスの各行は 1 トークンずつ進めた場合とビット一致 (rel 0)、巻き戻しは keep 1〜6 の全部で一致。回帰テストを足した (`rollback_matches_plain_on_cpu` / `_on_gpu`、極小モデル)。

**速さ** (780M、`qwen_spec`、greedy、64 トークン、`--two-stage`、下書きの数 0 / 1 / 2 / 3 の tok/s と、各下書きの受理率。出力は全 15 ケースで通常の greedy と同じ):

| プロンプト | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 東京の特徴 (日本語) | 21.8 | 22.9 (43%) | 20.6 (31%) | 18.2 (23%) |
| Python のフィボナッチ | 21.8 | 31.1 (91%) | 35.4 (87%) | 36.0 (79%) |
| 日本の四季 (日本語) | 21.9 | 29.0 (80%) | 26.6 (55%) | 23.2 (39%) |
| TCP と UDP | 21.7 | 28.1 (75%) | 26.7 (55%) | 25.6 (47%) |
| 約 6k トークンの文書の要約 (索引つき attention が働く) | 20.6 | 23.4 (56%) | 21.3 (40%) | 20.6 (35%) |

コードは下書き 3 で 1.65 倍、説明文は 1 で 1.3 倍、日本語の最初の例は 1.05 倍で、下書きを増やすと逆に落ちる。1 ラウンドの費用は、下書き 1 つで約 1.33 ステップ、3 つで約 1.94 ステップ (速度と受理率からの逆算)。`draft_cost` の見積もり 0.24 は、実際の 1 下書きあたり約 0.31〜0.33 より小さい (MoE の検証は行ごとに別のエキスパートを読むので、`ROW_COST` が小さすぎる)。`opokay chat --mtp MODEL.gguf` (既定の適応する下書き、サンプリング) は 22.2 → 26.9 tok/s (1 回ずつ、出力が違う)。

`ROW_COST` の見直し (同じ日): 検証パスの時間は `qwen_timing --rows 1,2,3,4,5,8` で 45.7 / 55.8 / 66.6 / 76.1 / 85.5 / 117.7 ms (1 行増えるごとに約 10 ms = 約 0.2 ステップ。密なモデルの `ROW_COST` 0.045 の 4 倍以上) と、MoE は行ごとにエキスパートを読む分が乗る。`Model::row_cost()` を足し、`ROW_COST` に加えて 1 行が自分で読むエキスパート (最大) の主モデルの 1 ステップに対する割合を見積もる (Qwen4 は約 0.2)。`draft_cost` と文脈からの下書きの費用が使う (密なモデルは変わらない)。`opokay chat --mtp MODEL.gguf --greedy -n 200` (1 回ずつ、tok/s): コード (フィボナッチ 3 通り) は 下書きなし 21.7、固定 1 で 28.7、固定 3 で 29.6、適応 (既定) 30.8 (1.42 倍)。日本語の説明文 (四季) は 21.7、固定 1 で 21.1、固定 3 で 16.1、適応 21.2 (下書きの当たりが低い文では、適応は損をほぼしない)。\n\nまだ: `serve` の試験、`summarize` / `review` は主にプリフィルなので効果が小さい (測っていない)、MTP ブロックの Q5_K のエキスパートを軽くする案。

### 8.128 Qwen4 の `serve` の試験と reasoning_effort (2026-12-08)

`opokay serve MODEL --mtp MODEL` (Qwen4-35B-A3B、MTP の下書き最大 3、1 下書きの費用の見積もり 0.35 ステップ、3 系列まで) を、OpenAI 互換の API で試した:
- 非ストリームの応答 (思考あり): `reasoning_content` と `content` に分かれ、`finish_reason` が `stop`。91 トークンを 3.9 秒。
- ストリーム (`reasoning_effort: none`): 8 個の chunk で完結。思考ありのストリームは、思考と本文が別の chunk で来る (最初の chunk まで 0.28 秒)。
- 同時の 3 要求 (80 トークンまで): 合わせて 226 トークンを 7.2 秒 (約 31 tok/s)。
- 会話の続き (前の返答を含めて送る): `cached_tokens` が 116 (前の回の状態を再利用)。再利用なし (`--snapshots 0`) のサーバと返答が少し違う (「約 530 万人」と「約 520 万人」、モデルが知らない数字の所)。状態のコピーが誤りでないことは、極小モデルで snapshot を取って再開した系列が元の系列と一致する回帰テスト (`resume_matches_plain_on_cpu` / `_on_gpu`、indexer が働く長さ) で確かめた。数値の差は、まとめてプリフィルした場合と 1 トークンずつ進めた場合の状態の丸めの差。
- 約 6k トークンの文書 + 要約の依頼: 最初のトークンまで 16.4 秒、全体 24.1 秒 (200 トークンまで)。

**`reasoning_effort` の直し**: Qwen4 のテンプレートは effort を `xhigh` / `high` / `low` / `off` と言うが、サーバは `high` も指定なしも `Effort::XHigh` にして、Qwen4 では `xhigh` で描画していた (指定なしの既定は `high`)。`Effort::Auto` (指定なし。Qwen3.5 は従来どおり xhigh の指示、Qwen4 は `high`) を足し、`ChatOptions` の既定と、サーバの `"high"` と `FromStr` の `"high"` をそれにした。`"xhigh"` は `XHigh` (Qwen4 は `xhigh`)。HF との照合 (16 通り) は通ったまま。

**デコードの小さいカーネル (同じ日、効かなかった試み)**: `OPOKAY_PROFILE=2` では、デコードの 1 ステップ (46 ms) のうち GEMV でないカーネルが合わせて約 6 ms (約 10%): `qw_recurrence` 61 us x 30 層、`q4_group_norm` 14 us x 80、`moe_route` 15 us x 40、`q4_hc_*` 数 us x 数百、など。`OPOKAY_ABLATE` で飛ばす測定は、値が壊れて下流のルーティングが変わる (`qw_l2norm` は 0.1 ms 未満なのに 3 ms 縮んだ) ので、小さいカーネルの重さの測定には使えない。`q4_group_norm` を 16 値 / レーンで 1 回の読みにしても 14.4 us/call のまま (起動の固定の遅延が支配している) で、デコードは 46.3 ms から変わらなかったので戻した。デコードは 1 ステップ約 2.9 GB (見積もり) の重みを 46 ms で読む (約 63 GB/s、床の見積もり約 37 ms の 8 割) ので、残るのは GEMV の帯域の近くと小さいカーネルの数 (1 ステップ約 1,500 ディスパッチ) で、融合でディスパッチを減らす以外に手がない。

**プリフィルの `q4_group_norm` + 量子化の融合**は見送った: 量子化カーネルは 4 行ずつの交互配置と 128 行のタイル詰めのレイアウトで面を書くので、`group_norm` の中に同じ書き方を写すのは、見積もり 2〜3% に対して危険が大きい。

### 8.129 Qwen4 の要約を 3 つのモデルで比べる (公開の PDF 3 冊、2026-12-08)

`scripts/docs.sh` に `qwen4-35b` (UD-Q4_K_M の 1 つ目のファイル、`--mtp` に同じファイル、要約は `--parallel 3`) を足した。公開の PDF (達人出版会の見本: 阿Ｑ正伝 114 ページ・約 2.5 万トークン、ケヴィン・ケリー著作選集 1 159 ページ・約 4.8 万、草枕 276 ページ・約 6.2 万) を `~/work/qwen4cmp` に置き、3 冊を並べて要約した (`run.log` の時間は 3 冊が並んで走った間の各冊の値)。

| 文書 | gemma4-26b | qwen35-35b | qwen4-35b |
|---|---|---|---|
| 阿Ｑ正伝 | 2,264 字、4.2 分 | 2,466 字、6.3 分 | 2,661 字、9.7 分 |
| kk1 | 3,427 字、3.8 分 | 3,908 字、6.2 分 | 4,011 字、10.1 分 |
| 草枕 | 3,220 字、3.0 分 | 3,321 字、6.2 分 | 4,614 字、10.2 分 |

qwen4-35b は 3 つの中で最も遅い (部分の要約のプリフィルが 3 系列並びで 96〜367 tok/s、qwen35-35b の MoE の約 500 より遅い)。機械的な点検 (簡体字、英語の混入) で qwen4-35b に簡体字 1 件 (kk1)、英語 1 件 (阿Ｑ正伝)、脱字 1 件 (草枕) があり、他の 2 つには見つからなかった。件数が少なく、サンプリングの温度 (0.7) の揺れと区別できない。品質はユーザーが読んで「だいたい同じで一長一短」(2026-12-08)。要約でモデルを Qwen4 に替える理由は見つからず、遅いぶん既定にはしない。review は見送り。

### 8.130 Llama-3.1-Swallow-8B のチャットテンプレート (2026-12-08)

Llama-3.1-Swallow-8B-Instruct-v0.5 (tokyotech-llm) の `config.json`、`generation_config.json`、`tokenizer_config.json` だけを取って調べた (重みは未)。`config.json` は Llama 3.1 8B と同じ (32 層、hidden 4096、32 / 8 ヘッド、`llama3` の rope scaling factor 8、語彙 128,256、`tie_word_embeddings: false`)。
テンプレートは違う: 「Cutting Knowledge Date」の見出しがなく、system の turn を必ず出し (会話に system がなければ「あなたは誠実で優秀な日本人のアシスタントです。」)、最初のメッセージの前にも `<|begin_of_text|>` を付ける (`loop.index0 == 0` で `bos_token + content`、BOS が 2 つになる)。opokay の 2 つの形 (3.0 風 / 3.1 風) のどちらでも合わず、そのままでは system のない形で動いていた。
`Format::Llama` / `Family::Llama` に `default_system` を足し (`llama_default_system`: テンプレートに `bos_token + content` と `system_message = '…'` があるものだけ)、`render_llama` が Swallow の形を出す。jinja2 でテンプレートそのものを描画した 8 会話 (system の前後の空白、system なし、複数ターン、`add_generation_prompt` なし、途中の system) と 8 つとも一字一句同じ (`swallow_template_matches_jinja`)。重みを使った確認 (変換、perplexity、greedy) は未。

### 8.131 Llama-3.1-8B-Instruct を確かめる (2026-12-09)

unsloth/Llama-3.1-8B-Instruct (HF の bf16、4 ファイル 約 16 GB)。32 層、hidden 4096、32 / 8 ヘッド、`llama3` scaling の factor 8、`tie_word_embeddings: false`。コードは変えていない (読めた、動いた)。

- **変換** (`opokay convert --outtype f16` 25 秒、q8_0 13 秒): llama.cpp の `convert_hf_to_gguf.py` (`~/git/llama.cpp`) と `scripts/diff_gguf.py` で、292 テンソルのうち 291 がバイト単位で同じ。違うのは `rope_freqs.weight` の 64 要素中 4 つ (相対 2e-7 以下)。
  f64 の式の値を f32 に丸めたものと比べると、opokay は 64 / 64 が一致 (最大誤差 4.9e-8)、llama.cpp は 60 / 64 (最大 1.9e-7、f32 で計算するため)。llama.cpp だけが書くキーは 8.117 と同じ。
- **チャットテンプレート**: jinja2 で描画した 8 会話 (system の前後の空白、system なし、複数ターン、途中の system) と一字一句同じ (`llama31_template_matches_jinja`、`tests/golden/gen_chat_llama31.py`)。
- **perplexity** (`qwen_ppl`、512 のチャンク、英語 `en.txt` 1,020 予測、日本語 `ja.txt` 11,220 予測):

  | | 英語 | 日本語 |
  |---|---|---|
  | HF transformers f32 (CPU) | 5.3458 | 21.5385 |
  | opokay の f32 経路 (HF のディレクトリ) | 5.3459 | 21.5388 |
  | opokay の GPU 既定 (HF のディレクトリ) | 5.3459 | 21.5890 (+0.23%) |
  | opokay の GPU 既定 (f16 / Q8_0 の GGUF) | 5.3444 / 5.3455 | 21.5865 / 21.5816 |
  | opokay の GPU、`--gemm coop` (half のタイル) | — | 21.5709 (+0.15%) |
  | llama.cpp (Vulkan、f16 の GGUF、既定) | 5.3660 (+0.38%) | 21.6043 (+0.30%) |
  | llama.cpp、`GGML_VK_DISABLE_F16=1` | 5.3462 | 21.5385 |

  opokay の f32 経路は HF と 4 桁以上で一致。GPU 既定の日本語の +0.23% は int8 のプリフィル GEMM の分 (`--gemm coop` で縮み、f32 経路で消える。8.117 の 3B は +0.10%)。
  llama.cpp の差は Vulkan のシェーダの f16 の演算が原因: `GGML_VK_DISABLE_F16=1` だけで HF の値に戻る (英語 5.3462、日本語 21.5385)。
  KV を f32 にしても (`-ctk f32 -ctv f32`、`-fa off` で 5.3892)、flash attention の有無 (`-fa off` 5.3970、`-fa on` 5.3660) でも直らず、`GGML_VK_DISABLE_COOPMAT=1` は 5.3772 で一部だけ。
  (`-fa off` が悪化するのは、flash attention でない経路のほうが f16 の丸めを多く通るためと見るが、確かめていない。)
- **速さ** (GPU 既定、プリフィル): 8B の f16 / bf16 で約 290 tok/s (`qwen_ppl`)、f32 経路は約 100、`--gemm coop` は約 131 tok/s。
- **greedy** (温度 0、6 プロンプト [日本語 3、英語 2、コード 1]、100 トークンまで、`date_string` は 08 Dec 2026 (UTC の日付に合わせた)、HF f32 の出力との一致): opokay の CPU (f32 参照実装) が **6 / 6**、llama.cpp (Vulkan、f16 の GGUF) が 5 / 6、opokay の GPU 既定が 4 / 6 (HF のディレクトリも Q8_0 の GGUF も)。
  分かれたのは、GPU 既定がフィボナッチ (1 つ目の分かれ目 47 文字目) と光合成 (47 文字目)、llama.cpp が光合成 (47 文字目、GPU と同じ語を選ぶ)。Q8_0 の GPU はフィボナッチで 115 文字目まで同じ。
  分かれ目の次トークンを CPU の f32 で調べた (`examples/greedy --ids`、分かれる手前までの列を渡す): フィボナッチは 1 位と 2 位の対数確率の差が 0.051、光合成は **0.002** (どちらもほぼ同点)。int8 のプリフィル GEMM の丸めで並びが入れ替わる所と読める。8.111 の 1B、8.117 の 3B と同じ傾向 (3B は GPU 既定 3 / 6、llama.cpp 5 / 6)。
- **速さ** (`opokay chat`、780M、bf16 の HF のディレクトリ): プリフィル 56 トークンが 169 tok/s、デコード 10.3 tok/s。CPU (f32、`--cpu`) のデコードは 3.8 tok/s。
- **GPU 対 CPU** (`qwen_vs_cpu`、HF のディレクトリ、f32 のカーネル、538 秒): 15 件のうち 11 件が通る。`gpu_matches_cpu` (隠れ状態の相対誤差 32 層目で 5.7e-6、logits 3.9e-6、argmax 40 / 40、greedy 16 / 16)、`long_context_decode_matches_cpu`、`chunked_prefill`、`two_sequences_in_one_pass`、`rows_of_a_pass`、`resumed_from_a_snapshot`、`rollback`、`pruned_pass`、`coop_attention`、`last_row_of_a_prompt`、`qwen2_default_gpu_matches_hf` を含む。
  通らない 4 件のうち 3 件 (`mtp_*`、`speculation_of_many_sequences_matches`) は 8.117 と同じ (`mtp.*` テンソルがないのに読みに行く。テストが skip すべき)。
  **新しく通らないのは `two_stage_head_keeps_the_top`**: 乱数のトークン 40 個のプロンプトで、粗い写し (Q2_K) の候補に、全体の上位 20 のうちの 1 つが入らない (`a top-20 token is not a candidate`)。3B では通っていた (8.117)。
  2 段の出力は GPU の既定 (`--exact-head` で切る) で、MTP のないモデルでも効いているので、上の greedy は 2 段の出力のまま測っていた。フィボナッチと光合成を `--exact-head` で測り直したが、分かれる位置は同じ (47 文字目)。分かれ目は 2 段の出力のせいではない。
  乱数の列 (平らな分布) は粗い写しに厳しい想定の試験で、実際の文での上位 1 つは greedy の一致 (4 / 6 は GPU の丸めの分) で見ているが、8B の 2 段の出力が実文の上位 20 を落とす割合は測っていない。

### 8.132 Inkling 2 Mini に着手 (2026-12-09)

ユーザーの決定で、Thinking Machines の Inkling 2 Mini (`inkling2_loop`、物理 24 層のループ型 MoE、総 26.4B、活性約 3.4B、Apache 2.0) を読めるようにする。
仕様は HF の `modeling_inkling2_loop.py` (新しい venv `~/.venvs/tfmain`: torch 2.15 CPU、transformers 5.28.0.dev0 = main。`yaxen-ref` の 5.23 には Small の `inkling2` しかない) と
llama.cpp-new の `src/models/inkling2*.cpp`、`conversion/inkling2.py` を読み、`docs/inkling2-spec.md` にまとめた。

- GGUF (`ggml-org/Inkling-2-Mini-GGUF`) の型を、IQ4_NL と Q8_0 のファイルの先頭 32 MB (ヘッダ) を範囲指定で読んで調べた (本体は取っていない): IQ4_NL のファイルでは
  **エキスパートの 2 種だけが IQ4_NL (40 テンソル)**、それ以外の行列は Q8_0 (186)、小さいものは F32 (478)。Q8_0 のファイルは Q8_0 と F32 だけ。FP8 の型はない (MXFP8 は Q8_0 に変換されている)。新しく要る型は IQ4_NL だけ。
  トークナイザは `gpt2` (BPE) で pre が `inkling2` (新しい前処理の正規表現)、語彙 200,058 (埋め込みは 201,024 行)、チャットテンプレートはトークンに `<|message_user|>` などを使う新しい形。
- 極小の乱数モデルを HF で作る `tests/golden/gen_inkling2_tiny.py` を書いた (8 層、ブロック 2 層、ループは 2〜5 層を 3 回、窓 8、相対バイアスの範囲 16、クリップが効く設定、対数スケールが 8 位置から効く):
  HF 側は動いた (651,648 パラメータ、訪問 16 回、logits 40 x 500)。次は Rust の CPU の参照実装を書き、この出力と 1e-6 台で比べる。
- **CPU の参照実装** (`crates/opokay-model/src/inkling2.rs`、f32、HF の式をそのまま写した 1 ファイル。`Model` / `Backend` の外で独自の状態を持つ。重みは HF のディレクトリの名前で読む。GGUF と `Backend` の演算への分け直しはこれから):
  極小モデル (`tests/golden/inkling2_tiny`、3.8 MB) の 16 回の層の訪問の出力と logits が **HF と相対誤差 5.6e-7 (最初の訪問) 〜 1.5e-5 (最後) で一致** (`cargo test --release -p opokay-model --test inkling2`)。
  誤差は滑らかに増える (f32 同士の足し算の順序の違い。内積を f64 で足しても減らないので、こちらの丸めではない)。式が違えば桁で飛ぶので、式は合っていると読む。
  プロンプトを 7、1、12、1、1、18 トークンに分けて流しても、1 回で流した logits と**ビット単位で同じ** (畳み込みの履歴とキーの引き継ぎ)。


### 8.133 Llama 3.1 Swallow 8B Instruct v0.5 の確認 (2026-12-09)

HF のディレクトリ (`tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5`) をそのまま、また `opokay convert` で作った f16 / Q8_0 の GGUF で確かめた。テンプレートの扱いは 8.130。

- 変換 (f16): llama.cpp の `convert_hf_to_gguf.py` の出力と 292 テンソルが名前も中身もバイト一致、違うのは `rope_freqs.weight` だけ (Llama 3.1 8B と同じ、8.131)。
- トークン ID: Swallow のテンプレートで描いた 2 通りの会話 (システム文つき / なし、2 往復) が HF の `apply_chat_template` と一致 (BOS が 2 つになる形も含めて)。
- perplexity (f32 の HF が基準。英語 2,476 トークン、日本語 23,023 トークン、窓 512):

| | 英語 | 日本語 |
|---|---|---|
| HF f32 | 5.9801 | 22.2678 |
| opokay GPU 既定 (HF のディレクトリ) | 5.9934 | 22.2697 |
| opokay GPU f16 / Q8_0 の GGUF | 5.9984 / 6.0008 | 22.2566 / 22.2605 |
| llama.cpp 既定 (Vulkan) | 5.9713 | 22.3793 |
| llama.cpp `GGML_VK_DISABLE_F16=1` | 5.9805 | 22.2653 |

  日本語で llama.cpp の既定だけが +0.5% ずれ、f16 の演算を切ると HF に戻る (8.131 と同じ)。opokay の GPU は英語で +0.22%、日本語で +0.01%。
- greedy (6 プロンプト x 100 トークン、HF f32 の出力と一字一句の一致): opokay の CPU 6/6、GPU (HF のディレクトリ) 5/6、GPU (Q8_0) 3/6、llama.cpp 5/6。
  外れた所は近い値の競り合い。最初に測った結果 (CPU 2/6) は `cargo build --release -p opokay` をし忘れた古い本体でテンプレートが当たっていなかった測定なので捨てた (CLAUDE.md の落とし穴どおり)。

### 8.134 Inkling 2 Mini の実物 (IQ4_NL の GGUF) を CPU の参照実装で読む (2026-12-10)

- GGUF の読み込み `inkling2::Model::open_gguf` と `Config::from_gguf`。llama.cpp の変換器 (`conversion/inkling2.py`) の変形を逆にたどった: 畳み込みの静的な taps は `[チャンネル, kernel]` (全層とも。full 層の静的な重みは lag を逆順にして転置してある)、相対バイアスの表は `[extent, d_rel]`、ループのメッセージの問い合わせは 4 つ (q, k, v, mlp) をまとめて層ごとに 1 テンソル、専門家は gate の行が先で up の行が後ろ (HF のチェックポイントの交互の並びを直してある)。
  専門家 (IQ4_NL、f32 にすると約 98 GB) と埋め込み (Q8_0) は量子化のまま持ち、専門家は使うときに 1 つずつ戻して、その専門家を選んだ行にまとめて掛ける。それ以外は f32 に戻して持つ。極小モデルの試験 (HF 経由) は変えずに通る。
- トークナイザ: `tokenizer.ggml.pre = inkling2` は llama.cpp では GPT-4o の分け方 + `ignore_merges` で、NFC はしない。HF の tokenizer.json の元の正規表現 (大文字の続きと小文字の続きを別に取り、数字は 3 桁まで) をそのまま使う。llama.cpp-new の `/tokenize` と 5 件 (英文、日本語と改行・タブ・CRLF、コード、アクセント記号、特殊トークンの形の文字列) で一致。
- perplexity (IQ4_NL の GGUF、窓 512、先頭 6 窓まで。`examples/inkling2_ppl`、f32 の CPU、5.5〜6.7 tok/s):

| | 英語 (5 窓) | 日本語 (6 窓) |
|---|---|---|
| opokay CPU 参照実装 | 2.8137 | 5.3583 |
| llama.cpp (Vulkan、既定) | 2.8153 | 5.3366 |
| llama.cpp (Vulkan、`GGML_VK_DISABLE_F16=1`) | — | 5.3432 |
| llama.cpp (CPU、`-ngl 0`) | — | 5.3065 |

  最初の 1 窓だけだと 1.3943 対 1.3970。英語は 0.06% 差、日本語は llama.cpp の実行方法による幅 (5.3065〜5.3432、0.7%) のすぐ外 (+0.3〜+1.0%)。
  llama.cpp は IQ4_NL との内積で活性を量子化するので、重みを f32 に戻して内積する opokay の方が近いかどうかは、f32 の HF の基準 (bf16 の重みで約 100 GB) が無いので決められない。式の正しさは極小モデルの HF との一致 (8.132) が担う。
- 次: GPU (専門家の行列積と層の訪問の流れ)、チャットテンプレート、`Backend` / エンジンへの組み込み (KV は full 層だけページ、sliding 層は窓、訪問ごとの畳み込みの履歴)。

### 8.135 KL divergence で llama.cpp と比べる: `examples/qwen_kld` (2026-12-10)

きっかけは、他のエンジン (magnitude の `precision.md`) が「perplexity ではなく基準との KL とトップ 1 の一致率で見る」としていたこと。perplexity は正解のトークン 1 つの確率しか見ないので、分布が違っても平均では打ち消し合う。

- 道具: `qwen_kld MODEL BASE.bin [--chunks N] [--text FILE] [--cpu] [--gemm KIND] ...`。`llama-perplexity --kl-divergence-base BASE.bin` が書く対数確率のファイル (先頭 `_logits_`、窓、語彙、チャンク数、トークン、チャンクごとに後半の行 × (f32 の scale と min、u16 の対数確率)) を読み、同じトークンを同じ行で opokay に通して、llama.cpp の `--kl-divergence` と同じ式で KLD / Δp / トップ 1 の一致率を出す。`--text` で llama.cpp のトークン列と opokay のトークナイザの一致も見る (Qwen4 の英語 8,192、日本語 2,560 トークンで 0 件の違い)。
- 道具の確かめ: Qwen3.5-9B Q4_K_S (opokay が llama.cpp と一字一句同じ答えを出すモデル、日本語 5 窓) で平均 KLD 0.0012、中央値 0.0010、99% 0.0057、トップ 1 一致 97.6%。ベースの量子化 (対数確率が 16 を超えて低いものは打ち切り) のせいで、ベース側の PPL は低めに出る (Qwen4 英語で 0.65%) が、KLD には影響しない。
- 基準 (llama.cpp-new、Qwen4-35B-A3B UD-Q4_K_M、窓 512、CPU `-ngl 0`、英語 = llama.cpp の docs 83 KB の 16 窓、日本語 = `ja_wagahai` の 5 窓) に対する opokay (GPU、既定):

| | 平均 KLD | 中央値 | 99% | トップ 1 一致 | PPL 比 |
|---|---|---|---|---|---|
| 英語 | 0.0644 ± 0.0029 | 0.0057 | 0.82 | 91.6% | 0.988 |
| 日本語 | 0.1295 ± 0.0062 | 0.0393 | 1.08 | 87.2% | 0.996 |
| 日本語 先頭 2 窓、GPU | 0.0448 | 0.0058 | — | 92.9% | 0.990 |
| 日本語 先頭 2 窓、opokay CPU (f32) | 0.0625 | 0.0070 | 0.52 | 90.8% | 0.985 |

  GPU の GEMM の種類 (`--gemm coop`、int8) を変えても同じ (日本語 0.147、0.129)。CPU の f32 でも GPU と同じ大きさなので、GPU の数値の丸めが原因ではない。つまり **opokay (CPU も GPU も) と llama.cpp (CPU) の Qwen4 の出力は、perplexity では 1% 以内で合うのに、分布としては 9B の 50〜100 倍離れている**。
- llama.cpp 自身の Vulkan (`-dev Vulkan0 --n-cpu-moe 26`) 対 CPU は KLD 0.000000、トップ 1 一致 100% (ベースの量子化の雑音の範囲)。ベース側の実行の違いでは説明がつかない。
- どちらが HF に近いかは未確認。実物の 35B は f32 の HF で動かせない (60 GiB の機械)。opokay の式は極小モデルで HF と 1e-6 台 (8.121) なので、層の数や専門家の数が増えたときに出る違い (ルーティングの同点付近の入れ替わり、indexer の選別、llama.cpp 側の近似) のどれかが疑い。窓 512 では indexer の選別 (2,048 超) は入らない。
- 次: 違いが最初に出る層を探す (llama.cpp-new の `--save-all-logits` では層ごとは出ないので、`llama-eval-callback` で最初の層の出力を比べるか、極小でない中くらいの Qwen4 の HF 版があれば HF と 3 者で)。
- 残りの注意: 窓 512 で 5〜16 窓、同じ文書の位置は互いに独立でないので誤差は ± より少し大きい。

(DFlash2 など、他のエンジンとの比較は `docs/` に書いていない。citron の drafter は英語の散文で 1 ラウンドの受理 2.0〜2.5 トークン、Python で 4 前後、日本語は計測なし。散文での速さは 1.09〜1.33 倍で、opokay の MTP と大差ない。)

### 8.136 速くする余地の洗い出し: edama-petit、Q8 の KV、CPU の併用、実際の使い方の内訳 (2026-12-21)

「まだ速くできる所はどこか」を、実装の前に測って絞った記録。実装したのは 8.137 と 8.138。

- **edama-petit 0.1 31B-A3B (Q4_K_M、24.2 GB) を llama.cpp-new (Vulkan) で**: pp512 360 tok/s、tg64 27 tok/s。公開の PDF 3 件 (8.129 と同じ) の要約を
  llama-server に同じプロンプトを順に送る簡易スクリプトで作ると全体で 11.2 分 (プロンプト 16.2 万トークン、出力 5,643 トークン。360 と 27 tok/s から
  計算した時間と合う)。opokay の 3 件を並べた実行は全体で qwen35-35b 7.0 分、gemma4-26b 7.4 分、qwen4-35b 10.7 分なので、速さの利点は無い
  (文書ごとの時間を並列の実行と逐次の実行で比べて「一番速い」と読んだのは誤りだった)。出力は `~/work/qwen4cmp/out/edama-q4km/summary/`。
  opokay への実装 (Mamba-2 と relu² の MoE) は、読み比べで質の利点が見えたときだけ。
- **Q8 の KV**: 実装しない。llama.cpp で 9B Q4_K_S、文脈 32,768、デコード 32 トークン (1 回) が f16 の KV で 12.49、q8_0 で 12.22 tok/s と、速くならなかった。
  27B の 5.7 万トークンの review (8.79、990 秒のうち読み込み 762 秒) に当てはめた上限は全体の約 3% (見積もり)、メモリは律速でない。
- **CPU をプリフィルに足す** (GPU が下の層、CPU が上の層を 1 チャンク遅れで受け持つ案): 見送り。27B Q4_K_M のプリフィルと、合成の AVX-512 VNNI の
  カーネル (L2 に載る大きさ、8 コア) を同時に動かすと、GPU は 107.1 → 86.9〜88.7 tok/s、CPU は 1,436〜1,454 → 1,186 G MAC/s に落ちた。GPU のクロックが
  2,600 → 1,900〜1,945 MHz、CPU が 4.36 → 3.57 GHz に下がる (52〜60 W、パッケージの電力枠を分け合う)。合計は GPU だけの約 1.24 倍が上限で、
  実際の CPU の行列積 (Q4_K の展開、丸め、メモリ) では 1.02〜1.10 倍の見積もり。この機械に NPU は無い (`lspci`)。
- **実際の使い方の内訳** (手元の文書の一括処理のログを足したもの): gemma4-26b の summarize 6.2 時間 (読み込みが約 57%)、gemma4-e4b の summarize
  3.3 時間、gemma4-26b の review 7.0 時間 (生成が約 68%、1 文書ずつ)、qwen38-27b の review 6.6 時間。Gemma の review が 1 文書ずつなのは
  KV が大きく (トークンあたり 240 KB) 並べられないからで、これが 8.137 の動機。

### 8.137 Gemma 4 の窓つきの層の KV を別のアリーナに (2026-12-21)

Gemma 4 の層の大半は窓 (26B-A4B と 31B は 1024、E4B は 512 位置) の中しか見ないのに、どの層も文脈全体の K と V を、いちばん広い層の幅で持っていた
(8.114 の残り)。26B-A4B はトークンあたり 30 層 × 2 × 2048 × 2 バイト = 240 KB で、32,768 トークンで 8.05 GB、それより長い文脈は載らなかった。

**作り**

- `KvCache::with_window(pages, reach)`: 窓つきの層のためのページの置き場 (プール) をもう 1 つ持つ。系列のページ表は 2 本になり (同じ添字)、
  窓の側は末尾の `reach = 窓 + 32` 位置が入るページだけを持つ。それより後ろのページは、その系列に次に足す前 (`reserve`) と `finish` で返す。
  32 は、行列コアのプリフィルのカーネルがキーを 32 の倍数の位置から読む (窓の手前の最大 31 個はマスクされるが読まれる) ぶん。デコード型の
  カーネルは窓の中だけを読む。
- 返すのを「次に足す前」にしたのは、検証の巻き戻し (`truncate`) が最後のパスの中に収まるから: 足す前の長さで決めたページは、巻き戻した後の
  長さの窓も覆う。フォーク (スナップショット) は読める範囲のページを共有し、途中のページは両方のプールで写す (`PageCopy::window`)。窓の側の
  ページが残っていない位置からのフォークと巻き戻しは断る。窓のプールが空なら、全体のプールと同じく残してある系列を捨て、それでも無ければ
  `KvFull`。
- アリーナの大きさ (`Config::kv_window`): 系列 (slots + snapshots) × (reach のページ + 2 + プリフィルの 1 パスのページ + 1)、64 ページ以上、
  KV 全体のページ数以下。1 パスのぶんが要るのは、パスが足した位置を次に足すまで持つから (MoE は 2,048 行で 16 ページ)。
- GPU: 窓つきの層のカーネルには、行ごとのスロットとページ表を窓のアリーナのもの (`MetaBuf::WRows`、`WPages`) に差し替えて渡す。ページ表は
  位置で引く添字を保ち、返したページの所には持っている最初のページを入れる (読まれない)。カーネルは変えていない。層ごとのスロットの幅も
  その層のヘッドの分にした (`Kv::dim(layer)`。全文の層は 1024 で、前は 2048 の幅に置いていた)。
- CPU 参照は全層を 1 つのアリーナに持つ (`QwenOps::windowed_kv` が false)。`OPOKAY_KV_WINDOW=0` (`QwenGpu::window_kv = false`) で GPU も前の配置。
- `--kv-tokens` の既定を GPU のメモリに収める計算 (8.114 の `fit_kv`) は、窓のアリーナを別に数える (`Model::kv_bytes` が `KvBytes` を返す)。

**メモリ** (f16、計算値)

| | 前 (トークンあたり) | 今: 全文の層 (トークンあたり) | 今: 窓のアリーナ (系列あたり、固定) |
|---|---|---|---|
| 26B-A4B (局所 25 層、全文 5 層) | 240 KB | 20 KB | 28 ページ、0.73 GB |
| E4B (KV を持つ 24 層: 局所 20、全文 4) | 96 KB | 16 KB | 12 ページ、0.06 GB (最小の 64 ページで 0.34 GB) |
| 31B (局所 50 層、全文 10 層) | 960 KB | 80 KB | 16 ページ、1.68 GB |

26B-A4B の `chat` の既定 (32,768 トークン、4 + 4 系列) は 8.05 → 6.5 GB。`review --parallel 3` (3 + 1 系列) は固定 2.9 GB と、文書のトークンあたり 20 KB。
31B は系列を減らさないと固定のぶんが大きい (既定の 8 系列で 13.4 GB)。

**一致**

- perplexity (HISTORY.md を窓 4,096、3 チャンク、`--pass 1024`): 26B-A4B 169.2963、E4B 16.3902 で、変更の前後で全桁が同じ。
- greedy の `chat --file` (約 2.08 万トークンの文書に質問、300 トークン): 26B-A4B (1,313 バイト) と E4B (1,207 バイト) の出力が変更前とバイト単位で同じ。
  `--slots 1 --snapshots 0` (文書が窓のアリーナより長くなり、ページが使い回される) でも同じ。
- `qwen_vs_cpu` に `window_arena_matches_the_whole_context` を足した: アリーナより数ページ長い系列で、パスに分けたプリフィル、スナップショット、
  検証と巻き戻し、スナップショットからのもう 1 系列を通し、`window_kv` を切ったモデルと logits のビットが同じ (E4B 9,010 トークン、26B-A4B 11,570 トークン)。
  ほかの 15 本は 0.8B と E4B で通る。`opokay-core` の `kv` に、返すページ、フォークの共有、窓のプールが尽きたときのテスト 3 本。

**速さ** (26B-A4B、`qwen_timing`、1 回ずつ)

| トークン | プリフィル (tok/s) | デコード (ms/トークン) |
|---|---|---|
| 10,000 (前 / 今) | 628.2 / 622.8 | 46.6 / 46.4 |
| 30,000 (前 / 今) | 475.4 / 469.3 | 54.8 / 54.4 |
| 60,000 (今) | 344.4 | 66.4 |

速さは変わらない (差は 1% 以内で、測り直すと入れ替わる)。E4B の 10,000 は 1,158.1 / 1,149.9 tok/s、52.6 / 51.8 ms。
`chat --kv-tokens 131072` は、前は読み込みで落ち (`BufferAsyncError`)、今は動く。`chat --kv-tokens 65536 --file` に 46,884 トークンの文書
(HISTORY.md の先頭 1,500 行) を渡すと、プリフィル 393.2 tok/s、生成 16.1 tok/s。

**review での効き** (26B-A4B、公開の PDF 3 件 = 2.5 万、4.9 万、6.4 万トークン、`--temp 0`、全体の壁時計、1 回ずつ)

| 設定 | 全体 | 呼び出し | プロンプト / 出力のトークン |
|---|---|---|---|
| 前のバイナリ、`--kv-tokens 32768 --part-tokens 24000`、1 件ずつ (`scripts/docs.sh` の設定) | 899 秒 | 11 (部分 8、全体 3) | 155,947 / 13,629 |
| 今、`--part-tokens 24000 --parallel 3` (KV は 93,184 トークンに決まる) | 700 秒 (-22%) | 同じ | 同じ |
| 今、既定 (`--part-tokens auto`: 6.4 万トークンまで 1 回で読む)、1 件ずつ | 825 秒 | 8 (全体 3、部分 5) | 150,425 / 10,808 |
| 今、既定、`--parallel 3` (KV は 168,960 トークン) | 663 秒 (-26%) | 同じ | 同じ |

- 並べた実行の出力は 1 件ずつの出力とバイト単位で同じ (3 件とも、どちらの分け方でも)。
- 2.5 万と 4.9 万トークンの文書は 1 回のプロンプトで読めた (4.9 万のプロンプトでプリフィル 377 tok/s、生成 16.6 tok/s)。6.4 万の 1 件は
  `auto` の境 (64,000) をわずかに超えて 16,000 ずつの 5 部分になった。
- 1 回で読むと出力の字数も変わる (3 件で 16,058 → 20,064 バイト)。中身の良し悪しは読んでいない。
- `scripts/docs.sh` の gemma4-26b の設定 (`--kv-tokens 32768`、review は `--part-tokens 24000`、1 件ずつ) は変えていない (既にある出力と分け方が
  変わるので、切り替えるかはユーザーの判断)。

**残り**: 窓のアリーナは系列あたりプリフィルの 1 パスぶん (MoE で 16 ページ) を次に足すまで持つ。巻き戻しの無いパスの直後に返せば、26B-A4B で
系列あたり 0.73 → 0.31 GB (と全体で 1 パスぶん 0.42 GB) になる (計算値、作っていない)。スナップショットも 1 系列ぶんに数えている。

### 8.138 プリフィルの残り 3 件 (8.112) を試す: 効いたのは丸めの共有だけ (2026-12-21)

8.112 が「未実施」とした 3 件 (attention の効率、小さな演算の融合、エキスパートの行列積) を、26B-A4B の 10,000 トークン (2,048 行のパス 5 つ、
約 16.0 秒、622〜628 tok/s) で順に試した。8.112 の「2 倍の効率にできれば」という見積もりに届く手は見つからなかった。

**取り直したプロファイル** (`OPOKAY_PROFILE=2 --sync-chunks`、合計 16.47 秒): attention 24.5% (`qw_attn_coop_d512` 2.61 秒、1 回 104 ms。窓つき 1.43 秒、
1 回 11.4 ms)、エキスパート 31.4% (gate/up の大きいタイル 2.14 秒、小さいタイル 1.26、down 1.12 と 0.64)、密な行列積 28.5%、小さな演算 14%
(`xquante1_32` 0.56 秒、`moe_combine` 0.40、`gm_prep_kvh` 0.31、`xquant1` 0.31、`gemma_tail` 0.28、`add_norm_sg` 0.18、`norm2` 0.14、ルーター 0.11)。

**1. 同じ入力の積で丸めを共有 (採用)**: Qwen4 だけが使っていた `QwenOps::matmul_many` (8.126) を、Qwen3.5 の `qkv` / `z` / `ba` と `q` / `k` / `v`、
Gemma 4 の `q` / `k` / `v`、MTP 層の `q` / `k` / `v` にも使う。ビットは同じ (9B 7.6337、35B-A3B 6.6227、26B-A4B 169.2963、E4B 16.3902 の perplexity と
greedy の `chat` の出力が前後で同じ)。プリフィル (tok/s、交互に 2 回ずつ、前 → 後):

| | 前 | 後 |
|---|---|---|
| E4B 4,096 | 1,200.4 / 1,205.6 | 1,219.4 / 1,216.5 (+1.2%) |
| 35B-A3B 4,096 | 655.9 / 659.3 | 672.7 / 663.4 (+1.6%) |
| 9B 4,096 | 379.1 / 379.3 | 379.4 / 378.4 |
| 26B-A4B 10,000 | 621.8 / 608.1 | 617.3 / 613.2 |

9B と 26B-A4B は差が出ない (`xquant1` は 26B-A4B で 1 回 0.68 ms、層あたり 1 回ぶん減るだけ)。

**2. attention (採用なし)**: `RADV_DEBUG=shaders,shaderstats` で `qw_attn_coop` を見た。

- wave32 で、ヘッド 256 のカーネルは VGPR 160 本 (SIMD あたり 6 wave)、ヘッド 512 は 224 本 (4 wave)。退避 (spill) は 0。
- Q と K の行列 1 枚の読み込みは `buffer_load_b128` 2 本にまとまっている (Mesa 25.2.8 の出す命令で確かめた。Mesa は行列の読み込みを要素ごとの
  16 ビットの読み込みに展開し、列の向きに読むものには 16 バイトの位置合わせを付けるので、隣どうしがまとまると見る)。積 4 つに読み込み 8 本で、
  スコアの側はこれ以上詰まらない。
- V (転置で読む) は行列 1 枚が 16 ビットの読み込み 16 本で、番地の計算も 1 本ずつ付く。ただし 8.48 の計測では V を転置せずに読んでも
  3.5% しか縮まないので、本数が律速ではない。
- **読み込みを 1 つ先の積の前に出す** (次のチャンクの行列を読んでから今のチャンクの積を行い、待ちを積と重ねる) を試した。V だけ: ヘッド 512 が
  1 回 98.3 → 104.3 ms、ヘッド 256 が 11.29 → 12.11 ms と遅くなる。Q と K だけ: 99.3〜99.7 ms (変わらない) と 12.07〜12.09 ms (遅い)。
  行列 2〜4 枚ぶんのレジスタが増えるほうが効く。戻した。
- 8.48 の内訳 (積そのもの約 3 割、読み込み約 3.5 割、softmax とバリアの同期約 3.5 割) のどれも単独では小さく、32 キーごとの同期を減らすには
  S の累積とワークグループのメモリが倍になり、同時に動くワークグループが半分になる。**長い文脈ではここが時間の大半になる** (60,000 トークンの
  プリフィルは 344 tok/s で、ヘッド 512 の全文の層がキー数に比例して伸びる) ので、8.137 で長い文書を 1 回で読めるようになった今、次に測るならここ。

**3. エキスパートの行列積 (採用なし)**: 2,048 行のパスの 16,384 ペアのうち、128 行の大きいタイルに入るのは平均 12,749 (99.6 タイル)、残り 3,635 が
32 行の小さいタイル (平均 170.9 個、120〜297、埋まり 66%) に入る (`moe_tiles_gemm` の表を読み出して数えた、120 層・パス)。

- gate/up は大きいタイルが 1 タイル 142 µs (1 行 1.11 µs = 3.6 T MAC/s)、小さいタイルが 1 個 49 µs (埋まった行あたり 2.3 µs)。大きいタイルの
  速さは密な行列積 (`gemmglu2_8_q4` 4224x2816 が 3.5 T MAC/s、`gemmint1_8_q4` 4096x2816 が 3.6 T MAC/s) と同じで、差は端数のタイルにある。
- **64 行のタイル** (端数が 64 以上のエキスパートは、レーンあたり 8 行のカーネルで 64 行を先に取る) を作った。perplexity は同じ (169.2963)。
  プロファイルでは gate/up の小さいタイル 8.42 → 5.82 ms + 64 行のタイル 2.02 ms、down 4.25 → 3.11 + 1.15 ms で、層・パスあたり 0.7 ms
  (全体の約 0.7%) 減るが、壁時計では差が出ない (616.8 / 626.5 対 628.7 / 623.3 tok/s)。表とカーネルの入口が複雑になるだけなので戻した。
- 小さいタイルのディスパッチで、表に無いタイルのワークグループ (640 x 22 のうち生きているのは 4 分の 1) がすぐ戻るぶんは、上限を 256 に絞っても
  5.82 → 5.75 ms と、ほぼ無い。

**やっていないこと** (どれも全体の 1% 前後の見積もりで、作っていない):
- `xquante1_32` (1 回 3.76 ms) は 2,048 行の f32 を 8 回ずつ読んで丸める。先に 1 回丸めて int8 の行を集める形にすれば読む量が約 4 割になる。
- rmsnorm と丸めの融合 (`gemma_tail`、`add_norm_sg` の出力を次の積の int8 の面まで作る。8.106 の見積もりと同じ)。
- 整数の行列積そのものは 3.5〜3.6 T MAC/s (int8 の内積の上限の約 43%) で頭打ちで、8.107 の後に詰める所は見つけていない。

### 8.139 LLM-jp-4.2-8b-thinking を動かす (2026-12-26)

llm-jp/llm-jp-4.2-8b-thinking-GGUF の Q4_K_M (5.50 GB)。`general.architecture` は `llama` (32 層、hidden 4096、32 / 8 ヘッド、FFN 14336、θ 500000、scaling なし、語彙 196,608) で、層と重みのコードは変えていない。足したのはトークナイザとチャット形式。

- **トークナイザ** (Unigram、byte fallback): `tokenizer.json` と GGUF (`tokenizer.ggml.model` = `t5`) の両方から読む。HF の `tokenizers` と、乱数の文字列 4 万件とリポジトリのファイル (計 558 万トークン) で不一致 0 (`tests/golden/fuzz_tokenizer_llmjp4.py`)。golden 34 件は復号も一致 (`gen_tokenizer_llmjp4.py`)。
  GGUF ではバイトと制御のトークンのスコアが `tokenizer.json` (0) と違う (制御は -1000) ので、バイトのトークンは 0 に戻す。
  HF に合わせたので、文中の文字どおりの `<0x41>` は `A` のトークンになる。
- **llama.cpp との違い**: llama.cpp-new は語彙にない文字を `<|unk|>` にする。**改行も語彙にない**ので、llama.cpp では改行がすべて `<|unk|>` になる (`/tokenize` で確かめた)。HF と opokay は `<0x0A>`。
- **チャット** (`Format::Harmony`): jinja2 の描画と 11 会話で一字一句同じ (`gen_chat_llmjp4.py`)。BOS は付けない (公式の cookbook の `add_special_tokens=False` と同じ)。`Effort::High` を足した (前は `high` が「指定なし」と同じ値で、既定が medium のこのモデルでは区別が要る。Qwen の描画は変わらない)。
- **thinking なしの書き出し**: テンプレートに「考えない」がない。8 プロンプト、温度 0、400 トークンまでで、自然に止まった数:

  | 書き出し | 止まった数 |
  |---|---|
  | いきなり `final` を開く | 4 / 8 (答えの後に作り話の会話を続ける) |
  | 空の `analysis` を閉じてから `final` (採用) | 7 / 8 (残り 1 つはコードの説明が長い) |
  | `Reasoning: low` で普通に考えさせる | 8 / 8 (考える分 20〜88 トークン) |

- **分布** (`qwen_kld`、窓 512、4 窓、改行を除いた文、基準は llama.cpp-new の CPU):

  | | 英語 KLD | 英語トップ 1 | 日本語 KLD | 日本語トップ 1 | 日本語 ln(PPL 比) |
  |---|---|---|---|---|---|
  | opokay GPU 既定 | 0.0046 | 98.0% | 0.0050 | 95.4% | -0.011 |
  | opokay GPU f32 | 0.0042 | 97.4% | 0.0045 | 95.0% | -0.014 |
  | llama.cpp Vulkan | 0.0045 | 97.3% | 0.0046 | 95.0% | -0.011 |

  初めは日本語が 0.020 と出た。**`qwen_kld` の誤り**で、llama-perplexity は BOS のあるモデルで各窓の先頭を BOS に置き換えるのに、していなかった (8.135 の Qwen4 と 9B は BOS がないので影響しない)。直した。
- **GPU 対 CPU** (`qwen_vs_cpu`、474 秒): 失敗 0。MTP の 3 件は MTP 層がないので中で skip。greedy 16 / 16、`two_stage_head_keeps_the_top` も通る (8.131 の Llama-3.1-8B では落ちた)。
- **greedy** (6 プロンプト、medium、200 トークン、同じトークン列): 既定と `--exact-head` は 6 / 6 同じ。llama.cpp (Vulkan) とは 2 / 6 で、分かれた 4 つは 1 位と 2 位の対数確率の差が 0.003〜0.053 の所。
- **速さ** (780M、tok/s。opokay は `qwen_timing`、llama.cpp は `llama-bench`):

  | | 512 | 4,096 | 12,288 | デコード |
  |---|---|---|---|---|
  | opokay | 367 | 258 | 150 | 13.7 (512 の文脈の後) |
  | llama.cpp Vulkan | 299 | 282 | 241 | 14.3 (64 トークンまで) |

  **長いプリフィルは llama.cpp より遅い** (12k で 0.62 倍)。全 32 層が全文の attention なので、Qwen3.5 (4 層に 1 層) より attention の比重が大きいためと見るが、内訳は測っていない。
- **残り**: 長いプリフィル。ツール呼び出し、eagle3 の投機。HF のディレクトリからのモデルの読み込みと、HF の f32 との照合 (safetensors 17.2 GB は取っていない)。worker の `delta` は thinking ありのとき Harmony の印がそのまま入る (`done` では分かれている)。

### 8.140 ヘッド 64 と 128、ゲートなしの attention も行列コアで (2026-12-26)

8.139 の残り「長いプリフィルが llama.cpp より遅い」の内訳。LLM-jp-4.2-8b の 12,288 トークン (`OPOKAY_PROFILE=2`、`--sync-chunks`) で、attention が 81.2 秒のうち 50.8 秒 (62.5%)。
使っていたのは行ごとのカーネル (`qw_attention_g4_d128_r4_sg_kvh`) で、行列コアのもの (8.33 の `attn_coop`) は選ぶ側 (`AttentionCase::plan`) がヘッド 256 とゲートつきに限っていた。カーネルの生成はもともとヘッドの大きさについて一般で、ゲートなしも Gemma 4 で使っているので、選ぶ条件に 64 と 128、ゲートなしを足しただけ (シェーダは変えていない)。

プリフィル (tok/s、前は `OPOKAY_ATTN_COOP=0` か変更前):

| | 24 | 64 | 512 | 4,096 | 12,288 |
|---|---|---|---|---|---|
| LLM-jp-4.2-8b Q4_K_M、前 | 142 | 295 | 367 | 258 | 150 |
| 後 | 142 | 301 | 386 | 339 | 259 |
| llama.cpp Vulkan | — | — | 299 | 282 | 241 |
| Llama-3.2-1B (Q8)、前 → 後 | 553 → 558 | 1,223 → 1,250 | — | 1,169 → 1,817 | — |
| Qwen2.5-0.5B (Q8)、前 → 後 | 835 → 836 | 1,802 → 1,895 | — | 2,311 → 3,441 | — |

12k の attention は 50.8 → 16.8 秒。残りは FFN の行列積 (gate / up が 14.2 秒) が大きい。

- **分布** (`qwen_kld`、基準は llama.cpp-new の CPU、各 2 窓): 日本語 (窓 2,048) の KLD は前 0.0054、後 0.0055。英語 (窓 1,024) は前 0.0348、後 0.0341、llama.cpp の Vulkan 0.0293 (中央値はどれも 0.002 前後で、少数の外れ値が平均を上げている)。
- **`qwen_vs_cpu`**: LLM-jp-4.2-8b は失敗 0 (MTP と窓のアリーナは対象外で skip)。Llama-3.2-1B は 13 / 16、Qwen2.5-0.5B は 12 / 16。落ちるのは MTP の 3 件 (HF のディレクトリに `mtp.*` がない、8.117 と同じ) と、0.5B の `two_stage_head_keeps_the_top` (hidden 896 が 256 の倍数でない。前のカーネルでも同じ)。
  `coop_attention_matches_the_other_kernels` の行の相対誤差の中央値は、3 つとも層を通して 2e-2 以下。
- Metal の MSL のカーネルは前と同じ条件のまま (Apple では変わらない)。

### 8.141 EAGLE-3 の投機: LLM-jp-4.2-8b のデコードが 1.5〜2 倍 (2026-12-26)

公式のドラフト `llm-jp/llm-jp-4.2-8b-thinking-eagle3` (981 MB、BF16、重みは 4.1 用と同じ) を `--mtp DIR` で読めるようにした。

- **形**: Llama の層 1 つ。入力は本体の第 2、16、29 層の**入力** `h` を `fc` (12288 → 4096) で混ぜた `g` と、次のトークンの埋め込み (本体の表)。q / k / v は `[norm(e); norm(g)]` (幅 8192) を読み、残差は norm 前の `g`。
  2 個目からの下書きは、自分の出力 (最後の norm の前) を次の `g` にする。語彙は 48,000 で、`d2t` (行番号からの差分) で本体の番号に直す。RoPE は YaRN (8 倍、cos と sin に 1.208 倍)。
  設定ファイルに層の番号はなく、llama.cpp と vLLM の既定 (`2, n / 2, n - 3`) を使う。
- **実装** (`model/eagle3.rs`): `g` は本体のパスの中で作るので、ラウンドの間に運ぶものは MTP と同じ幅 4096 の 1 枚で、`spec_rounds`、受理、エンジンはそのまま。幅 8192 の q / k / v は列で 2 つに割る (MTP の `fc` と同じ)。
  YaRN の倍率は q に 2 乗を掛け、周波数はストアにドラフトの層だけの表を持つ。シェーダは足していない。
- **受理率の照合** (同じトークン列、thinking あり、greedy、160 トークン): 読み方を間違えても出力は正しいまま受理率だけが落ちるので、llama.cpp-new の `draft-eagle3` と比べた (変換器は LLM-jp のトークナイザを読めないので、語彙は公式の GGUF から写した)。

  | | 東京 | Python (英語) | 四季 | TCP / UDP |
  |---|---|---|---|---|
  | opokay、1 個 | 65% | 74% | 67% | 62% |
  | llama.cpp、1 個 | 65% | 74% | 67% | 62% |
  | opokay、3 個 | 43% | 56% | 42% | 39% |
  | llama.cpp、3 個 | 43% | 56% | 43% | 39% |

- **速さ** (780M、greedy、tok/s。opokay は `qwen_spec`、2 段の出力):

  | | 東京 | Python (英語) | 四季 | TCP / UDP |
  |---|---|---|---|---|
  | 投機なし | 15.6 | 15.4 | 15.4 | 15.4 |
  | Q8 のドラフト、2 個 | 26.2 | 29.1 | 25.9 | 23.9 |
  | Q4_K のドラフト (`--mtp-q4k`)、2 個 | 28.3 | 30.9 | 27.2 | 25.7 |
  | Q4_K、3 個 | 30.1 | 33.3 | 27.8 | — |
  | llama.cpp Vulkan、投機なし | 14.1 | 14.1 | 14.1 | 14.1 |
  | llama.cpp Vulkan、3 個 (Q8) | 18.6 | 21.8 | 18.6 | 17.7 |

  (「—」は計測の時間切れで取っていない。llama.cpp の 2 個も測っていない。)
- **Q4_K のほうが速い** (8.29 の 9B の MTP では 0〜6%): 受理率はほぼ同じで、下書き 1 つのコストの見積もりが 0.15 → 0.10 ステップ。読み込みは 4 秒ほど長い。既定は Q8 のまま。
- **`chat` の既定のサンプリング** (thinking、300 トークンまで、seed 1 と 2): 四季は Q8 で 23.3 / 23.1、Q4_K で 26.0 / 25.0。日本語のコードの依頼は 26.1 / 24.8 と 30.7 / 30.8 (投機なしは seed 1 で 15.8 と 15.5)。
- **長い文脈** (12,571 トークン、greedy、Q4_K): デコード 10.9 → 18.5、プリフィル 252 → 244 tok/s (プロンプトの全行でもドラフトの層を流す分)。
- **`serve`** (Q4_K、greedy、`--slots 3`): 1 本で 15.1 → 23.1、3 本の合計で 39.5 → 46.5 tok/s (どちらもプリフィル込み)。返答は投機なしと 4 / 4 同じ。
- **テスト**: `qwen_vs_cpu` の投機の 3 件を `OPOKAY_MTP` で動かせるようにした。LLM-jp で 3 / 3 (下書きの logits の GPU 対 CPU 4.4e-3、投機の greedy は GPU も CPU も普通の greedy と同じ、下書きの的中 63%)。Qwen3.5-0.8B は 16 / 16。
- **残り**: ほかの EAGLE-3 (`norm_before_residual`、`norm_before_fc`、自前の埋め込みを持つもの) は断るか読めない。本体が Llama の形のものだけで、4.1 の 33B と 32B-A3B のドラフトは試していない。

### 8.142 EAGLE-3 のドラフトは Q4_K を既定に (2026-12-26)

8.141 で Q4_K のほうが測ったどの場合も速く、受理率もほぼ同じだったので、GPU では EAGLE-3 のドラフトを読み込み時に Q4_K にするのを既定にした (ユーザーの決定)。Q8 に戻すのは `--mtp-q8` (足したオプション、`--mtp-q4k` とは一緒に使えない)。
MTP 層の既定は Q8 のまま (8.29)、`--cpu` でも変換しない。見分けるのはテンソルの名前 (`opokay_model::is_eagle3`)。
`chat` (LLM-jp-4.2-8b、thinking、300 トークン、seed 1、コードの依頼): 既定 30.8、`--mtp-q8` 26.1、`--mtp-q4k` 30.8 tok/s。9B の MTP は下書きのコスト 0.22 ステップの Q8 のまま。

### 8.143 `opokay-gpu/src/qwen` の組み替え (2026-12-26)

`crates/opokay-gpu/src/qwen` を凝集度と結合度の観点で見直し、出力を変えずに組み替えた。ブランチ `refactor-qwen-gpu`。

- 先に `examples/gpu_bits` を足した。まとめたプリフィル、分けたプリフィル、デコード、2 系列のパス、検証と巻き戻し、スナップショットからの
  再開、ドラフトの投機の logits を、ビットのダイジェストで出す。同じバイナリでは 2 回とも同じ値になる。
- 先読みのカーネル: `layer_kernels` に Qwen4 の `Q4*` が 1 つもなく、最初のパスとデコードの初回でコンパイルしていた。Qwen2 と Llama は
  ゲートつきとして計画していた (780M で確かめた Llama-3.2-1B では、選ばれるカーネルは直す前と同じ)。計画 (`AttentionPlan`) が自分の
  カーネルを答える形にした。
- 状態: Qwen4 の状態の大きさと複写を `Q4Store` に、DeltaNet の分を `QwenStore` に移した。スロットの複写に使うバッファは DeltaNet の状態の
  大きさで確保していて、ほかの複写がそれより小さいことを確かめていなかった。使う大きさの最大で確保し、複写のたびに確かめる。
- attention: 計画からカーネルへの分岐を `Prefill::run` に、キーの分割を `KeySplit` にまとめた。分割の規則 (ホストの `split_keys` と WGSL の
  `row_span`) は `key_split.rs` に並べた。`row_span` は 4 つのシェーダに書き写してあり、タイルのカーネルのものは呼ばれていなかったので消した。
- パスごとの値は `PassState`、RoPE の表は `RopeTable` と `QwenStore::rope_for`、`indexed_attention` は 3 段階の関数に分けた。
- ファイル: `store.rs`、`gemma.rs`、`shaders_gemma.rs` に分け、`gpu.rs` は 1,071 行から 586 行になった (分けた時点)。
- トレイト: `gated_attention` と `indexed_attention` の q / k / v と norm を `Qkv` にまとめた。ゲートの有無は q の幅からの推定をやめ、
  `Config::gated_attention` で決める (幅は assert で確かめる)。

確かめたこと (780M):

- `gpu_bits` が 12 構成で変更前と全部同じ: Qwen3.5-0.8B (MTP つき、KV f32、行列コアなし)、Llama-3.2-1B と Qwen4 の極小モデル (それぞれ KV f16 と f32)、
  Qwen2.5-0.5B、Gemma 4 E4B (KV f16、f32、`OPOKAY_KV_WINDOW=0`)、LLM-jp-4.2-8b と EAGLE-3。
- 9B (Q4_K_S) の速さは交互に 3 回ずつで同じ: プリフィル 512 が 374〜377 → 376〜378 tok/s、デコードはどちらも 14.7〜14.8 tok/s。
- Mac では動かしていない。Metal だけが通る経路 (`msl::attn`、`msl::decode`) は、呼び方を移しただけだが未確認。

### 8.144 `opokay-gpu/src/dev/wgpu` の組み替え (2026-12-26)

8.143 に続き、wgpu のデバイス層を出力を変えずに組み替えた。ブランチ `refactor-wgpu-dev` (`refactor-qwen-gpu` の上)。

- 計測 (`OPOKAY_PROFILE=2`): タイムスタンプのクエリの確保、割り当て、読み戻しを `timestamps.rs` の `Timestamps` に移した。名前ごとの集計と表は
  `profile.rs` の `KernelTotals` 1 つにし、Metal の経路も同じものを使う (Metal の見出しは `metal kernels, each dispatch alone` に変わる)。
- `dispatch`: bind group のキャッシュを `bind_groups.rs` に、ディスパッチごとのスカラーの渡し方を `Scalars` に分けた。`Scalars` は native
  (push constants) と web (uniform のリング) に同じ名前で 1 つずつある。
- プラットフォームの違いは `native.rs` と `web.rs` に同じ名前で置き、`mod.rs` は一方を 1 度だけ選ぶ。`mod.rs` の `cfg` は 31 から 9 になった。
- 読み戻しの前半 (`stage_read`) と重みのバッファの作成を共通にした。スカラーの宣言の文字列は定数 1 つにし、別の書き方のカーネルは
  どの環境でもコンパイル時に止まる (これまでは web だけで壊れた)。アダプタの検出は `adapter.rs`。

確かめたこと (780M): `gpu_bits` が 12 構成で変更前と全部同じ。`OPOKAY_PROFILE=2` のカーネルの名前と回数が同じ (0.8B、44 種)。9B (Q4_K_S) の
プリフィル 512 は 377 → 377〜378 tok/s、デコードは 14.7〜14.8 → 14.6〜14.7 tok/s (交互に 3 回)。0.8B の記録の時間は 1.19〜1.22 → 1.16〜1.22 ms/トークン (交互に 5 回)。
macOS と wasm32 は型検査だけで、動かしていない。

### 8.145 `opokay-model/src/model` の組み替えと、KV が満杯のときの不具合 2 件 (2026-12-26)

8.143、8.144 に続き、モデル層を見直した。ブランチ `refactor-model`。

**直した不具合**: KV のアリーナがスナップショットで埋まっているとき、場所を譲らせていたのは本体のパスと `snapshot` だけだった。

- `Model::resume`: スナップショットから続けるのに 1 ページ要ると、ほかに捨てられるものがあっても `KV cache is full` で要求が失敗した。
  いまは古いものから捨て、それでも足りなければそのスナップショット自身を系列にする。
- MTP などのドラフト: ページの境目を越えて下書きするときに同じエラーになり、エンジンでは生成中の系列がすべて終わる経路だった。

どちらも先にテストで再現した (`resume_makes_room_in_a_full_arena`、`drafting_makes_room_in_a_full_arena`)。場所を空けるのは
`SeqPool::with_room` の 1 か所になり、アリーナは `SeqPool` の外から触れない。

**組み替え** (出力は変わらない):

- ドラフトヘッド 3 種 (MTP、Qwen4 の MTP、EAGLE-3) を `DraftHead` 1 つに (`draft.rs`、`mtp.rs`)。`new_store` は `StoreSpec` を受け取り、
  EAGLE-3 の RoPE はモデルの設定でなくそこに入る。
- `Model::pass` を、パスの開始、モデルごとの層 (`qwen35.rs`、`gemma.rs`、`qwen4.rs`)、`finish_pass` に分けた。
- 1 トークンで読むバイト数は層が答える (`layer.rs` の `Read`)。読み込みの重複 (層の名前の接頭辞、エキスパート) を 1 つにし、EAGLE-3 の
  `config.json` の解釈を `HeadConfig::parse` に分けた。`model.rs` は 1,438 行から 972 行。

確かめたこと (780M): `gpu_bits` (下書きの費用の値も出すようにした) が小さい 12 構成と、Gemma 4 26B-A4B、Qwen3.5-35B-A3B、Qwen4-35B-A3B (MTP つき) で
変更前と全部同じ。CPU の `bits` も 0.8B と Qwen2.5-0.5B で同じ。9B (Q4_K_S) のプリフィル 512 は 377〜378 → 376〜378 tok/s、デコードは 14.7〜14.8 のまま
(交互に 3 回)。Mac では動かしていない。
