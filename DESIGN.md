# opokay 設計書

Qwen3.5 / Qwen3.8 (アーキテクチャ `qwen35`: Gated DeltaNet とゲート付き attention の混成) を、この機械の GPU で
動かす Rust の推論エンジン。PLaMo 3 翻訳サーバ yaxus のエンジン (GGUF の読み込み、量子化した行列積のカーネル、ページ式
KV) から始めて、PLaMo の経路は外した。用途は汎用チャットで、端末の対話と OpenAI 互換のサーバを持つ。

- 経緯と計測の一次記録は [HISTORY.md](HISTORY.md) (本文の「HISTORY 8.12」などはその節)。2026-11-20 に yaxen から改名した
  (HISTORY 8.69。8.68 までの記録は旧名)。
- llama.cpp での基準値と GGUF の中身は [docs/llama-cpp-baseline.md](docs/llama-cpp-baseline.md)。
- yaxus の設計と記録は [docs/from-yaxus](docs/from-yaxus) (編集しない)。

## 1. 前提

### 1.1 実行マシン

Ryzen 7 8745H / Radeon 780M (RDNA3、12 CU、RADV、wave64、`KHR_coopmat` あり)、60 GiB の共有メモリ
(GTT 上限 約 31 GiB)、DDR5-5600 2 チャネル。GPU の読み出しの実測上限は 82〜84 GB/s (yaxus 11.27)。デコードは帯域律速で、
速さはほぼ「1 トークンで読むバイト数 ÷ 帯域」で決まる。

特性の実測 (`tests/gpu_probe.rs`、HISTORY 8.36): メモリの読み出し 80 GB/s、書き込み 74 GB/s、f32 の FMA 5.7 TFLOPS、f16 (vec4、
`v_pk_fma_f16`) 6.6 TFLOPS、int8 の内積 (`dot4I8Packed` は 1 命令の `v_dot4_i32_iu8`) 15 TOPS、行列コア (16x16x16、f16 → f32)
14.8 TFLOPS、ワークグループのメモリ 1.9 TB/s (レーンが 128 バイトおきだと 0.26 TB/s)、空のディスパッチ 1.4 µs。
int8 の内積の速さはオペランドのレジスタで変わる (`dot_rate_shapes`、HISTORY 8.61): 3 つのオペランド (2 つの入力と累積) のうち 2 つが
同じレジスタなら 15.7〜15.8 TOPS (1 命令 2.03 サイクル)。3 つとも別のレジスタでは、2 つ目の入力と累積のレジスタの番号の差が 4 の
倍数のとき 11.5 TOPS (2.78 サイクル)、奇数で 14.0、4 で割って 2 余るとき 15.7 で、1 つ目の入力のレジスタが前の内積と変わるたびに
約 0.25 サイクルかかる (毎回変わり差も悪いと 7.9 TOPS)。値、ループの長さ、累積の本数、クロックは関係しない。レジスタは
コンパイラ (ACO) が決め、WGSL からは指定できない。

AMD の資料にある 780M の値 (出典とリンクは `docs/rdna3_radeon780m_references.md` の 8 節。測ったものではない): LDS は WGP ごとに
128 KiB (64 バンク、1 つのワークグループは 64 kB まで)、L2 2 MiB、Graphics L1 256 KiB、L0 のベクトル / スカラのキャッシュ 32 / 16 KiB、
VGPR ファイル 512 KiB。wave は VGPR 256 本と SGPR 106 本まで、SIMD あたりの wave の枠は 16。wave64 は 1 命令を 2 サイクルで実行し、
2 命令の同時発行 (VOPD、f32 の FMA や加減乗など) は wave32 だけ。ワークグループは 1 つの WGP にまとめて割り当てられる。待ちの
カウンタは、バッファの読み込みが VMcnt、LDS とスカラの読み込みが LGKMcnt を共有する。int8 の理論上の演算数は 1 クロック・1 CU
あたり 512 (4 bit は 1,024 だが Vulkan / WGSL から出せない)。行列コアの命令 (WMMA) は内部で内積の命令を使うので、int8 では
`dot4I8Packed` と同じ上限になる (実測も 13.9 対 15.1 TOPS、HISTORY 8.46)。推定 (資料に 780M の値が無く、RX 7900 XTX の値から
割り出したもの): SIMD は 24、SIMD あたりの VGPR は 1,024 で、wave64 で VGPR 128 本のシェーダなら SIMD あたり 4 wave。Mesa の
ACO (25.2.8 の `aco_ir.cpp`) も同じ値を使う: wave64 で SIMD あたり 512 本分、割り当ては 8 本刻み、1 wave は 128 本まで、CU あたり
2 SIMD、LDS は CU あたり 64 KiB。GPU のクロックは 27B の 4,096 トークンのプリフィルの間 2,600 MHz のまま (53〜56 W、75 度、
HISTORY 8.60)。計測は同じコードでも時間帯で 1 割動くことがあったので、比べるときは同じセッションで交互に測る。

Mac (Apple M2、GPU 10 コア、ユニファイドメモリ 16 GB) でも動く (HISTORY 8.77)。macOS では wgpu の Metal が既定で、
`OPOKAY_DEVICE=metal` で wgpu を通さない Metal。Metal から使えるのは推奨の作業領域 (約 3 分の 2) までなので、載るのは 9B まで。
0.8B で GPU のカーネルテスト、CPU との一致 (`qwen_vs_cpu`)、投機ありと無しの greedy の一致を確かめた。DeltaNet の状態の更新はヘッドを 4 つのワークグループに分ける (デコード 7%、プリフィル 10〜17% 速い、HISTORY 8.78)。整数の内積の命令が無いので
行列積は f32 (yaxus の Apple 向けのカーネル)。17 行以上のパスの行列積は 8x8 の simdgroup 行列の MSL のカーネル (`msl::gemm`) で、
重みと活性を half に丸めたタイルを掛けて f32 で足す (llama.cpp と同じ。f32 のタイルより 11% 速い、`--gemm coop` で f32、
HISTORY 8.97)。f16 のタイルのときはパスの残りの行もタイルに通す (行の値がパスの組み方によらない)。gate / up を積み重ねた
行列 (GLU) では、タイルの各 simdgroup が gate の 16 行とその up の 16 行を持ち、`act(gate) * up` を書く (SiLU と GELU、
`AppleTuning::gemm_glu`、E4B のプリフィルで 1〜3%、HISTORY 8.99)。2 段の出力の候補 512 個の正確な logits は、
gemv2 のスカラーのカーネルで重みの行を id で引いて GPU で計算する (`Gemv2Gather`、`QwenOps::candidate_logits`。正確な出力行列と
ビット単位で同じ値、E4B のデコードで 1 トークン約 2 ms 速い、HISTORY 8.100)。16 行までのパスは `msl::gemv2`
で、行の値はパスの行数によらずビット単位で同じ。Q4_0 は専用の計算 (ブロックごとに `s (Σ q x - 8 Σ x)`、3 行までスカラー、
4 行から同じ順の行列) で、1 行の読み出しが Q8_0 と同じ 85〜90 GB/s (HISTORY 8.97)。16x16 の行列コアが無いので、17 行以上の
パスの attention は Metal の 8x8 の simdgroup 行列で MSL のカーネル (`qw_attn_msl_*`、0.8B の 16,384 トークンのプリフィルが
行ごとのカーネルの約 2 倍、HISTORY 8.92、8.93。Gemma 4 の窓つきの層とヘッド 512 の全文の層も、HISTORY 8.97)。
gemv2 の GLU も `act(gate) * up` を書く (SiLU と GELU。E4B のデコードの GELU は別の `gelu_glu` をやめた、HISTORY 8.110)。
Gemma 4 の密な層の MLP の終わりと層の終わり (`x = (x + rmsnorm(d, w)) * scale`、続けて次の層の入力の norm) は
`GemmaOps::add_normed_scaled` で、Apple の GPU では 1 つの MSL のカーネル (`add_norm_scale_msl`。rmsnorm、add、scale、rmsnorm の
4 つと同じ演算を同じ順で行い、ビット単位で同じ。1 層 6 回のディスパッチが 2 回、HISTORY 8.110)。

### 1.2 モデル

| | 0.8B / 2B / 4B / 9B (Qwen3.5、`config.json` と GGUF のメタデータ) | 27B (Qwen3.8) |
|---|---|---|
| 層 | 24 / 24 / 32 / 32 (4 層ごとに full attention) | 64 (DeltaNet 48、full attention 16) |
| hidden / FFN | 1024 / 3584、2048 / 6144、2560 / 9216、4096 / 12288 | 5120 / 17408 |
| full attention | q 8 / 8 / 16 / 16 ヘッド、KV 2 / 2 / 4 / 4、head_dim 256 | q 24、KV 4、head_dim 256 |
| DeltaNet | K 16 ヘッド、V 16 / 16 / 32 / 32、ヘッド次元 128 | K 16、V 48、ヘッド次元 128 |
| 語彙 | 248,320 (0.8B、2B、4B は出力行列と埋め込みを共有、9B は共有しない) | 248,320 (共有しない) |
| MTP 層 | 1 (HF の safetensors に `mtp.*`) | 1 (GGUF の `blk.64.nextn`) |

- **開発の中心は Qwen3.5-9B の Q4_K_S** (`unsloth/Qwen3.5-9B-GGUF`、imatrix つき、ユーザーの決定。lmstudio の Q4_K_M より
  速く perplexity も低い、HISTORY 8.27)。27B は節目の検証に使う。
- 読めるファイル: HF のチェックポイント (bf16 の safetensors のディレクトリ) と GGUF (F32、F16、BF16、Q4_0、Q4_1、Q5_0、
  Q5_1、Q8_0、Q2_K〜Q6_K、IQ4_XS、IQ3_XXS、IQ3_S、IQ2_S。ほかの IQ 系は読めない)。トークナイザは `tokenizer.json` か GGUF の語彙から作る。
- GGUF の約束事 (llama.cpp の変換器): `block_count` は MTP 層を含む (`nextn_predict_layers` を引く)、`linear_attn.norm` 以外の
  norm の重みに +1 が足してある (読み込みで引く)、`ssm_a` は `-exp(A_log)` 済み、V ヘッドは tiled 順 (HF は grouped 順)。
- **MoE: Qwen3.5-35B-A3B** (GGUF の architecture `qwen35moe`、HISTORY 8.30): 40 層 (DeltaNet 30、full attention 10)、hidden 2048、
  q 16、KV 2、DeltaNet の V 32。FFN の代わりに 256 個のエキスパート (中間 512) から 8 個を選び、共有エキスパート (中間 512) を
  足す。MTP 層は読まない。GGUF からだけ読む。
- **Gemma 4 26B-A4B** (google の QAT Q4_0 GGUF、architecture `gemma4`、HISTORY 8.38、8.39): 30 層 (窓 1024 の局所 attention
  5 層ごとに全文の attention 1 層)、hidden 2816。局所はヘッド次元 256、KV 8、RoPE θ 1e4。全文はヘッド次元 512、KV 2、v は
  k の射影、RoPE θ 1e6 と `rope_freqs`。q/k/v の RMSNorm、スコアのスケール 1、出力のゲートなし、attention の後の RMSNorm。
  FFN は密な GELU の MLP と 128 個から 8 個のエキスパート (中間 704、GELU、エキスパートごとの係数) を並べて足す。層の出力の
  スカラー、埋め込みに `sqrt(2816)`、logits に `30 tanh(x/30)`、出力行列は埋め込み (Q6_K) と共有。トークナイザは
  SentencePiece 風の BPE、チャットは `<|turn>` の形式 (`chat::Format::Gemma4`)。`opokay-model` の `Model` が層を持つ
  (`Mixer::Attn` の `AttnSpec`、`Ffn::Gemma`)。GGUF からだけ読む。
- **Gemma 4 E4B** (google の QAT Q4_0 GGUF、5.15 GB、HISTORY 8.94): 42 層、hidden 2560、q 8、KV 2、窓 512 の局所の層 5 つごとに
  全文の層 (V は K と別)。FFN は密な GELU の MLP だけ (`Ffn::GemmaDense`)。層 24〜41 は K と V を持たず、局所の層は層 22 の、
  全文の層は層 23 の KV を読む (`Gemma4::kv_source`、`GemmaOps::attention_shared`。KV の領域は 24 層分)。層ごとの入力
  (トークンの表 `per_layer_token_embd` の行と、埋め込みの射影を足した 42 x 256 の値) を、各層が MLP の後で
  `x += rmsnorm(proj · (gelu(inp_gate · x) * 入力), post_norm)` と使う (`PerLayerInputs`、`PerLayer`)。表 (Q6_K、2.3 GB) は GPU に
  載せず、パスの行をホストで展開して送る (`Weight::Lookup`。読み込み時に別のスレッドで表のページを読んでおく、HISTORY 8.97)。KV を書かない層 24 以降は logits の要る行だけを通し、プリフィルの
  途中のパスでは飛ばす (HISTORY 8.95)。KV を持つ最後の層 (層 23) も、全行では K と V を書くだけ (`GemmaOps::store_kv`) で、
  attention と MLP は logits の要る行だけ (自分の KV を `attention_shared` で読む。プリフィル 4,096 で 5〜7%、HISTORY 8.99)。チャットは 26B-A4B と同じ形式で、思考なしのときの空の思考チャンネルだけ GGUF の
  テンプレートに従う (E4B は付けない、`Gemma4::empty_thought`)。greedy の出力は llama.cpp と一字一句同じ (6 つのプロンプト)。
  M2 でプリフィル 512 / 4,096 が 542〜552 / 532〜538 tok/s (llama.cpp 531〜537 / 447〜466、HISTORY 8.99)、デコードは 1 トークン 42.1 ms
  (llama.cpp 37.3 ms、HISTORY 8.97)。31B (QAT Q4_0、密、共有なし) も同じ経路で読める (HISTORY 8.113: 埋め込み表の bf16 が 2.8 GB で 1 バッファに載らないので、`Weight::Lookup` で
  ホストから送る。`--kv-tokens` を小さく、デコード 4.1 tok/s、greedy は llama.cpp と 5 つ中 3 つが一字一句同じ、残る 2 つは同点に近い所で分かれ、llama.cpp 自身の CPU と Vulkan の差と同じ大きさ。GPU 対 CPU は f32 の経路で隠れ状態 1e-5、HISTORY 8.115)。12B と E2B は未確認。
- **Qwen2.5** (HF の `model_type: "qwen2"`、HISTORY 8.80。確かめたのは Qwen2.5-0.5B): 24 層、hidden 896、q 14 ヘッド、KV 2、head_dim
  64、FFN 4864、RoPE θ 1e6 (head 全体)、語彙 151,936、出力行列は埋め込みと共有。全層が普通の GQA attention (q / k / v に bias、q / k の norm
  なし、出力のゲートなし) と SwiGLU。norm の重みは `w` そのもの。チャットは ChatML (`Format::Qwen2`、system がなければ既定の system)。
  HF のディレクトリと GGUF (`opokay convert` か llama.cpp の変換器のもの、`qwen2.*`、HISTORY 8.88、8.89) から読む (rope scaling は断る。sliding window は、ディレクトリでは `use_sliding_window` が true なら断り、GGUF では llama.cpp と同じく見ない)。
  pre-tokenizer の正規表現は Qwen3.5 の `[\p{L}\p{M}]+` でなく `\p{L}+` (`tokenizer.json` が名指すもの、GGUF は `pre`)。
- **Llama** (HF の `model_type: "llama"` と GGUF の `llama.*`、HISTORY 8.111): Qwen2 と同じ普通の層 (`Config::is_plain_stack`) で、q / k / v に bias
  も q / k の norm もない。RoPE の `llama3` scaling は、ペアごとの周波数の割り値 (`Family::Llama.rope_factors`、llama.cpp の
  `rope_freqs.weight` と同じもの) で表し、`Config::inv_freq` が CPU と GPU に同じ周波数表を渡す。yarn などの scaling、bias、sliding window は断る。
  llama.cpp の GGUF は q / k の行を GGML の交互の rope のために並べ替えてあるので、読み込みで戻す (`TensorRef::llama_unpermute`)。
  pre-tokenizer は `llama-bpe` (数字は 3 桁まで)、`ignore_merges` あり。チャットは `Format::Llama { knowledge }`: 全メッセージを trim し、
  チェックポイントのテンプレートに `Cutting Knowledge Date` があれば (3.1 以降) 先頭にその日付と今日の日付の system ターンを出す。
  `opokay convert` は HF の Llama を GGUF にする (q / k を llama.cpp の並びに戻す、`llama3` scaling は `rope_freqs.weight`)。
  トークナイザは HF の `tokenizers` と llama.cpp に 46 万件で一致 (HISTORY 8.111)。SentencePiece の GGUF (Llama 2 など) と BOS の自動付与 (生の補完) は未対応。
- **LLM-jp-4.2-8b-thinking** (層は Llama そのもの、scaling なし、語彙 196,608、HISTORY 8.139): 違うのはトークナイザとチャット。
  トークナイザは Unigram (`Kind::Unigram`、`tokenizer.json` か GGUF の `t5`): 追加トークンの間の文ごとに先頭へ `▁` を付け、空白を `▁` にし、スコアの和が最大の切り方を選ぶ。
  語彙にない文字 (改行も) はバイトのトークン。戻すときは、先頭と Harmony の印の直後の空白 1 つを落とす。別の正規化の Unigram は断る。
  チャットは `Format::Harmony` (`Family::Llama.harmony` があるとき。モデルの名乗りと Knowledge cutoff はテンプレートから読む): system の指示は `developer` ターン、前のターンの thinking は出さない、
  effort は low / medium (既定) / high。thinking なしはテンプレートにないので、空の `analysis` を閉じて `final` を開いた所から書かせる。返答は印を残して読み、`analysis` を thinking、ほかを答えにする。
  投機は公式の EAGLE-3 のドラフト (3.3、HISTORY 8.141)。ツール呼び出しは未対応。
- Qwen2.5、Llama、LLM-jp-4 のプリフィルの attention も行列コアのカーネル (`qw_attn_coop`、ヘッド 64 と 128、ゲートなし、HISTORY 8.140)。行列コアがないか KV が f32 なら行ごとのカーネル。
- **Qwen4-35B-A3B** (HF `qwen4_moe`、GGUF `qwen4exp`、HISTORY 8.118): qwen35moe の層 (DeltaNet 30、attention 10、256 エキスパートの MoE) に 4 つ足したもの。残差が 4 本 (hyper-connections: 層ごとに 2 回、
  ブロックの入力は 4 本のゲート付き平均、出力は本ごとの係数で足し戻す。最後の混合器が出力 norm の代わり)、attention は indexer が選んだ群 (4 位置ずつ、上位 512 群と途中の群) だけを見る (QSA、2,048 位置までは通常の attention)、
  層 1 に 3-gram のハッシュ埋め込み (PLE、表は 1.6 億行)、DeltaNet の出力ゲートが sigmoid。CPU の参照実装 (HF のチェックポイントの形、極小モデルで HF と 1e-6 台で一致、`Backend` の拡張 `Qwen4Ops`) と GPU。
  実物の GGUF (UD-Q4_K_M) も CPU で読めて llama.cpp と照合済み (HISTORY 8.120)、GPU でも動く (8.121、`qwen/shaders_q4.rs`)。索引つき attention は KV ヘッドごとのワークグループ (8.123、プリフィル 4k で 392、12k で 339 tok/s、indexer の採点も共有メモリ経由、行が 16 以下ではキーの範囲を 8 つに分けて並べてから合わせる (8.124、デコード 1 トークン 54 ms、文脈 32k でも 56 ms))。チャットテンプレートは HF と一致 (8.122)。MTP (GGUF の `blk.N.nextn`: 主モデルと同じ形の 1 ブロックと専用の出力 hc) の投機も動く (8.127、PLE の状態も巻き戻す)。
- MTP 層は Qwen3.5 の GGUF (手元の 0.8B、2B、4B、9B) には入っていない。9B の分は HF の safetensors から `mtp.*` だけを範囲指定で
  取り寄せて `~/.cache/opokay/Qwen3.5-9B-mtp.safetensors` に置いた (HISTORY 8.15)。

### 1.3 計算 (HF の `modeling_qwen3_5.py` と一致することを確かめた形)

- RMSNorm は `x / sqrt(mean(x²) + eps) * (1 + w)`。DeltaNet のゲート付き RMSNorm (`linear_attn.norm`) だけは `w` をそのまま使い
  `silu(z)` を掛ける。
- full attention: `q_proj` の出力はヘッドごとに `[q, gate]` (各 head_dim)。q と k はヘッドごとに RMSNorm、RoPE は先頭の 64 次元に
  half-split (theta 1e7。テキストだけなら mrope は普通の RoPE と同じ)。出力に `sigmoid(gate)` を掛けて `o_proj`。
- DeltaNet: `in_proj_qkv` の出力 (q、k、v) に kernel 4 の depthwise 因果 conv と SiLU、q と k を L2 正規化 (q はさらに
  `1/sqrt(128)`)、`beta = sigmoid(b)`、`g = -exp(A_log) * softplus(a + dt_bias)`。状態 `S[128, 128]` (f32) に
  `S *= exp(g); delta = (v - Sᵀk) * beta; S += k deltaᵀ; o = Sᵀq`。V ヘッド `h` の K ヘッドは grouped なら `h / (V/K)`、
  tiled なら `h % K`。
- MTP: 本体の最終 norm 後の隠れ状態 `h_p` と次のトークン `x_{p+1}` の埋め込みを別々に RMSNorm し、`[e, h]` を `fc` で
  hidden に戻して、full attention の 1 層 (本体と同じ形、専用の KV) と FFN、`mtp.norm`、本体と共有の出力行列で `x_{p+2}` の
  logits を出す。組 `(h_p, x_{p+1})` は位置 `p + 1` に置く (位置 0 の項目は無い。llama.cpp の `graph_mtp` と同じ)。
- MoE (llama.cpp の `qwen35moe` と同じ): ルーターの logits の上位 8 個 (同値なら番号の小さいほう) を選び、その 8 個の logits の
  softmax (全体の softmax を選んだ分で正規化し直したものと同じ) で各エキスパートの SwiGLU の出力を重み付きで足す。共有
  エキスパートの出力に `sigmoid(ffn_gate_inp_shexp · x)` を掛けて足す。

## 2. 全体構成

| クレート | 内容 |
|---|---|
| `opokay-core` | GGUF と safetensors の読み込み (`TensorRef`、`stack_rows`、`split_cols`)、ggml の形式と GPU 用の並べ替え、量子化 (Q8、Q4、Q4_K)、ページ式の KV (`KvCache`、`PassMeta`) |
| `opokay-model` | 設定、`QwenOps` と `Model<B>`、f32 の CPU 参照 (`Cpu`)、エンジン、トークナイザ、チャットテンプレート、サンプラー、端末の対話 (`repl`) |
| `opokay-gpu` | wgpu (Vulkan、Metal) のカーネルと `GpuBackend`、qwen35 の実装 `QwenGpu` (`src/qwen/`) |
| `opokay-ocr` | スキャンの頁の OCR: NDL OCR-Lite の ONNX のモデル (配置の検出 DEIM、行の認識 PARSeq 3 つ) を tract (Rust だけの ONNX の実行系) で動かし、前後の処理 (画像の縮小、XML の組み立て、読む順番) をその Python から写したもの (§6) |
| `opokay` | コマンド `opokay chat`、`serve` (axum)、`summarize`、`review`、`ocr`、`worker` (Ruby から使うモデルの子プロセス) |
| `ruby/` | Ruby 版の文書のコマンド (`opokay-summarize`、`opokay-review`)。モデルは `opokay worker`、プロンプトと段取りは Ruby (§6) |

## 3. 推論 (`opokay-model`)

### 3.1 `QwenOps` と `Model<B>`

- `QwenOps` (`backend.rs`) は forward に要る演算の trait: 重みの読み込み (`load_matrix`、`load_stacked`、`load_output`、
  `load_embedding`、`load_vector`)、状態の置き場 (`new_store`、`clear_slot`、`copy_slot`、`restore_checkpoint`、`copy_kv_page`)、
  パス (`begin_pass`、`embed`、`rmsnorm`、`add_rmsnorm`、`matmul`、`matmul_glu`、`select_rows`、`deltanet`、
  `gated_attention` (q / k / v と norm の組は `Qkv`、norm は `Option`、ゲートの有無は `Config::gated_attention`)、`add_bias`、`moe`、`to_host`)。テンソルは行優先の f32。
  Gemma 4 だけが使う演算は `GemmaOps: QwenOps` に分ける (層ごとの入力の `load_lookup` と `lookup`、norm の組み合わせ
  `add_normed_rmsnorm`、`add_normed_scaled`、`gemma_tail`、GELU の MLP の `mlp_gelu_glu`、`attention`、`store_kv`、
  `attention_shared`)。`Model<B>` が求めるのは両方 (`Backend`、両方を実装した型に自動で付く)。
- `Model<B>` (`model.rs`) が重みを持ち層を回す (層のループは `model/qwen35.rs`、`gemma.rs`、`qwen4.rs`、ドラフトは `draft.rs` の `DraftHead`、
  KV のページと状態スロットは `seqs.rs` の `SeqPool`。アリーナが満杯なら古いスナップショットから場所を譲る)。`ffn_gate`/`ffn_up` は `[gate; up]`、`ssm_beta`/`ssm_alpha` は `[b; a]` に
  連結して 1 本の行列にする (ファイルの型のまま)。MoE の層 (`Ffn::Moe`、`MoeWeights`) は、ルーターと共有エキスパートのゲートを
  `[experts + 1, hidden]` に、エキスパートの gate と up をエキスパートごとに `[gate_e; up_e]` と並べた 1 本の行列
  (`TensorRef::stack_experts`) に、down を `[experts * hidden, ff]` にする。ルーターは `load_router` (GPU では bf16)。
- **パス:** 1 パスは 1 つ以上の系列の行を持つ (`Pass`: 行ごとの位置・KV の slot・ページ表と、DeltaNet の状態スロット)。
  同じ系列の行は連続していて (run)、DeltaNet は run ごとに状態を進める。長い入力は `Model::chunk` (512) 行ずつのパスに分ける
  (結果は 1 パスと同じ)。入口は `forward`、`forward_rows` (指定した行の logits)、`forward_batch` (複数の系列)、
  `forward_hidden` (最終 norm 後の隠れ状態も)、`verify` (行ごとの状態を控える)。

### 3.2 系列の状態

- **KV:** full attention 層ごとのアリーナに、128 位置のページ単位 (`KvCache`)。系列のフォークはページを共有し、書くときに写す。
  既定は f16 (2 値を u32 に詰める。トークンあたり 27B で 64 KB、9B で 32 KB。MTP があれば 1 層分増える)。f32 より
  メモリが半分、16k のプリフィルが 6〜8% 速く、CPU との差は 5e-4 程度で PPL は変わらない (HISTORY 8.21)。`--kv-f32`
  (`QwenGpu::kv_f16 = false`) で f32、CPU 参照との比較 (f32 の経路) も f32。
- **窓つきの層の KV (Gemma 4、HISTORY 8.137):** 窓 (26B-A4B と 31B は 1024、E4B は 512 位置) の中だけを見る層の K と V は、別のアリーナに置く
  (`KvCache::with_window`)。系列はそこに、末尾の「窓 + 32」位置が入るページだけを持ち (32 は行列コアのカーネルがキーを 32 の倍数の位置から
  読むぶん)、後ろのページはその系列に次に足す前に返す (検証の巻き戻しは最後のパスの中なので、足す前の長さで決めれば足りる)。フォークは
  読める範囲のページを共有する。アリーナは 系列 (slots + snapshots) × (窓のページ + プリフィルの 1 パスのページ + 3) で、文脈の長さによらない。
  GPU は窓つきの層のカーネルに、このアリーナでのスロットとページ表 (`MetaBuf::WRows`、`WPages`) を渡すだけで、カーネルは同じ。層ごとの
  スロットの幅はその層のヘッドの分 (`Kv::dim`)。26B-A4B はトークンあたり 240 KB だったものが、全文の層の 20 KB と系列あたり固定の 0.73 GB に
  なる (計算値)。出力のビットは前の配置と同じ。`OPOKAY_KV_WINDOW=0` (`QwenGpu::window_kv = false`) で前の配置、CPU 参照は全層を 1 つのアリーナに持つ。
- **DeltaNet:** 状態スロット (conv の窓と再帰行列、27B で 1 スロット約 150 MB、9B で約 50 MB)。`Options::slots` (同時の系列) と
  `Options::snapshots` の合計だけ確保する。
- **スナップショット:** `Model::snapshot` が状態を写して残し (スロットの複写と KV のフォーク)、`Model::resume(prompt)` が
  トークン列が一致する最長のものから系列を作る。DeltaNet の状態は位置で戻せないので、使えるのはスナップショットの長さ全体だけ。
  LRU で、スロットや KV が足りなくなると古いものから捨てる。

### 3.3 MTP による投機

- `Model::load_mtp` が MTP 層を読む (HF のディレクトリ、`mtp.*` だけの safetensors、GGUF の `blk.N.nextn` のどれでも)。`fc` は
  列で 2 つに分け、`fc_e · e + fc_h · h` で計算する。MTP の KV はストアの full attention 層の後ろに 1 層足し、位置 0 のキーは
  飛ばす (`gated_attention` の `first_key`)。MTP の行の位置は本体より 1 つ先なので、ページは `KvCache::reserve_ahead` で先に取る。
- EAGLE-3 のドラフト (`model/eagle3.rs`、Llama だけ、HISTORY 8.141) も `load_mtp` が読み (テンソルの名前で見分ける)、以下は MTP と同じに動く。違いは、最終 norm 後の隠れ状態の代わりに本体の 3 つの層の入力を `fc` で混ぜた `g` を取ること
  (本体のパスの中で作る)、出力行列が自前で語彙が狭いこと (ない語は `-inf`)、RoPE の表が別なこと (`StoreSpec::draft_rope`)。
- `Model::spec_round`: MTP で `k` 個 (1〜3、`--drafts`) を下書きし (2 つ目からは MTP 自身の隠れ状態で続ける)、直前に選んだトークンと合わせて
  1 パスで検証し、受理したものと 1 つ多くを返す。検証のパスは DeltaNet の状態を行ごとに控え (`Pass::ckpt`、最大
  `MAX_CHECKPOINTS` = 7 行)、外れたら受理した行の後の状態をスロットに写し (`Model::rollback`)、KV は `truncate` する。本体を
  流し直すことはない。次のラウンドの MTP は、検証で得た本物の隠れ状態から始める (`Pending`)。
- 複数の系列をまとめたラウンド (`Model::spec_rounds`、最大 `SPEC_SEQS` = 3 系列、`Model::spec_seqs`): 各系列の下書きは MTP を
  全系列の 1 パスで回し (`mtp_batch`)、検証も全系列の 1 パス (`verify_batch`)。チェックポイントは系列 (パスの run) ごとに 7 行
  (`[run][row]`、GPU では `QwRows` のメタデータの `.z` が run の番号、CONV と RECURRENCE のカーネルは `stride` で引く)、
  巻き戻しも系列ごと (`rollback_run`)。`Model::spec_round` は 1 系列の場合。
- MTP の下書きの logits は出力行列の粗い写し (Q2_K、3.4) で出す。
- 下書きは要求のサンプラーで MTP の分布から引く (`Sampler::draft`、分布 `q` を添えた `Draft`。`--argmax-drafts` で最も確からしい
  トークン)。受理は `Sampler::sample_draft`: 本体の分布 `p` で `min(1, p/q)` の確率で残し、外れたら `max(0, p − q)` から引く
  (投機的サンプリング。これで分布は変わらない)。greedy では下書きは argmax で、一致するかどうか。`Model::spec_round` は
  サンプラーを `Speculate` (draft と choose) で受け取る。
- 下書きの数は系列ごとに選ぶ (判断は `drafts::DraftPolicy`、エンジンはその計画を実行するだけ。`drafts::best_k`、`drafts::Rate`): 受理の割合 `a` を減衰つきで数え、`(1 + a + … + a^k) / (1 + c k)` が最大の
  `k` (`c` は下書き 1 つのコスト、`Model::draft_cost`: backend が持つ形式での MTP と下書きの出力行列 (粗い写し) の大きさ ÷ 本体
  + 検証の 1 行 (`ROW_COST` 4.5%)。9B で 0.21、27B で 0.11)。
- 文脈からの下書き (`drafts::context_drafts`、prompt lookup): 入力と出力をつないだ列で、最後の 3 トークンが前に現れた最も新しい
  ところの続きを最大 7 個 (`--context-drafts`)。one-hot の下書きとして同じ受理で検証する (MTP は下書きせず、ペアを KV に入れる
  だけ、`Model::mtp_feed_cost`)。各ラウンドで、文脈の下書きの当たり (毎ラウンド出たトークンと照らして数える) と MTP の受理から
  期待するトークン数 / コストを比べ、大きいほうを使う。コピーの多い出力 (コードの編集) で効き、普通のチャットでは使われない
  (HISTORY 8.26)。
- MTP の層が無いモデル (Gemma 4、MTP を読まない Qwen3.5) では、1 系列だけが生成しているとき、文脈からの下書きを
  `Model::lookup_round` で検証する (最後のトークンと下書きを 1 パスで、チェックポイントと巻き戻しは MTP の投機と同じ)。
  `n` 行のパスの費用は機種とモデルで形が違う (M2 の E4B は 2 行がほぼ 1 行ぶん、4 行で約 2.1 倍、HISTORY 8.98) ので、
  エンジンが行数ごとのパスの時間を測って (`drafts::PassTimes`、最初の 1 回はシェーダのコンパイルを含みうるので数えない、
  測っていない行数は測った最も長いパスから `ROW_COST` ずつ足して見積もり、行の少ないパスより安くはしない。試すのは試した最も長い
  パスの 1 行先まで)、`(1 + a + … + a^k) / (k + 1 行の費用)` が 1 行のパスより大きいときだけ下書きを入れる。`--drafts 0` で
  切れる。E4B のコードの書き直しで 1.5〜2.6 倍、会話と要約では下書きがほとんど当たらず 1〜2% (HISTORY 8.109)。
- MTP の読み方 (`fc` の半分の順、norm の `1 + w`) を間違えても出力は正しいまま受理率だけが落ちるので、0.8B での下書きの一致に
  しきい値 (50%、実測 68%) を置いたテストで固定している (HISTORY 8.20)。

### 3.4 2 段の出力 (`Model::enable_two_stage_head`)

出力行列 (語彙 248,320 行) は毎ステップ全部読まれ、9B ではデコードの 14% を占める。読み込み時に Q2_K に量子化し直した写しを持ち、
写しで各行の上位 512 個 (`CANDIDATES`) を選んで、その行だけを正確に計算する (他は `-inf`)。Apple の GPU では GPU が持つ出力行列
から (`QwenOps::candidate_logits`、正確な出力とビット単位で同じ、HISTORY 8.100)、ほかはホスト側でファイルの行から。既定の
サンプラーは上位 20 個しか使わないので、それが候補に入っていれば出力は変わらない (分布の平らなランダムな入力でも 0.8B と 4B で
漏れなし、HISTORY 8.24)。`opokay` では GPU で既定で使い、`--exact-head` で切る。perplexity や CPU との比較は使わない。

### 3.5 エンジン (`engine.rs`)

- 要求 (`Request`: プロンプトのトークン、サンプラー、`max_new`、停止トークン) を受け付け、イベント (`Token`、`Done`、`Error`) を
  sink に送る。sink が `false` を返すと打ち切る。
- 1 ステップ: 待ちの要求を 1 つ始め (`resume`)、生成中の全系列を 1 パスで 1 トークン進める。プリフィル中のプロンプトがあれば、
  その一片を同じパスに入れる (`Engine::mix`、既定。`Model::forward_batch_with`、`Model::spec_rounds_with` の `Piece`。一片は
  生成中の系列の行と合わせて 512 行になる長さ。投機のラウンドでは系列と一片が `Model::spec_seqs` 以下のとき)。重みの読み込みが
  1 回で済み、27B で読み込みの間の時間が約 3% 短い (HISTORY 8.63)。そのパスでは生成中の系列の行もプリフィルと同じ int8 の
  活性で計算される (25 行以上のパスは int8 の GEMM)。`opokay` の既定 (`--mix auto`) は密なモデルだけで、MoE では
  入れない (35B-A3B で 0.5〜1%、Gemma 4 で 1〜1.7% 遅く、HISTORY 8.64)。入らないとき (`--mix off`、MoE、系列が多すぎるとき)
  はプロンプトを 512 トークン (MoE は 2,048) のパスで別に流す。
  MTP があり、生成中の系列がどれも MTP の入力 (`Pending`) を持っていて `Model::spec_seqs` 以下なら、全系列で 1 つの投機の
  ラウンドにする (MTP があればプリフィルでも MTP を流す)。一度投機なしで進んだ系列 (系列が多すぎたとき) は、その後も投機しない。
  ラウンドの系列数ごとの回数は `Engine::rounds_of`。
- 要求の `keep` (トークン数) があれば、プロンプトのその位置の状態をスナップショットにし、プロンプトと答えの終わりでは取らない
  (summarize と review はシステムプロンプトの終わりを `keep` にし、後の要求はそこから始まる。27B で 1 要求 約 4.5 s 短い、
  HISTORY 8.66)。`keep` が無ければ、プロンプトの終わりと、停止トークンで終わった答えの終わりでスナップショットを取る (ラウンドの途中で停止したときは、状態が
  答えより先まで進んでいるので取らない)。

### 3.6 トークナイザ、チャットテンプレート、サンプラー

- トークナイザ (`tokenizer.rs`): 追加トークンを最左最長で切り出し、NFC、`tokenizer.json` と同じ正規表現で分割、GPT-2 のバイト表で
  BPE。HF の 3.5 と 3.8 のトークナイザ、GGUF の語彙と一致する (36 のテキスト、ランダムな Unicode 40,000 件、実ファイル 372 断片。
  例外は U+05C8 と U+05C9 で、新しい Unicode に従う)。`StreamDecoder` は文字の途中を出さない。
- チャットテンプレート (`chat.rs`): Qwen3.8-27B の `chat_template.jinja` を移したもの (Qwen2.5 の ChatML は `render_qwen2`)。`enable_thinking`、`reasoning_effort`、
  `preserve_thinking` を扱い、16 の会話で HF と文字列で一致する。ツールと画像は未対応。thinking を有効にすると生成は `<think>\n` の
  後から始まり、`</think>` までが推論。
- サンプラー (`sampler.rs`): 繰り返し・presence のペナルティ、温度、top-k、top-p、min-p。既定は Qwen の `generation_config.json`
  (温度 1.0、top-k 20、top-p 0.95)。温度 0 は greedy。seed で再現する (投機をすると、同じ seed でも投機なしとは別の出力になる)。

### 3.7 CPU 参照 (`Cpu`)

f32 の素直なループで `QwenOps` を実装したもの。HF transformers と一致する (0.8B と 4B の safetensors で隠れ状態 < 2e-6、
上位 20 logits < 2e-5、全位置の argmax と greedy 32 トークン)。bf16 の重みは mmap から借り、それ以外は f32 に展開するので
小さいモデル向け。GPU の正しさはこれと比べて確かめる。

## 4. GPU バックエンド (`opokay-gpu`)

### 4.1 構成

- `GpuBackend` が行列積、norm、埋め込み、argmax、KV のページの複写などを固有メソッドとして持つ。`QwenGpu` (`src/qwen/gpu.rs`)
  がそれと qwen35 のカーネル (`src/qwen/shaders.rs`) で `QwenOps` を実装する。Gemma 4 と Qwen4 の演算は `gemma.rs` と `qwen4.rs`、系列の状態と
  RoPE の表は `store.rs`、プリフィルの attention の呼び方は `attention.rs`、キーの分割の規則 (ホストと WGSL) は `key_split.rs` (HISTORY 8.143)。
- すべての演算は 1 つのコマンドエンコーダに記録し、読み戻し (`to_host`) でまとめて投入する。
- qwen35 の実装は native のみ (`to_host` が同期のため)。カーネルの文字列は wasm32 でもビルドし、ループ検査と naga の検証に掛ける。

### 4.2 重みの形式

- 行列は既定 (`Quant::Auto`) でファイルの形式のまま GPU 用に並べ替える: Q8_0、Q4_0、Q2_K、Q3_K、Q4_K、Q5_K、Q6_K、IQ4_XS、
  IQ3_XXS、IQ3_S、IQ2_S。bf16 の
  行列 (HF のチェックポイント、MTP 層) は Q8 に変換する (`--mtp-q4k` で MTP 層は読み込み時に Q4_K、HISTORY 8.29。EAGLE-3 のドラフトは Q4_K が既定で、`--mtp-q8` で Q8、HISTORY 8.142)。f32 の経路 (`Quant::Bf16`) は bf16 のまま。
- Q5_K は Q4_K のヘッダと nibble に 5 ビット目の面を足した並び (44 u32 / 256 値、`layout::q5k_from_q5_k`)。
- IQ4_XS (`Format::Iq4`、`ggml::iq4_from_iq4_xs`): 16 個の非線形の値 (int8) の 4 ビットの番号を Q4_K と同じ要素順で 32 u32 /
  256 値、尺度 (d と 6 ビット × 8) は別のバッファに 2 u32 / 256 値。整数の GEMV と GEMM はバイト (番号 2 つ) → 値 2 つの表
  (256 個) をワークグループのメモリに置いて引く (`lut8`)。表は 16 部を交互に並べ、レーン `l` が `l % 16` 番目を読む (1 部だと
  同じ wave のレーンが同じバンクに重なり、9B のデコードが 66.4 ms、16 部で 61.5〜62 ms)。f32 の経路は select で表を引く
  (`iq4lut`)。
- Q8、Q4、IQ4 の値の行 (1 行 K または K / 2 バイト) は、512 バイトの倍数なら 128 バイトの詰め物をして置く (`pad_rows`、
  `QROW_PAD`、シェーダの `qstride`)。2 のべきの倍数の間隔だと、整数の GEMM のタイルの 64 行が同じ位置を読んで衝突し、9B の
  IQ4_XS のプリフィルが Q4_K_S より 2 割遅かった (HISTORY 8.90。尺度の行の `pad_scales` と同じ問題)。512 バイトの倍数でない行
  (Gemma 4 の 1,408 バイトなど) は詰めない (詰めると GEMV が 3〜6% 遅かった)。
- IQ3_XXS、IQ3_S、IQ2_S (`Format::Iq3x`、`Iq3s`、`Iq2s`、`ggml::split_d`): ブロックの `d` (f16) の後をファイルのまま
  (24 / 27 / 20 u32 / 256 値) に、`d` は別のバッファに。格子 (ggml の `iq3xxs_grid` 256 個、`iq3s_grid` 512 個、`iq2s_grid`
  1024 個 × 8 バイト) の 1 項目が 4 値 (IQ2_S は 8 値) のバイトで、整数のカーネルはワークグループのメモリ (IQ3_XXS は 4 部を
  交互に、ほかは 1 部) から引く。符号はバイトごとに反転して 1 足す (格子の値は 0 にならないので繰り上がらない、`sgn4`)。
  IQ3_XXS の符号は 7 ビットの番号とその偶奇 (ggml の `ksigns_iq2xs` と同じ)。表は `opokay_core::iq_tables` (ggml から、MIT)。
- 出力行列だけ別の形式にできる (`QwenGpu::output_quant`、`opokay --output-quant q4k`: 読み込み時に Q4_K に量子化し直す)。既定は
  ファイルのまま (HISTORY 8.16: 9B で 4〜8% 速くなるが PPL +0.38%、読み込みが 6 s 遅い)。

### 4.3 qwen35 のカーネル (すべて f32)

| カーネル | 内容 |
|---|---|
| `qw_conv`、`qw_conv_state` | conv と SiLU (状態の窓とパスの行から)、その後の窓。検証のパスでは行ごとの窓を控える |
| `qw_l2norm`、`qw_gates` | q と k の L2 正規化、`exp(g)` と `beta` |
| `qw_recurrence` | delta rule。(V ヘッド, run, 状態の列のブロック) ごとに 1 ワークグループ、128×128 の状態をレジスタに持ち run の行を順に処理。列は互いに独立で、ブロックは 780M では 128 列 (ヘッドに 1 つ)、Apple GPU では 32 列 (ヘッドに 4 つ、HISTORY 8.78)。デバイスで 1 つに決め、パスの大きさでは変えない (行の状態がパスによらない)。レジスタ配列の添字を定数にするためループは展開 (HISTORY 8.1 の 2)。検証のパスでは行ごとの状態を控える |
| `qw_gated_norm` | ゲート付き RMSNorm |
| `qw_qk_prep` | q/k の RMSNorm、部分 RoPE、K と V を KV の slot に書く (KV を読み書きする 3 つは f16 の KV 用の `_kvh` 版もある) |
| `qw_attention_g{G}_d256_r{R}[_sg]` + `qw_attn_combine` | 16 行以下のパス (デコード、検証): (KV ヘッド, 系列の R 行 (最大 4、行数で均等に)) ごとに G 個の q ヘッドをまとめて K と V を 1 回だけ読み、キーを 256 以上ずつワークグループに分けて後で合わせる。subgroup のある GPU (`_sg`) はキーの 8 レーンの内積と softmax の最大と和を shuffle で取り、V はレーンが 2 次元ずつ偶数と奇数のキーを分けて読み、分割は約 96 ワークグループ (`SG_WGS`)、ないときは約 256 (HISTORY 8.79) |
| `qw_attn_coop` + `qw_v_tail` | 17 行以上のパスで 16x16 の行列コアがあり KV が f16 のとき (780M の既定、HISTORY 8.33): (32 行のタイル, q ヘッド) ごとに `S = Q Kᵀ` と `O += P V` を行列コアで 32 キーずつ。キーは 1 回なめ、ブロックごとに行の最大値を更新する。O の累積はレジスタにあり行ごとに掛け直せないので、最大値が e^8 倍を超えて増えた行があるブロックだけ、O をワークグループのメモリに書き出して行ごとに掛けて読み戻す (ほぼ最初のブロックだけ)。それ以外は古い最大値に対して `P = exp(S - max)` (e^8 まで、f16 に収まる。前は最大値を求める 1 パス目があり S を 2 回計算していた、HISTORY 8.47)。Q は f16 にして作業用バッファから、K と V は arena から直接行列として読み、S と P はワークグループのメモリを通す。律速は行列の読み込みで、読んだ行列を 2 回の積に使う。行列コアは 0 との積でも B の値で丸めが変わるので、`qw_v_tail` が系列の末尾から 32 の倍数までと MTP の位置 0 の V を 0 にしてから読む (`OPOKAY_ATTN_COOP=0` で次の行のカーネル) |
| `qw_attn_msl_d{256,512}_g{G}_h1_r16` + `qw_v_tail` | 17 行以上のパスで Apple の GPU (`caps.msl`) かつ KV が f16 のとき (HISTORY 8.92、8.93、Gemma 4 は 8.97): `qw_attn_coop` と同じ入出力を MSL で (窓、ゲートの有無も同じ)。(q ヘッド, 16 行) ごとに 128 スレッド (ヘッド 512 は 256)。1 組の simdgroup が 8 行を受け持ち、次元を 128 ずつに分ける (ヘッド 256 は 2 つ、512 は 4 つ。MLX、uzu の形。O の累積が 16 行列で済み、同時に載る simdgroup が増える)。Q はレジスタ (half)、16 キー (ヘッド 512 は 8 キー: スレッドグループのメモリが 32 KB まで) の K と V をスレッドグループのメモリに一緒に読み、S の部分和はスレッドグループのメモリで交換して全部が同じ順で足す。8x8 の行列のレーンが持つ要素の位置 (行 `fm`、列 `fn`, `fn + 1`) を使い、行の最大値と和はレーン間のシャッフル、O の掛け直しはレーンの上で毎ブロック。数えないキーは選択で確率 0 |
| `gm_prep`、`gm_attention_g{G}_d{256,512}` + `gm_attn_combine` | Gemma 4: q/k/v の RMSNorm と 2 種類の RoPE、KV への書き込み (全文の層は k を v にも)。attention はデコード型の分割で窓つき (Apple の GPU では、見るキーが 1,024 以下の行は `gm_attn_dec_d{256,512}`: (q ヘッド, 行) ごとに 1 スレッドグループ、キーを 4 つずつ 8 つの simdgroup に配り、決まった順でまとめる。分割と合わせが要らない、HISTORY 8.103)。プリフィルは `qw_attn_coop` (局所の層) と `qw_attn_coop_d512` (全文の層) に窓を渡し出力ゲートを切って使う |
| `qw_attn_tile_d256` | 17 行以上のパス (プリフィル) で行列コアを使わないとき: (最大 32 行のタイル, q ヘッド) ごとに、K を 32 キーずつワークグループのメモリに載せてタイルの全行で使う。部分の内積は同じ行の 8 レーンで subgroup のシャッフルで足し、V は arena から読む。レーンは 8 vec4 おきに受け持つ (連続させると 8 重のバンク衝突、HISTORY 8.19)。subgroup が無ければ前の行のカーネル |

MoE (`ops/moe.rs`): `moe_route` (行ごとに上位 8 個と重み、共有エキスパートのゲート) の後、エキスパートの積は整数の GEMV の
変種 (`gemv_int::source_moe`) で行う。16 行未満のパスは (トークン, エキスパート) の組ごとに 1 行 (インライン、エキスパートの
行を `ids` から引く)。16 行以上は `moe_tiles8` が組をエキスパートごとに 8 組のタイルにまとめ、タイルごとにエキスパートの行を
1 回読んで 8 組分を計算する (perplexity の計測で 94 → 234 tok/s、HISTORY 8.30)。down (K = 512、16 ブロック) は 16 レーンで
1 行を受け持つ (32 レーンでは半分が遊ぶ。プリフィル 512 で 1.15 倍、HISTORY 8.32)。エキスパートあたり平均 6 組以上の
パス (Gemma 4 の 128 個で 96 行から、35B-A3B の 256 個で 192 行から) は、活性を int8 に丸め、密なプリフィルと同じ整数の GEMM
で計算する。ルーティングは
偏る (Gemma 4 の 512 行のパスで数個のエキスパートが 400〜500 組、半数が 6 組未満) ので、`moe_tiles_gemm4` が組を 32 行の
エントリに並べ、エキスパートの組をまず 128 組のタイル (`gemme1_8x16`、密な GEMM と同じ 1 レーン 8 行) で埋め、残りを 32 組の
タイル (`gemme1_4x8`、1 レーン 4 行、128 レーン) にする。大きいタイルは表の先頭から、小さいタイルは末尾から数え、エントリは
組数 / 32 + エキスパート数で足りる。表はワークグループのアトミックで作る (エキスパート内の組の順はアトミック次第だが、行ごとの
結果は変わらない)。エキスパートの最後の組より後の行だけのレーンは積を飛ばす (HISTORY 8.42)。gate/up の GEMM
は GLU と次の GEMM のための int8 への丸めまで行う (`gemme1_*_gelu`、`_silu`): ワークグループが gate の 32 行と同じ列の up の
32 行を受け持ち、ワークグループのメモリで up の値を gate のレーンに渡して `act(gate) * up` の 32 列 (丸めの 1 ブロック) を
作り、`xquant` と同じ値と和の順で丸めて書く (結果は融合しない形とビット単位で同じ、HISTORY 8.43)。MoE のカーネルは読み込みの
後の `precompile` でまとめてコンパイルする (`QwenOps::loaded_moe` で知らせる)。attention と DeltaNet のカーネルは `new_store`
で設定から選んでコンパイルする (HISTORY 8.45)。MoE のモデルはプリフィルの
パスを 2,048 行にしてエキスパートあたりの組を増やす (密なモデルは 512 行、HISTORY 8.41)。`moe_combine` が重み付きで足す
(GEMM の経路ではタイルの行の並びから)。Gemma 4 の dense の MLP (E4B と 26B の共有 MLP) も、gate/up と down がどちらも 1 plane の
整数 GEMM のとき (`ops::mlp_glu`)、gate/up の GEMM が終わりで GELU と down が読む int8 の plane への丸めまで行う
(MoE と同じ `glu_epilogue`。融合しない形とビット単位で同じ、E4B のプリフィル 6.7%、HISTORY 8.106。`OPOKAY_GLU_FUSE=0` で切る)。
ルーターの入力は別に取れ (Gemma は `rmsnorm(x)` に係数)、GELU、エキスパートごとの係数、共有エキスパートの
有無を `MoeArgs` で選ぶ。

行列積は yaxus のカーネル群 (f32 の GEMV/GEMM、整数の GEMV/GEMM、行列コアの GEMM、Apple の MSL)。780M の既定はプリフィルの
GEMM が int8 (活性を 8 ビットに丸める。int16 より 1.5 倍速く、27B の PPL は +0.07%)、デコードの GEMV が int16。整数の GEMM は
1 回の同期で重みを 4 ブロック (K で 128、各行 64 バイト) ずつワークグループのメモリに載せる (1 ブロックずつでは行のキャッシュ
ラインが 8 回の間に追い出され、9B のプリフィルで 4%、Gemma 4 の 512 で 10% 遅かった、HISTORY 8.42)。256 レーンのワークグループ
では全レーンが重みを展開し (レーンごとに 1 ブロックの 4 行)、密な GEMM では K の端のブロックを 0 の重みで埋めてブロックごとの
分岐を持たない (HISTORY 8.57)。ワークグループのメモリの `wl` と `wsl` は 2 次元の配列 (naga は動的な添字を `min` で丸めるので、
添字を 1 つにして読みを定数オフセットにする)。Q4_0 と Q8_0 は、ステージングの行オフセット (`rowmul`) をループの前に計算する
(Q4_0 の `gemm_int` の dot4 以外の VALU 840 → 約 550 本、プリフィル 4〜5%、HISTORY 8.107。K-quant は行の添字だけを出しても
レジスタが増えて遅いので 2 次元の配列だけ)。27B の 512 行のパスで 4.2〜6.0 TOPS (int8 の内積の上限 15 TOPS)。時間の内訳 (34816x5120、512 行、
30.8 ms、`gpu_probe` の `gemm_shape_costs`、HISTORY 8.59): 内積そのものが約半分 (プローブで 15.2 ms、12 TOPS。単体の 15.8 TOPS との差は、レジスタの番号の組み合わせとプローブの加算の分で、
内積の上限ではない。実カーネルの ISA では 1 命令 2.4〜2.5 サイクル相当、全部が 2.03 サイクルなら約 2.7 ms 減る見積もり、HISTORY 8.61。WGSL の並べ方で割り当てを良くする探索は効かなかった、8.62)、スケールの換算 3.3 ms と
その読み込み 2.4 ms、重みと活性の読み込み 約 2 ms、重みの展開 3.7 ms (うちメモリから重みを読む分が約 1.7 ms)、出力の書き込み
約 1.4 ms。K-quant (Q4_K、Q5_K、Q6_K) の密なカーネルは、生きているレジスタを減らす順に並べる (活性は 4 トークンの組ごとに読んで
すぐ 16 個の内積に使う、スケールは使う直前に読む、活性の位置は 1 本のレジスタで進める。結果は変わらない。VGPR 128 → 96、
27B のプリフィル 1〜2%、HISTORY 8.60。Q4_0 と Q8_0 は遅くなるので前の順)。同時に載るワークグループは CU あたり 2 つ (wave64 で
VGPR 81〜128 本、ドライバの計算)。80 本以下にして 3 つにすると遅く (34.6 ms)、wave を 1 つ足して 1 つにしても遅い (39.0 ms)。

### 4.4 メモリ (27B、見積もり)

重み 15.8 GB、KV 64 KB/トークン (f16、32k で 2 GiB、MTP で 1 層分増える)、DeltaNet のスロット 約 150 MB × (slots + snapshots)、
検証のチェックポイント 約 1 GB × 投機の系列数 (1 系列 7 行)、活性 1 GB 未満。GTT の上限 (約 31 GiB) に収まる。

Gemma 4 (f16、計算値、HISTORY 8.137): 26B-A4B は全文の層がトークンあたり 20 KB、窓の層のアリーナが系列あたり 0.73 GB (`chat` の既定の
32,768 トークン、4 + 4 系列で 6.5 GB)。31B は 80 KB と系列あたり 1.68 GB、E4B は 16 KB とアリーナ全体で 0.34 GB。

`opokay` は読み込みの後に、このプロセスの GPU のバッファ (`GpuBackend::live_bytes`) + パスの分 1.5 GiB + 他のプロセスの使用量が
GPU のメモリ (GTT + VRAM、32.3 GiB) を超えるなら警告する (HISTORY 8.65。27B の `--mtp` で `--kv-tokens` 49,152 なら 21.9 GiB、
200,000 で警告)。ドライバの使用量はバッファを使うまで増えないので、起動できても KV が埋まったところで止まり得る。

## 5. 精度と再現性

- **f32 の経路** (`Quant::Bf16`、f32 の GEMM と GEMV) は CPU 参照と相対誤差 3e-6 以内で一致する (0.8B と 4B、全層の隠れ状態と
  logits、分割、デコード、2 系列のパス、スナップショットからの再開、巻き戻し)。
- **既定の経路** は量子化と活性の丸めの分だけずれる (4B の Q8_0 で logits 6.9e-4)。llama.cpp と同じ GGUF で perplexity が揃い
  (27B 5.5182 / llama.cpp 5.5196、9B 6.9477 / 6.9505)、greedy の答えが一字一句同じ (27B と 9B の「東京の特徴を三つ」)。
- **投機** は greedy の出力を変えず、サンプリングでは分布を変えない。ただし乱数の使い方が変わるので、同じ seed でも投機なしとは
  別の出力になる (ユーザーの了承済み)。

## 6. コマンドとサーバ

- `opokay summarize MODEL FILE [-o OUT.md]` (`summarize.rs`、`doc.rs`、HISTORY 8.34): PDF (poppler の `pdftotext`、ページごと。
  ページの最長の行の 8 割に満たない行で段落を切る。文字がページあたり 20 字に満たなければスキャンとみなし、隣の `ocr/STEM.txt` (OCR のテキスト、ページはフォームフィードで終わる) をページとして読む。無ければその場で OCR して (`opokay-ocr`、CPU) そこに残す。多くの文書を渡したときは、開けない文書だけを飛ばして最後に失敗として数える)、EPUB
  (`container.xml` → OPF の spine の順の XHTML、`h1`〜`h5` で章に分け、ルビ (`rt`、`rp`) は落とす)、UTF-8 のテキストを読む。
  章やページを順に `--part-tokens` (12000) 以下で同じくらいの大きさの部分にまとめ (長い章は段落で切る。目安の 4 分の 1 に満たない
  部分は、上限に収まる限り次とまとめる: 章番号だけの部分を作らない)、部分ごとに要約
  (`--part-chars` 400 字程度) し、部分の要約から全体 (`--summary-chars` 800 字程度と 5〜10 項目の箇条書き) を書く。箇条書きは Markdown の `* ` で始めるよう、部分、まとめ直し、全体のどのプロンプトにも指示する (Ruby 版も同じ)。部分の要約が
  1 つのプロンプトに収まらなければ段階的にまとめる。1 部分の文書は 1 回で要約する。温度 0.7、top_p 0.8、top_k 20、thinking なし
  (`--think`)。`--instruction` で要約への注文を足す、`--dry-run` は部分の分け方だけを見せる。出力は Markdown (全体、部分ごと)。
- `opokay review MODEL FILE [--prompt PROMPT.md] [-o OUT.md]` (`review.rs`、HISTORY 8.35): 同じ読み込みで、自分のプロンプト (既定は
  技術記事の編集者向けの下読み、`review_prompt.md`) をシステムプロンプトに、文書をユーザーのメッセージにして出力させる。
  `--part-tokens` (既定 `auto`: 64,000 トークンまでの文書は 1 回のプロンプトで、それより長いものは 16,000 ずつ。HISTORY 8.67)
  を超える文書は部分ごとに「指示の各項目に使える材料のメモ」を取り、メモ全体から出力を作る。
  `--chars` (4000): 出力をおよそ何字にするかをプロンプトで頼む (部分のメモはその半分、0 で頼まない)。部分のメモから書く全体にも
  その半分を頼み、メモをすべて盛り込まず重要なものを選ぶよう頼む (27B はメモからだと頼んだ長さの約 1.5 倍、文書からだと
  約 0.7 倍を書いた。HISTORY 8.68)。
  `--max-tokens` (6000)、`--think`、`--dry-run`。
- `summarize` と `review` の `--log FILE.jsonl` (`runlog.rs`、HISTORY 8.51): 応答 1 回ごとに 1 行の JSON を追記する。呼び出しの種類
  (`part`、`group`、`whole`) と部分の名前、入力と出力のトークン数、出力の文字数、最初のトークンまでの秒数 (プロンプトの読み込みと
  1 ステップ) と全体の秒数、そこから求めた読み込みと生成の速さ。どの行にもコマンド、文書、モデル、MTP の有無、温度、thinking、
  seed、部分の大きさ、文書のトークン数、時刻。多くの文書でモデルと設定を比べるため。
- `summarize` と `review` の `--parallel N` と複数の文書 (既定 1、`batch.rs`、HISTORY 8.53、8.54): 部分ごとの要約 (と段階的な
  まとめ直し、下読みの部分ごとのメモ) をまとめてエンジンに投げ、N 個 (エンジンのスロット) まで並べて生成する。エンジンは
  プロンプトを 1 つずつ読み、読み終えたものを 1 回のパスで並べて進める。FILE を複数渡すと (`--out-dir DIR` に `NAME.summary.md`、
  `NAME.review.md`)、N 冊を同時に進める: 文書ごとの処理は自分のスレッドで直線のまま動き、`EngineClient` で要求を送って待つ。
  エンジンは呼んだスレッドに置き、届いた要求を入れながら進める (ある文書の全体の要約と別の文書の部分が重なる)。終わった文書から
  書き、`--skip-existing` で出力のあるものを飛ばす (止まった続きから)。1 冊の失敗は他を止めない。`--kv-tokens` を
  渡さなければ、モデルを読み込む前に文書を開いて分け、いちばん長いプロンプト (部分、指示、出力の上限) x 並べる数 (N と部分の数の
  小さい方) の KV を取る (HISTORY 8.67)。渡せば N はそれに収まる数 (`--kv-tokens` ÷ 1 部分に要るトークン) で頭打ち。
  スナップショットはシステムプロンプトの状態の 1 つ (HISTORY 8.66)。行の結果はパスの組み方によらない (下の 3 点を
  直した後、Gemma 4 と 35B-A3B の 3 冊で並行 1 と 3 の出力がバイト単位で同じ)。
- `opokay worker MODEL [読み込みのオプション]` (`worker.rs`、HISTORY 8.72): 別の言語のプログラム (`ruby/`) がプロンプトと出力を
  書き、重い処理だけを任せるための子プロセス。標準入力に 1 行 1 要求の JSON、標準出力に 1 行 1 応答の JSON (メモは stderr)、
  要求の `id` を応答が返す。最初はトークナイザだけを読み、`extract` (文書の書名と章・ページ、書名がなければ尋ねるプロンプト)、
  `count` (トークン数)、`tokenize` (トークン列。`count` と同じ encode)、`split` (summarize の部分の分け方)、`render` (チャット
  テンプレート。`generation_prompt: false` で assistant の始まりを付けない) に答える (HISTORY 8.81。`protocol` は 2)。`load` (KV の大きさ、
  スロット、スナップショット) でモデルを 1 度だけ読み、`generate` (`messages` か描画済みの `prompt`、`max_new`、`think`、
  `effort`、`temp`、`top_p`、`top_k`、`seed`、`keep: "system"` か トークン数、`stream`) は `delta` (生成中の文字) と `done`
  (本文、thinking、止まった理由、プロンプト・使い回し・出力のトークン数、最初のトークンまでと全体の秒数) を返す。生成中の要求は
  エンジンがスロットの数まで並べる。`cancel` は次のトークンで打ち切る。標準入力が閉じるか `shutdown` で、生成中のものを終えて
  終わる。モデルの失敗は `fatal` を出して終わる。ネットワークは使わない (パイプだけ、bwrap の中でもそのまま動く)。
- `ruby/` (Ruby 3.4、標準添付の json と open3 だけ): `Opokay::Worker` (子プロセス、要求はどのスレッドからでも、`Reply#value`
  で待つ)、`Opokay::Gen` (1 文書の問い合わせ、システムプロンプトの状態の使い回し、`--log` は Rust と同じ形)、
  `Opokay::Command` (文書のコマンドの共通部分)、`opokay-summarize` と `opokay-review` (Rust の `summarize` と `review` を写したもの、
  オプションも同じ。0.8B の greedy で Rust と出力がバイト単位で同じ)。`scripts/docs.sh run ... --ruby` で Ruby 版を使う。
- `opokay ocr PDF... [-o OUT.txt] [--dpi 300] [--threads N] [--force]` (`ocr.rs`、`opokay-ocr`、HISTORY 8.75): スキャンの PDF の
  ページを `pdftoppm` で画像にし、NDL OCR-Lite のモデル (`~/.cache/opokay/ocr/ndlocr-lite/src` の `model/` と `config/`、
  `OPOKAY_NDLOCR` で変えられる) で読んで `ocr/STEM.txt` に書く。手順は `ocr.py` の 1 ページ分と同じ: 正方形に埋めて
  Pillow の bicubic で 800×800 (整数の計算まで同じ) → DEIM (検出、`GridSample` は自前の op) → `convert_to_xml_string3` の
  木 (`layout.rs`: 検出を class ごとに、行を持ち主のブロックへ、入れ子のブロックの併合、の順の関数) → 読む順番 (`order/`: XY-cut の
  順位、`sort_lines` を CPython のソートの順で、割注のまとめ、`smooth_order` の最短の経路。移植元の Python のモジュールごとに 1 ファイル) → 行ごとに OpenCV の bilinear で高さ 24 に (同じく整数まで) → PARSeq (30 / 50 / 100 字、
  予測の字数で選び、溢れたら次へ。段は `cascade.rs` の `TIERS`)。同じ画像なら Python 版と行の枠、順番、文字が一致する。読み込みは約 20 秒 (100 字の
  認識器の最適化、4 つを並べて読む)、1 ページ 1〜2 秒の検出と行の認識。`OPOKAY_OCR_TIMING=1` で内訳。
- `scripts/docs.sh ocr DIR` (`run` も先に行う): `DIR/pdf` のスキャンの PDF を `opokay ocr` で (bwrap でネットワークなし)。
- `opokay chat MODEL [--think] [--greedy] [--temp T ...] [-n N] [--file BOOK] [PROMPT]` (`--file`: 文書を summarize と同じに開いて
  (スキャンは OCR の結果、`titles.tsv` のタイトル) システムプロンプトに入れ、その文書について対話する。KV は文書 + 8,192 トークン、
  返答は `-n` がなければ 2,048 トークンまで。システムプロンプトの状態はターンをまたいで使い回す)、`opokay serve MODEL [--addr 127.0.0.1:8080]`。共通の
  オプション: `--cpu`、`--kv-tokens` (32768。GPU で、重み (ファイルの大きさ) とこの大きさの KV が GPU のメモリに収まらないときは、収まる大きさに下げて表示する。HISTORY 8.114。`summarize` と `review` では文書から決める)、`--slots` (4)、`--snapshots` (4)、`--mtp FILE`、`--drafts N` (上限、3)、
  `--fixed-drafts`、`--argmax-drafts`、`--context-drafts N` (7)、`--mtp-q4k`、`--mtp-q8`、`--output-quant q4k`、`--kv-f32`、`--exact-head`。
- サーバ: `POST /v1/chat/completions` (`messages`、`stream`、`max_tokens`/`max_completion_tokens`、`temperature`、`top_p`、
  `top_k`、`min_p`、`presence_penalty`、`repetition_penalty`、`seed`、`reasoning_effort` (`none` で thinking を切る) と
  `chat_template_kwargs.enable_thinking`)。推論は `reasoning_content` で返す。`usage.prompt_tokens_details.cached_tokens` は
  スナップショットから使ったトークン数。`GET /v1/models`、`GET /health`。モデルとエンジンは専用のスレッドが持ち、要求とトークンは
  チャンネルで渡す。クライアントが切れると打ち切る。ツール呼び出し、画像、`stop` (文字列) は未対応 (`tools` と `functions` を渡された要求は 400 で断る。黙って無視すると、ツールを渡したつもりのクライアントに普通の文章を返してしまうため。`tools: []` と `null` は無しとして通す)。

## 7. 検証と計測

- テスト (CLAUDE.md にコマンド): HF との一致 (`opokay-model/tests/golden.rs`)、トークナイザとテンプレート (`tests/tokenizer.rs`)、
  エンジン (`tests/engine.rs`)、GPU と CPU の一致 (`opokay-gpu/tests/qwen_vs_cpu.rs`: 既定は 0.8B の f32 の経路、
  `OPOKAY_QWEN35` で他のモデル、`OPOKAY_GPU_TUNED=1` で既定の経路)、カーネル単体 (`tests/kernels.rs`: 各形式の行列積をホスト側と
  比べる)、カーネルの文字列の検査 (`kernels.rs` の単体テスト: ループが終わる、naga で検証できる、名前が重ならない)。
- 計測用の example: `qwen_timing` (プリフィルとデコード)、`qwen_ppl` (llama-perplexity と同じ切り方の perplexity)、
  `qwen_mtp` (MTP の下書きの的中)、`qwen_spec` (投機と普通の greedy)、`bits` (CPU 参照の出力のダイジェスト)、
  `deltanet_recurrence` (再帰カーネル単体)、`ctx_drafts_sim` (できた出力で文脈からの下書きが当たる割合)。行の独立の確認:
  `decode_rows` (デコードの行の logits が単独と他の系列とのパスでビット単位で同じか、`--prefill` で合間に他のプロンプト)、
  `prefill_again` (他のプロンプトの後に読み直しても同じか)、`engine_rows` (エンジンで単独と他の要求と一緒のトークン)。
- 行の結果をパスの組み方によらなくするための決め事 (HISTORY 8.54): デコードの分割 attention はキーの分割の幅を行ごとに自分の
  キーの数から決める (`row_span`、ディスパッチの分割数はパスで一番長い行の分、短い行の余りは空)。行をまとめて読むときは
  まとめた行のキーの和集合を一人のときと同じ 32 キーの区切りで進め、行の範囲の外は 0 の重みにする (どの行と組んでも同じビット、
  HISTORY 8.79)。MoE のルーター (bf16) は 16 行
  までどの行数でも同じ順で足す `gemv_f32` の GEMV (`matmul_rows_alone`、他の f32 の GEMV は行数で足し方が変わる)。行列コアの
  プリフィルの attention は V に加えて K の末尾も 0 にしてから読む (前の系列の残りが丸めに漏れる)。整数の GEMV は前から行に
  よらない (`integer_rows_do_not_depend_on_the_pass`)。

## 8. 性能 (同じ GGUF、llama.cpp は `llama-bench`、計測 1 回)

| | llama.cpp | opokay |
|---|---|---|
| 9B (Q4_K_S) プリフィル 512 / 4,096 / 16,384 (tok/s) | 283.6 / 278.1 / 255.3 | 336.6 / 331.6 / 308.8 |
| 9B デコード (文脈 512 / 4k / 16k) | 14.39 / 13.75 / 12.74 | 14.4 / 13.7 / 12.0 |
| 27B プリフィル 512 / 4,096 / 16,384 | 86.6 / 83.6 / 76.9 | 107.3 / 106.4 / 99.2 |
| 27B デコード (文脈 512 / 4k / 16k) | 4.53 / 4.58 / 4.36 | 4.7 / 4.6 / 4.1 |
| 27B、MTP の投機、greedy (日本語 / コード、200 トークン) | 6.3 / 10.7 | 8.4〜8.7 / 14.2 |
| 27B の 1 パス、文脈 49,152 (1 / 2 / 4 / 8 行、ms) | | 262 / 258 / 304 / 407 (8.79 の前は 279 / 343 / 478 / 754) |
| 27B の review の生成 (坊っちゃん 5.7 万トークン、`--mtp`、greedy) | | 5.7 tok/s (8.79 の前は 3.7) |
| 9B、MTP の投機、greedy (日本語 / コード) | (GGUF に MTP 層が無い) | 21.2 / 33.7 (2 段の出力つき) |
| 35B-A3B (MoE) Q4_K_M プリフィル 512 / 4,096 / 12,288 | 388.5 / 372.2 / 338.8 | 490.1 / 560.4 / 506.5 |
| 35B-A3B デコード (文脈 512 / 4k / 12k) | 23.3 / 22.9 / 21.6 | 25.3 / 24.6 / 21.9 (2 段の出力で 512 は 26.5) |
| Gemma 4 26B-A4B Q4_0 プリフィル 512 / 4,096 / 12,288 | 472.2 / 432.6 / 378.7 | 539.3 / 581.8 / 519.4 |
| Gemma 4 デコード (文脈 512 / 4k / 12k) | 27.70 / 24.11 / - | 26.4 / 24.9 / 22.7 (2 段の出力つき) |

- デコードは互角 (どちらも帯域で頭打ち)。
- Gemma 4 のプリフィルも 512 から llama.cpp より速い (HISTORY 8.42、8.43)。8.106、8.107 の後 (提出の間隔を AMD で 4e9 FLOP に、
  dense の MLP の GELU と丸めの融合、整数 GEMM の命令の詰め) は 26B-A4B の 512 行が約 633、4,096 行が約 686 tok/s、E4B の 512 行が
  約 1,147 (llama.cpp は 8.105 で 1,122)、4,096 行が約 1,199。8.43 までの `qwen_timing` は読み込み時に
  コンパイルしないカーネルを計測の中でコンパイルしていた (llama-bench は先に 1 回流す)。8.43、8.45 で読み込み時に移した。
- プリフィルは 16k まで llama.cpp より速い (長い文脈は行列コアの attention、HISTORY 8.33)。表のプリフィルは f16 の KV、
  デコードの 9B と 27B の行は f32 の KV のときの値。
- 温度 1.0 の投機は日本語で 1.1〜1.2 倍に下がる (下書きが本体の確率でしか残らない)、コードでは 2 倍前後。

## 9. 決定事項と残課題

**決定 (ユーザー)**

決めたときの前提と、見直す条件を添える (前提が崩れたら見直す。経緯は HISTORY の節)。

- PLaMo の経路は持たない (当面は無視する。PLaMo は yaxus にある、8.9)。
- 投機的デコードでは seed の再現性は要らない (受理の規則で分布は保たれる。比べるときは greedy か `--mix off`、8.9)。
- 用途は汎用チャット、サーバは OpenAI 互換。
- 開発の中心は Qwen3.5-9B の Q4_K_S (unsloth、2026-11-17 に Q4_K_M から切り替え。前提: 速く perplexity も低い、8.27)。
- プリフィルの GEMM の既定は int8 (前提: 27B の 512 トークンで int8 92.0、行列コアの f16 39.7 tok/s、8.12。見直す条件:
  行列コアの経路が int8 に迫ったら、または int8 の丸めで精度が問題になったら)。
- KV の既定は f16 (llama.cpp と同じ。前提: perplexity が f32 とほぼ同じ (9B 6.9453 対 6.9477) でメモリが半分、8.21、
  8.22。見直す条件: 長い文脈で精度の問題が出たら)。
- 語彙を削る案は後回し (中国語の語彙を落としても約 1%、日本語と英語以外を全部落として約 4% と見積もり、HISTORY 8.14。見直す
  条件: 出力行列の読み出しがデコードの大きな割合を占めるようになったら)。
- 整数の GEMM のレジスタの割り当て (内積のオペランドの組み合わせ、HISTORY 8.61、8.62) のために WebGPU の経路を外れる手 (Mesa の
  ACO に手を入れる、ROCm / HIP で書く) は取らない (2026-11-19。27B の review で 2% 前後の見積もりに対して手間と維持の負担が大きい)。
- OCR は NDL OCR-Lite を tract で (8.74、8.75。前提: 日本語向け、CPU で動く、CC BY 4.0。見直す条件: 表や段組みの精度が
  足りないとき、または速さが問題になったとき。24 ページで Rust 76 s、Python 30 s)。
- Ruby のコマンドとは子プロセスと JSON の行でつなぐ (`opokay worker`、8.72。前提: ネットワークを使わず、GPU で失敗しても Ruby
  は続けられる。ネイティブ拡張と `serve` への HTTP は比べて採らなかった)。
- プリフィルの一片を生成中のパスに混ぜるのは密なモデルだけ (`--mix auto`、8.63、8.64。前提: 27B で約 3% 速く、MoE では
  差がない: 35B-A3B で 0.5〜1% 速く、26B-A4B で 1〜1.7% 遅い)。

**残課題**

- さらに速くする案 (HISTORY 8.23。デコードは機械の上限にほぼ達している): Q3_K 級の量子化、thinking の量の制御。下書きの写しと
  2 段の出力 (8.24)、下書きのサンプリング (8.25)、文脈からの下書き (8.26) は済。
- 部分のメモを速いモデル (MoE) で取り、全体だけ 27B で書く review (将来の課題、ユーザーの判断 2026-11-19。精度の確認が要る)。
- 長い文脈の生成: 検証の行で K と V の読み込みを分け合うようにして、27B の 5.7 万トークンの review の生成が 3.7 → 5.7 tok/s
  (HISTORY 8.79)。attention は 1 行で 4.8 万キーを 1 層 3.7 ms (約 52 GB/s、読み出しの上限 80 GB/s の 3 分の 2) で、まだ
  詰める余地がある。
- 4 系列以上が並んで生成するときの投機 (3 系列までは済、HISTORY 8.56。プリフィルとデコードを同じパスに混ぜることも済、8.63)。
- ツール呼び出し、画像、`stop` の文字列。Q5_K と IQ4_XS の MSL (Metal) の読み方。
- Mac (HISTORY 8.77): 9B Q4_K_S での確認と計測、llama.cpp の Metal との比較、Apple 向けの `Tuning` の値 (780M のまま)。
  E4B のデコードは llama.cpp の 89% (HISTORY 8.97)。差は行列以外 (2〜4 ms) と、モデルの中での行列の読み出し (約 80 GB/s、
  単体では 88〜90) にある (HISTORY 8.98、並行ディスパッチは効いていない)。デコードの attention は MSL に
  した (HISTORY 8.103)。MTP なしの投機 (文脈からの下書き) を足した (HISTORY 8.109)。小さな演算の融合と GELU の 1 行の積への融合も足した (HISTORY 8.110)。f16 のタイルでの perplexity は未確認。
  MLX の attention だけとの差 (0.8B の 16,384 トークンで 6 層 3.7 秒対 2.9 秒、HISTORY 8.93)。
  `scripts/docs.sh` は macOS の bash 3.2 と `flock`、`bwrap` が無いので動かない。
- 行列コアの attention は 9B の 4k で 1 層 5.4 ms ほど (約 3.1 TFLOPS、行列コアの上限の 2 割強。読み込みが律速、HISTORY 8.33、
  8.47)。KV ヘッドを共有する q ヘッドで K と V の読み込みを分け合う余地がある (プリフィルの話。デコードと検証は 8.79 で分け合う)。
  読み込みを 1 つ先の積の前に出す形は効かなかった (レジスタが増えるほうが効く、HISTORY 8.138)。Gemma 4 の長い文脈 (6 万トークンで
  プリフィル 344 tok/s) はヘッド 512 の全文の層の attention が時間の大半で、長い文書を 1 回で読むときの次の的。
- 26B-A4B のプリフィルの残り (HISTORY 8.112、8.138): 同じ入力の積の丸めの共有は入れた (E4B と 35B-A3B で 1〜1.6%)。エキスパートの端数の
  タイルを 64 行で取る形は壁時計で差が出ず入れていない。`xquante` を「1 回丸めて集める」形にする、rmsnorm と丸めの融合はどれも約 1% の見積もりで未実施。
- Gemma 4 の窓の層のアリーナ (§3.2) は、系列あたりプリフィルの 1 パスぶんを次に足すまで持つ。巻き戻しの無いパスの直後に返せば
  26B-A4B で系列あたり 0.73 → 0.31 GB (計算値)。`scripts/docs.sh` の gemma4-26b は前の設定 (KV 32768、review は 24,000 トークンずつ、1 件ずつ) のまま:
  公開の PDF 3 件の review は `--parallel 3` で 899 → 700 秒、1 回で読む既定の分け方と合わせて 663 秒 (HISTORY 8.137)。
  35B-A3B の MTP 層。
  Gemma 4 の画像入力。Gemma 4 は入力の丸めの違いが層ごとに広がるので、`qwen_vs_cpu` の CPU は GPU と同じに埋め込みを bf16 に丸める (`Cpu::with_embedding(EmbeddingRows::LikeGpu)`、E4B で通る、HISTORY 8.108。HISTORY 8.39、8.40)。
- IQ4_XS の MTP つきのチャット (検証は複数行の GEMV) が Q4_K_S より遅いという 8.27 の記録は、8.90 の後に測り直していない
  (プリフィルは 8.90 で Q4_K_S より速くなった)。
