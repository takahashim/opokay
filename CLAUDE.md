# opokay: 作業メモ (Claude Code 向け)

yaxus (PLaMo 3 翻訳サーバ、`~/git/yaxus`) からフォークした Rust の LLM 推論エンジン。Qwen3.5 / Qwen3.8 (architecture
`qwen35`: Gated DeltaNet + gated attention) を、この機械 (Ryzen 7 8745H / Radeon 780M、60 GiB 共有メモリ、GTT 上限
約 31 GiB) の GPU で動かす。用途は汎用チャット (`opokay chat`、OpenAI 互換の `opokay serve`)。
2026-11-20 に yaxen から改名した (HISTORY 8.69、8.68 までの記録と venv の `yaxen-ref` は旧名のまま)。
GitHub (takahashim/opokay) に公開済みで、タグ `v*` で release.yml が macOS arm64 / Linux x86_64 の本体と gem を Release に付ける。RubyGems への push は PUBLISH_GEMS が "true" のときだけ。

## まず読むもの

- `DESIGN.md`: いまの設計 (モデル、`QwenOps` と状態、MTP の投機、エンジン、GPU のカーネル、精度、コマンド、性能、
  決定事項と残課題)。
- `HISTORY.md`: 経緯と計測を書いた順に残したもの (節番号はもとの設計メモのまま、書き換えない。新しい記録は末尾に 8.20 から)。
  文書の「HISTORY 8.12」はこの節。
- `docs/llama-cpp-baseline.md`: llama.cpp での基準値、GGUF のテンソル構成、変換器が重みに行う変形。
- `docs/from-yaxus/`: yaxus の設計書と計測の記録 (編集しない。GPU カーネルの経緯はここ)。
- `docs/rdna3_radeon780m_references.md`: RDNA3 / 780M の一次資料へのリンク集と、資料から読み取った 780M の数値 (8 節)。

## 現状 (2026-11-18 時点)

- **開発の中心は Qwen3.5-9B の Q4_K_S** (`unsloth/Qwen3.5-9B-GGUF`、ユーザーの決定、2026-11-17 に lmstudio の Q4_K_M から
  切り替え。速く perplexity も低い、HISTORY 8.27)。27B は節目の検証用。
- 9B と 27B が GPU で動き、llama.cpp と greedy の答えが一字一句同じ、perplexity も揃う。デコードは互角、プリフィルは 16k まで
  llama.cpp より速い (9B の Q4_K_S で 1.17〜1.19 倍、HISTORY 8.42。長い文脈は行列コアの attention、HISTORY 8.33)。MTP の投機で 9B は greedy 1.45 倍、27B は 1.8〜3 倍 (DESIGN §8)。
- KV の既定は f16 (ユーザーの決定、`--kv-f32` で f32)。
- 出力行列の粗い写し (Q2_K) で MTP の下書きと 2 段の出力 (HISTORY 8.24、`--exact-head` で切る)。9B の MTP つきで日本語 19〜21、
  コード 31〜34、thinking 25 tok/s。
- 下書きは MTP の分布から引く (投機的サンプリング、HISTORY 8.25、`--argmax-drafts` で argmax)。温度 1.0 の 9B で日本語 20〜22、
  コード 30〜32、thinking 31 tok/s。
- 文脈からの下書き (prompt lookup、最大 7 個、HISTORY 8.26): コードの編集で 9B 1.4 倍、27B 1.2 倍。
- MTP 層を Q4_K にする `--mtp-q4k` (HISTORY 8.29): greedy で 0〜6% 速いが受理率が少し下がり、既定は Q8 のまま (EAGLE-3 のドラフトだけ Q4_K が既定、HISTORY 8.142)。
- Q4_K_S 以外の量子化 (HISTORY 8.27、8.28): IQ4_XS、IQ3_XXS、IQ3_S、IQ2_S も GPU で読める。UD-IQ3_XXS はデコード 1.15 倍、
  perplexity 23% 悪い。9B の IQ4_XS はプリフィルが Q4_K_S より速い (512 で 404 対 382 tok/s、HISTORY 8.90。
  Q8 / Q4 / IQ4 の値の行に詰め物をして、2 のべきの間隔による衝突を避けた)。
- MoE の Qwen3.5-35B-A3B (Q4_K_M) も GPU で動く (HISTORY 8.30〜8.33): perplexity が llama.cpp と揃い、デコード 25 tok/s、プリフィル
  512 / 4k / 12k で 490 / 560 / 507 tok/s (llama.cpp 389 / 372 / 339、HISTORY 8.47)。
  長い文書の要約向け。MTP 層はまだ読まない。
- 文書の要約 `opokay summarize` (HISTORY 8.34): 35B-A3B で坊っちゃん全文 (EPUB、5.7 万トークン) が約 5 分。
  任意のプロンプトで読ませる `opokay review` (8.35、既定はユーザーの技術記事の下読みのプロンプト)。
- Gemma 4 26B-A4B (google の QAT Q4_0) も CPU と GPU で動く (HISTORY 8.38、8.39): greedy が llama.cpp と一字一句同じ、
  デコード 26〜29 tok/s、プリフィル 512 / 4k / 12k で 539 / 582 / 519 tok/s (llama.cpp 472 / 433 / 379、HISTORY 8.47。MoE はパス 2,048 行)。`chat`、`serve`、`summarize`、`review` で使える。
- Qwen2.5 (`qwen2`、HF のディレクトリと GGUF、確かめたのは Qwen2.5-0.5B) も読める (HISTORY 8.80、8.88): CPU が HF と一致、GPU が CPU と一致。
  torobi が merge した HF の配置を読むため (issue #2)。Mac (Metal) の `qwen_vs_cpu` は未確認。
- Llama 3.x (`llama`、HF のディレクトリと GGUF、`opokay convert` も、HISTORY 8.111): PR #32。Llama-3.2-1B-Instruct で確かめた: 変換が llama.cpp と 146 / 147 テンソルでバイト一致、テンプレートが HF と一致、perplexity が HF と 6 桁 (f32 経路)、greedy が HF f32 と 14 / 14 (CPU)。トークナイザは HF と llama.cpp に 46 万件で一致。3B (Llama-3.2-3B-Instruct、HISTORY 8.117): 変換が 254 / 255 テンソルでバイト一致、テンプレートが HF と 6 / 6、perplexity が HF と 4〜5 桁 (f32 経路)、greedy が HF f32 と 6 / 6 (CPU)。8B、K 量子化、Mac は未。
- 手元の書籍 6 ファイルでの試行 (HISTORY 8.55): 1 冊あたり summarize は 35B / Gemma で約 2.5 分、review は Gemma 5.5 分、35B 11 分、27B (`--mtp`) 24 分。27B の review は `--mtp --parallel 2 --kv-tokens 49152` で 2 冊 29 分 (HISTORY 8.56)。
- review の `--part-tokens` は既定 `auto` (64,000 トークンまで 1 回で読む、HISTORY 8.67)。summarize と review は `--kv-tokens` を渡さなければ文書から KV の大きさを決める。
- エンジンはプリフィルの一片を生成中の系列のパスに入れる (HISTORY 8.63、27B で重なる間が約 3% 速い)。
  MoE では効かないので既定 (`--mix auto`) では入れない (HISTORY 8.64)。
- Mac (Apple M2、16 GB) でも動く (HISTORY 8.77): macOS では wgpu の Metal が既定、`OPOKAY_DEVICE=metal` で wgpu を通さない
  Metal。0.8B でカーネルテスト、`qwen_vs_cpu`、chat と serve を確かめた。DeltaNet の更新を Apple では 32 列ずつに分けて
  デコード 7%、プリフィル 10〜17% 速い (HISTORY 8.78)。プリフィルの attention は Metal の 8x8 の simdgroup 行列で MSL の
  カーネル (0.8B の 16k で行ごとのカーネルの約 2 倍、mlx-lm の 8 ビットの約 94%。512 と 4k は mlx-lm より速い、HISTORY 8.92、8.93)。
  プリフィルの行列積は half のタイル (llama.cpp と同じ丸め、f32 のタイルより 11% 速い、`--gemm coop` で f32、HISTORY 8.97)。9B は未確認、載るのは 9B まで。
- Gemma 4 の窓つきの層の KV は別の小さなアリーナ (HISTORY 8.137、DESIGN §3.2): 26B-A4B はトークンあたり 240 KB → 全文の層 20 KB と系列あたり固定 0.73 GB (計算値)。出力のビットは前と同じ (`OPOKAY_KV_WINDOW=0` で前の配置)。`--kv-tokens 131072` も載り、6.4 万トークンまでの文書を 1 回で読める (4.9 万のプロンプトでプリフィル 377 tok/s、生成 16.6 tok/s)。公開の PDF 3 件の review は `--parallel 3` で 899 → 700 秒、1 回で読む既定の分け方と合わせて 663 秒。`scripts/docs.sh` の gemma4-26b の設定 (KV 32768、24,000 トークンずつ、1 件ずつ) はまだ前のまま (ユーザーの判断待ち)。
- 8.112 のプリフィルの残り 3 件を試した (HISTORY 8.138): 効いたのは同じ入力の積の丸めの共有 (`matmul_many`、E4B と 35B-A3B で 1〜1.6%) だけ。attention の先読みと、エキスパートの 64 行のタイルは効かず入れていない。
- Gemma 4 E4B (google の QAT Q4_0、5.15 GB) も CPU と GPU で動く (HISTORY 8.94): 密な FFN、層ごとの入力、KV の共有 (後ろの 18 層は
  前の層の KV を読む)。greedy が llama.cpp と一字一句同じ (HISTORY 8.95)。M2 でプリフィルは llama.cpp より速い (512 で 542〜552 対
  531〜537 tok/s、4,096 で 532〜538 対 447〜466、HISTORY 8.99)、デコードは 89% (1 トークン 42.1 対 37.3 ms、HISTORY 8.97)。26B-A4B はこの Mac に
  載らないので、Gemma の経路を変えたら 780M で確かめる。
- LLM-jp-4.2-8b-thinking (公式の Q4_K_M の GGUF、`llama` + Unigram のトークナイザ + Harmony のチャット、HISTORY 8.139): `chat`、`serve`、`summarize` が GPU で動く。トークナイザは HF と 4 万件で一致 (llama.cpp は改行を `<|unk|>` にするので合わない)、分布は llama.cpp と KLD 0.005 (llama.cpp の Vulkan 対 CPU と同じ)。プリフィル 512 / 4k / 12k で 386 / 339 / 259 tok/s (llama.cpp 299 / 282 / 241、HISTORY 8.140)、デコード 13.7 (2 段の出力で 15.4)。公式の EAGLE-3 のドラフトで投機 (`--mtp llm-jp-4.2-8b-thinking-eagle3 のディレクトリ`、ドラフトは Q4_K が既定で `--mtp-q8` で Q8 (ユーザーの決定、HISTORY 8.142)、`chat` では `--think` より前に書く、HISTORY 8.141): 23〜31 tok/s、受理率は llama.cpp と同じ。HF のディレクトリからの読み込みと HF の f32 との照合は未。
- Qwen4-35B-A3B (`qwen4_moe` / GGUF `qwen4exp`、2026-12-03 公開、HISTORY 8.118、8.120、8.121): CPU の参照実装 (f32、プリフィル 7〜8 tok/s、デコード 0.3〜0.4 秒/トークン) と **GPU** (780M、プリフィル 424 tok/s (512)、425 (4k)、381 (12k)、デコード 19〜20 tok/s (32k の文脈でも 18)、索引つき attention は KV ヘッドごと、デコードはキーの範囲を分けて並べる、HISTORY 8.123〜8.125)。極小の乱数モデルで HF と 1e-6 台 (CPU、`cargo test --release -p opokay-model --test qwen4`)、GPU の各演算は CPU と 1e-7 台 (`cargo test --release -p opokay-gpu --test qwen4_vs_cpu -- --ignored`)。実物の GGUF (UD-Q4_K_M、本体 23.7 GB と n-gram の表 11.5 GB の 2 ファイル、取得済み) は perplexity が llama.cpp と 0.06% 差 (窓 4,096、CPU も GPU も)。greedy は数値のゆれの範囲で分かれる (`examples/greedy`、`examples/ppl`)。チャットテンプレートは HF と一字一句一致 (HISTORY 8.122)、`chat` / `summarize` / `review` が GPU で動く (デコード 17〜19 tok/s、`summarize` の部分はプリフィル 160〜180 tok/s)。MTP の投機は `--mtp MODEL.gguf` (同じファイル、HISTORY 8.127、コードで 1.65 倍、説明文で 1.3 倍、日本語は 1.05〜1.3 倍)。`serve` の試験は未。参照の HF 実装は transformers の main (venv は scratchpad の `tfmain`)。llama.cpp は **`~/git/llama.cpp-new`** (12/8 の main、Vulkan、`llama-quantize` / `llama-imatrix` つき) が Qwen4 を読める (`~/git/llama.cpp` は 11/8 版のまま触らない)。
- Inkling 2 Mini (`inkling2_loop`、2026-12-09 に着手、HISTORY 8.132〜8.134、仕様は `docs/inkling2-spec.md`): **CPU の参照実装だけ** (`opokay-model/src/inkling2.rs`、`Backend` には未接続。`examples/inkling2_ppl`、5.5〜6.7 tok/s)。極小の乱数モデルが HF と 1e-5 台 (`cargo test --release -p opokay-model --test inkling2`)、実物の IQ4_NL の GGUF (17.6 GB、取得済み) の perplexity が llama.cpp-new と英語 0.06%、日本語 +0.4% (llama.cpp 自身の実行方法による幅 0.7%)。トークナイザ (`pre inkling2`) は llama.cpp と一致。チャットテンプレートと GPU はまだ。
- Mac には llama.cpp が Homebrew で入っている (`llama-server`、`llama-bench`。照合は `/completion` に生のプロンプトと温度 0)。
- 次の候補 (DESIGN §9): thinking の量の制御など。
- 決定事項は DESIGN §9 (PLaMo は持たない、投機では seed の再現性は要らない、プリフィルの GEMM は int8、KV は f16 など)。

## コマンド

```sh
cargo build --release -p opokay && ./target/release/opokay serve MODEL.gguf   # OpenAI 互換サーバ (127.0.0.1:8080)
./target/release/opokay convert HF_DIR -o MODEL.gguf [--outtype q8_0|q4_k_m|q4_k_s|q5_k_m|q5_k_s|q4_k|q5_k|q6_k] [--imatrix IM.gguf] [--no-chat-template]   # Qwen2 / Qwen2.5 / Llama の HF のディレクトリを GGUF に (Python 無し、HISTORY 8.85、8.111。K-quant は llama.cpp とバイト一致、HISTORY 8.119)
./target/release/opokay imatrix HF_DIR_or_GGUF TEXT.txt -o IM.gguf [--ctx 512] [--chunks N]   # 重要度行列 (CPU、llama.cpp の形式、HISTORY 8.119)
./target/release/opokay chat HF_DIR --lora ADAPTER_DIR "..."   # Qwen2 / Qwen2.5 に LoRA の adapter を読み込み時に足す (merge しない、HISTORY 8.86)
./target/release/opokay summarize MODEL.gguf BOOK.epub -o SUMMARY.md   # PDF / EPUB / テキストの要約 (--dry-run で分け方だけ)
./target/release/opokay review MODEL.gguf ARTICLE.md [--prompt P.md]   # 自分のプロンプトで読ませる (既定は技術記事の下読み)
./target/release/opokay summarize MODEL.gguf A.epub B.pdf ... --out-dir OUT --parallel 3 --skip-existing   # 多くの文書を並べて
# (summarize / review に --log RUNS.jsonl: 応答ごとのトークン数と秒数を追記、--parallel N: 部分と文書を N 個並べて生成、
#  --mtp 27B.gguf: 27B の MTP の投機 (lmstudio の 27B の GGUF に MTP 層が入っているので同じファイルを渡す。生成中が 3 系列までなら効く)
scripts/docs.sh run DIR summary|review|both MODEL [--tag T] [-- OPTS]   # DIR/pdf の文書を、モデルの名前 (scripts/docs.sh models) ごとに DIR/out/MODEL/TASK へ (出来ているものは飛ばす、GPU は順番待ち)
./target/release/opokay chat MODEL --file BOOK.pdf   # 文書について対話 (本文をシステムプロンプトに。Gemma 4 も `--kv-tokens` を上げれば長い本を読める、HISTORY 8.137)
./target/release/opokay ocr SCAN.pdf   # スキャンの PDF を ocr/STEM.txt に (NDL OCR-Lite のモデルを tract で、CPU。文字のない PDF は summarize などでも自動で)
scripts/docs.sh ocr DIR      # DIR/pdf のスキャンの PDF を opokay ocr で DIR/pdf/ocr/STEM.txt に (run も先に行う。opokay はこれを PDF の代わりに読む)
cargo test --release -p opokay-ocr --test ndl_samples -- --ignored   # NDL OCR-Lite の見本の PNG で Python 版と同じか
scripts/docs.sh status DIR   # 文書 x 出力の表 (字数と時間、DIR/out/INDEX.md にも書く)
ruby/exe/opokay-summarize MODEL FILE... [opokay summarize と同じオプション]   # Ruby 版 (モデルは opokay worker、ruby/README.md)
ruby/exe/opokay-review MODEL FILE... [opokay review と同じオプション]   # (scripts/docs.sh run ... --ruby でも)
ruby -Iruby/lib ruby/test/test_worker.rb   # worker の要求のテスト (0.8B、CPU)
ruby -Iruby/lib ruby/test/test_bin.rb      # 本体の探し方、gem の組み立て、require "opokay" の範囲 (モデル不要)
ruby ruby/script/build_gem.rb [PLATFORM BINARY] [-o DIR]   # gem を作る (本体なしの `ruby` gem、または platform gem。リリースは release.yml、リポジトリ変数 PUBLISH_GEMS が "true" のタグで RubyGems へ push)
cargo test --workspace                                   # 速いテスト (golden はモデルが無ければ skip)
cargo test --release -p opokay-model -- --ignored --nocapture   # HF との一致 (0.8B、約 20 秒)
OPOKAY_REQUIRE_GOLDEN=1 cargo test --release -p opokay-model --test tokenizer
cargo test --release -p opokay-gpu -- --ignored --test-threads 1   # GPU のテスト (カーネル単体と qwen の GPU 対 CPU、0.8B)
OPOKAY_QWEN35=MODEL cargo test --release -p opokay-gpu --test qwen_vs_cpu -- --ignored --nocapture   # (Gemma 4 なら window_arena_matches_the_whole_context が窓のアリーナと前の配置のビットを比べる)
cargo run --release -p opokay-gpu --example qwen_timing -- MODEL [TOKENS] [--f32] [--gemm int8] [--steps N]   # GPU の速さ (--steps 0 でプリフィルだけ)
GEMV_ROWS=1,2,4,8,16 cargo test --release -p opokay-gpu --test kernels gemv_single_timing -- --ignored --nocapture   # 行列 1 つの 16 行までのパスの時間 (gemm_coop_timing は 512 行)
cargo run --release -p opokay-gpu --example qwen_spec -- MODEL MTP.safetensors   # MTP の投機と普通の greedy の比較
cargo run --release -p opokay-gpu --example attn_bench -- [KEYS,..] [ROWS,..]   # デコードと検証の attention だけの時間 (27B の形、CUT=v/k で V か K のループを外す、WGS=N で分割)
cargo run --release -p opokay-gpu --example qwen_ppl -- MODEL FILE [--gemm int8]   # perplexity (llama-perplexity と同じ切り方)
cargo run --release -p opokay-gpu --example gpu_vs_cpu_split -- MODEL cpu OUT; ... MODEL gpu OUT [--tuned]   # qwen_vs_cpu の gpu_matches_cpu を 2 段で (31B は CPU と GPU を同時に持てない、HISTORY 8.115)
cargo run --release -p opokay-gpu --example score_forced -- MODEL IDS.json START [--f32|--cpu]   # 与えたトークン列の各位置の logprob (llama-server の n_probs と比べる)
cargo check --target wasm32-unknown-unknown -p opokay-gpu   # WebGPU の経路が壊れていないか
OPOKAY_DEVICE=metal cargo test --release -p opokay-gpu --test kernels -- --ignored --test-threads 1   # Mac: wgpu を通さない Metal で (付けなければ wgpu の Metal)
cargo test --release -p opokay-gpu --test gpu_probe -- --ignored --nocapture --test-threads 1   # GPU の特性 (帯域、演算の速さ)
RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets  # CI と同じ
cargo fmt --all
cargo run --release -p opokay-model --example chat -- MODEL [PROMPT]   # CPU で会話 (小さいモデル)
cargo run --release -p opokay-model --example timing -- MODEL 256
cargo run --release -p opokay-model --example bits -- MODEL   # logits のビットのダイジェスト (組み替えの前後で比べる)
cargo run --release -p opokay-gpu --example gpu_bits -- MODEL [--mtp HEAD] [--kv-f32] [--no-matrices]   # 同じものを GPU で (投機、巻き戻し、スナップショットも、HISTORY 8.143)
```

golden テストの環境変数 (`crates/opokay-model/tests/golden.rs`):

- `OPOKAY_QWEN35`: モデル (HF のディレクトリか GGUF)。既定は HF キャッシュの Qwen/Qwen3.5-0.8B。
- `OPOKAY_QWEN35_GOLDEN`: golden ファイル。**絶対パス**で渡す (テストの cwd はクレートのディレクトリ)。
  4B なら `$PWD/tests/golden/logits_qwen35_4b.jsonl`。
- `OPOKAY_QWEN35_LOSSY=1`: 量子化 GGUF のとき (許容誤差を緩める)。
- `OPOKAY_MTP`: `qwen_vs_cpu` の投機の 3 件が使うドラフト (MTP 層のファイルか EAGLE-3 のディレクトリ)。既定はモデル自身 (HF のディレクトリのとき)。

## 置き場所

- モデル (HF キャッシュ `~/.cache/huggingface/hub`): Qwen/Qwen3.5-0.8B、Qwen/Qwen3.5-4B (safetensors)、
  Qwen/Qwen3.8-27B (トークナイザと設定だけ、重みなし)、lmstudio-community/Qwen3.8-27B-GGUF の Q4_K_M
  (opokay の基準)、unsloth/Qwen3.8-27B-GGUF の UD-Q4_K_M (IQ 系の型を含むので opokay では読めない)、
  unsloth/Qwen3.5-0.8B-GGUF の BF16、unsloth/Qwen3.5-9B-GGUF の Q4_K_S (開発の中心)、IQ4_XS、UD-IQ3_XXS (HISTORY 8.27)、unsloth/Qwen3.5-35B-A3B-GGUF の Q4_K_M (MoE、HISTORY 8.30)、google/gemma-4-26B-A4B-it-qat-q4_0-gguf (HISTORY 8.38)、lmstudio-community/Qwen3.5-2B-GGUF と
  4B-GGUF の Q8_0、lmstudio-community/Qwen3.5-9B-GGUF の Q4_K_M (前の開発の中心、llama.cpp との一字一句の比較の記録はこれ)。
  パスは `ls -d ~/.cache/huggingface/hub/models--<org>--<name>/snapshots/*` で引く。
- 9B の MTP 層: `~/.cache/opokay/Qwen3.5-9B-mtp.safetensors` (HF の safetensors から `mtp.*` だけを範囲指定で取り寄せた)。
- NDL OCR-Lite: `~/.cache/opokay/ocr/ndlocr-lite` (GitHub の ndl-lab/ndlocr-lite、CC BY 4.0、ONNX のモデル込み)。`opokay ocr`
  は `src/model` と `src/config` だけを使う。Python 版の venv `~/.venvs/ndlocr` (requirements.txt から GUI の flet を除いて uv で
  入れた) は、Python 版との突き合わせ用 (HISTORY 8.75)。
- HF の参照実装用 Python: `~/.venvs/yaxen-ref/bin/python` (torch 2.15 CPU、transformers 5.23)。
  golden の生成スクリプトは `tests/golden/gen_*.py`。
- llama.cpp: `~/git/llama.cpp` (チェックアウトは触らない)、Vulkan ビルドは `build-vulkan/bin/`
  (`llama-bench`、`llama-cli`、`llama-perplexity`、`llama-server`)。GGUF の中身は `gguf-py` の `GGUFReader` で見られる。

## 落とし穴

- `hf download REPO --include A B` は最後のパターンしか効かなかった。ファイルは 1 つずつ `--include` で取る。
- edition 2024 では `gen` が予約語 (変数名に使えない)。
- Qwen3.5-0.8B と 2B は K ヘッドと V ヘッドが同数 (16/16) で、V ヘッドの順序 (GGUF は tiled、safetensors は grouped)
  を検証できない。順序の確認には 4B 以上 (16/32) を使う。
- Qwen3.5 の小さいモデルは `tie_word_embeddings: true`。27B は false。
- WGSL でレジスタ配列をループ変数で引くと、Mesa が比較と選択の連鎖にして遅くなる (HISTORY 8.1 の 2)。添字は定数に。
- `cargo build --release -p opokay --examples` は example だけを作り、`opokay` 本体は作り直さない (古い本体で測った失敗がある、
  HISTORY 8.56)。本体は `--examples` なしで `cargo build --release -p opokay`。
- example を変えたら `cargo build --release --examples` してから `./target/release/examples/...` を動かす (古いバイナリで測った失敗がある)。
- WGSL の予約語 (`meta`、`active` など) は naga で弾かれる。新しいカーネルは `kernels::qwen_kernels_parse_and_validate` に足す。
- ワークグループのメモリで、同じ wave のレーンが 128 バイトおきに読むと 8 重のバンク衝突になる (HISTORY 8.19)。
- 行列コア (WGSL の cooperative matrix) の演算は、ワークグループで一様な制御の流れの中でしか naga が通さない。780M の行列コアは
  0 との積でも B の値で丸めが変わる (マスクした位置の古い値が漏れる、HISTORY 8.33)。ISA は `RADV_DEBUG=shaders,shaderstats` で見られる。
- int8 の内積 (`v_dot4_i32_iu8`) は、入力 2 つと累積が別々のレジスタのとき、レジスタの番号の組み合わせで 1 命令 2.0〜4.0 サイクルと
  変わる (HISTORY 8.61)。合成カーネルの「内積だけ」の速さを内積の上限と読まない。
- `OPOKAY_PROFILE=2` は同期の間の最初の 2048 ディスパッチしか測らない (長いプリフィルは qwen_timing の `--sync-chunks`)。
- `OPOKAY_PROFILE=2` はディスパッチを 1 つずつ測るので、小さなカーネルの時間が大きく出る。種類ごとの壁時計の重さは
  `OPOKAY_ABLATE=名前の接頭辞,..` (そのディスパッチを飛ばす。`only:` でそれだけ残す。値は壊れる) で qwen_timing を測る (HISTORY 8.98)。
- `qwen_timing` のプリフィルには、`precompile` に入っていないカーネルの初回のコンパイルが入る (`OPOKAY_COMPILE_LOG=1` で見える)。
  新しいカーネルの比較が逆に出たらまずこれを疑う (HISTORY 8.43)。
- Mac の GPU のカーネルテストは長い (初回、wgpu の Metal で時間を測る 2 本を含め 28 分。ほとんどが Metal のシェーダの
  コンパイル)。16 GB の Mac では `qwen_vs_cpu` は 0.8B で (CPU と GPU の 2 つを持つので大きいモデルはスワップする)。
- この Mac の速さは時間帯で 2 割ほど揺れる (同じバイナリの chat で 60〜87 tok/s)。比べるときはバイナリを 2 つ作って交互に、
  4〜5 回ずつ測る (HISTORY 8.78)。
- Metal (wgpu 経由は fast math) では、引数の大きい `tanh` が NaN になる (Gemma の GELU で出た、HISTORY 8.94)。`tanh` の引数は
  ±10 に収める。CPU との食い違いは、層ごとの値を両方で出して最初にずれる所を探すのが早い。
- Mac で llama-bench の直後に測ると、ファイルから読む表 (E4B の層ごとの入力) や機械の熱で値が落ちる。比べるときは交互に 3〜5 回、
  カーネルだけなら `tests/kernels.rs` の `gemm_coop_timing` と `gemv_single_timing` (`GEMV_ROWS=1,2,4,8,16`) が揺れにくい (HISTORY 8.97)。
- half のタイルの行列積では、入力の最後のビットの違いが丸めをまたいで 1e-4 台の差になる (行ごとの attention はキーの区間の
  分け方がパスの行数で変わる)。「同じはず」の比較が 1e-4 台でずれたら、まず f32 のタイル (`--gemm coop`) で見る (HISTORY 8.97)。
- デコードの速さは文脈の長さで変わる。llama-bench の `tg64` は文脈が 64 トークンまでの値なので、比べるときは文脈を揃える
  (揃えずに「8 割」と読んだ失敗がある、HISTORY 8.96)。
- カーネルのテストで誤差を `fold(0f32, f32::max)` で取ると NaN が落ちる (`f32::max` は NaN を無視する)。NaN の数を別に数える (HISTORY 8.102)。
- 数値を文書に書くときは測ってから。見積もりは「見積もり」と書く。

## これまでの進め方

- 段階ごとに main へ直接コミットしてきた (remote は無い)。コミットメッセージは英語、文書は日本語。
- 大きなダウンロード (数 GB 以上) や設計の分かれ目は、ユーザーに確認してから進めてきた。
- 計測や試行の記録は `HISTORY.md` の末尾に節を足し (書いた時点の記述として残す)、設計が変わったら `DESIGN.md` を
  いまの形に書き直す。
