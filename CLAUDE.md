# yaxen: 作業メモ (Claude Code 向け)

yaxus (PLaMo 3 翻訳サーバ、`~/git/yaxus`) からフォークした Rust の LLM 推論エンジン。最初の目標は
`Qwen/Qwen3.8-27B` (architecture `qwen35`: Gated DeltaNet + gated attention) の Q4_K_M を、この機械
(Ryzen 7 8745H / Radeon 780M、60 GiB 共有メモリ、GTT 上限 約 31 GiB) の GPU で動かすこと。
GitHub にはまだ公開していない (remote なし)。公開はユーザーの指示があってから。

## まず読むもの

- `DESIGN.md`: §2 (モデル)、§3 (yaxus から変えるところ)、§6 (CPU 参照実装)、§7 (トークナイザ等)、
  **§8 (GPU 実装の設計案)**。経緯の一次情報はここと git の履歴。
- `docs/llama-cpp-baseline.md`: llama.cpp での基準値、GGUF のテンソル構成、変換器が重みに行う変形。
- `docs/from-yaxus/`: yaxus の設計書と計測の記録 (編集しない。GPU カーネルの経緯はここ)。

## 現状 (2026-11-15 時点)

- **開発の中心は Qwen3.5-9B の Q4_K_M** (ユーザーの決定、`lmstudio-community/Qwen3.5-9B-GGUF`、§8.14)。27B は節目の検証用。

- 済: フォーク、llama.cpp の基準取り、`crates/yaxen-qwen35` (f32 の CPU 参照、HF と一致)、
  Qwen のトークナイザ・チャットテンプレート (Qwen3.8)・サンプラー、設計案 (§8)、PLaMo の経路の削除 (§8.10)。
- P1 済 (§8.11): `QwenOps`、`Model<B>`、CPU 参照 `Cpu`、GPU の `QwenGpu`。0.8B と 4B が GPU (f32 の経路) で CPU 参照と
  相対誤差 3e-6 以内で一致。
- P2 (§8.12): 27B の Q4_K_M が GPU で動き、greedy の出力が llama.cpp と同じ、PPL 5.5142 (llama.cpp 5.5196)。
  デコード 4.7 tok/s、プリフィル 92.0 tok/s (既定の GEMM は int8、ユーザーの決定)。llama.cpp は 4.53 / 86.6。
- 長い文脈のデコードは split-K で 16k でも 4.1 tok/s。長いプリフィルは遅い (16k で 38 tok/s、§8.12)。
- P3 (§8.13): スナップショット (会話の 2 ターン目以降は前のターンを流し直さない)、複数系列のエンジン、`yaxen` コマンド
  (`chat`、OpenAI 互換の `serve`)。
- MTP の投機 (§8.15): `yaxen chat/serve --mtp ~/.cache/yaxen/Qwen3.5-9B-mtp.safetensors` (27B は `--mtp` に同じ GGUF)。
  9B の greedy で 1.45 倍、温度 1.0 では 1.1〜2.2 倍。27B は日本語 1.8 倍 (8.7 tok/s)、コード 3 倍 (14 tok/s)。
- 9B の Q5_K は GPU で そのまま読む (§8.17)。9B 単体でデコード 14.4 tok/s、greedy は llama.cpp と一字一句同じ。
- プリフィルの attention はタイル化した (§8.19): 4k で llama.cpp と同等以上、16k で 1〜2 割遅い。
- 次の候補: KV の f16、16k のプリフィルの残りの差。出力行列の Q4_K 化はオプション (§8.16)。
- 決定 (§8.9): PLaMo の経路は持たない (消した。将来はさておき当面は無視する)。投機的デコードでは seed の
  再現性は要らない。用途は汎用チャット、サーバ API は指定なし。

## コマンド

```sh
cargo build --release -p yaxen && ./target/release/yaxen serve MODEL.gguf   # OpenAI 互換サーバ (127.0.0.1:8080)
cargo test --workspace                                   # 速いテスト (golden はモデルが無ければ skip)
cargo test --release -p yaxen-qwen35 -- --ignored --nocapture   # HF との一致 (0.8B、約 20 秒)
YAXEN_REQUIRE_GOLDEN=1 cargo test --release -p yaxen-qwen35 --test tokenizer
cargo test --release -p yaxen-backend-gpu -- --ignored --test-threads 1   # GPU のテスト (カーネル単体と qwen の GPU 対 CPU、0.8B)
YAXEN_QWEN35=MODEL cargo test --release -p yaxen-backend-gpu --test qwen_vs_cpu -- --ignored --nocapture
cargo run --release -p yaxen-backend-gpu --example qwen_timing -- MODEL [TOKENS] [--f32] [--gemm int8]   # GPU の速さ
cargo run --release -p yaxen-backend-gpu --example qwen_spec -- MODEL MTP.safetensors   # MTP の投機と普通の greedy の比較
cargo run --release -p yaxen-backend-gpu --example qwen_ppl -- MODEL FILE [--gemm int8]   # perplexity (llama-perplexity と同じ切り方)
cargo check --target wasm32-unknown-unknown -p yaxen-backend-gpu   # WebGPU の経路が壊れていないか
RUSTFLAGS="-D warnings" cargo clippy --workspace --all-targets  # CI と同じ
cargo fmt --all
cargo run --release -p yaxen-qwen35 --example chat -- MODEL [PROMPT]   # CPU で会話 (小さいモデル)
cargo run --release -p yaxen-qwen35 --example timing -- MODEL 256
cargo run --release -p yaxen-qwen35 --example bits -- MODEL   # logits のビットのダイジェスト (組み替えの前後で比べる)
```

golden テストの環境変数 (`crates/yaxen-qwen35/tests/golden.rs`):

- `YAXEN_QWEN35`: モデル (HF のディレクトリか GGUF)。既定は HF キャッシュの Qwen/Qwen3.5-0.8B。
- `YAXEN_QWEN35_GOLDEN`: golden ファイル。**絶対パス**で渡す (テストの cwd はクレートのディレクトリ)。
  4B なら `$PWD/tests/golden/logits_qwen35_4b.jsonl`。
- `YAXEN_QWEN35_LOSSY=1`: 量子化 GGUF のとき (許容誤差を緩める)。

## 置き場所

- モデル (HF キャッシュ `~/.cache/huggingface/hub`): Qwen/Qwen3.5-0.8B、Qwen/Qwen3.5-4B (safetensors)、
  Qwen/Qwen3.8-27B (トークナイザと設定だけ、重みなし)、lmstudio-community/Qwen3.8-27B-GGUF の Q4_K_M
  (yaxen の基準)、unsloth/Qwen3.8-27B-GGUF の UD-Q4_K_M (IQ 系の型を含むので yaxen では読めない)、
  unsloth/Qwen3.5-0.8B-GGUF の BF16、lmstudio-community/Qwen3.5-2B-GGUF と 4B-GGUF の Q8_0、lmstudio-community/Qwen3.5-9B-GGUF の Q4_K_M (開発の中心)。
  パスは `ls -d ~/.cache/huggingface/hub/models--<org>--<name>/snapshots/*` で引く。
- 9B の MTP 層: `~/.cache/yaxen/Qwen3.5-9B-mtp.safetensors` (HF の safetensors から `mtp.*` だけを範囲指定で取り寄せた)。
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
- WGSL でレジスタ配列をループ変数で引くと、Mesa が比較と選択の連鎖にして遅くなる (§8.1 の 2)。添字は定数に。
- example を変えたら `cargo build --release --examples` してから `./target/release/examples/...` を動かす (古いバイナリで測った失敗がある)。
- WGSL の予約語 (`meta`、`active` など) は naga で弾かれる。新しいカーネルは `kernels::qwen_kernels_parse_and_validate` に足す。
- ワークグループのメモリで、同じ wave のレーンが 128 バイトおきに読むと 8 重のバンク衝突になる (§8.19)。
- 数値を文書に書くときは測ってから。見積もりは「見積もり」と書く。

## これまでの進め方

- 段階ごとに main へ直接コミットしてきた (remote は無い)。コミットメッセージは英語、文書は日本語。
- 大きなダウンロード (数 GB 以上) や設計の分かれ目は、ユーザーに確認してから進めてきた。
