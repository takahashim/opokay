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

- 済: フォーク、llama.cpp の基準取り、`crates/yaxen-qwen35` (f32 の CPU 参照、HF と一致)、
  Qwen のトークナイザ・チャットテンプレート (Qwen3.8)・サンプラー、設計案 (§8)、PLaMo の経路の削除 (§8.10)。
- P1 の途中: `QwenOps` と `Model<B>` は済 (CPU 参照は `Cpu` として実装、組み替え前とビット一致)。
  次は GPU の `QwenOps` 実装 (DeltaNet の 4 カーネル、attention の前処理と head_dim 256)。
  DeltaNet の逐次再帰は測って足りると確かめた (§8.1 の 2、`examples/deltanet_recurrence.rs`)。
- 決定 (§8.9): PLaMo の経路は持たない (消した。将来はさておき当面は無視する)。投機的デコードでは seed の
  再現性は要らない。用途は汎用チャット、サーバ API は指定なし。

## コマンド

```sh
cargo test --workspace                                   # 速いテスト (golden はモデルが無ければ skip)
cargo test --release -p yaxen-qwen35 -- --ignored --nocapture   # HF との一致 (0.8B、約 20 秒)
YAXEN_REQUIRE_GOLDEN=1 cargo test --release -p yaxen-qwen35 --test tokenizer
cargo test --release -p yaxen-backend-gpu -- --ignored     # GPU のカーネル単体テスト (実機、約 15 秒)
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
  unsloth/Qwen3.5-0.8B-GGUF の BF16、lmstudio-community/Qwen3.5-2B-GGUF と 4B-GGUF の Q8_0。
  パスは `ls -d ~/.cache/huggingface/hub/models--<org>--<name>/snapshots/*` で引く。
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
- 数値を文書に書くときは測ってから。見積もりは「見積もり」と書く。

## これまでの進め方

- 段階ごとに main へ直接コミットしてきた (remote は無い)。コミットメッセージは英語、文書は日本語。
- 大きなダウンロード (数 GB 以上) や設計の分かれ目は、ユーザーに確認してから進めてきた。
