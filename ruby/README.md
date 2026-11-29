# opokay の Ruby 版コマンド

文書のコマンドを Ruby で書くためのもの。モデルは `opokay worker` (Rust、子プロセス) が動かし、Ruby とは標準入出力の
JSON の行でやり取りする (ネットワークは使わない)。プロンプト、部分への分け方、出力の形、並べ方は Ruby の側にある。

```sh
cargo build --release -p opokay                        # worker を含む本体 (OPOKAY_BIN で別の場所も指せる)
ruby/exe/opokay-summarize MODEL.gguf BOOK.pdf -o OUT.md   # opokay summarize と同じ要約 (オプションも同じ)
ruby/exe/opokay-review MODEL.gguf ARTICLE.md [--prompt P.md]   # opokay review と同じ (既定のプロンプトは lib/opokay/prompts/review.md)
scripts/docs.sh run DIR review MODEL --ruby   # docs.sh から Ruby 版で (bwrap の中で Ruby ごと動く)
ruby -Iruby/lib ruby/test/test_worker.rb               # worker の要求のテスト (0.8B、CPU、約 2 秒)
```

- `lib/opokay/worker.rb`: `Opokay::Worker` (子プロセスと要求)。`extract`、`count`、`tokenize` (トークン列)、`split`、`render` (`generation_prompt: false` で assistant の始まりを付けない)、`load`、
  `submit` / `generate` (ブロックで生成中の文字)、`Reply#cancel`。要求はどのスレッドからでも出せ、生成中のものは
  エンジンがスロットの数まで並べる。
- `lib/opokay/gen.rb`: 1 文書の問い合わせ (システムプロンプトの状態の使い回し、ログ、メモ)。
- `lib/opokay/command.rb`: 文書のコマンドの共通部分 (オプション、読み込む前に文書を開いて分ける、KV の大きさ、文書を並べる)。
- `lib/opokay/summarize.rb`、`review.rb`: 要約と講評のプロンプトと段取り (Rust の `summarize.rs`、`review.rs` を写したもの)。
  講評の既定のプロンプトは `lib/opokay/prompts/review.md` (Rust の `review_prompt.md` の写し。これから先は Ruby の側を直す)。
- `lib/opokay/documents.rb`: 出力の置き場所、書名。`lib/opokay/run_log.rb`: `--log` (Rust と同じ形、`impl: "ruby"`)。

要求と応答の形は `crates/opokay/src/worker.rs` の冒頭にある。
