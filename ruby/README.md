# opokay for Ruby

The model runs in `opokay worker` (Rust, a child process), which talks to Ruby in lines of JSON over
standard input and output (no network). `require "opokay"` loads only those requests (`Opokay::Worker`);
a program that writes its own prompts needs nothing else.
The document commands are `require "opokay/commands"`: their prompts, how a document is split into
parts, the output's form and how documents run side by side live on the Ruby side.

The worker binary is `OPOKAY_BIN`, else the repository's release build (`target/release/opokay`), else
the one the gem carries (`libexec/opokay`), else `opokay` on the PATH.
The gem's binary comes before the PATH, so to use a newer `opokay` on the PATH, point `OPOKAY_BIN` at
it. (On a machine where the gem's binary does not run, such as a CPU without AVX2 or an old glibc, its
`--version` fails and the PATH is used.)
The platform gems for arm64-darwin and x86_64-linux-gnu carry the binary of the same version; the gem
for other platforms (`ruby`) carries none.
`.github/workflows/release.yml` builds the gems on a tag (`script/build_gem.rb`; it refuses when the
binary's `--version` differs from the gem's version).
They go to RubyGems only for a tag when the variable `PUBLISH_GEMS` is `true`, or when the workflow is
started by hand with `publish_gems` chosen.

```sh
cargo build --release -p opokay                        # the binary, worker included
ruby/exe/opokay-summarize MODEL.gguf BOOK.pdf -o OUT.md   # the summary of opokay summarize (same options)
ruby/exe/opokay-review MODEL.gguf ARTICLE.md [--prompt P.md]   # as opokay review (default prompt: lib/opokay/prompts/review.md)
scripts/docs.sh run DIR review MODEL --ruby   # the Ruby version from docs.sh (Ruby runs inside bwrap too)
ruby -Iruby/lib ruby/test/test_worker.rb               # tests of the worker's requests (0.8B, CPU, about 2 s)
ruby -Iruby/lib ruby/test/test_bin.rb                  # finding the binary, what require loads, building the gem (no model)
ruby ruby/script/build_gem.rb arm64-darwin target/release/opokay -o pkg   # a gem with the binary (pkg/opokay-0.1.2-arm64-darwin.gem)
```

- `lib/opokay/worker.rb`: `Opokay::Worker` (the child process and its requests). `extract`, `count`,
  `tokenize` (token ids), `split`, `render` (`generation_prompt: false` leaves out the start of the
  assistant's turn), `load`, `submit` / `generate` (the text as it is generated, to a block),
  `Reply#cancel`. Requests may come from any thread; the engine runs those generating side by side,
  up to its number of slots.
- `lib/opokay/commands.rb`: loads all of the following that the document commands use (`exe/` loads
  this).
- `lib/opokay/gen.rb`: the queries about one document (reusing the system prompt's state, the log,
  notes).
- `lib/opokay/command.rb`: what the document commands share (options, opening and splitting the
  documents before the model loads, the KV size, running documents side by side).
- `lib/opokay/summarize.rb`, `review.rb`: the prompts and steps of the summary and the review (copied
  from Rust's `summarize.rs` and `review.rs`).
  The review's default prompt is `lib/opokay/prompts/review.md` (a copy of Rust's `review_prompt.md`;
  from now on it is edited on the Ruby side).
- `lib/opokay/documents.rb`: where outputs go, document titles. `lib/opokay/run_log.rb`: `--log` (the
  same form as Rust's, with `impl: "ruby"`).

The requests and replies are described at the top of `crates/opokay/src/worker.rs`.
