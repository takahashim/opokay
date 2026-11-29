# frozen_string_literal: true

# The worker's requests on Qwen3.5-0.8B (the HF cache), on the CPU; skipped without the model or
# the release build. ruby -Ilib test/test_worker.rb
require "minitest/autorun"
require "tmpdir"
require_relative "../lib/opokay"

class TestWorker < Minitest::Test
  MODEL = Dir[File.expand_path("~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*")].first

  def setup
    skip "no Qwen3.5-0.8B in the HF cache" unless MODEL
    # (not any `opokay` on PATH: an installed one may be older than this checkout). Asked of
    # the binary picked rather than of the environment, so an empty OPOKAY_BIN, which
    # Worker.bin ignores, does not let one through.
    bin = Opokay::Worker.bin
    picked = bin == Opokay::Worker::BUILT || bin == ENV["OPOKAY_BIN"]
    skip "no release build (cargo build --release -p opokay) or OPOKAY_BIN" unless picked && File.executable?(bin)
    @w = Opokay::Worker.new(MODEL, "--cpu", log: nil)
  end

  def teardown = @w&.close

  def test_before_loading
    assert_equal "qwen", @w.format
    assert_equal [1, 2], @w.count(["こんにちは", "hello world"])
    r = @w.render([{role: "system", content: "S"}, {role: "user", content: "U"}])
    assert r["text"].start_with?("<|im_start|>system\nS<|im_end|>")
    ids = @w.tokenize(["こんにちは", "hello world", "<|im_start|>", ""])
    assert_equal [1, 2, 1, 0], ids.map(&:size)
    plain = @w.render([{role: "user", content: "U"}], generation_prompt: false)
    assert plain["text"].end_with?("U<|im_end|>\n")
    refute @w.render([{role: "user", content: "U"}])["text"].end_with?("U<|im_end|>\n")
    parts = @w.split([{title: "一", text: "あ" * 50}, {title: "二", text: "い" * 50}], 1000)
    assert_equal ["一 〜 二"], parts.map { _1["label"] }
    e = assert_raises(Opokay::Error) { @w.generate(messages: [{role: "user", content: "x"}]) }
    assert_match(/load the model first/, e.message)
  end

  def test_extract
    Dir.mktmpdir do |d|
      File.write(File.join(d, "a.md"), "# 題\n\n本文です。\n")
      File.write(File.join(d, "b.txt"), "見出しのない本文です。\n")
      a = @w.extract(File.join(d, "a.md"))
      assert_equal ["題", true, nil], a.values_at("title", "title_known", "title_prompt")
      b = @w.extract(File.join(d, "b.txt"))
      refute b["title_known"]
      assert_match(/書名/, b["title_prompt"])
    end
  end

  def test_generate_stream_keep_and_cancel
    @w.load(kv_tokens: 4096, slots: 2)
    sys = {role: "system", content: "短く答えてください。"}
    text = +""
    r = @w.generate(messages: [sys, {role: "user", content: "日本の首都は？"}], temp: 0, max_new: 20,
                    keep: "system") { text << _1 }
    assert_equal r.text, text
    assert_equal "stop", r.stop
    # (the next ask starts from the system prompt's state)
    long = @w.submit(messages: [sys, {role: "user", content: "1から100まで数えてください。"}], temp: 0, max_new: 300)
    long.cancel
    r2 = long.value
    assert_equal "cancelled", r2.stop
    assert_operator r2.reused_tokens, :>, 0
    assert_operator r2.output_tokens, :<, 300
  end
end
