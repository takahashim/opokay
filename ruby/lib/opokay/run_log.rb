# frozen_string_literal: true

require "json"

module Opokay
  # `--log FILE.jsonl`: a line of JSON per reply, as opokay's own (crates/opokay/src/runlog.rs),
  # so that scripts/docs.sh status reads both.
  class RunLog
    def initialize(path, command:, document:, worker:, mtp:, cpu:, settings:)
      @file = File.open(path, "a")
      @lock = Mutex.new
      @base = {
        "command" => command, "document" => File.basename(document.to_s), "model" => worker.model,
        "mtp" => mtp, "device" => cpu ? "cpu" : "gpu", "impl" => "ruby", **settings.transform_keys(&:to_s)
      }
    end

    # Records reply `r` (a Worker::Result) of `kind` (whole, part, group, title) and `label`,
    # one of `together` asked together.
    def record(r, kind:, label: "", together: 1)
      decode_s = [r.total_s - r.first_token_s, 0.0].max
      line = @base.merge(
        "time" => Time.now.to_i, "kind" => kind, "label" => label,
        "prompt_tokens" => r.prompt_tokens, "reused_tokens" => r.reused_tokens, "output_tokens" => r.output_tokens,
        "chars" => r.text.length, "first_token_s" => r.first_token_s.round(3), "total_s" => r.total_s.round(3),
        "together" => together,
        "prefill_tok_s" => ((r.prompt_tokens - r.reused_tokens) / [r.first_token_s, 1e-9].max).round(3)
      )
      line["decode_tok_s"] = ((r.output_tokens - 1) / decode_s).round(3) if r.output_tokens > 1 && decode_s > 0
      @lock.synchronize do
        @file.puts(JSON.generate(line))
        @file.flush
      end
    end

    def close = @file.close
  end
end
