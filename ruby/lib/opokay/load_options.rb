# frozen_string_literal: true

module Opokay
  # opokay's options for loading a model (LoadArgs in crates/opokay/src/main.rs), passed to the
  # worker as they are; --kv-tokens, --slots and --snapshots go with the `load` request instead.
  module LoadOptions
    WITH_VALUE = {"--mtp" => "PATH", "--drafts" => "N", "--context-drafts" => "N", "--output-quant" => "Q",
                  "--mix" => "auto|on|off"}.freeze
    FLAGS = %w[--cpu --fixed-drafts --argmax-drafts --mtp-q4k --mtp-q8 --kv-f32 --exact-head].freeze

    # Adds them to `parser`, collected in o.load_args (and o.cpu, o.mtp set).
    def self.define(parser, o)
      parser.separator("opokay's load options (see opokay summarize --help):")
      WITH_VALUE.each do |flag, arg|
        parser.on("#{flag} #{arg}") do |v|
          o.load_args.push(flag, v)
          o.mtp = true if flag == "--mtp"
        end
      end
      FLAGS.each do |flag|
        parser.on(flag) do
          o.load_args << flag
          o.cpu = true if flag == "--cpu"
        end
      end
    end
  end
end
