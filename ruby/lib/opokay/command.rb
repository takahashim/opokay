# frozen_string_literal: true

require "optparse"

module Opokay
  # What the document commands share (as opokay's summarize and review): the options, the
  # documents opened and split before loading, the KV cache sized from them, and the documents
  # read side by side on one worker. A command defines #suffix, #parts_of(w, doc), #need(w,
  # longest), #settings(doc_tokens, parts, slots), #system and #write(g, file, doc, parts).
  class Command
    Options = Struct.new(:think, :style, :temp, :seed, :out, :out_dir, :skip_existing, :dry_run, :log,
                         :parallel, :kv_tokens, :cpu, :mtp, :load_args, :extra, keyword_init: true)

    def self.main(argv)
      o = Options.new(think: false, style: "です・ます調（敬体）", temp: 0.7, seed: 0, skip_existing: false,
                      dry_run: false, parallel: 1, cpu: false, mtp: false, load_args: [], extra: {})
      parser = OptionParser.new
      parser.banner = "usage: #{File.basename($PROGRAM_NAME)} MODEL FILE... [options]"
      define_options(parser, o.extra)
      parser.on("--think", "let the model think first (slower)") { o.think = true }
      parser.on("--style TEXT", "the style asked of the output (empty: none)") { o.style = _1 }
      parser.on("--temp T", Float, "(0.7)") { o.temp = _1 }
      parser.on("--seed N", Integer, "(0)") { o.seed = _1 }
      parser.on("-o", "--out FILE", "the Markdown here (one file)") { o.out = _1 }
      parser.on("--out-dir DIR", "each document's Markdown here, as NAME.#{suffix}.md") { o.out_dir = _1 }
      parser.on("--skip-existing", "leave out the documents whose output exists") { o.skip_existing = true }
      parser.on("--dry-run", "only show the parts (without loading the model)") { o.dry_run = true }
      parser.on("--log FILE", "a line of JSON per reply") { o.log = _1 }
      parser.on("--parallel N", Integer, "parts (and documents) side by side (1)") { o.parallel = _1 }
      parser.on("--kv-tokens N", Integer, "the KV cache (by default what the longest prompt needs)") { o.kv_tokens = _1 }
      LoadOptions.define(parser, o)
      model, *files = parser.parse(argv)
      raise Error, parser.banner if model.nil? || files.empty?

      new(model, files, o).run
    end

    def self.define_options(_parser, _extra) = nil

    def self.suffix = raise(NotImplementedError)

    def initialize(model, files, opts)
      @model = model
      @files = files
      @o = opts
      @x = opts.extra
    end

    def suffix = self.class.suffix

    def run
      many = @files.size > 1
      raise Error, "-o is for one file; give --out-dir for many" if many && @o.out

      Worker.open(@model, *@o.load_args) do |w|
        return dry_run(w) if @o.dry_run

        todo = Documents.outputs(@files, out: @o.out, out_dir: @o.out_dir, suffix:, skip: @o.skip_existing)
        if todo.empty?
          $stderr.puts "[nothing to do: every output exists]"
          return
        end
        # (the documents read before loading, for the KV cache their longest part needs)
        # (with many, one that fails to open, a scanned PDF without text say, left out and counted)
        unread = 0
        docs = todo.filter_map do |file, out|
          doc = w.extract(file)
          {file:, out:, doc:, parts: parts_of(w, doc)}
        rescue StandardError => e
          raise unless many

          $stderr.puts "[#{File.basename(file)}] failed: #{e.message}"
          unread += 1
          nil
        end
        raise Error, "#{unread} of #{todo.size} documents failed" if docs.empty?

        longest = docs.flat_map { |d| d[:parts].map { _1["tokens"] } }.max || 0
        most = docs.sum { |d| d[:parts].size }
        kv, slots = Command.load_for(@o.kv_tokens, need(w, longest), @o.parallel, most)
        w.load(kv_tokens: kv, slots:, snapshots: 1)
        read_all(w, docs, slots, many, unread)
      end
    end

    # The KV cache and the slots for prompts of up to `need` tokens, `most` of them, `parallel`
    # side by side at most (as opokay's load_for).
    def self.load_for(kv_tokens, need, parallel, most)
      side = [[parallel, most].min, 1].max
      if kv_tokens
        raise Error, "the longest prompt and its output need --kv-tokens of at least #{need}" if need > kv_tokens

        fit = [kv_tokens / [need, 1].max, 1].max
        $stderr.puts "[--parallel #{side}: the KV cache holds #{fit} (--kv-tokens #{kv_tokens}, #{need} tokens each)]" if side > fit
        [kv_tokens, side.clamp(1, fit)]
      else
        kv = ((need * side + 1023) / 1024) * 1024
        $stderr.puts "[KV cache: #{kv} tokens, #{side} prompt(s) of up to #{need} with the output]"
        [kv, side]
      end
    end

    private

    # The documents, `slots` at a time with many (each on a thread of its own), one failing
    # without stopping the others.
    def read_all(w, docs, slots, many, unread = 0)
      queue = Queue.new
      docs.each { queue << _1 }
      queue.close
      failed = unread
      lock = Mutex.new
      Array.new([many ? slots : 1, docs.size].min) do
        Thread.new do
          while (d = queue.pop)
            name = many ? File.basename(d[:file]) : nil
            begin
              read_file(w, d, slots, name)
            rescue StandardError => e
              raise unless many

              $stderr.puts "[#{name}] failed: #{e.message}"
              lock.synchronize { failed += 1 }
            end
          end
        end
      end.each(&:join)
      raise Error, "#{failed} of #{docs.size + unread} documents failed" if failed > 0
    end

    def read_file(w, d, slots, name)
      file, out, doc, parts = d.values_at(:file, :out, :doc, :parts)
      total = parts.sum { _1["tokens"] }
      log = @o.log && RunLog.new(@o.log, command: self.class.command, document: file, worker: w, mtp: @o.mtp,
                                 cpu: @o.cpu, settings: settings(total, parts, slots))
      g = Gen.new(w, system:, think: @o.think, temp: @o.temp, seed: @o.seed, log:, parallel: slots, name:)
      g.note(note_of(file, doc, total, parts))
      Documents.write_out(g, out, write(g, file, doc, parts))
    ensure
      log&.close
    end

    def dry_run(w)
      @files.each do |f|
        doc = w.extract(f)
        parts = parts_of(w, doc)
        puts dry_head(f, doc, parts.sum { _1["tokens"] }, parts)
        parts.each_with_index do |p, i|
          puts "#{i + 1}. #{p["label"]} (#{p["tokens"]} tokens): #{p["text"][0, 60].tr("\n", " ")}…"
        end
      end
    end

    def style = @o.style.empty? ? "" : "文体は#{@o.style}で統一してください。"
  end
end
