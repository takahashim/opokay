# frozen_string_literal: true

require "optparse"

module Opokay
  # `opokay-summarize MODEL FILE...`: the summary of PDF, EPUB or text files in Markdown (the
  # whole, then part by part), as `opokay summarize` writes it; the prompts are here.
  class Summarize
    SYSTEM = "あなたは文書を正確に要約するアシスタントです。本文に書かれていないことは書かず、固有名詞や数値は本文のとおりに書いてください。"

    Options = Struct.new(:part_tokens, :part_chars, :summary_chars, :instruction, :think, :style, :temp, :seed,
                         :out, :out_dir, :skip_existing, :dry_run, :log, :parallel, :kv_tokens, :cpu, :mtp,
                         :load_args, keyword_init: true)

    def self.main(argv)
      o = Options.new(part_tokens: 12_000, part_chars: 400, summary_chars: 800, think: false,
                      style: "です・ます調（敬体）", temp: 0.7, seed: 0, skip_existing: false, dry_run: false,
                      parallel: 1, cpu: false, mtp: false, load_args: [])
      parser = OptionParser.new do |p|
        p.banner = "usage: opokay-summarize MODEL FILE... [options]"
        p.on("--part-tokens N", Integer, "tokens of the document in one part (12000)") { o.part_tokens = _1 }
        p.on("--part-chars N", Integer, "about how many characters a part's summary takes (400)") { o.part_chars = _1 }
        p.on("--summary-chars N", Integer, "about how many characters the whole's takes (800)") { o.summary_chars = _1 }
        p.on("--instruction TEXT", "more to ask of every summary") { o.instruction = _1 }
        p.on("--think", "let the model think before each summary") { o.think = true }
        p.on("--style TEXT", "the style asked of the output (empty: none)") { o.style = _1 }
        p.on("--temp T", Float) { o.temp = _1 }
        p.on("--seed N", Integer) { o.seed = _1 }
        p.on("-o", "--out FILE", "the Markdown here (one file)") { o.out = _1 }
        p.on("--out-dir DIR", "each document's Markdown here, as NAME.summary.md") { o.out_dir = _1 }
        p.on("--skip-existing", "leave out the documents whose output exists") { o.skip_existing = true }
        p.on("--dry-run", "only show the parts (without loading the model)") { o.dry_run = true }
        p.on("--log FILE", "a line of JSON per reply") { o.log = _1 }
        p.on("--parallel N", Integer, "parts (and documents) side by side (1)") { o.parallel = _1 }
        p.on("--kv-tokens N", Integer, "the KV cache (by default what the longest prompt needs)") { o.kv_tokens = _1 }
      end
      LoadOptions.define(parser, o)
      model, *files = parser.parse(argv)
      raise Error, parser.banner if model.nil? || files.empty?

      new(model, files, o).run
    end

    def initialize(model, files, opts)
      @model = model
      @files = files
      @o = opts
    end

    def run
      many = @files.size > 1
      raise Error, "-o is for one file; give --out-dir for many" if many && @o.out

      Worker.open(@model, *@o.load_args) do |w|
        return dry_run(w) if @o.dry_run

        todo = Documents.outputs(@files, out: @o.out, out_dir: @o.out_dir, suffix: "summary", skip: @o.skip_existing)
        if todo.empty?
          $stderr.puts "[nothing to do: every output exists]"
          return
        end
        docs = todo.map do |file, out|
          doc = w.extract(file)
          {file:, out:, doc:, parts: w.split(doc["sections"], @o.part_tokens)}
        end
        longest = docs.flat_map { |d| d[:parts].map { _1["tokens"] } }.max || 0
        need = longest + 1024 + max_new(@o.summary_chars)
        most = docs.sum { |d| d[:parts].size }
        kv, slots = Summarize.load_for(@o.kv_tokens, need, @o.parallel, most)
        w.load(kv_tokens: kv, slots:, snapshots: 1)
        workers = many ? slots : 1
        queue = Queue.new
        docs.each { queue << _1 }
        queue.close
        failed = 0
        lock = Mutex.new
        Array.new([workers, docs.size].min) do
          Thread.new do
            while (d = queue.pop)
              name = many ? File.basename(d[:file]) : nil
              begin
                summarize_file(w, d, slots, name)
              rescue StandardError => e
                raise unless many

                $stderr.puts "[#{name}] failed: #{e.message}"
                lock.synchronize { failed += 1 }
              end
            end
          end
        end.each(&:join)
        raise Error, "#{failed} of #{docs.size} documents failed" if failed > 0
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

    def dry_run(w)
      @files.each do |f|
        doc = w.extract(f)
        parts = w.split(doc["sections"], @o.part_tokens)
        total = parts.sum { _1["tokens"] }
        puts "#{f}: #{Documents.shown_title(doc)}, #{doc["sections"].size} sections, #{total} tokens in #{parts.size} parts"
        parts.each_with_index do |p, i|
          puts "#{i + 1}. #{p["label"]} (#{p["tokens"]} tokens): #{p["text"][0, 60].tr("\n", " ")}…"
        end
      end
    end

    # Tokens a summary of about `chars` characters may take, with room for the thinking.
    def max_new(chars) = chars * 2 + 512 + (@o.think ? 4096 : 0)

    def extra = @o.instruction ? "\n#{@o.instruction}" : ""

    def style = @o.style.empty? ? "" : "文体は#{@o.style}で統一してください。"

    def summarize_file(w, d, slots, name)
      file, out, doc, parts = d.values_at(:file, :out, :doc, :parts)
      total = parts.sum { _1["tokens"] }
      log = @o.log && RunLog.new(@o.log, command: "summarize", document: file, worker: w, mtp: @o.mtp, cpu: @o.cpu,
                                 settings: {temp: @o.temp, think: @o.think, style: @o.style, seed: @o.seed,
                                            part_tokens: @o.part_tokens, part_chars: @o.part_chars,
                                            summary_chars: @o.summary_chars, doc_tokens: total, parts: parts.size,
                                            parallel: slots})
      g = Gen.new(w, system: "#{SYSTEM}#{style}", think: @o.think, temp: @o.temp, seed: @o.seed, log:,
                     parallel: slots, name:)
      g.note("[#{file}: #{Documents.shown_title(doc)}, #{doc["sections"].size} sections, #{total} tokens in " \
             "#{parts.size} part#{parts.size == 1 ? "" : "s"}]")
      md = summarize(g, file, doc, parts)
      Documents.write_out(g, out, md)
    ensure
      log&.close
    end

    def whole(chars)
      "文書全体の要約を#{chars}字程度で書いてください。続けて、主な論点や出来事を5〜10項目の箇条書きにしてください。" \
        "見出し（「要約」「箇条書き」など）は付けず、要約の段落、空行、箇条書きの順に書いてください。"
    end

    def summarize(g, file, doc, parts)
      title = Documents.title_of(g, doc)
      total = parts.sum { _1["tokens"] }
      md = +"# 「#{title}」の要約\n\n(#{File.basename(file)}、#{total} トークン、#{parts.size} 部分)\n\n"
      if parts.size == 1
        user = "以下は「#{title}」の本文です。#{whole(@o.summary_chars)}#{extra}\n\n---\n#{parts[0]["text"]}"
        r = g.ask(user, max_new(@o.summary_chars))
        g.note(format("[the whole, %d tokens: %d characters in %.1f s]", parts[0]["tokens"], r.text.length, r.total_s))
        return md << r.text << "\n"
      end
      asks = parts.each_with_index.map do |p, i|
        Gen::Ask.new(
          user: "以下は「#{title}」の一部（#{i + 1}/#{parts.size}：#{p["label"]}）です。この部分の内容を、話の流れや主張、" \
                "重要な事実・数値・人物を落とさずに、#{@o.part_chars}字程度で要約してください。前置きや見出しは不要です。" \
                "#{extra}\n\n---\n#{p["text"]}",
          max_new: max_new(@o.part_chars), kind: "part", label: p["label"]
        )
      end
      replies = g.ask_each(asks) do |i, r|
        p = parts[i]
        g.note(format("[%d/%d] %s: %d tokens -> %d characters (%.1f s)", i + 1, parts.size, p["label"], p["tokens"],
                      r.text.length, r.total_s))
      end
      sums = parts.zip(replies).map { |p, r| [p["label"], r.text] }
      # The whole from the parts' summaries; in rounds while they are too long for one prompt.
      level = sums
      loop do
        joined = level.map { |l, s| "### #{l}\n#{s}" }.join("\n\n")
        n = g.worker.count([joined]).first
        if n <= @o.part_tokens || level.size <= 2
          user = "以下は「#{title}」を前から順に区切って要約したものです。これをもとに#{whole(@o.summary_chars)}" \
                 "部分要約にないことは書かないでください。#{extra}\n\n---\n#{joined}"
          r = g.ask(user, max_new(@o.summary_chars))
          g.note(format("[the whole from %d summaries: %d characters in %.1f s]", level.size, r.text.length, r.total_s))
          md << "## 全体\n\n" << r.text << "\n\n## 部分ごとの要約\n"
          sums.each_with_index { |(l, s), i| md << "\n### #{i + 1}. #{l}\n\n#{s}\n" }
          return md
        end
        # (groups of summaries that fit in a prompt, each summarized again)
        groups = g.worker.split(level.map { |l, s| {title: l, text: s} }, @o.part_tokens / 2)
        asks = groups.map do |grp|
          Gen::Ask.new(
            user: "以下は「#{title}」の一部（#{grp["label"]}）を区切って要約したものです。これらをまとめて" \
                  "#{@o.part_chars * 2}字程度の要約にしてください。前置きや見出しは不要です。#{extra}\n\n---\n#{grp["text"]}",
            max_new: max_new(@o.part_chars * 2), kind: "group", label: grp["label"]
          )
        end
        replies = g.ask_each(asks) do |i, r|
          g.note(format("[%s: %d characters in %.1f s]", groups[i]["label"], r.text.length, r.total_s))
        end
        nxt = groups.zip(replies).map { |grp, r| [grp["label"], r.text] }
        raise Error, "the summaries do not get shorter" unless nxt.size < level.size

        level = nxt
      end
    end
  end
end
