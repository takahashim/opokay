# frozen_string_literal: true

module Opokay
  # `opokay-review MODEL FILE... [--prompt PROMPT.md]`: the model reads a document with a prompt
  # of one's own (the system prompt; by default a technical article's first reading for an
  # editor, prompts/review.md) and writes what it asks for, as `opokay review` does. A document
  # longer than one part gives notes part by part, and the notes together the output.
  class Review < Command
    DEFAULT_PROMPT = File.expand_path("prompts/review.md", __dir__)
    # The longest document `auto` reads in one prompt (HISTORY 8.67), and the parts of a longer one.
    ONE_PROMPT = 64_000
    AUTO_PART = 16_000

    def self.command = "review"
    def self.suffix = "review"

    def self.define_options(p, x)
      x.merge!(prompt: nil, part_tokens: "auto", max_tokens: 6000, chars: 4000)
      p.on("--prompt FILE", "the instructions (the system prompt; by default an article's first reading)") { x[:prompt] = _1 }
      p.on("--part-tokens N", "tokens read in one prompt, or auto (the whole up to 64000, else parts of 16000)") do |v|
        x[:part_tokens] = v == "auto" ? "auto" : Integer(v)
      end
      p.on("--max-tokens N", Integer, "at most this many tokens of output (6000)") { x[:max_tokens] = _1 }
      p.on("--chars N", Integer, "about how many characters the output has (4000; 0: not asked)") { x[:chars] = _1 }
    end

    private

    def prompt = @prompt ||= File.read(@x[:prompt] || DEFAULT_PROMPT)

    def think_tokens = @o.think ? 8192 : 0

    def parts_of(w, doc)
      limit = @x[:part_tokens]
      if limit == "auto"
        total = w.count(doc["sections"].map { _1["text"] }).sum
        limit = total <= ONE_PROMPT ? [total, 1].max : AUTO_PART
      end
      w.split(doc["sections"], limit)
    end

    def need(w, longest) = longest + w.count([prompt]).first + 512 + @x[:max_tokens] + think_tokens

    def settings(total, parts, slots)
      {temp: @o.temp, think: @o.think, style: @o.style, seed: @o.seed, part_tokens: @x[:part_tokens],
       max_tokens: @x[:max_tokens], chars: @x[:chars], doc_tokens: total, parts: parts.size, parallel: slots,
       prompt: @x[:prompt] && File.basename(@x[:prompt])}
    end

    def system = prompt

    def note_of(file, doc, total, parts) = "[#{file}: #{Documents.shown_title(doc)}, #{total} tokens in #{parts.size} part(s)]"

    def dry_head(file, doc, total, parts) = "#{file}: #{Documents.shown_title(doc)}, #{total} tokens in #{parts.size} part(s)"

    # The request for an output of about `chars` characters (none for 0).
    def length(chars) = chars.zero? ? "" : "出力は全体で#{chars}字程度にしてください。"

    # The length asked of the whole from the parts' notes: half of --chars (HISTORY 8.68).
    def whole_length(chars) = chars.zero? ? "" : "メモの量にかかわらず、出力は全体で#{chars / 2}字程度に収めてください。"

    def write(g, file, doc, parts)
      title = Documents.title_of(g, doc)
      total = parts.sum { _1["tokens"] }
      md = +"# 「#{title}」\n\n(#{File.basename(file)}、#{total} トークン)\n\n"
      body =
        if parts.size == 1
          user = "以下が対象の文書「#{title}」です。指示に従って出力してください。#{length(@x[:chars])}#{style}\n\n---\n" \
                 "#{parts[0]["text"]}"
          r = g.ask(user, @x[:max_tokens] + think_tokens)
          g.note(format("[%d tokens read: %d characters in %.1f s]", parts[0]["tokens"], r.text.length, r.total_s))
          r.text
        else
          notes_to_whole(g, title, parts)
        end
      md << body << "\n"
    end

    def notes_to_whole(g, title, parts)
      asks = parts.each_with_index.map do |p, i|
        Gen::Ask.new(
          user: "以下は対象の文書「#{title}」の一部（#{i + 1}/#{parts.size}：#{p["label"]}）です。文書は長いので部分ごとに" \
                "読んでいます。この部分について、指示の出力内容の各項目に使えそうな材料（具体的な記述、主張、例、数値、コード、" \
                "印象的な箇所）を、項目ごとに箇条書きのメモにしてください。文書全体についての結論はまだ出さないでください。" \
                "#{length(@x[:chars] / 2)}\n\n---\n#{p["text"]}",
          max_new: @x[:max_tokens] / 2 + think_tokens, kind: "part", label: p["label"]
        )
      end
      replies = g.ask_each(asks) do |i, r|
        p = parts[i]
        g.note(format("[%d/%d] %s: %d tokens -> %d characters of notes (%.1f s)", i + 1, parts.size, p["label"],
                      p["tokens"], r.text.length, r.total_s))
      end
      notes = replies.each_with_index.map { |r, i| "### 部分 #{i + 1}（#{parts[i]["label"]}）のメモ\n#{r.text}" }
      user = "対象の文書「#{title}」は長いため、部分ごとに読んでメモを取りました。以下がそのメモです。これをもとに、" \
             "文書全体について指示に従って出力してください。メモは部分ごとに細かく取ってあるので、すべてを盛り込まず、" \
             "文書全体にとって重要なものを選んでください。#{whole_length(@x[:chars])}#{style}\n\n---\n#{notes.join("\n\n")}"
      r = g.ask(user, @x[:max_tokens] + think_tokens)
      g.note(format("[the whole from %d parts' notes: %d characters in %.1f s]", parts.size, r.text.length, r.total_s))
      r.text
    end
  end
end
