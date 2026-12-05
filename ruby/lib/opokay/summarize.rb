# frozen_string_literal: true

module Opokay
  # `opokay-summarize MODEL FILE...`: the summary of PDF, EPUB or text files in Markdown (the
  # whole, then part by part), as `opokay summarize` writes it; the prompts are here.
  class Summarize < Command
    SYSTEM = "あなたは文書を正確に要約するアシスタントです。本文に書かれていないことは書かず、固有名詞や数値は本文のとおりに書いてください。"

    def self.command = "summarize"
    def self.suffix = "summary"

    def self.define_options(p, x)
      x.merge!(part_tokens: 12_000, part_chars: 400, summary_chars: 800, instruction: nil)
      p.on("--part-tokens N", Integer, "tokens of the document in one part (12000)") { x[:part_tokens] = _1 }
      p.on("--part-chars N", Integer, "about how many characters a part's summary takes (400)") { x[:part_chars] = _1 }
      p.on("--summary-chars N", Integer, "about how many characters the whole's takes (800)") { x[:summary_chars] = _1 }
      p.on("--instruction TEXT", "more to ask of every summary") { x[:instruction] = _1 }
    end

    private

    def parts_of(w, doc) = w.split(doc["sections"], @x[:part_tokens])

    # (the longest prompt: a part and the instructions, with its output)
    def need(_w, longest) = longest + 1024 + max_new(@x[:summary_chars])

    def settings(total, parts, slots)
      {temp: @o.temp, think: @o.think, style: @o.style, seed: @o.seed, part_tokens: @x[:part_tokens],
       part_chars: @x[:part_chars], summary_chars: @x[:summary_chars], doc_tokens: total, parts: parts.size,
       parallel: slots}
    end

    def system = "#{SYSTEM}#{style}"

    def note_of(file, doc, total, parts)
      "[#{file}: #{Documents.shown_title(doc)}, #{doc["sections"].size} sections, #{total} tokens in " \
        "#{parts.size} part#{parts.size == 1 ? "" : "s"}]"
    end

    def dry_head(file, doc, total, parts)
      "#{file}: #{Documents.shown_title(doc)}, #{doc["sections"].size} sections, #{total} tokens in #{parts.size} parts"
    end

    # Tokens a summary of about `chars` characters may take, with room for the thinking.
    def max_new(chars) = chars * 2 + 512 + (@o.think ? 4096 : 0)

    # Added to every prompt that asks for a summary, so that bullets in the Markdown are all of one kind.
    BULLETS = "箇条書きにする場合は、各項目を行頭の `* `（アスタリスクと半角の空白）で始める Markdown の箇条書きにし、`-` や `・`、番号は使わないでください。"

    def extra = @x[:instruction] ? "\n#{@x[:instruction]}" : ""

    def whole(chars)
      "文書全体の要約を#{chars}字程度で書いてください。続けて、主な論点や出来事を5〜10項目の箇条書きにしてください。" \
        "見出し（「要約」「箇条書き」など）は付けず、要約の段落、空行、箇条書きの順に書いてください。#{BULLETS}"
    end

    def write(g, file, doc, parts)
      title = Documents.title_of(g, doc)
      total = parts.sum { _1["tokens"] }
      md = +"# 「#{title}」の要約\n\n(#{File.basename(file)}、#{total} トークン、#{parts.size} 部分)\n\n"
      if parts.size == 1
        user = "以下は「#{title}」の本文です。#{whole(@x[:summary_chars])}#{extra}\n\n---\n#{parts[0]["text"]}"
        r = g.ask(user, max_new(@x[:summary_chars]))
        g.note(format("[the whole, %d tokens: %d characters in %.1f s]", parts[0]["tokens"], r.text.length, r.total_s))
        return md << r.text << "\n"
      end
      asks = parts.each_with_index.map do |p, i|
        Gen::Ask.new(
          user: "以下は「#{title}」の一部（#{i + 1}/#{parts.size}：#{p["label"]}）です。この部分の内容を、話の流れや主張、" \
                "重要な事実・数値・人物を落とさずに、#{@x[:part_chars]}字程度で要約してください。前置きや見出しは不要です。#{BULLETS}" \
                "#{extra}\n\n---\n#{p["text"]}",
          max_new: max_new(@x[:part_chars]), kind: "part", label: p["label"]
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
        if n <= @x[:part_tokens] || level.size <= 2
          user = "以下は「#{title}」を前から順に区切って要約したものです。これをもとに#{whole(@x[:summary_chars])}" \
                 "部分要約にないことは書かないでください。#{extra}\n\n---\n#{joined}"
          r = g.ask(user, max_new(@x[:summary_chars]))
          g.note(format("[the whole from %d summaries: %d characters in %.1f s]", level.size, r.text.length, r.total_s))
          md << "## 全体\n\n" << r.text << "\n\n## 部分ごとの要約\n"
          sums.each_with_index { |(l, s), i| md << "\n### #{i + 1}. #{l}\n\n#{s}\n" }
          return md
        end
        # (groups of summaries that fit in a prompt, each summarized again)
        groups = g.worker.split(level.map { |l, s| {title: l, text: s} }, @x[:part_tokens] / 2)
        asks = groups.map do |grp|
          Gen::Ask.new(
            user: "以下は「#{title}」の一部（#{grp["label"]}）を区切って要約したものです。これらをまとめて" \
                  "#{@x[:part_chars] * 2}字程度の要約にしてください。前置きや見出しは不要です。#{BULLETS}#{extra}\n\n---\n#{grp["text"]}",
            max_new: max_new(@x[:part_chars] * 2), kind: "group", label: grp["label"]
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
