# frozen_string_literal: true

require "fileutils"

module Opokay
  # What the document commands share: where outputs go, and a document's title.
  module Documents
    module_function

    # [file, out] for each of `files`: with one, `out` (or `out_dir`, or nil: stdout); with many,
    # out_dir/NAME.SUFFIX.md (NAME: the file's stem, its whole name when another file has the
    # same stem). With `skip`, the files whose output exists are left out.
    def outputs(files, out:, out_dir:, suffix:, skip:)
      raise Error, "many files need --out-dir" unless files.size == 1 || out_dir

      FileUtils.mkdir_p(out_dir) if out_dir
      stem = ->(f) { File.basename(f, ".*") }
      files.filter_map do |f|
        dest =
          if out then out
          elsif out_dir
            base = files.count { |g| stem.(g) == stem.(f) } > 1 ? File.basename(f) : stem.(f)
            File.join(out_dir, "#{base}.#{suffix}.md")
          end
        if skip && dest && File.exist?(dest)
          $stderr.puts "[#{f}: skipped, #{dest} exists]"
          next
        end
        [f, dest]
      end
    end

    # The title in quotes, marked when it is a guess.
    def shown_title(doc) = doc["title_known"] ? "「#{doc["title"]}」" : "「#{doc["title"]}」 (a guess)"

    # The document's title: its own, else the model's answer to the worker's title_prompt
    # (greedy, without thinking), else the guess.
    def title_of(gen, doc)
      return doc["title"] if doc["title_known"]

      saved = [gen.think, gen.temp]
      gen.think, gen.temp = false, 0.0
      r = begin
        gen.ask(doc["title_prompt"], 128, kind: "title")
      ensure
        gen.think, gen.temp = saved
      end
      if (t = title_from_reply(r.text))
        gen.note(format("[title: 「%s」 (%.1f s)]", t, r.total_s))
        t
      else
        gen.note(format("[title: no answer (%.1f s), 「%s」 kept]", r.total_s, doc["title"]))
        doc["title"]
      end
    end

    # The title in a reply: its first line, without quotes or a label, or nil.
    def title_from_reply(reply)
      l = reply.lines.map(&:strip).find { |x| !x.empty? } or return nil
      l = l.sub(/\A#+/, "").strip.delete_prefix("**").delete_suffix("**").strip
      l = l.gsub(/\A\*+|\*+\z/, "").strip
      %w[書名： 書名: タイトル： タイトル:].each { |p| l = l.delete_prefix(p) }
      l = l.strip.gsub(/\A[「」『』"“”]+|[「」『』"“”]+\z/, "").strip
      l.empty? || l.length > 120 ? nil : l
    end

    # Writes `md` to `out` (or stdout).
    def write_out(gen, out, md)
      if out
        File.write(out, md)
        gen.note("[written to #{out}]")
      else
        $stdout.write(md)
        $stdout.flush
      end
    end
  end
end
