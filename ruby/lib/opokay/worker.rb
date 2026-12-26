# frozen_string_literal: true

require "json"
require "open3"

module Opokay
  class Error < StandardError; end

  # `opokay worker`: the model in a child process, JSON lines through its stdin and stdout
  # (crates/opokay/src/worker.rs). Requests can be made from many threads; replies in flight
  # are generated side by side by the engine, up to its slots.
  #
  #   Opokay::Worker.open(model, "--mtp", model) do |w|
  #     w.load(kv_tokens: 32768, slots: 2)
  #     r = w.generate(messages: [{role: "user", content: "..."}], max_new: 500) { |t| print t }
  #     r.text
  #   end
  class Worker
    PROTOCOL = 2

    # What a reply gave (the worker's `done`).
    Result = Data.define(:text, :reasoning, :stop, :prompt_tokens, :reused_tokens, :output_tokens,
                         :first_token_s, :total_s)

    # A reply in flight: #value waits for it (calling the block given to #submit with its
    # text as it comes, on the waiting thread).
    class Reply
      attr_reader :id

      def initialize(worker, id, queue, on_delta)
        @worker = worker
        @id = id
        @queue = queue
        @on_delta = on_delta
        @lock = Mutex.new
      end

      def value
        @lock.synchronize do
          return @value if defined?(@value)

          loop do
            msg = @queue.pop
            case msg["event"]
            when "delta" then @on_delta&.call(msg["text"])
            when "done"
              @value = Result.new(**Result.members.to_h { |k| [k, msg[k.to_s]] })
              return @value
            else raise Error, msg["message"] || "unexpected answer #{msg}"
            end
          end
        end
      end

      def cancel = @worker.send(:write, op: "cancel", target: @id)
    end

    # The repository's release build, for a checkout.
    BUILT = File.expand_path("../../../target/release/opokay", __dir__)

    # The binary a platform gem carries (script/build_gem.rb), of this gem's version.
    BUNDLED = File.expand_path("../../libexec/opokay", __dir__)

    # The opokay binary: $OPOKAY_BIN, else the repository's release build (a checkout), else the
    # one this gem carries (a platform gem), else `opokay` on PATH. The one carried comes before
    # PATH because it is the version this gem was released with (a newer `opokay` on PATH is
    # used by setting OPOKAY_BIN). It is skipped when it does not run here (a CPU without AVX2,
    # an older glibc), so that PATH still gets its turn. The release build when none of them is
    # there, for the error to name.
    def self.bin(env: ENV, built: BUILT, bundled: BUNDLED)
      given = env["OPOKAY_BIN"]
      return given if given && !given.empty?
      return built if File.executable?(built)
      return bundled if File.file?(bundled) && File.executable?(bundled) && runs?(bundled)

      dirs = env.fetch("PATH", "").split(File::PATH_SEPARATOR)
      dirs.map { |d| File.join(d, "opokay") }.find { |p| File.file?(p) && File.executable?(p) } || built
    end

    # Whether `bin --version` runs and succeeds (the binary a platform gem carries may not run on
    # this machine).
    def self.runs?(bin)
      _out, status = Open3.capture2e(bin, "--version")
      status.success?
    rescue SystemCallError
      false
    end

    # A worker on `model` (`args`: opokay's load options, as `"--mtp", path`), closed after
    # the block if one is given. `log` gets the worker's notes (stderr).
    def self.open(model, *args, log: $stderr, bin: self.bin)
      w = new(model, *args, log:, bin:)
      return w unless block_given?

      begin
        yield w
      ensure
        w.close
      end
    end

    attr_reader :info

    def initialize(model, *args, log: $stderr, bin: Worker.bin)
      unless File.executable?(bin)
        raise Error, "no opokay binary at #{bin} (the gems for arm64-darwin and x86_64-linux-gnu carry one; " \
                     "elsewhere cargo build --release -p opokay, then opokay on PATH or set OPOKAY_BIN)"
      end

      @stdin, @stdout, @stderr, @process = Open3.popen3(bin, "worker", model.to_s, *args.map(&:to_s))
      @lock = Mutex.new
      @pending = {}
      @next = 0
      @events = Queue.new
      @notes = Thread.new { @stderr.each_line { |l| log&.write(l) } }
      @reader = Thread.new { read_answers }
      @info = @events.pop
      unless @info["event"] == "ready" && @info["protocol"] == PROTOCOL
        close
        # A worker that started and answers another protocol is another version of opokay; one
        # that ended before it was ready says why on stderr (`log`).
        if @info["event"] == "ready"
          raise Error, "#{bin} speaks protocol #{@info["protocol"].inspect}, this gem #{PROTOCOL} " \
                       "(another version of opokay)"
        end
        raise Error, "the worker did not start (#{bin}): #{@info}"
      end
    end

    # The model's chat format: "qwen", "gemma4", "llama", "harmony" and so on (`Format::name`).
    def format = @info["format"]

    # The model's file name.
    def model = @info["model"]

    # A document's title, sections ({"title", "text"}) and, when it has no title of its own,
    # the request for one ("title_prompt").
    def extract(path) = call(op: "extract", path: path.to_s)

    # The token counts of `texts`.
    def count(texts) = call(op: "count", texts:)["counts"]

    # The token ids of each of `texts` (what `count` counts: added tokens such as `<|im_start|>` are
    # recognised, no BOS or EOS is added).
    def tokenize(texts) = call(op: "tokenize", texts:)["ids"]

    # `sections` ({title:, text:}) in parts of at most `limit` tokens, as summarize reads them
    # ({"label", "text", "tokens"}).
    def split(sections, limit) = call(op: "split", sections:, limit:)["parts"]

    # The prompt of `messages` in the model's chat template ({"text", "tokens"}); without
    # `generation_prompt` it ends with the last message, not with the start of the assistant's turn.
    def render(messages, think: false, generation_prompt: true) =
      call(op: "render", messages:, think:, generation_prompt:)

    # Loads the model, with a KV cache of `kv_tokens` over `slots` replies at once.
    def load(kv_tokens: nil, slots: nil, snapshots: nil)
      call(op: "load", kv_tokens:, slots:, snapshots:).compact
    end

    # Starts a reply to `messages` ([{role:, content:}]) or a rendered `prompt`. Options:
    # max_new, think, effort, temp, top_p, top_k, seed, keep ("system": the state after the
    # system prompt is kept for later asks). The block gets the text as it comes. A reply to
    # `messages` is trimmed, with its thinking apart (Result#reasoning); one to a `prompt` is the
    # text that follows it as it was generated, its first space included.
    def submit(messages: nil, prompt: nil, **opts, &on_delta)
      req = {op: "generate", messages:, prompt:, stream: !on_delta.nil?, **opts}.compact
      id, queue = enqueue
      write(id:, **req)
      Reply.new(self, id, queue, on_delta)
    end

    # The reply (a Result) to a request as #submit takes it.
    def generate(...) = submit(...).value

    # Ends the worker (after the replies in flight).
    def close
      return if @closed

      @closed = true
      begin
        write(op: "shutdown")
        @stdin.close
      rescue IOError, Errno::EPIPE
        nil
      end
      @reader.join
      @notes.join
      @process.value
    end

    private

    def call(**req)
      id, queue = enqueue
      write(id:, **req)
      msg = queue.pop
      raise Error, msg["message"] if msg["event"] == "error" || msg["event"] == "fatal"

      msg
    end

    def enqueue
      @lock.synchronize do
        id = (@next += 1)
        queue = Queue.new
        @pending[id] = queue
        [id, queue]
      end
    end

    def write(**req)
      line = JSON.generate(req)
      @lock.synchronize do
        raise Error, "the worker is closed" if @stdin.closed?

        @stdin.write(line, "\n")
        @stdin.flush
      end
    end

    def read_answers
      @stdout.each_line do |line|
        msg = JSON.parse(line)
        id = msg["id"]
        if msg["event"] == "fatal"
          fail_all(msg)
        elsif id.nil?
          @events << msg
        else
          final = msg["event"] != "delta"
          queue = @lock.synchronize { final ? @pending.delete(id) : @pending[id] }
          queue&.push(msg)
        end
      end
    ensure
      fail_all("event" => "error", "message" => "the worker ended")
      @events << {"event" => "ended"}
    end

    def fail_all(msg)
      queues = @lock.synchronize { @pending.values.tap { @pending.clear } }
      queues.each { |q| q << msg }
    end
  end
end
