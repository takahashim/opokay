# frozen_string_literal: true

module Opokay
  # The replies of one document: asks with a system prompt (whose state the worker keeps for the
  # later asks), logged, with notes on stderr after the document's name when many are read.
  class Gen
    attr_accessor :think, :temp
    attr_reader :worker, :system, :name

    Ask = Data.define(:user, :max_new, :kind, :label)

    def initialize(worker, system:, think: false, temp: 0.7, seed: 0, log: nil, parallel: 1, name: nil)
      @worker = worker
      @system = system
      @think = think
      @temp = temp
      @seed = seed
      @log = log
      @parallel = parallel
      @name = name
    end

    def note(msg) = Gen.note_as(@name, msg)

    def self.note_as(name, msg) = $stderr.puts(name ? "[#{name}] #{msg}" : msg)

    # The reply to `user` (a Worker::Result).
    def ask(user, max_new, kind: "whole", label: "")
      ask_many([Ask.new(user:, max_new:, kind:, label:)]).first
    end

    # The replies to `asks`, submitted together (the engine generates up to its slots side by
    # side); the block gets each (index, result) as it ends.
    def ask_many(asks)
      replies = asks.map do |a|
        @worker.submit(messages: [{role: "system", content: @system}, {role: "user", content: a.user}],
                       max_new: a.max_new, think: @think, temp: @temp, top_p: 0.8, top_k: 20, seed: @seed,
                       keep: "system")
      end
      done = Queue.new
      waits = replies.each_with_index.map { |r, i| Thread.new { done << [i, (r.value rescue $!)] } }
      results = Array.new(asks.size)
      asks.size.times do
        i, r = done.pop
        raise r if r.is_a?(Exception)

        results[i] = r
        yield i, r if block_given?
      end
      waits.each(&:join)
      asks.zip(results).each { |a, r| @log&.record(r, kind: a.kind, label: a.label, together: asks.size) }
      results
    end

    # The replies to `asks`: one at a time, or with `parallel` > 1 all together (#ask_many).
    def ask_each(asks, &on_done)
      return ask_many(asks, &on_done) if @parallel > 1

      asks.each_with_index.map { |a, i| ask_many([a]) { |_, r| on_done&.call(i, r) }.first }
    end
  end
end
