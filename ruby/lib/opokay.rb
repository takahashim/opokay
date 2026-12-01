# frozen_string_literal: true

# opokay from Ruby: the model runs in `opokay worker` (Rust, a child process), and
# `Opokay::Worker` is the requests to it. That is all `require "opokay"` loads, for a program
# that writes its own prompts; the document commands are `require "opokay/commands"`.
module Opokay
end

require_relative "opokay/version"
require_relative "opokay/worker"
