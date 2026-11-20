# frozen_string_literal: true

# opokay from Ruby: the model runs in `opokay worker` (Rust, a child process); the prompts, the
# parts and the outputs are written here.
module Opokay
end

require_relative "opokay/worker"
require_relative "opokay/run_log"
require_relative "opokay/gen"
require_relative "opokay/documents"
require_relative "opokay/load_options"
require_relative "opokay/command"
require_relative "opokay/summarize"
require_relative "opokay/review"
