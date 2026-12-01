# frozen_string_literal: true

require_relative "lib/opokay/version"

# The gem without the binary (platform "ruby"): it finds `opokay` through OPOKAY_BIN or PATH.
# A platform gem (arm64-darwin, x86_64-linux-gnu) is this with the release's binary in
# libexec/, put together by script/build_gem.rb.
Gem::Specification.new do |s|
  s.name = "opokay"
  s.version = Opokay::VERSION
  s.summary = "opokay from Ruby: requests to `opokay worker`, and the document commands on it"
  s.authors = ["takahashim"]
  s.license = "MIT OR Apache-2.0"
  s.homepage = "https://github.com/takahashim/opokay"
  s.metadata = {"rubygems_mfa_required" => "true"}
  s.required_ruby_version = ">= 3.3"
  # LICENSE-* and README.md are put beside this file by script/build_gem.rb.
  s.files = Dir["lib/**/*.rb", "lib/**/*.md", "exe/*", "LICENSE-*", "README.md"]
  s.bindir = "exe"
  s.executables = ["opokay-summarize", "opokay-review"]
end
