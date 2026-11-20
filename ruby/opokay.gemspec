# frozen_string_literal: true

Gem::Specification.new do |s|
  s.name = "opokay"
  s.version = "0.1.0"
  s.summary = "opokay's document commands in Ruby, with the model in `opokay worker`"
  s.authors = ["takahashim"]
  s.license = "MIT OR Apache-2.0"
  s.required_ruby_version = ">= 3.3"
  s.files = Dir["lib/**/*.rb", "lib/**/*.md", "exe/*"]
  s.bindir = "exe"
  s.executables = ["opokay-summarize", "opokay-review"]
end
