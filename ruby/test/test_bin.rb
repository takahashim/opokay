# frozen_string_literal: true

# Where the worker's binary is looked for, and what `require "opokay"` loads. Needs no model.

require "minitest/autorun"
require "rbconfig"
require "tmpdir"
require_relative "../lib/opokay"

class TestBin < Minitest::Test
  def executable(dir, name = "opokay")
    path = File.join(dir, name)
    File.write(path, "#!/bin/sh\n")
    File.chmod(0o755, path)
    path
  end

  def test_opokay_bin_comes_first
    Dir.mktmpdir do |d|
      built = executable(d, "built")
      assert_equal "/x/opokay", Opokay::Worker.bin(env: {"OPOKAY_BIN" => "/x/opokay"}, built:)
      assert_equal built, Opokay::Worker.bin(env: {"OPOKAY_BIN" => ""}, built:)
    end
  end

  def test_the_release_build_before_path
    Dir.mktmpdir do |d|
      built = executable(d, "built")
      executable(d)
      assert_equal built, Opokay::Worker.bin(env: {"PATH" => d}, built:)
    end
  end

  def test_path_without_a_release_build
    Dir.mktmpdir do |d|
      missing = File.join(d, "none")
      Dir.mkdir(File.join(d, "empty"))
      bin = File.join(d, "bin")
      Dir.mkdir(bin)
      found = executable(bin)
      path = [File.join(d, "empty"), bin].join(File::PATH_SEPARATOR)
      assert_equal found, Opokay::Worker.bin(env: {"PATH" => path}, built: missing)
      assert_equal missing, Opokay::Worker.bin(env: {"PATH" => File.join(d, "empty")}, built: missing)
    end
  end

  def test_require_opokay_loads_the_worker_alone
    lib = File.expand_path("../lib", __dir__)
    script = 'require "opokay"; p [defined?(Opokay::Worker), defined?(Opokay::Summarize)]; ' \
             'require "opokay/commands"; p [defined?(Opokay::Summarize), defined?(Opokay::Review)]'
    out = IO.popen([RbConfig.ruby, "-I", lib, "-e", script], &:read)
    assert_equal %(["constant", nil]\n["constant", "constant"]\n), out
  end

  # A stand-in for the binary: `body` after a shebang, whatever arguments it is given.
  def fake(dir, body)
    path = File.join(dir, "opokay")
    File.write(path, "#!/bin/sh\n#{body}\n")
    File.chmod(0o755, path)
    path
  end

  def test_another_protocol_is_named_as_another_version
    Dir.mktmpdir do |d|
      bin = fake(d, %(echo '{"event":"ready","protocol":1,"model":"m","format":"qwen"}'; cat > /dev/null))
      e = assert_raises(Opokay::Error) { Opokay::Worker.new("model", log: nil, bin:) }
      assert_equal "#{bin} speaks protocol 1, this gem #{Opokay::Worker::PROTOCOL} (another version of opokay)",
                   e.message
    end
  end

  def test_a_worker_that_ends_before_it_is_ready_is_not_blamed_on_the_protocol
    Dir.mktmpdir do |d|
      bin = fake(d, "exit 1")
      e = assert_raises(Opokay::Error) { Opokay::Worker.new("model", log: nil, bin:) }
      assert_match(/\Athe worker did not start \(#{Regexp.escape(bin)}\): /, e.message)
      refute_match(/protocol/, e.message)
    end
  end
end
