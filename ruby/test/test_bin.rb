# frozen_string_literal: true

# Where the worker's binary is looked for, and what `require "opokay"` loads. Needs no model.

require "minitest/autorun"
require "rbconfig"
require "tmpdir"
require "open3"
require "rubygems/package"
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

  # A platform gem's own binary: after a checkout's release build, before PATH.
  def test_the_binary_a_platform_gem_carries
    Dir.mktmpdir do |d|
      missing = File.join(d, "none")
      bundled = executable(d, "bundled")
      bin = File.join(d, "bin")
      Dir.mkdir(bin)
      executable(bin)
      assert_equal bundled, Opokay::Worker.bin(env: {"PATH" => bin}, built: missing, bundled:)
      built = executable(d, "built")
      assert_equal built, Opokay::Worker.bin(env: {"PATH" => bin}, built:, bundled:)
      assert_equal "/x/opokay", Opokay::Worker.bin(env: {"OPOKAY_BIN" => "/x/opokay"}, built:, bundled:)
    end
  end

  # A binary the gem carries that does not run here (another CPU or glibc) leaves it to PATH.
  def test_a_carried_binary_that_does_not_run_is_skipped
    Dir.mktmpdir do |d|
      missing = File.join(d, "none")
      bundled = fake(d, "exit 4")
      bin = File.join(d, "bin")
      Dir.mkdir(bin)
      found = executable(bin)
      assert_equal found, Opokay::Worker.bin(env: {"PATH" => bin}, built: missing, bundled:)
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
      assert_equal found, Opokay::Worker.bin(env: {"PATH" => path}, built: missing, bundled: missing)
      assert_equal missing, Opokay::Worker.bin(env: {"PATH" => File.join(d, "empty")}, built: missing, bundled: missing)
    end
  end

  # The gem and the binary a platform gem carries are released together, at the Cargo version.
  def test_the_gem_is_the_version_of_the_workspace
    cargo = File.read(File.expand_path("../../Cargo.toml", __dir__))
    workspace = cargo[/^\[workspace\.package\]\n(?:.*\n)*?version = "([^"]+)"/, 1]
    assert_equal workspace, Opokay::VERSION
  end

  def build_gem(*args, out:)
    script = File.expand_path("../script/build_gem.rb", __dir__)
    Open3.capture2e(RbConfig.ruby, script, *args, "-o", out)
  end

  def gem_spec_and_files(path)
    package = Gem::Package.new(path)
    [package.spec, package.contents]
  end

  def test_a_platform_gem_carries_the_binary
    Dir.mktmpdir do |d|
      bin = fake(d, %(echo "opokay #{Opokay::VERSION}"))
      out, status = build_gem("arm64-darwin", bin, out: d)
      assert status.success?, out
      spec, files = gem_spec_and_files(File.join(d, "opokay-#{Opokay::VERSION}-arm64-darwin.gem"))
      assert_equal "arm64-darwin", spec.platform.to_s
      assert_includes files, "libexec/opokay"
      assert_includes files, "lib/opokay/worker.rb"
      assert_includes files, "README.md"
      assert_includes files, "LICENSE-MIT"
      assert_includes files, "LICENSE-APACHE"
      refute File.exist?(File.expand_path("../libexec", __dir__)), "the build left ruby/libexec behind"
    end
  end

  def test_a_binary_of_another_version_is_refused
    Dir.mktmpdir do |d|
      bin = fake(d, %(echo "opokay 0.0.0"))
      out, status = build_gem("x86_64-linux-gnu", bin, out: d)
      refute status.success?
      assert_match(/says "opokay 0\.0\.0", not "opokay #{Regexp.escape(Opokay::VERSION)}"/, out)
      assert_empty Dir[File.join(d, "*.gem")]
    end
  end

  def test_the_gem_without_a_binary
    Dir.mktmpdir do |d|
      out, status = build_gem(out: d)
      assert status.success?, out
      spec, files = gem_spec_and_files(File.join(d, "opokay-#{Opokay::VERSION}.gem"))
      assert_equal "ruby", spec.platform.to_s
      refute_includes files, "libexec/opokay"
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
