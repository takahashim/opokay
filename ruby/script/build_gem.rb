#!/usr/bin/env ruby
# frozen_string_literal: true

# Builds the opokay gem: the one without the binary (platform "ruby"), or with PLATFORM and
# BINARY a platform gem that carries BINARY as libexec/opokay, where Opokay::Worker.bin looks.
#
#   ruby ruby/script/build_gem.rb [-o DIR]                    # opokay-VERSION.gem
#   ruby ruby/script/build_gem.rb arm64-darwin BIN [-o DIR]   # opokay-VERSION-arm64-darwin.gem
#
# The binary has to say it is the gem's version (`opokay --version`), so it is run: build a
# platform gem on the platform itself, as .github/workflows/release.yml does.

require "fileutils"
require "open3"
require "optparse"
require "tmpdir"
require "rubygems"
require "rubygems/package"

out = Dir.pwd
OptionParser.new do |o|
  o.banner = "usage: build_gem.rb [PLATFORM BINARY] [-o DIR]"
  o.on("-o DIR", "where to write the gem (default: here)") { |d| out = File.expand_path(d) }
end.parse!(ARGV)
platform, binary = ARGV
abort "usage: build_gem.rb [PLATFORM BINARY] [-o DIR]" if ARGV.size > 2 || (platform && !binary)
binary &&= File.expand_path(binary)

root = File.expand_path("..", __dir__)
repo = File.expand_path("..", root)
FileUtils.mkdir_p(out)

# The gem is built from a copy of ruby/ in a temporary directory, with the license files and the
# README beside the gemspec and the binary in libexec/, so that a build never touches the tree.
Dir.mktmpdir("opokay-gem") do |stage|
  %w[lib exe opokay.gemspec].each { |f| FileUtils.cp_r(File.join(root, f), stage) }
  FileUtils.cp(File.join(root, "README.md"), stage)
  Dir[File.join(repo, "LICENSE-*")].each { |f| FileUtils.cp(f, stage) }

  Dir.chdir(stage) do
    spec = Gem::Specification.load("opokay.gemspec") || abort("could not load opokay.gemspec")
    if platform
      version, status = begin
        Open3.capture2e(binary, "--version")
      rescue SystemCallError => e
        abort "could not run #{binary}: #{e.message}"
      end
      # Cargo writes 0.2.0-rc1 where the gem has 0.2.0.pre.rc1: compare them as versions.
      said = version.strip.delete_prefix("opokay ")
      same = begin
        Gem::Version.new(said) == spec.version
      rescue ArgumentError
        false
      end
      unless status.success? && version.strip.start_with?("opokay ") && same
        abort "#{binary} says #{version.strip.inspect}, not \"opokay #{spec.version}\" (the gem's version)"
      end

      FileUtils.mkdir_p("libexec")
      FileUtils.cp(binary, "libexec/opokay")
      File.chmod(0o755, "libexec/opokay")
      spec.platform = Gem::Platform.new(platform)
      spec.files += ["libexec/opokay"]
    end

    built = Gem::Package.build(spec)
    FileUtils.mv(built, File.join(out, built))
    puts File.join(out, built)
  end
end
