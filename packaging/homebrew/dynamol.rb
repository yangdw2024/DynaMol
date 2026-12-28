class Dynamol < Formula
  desc "Clean-room Rust + CUDA molecular dynamics, PME-ML/MM, and OPV transport engine"
  homepage "https://github.com/yangdw2024/DynaMol"
  version "1.21.0"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/yangdw2024/DynaMol/releases/download/v1.21.0/dynamol-macos-arm64-cpu.tar.gz"
      sha256 "0000000000000000000000000000000000000000000000000000000000000000"
    else
      url "https://github.com/yangdw2024/DynaMol/releases/download/v1.21.0/dynamol-macos-x86_64-cpu.tar.gz"
      sha256 "0000000000000000000000000000000000000000000000000000000000000000"
    end
  end

  on_linux do
    if Hardware::CPU.intel?
      url "https://github.com/yangdw2024/DynaMol/releases/download/v1.21.0/dynamol-linux-x86_64-cpu.tar.gz"
      sha256 "0000000000000000000000000000000000000000000000000000000000000000"
    end
  end

  head "https://github.com/yangdw2024/DynaMol.git", branch: "main"

  on_system :linux, macos: :ventura_or_newer do
    if build.head?
      depends_on "rust" => :build
    end
  end

  def install
    if build.head?
      system "cargo", "build", "--release", "--locked", "-p", "dynamol-cli"
      libexec.install "target/release/dynamol"
    else
      libexec.install "dynamol"
    end
    if Pathname.new("examples").directory?
      (libexec/"examples").install Dir["examples/*"]
    end
    chmod 0755, libexec/"dynamol"
    bin.install_symlink libexec/"dynamol" => "dynamol"
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/dynamol --version")
    assert_match "PASS", shell_output("#{bin}/dynamol doctor")
  end
end
