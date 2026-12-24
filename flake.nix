# flake.nix -- build the gguf-on-radiance plugins against radiance 2.12.0 with TheRock's ROCm
# 10.2 SDK, reusing flakeroot's shared TheRock setup (lib/therock.nix) and ccache plumbing
# (lib/ccache.nix) -- the same wiring hm-radiance's _package.nix uses, minus the runtime closure
# surgery (this prefix is a build-time dependency, not a shipped binary) and with $out/lib/cmake
# kept, because the plugins' find_package(radiance) needs it.
#
# Consumer shape (hm-radiance: ~/.config/flakeroot/features/hm-radiance/): the same two
# derivations rebuilt from flakeroot's tack pins -- radianceSrc = tackPins.radiance, plugin src =
# tackPins."gguf-on-radiance", libs from ../../lib/{therock,ccache}.nix -- opt-in behind
# features.radiance.with-gguf.enable (_gguf_plugin.nix). Only pin resolution and the plugin src
# differ from this file; the build logic must stay identical between the two call sites, so mirror
# every change made here over there.
#
#   nix develop                 # interactive: hipcc/cmake/ninja, ROCM_PATH set
#   nix build                   # reproducible: radianceSdk -> plugins, .so under result/radiance_home
#
# third_party/ stays at those two lib files (re-copy when flakeroot changes); the one pin this
# build needs is inlined below rather than vendored as a lock file.

{
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  # No flakeroot input: pure eval forbids absolute-path flake inputs, and a public fork should not
  # depend on a private config repo (see the third_party/ note above).
    outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      lib = pkgs.lib;

      gpuTargets = [ "gfx1201" ];
      # The deployed engine's source: codeberg's v2.12.0 tag (rev pinned; the local tree is a
      # byte-identical snapshot of it apart from a .gitignore comment, verified 2026-12-21).
      # Not the flakeroot tack pin (stale at v2.11.0): the plugin must match the DEPLOYED
      # engine's ABI (52). Remote git + explicit rev is what pure eval accepts.
      radianceSrc = builtins.fetchTree
        { type = "git"; url = "https://codeberg.org/StillDeadcode/radiance";
          rev = "f9fd1a6055f90c04cbc45a3f25fcf0190c6fa7c2"; };
      # The one pin this build needs, inlined from flakeroot's tack lock (the resolver itself can
      # not run from a foreign flake; keep the fork's third_party/ to the two lib files). Update
      # the rev/narHash from flakeroot's .tack/pins.lock.json when therock-nixos moves.
      tackPins = {
        "therock-nixos" = builtins.fetchTree {
          type = "github"; owner = "lithinnon"; repo = "therock-nixos";
          rev = "2b58843114047c298284b21a738a7dcdf6317851";
          narHash = "sha256-SreBUSv6YXxdbvpCYrPQCvSRPrMy8gzIZDHSuMxCgC0=";
        };
        _meta.radiance.version = "2.12.0";
      };
      therockLib = (import ./third_party/therock.nix { inherit lib; })
        { inherit pkgs tackPins gpuTargets; };
      ccacheLib = import ./third_party/ccache.nix { inherit lib; };
      rock = therockLib.rock;

      commonDefs = builtins.concatStringsSep " " [
        "-DCMAKE_BUILD_TYPE=Release"
        "-DRAD_GPU_TARGETS='${builtins.concatStringsSep ";" gpuTargets}'"
        "-DRAD_BUILD_TESTS=OFF"
        "-DRAD_WITH_FFMPEG=OFF"
        therockLib.hipFlags
        ccacheLib.hipLaunchers
      ];

      # The engine prefix the plugins configure against: ABI headers, the radiance::abi target and
      # radiance-config.cmake. rad_add_plugin links only radiance::abi (header-only) plus
      # amdhip64, so no runtime closure management happens here.
      radianceSdk = pkgs.stdenv.mkDerivation {
        pname = "radiance-sdk";
        version = tackPins._meta.radiance.version;
        src = radianceSrc;

        # Same gcc format-security demotion as hm-radiance: inkling2 hands a runtime string to a
        # printf-style helper; upstream builds with clang.
        hardeningDisable = [ "format" ];

        nativeBuildInputs = [ pkgs.cmake pkgs.ninja pkgs.ccache ];
        env = therockLib.hipEnv // ccacheLib.env "radiance";
        dontUseCmakeConfigure = true;

        configurePhase = ''
          runHook preConfigure
          ${ccacheLib.cacheDir "radiance"}
          cmake -G Ninja -B build ${commonDefs} -DCMAKE_INSTALL_PREFIX=$out
          runHook postConfigure
        '';
        buildPhase = ''
          runHook preBuild
          cmake --build build -j $NIX_BUILD_CORES
          runHook postBuild
        '';
        installPhase = ''
          runHook preInstall
          DESTDIR= cmake --install build
          runHook postInstall
        '';

        doInstallCheck = true;
        installCheckPhase = ''
          runHook preInstallCheck
          for f in lib/cmake/radiance/radiance-config.cmake include/radiance/rad_abi.h; do
            [ -f "$out/$f" ] || { echo "radiance-sdk: missing $f" >&2; exit 1; }
          done
          runHook postInstallCheck
        '';

        meta = {
          description = "radiance install prefix (headers + cmake config) for out-of-tree plugins";
          homepage = "https://codeberg.org/StillDeadcode/radiance";
          license = lib.licenses.asl20;
          platforms = lib.platforms.linux;
        };
      };

      mkPlugins = { buildTarget ? null }: let
        # Which radiance_home kind a single-plugin build lands in (installCheck scope).
        checkKinds = if buildTarget == null then "kernels architectures quantizers"
          else { q4g_kernels = "kernels"; qwen4exp_gguf = "architectures"; ggufimport = "quantizers";
               museglimmer_gguf = "architectures"; }.${buildTarget};
      in pkgs.stdenv.mkDerivation {
        pname = "gguf-on-radiance-plugins";
        version = "0.1.4-abi52";

        # packTools: the pack-side python chain (skeleton -> drafter/gguflib/tokenizer/vision),
        # stdlib only, so a consumer can skeleton a GGUF beside rad-convert with no clone.
        outputs = [ "out" "packTools" ];
        # Only what cmake and packTools read: README/.pi edits must not re-trigger the derivation.
        src = lib.fileset.toSource {
          root = ./.;
          fileset = lib.fileset.unions [
            ./CMakeLists.txt ./exports.map ./plugins ./vendor
            ./tools/skeleton.py ./tools/drafter.py ./tools/gguflib.py ./tools/tokenizer.py ./tools/vision.py ./tools/ple_dequant.py ./tools/check_pack.py ./tools/mtp_gguf.py
          ];
        };

        nativeBuildInputs = [ pkgs.cmake pkgs.ninja pkgs.ccache pkgs.python3 ];
        env = therockLib.hipEnv // ccacheLib.env "gguf-on-radiance";
        dontUseCmakeConfigure = true;

        configurePhase = ''
          runHook preConfigure
          ${ccacheLib.cacheDir "gguf-on-radiance"}
          # Parallel LTO partitions for the fatbin device link (serial --lto-CGO3 gulp);
          # verify with: ps -eo args | grep '[l]to-partitions'. Drop if codegen diverges.
          # hipFlags carries its own -DCMAKE_PREFIX_PATH; ours (both prefixes) goes last, last -D wins.
          cmake -G Ninja -B build \
            ${therockLib.hipFlags} ${ccacheLib.hipLaunchers} \
            -DCMAKE_HIP_FLAGS_RELEASE="-flto-partitions=8" \
            '-DCMAKE_CXX_FLAGS=-DQ4G_I8' '-DCMAKE_HIP_FLAGS=-DQ4G_I8' \
            -DCMAKE_PREFIX_PATH="${rock.sdk};${radianceSdk}"
          runHook postConfigure
        '';
        buildPhase = ''
          runHook preBuild
          cmake --build build -j $NIX_BUILD_CORES ${lib.optionalString (buildTarget != null) "--target ${buildTarget}"}
          runHook postBuild
        '';
        # rad_add_plugin lands plugins in ${RAD_PLUGIN_OUT}/<kind> (default build/radiance_home).
        installPhase = ''
          runHook preInstall
          mkdir -p $out
          cp -r build/radiance_home $out/radiance_home

        mkdir -p "$packTools/bin"
        install -m755 tools/skeleton.py tools/drafter.py tools/gguflib.py tools/tokenizer.py tools/vision.py tools/ple_dequant.py tools/check_pack.py tools/mtp_gguf.py "$packTools/bin/"
        patchShebangs "$packTools/bin"
          runHook postInstall
        '';

        doInstallCheck = true;
        installCheckPhase = ''
          runHook preInstallCheck
          for kind in ${checkKinds}; do
            [ -n "$(find "$out/radiance_home/$kind" -name '*.so' -print -quit 2>/dev/null)" ] \
              || { echo "plugins: no .so under radiance_home/$kind" >&2; exit 1; }
          done
          ${lib.optionalString (lib.hasInfix "kernels" checkKinds) ''
          # Dispatch regression: q4g_plugin.cpp's T128 row names tqk6/tqk7 (the trellis experts).
          # A launcher switch that drops their cases compiles clean and then refuses every step at
          # issue (RAD_E_DTYPE), so assert the kernels for both types are actually emitted.
          for pair in "q4g_kernels.hip:gg_tiled_kernelILi19" "q4g_fam_gemv.hip:gg_gemv_kernelILi19" \
                      "q4g_kernels.hip:gg_tiled_kernelILi20" "q4g_fam_gemv.hip:gg_gemv_kernelILi20"; do
            obj="build/CMakeFiles/q4g_kernels.dir/plugins/q4g_kernels/''${pair%%:*}"
            [ "$(nm "$obj" 2>/dev/null | grep -c "''${pair##*:}")" -gt 0 ] || {
              echo "plugins: ''${pair##*:} not emitted from ''${pair%%:*} -- dispatch dropped a type" >&2; exit 1; }
          done
          ''}
          # The pack chain carries the MTP head: --mtp-gguf only appears once tools/mtp_gguf.py
          # imports, so one --help proves the flag and the module both shipped.
          PYTHONDONTWRITEBYTECODE=1 "$packTools/bin/skeleton.py" --help | grep -q -- --mtp-gguf
          runHook postInstallCheck
        '';

        meta = {
          description = "qwen4exp_gguf/museglimmer_gguf/q4g_kernels/ggufimport plugins for radiance, TheRock ROCm 10.2";
          license = lib.licenses.asl20;
          platforms = lib.platforms.linux;
        };
      };
      # T3 device check: compiles tests/tqk_device_check.cpp through the SAME TheRock hipcc,
      # ccache bucket and env as the plugin build, so consumers reproduce the check exactly
      # (nix build .#tqkDeviceCheck) and reruns hit ccache. The run needs the card, which the
      # sandbox lacks, so tests/tqk_device_check.sh only samples blocks and execs the binary.
      tqkDeviceCheck = pkgs.stdenv.mkDerivation {
        pname = "tqk-device-check";
        version = "0.1.4";
        src = lib.fileset.toSource {
          root = ./.;
          fileset = lib.fileset.unions [
            ./plugins/q4g_kernels ./plugins/q4g_ref/tqk_ref.h
            ./tests/tqk_device_check.cpp ./tests/wmma_shim.h
          ];
        };

        nativeBuildInputs = [ rock.sdk pkgs.ccache ];
        env = therockLib.hipEnv // ccacheLib.env "gguf-on-radiance";
        dontUseCmakeConfigure = true;

        buildPhase = ''
          runHook preBuild
          ${ccacheLib.cacheDir "gguf-on-radiance"}
          mkdir -p $out/bin
          # -O1: correctness check, not perf; ccache makes reruns free anyway.
          ccache -s
          # -c so the compile is cacheable (ccache skips compile+link invocations); link is trivial.
          ccache hipcc --offload-arch=${builtins.concatStringsSep " --offload-arch=" gpuTargets} \
            -O1 -std=c++20 -DQ4G_I8 \
            -Iplugins/q4g_kernels -Iplugins/q4g_ref -I${radianceSdk}/include/radiance \
            -include tests/wmma_shim.h -x hip -c tests/tqk_device_check.cpp -o tqk_device_check.o
          hipcc tqk_device_check.o -o $out/bin/tqk_device_check
          ccache -s
          runHook postBuild
        '';

        meta = {
          description = "Gg<T> trellis-decode device check vs the T1 host oracle (needs a GPU to run)";
          license = lib.licenses.asl20;
          platforms = lib.platforms.linux;
        };
      };

    in
    {
      packages.${system} = {
        inherit radianceSdk;
        default = mkPlugins {};
        # Single-plugin builds for fast iteration; the kernels pack is the slow (14 min) one.
        pluginKernels = mkPlugins { buildTarget = "q4g_kernels"; };
        pluginArch = mkPlugins { buildTarget = "qwen4exp_gguf"; };
        pluginQuant = mkPlugins { buildTarget = "ggufimport"; };
        tqkDeviceCheck = tqkDeviceCheck;
      };

      devShells.${system}.default = pkgs.mkShell {
        packages = [ rock.sdk pkgs.cmake pkgs.ninja pkgs.ccache pkgs.git pkgs.gcc14 ];
        env = therockLib.hipEnv;
        shellHook = ''
          echo "hipcc: $(hipcc --version 2>/dev/null | head -1)"
          echo "ROCM_PATH=$ROCM_PATH (TheRock $(basename "$ROCM_PATH"))"
          echo "reproducible build: nix build   (interactive: cmake -S . -B build -DCMAKE_PREFIX_PATH='${rock.sdk};${radianceSdk}' ${therockLib.hipFlags})"
        '';
      };
    };
}
