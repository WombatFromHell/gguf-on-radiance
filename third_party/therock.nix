# Vendored verbatim from flakeroot (lib/therock.nix) so this fork stays self-contained:
# pure eval forbids absolute-path flake inputs, and a public fork should not depend on a private
# config repo. Re-copy when flakeroot lib/therock.nix changes.

# The ROCm toolchain every HIP engine in this repo builds against, in one definition: the TheRock
# SDK (tack pin `therock-nixos`), the cmake HIP flags, and the build environment. Consumed by
# hm-strata, hm-caldera and hm-radiance' _package.nix, so a ROCm bump or a flag change is one edit
# here, not three.
#
# ROCm 10.2 named on purpose: 10.2.0 is the manifest with a hash for gfx1201 (hm-strata's README
# measures against system ROCm 7.2.4). mkTheRock throws when a version or an arch has no hash, so
# an unsupported card fails at eval rather than in the compiler.
{lib}: {
  pkgs,
  tackPins,
  gpuTargets,
}: let
  rock = (import "${tackPins.therock-nixos}/lib" {inherit lib;}).mkTheRock {
    inherit pkgs;
    gfx = gpuTargets;
    version = "10.2.0";
  };

  # TheRock is self-contained: hipcc, headers and the BLAS libs all live under ${rock.sdk}, so no
  # per-package -I flags and one --rocm-path. Strata's and caldera's CMakeLists both do
  # find_package(hip REQUIRED) and locate the ROCm root from CMAKE_HIP_COMPILER, the same way, so
  # the same flags drive every engine here.
  hipFlags = builtins.concatStringsSep " " [
    "-DCMAKE_HIP_COMPILER=${rock.sdk}/lib/llvm/bin/clang++"
    "-DCMAKE_HIP_COMPILER_ROCM_ROOT=${rock.sdk}"
    "-DCMAKE_PREFIX_PATH=${rock.sdk}"
    "-DCMAKE_HIP_FLAGS='--rocm-path=${rock.sdk} --rocm-device-lib-path=${rock.sdk}/lib/llvm/amdgcn/bitcode'"
  ];

  # The engine's HIP environment. The ccache bucket is per-feature (the bucket name follows pname),
  # so each consumer merges its own: hipEnv // ccacheLib.env "<pname>".
  hipEnv = {
    HIP_PLATFORM = "amd";
    HIP_COMPILER = "clang";
    HIP_RUNTIME = "rocclr";
    ROCM_PATH = "${rock.sdk}";
    HIP_PATH = "${rock.sdk}";
  };
in {
  inherit rock hipFlags hipEnv;
}
