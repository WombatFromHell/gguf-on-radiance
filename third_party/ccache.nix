# Vendored verbatim from flakeroot (lib/ccache.nix); see third_party/therock.nix header.

# Shared ccache plumbing for the features that compile a big C++/HIP tree (strata, caldera,
# radiance) and for hm-llama's cmake build: one env block, one directory guard, launcher flags.
#
# A sandbox build can reuse objects only through a directory nix binds into the sandbox
# (`sandbox-paths`) that the build users can write. Root creates each bucket by hand -- the parent
# /nix/var/cache/ccache is 0755 root:root, so a builder cannot mkdir there (measured) -- which is
# why the guard warns and falls back rather than failing the build.
{lib}: {
  # The bucket name follows pname, not the old pin name.
  env = bucket: {
    CCACHE_DIR = "/nix/var/cache/ccache/${bucket}";
    # Written by every build user, so keep objects group-readable: at 0644 a second build user can
    # read a hit but not write into the same bucket.
    CCACHE_UMASK = "007";
    # stdenv's cc-wrapper forwards -frandom-seed=<output hash>, which changes with every derivation
    # hash; without this a rebuild of the same source misses every object.
    CCACHE_SLOPPINESS = "random_seed";
    # Compress the objects and cap the shared directory.
    CCACHE_COMPRESS = "1";
    CCACHE_MAXSIZE = "4Gi";
  };

  # Runs before configure, in the shell that later runs cmake. Warns about the bucket, never fails:
  # an unusable one points CCACHE_DIR at a private dir under the build tree, so the launchers stay
  # safe and the build keeps going without reuse across builds.
  cacheDir = bucket: ''
    if ! command -v ccache >/dev/null 2>&1; then
      echo "ccache: not in PATH; building without a cache" >&2
    elif ! mkdir -p "$CCACHE_DIR" 2>/dev/null || [ ! -w "$CCACHE_DIR" ]; then
      echo "ccache: $CCACHE_DIR is not writable by the build users; root must run sudo install -d -m 02775 -g nixbld /nix/var/cache/ccache/${bucket}; using a private dir, no reuse" >&2
      export CCACHE_DIR="$NIX_BUILD_TOP/.ccache-${bucket}"
    elif [ "$(stat -c %G "$CCACHE_DIR")" != nixbld ] || [ ! -g "$CCACHE_DIR" ]; then
      # Objects are shared between the users of one group at one umask, so a bucket that is not
      # nixbld-owned and setgid says out loud that hits may not carry across builders.
      echo "ccache: $CCACHE_DIR is $(stat -c '%G:%a' "$CCACHE_DIR"), expected group nixbld mode 2775" >&2
    fi
  '';

  # HIP device code goes through CMAKE_HIP_COMPILER_LAUNCHER; the C++ launcher alone would leave it
  # uncached. The features pass this in their own cmake argv.
  hipLaunchers = "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_HIP_COMPILER_LAUNCHER=ccache";

  # llama.cpp's recipe builds its own cmake argv, so the launchers are appended as plain -D flags:
  # lib.cmakeFeature "C_COMPILER_LAUNCHER" spells -DC_COMPILER_LAUNCHER, which cmake ignores.
  cmakeFeatures = [
    "-DCMAKE_C_COMPILER_LAUNCHER=ccache"
    "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache"
  ];
}
