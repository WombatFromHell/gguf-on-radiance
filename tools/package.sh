#!/bin/bash
# tools/package.sh VERSION: the prebuilt release files, from a finished tools/build.sh. Writes to dist/:
#   gguf-on-radiance-VERSION-radiance-R-linux-x86_64-gfx1201.tar.gz, its .sha256, and plugin-manifest.json
# The tree must be clean and built at HEAD, so the manifest's commit is the one the binaries came from.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd); cd "$here"
ver=${1:?usage: tools/package.sh vX.Y.Z}
rad=2.10.1; radcommit=fb0b4a3c; abi=51
commit=$(git rev-parse HEAD)
[ "$(cat build/release/COMMIT)" = "$commit" ] || { echo "package: build/release is not a clean build of HEAD; run tools/build.sh" >&2; exit 1; }
name=gguf-on-radiance-$ver-radiance-$rad-linux-x86_64-gfx1201
rm -rf dist; t=dist/$name; mkdir -p "$t/convert/build/cmake" "$t/serve"
cp -r build/release/radiance_home "$t/"
cp -r build/cmake/radiance_home "$t/convert/build/cmake/"
cp -r build/stub_home "$t/convert/build/"
cp serve/coder-default.yaml serve/flash-next-iq3s.yaml serve/coder-default.env "$t/serve/"
cp LICENSE LICENSE.llama-cpp NOTICE NOTICE.radiance THIRD_PARTY.md "$t/"
cp "docs/releases/$ver.md" "$t/RELEASE-NOTES.md"
python3 -I - "$t" "$ver" "$commit" "$rad" "$radcommit" "$abi" <<'PY'
import hashlib, json, os, sys
t, ver, commit, rad, radcommit, abi = sys.argv[1:]
def plugins(home):
    return [dict(file=os.path.relpath(os.path.join(d, f), t), type=os.path.basename(d),
                 sha256=hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest())
            for d, _, fs in sorted(os.walk(os.path.join(t, home))) for f in sorted(fs) if f.endswith(".so")]
m = dict(name="gguf-on-radiance", version=ver, commit=commit, os="linux", arch="x86_64", gpu_targets=["gfx1201"],
         radiance=dict(version=rad, commit=radcommit, plugin_abi=int(abi), image="docker.io/stilldeadcode/radiance:" + rad),
         plugins=plugins("radiance_home"), conversion_only=plugins("convert"))
json.dump(m, open(os.path.join(t, "plugin-manifest.json"), "w"), indent=2)
PY
cp "$t/plugin-manifest.json" dist/
tar -C dist --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$(git log -1 --format=%ct)" -cf - "$name" | gzip -9n > "dist/$name.tar.gz"
(cd dist && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
ls -l dist; cat "dist/$name.tar.gz.sha256"
