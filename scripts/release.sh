#!/bin/sh
# Builds a release's files into dist/: the archives (GoReleaser), the worker
# wheel, the Windows installer and checksums.txt. semantic-release runs it
# with the version it picked from the commits; it then tags the commit and
# publishes the files to a GitHub release.
#
#   scripts/release.sh 0.1.0
#
# Needs go, uv, goreleaser, makensis and unzip.
set -eu

version=${1:?usage: scripts/release.sh <version>}
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

# The wheel carries the release version: install scripts fetch
# weightpack_worker-<version>-py3-none-any.whl.
wheel="weightpack_worker-$version-py3-none-any.whl"
sed -i.bak "s/^version = \".*\"/version = \"$version\"/" python/worker/pyproject.toml
rm -rf python/worker/dist
uv build --wheel --out-dir python/worker/dist python/worker
mv python/worker/pyproject.toml.bak python/worker/pyproject.toml
[ -f "python/worker/dist/$wheel" ] || { echo "release: uv built no $wheel" >&2; exit 1; }

# Archives and checksums. A snapshot build takes the version from
# WPK_VERSION and publishes nothing.
WPK_VERSION=$version goreleaser release --snapshot --clean

# The Windows installer bundles the Windows binaries and the wheel.
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT INT TERM
unzip -q "dist/weightpack_${version}_windows_amd64.zip" -d "$stage"
setup="weightpack_${version}_windows_amd64_setup.exe"
makensis -V2 -DVERSION="$version" -DBINDIR="$stage" -DWHEEL="$root/python/worker/dist/$wheel" \
	-DWHEELNAME="$wheel" -DOUTFILE="$root/dist/$setup" packaging/windows/weightpack.nsi
(cd dist && sha256sum "$setup" >>checksums.txt)

echo "release: built $version"
ls -l dist/*.tar.gz dist/*.zip "dist/$setup" dist/checksums.txt "python/worker/dist/$wheel"
