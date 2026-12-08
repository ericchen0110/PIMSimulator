#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
data_dir="${repo_root}/data/real_sparse"
archive="${data_dir}/luxembourg_osm.tar.gz"
matrix="${data_dir}/luxembourg_osm.mtx"
url="https://sparse.tamu.edu/MM/DIMACS10/luxembourg_osm.tar.gz"
expected="ac6abe8ad3084416c4de5bd1bb8ec58f72d7d73e0dde633dd18925e2123af7cc"
mkdir -p "${data_dir}"

verify() {
    python3 -c 'import hashlib, pathlib, sys
if hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest() != sys.argv[2]:
    sys.exit("Unexpected SHA-256 for " + sys.argv[1])' "$1" "${expected}"
}

temporary="$(mktemp "${data_dir}/luxembourg_osm.XXXXXXXX.partial")"
trap 'unlink "${temporary}" 2>/dev/null || true' EXIT
if [[ ! -f "${archive}" ]]; then
    curl -fLsS --retry 2 --connect-timeout 20 -o "${temporary}" "${url}"
    verify "${temporary}"
    mv "${temporary}" "${archive}"
fi
verify "${archive}"
tar -xOzf "${archive}" luxembourg_osm/luxembourg_osm.mtx > "${temporary}"
mv "${temporary}" "${matrix}"
printf '%s\n' "${matrix}"
