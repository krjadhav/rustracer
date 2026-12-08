#!/usr/bin/env bash
# Run all three backends with identical settings and print a Markdown
# table of Mrays/s. Usage: scripts/bench.sh [width height spp]
set -euo pipefail

WIDTH="${1:-1280}"
HEIGHT="${2:-720}"
SPP="${3:-64}"
BIN=target/release/rustracer

cargo build --release --quiet

echo "Machine: $(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m)"
echo "Settings: ${WIDTH}x${HEIGHT} @ ${SPP} spp, 10 max bounces, 9-sphere scene"
echo
echo "| backend | Mrays/s |"
echo "|---------|---------|"

for backend in scalar simd gpu; do
    # GPU numbers include one-time pipeline setup; at the default 64 spp
    # that is <2% of the total.
    mrays=$("$BIN" --backend "$backend" --width "$WIDTH" --height "$HEIGHT" \
        --spp "$SPP" --output "/tmp/rustracer_bench_${backend}.png" --quiet)
    printf "| %s | %s |\n" "$backend" "$mrays"
done
