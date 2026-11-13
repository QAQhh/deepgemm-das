#!/usr/bin/env bash
set -euo pipefail
exec /opt/dtk/aillvm/bin/clang++ -x hip --rocm-path=/opt/dtk "$@"
