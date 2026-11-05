#!/usr/bin/env bash
set -euo pipefail

# Hand off only this pipeline/version's DeepGEMM wheel, before NMZ testing finishes.
package_url="${CI_API_V4_URL}/projects/${CI_PROJECT_ID}/packages/generic/deepgemm-ci-dtk${DTK_VERSION//./}-py${PY_VERSION}-torch${TORCH_VERSION}/${CI_PIPELINE_ID}/wheel.tar.gz"
archive="$(mktemp)"
trap 'rm -f "${archive}"' EXIT

case "$1" in
  upload)
    tar -czf "${archive}" dist/*manylinux*.whl dist/ci-target-sha
    curl -fsSL --connect-timeout 30 --max-time 300 --retry 3 --retry-delay 5 --retry-connrefused \
      --header "JOB-TOKEN: ${CI_JOB_TOKEN}" --upload-file "${archive}" "${package_url}"
    echo "DeepGEMM wheel published for pipeline ${CI_PIPELINE_ID}, torch ${TORCH_VERSION}"
    ;;
  download)
    # Match NMZ's 3-hour build/test limit; BW has another 3 hours for its own tests.
    wait_started=$SECONDS
    waiting_logged=0
    deadline=$((wait_started + 10800))
    while (( SECONDS < deadline )); do
      status="$(curl -sL --connect-timeout 30 --max-time 300 \
        --header "JOB-TOKEN: ${CI_JOB_TOKEN}" --output "${archive}" \
        --write-out '%{http_code}' "${package_url}")" || status=000
      case "${status}" in
        200)
          elapsed=$((SECONDS - wait_started))
          tar -xzf "${archive}"
          test -f dist/*manylinux*.whl
          test -s dist/ci-target-sha
          echo "Received NMZ wheel for pipeline ${CI_PIPELINE_ID}, torch ${TORCH_VERSION} (waited $((elapsed / 60))m $((elapsed % 60))s)"
          exit 0
          ;;
        000|404|408|429|5??)
          if (( waiting_logged == 0 )); then
            echo "Waiting for NMZ wheel (torch ${TORCH_VERSION}, HTTP ${status})"
            waiting_logged=1
          fi
          sleep 10
          ;;
        *)
          echo "Cannot download NMZ wheel: HTTP ${status}; check Package Registry access" >&2
          exit 1
          ;;
      esac
    done
    echo "Timed out waiting for NMZ wheel after 3 hours (torch ${TORCH_VERSION})" >&2
    exit 1
    ;;
  *)
    echo "Usage: $0 upload|download" >&2
    exit 2
    ;;
esac
