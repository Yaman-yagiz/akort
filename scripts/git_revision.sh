#!/usr/bin/env sh
#
# Source commit of the built images (build arg GIT_REVISION).
#
# Output: the 40-character commit; "-dirty" appended if the working tree is dirty
# (uncommitted or untracked changes). "unknown" if there is no git or no repository.
# The value goes into the OCI `org.opencontainers.image.revision` label and into
# AKORT_GIT_REVISION in the API/worker image; the repro bundle reads the commit from there.
set -eu
cd "$(dirname "$0")/.."
if ! sha="$(git rev-parse HEAD 2>/dev/null)"; then
  echo unknown
  exit 0
fi
if [ -n "$(git status --porcelain 2>/dev/null)" ]; then
  echo "${sha}-dirty"
else
  echo "$sha"
fi
