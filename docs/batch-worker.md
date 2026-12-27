# Build your Batch worker

Start here if you need an image for [Google Cloud Batch](deployment.md). You can
review and export locally without Docker or a registry. For cloud execution,
an operator builds the CPU worker once and shares its immutable reference
with authorised users. JunctionRL does not publish an official worker image.

Check `junctionrl_version` and `required_extra` in `plan.json`. These
instructions target 0.6.8. The worker checks the exact package version
before training. Keep the original image digest and journal for existing
attempts. Changing hidden widths requires a new plan and review. You can
reuse a verified image when its version, extra and backend still match.

This is a headless Linux AMD64 CPU image. The default entry point runs
a sweep. The exported Batch job overrides it to run the reviewed recipe.
Keep Workbench, `junctionrl study` and the operator journal on the
submitting machine. The image excludes the GUI modules used by the study CLI.

For an imported junction, use the same worker image as built-in scenarios.
Keep private networks, routes and workspaces out of the build context.
The operator stages approved sources inside the training files only after
[separate transfer consent](deployment.md#deploy-an-imported-junction).
The worker must have SUMO and its network reader. Its local compatibility
check runs before training and uses part of the task deadline. A successful
image check alone cannot qualify a particular junction.

## Build from a release

The [0.6.4 Linux worker check](https://github.com/ACabrejas/JunctionRL/actions/runs/52034680505)
verified the default TraCI image with the `experiment` extra at commit
`ec1d16aa741c6045336b9014e4d665c915e79244`. That result applies only
to the image built on that runner. The 0.6.8 checks use offline fixtures.
Qualify your own image, including any optional backend or extra, before
considering a paid run.

Use **Bash on a Linux x86-64 host** with tar, Python 3.10+, Docker Engine and
[Buildx](https://docs.docker.com/reference/cli/docker/buildx/build/).
The build downloads public dependencies and uses local disk. The separate
verifier runs synthetic training. Use one shell for all steps. Keep the
evidence directory private.

### Check the Docker destination

Before any pull or build, check for overrides in that shell. Keep the output
private. If any variable is set, verify where it points before continuing.

```bash
for key in DOCKER_HOST DOCKER_CONTEXT BUILDX_BUILDER; do
  printf '%s=%s\n' "$key" "${!key-<unset>}"
done
docker context show
docker context inspect "$(docker context show)" --format '{{.Endpoints.docker.Host}}'
```

Confirm the effective endpoint belongs to Docker Engine on this host, for
example `unix:///var/run/docker.sock`. **Stop if remote or unsure.** Buildx
can query configured builders when listing them. Proceed only if those
queries are authorised.

```bash
docker buildx ls
```

Check the selected builder marked `*` and any `BUILDX_BUILDER` override.
Verify every node's endpoint is local. For an endpoint shown as a context
name, inspect it with `docker context inspect NAME` using that name.
Stop before sending source to any remote or unrecognised builder.

### Prepare a private build directory

Run this setup once and then choose **one** source route.

```bash
set -euo pipefail
umask 077
version=0.6.8
evidence=$(mktemp -d)
printf 'Private evidence: %s\n' "$evidence"
mkdir "$evidence/source"
```

### Release archive without Git

From the [official release](https://github.com/ACabrejas/JunctionRL/releases/tag/v0.6.8)
download the named `junctionrl-0.6.8.tar.gz` asset and `SHA256SUMS` to
the current directory. Skip GitHub's automatically generated source archives.
Follow the tag's commit link and copy the full 40-character commit SHA.
For annotated tags use the commit the tag resolves to. The archive checksum
verifies file bytes and cannot supply this revision. Check the named entry
before extracting into the empty directory.

```bash
archive="junctionrl-$version.tar.gz"
awk -v name="$archive" '{sub(/\r$/, "")} $2 == name {print $1 "  " name; n++} END {exit n != 1}' \
  SHA256SUMS > "$evidence/source.sha256"
sha256sum --check --strict "$evidence/source.sha256"
read -rp "Paste the full commit SHA for v$version: " revision
[[ "$revision" =~ ^[0-9a-f]{40}$ ]] || exit 1
tar -xzf "$archive" --strip-components=1 -C "$evidence/source"
```

### Git checkout alternative

In a trusted checkout with the release tag available, confirm the printed
commit against the published release before continuing.

```bash
revision=$(git rev-parse --verify "v$version^{commit}")
printf 'Check this commit against the release before proceeding: %s\n' "$revision"
git archive "$revision" | tar -x -C "$evidence/source"
```

### Build either source

Edit the first two assignments below before running the block. Keep
`backend=traci` and `extra=experiment` for the default image. Choose
`extra=advanced` for algorithms requiring sb3-contrib. To evaluate
in-process SUMO separately, choose `backend=libsumo`. This requires the matching
[Linux libsumo wheel](https://pypi.org/project/libsumo/1.29.0/) and permits
one active simulation per Python process. Neither option changes the local
Workbench interpreter.

```bash
backend=traci
extra=experiment
cd "$evidence/source"
test -f examples/verify_container.py
test -f examples/configs/recorded-junction.yaml
base_tag=python:3.12-slim-bookworm
docker pull --platform linux/amd64 "$base_tag"
base=$(docker image inspect "$base_tag" --format '{{index .RepoDigests 0}}')
[[ "$base" =~ ^(docker.io/library/)?python@sha256:[a-f0-9]{64}$ ]] || exit 1
printf '%s\n' "$revision" "$base" "$backend" "$extra" > "$evidence/build.txt"
local_tag="junctionrl:verify-$revision-$backend-$extra-$$"
docker buildx build --platform linux/amd64 --load --tag "$local_tag" \
  --build-arg BASE_IMAGE="$base" --build-arg SOURCE_REVISION="$revision" \
  --build-arg JUNCTIONRL_BACKEND="$backend" --build-arg JUNCTIONRL_EXTRA="$extra" \
  . 2>&1 | tee "$evidence/build.log"
id=$(docker image inspect "$local_tag" --format '{{.Id}}')
printf '%s\n' "$id" > "$evidence/image-id"
docker run --rm --pull=never --network=none --entrypoint python "$id" \
  -I -m pip freeze --all > "$evidence/packages.txt"
```

The Dockerfile installs CPU PyTorch, caps numerical library threads and
checks that the selected SUMO backend imports. Inspect the source tree
before building. The build context includes package code and selected
data files. Keep private data and tokens out of those files and build
arguments. To repeat the build, reuse the recorded base
digest. Package indexes and Debian repositories can change, so retain the
qualified image for exact reuse.

## Qualify the local image

Run the verifier from the extracted source root using host Python with
assertions enabled. It uses only the standard library on the host. Keep
the adjacent `examples/configs/recorded-junction.yaml` fixture intact.
Docker must allow your user to run containers with a two-CPU limit and
bind-mount a writable local temporary directory. Use a fresh demo path.

```bash
python3 examples/verify_container.py "$id" --revision "$revision" \
  --version "$version" --backend "$backend" --extra "$extra" \
  --demo-run "$evidence/demo" 2>&1 | tee "$evidence/verification.log"
```

Stop on any error. The verifier checks Linux AMD64, the revision label and
extra, then uses the local image ID with networking and pulls disabled.
It interrupts a disposable sweep, checks recovery, relocation and failure,
and exercises explicit YAML training through checkpoint validation, held-out
evaluation and report verification. The learner in both examples is PPO.
If your study needs another learner, check it separately with the intended
extra and backend. The demo manifest records the package
version and runtime backend. A successful check qualifies that local image
for these examples only. It leaves registry access, Batch execution,
storage mounts, transfer, wall time and charges unverified. Compare backends
on matched workloads before drawing performance conclusions.

## Publish privately with separate approval

Proceed only with authorisation for registry changes, storage and network
costs. The Workbench spending switch and quote do not govern shell commands.
Use an existing private Docker repository in your chosen location. The
publisher needs Artifact Registry Writer and the Batch VM service account
needs Reader on that repository. The submitting operator may have a separate
identity. Confirm the existing signed-in gcloud identity and permissions with
your administrator. The [Docker credential helper](https://docs.cloud.google.com/artifact-registry/docs/docker/authentication)
command below updates your local Docker configuration for that host.

```bash
read -rp 'Registry location: ' location
read -rp 'Registry project ID: ' project
read -rp 'Existing Docker repository: ' repository
host="$location-docker.pkg.dev"
image="$host/$project/$repository/junctionrl"
target="$image:$version-$backend-$extra-${id:7:16}"
printf 'Review this private destination: %s\n' "$target"
```

Check the full destination and use a fresh tag. Follow the
[Artifact Registry push and pull procedure](https://docs.cloud.google.com/artifact-registry/docs/docker/pushing-and-pulling).
Record the **manifest digest** printed by the successful push.

```bash
gcloud auth configure-docker "$host"
docker tag "$id" "$target"
docker push "$target" 2>&1 | tee "$evidence/push.log"
read -rp 'Paste the push digest including sha256: ' digest
[[ "$digest" =~ ^sha256:[a-f0-9]{64}$ ]] || exit 1
pinned="$image@$digest"
docker pull --platform linux/amd64 "$pinned"
remote_id=$(docker image inspect "$pinned" --format '{{.Id}}')
[[ "$remote_id" == "$id" ]] || exit 1
printf '%s\n' "$pinned" | tee "$evidence/worker.txt"
```

Give the operator the complete line in `worker.txt` for the image field,
together with the revision, package version, backend, extra and verification
outcome. A tag can move. A local image ID alone cannot identify the registry
manifest. The revision label is a builder assertion, so review the provenance
of any third-party build. Recheck the [deployment settings](deployment.md)
and approve each training attempt separately.

Keep the pinned image accessible for recovery and approved retries. Review
retention with the repository owner once those needs end. Remove disposable
local demo files and build inputs after preserving the required evidence.
Registry storage may continue to accrue charges after a job ends.
