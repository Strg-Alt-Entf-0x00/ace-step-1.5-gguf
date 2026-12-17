# Third-Party Notices

The root `LICENSE` applies to project-specific contributions only. Upstream
components and model files retain their own terms.

## Build dependencies

- GGML v1.3.0 is fetched from <https://github.com/ggml-org/ggml> and is
  licensed under MIT.
- yyjson v0.13.0 is fetched from <https://github.com/ibireme/yyjson> and is
  licensed under MIT.
- zlib is detected optionally at configure time for reading the compressed
  optional `silence_latent.pt` archive entry. When enabled, zlib retains its
  own license and distribution terms: <https://zlib.net/zlib_license.html>.

When project installation is enabled, CMake installs the GGML and yyjson
license texts under `share/licenses/acestep`. The optional system zlib library
is not bundled or installed by this project; distributors remain responsible
for complying with its terms.

## Model files

Model files are not included in this source repository by default. The
official ACE-Step 1.5 model card identifies the model as MIT-licensed:
<https://huggingface.co/ACE-Music/Ace-Step1.5>. The embedded
Qwen3-Embedding-0.6B weights are separately identified as Apache-2.0 by
<https://huggingface.co/Qwen/Qwen3-Embedding-0.6B>. Check the exact source
repository and its current terms before downloading or redistributing model
artifacts.
