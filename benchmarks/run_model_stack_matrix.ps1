[CmdletBinding()]
param(
    [ValidateSet("cpu","cuda","all")]
    [string] $BackendName = "all",
    [ValidateRange(1,100)]
    [int] $Runs = 3,
    [ValidateRange(0,100)]
    [int] $WarmupRuns = 1
)

$ErrorActionPreference = "Stop"
$projectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$runner = Join-Path $PSScriptRoot "run_native.ps1"
$case10 = Join-Path $PSScriptRoot "cases\text2music-turbo.json"
$case30 = Join-Path $PSScriptRoot "cases\text2music-turbo-thinking-30s.json"
$baseCase10 = Join-Path $PSScriptRoot "cases\text2music-base-cfg-10s.json"
$baseCase30 = Join-Path $PSScriptRoot "cases\text2music-base-cfg-thinking-30s.json"
$models = Join-Path $projectRoot ".models\gguf"

$backends = @(
    [pscustomobject]@{
        name="cpu"
        exe=(Join-Path $projectRoot ".builds\CPU\Release\benchmarks\Release\acestep-benchmark.exe")
    },
    [pscustomobject]@{
        name="cuda"
        exe=(Join-Path $projectRoot ".builds\CUDA\Release\benchmarks\Release\acestep-benchmark.exe")
    }
)
if ($BackendName -ne "all") {
    $backends = @($backends | Where-Object name -eq $BackendName)
}

$stacks = @(
    [pscustomobject]@{
        name="lite"
        lm=(Join-Path $models "lm\acestep-5Hz-lm-0.6B-Q8_0.gguf")
        text=(Join-Path $models "text-encoder\Qwen3-Embedding-0.6B-Q8_0.gguf")
        dit=(Join-Path $models "dit\acestep-v15-turbo-Q4_K.gguf")
        vae=(Join-Path $models "vae\vae-BF16.gguf")
    },
    [pscustomobject]@{
        name="recommended"
        lm=(Join-Path $models "lm\acestep-5Hz-lm-1.7B-Q8_0.gguf")
        text=(Join-Path $models "text-encoder\Qwen3-Embedding-0.6B-Q8_0.gguf")
        dit=(Join-Path $models "dit\acestep-v15-turbo-Q8_0.gguf")
        vae=(Join-Path $models "vae\vae-BF16.gguf")
    },
    [pscustomobject]@{
        name="studio"
        lm=(Join-Path $models "lm\acestep-5Hz-lm-4B-Q8_0.gguf")
        text=(Join-Path $models "text-encoder\Qwen3-Embedding-0.6B-Q8_0.gguf")
        dit=(Join-Path $models "dit\acestep-v15-base-Q8_0.gguf")
        vae=(Join-Path $models "vae\vae-BF16.gguf")
    },
    [pscustomobject]@{
        name="xl-studio"
        lm=(Join-Path $models "lm\acestep-5Hz-lm-4B-Q8_0.gguf")
        text=(Join-Path $models "text-encoder\Qwen3-Embedding-0.6B-BF16.gguf")
        dit=(Join-Path $models "dit\acestep-v15-xl-base-Q8_0.gguf")
        vae=(Join-Path $models "vae\vae-BF16.gguf")
    }
)

foreach ($backend in $backends) {
    if (-not (Test-Path -LiteralPath $backend.exe -PathType Leaf)) {
        throw "Benchmark executable not found: $($backend.exe)"
    }
    foreach ($stack in $stacks) {
        foreach ($modelPath in @($stack.lm,$stack.text,$stack.dit,$stack.vae)) {
            if (-not (Test-Path -LiteralPath $modelPath -PathType Leaf)) {
                throw "Stack model not found: $modelPath"
            }
        }

        & $runner -BenchmarkExe $backend.exe `
            -LmModel $stack.lm -TextEncoderModel $stack.text -DitModel $stack.dit -VaeModel $stack.vae `
            -Case $case10 -Residency keep-loaded -Runs $Runs -WarmupRuns $WarmupRuns
        if ($LASTEXITCODE -ne 0) { throw "$($backend.name)/$($stack.name) 10s benchmark failed" }

        & $runner -BenchmarkExe $backend.exe `
            -LmModel $stack.lm -TextEncoderModel $stack.text -DitModel $stack.dit -VaeModel $stack.vae `
            -Case $case30 -Residency strict -Runs $Runs -WarmupRuns $WarmupRuns
        if ($LASTEXITCODE -ne 0) { throw "$($backend.name)/$($stack.name) 30s benchmark failed" }

        if ($stack.name -in @("studio", "xl-studio")) {
            & $runner -BenchmarkExe $backend.exe `
                -LmModel $stack.lm -TextEncoderModel $stack.text -DitModel $stack.dit -VaeModel $stack.vae `
                -Case $baseCase10 -Residency keep-loaded -Runs $Runs -WarmupRuns $WarmupRuns
            if ($LASTEXITCODE -ne 0) { throw "$($backend.name)/$($stack.name) 10s base-CFG benchmark failed" }

            & $runner -BenchmarkExe $backend.exe `
                -LmModel $stack.lm -TextEncoderModel $stack.text -DitModel $stack.dit -VaeModel $stack.vae `
                -Case $baseCase30 -Residency strict -Runs $Runs -WarmupRuns $WarmupRuns
            if ($LASTEXITCODE -ne 0) { throw "$($backend.name)/$($stack.name) 30s base-CFG benchmark failed" }
        }
    }
}
