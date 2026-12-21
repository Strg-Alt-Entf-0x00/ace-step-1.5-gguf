[CmdletBinding()]
param(
    [string] $OutputDirectory = (Join-Path $PSScriptRoot "..\.data\model-validation"),
    [string] $StagingDirectory = (Join-Path $PSScriptRoot "..\.data\model-validation\staging"),
    [switch] $KeepArtifacts
)

$ErrorActionPreference = "Stop"
$projectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$nativeConverter = Join-Path $projectRoot ".builds\CPU\Release\bin\Release\acestep-gguf-convert.exe"
$sourceRoot = Join-Path $projectRoot ".models\py"
$existingRoot = Join-Path $projectRoot ".models\gguf"
$validationRoot = [System.IO.Path]::GetFullPath($StagingDirectory)
$runValidationRoot = Join-Path $validationRoot ("run-" + [Guid]::NewGuid().ToString("N"))
$reportPath = Join-Path $OutputDirectory "model-matrix.json"

foreach ($required in @($nativeConverter, $sourceRoot)) {
    if (-not (Test-Path -LiteralPath $required)) {
        throw "Required native validation input not found: $required"
    }
}

New-Item -ItemType Directory -Path $validationRoot -Force | Out-Null
New-Item -ItemType Directory -Path $runValidationRoot -Force | Out-Null
New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null

$models = @(
    [pscustomobject]@{ name="acestep-5Hz-lm-0.6B"; role="lm" },
    [pscustomobject]@{ name="acestep-5Hz-lm-1.7B"; role="lm" },
    [pscustomobject]@{ name="acestep-5Hz-lm-4B"; role="lm" },
    [pscustomobject]@{ name="acestep-v15-turbo"; role="dit" },
    [pscustomobject]@{ name="acestep-v15-base"; role="dit" },
    [pscustomobject]@{ name="acestep-v15-sft"; role="dit" },
    [pscustomobject]@{ name="acestep-v15-turbo-shift1"; role="dit" },
    [pscustomobject]@{ name="acestep-v15-turbo-shift3"; role="dit" },
    [pscustomobject]@{ name="acestep-v15-turbo-continuous"; role="dit" },
    [pscustomobject]@{ name="acestep-v15-xl-base"; role="dit" },
    [pscustomobject]@{ name="acestep-v15-xl-sft"; role="dit" },
    [pscustomobject]@{ name="acestep-v15-xl-turbo"; role="dit" },
    [pscustomobject]@{ name="Qwen3-Embedding-0.6B"; role="text-encoder" },
    [pscustomobject]@{ name="vae"; role="vae" }
)

$results = [System.Collections.Generic.List[object]]::new()
$started = [DateTimeOffset]::UtcNow

foreach ($model in $models) {
    foreach ($quant in @("bf16","q8_0","q4_k","q5_k","q6_k")) {
        $result = [ordered]@{
            model = $model.name
            role = $model.role
            quantization = $quant
            status = "not-run"
            sha256 = $null
            size_bytes = $null
            detail = $null
        }

        if ($model.name -eq "vae" -and $quant -ne "bf16" -and $quant -ne "q8_0") {
            $result.status = "not-applicable"
            $result.detail = "VAE has no eligible K-quant matrix tensors"
            $results.Add([pscustomobject]$result)
            continue
        }

        $suffix = $quant.ToUpperInvariant()
        $finalPath = Join-Path (Join-Path $existingRoot $model.role) ("{0}-{1}.gguf" -f $model.name, $suffix)
        $candidate = Join-Path (Join-Path $runValidationRoot $model.role) ("{0}-{1}.gguf" -f $model.name, $suffix)

        try {
            & $nativeConverter --model $model.name --quantization $quant --output $runValidationRoot --force
            if ($LASTEXITCODE -ne 0) { throw "native converter exited $LASTEXITCODE" }

            if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) {
                throw "output GGUF was not created"
            }
            $file = Get-Item -LiteralPath $candidate
            $hash = (Get-FileHash -LiteralPath $candidate -Algorithm SHA256).Hash.ToLowerInvariant()
            $result.status = "passed"
            $result.sha256 = $hash
            $result.size_bytes = $file.Length

            if ($KeepArtifacts) {
                New-Item -ItemType Directory -Path (Split-Path -Parent $finalPath) -Force | Out-Null
                Copy-Item -LiteralPath $candidate -Destination $finalPath -Force
            }
        } catch {
            $result.status = "failed"
            $result.detail = $_.Exception.Message
        } finally {
            if (-not $KeepArtifacts -and (Test-Path -LiteralPath $candidate -PathType Leaf)) {
                Remove-Item -LiteralPath $candidate -Force
            }
        }
        $results.Add([pscustomobject]$result)
    }
}

if (-not $KeepArtifacts -and (Test-Path -LiteralPath $runValidationRoot -PathType Container)) {
    Remove-Item -LiteralPath $runValidationRoot -Recurse -Force
}

$report = [ordered]@{
    schema_version = 1
    started_at_utc = $started.ToString("o")
    completed_at_utc = [DateTimeOffset]::UtcNow.ToString("o")
    native_converter = $nativeConverter
    keep_artifacts = [bool]$KeepArtifacts
    results = @($results)
}
$report | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $reportPath -Encoding UTF8

$failed = @($results | Where-Object status -eq "failed")
$passed = @($results | Where-Object status -eq "passed")
Write-Output "Model matrix: $($passed.Count) passed, $($failed.Count) failed"
Write-Output "Report: $reportPath"
if ($failed.Count -gt 0) { exit 1 }
