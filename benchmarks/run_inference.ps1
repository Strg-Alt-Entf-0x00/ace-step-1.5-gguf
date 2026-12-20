[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)] [string] $Example,
    [Parameter(Mandatory = $true)] [string] $ModelDirectory,
    [string] $ReferenceAudio = '-',
    [string] $OutputDirectory,
    [ValidateRange(1, 16)] [int] $Repeats = 3,
    [string] $Backend = 'unspecified',
    [string] $LmModelName = 'acestep-5Hz-lm-0.6B-Q8_0.gguf',
    [string] $DitModelName = 'acestep-v15-turbo-Q8_0.gguf',
    [string] $TextEncoderModelName = 'Qwen3-Embedding-0.6B-Q8_0.gguf',
    [string] $VaeModelName = 'vae-BF16.gguf',
    [ValidateRange(1, 600)] [int] $DurationSeconds = 30,
    [ValidateRange(1, 1000)] [int] $InferenceSteps = 8,
    [string] $Caption = 'benchmark electronic track',
    [string] $Lyrics = "[Verse]`nBenchmark generation is running",
    [string] $Language = 'en',
    [ValidateRange(30, 300)] [int] $Bpm = 120,
    [string] $Key = 'C major',
    [string] $Meter = '4/4',
    [ValidateSet('vocal', 'instrumental')] [string] $Mode = 'vocal',
    [long] $Seed = 123456,
    [double] $GuidanceScale = 1.0,
    [double] $Shift = 1.0,
    [bool] $Thinking = $true
)

$ErrorActionPreference = 'Stop'
if ($env:OS -ne 'Windows_NT') {
    throw 'This benchmark runner currently requires Windows.'
}

$Example = (Resolve-Path -LiteralPath $Example -ErrorAction Stop).Path
$ModelDirectory = (Resolve-Path -LiteralPath $ModelDirectory -ErrorAction Stop).Path
if (-not (Test-Path -LiteralPath $Example -PathType Leaf)) {
    throw "Generator executable not found: $Example"
}
if (-not (Test-Path -LiteralPath $ModelDirectory -PathType Container)) {
    throw "Model directory not found: $ModelDirectory"
}
if ($ReferenceAudio -ne '-') {
    $ReferenceAudio = (Resolve-Path -LiteralPath $ReferenceAudio -ErrorAction Stop).Path
    if (-not (Test-Path -LiteralPath $ReferenceAudio -PathType Leaf)) {
        throw "Reference audio not found: $ReferenceAudio"
    }
}

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$runner = Join-Path $projectRoot 'tests\e2e\run_release_e2e.ps1'
if (-not (Test-Path -LiteralPath $runner -PathType Leaf)) {
    throw "E2E runner not found: $runner"
}

if ([string]::IsNullOrWhiteSpace($OutputDirectory)) {
    $timestamp = [DateTimeOffset]::UtcNow.ToString('yyyy-MM-dd_HH-mm-ss')
    $OutputDirectory = Join-Path $projectRoot ".data\benchmarks\runs\${timestamp}_inference"
    $suffix = 1
    while (Test-Path -LiteralPath $OutputDirectory) {
        $OutputDirectory = Join-Path $projectRoot (
            ".data\benchmarks\runs\{0}_inference_{1:D2}" -f $timestamp, $suffix
        )
        $suffix++
    }
}
$OutputDirectory = [System.IO.Path]::GetFullPath($OutputDirectory)
if (Test-Path -LiteralPath $OutputDirectory) {
    if (Get-ChildItem -LiteralPath $OutputDirectory -Force | Select-Object -First 1) {
        throw "Output directory must be new or empty: $OutputDirectory"
    }
}
function Get-ModelFingerprint([string] $name) {
    $model = Get-ChildItem -LiteralPath $ModelDirectory -Recurse -File -Filter $name |
        Select-Object -First 1
    if ($null -eq $model) {
        throw "Required model is missing: $name"
    }
    return [ordered]@{
        file = $model.Name
        sha256 = (Get-FileHash -LiteralPath $model.FullName -Algorithm SHA256).Hash
    }
}

$modelFingerprints = [ordered]@{
    lm = Get-ModelFingerprint $LmModelName
    dit = Get-ModelFingerprint $DitModelName
    text_encoder = Get-ModelFingerprint $TextEncoderModelName
    vae = Get-ModelFingerprint $VaeModelName
}
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null

$runs = [System.Collections.Generic.List[object]]::new()
$firstReport = $null
for ($index = 1; $index -le $Repeats; $index++) {
    $runDirectory = Join-Path $OutputDirectory ('repeat-{0:D2}' -f $index)
    $runnerParameters = [ordered]@{
        Example = $Example
        ModelDirectory = $ModelDirectory
        ReferenceAudio = $ReferenceAudio
        OutputDirectory = $runDirectory
        LmModelName = $LmModelName
        DitModelName = $DitModelName
        TextEncoderModelName = $TextEncoderModelName
        VaeModelName = $VaeModelName
        DurationSeconds = $DurationSeconds
        InferenceSteps = $InferenceSteps
        Caption = $Caption
        Lyrics = $Lyrics
        Language = $Language
        Bpm = $Bpm
        Key = $Key
        Meter = $Meter
        Mode = $Mode
        Seed = $Seed
        GuidanceScale = $GuidanceScale
        Shift = $Shift
        Thinking = $Thinking
    }
    & $runner @runnerParameters

    $reportPath = Join-Path $runDirectory 'release-e2e.json'
    if (-not (Test-Path -LiteralPath $reportPath -PathType Leaf)) {
        throw "Inference benchmark repeat $index did not create its report: $reportPath"
    }
    $report = Get-Content -LiteralPath $reportPath -Raw | ConvertFrom-Json
    if ($report.status -ne 'passed') {
        throw "Inference benchmark repeat $index reported status '$($report.status)'."
    }
    if ($null -eq $firstReport) {
        $firstReport = $report
    }
    $runs.Add([pscustomobject]@{
        repeat = $index
        elapsed_seconds = [double]$report.timing.elapsed_seconds
        generated_audio_seconds = [double]$report.timing.generated_audio_seconds
        real_time_factor = [double]$report.timing.real_time_factor
        process_peak_working_set_bytes = $report.timing.process_peak_working_set_bytes_sampled
        gpu_peak_memory_used_mib = $report.timing.gpu_peak_memory_used_mib_sampled
        output_sha256 = $report.output.sha256
        report = "repeat-$('{0:D2}' -f $index)/release-e2e.json"
    })
    Write-Output ("Repeat {0}/{1}: {2:N3}s; audio {3:N3}s" -f
        $index, $Repeats, $report.timing.elapsed_seconds,
        $report.timing.generated_audio_seconds)
}

$elapsed = @($runs | ForEach-Object { $_.elapsed_seconds } | Sort-Object)
$middle = [int][Math]::Floor($elapsed.Count / 2)
$median = if (($elapsed.Count % 2) -eq 1) {
    [double]$elapsed[$middle]
} else {
    ([double]$elapsed[$middle - 1] + [double]$elapsed[$middle]) / 2
}
$summary = [ordered]@{
    schema_version = 1
    captured_at_utc = [DateTime]::UtcNow.ToString('o')
    backend = $Backend
    executable = [ordered]@{
        file = [System.IO.Path]::GetFileName($Example)
        sha256 = (Get-FileHash -LiteralPath $Example -Algorithm SHA256).Hash
    }
    repeat_count = $runs.Count
    median_elapsed_seconds = [Math]::Round($median, 3)
    minimum_elapsed_seconds = [Math]::Round([double]$elapsed[0], 3)
    maximum_elapsed_seconds = [Math]::Round([double]$elapsed[$elapsed.Count - 1], 3)
    request = $firstReport.request
    models = $modelFingerprints
    reference = $firstReport.reference
    host = $firstReport.host
    runs = @($runs)
}
$summaryPath = Join-Path $OutputDirectory 'benchmark-summary.json'
[System.IO.File]::WriteAllText(
    $summaryPath,
    ($summary | ConvertTo-Json -Depth 8),
    [System.Text.UTF8Encoding]::new($false)
)
Write-Output "Benchmark summary: $summaryPath"
