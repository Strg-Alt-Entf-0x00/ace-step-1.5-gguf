param(
    [Parameter(Mandatory = $true)]
    [string] $BenchmarkExe,
    [Parameter(Mandatory = $true)]
    [string] $LmModel,
    [Parameter(Mandatory = $true)]
    [string] $TextEncoderModel,
    [Parameter(Mandatory = $true)]
    [string] $DitModel,
    [Parameter(Mandatory = $true)]
    [string] $VaeModel,
    [string] $Case = (Join-Path $PSScriptRoot "cases\text2music-turbo.json"),
    [ValidateRange(1, 100)]
    [int] $Runs = 3,
    [ValidateRange(0, 100)]
    [int] $WarmupRuns = 1,
    [ValidateSet("keep-loaded", "strict", "cache-vae", "cache-text-vae", "cache-small")]
    [string] $Residency = "keep-loaded",
    [ValidateRange(0, 256)]
    [int] $Threads = 0,
    [ValidateRange(0, 65536)]
    [int] $MaxSeq = 0,
    [switch] $NoFlashAttention,
    [string] $SaveWav = ""
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$BenchmarkExe = [System.IO.Path]::GetFullPath($BenchmarkExe)
$modelPaths = [ordered]@{
    lm = [System.IO.Path]::GetFullPath($LmModel)
    text_encoder = [System.IO.Path]::GetFullPath($TextEncoderModel)
    dit = [System.IO.Path]::GetFullPath($DitModel)
    vae = [System.IO.Path]::GetFullPath($VaeModel)
}
$Case = [System.IO.Path]::GetFullPath($Case)

$requiredFiles = @($BenchmarkExe, $Case) + @($modelPaths.Values)
foreach ($path in $requiredFiles) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Required benchmark input does not exist: $path"
    }
}

$outputRoot = Join-Path $projectRoot ".data\benchmarks\native"
New-Item -ItemType Directory -Path $outputRoot -Force | Out-Null
$runId = [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssfffZ")
$temporaryReport = Join-Path $outputRoot ".$runId.native.json"
$profileLogPath = Join-Path $outputRoot ".$runId.profile.log"
$finalReport = Join-Path $outputRoot "$runId.json"
$startedAt = [DateTime]::UtcNow.ToString("o")
$originalPath = $env:PATH
$binaryDirectory = Split-Path -Parent $BenchmarkExe
$configuration = Split-Path -Leaf $binaryDirectory
if ($configuration -in @("Debug", "Release", "RelWithDebInfo", "MinSizeRel")) {
    $buildRoot = Split-Path -Parent (Split-Path -Parent $binaryDirectory)
    $runtimeDirectories = @(
        (Join-Path $buildRoot "bin\$configuration"),
        (Join-Path $buildRoot "_deps\yyjson-build\$configuration"),
        (Join-Path $buildRoot "_deps\ggml-build\src\$configuration")
    )
} else {
    $buildRoot = Split-Path -Parent $binaryDirectory
    $runtimeDirectories = @(
        (Join-Path $buildRoot "bin"),
        (Join-Path $buildRoot "_deps\yyjson-build"),
        (Join-Path $buildRoot "_deps\ggml-build\src")
    )
}

try {
    $existingRuntimeDirectories = @($runtimeDirectories | Where-Object {
        Test-Path -LiteralPath $_ -PathType Container
    })
    if ($existingRuntimeDirectories.Count -gt 0) {
        $env:PATH = (($existingRuntimeDirectories -join ";") + ";" + $originalPath)
    }

    $nativeArguments = @(
        "--case", $Case,
        "--lm", $modelPaths.lm,
        "--text-encoder", $modelPaths.text_encoder,
        "--dit", $modelPaths.dit,
        "--vae", $modelPaths.vae,
        "--runs", "$Runs",
        "--warmup-runs", "$WarmupRuns",
        "--residency", $Residency,
        "--output", $temporaryReport
    )
    if ($Threads -gt 0) {
        $nativeArguments += @("--threads", "$Threads")
    }
    if ($MaxSeq -gt 0) {
        $nativeArguments += @("--max-seq", "$MaxSeq")
    }
    if ($NoFlashAttention) {
        $nativeArguments += @("--no-flash-attention")
    }
    if (-not [string]::IsNullOrWhiteSpace($SaveWav)) {
        $nativeArguments += @("--save-wav", [System.IO.Path]::GetFullPath($SaveWav))
    }
    $previousErrorPreference = $ErrorActionPreference
    $nativeExitCode = -1
    try {
        $ErrorActionPreference = "Continue"
        & $BenchmarkExe @nativeArguments 2> $profileLogPath
        $nativeExitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previousErrorPreference
    }
    if ($nativeExitCode -ne 0) {
        throw "Native benchmark failed with exit code $nativeExitCode."
    }

    $native = Get-Content -LiteralPath $temporaryReport -Raw | ConvertFrom-Json
    $profileEvents = New-Object System.Collections.Generic.List[object]
    $profilingEnabled = [bool]$native.build.profiling_enabled
    $currentPhase = "startup"
    $currentRunIndex = $null
    foreach ($line in Get-Content -LiteralPath $profileLogPath) {
        if ($line -match '^\[Benchmark\] phase=(?<phase>[a-z_]+)(?: index=(?<index>\d+))?') {
            $currentPhase = $Matches.phase
            $currentRunIndex = if ($Matches.index) { [int]$Matches.index } else { $null }
            continue
        }

        $stage = $null
        $elapsed = $null
        $source = "runtime_log"
        $attributes = [ordered]@{}
        if ($line -match '^\[Profile\] (?<stage>[A-Za-z0-9_.-]+) elapsed_ms=(?<ms>\d+(?:\.\d+)?)$') {
            $stage = $Matches.stage
            $elapsed = $Matches.ms
            $source = "profile_scope"
        } elseif (-not $profilingEnabled -and $line -match '^\[Store\] Load (?<model>[A-Za-z0-9-]+): (?<ms>\d+(?:\.\d+)?) ms$') {
            $stage = switch ($Matches.model) {
                "LM" { "model.load.language_model" }
                "TextEnc" { "model.load.text_encoder" }
                "CondEnc" { "model.load.condition_encoder" }
                "DiT" { "model.load.dit" }
                "VAE-Enc" { "model.load.vae_encoder" }
                "VAE-Dec" { "model.load.vae_decoder" }
                "FSQ-Tok" { "model.load.fsq_tokenizer" }
                "FSQ-Detok" { "model.load.fsq_detokenizer" }
                default { "model.load.$($Matches.model.ToLowerInvariant())" }
            }
            $elapsed = $Matches.ms
        } elseif ($line -match '^\[LM-Phase(?<phase>[12])\] (?<kind>Prefill|Decode) (?<ms>\d+(?:\.\d+)?)ms') {
            $stage = "lm.phase$($Matches.phase).$($Matches.kind.ToLowerInvariant())"
            $elapsed = $Matches.ms
        } elseif ($line -match '^\[Encode-Text Batch(?<batch>\d+)\] (?<text>\d+)\+(?<lyric>\d+) tokens -> enc_S=(?<encS>\d+), (?<ms>\d+(?:\.\d+)?) ms$') {
            $stage = "synth.condition_encoder.batch"
            $elapsed = $Matches.ms
            $attributes.batch_index = [int]$Matches.batch
            $attributes.text_tokens = [int]$Matches.text
            $attributes.lyric_tokens = [int]$Matches.lyric
            $attributes.encoded_sequence_length = [int]$Matches.encS
        } elseif ($line -match '^\[Build-Context Batch(?<batch>\d+)\] Detokenizer: (?<ms>\d+(?:\.\d+)?) ms, (?<codes>\d+) codes$') {
            $stage = "synth.fsq_detokenizer.batch"
            $elapsed = $Matches.ms
            $attributes.batch_index = [int]$Matches.batch
            $attributes.code_count = [int]$Matches.codes
        } elseif (-not $profilingEnabled -and $line -match '^\[DiT-Generate\] Total: (?<ms>\d+(?:\.\d+)?) ms \((?<sampleMs>\d+(?:\.\d+)?) ms/sample\)$') {
            $stage = "synth.dit_generate"
            $elapsed = $Matches.ms
            $attributes.milliseconds_per_sample = [double]::Parse(
                $Matches.sampleMs, [Globalization.CultureInfo]::InvariantCulture)
        } elseif (-not $profilingEnabled -and $line -match '^\[VAE-Decode Batch(?<batch>\d+)\] Decode: (?<ms>\d+(?:\.\d+)?) ms$') {
            $stage = "synth.vae_decode.batch"
            $elapsed = $Matches.ms
            $attributes.batch_index = [int]$Matches.batch
        }

        if ($stage) {
            $stepMatch = [regex]::Match($stage, '^dit\.denoising_step\.(?<step>\d+)$')
            if ($stepMatch.Success) {
                $attributes.step_index = [int]$stepMatch.Groups["step"].Value
            }
            $event = [ordered]@{
                phase = $currentPhase
                run_index = $currentRunIndex
                stage = $stage
                elapsed_ms = [double]::Parse($elapsed, [Globalization.CultureInfo]::InvariantCulture)
                source = $source
            }
            foreach ($key in $attributes.Keys) {
                $event[$key] = $attributes[$key]
            }
            $profileEvents.Add($event)
        }
    }

    $modelMetadata = [ordered]@{}
    foreach ($name in $modelPaths.Keys) {
        $path = $modelPaths[$name]
        $file = Get-Item -LiteralPath $path
        $hash = Get-FileHash -LiteralPath $path -Algorithm SHA256
        $modelMetadata[$name] = [ordered]@{
            path = $path
            size_bytes = $file.Length
            sha256 = $hash.Hash.ToLowerInvariant()
        }
    }

    $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name
    $os = Get-CimInstance Win32_OperatingSystem
    $computer = Get-CimInstance Win32_ComputerSystem
    $gpus = @(Get-CimInstance Win32_VideoController | ForEach-Object {
        [ordered]@{
            name = $_.Name
            driver_version = $_.DriverVersion
        }
    })
    $caseHash = (Get-FileHash -LiteralPath $Case -Algorithm SHA256).Hash.ToLowerInvariant()
    $binaryHash = (Get-FileHash -LiteralPath $BenchmarkExe -Algorithm SHA256).Hash.ToLowerInvariant()

    $report = [ordered]@{
        schema_version = 1
        run_id = $runId
        started_at_utc = $startedAt
        completed_at_utc = [DateTime]::UtcNow.ToString("o")
        benchmark = $native
        profiling = [ordered]@{
            enabled = $profilingEnabled
            clock = "monotonic host wall clock"
            scope_semantics = "inclusive; nested stage durations overlap"
            event_count = $profileEvents.Count
        }
        profile_events = @($profileEvents.ToArray())
        inputs = [ordered]@{
            case_path = $Case
            case_sha256 = $caseHash
            executable_path = $BenchmarkExe
            executable_sha256 = $binaryHash
            models = $modelMetadata
        }
        environment = [ordered]@{
            computer = $computer.Name
            processor = $cpu
            physical_memory_bytes = $computer.TotalPhysicalMemory
            operating_system = $os.Caption
            os_version = $os.Version
            gpus = $gpus
        }
    }

    $json = ConvertTo-Json -InputObject $report -Depth 10
    $encoding = New-Object System.Text.UTF8Encoding($false)
    if (Test-Path -LiteralPath $finalReport) {
        throw "Refusing to overwrite an existing report: $finalReport"
    }
    [System.IO.File]::WriteAllText($finalReport, $json, $encoding)
    Write-Output "Benchmark report: $finalReport"
} finally {
    $env:PATH = $originalPath
    if (Test-Path -LiteralPath $temporaryReport) {
        Remove-Item -LiteralPath $temporaryReport -Force
    }
    if (Test-Path -LiteralPath $profileLogPath) {
        Remove-Item -LiteralPath $profileLogPath -Force
    }
}
