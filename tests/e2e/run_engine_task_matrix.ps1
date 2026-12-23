param(
    [Parameter(Mandatory = $true)] [string] $Harness,
    [Parameter(Mandatory = $true)] [string] $ModelDirectory,
    [Parameter(Mandatory = $true)] [string] $SourceAudio,
    [Parameter(Mandatory = $true)] [string] $OutputDirectory,
    [string] $CasesFile = (Join-Path $PSScriptRoot 'engine-task-matrix.json')
)

$ErrorActionPreference = 'Stop'
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
foreach ($required in @($Harness, $SourceAudio, $CasesFile)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required engine-task test input not found: $required"
    }
}
if (-not (Test-Path -LiteralPath $ModelDirectory -PathType Container)) {
    throw "Model directory not found: $ModelDirectory"
}

$sourceInfo = & ffprobe -v error -show_entries stream=codec_name,sample_rate,channels,bits_per_sample `
    -show_entries format=duration -of json $SourceAudio
if ($LASTEXITCODE -ne 0) {
    throw "ffprobe could not inspect source WAV: $SourceAudio"
}
$sourceInfo = $sourceInfo | ConvertFrom-Json
$sourceStream = @($sourceInfo.streams)[0]
if ($sourceStream.codec_name -ne 'pcm_s16le' -or
    [int] $sourceStream.sample_rate -ne 48000 -or
    [int] $sourceStream.channels -ne 2 -or
    [int] $sourceStream.bits_per_sample -ne 16) {
    throw 'Source audio must be 48 kHz, stereo, signed PCM16 WAV.'
}
$sourceDuration = [double] $sourceInfo.format.duration
if ([Math]::Abs($sourceDuration - 30.0) -gt 0.01) {
    throw "The task matrix fixture must be exactly 30 seconds; got $sourceDuration seconds."
}

$caseDocument = [System.Text.Encoding]::UTF8.GetString(
    [System.IO.File]::ReadAllBytes($CasesFile)
) | ConvertFrom-Json
if ($caseDocument.schema_version -ne 1 -or @($caseDocument.cases).Count -eq 0) {
    throw "Unsupported or empty test matrix: $CasesFile"
}

$runId = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
$runDirectory = Join-Path $OutputDirectory $runId
New-Item -ItemType Directory -Path $runDirectory -Force | Out-Null
$Harness = (Resolve-Path -LiteralPath $Harness).Path
$ModelDirectory = (Resolve-Path -LiteralPath $ModelDirectory).Path
$SourceAudio = (Resolve-Path -LiteralPath $SourceAudio).Path
$CasesFile = (Resolve-Path -LiteralPath $CasesFile).Path

$harnessDirectory = Split-Path -Parent $Harness
$buildRoot = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $harnessDirectory))
$runtimeDirectories = @(
    $harnessDirectory,
    (Join-Path $buildRoot 'bin\Release'),
    (Join-Path $buildRoot '_deps\yyjson-build\Release'),
    (Join-Path $buildRoot '_deps\ggml-build\src\Release')
)
if ($env:CUDA_PATH) {
    $runtimeDirectories += (Join-Path $env:CUDA_PATH 'bin\x64')
}
$runtimeDirectories = @($runtimeDirectories | Where-Object {
    Test-Path -LiteralPath $_ -PathType Container
})
$env:PATH = (($runtimeDirectories -join ';') + ';' + $env:PATH)

$outputByCase = @{}
$caseReports = [System.Collections.Generic.List[object]]::new()
$failed = $false

foreach ($case in $caseDocument.cases) {
    $caseId = [string] $case.id
    if ($caseId -notmatch '^[a-z0-9][a-z0-9_-]*$') {
        throw "Invalid case id, expected an ASCII filename-safe slug: $caseId"
    }
    $operation = [string] $case.operation
    $inputAudio = '-'
    $inputCaseId = $null
    if ($case.PSObject.Properties.Name -contains 'input_case_id') {
        $inputCaseId = [string] $case.input_case_id
        if (-not $outputByCase.ContainsKey($inputCaseId)) {
            $failed = $true
            $caseReports.Add([pscustomobject]@{
                case_id = $caseId
                status = 'blocked'
                technical_status = 'blocked'
                quality_status = 'not_assessed'
                error = "Required earlier case did not produce output: $inputCaseId"
            })
            continue
        }
        $inputAudio = $outputByCase[$inputCaseId]
    } elseif ($operation -eq 'understand' -or $case.source_audio -or $case.reference_audio) {
        $inputAudio = $SourceAudio
    }

    $outputWav = '-'
    if ($operation -eq 'generate') {
        $outputWav = Join-Path $runDirectory ($caseId + '.wav')
    }
    $caseJsonPath = Join-Path $runDirectory ($caseId + '.case.json')
    $caseReportPath = Join-Path $runDirectory ($caseId + '.json')
    $stdoutPath = Join-Path $runDirectory ($caseId + '.stdout.log')
    $stderrPath = Join-Path $runDirectory ($caseId + '.stderr.log')
    [System.IO.File]::WriteAllText(
        $caseJsonPath,
        ($case | ConvertTo-Json -Depth 10),
        [System.Text.UTF8Encoding]::new($false)
    )

    $modelHashes = [ordered]@{}
    foreach ($role in @('lm', 'text_encoder', 'dit', 'vae')) {
        $folder = switch ($role) {
            'lm' { 'lm' }
            'text_encoder' { 'text-encoder' }
            'dit' { 'dit' }
            'vae' { 'vae' }
        }
        $modelPath = Join-Path (Join-Path $ModelDirectory $folder) ([string] $case.models.$role)
        if (-not (Test-Path -LiteralPath $modelPath -PathType Leaf)) {
            throw "Model for case '$caseId' is missing: $modelPath"
        }
        $modelHashes[$role] = [ordered]@{
            file = [System.IO.Path]::GetFileName($modelPath)
            sha256 = (Get-FileHash -LiteralPath $modelPath -Algorithm SHA256).Hash
        }
    }

    $quotedArguments = @($caseJsonPath, $ModelDirectory, $inputAudio, $outputWav) |
        ForEach-Object { '"' + ([string] $_ -replace '"', '\"') + '"' }
    $startInfo = [System.Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = $Harness
    $startInfo.Arguments = $quotedArguments -join ' '
    $startInfo.WorkingDirectory = $repoRoot
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $true
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true

    $timer = [System.Diagnostics.Stopwatch]::StartNew()
    $process = [System.Diagnostics.Process]::new()
    $stdout = ''
    $stderr = ''
    $exitCode = $null
    $nativeResult = $null
    $failure = $null
    try {
        $process.StartInfo = $startInfo
        [void] $process.Start()
        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        $process.WaitForExit()
        $stdout = $stdoutTask.GetAwaiter().GetResult()
        $stderr = $stderrTask.GetAwaiter().GetResult()
        $exitCode = $process.ExitCode
        [System.IO.File]::WriteAllText($stdoutPath, $stdout, [System.Text.UTF8Encoding]::new($false))
        [System.IO.File]::WriteAllText($stderrPath, $stderr, [System.Text.UTF8Encoding]::new($false))

        $resultLine = @($stdout -split "`r?`n" | Where-Object { $_ -like 'RESULT *' } | Select-Object -Last 1)
        if ($resultLine.Count -eq 1) {
            $nativeResult = $resultLine[0].Substring(7) | ConvertFrom-Json
        }
        if ($exitCode -ne 0) {
            $failure = "Harness exited with code $exitCode"
        } elseif ($null -eq $nativeResult) {
            $failure = 'Harness did not emit a RESULT JSON record'
        } elseif ($nativeResult.status -ne 'passed') {
            $failure = "Output validation status was $($nativeResult.status)"
        }

        if ($operation -eq 'generate' -and -not (Test-Path -LiteralPath $outputWav -PathType Leaf)) {
            $failure = 'Harness did not create its expected WAV output'
        }
    } catch {
        $failure = $_.Exception.Message
        if ($stdout) {
            [System.IO.File]::WriteAllText($stdoutPath, $stdout, [System.Text.UTF8Encoding]::new($false))
        }
        if ($stderr) {
            [System.IO.File]::WriteAllText($stderrPath, $stderr, [System.Text.UTF8Encoding]::new($false))
        }
    } finally {
        $timer.Stop()
        $process.Dispose()
    }

    $status = if ($null -eq $failure) { 'passed' } else { 'failed' }
    if ($status -eq 'failed') {
        $failed = $true
    } elseif ($operation -eq 'generate') {
        $outputByCase[$caseId] = $outputWav
    }
    $inputMetadata = if ($inputAudio -eq '-') {
        $null
    } else {
        [ordered]@{
            file = [System.IO.Path]::GetFileName($inputAudio)
            sha256 = (Get-FileHash -LiteralPath $inputAudio -Algorithm SHA256).Hash
        }
    }
    $outputMetadata = if ($operation -eq 'generate' -and (Test-Path -LiteralPath $outputWav -PathType Leaf)) {
        [ordered]@{
            file = [System.IO.Path]::GetFileName($outputWav)
            bytes = (Get-Item -LiteralPath $outputWav).Length
            sha256 = (Get-FileHash -LiteralPath $outputWav -Algorithm SHA256).Hash
        }
    } else {
        $null
    }
    $report = [ordered]@{
        case_id = $caseId
        status = $status
        technical_status = $status
        quality_status = 'not_assessed'
        error = $failure
        exit_code = $exitCode
        elapsed_seconds = [Math]::Round($timer.Elapsed.TotalSeconds, 3)
        operation = $operation
        request = $case
        models = $modelHashes
        input = $inputMetadata
        result = $nativeResult
        output = $outputMetadata
        stdout_log = [System.IO.Path]::GetFileName($stdoutPath)
        stderr_log = [System.IO.Path]::GetFileName($stderrPath)
    }
    [System.IO.File]::WriteAllText(
        $caseReportPath,
        ($report | ConvertTo-Json -Depth 12),
        [System.Text.UTF8Encoding]::new($false)
    )
    $caseReports.Add([pscustomobject]$report)
    Write-Output ("{0}: technical={1} quality=not_assessed ({2}s)" -f $caseId, $status, $report.elapsed_seconds)
}

$suiteStatus = if ($failed) { 'failed' } else { 'passed' }
$suiteReport = [ordered]@{
    schema_version = 1
    run_id = $runId
    captured_at_utc = [DateTime]::UtcNow.ToString('o')
    status = $suiteStatus
    technical_status = $suiteStatus
    quality_status = 'not_assessed'
    host = [ordered]@{
        os = [System.Runtime.InteropServices.RuntimeInformation]::OSDescription
        processor_count = [Environment]::ProcessorCount
        cuda_path = $env:CUDA_PATH
    }
    repository_revision = (& git -C $repoRoot rev-parse --short HEAD).Trim()
    harness = $Harness
    cases_file = $CasesFile
    source_audio = [ordered]@{
        file = [System.IO.Path]::GetFileName($SourceAudio)
        duration_seconds = [Math]::Round($sourceDuration, 3)
        sha256 = (Get-FileHash -LiteralPath $SourceAudio -Algorithm SHA256).Hash
    }
    cases = @($caseReports)
}
$suiteReportPath = Join-Path $runDirectory 'suite-report.json'
[System.IO.File]::WriteAllText(
    $suiteReportPath,
    ($suiteReport | ConvertTo-Json -Depth 15),
    [System.Text.UTF8Encoding]::new($false)
)
Write-Output "Engine task matrix report: $suiteReportPath"
if ($failed) {
    throw "Engine task matrix had failed or blocked cases: $suiteReportPath"
}
