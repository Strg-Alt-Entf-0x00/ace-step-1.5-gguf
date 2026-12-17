param(
    [string] $BuildDirectory,
    [string] $ModelDirectory,
    [Parameter(Mandatory = $true)] [string] $ReferenceAudio,
    [string] $OutputDirectory,
    [string[]] $Languages = @('en', 'de', 'fr', 'es', 'it', 'pt', 'ja', 'zh', 'ko', 'ru'),
    [int] $LanguageDurationSeconds = 30,
    [int[]] $EnglishDurationSweep = @(10, 30, 60, 120),
    [string] $LmModelName = 'acestep-5Hz-lm-1.7B-Q8_0.gguf',
    [string] $DitModelName = 'acestep-v15-turbo-Q8_0.gguf',
    [ValidateRange(1, 1000)] [int] $InferenceSteps = 8,
    [long] $Seed = 123456
)

$ErrorActionPreference = 'Stop'
$root = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
function Resolve-ProjectPath([string] $path) {
    $candidate = if ([System.IO.Path]::IsPathRooted($path)) {
        $path
    } else {
        Join-Path $root $path
    }
    return (Resolve-Path -LiteralPath $candidate).Path
}
if ([string]::IsNullOrWhiteSpace($BuildDirectory)) {
    $BuildDirectory = Join-Path $root '.builds\CUDA\Release'
}
if ([string]::IsNullOrWhiteSpace($ModelDirectory)) {
    $ModelDirectory = Join-Path $root '.models\gguf'
}
if ([string]::IsNullOrWhiteSpace($OutputDirectory)) {
    $timestamp = [DateTimeOffset]::UtcNow.ToString('yyyy-MM-dd_HH-mm-ss')
    $OutputDirectory = Join-Path $root ".data\benchmarks\runs\${timestamp}_multilingual-duration"
}
$BuildDirectory = Resolve-ProjectPath $BuildDirectory
$ModelDirectory = Resolve-ProjectPath $ModelDirectory
$ReferenceAudio = Resolve-ProjectPath $ReferenceAudio
if (-not [System.IO.Path]::IsPathRooted($OutputDirectory)) {
    $OutputDirectory = Join-Path $root $OutputDirectory
}
$OutputDirectory = [System.IO.Path]::GetFullPath($OutputDirectory)
if (Test-Path -LiteralPath $OutputDirectory) {
    if (Get-ChildItem -LiteralPath $OutputDirectory -Force | Select-Object -First 1) {
        throw "Output directory must be new or empty: $OutputDirectory"
    }
}
$example = Join-Path $BuildDirectory 'examples\Release\acestep_generate_example.exe'
$e2eScript = Join-Path $PSScriptRoot '..\tests\run_release_e2e.ps1'
$lyricsPath = Join-Path $PSScriptRoot 'multilingual_lyrics.json'
$summaryPath = Join-Path $OutputDirectory 'multilingual-duration-summary.json'
$runtimeDirectories = @(
    (Join-Path $BuildDirectory 'bin\Release'),
    (Join-Path $BuildDirectory 'tests\Release'),
    (Join-Path $BuildDirectory '_deps\yyjson-build\Release')
) | Where-Object { Test-Path -LiteralPath $_ -PathType Container }
$cudaBin = if ($env:CUDA_PATH) {
    Join-Path $env:CUDA_PATH 'bin\x64'
} else {
    'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\x64'
}
if (Test-Path -LiteralPath $cudaBin -PathType Container) {
    $runtimeDirectories += $cudaBin
}
$env:PATH = (($runtimeDirectories + @($env:PATH)) -join [System.IO.Path]::PathSeparator)

foreach ($requiredPath in @($example, $e2eScript, $lyricsPath, $ReferenceAudio)) {
    if (-not (Test-Path -LiteralPath $requiredPath -PathType Leaf)) {
        throw "Required matrix input is missing: $requiredPath"
    }
}

$lyricsCatalog = Get-Content -LiteralPath $lyricsPath -Raw -Encoding UTF8 | ConvertFrom-Json
$cases = [System.Collections.Generic.List[object]]::new()
$caseKeys = @{}
$testIds = @{}
foreach ($language in $Languages) {
    $entry = $lyricsCatalog.PSObject.Properties[$language]
    if ($null -eq $entry) { throw "No original test lyrics are defined for language '$language'" }
    if ([string]::IsNullOrWhiteSpace($entry.Value.name)) {
        throw "No display name is defined for language '$language'"
    }
    if ([string]::IsNullOrWhiteSpace($entry.Value.lyrics)) {
        throw "No default test lyrics are defined for language '$language'"
    }
    $baseDuration = $LanguageDurationSeconds
    if ($baseDuration -lt 10 -or $baseDuration -gt 600) {
        throw "Requested duration is outside the runtime-supported 10-600 second range for language '$language': $baseDuration"
    }
    if ($entry.Value.lyrics.Length -gt 4096) {
        throw "Test lyrics exceed the documented 4096-character limit for language '$language'"
    }
    if (-not [string]::IsNullOrWhiteSpace($entry.Value.caption) -and $entry.Value.caption.Length -gt 512) {
        throw "Caption exceeds the documented 512-character limit for language '$language'"
    }
    $caseId = 'full-song'
    $caseKey = "$language-$caseId-$baseDuration"
    if ($caseKeys.ContainsKey($caseKey)) { throw "Duplicate lyric case: $caseKey" }
    $caseKeys[$caseKey] = $true
    $cases.Add([pscustomobject]@{
        Language = $language
        VocalLanguage = $language
        LanguageName = $entry.Value.name
        Lyrics = $entry.Value.lyrics
        DurationSeconds = $baseDuration
        CaseId = $caseId
        Focus = $entry.Value.focus
        Caption = $entry.Value.caption
        CaseType = 'language'
    })

    foreach ($test in @($lyricsCatalog.tests | Where-Object { $_.language -eq $language })) {
        if ([string]::IsNullOrWhiteSpace($test.id) -or $test.id -notmatch '^[A-Za-z0-9][A-Za-z0-9-]*$') {
            throw "A lyric test for language '$language' has a missing or invalid id"
        }
        $testIdKey = "$language-$($test.id)"
        if ($testIds.ContainsKey($testIdKey)) { throw "Duplicate lyric test id: $testIdKey" }
        $testIds[$testIdKey] = $true
        if ([string]::IsNullOrWhiteSpace($test.lyrics)) {
            throw "A lyric test for language '$language' is missing its id or lyrics"
        }
        if ($test.lyrics.Length -gt 4096) {
            throw "Lyrics for test '$($test.id)' exceed the documented 4096-character limit"
        }
        $testVocalLanguage = $language
        if ($test.PSObject.Properties.Name -contains 'vocal_language') {
            $testVocalLanguage = [string] $test.vocal_language
            if ([string]::IsNullOrWhiteSpace($testVocalLanguage) -or $testVocalLanguage.Length -gt 32) {
                throw "Test '$($test.id)' has an invalid vocal_language value"
            }
        }
        if ([string]::IsNullOrWhiteSpace($test.caption) -or $test.caption.Length -gt 512) {
            throw "Test '$($test.id)' must have a caption no longer than 512 characters"
        }
        $testDuration = if ($test.duration_seconds) { [int] $test.duration_seconds } else { $baseDuration }
        if ($testDuration -lt 10 -or $testDuration -gt 600) {
            throw "Requested duration is outside the runtime-supported 10-600 second range for test '$($test.id)': $testDuration"
        }
        $caseKey = "$language-$($test.id)-$testDuration"
        if ($caseKeys.ContainsKey($caseKey)) { throw "Duplicate lyric test case: $caseKey" }
        $caseKeys[$caseKey] = $true
        $cases.Add([pscustomobject]@{
            Language = $language
            VocalLanguage = $testVocalLanguage
            LanguageName = $entry.Value.name
            Lyrics = $test.lyrics
            DurationSeconds = $testDuration
            CaseId = $test.id
            Focus = $test.focus
            Caption = $test.caption
            CaseType = 'lyric-feature'
        })
    }
}

$englishEntry = $lyricsCatalog.PSObject.Properties['en']
if ($null -eq $englishEntry) { throw "No original test lyrics are defined for language 'en'" }
foreach ($duration in $EnglishDurationSweep) {
    if ($duration -lt 10 -or $duration -gt 600) {
        throw "Requested duration is outside the runtime-supported 10-600 second range: $duration"
    }
    $caseId = 'full-song'
    $caseKey = "en-$caseId-$duration"
    if ($caseKeys.ContainsKey($caseKey)) { continue }
    $caseKeys[$caseKey] = $true
    $cases.Add([pscustomobject]@{
        Language = 'en'
        VocalLanguage = 'en'
        LanguageName = $englishEntry.Value.name
        Lyrics = $englishEntry.Value.lyrics
        DurationSeconds = $duration
        CaseId = $caseId
        Focus = $englishEntry.Value.focus
        Caption = $englishEntry.Value.caption
        CaseType = 'duration'
    })
}

New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$results = [System.Collections.Generic.List[object]]::new()
foreach ($case in $cases) {
    $caseName = '{0}_{1}_{2}s' -f $case.Language, $case.CaseId, $case.DurationSeconds
    $caseDirectory = Join-Path $OutputDirectory $caseName
    New-Item -ItemType Directory -Force -Path $caseDirectory | Out-Null
    $logPath = Join-Path $OutputDirectory "$caseName.run.log"
    $reportPath = Join-Path $caseDirectory 'release-e2e.json'
    $caption = if ([string]::IsNullOrWhiteSpace($case.Caption)) {
        "Uplifting melodic pop with expressive lead vocals sung in $($case.LanguageName)"
    } else {
        $case.Caption
    }
    $runError = $null

    $e2eParameters = @{
        Example = $example
        ModelDirectory = $ModelDirectory
        ReferenceAudio = $ReferenceAudio
        OutputDirectory = $caseDirectory
        LmModelName = $LmModelName
        DitModelName = $DitModelName
        DurationSeconds = $case.DurationSeconds
        InferenceSteps = $InferenceSteps
        Caption = $caption
        Lyrics = $case.Lyrics
        Language = $case.VocalLanguage
        Bpm = 96
        Key = 'C major'
        Meter = '4/4'
        Mode = 'vocal'
        Seed = $Seed
        GuidanceScale = 1.0
        Shift = 3.0
        Thinking = $true
    }

    try {
        & $e2eScript @e2eParameters *> $logPath
    } catch {
        $runError = $_.Exception.Message
    }
    if (Test-Path -LiteralPath $logPath -PathType Leaf) {
        Move-Item -LiteralPath $logPath -Destination (Join-Path $caseDirectory 'run.log')
    }

    if (Test-Path -LiteralPath $reportPath -PathType Leaf) {
        $report = Get-Content -LiteralPath $reportPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $status = $report.status
        if ($status -ne 'passed' -and $null -eq $runError) { $runError = $report.error }
        $result = [pscustomobject]@{
            status = $status
            case_type = $case.CaseType
            case_id = $case.CaseId
            test_focus = $case.Focus
            language = $case.Language
            requested_vocal_language = $case.VocalLanguage
            language_name = $case.LanguageName
            requested_duration_seconds = $case.DurationSeconds
            actual_duration_seconds = $report.timing.generated_audio_seconds
            real_time_factor = $report.timing.real_time_factor
            pcm_peak_abs = $report.timing.pcm.pcm_peak_abs
            pcm_rms = $report.timing.pcm.pcm_rms
            pcm_nonzero_samples = $report.timing.pcm.pcm_nonzero_samples
            pcm_clipped_samples = $report.timing.pcm.pcm_clipped_samples
            process_peak_working_set_bytes_sampled = $report.timing.process_peak_working_set_bytes_sampled
            gpu_peak_memory_used_mib_sampled = $report.timing.gpu_peak_memory_used_mib_sampled
            output_file = (Join-Path $caseName $report.output.file)
            output_sha256 = $report.output.sha256
            report_file = (Join-Path $caseName 'release-e2e.json')
            log_file = (Join-Path $caseName 'run.log')
            error = $runError
        }
    } else {
        $result = [pscustomobject]@{
            status = 'failed'
            case_type = $case.CaseType
            case_id = $case.CaseId
            test_focus = $case.Focus
            language = $case.Language
            requested_vocal_language = $case.VocalLanguage
            language_name = $case.LanguageName
            requested_duration_seconds = $case.DurationSeconds
            actual_duration_seconds = $null
            real_time_factor = $null
            pcm_peak_abs = $null
            pcm_rms = $null
            pcm_nonzero_samples = $null
            pcm_clipped_samples = $null
            process_peak_working_set_bytes_sampled = $null
            gpu_peak_memory_used_mib_sampled = $null
            output_file = $null
            output_sha256 = $null
            report_file = $null
            log_file = (Join-Path $caseName 'run.log')
            error = $runError
        }
    }
    $results.Add($result)
    Write-Output "[$($result.status)] $caseName ($($case.Focus))"
}

$summary = [ordered]@{
    schema_version = 2
    captured_at_utc = [DateTime]::UtcNow.ToString('o')
    reference_file = [System.IO.Path]::GetFileName($ReferenceAudio)
    reference_sha256 = (Get-FileHash -LiteralPath $ReferenceAudio -Algorithm SHA256).Hash
    models = [ordered]@{
        lm = $LmModelName
        dit = $DitModelName
        text_encoder = 'Qwen3-Embedding-0.6B-Q8_0.gguf'
        vae = 'vae-BF16.gguf'
    }
    configuration = [ordered]@{
        languages = $Languages
        language_duration_seconds = $LanguageDurationSeconds
        english_duration_sweep_seconds = $EnglishDurationSweep
        inference_steps = $InferenceSteps
        seed = $Seed
        cases = $cases.Count
    }
    results = @($results)
}
[System.IO.File]::WriteAllText(
    $summaryPath,
    ($summary | ConvertTo-Json -Depth 8),
    [System.Text.UTF8Encoding]::new($false)
)

$failed = @($results | Where-Object { $_.status -ne 'passed' })
Write-Output "Matrix summary: $summaryPath ($($results.Count - $failed.Count)/$($results.Count) passed)"
if ($failed.Count -gt 0) { exit 1 }
