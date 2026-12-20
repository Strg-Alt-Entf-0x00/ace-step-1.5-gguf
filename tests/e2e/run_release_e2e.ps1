param(
    [Parameter(Mandatory = $true)] [string] $Example,
    [Parameter(Mandatory = $true)] [string] $ModelDirectory,
    [Parameter(Mandatory = $true)] [string] $ReferenceAudio,
    [Parameter(Mandatory = $true)] [string] $OutputDirectory,
    [string] $AudioCodesFile = '',
    [switch] $CaptureGeneratedAudioCodes,
    [string] $LmModelName = 'acestep-5Hz-lm-0.6B-Q8_0.gguf',
    [string] $DitModelName = 'acestep-v15-turbo-Q8_0.gguf',
    [string] $TextEncoderModelName = 'Qwen3-Embedding-0.6B-Q8_0.gguf',
    [string] $VaeModelName = 'vae-BF16.gguf',
    [ValidateRange(1, 600)] [int] $DurationSeconds = 30,
    [ValidateRange(1, 1000)] [int] $InferenceSteps = 8,
    [string] $Caption = 'release validation electronic track',
    [string] $Lyrics = "[Verse]`nRelease validation is running",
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
if ($CaptureGeneratedAudioCodes -and $AudioCodesFile) {
    throw 'Generated audio-code capture is only supported for full LM generation.'
}
if (Test-Path -LiteralPath $OutputDirectory) {
    if (Get-ChildItem -LiteralPath $OutputDirectory -Force | Select-Object -First 1) {
        throw "Output directory must be new or empty: $OutputDirectory"
    }
}
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$OutputDirectory = (Resolve-Path -LiteralPath $OutputDirectory).Path
$output = Join-Path $OutputDirectory 'release-e2e.wav'
$reportPath = Join-Path $OutputDirectory 'release-e2e.json'
$generatedAudioCodesPath = Join-Path $OutputDirectory 'generated-audio-codes.csv'
function Find-Model([string] $name) {
    $match = Get-ChildItem -LiteralPath $ModelDirectory -Recurse -File -Filter $name | Select-Object -First 1
    if ($null -eq $match) { throw "Required model is missing: $name" }
    return $match.FullName
}

function Get-TextSha256([string] $value) {
    $hasher = [System.Security.Cryptography.SHA256]::Create()
    try {
        $digest = $hasher.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($value))
        return [BitConverter]::ToString($digest).Replace('-', '')
    } finally {
        $hasher.Dispose()
    }
}

function Get-Pcm16WavMetrics([string] $path) {
    $stream = [System.IO.File]::OpenRead($path)
    $reader = [System.IO.BinaryReader]::new($stream)
    try {
        if ([System.Text.Encoding]::ASCII.GetString($reader.ReadBytes(4)) -ne 'RIFF') {
            throw "Generated output is not a RIFF file: $path"
        }
        [void] $reader.ReadUInt32()
        if ([System.Text.Encoding]::ASCII.GetString($reader.ReadBytes(4)) -ne 'WAVE') {
            throw "Generated output is not a WAVE file: $path"
        }

        $audioFormat = $null
        $channels = $null
        $sampleRate = $null
        $bitsPerSample = $null
        $dataOffset = $null
        $dataBytes = $null
        while ($stream.Position + 8 -le $stream.Length) {
            $chunkName = [System.Text.Encoding]::ASCII.GetString($reader.ReadBytes(4))
            $chunkBytes = [long] $reader.ReadUInt32()
            $chunkStart = $stream.Position
            if ($chunkName -eq 'fmt ') {
                if ($chunkBytes -lt 16) { throw "Invalid WAV format chunk: $path" }
                $audioFormat = $reader.ReadUInt16()
                $channels = $reader.ReadUInt16()
                $sampleRate = $reader.ReadUInt32()
                [void] $reader.ReadUInt32()
                [void] $reader.ReadUInt16()
                $bitsPerSample = $reader.ReadUInt16()
            } elseif ($chunkName -eq 'data') {
                $dataOffset = $chunkStart
                $dataBytes = $chunkBytes
            }

            $nextChunk = $chunkStart + $chunkBytes + ($chunkBytes % 2)
            if ($nextChunk -gt $stream.Length) { throw "Truncated WAV chunk: $path" }
            $stream.Position = $nextChunk
        }

        if ($null -eq $audioFormat -or $null -eq $dataOffset -or $null -eq $dataBytes) {
            throw "WAV format or data chunk is missing: $path"
        }
        if ($audioFormat -ne 1 -or $bitsPerSample -ne 16 -or $channels -lt 1 -or $sampleRate -lt 1) {
            throw "Expected PCM16 WAV output: $path"
        }
        if (($dataBytes % 2) -ne 0 -or ($dataOffset + $dataBytes) -gt $stream.Length) {
            throw "Invalid PCM16 data length: $path"
        }

        $stream.Position = $dataOffset
        $remaining = $dataBytes
        $buffer = New-Object byte[] 65536
        [long] $sampleCount = 0
        [long] $nonzeroSamples = 0
        [long] $clippedSamples = 0
        [int] $peak = 0
        [double] $sumSquares = 0
        while ($remaining -gt 0) {
            $requested = [int] [Math]::Min($buffer.Length, $remaining)
            $read = $stream.Read($buffer, 0, $requested)
            if ($read -ne $requested) { throw "Truncated PCM data: $path" }
            for ($offset = 0; $offset -lt $read; $offset += 2) {
                $sample = [BitConverter]::ToInt16($buffer, $offset)
                $absolute = [Math]::Abs([int] $sample)
                if ($absolute -gt $peak) { $peak = $absolute }
                if ($sample -ne 0) { $nonzeroSamples++ }
                if ($sample -eq -32768 -or $sample -eq 32767) { $clippedSamples++ }
                $sumSquares += [double] $sample * $sample
                $sampleCount++
            }
            $remaining -= $read
        }

        $bytesPerSecond = [double] $sampleRate * $channels * ($bitsPerSample / 8)
        $rms = if ($sampleCount -gt 0) { [Math]::Sqrt($sumSquares / $sampleCount) } else { 0.0 }
        return [ordered]@{
            sample_rate_hz = [long] $sampleRate
            channels = [int] $channels
            bits_per_sample = [int] $bitsPerSample
            duration_seconds = if ($bytesPerSecond -gt 0) { [Math]::Round($dataBytes / $bytesPerSecond, 3) } else { 0.0 }
            pcm_peak_abs = $peak
            pcm_rms = [Math]::Round($rms, 2)
            pcm_sample_count = $sampleCount
            pcm_nonzero_samples = $nonzeroSamples
            pcm_clipped_samples = $clippedSamples
            is_non_silent = ($nonzeroSamples -gt 0 -and $rms -gt 1.0)
        }
    } finally {
        $reader.Dispose()
    }
}

$lm = Find-Model $LmModelName
$dit = Find-Model $DitModelName
$text = Find-Model $TextEncoderModelName
$vae = Find-Model $VaeModelName

$requiredInputs = @($Example)
if ($ReferenceAudio -ne '-') {
    $requiredInputs += $ReferenceAudio
}
if ($AudioCodesFile) {
    if ($Thinking) {
        throw 'Audio-code replay requires Thinking = $false.'
    }
    $requiredInputs += $AudioCodesFile
}
foreach ($path in $requiredInputs) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Required E2E input is missing: $path"
    }
}
$Example = (Resolve-Path -LiteralPath $Example).Path
if ($ReferenceAudio -ne '-') {
    $ReferenceAudio = (Resolve-Path -LiteralPath $ReferenceAudio).Path
}
if ($AudioCodesFile) {
    $AudioCodesFile = (Resolve-Path -LiteralPath $AudioCodesFile).Path
    $audioCodesText = [System.IO.File]::ReadAllText($AudioCodesFile)
    if ([string]::IsNullOrWhiteSpace($audioCodesText)) {
        throw "Audio-code replay file is empty: $AudioCodesFile"
    }
    $audioCodeIds = @($audioCodesText.Trim().Split(','))
    if (@($audioCodeIds | Where-Object { $_ -notmatch '^\d+$' }).Count -gt 0) {
        throw "Audio-code replay file must contain comma-separated integer IDs: $AudioCodesFile"
    }
    $audioCodeCount = $audioCodeIds.Count
}

$stopwatch = [System.Diagnostics.Stopwatch]::StartNew()
$exitCode = $null
$failure = $null
$status = 'failed'
$stdout = ''
$stderr = ''
$process = $null
$peakWorkingSetBytes = [long] 0
$wavMetrics = $null
$generatedAudioCodeCount = $null
$generatedAudioCodesMetadata = $null
$durationTolerance = [Math]::Max(0.6, $DurationSeconds * 0.03)
$gpuSamples = [System.Collections.Generic.List[object]]::new()
$systemCpuSamples = [System.Collections.Generic.List[object]]::new()
$hostCollectionErrors = [System.Collections.Generic.List[string]]::new()
$hostInfo = [ordered]@{
    os_name = $null
    os_version = $null
    os_build = $null
    cpu = $null
    physical_core_count = $null
    logical_processor_count = $null
    system_memory_total_bytes = $null
    gpu_nvidia_smi = $null
}
$arguments = @(
    $lm, $dit, $text, $vae, $ReferenceAudio, $output,
    $Caption, $Lyrics, 'euler', $Language, $Bpm, $Key, $Meter, $DurationSeconds,
    $Mode, $Seed, $InferenceSteps,
    $GuidanceScale.ToString([Globalization.CultureInfo]::InvariantCulture),
    $Shift.ToString([Globalization.CultureInfo]::InvariantCulture),
    $(if ($Thinking) { 'thinking' } else { 'nothinking' })
)
if ($AudioCodesFile) {
    $arguments += (Resolve-Path -LiteralPath $AudioCodesFile).Path
} elseif ($CaptureGeneratedAudioCodes) {
    $arguments += '-'
}
if ($CaptureGeneratedAudioCodes) {
    $arguments += $generatedAudioCodesPath
}
$argumentString = ($arguments | ForEach-Object {
    $value = [string] $_
    '"' + ($value -replace '"', '\"') + '"'
}) -join ' '
$startInfo = [System.Diagnostics.ProcessStartInfo]::new()
$startInfo.FileName = $Example
$startInfo.Arguments = $argumentString
$startInfo.WorkingDirectory = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$startInfo.UseShellExecute = $false
$startInfo.CreateNoWindow = $true
$startInfo.RedirectStandardOutput = $true
$startInfo.RedirectStandardError = $true
$nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
try {
    $processorInfo = Get-CimInstance Win32_Processor -ErrorAction Stop | Select-Object -First 1
    $operatingSystemInfo = Get-CimInstance Win32_OperatingSystem -ErrorAction Stop
    $hostInfo.os_name = $operatingSystemInfo.Caption
    $hostInfo.os_version = $operatingSystemInfo.Version
    $hostInfo.os_build = $operatingSystemInfo.BuildNumber
    $hostInfo.cpu = $processorInfo.Name
    $hostInfo.physical_core_count = $processorInfo.NumberOfCores
    $hostInfo.logical_processor_count = $processorInfo.NumberOfLogicalProcessors
    $hostInfo.system_memory_total_bytes = [long] ([double]$operatingSystemInfo.TotalVisibleMemorySize * 1KB)
} catch {
    $hostCollectionErrors.Add($_.Exception.GetType().Name)
}
if ($null -ne $nvidiaSmi) {
    $gpuInfo = & $nvidiaSmi.Source --query-gpu=name,driver_version,memory.total --format=csv,noheader,nounits 2>$null
    if ($LASTEXITCODE -eq 0) {
        $hostInfo.gpu_nvidia_smi = ($gpuInfo -join '; ')
    } else {
        $hostCollectionErrors.Add("NvidiaSmiExitCode:$LASTEXITCODE")
    }
} else {
    $hostCollectionErrors.Add('NvidiaSmiUnavailable')
}
try {
    $process = [System.Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    [void] $process.Start()
    $stdoutTask = $process.StandardOutput.ReadToEndAsync()
    $stderrTask = $process.StandardError.ReadToEndAsync()
    while (-not $process.WaitForExit(1000)) {
        $process.Refresh()
        $workingSetBytes = [long] $process.WorkingSet64
        if ($workingSetBytes -gt $peakWorkingSetBytes) {
            $peakWorkingSetBytes = $workingSetBytes
        }
        $systemCpuUsage = $null
        $systemCpuSampleError = $null
        try {
            $cpuCounter = Get-CimInstance -ClassName Win32_PerfFormattedData_PerfOS_Processor `
                -Filter "Name='_Total'" -ErrorAction Stop | Select-Object -First 1
            if ($null -eq $cpuCounter) {
                $systemCpuSampleError = 'CounterUnavailable'
            } else {
                $systemCpuUsage = [int] $cpuCounter.PercentProcessorTime
            }
        } catch {
            $systemCpuSampleError = $_.Exception.GetType().Name
        }
        $systemCpuSamples.Add([pscustomobject]@{
            elapsed_seconds = [Math]::Round($stopwatch.Elapsed.TotalSeconds, 1)
            utilization_percent = $systemCpuUsage
            sample_error_type = $systemCpuSampleError
        })
        if ($null -ne $nvidiaSmi) {
            $gpuStart = [System.Diagnostics.ProcessStartInfo]::new()
            $gpuStart.FileName = $nvidiaSmi.Source
            $gpuStart.Arguments = '--query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits'
            $gpuStart.UseShellExecute = $false
            $gpuStart.CreateNoWindow = $true
            $gpuStart.RedirectStandardOutput = $true
            $gpuStart.RedirectStandardError = $true
            $gpuProcess = [System.Diagnostics.Process]::Start($gpuStart)
            $gpuOutput = $gpuProcess.StandardOutput.ReadToEnd().Trim()
            $gpuError = $gpuProcess.StandardError.ReadToEnd()
            $gpuProcess.WaitForExit()
            if ($gpuProcess.ExitCode -eq 0 -and $gpuOutput -match '^(\d+)\s*,\s*(\d+)') {
                $gpuSamples.Add([pscustomobject]@{
                    elapsed_seconds = [Math]::Round($stopwatch.Elapsed.TotalSeconds, 1)
                    memory_used_mib = [int] $matches[1]
                    utilization_percent = [int] $matches[2]
                })
            }
            $gpuProcess.Dispose()
        }
    }
    $process.WaitForExit()
    $stdout = $stdoutTask.GetAwaiter().GetResult()
    $stderr = $stderrTask.GetAwaiter().GetResult()
    $stopwatch.Stop()
    $exitCode = $process.ExitCode
    $process.Refresh()
    $processPeakWorkingSetBytes = [long] $process.PeakWorkingSet64
    if ($processPeakWorkingSetBytes -gt $peakWorkingSetBytes) {
        $peakWorkingSetBytes = $processPeakWorkingSetBytes
    }
    if ($stdout) { Write-Output $stdout.TrimEnd() }
    if ($stderr) { Write-Host $stderr.TrimEnd() }
    if ($exitCode -ne 0) {
        throw "ACE-Step E2E example failed with exit code $exitCode"
    }

    $generatedCodeMatch = [regex]::Match(
        $stdout + "`n" + $stderr,
        '\[LM-Phase2 Batch\d+\]\s+seed=\d+,\s*(\d+)\s+codes'
    )
    if ($generatedCodeMatch.Success) {
        $generatedAudioCodeCount = [int] $generatedCodeMatch.Groups[1].Value
    }
    if ($CaptureGeneratedAudioCodes) {
        if (-not (Test-Path -LiteralPath $generatedAudioCodesPath -PathType Leaf)) {
            throw "Engine did not write generated audio codes: $generatedAudioCodesPath"
        }
        $generatedAudioCodesText = [System.IO.File]::ReadAllText($generatedAudioCodesPath).Trim()
        if ($generatedAudioCodesText -notmatch '^\d+(,\d+)*$') {
            throw "Generated audio codes are not a comma-separated integer sequence: $generatedAudioCodesPath"
        }
        $generatedAudioCodeIds = @($generatedAudioCodesText.Split(','))
        if ($null -ne $generatedAudioCodeCount -and $generatedAudioCodeCount -ne $generatedAudioCodeIds.Count) {
            throw "Generated audio-code count mismatch: log=$generatedAudioCodeCount file=$($generatedAudioCodeIds.Count)"
        }
        if ($null -eq $generatedAudioCodeCount) {
            $generatedAudioCodeCount = $generatedAudioCodeIds.Count
        }
        $generatedAudioCodesMetadata = [ordered]@{
            file = [System.IO.Path]::GetFileName($generatedAudioCodesPath)
            bytes = (Get-Item -LiteralPath $generatedAudioCodesPath).Length
            code_count = $generatedAudioCodeIds.Count
            sha256 = (Get-FileHash -LiteralPath $generatedAudioCodesPath -Algorithm SHA256).Hash
        }
    }

    $wavMetrics = Get-Pcm16WavMetrics $output
    if ($wavMetrics.duration_seconds -gt ($DurationSeconds + 0.01)) {
        throw "Generated duration $($wavMetrics.duration_seconds)s exceeds the requested $($DurationSeconds)s"
    }
    if (($DurationSeconds - $wavMetrics.duration_seconds) -gt $durationTolerance) {
        throw "Generated duration $($wavMetrics.duration_seconds)s is shorter than requested $($DurationSeconds)s by more than the $durationTolerance s tolerance"
    }
    if (-not $wavMetrics.is_non_silent) { throw "Generated output is silent: $output" }
    $status = 'passed'
} catch {
    $failure = $_.Exception.Message
    throw
} finally {
    $stopwatch.Stop()
    $stdoutLogPath = Join-Path $OutputDirectory 'engine.stdout.log'
    $stderrLogPath = Join-Path $OutputDirectory 'engine.stderr.log'
    [System.IO.File]::WriteAllText($stdoutLogPath, $stdout, [System.Text.UTF8Encoding]::new($false))
    [System.IO.File]::WriteAllText($stderrLogPath, $stderr, [System.Text.UTF8Encoding]::new($false))
    $outputBytes = 0
    $generatedDurationSeconds = 0.0
    $outputHash = $null
    if (Test-Path -LiteralPath $output -PathType Leaf) {
        $outputBytes = (Get-Item -LiteralPath $output).Length
        $outputHash = (Get-FileHash -LiteralPath $output -Algorithm SHA256).Hash
        if ($null -ne $wavMetrics) { $generatedDurationSeconds = $wavMetrics.duration_seconds }
    }

    $referenceMetadata = if ($ReferenceAudio -eq '-') {
        [ordered]@{ used = $false }
    } else {
        [ordered]@{
            used = $true
            file = [System.IO.Path]::GetFileName($ReferenceAudio)
            bytes = (Get-Item -LiteralPath $ReferenceAudio).Length
            sha256 = (Get-FileHash -LiteralPath $ReferenceAudio -Algorithm SHA256).Hash
        }
    }
    $profileMetrics = [ordered]@{}
    foreach ($line in ($stderr -split "`r?`n")) {
        if ($line -match '\[Profile\]\s+(engine\.\w+)\s+elapsed_ms=([0-9.]+)') {
            $profileMetrics[$matches[1]] = [double] $matches[2]
        }
    }
    $gpuPeakMemory = $null
    $gpuPeakUtilization = $null
    if ($gpuSamples.Count -gt 0) {
        $gpuPeakMemory = ($gpuSamples | Measure-Object -Property memory_used_mib -Maximum).Maximum
        $gpuPeakUtilization = ($gpuSamples | Measure-Object -Property utilization_percent -Maximum).Maximum
    }
    $validSystemCpuSamples = @($systemCpuSamples | Where-Object { $null -ne $_.utilization_percent })
    $systemCpuPeakUtilization = if ($validSystemCpuSamples.Count -gt 0) {
        ($validSystemCpuSamples | Measure-Object -Property utilization_percent -Maximum).Maximum
    } else { $null }
    $report = [ordered]@{
        schema_version = 3
        captured_at_utc = [DateTime]::UtcNow.ToString('o')
        status = $status
        exit_code = $exitCode
        error = $failure
        host = $hostInfo
        host_collection_errors = @($hostCollectionErrors)
        timing = [ordered]@{
            elapsed_seconds = [Math]::Round($stopwatch.Elapsed.TotalSeconds, 3)
            generated_audio_seconds = [Math]::Round($generatedDurationSeconds, 3)
            real_time_factor = if ($generatedDurationSeconds -gt 0) {
                [Math]::Round($stopwatch.Elapsed.TotalSeconds / $generatedDurationSeconds, 4)
            } else { $null }
            engine_profile_ms = $profileMetrics
            process_peak_working_set_bytes_sampled = if ($peakWorkingSetBytes -gt 0) {
                $peakWorkingSetBytes
            } else { $null }
            system_cpu_peak_utilization_percent_sampled = $systemCpuPeakUtilization
            system_cpu_sample_count = $systemCpuSamples.Count
            system_cpu_samples = @($systemCpuSamples)
            gpu_peak_memory_used_mib_sampled = $gpuPeakMemory
            gpu_peak_utilization_percent_sampled = $gpuPeakUtilization
            gpu_sample_count = $gpuSamples.Count
            gpu_sample_interval_seconds = 1
            pcm = $wavMetrics
        }
        request = [ordered]@{
            duration_seconds = $DurationSeconds
            duration_tolerance_seconds = [Math]::Round($durationTolerance, 3)
            inference_steps = $InferenceSteps
            sampler = 'euler'
            seed = $Seed
            language = $Language
            bpm = $Bpm
            key = $Key
            meter = $Meter
            mode = $Mode
            thinking = $Thinking
            lyrics_characters = $Lyrics.Length
            lyrics_sha256 = Get-TextSha256 $Lyrics
            guidance_scale = $GuidanceScale
            shift = $Shift
        }
        models = [ordered]@{
            lm = [System.IO.Path]::GetFileName($lm)
            dit = [System.IO.Path]::GetFileName($dit)
            text_encoder = [System.IO.Path]::GetFileName($text)
            vae = [System.IO.Path]::GetFileName($vae)
        }
        audio_codes_replay = if ($AudioCodesFile) {
            [ordered]@{
                file = [System.IO.Path]::GetFileName($AudioCodesFile)
                bytes = (Get-Item -LiteralPath $AudioCodesFile).Length
                code_count = $audioCodeCount
                sha256 = (Get-FileHash -LiteralPath $AudioCodesFile -Algorithm SHA256).Hash
            }
        } else { $null }
        generated_audio_code_count = $generatedAudioCodeCount
        generated_audio_codes = $generatedAudioCodesMetadata
        logs = [ordered]@{
            stdout = [System.IO.Path]::GetFileName($stdoutLogPath)
            stderr = [System.IO.Path]::GetFileName($stderrLogPath)
        }
        reference = $referenceMetadata
        output = [ordered]@{
            file = [System.IO.Path]::GetFileName($output)
            bytes = $outputBytes
            sha256 = $outputHash
        }
    }
    [System.IO.File]::WriteAllText(
        $reportPath,
        ($report | ConvertTo-Json -Depth 6),
        [System.Text.UTF8Encoding]::new($false)
    )
}
Write-Output "E2E passed: $output ($outputBytes bytes, $($stopwatch.Elapsed.TotalSeconds.ToString('F3')) seconds)"