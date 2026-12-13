[CmdletBinding()]
param(
    [ValidateSet('CPU', 'CUDA', 'E2E', 'DEBUG')]
    [string]$Profile = 'CPU',
    [string]$ReferenceAudio,
    [string]$LmModel = 'acestep-5Hz-lm-0.6B-Q8_0.gguf',
    [string]$DitModel = 'acestep-v15-turbo-Q8_0.gguf'
)

$ErrorActionPreference = 'Continue'
$Profile = $Profile.ToUpperInvariant()
$repoRoot = $PSScriptRoot
$env:PYTHONPYCACHEPREFIX = Join-Path $repoRoot '.pycache'
$logDirectory = Join-Path $repoRoot '.logs'

try {
    $null = New-Item -ItemType Directory -Path $logDirectory -Force -ErrorAction Stop
}
catch {
    [Console]::Error.WriteLine("[ERROR] Could not create log directory '$logDirectory': $($_.Exception.Message)")
    exit 1
}

$started = [DateTimeOffset]::Now
$timestamp = $started.ToString('yyyy-MM-dd_HH-mm-ss')
$logName = "${timestamp}_build_${Profile}.log"
$logPath = Join-Path $logDirectory $logName
$suffix = 1
while (Test-Path -LiteralPath $logPath) {
    $logName = "${timestamp}_build_${Profile}_$suffix.log"
    $logPath = Join-Path $logDirectory $logName
    $suffix++
}

$utf8 = New-Object System.Text.UTF8Encoding($false)
try {
    $script:LogWriter = New-Object System.IO.StreamWriter($logPath, $false, $utf8)
}
catch {
    [Console]::Error.WriteLine("[ERROR] Could not open build log '$logPath': $($_.Exception.Message)")
    exit 1
}
$script:LogWriter.AutoFlush = $true

function Write-BuildLog {
    param(
        [string]$Level,
        [string]$Stage,
        [string]$Message,
        [switch]$Echo
    )

    $now = [DateTimeOffset]::Now
    $date = $now.ToString('yyyy-MM-dd')
    $time = $now.ToString('HH:mm:ss.fffzzz')
    $line = "[$date] [$time] [$Level] [$Stage] $Message"
    $script:LogWriter.WriteLine($line)
    if ($Echo) {
        [Console]::Out.WriteLine($Message)
    }
}

function Invoke-LoggedCommand {
    param(
        [string]$Executable,
        [string]$Stage,
        [string[]]$Arguments
    )

    Write-BuildLog -Level 'INFO ' -Stage $Stage -Message ($Executable + ' ' + ($Arguments -join ' ')) -Echo
    & $Executable @Arguments 2>&1 | ForEach-Object {
        $line = $_.ToString()
        $level = 'INFO '
        if ($line -match '(?i)(fatal error|cmake error|errors while running ctest|\[FAIL\]|error [A-Z]+\d+)') {
            $level = 'ERROR'
        }
        elseif ($line -match '(?i)(warning [A-Z]+\d+|cmake warning|^\s*--\s*warning:)') {
            $level = 'WARN '
        }
        Write-BuildLog -Level $level -Stage $Stage -Message $line -Echo
    }

    $commandExitCode = $LASTEXITCODE
    if ($commandExitCode -ne 0) {
        throw "$Executable $Stage failed with exit code $commandExitCode."
    }
}

$exitCode = 0
$stage = 'configure'
$script:LogWriter.WriteLine('============================================================================')
$script:LogWriter.WriteLine(' ACE-Step 1.5 GGUF Build Log')
$script:LogWriter.WriteLine(' Encoding: UTF-8')
$script:LogWriter.WriteLine(" Profile:  $Profile")
$script:LogWriter.WriteLine(" Command:  build.ps1 -Profile $Profile")
$script:LogWriter.WriteLine('============================================================================')
Write-BuildLog -Level 'START' -Stage 'build' -Message 'Build started' -Echo

try {
    $buildRelative = switch ($Profile) {
        'CPU' { '.builds\release-check' }
        'CUDA' { '.builds\cuda-release' }
        'E2E' { '.builds\e2e' }
        'DEBUG' { '.builds\debug' }
    }
    $buildDirectory = Join-Path $repoRoot $buildRelative
    $installDirectory = Join-Path $repoRoot '.dist\install'
    $configuration = if ($Profile -eq 'DEBUG') { 'Debug' } else { 'Release' }
    $configureArguments = @(
        '-S', $repoRoot,
        '-B', $buildDirectory,
        "-DCMAKE_INSTALL_PREFIX=$installDirectory",
        '-DACESTEP_BUILD_TESTS=ON',
        '-DACESTEP_BUILD_EXAMPLES=ON',
        '-DACESTEP_BUILD_MODEL_TOOLS=ON',
        '-DACESTEP_BUILD_E2E_TESTS=OFF',
        '-DACESTEP_USE_CUDA=OFF',
        '-DACESTEP_USE_VULKAN=OFF'
    )

    switch ($Profile) {
        'CUDA' {
            $configureArguments += @(
                '-DACESTEP_USE_CUDA=ON'
            )
        }
        'E2E' {
            if ([string]::IsNullOrWhiteSpace($ReferenceAudio)) {
                $ReferenceAudio = Join-Path '.data' 'benchmarks\synthetic-reference.wav'
            }
            if ([System.IO.Path]::IsPathRooted($ReferenceAudio)) {
                $referencePath = [System.IO.Path]::GetFullPath($ReferenceAudio)
            }
            else {
                $referencePath = [System.IO.Path]::GetFullPath((Join-Path $repoRoot $ReferenceAudio))
            }
            if (-not (Test-Path -LiteralPath $referencePath -PathType Leaf)) {
                throw "E2E reference WAV not found: $referencePath"
            }
            $configureArguments += @(
                '-DACESTEP_BUILD_E2E_TESTS=ON',
                "-DACESTEP_E2E_REFERENCE_AUDIO=$referencePath",
                "-DACESTEP_E2E_LM_MODEL=$LmModel",
                "-DACESTEP_E2E_DIT_MODEL=$DitModel"
            )
        }
        'DEBUG' {
            $configureArguments += @(
                '-DACESTEP_ENABLE_LOGGING=ON',
                '-DACESTEP_ENABLE_VERBOSE_LOGGING=ON',
                '-DACESTEP_ENABLE_DEBUG_DUMPS=ON',
                '-DACESTEP_ENABLE_PROFILING=ON'
            )
        }
    }

    Write-BuildLog -Level 'INFO ' -Stage 'build' -Message "Build directory: $buildDirectory" -Echo

    Invoke-LoggedCommand -Executable 'cmake' -Stage 'cmake' -Arguments $configureArguments

    $stage = 'compile'
    Invoke-LoggedCommand -Executable 'cmake' -Stage 'compile' -Arguments @(
        '--build', $buildDirectory,
        '--config', $configuration,
        '--parallel', '4'
    )

    $stage = 'test'
    Invoke-LoggedCommand -Executable 'ctest' -Stage 'test' -Arguments @(
        '--test-dir', $buildDirectory,
        '-C', $configuration,
        '--output-on-failure'
    )
}
catch {
    $exitCode = 1
    Write-BuildLog -Level 'ERROR' -Stage $stage -Message $_.Exception.Message -Echo
}
finally {
    $stopped = [DateTimeOffset]::Now
    $duration = $stopped - $started
    $elapsed = '{0:00}:{1:00}:{2:00}.{3:000}' -f
        [math]::Floor($duration.TotalHours), $duration.Minutes,
        $duration.Seconds, $duration.Milliseconds
    $result = if ($exitCode -eq 0) { 'SUCCESS' } else { 'FAILED' }
    Write-BuildLog -Level $result -Stage 'build' -Message "Build finished [Duration: $elapsed] [exit=$exitCode]" -Echo
    $script:LogWriter.Dispose()
}

Write-Host "[INFO] Build log saved to: $logPath"
exit $exitCode
