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
$logName = "${timestamp}_build.log"
$logPath = Join-Path $logDirectory $logName
$suffix = 1
while (Test-Path -LiteralPath $logPath) {
    $logName = '{0}_build_{1:D2}.log' -f $timestamp, $suffix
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
    $normalizedLevel = $Level.PadRight(5)
    $line = "[$date] [$time] [$normalizedLevel] [$Stage] $Message"
    $script:LogWriter.WriteLine($line)
    if ($Echo) {
        [Console]::Out.WriteLine($Message)
    }
}

function Repair-StaleCMakeCache {
    param([string[]]$Arguments, [string]$Stage)

    $buildPath = $null
    $sourcePath = $PSScriptRoot
    for ($index = 0; $index -lt ($Arguments.Count - 1); $index++) {
        if ($Arguments[$index] -ieq '-B') { $buildPath = $Arguments[$index + 1] }
        elseif ($Arguments[$index] -ieq '-S') { $sourcePath = $Arguments[$index + 1] }
    }
    if (-not $buildPath) { return }
    $buildPath = [System.IO.Path]::GetFullPath($buildPath).TrimEnd([char[]]@('\', '/'))
    $sourcePath = [System.IO.Path]::GetFullPath($sourcePath).TrimEnd([char[]]@('\', '/'))
    $projectPath = [System.IO.Path]::GetFullPath($PSScriptRoot).TrimEnd([char[]]@('\', '/'))
    if (-not $buildPath.StartsWith($projectPath + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to repair CMake cache outside the project: $buildPath"
    }
    $cachePath = Join-Path $buildPath 'CMakeCache.txt'
    if (-not (Test-Path -LiteralPath $cachePath -PathType Leaf)) { return }
    $cache = Get-Content -LiteralPath $cachePath -ErrorAction Stop
    $sourceEntry = $cache | Where-Object { $_ -match '^CMAKE_HOME_DIRECTORY:INTERNAL=' } | Select-Object -First 1
    $buildEntry = $cache | Where-Object { $_ -match '^CMAKE_CACHEFILE_DIR:INTERNAL=' } | Select-Object -First 1
    $cachedSource = if ($sourceEntry) { $sourceEntry -replace '^CMAKE_HOME_DIRECTORY:INTERNAL=', '' } else { '' }
    $cachedBuild = if ($buildEntry) { $buildEntry -replace '^CMAKE_CACHEFILE_DIR:INTERNAL=', '' } else { '' }
    if (($cachedSource -and [System.IO.Path]::GetFullPath($cachedSource).TrimEnd([char[]]@('\', '/')) -ne $sourcePath) -or
        ($cachedBuild -and [System.IO.Path]::GetFullPath($cachedBuild).TrimEnd([char[]]@('\', '/')) -cne $buildPath)) {
        Write-BuildLog -Level 'WARN ' -Stage $Stage -Message "Stale CMake cache detected; recreating generated build directory '$buildPath'."
        Remove-Item -LiteralPath $buildPath -Recurse -Force -ErrorAction Stop
    }
}

function Invoke-LoggedCommand {
    param(
        [string]$Executable,
        [string]$Stage,
        [string[]]$Arguments
    )

    if ($Executable -eq 'cmake' -and $Arguments -contains '-B') {
        Repair-StaleCMakeCache -Arguments $Arguments -Stage $Stage
    }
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
    Write-BuildLog -Level 'SUCCESS' -Stage $Stage -Message "Command completed successfully [exit=0]"
}

$exitCode = 0
$stage = 'configure'
Write-BuildLog -Level 'INFO ' -Stage 'build' -Message "ACE-Step 1.5 GGUF; UTF-8; profile=$Profile; command=build.ps1 -Profile $Profile" -Echo
Write-BuildLog -Level 'START' -Stage 'build' -Message 'Build started' -Echo

try {
    $buildRelative = switch ($Profile) {
        'CPU' { '.builds\CPU\Release' }
        'CUDA' { '.builds\CUDA\Release' }
        'E2E' { '.builds\E2E\Release' }
        'DEBUG' { '.builds\DEBUG\Debug' }
    }
    $buildDirectory = Join-Path $repoRoot $buildRelative
    $configuration = if ($Profile -eq 'DEBUG') { 'Debug' } else { 'Release' }
    $installDirectory = Join-Path $repoRoot (
        '.dist\' + $(if ($Profile -eq 'DEBUG') { 'DEBUG\Debug' } else { "$Profile\Release" })
    )
    $configureArguments = @(
        '-S', $repoRoot,
        '-B', $buildDirectory,
        "-DCMAKE_INSTALL_PREFIX=$installDirectory",
        '-DACESTEP_BUILD_TESTS=ON',
        '-DACESTEP_BUILD_EXAMPLES=ON',
        '-DACESTEP_BUILD_BENCHMARKS=ON',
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
                throw 'The E2E profile requires -ReferenceAudio <path>; no default fixture is bundled.'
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
            $e2eTimestamp = $timestamp
            $e2eOutputDirectory = Join-Path $repoRoot ".data\e2e-runs\$e2eTimestamp"
            $e2eSequence = 1
            while (Test-Path -LiteralPath $e2eOutputDirectory) {
                $e2eTimestamp = '{0}_{1:D2}' -f $timestamp, $e2eSequence
                $e2eOutputDirectory = Join-Path $repoRoot ".data\e2e-runs\$e2eTimestamp"
                $e2eSequence++
            }
            $configureArguments += @(
                '-DACESTEP_BUILD_E2E_TESTS=ON',
                "-DACESTEP_E2E_REFERENCE_AUDIO=$referencePath",
                "-DACESTEP_E2E_LM_MODEL=$LmModel",
                "-DACESTEP_E2E_DIT_MODEL=$DitModel",
                "-DACESTEP_E2E_OUTPUT_DIRECTORY=$e2eOutputDirectory"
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

    $stage = 'install'
    if (Test-Path -LiteralPath $installDirectory) {
        Remove-Item -LiteralPath $installDirectory -Recurse -Force -ErrorAction Stop
    }
    Write-BuildLog -Level 'INFO ' -Stage 'install' -Message "Install directory: $installDirectory" -Echo
    Invoke-LoggedCommand -Executable 'cmake' -Stage 'install' -Arguments @(
        '--install', $buildDirectory,
        '--config', $configuration
    )

    $consumerBuildDirectory = Join-Path $buildDirectory 'package-consumer'
    $stage = 'package-consumer-configure'
    Invoke-LoggedCommand -Executable 'cmake' -Stage $stage -Arguments @(
        '-S', (Join-Path $repoRoot 'tests\package-consumer'),
        '-B', $consumerBuildDirectory,
        "-DCMAKE_PREFIX_PATH=$installDirectory"
    )

    $stage = 'package-consumer-build'
    Invoke-LoggedCommand -Executable 'cmake' -Stage $stage -Arguments @(
        '--build', $consumerBuildDirectory,
        '--config', $configuration,
        '--parallel', '4'
    )

    $stage = 'package-consumer-test'
    Invoke-LoggedCommand -Executable 'ctest' -Stage $stage -Arguments @(
        '--test-dir', $consumerBuildDirectory,
        '-C', $configuration,
        '--output-on-failure'
    )

    $packageTimestamp = $timestamp
    $packageDirectory = Join-Path $repoRoot ".dist\packages\$packageTimestamp"
    $packageSequence = 1
    while (Test-Path -LiteralPath $packageDirectory) {
        $packageTimestamp = '{0}_{1:D2}' -f $timestamp, $packageSequence
        $packageDirectory = Join-Path $repoRoot ".dist\packages\$packageTimestamp"
        $packageSequence++
    }

    $stage = 'package'
    Write-BuildLog -Level 'INFO ' -Stage 'package' -Message "Package directory: $packageDirectory" -Echo
    Invoke-LoggedCommand -Executable 'cpack' -Stage 'package' -Arguments @(
        '--config', (Join-Path $buildDirectory 'CPackConfig.cmake'),
        '-C', $configuration,
        '-B', $packageDirectory
    )

    $packageStagingDirectory = Join-Path $packageDirectory '_CPack_Packages'
    if (Test-Path -LiteralPath $packageStagingDirectory) {
        Remove-Item -LiteralPath $packageStagingDirectory -Recurse -Force -ErrorAction Stop
    }
    $packageArtifacts = @(Get-ChildItem -LiteralPath $packageDirectory -File -ErrorAction Stop)
    if ($packageArtifacts.Count -eq 0) {
        throw "CPack did not create a package artifact in '$packageDirectory'."
    }
    foreach ($artifact in $packageArtifacts) {
        $packageHash = Get-FileHash -LiteralPath $artifact.FullName -Algorithm SHA256 -ErrorAction Stop
        $checksumPath = "$($artifact.FullName).sha256"
        $checksumContent = '{0}  {1}{2}' -f $packageHash.Hash, $artifact.Name, [Environment]::NewLine
        [System.IO.File]::WriteAllText($checksumPath, $checksumContent, $utf8)
        Write-BuildLog -Level 'SUCCESS' -Stage 'package-checksum' `
            -Message "SHA-256 recorded in '$checksumPath': $($packageHash.Hash)"
    }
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
