param(
    [string[]] $Source
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$manifestPath = Join-Path $PSScriptRoot "reference-sources.json"
$destinationRoot = Join-Path $projectRoot ".builds\benchmark-deps\references"

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "Git is required to fetch benchmark reference sources."
}

$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
if ($manifest.schema_version -ne 1 -or -not $manifest.sources) {
    throw "Unsupported or empty benchmark reference manifest: $manifestPath"
}

$sources = @($manifest.sources)
if ($Source -and $Source.Count -gt 0) {
    $sources = @($sources | Where-Object { $Source -contains $_.directory })
    if ($sources.Count -ne $Source.Count) {
        throw "Unknown reference source requested. Valid IDs: $($manifest.sources.directory -join ', ')"
    }
}

New-Item -ItemType Directory -Path $destinationRoot -Force | Out-Null

foreach ($sourceEntry in $sources) {
    if ($sourceEntry.commit -notmatch '^[0-9a-f]{40}$' -or
        $sourceEntry.directory -notmatch '^[a-z0-9][a-z0-9-]*$' -or
        $sourceEntry.branch -notmatch '^[A-Za-z0-9._/-]+$' -or
        $sourceEntry.repository -notmatch '^https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.git$') {
        throw "Invalid benchmark reference manifest entry: $($sourceEntry.name)"
    }

    $targetPath = Join-Path $destinationRoot $sourceEntry.directory
    if (Test-Path -LiteralPath $targetPath) {
        $actualCommit = (& git -C $targetPath rev-parse HEAD 2>$null)
        if ($LASTEXITCODE -ne 0) {
            throw "Reference destination exists but is not a Git checkout: $targetPath"
        }
        $actualRemote = (& git -C $targetPath remote get-url origin 2>$null)
        if ($LASTEXITCODE -ne 0) {
            throw "Could not read the Git remote for benchmark reference '$($sourceEntry.name)'."
        }
        if ($actualCommit.Trim() -ne $sourceEntry.commit -or
            $actualRemote.Trim() -ne $sourceEntry.repository) {
            throw "Reference '$($sourceEntry.name)' does not match its pinned source. Move it aside before fetching again: $targetPath"
        }
        if ($sourceEntry.submodules) {
            & git -C $targetPath submodule update --init --recursive
            if ($LASTEXITCODE -ne 0) {
                throw "Could not fetch submodules for benchmark reference '$($sourceEntry.name)'."
            }
        }
        $workingTree = (& git -C $targetPath status --porcelain --untracked-files=all)
        if ($LASTEXITCODE -ne 0 -or -not [string]::IsNullOrWhiteSpace(($workingTree -join ""))) {
            throw "Reference '$($sourceEntry.name)' is not a clean checkout of its pinned source: $targetPath"
        }
        Write-Output "Already present at pinned commit: $($sourceEntry.name) ($($sourceEntry.commit))"
        continue
    }

    $temporaryPath = Join-Path $destinationRoot (
        ".$($sourceEntry.directory).$([Guid]::NewGuid().ToString('N')).tmp"
    )
    try {
        Write-Output "Fetching $($sourceEntry.name) at $($sourceEntry.commit)..."
        & git clone --filter=blob:none --no-checkout --no-tags `
            --single-branch --branch $sourceEntry.branch `
            $sourceEntry.repository $temporaryPath
        if ($LASTEXITCODE -ne 0) {
            throw "Git clone failed for benchmark reference '$($sourceEntry.name)'."
        }

        & git -C $temporaryPath fetch --depth 1 origin $sourceEntry.commit
        if ($LASTEXITCODE -ne 0) {
            throw "Could not fetch pinned commit $($sourceEntry.commit) for '$($sourceEntry.name)'."
        }

        & git -C $temporaryPath checkout --detach $sourceEntry.commit
        if ($LASTEXITCODE -ne 0) {
            throw "Could not check out pinned commit $($sourceEntry.commit) for '$($sourceEntry.name)'."
        }

        if ($sourceEntry.submodules) {
            & git -C $temporaryPath submodule update --init --recursive
            if ($LASTEXITCODE -ne 0) {
                throw "Could not fetch submodules for benchmark reference '$($sourceEntry.name)'."
            }
        }

        $actualCommit = (& git -C $temporaryPath rev-parse HEAD).Trim()
        if ($LASTEXITCODE -ne 0 -or $actualCommit -ne $sourceEntry.commit) {
            throw "Fetched benchmark reference '$($sourceEntry.name)' does not match the pinned commit."
        }

        Move-Item -LiteralPath $temporaryPath -Destination $targetPath
        Write-Output "Ready: $targetPath"
    } finally {
        if (Test-Path -LiteralPath $temporaryPath) {
            Remove-Item -LiteralPath $temporaryPath -Recurse -Force
        }
    }
}
