#requires -Version 5
<#
.SYNOPSIS
  Simple start/stop control for WRAF running in Docker.

.DESCRIPTION
  Thin wrapper around `docker compose`. The container runs the WRAF agent,
  serves the dashboard at http://localhost:7860, and reaches the Ollama daemon
  on your HOST (so it can use the cloud model you signed in to).

.EXAMPLE
  .\wraf.ps1 start      # build (first run) + start in the background, then open the UI
  .\wraf.ps1 stop       # stop and remove the container
  .\wraf.ps1 logs       # follow the agent logs (Ctrl+C to detach)
  .\wraf.ps1 restart    # stop + rebuild + start
  .\wraf.ps1 status     # show container status
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet('start', 'stop', 'restart', 'logs', 'status', 'build')]
    [string]$Command = 'start'
)

$ErrorActionPreference = 'Stop'
Set-Location -Path $PSScriptRoot

function Ensure-DockerInPath {
    # If `docker` is not available, search for it and add to PATH
    if (Get-Command docker -ErrorAction SilentlyContinue) { return }
    
    $dockerPaths = @(
        'C:\Program Files\Docker\Docker\resources\bin',
        'C:\Program Files (x86)\Docker\Docker\resources\bin',
        "${env:ProgramFiles}\Docker\Docker\resources\bin"
    )
    
    foreach ($path in $dockerPaths) {
        if (Test-Path "$path\docker.exe") {
            $env:PATH = "$path;$env:PATH"
            return
        }
    }
    
    Write-Host '[wraf] ERROR: Docker CLI not found in PATH or standard installation paths.' -ForegroundColor Red
    Write-Host '[wraf] Install Docker Desktop: https://www.docker.com/products/docker-desktop' -ForegroundColor Yellow
    exit 1
}

function Test-DockerRunning {
    try { docker info *> $null; return $true } catch { return $false }
}

function Test-OllamaReachable {
    try {
        Invoke-WebRequest -Uri 'http://localhost:11434/api/tags' -UseBasicParsing -TimeoutSec 3 *> $null
        return $true
    } catch { return $false }
}

function Show-OllamaHint {
    Write-Host ''
    Write-Host '[wraf] The container reaches Ollama on your host via host.docker.internal.' -ForegroundColor Yellow
    Write-Host '[wraf] A daemon bound only to 127.0.0.1 is NOT reachable from Docker.' -ForegroundColor Yellow
    Write-Host '[wraf] Stop any running `ollama serve`, then start it bound to all interfaces:' -ForegroundColor Yellow
    Write-Host '         $env:OLLAMA_HOST="0.0.0.0:11434"; ollama serve' -ForegroundColor Cyan
    Write-Host ''
}

Ensure-DockerInPath

switch ($Command) {
    'start' {
        if (-not (Test-DockerRunning)) {
            Write-Host '[wraf] Docker is not running. Start Docker Desktop and try again.' -ForegroundColor Red
            exit 1
        }
        if (-not (Test-OllamaReachable)) {
            Write-Host '[wraf] WARNING: Ollama is not answering on http://localhost:11434.' -ForegroundColor Yellow
            Show-OllamaHint
        }
        else {
            Show-OllamaHint
        }
        docker compose up -d --build
        Write-Host ''
        Write-Host '[wraf] Started. Open the dashboard:  http://localhost:7860' -ForegroundColor Green
        Write-Host '[wraf] Follow the agent:             .\wraf.ps1 logs' -ForegroundColor Green
        Write-Host '[wraf] Stop everything:              .\wraf.ps1 stop' -ForegroundColor Green
    }
    'stop' {
        docker compose down
        Write-Host '[wraf] Stopped.' -ForegroundColor Green
    }
    'restart' {
        docker compose down
        docker compose up -d --build
        Write-Host '[wraf] Restarted. Dashboard: http://localhost:7860' -ForegroundColor Green
    }
    'logs' { docker compose logs -f }
    'status' { docker compose ps }
    'build' { docker compose build }
}
