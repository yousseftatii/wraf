# WRAF Docker Quick Start

## Start
```bash
docker compose up -d --build
```

## Stop
```bash
docker compose down
```

## Logs
```bash
docker compose logs -f
docker compose logs -f --tail 100
```

## Shell Access
```bash
docker compose exec wraf bash
docker compose exec wraf python3.10
```

## Change Task (before start)
```bash
export WRAF_TASK_ARG="rfs"
docker compose up -d --build

# or RML (default):
export WRAF_TASK_ARG="rml"
docker compose up -d --build
```

## GPU Setup
```bash
export WRAF_DEVICE="cuda"
docker compose up -d --build

# Reset to CPU:
export WRAF_DEVICE="cpu"
docker compose up -d --build
```

## Build Image Only
```bash
docker compose build
docker compose build --no-cache
```

## Run Command in Container
```bash
docker compose exec wraf python wraf_run.py --help
docker compose exec wraf ls -la /wraf_workspace
```

## Restart Service
```bash
docker compose restart wraf
docker compose restart wraf --time 30
```

## Remove Everything
```bash
docker compose down -v
docker rmi wraf:latest
```

## View Image
```bash
docker images | grep wraf
docker inspect wraf:latest
```

## Copy Files
```bash
docker compose cp wraf:/wraf_workspace/output.txt ./
docker cp ./file.txt wraf:/wraf_workspace/
```

## Pull Latest Model
```bash
docker compose exec ollama ollama pull llama3.1
```

## Set Environment Variables
```bash
export WRAF_OLLAMA_MODEL="minimax-m3"
export WRAF_MAX_CYCLES="10"
export WRAF_TRAIN_TIMEOUT="28800"
docker compose up -d
```

## Access UI
```
http://localhost:7860
```

## Check Container Status
```bash
docker compose ps
docker compose stats wraf
```

## Clean Up Unused Resources
```bash
docker system prune
docker system prune -a
```
