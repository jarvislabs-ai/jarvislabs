# jarvislabs

[![Python](https://img.shields.io/pypi/pyversions/jarvislabs)](https://pypi.org/project/jarvislabs/)
[![License](https://img.shields.io/pypi/l/jarvislabs)](https://github.com/jarvislabs-ai/jarvislabs/blob/main/LICENSE)

CLI and Python SDK for GPU instances, serverless deployments and pay-per-token models on [JarvisLabs.ai](https://jarvislabs.ai).

See the docs on [Jarvislabs Docs](https://docs.jarvislabs.ai/cli/)

## Installation

### As a CLI tool (recommended)

Install `jl`, sign in, and connect your coding tools in one step:

```bash
# macOS / Linux
curl -fsSL https://jarvislabs.ai/install.sh | sh
```

```powershell
# Windows (PowerShell)
irm https://jarvislabs.ai/install.ps1 | iex
```

Or install with `uv`:

```bash
uv tool install jarvislabs
```

To update the CLI, agent skills, and connected coding tools' model lists:

```bash
jl update
```

Versions before 0.2.19 do not have `jl update`. Update those once with `uv tool install jarvislabs@latest`.

### As a library

```bash
pip install jarvislabs
```

Or with [uv](https://docs.astral.sh/uv/):

```bash
uv pip install jarvislabs
```

Requires Python 3.10+.

## Authentication

Get your API key at [jarvislabs.ai/settings/api-keys](https://jarvislabs.ai/settings/api-keys).

```bash
jl setup
```

Or set an environment variable:

```bash
export JL_API_KEY="your_api_key"
```

## CLI Quick Start

```bash
# See available GPUs and pricing
jl gpus

# See available CPU VM sizes and pricing
jl cpus

# Create a container instance (pre-configured with PyTorch, Jupyter, IDE)
jl create --gpu A100 --name "my-instance"

# Create an H200 VM with SSH access
jl create --gpu H200 --vm --name "my-vm"

# B200 GPUs are available as VMs in IN3
jl create --gpu B200 --vm --name "my-b200"

# Create an instance and expose a custom HTTP port
jl create --gpu L4 --http-ports 7860

# SSH into it
jl ssh <machine_id>

# Pause when done (stops compute billing, data persists)
jl pause <machine_id>

# Resume in the original region
jl resume <machine_id>

# Destroy when no longer needed
jl destroy <machine_id>
```

### Managed Runs

Run scripts on GPU instances without manual setup. Code is uploaded, a virtual environment is created (with template packages like torch visible by default), and logs are tracked automatically.

For humans, the default mode stays attached to the run, streams logs, and can auto-pause or auto-destroy the instance after the run finishes. For agents, `--json` is meant for detached workflows and returns immediately, so use `--keep` and have the agent pause or destroy the instance after the run.

```bash
# Run a training script on a fresh GPU (instance auto-pauses when done)
jl run train.py --gpu L4

# Start a long-running web app on a fresh GPU and expose port 8000
jl run app.py --gpu L4 --http-ports 8000 --keep --no-follow

# Pass script arguments
jl run train.py --gpu L4 -- --epochs 50 --lr 0.001

# Sync a project directory and run a script inside it
jl run . --script train.py --gpu A100 --requirements requirements.txt

# Run on an existing instance
jl run train.py --on <machine_id>

# Check on a run
jl run logs <run_id> --follow
jl run status <run_id>
jl run stop <run_id>
```

### Serverless Managed Models (Beta)

Deploy a ready-made model as an OpenAI-compatible endpoint with autoscaling workers. JarvisLabs picks the GPU, framework, and engine settings; you choose scaling.

```bash
# See the available models
jl deploy managed-models list

# Pick a model from a list, then set or accept the settings
jl deploy managed-models create

# Or deploy a specific model directly (defaults: 0-1 workers, 300s idle timeout)
jl deploy managed-models create qwen-3.5-4b --name my-qwen --max-workers 2

# Get the base URL and the model name to use in requests
jl deploy get <deployment_id>

# Send a test message. With 0 workers, the first call starts a worker; run it again in a few minutes
jl deploy chat <deployment_id> "Hello"

# Delete when done
jl deploy delete <deployment_id>
```

### Token Factory (Pay-per-token models)

Call hosted models directly through an OpenAI-compatible API. Nothing to deploy; you pay only for the tokens you use.

```bash
# See the models and their price per 1M tokens
jl models list

# Model details plus ready-to-use curl and Python code (omit the ID to pick from a list)
jl models get <model_id>

# Ask once, or omit the prompt for an interactive chat
jl models chat <model_id> "Explain KV cache in two lines"
cat notes.txt | jl models chat <model_id> "Summarize this"

# Send an image (local file or URL) to a model that accepts images
jl models chat <model_id> "What is in this picture?" --image photo.jpg
```

From your own code, use any OpenAI client with base URL `https://models.jarvislabs.net/v1` and your JarvisLabs API key.

### Coding Tools & Plan Usage

Connect your coding tools (OpenCode, Kilo, pi, Kimi Code, Cline, Qwen Code, Copilot CLI, Junie CLI, Goose, Aider, Crush, Zed, VS Code Copilot) to Jarvislabs models with a dedicated per-machine key, and track your subscription usage from the terminal.

```bash
# Pick installed coding tools to connect
jl connect

# See every tool ID and whether jl connects it
jl connect --list

# Connect a specific tool, optionally with a default model or dry-run preview
jl connect opencode --model glm-5.4
jl connect opencode --dry-run

# Print a config snippet to paste by hand, or rotate this machine's key
jl connect --print zed
jl connect --rotate-key

# Remove jl's entries from a tool (revokes this machine's key when the last tool disconnects)
jl disconnect opencode

# Check subscription plan limits and usage windows
jl usage
jl usage use-balance on    # Pay from wallet once plan limits are reached (or off)
jl usage manage            # Open the billing portal
jl subscribe               # Open the coding plan subscription page
```

### More Commands

```bash
jl status                   # Account info, balance, and connected tools
jl logout                   # Log out and disconnect tools (add --keep-tools to leave them connected)
jl cpus                     # CPU VM availability and pricing
jl templates                # Available framework templates
jl list            # List all instances
jl exec <id> -- nvidia-smi   # Run a command remotely
jl upload <id> ./data        # Upload files
jl download <id> /home/results.csv  # Download files
jl ssh-key add ~/.ssh/id_ed25519.pub --name "my-key"
jl scripts add ./setup.sh --name "install-deps"
jl filesystem create --name "datasets" --storage 200
jl vpc create my-net --cidr 10.50.0.0/24 --region IN1
jl ib-cluster fabrics
jl get <id>                  # Shows Jupyter + exposed port URLs
```

Every command supports `--help`. Most support `--json` (machine-readable output), and commands that ask for confirmation support `--yes` (skip it).

## Python SDK

```python
from jarvislabs import Client

with Client() as client:
    # Create a GPU instance (blocks until running)
    inst = client.instances.create(gpu_type="A100", name="my-run")
    print(f"SSH: {inst.ssh_command}")
    print(f"URL: {inst.url}")

    # When done
    client.instances.pause(inst.machine_id)
```

```python
from jarvislabs import Client

with Client() as client:
    # List and filter instances
    running = [i for i in client.instances.list() if i.status == "Running"]

    # Check GPU availability and pricing
    for gpu in client.account.gpu_availability():
        print(f"{gpu.gpu_type}: {gpu.num_free_devices} free, ${gpu.price_per_hour}/hr")

    # Manage filesystems
    fs_id = client.filesystems.create(fs_name="data", storage=100)

    # Manage startup scripts
    client.scripts.add(script="#!/bin/bash\npip install wandb", name="setup")
```

### VPCs (private networking for VMs)

VMs in supported regions get a private IP inside a VPC, so they can talk to
each other privately. A VM and its VPC must be in the same region. Containers
do not support VPCs.

```bash
jl vpc list                                        # All your VPCs (every region)
jl vpc create my-net --cidr 10.50.0.0/24 --region IN1
jl vpc ips <vpc-id>                                # Private IPs and the machines holding them
jl create --gpu H200 --vm --vpc-id <vpc-id>        # Launch a VM into a VPC
jl resume <machine-id> --vpc-id <vpc-id>           # Move a paused VM into another VPC
jl vpc delete <vpc-id>                             # Delete an empty VPC
```

```python
from jarvislabs import Client

with Client() as client:
    vpc = client.vpcs.create(name="my-net", cidr="10.50.0.0/24", region="IN1")
    vm = client.instances.create(gpu_type="H200", template="vm", vpc_id=vpc.vpc_id)
    print(vm.private_ip)

    for ip in client.vpcs.ips(vpc.vpc_id):
        print(ip.private_ip, ip.machine_id)
```

### Security groups (firewall rules for VMs)

Each region has a default security group, which new VMs join. It allows SSH and
ping from anywhere, and all outbound traffic. Rule changes apply immediately to
every VM in the group. Containers do not support security groups.

```bash
jl security-group list                             # All your groups, with their IDs
jl security-group get <sg-id>                      # Rules of one group

# Allow SSH only from your own IP: add the new rule first, then remove the open one
jl security-group add-rule <sg-id> --protocol tcp --port 22 --cidr 203.0.113.7
jl security-group remove-rule <sg-id> --protocol tcp --port 22 --cidr 0.0.0.0/0

jl security-group add-rule <sg-id> --protocol tcp --port 8000-8100 --cidr 0.0.0.0/0

jl security-group create web --region IN1          # New group; add inbound rules before you use it
jl security-group delete <sg-id>                   # Delete a group (not a default one)

jl security-group my-ip                            # Your public IP, to use with --cidr
jl security-group instance <machine-id>            # Groups a VM is in
jl security-group attach <sg-id> <machine-id>      # Add a VM to a group
jl security-group detach <sg-id> <machine-id>      # Remove a VM from a group
jl create --gpu H200 --vm --security-group <sg-id> # Use this group instead of the default one
```

A VM can be in up to 5 groups in its own region, and allows whatever any of them
allows. A VM in no group is open to all traffic, so take care when you detach or
delete its only group. Attaching a first group to such a VM blocks all inbound
traffic that the group does not allow.

A group with no inbound rules blocks no inbound traffic, so a VM with only that
group is open to the internet. A group with no outbound rules allows all outbound traffic. To limit it, add
your `--outbound` rules, then remove the `any` one.

### InfiniBand Clusters (multi-node GPU training)

Create a cluster pinned to one InfiniBand fabric, launch up to 16 whole-node GPU VMs together (all-or-nothing placement), and inspect IB rail status, NCCL environment variables, and a ready-to-use hostfile. To mount shared storage on every node, add `--fs-id <id>` when creating the cluster.

```bash
jl ib-cluster fabrics                                              # Free whole nodes per fabric
jl ib-cluster fabrics --region IN3 --gpu B200                      # Find B200 nodes in IN3
jl ib-cluster create train1 --region IN3 --fabric <fabric>         # Use a fabric from the IN3 results
jl ib-cluster quote <cluster-id> --count 2                         # Price before launching
jl ib-cluster add-nodes <cluster-id> --count 2                     # Launch nodes (add --detach to return immediately)
jl ib-cluster get <cluster-id>                                     # Nodes, IB rails, NCCL env, hostfile
jl ib-cluster hostfile <cluster-id> > hostfile                     # Export MPI/DeepSpeed hostfile
jl ib-cluster remove-node <cluster-id> <machine-id>                # Destroy one node
jl ib-cluster delete <cluster-id>                                  # Delete an empty cluster
```

```python
from jarvislabs import Client

with Client() as client:
    fabrics = client.ib_clusters.fabrics("IN2", gpu_type="H200")
    fabric = next((f.fabric for f in fabrics if f.available_nodes.get("H200", 0) >= 2), None)
    if not fabric:
        raise RuntimeError("No fabric currently has 2 free H200 nodes")

    cluster = client.ib_clusters.create(name="train1", region="IN2", fabric=fabric)
    quote = client.ib_clusters.quote_nodes(cluster.cluster_id, count=2)
    launched = client.ib_clusters.add_nodes(cluster.cluster_id, count=2)
    detail = client.ib_clusters.wait_for_nodes(
        cluster.cluster_id,
        [node.machine_id for node in launched.nodes],
    )
    print(detail.hostfile_text)

    # Clean up: remove every node, wait until get() shows 0 nodes, then delete the cluster
    for node in launched.nodes:
        client.ib_clusters.remove_node(cluster.cluster_id, node.machine_id)
    # client.ib_clusters.delete(cluster.cluster_id)
```

## Development

```bash
uv pip install -e ".[dev]"
uv run ruff format . && uv run ruff check --fix .
uv run pytest
```

## License

[MIT](LICENSE)
