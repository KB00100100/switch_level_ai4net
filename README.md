# Switch-Level Compact State Imaging for Cellular Core Dynamics

This repository contains the experiment artifact for the paper claim:

> We provide about 530.4K labeled interface-time records collected from a real Open5GS testbed.

The artifact includes only the data, scripts, and result files used by the paper experiments. It excludes local backups, unused robustness files, and manuscript build files.

## 1. Repository Contents

```text
dataset_open5gs/
  raw/                                      # 120 formal Open5GS runs, run_005 ... run_124
  metadata/                                 # filtered metadata for the 120 formal runs
  scripts/                                  # helper scripts for veth mapping and counter collection
  processed/formal_experiments/
    scripts/                                # formal metric/model scripts
    ablation_channels/
    efficiency/
    reordering/
  processed/interface_variation_experiments/
    scripts/
    config/
  veth_rebuild_validation/
    raw/                                    # 12 independent topo-rebuild runs
    metadata/
    processed/metrics/
    processed/config/
    scripts/
results/
  paper_tables/                             # clean CSV files matching paper tables
  raw_metrics/                              # source metric files used to build paper tables
requirements.txt
```

The directory intentionally does not include paper figure files or plotting scripts. The focus is on reproducing the data scale, model inputs, evaluation tables, and metric files used by the paper.

## 2. Dataset Summary

- Formal Open5GS data: 120 runs and 530,400 labeled interface-time records.
- Class coverage: normal, PFCP flooding, Registration flooding, and Deregistration flooding.
- Independent topo-rebuild data: 12 runs and 36,720 additional labeled interface-time records.
- Each record is a switch-side veth interface sample with:
  `timestamp_unix_ms`, `run_id`, `phase`, `label`, `attack_type`, `attack_intensity`,
  `container_name`, `nf_name`, `veth_name`, `operstate`, `tx_bytes`, `rx_bytes`,
  `tx_packets`, and `rx_packets`.

The formal data are stored in `dataset_open5gs/raw/`. Metadata are in
`dataset_open5gs/metadata/`. The independent topo-rebuild data are stored in
`dataset_open5gs/veth_rebuild_validation/raw/`.

## 3. Prepare an Open5GS + UERANSIM Environment

The released CSV files are sufficient to reproduce the paper results. If you want to collect new data, first prepare a Linux host with Docker and Docker Compose, then deploy an Open5GS + UERANSIM compose stack. This repository does not require one specific compose project, but the deployment should include AMF, SMF, UPF, NRF, AUSF, UDM, UDR, PCF, NSSF, BSF, SCP, MongoDB, WebUI, gNB, and UE containers on a Docker bridge network.

### Step 3.1: Install Docker and Docker Compose

On Ubuntu, a typical installation is:

```bash
sudo apt update
sudo apt install -y ca-certificates curl gnupg
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker $USER
newgrp docker
docker --version
docker compose version
```

### Step 3.2: Start an Open5GS + UERANSIM Docker deployment

Use an existing Open5GS + UERANSIM Docker compose deployment, or prepare your own. The exact compose file is deployment-specific, but the service set should include the Open5GS core functions and UERANSIM gNB/UE. After entering the compose directory, start the stack:

```bash
docker compose up -d
docker ps --format "table {{.Names}}	{{.Status}}	{{.Networks}}"
```

Check that the expected containers are running. Container names do not need to be identical to those in our testbed, but names containing `amf`, `smf`, `upf`, `nrf`, `ausf`, `udm`, `udr`, `pcf`, `nssf`, `bsf`, `scp`, `mongo`, `webui`, `gnb`, or `ue` make automatic mapping easier.

### Step 3.3: Verify UE registration and PDU session establishment

Before collecting counters, verify that the emulated UE can register and establish a data session. The exact container names depend on your compose project. Typical checks are:

```bash
docker logs <nr-ue-container> --tail 80
docker logs <amf-container> --tail 80
docker logs <smf-container> --tail 80
```

Look for messages indicating successful registration and PDU session establishment. If the UE container creates a tunnel interface, you can also test user-plane connectivity:

```bash
docker exec -it <nr-ue-container> ip addr
docker exec -it <nr-ue-container> ping -I uesimtun0 -c 3 8.8.8.8
```

If your deployment does not expose `uesimtun0` or Internet routing, use any application-level traffic that is valid in your local 5G setup. The dataset collection only needs the switch-side interface counters to change over time.

### Step 3.4: Confirm the Docker bridge and SMF/UPF addresses

List Docker networks and identify the bridge used by the Open5GS compose stack:

```bash
docker network ls
docker inspect <network-name> | grep -E '"Name"|"IPv4Address"'
```

For many compose deployments, the network name looks like `<compose-project>_default`, for example `docker_open5gs_default`. You can also inspect container IP addresses directly:

```bash
docker inspect -f '{{.Name}} {{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' $(docker ps -q)
```

Record the network name for `build_mapping.py`. Record the SMF and UPF IP addresses if you plan to generate PFCP-like UDP/8805 endpoint pressure.

### Step 3.5: Map host-side veth interfaces and collect counters

Build the host-side veth mapping:

```bash
python dataset_open5gs/scripts/build_mapping.py \
  --run-id run_new_001 \
  --network docker_open5gs_default \
  --output dataset_open5gs/metadata/veth_container_mapping.csv
```

Collect switch-side counters:

```bash
python dataset_open5gs/scripts/collect_veth_stats.py \
  --mapping dataset_open5gs/metadata/veth_container_mapping.csv \
  --output dataset_open5gs/raw/run_new_001_normal.csv \
  --run-id run_new_001 \
  --scenario-id normal_example \
  --phase normal \
  --label normal \
  --attack-type none \
  --attack-intensity none \
  --duration-sec 180 \
  --sampling-interval-ms 1000
```

For PFCP-like endpoint pressure used in this artifact:

```bash
python dataset_open5gs/scripts/pfcp_like_flood.py \
  --targets 172.22.0.7:8805 172.22.0.8:8805 \
  --pps 500 \
  --duration-sec 120
```

Registration and deregistration flooding in the paper were generated by repeatedly restarting/deregistering the UERANSIM UE process while collecting the same switch-side counters. The monitor still uses only interface counters and never uses NAS/PFCP fields, packet payloads, pcap traces, or network-function logs.

## 4. Install the Python Analysis Environment

The analysis scripts were written for Python 3.10+ on Linux. Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

PyTorch is required for the neural baselines and PSG-Net-like models. The CSV-only checks can run without GPU.

## 5. Reproduce the Paper Metrics From Released Data

Run all commands from the repository root.

### Step 1: Check the released data scale

```bash
python dataset_open5gs/scripts/check_dataset.py
```

You can also inspect:

```bash
cat results/paper_tables/formal_data_scale.csv
cat results/paper_tables/topo_rebuild_data_scale.csv
```

### Step 2: Rebuild formal experiment metrics from raw counters

This script reads `dataset_open5gs/raw/` and `dataset_open5gs/metadata/`, builds 30 s windows with 5 s stride, constructs state-image features, trains the baseline models, estimates `Pi*`, and writes derived results under `dataset_open5gs/processed/formal_experiments/`.

```bash
python dataset_open5gs/processed/formal_experiments/scripts/generate_missing_experiments.py
```

To serialize trained model artifacts:

```bash
python dataset_open5gs/processed/formal_experiments/scripts/train_and_save_models.py
```

### Step 3: Reproduce topo-rebuild evaluation

The topo-rebuild data simulate changed switch-interface coordinates after rebuilding the veth-based Open5GS container network.

```bash
python dataset_open5gs/veth_rebuild_validation/scripts/evaluate_rebuild_validation.py
python dataset_open5gs/processed/interface_variation_experiments/scripts/run_interface_variation_experiments.py
python dataset_open5gs/processed/interface_variation_experiments/scripts/fix_unknown_interface_order.py
```

The paper table for changed interface coordinates is summarized in:

```bash
cat results/paper_tables/topo_rebuild_macro_f1.csv
```

### Step 4: Locate paper table results

- Recognition validation: `results/paper_tables/recognition_validation_results.csv`
- Changed interface coordinates: `results/paper_tables/topo_rebuild_macro_f1.csv`
- Channel ablation: `results/paper_tables/channel_ablation.csv`
- Inference efficiency: `results/paper_tables/inference_efficiency.csv`

## 6. Notes on Privacy and Scope

The released records contain interface-level counters and container/interface metadata from the Open5GS testbed. They do not include user payloads, packet contents, pcap traces, or network-function logs. PFCP flooding is implemented as PFCP-like UDP/8805 endpoint pressure and is used to test switch-level observability, not to evaluate protocol parsers.

## 7. Citation

If you use this artifact, please cite the associated paper and mention the Open5GS/UERANSIM-based switch-level interface-counter dataset.
