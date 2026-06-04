# Rebuild execution notes

Docker commands executed:

```bash
docker compose -f nr-ue.yaml down
docker compose -f nr-gnb.yaml down
docker compose -f sa-deploy.yaml down
docker compose -f sa-deploy.yaml up -d
docker compose -f nr-gnb.yaml up -d
docker compose -f nr-ue.yaml up -d
```

The Docker bridge `docker_open5gs_default` was removed and recreated. The post-rebuild veth mapping changed for 17/17 interfaces. UE registration and PDU session were confirmed from UERANSIM output and `uesimtun0` availability. Ping through `uesimtun0` succeeded. PFCP-like, registration, and deregistration attack scripts executed successfully for the rebuild validation set.
