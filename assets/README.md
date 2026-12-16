# Network Geometry Assets (`cologne1.net.xml` & `ingolstadt1.net.xml`)

This repository does **not** redistribute third-party SUMO road network files. To reproduce SUMO simulations, obtain the two standard single-intersection network XML files from the open-source [RESCO](https://github.com/jault/RESCO) benchmark (source commit `f1ed9a174f8de41fc9d8689373b836bc882570dc`) and place them here (or pass their paths via `--cologne-net` / `--ingolstadt-net` / `--net`):

| Site | File | Verified SHA256 | Native Green Phases |
| --- | --- | --- | --- |
| Cologne | `cologne1.net.xml` | `599eb9ca03a5fb10a754b935aa0fa3916b92f39ca175e1b6846fd2817542287a` | 8 phases (`5 s` each) |
| Ingolstadt | `ingolstadt1.net.xml` | `d2bc43e8168380545775bb19bc884517058f7115e228be1c8f8d9b3cfa9705e1` | 3 phases (`38 / 6 / 37 s`) |

All experiment runners verify the exact network SHA256 automatically before launching any SUMO simulation.
