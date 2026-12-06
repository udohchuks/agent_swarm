# Persistent Swarm Intelligence

## Statement

Persistent Swarm Intelligence treats a population of mortal small language models as the unit of survival, learning, and work. Real hardware constraints and unannounced failures act as the selective pressure that shapes durable, decentralized collaboration.

## Abstract

Multi-agent language systems typically rely on scripted roles, central orchestration, and stable cloud infrastructure, which causes them to break down when individual processes fail or resources fluctuate. We propose Persistent Swarm Intelligence, a paradigm in which a population of small language models runs continuously on constrained hardware. In this setting, carrying capacity is a measurable physical limit: available hardware headroom gates agent birth, while memory exhaustion, thermal throttling, and power loss cause unannounced, exogenous death. Because individual agents are temporary, the swarm’s capability lives outside any single process. Knowledge is continuously externalized into a decaying shared medium through low-overhead latent communication, such as KV caches and hidden states, while coordination is governed by trained, population-invariant local policies. By coupling task progress directly to a shared survival budget, this research program investigates how to train decentralized coordination under random mortality, whether collective capability survives complete turnover of agents and machines, and which emergent behaviors, including population self-regulation, division of labor, dormancy, and strategic sacrifice, arise reproducibly under real hardware pressure.

## Core Mechanisms

### 1. Latent Execution and Continuous Externalization (adapted from SwarmEvolve)

Reference: https://arxiv.org/pdf/2611.08483

- **Training-free latent reasoning:** All agents run on a shared, frozen small language model paired with a single closed-form alignment matrix derived from the model's existing embedding weights. This lets agents feed hidden states directly back into the model, reasoning in continuous latent space at a fraction of the cost of text generation.
- **Short, fixed commit cycles:** Rather than running long, synchronized rounds, agents execute in small, fixed latent cycles (such as 4 steps per cycle) that batch cleanly on constrained hardware. Living agents chain cycles together to reason as deeply as needed, while each completed cycle is written atomically as a compact KV-cache block into a shared memory pool.
- **Instant inheritance at birth:** When hardware headroom allows a new agent to spawn, it does not start from scratch. It reads high-priority KV blocks from the shared pool, aligns their positions using RoPE key rotation, and immediately resumes reasoning from the swarm's existing state with no dedicated summarizer or retraining required.
- **Self-cleaning mortality:** If an agent dies mid-cycle, only its few uncommitted steps are lost while its prior committed blocks remain intact. Because the shared pool has a fixed memory budget governed by decay and eviction, unreferenced traces left behind by dead agents naturally fade and get overwritten when living agents need space.

### 2. Stigmergic Coordination and Decay (adapted from Pressure Fields)

Reference: https://arxiv.org/html/2601.08129v3

- **The Tick (System Heartbeat):** A tick is simply the clock step of the swarm, aligned with one 4-step commit cycle. It is not a score itself; it is the beat on which all timers and decay rules update. There is no direct agent-to-agent messaging.
- **Task Pressure (Collaboration Variable):** Pressure lives on the task itself, split into semi-independent regions with bounded coupling so improving one region does not break others. High pressure signals unfinished or broken work, drawing any free agent to act without a central manager.
- **Confidence decay:** On every tick, confidence in a region's current state slowly decays, causing pressure to creep back up so the swarm periodically revisits and improves "good enough" solutions rather than getting stuck.
- **Cooldown timers (inhibition):** After a region is improved, a short cooldown timer prevents other agents from immediately touching it, forcing the swarm to spread out instead of crowding one spot.
- **Activation threshold (dormancy):** Agents only work on regions whose pressure exceeds a threshold. When pressure is low everywhere, the swarm naturally goes dormant and conserves survival budget.
- **Trace Pheromone (Memory Cleanup Variable):** Pheromone is a priority score attached to every KV-cache block in the shared memory pool. Every block decays on every tick. When a chain of KV blocks leads to an action that reduces task pressure, those blocks receive a delayed pheromone boost. Abandoned or unhelpful blocks (such as traces left behind by dead agents) never get boosted, fade toward zero, and are automatically overwritten when living agents need memory.

### 3. Swarm-Level RL, Birth & Death, and Anonymity (adapted from s³ & Waggle)

Reference: https://arxiv.org/html/2611.08615v1

- **Swarm-level RL with shared reward (from s³):** Rather than assigning credit to individual agents—which triggers free-riding and breaks when agents die mid-run—multiple independent swarm rollouts are run on the same task and scored as whole teams:

  $$R_{\text{swarm}} = \text{TaskProgress}(\text{PressureReduced}) - \text{HardwareBudgetSpent}$$

  Swarms that outperform the group average receive a positive advantage across every action taken by every participating agent, including agents that died before the task finished. This trains the shared local policy on when to inherit vs. start fresh, when to keep thinking vs. act, when to spawn, and when to go dormant or shut down.
- **Hardware-gated birth and death:** All agents share one set of model weights in VRAM; each individual agent is simply a lightweight worker slot holding its active KV cache and task pointer.
  - **Birth:** Physically gated by real machine telemetry (free VRAM and thermals). When headroom is open, a newborn allocates a slot, inherits top KV blocks via RoPE rotation, and joins the next 4-step batch.
  - **Death:** Primarily exogenous—triggered without warning by OOM limits, thermal ceilings, or load-linked hardware failure—which wipes uncommitted steps while leaving prior committed blocks intact. Endogenous shutdown can also emerge under the shared budget penalty as strategic sacrifice when headroom gets tight.
- **Strict anonymity (from Waggle):** Agents have no persistent IDs, no fixed roles, and no global roster of peers. Every agent runs the exact same local policy over a bounded, anonymous local view, ensuring that continuous deaths and newborn replacements never disrupt coordination.

## Evaluation (adapted from SwarmWorld)

Reference: https://explainx.ai/blog/swarmworld-stigmergic-ai-agents-buehler-mit-august-2026

- **100% Turnover Test:** Replace every agent that existed at the start of a run through induced hardware deaths and newborn spawns. True persistence is demonstrated only if the swarm's task progress continues climbing across complete population replacement.
- **Sustained Progress Under Shocks:** Evaluate the swarm on task progress per unit of hardware budget over time while under active disruption (memory squeezes, random kills, shifting pressure), rather than single-shot best-of-N peak scores.

---

**Model:** Nanbeige4.2-3B
