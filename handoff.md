# MuleNet — Project Handoff Document

## Team YVL
Jeff Reuben · Antony Thomas Sharone · Eric Avner Joshua · Tanay Varghese
LICET AI & DS Hackathon 2026 — Industry, Manufacturing & Finance Track

---

## 1. What We're Building

MuleNet is an AI agent that detects money laundering rings in bank transaction networks using graph analysis. It finds laundering patterns that are invisible to traditional rule-based fraud systems — because those systems check transactions one at a time, and the crime only exists in the shape across many.

**One-line pitch:** "Banks inspect transactions. Criminals build networks. MuleNet hunts the network."

**Three things it does:**

1. **Detect** — Graph algorithms find ring structures (fan-out, chains, cycles) across thousands of accounts
2. **Classify** — Separates criminal controllers from recruited victim mules inside each ring
3. **Report** — LLM generates investigator-ready Suspicious Activity Reports with full evidence chains

**What makes it different:** It's agent-driven. Investigators ask questions in natural language. The agent decides which tool to call, investigates, and explains what it found. Remove the LLM and the detection engine still runs — the intelligence is in the graph algorithms, the LLM is just how you talk to it.

---

## 2. The Problem

Money mule rings launder money by splitting stolen funds across dozens of "mule" accounts — regular people recruited via job scams — then recombining the money at a cash-out point. Every individual transaction is deliberately designed to stay under bank alert thresholds.

- ₹1.8L transfer between two savings accounts — normal
- Happens at 2pm on a weekday — normal
- Domestic transfer — normal

Rule engines check each transaction against thresholds and pass every one. The crime doesn't exist in any single transaction. It exists in the pattern: one source → 20 mules → one cash-out, all within 6 hours, with 38-minute average hold times.

**Scale:** $2.2 trillion laundered globally per year. Current systems catch less than 1%.

---

## 3. Technology Stack

| Layer | Tool | Purpose |
|-------|------|---------|
| Data | IBM AML Dataset (LI-Small, Kaggle) | Labeled transaction data with ground truth laundering patterns |
| Graph Analysis | Python + NetworkX | Build transaction network, run detection algorithms |
| API | FastAPI | Three tool endpoints the agent calls |
| Agent | Groq (Llama) | Reasoning layer — decides which tool to call, narrates findings |
| Frontend | React + react-force-graph-2d | Chat interface + interactive network graph |
| Charts | Recharts | Stat cards, timeline visualizations |

---

## 4. Architecture

```
User message (natural language)
    │
    ▼
┌─────────────────────────────┐
│   Groq LLM (Agent Brain)   │
│   Decides which tool to     │
│   call based on user query  │
└──────────────┬──────────────┘
               │
    ┌──────────┼──────────┐
    ▼          ▼          ▼
┌────────┐ ┌────────┐ ┌────────┐
│ scan   │ │ invest │ │classify│
│network │ │ ring   │ │ roles  │
└───┬────┘ └───┬────┘ └───┬────┘
    │          │          │
    ▼          ▼          ▼
┌─────────────────────────────┐
│   Detection Engine          │
│   NetworkX graph + 4 algos  │
│   (fan-in/out, pass-thru,   │
│    community, dormant burst)│
└──────────────┬──────────────┘
               │
    ┌──────────┴──────────┐
    ▼                     ▼
Chat panel            Graph panel
(agent narrates)    (visualizations update)
```

---

## 5. Three FastAPI Tool Endpoints

### `POST /tools/scan_network`
Runs all four detection algorithms on the full graph. Returns list of flagged rings with summary stats.

**Returns:**
```json
{
  "rings_detected": 3,
  "total_accounts_flagged": 64,
  "total_amount_traced": 12000000,
  "rings": [
    {
      "ring_id": 1,
      "accounts": 22,
      "amount": 4720000,
      "pattern": "fan_out_fan_in",
      "confidence": 0.94
    }
  ]
}
```

### `POST /tools/investigate_ring`
Takes a `ring_id`. Returns full breakdown of that ring — every account, every transaction, timeline, hold times, flow direction.

**Returns:**
```json
{
  "ring_id": 1,
  "accounts": ["HDFC-XX4471", "..."],
  "source_account": "HDFC-XX4471",
  "cashout_account": "ICICI-XX8823",
  "total_amount": 4720000,
  "duration_hours": 6,
  "avg_hold_minutes": 38,
  "transactions": [
    {
      "from": "HDFC-XX4471",
      "to": "ACC-001",
      "amount": 180000,
      "timestamp": "2026-01-03T09:22:00",
      "hold_minutes": 34
    }
  ]
}
```

### `POST /tools/classify_roles`
Takes a `ring_id`. Scores each account as controller or recruited mule.

**Controller signals:**
- Connects to multiple rings
- Originates or receives final cash-out
- Account created before mule accounts
- Timing radiates outward (moved first)

**Mule signals:**
- Appears in only one ring
- Dormant account suddenly activated
- Held money for under 2 hours
- Normal transaction history before and after

**Returns:**
```json
{
  "ring_id": 1,
  "controllers": [
    {
      "account": "HDFC-XX4471",
      "role": "source_controller",
      "cross_ring_count": 2,
      "action": "freeze_and_investigate"
    }
  ],
  "mules": [
    {
      "account": "ACC-001",
      "role": "recruited_mule",
      "hold_minutes": 34,
      "rings_appeared": 1,
      "action": "contact_and_warn"
    }
  ]
}
```

---

## 6. Four Detection Algorithms

### 1. Fan-in / Fan-out
Flag nodes with abnormally high in-degree AND out-degree within a short time window. A normal person doesn't send money to 20 accounts in a day and receive from 20 others.

**Implementation:** `nx.in_degree_centrality()` + `nx.out_degree_centrality()`, threshold on the product of both, filtered by time window.

### 2. Pass-through Detection
Flag accounts where money arrives and leaves within 2 hours, and the balance returns to near zero. A real person holds a balance. A mule is a pipe.

**Implementation:** For each node, calculate `time_out - time_in` for all transaction pairs. Flag if median hold time < 2 hours and net balance after activity < 5% of throughput.

### 3. Community Detection (Louvain)
Find tight clusters of accounts that transact mostly with each other and rarely with the outside network. Laundering rings are closed loops.

**Implementation:** `community.best_partition(G)` from the python-louvain package. One function call. Flag communities where internal transaction density exceeds a threshold.

### 4. Dormant Burst
Flag accounts with zero activity for months that suddenly move large volumes within days. Normal accounts have consistent activity. Mule accounts are activated, used once, and abandoned.

**Implementation:** For each node, calculate `activity_ratio = volume_in_burst_window / total_lifetime_volume`. Flag if ratio > 0.9 and dormant period > 90 days.

### Signal Combination
An account triggering 1 signal could be innocent. An account triggering 3+ signals in the same cluster is part of a ring. Group co-flagged accounts into rings using their community membership.

---

## 7. The Split-Screen Comparison

The single most important demo moment. A toggle at the top of the right panel switches between two views on the same data:

**Rule Engine (5 basic threshold rules):**
- Flag if single transaction > ₹10L
- Flag if account transacts > ₹50L in a day
- Flag if transaction between 1am-5am
- Flag if more than 10 transactions per hour
- Flag if international transfer > ₹5L

**Result:** 2 flags out of 200 laundering transactions. 198 missed.

**Graph Engine (MuleNet):**
Runs all four algorithms.

**Result:** 3 rings identified, 187 of 200 laundering transactions traced. Precision 94%, recall 87%.

Same data. Same screen. One finds nothing, the other finds everything. The argument makes itself.

---

## 8. Controller vs Mule Classification

**The pitch line:** "Every other system treats the victim like the criminal. Ours separates them."

After detecting a ring, the system scores each account:

| Signal | Controller | Mule |
|--------|-----------|------|
| Rings connected to | Multiple | One |
| Role in flow | Source or final cash-out | Intermediary pass-through |
| Account age | Pre-dates mule accounts | Created recently or dormant |
| Timing | Moves first | Follows controller's timing |
| Post-event behavior | Continues operating | Returns to dormancy |

**Different labels → Different actions:**
- Controller: Freeze account, file SAR, escalate to law enforcement
- Mule: Contact account holder, issue warning, flag as probable recruitment victim

---

## 9. LLM-Generated Investigation Reports

When the user asks for a report, the agent takes the ring's structured data and passes it to Groq with a prompt template. The output is a formal Suspicious Activity Report narrative:

> Account HDFC-XX4471 received ₹47,20,000 via NEFT on 3 January 2026 at 09:14 IST. Within 6 hours, the funds were distributed across 22 intermediary accounts in amounts ranging from ₹1,80,000 to ₹2,40,000, each held for an average of 38 minutes. 19 of the 22 intermediary accounts were opened within a 12-day window (18-30 December 2025) at branches across Tamil Nadu. All funds reconverged at ICICI-XX8823 by 15:40 IST the same day. Between 4-6 January, ₹46,10,000 was withdrawn via ATM transactions across 4 locations in Coimbatore.
>
> Classification: 2 controller accounts (freeze and investigate), 20 recruited mules (contact and warn).

The report streams into the chat in real time. Downloadable as PDF if time allows.

---

## 10. User Flow (Demo Script)

### Demo 1: Discovery
User: *"Scan the network for suspicious activity"*

Agent runs `scan_network()`. Graph animates — 14 clusters highlight yellow, 11 fade back to grey, 3 stay red. Stat cards populate: 5,000 accounts, 3 rings, ₹1.2 Cr.

### Demo 2: Investigation
User: *"Tell me about Ring 1"*

Agent calls `investigate_ring(1)`. Graph zooms into Ring 1. 22 nodes visible — 2 large red (controllers), 20 smaller amber (mules). Agent narrates the money flow timeline.

### Demo 3: Classification
User: *"Who's running this ring?"*

Agent calls `classify_roles(1)`. Explains why HDFC-XX4471 is a controller (connected to 2 rings, originated funds, account predates mules) and why the 20 intermediaries are recruited mules (single ring, dormant, held < 2 hours).

### Demo 4: Report
User: *"Write the investigation report"*

Agent streams a full SAR narrative with account numbers, amounts, timestamps, and classifications.

### Demo 5: Comparison
Flip the toggle. Rule engine shows 2 flags. Flip back. Graph engine shows 3 rings, 187 traced.

---

## 11. Build Phases

### Phase 1 — Detection Engine (40% of time)

1. Download and clean IBM AML dataset (LI-Small)
2. Build networkx directed graph from transactions
3. Implement four detection algorithms
4. Combine signals into ring groupings
5. Validate precision/recall against IBM ground truth labels
6. Wrap in three FastAPI endpoints
7. Test all endpoints from terminal

**Phase 1 checkpoint:** Detection works. Three endpoints callable. Precision/recall printed.

### Phase 2 — Agent + UI (40% of time)

1. Write Groq system prompt describing three tools
2. Build agent loop: message → tool selection → execution → narration
3. Test agent in terminal
4. Build React app: left chat panel, right visualization panel
5. Implement react-force-graph-2d with grey dots
6. Wire agent results to graph (rings turn red on detection)
7. Add stat cards (accounts, rings, amount)
8. Add node click detail panel
9. Add rule engine toggle with 5 threshold rules
10. Test full flow end to end

**Phase 2 checkpoint:** Full product works. Chat, investigate, visualize, compare.

### Phase 3 — Win (20% of time)

1. LLM SAR report generation with streaming
2. Controller vs mule classification (red/amber badges, different sizes)
3. Seed 3 demo conversations and test until bulletproof
4. Write 8-10 tests, run them, screenshot green output
5. README with architecture diagram
6. Rehearse pitch 5 times with live demo running

**Phase 3 checkpoint:** Demo-ready, polished, rehearsed.

---

## 12. Cut List (when behind schedule)

Cut in this order, last item first:

1. README — nice to have
2. Tests — impressive but not visible on stage
3. PDF export of reports — zero demo value
4. Node click detail panel — useful but not essential
5. Controller vs mule visualization — keep the classification logic, simplify the visual

**Never cut:**
- The agent (the entire differentiator)
- The split-screen comparison (the argument)
- The SAR report (the demo money-shot)

---

## 13. Pitch Structure (5 minutes)

| Time | What | Purpose |
|------|------|---------|
| 0:00-0:30 | The problem | "$2.2T laundered per year. Banks check transactions. Criminals build networks." |
| 0:30-2:00 | Demo 1 — Scan | Agent finds 3 rings, graph lights up, stats populate |
| 2:00-3:00 | Demo 2 — Investigate | Drill into Ring 1, show the money flow, generate SAR |
| 3:00-3:30 | Demo 3 — Classify | Controller vs mule, "we separate the criminal from the victim" |
| 3:30-4:00 | The comparison | Flip the toggle, rule engine catches 2, graph engine catches 187 |
| 4:00-4:30 | Results | Precision 94%, recall 87%, tested on IBM benchmark |
| 4:30-5:00 | Stack + future | What we'd add: real-time streaming, multi-bank federation, RBI integration |

---

## 14. Key Lines for Judges

- "The crime doesn't exist in any single transaction. It exists in the pattern across all of them."
- "Every other system treats the victim like the criminal. Ours separates them."
- "Same data. Rule engine: 2 flags. Graph engine: 3 rings, 187 traced."
- "We tested on IBM's published benchmark. We didn't grade our own homework."
- "Remove the LLM and the detection still runs. The intelligence is in the graph algorithms. The LLM is just how you talk to it."
