import os
from typing import List

# Server configuration
HOST = "127.0.0.1"
PORT = 5000
DEBUG = False

# Data directory configuration
DATA_DIR = "/data/MIID_data/"

# List of allowed hotkeys that can upload data
# This should be populated with the actual hotkeys of validators
# Next: Optionally, query the chain using Bittensor APIs to get active validators dynamically.
ALLOWED_HOTKEYS: List[str] = [
    # Add your validator hotkeys here
    #"5FhCUBvS49UDogEMDukPEqP2JLo3FRM4MkuFPAm8ZPum3Dg6",  # validator 1 test net
    #"5CnkkjPdfsA6jJDHv2U6QuiKiivDuvQpECC13ffdmSDbkgtt",   # validator 2 test net
    #"5CviHjwSckCQbsGMHrdan22XB9L6maeqKfmD2eTYGSyxncg9",  # validator 3 test net
    "5DUB7kNLvvx8Dj7D8tn54N1C7Xok6GodNPQE2WECCaL9Wgpr",  # validator MIID owner
    "5GWzXSra6cBM337nuUU7YTjZQ6ewT2VakDpMj8Pw2i8v8PVs", #yuma validator
    
    #"5FFApaS75bv5pJHfAp2FVLBj9ZaXuFDjEypsaBNc1wCfe52v", #RT21 validator>>june 14
    #"5F2CsUDVbRbVMXTh9fAzF9GacjVX7UapvRxidrxe7z8BYckQ", #Rizzo validator>>june 14
    #"5F4tQyWrhfGVcNhoqeiNsR6KjD4wMZ2kfhLj4oHYuyHbZAc3", #OTF validator>>> june14
    #"5CPR71gqPyvBT449xpezgZiLpxFaabXNLmnfcQdDw2t3BwqC", # 5CPR validator
    "5Dvgtk1bqLycAyyc2VFKvAqmpvoQf5oWsD4qnu6vqbdWSL54", #RT21 new HK
    #"5GduQSUxNJ4E3ReCDoPDtoHHgeoE4yHmnnLpUXBz9DAwmHWV", #Rizzo new HK
    #"5G3wMP3g3d775hauwmAZioYFVZYnvw6eY46wkFy8hEWD5KP3", #OTF new HK >>> june 23
    "5HK5tp6t2S59DywmHRWPBVJeJ86T61KjurYqeooqj8sREpeN",  # Tensora
    "5HbUFHW4XVhbQvMbSy7WDjvhHb62nuYgP1XBsmmz9E2E2K6p", #OTF new HK
    "5GQqAhLKVHRLpdTqRg1yc3xu7y47DicJykSpggE2GuDbfs54", #Rizzo new HK June30th
    "5EZpnZASr7E13pjbQJVtk2JVQsnB1E9juEw2VuNxDyo54MUV", #MUV validator
    "5E2LP6EnZ54m3wS8s1yPvD5c3xo71kQroBw7aUVK32TKeZ5u", #Tao.bot
    "5HK5tp6t2S59DywmHRWPBVJeJ86T61KjurYqeooqj8sREpeN", #Tensora old HK
    # "5CnkkjPdfsA6jJDHv2U6QuiKiivDuvQpECC13ffdmSDbkgtt",  # testnet validator
    "5GMqiKcdq5WtHA4XaioRD29FL2UtJ8CW1MVQtYHyFsqzrrmM", # new validator
    "5CAQAgXxoU3NPo1YG5VQKz4Ackh7goNx3TvPD9A6LoqA7FmJ", # Crucible labs
]

# Hugging Face configuration
HF_REPO_ID = os.getenv("HF_REPO_ID", "username/my-dataset")
HF_TOKEN = os.getenv("HF_TOKEN", "")
HF_REPO_TYPE = os.getenv("HF_REPO_TYPE", "dataset")

# =============================================================================
# Reputation System Configuration (Phase 3 - Cycle 2)
# =============================================================================

# Reputation snapshot file path (loaded by Flask at startup)
REPUTATION_SNAPSHOT_PATH = os.path.join(DATA_DIR, "reputation_snapshot.json")

# Directory for storing reward allocations extracted from upload_data requests
REWARDS_DIR = os.path.join(DATA_DIR, "rewards")

# Reputation-weighted reward allocation weights
# KAV = Known Attack Vector (online quality from validator evaluation)
# UAV = Unknown Attack Vector (reputation-based from manual validation)
# NOTE: New miners (not in rep_data) get ZERO UAV - only KAV rewards
#       They must contribute validated UAVs to build reputation first
KAV_WEIGHT = 0.10  # 10% allocated to online quality (Q)
UAV_WEIGHT = 0.90  # 90% allocated to reputation-based rewards (0 for new miners)

# Note: burn_fraction is configured via --neuron.burn_fraction (default 0.0 — burn removed)
# Partner pool (PARTNER_FRACTION = 0.50) routes to PARTNER_HOTKEY / UID 14 if on mainnet,
# else falls back to burn UID. Miner pool is the remaining ~50% (KAV 10% / UAV 90% of that).

# Burn UID (hardcoded in existing codebase)
BURN_UID = 59

# Tier multipliers for reputation weighting
# Higher tiers get bonus multipliers on their UAV portion
TIER_MULTIPLIERS = {
    "Black": 1.35,
    "Platinum": 1.25,
    "Diamond": 1.15,
    "Gold": 1.10,
    "Silver": 1.05,
    "Bronze": 1.02,
    "Neutral": 1.00,
    "Watch": 0.90,
}

# Tier boundaries (rep_score -> tier) from reputation-policy-v1.md
# NOTE: Tier assignment is done by the database Reputation Engine, not this code.
# These values are for reference only - must match reputation-policy-v1.md
# Watch tier: assigned when rep_score goes negative, but DB clamps to 0.1 floor
TIER_BOUNDARIES = {
    "Black":    (250.001, 9999.0),  # rep_score > 250.0
    "Platinum": (150.0, 250.0),     # rep_score 150.0 - 250.0
    "Diamond":  (50.0, 149.999),    # rep_score 50.0 - 149.999
    "Gold":     (30.0, 49.999),     # rep_score 30.0 - 49.999
    "Silver":   (15.0, 29.999),     # rep_score 15.0 - 29.999
    "Bronze":   (5.001, 14.999),    # rep_score >5.0 - 14.999
    "Neutral":  (0.10, 5.00),       # rep_score 0.1 - 5.0 (baseline miners)
    "Watch":    (0.0, 0.099),       # rep_score < 0.1 (penalized, clamped to 0.1 but decay can push to 0)
}

# Normalization (for reference - validator uses continuous function based on actual rep_score)
# rep_score decays over time; NO tier-based clamping
# Score ranges and their normalized output:
#   0.0  - 0.1   → 0.00 - 0.50  (decayed/Watch)
#   0.1  - 5.0   → 0.50 - 1.00  (Neutral)
#   5.0  - 15.0  → 1.00 - 1.20  (Bronze)
#   15.0 - 30.0  → 1.20 - 1.50  (Silver)
#   30.0 - 50.0  → 1.50 - 1.80  (Gold)
#   50.0 - 150.0 → 1.80 - 2.00  (Diamond)
#   150.0 - 250.0 → 2.00 - 2.50  (Platinum)
#   250.0+       → 2.50 - 4.00  (Black)
# When rep_score = 0, miner gets zero UAV (only KAV)