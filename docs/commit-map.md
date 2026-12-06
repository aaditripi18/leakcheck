# Commit map (history rewritten 2026-12-06)

On 2026-12-06 the friends' Kaggle usernames in `scripts/kaggle_clean.py` were replaced by the labels
`friend-1` to `friend-4`, in every commit since they first appeared, so that the public history names only
the project's own Kaggle account. That rewrite gave the 29 commits below new IDs. Nothing else changed: each new
commit has the same files as the old one except those usernames in that one script.

The ledger, RESULTS.md, FINDINGS.md, PLAN.md and the site keep the commit IDs they recorded at the time. To check
out the code a record names, look its old ID up here.

| Old commit | New commit | Subject |
|---|---|---|
| `3fe0b8a` | `bf8f8b0` | kaggle_clean: parts on friends' Kaggle accounts (OWNERS, handoff); a restarted runner watches running notebooks |
| `cdf33ec` | `c1a7bdf` | GPU search: float32 pass as a certified matrix product, repeated training rows searched once, progress lines |
| `1b45c97` | `18efa34` | kaggle_clean: CIC-IoT2023 in 16 parts and the rest of CSE-CIC-IDS2018 without identifiers, assigned by GPU quota left against the T4 benchmark |
| `cd90e11` | `5856cc5` | kaggle_clean: CIC-IoT2023 p10 and p11 to the two accounts with quota for a 2.9 h part; near_torch's bucket line gives the row count before repeats are left out |
| `84d7b5a` | `cd3adb9` | PLAN: phase 6 pre-registered (H23, H24), a fourth fresh round on five network/IoT benchmarks, before any of their rows is read |
| `6f64281` | `6910f19` | PLAN: phase 6 sourcing note (WSN-DS, MQTTset, CIC-MalMem-2022, CICIoV2024 used; WUSTL-IIoT-2021 not used, class shares differ) and a one-time extension, before any S |
| `1fe8349` | `543480b` | PLAN: phase 6 extension checked (AndMal2020 and MalDroid2020 used, DNS-EXF-2021 not used); six datasets, before any S |
| `1e23bdb` | `281714f` | Phase 6 data: WSN-DS, MQTTset, CIC-MalMem-2022, CICIoV2024, CCCS-CIC-AndMal2020, CICMalDroid2020 (registry hashes, loaders, cases) |
| `b4e7c52` | `18607d0` | Phase 6: S and the H23 prediction for all 10 cases, recorded before E14 trains any model on them |
| `1068286` | `fd55ac6` | kaggle_e14: phase 6 data (leakcheck-phase6-data) for the CPU E14 runs |
| `42e4dc1` | `43cce9a` | E14 (phase 6): maldroid2020, malmem2022, wsn_ds |
| `66ae43a` | `f4cc69f` | Phase 6 E14: wsn_ds:no_identifiers, mqttset (both views); deviation for one-class copy-free sets (CICIoV2024), recorded before any of its results; AndMal2020 on a TPU VM for memory |
| `ff3a81a` | `1c17028` | PLAN: AndMal2020's E14 not run (memory: killed on Kaggle CPU and TPU sessions); predictions stay recorded |
| `dee5001` | `4151ebf` | Phase 6 judged: H23 not judged (1 judgeable case, right), H24 not judged (no eligible case); E14 ciciov2024 (both views) |
| `9eb1378` | `7552695` | Phase 6 written up: FINDINGS 36, README (H23, H24; third-party facts answered by measurement), RESULTS and site |
| `d6929ef` | `fe9bc74` | 1.0.0: CI security job (pip-audit, bandit, npm audit), setuptools>=84.1, the Action never glob-expands its arguments; PLAN's caveats heading points to where each was measured; splits index regenerated (BoT-IoT, IDS2018 and EMBER near searches) |
| `72123cc` | `5187494` | kaggle_clean: pull downloads to a temporary folder and retries; a broken-off download keeps the earlier files and is retried next round (it had replaced a verified part with a partial file and read as failed) |
| `81b1762` | `49fe2c7` | build_site: the measured caveats list is named caveats |
| `be20f2c` | `c74f6ad` | kaggle_clean: a restarted runner never pushes a finished part of ours again (watch_only); it had re-run two completed 2.9 h CIC-IoT2023 parts, whose first outputs were recovered from version 1 |
| `0297fc3` | `7414364` | Clean splits: source-numbered lists rebuilt from the drop list (clean_splits sources); splits_index refuses a list whose rows differ from its manifest; Kaggle finals return every list. The GPU finals had returned only the manifest and drop list, leaving exact-only drop_source files for CSE-CIC-IDS2018 (159,373 rows vs 804,090) and EMBER 2018 (18 vs 40,304) |
| `11ee607` | `2322504` | PLAN deviation 2026-11-23, before any result: AndMal2020's E14 runs on a 50,000-row training sample per seed (recorded predictions judged; S on the sample reported beside them); test rows predicted in row blocks above 200M cells (identical predictions, pinned for all four models); E14's per-seed run now tested |
| `25fb957` | `82ae82d` | Clean splits complete: CIC-IoT2023 (7,171,234 of 9,337,316 test rows, 16 GPU parts) and CSE-CIC-IDS2018 without identifiers (3,081,430, 8 parts) with the full near search; 40 of 40 re-checked clean. AndMal2020's E14 (both views, 50,000-row sample): H23 still not judged, now 2/2 decided calls right; H24 not judged. FINDINGS 34 and 36, README, RESULTS and site |
| `e74ba16` | `d19e263` | CHANGELOG: 49 fresh cases |
| `b2f2181` | `8be3b2e` | Records: AndMal2020's Kaggle E14 runs killed for memory (exit -9; PLAN.md deviation 2026-11-23) and the T4 benchmark behind the GPU part sizes |
| `6ed0735` | `28252bf` | RESULTS: KDD99's L2.near and L5.shortcut cells from E1 (same split and features) instead of "not run"; E16: Edge-IIoTset's perfect single features measured (raw text and numbers read as numbers) |
| `7f8a174` | `6bf9498` | E16: exact copies and label conflicts before and after reading numbers as numbers |
| `0bb3e44` | `ff91e6f` | E16 written up: Edge-IIoTset's perfect scores come from how zero is written (0 vs 0.0), not protocols; read as numbers the best single feature is 95.0% and the baselines 0.92-0.998. FINDINGS 24 rewritten, notes in README, RESULTS and the site; H12 unchanged |
| `3371057` | `46e2ace` | Site polish: current totals, links on phones, tables that fit |
| `dd6fd20` | `aeaf83f` | Site: round-5 sentence generated from the data, reduced motion, color-scheme |
