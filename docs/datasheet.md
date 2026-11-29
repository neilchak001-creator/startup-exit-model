# Datasheet: YC directory snapshot

| Question | Answer |
|---|---|
| Motivation | Test whether public facts predict startup exits, with leakage checks |
| Source | `companies/all.json` from github.com/yc-oss/api, an unofficial daily mirror of YC's public company directory via its search index |
| Snapshot | Nov 19 2026, upstream commit `f57d4e0`, sha256 `477ba1cf46715c89450e528bb738efe927deeecb74403655625e66deb583dd01`, 6,402 companies |
| Composition | One record per publicly launched YC company: batch, status (Active, Inactive, Acquired, Public), industry, one-liner, tags, regions, team size, and more |
| Used here | 2006-2018 batches: 1,658 companies, 1,432 after exclusions (180 incomplete, 46 with the outcome in the one-liner) |
| Label | Exit = Acquired or Public. 29.6% of the used rows |
| Collection | Upstream pulls daily from YC's index. Records are edited over time by YC and companies |
| Known biases | Only launched companies are listed (survivor-leaning); text and labels are current, not as of founding; status can lag reality; younger cohorts have had less time to exit (right-censoring) |
| Distribution | Not redistributed here: the upstream repo states no license. `make data` downloads the file at the pinned upstream commit and refuses it if the hash differs |
| Maintenance | Upstream changes daily, so the download is pinned to one commit. To move to a newer snapshot, change the commit and hash in `exit_signal/data.py` and rerun `make reproduce` |
