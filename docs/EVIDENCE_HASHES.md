# Preregistration evidence checksums

The decision report hashes the original Windows evidence files. Git stores the same text with LF line endings in the tagged archive. Restore CRLF line endings to each tagged file to reproduce its original SHA-256. All seven reconstructions were verified. The manifest and the registered item subsets match their frozen hashes directly.

| Original name | Tagged path | Source SHA-256 | Tagged SHA-256 |
| --- | --- | --- | --- |
| audit.json | results/calibration/audit-v13.json | `dac9a2a1845c987d520954f1c9fcd1b90790e776c079990118b4f5a362c28219` | `211398aa5e5b4e51b1612fb87325e2661c5dc1c8aa31a04296a47d178a4d9b50` |
| decisiveness.jsonl | results/calibration/decisiveness-v13.jsonl | `a19ef411a2568171a3da5b90e2d237f27c9250f029aac75cd246b948b2746d4c` | `179beeb07c03f0e34bb1a9c4c7d78ead63a04bf7dd060eaaec1f19dd0fc86f90` |
| inference-bca-v12.json | results/calibration/inference-bca-v12.json | `cdd6856d6057165e40ed71cd796d33c82c7f5ad9c421a6c6ea2c6ef225a0e7ab` | `cf2d83e71a05484530c312cd4b2a575aa8e0cd654aa53187a3cba115d9893ff8` |
| coverage.jsonl | results/calibration/interval-coverage-v13.jsonl | `a78250762a634b9b718391038c609b831eadbed1c5675da3b328c81e17633c13` | `b8b07d3660bb0bc2da6ad26137e01a25dfedc432c34c3c567fa9222e4424e43a` |
| interval-coverage-synthetic-v14.jsonl | results/calibration/interval-coverage-synthetic-v14.jsonl | `00ad7130d0c1e5c76ed31cb5e8d9324f580497a3d7934d350efaab66e7a68b17` | `455b48c084a815cbf81a5ddc2435c75d75ca43743591a934da4df9516b676768` |
| estimand-bias-v13.jsonl | results/calibration/estimand-bias-v13.jsonl | `caad74b478e6a7c77af99c459a599946f03a2766b09545303beaa52a10bd491e` | `6d5b51e7eb5908b25dd2f797b8bb1989aa1921afe759575f0ea1aa5a4c658ad2` |
| estimand-bias-offsetting-v13.jsonl | results/calibration/estimand-bias-offsetting-v13.jsonl | `5acab9af6fc96e9b0b8b6445ffb787bdde35912a32a575f84305a7c21e772d34` | `cea343cca61d0b508e71417cb7bbbdbad4950f8a14c9764be73db632783d4edb` |
