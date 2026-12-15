# Scoring rules

## KPIs
The first level is the failing one. Separate levels with commas.

| No | KPI | Category | Levels | N/A allowed |
|---|---|---|---|---|
| 1 | KPI 1 | 1 | Poor, Satisfied, Excellent | no |
| 2 | KPI 2 | 1 | Poor, Satisfied, Excellent | yes |
| 3 | KPI 3 | 1 | Poor, Satisfied, Excellent | yes |
| 4 | KPI 4 | 1 | Poor, Satisfied, Excellent | no |
| 5 | KPI 5 | 1 | Poor, Satisfied | no |
| 6 | KPI 6 | 1 | Poor, Satisfied | no |
| 7 | KPI 7 | 1 | Poor, Satisfied | yes |
| 8 | KPI 8 | 2 | Poor, Satisfied, Excellent | no |
| 9 | KPI 9 | 2 | Poor, Satisfied, Excellent | yes |
| 10 | KPI 10 | 2 | Poor, Satisfied, Excellent | no |
| 11 | KPI 11 | 3 | Poor, Satisfied, Excellent | yes |

## Points
Points for 0, 1, 2 ... failed KPIs in the category. The last number repeats.

| Category | Points by failed KPIs |
|---|---|
| 1 | 4, 2, 1, 0 |
| 2 | 2, 1, 0 |
| 3 | 1, 0 |

## Call fields
Each row becomes a column in the report. Separate choices with semicolons, or use `-` for free text.

| Field | What to record | Choices |
|---|---|---|
| Topic | What the call is about | - |

## Do not score

| Flag | When |
|---|---|
| Off-topic call | Wrong number or unrelated caller |
| Unclear recording | The recording is too poor to follow |

## Special cases
Use `-` when no KPI is affected.

| Flag | When | Leave out of averages | N/A counts as a fail for KPI |
|---|---|---|---|
| Call transferred | The call was passed to another agent | no | - |

## Audio KPIs
KPIs a program can estimate from the audio alone. Signals: talk_balance, silence, pace.

| No | Signal |
|---|---|
| 5 | talk_balance |
| 6 | silence |
| 9 | pace |
