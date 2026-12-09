# Triple precision, human rating (samarth)

**79/100 = 0.790**, 95% Wilson CI 0.70 to 0.86. Target ≥ 0.75; the LLM judges gave 0.61.

Each extracted triple was marked 1 if its post supports it, else 0 (`samarth/triples.csv`). One rater, so no Cohen's κ yet.


| relation | correct | precision |
|---|---|---|
| worksWith | 13/13 | 1.00 |
| participatesIn | 8/9 | 0.89 |
| discusses | 16/18 | 0.89 |
| locatedIn | 8/10 | 0.80 |
| affiliatedWith | 13/17 | 0.76 |
| partOf | 9/14 | 0.64 |
| produces | 12/19 | 0.63 |

| source type | correct | precision |
|---|---|---|
| Organization | 26/31 | 0.84 |
| Artifact | 22/27 | 0.81 |
| Person | 27/36 | 0.75 |
| Location | 4/6 | 0.67 |

| target type | correct | precision |
|---|---|---|
| Event | 8/9 | 0.89 |
| Topic | 16/18 | 0.89 |
| Location | 8/10 | 0.80 |
| Organization | 13/17 | 0.76 |
| Artifact | 34/46 | 0.74 |
