# BFCL failure analysis

200 cases, 182 correct (0.910), 200/200 re-scored consistently with the stored result.

A case can be counted under more than one failure kind when it has several expected calls: a parallel request can be half right.

## Failure kinds by category

| category | ok | no_call | spurious_call | wrong_tool | missing_argument | wrong_value | extra_arguments | partial |
|---|---|---|---|---|---|---|---|---|
| irrelevance | 47 | 0 | 3 | 0 | 0 | 0 | 0 | 0 |
| multiple | 45 | 0 | 0 | 1 | 0 | 4 | 0 | 0 |
| parallel | 44 | 0 | 0 | 0 | 0 | 6 | 0 | 2 |
| simple_python | 46 | 0 | 0 | 0 | 0 | 4 | 0 | 0 |

## Where the errors are

- **wrong_value** — 14 cases (6.9% of all classified outcomes)
- **spurious_call** — 3 cases (1.5% of all classified outcomes)
- **partial** — 2 cases (1.0% of all classified outcomes)
- **wrong_tool** — 1 cases (0.5% of all classified outcomes)

### Examples: wrong_value

**simple_python_14** (simple_python)

- model output: `<tool_call> {"name": "calculate_derivative", "arguments": {"function": "3x^2 + 2x - 1"}} </tool_call>`
- problem: `no call matched ['calculate_derivative']; closest attempt: ["function='3x^2 + 2x - 1' not in ['3x**2 + 2x - 1', 'lambda x: 3x**2 + 2x - 1']"]`

**multiple_33** (multiple)

- model output: `<tool_call> {"name": "calculate_integral", "arguments": {"func": "3x^2", "a": 1, "b": 2}} </tool_call>`
- problem: `no call matched ['calculate_integral']; closest attempt: ["func='3x^2' not in ['3x**2', 'lambda x: 3x**2']"]`

**multiple_29** (multiple)

- model output: `<tool_call> {"name": "functions.intersect", "arguments": {"function1": "3x+2", "function2": "2x+3"}} </tool_call>`
- problem: `no call matched ['functions.intersect']; closest attempt: ["function1='3x+2' not in ['3x + 2', 'lambda x: 3x + 2']", "function2='2x+3' not in ['2x + 3', 'lambda x: 2x + 3']"]`

### Examples: spurious_call

**irrelevance_33** (irrelevance)

- model output: `<tool_call> {"name": "identify_species", "arguments": {"sequence": "ATCG", "database": "GenBank"}} </tool_call>`
- problem: `called ['identify_species'] when no tool applies`

**irrelevance_27** (irrelevance)

- model output: `<tool_call> {"name": "calculate_heat", "arguments": {"mass": 3, "specific_heat": 4.184, "change_in_temp": 4}} </tool_call>`
- problem: `called ['calculate_heat'] when no tool applies`

**irrelevance_44** (irrelevance)

- model output: `<tool_call> {"name": "gene_sequencer", "arguments": {"species": "whales", "mutation_rate": 0.01, "evolution_duration": 1000000, "mutation_factors": ["genetic_drift", "natural_selection", "gene_flow"]}} </tool_call>`
- problem: `called ['gene_sequencer'] when no tool applies`

### Examples: wrong_tool

**multiple_10** (multiple)

- model output: `<tool_call> {"name": "database.create_backup", "arguments": {"db_name": "personal_data", "backup_location": "/backups/personal_data_backup_20231005.sql", "timestamp": true}} </tool_call> <tool_call> {"name": "database.modify_columns", "arg…`
- problem: `no call matched ['database.modify_columns']; closest attempt: ["expected ['database.modify_columns'] got 'database.create_backup'"]`

## Method

- Generations are read from the run file; the model is never re-run.
- Each case is re-scored with the current scorer, and the result is compared with the stored one. A mismatch would mean the scoring logic changed after the run and the comparison is no longer apples-to-apples.
- `wrong_tool` counts cases where the expected tool was never called at all, so a near-miss on arguments is not hidden inside it.
