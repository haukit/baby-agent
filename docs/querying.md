# Querying the agent database

Every run the agent has ever done is in one SQLite file, and almost any question you have about its behaviour is a query away.
This document covers how to get at it: from a shell, from Python, and from the other tools worth knowing.

It is also a practical SQL tutorial, because the queries build from `SELECT` up through joins, common table expressions, and window functions, and each section explains the feature it introduces rather than only handing you the recipe.

Where the database lives:

```bash
~/.local/share/baby-agent/agent.db     # config.DB_PATH
```

Confirm it on your machine with `uv run python -c "from baby_agent import config; print(config.DB_PATH)"`.

## The schema

Three tables.

```sql
runs(   run_id TEXT PRIMARY KEY, project, task, created_at,
        cost_usd REAL, tokens INT, iterations INT, transcript_json TEXT)

events( id INTEGER PRIMARY KEY, run_id, project, ts, event, data_json TEXT)

memory( id INTEGER PRIMARY KEY, scope, project, note, created_at, source_run)
```

`runs` is one row per run, holding the summary counters and the full transcript.
`events` is the interesting one: one row per traced event, with four fixed columns and an open `data_json` payload whose shape depends on the event type.
`memory` is the durable notes the `remember` tool saved.

The event types and their payload fields:

| event | useful fields inside `data_json` |
|---|---|
| `run_start` | `task`, `model`, `resumed`, `redirect` |
| `llm_call` | `model`, `latency_ms`, `prompt_tokens`, `cached_tokens`, `completion_tokens`, `cost_usd`, `finish_reason`, `input_messages`, `prefix_shas` |
| `llm_retry` | `error`, `attempt`, `delay_s` |
| `tool_call` | `name`, `arguments`, `latency_ms`, `result_chars`, `error`, `result` |
| `approval` | `description`, `granted`, `auto` |
| `remember` | `note`, `duplicate` |
| `ask_user` | `question`, `answered` |
| `compaction` | `messages_before`, `messages_after` |
| `force_finish` | `reason` |
| `run_end` | `outcome`, `iterations`, `tokens_used`, `cost_usd` |

The central idea worth internalizing: the database stores **facts**, not metrics.
Nothing precomputes "average tool latency".
You derive it at read time, which is why new questions cost a query rather than a schema migration.

## Method 1: the sqlite3 shell

This is where I do most exploration.
It has no dependencies, starts instantly, and the feedback loop is tight.

```bash
sqlite3 ~/.local/share/baby-agent/agent.db
```

The first thing to do in an interactive session is make the output readable.
By default sqlite3 prints pipe-separated values with no headers, which is unusable for anything wide.

```sql
.headers on
.mode box        -- or 'column', or 'table'; box draws borders
.timer on        -- show query time, useful once the DB grows
```

Other dot commands worth knowing (these are sqlite3 client features, not SQL):

```sql
.tables                    -- list tables
.schema events             -- show a table's CREATE statement
.schema                    -- the whole schema
.mode json                 -- emit JSON, handy for piping to jq
.mode csv
.once /tmp/out.csv         -- send just the next query's output to a file
.read queries.sql          -- run a file of saved queries
.quit
```

Those settings vanish when you exit.
To make them permanent, put them in `~/.sqliterc`:

```
.headers on
.mode box
```

### One-liners from bash

For anything scripted or repeated, skip the interactive shell and pass the SQL directly.
This is the form I use most:

```bash
sqlite3 -header -column ~/.local/share/baby-agent/agent.db "
  SELECT event, COUNT(*) FROM events GROUP BY event ORDER BY 2 DESC;
"
```

Set a variable so you are not retyping the path:

```bash
DB=~/.local/share/baby-agent/agent.db
sqlite3 -header -box "$DB" "SELECT run_id, cost_usd FROM runs;"
```

Combining `-json` with `jq` is powerful when you want to post-process:

```bash
sqlite3 -json "$DB" "SELECT * FROM runs;" | jq '.[] | .run_id'
```

### Open it read-only

When you are only exploring, open the database read-only so a mistyped `DELETE` cannot hurt you.
This matters more than usual here, because the agent may be writing to this same file from another process.

```bash
sqlite3 "file:$DB?mode=ro" "SELECT COUNT(*) FROM runs;"
```

You do not need to worry about locking each other out.
The database runs in WAL mode, which lets readers and one writer work concurrently, so querying while a run is in progress is safe.

## Method 2: Python with the sqlite3 module

Reach for Python when the analysis outgrows SQL: when you need to parse JSON payloads properly, compare across rows in ways SQL makes awkward, or feed results into a chart.

`sqlite3` is in the standard library, so there is nothing to install.

```python
import sqlite3
from baby_agent import config

conn = sqlite3.connect(config.DB_PATH)
conn.row_factory = sqlite3.Row          # rows behave like dicts, not tuples

for row in conn.execute("SELECT run_id, cost_usd FROM runs ORDER BY run_id DESC"):
    print(row["run_id"], row["cost_usd"])

conn.close()
```

`row_factory = sqlite3.Row` is the single most useful line.
Without it every row is a positional tuple and your code fills up with `row[3]`, which breaks the moment you reorder the SELECT.

### Parameters, not string formatting

Always pass values as parameters:

```python
conn.execute("SELECT * FROM runs WHERE project = ?", (project,))
```

Never build SQL with f-strings around user input.
That is SQL injection, and it also breaks on any value containing a quote.
Note that the trailing comma in `(project,)` is required: it makes a one-element tuple rather than a parenthesized string.

Named parameters read better once there are several:

```python
conn.execute(
    "SELECT * FROM runs WHERE project = :project AND created_at >= :since",
    {"project": project, "since": "2026-07-01"},
)
```

### Read-only from Python too

```python
conn = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
```

### A worked example

Pulling JSON payloads into Python and aggregating there, which is often clearer than nested `json_extract`:

```python
import json
import sqlite3
from collections import Counter
from baby_agent import config

conn = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
conn.row_factory = sqlite3.Row

tools = Counter()
errors = Counter()
for row in conn.execute("SELECT data_json FROM events WHERE event = 'tool_call'"):
    payload = json.loads(row["data_json"])
    tools[payload["name"]] += 1
    if payload.get("error"):
        errors[payload["name"]] += 1

for name, count in tools.most_common():
    print(f"{name:12} {count:4}  errors: {errors[name]}")
```

### Or reuse the store

Your own `SqliteStore` already wraps this connection handling, and its read methods are tested:

```python
from baby_agent import config, store

s = store.SqliteStore(config.DB_PATH)
s.projects()
s.list_runs(project="/Users/haukit/dev/sandbox/baby-agent", since="2026-07-01")
s.run_events("20260718-142836")
s.prefix_stability("20260718-142836")
```

When an ad-hoc query proves repeatedly useful, promote it to a method there so it gets types and a test.

## Method 3: other tools worth knowing

**Datasette** is the highest-value one to try. It is a Python tool that serves any SQLite file as a browsable web UI with a built-in query editor, faceting, and JSON export:

```bash
uvx datasette ~/.local/share/baby-agent/agent.db
```

`uvx` runs it without installing anything permanently. For exploring an unfamiliar database it beats both the shell and a dashboard, because you get clickable navigation plus a SQL box in the same place.

**GUI clients** suit some people better for schema browsing and result grids. DB Browser for SQLite is the simple free one; TablePlus and DBeaver are fuller featured. All of them just open the file.

**pandas** is worth it when you want statistics or plots, since it reads a query straight into a DataFrame:

```python
import pandas as pd, sqlite3
from baby_agent import config

conn = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
frame = pd.read_sql("SELECT * FROM runs", conn)
frame.groupby("project")["cost_usd"].describe()
```

Your dashboard already depends on pandas, so `uv run --group dashboard python` has it available.

**Jupyter** is the natural home for iterative analysis, since you keep results in memory between queries instead of re-running them.

## Gotchas specific to this database

These will bite you, so read them before writing queries.

### `data_json` needs json_extract

The payload is stored as a JSON string, so this returns nothing useful:

```sql
SELECT data_json FROM events WHERE event = 'tool_call';   -- one opaque blob
```

Use `json_extract` with a `$.field` path to pull fields out as columns:

```sql
SELECT json_extract(data_json, '$.name') AS tool FROM events WHERE event = 'tool_call';
```

### JSON booleans arrive as 0 and 1

SQLite has no boolean type. A `true` in JSON comes back as the integer `1`:

```sql
SELECT json_extract(data_json,'$.error'), typeof(json_extract(data_json,'$.error'))
FROM events WHERE event='tool_call';
-- 0|integer     1|integer
```

So `WHERE json_extract(data_json,'$.error') = true` will not match anything.
Write `= 1`, or just use it as truthy, and remember that `SUM(...)` over it conveniently counts the true cases.

### Tool arguments need extracting twice

`arguments` is itself a JSON **string** nested inside `data_json`, so a single extraction gives you text rather than an object.
Extract twice to reach inside:

```sql
SELECT json_extract(data_json,'$.name') AS tool,
       json_extract(json_extract(data_json,'$.arguments'),'$.path')    AS path,
       json_extract(json_extract(data_json,'$.arguments'),'$.command') AS command
FROM events WHERE event = 'tool_call';
```

This unlocks a whole class of questions, like which files the agent touches most.

### Two different timestamp formats, in two different time zones

This one is genuinely confusing until you know it:

```
events.ts        2026-07-18T14:28:36.823      ISO 8601, T separator, local time
runs.created_at  2026-07-18 13:28:45          space separator, UTC
```

`events.ts` is written by Python's `datetime.now()`, so it is local time.
`runs.created_at` comes from SQLite's `CURRENT_TIMESTAMP` default, which is always UTC.
In the sample above they differ by an hour for the same run.

Both parse fine with SQLite's date functions (`date(ts)`, `datetime(ts)`, `julianday(ts)`), but **do not compare one against the other** without converting, and be careful when bucketing by day near midnight.
To convert the UTC column to local time: `datetime(created_at, 'localtime')`.

### NULLs propagate

Any arithmetic involving NULL yields NULL, and division by zero errors.
`NULLIF(x, 0)` in a denominator turns a zero into NULL so the whole expression becomes NULL instead of blowing up:

```sql
ROUND(100.0 * SUM(cached) / NULLIF(SUM(prompt), 0), 1) AS cache_pct
```

Also note `100.0` rather than `100`: integer division truncates, so without a float somewhere you get 0.

## A progression of queries

Each of these introduces something new. Run them in order.

### 1. Filtering and ordering

```sql
SELECT run_id, task, cost_usd, iterations
FROM runs
WHERE cost_usd > 0
ORDER BY cost_usd DESC
LIMIT 10;
```

The ten most expensive runs. `ORDER BY ... DESC` plus `LIMIT` is the top-N idiom.

### 2. Aggregation with GROUP BY

```sql
SELECT project,
       COUNT(*)            AS runs,
       ROUND(SUM(cost_usd), 4) AS total_cost,
       ROUND(AVG(iterations), 1) AS avg_iterations
FROM runs
GROUP BY project
ORDER BY total_cost DESC;
```

`GROUP BY` collapses rows into one per distinct value, and the aggregate functions summarize each group.
Every non-aggregated column in the SELECT should appear in the GROUP BY.

### 3. Reaching into JSON

```sql
SELECT json_extract(data_json, '$.name') AS tool,
       COUNT(*)                          AS calls,
       SUM(json_extract(data_json, '$.error'))        AS errors,
       ROUND(AVG(json_extract(data_json, '$.latency_ms'))) AS avg_ms
FROM events
WHERE event = 'tool_call'
GROUP BY tool
ORDER BY calls DESC;
```

Your tool usage breakdown.
Note `SUM` over the 0/1 error field counting failures, and that you can `GROUP BY` an alias defined in the SELECT.

### 4. Conditional aggregation

```sql
SELECT json_extract(data_json, '$.name') AS tool,
       COUNT(*) AS calls,
       SUM(CASE WHEN json_extract(data_json,'$.error') = 1 THEN 1 ELSE 0 END) AS failed,
       ROUND(100.0 * SUM(CASE WHEN json_extract(data_json,'$.error') = 1 THEN 1 ELSE 0 END)
             / COUNT(*), 1) AS fail_pct
FROM events
WHERE event = 'tool_call'
GROUP BY tool
HAVING calls > 1
ORDER BY fail_pct DESC;
```

`CASE WHEN` inside an aggregate counts a subset, which is how you get several different conditional counts in one pass.
`HAVING` filters *after* grouping, where `WHERE` filters *before*. That distinction is a common interview question and a common bug.

### 5. Joining tables

```sql
SELECT r.run_id,
       r.task,
       COUNT(e.id) AS events,
       ROUND(r.cost_usd, 5) AS cost
FROM runs r
JOIN events e ON e.run_id = r.run_id
GROUP BY r.run_id, r.task, r.cost_usd
ORDER BY events DESC;
```

Aliases (`runs r`) keep it readable.
Use `LEFT JOIN` instead if you want runs with no events to still appear, which matters when a run crashed before tracing started.

### 6. Common table expressions

A CTE (`WITH`) names a subquery so you can build a query in readable stages instead of nesting.

```sql
WITH tool_calls AS (
    SELECT run_id,
           json_extract(data_json, '$.name')       AS tool,
           json_extract(data_json, '$.latency_ms') AS ms
    FROM events
    WHERE event = 'tool_call'
)
SELECT tool,
       COUNT(*)       AS calls,
       MIN(ms)        AS fastest,
       MAX(ms)        AS slowest,
       ROUND(AVG(ms)) AS mean
FROM tool_calls
GROUP BY tool;
```

Doing the JSON extraction once in the CTE and querying it as if it were a table is far easier to read than repeating `json_extract` in five places.
This is the single biggest readability win available in SQL, and worth reaching for early.

### 7. Window functions

Window functions compute across rows *without* collapsing them, which is what `GROUP BY` cannot do.

Running cost through a run:

```sql
SELECT ROW_NUMBER() OVER (ORDER BY id) AS call,
       ROUND(json_extract(data_json,'$.cost_usd'), 6) AS cost,
       ROUND(SUM(json_extract(data_json,'$.cost_usd')) OVER (ORDER BY id), 6) AS running
FROM events
WHERE event = 'llm_call' AND run_id = '20260718-142836';
```

`SUM(...) OVER (ORDER BY id)` is a running total: each row sees all rows up to itself.

`LAG` looks at the previous row, which is how you analyse sequences:

```sql
WITH seq AS (
    SELECT run_id,
           json_extract(data_json,'$.name') AS tool,
           LAG(json_extract(data_json,'$.name'))
               OVER (PARTITION BY run_id ORDER BY id) AS prev
    FROM events
    WHERE event = 'tool_call'
)
SELECT prev AS from_tool, tool AS to_tool, COUNT(*) AS n
FROM seq
WHERE prev IS NOT NULL
GROUP BY prev, tool
ORDER BY n DESC;
```

That is a transition matrix showing which tool tends to follow which.
`PARTITION BY run_id` restarts the window at each run, so the last call of one run is not treated as preceding the first call of the next. Forgetting `PARTITION BY` is the classic window function bug.

### 8. Correlated subqueries

A subquery in the SELECT that runs per outer row.
This is how `list_runs` derives an outcome without storing one:

```sql
SELECT r.run_id,
       r.cost_usd,
       (SELECT json_extract(e.data_json, '$.outcome')
        FROM events e
        WHERE e.run_id = r.run_id AND e.event = 'run_end'
        ORDER BY e.id DESC
        LIMIT 1) AS outcome
FROM runs r
ORDER BY r.run_id DESC;
```

Convenient, but it executes once per outer row, so on a large table a `LEFT JOIN` against a pre-aggregated CTE is usually faster.

### 9. Time bucketing

```sql
SELECT date(created_at) AS day,
       COUNT(*)                AS runs,
       ROUND(SUM(cost_usd), 4) AS cost
FROM runs
GROUP BY day
ORDER BY day;
```

`date()` truncates a timestamp to a day, which is the standard bucketing trick.
`strftime('%Y-%W', created_at)` gives weeks, `strftime('%H', ts)` gives hour of day for spotting when you work.

### 10. Unpacking JSON arrays

`json_each` turns an array inside a JSON value into rows, so you can query its elements:

```sql
SELECT COUNT(*) AS messages_sent
FROM events, json_each(json_extract(events.data_json, '$.prefix_shas'))
WHERE events.event = 'llm_call' AND events.id = 3;
```

This is a table-valued function, and the same technique applies to any array field you add later.

## Recipes worth keeping

The health check, answering "is my agent actually finishing tasks":

```sql
SELECT json_extract(data_json,'$.outcome') AS outcome, COUNT(*) AS n
FROM events WHERE event = 'run_end'
GROUP BY outcome ORDER BY n DESC;
```

Cache effectiveness, which is what the byte-stability work was for:

```sql
SELECT json_extract(data_json,'$.model') AS model,
       SUM(json_extract(data_json,'$.prompt_tokens')) AS prompt_tok,
       SUM(json_extract(data_json,'$.cached_tokens')) AS cached_tok,
       ROUND(100.0 * SUM(json_extract(data_json,'$.cached_tokens'))
             / NULLIF(SUM(json_extract(data_json,'$.prompt_tokens')), 0), 1) AS cache_pct
FROM events WHERE event = 'llm_call'
GROUP BY model;
```

Files the agent touches most, using the double extraction:

```sql
WITH touched AS (
    SELECT json_extract(json_extract(data_json,'$.arguments'),'$.path') AS path
    FROM events
    WHERE event = 'tool_call'
      AND json_extract(data_json,'$.name') IN ('read_file','write_file','edit_file')
)
SELECT path, COUNT(*) AS touches
FROM touched WHERE path IS NOT NULL
GROUP BY path ORDER BY touches DESC LIMIT 20;
```

Where wall clock goes, model latency against tool latency:

```sql
SELECT event,
       COUNT(*) AS n,
       ROUND(SUM(json_extract(data_json,'$.latency_ms')) / 1000.0, 1) AS total_secs
FROM events
WHERE event IN ('llm_call','tool_call')
GROUP BY event;
```

Provider instability, since retries are invisible in the summary counters:

```sql
SELECT date(ts) AS day,
       json_extract(data_json,'$.error') AS error_type,
       COUNT(*) AS retries
FROM events WHERE event = 'llm_retry'
GROUP BY day, error_type ORDER BY day DESC;
```

## When queries get slow

Not a concern at your current scale, but worth knowing the tool.
Prefix any query with `EXPLAIN QUERY PLAN` to see how SQLite will execute it:

```sql
EXPLAIN QUERY PLAN SELECT * FROM events WHERE event = 'llm_call';
-- QUERY PLAN
-- `--SCAN events
```

`SCAN` means a full table read; `SEARCH ... USING INDEX` means it used an index.
The schema currently indexes `events(run_id)` and `memory(project)`, so filtering by `event` scans.
If that ever matters:

```sql
CREATE INDEX IF NOT EXISTS idx_events_event ON events(event);
```

Indexes cost write speed and disk, so add them in response to a measured problem rather than in anticipation.
For heavy JSON filtering, SQLite also supports generated columns that materialize a JSON field into a real indexable column.

## How I would actually work

Start in the `sqlite3` shell with `.headers on` and `.mode box`, and iterate there until a query does what you want.
Keep the good ones in a `queries.sql` file you can `.read`.

Move to Python when the question needs real logic, JSON parsing beyond a couple of extractions, or a chart.

Try `uvx datasette` once, because clicking around an unfamiliar database teaches you its shape faster than any amount of `.schema`.

When a query becomes something you check regularly, promote it to a method on `SqliteStore` next to `list_runs` and `prefix_stability`, give it a test, and surface it in the dashboard.
That is the natural lifecycle: shell for discovery, Python for analysis, store method for anything permanent.
