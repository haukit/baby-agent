"""The session tree, consisting of append-only entries, a movable leaf, and its context."""

import secrets
from dataclasses import dataclass
from typing import Any, cast

from openai.types.chat import ChatCompletionMessageParam

from baby_agent.store import Store

# Entry types:
# - "message" is one context message
# - "compaction" is a summary replacing the context's middle
# - "leaf" records a leaf move e.g., switching branches
# - "tangent" is a side Q&A attached to a position
MESSAGE = "message"
COMPACTION = "compaction"
LEAF = "leaf"
TANGENT = "tangent"


@dataclass
class Entry:
    """One node of a session tree.

    `data` maintains the API message byte-exactly. ` usage` carries a
     model reply's token and cost accounting."""

    id: str
    parent_id: str | None
    type: str
    data: dict[str, Any]
    usage: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize for the store's entry log."""
        serialized = {
            "id": self.id,
            "parent_id": self.parent_id,
            "type": self.type,
            "data": self.data,
        }
        if self.usage is not None:
            serialized["usage"] = self.usage
        return serialized

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Entry":
        """Rebuild an entry from its stored form."""
        return cls(
            raw["id"], raw["parent_id"], raw["type"], raw["data"], raw.get("usage")
        )


@dataclass
class SessionStats:
    """A session's lifetime totals, derived from its entries on demand."""

    tokens_used: int = 0
    cost_usd: float = 0.0
    iterations: int = 0


def new_id(taken: set[str] | dict[str, Any]) -> str:
    """Generate a short random entry id that is unused within this session."""
    while True:
        candidate = secrets.token_hex(4)
        if candidate not in taken:
            return candidate


def leaf_of(entries: list[Entry]) -> str | None:
    """Recover the leaf from a replayed log (the last non-tangent entry)."""
    for entry in reversed(entries):
        if entry.type == TANGENT:
            continue
        return entry.data["target_id"] if entry.type == LEAF else entry.id

    return None


def branch_of(entries: list[Entry], leaf_id: str | None) -> list[Entry]:
    """Walk parent links from the leaf to the root, returning entries oldest-first."""
    if leaf_id is None:
        return []

    by_id = {e.id: e for e in entries}
    if leaf_id not in by_id:
        raise LookupError(leaf_id)

    branch: list[Entry] = []
    current: Entry | None = by_id[leaf_id]
    while current is not None:
        branch.append(current)
        if current.parent_id is None:
            break

        parent = by_id.get(current.parent_id)
        if parent is None:
            raise ValueError(
                f"entry {current.id} has unknown parent {current.parent_id}"
            )

        current = parent

    branch.reverse()

    return branch


def snap(branch: list[Entry]) -> list[Entry]:
    """Trim any incomplete tool-call unit so the branch ends at a valid boundary.

    An assistant message carrying tool calls and the tool messages answering it
    are atomic: if the branch ends inside such a unit (a crash mid-batch, or a
    leaf move targeting a tool reply whose siblings lie off-branch), the whole
    unit is dropped from the branch. The entries stay in the log untouched."""
    while branch:
        index = len(branch) - 1
        answered: set[str] = set()

        while (
            index >= 0
            and branch[index].type == MESSAGE
            and branch[index].data.get("role") == "tool"
        ):
            answered.add(str(branch[index].data.get("tool_call_id")))
            index -= 1

        if index < 0:
            return branch  # only tool messages is corrupt; leave it to fail loudly

        last = branch[index]

        calls: set[str] = set()
        if last.type == MESSAGE and last.data.get("role") == "assistant":
            calls = {tc["id"] for tc in last.data.get("tool_calls") or []}

        if calls == answered:
            return branch

        branch = branch[:index]  # drop the incomplete unit and re-check the tip

    return branch


def _summary_message(entry: Entry) -> ChatCompletionMessageParam:
    """Render a compaction entry as the user message the model sees."""
    return {
        "role": "user",
        "content": f"[Earlier steps were compacted. Summary:]\n{entry.data['summary']}",
    }


def build_context(
    branch: list[Entry],
) -> list[tuple[Entry, ChatCompletionMessageParam]]:
    """Render a branch into (entry, message) pairs, applying its latest compaction."""
    compaction = None
    for entry in branch:
        if entry.type == COMPACTION:
            compaction = entry

    if compaction is None:
        return [
            (e, cast(ChatCompletionMessageParam, e.data))
            for e in branch
            if e.type == MESSAGE
        ]

    context: list[tuple[Entry, ChatCompletionMessageParam]] = [
        (branch[0], cast(ChatCompletionMessageParam, branch[0].data)),
        (branch[1], cast(ChatCompletionMessageParam, branch[1].data)),
        (compaction, _summary_message(compaction)),
    ]

    keep = False
    for entry in branch[2:]:
        if entry.id == compaction.data.get("first_kept_id"):
            keep = True
        if entry is compaction:
            keep = True  # everything appended after the compaction survives
            continue
        if keep and entry.type == MESSAGE:
            context.append((entry, cast(ChatCompletionMessageParam, entry.data)))
        elif keep and entry.type == COMPACTION:
            context.append((entry, _summary_message(entry)))

    return context


class Session:
    """A session's entry tree."""

    def __init__(self, session_id: str, store: Store, entries: list[Entry]) -> None:
        self.id = session_id
        self.store = store
        self.entries = entries
        self._by_id = {e.id: e for e in entries}

        branch = snap(branch_of(entries, leaf_of(entries)))
        self._leaf_id = branch[-1].id if branch else None

    @classmethod
    def begin(
        cls, session_id: str, store: Store, seeds: list[ChatCompletionMessageParam]
    ) -> "Session":
        """Create a new session seeded with the system and task messages."""
        session = cls(session_id, store, [])
        for message in seeds:
            session.append_message(message)

        return session

    @classmethod
    def load(cls, session_id: str, store: Store) -> "Session":
        """Replay a saved session's entry log; raises LookupError if there is none."""
        entries = [Entry.from_dict(raw) for raw in store.load_entries(session_id)]
        return cls(session_id, store, entries)

    @property
    def leaf_id(self) -> str | None:
        """The id of the entry the next append with attach to."""
        return self._leaf_id

    def context(self) -> list[tuple[Entry, ChatCompletionMessageParam]]:
        """Build the current branch's context as (entry, message) pairs."""
        return build_context(branch_of(self.entries, self._leaf_id))

    def messages(self) -> list[ChatCompletionMessageParam]:
        """Build the current branch's messages, ready to send to the model."""
        return [message for _, message in self.context()]

    def _persist(self, entry: Entry) -> None:
        """Write one entry through the store and index it in memory."""
        self.store.append_entry(self.id, entry.to_dict())
        self.entries.append(entry)
        self._by_id[entry.id] = entry

    def append_message(
        self,
        message: ChatCompletionMessageParam,
        usage: dict[str, Any] | None = None,
    ) -> Entry:
        """Append one context message at the leaf."""
        entry = Entry(new_id(self._by_id), self._leaf_id, MESSAGE, dict(message), usage)
        self._persist(entry)
        self._leaf_id = entry.id
        return entry

    def append_compaction(
        self,
        summary: str,
        first_kept_id: str | None,
        usage: dict[str, Any] | None = None,
    ) -> Entry:
        """Record a compaction at the leaf."""
        entry = Entry(
            new_id(self._by_id),
            self._leaf_id,
            COMPACTION,
            {"summary": summary, "first_kept_id": first_kept_id},
            usage,
        )
        self._persist(entry)
        self._leaf_id = entry.id
        return entry

    def append_tangent(
        self,
        question: str,
        answer: str,
        usage: dict[str, Any] | None = None,
    ) -> Entry:
        """Attach a side Q&A at the leaf without moving it."""
        entry = Entry(
            new_id(self._by_id),
            self._leaf_id,
            TANGENT,
            {"question": question, "answer": answer},
            usage,
        )
        self._persist(entry)
        return entry

    def stats(self) -> SessionStats:
        """Fold lifetime totals over every entry, abandoned branches included.

        Iterations counts model replies (message entries with usage); compaction
        summaries and tangent answers add their tokens and cost but are not iterations."""
        stats = SessionStats()
        for entry in self.entries:
            if entry.usage is None:
                continue
            stats.tokens_used += int(entry.usage.get("total_tokens", 0))
            stats.cost_usd += float(entry.usage.get("cost_usd", 0))
            if entry.type == MESSAGE:
                stats.iterations += 1
        stats.cost_usd = round(stats.cost_usd, 6)
        return stats

    def move_to(self, target_id: str) -> str:
        """Move the leaf to an earlier entry, snapping to a valid boundary.

        Forking to a user instruction lands on its parent, so the next message
        replaces the instruction instead of stacking under it. The move is
        itself persisted as a leaf entry, so replaying the log with recover the
        same position. Returns the id where the leaf landed, which may differ
        from target_id when it was a user instruction or inside a tool call unit."""
        if target_id not in self._by_id:
            raise LookupError(target_id)
        target = self._by_id[target_id]
        if target.type == LEAF:
            raise ValueError(f"entry {target_id} is a leaf move, not a position")
        if target.type == TANGENT:
            raise ValueError(f"entry {target_id} is a tangent, not a position")

        if target.type == MESSAGE and target.data.get("role") == "user":
            target_id = (
                target.parent_id or target_id
            )  # user entries always have parents

        branch = snap(branch_of(self.entries, target_id))
        if len(branch) < 2:
            raise ValueError(f"cannot move the leaf above the task (entry {target_id})")

        landed = branch[-1].id
        move = Entry(
            new_id(self._by_id),
            self._leaf_id,
            LEAF,
            {"target_id": landed},
        )
        self._persist(move)
        self._leaf_id = landed

        return landed
