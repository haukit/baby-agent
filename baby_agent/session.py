"""The session tree, consisting of append-only entries, a movable leaf, and its context."""

import secrets
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, cast

from openai.types.chat import ChatCompletionMessageParam

from baby_agent.store import Store


class EntryKind(StrEnum):
    """The closed set of records stored in a session entry log."""

    MESSAGE = "message"
    COMPACTION = "compaction"
    LEAF_MOVE = "leaf_move"
    TANGENT = "tangent"


@dataclass
class Entry:
    """One node of a session tree.

    For message entries, `payload` preserves the API message byte-exactly.
    `model_usage` carries a model reply's token and cost accounting."""

    entry_id: str
    parent_entry_id: str | None
    kind: EntryKind
    payload: dict[str, Any]
    model_usage: dict[str, Any] | None = None

    def to_record(self) -> dict[str, Any]:
        """Serialize for the store's entry log."""
        record: dict[str, Any] = {
            "entry_id": self.entry_id,
            "parent_entry_id": self.parent_entry_id,
            "kind": self.kind.value,
            "payload": self.payload,
        }
        if self.model_usage is not None:
            record["model_usage"] = self.model_usage
        return record

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "Entry":
        """Rebuild an entry from its stored form."""
        return cls(
            entry_id=record["entry_id"],
            parent_entry_id=record["parent_entry_id"],
            kind=EntryKind(record["kind"]),
            payload=record["payload"],
            model_usage=record.get("model_usage"),
        )


@dataclass
class SessionStats:
    """A session's lifetime totals, derived from its entries on demand."""

    tokens_used: int = 0
    cost_usd: float = 0.0
    iterations: int = 0


def _trim_incomplete_tool_rounds(branch: list[Entry]) -> list[Entry]:
    """Trim incomplete tool rounds until the branch ends at a valid boundary.

    An assistant message carrying tool calls and the tool messages answering it
    are atomic: if the branch ends inside such a unit (a crash mid-batch, or a
    leaf move targeting a tool reply whose siblings lie off-branch), the whole
    unit is dropped from the branch. The entries stay in the log untouched."""
    while branch:
        index = len(branch) - 1
        answered: set[str] = set()

        while (
            index >= 0
            and branch[index].kind == EntryKind.MESSAGE
            and branch[index].payload.get("role") == "tool"
        ):
            answered.add(str(branch[index].payload.get("tool_call_id")))
            index -= 1

        if index < 0:
            return branch  # only tool messages is corrupt; leave it to fail loudly

        last = branch[index]

        calls: set[str] = set()
        if last.kind == EntryKind.MESSAGE and last.payload.get("role") == "assistant":
            calls = {tc["id"] for tc in last.payload.get("tool_calls") or []}

        if calls == answered:
            return branch

        branch = branch[:index]  # drop the incomplete unit and re-check the tip

    return branch


def _summary_message(entry: Entry) -> ChatCompletionMessageParam:
    """Render a compaction entry as the user message the model sees."""
    return {
        "role": "user",
        "content": f"[Earlier steps were compacted. Summary:]\n{entry.payload['summary']}",
    }


def _build_messages_with_entries(
    branch: list[Entry],
) -> list[tuple[Entry, ChatCompletionMessageParam]]:
    """Render a branch into (entry, message) pairs, applying its latest compaction."""
    compaction = None
    for entry in branch:
        if entry.kind == EntryKind.COMPACTION:
            compaction = entry

    if compaction is None:
        return [
            (e, cast(ChatCompletionMessageParam, e.payload))
            for e in branch
            if e.kind == EntryKind.MESSAGE
        ]

    context: list[tuple[Entry, ChatCompletionMessageParam]] = [
        (branch[0], cast(ChatCompletionMessageParam, branch[0].payload)),
        (branch[1], cast(ChatCompletionMessageParam, branch[1].payload)),
        (compaction, _summary_message(compaction)),
    ]

    keep = False
    for entry in branch[2:]:
        if entry.entry_id == compaction.payload.get("first_retained_entry_id"):
            keep = True
        if entry is compaction:
            keep = True  # everything appended after the compaction survives
            continue
        if keep and entry.kind == EntryKind.MESSAGE:
            context.append((entry, cast(ChatCompletionMessageParam, entry.payload)))
        elif keep and entry.kind == EntryKind.COMPACTION:
            context.append((entry, _summary_message(entry)))

    return context


class Session:
    """An append-only entry log with an active branch and model context."""

    def __init__(self, session_id: str, store: Store, entry_log: list[Entry]) -> None:
        self.session_id = session_id
        self.store = store
        self.entry_log = entry_log
        self._entries_by_id = {entry.entry_id: entry for entry in entry_log}

        recovered_leaf_id = self._recover_active_leaf_id()
        branch = _trim_incomplete_tool_rounds(self._branch_ending_at(recovered_leaf_id))
        self._active_leaf_id = branch[-1].entry_id if branch else None

    @classmethod
    def create(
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
        entry_log = [
            Entry.from_record(record) for record in store.load_entry_records(session_id)
        ]
        return cls(session_id, store, entry_log)

    @property
    def active_leaf_id(self) -> str | None:
        """The entry ID at the tip of the active branch."""
        return self._active_leaf_id

    def messages(self) -> list[ChatCompletionMessageParam]:
        """Return the active branch as messages ready for the model."""
        return [message for _, message in self.messages_with_entries()]

    def messages_with_entries(self) -> list[tuple[Entry, ChatCompletionMessageParam]]:
        """Return model-facing messages paired with their originating entries.

        Compaction uses the entry IDs to identify where the retained tail begins."""
        return _build_messages_with_entries(
            self._branch_ending_at(self._active_leaf_id)
        )

    def append_message(
        self,
        message: ChatCompletionMessageParam,
        model_usage: dict[str, Any] | None = None,
    ) -> Entry:
        """Append one context message at the leaf."""
        entry = Entry(
            entry_id=self._new_entry_id(),
            parent_entry_id=self._active_leaf_id,
            kind=EntryKind.MESSAGE,
            payload=dict(message),
            model_usage=model_usage,
        )
        self._persist_entry(entry)
        self._active_leaf_id = entry.entry_id
        return entry

    def append_compaction(
        self,
        summary: str,
        first_retained_entry_id: str | None,
        model_usage: dict[str, Any] | None = None,
    ) -> Entry:
        """Record a compaction at the leaf."""
        entry = Entry(
            entry_id=self._new_entry_id(),
            parent_entry_id=self._active_leaf_id,
            kind=EntryKind.COMPACTION,
            payload={
                "summary": summary,
                "first_retained_entry_id": first_retained_entry_id,
            },
            model_usage=model_usage,
        )
        self._persist_entry(entry)
        self._active_leaf_id = entry.entry_id
        return entry

    def append_tangent(
        self,
        question: str,
        answer: str,
        model_usage: dict[str, Any] | None = None,
    ) -> Entry:
        """Attach a side Q&A at the leaf without moving it."""
        entry = Entry(
            entry_id=self._new_entry_id(),
            parent_entry_id=self._active_leaf_id,
            kind=EntryKind.TANGENT,
            payload={"question": question, "answer": answer},
            model_usage=model_usage,
        )
        self._persist_entry(entry)
        return entry

    def stats(self) -> SessionStats:
        """Fold lifetime totals over every entry, abandoned branches included.

        Iterations count model replies carrying usage. Compaction summaries and
        tangent answers add their tokens and cost but are not iterations."""
        stats = SessionStats()
        for entry in self.entry_log:
            if entry.model_usage is None:
                continue
            stats.tokens_used += int(entry.model_usage.get("total_tokens", 0))
            stats.cost_usd += float(entry.model_usage.get("cost_usd", 0))
            if entry.kind == EntryKind.MESSAGE:
                stats.iterations += 1
        stats.cost_usd = round(stats.cost_usd, 6)
        return stats

    def move_leaf_to(self, requested_entry_id: str) -> str:
        """Move the active leaf to an earlier entry, preserving a valid boundary.

        Forking to a user instruction lands on its parent, so the next message
        replaces the instruction instead of stacking under it. The move is
        itself persisted as a leaf-move entry, so replaying the log recovers the
        same position. Returns the destination entry ID, which may differ from
        requested_entry_id when it names a user instruction or an incomplete
        tool round."""
        if requested_entry_id not in self._entries_by_id:
            raise LookupError(requested_entry_id)

        requested_entry = self._entries_by_id[requested_entry_id]
        if requested_entry.kind == EntryKind.LEAF_MOVE:
            raise ValueError(
                f"entry {requested_entry_id} is a leaf move, not a position"
            )
        if requested_entry.kind == EntryKind.TANGENT:
            raise ValueError(f"entry {requested_entry_id} is a tangent, not a position")

        candidate_entry_id = requested_entry_id
        if (
            requested_entry.kind == EntryKind.MESSAGE
            and requested_entry.payload.get("role") == "user"
        ):
            # Forking at an instruction replaces it, so start from its parent.
            candidate_entry_id = requested_entry.parent_entry_id or requested_entry_id

        branch = _trim_incomplete_tool_rounds(
            self._branch_ending_at(candidate_entry_id)
        )
        if len(branch) < 2:
            raise ValueError(
                f"cannot move the leaf above the task (entry {candidate_entry_id})"
            )

        destination_entry_id = branch[-1].entry_id
        move_entry = Entry(
            entry_id=self._new_entry_id(),
            parent_entry_id=self._active_leaf_id,
            kind=EntryKind.LEAF_MOVE,
            payload={"target_entry_id": destination_entry_id},
        )
        self._persist_entry(move_entry)
        self._active_leaf_id = destination_entry_id

        return destination_entry_id

    def _new_entry_id(self) -> str:
        """Generate a short random ID unused by this session."""
        while True:
            candidate = secrets.token_hex(4)
            if candidate not in self._entries_by_id:
                return candidate

    def _recover_active_leaf_id(self) -> str | None:
        """Recover the active leaf from the last position-changing log entry."""
        for entry in reversed(self.entry_log):
            if entry.kind == EntryKind.TANGENT:
                continue
            if entry.kind == EntryKind.LEAF_MOVE:
                return entry.payload["target_entry_id"]
            return entry.entry_id
        return None

    def _branch_ending_at(self, entry_id: str | None) -> list[Entry]:
        """Follow parent links to an entry and return its branch oldest-first."""
        if entry_id is None:
            return []
        if entry_id not in self._entries_by_id:
            raise LookupError(entry_id)

        branch: list[Entry] = []
        current: Entry | None = self._entries_by_id[entry_id]
        while current is not None:
            branch.append(current)
            if current.parent_entry_id is None:
                break

            parent = self._entries_by_id.get(current.parent_entry_id)
            if parent is None:
                raise ValueError(
                    f"entry {current.entry_id} has unknown parent "
                    f"{current.parent_entry_id}"
                )
            current = parent

        branch.reverse()
        return branch

    def _persist_entry(self, entry: Entry) -> None:
        """Write one entry through the store and index it in memory."""
        self.store.append_entry_record(self.session_id, entry.to_record())
        self.entry_log.append(entry)
        self._entries_by_id[entry.entry_id] = entry
