
import json
import re
import uuid
from pathlib import Path
from datetime import datetime, timezone


class NOVAMemory:

    def __init__(
        self,
        memory_file="nova_memory.json",
        max_history=1000
    ):
        self.memory_file = Path(memory_file)
        self.max_history = max_history

        self.data = {
            "version": 1,
            "conversations": [],
            "memories": []
        }

        self.load()

    def load(self):
        if not self.memory_file.exists():
            return

        try:
            with self.memory_file.open(
                "r",
                encoding="utf-8"
            ) as file:
                loaded = json.load(file)

            if not isinstance(loaded, dict):
                raise ValueError("Invalid memory format.")

            self.data["version"] = loaded.get("version", 1)
            self.data["conversations"] = loaded.get(
                "conversations", []
            )
            self.data["memories"] = loaded.get(
                "memories", []
            )

        except (json.JSONDecodeError, OSError, ValueError) as error:
            raise RuntimeError(
                f"Could not load NOVA memory: {error}"
            ) from error

    def save(self):
        self.memory_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary_file = self.memory_file.with_suffix(
            self.memory_file.suffix + ".tmp"
        )

        with temporary_file.open(
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                self.data,
                file,
                ensure_ascii=False,
                indent=2
            )

        temporary_file.replace(self.memory_file)

    @staticmethod
    def timestamp():
        return datetime.now(
            timezone.utc
        ).isoformat()

    def add_message(self, role, content):
        if role not in ("user", "assistant"):
            raise ValueError("Invalid message role.")

        if not isinstance(content, str) or not content.strip():
            return

        conversation = {
            "id": str(uuid.uuid4()),
            "role": role,
            "content": content.strip(),
            "timestamp": self.timestamp()
        }

        self.data["conversations"].append(conversation)

        # Keep recent conversation history
        self.data["conversations"] = (
            self.data["conversations"][-self.max_history:]
        )

        self.save()

    def get_history(self, limit=20):
        if limit < 1:
            return []

        return self.data["conversations"][-limit:]

    def get_context(self, limit=10):
        history = self.get_history(limit)

        return "\n".join(
            f"{item['role'].capitalize()}: {item['content']}"
            for item in history
        )

    def add_memory(self, content, category="general"):
        content = content.strip()

        if not content:
            return None

        memory = {
            "id": str(uuid.uuid4()),
            "content": content,
            "category": category,
            "created_at": self.timestamp()
        }

        self.data["memories"].append(memory)
        self.save()

        return memory["id"]

    def search_memory(self, query):
        query_words = set(
            re.findall(r"\w+", query.lower())
        )

        if not query_words:
            return []

        results = []

        for memory in self.data["memories"]:
            content_words = set(
                re.findall(
                    r"\w+",
                    memory["content"].lower()
                )
            )

            score = len(query_words & content_words)

            if score > 0:
                results.append((score, memory))

        results.sort(
            key=lambda item: item[0],
            reverse=True
        )

        return [
            memory for score, memory in results
        ]

    def delete_memory(self, memory_id):
        old_count = len(self.data["memories"])

        self.data["memories"] = [
            memory
            for memory in self.data["memories"]
            if memory["id"] != memory_id
        ]

        deleted = len(self.data["memories"]) < old_count

        if deleted:
            self.save()

        return deleted

    def clear_history(self):
        self.data["conversations"] = []
        self.save()

    def clear_all_memories(self):
        self.data["memories"] = []
        self.save()


if __name__ == "__main__":

    memory = NOVAMemory()

    print("\nNOVA ZERO MEMORY SYSTEM")
    print("=" * 40)

    while True:
        print("\n1. Add conversation")
        print("2. Show recent history")
        print("3. Save long-term memory")
        print("4. Search memory")
        print("5. Clear conversation history")
        print("6. Exit")

        choice = input("\nSelect: ").strip()

        if choice == "1":
            role = input("Role (user/assistant): ").strip()
            content = input("Message: ")

            try:
                memory.add_message(role, content)
                print("Conversation saved.")
            except ValueError as error:
                print(error)

        elif choice == "2":
            for item in memory.get_history(20):
                print(
                    f"\n{item['role']}: {item['content']}"
                )

        elif choice == "3":
            content = input("Memory: ")
            category = input("Category: ").strip() or "general"

            memory_id = memory.add_memory(
                content,
                category
            )

            print("Memory saved:", memory_id)

        elif choice == "4":
            query = input("Search: ")

            results = memory.search_memory(query)

            if not results:
                print("No matching memories.")

            for item in results:
                print(
                    f"\n[{item['category']}] "
                    f"{item['content']}"
                )
                print("ID:", item["id"])

        elif choice == "5":
            confirm = input(
                "Clear conversation history? (yes/no): "
            )

            if confirm.lower() == "yes":
                memory.clear_history()
                print("History cleared.")

        elif choice == "6":
            print("NOVA Memory closed.")
            break

        else:
            print("Invalid option.")
