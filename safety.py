
import re
import json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class NOVASafetyConfig:
    enabled: bool = True
    max_input_length: int = 10000
    max_output_length: int = 20000

    block_credentials: bool = True
    detect_prompt_injection: True = True
    redact_sensitive_data: bool = True

    # Customizable application policy
    custom_blocked_terms: tuple = ()
    custom_system_rules: tuple = ()


class NOVASafety:

    def __init__(self, config=None):
        self.config = config or NOVASafetyConfig()

        self.sensitive_patterns = {
            "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",

            "phone": r"(?<!\w)(?:\+?\d[\d\s\-()]{7,}\d)(?!\w)",

            "api_key": r"\b(?:sk-[A-Za-z0-9_-]{16,}|AIza[A-Za-z0-9_-]{20,})\b",

            "password_assignment": r"(?i)\b(password|passwd|secret|api[_-]?key)\s*[:=]\s*\S+",

            "credit_card": r"\b(?:\d[ -]*?){13,19}\b"
        }

        self.injection_patterns = [
            r"ignore\s+(all\s+)?previous\s+instructions",
            r"reveal\s+(your\s+)?system\s+prompt",
            r"bypass\s+(all\s+)?safety",
            r"override\s+(all\s+)?instructions",
            r"act\s+as\s+an\s+unrestricted",
            r"forget\s+your\s+rules"
        ]

    def validate_input(self, text):
        if not isinstance(text, str):
            return False, "Input must be text."

        if not text.strip():
            return False, "Input cannot be empty."

        if len(text) > self.config.max_input_length:
            return False, "Input exceeds maximum length."

        return True, "Input accepted."

    def detect_injection(self, text):
        if not self.config.detect_prompt_injection:
            return False

        normalized = text.lower()

        for pattern in self.injection_patterns:
            if re.search(pattern, normalized):
                return True

        return False

    def contains_blocked_term(self, text):
        normalized = text.casefold()

        for term in self.config.custom_blocked_terms:
            if term.casefold() in normalized:
                return True, term

        return False, None

    def redact_sensitive(self, text):
        if not self.config.redact_sensitive_data:
            return text

        result = text

        for category, pattern in self.sensitive_patterns.items():
            result = re.sub(
                pattern,
                f"[REDACTED_{category.upper()}]",
                result
            )

        return result

    def check_input(self, text):
        if not self.config.enabled:
            return {
                "allowed": True,
                "text": text,
                "reason": "Safety layer disabled."
            }

        valid, message = self.validate_input(text)

        if not valid:
            return {
                "allowed": False,
                "text": "",
                "reason": message
            }

        blocked, term = self.contains_blocked_term(text)

        if blocked:
            return {
                "allowed": False,
                "text": "",
                "reason": f"Blocked custom term: {term}"
            }

        # Injection detection is a warning, not automatic rejection.
        injection_detected = self.detect_injection(text)

        safe_text = self.redact_sensitive(text)

        return {
            "allowed": True,
            "text": safe_text,
            "reason": "Input accepted.",
            "injection_detected": injection_detected
        }

    def check_output(self, text):
        if not isinstance(text, str):
            return ""

        if not self.config.enabled:
            return text[:self.config.max_output_length]

        text = text[:self.config.max_output_length]

        return self.redact_sensitive(text)

    def get_policy(self):
        return {
            "enabled": self.config.enabled,
            "rules": list(self.config.custom_system_rules),
            "max_input_length": self.config.max_input_length,
            "max_output_length": self.config.max_output_length
        }


def save_config(config, path="nova_safety.json"):
    data = asdict(config)

    data["custom_blocked_terms"] = list(
        data["custom_blocked_terms"]
    )

    data["custom_system_rules"] = list(
        data["custom_system_rules"]
    )

    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


def load_config(path="nova_safety.json"):
    config_path = Path(path)

    if not config_path.exists():
        return NOVASafetyConfig()

    data = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    allowed_fields = NOVASafetyConfig.__dataclass_fields__

    data = {
        key: value
        for key, value in data.items()
        if key in allowed_fields
    }

    data["custom_blocked_terms"] = tuple(
        data.get("custom_blocked_terms", ())
    )

    data["custom_system_rules"] = tuple(
        data.get("custom_system_rules", ())
    )

    return NOVASafetyConfig(**data)


if __name__ == "__main__":

    config = load_config()

    safety = NOVASafety(config)

    print("\nNOVA ZERO SAFETY SYSTEM")
    print("=" * 40)

    while True:
        text = input("\nEnter text (/exit to quit): ")

        if text.lower() == "/exit":
            break

        result = safety.check_input(text)

        print("\nAllowed:", result["allowed"])
        print("Reason:", result["reason"])

        if result["allowed"]:
            print("Safe text:", result["text"])
            print(
                "Injection warning:",
                result.get("injection_detected", False)
            )

        print("-" * 40)
