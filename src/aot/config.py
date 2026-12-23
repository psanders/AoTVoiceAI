"""Load an Autopilot-shaped agent file."""

import importlib.util
import os
from pathlib import Path
from typing import Any

import certifi
import yaml
from pydantic import BaseModel, ConfigDict


class Outcome(BaseModel):
    description: str = ""
    fields: dict[str, dict[str, Any]] = {}


class Tool(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]
    outcomes: dict[str, Outcome]
    operation: dict[str, str]

    @property
    def params(self) -> dict[str, dict]:
        return self.parameters.get("properties", {})


class Agent(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    name: str
    path: Path
    stt_model: str
    voice: str
    model: str
    temperature: float
    intent_confidence: float
    first_message: str
    goodbye_message: str
    system_prompt: str
    tools: list[Tool]

    def tool(self, name: str) -> Tool:
        return next(t for t in self.tools if t.name == name)

    def backend(self):
        """A fresh backend. Every tool here points at one Python module next to the YAML."""
        module = self.tools[0].operation["target"].split(":")[0]
        spec = importlib.util.spec_from_file_location(module, self.path.parent / f"{module}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.Backend()


def load_agent(path: str | Path) -> Agent:
    path = Path(path).resolve()
    d = yaml.safe_load(path.read_text())
    conf = d["intelligence"]["config"]
    conv, lm = conf["conversationSettings"], conf["languageModel"]
    return Agent(
        name=d["name"], path=path,
        stt_model=d["speechToText"]["config"]["model"],
        voice=d["textToSpeech"]["config"]["voice"],
        model=lm["model"], temperature=lm.get("temperature", 0.7), intent_confidence=lm.get("intentConfidence", 0.8),
        first_message=conv["firstMessage"], goodbye_message=conv["goodbyeMessage"],
        system_prompt=conv["systemPrompt"], tools=lm["tools"],
    )


def load_env() -> None:
    # Python from python.org ships without root certificates, which breaks websockets.
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    env = Path(__file__).parents[2] / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                if v:
                    os.environ.setdefault(k, v)
