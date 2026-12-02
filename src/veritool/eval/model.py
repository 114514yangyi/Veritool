"""Local model wrapper for evaluation.

Kept separate from the training stack on purpose: the eval harness must be able to run the
base model, a LoRA adapter and a merged checkpoint through the exact same code path, so a
difference in score cannot come from a difference in prompt rendering.
"""

from __future__ import annotations

import json
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .bfcl import Case

FALLBACK_SYSTEM = "You are a function-calling assistant. Reply with a single JSON object describing the call."


class LocalChatModel:
    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        max_new_tokens: int = 256,
        adapter_path: str | None = None,
    ) -> None:
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=dtype, device_map={"": device}, trust_remote_code=True
        )
        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()
        self._supports_tools = "tools" in (self.tokenizer.chat_template or "")

    def render(self, case: Case) -> str:
        return self.render_raw(case.user_message, case.tools)

    def render_raw(self, user_message: str, tools: list[dict[str, Any]]) -> str:
        messages = [{"role": "user", "content": user_message}]
        if self._supports_tools:
            return self.tokenizer.apply_chat_template(
                messages,
                tools=tools,
                add_generation_prompt=True,
                tokenize=False,
            )
        tools_blob = json.dumps(tools, ensure_ascii=False)
        messages = [
            {"role": "system", "content": FALLBACK_SYSTEM + "\nAvailable tools:\n" + tools_blob},
            {"role": "user", "content": user_message},
        ]
        return self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    @torch.inference_mode()
    def generate(self, prompts: list[str]) -> list[str]:
        batch = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=4096)
        batch = {k: v.to(self.device) for k, v in batch.items()}
        output = self.model.generate(
            **batch,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        generated = output[:, batch["input_ids"].shape[1]:]
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)

    def metadata(self) -> dict[str, Any]:
        return {
            "model_path": self.model_path,
            "adapter_path": self.adapter_path,
            "device": self.device,
            "max_new_tokens": self.max_new_tokens,
            "chat_template_has_tools": self._supports_tools,
            "dtype": str(self.model.dtype),
        }
