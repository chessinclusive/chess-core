"""
Unified AI Client for multiple providers.

Supports:
- Azure OpenAI (GPT models)
- Azure AI Foundry (Claude, DeepSeek, Grok, Kimi, Mistral)
- Google Gemini
- Anthropic Claude (direct API)

Usage:
    from ai import get_model, get_predictor_models

    # List all configured models from models.json
    models = get_predictor_models()
    print(models)  # ['azure:gpt-5.3-chat', 'deepseek:DeepSeek-V3.1', ...]

    # Get a model by identifier
    model = get_model("azure:gpt-5.3-chat")

    # Generate response
    response = model.generate(
        prompt="What is the best move?",
        system_prompt="You are a chess expert.",
        max_tokens=512
    )

Configuration:
    models.json - Configure available models (see evals/models.json)
    .env - Configure API keys for providers
"""

import os
import json
import base64
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path

from dotenv import load_dotenv


# Load environment variables
_env_path = Path(__file__).parent.parent / ".env"
load_dotenv(_env_path)


# =============================================================================
# Model Configuration from Environment
# =============================================================================

@dataclass
class ModelConfig:
    """Configuration for a model."""
    identifier: str  # e.g., "azure:gpt-5.3-chat"
    provider: str    # e.g., "azure"
    model_name: str  # e.g., "gpt-5.3-chat"
    display_name: str = ""  # Optional friendly name
    is_available: bool = True
    error_message: str = ""


# Provider to required environment variables mapping
# Each entry can be a list (all required) or a list of lists (any set sufficient)
PROVIDER_ENV_REQUIREMENTS = {
    # Azure OpenAI (GPT models)
    "azure": ["AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"],
    "azure-openai": ["AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"],

    # Azure AI Foundry (Claude via AnthropicFoundry)
    "azure-claude": ["AZURE_ANTHROPIC_API_KEY", "AZURE_ANTHROPIC_ENDPOINT"],

    # Azure AI Foundry models - can use either AI Foundry OR Azure OpenAI credentials
    "azure-foundry": [["AZURE_AI_FOUNDRY_API_KEY", "AZURE_AI_FOUNDRY_ENDPOINT"],
                      ["AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"]],
    "deepseek": [["AZURE_AI_FOUNDRY_API_KEY", "AZURE_AI_FOUNDRY_ENDPOINT"],
                 ["AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"]],
    "grok": [["AZURE_AI_FOUNDRY_API_KEY", "AZURE_AI_FOUNDRY_ENDPOINT"],
             ["AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"]],
    "kimi": [["AZURE_AI_FOUNDRY_API_KEY", "AZURE_AI_FOUNDRY_ENDPOINT"],
             ["AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"]],
    "mistral": [["AZURE_AI_FOUNDRY_API_KEY", "AZURE_AI_FOUNDRY_ENDPOINT"],
                ["AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"]],

    # Google Gemini (via Vertex AI - uses service account credentials)
    "gemini": [],  # Uses GOOGLE_APPLICATION_CREDENTIALS or default path
    "google": [],

    # Anthropic (direct API)
    "anthropic": ["ANTHROPIC_API_KEY"],
    "claude": ["ANTHROPIC_API_KEY"],
}


# Path to models configuration file
MODELS_CONFIG_PATH = Path(__file__).parent / "models.json"


def _parse_model_identifier(identifier: str) -> tuple[str, str]:
    """Parse a model identifier into provider and model name."""
    if ":" not in identifier:
        raise ValueError(f"Invalid model identifier: {identifier}. Expected format: 'provider:model_name'")
    provider, model_name = identifier.split(":", 1)
    return provider.lower(), model_name


def _check_provider_credentials(provider: str) -> tuple[bool, str]:
    """Check if required credentials for a provider are available.

    Supports two formats:
    - Simple list: ["VAR1", "VAR2"] - all variables required
    - Alternative sets: [["VAR1", "VAR2"], ["VAR3", "VAR4"]] - any complete set sufficient
    """
    required = PROVIDER_ENV_REQUIREMENTS.get(provider, [])

    if not required:
        return True, ""

    # Check if it's a list of alternative sets (list of lists)
    if required and isinstance(required[0], list):
        # Try each alternative set
        for alt_set in required:
            missing = [var for var in alt_set if not os.environ.get(var)]
            if not missing:
                return True, ""  # Found a complete set
        # No complete set found - report first set as example
        missing = [var for var in required[0] if not os.environ.get(var)]
        return False, f"Missing: {', '.join(missing)}"
    else:
        # Simple list - all required
        missing = [var for var in required if not os.environ.get(var)]
        if missing:
            return False, f"Missing: {', '.join(missing)}"
        return True, ""


def _load_models_json() -> dict:
    """Load models configuration from JSON file."""
    if not MODELS_CONFIG_PATH.exists():
        return {"predictor_models": [], "judge_models": []}

    with open(MODELS_CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_model_configs(model_type: str = "predictor_models") -> list[ModelConfig]:
    """
    Load model configurations from models.json file.

    Args:
        model_type: Either "predictor_models" or "judge_models"

    Returns:
        List of ModelConfig objects
    """
    data = _load_models_json()
    models = data.get(model_type, [])

    configs = []
    for model in models:
        identifier = model.get("id", "")
        if not identifier:
            continue

        # Skip disabled models
        if not model.get("enabled", True):
            continue

        try:
            provider, model_name = _parse_model_identifier(identifier)
            is_available, error_msg = _check_provider_credentials(provider)

            configs.append(ModelConfig(
                identifier=identifier,
                provider=provider,
                model_name=model_name,
                display_name=model.get("name", f"{provider.upper()}: {model_name}"),
                is_available=is_available,
                error_message=error_msg
            ))
        except ValueError as e:
            configs.append(ModelConfig(
                identifier=identifier,
                provider="unknown",
                model_name=identifier,
                display_name=model.get("name", identifier),
                is_available=False,
                error_message=str(e)
            ))

    return configs


def list_available_models(model_type: str = "predictor_models") -> list[str]:
    """
    List all available model identifiers from models.json.

    Only returns models that are enabled and have the required credentials configured.

    Args:
        model_type: Either "predictor_models" or "judge_models"

    Returns:
        List of model identifiers that are ready to use
    """
    configs = load_model_configs(model_type)
    return [c.identifier for c in configs if c.is_available]


def list_all_configured_models(model_type: str = "predictor_models") -> list[ModelConfig]:
    """
    List all configured models with their availability status.

    Args:
        model_type: Either "predictor_models" or "judge_models"

    Returns:
        List of ModelConfig objects with availability info
    """
    return load_model_configs(model_type)


def get_predictor_models() -> list[str]:
    """Get list of available predictor models from models.json."""
    return list_available_models("predictor_models")


def get_judge_models() -> list[str]:
    """Get list of available judge models from models.json."""
    return list_available_models("judge_models")


@dataclass
class GenerationConfig:
    """Configuration for text generation."""
    max_tokens: int = 1024
    temperature: Optional[float] = None  # None means use model default
    top_p: Optional[float] = None
    stop_sequences: Optional[list[str]] = None


@dataclass
class GenerationResponse:
    """Response from text generation."""
    text: str
    model: str
    provider: str
    usage: Optional[dict] = None
    raw_response: Optional[object] = None


class AIModel(ABC):
    """Abstract base class for AI models."""

    def __init__(self, model_name: str, provider: str):
        self.model_name = model_name
        self.provider = provider

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        config: Optional[GenerationConfig] = None,
        image_base64: Optional[str] = None
    ) -> GenerationResponse:
        """Generate a response from the model."""
        pass

    def __repr__(self):
        return f"{self.provider}:{self.model_name}"


# =============================================================================
# Azure OpenAI (GPT models)
# =============================================================================

class AzureOpenAIModel(AIModel):
    """Azure OpenAI GPT models."""

    def __init__(self, model_name: str):
        super().__init__(model_name, "azure-openai")
        from openai import AzureOpenAI

        self.client = AzureOpenAI(
            api_key=os.environ.get("AZURE_OPENAI_API_KEY"),
            api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
            azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT"),
        )

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        config: Optional[GenerationConfig] = None,
        image_base64: Optional[str] = None
    ) -> GenerationResponse:
        config = config or GenerationConfig()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        if image_base64:
            messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_base64}",
                            "detail": "high"
                        }
                    }
                ]
            })
        else:
            messages.append({"role": "user", "content": prompt})

        kwargs = {
            "model": self.model_name,
            "messages": messages,
            "max_completion_tokens": config.max_tokens,
        }

        # Note: Some Azure OpenAI models (like GPT-5.3) don't support temperature
        if config.temperature is not None:
            kwargs["temperature"] = config.temperature
        if config.top_p is not None:
            kwargs["top_p"] = config.top_p
        if config.stop_sequences:
            kwargs["stop"] = config.stop_sequences

        response = self.client.chat.completions.create(**kwargs)

        return GenerationResponse(
            text=response.choices[0].message.content.strip(),
            model=self.model_name,
            provider=self.provider,
            usage={
                "prompt_tokens": response.usage.prompt_tokens if response.usage else None,
                "completion_tokens": response.usage.completion_tokens if response.usage else None,
                "total_tokens": response.usage.total_tokens if response.usage else None,
            },
            raw_response=response
        )


# =============================================================================
# Azure AI Foundry (Claude models via Anthropic client with custom base_url)
# =============================================================================

class AzureClaudeModel(AIModel):
    """Claude models via Azure AI Foundry using Anthropic client with custom base_url."""

    def __init__(self, model_name: str):
        super().__init__(model_name, "azure-claude")
        from anthropic import Anthropic

        endpoint = os.environ.get("AZURE_ANTHROPIC_ENDPOINT")
        api_key = os.environ.get("AZURE_ANTHROPIC_API_KEY")

        if not endpoint or not api_key:
            raise ValueError(
                "AZURE_ANTHROPIC_ENDPOINT and AZURE_ANTHROPIC_API_KEY must be set for Azure Claude models. "
                "Example: AZURE_ANTHROPIC_ENDPOINT=https://your-resource.services.ai.azure.com/anthropic/"
            )

        self.client = Anthropic(
            api_key=api_key,
            base_url=endpoint
        )

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        config: Optional[GenerationConfig] = None,
        image_base64: Optional[str] = None
    ) -> GenerationResponse:
        config = config or GenerationConfig()

        messages = []

        if image_base64:
            messages.append({
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": image_base64
                        }
                    },
                    {"type": "text", "text": prompt}
                ]
            })
        else:
            messages.append({"role": "user", "content": prompt})

        kwargs = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": config.max_tokens,
        }

        if system_prompt:
            kwargs["system"] = system_prompt
        if config.temperature is not None:
            kwargs["temperature"] = config.temperature
        if config.top_p is not None:
            kwargs["top_p"] = config.top_p
        if config.stop_sequences:
            kwargs["stop_sequences"] = config.stop_sequences

        response = self.client.messages.create(**kwargs)

        return GenerationResponse(
            text=response.content[0].text.strip() if response.content else "",
            model=self.model_name,
            provider=self.provider,
            usage={
                "prompt_tokens": response.usage.input_tokens if response.usage else None,
                "completion_tokens": response.usage.output_tokens if response.usage else None,
                "total_tokens": (
                    response.usage.input_tokens + response.usage.output_tokens
                    if response.usage else None
                ),
            },
            raw_response=response
        )


# =============================================================================
# Azure AI Foundry (DeepSeek, Grok, Kimi, Mistral, etc. via OpenAI client)
# =============================================================================

class AzureAIFoundryModel(AIModel):
    """Models via Azure AI Foundry using OpenAI-compatible client.

    Supports: DeepSeek, Grok, Kimi, Ministral, Mistral, and other models
    hosted on Azure AI Foundry with OpenAI-compatible API.
    """

    def __init__(self, model_name: str):
        super().__init__(model_name, "azure-foundry")
        from openai import AzureOpenAI, OpenAI

        # Try Azure AI Foundry credentials first, fall back to Azure OpenAI
        endpoint = os.environ.get("AZURE_AI_FOUNDRY_ENDPOINT")
        api_key = os.environ.get("AZURE_AI_FOUNDRY_API_KEY")

        if endpoint and api_key:
            # Use OpenAI client with custom base_url for AI Foundry
            self.client = OpenAI(
                base_url=endpoint,
                api_key=api_key
            )
        else:
            # Fall back to Azure OpenAI credentials
            endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
            api_key = os.environ.get("AZURE_OPENAI_API_KEY")
            api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")

            if not endpoint or not api_key:
                raise ValueError(
                    "Either AZURE_AI_FOUNDRY_* or AZURE_OPENAI_* credentials must be set."
                )

            # Use AzureOpenAI client
            self.client = AzureOpenAI(
                api_key=api_key,
                api_version=api_version,
                azure_endpoint=endpoint
            )

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        config: Optional[GenerationConfig] = None,
        image_base64: Optional[str] = None
    ) -> GenerationResponse:
        config = config or GenerationConfig()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        if image_base64:
            messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_base64}",
                            "detail": "high"
                        }
                    }
                ]
            })
        else:
            messages.append({"role": "user", "content": prompt})

        kwargs = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": config.max_tokens,
        }

        if config.temperature is not None:
            kwargs["temperature"] = config.temperature
        if config.top_p is not None:
            kwargs["top_p"] = config.top_p
        if config.stop_sequences:
            kwargs["stop"] = config.stop_sequences

        response = self.client.chat.completions.create(**kwargs)

        return GenerationResponse(
            text=response.choices[0].message.content.strip(),
            model=self.model_name,
            provider=self.provider,
            usage={
                "prompt_tokens": response.usage.prompt_tokens if response.usage else None,
                "completion_tokens": response.usage.completion_tokens if response.usage else None,
                "total_tokens": response.usage.total_tokens if response.usage else None,
            },
            raw_response=response
        )


# =============================================================================
# Google Gemini (via Vertex AI)
# =============================================================================

class GeminiModel(AIModel):
    """Google Gemini models via Vertex AI."""

    def __init__(self, model_name: str):
        super().__init__(model_name, "gemini")
        from google import genai
        from google.genai import types

        # Set credentials path
        credentials_path = os.environ.get(
            "GOOGLE_APPLICATION_CREDENTIALS",
            "/Users/rooster-snake/Documents/kaurai/myaistory/brain/experimental/plasma-galaxy-457000-a7-a7277e0230c2.json"
        )
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = credentials_path

        # Get project and location from env or use defaults
        project = os.environ.get("GOOGLE_CLOUD_PROJECT", "plasma-galaxy-457000-a7")
        location = os.environ.get("GOOGLE_CLOUD_LOCATION", "global")

        self.client = genai.Client(
            vertexai=True,
            project=project,
            location=location
        )
        self.types = types

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        config: Optional[GenerationConfig] = None,
        image_base64: Optional[str] = None
    ) -> GenerationResponse:
        config = config or GenerationConfig()

        # Build content with optional system prompt
        if system_prompt:
            full_prompt = f"System: {system_prompt}\n\nUser: {prompt}"
        else:
            full_prompt = prompt

        # Build generation config
        gen_config_kwargs = {
            "response_modalities": ["TEXT"]
        }
        if config.max_tokens:
            gen_config_kwargs["max_output_tokens"] = config.max_tokens
        if config.temperature is not None:
            gen_config_kwargs["temperature"] = config.temperature
        if config.top_p is not None:
            gen_config_kwargs["top_p"] = config.top_p
        if config.stop_sequences:
            gen_config_kwargs["stop_sequences"] = config.stop_sequences

        # Build contents
        if image_base64:
            import base64 as b64
            contents = [
                self.types.Part.from_bytes(
                    data=b64.b64decode(image_base64),
                    mime_type="image/png"
                ),
                full_prompt
            ]
        else:
            contents = full_prompt

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=self.types.GenerateContentConfig(**gen_config_kwargs)
        )

        # Extract text from response
        response_text = ""
        if response.candidates and len(response.candidates) > 0:
            candidate = response.candidates[0]
            if candidate.content and candidate.content.parts:
                response_text = "".join(
                    part.text for part in candidate.content.parts if hasattr(part, 'text')
                )

        # Extract usage if available
        usage = None
        if hasattr(response, 'usage_metadata') and response.usage_metadata:
            usage = {
                "prompt_tokens": getattr(response.usage_metadata, 'prompt_token_count', None),
                "completion_tokens": getattr(response.usage_metadata, 'candidates_token_count', None),
                "total_tokens": getattr(response.usage_metadata, 'total_token_count', None),
            }

        return GenerationResponse(
            text=response_text.strip(),
            model=self.model_name,
            provider=self.provider,
            usage=usage,
            raw_response=response
        )


# =============================================================================
# Anthropic Claude (Direct API)
# =============================================================================

class AnthropicModel(AIModel):
    """Anthropic Claude models (direct API)."""

    def __init__(self, model_name: str):
        super().__init__(model_name, "anthropic")
        from anthropic import Anthropic

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY must be set for Anthropic models")

        self.client = Anthropic(api_key=api_key)

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        config: Optional[GenerationConfig] = None,
        image_base64: Optional[str] = None
    ) -> GenerationResponse:
        config = config or GenerationConfig()

        messages = []

        if image_base64:
            messages.append({
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": image_base64
                        }
                    },
                    {"type": "text", "text": prompt}
                ]
            })
        else:
            messages.append({"role": "user", "content": prompt})

        kwargs = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": config.max_tokens,
        }

        if system_prompt:
            kwargs["system"] = system_prompt
        if config.temperature is not None:
            kwargs["temperature"] = config.temperature
        if config.top_p is not None:
            kwargs["top_p"] = config.top_p
        if config.stop_sequences:
            kwargs["stop_sequences"] = config.stop_sequences

        response = self.client.messages.create(**kwargs)

        return GenerationResponse(
            text=response.content[0].text.strip() if response.content else "",
            model=self.model_name,
            provider=self.provider,
            usage={
                "prompt_tokens": response.usage.input_tokens if response.usage else None,
                "completion_tokens": response.usage.output_tokens if response.usage else None,
                "total_tokens": (
                    response.usage.input_tokens + response.usage.output_tokens
                    if response.usage else None
                ),
            },
            raw_response=response
        )


# =============================================================================
# Model Factory
# =============================================================================

# Model registry mapping provider prefixes to model classes
MODEL_REGISTRY = {
    # Azure OpenAI (GPT models)
    "azure": AzureOpenAIModel,
    "azure-openai": AzureOpenAIModel,

    # Azure AI Foundry (Claude via AnthropicFoundry)
    "azure-claude": AzureClaudeModel,

    # Azure AI Foundry (OpenAI-compatible: DeepSeek, Grok, Kimi, Mistral, etc.)
    "azure-foundry": AzureAIFoundryModel,
    "deepseek": AzureAIFoundryModel,
    "grok": AzureAIFoundryModel,
    "kimi": AzureAIFoundryModel,
    "mistral": AzureAIFoundryModel,

    # Google Gemini
    "gemini": GeminiModel,
    "google": GeminiModel,

    # Anthropic (direct API)
    "anthropic": AnthropicModel,
    "claude": AnthropicModel,
}

# Common model aliases for convenience
MODEL_ALIASES = {
    # Azure OpenAI (GPT models)
    "gpt-5.3": "azure:gpt-5.3-chat",
    "gpt-5.4-nano": "azure:gpt-5.4-nano",
    "gpt-5.4-mini": "azure:gpt-5.4-mini",
    "gpt-4o": "azure:gpt-4o",
    "gpt-4": "azure:gpt-4",

    # Azure AI Foundry - DeepSeek
    "deepseek-v3": "deepseek:DeepSeek-V3",
    "deepseek-v3.1": "deepseek:DeepSeek-V3.1",
    "deepseek-v3.2": "deepseek:DeepSeek-V3.2",

    # Azure AI Foundry - Grok
    "grok-4": "grok:grok-4-1-fast-reasoning",
    "grok-4-fast": "grok:grok-4-1-fast-reasoning",

    # Azure AI Foundry - Kimi
    "kimi-k2.5": "kimi:Kimi-K2.5",

    # Azure AI Foundry - Mistral
    "ministral-3b": "mistral:Ministral-3B",
    "mistral-large-3": "mistral:Mistral-Large-3",

    # Google Gemini
    "gemini-2.0-flash": "gemini:gemini-2.0-flash",
    "gemini-2.0-pro": "gemini:gemini-2.0-pro",
    "gemini-1.5-flash": "gemini:gemini-1.5-flash",
    "gemini-1.5-pro": "gemini:gemini-1.5-pro",

    # Anthropic (direct API)
    "claude-opus": "anthropic:claude-opus-4-20250514",
    "claude-sonnet": "anthropic:claude-sonnet-4-20250514",
    "claude-haiku": "anthropic:claude-haiku-4-20250514",
}


def get_model(model_identifier: str) -> AIModel:
    """
    Get an AI model by identifier.

    Args:
        model_identifier: Either a full identifier like "azure:gpt-5.3-chat"
                         or an alias like "gpt-5.3"

    Returns:
        AIModel instance

    Examples:
        get_model("azure:gpt-5.3-chat")
        get_model("gemini:gemini-2.0-flash")
        get_model("anthropic:claude-sonnet-4-20250514")
        get_model("gpt-5.3")  # Using alias
    """
    # Check if it's an alias
    if model_identifier in MODEL_ALIASES:
        model_identifier = MODEL_ALIASES[model_identifier]

    # Parse provider:model format
    if ":" in model_identifier:
        provider, model_name = model_identifier.split(":", 1)
    else:
        raise ValueError(
            f"Invalid model identifier: {model_identifier}. "
            f"Expected format: 'provider:model_name' or a known alias. "
            f"Available providers: {list(MODEL_REGISTRY.keys())}. "
            f"Available aliases: {list(MODEL_ALIASES.keys())}"
        )

    provider = provider.lower()
    if provider not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown provider: {provider}. "
            f"Available providers: {list(MODEL_REGISTRY.keys())}"
        )

    model_class = MODEL_REGISTRY[provider]
    return model_class(model_name)


def list_providers() -> list[str]:
    """List available providers."""
    return list(MODEL_REGISTRY.keys())


def list_aliases() -> dict[str, str]:
    """List available model aliases."""
    return MODEL_ALIASES.copy()


# =============================================================================
# Convenience functions
# =============================================================================

def generate(
    model_identifier: str,
    prompt: str,
    system_prompt: Optional[str] = None,
    max_tokens: int = 1024,
    temperature: Optional[float] = None,
    image_base64: Optional[str] = None
) -> str:
    """
    Convenience function for quick generation.

    Args:
        model_identifier: Model identifier (e.g., "azure:gpt-5.3-chat")
        prompt: User prompt
        system_prompt: Optional system prompt
        max_tokens: Maximum tokens to generate
        temperature: Optional temperature setting
        image_base64: Optional base64-encoded image

    Returns:
        Generated text
    """
    model = get_model(model_identifier)
    config = GenerationConfig(max_tokens=max_tokens, temperature=temperature)
    response = model.generate(prompt, system_prompt, config, image_base64)
    return response.text


def print_model_status():
    """Print status of all configured models from models.json."""
    print("=" * 60)
    print("AI Model Configuration Status")
    print(f"Config file: {MODELS_CONFIG_PATH}")
    print("=" * 60)

    # Check predictor models
    print("\nPREDICTOR MODELS:")
    predictor_configs = list_all_configured_models("predictor_models")
    if not predictor_configs:
        print("  (none configured - add to models.json)")
    else:
        for config in predictor_configs:
            status = "OK" if config.is_available else f"UNAVAILABLE ({config.error_message})"
            print(f"  [{config.display_name}]")
            print(f"    ID: {config.identifier}")
            print(f"    Status: {status}")

    # Check judge models
    print("\nJUDGE MODELS:")
    judge_configs = list_all_configured_models("judge_models")
    if not judge_configs:
        print("  (none configured - add to models.json)")
    else:
        for config in judge_configs:
            status = "OK" if config.is_available else f"UNAVAILABLE ({config.error_message})"
            print(f"  [{config.display_name}]")
            print(f"    ID: {config.identifier}")
            print(f"    Status: {status}")

    # Check provider credentials
    print("\nPROVIDER CREDENTIALS:")
    providers_checked = set()
    for provider, env_vars in PROVIDER_ENV_REQUIREMENTS.items():
        if provider in providers_checked:
            continue
        providers_checked.add(provider)

        is_available, error_msg = _check_provider_credentials(provider)
        if is_available:
            print(f"  {provider}: OK")
        else:
            print(f"  {provider}: {error_msg}")

    print("\n" + "=" * 60)


# =============================================================================
# Main (for testing)
# =============================================================================

if __name__ == "__main__":
    print_model_status()

    # Test a quick generation if models are available
    predictor_models = get_predictor_models()
    if predictor_models:
        print(f"\nTesting first available model: {predictor_models[0]}")
        try:
            model = get_model(predictor_models[0])
            config = GenerationConfig(max_tokens=50)
            response = model.generate("Say 'Hello, World!'", config=config)
            print(f"Response: {response.text}")
        except Exception as e:
            print(f"Error: {e}")
