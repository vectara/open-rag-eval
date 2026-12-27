import importlib

__all__ = [
    "LLMJudgeModel",
    "OpenAIModel",
    "GeminiModel",
    "AnthropicModel",
    "TogetherModel",
    "EmbeddingModel",
    "OpenAIEmbeddingModel",
]

_EXPORTS = {
    "LLMJudgeModel": ".llm_judges",
    "OpenAIModel": ".llm_judges",
    "GeminiModel": ".llm_judges",
    "AnthropicModel": ".llm_judges",
    "TogetherModel": ".llm_judges",
    "EmbeddingModel": ".embedding_models",
    "OpenAIEmbeddingModel": ".embedding_models",
}


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value